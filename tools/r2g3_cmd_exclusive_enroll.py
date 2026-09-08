"""Command-mix exclusive-segment enrollment smoke for carrier=0 hard rejects.

Uses frozen R1 MossFormer2 command tracks (no new separation). CAM++ vs raw wake.
Does not change v5_post_block, r2g4_runtime, or G3=0.45.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.audio import read_wav_mono, write_wav_mono
from src.speaker import FunASRSpeakerVerifier

R1_ASSOC = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/association_r1/A_DOMAIN_R1_GLOBAL_TRACK_MANIFEST.jsonl")
CONTRAST = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_wake_12s_enroll_20260828/step_a_contrast_table.jsonl")
NEG_WATCH = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_sats_smoke_20260828/neg_holdout_for_fa.jsonl")
OUT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_cmd_exclusive_enroll_20260828")
G3 = 0.45
MIN_EXCL_S = 0.40
FRAME_MS = 25.0
HOP_MS = 10.0
RATIO = 2.0
ABS_MIN = 0.01


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def _command_tracks(assoc: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in assoc:
        if row.get("stream") != "command":
            continue
        out[row["sample_id"]].append(row)
    return out


def _frame_rms(audio: np.ndarray, rate: int) -> np.ndarray:
    frame = max(1, int(rate * FRAME_MS / 1000.0))
    hop = max(1, int(rate * HOP_MS / 1000.0))
    if audio.size < frame:
        return np.array([float(np.sqrt(np.mean(audio * audio) + 1e-12))], dtype=np.float32)
    values = []
    for start in range(0, audio.size - frame + 1, hop):
        chunk = audio[start : start + frame]
        values.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))
    return np.asarray(values, dtype=np.float32)


def exclusive_audio(track_a: np.ndarray, track_b: np.ndarray, rate: int) -> np.ndarray:
    rms_a = _frame_rms(track_a, rate)
    rms_b = _frame_rms(track_b, rate)
    n = min(len(rms_a), len(rms_b))
    hop = max(1, int(rate * HOP_MS / 1000.0))
    frame = max(1, int(rate * FRAME_MS / 1000.0))
    pieces = []
    for index in range(n):
        if rms_a[index] >= ABS_MIN and rms_a[index] >= RATIO * max(rms_b[index], 1e-8):
            start = index * hop
            pieces.append(track_a[start : start + frame])
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces)


def _concat_windows(paths: list[str]) -> tuple[np.ndarray, int]:
    chunks = []
    rate = 16000
    for path in paths:
        audio, rate = read_wav_mono(path)
        chunks.append(audio)
    if not chunks:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(chunks), rate


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    crop_dir = OUT / "exclusive_crops"
    crop_dir.mkdir(exist_ok=True)
    assoc = _command_tracks(_load_jsonl(R1_ASSOC))
    contrast = {row["row_id"]: row for row in _load_jsonl(CONTRAST)}
    pos_ids = [
        row["row_id"]
        for row in contrast.values()
        if row.get("class") == "positive" and not row.get("g1_nonempty") and int(row.get("carrier_count") or 0) == 0
    ]
    neg_ids = [json.loads(line)["row_id"] for line in NEG_WATCH.open(encoding="utf-8")]
    speaker = FunASRSpeakerVerifier(model="cam++", device="cuda")
    rows_out = []
    for row_id in pos_ids + neg_ids:
        meta = contrast[row_id]
        sample_id = meta["sample_id"]
        split = "positive" if row_id in pos_ids else "negative"
        record = {
            "row_id": row_id,
            "sample_id": sample_id,
            "split": split,
            "orig_score": meta.get("orig_score"),
            "status": "ok",
        }
        tracks = assoc.get(sample_id) or []
        if len(tracks) < 2:
            record["status"] = "missing_tracks"
            rows_out.append(record)
            continue
        tracks = sorted(tracks, key=lambda item: item.get("global_track_id") or "")
        try:
            audio_a, rate = _concat_windows(tracks[0]["wav_paths"])
            audio_b, _ = _concat_windows(tracks[1]["wav_paths"])
            n = min(audio_a.size, audio_b.size)
            audio_a, audio_b = audio_a[:n], audio_b[:n]
            excl_a = exclusive_audio(audio_a, audio_b, rate)
            excl_b = exclusive_audio(audio_b, audio_a, rate)
            record["excl_a_s"] = float(excl_a.size / rate)
            record["excl_b_s"] = float(excl_b.size / rate)
            wake = Path(meta["wake_audio_path"])
            scores = []
            for name, excl in (("a", excl_a), ("b", excl_b)):
                if excl.size < int(MIN_EXCL_S * rate):
                    scores.append((name, None, excl.size / rate))
                    continue
                crop = crop_dir / f"{row_id}_{name}.wav"
                write_wav_mono(crop, excl, rate)
                score = float(speaker.score(wake, crop).score)
                scores.append((name, score, excl.size / rate))
            usable = [(name, score) for name, score, _dur in scores if score is not None]
            record["excl_scores"] = {name: score for name, score, _dur in scores}
            if not usable:
                record["boot_score"] = None
                record["pass_g3"] = False
                record["reason"] = "no_exclusive_0.4s"
            else:
                name, enroll_score = max(usable, key=lambda item: item[1])
                record["chosen"] = name
                record["enroll_vs_wake"] = enroll_score
                winner_audio = audio_a if name == "a" else audio_b
                winner_path = crop_dir / f"{row_id}_winner_track.wav"
                write_wav_mono(winner_path, winner_audio, rate)
                boot = float(speaker.score(Path(crop_dir / f"{row_id}_{name}.wav"), winner_path).score)
                # Identity path: exclusive enrollment vs full winning command track.
                # Also report exclusive vs wake (enroll_vs_wake). Gate uses enroll_vs_wake
                # then track vs exclusive (boot_score).
                record["boot_score"] = boot
                record["pass_g3"] = bool(enroll_score >= G3)
        except Exception as exc:  # noqa: BLE001
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
        rows_out.append(record)
        print(row_id, split, record.get("status"), record.get("pass_g3"), record.get("enroll_vs_wake"), flush=True)

    with (OUT / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pos = [row for row in rows_out if row["split"] == "positive"]
    neg = [row for row in rows_out if row["split"] == "negative"]
    pos_pass = sum(1 for row in pos if row.get("pass_g3"))
    neg_pass = sum(1 for row in neg if row.get("pass_g3"))
    decision = "CONTINUE_ASR"
    reasons = []
    if neg_pass > 0:
        decision = "STOP"
        reasons.append(f"neg_pass_g3={neg_pass}")
    if pos_pass < 8:
        decision = "STOP"
        reasons.append(f"pos_pass_g3={pos_pass}<8")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_CMD_EXCLUSIVE_ENROLL_SMOKE",
        "evidence_class": "A_SUBSET_SMOKE_NOT_FULL_A_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "g3": G3,
        "min_exclusive_seconds": MIN_EXCL_S,
        "n_pos_carrier0": len(pos),
        "n_neg_watch": len(neg),
        "pos_pass_g3": pos_pass,
        "neg_pass_g3": neg_pass,
        "pos_no_exclusive": sum(1 for row in pos if row.get("reason") == "no_exclusive_0.4s"),
        "missing_tracks": sum(1 for row in rows_out if row.get("status") == "missing_tracks"),
        "decision": decision,
        "stop_reasons": reasons,
        "note": "Cached R1 MossFormer2 command tracks. No new ASR. Not Dataset B.",
    }
    (OUT / "SMOKE_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return receipt


if __name__ == "__main__":
    main()
