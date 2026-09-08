"""Wake short-effective-window MossFormer retry for campaign slots S01–S02.

Logical window padded to 2s for MossFormer2-SS, cropped back.
Scores new wake CAM++ against frozen R1 command-track prototypes.
Does not modify v5_post_block. Not Dataset B.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from src.metrics import normalize_text
from src.multitrack_a_domain_r1_command_match import _cosine
from src.speaker import FunASRSpeakerVerifier
from tools.r2g3_gray_firered_replay import G3_ROWS, TRACE, _load_jsonl, _load_rows
from tools.r2g3_hard_reject_12s_step_ab import (
    ASSOC,
    CAMPP_RECEIPT,
    MANIFESTS,
    command_prototypes,
    load_campp_map,
    load_manifests,
    wake_bin,
    wake_units,
)

REPO = Path(__file__).resolve().parents[1]
R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT = R2 / "diagnostics" / "R2G3_wake_window_retry_20260828"
PRED = R2 / "diagnostics/R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"
HARD = R2 / "diagnostics/R2G3_sats_smoke_20260828/hard_reject_69.ids"
NEG_WATCH = R2 / "diagnostics/R2G3_sats_smoke_20260828/neg_holdout_for_fa.jsonl"
MODEL_ROOT = Path(r"D:/XH-202615_submission_models_r2g3")
SR = 16000
BACKEND = 32000
BINS = {
    "S": (12800, 6400),
    "M": (16000, 8000),
    "L": (19200, 9600),
}


def nonempty(text: str | None) -> bool:
    return bool(normalize_text(text or ""))


def _ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_pred() -> dict[str, str]:
    out: dict[str, str] = {}
    with PRED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["row_id"])] = row.get("prediction_text") or row.get("content") or ""
    return out


def window_starts(length: int, window: int, hop: int) -> list[int]:
    if length <= window:
        return [0]
    values = list(range(0, max(1, length - window + 1), hop))
    last = length - window
    if values[-1] != last:
        values.append(last)
    return values


def pad_window(values: np.ndarray, start: int, window: int) -> np.ndarray:
    chunk = np.asarray(values[start : start + window], dtype=np.float32)
    if len(chunk) < window:
        chunk = np.pad(chunk, (0, window - len(chunk)))
    return chunk


def rebuild_subset() -> list[dict]:
    g3 = _load_rows(G3_ROWS)
    traces = _load_jsonl(TRACE)
    manifests = load_manifests()
    pred = load_pred()
    enroll = {}
    enroll_path = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl"
    )
    if enroll_path.exists():
        with enroll_path.open(encoding="utf-8") as handle:
            for line in handle:
                obj = json.loads(line)
                enroll[obj["sample_id"]] = obj
    wanted: dict[str, str] = {}
    for row_id, row in g3.items():
        if row["class"] == "positive":
            continue
        if nonempty(pred.get(row_id, "")):
            wanted[row_id] = "false_accept"
    for row_id in _ids(HARD):
        wanted[row_id] = "hard_reject"
    with NEG_WATCH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row_id = str(json.loads(line)["row_id"])
            wanted.setdefault(row_id, "neg_watch")
    rows = []
    for row_id, bucket in wanted.items():
        sample_id = traces[row_id]["sample_id"]
        man = manifests[sample_id]
        wake_text = man.get("wake_text") or ""
        n_units = wake_units(wake_text)
        rows.append(
            {
                "row_id": row_id,
                "sample_id": sample_id,
                "bucket": bucket,
                "class": g3[row_id]["class"],
                "wake_text": wake_text,
                "wake_units": n_units,
                "wake_bin": wake_bin(n_units),
                "wake_audio_path": man["wake_audio_path"],
                "freeze_nonempty": nonempty(pred.get(row_id, "")),
                "carrier_count": int((enroll.get(sample_id) or {}).get("carrier_bank_size") or 0),
            }
        )
    rows.sort(key=lambda item: (item["bucket"], item["row_id"]))
    return rows


def census() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rebuild_subset()
    path = OUT / "subset.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "n": len(rows),
        "by_bucket": dict(Counter(row["bucket"] for row in rows)),
        "by_bin": dict(Counter(row["wake_bin"] for row in rows)),
        "l_n": sum(1 for row in rows if row["wake_bin"] == "L"),
        "m_n": sum(1 for row in rows if row["wake_bin"] == "M"),
        "subset_path": str(path),
        "note": "Freeze FA + hard 69 + watch neg. A diagnostic subset, not Full A.",
    }
    (OUT / "CENSUS.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_separator():
    sys.path.insert(0, str(REPO / "submission" / "r2g4_track"))
    from runtime.r2g4_runtime import _Separator

    runtime = MODEL_ROOT / "clearvoice_runtime"
    return _Separator(str(runtime), "cuda")


def ola(tracks: np.ndarray, starts: list[int], chosen: list[int], length: int) -> np.ndarray:
    window = int(tracks.shape[-1])
    output = np.zeros(length, dtype=np.float64)
    weights = np.zeros(length, dtype=np.float64)
    for index, (start, track_index) in enumerate(zip(starts, chosen, strict=True)):
        end = min(length, start + window)
        if end <= start:
            continue
        segment = tracks[index, track_index, : end - start].astype(np.float64)
        w = np.ones(segment.size, dtype=np.float64)
        if index > 0:
            overlap = min(segment.size, max(0, starts[index - 1] + window - start))
            if overlap > 0:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                w[:overlap] *= np.sin(phase) ** 2
        if index + 1 < len(starts):
            overlap = min(segment.size, max(0, start + window - starts[index + 1]))
            if overlap > 0:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                w[-overlap:] *= np.cos(phase) ** 2
        output[start:end] += segment * w
        weights[start:end] += w
    active = weights > 1e-12
    output[active] /= weights[active]
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 0.95:
        output *= 0.95 / peak
    return np.nan_to_num(output, copy=False).astype(np.float32)


def embed_wav(verifier: FunASRSpeakerVerifier, wav: np.ndarray) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        sf.write(tmp, wav, SR, subtype="PCM_16")
        tensor = verifier._embedding(tmp)
        return tensor.detach().cpu().numpy().astype(np.float32)
    finally:
        tmp.unlink(missing_ok=True)


def max_cosine(emb: np.ndarray, bank: list[np.ndarray]) -> float | None:
    if not bank:
        return None
    return float(max(_cosine(emb, item) for item in bank))


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            seen.add(json.loads(line)["row_id"])
    return seen


def separate_and_score(bin_name: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    census_path = OUT / "subset.jsonl"
    if not census_path.exists():
        census()
    rows = [json.loads(line) for line in census_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    target = [row for row in rows if row["wake_bin"] == bin_name]
    logical, hop = BINS[bin_name]
    score_path = OUT / f"S02_{bin_name}_scores.jsonl"
    seen = done_ids(score_path)
    remaining = [row for row in target if row["row_id"] not in seen]
    print(f"{bin_name} target={len(target)} remaining={len(remaining)} logical={logical}", flush=True)
    if not remaining:
        return summarize_scores(score_path, bin_name)

    sample_ids = {row["sample_id"] for row in remaining}
    campp_map = load_campp_map()
    banks = command_prototypes(sample_ids, campp_map)
    os.environ.setdefault("MODELSCOPE_CACHE", str(MODEL_ROOT / "models"))
    separator = load_separator()
    verifier = FunASRSpeakerVerifier(model="cam++", device="cuda")
    t0 = time.time()
    with score_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(remaining, start=1):
            audio, _sr = sf.read(row["wake_audio_path"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = np.asarray(audio, dtype=np.float32)
            starts = window_starts(len(audio), logical, hop)
            chunks = []
            for start in starts:
                logical_chunk = pad_window(audio, start, logical)
                padded = np.zeros(BACKEND, dtype=np.float32)
                padded[: logical] = logical_chunk
                chunks.append(padded)
            batch = np.stack(chunks).astype(np.float32)
            separated = separator.separate(batch)[:, :, :logical]
            energies = np.sqrt(np.mean(separated * separated, axis=2) + 1e-12)
            chosen = [int(np.argmax(energies[i])) for i in range(len(starts))]
            recon = ola(separated, starts, chosen, len(audio))
            other = ola(separated, starts, [1 - k for k in chosen], len(audio))
            bank = banks.get(row["sample_id"]) or []
            rec = {
                "row_id": row["row_id"],
                "sample_id": row["sample_id"],
                "bucket": row["bucket"],
                "wake_bin": bin_name,
                "n_windows": len(starts),
                "score_energy_track": max_cosine(embed_wav(verifier, recon), bank),
                "score_other_track": max_cosine(embed_wav(verifier, other), bank),
                "elapsed_s": round(time.time() - t0, 1),
                "index": index,
                "remaining_total": len(remaining),
            }
            rec["score_best"] = None
            pair = [rec["score_energy_track"], rec["score_other_track"]]
            nums = [value for value in pair if value is not None]
            rec["score_best"] = None if not nums else float(max(nums))
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 5 == 0 or index == len(remaining):
                print(
                    f"{bin_name} {index}/{len(remaining)} {row['row_id']} "
                    f"best={rec['score_best']}",
                    flush=True,
                )
    return summarize_scores(score_path, bin_name)


def summarize_scores(path: Path, bin_name: str) -> dict:
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

    def med(bucket: str) -> float | None:
        values = [
            float(row["score_best"])
            for row in rows
            if row.get("bucket") == bucket and row.get("score_best") is not None
        ]
        if not values:
            return None
        return float(np.median(values))

    def ge(bucket: str, thr: float) -> int:
        return sum(
            1
            for row in rows
            if row.get("bucket") == bucket
            and row.get("score_best") is not None
            and float(row["score_best"]) >= thr
        )

    summary = {
        "bin": bin_name,
        "n": len(rows),
        "by_bucket": dict(Counter(row["bucket"] for row in rows)),
        "fa_median": med("false_accept"),
        "hard_median": med("hard_reject"),
        "watch_median": med("neg_watch"),
        "fa_ge_045": ge("false_accept", 0.45),
        "hard_ge_045": ge("hard_reject", 0.45),
        "watch_ge_045": ge("neg_watch", 0.45),
        "scores_path": str(path),
        "gate_note": "S02 fail if FA median rises vs crop baseline or watch_ge_045 jumps; hard_ge_045 up is rescue.",
    }
    (OUT / f"S02_{bin_name}_SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def u1_rescore() -> dict:
    from tools.r2g3_gray_firered_replay import orig_score, TRACE as GATE_TRACE

    traces = _load_jsonl(GATE_TRACE)
    scores: dict[str, dict] = {}
    for name in ("S02_L_scores.jsonl", "S02_M_scores.jsonl"):
        path = OUT / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                scores[row["row_id"]] = row
    subset = [json.loads(line) for line in (OUT / "subset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for item in subset:
        row_id = item["row_id"]
        new = scores.get(row_id)
        old = orig_score(traces[row_id])
        new_s = None if new is None else new.get("score_best")
        rec = {
            "row_id": row_id,
            "bucket": item["bucket"],
            "orig_score": old,
            "new_score": new_s,
            "orig_ge": None if old is None else old >= 0.45,
            "new_ge": None if new_s is None else float(new_s) >= 0.45,
        }
        rows.append(rec)
    path = OUT / "U1_rows.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for rec in rows:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def bucket(name: str) -> list[dict]:
        return [row for row in rows if row["bucket"] == name and row["new_ge"] is not None]

    fa = bucket("false_accept")
    hard = bucket("hard_reject")
    watch = bucket("neg_watch")
    summary = {
        "n_scored": sum(1 for row in rows if row["new_ge"] is not None),
        "n_missing": sum(1 for row in rows if row["new_ge"] is None),
        "fa_now": len(fa),
        "fa_new_below_045": sum(1 for row in fa if not row["new_ge"]),
        "hard_new_ge_045": sum(1 for row in hard if row["new_ge"]),
        "watch_new_ge_045": sum(1 for row in watch if row["new_ge"]),
        "watch_n": len(watch),
        "path": str(path),
        "note": "Subset U1 only. Does not replace Full-A champion.",
    }
    fail = summary["watch_new_ge_045"] >= 8
    summary["status"] = "STOP" if fail else "EVAL_SUBSET"
    (OUT / "U1_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_assoc_command() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with ASSOC.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            if obj.get("stream") != "command":
                continue
            out.setdefault(obj["sample_id"], []).append(obj)
    return out


def energy_recon_wake(separator, audio: np.ndarray, bin_name: str) -> np.ndarray:
    logical, hop = BINS[bin_name]
    starts = window_starts(len(audio), logical, hop)
    chunks = []
    for start in starts:
        logical_chunk = pad_window(audio, start, logical)
        padded = np.zeros(BACKEND, dtype=np.float32)
        padded[:logical] = logical_chunk
        chunks.append(padded)
    batch = np.stack(chunks).astype(np.float32)
    separated = separator.separate(batch)[:, :, :logical]
    energies = np.sqrt(np.mean(separated * separated, axis=2) + 1e-12)
    chosen = [int(np.argmax(energies[i])) for i in range(len(starts))]
    return ola(separated, starts, chosen, len(audio))


def u2_track_assign() -> dict:
    from tools.r2g3_gray_firered_replay import orig_score

    traces = _load_jsonl(TRACE)
    subset = [json.loads(line) for line in (OUT / "subset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    campp = load_campp_map()
    assoc = load_assoc_command()
    os.environ.setdefault("MODELSCOPE_CACHE", str(MODEL_ROOT / "models"))
    separator = load_separator()
    verifier = FunASRSpeakerVerifier(model="cam++", device="cuda")
    score_path = OUT / "U2_rows.jsonl"
    seen = done_ids(score_path)
    remaining = [row for row in subset if row["row_id"] not in seen and row["wake_bin"] in {"L", "M"}]
    print(f"U2 remaining={len(remaining)}", flush=True)
    t0 = time.time()
    with score_path.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(remaining, start=1):
            audio, _sr = sf.read(item["wake_audio_path"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            e_wake = embed_wav(
                verifier,
                energy_recon_wake(separator, np.asarray(audio, dtype=np.float32), item["wake_bin"]),
            )
            groups = sorted(assoc.get(item["sample_id"]) or [], key=lambda row: str(row.get("global_track_id")))
            flipped = 0
            windows = 0
            picked: list[np.ndarray] = []
            if len(groups) >= 2:
                left, right = groups[0], groups[1]
                n = min(len(left["track_ids"]), len(right["track_ids"]))
                for i in range(n):
                    tid0, tid1 = str(left["track_ids"][i]), str(right["track_ids"][i])
                    if tid0 not in campp or tid1 not in campp:
                        continue
                    s0 = _cosine(e_wake, campp[tid0])
                    s1 = _cosine(e_wake, campp[tid1])
                    windows += 1
                    default = tid0 if float(left.get("activity_seconds_sum") or 0) >= float(right.get("activity_seconds_sum") or 0) else tid1
                    if abs(float(s0) - float(s1)) < 0.02:
                        pick = default
                    else:
                        pick = tid0 if s0 >= s1 else tid1
                    if pick != default:
                        flipped += 1
                    picked.append(campp[pick])
            proto = None if not picked else np.mean(np.stack(picked), axis=0)
            if proto is not None:
                proto = proto / max(float(np.linalg.norm(proto)), 1e-8)
                e_unit = e_wake / max(float(np.linalg.norm(e_wake)), 1e-8)
                new_s = float(_cosine(e_unit, proto))
            else:
                new_s = None
            old = orig_score(traces[item["row_id"]])
            rec = {
                "row_id": item["row_id"],
                "bucket": item["bucket"],
                "orig_score": old,
                "new_score": new_s,
                "orig_ge": None if old is None else old >= 0.45,
                "new_ge": None if new_s is None else new_s >= 0.45,
                "windows": windows,
                "flipped": flipped,
            }
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(remaining):
                print(f"U2 {index}/{len(remaining)} {item['row_id']} new={new_s} flip={flipped}", flush=True)
    rows = [json.loads(line) for line in score_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def bucket(name: str) -> list[dict]:
        return [row for row in rows if row["bucket"] == name and row.get("new_ge") is not None]

    fa, hard, watch = bucket("false_accept"), bucket("hard_reject"), bucket("neg_watch")
    summary = {
        "n": len(rows),
        "flipped_windows": int(sum(int(row.get("flipped") or 0) for row in rows)),
        "fa_new_below_045": sum(1 for row in fa if not row["new_ge"]),
        "hard_new_ge_045": sum(1 for row in hard if row["new_ge"]),
        "watch_new_ge_045": sum(1 for row in watch if row["new_ge"]),
        "watch_n": len(watch),
        "elapsed_s": round(time.time() - t0, 1),
        "note": "U2 subset. New short-window wake guides per-window command track. Not Full A.",
    }
    summary["status"] = "STOP" if summary["watch_new_ge_045"] >= 8 else "EVAL_SUBSET"
    (OUT / "U2_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census", action="store_true")
    parser.add_argument("--separate-l", action="store_true")
    parser.add_argument("--separate-m", action="store_true")
    parser.add_argument("--u1", action="store_true")
    parser.add_argument("--u2", action="store_true")
    args = parser.parse_args()
    if args.census:
        print(json.dumps(census(), ensure_ascii=False, indent=2), flush=True)
    if args.separate_l:
        print(json.dumps(separate_and_score("L"), ensure_ascii=False, indent=2), flush=True)
    if args.separate_m:
        print(json.dumps(separate_and_score("M"), ensure_ascii=False, indent=2), flush=True)
    if args.u1:
        print(json.dumps(u1_rescore(), ensure_ascii=False, indent=2), flush=True)
    if args.u2:
        print(json.dumps(u2_track_assign(), ensure_ascii=False, indent=2), flush=True)
    if not (args.census or args.separate_l or args.separate_m or args.u1 or args.u2):
        parser.error("need a slot flag")


if __name__ == "__main__":
    main()
