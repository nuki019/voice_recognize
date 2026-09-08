"""R2G3 SATS smoke: step-0 ID lists + MOSS mix ASR with CAM++ speaker align.

Cache/A diagnostic only. Does not modify v5_post_block or r2g4_runtime.
Does not claim Dataset B. Full-A CER/RR is not produced by this script.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from src.audio import read_wav_mono, write_wav_mono
from src.domain_grammar import score_domain_command
from src.metrics import cer_counts, normalize_text
from tools.r2g3_gray_firered_replay import (
    G3_ROWS,
    HYP,
    _load_jsonl,
    _load_rows,
    is_junk_track_text,
    nonempty,
    track_pool,
)

R2_ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT = R2_ROOT / "diagnostics" / "R2G3_sats_smoke_20260828"
PRED = R2_ROOT / "diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
CONTRAST = R2_ROOT / "diagnostics/R2G3_wake_12s_enroll_20260828/step_a_contrast_table.jsonl"
BLIND = Path(__file__).resolve().parents[1] / "work" / "v28_blind"
MODEL_DIR = Path(r"D:/XH-202615_external_models/MOSS-Transcribe-Diarize")
HOTWORD_PATH = Path(__file__).resolve().parents[1] / "configs" / "domain_entities.yaml"
SEGMENT_RE = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\[S(\d+)\](.*?)\[(\d+(?:\.\d+)?)\]",
    re.DOTALL,
)
MAX_POS = 200
NEG_WATCH = 40
DOMAIN_MIN = 0.55


def _load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[row["row_id"]] = row.get("prediction_text") or row.get("content") or ""
    return out


def _track_has_text(hyp: dict) -> bool:
    pool = track_pool(hyp, "G1_high_recall")
    if nonempty((pool.get("fixed") or {}).get("content")):
        return True
    return any(nonempty(cluster.get("text")) for cluster in (pool.get("clusters") or []))


def _clusters(hyp: dict) -> list[str]:
    texts: list[str] = []
    for gate in ("G1_high_recall",):
        for pool_name in ("track", "full"):
            pool = (((hyp.get("gates") or {}).get(gate) or {}).get("pools") or {}).get(pool_name) or {}
            if nonempty((pool.get("fixed") or {}).get("content")):
                texts.append((pool.get("fixed") or {}).get("content") or "")
            for cluster in pool.get("clusters") or []:
                text = cluster.get("text") or ""
                if nonempty(text):
                    texts.append(text)
    return texts


def _audio_paths(row_id: str) -> tuple[Path, Path]:
    wake = BLIND / "wake_audio" / f"{row_id}.wav"
    command = BLIND / "command_audio" / f"{row_id}.wav"
    return wake, command


def _hotwords() -> str:
    import yaml

    data = yaml.safe_load(HOTWORD_PATH.read_text(encoding="utf-8")) or {}
    words: list[str] = []
    for key in ("devices", "actions", "locations"):
        for item in data.get(key) or []:
            text = str(item).strip()
            if text and text not in words:
                words.append(text)
            if len(words) >= 24:
                return "，".join(words)
    return "，".join(words)


def prepare() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    pred = _load_pred(PRED)
    hard: list[str] = []
    miss: list[tuple[int, str]] = []
    for row_id, row in g3.items():
        if row["class"] != "positive":
            continue
        hyp_text = pred.get(row_id, "")
        if not nonempty(hyp_text):
            if not _track_has_text(hyps[row_id]):
                hard.append(row_id)
            continue
        errors, _ = cer_counts(row["reference_text"], hyp_text)
        if errors <= 0:
            continue
        best = min((cer_counts(row["reference_text"], text)[0] for text in _clusters(hyps[row_id])), default=errors)
        if best >= errors:
            miss.append((-errors, row_id))
    miss.sort()
    miss_ids = [row_id for _, row_id in miss]
    (OUT / "hard_reject_69.ids").write_text("\n".join(hard) + ("\n" if hard else ""), encoding="utf-8")
    (OUT / "pool_miss_207.ids").write_text("\n".join(miss_ids) + ("\n" if miss_ids else ""), encoding="utf-8")

    negs: list[tuple[float, str]] = []
    with CONTRAST.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("class") != "negative" or not row.get("currently_empty"):
                continue
            score = row.get("orig_score")
            if score is None:
                continue
            negs.append((float(score), row["row_id"]))
    negs.sort(reverse=True)
    watch = [{"row_id": row_id, "orig_score": score} for score, row_id in negs[:NEG_WATCH]]
    with (OUT / "neg_holdout_for_fa.jsonl").open("w", encoding="utf-8") as handle:
        for row in watch:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    pos_set = hard[:]
    for row_id in miss_ids:
        if len(pos_set) >= MAX_POS:
            break
        if row_id not in pos_set:
            pos_set.append(row_id)
    smoke_rows = []
    missing_wav = 0
    for row_id in pos_set:
        wake, command = _audio_paths(row_id)
        if not wake.is_file() or not command.is_file():
            missing_wav += 1
        smoke_rows.append(
            {
                "row_id": row_id,
                "split": "positive",
                "bucket": "hard" if row_id in hard else "pool_miss",
                "wake_audio": str(wake),
                "command_audio": str(command),
                "current_text": pred.get(row_id, ""),
                "reference_text": g3[row_id]["reference_text"],
            }
        )
    for row in watch:
        row_id = row["row_id"]
        wake, command = _audio_paths(row_id)
        if not wake.is_file() or not command.is_file():
            missing_wav += 1
        smoke_rows.append(
            {
                "row_id": row_id,
                "split": "negative",
                "bucket": "neg_watch",
                "wake_audio": str(wake),
                "command_audio": str(command),
                "current_text": pred.get(row_id, ""),
                "orig_score": row["orig_score"],
            }
        )
    with (OUT / "smoke_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in smoke_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_SATS_SMOKE_STEP0",
        "status": "STEP0_LISTS_WRITTEN",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "hard_n": len(hard),
        "pool_miss_n": len(miss_ids),
        "neg_watch_n": len(watch),
        "smoke_pos_n": sum(1 for row in smoke_rows if row["split"] == "positive"),
        "smoke_neg_n": sum(1 for row in smoke_rows if row["split"] == "negative"),
        "missing_wav": missing_wav,
        "output_root": str(OUT),
        "note": "CPU lists only. Not CER/RR. Online Q may be below cache 0.850.",
    }
    (OUT / "STEP0_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def parse_segments(text: str) -> list[dict]:
    segments = []
    for match in SEGMENT_RE.finditer(text or ""):
        start, speaker, body, end = match.groups()
        body = normalize_text(body.replace("\n", ""))
        if not body:
            continue
        segments.append(
            {
                "start": float(start),
                "end": float(end),
                "speaker": f"S{speaker}",
                "text": body,
            }
        )
    return segments


def _crop(path: Path, start: float, end: float, dest: Path) -> Path:
    audio, rate = read_wav_mono(path)
    i0 = max(0, int(start * rate))
    i1 = min(audio.size, int(end * rate))
    if i1 <= i0:
        i1 = min(audio.size, i0 + int(0.4 * rate))
    write_wav_mono(dest, audio[i0:i1], rate)
    return dest


def _passes_cover(text: str) -> bool:
    if not nonempty(text):
        return False
    if is_junk_track_text(text):
        return False
    return float(score_domain_command(text).score) >= DOMAIN_MIN


def infer_moss(limit: int | None = None) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    from moss_transcribe_diarize.inference_utils import (
        build_transcription_messages,
        generate_transcription,
        resolve_device,
    )
    from src.speaker import FunASRSpeakerVerifier

    manifest = []
    with (OUT / "smoke_manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            manifest.append(json.loads(line))
    if limit is not None:
        manifest = manifest[:limit]
    model_id = str(MODEL_DIR if (MODEL_DIR / "config.json").is_file() else "OpenMOSS-Team/MOSS-Transcribe-Diarize")
    device = resolve_device("auto")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype="auto",
        local_files_only=(MODEL_DIR / "config.json").is_file(),
    ).to(dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=(MODEL_DIR / "config.json").is_file(),
    )
    load_s = time.perf_counter() - t0
    speaker = FunASRSpeakerVerifier(model="cam++", device="cuda" if device.type == "cuda" else "cpu")
    hotwords = _hotwords()
    crop_dir = OUT / "segment_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "moss_raw.jsonl"
    done = {json.loads(line)["row_id"] for line in raw_path.open(encoding="utf-8")} if raw_path.is_file() else set()
    times: list[float] = []
    with raw_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(manifest, start=1):
            if row["row_id"] in done:
                continue
            started = time.perf_counter()
            record = {
                "row_id": row["row_id"],
                "split": row["split"],
                "bucket": row["bucket"],
                "status": "ok",
            }
            try:
                prompt = (
                    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
                    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
                    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
                )
                if hotwords:
                    prompt = f"{prompt}热词提示：{hotwords}"
                messages = build_transcription_messages(row["command_audio"], prompt=prompt)
                result = generate_transcription(
                    model,
                    processor,
                    messages,
                    max_new_tokens=512,
                    do_sample=False,
                    device=device,
                    dtype=dtype,
                )
                raw_text = result.get("text") or ""
                segments = parse_segments(raw_text)
                record["raw_text"] = raw_text
                record["n_segments"] = len(segments)
                best_text = ""
                best_score = -1.0
                aligned = []
                wake = Path(row["wake_audio"])
                for seg_i, segment in enumerate(segments):
                    crop = crop_dir / f"{row['row_id']}_{seg_i}.wav"
                    _crop(Path(row["command_audio"]), segment["start"], segment["end"], crop)
                    score = float(speaker.score(wake, crop).score)
                    aligned.append({**segment, "campp": score})
                    if score > best_score:
                        best_score = score
                        best_text = segment["text"]
                record["segments"] = aligned
                record["aligned_text"] = best_text
                record["aligned_campp"] = best_score if segments else None
                record["cover"] = _passes_cover(best_text)
            except Exception as exc:  # noqa: BLE001 — smoke must continue
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["seconds"] = time.perf_counter() - started
            times.append(record["seconds"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(manifest)}] {row['row_id']} {record['status']} {record['seconds']:.1f}s", flush=True)
    summary = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_SATS_SMOKE_MOSS_INFER",
        "model_id": model_id,
        "load_seconds": load_s,
        "n_attempted": len(manifest),
        "median_seconds": float(np.median(times)) if times else None,
        "mean_seconds": float(np.mean(times)) if times else None,
        "b_clean_claim": False,
    }
    (OUT / "MOSS_INFER_PROGRESS.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def eval_moss() -> dict:
    g3 = _load_rows(G3_ROWS)
    pred = _load_pred(PRED)
    rows = []
    with (OUT / "moss_raw.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    pos = [row for row in rows if row.get("split") == "positive" and row.get("status") == "ok"]
    neg = [row for row in rows if row.get("split") == "negative" and row.get("status") == "ok"]
    cover_n = sum(1 for row in pos if row.get("cover"))
    base_err = new_err = 0
    improved = 0
    for row in pos:
        current = pred.get(row["row_id"], "")
        ref = g3[row["row_id"]]["reference_text"]
        e0, _ = cer_counts(ref, current)
        hyp = row.get("aligned_text") or "" if row.get("cover") else current
        e1, _ = cer_counts(ref, hyp)
        base_err += e0
        new_err += e1
        improved += int(e1 < e0)
    fa_new = sum(1 for row in neg if row.get("cover") and nonempty(row.get("aligned_text") or ""))
    currently_nonempty_neg = sum(1 for row in neg if nonempty(pred.get(row["row_id"], "")))
    decision = "CONTINUE_STEP3"
    reasons = []
    if cover_n < 15:
        decision = "STOP_MOSS"
        reasons.append(f"cover_n={cover_n}<15")
    if fa_new > 0:
        decision = "STOP_MOSS"
        reasons.append(f"neg_watch_new_fa={fa_new}")
    if new_err >= base_err and cover_n < 15:
        decision = "STOP_MOSS"
        reasons.append("no_cer_gain_and_low_cover")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_SATS_SMOKE_MOSS_EVAL",
        "evidence_class": "A_SUBSET_SMOKE_NOT_FULL_A_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "n_pos": len(pos),
        "n_neg": len(neg),
        "cover_n": cover_n,
        "subset_error_chars_current": base_err,
        "subset_error_chars_if_cover": new_err,
        "subset_rows_improved": improved,
        "neg_watch_currently_nonempty": currently_nonempty_neg,
        "neg_watch_new_false_accepts": fa_new,
        "decision": decision,
        "stop_reasons": reasons,
        "note": "Subset only. Do not report as full-A CER/RR or Dataset B.",
    }
    (OUT / "MOSS_EVAL_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prepare", "infer-moss", "eval-moss"), required=True)
    parser.add_argument("--limit", type=int, default=None, help="debug cap on manifest rows")
    args = parser.parse_args()
    if args.mode == "prepare":
        print(json.dumps(prepare(), ensure_ascii=False, indent=2))
        return
    if args.mode == "infer-moss":
        print(json.dumps(infer_moss(limit=args.limit), ensure_ascii=False, indent=2))
        return
    print(json.dumps(eval_moss(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
