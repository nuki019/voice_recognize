"""Isolate Qwen3-ASR-0.6B smoke on pool-ceiling positives + watch negatives.

Cache/A subset only. Does not modify v5_post_block or r2g4_runtime.
Does not claim Dataset B or full-A CER/RR.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from src.domain_grammar import score_domain_command
from src.metrics import cer_counts, normalize_text
from tools.r2g3_gray_firered_replay import (
    G3_ROWS,
    HYP,
    _load_jsonl,
    _load_rows,
    is_junk_track_text,
    nonempty,
)

R2_ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT = R2_ROOT / "diagnostics" / "R2G3_qwen3asr_smoke_20260828"
PRED = R2_ROOT / "diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
NEG_WATCH = R2_ROOT / "diagnostics/R2G3_sats_smoke_20260828/neg_holdout_for_fa.jsonl"
BLIND = Path(__file__).resolve().parents[1] / "work" / "v28_blind"
NEUTRAL_DEV = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl")
NEUTRAL_HOLD = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl")
MODEL_DIR_HF = Path(r"D:/XH-202615_external_models/Qwen3-ASR-0.6B-hf")
MODEL_DIR = Path(r"D:/XH-202615_external_models/Qwen3-ASR-0.6B")
HOTWORD_PATH = Path(__file__).resolve().parents[1] / "configs" / "domain_entities.yaml"
DOMAIN_MIN = 0.55
DOMAIN_GAIN = 0.05


def _load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[row["row_id"]] = row.get("prediction_text") or row.get("content") or ""
    return out


def _cluster_texts(hyp: dict) -> list[str]:
    texts: list[str] = []
    for pool_name in ("track", "full"):
        pool = (((hyp.get("gates") or {}).get("G1_high_recall") or {}).get("pools") or {}).get(pool_name) or {}
        fixed = (pool.get("fixed") or {}).get("content") or ""
        if nonempty(fixed):
            texts.append(fixed)
        for cluster in pool.get("clusters") or []:
            for text in [cluster.get("text") or ""] + [item.get("text") or "" for item in (cluster.get("variants") or [])]:
                if nonempty(text):
                    texts.append(text)
    return texts


def _passes_cover(text: str) -> bool:
    if not nonempty(text):
        return False
    if is_junk_track_text(text):
        return False
    return float(score_domain_command(text).score) >= DOMAIN_MIN


def _hotwords() -> str:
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


def _wake_by_sample() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in (NEUTRAL_DEV, NEUTRAL_HOLD):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                out[row["sample_id"]] = row.get("wake_text") or ""
    return out


def prepare() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    pred = _load_pred(PRED)
    wake = _wake_by_sample()
    ceiling: list[tuple[int, str]] = []
    for row_id, row in g3.items():
        if row["class"] != "positive":
            continue
        current = pred.get(row_id, "")
        if not nonempty(current):
            continue
        errors, _ = cer_counts(row["reference_text"], current)
        if errors <= 0:
            continue
        best = min((cer_counts(row["reference_text"], text)[0] for text in _cluster_texts(hyps[row_id])), default=errors)
        if best >= errors:
            ceiling.append((-errors, row_id))
    ceiling.sort()
    pos_ids = [row_id for _, row_id in ceiling]
    (OUT / "pool_ceiling.ids").write_text("\n".join(pos_ids) + ("\n" if pos_ids else ""), encoding="utf-8")
    neg_ids = [json.loads(line)["row_id"] for line in NEG_WATCH.open(encoding="utf-8") if line.strip()]
    missing = 0
    rows = []
    for row_id in pos_ids:
        wake_wav = BLIND / "wake_audio" / f"{row_id}.wav"
        command = BLIND / "command_audio" / f"{row_id}.wav"
        if not wake_wav.is_file() or not command.is_file():
            missing += 1
        sample_id = hyps[row_id].get("sample_id") or ""
        rows.append(
            {
                "row_id": row_id,
                "split": "positive",
                "bucket": "pool_ceiling",
                "wake_audio": str(wake_wav),
                "command_audio": str(command),
                "wake_text": wake.get(sample_id, ""),
                "current_text": pred.get(row_id, ""),
            }
        )
    for row_id in neg_ids:
        wake_wav = BLIND / "wake_audio" / f"{row_id}.wav"
        command = BLIND / "command_audio" / f"{row_id}.wav"
        if not wake_wav.is_file() or not command.is_file():
            missing += 1
        sample_id = hyps[row_id].get("sample_id") or ""
        rows.append(
            {
                "row_id": row_id,
                "split": "negative",
                "bucket": "neg_watch",
                "wake_audio": str(wake_wav),
                "command_audio": str(command),
                "wake_text": wake.get(sample_id, ""),
                "current_text": pred.get(row_id, ""),
            }
        )
    with (OUT / "smoke_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_QWEN3ASR_SMOKE_PREPARE",
        "status": "LISTS_WRITTEN",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "n_pos_ceiling": len(pos_ids),
        "n_neg_watch": len(neg_ids),
        "missing_wav": missing,
        "cover_rule": "nonempty AND not_junk AND domain>=0.55",
        "secondary_rule": "cover AND (current_junk OR qwen_domain >= current_domain+0.05)",
        "model_dir": str(MODEL_DIR),
        "note": "CPU lists only. Frozen cover before GPU. Not CER/RR.",
    }
    (OUT / "PREPARE_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def _context(wake_text: str, hotwords: str) -> str:
    parts = []
    if wake_text:
        parts.append(f"唤醒词：{wake_text}")
    if hotwords:
        parts.append(f"家居领域词：{hotwords}")
    return "。".join(parts)


def infer(limit: int | None = None) -> dict:
    import torch
    from qwen_asr import Qwen3ASRModel

    if not (MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(f"missing local Qwen3-ASR weights: {MODEL_DIR}")
    manifest = []
    with (OUT / "smoke_manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            manifest.append(json.loads(line))
    if limit is not None:
        manifest = manifest[:limit]
    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=128,
    )
    load_s = time.perf_counter() - t0
    hotwords = _hotwords()
    raw_path = OUT / "qwen3asr_raw.jsonl"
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
                "current_text": row.get("current_text") or "",
            }
            try:
                context = _context(row.get("wake_text") or "", hotwords)
                results = model.transcribe(
                    audio=row["command_audio"],
                    context=context,
                    language="Chinese",
                )
                text = ((results[0].text if results else "") or "").strip()
                record["qwen_text"] = text
                record["qwen_domain"] = float(score_domain_command(text).score) if text else 0.0
                record["current_domain"] = float(score_domain_command(row.get("current_text") or "").score)
                record["current_junk"] = is_junk_track_text(row.get("current_text") or "")
                record["cover"] = _passes_cover(text)
                record["replace_secondary"] = bool(
                    record["cover"]
                    and (record["current_junk"] or record["qwen_domain"] >= record["current_domain"] + DOMAIN_GAIN)
                )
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
        "artifact_type": "XH202615_R2G3_QWEN3ASR_SMOKE_INFER",
        "model_dir": str(MODEL_DIR),
        "load_seconds": load_s,
        "n_attempted": len(manifest),
        "median_seconds": float(np.median(times)) if times else None,
        "mean_seconds": float(np.mean(times)) if times else None,
        "b_clean_claim": False,
        "official_efficiency_batch": 1,
    }
    (OUT / "INFER_PROGRESS.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _eval_rule(rows: list[dict], pred: dict[str, str], g3: dict, flag: str) -> dict:
    pos = [row for row in rows if row.get("split") == "positive" and row.get("status") == "ok"]
    neg = [row for row in rows if row.get("split") == "negative" and row.get("status") == "ok"]
    cover_n = sum(1 for row in pos if row.get(flag))
    base_err = new_err = improved = 0
    for row in pos:
        current = pred.get(row["row_id"], "")
        ref = g3[row["row_id"]]["reference_text"]
        e0, _ = cer_counts(ref, current)
        hyp = row.get("qwen_text") or "" if row.get(flag) else current
        e1, _ = cer_counts(ref, hyp)
        base_err += e0
        new_err += e1
        improved += int(e1 < e0)
    fa_new = sum(1 for row in neg if row.get(flag) and nonempty(row.get("qwen_text") or ""))
    return {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "cover_n": cover_n,
        "subset_error_chars_current": base_err,
        "subset_error_chars_if_cover": new_err,
        "subset_rows_improved": improved,
        "neg_watch_new_false_accepts": fa_new,
    }


def eval_smoke() -> dict:
    g3 = _load_rows(G3_ROWS)
    pred = _load_pred(PRED)
    rows = []
    with (OUT / "qwen3asr_raw.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    primary = _eval_rule(rows, pred, g3, "cover")
    secondary = _eval_rule(rows, pred, g3, "replace_secondary")
    errors = [row["row_id"] for row in rows if row.get("status") == "error"]
    decision = "CONTINUE"
    reasons: list[str] = []
    if primary["cover_n"] < 10:
        decision = "STOP_QWEN3ASR"
        reasons.append(f"cover_n={primary['cover_n']}<10")
    if primary["neg_watch_new_false_accepts"] > 0:
        decision = "STOP_QWEN3ASR"
        reasons.append(f"neg_watch_new_fa={primary['neg_watch_new_false_accepts']}")
    if primary["subset_error_chars_if_cover"] >= primary["subset_error_chars_current"]:
        decision = "STOP_QWEN3ASR"
        reasons.append("no_subset_cer_gain_under_frozen_cover")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_QWEN3ASR_SMOKE_EVAL",
        "evidence_class": "A_SUBSET_SMOKE_NOT_FULL_A_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "frozen_cover": "nonempty AND not_junk AND domain>=0.55",
        "primary": primary,
        "secondary_junk_or_domain_gain": secondary,
        "infer_errors": errors,
        "decision": decision,
        "stop_reasons": reasons,
        "note": "Subset only. Do not report as full-A CER/RR or Dataset B. Secondary rule is pre-registered, not post-hoc.",
    }
    (OUT / "EVAL_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(), ensure_ascii=False, indent=2))
    if args.infer:
        print(json.dumps(infer(limit=args.limit), ensure_ascii=False, indent=2))
    if args.eval:
        print(json.dumps(eval_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
