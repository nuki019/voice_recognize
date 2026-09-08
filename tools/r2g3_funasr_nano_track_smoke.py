"""Fun-ASR-Nano-2512 smoke on already-separated target-track wavs.

Subset: freeze pool-ceiling positives, hard-reject 69, and watch negatives.
Audio is R2 coverage_top1 command track, not the mixture. Cover rule is
nonempty / not junk / domain>=0.55. Does not modify v5 or the B pack.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from src.domain_grammar import score_domain_command
from src.metrics import cer_counts
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G3_ROWS,
    _load_jsonl,
    _load_rows,
    is_junk_track_text,
    nonempty,
)

R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT = R2 / "diagnostics" / "R2G3_funasr_nano_track_smoke_20260828"
PRED = R2 / "diagnostics/R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"
CEILING = R2 / "diagnostics/R2G3_qwen3asr_smoke_20260828/pool_ceiling.ids"
HARD = R2 / "diagnostics/R2G3_sats_smoke_20260828/hard_reject_69.ids"
NEG_WATCH = R2 / "diagnostics/R2G3_sats_smoke_20260828/neg_holdout_for_fa.jsonl"
MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512"
MODEL_DIR = Path(r"D:/XH-202615_external_models/modelscope/models/FunAudioLLM/Fun-ASR-Nano-2512")
MODEL_CACHE = Path(r"D:/XH-202615_external_models")
HOTWORD_PATH = Path(__file__).resolve().parents[1] / "configs" / "domain_entities.yaml"
DOMAIN_MIN = 0.55
DOMAIN_GAIN = 0.05
CHARS_PER_FA = 40
MIN_DELTA = 30
WATCH_FA_MAX = 2
WATCH_FA_HARD = 3


def _ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["row_id"])] = row.get("prediction_text") or ""
    return out


def _track_wav(feat: dict) -> str:
    paths = ((feat.get("recipes") or {}).get("coverage_top1_mean") or {}).get("top_paths") or []
    if not paths:
        return ""
    return str((paths[0] or {}).get("wav_path") or "")


def _passes_cover(text: str) -> bool:
    if not nonempty(text) or is_junk_track_text(text):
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
                break
    return "，".join(words)


def prepare() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = _load_pred(PRED)
    feats = _load_jsonl(FEAT)
    buckets = (
        [(row_id, "positive", "pool_ceiling") for row_id in _ids(CEILING)]
        + [(row_id, "positive", "hard_reject") for row_id in _ids(HARD)]
        + [
            (json.loads(line)["row_id"], "negative", "neg_watch")
            for line in NEG_WATCH.open(encoding="utf-8")
            if line.strip()
        ]
    )
    missing = 0
    rows = []
    for row_id, split, bucket in buckets:
        wav = _track_wav(feats[row_id])
        if not wav or not Path(wav).is_file():
            missing += 1
        rows.append(
            {
                "row_id": row_id,
                "split": split,
                "bucket": bucket,
                "track_wav": wav,
                "current_text": pred.get(row_id, ""),
            }
        )
    with (OUT / "smoke_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_FUNASR_NANO_TRACK_SMOKE_PREPARE",
        "status": "LISTS_WRITTEN",
        "b_clean_claim": False,
        "n_pos_ceiling": sum(1 for row in rows if row["bucket"] == "pool_ceiling"),
        "n_hard": sum(1 for row in rows if row["bucket"] == "hard_reject"),
        "n_neg_watch": sum(1 for row in rows if row["bucket"] == "neg_watch"),
        "n_total": len(rows),
        "missing_wav": missing,
        "audio": "coverage_top1 command track, not mixture",
        "cover_rule": "nonempty AND not_junk AND domain>=0.55",
        "model_id": MODEL_ID,
        "note": "CPU lists only. Not CER/RR.",
    }
    (OUT / "PREPARE_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def infer(limit: int | None = None) -> dict:
    from funasr import AutoModel

    manifest = [json.loads(line) for line in (OUT / "smoke_manifest.jsonl").open(encoding="utf-8")]
    if limit is not None:
        manifest = manifest[:limit]
    os.environ.setdefault("MODELSCOPE_CACHE", str(MODEL_CACHE / "modelscope"))
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    t0 = time.perf_counter()
    model_src = str(MODEL_DIR if (MODEL_DIR / "model.pt").is_file() else MODEL_ID)
    model = AutoModel(model=model_src, device="cuda:0", hub="ms", disable_update=True)
    load_s = time.perf_counter() - t0
    hotwords = _hotwords()
    raw_path = OUT / "funasr_nano_raw.jsonl"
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
                "track_wav": row.get("track_wav") or "",
            }
            try:
                wav = row.get("track_wav") or ""
                if not wav or not Path(wav).is_file():
                    raise FileNotFoundError(wav or "empty_track_wav")
                kwargs = {"input": wav, "batch_size": 1, "language": "中文"}
                if hotwords:
                    kwargs["hotwords"] = hotwords
                result = model.generate(**kwargs)
                text = ""
                if result:
                    first = result[0]
                    if isinstance(first, dict):
                        text = str(first.get("text") or "").strip()
                    else:
                        text = str(first).strip()
                record["nano_text"] = text
                record["nano_domain"] = float(score_domain_command(text).score) if text else 0.0
                record["current_domain"] = float(score_domain_command(row.get("current_text") or "").score)
                record["current_junk"] = is_junk_track_text(row.get("current_text") or "")
                record["cover"] = _passes_cover(text)
                record["replace_secondary"] = bool(
                    record["cover"]
                    and (
                        record["current_junk"]
                        or not nonempty(row.get("current_text") or "")
                        or record["nano_domain"] >= record["current_domain"] + DOMAIN_GAIN
                    )
                )
            except Exception as exc:  # noqa: BLE001
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["seconds"] = time.perf_counter() - started
            times.append(record["seconds"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{index}/{len(manifest)}] {row['row_id']} {record['status']} {record['seconds']:.1f}s",
                flush=True,
            )
    summary = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_FUNASR_NANO_TRACK_SMOKE_INFER",
        "model_id": MODEL_ID,
        "load_seconds": load_s,
        "n_attempted": len(manifest),
        "median_seconds": float(np.median(times)) if times else None,
        "b_clean_claim": False,
        "official_efficiency_batch": 1,
    }
    (OUT / "INFER_PROGRESS.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _eval_flag(rows: list[dict], pred: dict[str, str], g3: dict, flag: str) -> dict:
    pos = [row for row in rows if row.get("split") == "positive" and row.get("status") == "ok"]
    neg = [row for row in rows if row.get("split") == "negative" and row.get("status") == "ok"]
    cover_n = sum(1 for row in pos if row.get(flag))
    base_err = new_err = improved = 0
    for row in pos:
        current = pred.get(row["row_id"], "")
        ref = g3[row["row_id"]]["reference_text"]
        e0, _ = cer_counts(ref, current)
        hyp = row.get("nano_text") or "" if row.get(flag) else current
        e1, _ = cer_counts(ref, hyp)
        base_err += e0
        new_err += e1
        improved += int(e1 < e0)
    fa_w = sum(1 for row in neg if row.get(flag) and nonempty(row.get("nano_text") or ""))
    delta = base_err - new_err
    go = fa_w <= WATCH_FA_MAX and delta >= max(MIN_DELTA, CHARS_PER_FA * fa_w)
    stop_reasons = []
    if fa_w >= WATCH_FA_HARD:
        stop_reasons.append(f"FA_w={fa_w}>={WATCH_FA_HARD}")
    if delta < max(MIN_DELTA, CHARS_PER_FA * fa_w):
        stop_reasons.append(f"delta={delta}<needed")
    return {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "cover_n": cover_n,
        "subset_error_chars_current": base_err,
        "subset_error_chars_if_cover": new_err,
        "delta_chars": delta,
        "subset_rows_improved": improved,
        "neg_watch_new_false_accepts": fa_w,
        "needed_chars": max(MIN_DELTA, CHARS_PER_FA * fa_w),
        "go": go,
        "stop_reasons": stop_reasons,
    }


def eval_smoke() -> dict:
    g3 = _load_rows(G3_ROWS)
    pred = _load_pred(PRED)
    rows = [json.loads(line) for line in (OUT / "funasr_nano_raw.jsonl").open(encoding="utf-8")]
    primary = _eval_flag(rows, pred, g3, "cover")
    secondary = _eval_flag(rows, pred, g3, "replace_secondary")
    decision = "CONTINUE" if primary["go"] else "STOP_FUNASR_NANO_TRACK"
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_FUNASR_NANO_TRACK_SMOKE_EVAL",
        "evidence_class": "A_SUBSET_SMOKE_NOT_FULL_A_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "parent_consensus_cut0": "STOP_KEEP_FIRERED_NO_MAXDOMAIN",
        "frozen_cover": "nonempty AND not_junk AND domain>=0.55 on target track",
        "fa_tradeoff": "GO if FA_w<=2 and delta>=max(30,40*FA_w)",
        "primary": primary,
        "secondary_junk_empty_or_domain_gain": secondary,
        "infer_errors": [row["row_id"] for row in rows if row.get("status") == "error"],
        "decision": decision,
        "stop_reasons": primary["stop_reasons"] if decision.startswith("STOP") else [],
        "note": "Subset only. Watch FA is not 1:1 full-A FA.",
    }
    (OUT / "EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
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
