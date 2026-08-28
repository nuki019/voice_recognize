"""CAM++ sliding-crop + FireRed smoke for pool-ceiling and hard-reject rows.

A subset diagnostic. Does not modify v5_post_block or r2g4_runtime.
Does not claim Dataset B or full-A CER/RR.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from src.audio import read_wav_mono, write_wav_mono
from src.domain_grammar import score_domain_command
from src.metrics import cer_counts
from src.speaker import FunASRSpeakerVerifier
from tools.r2g3_gray_firered_replay import G3_ROWS, _load_rows, is_junk_track_text, nonempty

R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT = R2 / "diagnostics" / "R2G3_tsasr_smoke_20260828"
PRED = R2 / "diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
CEILING = R2 / "diagnostics/R2G3_qwen3asr_smoke_20260828/pool_ceiling.ids"
HARD = R2 / "diagnostics/R2G3_sats_smoke_20260828/hard_reject_69.ids"
NEG_WATCH = R2 / "diagnostics/R2G3_sats_smoke_20260828/neg_holdout_for_fa.jsonl"
BLIND = Path(__file__).resolve().parents[1] / "work" / "v28_blind"
MODEL_ROOT = Path(r"D:/XH-202615_submission_models_r2g3")
FIRERED_CODE = MODEL_ROOT / "firered_code"
FIRERED_MODEL = MODEL_ROOT / "firered_model"
WINDOW_S = 0.75
HOP_S = 0.25
TAU = 0.36
MIN_CROP_S = 0.40
DOMAIN_MIN = 0.55
DOMAIN_GAIN = 0.05
CHARS_PER_FA = 40
MIN_DELTA = 30
WATCH_FA_MAX = 2
WATCH_FA_HARD = 3
MIN_CROP_POS = 20


def _ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[row["row_id"]] = row.get("prediction_text") or row.get("content") or ""
    return out


def _passes_cover(text: str, mean_score: float | None, crop_s: float) -> bool:
    if crop_s < MIN_CROP_S:
        return False
    if mean_score is None or mean_score < TAU:
        return False
    if not nonempty(text) or is_junk_track_text(text):
        return False
    return float(score_domain_command(text).score) >= DOMAIN_MIN


def prepare() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = _load_pred(PRED)
    pos_ids = [(row_id, "pool_ceiling") for row_id in _ids(CEILING)]
    hard_ids = [(row_id, "hard_reject") for row_id in _ids(HARD)]
    neg_ids = [
        (json.loads(line)["row_id"], "neg_watch")
        for line in NEG_WATCH.open(encoding="utf-8")
        if line.strip()
    ]
    missing = 0
    rows = []
    for row_id, bucket in pos_ids + hard_ids + neg_ids:
        split = "negative" if bucket == "neg_watch" else "positive"
        wake = BLIND / "wake_audio" / f"{row_id}.wav"
        command = BLIND / "command_audio" / f"{row_id}.wav"
        if not wake.is_file() or not command.is_file():
            missing += 1
        rows.append(
            {
                "row_id": row_id,
                "split": split,
                "bucket": bucket,
                "wake_audio": str(wake),
                "command_audio": str(command),
                "current_text": pred.get(row_id, ""),
            }
        )
    with (OUT / "smoke_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_TSASR_SMOKE_PREPARE",
        "status": "LISTS_WRITTEN",
        "b_clean_claim": False,
        "n_pos_ceiling": len(pos_ids),
        "n_hard": len(hard_ids),
        "n_neg_watch": len(neg_ids),
        "n_total": len(rows),
        "missing_wav": missing,
        "tau": TAU,
        "window_s": WINDOW_S,
        "hop_s": HOP_S,
        "fa_tradeoff": {
            "watch_fa_max": WATCH_FA_MAX,
            "chars_per_fa": CHARS_PER_FA,
            "min_delta": MIN_DELTA,
        },
        "note": "CPU lists only. Not CER/RR.",
    }
    (OUT / "PREPARE_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def _windows(n: int, rate: int) -> list[tuple[int, int]]:
    win = max(1, int(WINDOW_S * rate))
    hop = max(1, int(HOP_S * rate))
    if n <= win:
        return [(0, n)]
    spans = []
    start = 0
    while start + win <= n:
        spans.append((start, start + win))
        start += hop
    if spans[-1][1] < n:
        spans.append((n - win, n))
    return spans


def _best_crop(
    scores: list[float], spans: list[tuple[int, int]], rate: int
) -> tuple[int, int, float] | None:
    keep = [score >= TAU for score in scores]
    best = None
    index = 0
    while index < len(keep):
        if not keep[index]:
            index += 1
            continue
        j = index
        while j < len(keep) and keep[j]:
            j += 1
        i0, i1 = spans[index][0], spans[j - 1][1]
        mean = float(np.mean(scores[index:j]))
        dur = (i1 - i0) / rate
        if dur >= MIN_CROP_S and (best is None or mean > best[2]):
            best = (i0, i1, mean)
        index = j
    return best


def _load_firered():
    from submission.r2g4_track.runtime.r2g4_runtime import _FireRed

    code = (
        FIRERED_CODE
        if (FIRERED_CODE / "fireredasr2s").is_dir()
        else Path(__file__).resolve().parents[1]
        / "submission"
        / "r2g4_track"
        / "model"
        / "firered_code"
    )
    decode = {
        "use_gpu": True,
        "use_half": True,
        "beam_size": 3,
        "nbest": 1,
        "decode_max_len": 0,
        "softmax_smoothing": 1.25,
        "aed_length_penalty": 0.6,
        "eos_penalty": 1.0,
        "return_timestamp": False,
        "elm_dir": "",
        "elm_weight": 0.0,
    }
    return _FireRed(str(code), str(FIRERED_MODEL), decode, "cuda:0")


def _done_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {json.loads(line)["row_id"] for line in path.open(encoding="utf-8") if line.strip()}


def _window_score(speaker: FunASRSpeakerVerifier, wake: Path, audio: np.ndarray, rate: int) -> float:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        piece = Path(handle.name)
    try:
        write_wav_mono(piece, audio, rate)
        score = float(speaker.score(wake, piece).score)
    finally:
        speaker.cache.pop(str(piece.resolve()), None)
        piece.unlink(missing_ok=True)
    return score


def _release_cuda(obj) -> None:
    import gc

    import torch

    del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def infer(limit: int | None = None) -> dict:
    import gc

    manifest = []
    with (OUT / "smoke_manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            manifest.append(json.loads(line))
    if limit is not None:
        manifest = manifest[:limit]
    crop_dir = OUT / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = OUT / "tsasr_crops.jsonl"
    raw_path = OUT / "tsasr_raw.jsonl"
    cropped = _done_ids(crop_path)
    t0 = time.perf_counter()
    speaker = FunASRSpeakerVerifier(model="cam++", device="cuda")
    campp_load_s = time.perf_counter() - t0
    campp_times: list[float] = []
    with crop_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(manifest, start=1):
            if row["row_id"] in cropped:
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
                command, rate = read_wav_mono(row["command_audio"])
                spans = _windows(command.size, rate)
                scores = [
                    _window_score(speaker, Path(row["wake_audio"]), command[i0:i1], rate)
                    for i0, i1 in spans
                ]
                record["n_windows"] = len(spans)
                record["window_scores"] = [round(v, 4) for v in scores]
                crop = _best_crop(scores, spans, rate)
                if crop is None:
                    record["crop_ok"] = False
                else:
                    i0, i1, mean = crop
                    best = crop_dir / f"{row['row_id']}_best.wav"
                    write_wav_mono(best, command[i0:i1], rate)
                    record["crop_ok"] = True
                    record["crop_wav"] = str(best)
                    record["crop_start"] = i0 / rate
                    record["crop_end"] = i1 / rate
                    record["crop_seconds"] = (i1 - i0) / rate
                    record["crop_mean_campp"] = mean
            except Exception as exc:  # noqa: BLE001
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["campp_seconds"] = time.perf_counter() - started
            campp_times.append(record["campp_seconds"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[campp {index}/{len(manifest)}] {row['row_id']} {record['status']} {record['campp_seconds']:.1f}s",
                flush=True,
            )
    _release_cuda(speaker)
    crops = [json.loads(line) for line in crop_path.open(encoding="utf-8") if line.strip()]
    crop_by_id = {row["row_id"]: row for row in crops}
    done = _done_ids(raw_path)
    t1 = time.perf_counter()
    firered = _load_firered()
    firered_load_s = time.perf_counter() - t1
    asr_times: list[float] = []
    with raw_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(manifest, start=1):
            if row["row_id"] in done:
                continue
            started = time.perf_counter()
            record = dict(crop_by_id.get(row["row_id"]) or {
                "row_id": row["row_id"],
                "split": row["split"],
                "bucket": row["bucket"],
                "status": "error",
                "error": "missing_crop_record",
                "current_text": row.get("current_text") or "",
            })
            try:
                if record.get("status") != "ok":
                    record["firered_text"] = ""
                    record["cover"] = False
                    record["replace_secondary"] = False
                elif not record.get("crop_ok"):
                    record["firered_text"] = ""
                    record["cover"] = False
                    record["replace_secondary"] = False
                else:
                    text = firered.transcribe(Path(record["crop_wav"]))
                    record["firered_text"] = text
                    record["firered_domain"] = (
                        float(score_domain_command(text).score) if text else 0.0
                    )
                    record["current_domain"] = float(
                        score_domain_command(row.get("current_text") or "").score
                    )
                    record["current_junk"] = is_junk_track_text(row.get("current_text") or "")
                    record["cover"] = _passes_cover(
                        text, record.get("crop_mean_campp"), float(record.get("crop_seconds") or 0.0)
                    )
                    record["replace_secondary"] = bool(
                        record["cover"]
                        and (
                            record["current_junk"]
                            or not nonempty(row.get("current_text") or "")
                            or record["firered_domain"] >= record["current_domain"] + DOMAIN_GAIN
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["asr_seconds"] = time.perf_counter() - started
            asr_times.append(record["asr_seconds"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[asr {index}/{len(manifest)}] {row['row_id']} {record.get('status')} {record['asr_seconds']:.1f}s",
                flush=True,
            )
    del firered
    gc.collect()
    summary = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_TSASR_SMOKE_INFER",
        "campp_load_seconds": campp_load_s,
        "firered_load_seconds": firered_load_s,
        "n_attempted": len(manifest),
        "median_campp_seconds": float(np.median(campp_times)) if campp_times else None,
        "median_asr_seconds": float(np.median(asr_times)) if asr_times else None,
        "b_clean_claim": False,
        "official_efficiency_batch": 1,
        "two_phase": True,
    }
    (OUT / "INFER_PROGRESS.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _eval_flag(rows: list[dict], pred: dict[str, str], g3: dict, flag: str) -> dict:
    pos = [row for row in rows if row.get("split") == "positive" and row.get("status") == "ok"]
    neg = [row for row in rows if row.get("split") == "negative" and row.get("status") == "ok"]
    cover_n = sum(1 for row in pos if row.get(flag))
    crop_n = sum(1 for row in pos if row.get("crop_ok"))
    base_err = new_err = improved = 0
    for row in pos:
        current = pred.get(row["row_id"], "")
        ref = g3[row["row_id"]]["reference_text"]
        e0, _ = cer_counts(ref, current)
        hyp = row.get("firered_text") or "" if row.get(flag) else current
        e1, _ = cer_counts(ref, hyp)
        base_err += e0
        new_err += e1
        improved += int(e1 < e0)
    fa_w = sum(
        1
        for row in neg
        if row.get(flag) and nonempty(row.get("firered_text") or "")
    )
    delta = base_err - new_err
    go = (
        fa_w <= WATCH_FA_MAX
        and delta >= max(MIN_DELTA, CHARS_PER_FA * fa_w)
        and crop_n >= MIN_CROP_POS
    )
    stop_reasons = []
    if fa_w >= WATCH_FA_HARD:
        stop_reasons.append(f"FA_w={fa_w}>={WATCH_FA_HARD}")
    if delta < CHARS_PER_FA * fa_w:
        stop_reasons.append(f"delta={delta}<{CHARS_PER_FA}*{fa_w}")
    if delta < MIN_DELTA:
        stop_reasons.append(f"delta={delta}<{MIN_DELTA}")
    if crop_n < MIN_CROP_POS:
        stop_reasons.append(f"crop_n={crop_n}<{MIN_CROP_POS}")
    return {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "cover_n": cover_n,
        "crop_n": crop_n,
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
    rows = [json.loads(line) for line in (OUT / "tsasr_raw.jsonl").open(encoding="utf-8")]
    primary = _eval_flag(rows, pred, g3, "cover")
    secondary = _eval_flag(rows, pred, g3, "replace_secondary")
    errors = [row["row_id"] for row in rows if row.get("status") == "error"]
    decision = "CONTINUE" if primary["go"] else "STOP_TSASR"
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_TSASR_SMOKE_EVAL",
        "evidence_class": "A_SUBSET_SMOKE_NOT_FULL_A_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "frozen_cover": "crop>=0.40s AND mean_campp>=0.36 AND nonempty AND not_junk AND domain>=0.55",
        "fa_tradeoff": "GO if FA_w<=2 and delta>=max(30,40*FA_w) and crop_n>=20",
        "primary": primary,
        "secondary_junk_empty_or_domain_gain": secondary,
        "infer_errors": errors,
        "decision": decision,
        "stop_reasons": primary["stop_reasons"] if decision.startswith("STOP") else [],
        "note": "Subset only. Watch FA is not 1:1 full-A FA. Promotion still needs remaining-empty-neg scan.",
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
    os.environ.setdefault("MODELSCOPE_CACHE", str(MODEL_ROOT / "models"))
    main()
