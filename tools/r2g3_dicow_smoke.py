"""DiCoW v3.3 smoke with CAM++ STNO. Isolated weights/venv; no DiariZen.

A subset diagnostic. Does not modify v5_post_block or r2g4_runtime.
Does not claim Dataset B or full-A CER/RR.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np

R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
TSASR = R2 / "diagnostics" / "R2G3_tsasr_smoke_20260828"
OUT = R2 / "diagnostics" / "R2G3_dicow_smoke_20260828"
PRED = R2 / "diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
MODEL_DIR = Path(r"D:/XH-202615_external_models/DiCoW_v3_3")
TAU = 0.36
WINDOW_S = 0.75
HOP_S = 0.25
STNO_HZ = 50
ENERGY_FLOOR = 0.0015
DOMAIN_MIN = 0.55
DOMAIN_GAIN = 0.05
CHARS_PER_FA = 40
MIN_DELTA = 30
WATCH_FA_MAX = 2
WATCH_FA_HARD = 3
PROBE_N = 8
GIBBERISH_MIN = 5


def _load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[row["row_id"]] = row.get("prediction_text") or row.get("content") or ""
    return out


def prepare() -> dict:
    from src.audio import read_wav_mono

    OUT.mkdir(parents=True, exist_ok=True)
    crops = {
        json.loads(line)["row_id"]: json.loads(line)
        for line in (TSASR / "tsasr_crops.jsonl").open(encoding="utf-8")
        if line.strip()
    }
    missing_crop = 0
    rows = []
    with (TSASR / "smoke_manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            crop = crops.get(row["row_id"]) or {}
            if not crop.get("window_scores"):
                missing_crop += 1
            duration = 0.0
            try:
                audio, rate = read_wav_mono(row["command_audio"])
                duration = float(audio.size / rate) if rate else 0.0
            except Exception:  # noqa: BLE001
                duration = 0.0
            rows.append(
                {
                    "row_id": row["row_id"],
                    "split": row["split"],
                    "bucket": row["bucket"],
                    "wake_audio": row["wake_audio"],
                    "command_audio": row["command_audio"],
                    "current_text": row.get("current_text") or "",
                    "window_scores": crop.get("window_scores") or [],
                    "n_windows": crop.get("n_windows") or 0,
                    "duration_s": duration,
                }
            )
    with (OUT / "smoke_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_DICOW_SMOKE_PREPARE",
        "status": "LISTS_WRITTEN",
        "b_clean_claim": False,
        "n_total": len(rows),
        "missing_crop_scores": missing_crop,
        "model": "BUT-FIT/DiCoW_v3_3",
        "diarizen": False,
        "stno": "energy_gate + CAM++_window>=0.36 as target, else non-target",
        "note": "CPU lists only. Reuses step-1 window scores. Not CER/RR.",
    }
    (OUT / "PREPARE_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def _energy_50hz(audio: np.ndarray, rate: int, n_frames: int) -> np.ndarray:
    hop = max(1, int(round(rate / STNO_HZ)))
    frame = max(hop, int(round(0.025 * rate)))
    energy = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        start = i * hop
        chunk = audio[start : start + frame]
        if chunk.size == 0:
            continue
        energy[i] = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
    floor = float(np.percentile(energy, 20)) if energy.size else 0.0
    thresh = max(floor * 2.5, ENERGY_FLOOR)
    return (energy >= thresh).astype(np.float32)


def _campp_50hz(scores: list[float], n_frames: int) -> np.ndarray:
    out = np.zeros(n_frames, dtype=np.float32)
    if not scores:
        return out
    for i in range(n_frames):
        t = i / STNO_HZ
        idx = int(math.floor(t / HOP_S))
        idx = min(max(idx, 0), len(scores) - 1)
        out[i] = float(scores[idx])
    return out


def build_stno(audio: np.ndarray, rate: int, scores: list[float], n_frames: int) -> np.ndarray:
    speech = _energy_50hz(audio, rate, n_frames)
    campp = _campp_50hz(scores, n_frames)
    target = speech * (campp >= TAU).astype(np.float32)
    non_target = speech * (campp < TAU).astype(np.float32)
    sil = 1.0 - speech
    overlap = np.zeros(n_frames, dtype=np.float32)
    return np.stack([sil, target, non_target, overlap], axis=0)


def _strip_whisper(text: str) -> str:
    text = re.sub(r"<\|[^>]*\|>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk / max(len(text), 1)


def infer(limit: int | None = None, probe: bool = False) -> dict:
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if not (MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(f"missing local DiCoW weights: {MODEL_DIR}")
    manifest = [json.loads(line) for line in (OUT / "smoke_manifest.jsonl").open(encoding="utf-8")]
    if probe:
        pos = [row for row in manifest if row["split"] == "positive"]
        manifest = pos[:PROBE_N]
    elif limit is not None:
        manifest = manifest[:limit]
    t0 = time.perf_counter()
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    import shutil

    mod_dir = Path.home() / ".cache/huggingface/modules/transformers_modules/DiCoW_v3_3"
    mod_dir.mkdir(parents=True, exist_ok=True)
    for src in MODEL_DIR.glob("*.py"):
        shutil.copy2(src, mod_dir / src.name)
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=True)
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            trust_remote_code=True,
            dtype=dtype,
        ).to(device)
        tokenizer = getattr(processor, "tokenizer", processor)
        if hasattr(model, "set_tokenizer"):
            model.set_tokenizer(tokenizer)
        model.eval()
    except torch.cuda.OutOfMemoryError as exc:
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_R2G3_DICOW_SMOKE_INFER",
            "decision": "STOP_DICOW",
            "reason": f"OOM_on_load: {exc}",
            "b_clean_claim": False,
        }
        (OUT / "INFER_PROGRESS.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return receipt
    load_s = time.perf_counter() - t0
    raw_path = OUT / ("dicow_probe.jsonl" if probe else "dicow_raw.jsonl")
    done = (
        {json.loads(line)["row_id"] for line in raw_path.open(encoding="utf-8") if line.strip()}
        if raw_path.is_file()
        else set()
    )
    times: list[float] = []
    gibberish = 0
    oom = 0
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
                audio, rate = sf.read(row["command_audio"], dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if rate != 16000:
                    raise ValueError(f"expected 16k wav, got {rate}")
                inputs = processor(
                    audio,
                    sampling_rate=16000,
                    return_tensors="pt",
                    truncation=False,
                )
                feats = inputs["input_features"].to(device=device, dtype=dtype)
                n_feat = int(feats.shape[-1])
                n_stno = max(1, n_feat // 2)
                stno = build_stno(audio, 16000, row.get("window_scores") or [], n_stno)
                stno_t = torch.from_numpy(stno).unsqueeze(0).to(device=device, dtype=dtype)
                if stno_t.shape[-1] < n_stno:
                    stno_t = torch.nn.functional.pad(stno_t, (0, n_stno - stno_t.shape[-1]))
                    stno_t[0, 0, stno.shape[-1] :] = 1.0
                elif stno_t.shape[-1] > n_stno:
                    stno_t = stno_t[:, :, :n_stno]
                attn = torch.ones(1, n_feat, dtype=torch.bool, device=device)
                prompt = None
                if hasattr(processor, "get_decoder_prompt_ids"):
                    prompt = processor.get_decoder_prompt_ids(language="zh", task="transcribe")
                with torch.inference_mode():
                    tokens = model.generate(
                        input_features=feats,
                        attention_mask=attn,
                        stno_mask=stno_t,
                        forced_decoder_ids=prompt,
                        max_new_tokens=64,
                        num_beams=1,
                        do_sample=False,
                    )
                if isinstance(tokens, dict):
                    tokens = tokens.get("sequences") or tokens.get("tokens")
                text = processor.batch_decode(tokens, skip_special_tokens=True)[0]
                text = _strip_whisper(text)
                record["dicow_text"] = text
                record["cjk_ratio"] = _cjk_ratio(text)
                record["stno_target_frames"] = int(stno[1].sum())
                record["stno_nontarget_frames"] = int(stno[2].sum())
                if text and record["cjk_ratio"] < 0.2:
                    gibberish += 1
                    record["looks_gibberish"] = True
                else:
                    record["looks_gibberish"] = False
            except torch.cuda.OutOfMemoryError as exc:
                oom += 1
                record["status"] = "oom"
                record["error"] = str(exc)
                torch.cuda.empty_cache()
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
            if probe and gibberish >= GIBBERISH_MIN:
                break
            if oom >= 2:
                break
    decision = "CONTINUE"
    reason = ""
    if oom:
        decision = "STOP_DICOW"
        reason = f"OOM_n={oom}"
    elif probe and gibberish >= GIBBERISH_MIN:
        decision = "STOP_DICOW"
        reason = f"chinese_gibberish_{gibberish}_of_probe"
    summary = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_DICOW_SMOKE_INFER",
        "probe": probe,
        "load_seconds": load_s,
        "n_attempted": len(manifest),
        "median_seconds": float(np.median(times)) if times else None,
        "gibberish_n": gibberish,
        "oom_n": oom,
        "decision": decision,
        "reason": reason,
        "diarizen": False,
        "b_clean_claim": False,
        "official_efficiency_batch": 1,
        "model_dir": str(MODEL_DIR),
    }
    name = "PROBE_RECEIPT.json" if probe else "INFER_PROGRESS.json"
    (OUT / name).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def eval_smoke() -> dict:
    from src.domain_grammar import score_domain_command
    from src.metrics import cer_counts
    from tools.r2g3_gray_firered_replay import G3_ROWS, _load_rows, is_junk_track_text, nonempty

    def cover(text: str) -> bool:
        if not nonempty(text) or is_junk_track_text(text):
            return False
        return float(score_domain_command(text).score) >= DOMAIN_MIN

    g3 = _load_rows(G3_ROWS)
    pred = _load_pred(PRED)
    rows = [json.loads(line) for line in (OUT / "dicow_raw.jsonl").open(encoding="utf-8") if line.strip()]
    for row in rows:
        text = row.get("dicow_text") or ""
        row["cover"] = cover(text) and not row.get("looks_gibberish")
        cur = row.get("current_text") or ""
        row["replace_secondary"] = bool(
            row["cover"]
            and (
                is_junk_track_text(cur)
                or not nonempty(cur)
                or float(score_domain_command(text).score)
                >= float(score_domain_command(cur).score) + DOMAIN_GAIN
            )
        )

    def score(flag: str) -> dict:
        pos = [row for row in rows if row.get("split") == "positive" and row.get("status") == "ok"]
        neg = [row for row in rows if row.get("split") == "negative" and row.get("status") == "ok"]
        cover_n = sum(1 for row in pos if row.get(flag))
        base_err = new_err = improved = 0
        for row in pos:
            current = pred.get(row["row_id"], "")
            ref = g3[row["row_id"]]["reference_text"]
            e0, _ = cer_counts(ref, current)
            hyp = row.get("dicow_text") or "" if row.get(flag) else current
            e1, _ = cer_counts(ref, hyp)
            base_err += e0
            new_err += e1
            improved += int(e1 < e0)
        fa_w = sum(1 for row in neg if row.get(flag) and nonempty(row.get("dicow_text") or ""))
        delta = base_err - new_err
        go = fa_w <= WATCH_FA_MAX and delta >= max(MIN_DELTA, CHARS_PER_FA * fa_w)
        stop_reasons = []
        if fa_w >= WATCH_FA_HARD:
            stop_reasons.append(f"FA_w={fa_w}>={WATCH_FA_HARD}")
        if delta < CHARS_PER_FA * fa_w:
            stop_reasons.append(f"delta={delta}<{CHARS_PER_FA}*{fa_w}")
        if delta < MIN_DELTA:
            stop_reasons.append(f"delta={delta}<{MIN_DELTA}")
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

    primary = score("cover")
    secondary = score("replace_secondary")
    errors = [row["row_id"] for row in rows if row.get("status") != "ok"]
    gib = sum(1 for row in rows if row.get("looks_gibberish"))
    decision = "CONTINUE" if primary["go"] else "STOP_DICOW"
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_DICOW_SMOKE_EVAL",
        "evidence_class": "A_SUBSET_SMOKE_NOT_FULL_A_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "diarizen": False,
        "primary": primary,
        "secondary_junk_empty_or_domain_gain": secondary,
        "infer_errors": errors,
        "gibberish_n": gib,
        "decision": decision,
        "stop_reasons": primary["stop_reasons"] if decision.startswith("STOP") else [],
    }
    (OUT / "EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(), ensure_ascii=False, indent=2))
    if args.infer or args.probe:
        print(json.dumps(infer(limit=args.limit, probe=args.probe), ensure_ascii=False, indent=2))
    if args.eval:
        print(json.dumps(eval_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
