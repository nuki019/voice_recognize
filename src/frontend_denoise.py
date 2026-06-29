from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .audio import analyze_audio_quality
from .audio import read_wav_mono
from .audio import write_wav_mono


MODES = ["copy", "agc", "wiener", "spectral_gate", "wiener_agc", "spectral_agc"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a denoised dataset-root clone for offline ablations.")
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-data-root", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--mode", choices=MODES, default="wiener_agc")
    parser.add_argument("--apply-to", choices=["cmd", "both"], default="cmd")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report-csv", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--target-rms", type=float, default=0.045)
    parser.add_argument("--max-agc-gain", type=float, default=3.0)
    parser.add_argument("--noise-quantile", type=float, default=0.20)
    parser.add_argument("--noise-strength", type=float, default=1.0)
    parser.add_argument("--gain-floor", type=float, default=0.08)
    return parser.parse_args()


def read_jsonl_objects(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if limit is not None and len(rows) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def copy_or_transform(
    source: Path,
    target: Path,
    mode: str,
    args: argparse.Namespace,
    transform: bool,
) -> dict[str, Any]:
    before = analyze_audio_quality(source)
    if not transform or mode == "copy":
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    else:
        audio, sample_rate = read_wav_mono(source)
        processed = apply_denoise(audio, sample_rate, mode, args)
        write_wav_mono(target, processed, sample_rate)
    after = analyze_audio_quality(target)
    return {
        "source": str(source),
        "target": str(target),
        "transformed": transform and mode != "copy",
        "mode": mode if transform else "copy",
        "duration_s": before.duration_s,
        "rms_before": before.rms,
        "rms_after": after.rms,
        "snr_before": before.snr_db,
        "snr_after": after.snr_db,
        "speech_ratio_before": before.speech_ratio,
        "speech_ratio_after": after.speech_ratio,
        "peak_before": before.peak,
        "peak_after": after.peak,
    }


def apply_agc(audio: np.ndarray, target_rms: float, max_gain: float) -> np.ndarray:
    if audio.size == 0:
        return audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    if rms <= 1e-8:
        return audio.astype(np.float32)
    gain = min(max_gain, max(0.5, target_rms / rms))
    out = audio * gain
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def _frame_audio(audio: np.ndarray, frame: int, hop: int) -> tuple[np.ndarray, int]:
    if audio.size == 0:
        return np.zeros((0, frame), dtype=np.float32), 0
    pad = (frame - ((audio.size - frame) % hop)) % hop if audio.size > frame else frame - audio.size
    padded = np.pad(audio, (0, max(pad, 0)), mode="constant")
    if padded.size < frame:
        padded = np.pad(padded, (0, frame - padded.size), mode="constant")
    starts = range(0, padded.size - frame + 1, hop)
    frames = np.stack([padded[start : start + frame] for start in starts]).astype(np.float32)
    return frames, audio.size


def spectral_filter(
    audio: np.ndarray,
    sample_rate: int,
    mode: str,
    noise_quantile: float,
    noise_strength: float,
    gain_floor: float,
) -> np.ndarray:
    if audio.size == 0:
        return audio.astype(np.float32)
    frame = max(256, int(round(sample_rate * 0.032)))
    frame = 1 << int(np.ceil(np.log2(frame)))
    hop = frame // 2
    frames, original_size = _frame_audio(audio.astype(np.float32), frame, hop)
    if frames.size == 0:
        return audio.astype(np.float32)
    window = np.hanning(frame).astype(np.float32)
    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, axis=1)
    magnitude = np.abs(spectrum)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    quiet_count = max(1, int(np.ceil(len(frame_rms) * min(max(noise_quantile, 0.05), 0.80))))
    quiet_idx = np.argsort(frame_rms)[:quiet_count]
    noise_mag = np.median(magnitude[quiet_idx], axis=0)
    eps = 1e-8
    if mode == "wiener":
        power = magnitude * magnitude
        noise_power = noise_mag * noise_mag
        gain = power / (power + noise_strength * noise_power[None, :] + eps)
    else:
        gain = 1.0 - noise_strength * noise_mag[None, :] / (magnitude + eps)
    gain = np.clip(gain, gain_floor, 1.0)
    filtered = np.fft.irfft(spectrum * gain, n=frame, axis=1).astype(np.float32)

    output = np.zeros((frames.shape[0] - 1) * hop + frame, dtype=np.float32)
    denom = np.zeros_like(output)
    for index, chunk in enumerate(filtered):
        start = index * hop
        output[start : start + frame] += chunk * window
        denom[start : start + frame] += window * window
    valid = denom > 1e-8
    output[valid] /= denom[valid]
    return output[:original_size].astype(np.float32)


def apply_denoise(audio: np.ndarray, sample_rate: int, mode: str, args: argparse.Namespace) -> np.ndarray:
    out = audio.astype(np.float32)
    if mode in {"wiener", "wiener_agc"}:
        out = spectral_filter(
            out,
            sample_rate,
            mode="wiener",
            noise_quantile=args.noise_quantile,
            noise_strength=args.noise_strength,
            gain_floor=args.gain_floor,
        )
    elif mode in {"spectral_gate", "spectral_agc"}:
        out = spectral_filter(
            out,
            sample_rate,
            mode="spectral_gate",
            noise_quantile=args.noise_quantile,
            noise_strength=args.noise_strength,
            gain_floor=args.gain_floor,
        )
    if mode in {"agc", "wiener_agc", "spectral_agc"}:
        out = apply_agc(out, args.target_rms, args.max_agc_gain)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_data_root = Path(args.output_data_root)
    rows = read_jsonl_objects(args.input_jsonl, limit=args.limit)
    report_rows: list[dict[str, Any]] = []
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for obj in rows:
            kws_rel = Path(obj["唤醒音频"])
            cmd_rel = Path(obj["识别音频"])
            for rel, kind in [(kws_rel, "kws"), (cmd_rel, "cmd")]:
                source = data_root / rel
                target = output_data_root / rel
                transform = kind == "cmd" or args.apply_to == "both"
                item = copy_or_transform(source, target, args.mode, args, transform=transform)
                item["id"] = Path(obj["识别音频"]).as_posix()
                item["audio_kind"] = kind
                report_rows.append(item)
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    if args.report_csv:
        report_path = Path(args.report_csv)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8-sig", newline="") as f:
            fieldnames = list(report_rows[0].keys()) if report_rows else []
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report_rows)
    cmd_rows = [row for row in report_rows if row.get("audio_kind") == "cmd"]
    summary = {
        "schema_version": 1,
        "mode": args.mode,
        "apply_to": args.apply_to,
        "input_jsonl": args.input_jsonl,
        "output_jsonl": args.output_jsonl,
        "output_data_root": args.output_data_root,
        "rows": len(rows),
        "audio_files": len(report_rows),
        "cmd_mean_rms_before": mean([float(row["rms_before"]) for row in cmd_rows]),
        "cmd_mean_rms_after": mean([float(row["rms_after"]) for row in cmd_rows]),
        "cmd_mean_snr_before": mean([float(row["snr_before"]) for row in cmd_rows]),
        "cmd_mean_snr_after": mean([float(row["snr_after"]) for row in cmd_rows]),
        "cmd_mean_speech_ratio_before": mean([float(row["speech_ratio_before"]) for row in cmd_rows]),
        "cmd_mean_speech_ratio_after": mean([float(row["speech_ratio_after"]) for row in cmd_rows]),
        "report_csv": args.report_csv,
        "notes": [
            "This command only prepares denoised audio for offline ablation.",
            "Run run_final.ps1 on the generated data root/jsonl to measure CER/RR.",
            "Do not enable denoise by default unless paired Full A and stress tests pass.",
        ],
    }
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
