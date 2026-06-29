from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .audio import analyze_audio_quality
from .audio import read_wav_mono
from .post_asr_router import to_float


@dataclass(frozen=True)
class AcousticFeatures:
    duration_s: float
    rms: float
    peak: float
    speech_ratio: float
    snr_db: float
    spectral_centroid_mean_hz: float
    spectral_flatness_mean: float
    zero_crossing_rate_mean: float
    f0_median_hz: float
    f0_std_hz: float
    f0_voiced_ratio: float
    hnr_mean_db: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract lightweight acoustic features for A-set audit samples."
    )
    parser.add_argument("--input", default="outputs/listen_review_samples.csv")
    parser.add_argument("--extra-input", action="append", default=None)
    parser.add_argument("--output", default="outputs/acoustic_features_listen_review.csv")
    parser.add_argument("--summary", default="docs/a_set_acoustic_feature_probe_results.md")
    parser.add_argument("--summary-json", default="outputs/acoustic_features_listen_review_summary.json")
    parser.add_argument("--manifest-csv", default="")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum rows; 0 means all input rows.")
    parser.add_argument("--frame-ms", type=float, default=40.0)
    parser.add_argument("--hop-ms", type=float, default=20.0)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_path(value: str | Path) -> str:
    return Path(str(value).replace("\\", "/")).as_posix()


def read_manifest(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    manifest_path = Path(path)
    if not manifest_path.exists():
        return {}
    mapping: dict[str, str] = {}
    for row in read_csv(manifest_path):
        cmd_audio = row.get("cmd_audio") or row.get("id") or ""
        kws_audio = row.get("kws_audio") or row.get("kws_audio_path") or ""
        if cmd_audio and kws_audio:
            mapping[norm_path(cmd_audio)] = kws_audio
    return mapping


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _frames(audio: np.ndarray, sample_rate: int, frame_ms: float, hop_ms: float) -> list[np.ndarray]:
    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    if audio.size == 0:
        return []
    if audio.size <= frame:
        padded = np.zeros(frame, dtype=np.float32)
        padded[: audio.size] = audio
        return [padded]
    return [audio[start : start + frame] for start in range(0, audio.size - frame + 1, hop)]


def _spectral_features(frames: list[np.ndarray], sample_rate: int) -> tuple[float, float, float]:
    if not frames:
        return 0.0, 0.0, 0.0
    centroids: list[float] = []
    flatness_values: list[float] = []
    zcr_values: list[float] = []
    for frame in frames:
        windowed = frame * np.hanning(frame.size).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(windowed)) + 1e-12
        freqs = np.fft.rfftfreq(frame.size, 1.0 / sample_rate)
        centroids.append(float(np.sum(freqs * spectrum) / np.sum(spectrum)))
        flatness_values.append(float(np.exp(np.mean(np.log(spectrum))) / (np.mean(spectrum) + 1e-12)))
        signs = np.signbit(frame)
        zcr_values.append(float(np.mean(signs[1:] != signs[:-1])) if frame.size > 1 else 0.0)
    return (
        float(np.mean(centroids)),
        float(np.mean(flatness_values)),
        float(np.mean(zcr_values)),
    )


def _estimate_frame_pitch(frame: np.ndarray, sample_rate: int) -> tuple[float, float]:
    centered = frame.astype(np.float32) - float(np.mean(frame))
    energy = float(np.sqrt(np.mean(np.square(centered)) + 1e-12))
    if energy < 0.003:
        return 0.0, 0.0
    min_lag = max(1, int(sample_rate / 500.0))
    max_lag = min(centered.size - 1, int(sample_rate / 50.0))
    if max_lag <= min_lag:
        return 0.0, 0.0
    corr = np.correlate(centered, centered, mode="full")[centered.size - 1 :]
    if corr[0] <= 1e-9:
        return 0.0, 0.0
    normalized = corr[min_lag : max_lag + 1] / (corr[0] + 1e-12)
    peak_index = int(np.argmax(normalized))
    peak = float(normalized[peak_index])
    if peak < 0.28:
        return 0.0, peak
    lag = min_lag + peak_index
    return float(sample_rate / lag), peak


def _pitch_features(frames: list[np.ndarray], sample_rate: int) -> tuple[float, float, float, float]:
    if not frames:
        return 0.0, 0.0, 0.0, 0.0
    f0_values: list[float] = []
    hnr_values: list[float] = []
    for frame in frames:
        f0, peak = _estimate_frame_pitch(frame, sample_rate)
        if f0 <= 0.0:
            continue
        f0_values.append(f0)
        hnr_values.append(float(10.0 * np.log10((peak + 1e-6) / max(1e-6, 1.0 - peak))))
    if not f0_values:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(np.median(f0_values)),
        float(np.std(f0_values)),
        float(len(f0_values) / len(frames)),
        float(np.mean(hnr_values)) if hnr_values else 0.0,
    )


def extract_features(path: str | Path, frame_ms: float = 40.0, hop_ms: float = 20.0) -> AcousticFeatures:
    audio, sample_rate = read_wav_mono(path)
    quality = analyze_audio_quality(path)
    frames = _frames(audio, sample_rate, frame_ms, hop_ms)
    centroid, flatness, zcr = _spectral_features(frames, sample_rate)
    f0_median, f0_std, f0_voiced_ratio, hnr = _pitch_features(frames, sample_rate)
    return AcousticFeatures(
        duration_s=quality.duration_s,
        rms=quality.rms,
        peak=quality.peak,
        speech_ratio=quality.speech_ratio,
        snr_db=quality.snr_db,
        spectral_centroid_mean_hz=centroid,
        spectral_flatness_mean=flatness,
        zero_crossing_rate_mean=zcr,
        f0_median_hz=f0_median,
        f0_std_hz=f0_std,
        f0_voiced_ratio=f0_voiced_ratio,
        hnr_mean_db=hnr,
    )


def f0_similarity(cmd_f0: float, kws_f0: float) -> float:
    if cmd_f0 <= 0.0 or kws_f0 <= 0.0:
        return 0.0
    semitone_gap = abs(12.0 * np.log2((cmd_f0 + 1e-6) / (kws_f0 + 1e-6)))
    return float(max(0.0, 1.0 - semitone_gap / 12.0))


def hnr_similarity(cmd_hnr: float, kws_hnr: float) -> float:
    if cmd_hnr == 0.0 and kws_hnr == 0.0:
        return 0.0
    return float(max(0.0, 1.0 - abs(cmd_hnr - kws_hnr) / 30.0))


def noise_floor_flag(features: AcousticFeatures) -> bool:
    return (
        features.snr_db < 6.0
        or features.spectral_flatness_mean > 0.45
        or (features.speech_ratio < 0.18 and features.duration_s > 0.4)
    )


def prefixed(prefix: str, features: AcousticFeatures) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in asdict(features).items()}


def resolve_audio_paths(row: dict[str, str], manifest: dict[str, str]) -> tuple[str, str]:
    audio_path = row.get("audio_path") or ""
    if not audio_path:
        candidate_id = row.get("id") or ""
        if candidate_id and Path(candidate_id).exists():
            audio_path = candidate_id
    kws_audio_path = row.get("kws_audio_path") or ""
    if not kws_audio_path and audio_path:
        kws_audio_path = manifest.get(norm_path(audio_path), "")
    return audio_path, kws_audio_path


def process_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    cache: dict[str, AcousticFeatures] = {}
    output: list[dict[str, Any]] = []
    selected = rows[: args.limit] if args.limit and args.limit > 0 else rows
    manifest = read_manifest(args.manifest_csv)
    for row in selected:
        audio_path, kws_audio_path = resolve_audio_paths(row, manifest)
        if not audio_path:
            continue
        try:
            if audio_path not in cache:
                cache[audio_path] = extract_features(audio_path, args.frame_ms, args.hop_ms)
            cmd_features = cache[audio_path]
            if kws_audio_path:
                if kws_audio_path not in cache:
                    cache[kws_audio_path] = extract_features(kws_audio_path, args.frame_ms, args.hop_ms)
                kws_features = cache[kws_audio_path]
            else:
                kws_features = AcousticFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            merged = dict(row)
            merged["audio_path"] = audio_path
            merged["kws_audio_path"] = kws_audio_path
            merged.update(prefixed("cmd", cmd_features))
            merged.update(prefixed("kws", kws_features))
            merged["f0_similarity"] = f"{f0_similarity(cmd_features.f0_median_hz, kws_features.f0_median_hz):.6f}"
            merged["hnr_similarity"] = f"{hnr_similarity(cmd_features.hnr_mean_db, kws_features.hnr_mean_db):.6f}"
            merged["noise_floor_flag"] = "True" if noise_floor_flag(cmd_features) else "False"
            merged["acoustic_error"] = ""
            output.append(merged)
        except Exception as exc:  # noqa: BLE001 - audit output should keep going and record failed files.
            merged = dict(row)
            merged["f0_similarity"] = ""
            merged["hnr_similarity"] = ""
            merged["noise_floor_flag"] = ""
            merged["acoustic_error"] = f"{type(exc).__name__}: {exc}"
            output.append(merged)
    return output


def mean_float(rows: list[dict[str, Any]], key: str) -> float:
    values = [to_float(row.get(key), default=float("nan")) for row in rows]
    clean = [value for value in values if not np.isnan(value)]
    return float(np.mean(clean)) if clean else 0.0


def grouped_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key) or "")
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def render_summary(path: str | Path, rows: list[dict[str, Any]], output_csv: str, summary_json: str) -> dict[str, Any]:
    noise_rows = [row for row in rows if row.get("noise_floor_flag") == "True"]
    errors = [row for row in rows if row.get("acoustic_error")]
    split_counts = grouped_counts(rows, "split")
    type_counts = grouped_counts(rows, "error_type")
    summary = {
        "rows": len(rows),
        "noise_floor_flag_rows": len(noise_rows),
        "acoustic_error_rows": len(errors),
        "split_counts": split_counts,
        "error_type_counts": type_counts,
        "mean_f0_similarity": mean_float(rows, "f0_similarity"),
        "mean_hnr_similarity": mean_float(rows, "hnr_similarity"),
        "mean_cmd_snr_db": mean_float(rows, "cmd_snr_db"),
        "mean_cmd_spectral_flatness": mean_float(rows, "cmd_spectral_flatness_mean"),
        "output_csv": output_csv,
        "summary_json": summary_json,
    }
    lines: list[str] = []
    lines.append("# XH-202615 A 集声学特征 Probe 结果")
    lines.append("")
    lines.append("本文档由 `python -m src.acoustic_features` 基于错误审计样本生成，只用于离线分析；没有接入默认推理链路，也没有改变 V5 post-block 阈值。")
    lines.append("")
    lines.append("## 1. 输入与输出")
    lines.append("")
    lines.append(f"- 输入样本数：`{len(rows)}`")
    lines.append(f"- 特征 CSV：`{output_csv}`")
    lines.append(f"- 摘要 JSON：`{summary_json}`")
    lines.append(f"- 声学读取失败：`{len(errors)}`")
    lines.append("")
    lines.append("## 2. 统计摘要")
    lines.append("")
    lines.append(f"- `noise_floor_flag=True`：`{len(noise_rows)}`")
    lines.append(f"- 平均 `f0_similarity`：`{summary['mean_f0_similarity']:.6f}`")
    lines.append(f"- 平均 `hnr_similarity`：`{summary['mean_hnr_similarity']:.6f}`")
    lines.append(f"- 平均 `cmd_snr_db`：`{summary['mean_cmd_snr_db']:.6f}`")
    lines.append(f"- 平均 `cmd_spectral_flatness_mean`：`{summary['mean_cmd_spectral_flatness']:.6f}`")
    lines.append("")
    lines.append("## 3. 样本类型分布")
    lines.append("")
    lines.append("| Type | Count |")
    lines.append("| --- | ---: |")
    for key, value in type_counts.items():
        lines.append(f"| {key or '(empty)'} | {value} |")
    lines.append("")
    lines.append("## 4. 使用边界")
    lines.append("")
    lines.append("- `F0/HNR` 是轻量自相关近似值，只适合做候选特征和人工复核排序，不能直接作为最终阈值。")
    lines.append("- `noise_floor_flag` 只表示低 SNR、高谱平坦度或低 speech ratio 风险，不等价于噪音类别标签。")
    lines.append("- 下一步若训练融合判决器，必须使用交叉验证，并禁止把 `label/cer/ref_chars` 作为推理特征。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    rows = read_csv(args.input)
    for extra in args.extra_input or []:
        rows.extend(read_csv(extra))
    output_rows = process_rows(rows, args)
    write_csv(args.output, output_rows)
    summary = render_summary(args.summary, output_rows, args.output, args.summary_json)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
