from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav_mono
from .audio import write_wav_mono
from .speaker import SpeakerVerifier


@dataclass(frozen=True)
class SoftGateResult:
    audio_path: Path
    kept_segments: int
    total_segments: int
    kept_ratio: float
    max_segment_score: float | None
    mean_kept_score: float | None


def _safe_submit_id(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(":", "_")


def _window_starts(audio_size: int, window: int, hop: int) -> list[int]:
    if audio_size <= 0:
        return []
    starts = list(range(0, audio_size, hop))
    last_start = max(0, audio_size - window)
    if starts[-1] != last_start:
        starts.append(last_start)
    return sorted(set(starts))


def apply_soft_segment_gate(
    *,
    speaker: SpeakerVerifier,
    kws_audio: Path,
    cmd_audio: Path,
    submit_id: str,
    output_dir: str | Path,
    threshold: float = 0.28,
    window_s: float = 1.2,
    hop_s: float | None = None,
    min_rms: float = 0.002,
    attenuation_db: float = 9.0,
) -> SoftGateResult:
    audio, sample_rate = read_wav_mono(cmd_audio)
    safe_id = _safe_submit_id(submit_id)
    work_dir = Path(output_dir) / safe_id
    work_dir.mkdir(parents=True, exist_ok=True)
    for old_file in work_dir.glob("soft_seg_*.wav"):
        old_file.unlink()

    output_path = work_dir / "soft_gated.wav"
    if audio.size == 0 or sample_rate <= 0:
        write_wav_mono(output_path, np.zeros(1, dtype=np.float32), max(sample_rate, 16000))
        return SoftGateResult(output_path, 0, 0, 0.0, None, None)

    window = max(int(window_s * sample_rate), 1)
    hop = max(int((hop_s if hop_s is not None else window_s / 2.0) * sample_rate), 1)
    min_score_samples = max(int(0.05 * sample_rate), 2)
    floor_gain = float(10.0 ** (-abs(attenuation_db) / 20.0))
    starts = _window_starts(audio.size, window, hop)

    gain_sum = np.zeros(audio.size, dtype=np.float32)
    weight_sum = np.zeros(audio.size, dtype=np.float32)
    all_scores: list[float] = []
    kept_scores: list[float] = []

    for index, start in enumerate(starts, start=1):
        end = min(audio.size, start + window)
        segment = audio[start:end]
        if segment.size == 0:
            continue
        score = -1.0
        if segment.size >= min_score_samples:
            rms = float(np.sqrt(np.mean(np.square(segment)) + 1e-12))
            if rms >= min_rms:
                segment_path = work_dir / f"soft_seg_{index:04d}.wav"
                try:
                    write_wav_mono(segment_path, segment, sample_rate)
                    score = speaker.score(kws_audio, segment_path).score
                finally:
                    segment_path.unlink(missing_ok=True)
        all_scores.append(score)
        gain = 1.0 if score >= threshold else floor_gain
        if score >= threshold:
            kept_scores.append(score)

        length = max(end - start, 1)
        if length == 1:
            window_weight = np.ones(1, dtype=np.float32)
        else:
            window_weight = np.hanning(length).astype(np.float32)
            if not np.any(window_weight):
                window_weight = np.ones(length, dtype=np.float32)
        gain_sum[start:end] += float(gain) * window_weight
        weight_sum[start:end] += window_weight

    envelope = np.full(audio.size, floor_gain, dtype=np.float32)
    covered = weight_sum > 1e-8
    envelope[covered] = gain_sum[covered] / weight_sum[covered]
    output_audio = (audio * envelope).astype(np.float32)
    write_wav_mono(output_path, output_audio, sample_rate)

    return SoftGateResult(
        audio_path=output_path,
        kept_segments=len(kept_scores),
        total_segments=len(all_scores),
        kept_ratio=(len(kept_scores) / len(all_scores)) if all_scores else 0.0,
        max_segment_score=max(all_scores) if all_scores else None,
        mean_kept_score=float(np.mean(kept_scores)) if kept_scores else None,
    )
