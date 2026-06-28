from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import analyze_audio_quality
from .audio import read_wav_mono
from .audio import write_wav_mono
from .speaker import SpeakerVerifier


@dataclass(frozen=True)
class TargetMaskFeatures:
    enabled: bool
    window_count: int
    scored_window_count: int
    target_active_ratio: float
    target_active_duration_s: float
    target_confidence_mean: float
    target_confidence_max: float
    target_confidence_top2_mean: float
    target_confidence_std: float
    target_confidence_p10: float
    target_confidence_p90: float
    non_target_speech_ratio: float
    overlap_risk: float
    target_speech_continuity: float
    low_confidence_run_s: float
    speech_ratio: float
    snr_db: float
    fallback_used: bool

    @classmethod
    def empty(cls, enabled: bool = False) -> "TargetMaskFeatures":
        return cls(
            enabled=enabled,
            window_count=0,
            scored_window_count=0,
            target_active_ratio=0.0,
            target_active_duration_s=0.0,
            target_confidence_mean=0.0,
            target_confidence_max=0.0,
            target_confidence_top2_mean=0.0,
            target_confidence_std=0.0,
            target_confidence_p10=0.0,
            target_confidence_p90=0.0,
            non_target_speech_ratio=0.0,
            overlap_risk=0.0,
            target_speech_continuity=0.0,
            low_confidence_run_s=0.0,
            speech_ratio=0.0,
            snr_db=0.0,
            fallback_used=False,
        )

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def safe_submit_id(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(":", "_")


def window_starts(audio_size: int, window: int, hop: int) -> list[int]:
    if audio_size <= 0:
        return []
    if audio_size <= window:
        return [0]
    starts = list(range(0, max(audio_size - window + 1, 1), hop))
    last_start = max(0, audio_size - window)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return sorted(set(starts))


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def _max_run_seconds(mask: np.ndarray, hop_s: float) -> float:
    best = 0
    current = 0
    for value in mask:
        if bool(value):
            current += 1
            best = max(best, current)
        else:
            current = 0
    return float(best * hop_s)


def extract_target_mask_features(
    *,
    speaker: SpeakerVerifier,
    kws_audio: Path,
    cmd_audio: Path,
    submit_id: str,
    work_dir: str | Path = "work/target_mask",
    window_s: float = 0.8,
    hop_s: float = 0.4,
    active_threshold: float = 0.28,
    low_threshold: float = 0.16,
    min_rms: float = 0.0015,
    max_windows: int = 80,
) -> TargetMaskFeatures:
    audio, sample_rate = read_wav_mono(cmd_audio)
    if audio.size == 0 or sample_rate <= 0:
        return TargetMaskFeatures.empty(enabled=True)

    window = max(1, int(window_s * sample_rate))
    hop = max(1, int(hop_s * sample_rate))
    starts = window_starts(audio.size, window, hop)
    if max_windows > 0 and len(starts) > max_windows:
        indices = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
        starts = [starts[int(index)] for index in sorted(set(indices.tolist()))]

    quality = analyze_audio_quality(cmd_audio)
    output_dir = Path(work_dir) / safe_submit_id(submit_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in output_dir.glob("target_mask_*.wav"):
        old_file.unlink(missing_ok=True)

    scores: list[float] = []
    rms_values: list[float] = []
    scored_durations: list[float] = []
    for index, start in enumerate(starts, start=1):
        end = min(audio.size, start + window)
        segment = audio[start:end]
        if segment.size == 0:
            continue
        segment_rms = _rms(segment)
        rms_values.append(segment_rms)
        if segment_rms < min_rms:
            continue
        segment_path = output_dir / f"target_mask_{index:04d}.wav"
        try:
            write_wav_mono(segment_path, segment, sample_rate)
            scores.append(float(speaker.score(kws_audio, segment_path).score))
            scored_durations.append(float(segment.size / sample_rate))
        finally:
            segment_path.unlink(missing_ok=True)

    try:
        output_dir.rmdir()
    except OSError:
        pass

    if not scores:
        return TargetMaskFeatures(
            **{
                **TargetMaskFeatures.empty(enabled=True).to_dict(),
                "window_count": len(starts),
                "speech_ratio": quality.speech_ratio,
                "snr_db": quality.snr_db,
                "fallback_used": True,
            }
        )

    score_array = np.asarray(scores, dtype=np.float32)
    active = score_array >= active_threshold
    low = score_array < low_threshold
    target_active_ratio = float(active.mean()) if active.size else 0.0
    target_active_duration_s = float(sum(duration for duration, keep in zip(scored_durations, active, strict=False) if bool(keep)))
    low_confidence_run_s = _max_run_seconds(low, hop_s)
    target_speech_continuity = 1.0 - min(low_confidence_run_s / max(float(audio.size / sample_rate), 1e-6), 1.0)
    non_target_speech_ratio = float(max(0.0, quality.speech_ratio - target_active_ratio * quality.speech_ratio))
    overlap_risk = float(max(0.0, min(1.0, non_target_speech_ratio * (1.0 + max(0.0, quality.snr_db) / 30.0))))
    sorted_scores = np.sort(score_array)[::-1]
    top2 = sorted_scores[:2]

    return TargetMaskFeatures(
        enabled=True,
        window_count=len(starts),
        scored_window_count=len(scores),
        target_active_ratio=target_active_ratio,
        target_active_duration_s=target_active_duration_s,
        target_confidence_mean=float(score_array.mean()),
        target_confidence_max=float(score_array.max()),
        target_confidence_top2_mean=float(top2.mean()) if top2.size else 0.0,
        target_confidence_std=float(score_array.std()),
        target_confidence_p10=float(np.quantile(score_array, 0.10)),
        target_confidence_p90=float(np.quantile(score_array, 0.90)),
        non_target_speech_ratio=non_target_speech_ratio,
        overlap_risk=overlap_risk,
        target_speech_continuity=target_speech_continuity,
        low_confidence_run_s=low_confidence_run_s,
        speech_ratio=quality.speech_ratio,
        snr_db=quality.snr_db,
        fallback_used=False,
    )
