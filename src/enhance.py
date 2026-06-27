from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav_mono, write_wav_mono
from .soft_segment_gate import apply_soft_segment_gate
from .speaker import SpeakerVerifier


@dataclass(frozen=True)
class EnhancementResult:
    audio_path: Path
    backend: str
    kept_segments: int
    total_segments: int
    kept_ratio: float
    max_segment_score: float | None
    mean_kept_score: float | None


class AudioEnhancer:
    def enhance(self, kws_audio: Path, cmd_audio: Path, submit_id: str) -> EnhancementResult:
        raise NotImplementedError


class NoopEnhancer(AudioEnhancer):
    def enhance(self, kws_audio: Path, cmd_audio: Path, submit_id: str) -> EnhancementResult:
        return EnhancementResult(
            audio_path=cmd_audio,
            backend="none",
            kept_segments=0,
            total_segments=0,
            kept_ratio=1.0,
            max_segment_score=None,
            mean_kept_score=None,
        )


class SegmentGateEnhancer(AudioEnhancer):
    def __init__(
        self,
        speaker: SpeakerVerifier,
        output_dir: str | Path = "outputs/segment_gate",
        threshold: float = 0.28,
        window_s: float = 1.2,
        min_rms: float = 0.002,
        pad_s: float = 0.08,
    ) -> None:
        self.speaker = speaker
        self.output_dir = Path(output_dir)
        self.threshold = threshold
        self.window_s = window_s
        self.min_rms = min_rms
        self.pad_s = pad_s

    def enhance(self, kws_audio: Path, cmd_audio: Path, submit_id: str) -> EnhancementResult:
        audio, sample_rate = read_wav_mono(cmd_audio)
        window = max(int(self.window_s * sample_rate), 1)
        min_score_samples = max(int(0.05 * sample_rate), 2)
        pad = np.zeros(max(int(self.pad_s * sample_rate), 0), dtype=np.float32)
        safe_id = submit_id.replace("/", "_").replace("\\", "_").replace(":", "_")
        work_dir = self.output_dir / safe_id
        work_dir.mkdir(parents=True, exist_ok=True)
        for old_file in work_dir.glob("seg_*.wav"):
            old_file.unlink()
        old_output = work_dir / "gated.wav"
        if old_output.exists():
            old_output.unlink()

        kept: list[np.ndarray] = []
        kept_scores: list[float] = []
        all_scores: list[float] = []
        total_segments = 0

        for start in range(0, max(audio.size, 1), window):
            segment = audio[start : start + window]
            if segment.size == 0:
                continue
            total_segments += 1
            if segment.size < min_score_samples:
                all_scores.append(-1.0)
                continue
            rms = float(np.sqrt(np.mean(np.square(segment)) + 1e-12))
            if rms < self.min_rms:
                all_scores.append(-1.0)
                continue
            segment_path = work_dir / f"seg_{total_segments:04d}.wav"
            write_wav_mono(segment_path, segment, sample_rate)
            score = self.speaker.score(kws_audio, segment_path).score
            all_scores.append(score)
            if score >= self.threshold:
                kept.append(segment)
                kept_scores.append(score)

        output_path = work_dir / "gated.wav"
        if kept:
            pieces: list[np.ndarray] = []
            for segment in kept:
                if pieces and pad.size:
                    pieces.append(pad)
                pieces.append(segment)
            output_audio = np.concatenate(pieces).astype(np.float32)
        else:
            output_audio = np.zeros(max(int(0.1 * sample_rate), 1), dtype=np.float32)
        write_wav_mono(output_path, output_audio, sample_rate)

        return EnhancementResult(
            audio_path=output_path,
            backend="segment_gate",
            kept_segments=len(kept),
            total_segments=total_segments,
            kept_ratio=(len(kept) / total_segments) if total_segments else 0.0,
            max_segment_score=max(all_scores) if all_scores else None,
            mean_kept_score=(float(np.mean(kept_scores)) if kept_scores else None),
        )


class SoftSegmentGateEnhancer(AudioEnhancer):
    def __init__(
        self,
        speaker: SpeakerVerifier,
        output_dir: str | Path = "outputs/soft_segment_gate",
        threshold: float = 0.28,
        window_s: float = 1.2,
        hop_s: float | None = None,
        min_rms: float = 0.002,
        attenuation_db: float = 9.0,
    ) -> None:
        self.speaker = speaker
        self.output_dir = Path(output_dir)
        self.threshold = threshold
        self.window_s = window_s
        self.hop_s = hop_s
        self.min_rms = min_rms
        self.attenuation_db = attenuation_db

    def enhance(self, kws_audio: Path, cmd_audio: Path, submit_id: str) -> EnhancementResult:
        result = apply_soft_segment_gate(
            speaker=self.speaker,
            kws_audio=kws_audio,
            cmd_audio=cmd_audio,
            submit_id=submit_id,
            output_dir=self.output_dir,
            threshold=self.threshold,
            window_s=self.window_s,
            hop_s=self.hop_s,
            min_rms=self.min_rms,
            attenuation_db=self.attenuation_db,
        )
        return EnhancementResult(
            audio_path=result.audio_path,
            backend="soft_segment_gate",
            kept_segments=result.kept_segments,
            total_segments=result.total_segments,
            kept_ratio=result.kept_ratio,
            max_segment_score=result.max_segment_score,
            mean_kept_score=result.mean_kept_score,
        )


def build_enhancer(
    name: str,
    speaker: SpeakerVerifier,
    output_dir: str | Path = "outputs/segment_gate",
    threshold: float = 0.28,
    window_s: float = 1.2,
    hop_s: float | None = None,
    min_rms: float = 0.002,
    pad_s: float = 0.08,
    attenuation_db: float = 9.0,
) -> AudioEnhancer:
    normalized = name.lower()
    if normalized in {"none", "noop"}:
        return NoopEnhancer()
    if normalized == "segment_gate":
        return SegmentGateEnhancer(
            speaker=speaker,
            output_dir=output_dir,
            threshold=threshold,
            window_s=window_s,
            min_rms=min_rms,
            pad_s=pad_s,
        )
    if normalized == "soft_segment_gate":
        return SoftSegmentGateEnhancer(
            speaker=speaker,
            output_dir=output_dir,
            threshold=threshold,
            window_s=window_s,
            hop_s=hop_s,
            min_rms=min_rms,
            attenuation_db=attenuation_db,
        )
    raise ValueError(f"Unknown enhancer backend: {name}")
