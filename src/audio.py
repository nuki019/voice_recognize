from __future__ import annotations

import contextlib
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AudioQualityFeatures:
    duration_s: float
    rms: float
    peak: float
    speech_ratio: float
    clipped_ratio: float
    snr_db: float

    @classmethod
    def empty(cls) -> "AudioQualityFeatures":
        return cls(
            duration_s=0.0,
            rms=0.0,
            peak=0.0,
            speech_ratio=0.0,
            clipped_ratio=0.0,
            snr_db=0.0,
        )


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    with contextlib.closing(wave.open(str(path), "rb")) as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported by the light reader: {path}")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sample_rate


def write_wav_mono(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with contextlib.closing(wave.open(str(path), "wb")) as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def duration_seconds(path: str | Path) -> float:
    with contextlib.closing(wave.open(str(path), "rb")) as wav:
        return wav.getnframes() / float(wav.getframerate())


def rms_energy(path: str | Path) -> float:
    audio, _ = read_wav_mono(path)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def _frame_rms(audio: np.ndarray, sample_rate: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if audio.size <= frame:
        return np.array([float(np.sqrt(np.mean(np.square(audio)) + 1e-12))], dtype=np.float32)

    values: list[float] = []
    for start in range(0, audio.size - frame + 1, hop):
        chunk = audio[start : start + frame]
        values.append(float(np.sqrt(np.mean(np.square(chunk)) + 1e-12)))
    return np.asarray(values, dtype=np.float32)


def analyze_audio_quality(path: str | Path) -> AudioQualityFeatures:
    audio, sample_rate = read_wav_mono(path)
    if audio.size == 0 or sample_rate <= 0:
        return AudioQualityFeatures.empty()

    abs_audio = np.abs(audio)
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    peak = float(abs_audio.max(initial=0.0))
    duration_s = float(audio.size / sample_rate)
    clipped_ratio = float(np.mean(abs_audio >= 0.98))

    frame_rms = _frame_rms(audio, sample_rate)
    if frame_rms.size == 0:
        return AudioQualityFeatures(
            duration_s=duration_s,
            rms=rms,
            peak=peak,
            speech_ratio=0.0,
            clipped_ratio=clipped_ratio,
            snr_db=0.0,
        )

    noise_floor = float(np.percentile(frame_rms, 20))
    active_floor = float(np.percentile(frame_rms, 90))
    threshold = max(noise_floor * 2.5, rms * 0.35, 0.0015)
    speech_ratio = float(np.mean(frame_rms >= threshold))
    snr_db = float(20.0 * np.log10((active_floor + 1e-6) / (noise_floor + 1e-6)))

    return AudioQualityFeatures(
        duration_s=duration_s,
        rms=rms,
        peak=peak,
        speech_ratio=speech_ratio,
        clipped_ratio=clipped_ratio,
        snr_db=snr_db,
    )
