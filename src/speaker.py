from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import read_wav_mono, rms_energy


@dataclass
class SpeakerScore:
    score: float
    details: dict[str, float]


class SpeakerVerifier(Protocol):
    def score(self, kws_audio: Path, cmd_audio: Path) -> SpeakerScore:
        ...


class NoopSpeakerVerifier:
    def score(self, kws_audio: Path, cmd_audio: Path) -> SpeakerScore:
        return SpeakerScore(score=1.0, details={"backend": 0.0})


class LightSpectralVerifier:
    """A tiny dependency-light baseline, useful before installing a real speaker model.

    This is not a strong speaker recognizer. It gives a deterministic score for threshold
    plumbing and should be replaced by CAM++/WeSpeaker for competitive runs.
    """

    def __init__(self, bins: int = 64) -> None:
        self.bins = bins

    def _embed(self, path: Path) -> np.ndarray:
        audio, sample_rate = read_wav_mono(path)
        if audio.size == 0:
            return np.zeros(self.bins, dtype=np.float32)
        max_len = min(audio.size, sample_rate * 4)
        audio = audio[:max_len]
        audio = audio - float(audio.mean())
        spec = np.abs(np.fft.rfft(audio))
        spec = np.log1p(spec)
        chunks = np.array_split(spec, self.bins)
        emb = np.array([float(chunk.mean()) if chunk.size else 0.0 for chunk in chunks], dtype=np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb

    def score(self, kws_audio: Path, cmd_audio: Path) -> SpeakerScore:
        kws_emb = self._embed(kws_audio)
        cmd_emb = self._embed(cmd_audio)
        cosine = float(np.dot(kws_emb, cmd_emb))
        energy_ratio = min(rms_energy(cmd_audio) / max(rms_energy(kws_audio), 1e-6), 10.0)
        return SpeakerScore(score=cosine, details={"cosine": cosine, "energy_ratio": energy_ratio})


class FunASRSpeakerVerifier:
    def __init__(self, model: str = "cam++", device: str = "cuda") -> None:
        try:
            import torch
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "FunASR speaker backend requires torch and funasr. Install model dependencies first."
            ) from exc
        self.torch = torch
        self.model = AutoModel(
            model=model,
            device=device,
            disable_update=True,
            disable_pbar=True,
            log_level="ERROR",
        )
        self.cache: dict[str, object] = {}

    def _embedding(self, path: Path):
        key = str(path.resolve())
        if key in self.cache:
            return self.cache[key]
        output = self.model.generate(input=str(path), disable_pbar=True)
        if not output or "spk_embedding" not in output[0]:
            raise RuntimeError(f"Speaker model did not return spk_embedding for {path}")
        emb = output[0]["spk_embedding"].detach().float().squeeze(0)
        emb = emb / self.torch.clamp(self.torch.linalg.norm(emb), min=1e-8)
        self.cache[key] = emb
        return emb

    def score(self, kws_audio: Path, cmd_audio: Path) -> SpeakerScore:
        kws_emb = self._embedding(kws_audio)
        cmd_emb = self._embedding(cmd_audio)
        cosine = float(self.torch.dot(kws_emb, cmd_emb).detach().cpu().item())
        return SpeakerScore(score=cosine, details={"cosine": cosine})


def build_speaker_verifier(name: str, device: str = "cuda") -> SpeakerVerifier:
    name = name.lower()
    if name in {"none", "noop"}:
        return NoopSpeakerVerifier()
    if name in {"light", "spectral"}:
        return LightSpectralVerifier()
    if name in {"funasr_campp", "cam++", "campp"}:
        return FunASRSpeakerVerifier(model="cam++", device=device)
    if name in {"funasr_eres2netv2", "eres2netv2"}:
        return FunASRSpeakerVerifier(
            model="iic/speech_eres2netv2_sv_zh-cn_16k-common",
            device=device,
        )
    raise ValueError(f"Unknown speaker verifier: {name}")
