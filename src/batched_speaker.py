from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Protocol

import numpy as np

from .audio import read_wav_mono
from .audio import rms_energy
from .speaker import SpeakerScore


@dataclass(frozen=True)
class SpeakerPair:
    pair_id: str
    kws_audio: Path
    cmd_audio: Path


@dataclass(frozen=True)
class BatchSpeakerScore:
    pair_id: str
    score: float
    details: dict[str, Any]


class BatchSpeakerScorer(Protocol):
    def score_pairs(self, pairs: list[SpeakerPair]) -> dict[str, BatchSpeakerScore]:
        ...


def _path_key(path: Path) -> str:
    return str(path.resolve())


class LightBatchSpeakerScorer:
    """Dependency-light batched scorer matching LightSpectralVerifier semantics.

    This is a research/testing backend. It proves the batch scorer interface and
    cache behavior without requiring FunASR model dependencies.
    """

    def __init__(self, bins: int = 64) -> None:
        self.bins = bins
        self.cache: dict[str, np.ndarray] = {}
        self.last_batch_details: dict[str, Any] = {}

    def _embed_one(self, path: Path) -> np.ndarray:
        key = _path_key(path)
        if key in self.cache:
            return self.cache[key]
        audio, sample_rate = read_wav_mono(path)
        if audio.size == 0:
            emb = np.zeros(self.bins, dtype=np.float32)
        else:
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
        self.cache[key] = emb
        return emb

    def embed_many(self, paths: list[Path]) -> dict[str, np.ndarray]:
        unique_paths: list[Path] = []
        seen: set[str] = set()
        cache_hits = 0
        for path in paths:
            key = _path_key(path)
            if key in seen:
                continue
            seen.add(key)
            unique_paths.append(path)
            if key in self.cache:
                cache_hits += 1
        embeddings = {_path_key(path): self._embed_one(path) for path in unique_paths}
        self.last_batch_details = {
            "backend": "light",
            "batch_supported": True,
            "batch_fallback": "python_loop_light_backend",
            "unique_audio_count": len(unique_paths),
            "cache_hits": cache_hits,
            "cache_size": len(self.cache),
        }
        return embeddings

    def score_pairs(self, pairs: list[SpeakerPair]) -> dict[str, BatchSpeakerScore]:
        paths: list[Path] = []
        for pair in pairs:
            paths.extend([pair.kws_audio, pair.cmd_audio])
        embeddings = self.embed_many(paths)
        results: dict[str, BatchSpeakerScore] = {}
        for pair in pairs:
            kws_emb = embeddings[_path_key(pair.kws_audio)]
            cmd_emb = embeddings[_path_key(pair.cmd_audio)]
            cosine = float(np.dot(kws_emb, cmd_emb))
            energy_ratio = min(rms_energy(pair.cmd_audio) / max(rms_energy(pair.kws_audio), 1e-6), 10.0)
            results[pair.pair_id] = BatchSpeakerScore(
                pair_id=pair.pair_id,
                score=cosine,
                details={"cosine": cosine, "energy_ratio": energy_ratio, **self.last_batch_details},
            )
        return results


class FunASRBatchSpeakerScorer:
    """Research-only CAM++ batch scorer.

    It tries `AutoModel.generate(input=[...])`; if the installed FunASR backend
    does not support batch input, it falls back to sequential embedding while
    preserving the same scoring interface for delta audits.
    """

    def __init__(self, model: str = "cam++", device: str = "cuda", batch_input: bool = True) -> None:
        try:
            import torch
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError("FunASR batch speaker scorer requires torch and funasr.") from exc
        self.torch = torch
        self.model = AutoModel(
            model=model,
            device=device,
            disable_update=True,
            disable_pbar=True,
            log_level="ERROR",
        )
        self.batch_input = batch_input
        self.cache: dict[str, Any] = {}
        self.last_batch_details: dict[str, Any] = {}

    def _parse_embedding(self, output: Any, path: Path) -> Any:
        if not output or "spk_embedding" not in output:
            raise RuntimeError(f"Speaker model did not return spk_embedding for {path}")
        emb = output["spk_embedding"].detach().float().squeeze(0)
        emb = emb / self.torch.clamp(self.torch.linalg.norm(emb), min=1e-8)
        return emb

    def _embed_one(self, path: Path) -> Any:
        key = _path_key(path)
        if key in self.cache:
            return self.cache[key]
        output = self.model.generate(input=str(path), disable_pbar=True)
        if not output:
            raise RuntimeError(f"Speaker model returned empty output for {path}")
        emb = self._parse_embedding(output[0], path)
        self.cache[key] = emb
        return emb

    def embed_many(self, paths: list[Path]) -> dict[str, Any]:
        unique_paths: list[Path] = []
        seen: set[str] = set()
        cache_hits = 0
        for path in paths:
            key = _path_key(path)
            if key in seen:
                continue
            seen.add(key)
            unique_paths.append(path)
            if key in self.cache:
                cache_hits += 1

        batch_supported = False
        batch_fallback = "sequential"
        missing = [path for path in unique_paths if _path_key(path) not in self.cache]
        if self.batch_input and missing:
            try:
                output = self.model.generate(input=[str(path) for path in missing], disable_pbar=True)
                if not isinstance(output, list) or len(output) != len(missing):
                    raise RuntimeError(
                        "Batch output length mismatch: "
                        f"expected {len(missing)}, got {len(output) if isinstance(output, list) else type(output)}"
                    )
                for path, item in zip(missing, output, strict=False):
                    self.cache[_path_key(path)] = self._parse_embedding(item, path)
                batch_supported = True
                batch_fallback = "none"
            except Exception as exc:
                batch_fallback = f"sequential_after_batch_error:{type(exc).__name__}"

        for path in unique_paths:
            self._embed_one(path)

        self.last_batch_details = {
            "backend": "funasr_campp",
            "batch_supported": batch_supported,
            "batch_fallback": batch_fallback,
            "unique_audio_count": len(unique_paths),
            "cache_hits": cache_hits,
            "cache_size": len(self.cache),
        }
        return {_path_key(path): self.cache[_path_key(path)] for path in unique_paths}

    def score_pairs(self, pairs: list[SpeakerPair]) -> dict[str, BatchSpeakerScore]:
        paths: list[Path] = []
        for pair in pairs:
            paths.extend([pair.kws_audio, pair.cmd_audio])
        embeddings = self.embed_many(paths)
        results: dict[str, BatchSpeakerScore] = {}
        for pair in pairs:
            kws_emb = embeddings[_path_key(pair.kws_audio)]
            cmd_emb = embeddings[_path_key(pair.cmd_audio)]
            cosine = float(self.torch.dot(kws_emb, cmd_emb).detach().cpu().item())
            results[pair.pair_id] = BatchSpeakerScore(
                pair_id=pair.pair_id,
                score=cosine,
                details={"cosine": cosine, **self.last_batch_details},
            )
        return results


def build_batch_speaker_scorer(name: str, device: str = "cuda") -> BatchSpeakerScorer:
    normalized = name.lower()
    if normalized in {"light", "spectral"}:
        return LightBatchSpeakerScorer()
    if normalized in {"funasr_campp", "cam++", "campp"}:
        return FunASRBatchSpeakerScorer(model="cam++", device=device)
    raise ValueError(f"Unknown batch speaker scorer: {name}")


def to_speaker_score(batch_score: BatchSpeakerScore) -> SpeakerScore:
    numeric_details = {
        key: float(value)
        for key, value in batch_score.details.items()
        if isinstance(value, (int, float)) and key != "score"
    }
    return SpeakerScore(score=batch_score.score, details=numeric_details)
