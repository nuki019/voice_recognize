#!/usr/bin/env python3
"""Input-only R2G3 track runtime used by the official submission harness.

The research R2 runner in ``src/multitrack_semantic_r2.py`` is intentionally a
multi-stage, Dataset-A audit pipeline.  This module contains the corresponding
online boundary: one wake/command pair in, one string out.  It does not read
labels, split names, reference text, or the A-derived command lexicon.

The implementation is deliberately defensive.  Model imports are lazy, every
optional model has a local-path check, and the V5-clean engine remains available
as a per-sample fallback when separation or ASR fails.
"""

from __future__ import annotations

import hashlib
import contextlib
import gc
import io
import json
import math
import os
import random
import re
import tempfile
import time
from collections import defaultdict
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from .text_postprocess import (
        is_junk_track_text,
        maybe_raw_challenger,
        pick_max_domain,
        pick_prefer_track_firered,
        score_domain,
        should_decode,
    )
except ImportError:  # pragma: no cover
    from text_postprocess import (
        is_junk_track_text,
        maybe_raw_challenger,
        pick_max_domain,
        pick_prefer_track_firered,
        score_domain,
        should_decode,
    )


_CONTROL_RE = re.compile(r"<\|[^|>]+\|>")
_INVALID_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9%℃°。，！？、：；,.!?;\- ]")
_SPACE_RE = re.compile(r"\s+")
_DEFAULT_SAMPLE_RATE = 16000
_CHINESE_DIGITS = set("零〇一二两三四五六七八九十百千万亿0123456789")
_NEGATIONS = ("不", "别", "不要", "禁止", "无需", "不用", "未")
_OPPOSITES = (("开", "关"), ("增", "减"), ("高", "低"), ("左", "右"), ("上", "下"), ("播放", "暂停"))
_DEVICE_TERMS = (
    "空调", "灯", "窗帘", "电视", "音箱", "风扇", "地暖", "暖气", "热水器",
    "加湿器", "净化器", "扫地机", "洗衣机", "冰箱", "门锁", "门", "窗",
)
_STAGED_MODEL_DIRS = (
    "clearvoice_runtime",
    "campp",
    "eres2netv2",
    "sensevoice",
    "paraformer",
    "firered_code",
    "firered_model",
)


class RuntimeUnavailable(RuntimeError):
    """Raised when a required local model cannot be loaded."""


def _truthy(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _safe_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _normalise_device(requested: str) -> str:
    value = str(requested or "auto").strip().lower()
    # ``auto`` is the package default so a one-command launch uses CUDA when
    # available and remains CPU-safe on hosts without a GPU.
    if value in {"", "auto", "default"}:
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if not value.startswith("cuda"):
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            if ":" in value:
                index = int(value.split(":", 1)[1])
                if index < torch.cuda.device_count():
                    return f"cuda:{index}"
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _load_audio(path: Path, sample_rate: int) -> np.ndarray:
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - package dependency check
        raise RuntimeUnavailable("soundfile is required") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    values, rate = sf.read(path, dtype="float32", always_2d=False)
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 2:
        values = values.mean(axis=1)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"invalid audio: {path}")
    if int(rate) != int(sample_rate):
        # The competition contract is 16 kHz.  Resampling here is a bounded
        # compatibility fallback for organizer fixtures with a different rate.
        try:
            import librosa

            values = librosa.resample(values, orig_sr=int(rate), target_sr=int(sample_rate))
        except Exception as exc:
            raise ValueError(f"audio rate {rate} is not {sample_rate}: {path}") from exc
    return np.asarray(values, dtype=np.float32)


def _require_local_model_payload(path: Path, label: str) -> None:
    if not path.exists():
        raise RuntimeUnavailable(f"{label} path does not exist: {path}")
    if path.is_dir() and not any(item.is_file() for item in path.rglob("*")):
        raise RuntimeUnavailable(f"{label} directory has no local model files: {path}")


def _resolve_model_root(requested: str | Path, fallback: str | Path | None = None) -> Path:
    """Resolve a package root from either a directory or a nested weight file."""

    value = Path(str(requested)).expanduser()
    if value.is_dir():
        return value.resolve()
    start = value.parent if value.suffix or value.is_file() else value
    candidates = [start, *start.parents]
    for candidate in candidates:
        if all((candidate / name).is_dir() for name in _STAGED_MODEL_DIRS):
            return candidate.resolve()
    if fallback:
        fallback_path = Path(str(fallback)).expanduser()
        if fallback_path.is_dir():
            return fallback_path.resolve()
    return start.resolve()


def _window_starts(length: int, window: int, hop: int) -> list[int]:
    if length <= 0:
        return [0]
    if length <= window:
        return [0]
    values = list(range(0, max(1, length - window + 1), hop))
    last = length - window
    if values[-1] != last:
        values.append(last)
    return values


def _pad_window(values: np.ndarray, start: int, window: int) -> np.ndarray:
    chunk = np.asarray(values[start : start + window], dtype=np.float32)
    if len(chunk) < window:
        chunk = np.pad(chunk, (0, window - len(chunk)))
    return chunk


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-8 else -1.0


def _normalise_embedding(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    array = np.asarray(value, dtype=np.float32).squeeze()
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise RuntimeUnavailable("speaker model returned an invalid embedding")
    norm = float(np.linalg.norm(array))
    if norm <= 1e-8:
        raise RuntimeUnavailable("speaker model returned a zero embedding")
    return (array / norm).astype(np.float32)


def _parse_asr_output(value: Any) -> str:
    if isinstance(value, Mapping):
        for key in ("text", "sentence_info", "content", "result"):
            if key in value:
                return _parse_asr_output(value[key])
        return ""
    if isinstance(value, (list, tuple)):
        return _parse_asr_output(value[0]) if value else ""
    return "" if value is None else str(value)


def clean_text(value: Any) -> str:
    """Prediction-only text guard; no reference-derived correction is used."""

    text = _CONTROL_RE.sub("", str(value or ""))
    text = _SPACE_RE.sub("", text).strip()
    if not text or _INVALID_RE.search(text):
        return ""
    normalised = text.lower()
    # Reject obvious model loops while leaving ordinary repeated words intact.
    for size in range(1, min(12, len(normalised) // 2 + 1)):
        suffix = normalised[-size:]
        if len(suffix) * 3 <= len(normalised) and normalised.endswith(suffix * 3):
            return ""
    return text[:256]


@dataclass
class RuntimeStats:
    r2_calls: int = 0
    v5_calls: int = 0
    fallback_calls: int = 0
    errors: list[str] = field(default_factory=list)


class _FunASR:
    def __init__(
        self,
        model_path: str,
        device: str,
        *,
        model_id: str | None = None,
        trust_remote_code: bool = False,
        language: str | None = None,
    ) -> None:
        path = str(Path(model_path).expanduser().resolve())
        _require_local_model_payload(Path(path), "FunASR model")
        from funasr import AutoModel
        kwargs: dict[str, Any] = {
            # Several FunASR speaker models are registered by hub ID and reject
            # an otherwise valid local directory as ``model``.  Supplying the
            # ID plus the cached directory keeps the load offline and works for
            # both old and new FunASR registries.
            "model": model_id or path,
            "model_path": path,
            "device": device,
            "disable_update": True,
            "disable_pbar": True,
            "log_level": "ERROR",
        }
        if trust_remote_code:
            kwargs["trust_remote_code"] = True
        self.model = AutoModel(**kwargs)
        self.language = language

    def transcribe(self, path: Path) -> str:
        kwargs: dict[str, Any] = {"disable_pbar": True}
        if self.language:
            kwargs["language"] = self.language
        return _parse_asr_output(self.model.generate(input=str(path), **kwargs))

    def embedding(self, path: Path) -> np.ndarray:
        return self.embedding_many([path])[0]

    def embedding_many(self, paths: Sequence[Path]) -> list[np.ndarray]:
        if not paths:
            return []
        output: Any = None
        batch_error: BaseException | None = None
        try:
            output = self.model.generate(input=[str(path) for path in paths], disable_pbar=True)
        except Exception as exc:
            # Older FunASR speaker wrappers reject a one-element list before
            # returning a value.  Fall through to the single-file API below.
            batch_error = exc
        if isinstance(output, Mapping):
            output = [output]
        if not isinstance(output, (list, tuple)) or len(output) != len(paths):
            # Older FunASR releases accept only one path.  Keep a bounded,
            # deterministic compatibility fallback rather than changing the
            # prediction contract.
            if len(paths) == 1 and isinstance(output, (list, tuple)) and output:
                output = [output[0]]
            else:
                values: list[np.ndarray] = []
                for path in paths:
                    single = self.model.generate(input=str(path), disable_pbar=True)
                    if isinstance(single, Mapping):
                        single = [single]
                    if not isinstance(single, (list, tuple)) or not single:
                        detail = f"; batch_error={type(batch_error).__name__}: {batch_error}" if batch_error else ""
                        raise RuntimeUnavailable(f"speaker model returned no embedding: {path}{detail}")
                    values.append(self._embedding_item(single[0], path))
                return values
        return [self._embedding_item(item, path) for item, path in zip(output, paths, strict=True)]

    @staticmethod
    def _embedding_item(item: Any, path: Path) -> np.ndarray:
        if not isinstance(item, Mapping) or "spk_embedding" not in item:
            raise RuntimeUnavailable(f"speaker model returned no spk_embedding: {path}")
        return _normalise_embedding(item["spk_embedding"])


class _FireRed:
    def __init__(self, code_root: str, model_root: str, decode: Mapping[str, Any], device: str) -> None:
        code = Path(code_root).expanduser().resolve()
        root = Path(model_root).expanduser().resolve()
        _require_local_model_payload(code, "FireRed code")
        _require_local_model_payload(root, "FireRed model")
        package_root = code / "fireredasr2s"
        if package_root.is_dir() and str(package_root) not in os.sys.path:
            os.sys.path.insert(0, str(package_root))
        from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

        options = dict(decode)
        options["use_gpu"] = device.startswith("cuda")
        options["use_half"] = bool(device.startswith("cuda") and options.get("use_half", True))
        self.model = FireRedAsr2.from_pretrained("aed", str(root), FireRedAsr2Config(**options))

    def transcribe(self, path: Path) -> str:
        output = self.model.transcribe(["submission"], [str(path)])
        return _parse_asr_output(output)


class _Separator:
    def __init__(self, runtime_dir: str, device: str) -> None:
        runtime = Path(runtime_dir).expanduser().resolve()
        if not runtime.is_dir():
            raise RuntimeUnavailable(f"ClearVoice runtime unavailable: {runtime}")
        checkpoint_dir = runtime / "checkpoints" / "MossFormer2_SS_16K"
        pointer = checkpoint_dir / "last_best_checkpoint"
        if not pointer.is_file():
            raise RuntimeUnavailable(f"ClearVoice checkpoint pointer missing: {pointer}")
        checkpoint_name = pointer.read_text(encoding="utf-8").strip().splitlines()[0] if pointer.read_text(encoding="utf-8").strip() else ""
        if not checkpoint_name or not (checkpoint_dir / checkpoint_name).is_file():
            raise RuntimeUnavailable(f"ClearVoice checkpoint target missing: {checkpoint_dir / checkpoint_name}")
        import torch

        previous = Path.cwd()
        os.chdir(runtime)
        try:
            from clearvoice import ClearVoice

            self.wrapper = ClearVoice("speech_separation", ["MossFormer2_SS_16K"])
            self.model = self.wrapper.models[0].model.eval()
        finally:
            os.chdir(previous)
        self.device = device
        # ClearVoice's YAML defaults to CUDA whenever a GPU exists.  Override
        # the wrapper's device flags so an explicit CPU request really runs
        # the same file-mode decoder on CPU instead of sending tensors to a
        # model that was moved back to host memory below.
        model_wrapper = self.wrapper.models[0]
        model_wrapper.device = torch.device(device)
        if hasattr(model_wrapper, "args"):
            model_wrapper.args.use_cuda = int(device.startswith("cuda"))
        try:
            self.model = self.model.to(device).eval()
        except Exception:
            # ClearVoice versions that manage placement internally may not
            # expose ``to``; the input tensor placement still remains valid.
            pass

    @staticmethod
    def _normalise(value: Any, batch: int, length: int) -> np.ndarray:
        if isinstance(value, (list, tuple)):
            tensors = [item.detach().float().cpu().numpy() if hasattr(item, "detach") else np.asarray(item) for item in value]
            if len(tensors) != 2:
                raise RuntimeUnavailable("separator did not return two tracks")
            array = np.stack(tensors, axis=1)
        else:
            array = np.asarray(value)
            if array.ndim == 3 and array.shape[0] == 2 and array.shape[1] == batch:
                array = array.transpose(1, 0, 2)
        array = np.asarray(array, dtype=np.float32)
        if array.ndim != 3 or array.shape[0] != batch or array.shape[1] != 2:
            raise RuntimeUnavailable(f"separator output shape drift: {array.shape}")
        array = array[:, :, :length]
        rms = np.sqrt(np.mean(array * array, axis=2, keepdims=True) + 1e-12)
        array = array * (0.05 / np.maximum(rms, 1e-8))
        peak = np.max(np.abs(array), axis=2, keepdims=True)
        array = array * np.minimum(1.0, 0.98 / np.maximum(peak, 1e-8))
        return array.astype(np.float32)

    def separate(self, chunks: np.ndarray) -> np.ndarray:
        import torch

        tensor = torch.from_numpy(np.asarray(chunks, dtype=np.float32)).to(self.device)
        with torch.inference_mode():
            value = self.model(tensor)
        return self._normalise(value, len(chunks), chunks.shape[1])

    @staticmethod
    def _fit_tracks(value: Any, length: int) -> np.ndarray:
        """Convert ClearVoice's file-mode result to the frozen [2, T] contract."""

        if isinstance(value, Mapping):
            # ClearVoice normally returns the single model payload directly;
            # accepting the named form keeps this compatible with older builds.
            if len(value) == 1:
                value = next(iter(value.values()))
            else:
                for key in ("MossFormer2_SS_16K", "output", "separation"):
                    if key in value:
                        value = value[key]
                        break
        if isinstance(value, (list, tuple)):
            tracks = [item.detach().float().cpu().numpy() if hasattr(item, "detach") else np.asarray(item) for item in value]
        else:
            array = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
            tracks = list(array) if array.ndim >= 2 else []
        if len(tracks) != 2:
            raise RuntimeUnavailable("separator file mode did not return two tracks")
        output: list[np.ndarray] = []
        for item in tracks:
            array = np.asarray(item, dtype=np.float32).squeeze()
            if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
                raise RuntimeUnavailable("separator file mode returned an invalid track")
            if array.size < length:
                array = np.pad(array, (0, length - array.size))
            output.append(array[:length])
        return np.stack(output).astype(np.float32)

    def separate_file(self, path: Path, expected_length: int) -> np.ndarray:
        """Run the same file-to-file API used by the audited R2 separation."""

        try:
            # ClearVoice's wrapper owns the input decoding, padding, and
            # post-scaling.  It is important that online inference follows
            # this path instead of calling the native model with a tensor.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                value = self.wrapper(str(path))
            return self._fit_tracks(value, expected_length)
        except Exception:
            # The direct path is retained strictly as an offline/CPU
            # compatibility fallback.  The caller records the fallback in its
            # trace and still falls back to V5 if this path also fails.
            try:
                audio = _load_audio(path, _DEFAULT_SAMPLE_RATE)
                chunk = _pad_window(audio, 0, expected_length)
                return self.separate(np.expand_dims(chunk, axis=0))[0]
            except Exception:
                raise


def _normal_text(value: Any) -> str:
    """Normalize only characters present in the official input text."""

    text = _CONTROL_RE.sub("", str(value or "")).lower()
    return "".join(char for char in text if char.isalnum() or "\u3400" <= char <= "\u9fff")


def _text_coverage(reference: Any, hypothesis: Any) -> float:
    """Edit similarity used by the frozen wake phrase coverage feature."""

    ref = _normal_text(reference)
    hyp = _normal_text(hypothesis)
    if not ref or not hyp:
        return 0.0
    previous = list(range(len(hyp) + 1))
    for left_index, left in enumerate(ref, start=1):
        current = [left_index]
        for right_index, right in enumerate(hyp, start=1):
            current.append(min(
                previous[right_index] + 1,
                current[-1] + 1,
                previous[right_index - 1] + (left != right),
            ))
        previous = current
    return max(0.0, 1.0 - previous[-1] / max(len(ref), len(hyp), 1))


def _activity_stats(audio: np.ndarray, sample_rate: int) -> tuple[float, float, float]:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        return 0.0, 0.0, 0.0
    frame = max(160, int(round(sample_rate * 0.025)))
    padded = np.pad(values, (0, (-len(values)) % frame))
    frames = padded.reshape(-1, frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    global_rms = float(np.sqrt(np.mean(values * values) + 1e-12))
    threshold = max(0.002, 0.20 * global_rms)
    active = rms >= threshold
    return float(active.mean() if active.size else 0.0), float(active.sum() * frame / sample_rate), global_rms


def _wave_cosine(left: Any, right: Any) -> float:
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    count = min(a.size, b.size)
    if count <= 0:
        return 0.0
    a = a[:count] - float(a[:count].mean())
    b = b[:count] - float(b[:count].mean())
    return abs(_cosine(a, b))


def _clean_nodes(nodes: Sequence[Mapping[str, Any]], sample_rate: int) -> list[dict[str, Any]]:
    """Apply the input-only activity and duplicate/leakage checks before linking."""

    by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for raw in nodes:
        node = dict(raw)
        fraction, seconds, energy = _activity_stats(np.asarray(node["wave"]), sample_rate)
        node["activity_fraction"] = fraction
        node["activity_seconds"] = seconds
        node["energy"] = energy
        node["raw_rms"] = energy
        node["keep"] = bool(energy >= 1e-5 and seconds >= 0.15 and fraction >= 0.08)
        node["clean_reasons"] = [] if node["keep"] else ["insufficient_activity"]
        by_window[int(node["window_index"])].append(node)
    for current in by_window.values():
        if len(current) < 2:
            continue
        left, right = current[0], current[1]
        wave = _wave_cosine(left["wave"], right["wave"])
        embedding = min(
            _cosine(np.asarray(left["campp"]), np.asarray(right["campp"])),
            _cosine(np.asarray(left["eres"]), np.asarray(right["eres"])),
        )
        stronger, weaker = (left, right) if float(left["raw_rms"]) >= float(right["raw_rms"]) else (right, left)
        ratio = float(weaker["raw_rms"] / max(float(stronger["raw_rms"]), 1e-12))
        duplicate = wave >= 0.985 and embedding >= 0.98
        leakage = ratio < 0.08 and wave >= 0.90 and embedding >= 0.98
        if duplicate or leakage:
            weaker["keep"] = False
            weaker["clean_reasons"].append("duplicate" if duplicate else "leakage")
    return [node for node in sorted((node for rows in by_window.values() for node in rows), key=lambda value: (int(value["window_index"]), str(value["node_id"]))) if bool(node["keep"])]


def _online_link(left: Mapping[str, Any], right: Mapping[str, Any], window: int, hop: int) -> float:
    eres = _cosine(np.asarray(left["eres"]), np.asarray(right["eres"]))
    cam = _cosine(np.asarray(left["campp"]), np.asarray(right["campp"]))
    gap = int(right["window_index"]) - int(left["window_index"])
    overlap = max(0, window - max(0, int(right["start"]) - int(left["start"])))
    wave = 0.0
    if overlap > 16:
        a = np.asarray(left["wave"], dtype=np.float32)[-overlap:]
        b = np.asarray(right["wave"], dtype=np.float32)[:overlap]
        a = a - float(a.mean())
        b = b - float(b.mean())
        wave = abs(_cosine(a, b))
    continuity = min(float(left.get("activity_fraction", 0.0)), float(right.get("activity_fraction", 0.0)))
    value = 0.60 * ((eres - 0.35) / 0.20) + 0.40 * ((cam - 0.25) / 0.15)
    value += 0.25 * wave + 0.10 * continuity
    if gap > 1:
        value -= 0.05 * (gap - 1)
    return float(value)


def _cluster_online(nodes: Sequence[Mapping[str, Any]], window: int, hop: int) -> list[dict[str, Any]]:
    """Greedy short-gap global track association, matching the frozen R2 tie-break."""

    by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_window[int(node["window_index"])].append(dict(node))
    clusters: list[dict[str, Any]] = []
    next_id = 0
    for window_index in sorted(by_window):
        current = sorted(by_window[window_index], key=lambda row: str(row["node_id"]))
        options: list[tuple[float, str, int, int]] = []
        for node_index, node in enumerate(current):
            for cluster_index, cluster in enumerate(clusters):
                previous = cluster["nodes"][-1]
                gap = window_index - int(previous["window_index"])
                if gap not in (1, 2):
                    continue
                options.append((-_online_link(previous, node, window, hop), str(node["node_id"]), cluster_index, node_index))
        assigned_nodes: set[int] = set()
        assigned_clusters: set[int] = set()
        for negative, _node_id, cluster_index, node_index in sorted(options):
            if -negative < 0.0 or node_index in assigned_nodes or cluster_index in assigned_clusters:
                continue
            clusters[cluster_index]["nodes"].append(current[node_index])
            clusters[cluster_index]["edge_scores"].append(float(-negative))
            assigned_nodes.add(node_index)
            assigned_clusters.add(cluster_index)
        for node_index, node in enumerate(current):
            if node_index not in assigned_nodes:
                clusters.append({"global_id": f"G{next_id}", "nodes": [node], "edge_scores": []})
                next_id += 1
    return clusters


def _pool_text(values: Mapping[str, str]) -> str:
    """Track-only exact/high-overlap pool with frozen family priority."""

    priorities = ("firered", "sensevoice", "paraformer")
    cleaned = {name: clean_text(value) for name, value in values.items()}
    candidates = [(name, text) for name, text in cleaned.items() if text]
    if not candidates:
        return ""
    groups: list[dict[str, Any]] = []
    for name, text in candidates:
        key = _normal_text(text)
        placed = False
        for group in groups:
            if key == group["key"] or SequenceMatcher(None, key, group["key"]).ratio() >= 0.80:
                group["members"].append((name, text))
                placed = True
                break
        if not placed:
            groups.append({"key": key, "members": [(name, text)]})
    def rank(group: Mapping[str, Any]) -> tuple[int, int, int, int]:
        members = group["members"]
        families = len({name for name, _text in members})
        representative = sorted(members, key=lambda item: priorities.index(item[0]))[0][1]
        priority = min(priorities.index(name) for name, _text in members)
        return (-families, -len(_normal_text(representative)), priority, -len(representative))
    winner = sorted(groups, key=rank)[0]
    return sorted(winner["members"], key=lambda item: priorities.index(item[0]))[0][1]


def _text_high_overlap(left: str, right: str) -> bool:
    """Match the frozen text-pool conflict rules without a dictionary."""

    a, b = _normal_text(left), _normal_text(right)
    if not a or not b or a == b or min(len(a), len(b)) < 4:
        return bool(a and b and a == b)
    digits_a = tuple(char for char in a if char in _CHINESE_DIGITS)
    digits_b = tuple(char for char in b if char in _CHINESE_DIGITS)
    if digits_a != digits_b and (digits_a or digits_b):
        return False
    if any(token in a for token in _NEGATIONS) != any(token in b for token in _NEGATIONS):
        return False
    if any((first in a and second in b) or (second in a and first in b) for first, second in _OPPOSITES):
        return False
    devices_a = {token for token in _DEVICE_TERMS if token in a}
    devices_b = {token for token in _DEVICE_TERMS if token in b}
    if devices_a and devices_b and devices_a.isdisjoint(devices_b):
        return False
    return _text_coverage(a, b) >= 0.80


def _pool_track_text(values: Sequence[tuple[str, int, str]]) -> str:
    """Pool top-1/top-2 track hypotheses without a reference-text lexicon."""

    priorities = {"firered": 0, "sensevoice": 1, "paraformer": 2}
    candidates: list[tuple[str, int, str]] = []
    for engine, rank, value in values:
        text = clean_text(value)
        if text and engine in priorities:
            candidates.append((engine, int(rank), text))
    if not candidates:
        return ""
    groups: list[dict[str, Any]] = []
    for engine, rank, text in candidates:
        key = _normal_text(text)
        placed = False
        for group in groups:
            if key == group["key"] or _text_high_overlap(text, group["text"]):
                group["members"].append((engine, rank, text))
                placed = True
                break
        if not placed:
            groups.append({"key": key, "text": text, "members": [(engine, rank, text)]})
    def rank_group(group: Mapping[str, Any]) -> tuple[int, int, int, int]:
        members = group["members"]
        family_support = len({engine for engine, _rank, _text in members})
        representative = sorted(members, key=lambda item: (priorities[item[0]], item[1], -len(_normal_text(item[2]))))[0]
        return (-family_support, -len(_normal_text(representative[2])), priorities[representative[0]], representative[1])
    winner = sorted(groups, key=rank_group)[0]
    return sorted(winner["members"], key=lambda item: (priorities[item[0]], item[1]))[0][2]


def _pick_text(values: Mapping[str, str]) -> str:
    # Kept as a small public pure helper for the package tests and older
    # harnesses.  The online R2 path calls the richer track-only pool above.
    return _pool_text(values)


class R2G4Engine:
    """Online track-fixed runtime; the package default profile is frozen R2G3."""

    def __init__(self, config: Mapping[str, Any], device: str) -> None:
        self.config = dict(config)
        self.requested_device = str(device)
        self.device = _normalise_device(device)
        self.sample_rate = int(self.config.get("sample_rate", _DEFAULT_SAMPLE_RATE))
        self.window_samples = int(self.config.get("window_samples", self.sample_rate * 2))
        self.hop_samples = int(self.config.get("hop_samples", self.sample_rate))
        self.peak_limit = _safe_float(self.config.get("peak_limit", 0.95), 0.95)
        profile = str(self.config.get("profile", "r2g3_track_fixed"))
        self.profile = profile if profile in {"r2g3_track_fixed", "r2g4_track_fixed"} else "r2g3_track_fixed"
        self.threshold = _safe_float(
            self.config.get("threshold", 0.45 if self.profile.startswith("r2g3") else 0.42),
            0.45 if self.profile.startswith("r2g3") else 0.42,
        )
        post = dict(self.config.get("postprocess") or {})
        self.domain_select = _truthy(post.get("domain_select"), True)
        self.prefer_track_firered = _truthy(post.get("prefer_track_firered"), True)
        self.gray_fill = _truthy(post.get("gray_fill"), True)
        self.gray_low = _safe_float(post.get("gray_low"), 0.42)
        self.gray_max_adjacent = int(post.get("gray_max_adjacent", 2) or 2)
        self.raw_challenger = _truthy(post.get("raw_challenger"), True)
        self.raw_domain_min = _safe_float(post.get("raw_domain_min"), 0.55)
        self.g1_domain_min = _safe_float(post.get("g1_domain_min"), 0.70)
        self.separator: _Separator | None = None
        self.campp: _FunASR | None = None
        self.eres: _FunASR | None = None
        self.asr: dict[str, Any] = {}
        self.firered: _FireRed | None = None
        self._embedding_cache: dict[tuple[str, str], np.ndarray] = {}
        self._asr_cache: dict[tuple[str, str], str] = {}
        self.last_trace: dict[str, Any] = {}

    def _path(self, value: Any, root: Path) -> str:
        path = Path(os.path.expandvars(str(value)))
        return str(path if path.is_absolute() else (root / path).resolve())

    def load(self) -> None:
        root_value = self.config.get("model_root") or self.config.get("model_path") or "."
        root = Path(str(root_value)).expanduser().resolve()
        models = dict(self.config.get("models") or {})
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
        random.seed(int(self.config.get("seed", 20260825)))
        np.random.seed(int(self.config.get("seed", 20260825)))
        separator_spec = dict(models.get("separator") or {})
        speaker = dict(models.get("speaker") or {})
        campp_path = speaker.get("campp") or models.get("campp")
        eres_path = speaker.get("eres2netv2") or models.get("eres2netv2")
        if not separator_spec or not campp_path or not eres_path:
            raise RuntimeUnavailable("R2G3 requires separator, CAM++ and ERes2NetV2 paths")
        # Preflight every required local payload before constructing a model;
        # this prevents a missing cache from triggering ModelScope/HF lookup
        # after a heavyweight separator has already occupied GPU memory.
        _require_local_model_payload(Path(self._path(separator_spec["runtime"], root)), "ClearVoice runtime")
        _require_local_model_payload(Path(self._path(campp_path, root)), "CAM++ model")
        _require_local_model_payload(Path(self._path(eres_path, root)), "ERes2NetV2 model")
        # The separator is the only CUDA-sensitive component in the frozen R2 route.
        if separator_spec:
            self.separator = _Separator(self._path(separator_spec["runtime"], root), self.device)

        if campp_path:
            self.campp = _FunASR(
                self._path(campp_path, root), self.device,
                model_id=str(speaker.get("campp_model_id") or "iic/speech_campplus_sv_zh-cn_16k-common"),
            )
        if eres_path:
            self.eres = _FunASR(
                self._path(eres_path, root), self.device,
                model_id=str(speaker.get("eres2netv2_model_id") or "iic/speech_eres2netv2_sv_zh-cn_16k-common"),
            )

        asr = dict(models.get("asr") or {})
        if asr.get("sensevoice"):
            self.asr["sensevoice"] = _FunASR(
                self._path(asr["sensevoice"], root), self.device,
                model_id=str(asr.get("sensevoice_model_id") or "iic/SenseVoiceSmall"),
                trust_remote_code=True, language="zh",
            )
        if asr.get("paraformer"):
            self.asr["paraformer"] = _FunASR(
                self._path(asr["paraformer"], root), self.device,
                model_id=str(asr.get("paraformer_model_id") or "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
            )
        fire = dict(models.get("firered") or {})
        if fire.get("code_root") and fire.get("model_root"):
            self.firered = _FireRed(self._path(fire["code_root"], root), self._path(fire["model_root"], root), fire.get("decode", {}), self.device)
        if self.separator is None or self.campp is None or self.eres is None:
            raise RuntimeUnavailable("R2G4 requires separator, CAM++ and ERes2NetV2 local models")
        if not self.asr and self.firered is None:
            raise RuntimeUnavailable("R2G4 has no ASR backend")

    def _embed(self, backend: _FunASR, path: Path, kind: str) -> np.ndarray:
        key = (kind, _sha256(path))
        if key not in self._embedding_cache:
            self._embedding_cache[key] = backend.embedding(path)
        return self._embedding_cache[key]

    def _embed_many(self, backend: _FunASR, paths: Sequence[Path], kind: str) -> list[np.ndarray]:
        # The organizer measures batch=1.  Keep every model invocation at one
        # audio file even when a window contains two separated tracks; this
        # makes GPU memory and latency reports comparable to evaluation.
        values: list[np.ndarray] = []
        for path in paths:
            key = (kind, _sha256(path))
            if key not in self._embedding_cache:
                self._embedding_cache[key] = backend.embedding(path)
            values.append(self._embedding_cache[key])
        return values

    def _asr_one(self, name: str, path: Path) -> str:
        key = (name, _sha256(path))
        if key in self._asr_cache:
            return self._asr_cache[key]
        backend = self.firered if name == "firered" else self.asr.get(name)
        if backend is None:
            return ""
        text = backend.transcribe(path)
        self._asr_cache[key] = text
        return text

    def _reconstruct(self, tracks: np.ndarray, starts: Sequence[int], selected: Sequence[int | None], length: int) -> np.ndarray:
        values = np.asarray(tracks, dtype=np.float32)
        if values.ndim != 3 or values.shape[1] != 2 or len(starts) != values.shape[0] or len(selected) != values.shape[0]:
            raise RuntimeUnavailable("invalid overlap-add contract")
        output = np.zeros(length, dtype=np.float64)
        weights_total = np.zeros(length, dtype=np.float64)
        window = int(values.shape[-1])
        for index, (start, track_index) in enumerate(zip(starts, selected, strict=True)):
            if track_index is None:
                continue
            start = int(start)
            end = min(length, start + window)
            if end <= start:
                continue
            segment = values[index, int(track_index), : end - start].astype(np.float64)
            weights = np.ones(segment.size, dtype=np.float64)
            if index > 0:
                overlap = min(segment.size, max(0, int(starts[index - 1]) + window - start))
                if overlap > 0:
                    phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                    weights[:overlap] *= np.sin(phase) ** 2
            if index + 1 < len(starts):
                overlap = min(segment.size, max(0, start + window - int(starts[index + 1])))
                if overlap > 0:
                    phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                    weights[-overlap:] *= np.cos(phase) ** 2
            output[start:end] += segment * weights
            weights_total[start:end] += weights
        active = weights_total > 1e-12
        output[active] /= weights_total[active]
        peak = float(np.max(np.abs(output))) if output.size else 0.0
        if peak > self.peak_limit:
            output *= self.peak_limit / peak
        return np.nan_to_num(output, copy=False).astype(np.float32)

    def _separate_windows(
        self, audio: np.ndarray, starts: Sequence[int], temporary: Path, prefix: str,
    ) -> tuple[np.ndarray, list[Path], str]:
        """Separate one request's windows with the frozen tensor path by default.

        The competition batch is still one wake/command sample.  Batching only
        that sample's fixed-size windows matches the audited R2 separation
        contract and avoids paying ClearVoice's file wrapper startup once per
        window.  ``separation_mode=official_file`` remains available for older
        ClearVoice builds that do not expose the tensor call.
        """

        import soundfile as sf

        chunks = np.stack(
            [_pad_window(audio, int(start), self.window_samples) for start in starts]
        ).astype(np.float32)
        paths: list[Path] = []
        for index, window in enumerate(chunks):
            path = temporary / f"{prefix}_{index:04d}.wav"
            sf.write(path, window, self.sample_rate, subtype="PCM_16")
            paths.append(path)
        if self.separator is None:
            return np.stack([np.stack([window, window]) for window in chunks]).astype(np.float32), paths, "identity"

        mode = str(self.config.get("separation_mode", "tensor_batch")).strip().lower()
        if mode in {"tensor", "tensor_batch", "batch"} and hasattr(self.separator, "separate"):
            try:
                tracks = self.separator.separate(chunks)
                return np.asarray(tracks, dtype=np.float32), paths, "tensor_batch"
            except Exception as exc:
                self.last_trace.setdefault("separator_errors", []).append(
                    f"{prefix}:tensor_batch:{type(exc).__name__}:{exc}"
                )
                # Fall through to file mode for ClearVoice versions whose
                # tensor wrapper rejects a particular input shape.

        all_tracks: list[np.ndarray] = []
        for index, path in enumerate(paths):
            try:
                all_tracks.append(self.separator.separate_file(path, self.window_samples))
            except Exception as exc:
                self.last_trace.setdefault("separator_errors", []).append(
                    f"{prefix}:{index}:{type(exc).__name__}:{exc}"
                )
                # Let the outer runtime's exception path decide whether a V5
                # fallback is safer than emitting an unseparated command.
                raise RuntimeUnavailable(f"separator failed for {path}: {exc}") from exc
        if not all_tracks:
            raise RuntimeUnavailable("no separated windows")
        return np.stack(all_tracks).astype(np.float32), paths, "official_file"

    def _wake_carrier(
        self, wake_tracks: np.ndarray, wake_starts: Sequence[int], wake_files: Sequence[Path], wake_text: str,
        temporary: Path, audio_length: int,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Build a global wake bank and select the frozen coverage_top1 carrier."""

        import soundfile as sf

        nodes: list[dict[str, Any]] = []
        for window_index in range(len(wake_starts)):
            track_paths: list[Path] = []
            for track_index in range(2):
                path = temporary / f"wake_track_{window_index:04d}_{track_index}.wav"
                sf.write(path, wake_tracks[window_index, track_index], self.sample_rate, subtype="PCM_16")
                track_paths.append(path)
            cam_values = self._embed_many(self.campp, track_paths, "campp")
            eres_values = self._embed_many(self.eres, track_paths, "eres")
            for track_index, path in enumerate(track_paths):
                nodes.append({
                    "node_id": f"wake_{window_index}_{track_index}",
                    "window_index": window_index,
                    "start": int(wake_starts[window_index]),
                    "track_index": track_index,
                    "wave": wake_tracks[window_index, track_index],
                    "campp": cam_values[track_index],
                    "eres": eres_values[track_index],
                    "wave": wake_tracks[window_index, track_index],
                })
        nodes = _clean_nodes(nodes, self.sample_rate)
        clusters = _cluster_online(nodes, self.window_samples, self.hop_samples)
        candidates: list[dict[str, Any]] = []
        for cluster in clusters:
            cluster_nodes = cluster["nodes"]
            cam = np.mean(np.stack([node["campp"] for node in cluster_nodes]), axis=0)
            eres = np.mean(np.stack([node["eres"] for node in cluster_nodes]), axis=0)
            cam = cam / max(float(np.linalg.norm(cam)), 1e-8)
            eres = eres / max(float(np.linalg.norm(eres)), 1e-8)
            states: list[int | None] = [None] * len(wake_starts)
            for node in cluster_nodes:
                states[int(node["window_index"])] = int(node["track_index"])
            reconstructed = self._reconstruct(wake_tracks, wake_starts, states, audio_length)
            global_path = temporary / f"wake_global_{cluster['global_id']}.wav"
            sf.write(global_path, reconstructed, self.sample_rate, subtype="PCM_16")
            texts: dict[str, str] = {}
            statuses: dict[str, str] = {}
            for name in ("firered", "sensevoice", "paraformer"):
                try:
                    value = self._asr_one(name, global_path)
                    texts[name] = value
                    statuses[name] = "ok" if clean_text(value) else "empty"
                except Exception as exc:
                    texts[name] = ""
                    statuses[name] = f"error:{type(exc).__name__}"
            nonempty = [text for text in texts.values() if clean_text(text)]
            coverage = max((_text_coverage(wake_text, value) for value in nonempty), default=0.0)
            active_seconds = float(sum(float(node["activity_seconds"]) for node in cluster_nodes))
            energy = float(np.mean([float(node["energy"]) for node in cluster_nodes]))
            candidates.append({
                "global_track_uid": str(cluster["global_id"]),
                "campp": cam.astype(np.float32),
                "eres": eres.astype(np.float32),
                "coverage": float(coverage),
                "energy": energy,
                "activity_seconds": active_seconds,
                "asr_ok": bool(nonempty),
                "asr_text": max(nonempty, key=lambda value: _text_coverage(wake_text, value)) if nonempty else "",
                "asr_statuses": statuses,
                "nodes": cluster_nodes,
            })
        if not candidates:
            raise RuntimeUnavailable("wake separation produced no carrier")
        eligible = [
            row for row in candidates
            if bool(row["asr_ok"]) and float(row["activity_seconds"]) >= 0.15
        ]
        if not eligible:
            raise RuntimeUnavailable("wake separation produced no ASR-eligible carrier")
        # Frozen coverage_top1 policy: coverage first, then energy, then a
        # stable request-local UID.  There is deliberately no energy-only
        # acceptance fallback when wake ASR is absent.
        eligible.sort(key=lambda row: (-float(row["coverage"]), -float(row["energy"]), str(row["global_track_uid"])))
        carrier = eligible[0]
        return np.asarray(carrier["campp"]), np.asarray(carrier["eres"]), {
            "selected_uid": str(carrier["global_track_uid"]),
            "coverage": round(float(carrier["coverage"]), 6),
            "energy": round(float(carrier["energy"]), 6),
            "candidate_count": len(candidates),
            "eligible_count": len(eligible),
            "fallback_energy": False,
            "asr_statuses": dict(carrier["asr_statuses"]),
        }

    def _command_paths(
        self, command_tracks: np.ndarray, starts: Sequence[int], command_track_files: Sequence[Sequence[Path]],
        wake_cam: np.ndarray, wake_eres: np.ndarray,
    ) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        cam_embeddings: list[np.ndarray] = []
        eres_embeddings: list[np.ndarray] = []
        flat_paths = [path for pair in command_track_files for path in pair]
        if len(flat_paths) != int(command_tracks.shape[0]) * 2:
            raise RuntimeUnavailable("command track file/node count drift")
        if self.campp is None or self.eres is None:
            raise RuntimeUnavailable("speaker backbones unavailable")
        cam_flat = self._embed_many(self.campp, flat_paths, "campp")
        eres_flat = self._embed_many(self.eres, flat_paths, "eres")
        for window_index in range(len(starts)):
            for track_index in range(2):
                flat_index = window_index * 2 + track_index
                activity_fraction, activity_seconds, energy = _activity_stats(command_tracks[window_index, track_index], self.sample_rate)
                node = {
                    "node_id": f"command_{window_index}_{track_index}",
                    "window_index": window_index,
                    "start": int(starts[window_index]),
                    "track_index": track_index,
                    "wave": command_tracks[window_index, track_index],
                    "activity_fraction": activity_fraction,
                    "activity_seconds": activity_seconds,
                    "energy": energy,
                    "campp": cam_flat[flat_index],
                    "eres": eres_flat[flat_index],
                }
                nodes.append(node)
        # Remove silent, duplicate, and leakage tracks before global linking;
        # otherwise a repeated ghost track can satisfy the two-window support
        # rule without carrying a real speaker signal.
        nodes = _clean_nodes(nodes, self.sample_rate)
        clusters = _cluster_online(nodes, self.window_samples, self.hop_samples)
        paths: list[dict[str, Any]] = []
        window_count = len(starts)
        for cluster in clusters:
            states: list[dict[str, Any] | None] = [None] * window_count
            for node in cluster["nodes"]:
                states[int(node["window_index"])] = node
            valid_states = [node for node in states if node is not None]
            adjacent = longest = current = 0
            previous_index: int | None = None
            for node in states:
                if node is not None and previous_index is not None and int(node["window_index"]) == previous_index + 1:
                    current += 1
                elif node is not None:
                    current = 1
                else:
                    current = 0
                longest = max(longest, current)
                previous_index = None if node is None else int(node["window_index"])
            cam = np.mean(np.stack([np.asarray(node["campp"]) for node in valid_states]), axis=0)
            eres = np.mean(np.stack([np.asarray(node["eres"]) for node in valid_states]), axis=0)
            cam = cam / max(float(np.linalg.norm(cam)), 1e-8)
            eres = eres / max(float(np.linalg.norm(eres)), 1e-8)
            cam_score = _cosine(wake_cam, cam)
            eres_score = _cosine(wake_eres, eres)
            score = 0.5 * (cam_score + eres_score)
            support_ok = bool(
                (window_count == 1 and max(float(node["activity_seconds"]) for node in valid_states) >= 0.15)
                or (window_count > 1 and longest >= 2)
            )
            path_integrity = bool(valid_states) and all(
                np.asarray(node.get("wave"), dtype=np.float32).size == self.window_samples
                and np.isfinite(np.asarray(node.get("wave"), dtype=np.float32)).all()
                for node in valid_states
            )
            paths.append({
                "global_track_uid": str(cluster["global_id"]),
                "states": states,
                "score": float(score),
                "campp_similarity": float(cam_score),
                "eres_similarity": float(eres_score),
                "persistent_support_windows": int(longest),
                "support_ok": support_ok,
                "path_integrity": path_integrity,
            })
        paths.sort(key=lambda row: (-float(row["score"]), str(row["global_track_uid"])))
        return paths

    def predict(self, sample: Mapping[str, Any]) -> str:
        wake_value = sample.get("wake_audio_path") or sample.get("wake_audio")
        command_value = sample.get("command_audio_path") or sample.get("command_audio")
        wake_text = sample.get("wake_text") or sample.get("唤醒文本") or ""
        if not wake_value or not command_value:
            raise ValueError("sample lacks wake/command audio")
        wake_path = Path(str(wake_value)).expanduser().resolve()
        command_path = Path(str(command_value)).expanduser().resolve()
        wake = _load_audio(wake_path, self.sample_rate)
        command = _load_audio(command_path, self.sample_rate)
        wake_starts = _window_starts(len(wake), self.window_samples, self.hop_samples)
        starts = _window_starts(len(command), self.window_samples, self.hop_samples)
        with tempfile.TemporaryDirectory(prefix="r2g4_online_") as temporary:
            temp = Path(temporary)
            import soundfile as sf
            self.last_trace = {"profile": self.profile, "threshold": self.threshold, "window_count": len(starts)}
            wake_tracks, wake_files, wake_mode = self._separate_windows(wake, wake_starts, temp, "wake_input")
            command_tracks, command_files, command_mode = self._separate_windows(command, starts, temp, "command_input")
            wake_cam, wake_eres, wake_trace = self._wake_carrier(
                wake_tracks, wake_starts, wake_files, str(wake_text), temp, len(wake)
            )
            command_track_files: list[list[Path]] = []
            for window_index in range(len(starts)):
                pair: list[Path] = []
                for track_index in range(2):
                    path = temp / f"command_track_{window_index:04d}_{track_index}.wav"
                    sf.write(path, command_tracks[window_index, track_index], self.sample_rate, subtype="PCM_16")
                    pair.append(path)
                command_track_files.append(pair)
            paths = self._command_paths(command_tracks, starts, command_track_files, wake_cam, wake_eres)
            eligible = [path for path in paths if bool(path["support_ok"]) and bool(path["path_integrity"])]
            top1 = eligible[0] if eligible else None
            top2 = eligible[1] if len(eligible) > 1 else None
            score = None if top1 is None else float(top1["score"])
            adjacent = 99 if top1 is None else int(top1["persistent_support_windows"])
            decode, decode_reason = should_decode(
                score,
                adjacent,
                threshold=self.threshold,
                gray_fill=self.gray_fill,
                gray_low=self.gray_low,
                gray_max_adjacent=self.gray_max_adjacent,
            )
            accepted = decode_reason == "accepted"
            self.last_trace.update({
                "separator_mode": {"wake": wake_mode, "command": command_mode},
                "wake_carrier": wake_trace,
                "paths": [
                    {
                        "global_track_uid": str(path["global_track_uid"]),
                        "score": round(float(path["score"]), 6),
                        "campp_similarity": round(float(path["campp_similarity"]), 6),
                        "eres2netv2_similarity": round(float(path["eres_similarity"]), 6),
                        "persistent_support_windows": int(path["persistent_support_windows"]),
                        "support_ok": bool(path["support_ok"]),
                    }
                    for path in paths[:4]
                ],
                "aggregate_score": None if top1 is None else round(float(top1["score"]), 6),
                "accepted": accepted,
                "decode_reason": decode_reason,
                "iteration_id": str(self.config.get("iteration_id") or ""),
            })
            if not decode or top1 is None:
                return ""
            selected_paths = [top1]
            if top2 is not None and float(top1["score"]) - float(top2["score"]) < 0.05:
                selected_paths.append(top2)
            hypotheses: list[tuple[str, int, str]] = []
            for rank, path in enumerate(selected_paths, start=1):
                states = [None if node is None else int(node["track_index"]) for node in path["states"]]
                reconstructed = self._reconstruct(command_tracks, starts, states, len(command))
                target_file = temp / f"target_{rank}.wav"
                sf.write(target_file, reconstructed, self.sample_rate, subtype="PCM_16")
                for name in ("firered", "sensevoice", "paraformer"):
                    hypotheses.append((name, rank, self._asr_one(name, target_file)))
            track_texts = [clean_text(value) for _name, _rank, value in hypotheses]
            pooled = _pool_track_text(hypotheses)
            cleaned_hyps = [(name, rank, clean_text(value)) for name, rank, value in hypotheses]
            text = pick_prefer_track_firered(cleaned_hyps, pooled) if self.prefer_track_firered else pooled
            if self.domain_select:
                text = pick_max_domain(track_texts, text)
            if not text:
                for candidate in track_texts:
                    if candidate and score_domain(candidate) >= self.g1_domain_min:
                        text = candidate
                        decode_reason = "g1_domain_fill"
                        break
            if self.raw_challenger and text and is_junk_track_text(text):
                raw = clean_text(self._asr_one("firered", command_path))
                text = maybe_raw_challenger(text, raw, track_texts, self.raw_domain_min)
            self.last_trace["decode_reason"] = decode_reason
            self.last_trace["text_pool"] = {
                "candidate_count": len(hypotheses),
                "nonempty_count": sum(bool(clean_text(value)) for _name, _rank, value in hypotheses),
                "ranks": len(selected_paths),
            }
            return text


class V5CleanEngine:
    """Small input-only fallback; no A lexicon or label-dependent features."""

    def __init__(self, config: Mapping[str, Any], device: str) -> None:
        self.config = dict(config)
        self.device = _normalise_device(device)
        self.asr: _FunASR | None = None
        self.speaker: _FunASR | None = None
        self.threshold = _safe_float(self.config.get("v5_threshold"), 0.45)

    def load(self) -> None:
        root = Path(str(self.config.get("model_root") or ".")).expanduser().resolve()
        models = dict(self.config.get("models") or {})
        asr_path = models.get("v5_asr") or (models.get("asr") or {}).get("sensevoice")
        speaker_path = models.get("v5_speaker") or (models.get("speaker") or {}).get("campp")
        if not asr_path or not speaker_path:
            raise RuntimeUnavailable("V5 clean fallback models are not configured")
        self.asr = _FunASR(
            str(Path(asr_path) if Path(str(asr_path)).is_absolute() else root / str(asr_path)), self.device,
            model_id=str((models.get("asr") or {}).get("sensevoice_model_id") or "iic/SenseVoiceSmall"),
            trust_remote_code=True, language="zh",
        )
        self.speaker = _FunASR(
            str(Path(speaker_path) if Path(str(speaker_path)).is_absolute() else root / str(speaker_path)), self.device,
            model_id=str((models.get("speaker") or {}).get("campp_model_id") or "iic/speech_campplus_sv_zh-cn_16k-common"),
        )

    def predict(self, sample: Mapping[str, Any]) -> str:
        if self.asr is None or self.speaker is None:
            raise RuntimeUnavailable("V5 clean fallback is not loaded")
        wake = Path(str(sample.get("wake_audio_path") or sample.get("wake_audio"))).resolve()
        command = Path(str(sample.get("command_audio_path") or sample.get("command_audio"))).resolve()
        score = _cosine(self.speaker.embedding(wake), self.speaker.embedding(command))
        if score < self.threshold:
            return ""
        return clean_text(self.asr.transcribe(command))


class SubmissionRuntime:
    """R2G3-first runtime with V5 per-sample fallback."""

    def __init__(self, config: Mapping[str, Any] | None = None, device: str = "auto", model_path: str | None = None) -> None:
        self.config = dict(config or {})
        if model_path and not self.config:
            path = Path(model_path).expanduser()
            if path.is_file() and path.suffix.lower() == ".json":
                self.config = json.loads(path.read_text(encoding="utf-8"))
            elif path.is_dir() and (path / "config.json").is_file():
                self.config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            elif path.is_file():
                # Some runners pass a single weight file (for example
                # ``model.pt``) rather than the model directory.  Resolve the
                # containing directory so the sibling offline payloads remain
                # discoverable under the standard package layout.
                self.config = {"model_root": str(_resolve_model_root(path))}
            else:
                self.config = {"model_root": str(path)}
        self.device = _normalise_device(device)
        self.r2 = R2G4Engine(self.config, self.device)
        self.v5 = V5CleanEngine(self.config, self.device)
        self.stats = RuntimeStats()
        self.r2_error: str | None = None
        self.v5_error: str | None = None
        self._v5_load_attempted = False
        self._v5_loaded = False

    def _ensure_v5_loaded(self) -> bool:
        """Load the fallback only when it is actually needed.

        Keeping V5 out of GPU memory while R2 is healthy avoids a duplicate
        model footprint on the evaluator's smaller development GPU.  The
        first fallback remains deterministic and is still loaded at most once.
        """

        if self._v5_loaded:
            return True
        if self._v5_load_attempted:
            return False
        self._v5_load_attempted = True
        try:
            self.v5.load()
            self._v5_loaded = True
            self.v5_error = None
            return True
        except Exception as exc:
            self.v5_error = f"{type(exc).__name__}: {exc}"
            self._v5_loaded = False
            return False

    def _release_r2(self) -> None:
        """Drop failed R2 native objects before constructing the fallback."""

        self.r2 = None  # type: ignore[assignment]
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def load(self) -> None:
        force_engine = str(self.config.get("force_engine", "")).lower()
        if force_engine != "v5":
            try:
                self.r2.load()
            except Exception as exc:
                self.r2_error = f"{type(exc).__name__}: {exc}"
                # Clear partially constructed separator/ASR objects before
                # loading the fallback.  Native model wrappers often retain
                # CUDA allocations even when their constructor raises.
                self._release_r2()
        else:
            self.r2_error = "disabled_by_force_engine_v5"
        if force_engine == "v5" or self.r2_error:
            self._ensure_v5_loaded()
        if self.r2_error and not self._v5_loaded:
            raise RuntimeUnavailable(f"R2G3/R2G4 and V5 unavailable: {self.r2_error}; {self.v5_error}")

    def predict(self, sample: Mapping[str, Any]) -> str:
        if str(self.config.get("force_engine", "")).lower() == "v5":
            if self._ensure_v5_loaded():
                self.stats.v5_calls += 1
                return self.v5.predict(sample)
            return ""
        if self.r2_error is None and self.r2 is not None:
            try:
                self.stats.r2_calls += 1
                return self.r2.predict(sample)
            except Exception as exc:
                self.stats.fallback_calls += 1
                self.stats.errors.append(f"r2:{type(exc).__name__}:{exc}")
                self.r2_error = self.r2_error or f"{type(exc).__name__}: {exc}"
                self._release_r2()
        if self._ensure_v5_loaded():
            self.stats.v5_calls += 1
            return self.v5.predict(sample)
        return ""

    def fallback(self, sample: Mapping[str, Any], error: BaseException) -> str:
        self.stats.fallback_calls += 1
        if self._ensure_v5_loaded():
            try:
                self.stats.v5_calls += 1
                return self.v5.predict(sample)
            except Exception as exc:
                self.stats.errors.append(f"v5:{type(exc).__name__}:{exc}")
        return ""

    def close(self) -> None:
        # FunASR/ClearVoice objects do not expose a stable close API.  Dropping
        # references lets the harness process reclaim CPU/GPU memory naturally.
        self.r2 = None  # type: ignore[assignment]
        self.v5 = None  # type: ignore[assignment]
        self._v5_loaded = False


def factory(config: Mapping[str, Any] | None = None) -> SubmissionRuntime:
    default_path = Path(__file__).resolve().parents[1] / "config" / "r2g4.json"
    values: dict[str, Any] = {}
    if default_path.is_file():
        values.update(json.loads(default_path.read_text(encoding="utf-8")))
    # The official harness may pass an envelope-only config.json.  Overlay only
    # runtime settings here, while retaining the package model map as the
    # default.  This prevents a harmless fallback_content key from disabling
    # the real backend accidentally.
    values.update(dict(config or {}))
    if isinstance(config, Mapping):
        supplied_models = config.get("models")
        if not isinstance(supplied_models, Mapping):
            values["models"] = values.get("models", {})
        if config.get("model_path"):
            requested = Path(str(config["model_path"])).expanduser()
            # The organizer may pass either a model directory or one weight
            # file.  Keep sibling offline payloads discoverable in the latter
            # case instead of treating the file itself as a directory root.
            values["model_root"] = str(_resolve_model_root(requested, values.get("model_root")))
    runtime = SubmissionRuntime(values, device=str(values.get("device", "cpu")))
    return runtime


def load_model(model_path: str | Path, device: str = "auto") -> SubmissionRuntime:
    requested = Path(model_path).expanduser()
    package_config = Path(__file__).resolve().parents[1] / "config" / "r2g4.json"
    values: dict[str, Any] = {}
    if package_config.is_file():
        values.update(json.loads(package_config.read_text(encoding="utf-8")))
    if requested.is_file() and requested.suffix.lower() == ".json":
        values.update(json.loads(requested.read_text(encoding="utf-8")))
    elif requested.is_file():
        values["model_root"] = str(_resolve_model_root(requested, values.get("model_root")))
    elif requested.exists():
        values["model_root"] = str(_resolve_model_root(requested, values.get("model_root")))
    elif not values:
        raise RuntimeUnavailable(f"model path does not exist: {requested}")
    values["device"] = device
    runtime = SubmissionRuntime(values, device=device, model_path=None)
    try:
        runtime.load()
    except RuntimeUnavailable as exc:
        # The official runner does not wrap load_model.  Keep a usable context
        # so infer_model can return the required empty-text fallback while the
        # recorded r2_error/v5_error fields explain why both engines failed.
        runtime.r2_error = runtime.r2_error or f"load:{type(exc).__name__}: {exc}"
        runtime.v5_error = runtime.v5_error or "unavailable_after_r2g4_load_failure"
    return runtime


def infer_model(model: SubmissionRuntime, device: str, sample: Mapping[str, Any]) -> str:
    del device
    return model.predict(sample)
