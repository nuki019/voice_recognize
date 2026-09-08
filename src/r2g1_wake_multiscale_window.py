"""Role-blind R2G1 wake multi-scale window and identity utilities.

This module contains the deterministic, label-blind core of the R2G1 wake
repair protocol.  It deliberately stops at window materialisation, signal
representation, identity association and enrollment-bank construction.  No
Dataset-A role key, reference text, split or metric is opened here.

The functions are intentionally usable without CUDA or model dependencies so
that protocol and recovery tests can run on a workstation.  A future runner
may feed separator/embedding outputs into these functions, but this module
does not start a long GPU job by itself.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

from src.multitrack_semantic_r3_gate_audit import R3Failure, WriterLock


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "r2g1_wake_multiscale_window_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_r2g1_wake_multiscale_window.py"

DEFAULT_FORBIDDEN = {
    "split", "partition", "reference", "reference_text", "label", "cer", "pos", "neg",
    "class", "original_id", "condition", "speaker", "target", "interferer", "source", "expected",
}

_SCALE_DEFAULTS = {
    "long_2s": {"logical_window_samples": 32000, "hop_samples": 16000},
    "short_1s": {"logical_window_samples": 16000, "hop_samples": 8000},
    "sensitivity_08s": {"logical_window_samples": 12800, "hop_samples": 6400},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_file(path: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with resolve(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest().upper()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path: str | Path) -> dict[str, Any]:
    target = resolve(path)
    with target.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise R3Failure(f"expected JSON object: {target}")
    return value


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    target = resolve(path)
    with target.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise R3Failure(f"expected JSON object at {target}:{line_number}")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def _forbidden_hits(value: Any, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> set[str]:
    """Return forbidden *keys* recursively, with case-insensitive matching."""

    blocked = {str(item).casefold() for item in forbidden}
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in blocked:
                hits.add(str(key))
            hits.update(_forbidden_hits(child, blocked))
    elif isinstance(value, (list, tuple)):
        for child in value:
            hits.update(_forbidden_hits(child, blocked))
    return hits


def assert_trace_clean(value: Any, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> None:
    hits = _forbidden_hits(value, forbidden)
    if hits:
        raise R3Failure(f"forbidden trace fields: {sorted(hits)}")


def _atomic_bytes(path: Path, payload: bytes, *, replace: bool) -> str:
    """Write bytes atomically; append-only artifacts may not be overwritten."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(payload)
    if path.exists():
        if not replace:
            if path.read_bytes() != payload:
                raise R3Failure(f"append-only artifact differs: {path}")
            return digest
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    else:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        last_error: PermissionError | None = None
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                last_error = None
                break
            except PermissionError as error:
                last_error = error
                if attempt == 7:
                    raise
                time.sleep(0.10 * (attempt + 1))
        if last_error is not None:
            raise last_error
    finally:
        if temporary.exists():
            temporary.unlink()
    return digest


def write_json_new(path: str | Path, value: Mapping[str, Any], *, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> str:
    assert_trace_clean(value, forbidden)
    return _atomic_bytes(resolve(path), (canonical_json(value) + "\n").encode("utf-8"), replace=False)


def write_jsonl_new(path: str | Path, rows: Iterable[Mapping[str, Any]], *, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> str:
    values = list(rows)
    assert_trace_clean(values, forbidden)
    payload = b"".join((canonical_json(row) + "\n").encode("utf-8") for row in values)
    return _atomic_bytes(resolve(path), payload, replace=False)


def write_receipt_once(path: str | Path, receipt: Mapping[str, Any], *, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> str:
    """Write an immutable receipt, accepting an identical replay only."""

    assert_trace_clean(receipt, forbidden)
    target = resolve(path)
    payload = (canonical_json(receipt) + "\n").encode("utf-8")
    if target.exists():
        try:
            previous = read_json(target)
        except Exception as error:  # noqa: BLE001
            raise R3Failure(f"existing receipt is not valid JSON: {target}") from error
        if canonical_json(previous) != canonical_json(receipt):
            raise R3Failure(f"immutable receipt differs: {target}")
        return sha256_file(target)
    return _atomic_bytes(target, payload, replace=False)


def write_checkpoint(path: str | Path, payload: Mapping[str, Any], *, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> str:
    """Atomically replace mutable progress state after validating its trace."""

    assert_trace_clean(payload, forbidden)
    return _atomic_bytes(resolve(path), (canonical_json(payload) + "\n").encode("utf-8"), replace=True)


def load_checkpoint(path: str | Path, *, protocol_sha256: str | None = None, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> dict[str, Any]:
    value = read_json(path)
    assert_trace_clean(value, forbidden)
    if int(value.get("schema_version", 0)) != 1:
        raise R3Failure("checkpoint schema drift")
    if protocol_sha256 is not None and str(value.get("protocol_sha256", "")).upper() != str(protocol_sha256).upper():
        raise R3Failure("checkpoint protocol hash drift")
    completed = value.get("completed_windows")
    total = value.get("total_windows")
    if completed is not None and (int(completed) < 0 or (total is not None and int(completed) > int(total))):
        raise R3Failure("checkpoint progress range drift")
    return value


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8", errors="replace"
        ).strip()

    status = run("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": sha256_bytes(status.encode("utf-8")),
        "diff_stat": run("diff", "--stat"),
    }


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = read_json(spec_path)
    if spec.get("artifact_type") != "XH202615_R2G1_WAKE_MULTISCALE_WINDOW_PROTOCOL":
        raise R3Failure("R2G1 wake protocol artifact type drift")
    if spec.get("status") != "PREREGISTERED_BEFORE_GPU":
        raise R3Failure("R2G1 wake protocol must be frozen before GPU")
    scope = spec.get("scope", {})
    if int(scope.get("dataset_a_label_access", -1)) != 0 or int(scope.get("role_key_access", -1)) != 0:
        raise R3Failure("R2G1 wake protocol opens a protected key")
    if int(scope.get("command_asr_access", -1)) != 0:
        raise R3Failure("R2G1 wake protocol opens command ASR")
    if bool(scope.get("new_cer_rr", scope.get("new_CER_RR", False))) or bool(scope.get("formal_default_modified")):
        raise R3Failure("R2G1 wake protocol claims a formal result")
    audio = spec.get("audio", {})
    if int(audio.get("sample_rate_hz", -1)) != 16000 or int(audio.get("backend_window_samples", -1)) != 32000:
        raise R3Failure("R2G1 wake backend audio geometry drift")
    scales = audio.get("scales", {})
    for name, expected in _SCALE_DEFAULTS.items():
        observed = scales.get(name, {})
        if int(observed.get("logical_window_samples", -1)) != expected["logical_window_samples"] or int(observed.get("hop_samples", -1)) != expected["hop_samples"]:
            raise R3Failure(f"R2G1 {name} geometry drift")
    identity = spec.get("identity", {})
    if int(identity.get("local_track_limit", -1)) != 2 or int(identity.get("global_identity_limit", -1)) != 4:
        raise R3Failure("R2G1 identity capacity drift")
    if list(spec.get("candidates", [])) != [
        "W0_current_2s", "W1_short_1s_only", "W2_dualscale_2s_1s",
        "W3_dualscale_ctc_top2", "W4_dualscale_ctc_k4_i3", "W5_short_08s_sensitivity",
    ]:
        raise R3Failure("R2G1 candidate matrix drift")
    return spec, spec_path, sha256_file(spec_path)


load_spec = _load_spec


def _scale_config(spec_or_scale: Mapping[str, Any] | str, scale: str | None = None) -> tuple[str, dict[str, int]]:
    if isinstance(spec_or_scale, str):
        name = spec_or_scale
        values = _SCALE_DEFAULTS.get(name)
    else:
        name = str(scale or "")
        values = spec_or_scale.get(name) if name else None
        if values is None:
            values = spec_or_scale.get("audio", {}).get("scales", {}).get(name)
    if values is None:
        values = _SCALE_DEFAULTS.get(name)
    if values is None:
        raise R3Failure(f"unknown wake window scale: {name}")
    logical = int(values.get("logical_window_samples", 0))
    hop = int(values.get("hop_samples", 0))
    if logical <= 0 or hop <= 0:
        raise R3Failure(f"invalid wake window scale: {name}")
    return name, {"logical_window_samples": logical, "hop_samples": hop}


def window_starts(total_samples: int, logical_window_samples: int, hop_samples: int) -> list[int]:
    """Return deterministic starts with a final right-padded window."""

    total = int(total_samples)
    logical = int(logical_window_samples)
    hop = int(hop_samples)
    if total < 0 or logical <= 0 or hop <= 0:
        raise R3Failure("invalid wake window geometry")
    last = max(0, total - logical)
    starts = list(range(0, last + 1, hop))
    if not starts:
        starts = [0]
    if starts[-1] != last:
        starts.append(last)
    return starts


@dataclass(frozen=True)
class WakeWindow:
    sample_id: str
    scale: str
    window_index: int
    start_sample: int
    logical_samples: int
    valid_samples: int
    separator_input_samples: int
    wav_sha256: str = ""
    technical_status: str = "pending"

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "scale": self.scale,
            "window_index": self.window_index,
            "start_sample": self.start_sample,
            "logical_samples": self.logical_samples,
            "valid_samples": self.valid_samples,
            "separator_input_samples": self.separator_input_samples,
            "wav_sha256": self.wav_sha256,
            "technical_status": self.technical_status,
        }


def generate_window_specs(
    sample_id: str,
    total_samples: int,
    scale: str,
    *,
    wav_sha256: str = "",
    backend_window_samples: int = 32000,
    spec: Mapping[str, Any] | None = None,
    technical_status: str = "pending",
) -> list[dict[str, Any]]:
    source: Mapping[str, Any] = spec if spec is not None else scale
    name, cfg = _scale_config(source, scale if not isinstance(source, str) else None)
    backend = int(backend_window_samples)
    if backend < cfg["logical_window_samples"]:
        raise R3Failure("separator backend window is shorter than logical wake window")
    values: list[dict[str, Any]] = []
    total = int(total_samples)
    for index, start in enumerate(window_starts(total, cfg["logical_window_samples"], cfg["hop_samples"])):
        valid = min(cfg["logical_window_samples"], max(0, total - int(start)))
        values.append(WakeWindow(
            sample_id=str(sample_id),
            scale=name,
            window_index=index,
            start_sample=int(start),
            logical_samples=cfg["logical_window_samples"],
            valid_samples=valid,
            separator_input_samples=backend,
            wav_sha256=str(wav_sha256).upper(),
            technical_status=str(technical_status),
        ).as_dict())
    return values


build_window_manifest = generate_window_specs
generate_windows = generate_window_specs


def valid_region_mask(valid_samples: int, logical_samples: int, backend_samples: int = 32000) -> np.ndarray:
    valid = int(valid_samples)
    logical = int(logical_samples)
    backend = int(backend_samples)
    if backend <= 0 or logical <= 0 or valid < 0 or valid > logical or logical > backend:
        raise R3Failure("invalid valid-region mask geometry")
    mask = np.zeros(backend, dtype=bool)
    mask[:valid] = True
    return mask


make_valid_mask = valid_region_mask


def materialize_window(audio: np.ndarray, window: Mapping[str, Any], *, backend_samples: int = 32000) -> tuple[np.ndarray, np.ndarray]:
    """Extract a window, right-pad to backend size and return its valid mask."""

    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise R3Failure("wake audio must be non-empty and finite")
    start = int(window["start_sample"])
    logical = int(window["logical_samples"])
    backend = int(window.get("separator_input_samples", backend_samples))
    if backend != int(backend_samples) or start < 0 or logical <= 0 or logical > backend:
        raise R3Failure("wake window materialisation geometry drift")
    valid = min(logical, max(0, values.size - start))
    expected = int(window.get("valid_samples", valid))
    if expected != valid:
        raise R3Failure(f"wake window valid sample drift: {valid}/{expected}")
    output = np.zeros(backend, dtype=np.float32)
    if valid:
        output[:valid] = values[start : start + valid]
    return output, valid_region_mask(valid, logical, backend)


extract_window = materialize_window


def masked_values(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    keep = np.asarray(mask, dtype=bool)
    if array.shape[-1] != keep.size:
        raise R3Failure("valid mask length does not match waveform")
    return array[..., keep]


def masked_rms(values: np.ndarray, mask: np.ndarray) -> float:
    selected = masked_values(values, mask)
    if selected.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(selected * selected)))


def raw_relative_recover(
    track_postscaled: np.ndarray,
    raw_rms: float | np.ndarray,
    postscaled_rms: float | np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Recover raw-relative amplitude using the frozen positive-scalar rule."""

    tracks = np.asarray(track_postscaled, dtype=np.float32)
    if tracks.ndim < 2 or tracks.shape[-1] <= 0 or not np.isfinite(tracks).all():
        raise R3Failure("postscaled tracks must be finite and have a time axis")
    raw = np.asarray(raw_rms, dtype=np.float64)
    post = np.asarray(postscaled_rms, dtype=np.float64)
    if np.any(~np.isfinite(raw)) or np.any(~np.isfinite(post)) or np.any(post <= 1e-12):
        raise R3Failure("raw-relative recovery requires finite positive postscaled RMS")
    try:
        result = tracks.astype(np.float64) * (raw / post)[..., None]
    except ValueError as error:
        raise R3Failure("raw-relative RMS shape mismatch") from error
    if valid_mask is not None:
        keep = np.asarray(valid_mask, dtype=bool)
        if keep.size != tracks.shape[-1]:
            raise R3Failure("raw-relative valid mask length mismatch")
        result = np.where(keep, result, 0.0)
    if not np.isfinite(result).all():
        raise R3Failure("raw-relative recovery produced nonfinite values")
    return result.astype(np.float32)


recover_raw_relative = raw_relative_recover


def shared_peak_scale(
    tracks: np.ndarray,
    peak_limit: float = 0.98,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Apply one shared peak gain to a local track pair."""

    values = np.asarray(tracks, dtype=np.float32)
    if values.ndim < 2 or not np.isfinite(values).all() or float(peak_limit) <= 0:
        raise R3Failure("shared peak scaling requires finite tracks and positive limit")
    if valid_mask is None:
        peak = float(np.max(np.abs(values))) if values.size else 0.0
    else:
        selected = masked_values(values, np.asarray(valid_mask, dtype=bool))
        peak = float(np.max(np.abs(selected))) if selected.size else 0.0
    gain = min(1.0, float(peak_limit) / max(peak, 1e-12))
    scaled = (values * gain).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise R3Failure("shared peak scaling produced nonfinite values")
    return scaled, float(gain)


pair_shared_peak_scale = shared_peak_scale


def pair_quality(tracks: np.ndarray, valid_mask: np.ndarray) -> dict[str, Any]:
    values = np.asarray(tracks, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != 2:
        raise R3Failure("pair quality expects shape [2,time]")
    keep = np.asarray(valid_mask, dtype=bool)
    selected = masked_values(values, keep)
    if selected.size == 0:
        return {"technical_valid": False, "technical_reasons": ["EMPTY_VALID_REGION"], "valid_rms": [0.0, 0.0], "peak": 0.0, "duplicate_tracks": False}
    rms = np.sqrt(np.mean(selected * selected, axis=1))
    peak = float(np.max(np.abs(selected)))
    duplicate = bool(np.allclose(selected[0], selected[1], rtol=1e-5, atol=1e-6))
    reasons: list[str] = []
    if not np.isfinite(selected).all():
        reasons.append("NONFINITE")
    if bool(np.all(rms <= 1e-8)):
        reasons.append("SILENT_PAIR")
    if duplicate:
        reasons.append("DUPLICATE_TRACKS")
    return {
        "technical_valid": not reasons,
        "technical_reasons": reasons,
        "valid_rms": [float(value) for value in rms],
        "peak": peak,
        "duplicate_tracks": duplicate,
        "active_fraction": [float(np.mean(np.abs(row) > max(1e-8, 0.05 * float(rms[index])))) for index, row in enumerate(selected)],
    }


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size != a.size:
        return 0.0
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def _wave_cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    count = min(a.size, b.size)
    if count <= 0:
        return 0.0
    a = a[:count] - float(np.mean(a[:count]))
    b = b[:count] - float(np.mean(b[:count]))
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return abs(float(np.dot(a, b) / denominator)) if denominator > 1e-12 else 0.0


def _node_signature(node: Mapping[str, Any]) -> str:
    parts: list[bytes] = [
        str(node.get("scale", "")).encode("utf-8"),
        str(node.get("window_index", 0)).encode("ascii"),
        str(node.get("start_sample", 0)).encode("ascii"),
        str(node.get("wav_sha256", "")).encode("utf-8"),
    ]
    for key in ("campp", "eres", "embedding_campp", "embedding_eres2netv2"):
        if key in node:
            parts.append(np.ascontiguousarray(np.asarray(node[key], dtype=np.float32)).tobytes())
    if "wave" in node:
        parts.append(np.ascontiguousarray(np.asarray(node["wave"], dtype=np.float32)).tobytes())
    return hashlib.sha256(b"|".join(parts)).hexdigest()


def _embedding(node: Mapping[str, Any], first: str, second: str) -> np.ndarray | None:
    value = node.get(first, node.get(second))
    if value is None:
        return None
    return np.asarray(value, dtype=np.float32)


def _association_cfg(spec: Mapping[str, Any] | None) -> dict[str, float | int]:
    identity = (spec or {}).get("identity", {}) if isinstance(spec, Mapping) else {}
    return {
        "cosine_threshold": float(identity.get("association_cosine_threshold", 0.55)),
        "margin": float(identity.get("association_margin", 0.05)),
        "local_limit": int(identity.get("local_track_limit", 2)),
        "global_limit": int(identity.get("global_identity_limit", 4)),
        "max_gap_windows": int(identity.get("max_gap_windows", 2)),
    }


def link_score(left: Mapping[str, Any], right: Mapping[str, Any], spec: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Compute a symmetric, role-blind cross-window association score."""

    cfg = _association_cfg(spec)
    cam_left = _embedding(left, "campp", "embedding_campp")
    cam_right = _embedding(right, "campp", "embedding_campp")
    eres_left = _embedding(left, "eres", "embedding_eres2netv2")
    eres_right = _embedding(right, "eres", "embedding_eres2netv2")
    cam = _cosine(cam_left, cam_right) if cam_left is not None and cam_right is not None else 0.0
    eres = _cosine(eres_left, eres_right) if eres_left is not None and eres_right is not None else 0.0
    available = int(cam_left is not None and cam_right is not None) + int(eres_left is not None and eres_right is not None)
    embedding = (cam + eres) / max(1, available)
    wave = 0.0
    if "wave" in left and "wave" in right:
        wave = _wave_cosine(np.asarray(left["wave"]), np.asarray(right["wave"]))
    activity = min(float(left.get("activity_fraction", left.get("relative_activity_fraction", 0.0))), float(right.get("activity_fraction", right.get("relative_activity_fraction", 0.0))))
    scale_left = str(left.get("scale", ""))
    scale_right = str(right.get("scale", ""))
    gap = abs(int(right.get("window_index", 0)) - int(left.get("window_index", 0))) if scale_left == scale_right else 0
    start_gap = abs(int(right.get("start_sample", 0)) - int(left.get("start_sample", 0)))
    score = 0.90 * embedding + 0.07 * wave + 0.03 * max(0.0, min(1.0, activity))
    if gap > 1:
        score -= 0.02 * min(gap - 1, 3)
    return {
        "score": float(score),
        "campp_cosine": float(cam),
        "eres2netv2_cosine": float(eres),
        "embedding_cosine": float(embedding),
        "overlap_waveform": float(wave),
        "activity_continuity": float(activity),
        "gap_windows": float(gap),
        "start_gap_samples": float(start_gap),
    }


_link_score = link_score


def capacity_markers(nodes: Sequence[Mapping[str, Any]], *, spec: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Mark local (>2 simultaneous) and global (>4 identity) capacity limits."""

    cfg = _association_cfg(spec)
    groups: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for node in nodes:
        technical = bool(node.get("technical_valid", node.get("technical_status", "ok") not in {"failed", "error"}))
        active = bool(node.get("active", node.get("is_active", float(node.get("activity_fraction", node.get("relative_activity_fraction", 0.0))) > 0.0)))
        if technical and active:
            groups[(str(node.get("scale", "")), int(node.get("window_index", 0)))].append(node)
    markers: list[dict[str, Any]] = []
    for (scale, window), values in sorted(groups.items()):
        if len(values) > int(cfg["local_limit"]):
            markers.append({
                "scale": scale,
                "window_index": window,
                "marker": "LOCAL_SOURCE_CAPACITY_EXCEEDED",
                "active_local_tracks": len(values),
                "local_track_limit": int(cfg["local_limit"]),
            })
    return markers


mark_capacity = capacity_markers
detect_capacity = capacity_markers


def _active_node(node: Mapping[str, Any]) -> bool:
    status = str(node.get("technical_status", "ok")).casefold()
    if bool(node.get("technical_valid", True)) is False or status in {"failed", "error", "oom", "timeout"}:
        return False
    return True


def associate_tracks(nodes: Sequence[Mapping[str, Any]], spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Associate local tracks deterministically and retain capacity diagnostics."""

    cfg = _association_cfg(spec)
    clean_nodes = [dict(node) for node in nodes if _active_node(node)]
    ordered_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for node in clean_nodes:
        ordered_groups[(str(node.get("scale", "")), int(node.get("window_index", 0)))].append(node)
    events: list[dict[str, Any]] = []
    for key in sorted(ordered_groups, key=lambda value: (min(int(n.get("start_sample", 0)) for n in ordered_groups[value]), value[0], value[1])):
        events.extend(sorted(ordered_groups[key], key=_node_signature))

    clusters: list[dict[str, Any]] = []
    for node in events:
        proposals: list[tuple[float, str, int, dict[str, float]]] = []
        node_key = (str(node.get("scale", "")), int(node.get("window_index", 0)))
        for index, cluster in enumerate(clusters):
            if node_key in cluster["occupied"]:
                continue
            previous = cluster["nodes"][-1]
            same_scale = str(previous.get("scale", "")) == str(node.get("scale", ""))
            gap = abs(int(node.get("window_index", 0)) - int(previous.get("window_index", 0))) if same_scale else 0
            if same_scale and gap > int(cfg["max_gap_windows"]):
                continue
            if not same_scale and abs(int(node.get("start_sample", 0)) - int(previous.get("start_sample", 0))) > 32000:
                continue
            detail = link_score(previous, node, spec)
            if detail["embedding_cosine"] < float(cfg["cosine_threshold"]):
                continue
            proposals.append((float(detail["score"]), _node_signature(previous), index, detail))
        proposals.sort(key=lambda value: (-value[0], value[1], value[2]))
        assigned = False
        if proposals:
            best = proposals[0]
            ambiguous = len(proposals) > 1 and best[0] - proposals[1][0] < float(cfg["margin"])
            if not ambiguous:
                cluster = clusters[best[2]]
                cluster["nodes"].append(node)
                cluster["edges"].append(best[3])
                cluster["occupied"].add(node_key)
                assigned = True
        if not assigned:
            clusters.append({"nodes": [node], "edges": [], "occupied": {node_key}})

    clusters.sort(key=lambda cluster: (int(cluster["nodes"][0].get("start_sample", 0)), _node_signature(cluster["nodes"][0])))
    assignments: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    for identity_index, cluster in enumerate(clusters):
        identity_id = f"g{identity_index:03d}"
        previous: Mapping[str, Any] | None = None
        margins = []
        for node, edge in zip(cluster["nodes"], [None] + cluster["edges"], strict=True):
            link = None if previous is None else (edge if edge is not None else link_score(previous, node, spec))
            assignments.append({
                "node": node,
                "global_identity_id": identity_id,
                "global_track_id": identity_id,
                "link": link,
            })
            if link is not None:
                margins.append(float(link["score"]))
            previous = node
        identity_rows.append(summarize_identity(identity_id, cluster["nodes"], cluster["edges"], spec=spec))
    assignments.sort(key=lambda row: (int(row["node"].get("start_sample", 0)), str(row["node"].get("scale", "")), _node_signature(row["node"])))
    markers = capacity_markers(clean_nodes, spec=spec)
    if len(clusters) > int(cfg["global_limit"]):
        markers.append({
            "marker": "GLOBAL_IDENTITY_CAPACITY_EXCEEDED",
            "global_identity_count": len(clusters),
            "global_identity_limit": int(cfg["global_limit"]),
        })
    return {
        "assignments": assignments,
        "identities": identity_rows,
        "capacity_markers": markers,
        "global_identity_count": len(clusters),
        "global_identity_limit": int(cfg["global_limit"]),
    }


associate_global_identities = associate_tracks


def _associate_case(nodes: Sequence[Mapping[str, Any]], spec: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Compatibility helper returning only assignment rows."""

    return associate_tracks(nodes, spec)["assignments"]


def summarize_identity(identity_id: str, nodes: Sequence[Mapping[str, Any]], edges: Sequence[Mapping[str, Any]], *, spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = _association_cfg(spec)
    values = list(nodes)
    windows = sorted({int(node.get("window_index", 0)) for node in values})
    active_seconds = sum(float(node.get("active_seconds", node.get("relative_activity_seconds", 0.0))) for node in values)
    cam_vectors = [_embedding(node, "campp", "embedding_campp") for node in values]
    eres_vectors = [_embedding(node, "eres", "embedding_eres2netv2") for node in values]

    def stability(vectors: Sequence[np.ndarray | None]) -> float | None:
        present = [value for value in vectors if value is not None]
        if len(present) < 2:
            return None
        centroid = np.mean(np.stack(present), axis=0)
        return float(min(_cosine(value, centroid) for value in present))

    long_vectors = [_embedding(node, "campp", "embedding_campp") for node in values if str(node.get("scale", "")) == "long_2s"]
    short_vectors = [_embedding(node, "campp", "embedding_campp") for node in values if str(node.get("scale", "")) != "long_2s"]
    cross = [_cosine(left, right) for left in long_vectors for right in short_vectors if left is not None and right is not None]
    all_windows = max(windows, default=0) + 1
    return {
        "global_identity_id": str(identity_id),
        "covered_windows": windows,
        "active_seconds": float(active_seconds),
        "temporal_coverage": float(len(windows) / max(1, all_windows)),
        "campp_stability": stability(cam_vectors),
        "eres2netv2_stability": stability(eres_vectors),
        "long_short_agreement": None if not cross else float(min(cross)),
        "switch_count": max(0, len(values) - 1),
        "association_margin": None if not edges else float(min(float(edge.get("score", 0.0)) - float(cfg["cosine_threshold"]) for edge in edges)),
        "node_count": len(values),
    }


summarize_global_identity = summarize_identity


_BANK_FIELDS = {
    "global_identity_id", "global_track_id", "token_coverage", "ctc_alignment_confidence",
    "ctc_confidence", "campp_stability", "eres2netv2_stability", "stability",
    "active_seconds", "long_short_agreement", "technical_valid", "technical_status",
    "leakage_proxy", "scale", "covered_windows", "rank_score",
}


def _candidate_public(candidate: Mapping[str, Any], score: float, rank_reason: str) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key in _BANK_FIELDS:
        if key in candidate:
            raw = candidate[key]
            if isinstance(raw, np.generic):
                raw = raw.item()
            elif isinstance(raw, np.ndarray):
                raw = raw.astype(float).tolist()
            value[key] = raw
    value.setdefault("global_identity_id", str(candidate.get("global_track_id", "")))
    value["rank_score"] = float(score)
    value["rank_reason"] = str(rank_reason)
    return value


def _score_candidate(candidate: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    coverage = max(0.0, min(1.0, float(candidate.get("token_coverage", candidate.get("wake_phrase_coverage", 0.0)))))
    confidence = max(0.0, min(1.0, float(candidate.get("ctc_alignment_confidence", candidate.get("ctc_confidence", 0.0)))))
    cam = candidate.get("campp_stability", candidate.get("stability"))
    eres = candidate.get("eres2netv2_stability", candidate.get("stability"))
    stability = max(0.0, min(1.0, float(np.mean([float(value) for value in (cam, eres) if value is not None])))) if cam is not None or eres is not None else 0.0
    agreement = max(0.0, min(1.0, float(candidate.get("long_short_agreement", 0.0) or 0.0)))
    active = max(0.0, min(1.0, float(candidate.get("active_seconds", 0.0))))
    components = {"token_coverage": coverage, "ctc_confidence": confidence, "stability": stability, "active_seconds": active, "long_short_agreement": agreement}
    return 0.35 * coverage + 0.20 * confidence + 0.20 * stability + 0.10 * active + 0.15 * agreement, components


def build_enrollment_banks(
    identities: Sequence[Mapping[str, Any]],
    *,
    spec: Mapping[str, Any] | None = None,
    carrier_top_k: int | None = None,
    max_interferers: int | None = None,
) -> dict[str, Any]:
    """Build deterministic carrier/other banks from online identity evidence."""

    identity_cfg = (spec or {}).get("identity", {}) if isinstance(spec, Mapping) else {}
    top_k = int(carrier_top_k if carrier_top_k is not None else identity_cfg.get("carrier_top_k", 2))
    other_limit = int(max_interferers if max_interferers is not None else identity_cfg.get("max_interferer_bank", 3))
    margin = float(identity_cfg.get("association_margin", 0.05))
    scored: list[tuple[float, str, Mapping[str, Any], dict[str, float]]] = []
    for candidate in identities:
        if bool(candidate.get("technical_valid", True)) is False or str(candidate.get("technical_status", "ok")).casefold() in {"failed", "error", "oom", "timeout"}:
            continue
        identifier = str(candidate.get("global_identity_id", candidate.get("global_track_id", "")))
        if not identifier:
            continue
        score, components = _score_candidate(candidate)
        scored.append((score, identifier, candidate, components))
    scored.sort(key=lambda row: (-row[0], -row[2].get("token_coverage", row[2].get("wake_phrase_coverage", 0.0)), row[1]))
    phrase_hits = [row for row in scored if float(row[2].get("token_coverage", row[2].get("wake_phrase_coverage", 0.0))) > 0.0]
    carriers: list[dict[str, Any]] = []
    top2_triggered = False
    if phrase_hits:
        first = phrase_hits[0]
        carriers.append(_candidate_public(first[2], first[0], "highest_token_and_identity_evidence"))
        if len(phrase_hits) > 1 and top_k >= 2:
            second = phrase_hits[1]
            gap = first[0] - second[0]
            both_cover = float(second[2].get("token_coverage", second[2].get("wake_phrase_coverage", 0.0))) > 0.0
            if gap < margin or both_cover:
                carriers.append(_candidate_public(second[2], second[0], "independent_token_coverage_or_close_margin"))
                top2_triggered = True
    carrier_ids = {str(row["global_identity_id"]) for row in carriers}
    others: list[dict[str, Any]] = []
    for score, identifier, candidate, _components in scored:
        if identifier in carrier_ids:
            continue
        others.append(_candidate_public(candidate, score, "stable_noncarrier_identity"))
        if len(others) >= other_limit:
            break
    return {
        "carrier_top1": carriers[0] if carriers else None,
        "carrier_top2": carriers[1] if len(carriers) > 1 else None,
        "carriers": carriers,
        "other_bank": others,
        "top2_triggered": top2_triggered,
        "carrier_count": len(carriers),
        "other_count": len(others),
        "carrier_top_k": top_k,
        "max_interferer_bank": other_limit,
    }


select_enrollment_banks = build_enrollment_banks
build_enrollment_bank = build_enrollment_banks


def duration_census(rows: Sequence[Mapping[str, Any]], *, sample_rate_hz: int = 16000) -> dict[str, Any]:
    durations = [float(row.get("samples", row.get("sample_samples", 0))) / int(sample_rate_hz) for row in rows]
    values = sorted(value for value in durations if math.isfinite(value) and value >= 0)
    if not values:
        return {"rows": 0, "minimum_seconds": None, "median_seconds": None, "p90_seconds": None, "p95_seconds": None, "maximum_seconds": None}
    return {
        "rows": len(values),
        "minimum_seconds": values[0],
        "median_seconds": float(np.quantile(values, 0.5)),
        "p90_seconds": float(np.quantile(values, 0.9)),
        "p95_seconds": float(np.quantile(values, 0.95)),
        "maximum_seconds": values[-1],
    }


def _output_root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["execution"]["output_root"])


def _artifact_path(spec: Mapping[str, Any], name: str) -> Path:
    return _output_root(spec) / name


def _verify_neutral_inputs(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for info in spec["inputs"]["neutral_manifests"]:
        verify = sha256_file(info["path"])
        if verify != str(info["sha256"]).upper():
            raise R3Failure(f"neutral manifest hash drift: {info['name']}")
        values = read_jsonl(info["path"])
        if len(values) != int(info["rows"]):
            raise R3Failure(f"neutral manifest count drift: {info['name']}")
        for row in values:
            required = {"sample_id", "wake_audio_path", "wake_audio_sha256", "wake_text", "command_audio_path", "command_audio_sha256"}
            if set(row) != required:
                raise R3Failure(f"neutral manifest schema drift: {info['name']}")
            sample_id = str(row["sample_id"])
            if sample_id in seen:
                raise R3Failure(f"duplicate neutral sample_id: {sample_id}")
            seen.add(sample_id)
            audio = resolve(row["wake_audio_path"])
            if sha256_file(audio) != str(row["wake_audio_sha256"]).upper():
                raise R3Failure(f"wake audio hash drift: {sample_id}")
            meta = sf.info(audio)
            if meta.samplerate != 16000 or meta.channels != 1 or meta.frames <= 0:
                raise R3Failure(f"wake audio geometry drift: {sample_id}")
            rows.append(dict(row))
    if len(rows) != 1838:
        raise R3Failure(f"R2G1 neutral coverage drift: {len(rows)}")
    assert_trace_clean(rows, set(DEFAULT_FORBIDDEN) - {"source"})
    return rows


def _write_wav_once(path: Path, values: np.ndarray, *, sample_rate: int = 16000, subtype: str = "PCM_16") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise R3Failure(f"invalid waveform for {path}")
    if path.exists():
        existing, rate = sf.read(path, dtype="float32", always_2d=False)
        existing = np.asarray(existing, dtype=np.float32).reshape(-1)
        if int(rate) != int(sample_rate) or existing.shape != array.shape or not np.allclose(existing, array, atol=1.0 / 32768.0 + 1e-7, rtol=0):
            raise R3Failure(f"immutable WAV drift: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.wav")
    try:
        sf.write(temporary, array, sample_rate, subtype=subtype)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _write_npz_once(path: Path, **arrays: Any) -> str:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    payload = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise R3Failure(f"immutable NPZ drift: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temporary.write_bytes(payload)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _read_audio(path: str | Path) -> np.ndarray:
    values, rate = sf.read(resolve(path), dtype="float32", always_2d=False)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if int(rate) != 16000 or values.size == 0 or not np.isfinite(values).all():
        raise R3Failure(f"invalid wake audio: {path}")
    return values


def _track_npz_valid(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as payload:
            required = {"tracks_postscaled", "tracks_raw_relative", "tracks_shared_scaled", "raw_rms", "postscaled_rms", "shared_gain", "valid_samples", "logical_samples"}
            if not required.issubset(set(payload.files)):
                return False
            tracks = np.asarray(payload["tracks_shared_scaled"], dtype=np.float32)
            return tracks.shape == (2, 32000) and np.isfinite(tracks).all()
    except Exception:
        return False


def _short_window_receipt_name(scale: str) -> str:
    return f"R2G1_{scale}_SEPARATION_RECEIPT.json"


def _short_index_name(scale: str) -> str:
    return f"R2G1_{scale}_SEPARATION_INDEX.jsonl"


def _short_manifest_name(scale: str) -> str:
    return f"R2G1_{scale}_TRACK_MANIFEST.jsonl"


def _short_input_root(spec: Mapping[str, Any], scale: str) -> Path:
    return _output_root(spec) / "windows" / scale


def _short_npz_root(spec: Mapping[str, Any], scale: str) -> Path:
    return _output_root(spec) / "raw_rows" / scale


def _short_wav_root(spec: Mapping[str, Any], scale: str) -> Path:
    return _output_root(spec) / "tracks" / scale


def prepare_windows(path: str | Path = DEFAULT_SPEC, scale: str = "short_1s") -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    if scale not in {"short_1s", "sensitivity_08s"}:
        raise R3Failure("prepare-windows only materializes new short scales")
    rows = _verify_neutral_inputs(spec)
    root = _output_root(spec)
    manifest_path = root / f"R2G1_{scale}_WINDOW_MANIFEST.jsonl"
    if manifest_path.is_file():
        existing = read_jsonl(manifest_path)
        if len(existing) != sum(len(generate_window_specs(str(row["sample_id"]), sf.info(resolve(row["wake_audio_path"])).frames, scale, spec=spec)) for row in rows):
            raise R3Failure(f"existing {scale} window manifest count drift")
        return {"status": "R2G1_WAKE_WINDOWS_PREPARED", "scale": scale, "rows": len(existing), "path": str(manifest_path), "sha256": sha256_file(manifest_path), "protocol_sha256": spec_sha}
    output: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        audio = _read_audio(row["wake_audio_path"])
        windows = generate_window_specs(sample_id, audio.size, scale, wav_sha256=str(row["wake_audio_sha256"]), spec=spec)
        for window in windows:
            segment, _mask = materialize_window(audio, window)
            wav_path = _short_input_root(spec, scale) / sample_id / f"w{int(window['window_index']):04d}.wav"
            wav_sha = _write_wav_once(wav_path, segment)
            output.append({**window, "wav_path": str(wav_path), "wav_sha256": wav_sha})
    output.sort(key=lambda item: (str(item["sample_id"]), int(item["window_index"])))
    manifest_sha = write_jsonl_new(manifest_path, output)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_WINDOW_MANIFEST_RECEIPT",
        "status": "R2G1_WAKE_WINDOWS_PREPARED",
        "created_at": utc_now(),
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "scale": scale,
        "rows": len(output),
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(output)},
        "label_free": True,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    write_receipt_once(root / f"R2G1_{scale}_WINDOW_RECEIPT.json", receipt)
    return receipt


def _separate_short_window(wrapper: Any, model: Any, wav_path: Path, valid_samples: int, logical_samples: int, captured: list[np.ndarray], peak_limit: float) -> dict[str, Any]:
    from src.multitrack_semantic_r3_stage_c_i1_separation import _official_with_raw_hook

    import torch

    captured.clear()
    with torch.inference_mode():
        official, raw_full = _official_with_raw_hook(wrapper, model, wav_path, 32000, captured)
    raw_full = np.asarray(raw_full[:, :32000], dtype=np.float32)
    valid = valid_region_mask(int(valid_samples), int(logical_samples), 32000)
    raw_rms = np.sqrt(np.mean(raw_full[:, valid] * raw_full[:, valid], axis=1) + 1e-12).astype(np.float32)
    post_rms = np.sqrt(np.mean(official[:, valid] * official[:, valid], axis=1) + 1e-12).astype(np.float32)
    if np.any(post_rms <= 1e-6) or not np.isfinite(post_rms).all():
        raise R3Failure("short-window separator returned silent track")
    recovered = raw_relative_recover(official, raw_rms, post_rms, valid_mask=valid)
    scaled, gain = shared_peak_scale(recovered, peak_limit, valid_mask=valid)
    quality = pair_quality(scaled, valid)
    if not bool(quality["technical_valid"]):
        raise R3Failure(f"short-window pair quality failure: {quality['technical_reasons']}")
    active_seconds = [float(value) * float(valid_samples) / 16000.0 for value in quality["active_fraction"]]
    return {
        "tracks_postscaled": official.astype(np.float32),
        "tracks_raw_relative": recovered.astype(np.float32),
        "tracks_shared_scaled": scaled.astype(np.float32),
        "raw_rms": raw_rms,
        "postscaled_rms": post_rms,
        "shared_gain": np.asarray(gain, dtype=np.float32),
        "valid_samples": np.asarray(valid_samples, dtype=np.int32),
        "logical_samples": np.asarray(logical_samples, dtype=np.int32),
        "technical_valid": np.asarray(True, dtype=np.bool_),
        "active_seconds": np.asarray(active_seconds, dtype=np.float32),
    }


def separate_short(path: str | Path = DEFAULT_SPEC, scale: str = "short_1s") -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    if scale not in {"short_1s", "sensitivity_08s"}:
        raise R3Failure("separate-short only supports new short scales")
    window_receipt = _artifact_path(spec, f"R2G1_{scale}_WINDOW_RECEIPT.json")
    if not window_receipt.is_file():
        prepare_windows(path, scale)
    receipt_path = _artifact_path(spec, _short_window_receipt_name(scale))
    if receipt_path.is_file():
        return read_json(receipt_path)
    window_manifest_path = _artifact_path(spec, f"R2G1_{scale}_WINDOW_MANIFEST.jsonl")
    windows = read_jsonl(window_manifest_path)
    root = _output_root(spec)
    index_path = _artifact_path(spec, _short_index_name(scale))
    checkpoint_path = _artifact_path(spec, str(spec["execution"]["checkpoint_name"]).replace("<stage>", f"{scale}_SEPARATION"))
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if index_path.is_file():
        for row in read_jsonl(index_path):
            existing[(str(row["sample_id"]), int(row["window_index"]))] = row
    # Rebuild valid rows directly from immutable NPZs when interruption occurs
    # before the final JSONL index is written. This makes resume exact and
    # avoids rerunning completed separator calls.
    for window in windows:
        key = (str(window["sample_id"]), int(window["window_index"]))
        npz_path = _short_npz_root(spec, scale) / str(window["sample_id"]) / f"w{int(window['window_index']):04d}.npz"
        current = existing.get(key)
        if current is None and _track_npz_valid(npz_path):
            existing[key] = {**window, "npz_path": str(npz_path), "npz_sha256": sha256_file(npz_path), "technical_status": "ok", "technical_reasons": [], "local_track_limit": 2}
        elif current is not None and (not current.get("npz_path") or not _track_npz_valid(resolve(current["npz_path"]))):
            existing.pop(key, None)
    pending = [row for row in windows if (str(row["sample_id"]), int(row["window_index"])) not in existing]
    started = time.perf_counter()
    completed = len(windows) - len(pending)
    model = wrapper = None
    device: str | None = None
    try:
        with WriterLock(root, str(spec["execution"]["writer_lock"])):
            if pending:
                from src.multitrack_semantic_r3_stage_c_i1_separation import _load_separator
                separator_spec = {
                    "model": spec["model"],
                }
                wrapper, model, device = _load_separator(separator_spec)
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            write_checkpoint(checkpoint_path, {"schema_version": 1, "artifact_type": "R2G1_WAKE_MULTISCALE_PROGRESS", "updated_at": utc_now(), "protocol_sha256": spec_sha, "scale": scale, "completed_windows": completed, "total_windows": len(windows), "actual_batch": 1, "device": device})
            captured: list[np.ndarray] = []
            for offset, window in enumerate(pending, 1):
                key = (str(window["sample_id"]), int(window["window_index"]))
                npz_path = _short_npz_root(spec, scale) / str(window["sample_id"]) / f"w{int(window['window_index']):04d}.npz"
                try:
                    result = _separate_short_window(wrapper, model, resolve(window["wav_path"]), int(window["valid_samples"]), int(window["logical_samples"]), captured, float(spec["audio"]["shared_peak_limit"]))
                    npz_sha = _write_npz_once(npz_path, **result)
                    current = {**window, "npz_path": str(npz_path), "npz_sha256": npz_sha, "technical_status": "ok", "technical_reasons": [], "local_track_limit": 2}
                except Exception as error:  # noqa: BLE001
                    current = {**window, "npz_path": None, "npz_sha256": None, "technical_status": "failed", "technical_reasons": [type(error).__name__, str(error)[:200]], "local_track_limit": 2}
                    existing[key] = current
                    raise
                existing[key] = current
                completed += 1
                if offset == 1 or offset % max(1, int(spec["execution"]["progress_every_windows"])) == 0:
                    write_checkpoint(checkpoint_path, {"schema_version": 1, "artifact_type": "R2G1_WAKE_MULTISCALE_PROGRESS", "updated_at": utc_now(), "protocol_sha256": spec_sha, "scale": scale, "completed_windows": completed, "total_windows": len(windows), "last_sample_id": str(window["sample_id"]), "last_window_index": int(window["window_index"]), "actual_batch": 1, "device": device})
                    print(json.dumps({"stage": f"R2G1_{scale}_SEPARATION", "done": completed, "total": len(windows), "device": device}, ensure_ascii=False), flush=True)
            ordered = [existing[(str(row["sample_id"]), int(row["window_index"]))] for row in windows]
            index_sha = write_jsonl_new(index_path, ordered)
            receipt = {
                "schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_SEPARATION_RECEIPT", "status": "R2G1_WAKE_MULTISCALE_SHORT_SEPARATION_COMPLETE", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "scale": scale, "rows": len(ordered), "windows": len(ordered), "technical_failures": sum(str(row["technical_status"]) != "ok" for row in ordered), "index": {"path": str(index_path), "sha256": index_sha, "rows": len(ordered)}, "actual_batch": 1, "official_file_call": True, "device": device, "runtime_seconds": time.perf_counter() - started, "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False, "git": git_state(),
            }
            write_receipt_once(receipt_path, receipt)
            return receipt
    except Exception as error:
        no_go = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_NO_GO_RECEIPT", "status": "NO_GO_TECHNICAL", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "scale": scale, "error_type": type(error).__name__, "error_message": str(error)[:500], "completed_windows": completed, "total_windows": len(windows), "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
        no_go_path = _artifact_path(spec, f"R2G1_{scale}_NO_GO_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{os.getpid()}.json")
        write_receipt_once(no_go_path, no_go)
        raise
    finally:
        if model is not None:
            del model
        if wrapper is not None:
            del wrapper
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def materialize_long(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Create a new padding-free long-track manifest from verified R1 rows."""

    spec, spec_path, spec_sha = _load_spec(path)
    receipt_path = _artifact_path(spec, "R2G1_long_2s_TRACK_RECEIPT.json")
    if receipt_path.is_file():
        return read_json(receipt_path)
    rows = _verify_neutral_inputs(spec)
    sample_by_id = {str(row["sample_id"]): row for row in rows}
    r1_spec = read_json("configs/multitrack_a_domain_r1_acoustic_tracks.json")
    r1_root = resolve(r1_spec["materialization"]["output_root"])
    r1_receipt_path = r1_root / r1_spec["materialization"]["receipt"]
    if not r1_receipt_path.is_file():
        raise R3Failure("verified R1 acoustic materialization is missing")
    r1_receipt = read_json(r1_receipt_path)
    if r1_receipt.get("status") != "A_DOMAIN_R1_ALL_ACOUSTIC_TRACKS_MATERIALIZED":
        raise R3Failure("R1 acoustic materialization is not complete")
    info = r1_receipt["combined_manifest"]
    if sha256_file(info["path"]) != str(info["sha256"]).upper():
        raise R3Failure("R1 acoustic combined manifest hash drift")
    acoustic = [row for row in read_jsonl(info["path"]) if str(row.get("stream")) == "wake" and bool(row.get("technical_valid"))]
    expected_windows = sum(int(row["windows"]) for row in read_jsonl("D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/dev/A_DOMAIN_R1_dev_SEPARATION_INDEX.jsonl") if str(row.get("stream")) == "wake")
    expected_windows += sum(int(row["windows"]) for row in read_jsonl("D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/holdout/A_DOMAIN_R1_holdout_SEPARATION_INDEX.jsonl") if str(row.get("stream")) == "wake")
    if len(acoustic) != expected_windows * 2:
        raise R3Failure(f"R1 wake local track coverage drift: {len(acoustic)}/{expected_windows * 2}")
    output: list[dict[str, Any]] = []
    root = _output_root(spec)
    for row in acoustic:
        sample_id = str(row["sample_id"])
        if sample_id not in sample_by_id:
            raise R3Failure(f"R1 wake track has unknown sample: {sample_id}")
        audio_meta = sf.info(resolve(sample_by_id[sample_id]["wake_audio_path"]))
        start = int(row["start_sample"])
        valid = min(32000, max(0, int(audio_meta.frames) - start))
        if valid <= 0:
            continue
        track, rate = sf.read(resolve(row["wav_path"]), dtype="float32", always_2d=False)
        track = np.asarray(track, dtype=np.float32).reshape(-1)
        if int(rate) != 16000 or track.size < valid:
            raise R3Failure(f"R1 long local WAV geometry drift: {row['track_id']}")
        cropped = track[:valid]
        wav_path = root / "tracks" / "long_2s" / sample_id / f"w{int(row['window_index']):04d}_t{int(row['local_track_id'])}.wav"
        wav_sha = _write_wav_once(wav_path, cropped)
        output.append({
            "track_id": str(row["track_id"]), "sample_id": sample_id, "scale": "long_2s", "window_index": int(row["window_index"]), "start_sample": start, "logical_samples": 32000, "valid_samples": valid, "local_track_id": int(row["local_track_id"]), "wav_path": str(wav_path), "wav_sha256": wav_sha, "technical_status": "ok", "technical_valid": True, "active_seconds": float(row.get("relative_activity_seconds", 0.0)), "relative_activity_fraction": float(row.get("relative_activity_fraction", 0.0)), "padding_excluded": True, "parent_track_sha256": str(row["wav_sha256"]).upper(),
        })
    output.sort(key=lambda item: (str(item["sample_id"]), int(item["window_index"]), int(item["local_track_id"])))
    manifest_path = _artifact_path(spec, _short_manifest_name("long_2s"))
    manifest_sha = write_jsonl_new(manifest_path, output)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_LONG_TRACK_RECEIPT", "status": "R2G1_WAKE_LONG_TRACKS_MATERIALIZED", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "rows": len(output), "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(output)}, "parent_r1_manifest": {"path": str(info["path"]), "sha256": str(info["sha256"]).upper()}, "padding_excluded": True, "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
    write_receipt_once(receipt_path, receipt)
    return receipt


def materialize_short_tracks(path: str | Path = DEFAULT_SPEC, scale: str = "short_1s") -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    if scale not in {"short_1s", "sensitivity_08s"}:
        raise R3Failure("materialize-short-tracks only supports short scales")
    receipt_path = _artifact_path(spec, f"R2G1_{scale}_TRACK_RECEIPT.json")
    if receipt_path.is_file():
        return read_json(receipt_path)
    separation_path = _artifact_path(spec, _short_window_receipt_name(scale))
    if not separation_path.is_file():
        separate_short(path, scale)
    separation = read_json(separation_path)
    if separation.get("status") != "R2G1_WAKE_MULTISCALE_SHORT_SEPARATION_COMPLETE":
        raise R3Failure(f"{scale} separation is not complete")
    index_info = separation["index"]
    if sha256_file(index_info["path"]) != str(index_info["sha256"]).upper():
        raise R3Failure(f"{scale} separation index hash drift")
    index = read_jsonl(index_info["path"])
    output: list[dict[str, Any]] = []
    for row in index:
        if str(row["technical_status"]) != "ok":
            continue
        npz_path = resolve(row["npz_path"])
        if sha256_file(npz_path) != str(row["npz_sha256"]).upper():
            raise R3Failure(f"{scale} separation NPZ hash drift")
        with np.load(npz_path, allow_pickle=False) as payload:
            tracks = np.asarray(payload["tracks_shared_scaled"], dtype=np.float32)
            valid = int(np.asarray(payload["valid_samples"]).item())
            logical = int(np.asarray(payload["logical_samples"]).item())
            active_seconds = np.asarray(payload["active_seconds"], dtype=np.float32).reshape(2)
        if tracks.shape != (2, 32000) or not np.isfinite(tracks).all() or not 0 < valid <= logical <= 32000:
            raise R3Failure(f"{scale} separation NPZ geometry drift")
        for local_id in range(2):
            track_id = "r2g1trk_" + hashlib.sha256(f"{spec['protocol_id']}\x1f{row['sample_id']}\x1f{scale}\x1f{row['window_index']}\x1f{local_id}".encode("utf-8")).hexdigest()[:32].upper()
            wav_path = _short_wav_root(spec, scale) / str(row["sample_id"]) / f"w{int(row['window_index']):04d}_t{local_id}.wav"
            wav_sha = _write_wav_once(wav_path, tracks[local_id, :valid])
            output.append({"track_id": track_id, "sample_id": str(row["sample_id"]), "scale": scale, "window_index": int(row["window_index"]), "start_sample": int(row["start_sample"]), "logical_samples": logical, "valid_samples": valid, "local_track_id": local_id, "wav_path": str(wav_path), "wav_sha256": wav_sha, "technical_status": "ok", "technical_valid": True, "active_seconds": float(active_seconds[local_id]), "relative_activity_fraction": float(active_seconds[local_id] / max(valid / 16000.0, 1e-8)), "padding_excluded": True, "parent_npz_path": str(npz_path), "parent_npz_sha256": str(row["npz_sha256"]).upper()})
    output.sort(key=lambda item: (str(item["sample_id"]), int(item["window_index"]), int(item["local_track_id"])))
    manifest_path = _artifact_path(spec, _short_manifest_name(scale))
    manifest_sha = write_jsonl_new(manifest_path, output)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_SHORT_TRACK_RECEIPT", "status": "R2G1_WAKE_SHORT_TRACKS_MATERIALIZED", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "scale": scale, "rows": len(output), "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(output)}, "padding_excluded": True, "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
    write_receipt_once(receipt_path, receipt)
    return receipt


def combine_track_manifests(path: str | Path = DEFAULT_SPEC, include_sensitivity: bool = False) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    final_path = _artifact_path(spec, "R2G1_WAKE_TRACK_MANIFEST.jsonl")
    receipt_path = _artifact_path(spec, "R2G1_WAKE_TRACK_MANIFEST_RECEIPT.json")
    if receipt_path.is_file():
        return read_json(receipt_path)
    materialize_long(path)
    materialize_short_tracks(path, "short_1s")
    if include_sensitivity:
        materialize_short_tracks(path, "sensitivity_08s")
    names = [_short_manifest_name("long_2s"), _short_manifest_name("short_1s")]
    if include_sensitivity:
        names.append(_short_manifest_name("sensitivity_08s"))
    rows: list[dict[str, Any]] = []
    for name in names:
        manifest = _artifact_path(spec, name)
        if not manifest.is_file():
            raise R3Failure(f"missing wake track manifest: {name}")
        rows.extend(read_jsonl(manifest))
    rows.sort(key=lambda item: (str(item["sample_id"]), int(item["start_sample"]), str(item["scale"]), int(item["local_track_id"])))
    if len({str(row["track_id"]) for row in rows}) != len(rows):
        raise R3Failure("duplicate R2G1 wake track id")
    manifest_sha = write_jsonl_new(final_path, rows)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_TRACK_MANIFEST_RECEIPT", "status": "R2G1_WAKE_TRACK_MANIFEST_COMPLETE", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "rows": len(rows), "manifest": {"path": str(final_path), "sha256": manifest_sha, "rows": len(rows)}, "scales": sorted({str(row["scale"]) for row in rows}), "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
    write_receipt_once(receipt_path, receipt)
    return receipt


def _embedding_matrix_valid(matrix: np.ndarray, rows: int, dimension: int = 192) -> None:
    value = np.asarray(matrix, dtype=np.float32)
    if value.shape != (rows, dimension) or not np.isfinite(value).all():
        raise R3Failure(f"R2G1 embedding shape drift: {value.shape}")
    if not np.allclose(np.linalg.norm(value, axis=1), 1.0, atol=1e-4):
        raise R3Failure("R2G1 embeddings are not unit normalized")


def embed_tracks(path: str | Path = DEFAULT_SPEC, backbone: str = "campp", include_sensitivity: bool = False) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    if backbone not in {"campp", "eres2netv2"}:
        raise R3Failure(f"unknown R2G1 embedding backbone: {backbone}")
    combine_track_manifests(path, include_sensitivity)
    manifest_receipt = read_json(_artifact_path(spec, "R2G1_WAKE_TRACK_MANIFEST_RECEIPT.json"))
    manifest_info = manifest_receipt["manifest"]
    manifest = read_jsonl(manifest_info["path"])
    final_path = _output_root(spec) / "embeddings" / backbone / "EMBEDDING_RECEIPT.json"
    if final_path.is_file():
        return read_json(final_path)
    model_cfg = spec["identity"]["backbones"][backbone]
    if sha256_file(model_cfg["checkpoint"]) != str(model_cfg["checkpoint_sha256"]).upper():
        raise R3Failure(f"{backbone} checkpoint hash drift")
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch
    import psutil
    import torch

    root = _output_root(spec) / "embeddings" / backbone
    shard_size = int(spec["execution"]["embedding_shard_rows"])
    ladder = list(map(int, spec["execution"]["embedding_batch_ladder"]))
    current_batch = ladder[0]
    usage: Counter[int] = Counter()
    oom_events: list[dict[str, Any]] = []
    started = time.perf_counter()
    scorer: Any = None
    shards: list[dict[str, Any]] = []
    try:
        with WriterLock(_output_root(spec), f"R2G1_{backbone.upper()}_EMBEDDING_WRITER.lock"):
            scorer = FunASRBatchSpeakerScorer(model=str(model_cfg["model_id"]), device="cuda", batch_input=True)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(manifest), shard_size):
                current = manifest[offset : offset + shard_size]
                end = offset + len(current) - 1
                ids = [str(row["track_id"]) for row in current]
                npz_path = root / "shards" / f"{offset:06d}_{end:06d}.npz"
                shard_receipt_path = root / "shards" / f"{offset:06d}_{end:06d}.receipt.json"
                if shard_receipt_path.is_file():
                    shard_receipt = read_json(shard_receipt_path)
                    if sha256_file(shard_receipt["embedding_shard"]["path"]) != str(shard_receipt["embedding_shard"]["sha256"]).upper() or shard_receipt.get("ids") != ids:
                        raise R3Failure(f"R2G1 embedding shard drift: {backbone}/{offset}")
                    shards.append(shard_receipt)
                    continue
                paths = [resolve(row["wav_path"]) for row in current]
                if any(not item.is_file() for item in paths):
                    raise R3Failure(f"missing embedding WAV: {backbone}/{offset}")
                attempted: list[int] = []
                while True:
                    attempted.append(current_batch)
                    try:
                        embedded = embed_paths_true_batch(scorer, paths, current_batch)
                        break
                    except RuntimeError as error:
                        message = str(error).casefold()
                        if not any(alias in message for alias in ("out of memory", "cudaerrmemoryallocation", "unable to find an engine")):
                            raise
                        index = ladder.index(current_batch)
                        if index + 1 >= len(ladder):
                            raise R3Failure(f"R2G1 {backbone} embedding OOM at batch=1") from error
                        oom_events.append({"batch": current_batch, "error_sha256": sha256_bytes(str(error).encode("utf-8"))})
                        current_batch = ladder[index + 1]
                        gc.collect()
                        torch.cuda.empty_cache()
                matrix = np.stack([embedded[str(item.resolve())] for item in paths]).astype(np.float32)
                _embedding_matrix_valid(matrix, len(ids), 192)
                shard_sha = _write_npz_once(npz_path, ids=np.asarray(ids), embeddings=matrix)
                usage[current_batch] += len(ids)
                shard_receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_EMBEDDING_SHARD_RECEIPT", "status": "R2G1_WAKE_EMBEDDING_SHARD_COMPLETE", "created_at": utc_now(), "protocol_sha256": spec_sha, "backbone": backbone, "offset_range": [offset, end], "rows": len(ids), "ids": ids, "actual_batch": current_batch, "attempted_batches": attempted, "embedding_shard": {"path": str(npz_path), "sha256": shard_sha, "rows": len(ids)}}
                write_receipt_once(shard_receipt_path, shard_receipt)
                shards.append(shard_receipt)
                write_checkpoint(_output_root(spec) / "embeddings" / backbone / "PROGRESS.json", {"schema_version": 1, "artifact_type": "R2G1_WAKE_EMBEDDING_PROGRESS", "updated_at": utc_now(), "protocol_sha256": spec_sha, "backbone": backbone, "completed_tracks": min(end + 1, len(manifest)), "total_tracks": len(manifest), "actual_batch": current_batch})
                print(json.dumps({"stage": f"R2G1_{backbone}_EMBEDDING", "done": min(end + 1, len(manifest)), "total": len(manifest), "batch": current_batch}, ensure_ascii=False), flush=True)
            receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_EMBEDDING_RECEIPT", "status": "R2G1_WAKE_EMBEDDINGS_COMPLETE", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "backbone": backbone, "rows": len(manifest), "dimension": 192, "shards": [{"receipt_path": str(root / "shards" / f"{int(shard['offset_range'][0]):06d}_{int(shard['offset_range'][1]):06d}.receipt.json"), "receipt_sha256": sha256_file(root / "shards" / f"{int(shard['offset_range'][0]):06d}_{int(shard['offset_range'][1]):06d}.receipt.json"), **shard["embedding_shard"]} for shard in shards], "batch_usage": {str(k): int(v) for k, v in sorted(usage.items())}, "oom_events": oom_events, "runtime_seconds": time.perf_counter() - started, "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 1048576.0) if torch.cuda.is_available() else 0.0, "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 1048576.0) if torch.cuda.is_available() else 0.0, "rss_mb": float(psutil.Process().memory_info().rss / 1048576.0), "research_throughput_only": True, "official_efficiency_batch": 1, "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
            write_receipt_once(final_path, receipt)
            return receipt
    finally:
        if scorer is not None:
            del scorer
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _embedding_map_from_receipt(receipt: Mapping[str, Any]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for shard in receipt["shards"]:
        with np.load(resolve(shard["path"]), allow_pickle=False) as payload:
            ids = payload["ids"].astype(str).tolist()
            matrix = payload["embeddings"].astype(np.float32)
        _embedding_matrix_valid(matrix, len(ids), int(receipt.get("dimension", 192)))
        result.update({str(identifier): vector for identifier, vector in zip(ids, matrix, strict=True)})
    if len(result) != int(receipt["rows"]):
        raise R3Failure("R2G1 embedding coverage drift")
    return result


def associate_global(path: str | Path = DEFAULT_SPEC, include_sensitivity: bool = False) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    receipt_path = _artifact_path(spec, "R2G1_WAKE_ASSOCIATION_RECEIPT.json")
    if receipt_path.is_file():
        return read_json(receipt_path)
    combine_track_manifests(path, include_sensitivity)
    manifest_receipt = read_json(_artifact_path(spec, "R2G1_WAKE_TRACK_MANIFEST_RECEIPT.json"))
    manifest = read_jsonl(manifest_receipt["manifest"]["path"])
    cam_receipt = read_json(_output_root(spec) / "embeddings" / "campp" / "EMBEDDING_RECEIPT.json")
    eres_receipt = read_json(_output_root(spec) / "embeddings" / "eres2netv2" / "EMBEDDING_RECEIPT.json")
    cam = _embedding_map_from_receipt(cam_receipt)
    eres = _embedding_map_from_receipt(eres_receipt)
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest:
        identifier = str(row["track_id"])
        if identifier not in cam or identifier not in eres:
            raise R3Failure(f"missing embedding for wake track: {identifier}")
        by_sample[str(row["sample_id"])].append({**row, "campp": cam[identifier], "eres": eres[identifier], "active": float(row.get("active_seconds", 0.0)) > 0.05, "activity_fraction": float(row.get("relative_activity_fraction", 0.0))})
    assignment_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    for sample_id in sorted(by_sample):
        result = associate_tracks(by_sample[sample_id], spec)
        for assignment in result["assignments"]:
            node = assignment["node"]
            assignment_rows.append({"sample_id": sample_id, "global_identity_id": str(assignment["global_identity_id"]), "track_id": str(node["track_id"]), "scale": str(node["scale"]), "window_index": int(node["window_index"]), "start_sample": int(node["start_sample"]), "local_track_id": int(node["local_track_id"]), "link_score": None if assignment.get("link") is None else float(assignment["link"]["score"]), "active_seconds": float(node.get("active_seconds", 0.0)), "technical_status": str(node.get("technical_status", "ok"))})
        for identity in result["identities"]:
            identity_rows.append({"sample_id": sample_id, **identity})
        for marker in result["capacity_markers"]:
            markers.append({"sample_id": sample_id, **marker})
    association_path = _artifact_path(spec, "R2G1_WAKE_ASSOCIATION.jsonl")
    identities_path = _artifact_path(spec, "R2G1_WAKE_IDENTITIES.jsonl")
    markers_path = _artifact_path(spec, "R2G1_WAKE_CAPACITY_MARKERS.jsonl")
    association_sha = write_jsonl_new(association_path, assignment_rows)
    identity_sha = write_jsonl_new(identities_path, identity_rows)
    marker_sha = write_jsonl_new(markers_path, markers)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_ASSOCIATION_RECEIPT", "status": "R2G1_WAKE_GLOBAL_ASSOCIATION_COMPLETE", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "assignments": {"path": str(association_path), "sha256": association_sha, "rows": len(assignment_rows)}, "identities": {"path": str(identities_path), "sha256": identity_sha, "rows": len(identity_rows)}, "capacity_markers": {"path": str(markers_path), "sha256": marker_sha, "rows": len(markers)}, "samples": len(by_sample), "global_identity_count_histogram": {str(k): int(v) for k, v in sorted(__import__("collections").Counter(int(row["node_count"]) for row in identity_rows).items())}, "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
    write_receipt_once(receipt_path, receipt)
    return receipt


def _load_ctc_wrapper() -> Any:
    from src.multitrack_semantic_r3_stage_c import _load_firered

    ctc_spec = read_json("configs/multitrack_semantic_r3_stage_c_wake_ctc.json")
    # The legacy wake-CTC artifact predates the shared FireRed loader and
    # omits its decode fields.  Keep the preregistered deterministic decode
    # settings explicit at this adapter boundary instead of mutating that
    # historical config file.
    firered = dict(ctc_spec.get("firered", {}))
    firered.setdefault("beam_size", 3)
    firered.setdefault("nbest", 1)
    ctc_spec["firered"] = firered
    return _load_firered(ctc_spec)


def _align_ctc_one(wrapper: Any, sample_id: str, audio_path: str | Path, audio_sha256: str, wake_text: str) -> dict[str, Any]:
    import torch
    import torchaudio
    from src.multitrack_semantic_r3_stage_c import ctc_token_runs, project_frame_span_to_samples

    text_value = str(wake_text or "").strip()
    if not text_value:
        return {"sample_id": sample_id, "wake_text": text_value, "alignment_status": "empty_text", "token_spans": [], "alignment_confidence": 0.0}
    tokens, raw_ids = wrapper.tokenizer.tokenize(text_value, replace_punc=True)
    token_ids = [int(value) for value in raw_ids]
    if not token_ids or any(int(value) == 0 for value in token_ids):
        return {"sample_id": sample_id, "wake_text": text_value, "alignment_status": "invalid_tokens", "token_spans": [], "alignment_confidence": 0.0}
    source = resolve(audio_path)
    if sha256_file(source) != str(audio_sha256).upper():
        raise R3Failure(f"CTC wake hash drift: {sample_id}")
    info = sf.info(source)
    feats, lengths, _, _, ordered_ids = wrapper.feat_extractor([str(source)], [sample_id])
    if feats is None or lengths is None or list(map(str, ordered_ids)) != [sample_id]:
        raise R3Failure(f"FireRed feature extraction drift: {sample_id}")
    feats = feats.cuda()
    lengths = lengths.cuda()
    if wrapper.config.use_half:
        feats = feats.bfloat16() if torch.cuda.is_bf16_supported() else feats.half()
    with torch.inference_mode():
        enc_outputs, enc_lengths, _ = wrapper.model.encoder(feats, lengths)
        log_probs = wrapper.model.ctc(enc_outputs).float()
        frame_count = int(enc_lengths[0].item())
        target = torch.tensor(token_ids, dtype=torch.long, device=log_probs.device).unsqueeze(0)
        if frame_count <= len(token_ids):
            raise R3Failure(f"CTC target/frame geometry drift: {sample_id}")
        alignment, path_scores = torchaudio.functional.forced_align(log_probs[:, :frame_count], target, blank=0)
    alignment_ids = [int(value) for value in alignment[0].detach().cpu().tolist()]
    runs = ctc_token_runs(alignment_ids, blank_id=0)
    spans: list[dict[str, Any]] = []
    cursor = 0
    score_values = path_scores[0].detach().float().cpu().numpy()
    for token_index, token_id in enumerate(token_ids):
        selected = None
        for run in runs[cursor:]:
            if int(run["token_id"]) == token_id:
                selected = run
                break
            cursor += 1
        if selected is None:
            return {"sample_id": sample_id, "wake_text": text_value, "alignment_status": "token_path_mismatch", "token_spans": [], "alignment_confidence": 0.0}
        cursor = runs.index(selected, cursor) + 1
        start_sample, end_sample = project_frame_span_to_samples(int(selected["frame_start"]), int(selected["frame_end"]), frame_count, int(info.frames))
        local_scores = score_values[int(selected["frame_start"]): int(selected["frame_end"])]
        spans.append({"token_index": token_index, "token_id": token_id, "frame_start": int(selected["frame_start"]), "frame_end": int(selected["frame_end"]), "start_sample": start_sample, "end_sample": end_sample, "confidence": float(np.mean(local_scores)) if local_scores.size else 0.0})
    return {"sample_id": sample_id, "wake_text": text_value, "alignment_status": "ok", "token_spans": spans, "alignment_confidence": float(np.mean([float(row["confidence"]) for row in spans])) if spans else 0.0, "encoder_frame_count": frame_count, "audio_samples": int(info.frames)}


def align_wake_text(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    receipt_path = _artifact_path(spec, "R2G1_WAKE_CTC_ATTRIBUTION_RECEIPT.json")
    if receipt_path.is_file():
        return read_json(receipt_path)
    rows = _verify_neutral_inputs(spec)
    association_path = _artifact_path(spec, "R2G1_WAKE_ASSOCIATION_RECEIPT.json")
    if not association_path.is_file():
        associate_global(path)
    association_receipt = read_json(association_path)
    assignments = read_jsonl(association_receipt["assignments"]["path"])
    identities = read_jsonl(association_receipt["identities"]["path"])
    track_receipt = read_json(_artifact_path(spec, "R2G1_WAKE_TRACK_MANIFEST_RECEIPT.json"))
    tracks = {str(row["track_id"]): row for row in read_jsonl(track_receipt["manifest"]["path"])}
    assignments_by_identity: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in assignments:
        assignments_by_identity[(str(row["sample_id"]), str(row["global_identity_id"]))].append(row)
    identities_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in identities:
        identities_by_sample[str(row["sample_id"])].append(row)
    started = time.perf_counter()
    wrapper = None
    alignments: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    try:
        with WriterLock(_output_root(spec), str(spec["execution"]["writer_lock"])):
            wrapper = _load_ctc_wrapper()
            for index, row in enumerate(rows, 1):
                alignment = _align_ctc_one(wrapper, str(row["sample_id"]), row["wake_audio_path"], str(row["wake_audio_sha256"]), str(row.get("wake_text", "")))
                alignments.append(alignment)
                spans = alignment["token_spans"]
                token_count = len(spans)
                for identity in identities_by_sample.get(str(row["sample_id"]), []):
                    members = assignments_by_identity.get((str(row["sample_id"]), str(identity["global_identity_id"])), [])
                    per_token: list[float] = []
                    for span in spans:
                        total_energy = 0.0
                        own_energy = 0.0
                        for assignment in assignments_by_identity.get((str(row["sample_id"]), str(identity["global_identity_id"])), []):
                            track = tracks[str(assignment["track_id"])]
                            wav, rate = sf.read(resolve(track["wav_path"]), dtype="float32", always_2d=False)
                            wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                            if int(rate) != 16000:
                                raise R3Failure(f"track sample-rate drift: {assignment['track_id']}")
                            local_start = max(0, int(span["start_sample"]) - int(track["start_sample"]))
                            local_end = min(wav.size, int(span["end_sample"]) - int(track["start_sample"]))
                            if local_end <= local_start:
                                continue
                            energy = float(np.mean(np.square(wav[local_start:local_end].astype(np.float64))))
                            own_energy += energy
                        for other_identity in identities_by_sample.get(str(row["sample_id"]), []):
                            for assignment in assignments_by_identity.get((str(row["sample_id"]), str(other_identity["global_identity_id"])), []):
                                track = tracks[str(assignment["track_id"])]
                                wav, rate = sf.read(resolve(track["wav_path"]), dtype="float32", always_2d=False)
                                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                                local_start = max(0, int(span["start_sample"]) - int(track["start_sample"]))
                                local_end = min(wav.size, int(span["end_sample"]) - int(track["start_sample"]))
                                if local_end > local_start:
                                    total_energy += float(np.mean(np.square(wav[local_start:local_end].astype(np.float64))))
                        per_token.append(float(own_energy / total_energy) if total_energy > 1e-12 else 0.0)
                    evidence.append({"sample_id": str(row["sample_id"]), "global_identity_id": str(identity["global_identity_id"]), "token_coverage": float(np.mean(per_token)) if per_token else 0.0, "covered_token_count": int(sum(value >= 0.5 for value in per_token)), "token_count": token_count, "ctc_alignment_confidence": float(alignment.get("alignment_confidence", 0.0)), "alignment_status": str(alignment.get("alignment_status", "failed")), "campp_stability": identity.get("campp_stability"), "eres2netv2_stability": identity.get("eres2netv2_stability"), "stability": identity.get("campp_stability"), "active_seconds": float(identity.get("active_seconds", 0.0)), "long_short_agreement": identity.get("long_short_agreement"), "technical_valid": True, "technical_status": "ok" if alignment.get("alignment_status") == "ok" else "alignment_fallback"})
                if index == 1 or index % 10 == 0:
                    write_checkpoint(_output_root(spec) / "R2G1_CTC_PROGRESS.json", {"schema_version": 1, "artifact_type": "R2G1_WAKE_CTC_PROGRESS", "updated_at": utc_now(), "protocol_sha256": spec_sha, "completed_rows": index, "total_rows": len(rows)})
                    print(json.dumps({"stage": "R2G1_WAKE_CTC_ATTRIBUTION", "done": index, "total": len(rows)}, ensure_ascii=False), flush=True)
            align_path = _artifact_path(spec, "R2G1_WAKE_CTC_ALIGNMENT.jsonl")
            evidence_path = _artifact_path(spec, "R2G1_WAKE_TOKEN_ATTRIBUTION.jsonl")
            align_sha = write_jsonl_new(align_path, alignments)
            evidence_sha = write_jsonl_new(evidence_path, evidence)
            receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_CTC_ATTRIBUTION_RECEIPT", "status": "R2G1_WAKE_CTC_TOKEN_ATTRIBUTION_COMPLETE", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "alignment": {"path": str(align_path), "sha256": align_sha, "rows": len(alignments)}, "token_attribution": {"path": str(evidence_path), "sha256": evidence_sha, "rows": len(evidence)}, "alignment_success_rows": sum(str(row.get("alignment_status")) == "ok" for row in alignments), "alignment_failure_rows": sum(str(row.get("alignment_status")) != "ok" for row in alignments), "runtime_seconds": time.perf_counter() - started, "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
            write_receipt_once(receipt_path, receipt)
            return receipt
    except Exception as error:  # noqa: BLE001
        no_go = {
            "schema_version": 1,
            "artifact_type": "XH202615_R2G1_WAKE_CTC_NO_GO_RECEIPT",
            "status": "NO_GO_TECHNICAL",
            "created_at": utc_now(),
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "error_type": type(error).__name__,
            "error_message": str(error)[:500],
            "dataset_a_label_access": 0,
            "new_cer_rr": False,
            "formal_default_modified": False,
        }
        no_go_path = _artifact_path(spec, f"R2G1_WAKE_CTC_NO_GO_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{os.getpid()}.json")
        write_receipt_once(no_go_path, no_go)
        raise
    finally:
        if wrapper is not None:
            del wrapper
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _candidate_evidence(evidence: Sequence[Mapping[str, Any]], assignments: Sequence[Mapping[str, Any]], strategy: str) -> dict[str, list[dict[str, Any]]]:
    identity_scales: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in assignments:
        identity_scales[(str(row["sample_id"]), str(row["global_identity_id"]))].add(str(row["scale"]))
    selected: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence:
        key = (str(row["sample_id"]), str(row["global_identity_id"]))
        scales = identity_scales.get(key, set())
        if strategy == "long" and scales and scales <= {"long_2s"}:
            selected[str(row["sample_id"])].append(dict(row))
        elif strategy == "short" and scales and scales <= {"short_1s"}:
            selected[str(row["sample_id"])].append(dict(row))
        elif strategy == "dual":
            selected[str(row["sample_id"])].append(dict(row))
        elif strategy == "long_sensitivity" and scales and scales <= {"long_2s", "sensitivity_08s"} and "sensitivity_08s" in scales:
            selected[str(row["sample_id"])].append(dict(row))
    return selected


def build_candidate_banks(path: str | Path = DEFAULT_SPEC, include_sensitivity: bool = False) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    candidate_receipt_path = _artifact_path(spec, "R2G1_CANDIDATE_BANKS_RECEIPT.json")
    if candidate_receipt_path.is_file():
        return read_json(candidate_receipt_path)
    attribution_path = _artifact_path(spec, "R2G1_WAKE_CTC_ATTRIBUTION_RECEIPT.json")
    if not attribution_path.is_file():
        align_wake_text(path)
    attribution = read_json(attribution_path)
    evidence = read_jsonl(attribution["token_attribution"]["path"])
    association = read_json(_artifact_path(spec, "R2G1_WAKE_ASSOCIATION_RECEIPT.json"))
    assignments = read_jsonl(association["assignments"]["path"])
    neutral = _verify_neutral_inputs(spec)
    sample_ids = [str(row["sample_id"]) for row in neutral]
    strategies = {
        "W0_current_2s": ("long", 1, 0),
        "W1_short_1s_only": ("short", 1, 0),
        "W2_dualscale_2s_1s": ("dual", 1, 0),
        "W3_dualscale_ctc_top2": ("dual", 2, 0),
        "W4_dualscale_ctc_k4_i3": ("dual", 2, 3),
        # The sensitivity ablation is the preregistered 2.0 s stable branch
        # plus 0.8/0.4 s windows; it must not silently become the 1.0 s dual
        # candidate when the sensitivity manifest is absent.
        "W5_short_08s_sensitivity": ("long_sensitivity", 2, 3),
    }
    manifest_infos: dict[str, Any] = {}
    for candidate, (mode, top_k, other_limit) in strategies.items():
        selected = _candidate_evidence(evidence, assignments, mode)
        output: list[dict[str, Any]] = []
        for sample_id in sample_ids:
            values = selected.get(sample_id, [])
            bank = build_enrollment_banks(values, spec=spec, carrier_top_k=top_k, max_interferers=other_limit or int(spec["identity"]["max_interferer_bank"]))
            output.append({"sample_id": sample_id, "candidate": candidate, "selection_mode": mode, "carriers": bank["carriers"], "other_bank": bank["other_bank"], "carrier_count": int(bank["carrier_count"]), "other_count": int(bank["other_count"]), "top2_triggered": bool(bank["top2_triggered"]), "identity_count": len(values), "capacity_fallback": any(str(marker.get("sample_id")) == sample_id for marker in read_jsonl(association["capacity_markers"]["path"]))})
        output_path = _artifact_path(spec, f"R2G1_{candidate}_ENROLLMENT_BANK.jsonl")
        output_sha = write_jsonl_new(output_path, output)
        manifest_infos[candidate] = {"path": str(output_path), "sha256": output_sha, "rows": len(output), "carrier_rows": sum(int(row["carrier_count"]) > 0 for row in output), "top2_rows": sum(bool(row["top2_triggered"]) for row in output)}
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_CANDIDATE_BANKS_RECEIPT", "status": "R2G1_WAKE_CANDIDATE_BANKS_SEALED", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "candidates": manifest_infos, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False, "evidence_class": "A_ADAPTED_POSTHOC_DIAGNOSTIC"}
    write_receipt_once(candidate_receipt_path, receipt)
    return receipt


def freeze_candidates(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    banks = build_candidate_banks(path)
    freeze_path = _artifact_path(spec, "R2G1_DOWNSTREAM_CANDIDATES_FREEZE_RECEIPT.json")
    if freeze_path.is_file():
        return read_json(freeze_path)
    for candidate, info in banks["candidates"].items():
        if sha256_file(info["path"]) != str(info["sha256"]).upper():
            raise R3Failure(f"candidate bank hash drift: {candidate}")
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_DOWNSTREAM_CANDIDATE_FREEZE_RECEIPT", "status": "R2G1_DOWNSTREAM_CANDIDATES_FROZEN_BEFORE_LABEL_JOIN", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "runner_sha256": sha256_file(RUNNER_PATH), "test_sha256": sha256_file(TEST_PATH), "candidate_banks": banks["candidates"], "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False, "formal_default_profile": "v5_post_block"}
    write_receipt_once(freeze_path, receipt)
    return receipt


def synthetic_smoke() -> dict[str, Any]:
    """Bounded CPU-only smoke for geometry, association and bank contracts."""

    audio = np.linspace(-0.2, 0.2, 25000, dtype=np.float32)
    windows = generate_window_specs("opaque", audio.size, "short_1s", wav_sha256="AA")
    extracted, mask = materialize_window(audio, windows[-1])
    if extracted.size != 32000 or int(mask.sum()) != int(windows[-1]["valid_samples"]):
        raise R3Failure("wake synthetic window smoke failed")
    vector_a = np.array([1.0, 0.0], dtype=np.float32)
    vector_b = np.array([0.0, 1.0], dtype=np.float32)
    nodes = [
        {"scale": "short_1s", "window_index": 0, "start_sample": 0, "wav_sha256": "A0", "campp": vector_a, "eres": vector_a, "active": True},
        {"scale": "short_1s", "window_index": 1, "start_sample": 8000, "wav_sha256": "A1", "campp": vector_a, "eres": vector_a, "active": True},
        {"scale": "short_1s", "window_index": 1, "start_sample": 8000, "wav_sha256": "B1", "campp": vector_b, "eres": vector_b, "active": True},
    ]
    association = associate_tracks(nodes)
    if association["global_identity_count"] != 2:
        raise R3Failure("wake synthetic association smoke failed")
    banks = build_enrollment_banks([
        {"global_identity_id": "g000", "token_coverage": 1.0, "ctc_confidence": 0.9, "stability": 0.9, "active_seconds": 1.0},
        {"global_identity_id": "g001", "token_coverage": 0.6, "ctc_confidence": 0.8, "stability": 0.8, "active_seconds": 0.8},
    ])
    if not banks["carriers"]:
        raise R3Failure("wake synthetic bank smoke failed")
    return {
        "status": "R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_PASS",
        "window_count": len(windows),
        "global_identity_count": association["global_identity_count"],
        "carrier_count": banks["carrier_count"],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    protected: dict[str, str] = {}
    for name, expected in spec.get("protected_files", {}).items():
        observed = sha256_file(name)
        if observed != str(expected).upper():
            raise R3Failure(f"protected file hash drift: {name}")
        protected[str(name)] = observed
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT",
        "status": "R2G1_WAKE_MULTISCALE_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "protected_files": protected,
        "scales": spec["audio"]["scales"],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    root = resolve(spec["execution"]["output_root"])
    return {"receipt": receipt, "path": str(root / "R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT.json"), "sha256": write_receipt_once(root / "R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT.json", receipt)}


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    root = resolve(spec["execution"]["output_root"])
    audit_path = root / "R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT.json"
    smoke_path = root / "R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_RECEIPT.json"
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("R2G1 audit and synthetic smoke are required before freeze")
    audit_receipt = read_json(audit_path)
    if audit_receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("R2G1 audit protocol hash drift")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT",
        "status": "R2G1_WAKE_MULTISCALE_FROZEN_BEFORE_GPU",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    return {"receipt": receipt, "sha256": write_receipt_once(root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT.json", receipt)}


def freeze_v2(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Bind the executable runner after an append-only implementation repair."""

    spec, spec_path, spec_sha = _load_spec(path)
    root = _output_root(spec)
    audit_path = root / "R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT.json"
    smoke_path = root / "R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_RECEIPT.json"
    prior_path = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT.json"
    if not audit_path.is_file() or not smoke_path.is_file() or not prior_path.is_file():
        raise R3Failure("R2G1 predecessor audit/smoke/freeze receipts are required")
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V2", "status": "R2G1_WAKE_MULTISCALE_FROZEN_BEFORE_GPU_V2", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "protocol_path": str(spec_path), "runner_sha256": sha256_file(RUNNER_PATH), "test_sha256": sha256_file(TEST_PATH), "predecessor_freeze_receipt_sha256": sha256_file(prior_path), "audit_receipt_sha256": sha256_file(audit_path), "synthetic_smoke_receipt_sha256": sha256_file(smoke_path), "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
    target = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V2.json"
    return {"receipt": receipt, "sha256": write_receipt_once(target, receipt)}


def freeze_v3(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Bind the resumable GPU runner after the Windows atomic-write repair."""

    spec, spec_path, spec_sha = _load_spec(path)
    root = _output_root(spec)
    predecessors = [root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V2.json", root / "R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT.json", root / "R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_RECEIPT.json"]
    if any(not value.is_file() for value in predecessors):
        raise R3Failure("R2G1 V2 predecessor receipts are required")
    receipt = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V3", "status": "R2G1_WAKE_MULTISCALE_FROZEN_BEFORE_GPU_V3", "created_at": utc_now(), "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "protocol_path": str(spec_path), "runner_sha256": sha256_file(RUNNER_PATH), "test_sha256": sha256_file(TEST_PATH), "predecessor_freeze_receipt_sha256": sha256_file(predecessors[0]), "audit_receipt_sha256": sha256_file(predecessors[1]), "synthetic_smoke_receipt_sha256": sha256_file(predecessors[2]), "role_key_access": 0, "dataset_a_label_access": 0, "new_cer_rr": False, "formal_default_modified": False}
    target = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V3.json"
    return {"receipt": receipt, "sha256": write_receipt_once(target, receipt)}


def freeze_v4(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Bind the preregistered sensitivity-candidate selection repair."""

    spec, spec_path, spec_sha = _load_spec(path)
    root = _output_root(spec)
    predecessor = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V3.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 V3 predecessor receipt is required")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V4",
        "status": "R2G1_WAKE_MULTISCALE_FROZEN_BEFORE_SENSITIVITY_CANDIDATE_V4",
        "created_at": utc_now(),
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V4.json"
    return {"receipt": receipt, "sha256": write_receipt_once(target, receipt)}


def freeze_v5(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Bind the NPZ resume-validation repair as an append-only receipt."""

    spec, spec_path, spec_sha = _load_spec(path)
    root = _output_root(spec)
    predecessor = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V4.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 V4 predecessor receipt is required")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V5",
        "status": "R2G1_WAKE_MULTISCALE_FROZEN_BEFORE_RESUMABLE_SCALE_V5",
        "created_at": utc_now(),
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V5.json"
    return {"receipt": receipt, "sha256": write_receipt_once(target, receipt)}


def freeze_v6(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Bind atomic-replace retry and NPZ resume recovery repairs."""

    spec, spec_path, spec_sha = _load_spec(path)
    root = _output_root(spec)
    predecessor = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V5.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 V5 predecessor receipt is required")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V6",
        "status": "R2G1_WAKE_MULTISCALE_FROZEN_BEFORE_RESUMABLE_RECOVERY_V6",
        "created_at": utc_now(),
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = root / "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT_V6.json"
    return {"receipt": receipt, "sha256": write_receipt_once(target, receipt)}


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    root = resolve(spec["execution"]["output_root"])
    names = ["R2G1_WAKE_MULTISCALE_AUDIT_RECEIPT.json", "R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_RECEIPT.json", "R2G1_WAKE_MULTISCALE_FREEZE_RECEIPT.json"]
    return {
        "protocol": str(spec_path),
        "protocol_sha256": spec_sha,
        "output_root": str(root),
        "artifacts": {name: {"exists": (root / name).is_file(), "sha256": sha256_file(root / name) if (root / name).is_file() else None} for name in names},
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "freeze-v2", "freeze-v3", "freeze-v4", "freeze-v5", "freeze-v6", "status", "prepare-windows", "separate-short", "materialize-long", "materialize-short-tracks", "combine-tracks", "embed", "associate", "align", "enroll", "freeze-candidates"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--scale", choices=("short_1s", "sensitivity_08s"), default="short_1s")
    parser.add_argument("--backbone", choices=("campp", "eres2netv2"), default="campp")
    parser.add_argument("--include-sensitivity", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "synthetic-smoke":
        spec, _path, spec_sha = _load_spec(args.spec)
        root = resolve(spec["execution"]["output_root"])
        smoke = {"schema_version": 1, "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_RECEIPT", "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha, "created_at": utc_now(), **synthetic_smoke()}
        result = {"receipt": smoke, "sha256": write_receipt_once(root / "R2G1_WAKE_MULTISCALE_SYNTHETIC_SMOKE_RECEIPT.json", smoke)}
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "freeze-v2":
        result = freeze_v2(args.spec)
    elif args.command == "freeze-v3":
        result = freeze_v3(args.spec)
    elif args.command == "freeze-v4":
        result = freeze_v4(args.spec)
    elif args.command == "freeze-v5":
        result = freeze_v5(args.spec)
    elif args.command == "freeze-v6":
        result = freeze_v6(args.spec)
    elif args.command == "prepare-windows":
        result = prepare_windows(args.spec, args.scale)
    elif args.command == "separate-short":
        result = separate_short(args.spec, args.scale)
    elif args.command == "materialize-long":
        result = materialize_long(args.spec)
    elif args.command == "materialize-short-tracks":
        result = materialize_short_tracks(args.spec, args.scale)
    elif args.command == "combine-tracks":
        result = combine_track_manifests(args.spec, args.include_sensitivity)
    elif args.command == "embed":
        result = embed_tracks(args.spec, args.backbone, args.include_sensitivity)
    elif args.command == "associate":
        result = associate_global(args.spec, args.include_sensitivity)
    elif args.command == "align":
        result = align_wake_text(args.spec)
    elif args.command == "enroll":
        result = build_candidate_banks(args.spec, args.include_sensitivity)
    elif args.command == "freeze-candidates":
        result = freeze_candidates(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
