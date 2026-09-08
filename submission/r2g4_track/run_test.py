#!/usr/bin/env python3
"""Offline, model-agnostic submission harness for the R2G4 track.

The parsing/CLI path deliberately contains no eager project model imports.  A
runtime is injected with ``--backend module:factory`` (or a Python file path),
which keeps the official input/output contract testable before the real inference
engine is connected.

Input may be JSONL or JSON (an array, ``{"results": [...]}``, ``{"rows": [...]}``,
or a single sample object).  The emitted official payload is:

    {"result": {"results": [{"id": <original id>, "content": ""}],
                "final_cer": "", "duration": "0.000000"}}

With the organizer-compatible ``--profile`` switch, ``result`` additionally
contains ``avg_dur``, ``cpu_mem`` and ``gpu_mem``.  The sidecar runtime report
contains the more precise P50/P95 and peak memory fields.

Only ``id`` and ``content`` are emitted for each result.  Labels and other local
evaluation fields are never passed to the backend or copied to output.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import platform
import sys
import tempfile
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence


SCHEMA_VERSION = 1
FORBIDDEN_INPUT_FIELDS = {
    "label",
    "labels",
    "cer",
    "ref_chars",
    "reference",
    "reference_text",
    "识别文本",
    "split",
    "pos",
    "neg",
    "class",
    "speaker",
    "target",
    "interferer",
}
ID_SCALAR_TYPES = (str, int, float, bool)
MISSING = object()
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")

# The organizer may import these two functions directly instead of invoking the
# CLI.  Keep the context process-local and never expose labels through it.
_OFFICIAL_RUNTIME: Any = None
CONFIG: dict[str, Any] = {}


def load_config(path: str | Path | None) -> dict[str, Any]:
    """Compatibility helper matching the organizer's global CONFIG hook."""

    global CONFIG
    if path is None or str(path).strip() == "":
        CONFIG = {}
        return CONFIG
    candidate = Path(str(path)).expanduser()
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessError(f"invalid config {candidate}: {exc}") from exc
    if not isinstance(payload, dict):
        raise HarnessError("config must be a JSON object")
    CONFIG = dict(payload)
    return dict(CONFIG)


def _official_backend_config(model_path: Any, device: Any) -> dict[str, Any]:
    """Flatten the official CONFIG envelope for the local runtime factory."""

    values = dict(CONFIG)
    nested = values.get("backend_config")
    if isinstance(nested, Mapping):
        merged = dict(nested)
        merged.update({key: value for key, value in values.items() if key != "backend_config"})
        values = merged
    # These envelope controls belong to the harness, not the model runtime.
    for key in ("backend", "runtime", "output", "fallback", "id_mode", "output_format", "allow_network"):
        values.pop(key, None)
    if not isinstance(values.get("models"), Mapping) or not values.get("models"):
        values.pop("models", None)
    values["model_path"] = str(model_path)
    values["device"] = str(device)
    return values


def load_model(model_path, device):
    """Official adapter required by the leaderboard runner."""

    global _OFFICIAL_RUNTIME
    try:
        from .runtime.r2g4_runtime import load_model as _load_model
    except ImportError:  # direct ``python run_test.py`` package layout
        from runtime.r2g4_runtime import load_model as _load_model

    if CONFIG:
        try:
            from .runtime.r2g4_runtime import factory as _factory
        except ImportError:  # direct ``python run_test.py`` package layout
            from runtime.r2g4_runtime import factory as _factory
        _OFFICIAL_RUNTIME = _factory(_official_backend_config(model_path, device))
        try:
            _OFFICIAL_RUNTIME.load()
        except Exception as exc:
            # Keep the official process alive so infer_model can emit the
            # required empty-text fallback and expose the failure in reports.
            _OFFICIAL_RUNTIME.r2_error = getattr(_OFFICIAL_RUNTIME, "r2_error", None) or (
                f"load:{type(exc).__name__}: {exc}"
            )
            _OFFICIAL_RUNTIME.v5_error = getattr(_OFFICIAL_RUNTIME, "v5_error", None) or "unavailable_after_configured_load_failure"
    else:
        _OFFICIAL_RUNTIME = _load_model(model_path, device)
    return _OFFICIAL_RUNTIME


def infer_model(model, device=None, sample=None, input_data=None):
    """Official single-sample adapter.

    Accepts the historical ``infer_model(model, device, sample)`` form and the
    2026-09 announcement form ``infer_model(input_data)`` after ``load_model``.
    """

    try:
        from .runtime.r2g4_runtime import infer_model as _infer_model
    except ImportError:  # direct ``python run_test.py`` package layout
        from runtime.r2g4_runtime import infer_model as _infer_model

    payload = input_data if input_data is not None else sample
    runtime = model
    runtime_device = device
    if payload is None and isinstance(model, Mapping) and device is None:
        payload = model
        runtime = _OFFICIAL_RUNTIME
        runtime_device = None
    elif payload is None and isinstance(device, Mapping):
        payload = device
        runtime_device = None
    if runtime is None:
        runtime = _OFFICIAL_RUNTIME
    if runtime is None:
        raise HarnessError("load_model() must be called before infer_model(input_data)")
    if runtime_device is None:
        runtime_device = getattr(runtime, "device", None) or "auto"
    if isinstance(payload, Mapping):
        value = dict(payload)
        # The official script passes the original Chinese field names.  The
        # runtime also accepts the normalized harness names, so map both.
        value.setdefault("wake_audio_path", value.get("唤醒音频") or value.get("wakeup_audio"))
        value.setdefault(
            "command_audio_path",
            value.get("待识别音频") or value.get("识别音频") or value.get("command_audio"),
        )
        value.setdefault("wake_text", value.get("唤醒文本") or value.get("wakeup_text") or "")
    else:
        raise HarnessError("sample must be a mapping")
    return _infer_model(runtime, str(runtime_device), value)


class HarnessError(RuntimeError):
    """Raised for an invalid input or an invalid runtime contract."""


class InferenceTimeout(HarnessError):
    """Raised when the optional per-sample watchdog expires."""


class RuntimeProtocol(Protocol):
    """Minimal runtime interface accepted by :class:`RuntimeAdapter`."""

    def predict(self, sample: Mapping[str, Any]) -> Any:
        ...


@dataclass(frozen=True)
class InputSample:
    """A label-free sample passed to the injected runtime.

    ``id`` retains the JSON type from the input.  The raw relative audio strings
    are retained for runtime diagnostics, while resolved paths are supplied in
    separate fields.  No unrecognised input keys are copied into this object.
    """

    id: Any
    wake_audio: str | None
    wake_text: str
    command_audio: str | None
    wake_audio_path: str | None
    command_audio_path: str | None
    index: int

    def as_runtime_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "wake_audio": self.wake_audio,
            "wake_text": self.wake_text,
            "command_audio": self.command_audio,
            "wake_audio_path": self.wake_audio_path,
            "command_audio_path": self.command_audio_path,
            "index": self.index,
        }


class StubRuntime:
    """Small deterministic runtime used by demos and no-model smoke tests.

    ``config`` supports ``content`` (a fixed result), ``echo_wake_text`` and
    ``fail_indices``.  The default output is empty, which is the safest fallback.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    @staticmethod
    def _configured_id(value: Any, candidates: Any) -> bool:
        if not isinstance(candidates, (list, tuple, set)):
            return False
        # JSON object keys are strings, while list values may retain scalar
        # types.  Accept both representations without changing the output ID.
        return any(item == value or str(item) == str(value) for item in candidates)

    def predict(self, sample: Mapping[str, Any]) -> str:
        index = int(sample.get("index", -1))
        fail_indices = self.config.get("fail_indices", [])
        try:
            indexed_failure = index in {int(v) for v in fail_indices}
        except (TypeError, ValueError):
            indexed_failure = False
        if indexed_failure or self._configured_id(sample.get("id"), self.config.get("fail_ids", [])):
            raise RuntimeError(f"stub failure at index {index}")
        content_by_id = self.config.get("content_by_id", {})
        if isinstance(content_by_id, Mapping):
            sample_id = sample.get("id")
            for key in (sample_id, str(sample_id)):
                if key in content_by_id:
                    return str(content_by_id[key] or "")
        if self.config.get("echo_wake_text"):
            return str(sample.get("wake_text") or "")
        return str(self.config.get("content", self.config.get("default_content", "")) or "")

    def fallback(self, sample: Mapping[str, Any], error: BaseException) -> str:
        return str(self.config.get("fallback_content", "") or "")


class _CallableRuntime:
    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn

    def predict(self, sample: Mapping[str, Any]) -> Any:
        return self.fn(sample)


def _id_key(value: Any) -> str:
    """Return the official internal comparison key while preserving output IDs."""

    if isinstance(value, float) and not math.isfinite(value):
        raise HarnessError("id must not be NaN or infinity")
    return str(value)


def _scalar_id(value: Any, index: int) -> Any:
    if value is MISSING or value is None:
        return index
    if not isinstance(value, ID_SCALAR_TYPES):
        raise HarnessError(f"row {index}: id must be a JSON scalar, got {type(value).__name__}")
    _id_key(value)
    return value


def _first(row: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return default


def _text(value: Any, field: str, index: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    raise HarnessError(f"row {index}: {field} must be text or null")


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise HarnessError(f"cannot read input: {path}: {exc}") from exc
    if not raw.strip():
        return []

    # JSONL is detected line-by-line first.  This also accepts a .json file that
    # contains one object per line, which is common in the official fixtures.
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 1:
        parsed_lines: list[dict[str, Any]] = []
        line_mode = True
        for line_no, line in enumerate(lines, 1):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                line_mode = False
                break
            if not isinstance(item, dict):
                raise HarnessError(f"input JSONL line {line_no} must be an object")
            parsed_lines.append(item)
        if line_mode:
            return parsed_lines

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"input is neither valid JSONL nor JSON: {exc}") from exc
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = None
        for key in ("results", "rows", "samples", "data", "items"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                rows = candidate
                break
        if rows is None:
            # Accept the same envelope emitted by this harness when it is used
            # as a replay source, while still treating a scalar ``result`` as a
            # normal sample field.
            result = payload.get("result")
            if isinstance(result, dict) and isinstance(result.get("results"), list):
                rows = result["results"]
        if rows is None:
            rows = [payload]
    else:
        raise HarnessError("JSON input must be an object or an array")
    output: list[dict[str, Any]] = []
    for index, item in enumerate(rows):
        if not isinstance(item, dict):
            raise HarnessError(f"input row {index} must be an object")
        output.append(item)
    return output


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_audio(
    value: Any,
    *,
    data_root: Path | None,
    allow_external_paths: bool,
    require_audio: bool,
    index: int,
    field: str,
) -> tuple[str | None, str | None]:
    if value is None or value == "":
        if require_audio:
            raise HarnessError(f"row {index}: missing {field}")
        return None, None
    if not isinstance(value, str):
        raise HarnessError(f"row {index}: {field} must be a path string")
    raw = value
    candidate = Path(value)
    is_absolute = candidate.is_absolute()
    if data_root is not None and not is_absolute:
        resolved = (data_root / candidate).resolve()
    else:
        # Absolute paths are part of the organizer's accepted input contract.
        # The data-root containment guard applies to relative paths; an
        # explicit absolute path is already fully qualified by the caller.
        resolved = candidate.resolve()
    if data_root is not None and not is_absolute and not allow_external_paths and not _within(resolved, data_root):
        raise HarnessError(f"row {index}: {field} escapes data root: {value}")
    if require_audio and not resolved.is_file():
        raise HarnessError(f"row {index}: {field} does not exist: {resolved}")
    return raw, str(resolved)


def parse_samples(
    input_path: str | Path,
    *,
    data_root: str | Path | None = None,
    id_mode: str = "preserve",
    allow_external_paths: bool = False,
    require_audio: bool = False,
    limit: int | None = None,
) -> tuple[list[InputSample], dict[str, Any]]:
    """Parse and validate a JSON/JSONL manifest without exposing labels."""

    path = Path(input_path).resolve()
    if not path.is_file():
        raise HarnessError(f"input does not exist: {path}")
    root = Path(data_root).resolve() if data_root is not None else None
    if limit is not None and limit < 0:
        raise HarnessError("limit must be non-negative")
    raw_rows = _read_json_rows(path)
    if limit is not None:
        raw_rows = raw_rows[:limit]
    seen: set[str] = set()
    samples: list[InputSample] = []
    forbidden_count = 0
    id_types: Counter[str] = Counter()
    for index, row in enumerate(raw_rows):
        raw_id = row.get("id", row.get("row_id", row.get("sample_id", MISSING)))
        value = _scalar_id(raw_id, index)
        if id_mode == "string":
            value = str(value)
        elif id_mode != "preserve":
            raise HarnessError(f"unknown id mode: {id_mode}")
        key = _id_key(value)
        if key in seen:
            raise HarnessError(f"duplicate input id at row {index}: {value!r}")
        seen.add(key)
        id_types[type(value).__name__] += 1
        for key_name in FORBIDDEN_INPUT_FIELDS:
            if key_name in row:
                forbidden_count += 1
        wake_raw, wake_resolved = _resolve_audio(
            _first(row, ("唤醒音频", "wakeup_audio", "wake_audio", "wake_audio_path", "wake")),
            data_root=root,
            allow_external_paths=allow_external_paths,
            require_audio=require_audio,
            index=index,
            field="wake_audio",
        )
        command_raw, command_resolved = _resolve_audio(
            _first(row, ("待识别音频", "识别音频", "command_audio", "command_audio_path", "audio", "wav")),
            data_root=root,
            allow_external_paths=allow_external_paths,
            require_audio=require_audio,
            index=index,
            field="command_audio",
        )
        samples.append(
            InputSample(
                id=value,
                wake_audio=wake_raw,
                wake_text=_text(_first(row, ("唤醒文本", "wakeup_text", "wake_text"), ""), "wake_text", index),
                command_audio=command_raw,
                wake_audio_path=wake_resolved,
                command_audio_path=command_resolved,
                index=index,
            )
        )
    return samples, {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(samples),
        "id_type_counts": dict(sorted(id_types.items())),
        "forbidden_input_field_occurrences": forbidden_count,
        "labels_exposed_to_backend": False,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    """Atomically replace ``path`` after flushing file contents to disk."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".partial", dir=str(target.parent))
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
        try:
            directory_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Windows does not permit opening directories this way; the replace
            # itself is still atomic on the supported filesystems.
            pass
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_write_json(path: str | Path, payload: Any) -> None:
    atomic_write_bytes(path, _json_bytes(payload))


def _load_config(value: str | Path | None) -> dict[str, Any]:
    if value is None:
        return {}
    text = str(value)
    candidate = Path(text)
    try:
        candidate_exists = candidate.is_file()
    except OSError:
        candidate_exists = False
    if candidate_exists:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HarnessError(f"invalid backend config {candidate}: {exc}") from exc
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HarnessError("--backend-config must be a JSON object or a JSON file") from exc
    if not isinstance(payload, dict):
        raise HarnessError("backend config must be a JSON object")
    return payload


def _load_harness_config(value: str | Path | None) -> dict[str, Any]:
    """Load the isolated harness profile.

    ``config.json`` beside this file is the default when present.  A caller can
    select another JSON file (or provide an inline JSON object) with ``--config``.
    Missing default config is allowed so the single-file Docker image remains
    usable with its example config only; an explicitly named missing config is an
    error.
    """

    explicit = value is not None
    candidate = DEFAULT_CONFIG_PATH if value is None else Path(str(value)).expanduser()
    try:
        candidate_exists = candidate.is_file()
    except OSError:
        candidate_exists = False
    if candidate_exists:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HarnessError(f"invalid harness config {candidate}: {exc}") from exc
    else:
        if not explicit:
            return {}
        try:
            payload = json.loads(str(value))
        except json.JSONDecodeError as exc:
            raise HarnessError(f"harness config does not exist or is not JSON: {value}") from exc
    if not isinstance(payload, dict):
        raise HarnessError("harness config must be a JSON object")
    return payload


def _backend_from_harness_config(config: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Translate the human-facing profile config into backend arguments."""

    runtime = config.get("runtime")
    runtime_map: Mapping[str, Any] = runtime if isinstance(runtime, Mapping) else {}
    configured_backend = config.get("backend")
    backend = str(configured_backend) if configured_backend else ""
    if not backend:
        kind = runtime_map.get("kind", "stub")
        callable_spec = runtime_map.get("callable")
        if isinstance(kind, str) and kind not in {"", "stub", "builtin:stub", "module", "python"}:
            if isinstance(callable_spec, str) and callable_spec and ":" not in kind:
                backend = f"{kind}:{callable_spec}"
            else:
                backend = kind
        elif isinstance(callable_spec, str) and ":" in callable_spec:
            backend = callable_spec
        elif "models" in config or str(config.get("profile", "")).lower() in {
            "r2g3_track_fixed",
            "r2g4_track_fixed",
        }:
            backend = "runtime.r2g4_runtime:factory"
        else:
            backend = "stub"

    backend_config: dict[str, Any] = {}
    configured = config.get("backend_config")
    if configured is not None:
        if not isinstance(configured, Mapping):
            raise HarnessError("harness config backend_config must be an object")
        backend_config.update(configured)

    # Also accept a compact config object containing backend fields directly;
    # this keeps ``--config '{"content":"..."}'`` useful in small smoke tests.
    for key in ("content", "content_by_id", "fail_ids", "fail_indices", "echo_wake_text", "fallback_content"):
        if key in config:
            backend_config.setdefault(key, config[key])

    # A model-specific config (for example ``config/r2g4.json``) may be passed
    # directly with an explicit backend.  Preserve its unknown scalar/object
    # settings instead of silently reducing it to the harness envelope.
    envelope_keys = {
        "schema_version",
        "backend",
        "backend_config",
        "runtime",
        "fallback",
        "output",
        "id_mode",
        "profile",
        "output_format",
        "allow_external_paths",
        "require_audio",
        "allow_network",
        "limit",
        "notes",
    }
    for key, value in config.items():
        if key not in envelope_keys:
            backend_config.setdefault(str(key), value)
    if "profile" in config:
        backend_config.setdefault("profile", config["profile"])

    # Keep the profile schema stable while mapping its runtime names to the
    # deliberately small StubRuntime contract.  Explicit backend_config values
    # win over these defaults.
    if "default_content" in runtime_map:
        backend_config.setdefault("content", runtime_map["default_content"])
    for key in ("content", "content_by_id", "fail_ids", "fail_indices", "echo_wake_text"):
        if key in runtime_map:
            backend_config.setdefault(key, runtime_map[key])
    fallback = config.get("fallback")
    if isinstance(fallback, Mapping):
        fallback_content = fallback.get("content", "") if fallback.get("enabled", True) else ""
        backend_config.setdefault("fallback_content", fallback_content)
    return backend, backend_config


def _load_target(spec: str) -> Any:
    if ":" not in spec:
        raise HarnessError("backend must be 'module:attribute' or 'path.py:attribute'")
    module_name, attribute = spec.rsplit(":", 1)
    if not module_name or not attribute:
        raise HarnessError(f"invalid backend spec: {spec}")
    if module_name.endswith(".py") or Path(module_name).is_file():
        path = Path(module_name).expanduser().resolve()
        if not path.is_file():
            raise HarnessError(f"backend file does not exist: {path}")
        module_spec = importlib.util.spec_from_file_location("r2g4_injected_backend", path)
        if module_spec is None or module_spec.loader is None:
            raise HarnessError(f"cannot import backend file: {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            # When invoked as ``python -m submission.r2g4_track.run_test``, a
            # sibling runtime is package-qualified rather than top-level.
            package_name = __package__ or ""
            qualified = f"{package_name}.{module_name}" if package_name and not module_name.startswith(f"{package_name}.") else ""
            if not qualified:
                raise HarnessError(f"cannot import backend module {module_name}: {exc}") from exc
            try:
                module = importlib.import_module(qualified)
            except Exception as qualified_exc:
                raise HarnessError(f"cannot import backend module {module_name}: {qualified_exc}") from qualified_exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise HarnessError(f"backend attribute not found: {spec}") from exc


def _construct_backend(spec: str, config: Mapping[str, Any]) -> Any:
    if spec in ("", "stub", "builtin:stub"):
        return StubRuntime(config)
    target = _load_target(spec)
    if inspect.isclass(target):
        try:
            return target(config)
        except TypeError:
            return target()
    if callable(target):
        # Factories conventionally accept config.  A plain prediction function
        # is also accepted when it has one positional parameter.
        try:
            candidate = target(config)
        except TypeError:
            candidate = target
        if hasattr(candidate, "predict") or hasattr(candidate, "run") or hasattr(candidate, "__call__"):
            return candidate
        return _CallableRuntime(target)
    return target


class RuntimeAdapter:
    """Loads an injected backend and normalizes its prediction/fallback hooks."""

    def __init__(self, spec: str = "stub", config: Mapping[str, Any] | None = None) -> None:
        self.spec = spec
        self.config = dict(config or {})
        self.runtime: Any = None
        self.load_seconds = 0.0
        self.load_error: str | None = None
        self.watchdog_tainted = False

    def load(self) -> None:
        started = time.perf_counter()
        try:
            self.runtime = _construct_backend(self.spec, self.config)
            hook = getattr(self.runtime, "load", None)
            if callable(hook):
                hook()
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.runtime = None
        finally:
            self.load_seconds = time.perf_counter() - started

    @staticmethod
    def _content(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, Mapping):
            for key in ("content", "text", "result", "output"):
                if key in value:
                    return RuntimeAdapter._content(value[key])
            raise HarnessError("backend mapping result lacks content/text/result/output")
        if isinstance(value, (tuple, list)) and value:
            return RuntimeAdapter._content(value[0])
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float, bool)):
            return str(value)
        raise HarnessError(f"backend returned unsupported value: {type(value).__name__}")

    def predict(self, sample: Mapping[str, Any]) -> str:
        if self.watchdog_tainted:
            raise InferenceTimeout("backend disabled after a previous sample timeout")
        if self.runtime is None:
            raise HarnessError(self.load_error or "backend unavailable")
        method = getattr(self.runtime, "predict", None)
        if not callable(method):
            method = getattr(self.runtime, "run", None)
        if not callable(method) and callable(self.runtime):
            method = self.runtime
        if not callable(method):
            raise HarnessError("backend must expose predict(sample), run(sample), or __call__(sample)")
        return self._content(method(sample))

    def fallback(self, sample: Mapping[str, Any], error: BaseException) -> str:
        if self.runtime is not None:
            method = getattr(self.runtime, "fallback", None)
            if callable(method):
                try:
                    return self._content(method(sample, error))
                except TypeError:
                    try:
                        return self._content(method(sample))
                    except Exception:
                        pass
                except Exception:
                    pass
        return self._content(self.config.get("fallback_content", ""))

    def mark_watchdog_timeout(self) -> None:
        # A native call may still be unwinding after the daemon worker is
        # detached.  Prevent later samples from entering the same backend and
        # running concurrently with that call; fallback remains available.
        self.watchdog_tainted = True

    def close(self) -> None:
        if self.runtime is None:
            return
        method = getattr(self.runtime, "close", None)
        if callable(method):
            try:
                method()
            except Exception:
                pass


def _memory_snapshot() -> dict[str, int | str | None]:
    """Return portable process RSS and, where available, peak working set."""

    current: int | None = None
    peak: int | None = None
    source = "unavailable"
    try:
        import psutil  # type: ignore

        info = psutil.Process(os.getpid()).memory_info()
        current = int(getattr(info, "rss", 0) or 0)
        source = "psutil"
    except Exception:
        pass
    try:
        import resource  # type: ignore

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak = value if platform.system() == "Darwin" else value * 1024
        source = "resource" if current is None else f"{source}+resource"
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            get_current_process = ctypes.windll.kernel32.GetCurrentProcess
            get_current_process.restype = wintypes.HANDLE
            get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_process_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            get_process_memory_info.restype = wintypes.BOOL
            process = get_current_process()
            ok = get_process_memory_info(process, ctypes.byref(counters), counters.cb)
            if ok and int(counters.WorkingSetSize) > 0:
                current = int(counters.WorkingSetSize)
                peak = int(counters.PeakWorkingSetSize) or peak
                source = "win32"
        except Exception:
            pass
    return {"rss_current_bytes": current, "rss_peak_bytes": peak, "source": source}


def _reset_gpu_peak() -> None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _gpu_memory_snapshot(requested_device: str | None = None) -> dict[str, int | str | bool | None]:
    if requested_device is not None and not str(requested_device).lower().startswith("cuda"):
        return {"available": False, "device": None, "allocated_peak_bytes": None, "reserved_peak_bytes": None}
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return {"available": False, "device": None, "allocated_peak_bytes": None, "reserved_peak_bytes": None}
        torch.cuda.synchronize()
        device = torch.cuda.current_device()
        return {
            "available": True,
            "device": f"cuda:{device}",
            "allocated_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
            "reserved_peak_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    except Exception as exc:
        return {"available": False, "device": None, "error": f"{type(exc).__name__}: {exc}"}


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(float(v) for v in values)

    def q(fraction: float) -> float:
        index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
        return ordered[index]

    return {
        "mean": sum(ordered) / len(ordered),
        "p50": q(0.50),
        "p95": q(0.95),
        "max": ordered[-1],
    }


def _runtime_stats(runtime: Any) -> dict[str, Any]:
    """Expose only prediction/runtime counters, never model or label rows."""

    if runtime is None:
        return {}
    result: dict[str, Any] = {}
    stats = getattr(runtime, "stats", None)
    if stats is not None:
        if hasattr(stats, "__dict__"):
            values = dict(vars(stats))
        elif isinstance(stats, Mapping):
            values = dict(stats)
        else:
            values = {}
        for key in ("r2_calls", "v5_calls", "fallback_calls", "errors"):
            if key in values:
                value = values[key]
                result[key] = list(value[-20:]) if key == "errors" and isinstance(value, list) else value
    for key in ("r2_error", "v5_error"):
        if hasattr(runtime, key):
            value = getattr(runtime, key)
            if value:
                result[key] = str(value)
    trace = getattr(getattr(runtime, "r2", None), "last_trace", None)
    if isinstance(trace, Mapping) and trace:
        # The trace is useful for diagnosing the final sample, but do not copy
        # audio paths, IDs, or any evaluation fields into the report.
        allowed = {
            "profile",
            "aggregate_score",
            "threshold",
            "accepted",
            "window_count",
            "track_scores",
            "decode_reason",
            "iteration_id",
        }
        result["last_trace"] = {key: trace[key] for key in allowed if key in trace}
    return result


def _predict_with_watchdog(adapter: RuntimeAdapter, sample: Mapping[str, Any], timeout_seconds: float | None) -> str:
    """Run one prediction with a best-effort watchdog.

    Python threads cannot forcibly interrupt a native CUDA call on Windows. A
    timed-out row nevertheless follows the deterministic fallback path and is
    recorded; deployments requiring hard-kill semantics can replace this small
    adapter with a process worker without changing the official contract.
    """

    if timeout_seconds is None or timeout_seconds <= 0:
        return adapter.predict(sample)
    result: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            result.put((True, adapter.predict(sample)))
        except BaseException as exc:  # propagate backend failures to caller
            result.put((False, exc))

    thread = threading.Thread(target=worker, name="r2g4-watchdog", daemon=True)
    thread.start()
    thread.join(timeout=float(timeout_seconds))
    if thread.is_alive():
        adapter.mark_watchdog_timeout()
        raise InferenceTimeout(f"sample inference exceeded {timeout_seconds:.3f}s")
    try:
        succeeded, value = result.get_nowait()
    except queue.Empty as exc:  # defensive guard for a backend that exits silently
        raise HarnessError("watchdog worker returned no result") from exc
    if not succeeded:
        raise value
    return str(value)


def _ensure_distinct_paths(input_path: Path, output_path: Path, report_path: Path) -> None:
    input_resolved = input_path.resolve()
    if output_path.resolve() == report_path.resolve():
        raise HarnessError("output path and runtime report path must differ")
    for candidate in (output_path, report_path):
        if candidate.resolve() == input_resolved:
            raise HarnessError("output/report path must differ from input path")


def run_harness(
    *,
    input_path: str | Path,
    output_path: str | Path,
    runtime_report_path: str | Path | None = None,
    data_root: str | Path | None = None,
    backend: str = "stub",
    backend_config: Mapping[str, Any] | None = None,
    id_mode: str = "preserve",
    allow_external_paths: bool = False,
    require_audio: bool = False,
    limit: int | None = None,
    profile: str = "full",
    profile_enabled: bool = False,
    output_format: str = "official",
    allow_network: bool = False,
    sample_timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Run the harness and atomically write prediction and runtime report."""

    input_resolved = Path(input_path).resolve()
    output_resolved = Path(output_path).resolve()
    report_resolved = Path(runtime_report_path).resolve() if runtime_report_path else output_resolved.with_name(output_resolved.stem + ".runtime.json")
    _ensure_distinct_paths(input_resolved, output_resolved, report_resolved)
    if not allow_network:
        # Force the boundary even when the parent process exported a permissive
        # value.  Network access is opt-in through the explicit CLI flag.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["MODELSCOPE_OFFLINE"] = "1"

    _reset_gpu_peak()

    started = time.perf_counter()
    samples, input_info = parse_samples(
        input_resolved,
        data_root=data_root,
        id_mode=id_mode,
        allow_external_paths=allow_external_paths,
        require_audio=require_audio,
        limit=limit,
    )
    adapter = RuntimeAdapter(backend, backend_config)
    adapter.load()
    profile_memory = _memory_snapshot() if profile_enabled else None
    profile_gpu_memory = _gpu_memory_snapshot(str((backend_config or {}).get("device", "cpu"))) if profile_enabled else None
    result_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    status_counts: Counter[str] = Counter()
    errors: list[dict[str, Any]] = []
    fallback_count = 0
    timeout_count = 0
    inference_started = time.perf_counter()
    try:
        for sample in samples:
            sample_dict = sample.as_runtime_dict()
            one_started = time.perf_counter()
            status = "ok"
            try:
                content = _predict_with_watchdog(adapter, sample_dict, sample_timeout_seconds)
            except Exception as exc:
                status = "fallback"
                fallback_count += 1
                timeout_count += int(isinstance(exc, InferenceTimeout))
                error_record = {
                    "index": sample.index,
                    "id": sample.id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                errors.append(error_record)
                try:
                    content = adapter.fallback(sample_dict, exc)
                except Exception as fallback_exc:
                    errors.append(
                        {
                            "index": sample.index,
                            "id": sample.id,
                            "error_type": type(fallback_exc).__name__,
                            "error": f"fallback: {fallback_exc}",
                        }
                    )
                    content = ""
            elapsed = time.perf_counter() - one_started
            latencies.append(elapsed)
            status_counts[status] += 1
            result_rows.append({"id": sample.id, "content": str(content or "")})
    finally:
        adapter.close()
    inference_seconds = time.perf_counter() - inference_started
    wall_seconds = time.perf_counter() - started
    if output_format == "official":
        result_payload: dict[str, Any] = {
            "results": result_rows,
            "final_cer": "",
            "duration": f"{wall_seconds:.6f}",
        }
        if profile_enabled:
            avg_duration = sum(latencies) / len(latencies) if latencies else 0.0
            cpu_bytes = (profile_memory or {}).get("rss_current_bytes")
            gpu_bytes = (profile_gpu_memory or {}).get("allocated_peak_bytes")
            result_payload.update(
                {
                    # Preserve the organizer's profile contract.  The extra
                    # runtime report remains the authoritative P50/P95/peak
                    # record used for engineering diagnostics.
                    "avg_dur": round(avg_duration, 6),
                    "cpu_mem": round(float(cpu_bytes) / (1024 * 1024), 4) if cpu_bytes is not None else None,
                    "gpu_mem": round(float(gpu_bytes) / (1024 * 1024), 4) if gpu_bytes is not None else None,
                }
            )
        payload: Any = {
            "result": result_payload
        }
        atomic_write_json(output_resolved, payload)
    elif output_format == "jsonl":
        blob = b"".join(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            for row in result_rows
        )
        atomic_write_bytes(output_resolved, blob)
    else:
        raise HarnessError(f"unsupported output format: {output_format}")

    runtime_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE" if not errors and adapter.load_error is None else "COMPLETE_WITH_FALLBACK",
        "backend": {"spec": backend, "config": dict(backend_config or {}), "load_seconds": adapter.load_seconds, "load_error": adapter.load_error},
        "profile": profile,
        "profile_enabled": bool(profile_enabled),
        "batch_size": 1,
        "rows": len(result_rows),
        "duration_seconds": wall_seconds,
        "inference_seconds": inference_seconds,
        "latency_seconds": _quantiles(latencies),
        "status_counts": dict(sorted(status_counts.items())),
        "fallback_count": fallback_count,
        "errors": errors[:20],
        "errors_truncated": max(0, len(errors) - 20),
        "memory": _memory_snapshot(),
        "gpu_memory": _gpu_memory_snapshot(str((backend_config or {}).get("device", "cpu"))),
        "profile_memory_after_load": profile_memory,
        "profile_gpu_memory_after_load": profile_gpu_memory,
        "watchdog": {
            "sample_timeout_seconds": sample_timeout_seconds,
            "timeout_count": timeout_count,
            "mode": "best_effort_thread" if sample_timeout_seconds and sample_timeout_seconds > 0 else "disabled",
            "native_call_may_outlive_timeout": bool(timeout_count),
            "backend_tainted_after_timeout": bool(adapter.watchdog_tainted),
        },
        "runtime_stats": _runtime_stats(adapter.runtime),
        "input": input_info,
        "output": {"path": str(output_resolved), "sha256": sha256_file(output_resolved), "format": output_format},
        "data_boundary": {
            "labels_exposed_to_backend": False,
            "forbidden_input_fields_stripped": True,
            "directory_or_filename_class_inference": False,
            "network_allowed": bool(allow_network),
        },
    }
    atomic_write_json(report_resolved, runtime_report)
    return runtime_report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R2G3 offline submission harness")
    parser.add_argument("input_pos", nargs="?", help="input JSON/JSONL manifest")
    parser.add_argument("output_pos", nargs="?", help="official output JSON path")
    parser.add_argument("--input", "--input-jsonl", "--input-json", "--test-json", dest="input_path")
    parser.add_argument("--output", "-o", dest="output_path")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--runtime-report", default=None)
    parser.add_argument(
        "--config",
        "--harness-config",
        dest="config_path",
        default=None,
        help="harness profile JSON; defaults to config.json beside this script when present",
    )
    parser.add_argument("--model-path", default=None, help="model directory or runtime config path")
    parser.add_argument(
        "--device", default=None, help="auto, cpu, cuda, or cuda:N; defaults to auto"
    )
    parser.add_argument(
        "--backend", default=None, help="module:factory / file.py:factory; defaults to the profile runtime or stub"
    )
    parser.add_argument("--backend-config", default=None, help="JSON object or JSON file")
    parser.add_argument("--id-mode", choices=("preserve", "string"), default=None)
    parser.add_argument("--allow-external-paths", action="store_true", default=None)
    parser.add_argument("--require-audio", action="store_true", default=None)
    parser.add_argument("--allow-network", action="store_true", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-timeout-seconds", type=float, default=None)
    parser.add_argument(
        "--profile",
        nargs="?",
        const=True,
        default=None,
        help="official boolean profile switch; an optional value is retained as the report profile name",
    )
    parser.add_argument("--output-format", choices=("official", "jsonl"), default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    global CONFIG
    args = parse_args(argv)
    input_path = args.input_path or args.input_pos
    output_path = args.output_path or args.output_pos
    if not input_path or not output_path:
        raise HarnessError("an input and output path are required")
    harness_config = _load_harness_config(args.config_path)
    # Keep the organizer-compatible global visible to direct interface calls;
    # the CLI still derives a sanitized backend config below.
    CONFIG = dict(harness_config)
    configured_backend, config = _backend_from_harness_config(harness_config)
    if args.backend_config is not None:
        # Explicit backend values override profile defaults, while unspecified
        # fallback/content settings remain available from config.json.
        config.update(_load_config(args.backend_config))
    if args.model_path:
        # The organizer passes --model-path as the authoritative model root;
        # do not let a profile's packaged model_root silently win.
        config["model_path"] = args.model_path
    requested_device = args.device or str(config.get("device") or harness_config.get("device") or "auto")
    config["device"] = requested_device
    backend = args.backend or configured_backend
    id_mode = args.id_mode or str(harness_config.get("id_mode", "preserve"))
    profile_enabled = args.profile is not None
    profile = args.profile if isinstance(args.profile, str) else str(harness_config.get("profile", "full"))
    if isinstance(args.profile, str):
        config["profile"] = profile
    output_options = harness_config.get("output")
    output_options = output_options if isinstance(output_options, Mapping) else {}
    output_format = args.output_format or str(
        harness_config.get("output_format", output_options.get("format", "official"))
    )
    allow_external_paths = (
        bool(args.allow_external_paths)
        if args.allow_external_paths is not None
        else bool(harness_config.get("allow_external_paths", False))
    )
    require_audio = (
        bool(args.require_audio)
        if args.require_audio is not None
        else bool(harness_config.get("require_audio", False))
    )
    allow_network = (
        bool(args.allow_network)
        if args.allow_network is not None
        else False
    )
    limit = args.limit
    if limit is None and harness_config.get("limit") is not None:
        try:
            limit = int(harness_config["limit"])
        except (TypeError, ValueError) as exc:
            raise HarnessError("harness config limit must be an integer") from exc
    sample_timeout_seconds = args.sample_timeout_seconds
    if sample_timeout_seconds is None and harness_config.get("sample_timeout_seconds") is not None:
        try:
            sample_timeout_seconds = float(harness_config["sample_timeout_seconds"])
        except (TypeError, ValueError) as exc:
            raise HarnessError("sample_timeout_seconds must be numeric") from exc
    report = run_harness(
        input_path=input_path,
        output_path=output_path,
        runtime_report_path=args.runtime_report,
        data_root=args.data_root,
        backend=backend,
        backend_config=config,
        id_mode=id_mode,
        allow_external_paths=allow_external_paths,
        require_audio=require_audio,
        limit=limit,
        profile=profile,
        profile_enabled=profile_enabled,
        output_format=output_format,
        allow_network=allow_network,
        sample_timeout_seconds=sample_timeout_seconds,
    )
    print(json.dumps({"ok": True, "rows": report["rows"], "status": report["status"], "output": report["output"]["path"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except HarnessError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
