"""Execute a frozen batch=1 request and emit a label-free raw measurement artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import string
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence
import uuid

import psutil

from src.audio import duration_seconds
from src.multitrack_semantic_r3_gate_audit import (
    read_jsonl,
    resolve,
    sha256_file,
)


FORBIDDEN = {
    "split", "partition", "reference", "reference_text", "label", "cer", "pos", "neg",
    "class", "original_id", "condition", "speaker", "target", "interferer", "source", "expected",
}

OFFICIAL_ROW_INPUT_FIELDS = ("id", "wake_audio", "wake_text", "command_audio")
ROW_OUTPUT_FIELDS = ("row_id", "content")
AUTHORIZED_COMMAND_ARGV_TEMPLATE = (
    "{python}",
    "{adapter}",
    "--entrypoint",
    "{entrypoint}",
    "--runtime-config",
    "{runtime_config}",
    "--row-input",
    "{row_input}",
    "--row-output",
    "{row_output}",
)
TRANSACTION_ARTIFACT_TYPE = "XH202615_A_TUNING_BATCH1_MEASUREMENT_TRANSACTION"
TRANSACTION_STATUS = "BATCH1_MEASUREMENT_TRANSACTION_COMMITTED"
REQUEST_AUTHORIZATION_ARTIFACT_TYPE = "XH202615_A_TUNING_BATCH1_REQUEST_AUTHORIZATION"
REQUEST_AUTHORIZATION_STATUS = "BATCH1_MEASUREMENT_REQUEST_AUTHORIZED"


class MeasurementFailure(RuntimeError):
    pass


def _fail(message: str) -> None:
    raise MeasurementFailure(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def _json(path: str | Path) -> Any:
    target = resolve(path)
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MeasurementFailure(f"cannot read JSON: {target}") from exc


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(char in "0123456789abcdefABCDEF" for char in text)


def _verify_ref(ref: Any, label: str) -> Path:
    if not isinstance(ref, Mapping) or not ref.get("path") or not _is_sha256(ref.get("sha256")):
        _fail(f"{label} requires a path and SHA256")
    path = resolve(str(ref["path"]))
    if not path.is_file():
        _fail(f"missing {label}: {path}")
    if sha256_file(path) != str(ref["sha256"]).upper():
        _fail(f"{label} hash drift")
    return path


def _forbidden_hits(value: Any) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in FORBIDDEN:
                hits.add(str(key))
            hits.update(_forbidden_hits(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            hits.update(_forbidden_hits(child))
    return hits


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return float(ordered[low])
    fraction = position - low
    return float(ordered[low] * (1.0 - fraction) + ordered[high] * fraction)


def _write_json_once(path: str | Path, value: Mapping[str, Any]) -> str:
    target = resolve(path)
    payload = _canonical(value) + b"\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            _fail(f"refusing to overwrite measurement artifact: {target}")
        return sha256_file(target)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.partial")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return sha256_file(target)


def _gpu_process_memory_mb(index: int, pids: set[int]) -> tuple[float, set[int]] | None:
    """Return memory attributed to the measured process tree, never whole-card usage."""

    if not pids:
        return None
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=1.0,
        )
        if completed.returncode != 0:
            return None
        total = 0.0
        attributed: set[int] = set()
        for line in completed.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 2:
                continue
            try:
                pid = int(fields[0])
                memory = float(fields[1])
            except ValueError:
                continue
            if pid in pids and math.isfinite(memory) and memory >= 0:
                total += memory
                attributed.add(pid)
        if not attributed:
            return None
        return total, attributed
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None


def _probe_cuda_device(index: int) -> dict[str, Any]:
    """Bind the child process to the pre-registered physical CUDA device."""

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=2.0,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        raise MeasurementFailure("CUDA device probe unavailable") from exc
    if completed.returncode != 0:
        _fail("CUDA device probe failed")
    rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        _fail("CUDA device probe returned an ambiguous device")
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 2 or not all(fields):
        _fail("CUDA device probe schema drift")
    return {
        "kind": "cuda",
        "gpu_index": int(index),
        "cuda_visible_devices": str(index),
        "device_order": "PCI_BUS_ID",
        "name": fields[0],
        "driver": fields[1],
    }


def _validate_observed_device(expected: Mapping[str, Any], observed: Mapping[str, Any]) -> None:
    for key in ("kind", "gpu_index", "cuda_visible_devices", "device_order", "name", "driver"):
        if str(observed.get(key, "")) != str(expected.get(key, "")):
            _fail(f"CUDA device identity drift: {key}")


class _ProcessMonitor:
    def __init__(self, process: subprocess.Popen[str], gpu_index: int) -> None:
        self._process = process
        self._gpu_index = gpu_index
        self._stop = threading.Event()
        self._peak_rss_mb = 0.0
        self._peak_vram_mb = 0.0
        self._observed_pids: set[int] = set()
        self._vram_attributed_pids: set[int] = set()
        self._vram_attribution_observed = False
        self._thread = threading.Thread(target=self._run, name="a-tuning-batch1-monitor", daemon=True)

    def _sample(self) -> None:
        pids: set[int] = set()
        try:
            root = psutil.Process(self._process.pid)
            processes = [root, *root.children(recursive=True)]
            active = [process for process in processes if process.is_running()]
            pids = {int(process.pid) for process in active}
            self._observed_pids.update(pids)
            rss = sum(max(0, process.memory_info().rss) for process in active)
            self._peak_rss_mb = max(self._peak_rss_mb, rss / (1024.0 * 1024.0))
        except (psutil.Error, OSError):
            pass
        sample = _gpu_process_memory_mb(self._gpu_index, pids)
        if sample is not None:
            vram, attributed_pids = sample
            self._vram_attribution_observed = True
            self._vram_attributed_pids.update(attributed_pids)
            self._peak_vram_mb = max(self._peak_vram_mb, vram)

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sample()
        return {
            "peak_vram_mb": self._peak_vram_mb,
            "peak_rss_mb": self._peak_rss_mb,
            "observed_pids": sorted(self._observed_pids),
            "vram_attributed_pids": sorted(self._vram_attributed_pids),
            "vram_attribution_observed": self._vram_attribution_observed,
        }

    def surviving_descendant_pids(self) -> list[int]:
        """Return observed children still alive after the launcher has exited."""

        self._sample()
        survivors: list[int] = []
        for pid in self._observed_pids:
            if pid == self._process.pid:
                continue
            try:
                process = psutil.Process(pid)
                if process.is_running():
                    survivors.append(pid)
            except (psutil.Error, OSError):
                pass
        return sorted(set(survivors))


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Terminate the process and every child after a row timeout."""

    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5.0,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass
        return

    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            try:
                process.kill()
            except OSError:
                pass


def _terminate_observed_children(pids: Sequence[int]) -> list[int]:
    """Best-effort cleanup for children whose parent exited before timeout handling."""

    processes: list[psutil.Process] = []
    for pid in sorted(set(map(int, pids))):
        try:
            process = psutil.Process(pid)
            if process.is_running():
                processes.append(process)
        except (psutil.Error, OSError):
            pass
    for process in processes:
        try:
            process.terminate()
        except (psutil.Error, OSError):
            pass
    _, alive = psutil.wait_procs(processes, timeout=2.0)
    for process in alive:
        try:
            process.kill()
        except (psutil.Error, OSError):
            pass
    _, still_alive = psutil.wait_procs(alive, timeout=2.0)
    return sorted(process.pid for process in still_alive if process.is_running())


def _substitute(template: Sequence[str], values: Mapping[str, str]) -> list[str]:
    if not isinstance(template, list) or not template or any(not isinstance(item, str) or not item for item in template):
        _fail("command_argv_template must be a non-empty string list")
    try:
        result = [item.format(**values) for item in template]
    except (KeyError, ValueError) as exc:
        raise MeasurementFailure("command_argv_template placeholder drift") from exc
    if not all(result):
        _fail("command_argv_template expanded to an empty argument")
    return result


def _file_ref(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "sha256": sha256_file(path)}
    if rows is not None:
        result["rows"] = int(rows)
    return result


def _normalized_ref(ref: Any, label: str) -> dict[str, str]:
    path = _verify_ref(ref, label)
    return {"path": str(path), "sha256": sha256_file(path)}


def _normalized_model_artifacts(value: Any, label: str) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        _fail(f"{label} must be a non-empty list")
    normalized: list[dict[str, str]] = []
    roles: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping) or not isinstance(item.get("role"), str) or not item["role"]:
            _fail(f"{label}[{index}] role drift")
        role = str(item["role"])
        if role in roles:
            _fail(f"{label} contains duplicate role: {role}")
        roles.add(role)
        normalized.append({"role": role, **_normalized_ref(item, f"{label}[{role}]")})
    return normalized


def _expected_argv_binding(execution: Mapping[str, Any]) -> dict[str, str]:
    """Construct the immutable binding for the exact launch command and code."""

    template = execution.get("command_argv_template")
    if not isinstance(template, list) or tuple(template) != AUTHORIZED_COMMAND_ARGV_TEMPLATE:
        _fail("command_argv_template must use the registered launcher grammar")
    io_contract = execution.get("io_contract")
    expected_contract = {
        "input_fields": list(OFFICIAL_ROW_INPUT_FIELDS),
        "row_input_placeholder": "{row_input}",
        "row_output_placeholder": "{row_output}",
        "row_output_fields": list(ROW_OUTPUT_FIELDS),
    }
    if not isinstance(io_contract, Mapping) or _canonical(dict(io_contract)) != _canonical(expected_contract):
        _fail("measurement request row I/O contract drift")
    required_placeholders = ("python", "adapter", "entrypoint", "runtime_config", "row_input", "row_output")
    seen: list[str] = []
    formatter = string.Formatter()
    for item in template:
        parsed = list(formatter.parse(item))
        if len(parsed) != 1:
            _fail("command_argv_template may not combine literals and placeholders")
        literal, field_name, format_spec, conversion = parsed[0]
        if literal or format_spec or conversion or field_name is None:
            _fail("command_argv_template placeholder grammar drift")
        if field_name not in required_placeholders:
            _fail("command_argv_template contains an unauthorized placeholder")
        seen.append(field_name)
    if sorted(seen) != sorted(required_placeholders):
        _fail("command_argv_template placeholder coverage drift")
    binding_payload = {
        "argv_template": list(template),
        "adapter": _normalized_ref(execution.get("adapter"), "execution adapter"),
        "entrypoint": _normalized_ref(execution.get("entrypoint"), "execution entrypoint"),
        "runtime_config": _normalized_ref(execution.get("runtime_config"), "execution runtime_config"),
        "python": _normalized_ref(execution.get("python"), "execution python"),
        "model_artifacts": _normalized_model_artifacts(execution.get("model_artifacts"), "execution model_artifacts"),
        "io_contract": expected_contract,
    }
    return {
        "algorithm": "SHA256",
        "argv_template_sha256": _sha256_bytes(_canonical(list(template))),
        "bound_sha256": _sha256_bytes(_canonical(binding_payload)),
    }


def _validate_argv_binding(execution: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    expected = _expected_argv_binding(execution)
    binding = execution.get("argv_binding")
    if not isinstance(binding, Mapping) or _canonical(dict(binding)) != _canonical(expected):
        _fail("command argv is not cryptographically bound to frozen adapter/entrypoint")
    return list(execution["command_argv_template"]), expected


def _manifest_runtime_input(row: Mapping[str, Any], manifest_path: Path) -> dict[str, str]:
    required = {
        "row_id",
        "id",
        "wake_audio",
        "wake_text",
        "command_audio",
        "wake_audio_sha256",
        "wake_text_sha256",
        "command_audio_sha256",
        "audio_seconds",
    }
    if not required.issubset(row):
        _fail("input manifest lacks the four official row inputs")
    row_id = str(row.get("row_id", ""))
    row_input_id = str(row.get("id", ""))
    if not row_id or row_input_id != row_id:
        _fail("input manifest id/row_id drift")
    audio_seconds = row.get("audio_seconds")
    try:
        if not math.isfinite(float(audio_seconds)) or float(audio_seconds) <= 0:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise MeasurementFailure("input manifest audio_seconds drift") from exc

    values: dict[str, str] = {"id": row_input_id}
    for field in ("wake_audio", "command_audio"):
        raw_path = Path(str(row.get(field, ""))).expanduser()
        path = (manifest_path.parent / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()
        if not path.is_file():
            _fail(f"input manifest missing {field}: {path}")
        expected = str(row.get(f"{field}_sha256", "")).upper()
        if not _is_sha256(expected) or sha256_file(path) != expected:
            _fail(f"input manifest {field} hash drift")
        values[field] = str(path)
    wake_text = row.get("wake_text")
    if not isinstance(wake_text, str) or not wake_text:
        _fail("input manifest wake_text drift")
    if _sha256_bytes(wake_text.encode("utf-8")) != str(row.get("wake_text_sha256", "")).upper():
        _fail("input manifest wake_text hash drift")
    values["wake_text"] = wake_text
    values = {field: values[field] for field in OFFICIAL_ROW_INPUT_FIELDS}
    if tuple(values) != OFFICIAL_ROW_INPUT_FIELDS:
        _fail("runtime row input must contain exactly the four official inputs")
    return values


def _verified_command_audio_seconds(row: Mapping[str, Any], manifest_path: Path) -> float:
    """Use the command WAV header, never a caller-supplied RTF denominator."""

    runtime_input = _manifest_runtime_input(row, manifest_path)
    try:
        declared = float(row["audio_seconds"])
        measured = float(duration_seconds(runtime_input["command_audio"]))
    except (KeyError, OSError, ValueError, EOFError) as exc:
        raise MeasurementFailure("cannot verify command WAV duration") from exc
    if not math.isfinite(measured) or measured <= 0:
        _fail("command WAV duration is invalid")
    if not math.isclose(declared, measured, rel_tol=1e-6, abs_tol=1e-4):
        _fail("input manifest audio_seconds does not match command WAV duration")
    return measured


def _read_row_output(path: Path, row_id: str) -> str:
    value = _json(path)
    if not isinstance(value, Mapping) or set(value) != set(ROW_OUTPUT_FIELDS):
        _fail("runtime row output schema drift")
    if str(value.get("row_id", "")) != row_id or not isinstance(value.get("content"), str):
        _fail("runtime row output identity drift")
    return str(value["content"])


def _request_execution(request: Mapping[str, Any]) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    if request.get("artifact_type") != "XH202615_A_TUNING_BATCH1_MEASUREMENT_REQUEST":
        _fail("measurement request artifact_type drift")
    if request.get("status") != "BATCH1_MEASUREMENT_REQUEST_FROZEN":
        _fail("measurement request status drift")
    if _forbidden_hits(request):
        _fail("measurement request contains label fields")
    candidate = request.get("candidate")
    if not isinstance(candidate, Mapping) or not str(candidate.get("candidate_id", "")):
        _fail("measurement request candidate missing")
    _verify_ref(candidate.get("prediction_seal"), "candidate prediction seal")
    _verify_ref(candidate.get("sealed_prediction"), "candidate sealed prediction")
    manifest = request.get("input_manifest")
    manifest_path = _verify_ref(manifest, "input manifest")
    rows = read_jsonl(manifest_path)
    if not rows or _forbidden_hits(rows):
        _fail("input manifest is empty or contains label fields")
    row_ids: list[str] = []
    verified_rows: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            _fail("input manifest row identity drift")
        measured_seconds = _verified_command_audio_seconds(row, manifest_path)
        row_ids.append(str(row["row_id"]))
        verified = dict(row)
        verified["audio_seconds"] = measured_seconds
        verified_rows.append(verified)
    if len(row_ids) != len(set(row_ids)):
        _fail("input manifest contains duplicate row_id")
    execution = request.get("execution")
    if not isinstance(execution, Mapping) or int(execution.get("batch_size", 0)) != 1:
        _fail("measurement request must specify batch_size=1")
    for key in ("adapter", "entrypoint", "runtime_config", "python"):
        _verify_ref(execution.get(key), f"execution {key}")
    python_info = execution.get("python")
    if not isinstance(python_info, Mapping) or not str(python_info.get("version", "")):
        _fail("measurement request Python identity missing")
    _validate_argv_binding(execution)
    _normalized_model_artifacts(execution.get("model_artifacts"), "execution model artifacts")
    device = execution.get("device")
    if (
        not isinstance(device, Mapping)
        or str(device.get("kind", "")) != "cuda"
        or not all(str(device.get(key, "")) for key in ("name", "driver", "cuda_visible_devices", "device_order"))
        or str(device.get("device_order")) != "PCI_BUS_ID"
    ):
        _fail("measurement request requires CUDA device identity")
    try:
        if not math.isfinite(float(execution.get("row_timeout_seconds"))) or float(execution["row_timeout_seconds"]) <= 0:
            raise ValueError
        if not math.isfinite(float(execution.get("model_load_seconds", 0.0))) or float(execution.get("model_load_seconds", 0.0)) < 0:
            raise ValueError
        gpu_index = int(execution.get("gpu_index", 0))
        if gpu_index < 0 or str(device.get("cuda_visible_devices")) != str(gpu_index):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise MeasurementFailure("measurement timeout/model-load setting drift") from exc
    if not isinstance(execution.get("git"), Mapping):
        _fail("measurement request git identity missing")
    return dict(execution), manifest_path, verified_rows


def _load_frozen_request(path: str | Path) -> tuple[dict[str, Any], Path, dict[str, str]]:
    request_path = resolve(path)
    if not request_path.is_file():
        _fail(f"missing frozen measurement request: {request_path}")
    try:
        payload = request_path.read_bytes()
        value = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MeasurementFailure(f"cannot read frozen measurement request: {request_path}") from exc
    if not isinstance(value, Mapping):
        _fail("measurement request must be a JSON object")
    return dict(value), request_path, {"path": str(request_path), "sha256": _sha256_bytes(payload)}


def _require_request_authorization(
    path: str | Path,
    request_path: Path,
    request_ref: Mapping[str, str],
    candidate_id: str,
) -> dict[str, str]:
    authorization_path = resolve(path)
    if not authorization_path.is_file():
        _fail(f"missing measurement request authorization: {authorization_path}")
    authorization = _json(authorization_path)
    if (
        not isinstance(authorization, Mapping)
        or authorization.get("artifact_type") != REQUEST_AUTHORIZATION_ARTIFACT_TYPE
        or authorization.get("status") != REQUEST_AUTHORIZATION_STATUS
    ):
        _fail("measurement request authorization status drift")
    frozen_request = authorization.get("measurement_request")
    if (
        not isinstance(frozen_request, Mapping)
        or _canonical(dict(frozen_request)) != _canonical(dict(request_ref))
        or resolve(str(frozen_request.get("path", ""))) != request_path
    ):
        _fail("measurement request is not the authorized frozen request")
    if str(authorization.get("candidate_id", "")) != candidate_id:
        _fail("measurement request authorization candidate drift")
    return {"path": str(authorization_path), "sha256": sha256_file(authorization_path)}


def _jsonl_payload(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def _write_bytes_once(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            _fail(f"refusing to overwrite measurement artifact: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def _transaction_directory(output: Path) -> Path:
    return output.with_name(f"{output.stem}.batch1_transaction")


def _transaction_paths(directory: Path) -> dict[str, Path]:
    return {
        "runtime_output": directory / "runtime_output.jsonl",
        "process_log": directory / "process_log.jsonl",
        "raw_payload": directory / "raw_measurement.json",
        "commit": directory / "transaction_commit.json",
    }


def _validate_runtime_rows(rows: Sequence[Mapping[str, Any]], row_ids: Sequence[str]) -> None:
    if len(rows) != len(row_ids):
        _fail("runtime output row count drift")
    for expected_id, row in zip(row_ids, rows):
        if not isinstance(row, Mapping) or set(row) != set(ROW_OUTPUT_FIELDS):
            _fail("runtime output schema drift")
        if str(row.get("row_id", "")) != expected_id or not isinstance(row.get("content"), str):
            _fail("runtime output row identity drift")


def _validate_process_rows(rows: Sequence[Mapping[str, Any]], row_ids: Sequence[str]) -> None:
    if len(rows) != len(row_ids):
        _fail("process log row count drift")
    for expected_id, row in zip(row_ids, rows):
        if not isinstance(row, Mapping) or set(row) != {"row_id", "exit_code", "wall_seconds", "output_sha256"}:
            _fail("process log schema drift")
        if str(row.get("row_id", "")) != expected_id:
            _fail("process log row identity drift")
        try:
            int(row.get("exit_code"))
            wall = float(row.get("wall_seconds"))
        except (TypeError, ValueError) as exc:
            raise MeasurementFailure("process log numeric drift") from exc
        if not math.isfinite(wall) or wall < 0 or not _is_sha256(row.get("output_sha256")):
            _fail("process log value drift")


def _validated_transaction(
    output: Path,
    request_ref: Mapping[str, str],
    authorization_ref: Mapping[str, str],
    candidate_id: str,
    manifest_path: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], bytes]:
    directory = _transaction_directory(output)
    if not directory.is_dir():
        _fail(f"measurement transaction missing: {directory}")
    paths = _transaction_paths(directory)
    commit = _json(paths["commit"])
    if not isinstance(commit, Mapping) or commit.get("artifact_type") != TRANSACTION_ARTIFACT_TYPE or commit.get("status") != TRANSACTION_STATUS:
        _fail("measurement transaction is not committed")
    if _canonical(commit.get("measurement_request")) != _canonical(dict(request_ref)):
        _fail("measurement transaction frozen request hash drift")
    if _canonical(commit.get("request_authorization")) != _canonical(dict(authorization_ref)):
        _fail("measurement transaction request authorization drift")
    if str(commit.get("candidate_id", "")) != candidate_id:
        _fail("measurement transaction candidate drift")
    expected_manifest = _file_ref(manifest_path, rows=len(manifest_rows))
    if _canonical(commit.get("input_manifest")) != _canonical(expected_manifest):
        _fail("measurement transaction input manifest drift")
    row_ids = [str(row["row_id"]) for row in manifest_rows]
    for name, expected_path in (("runtime_output", paths["runtime_output"]), ("process_log", paths["process_log"]), ("raw_measurement", paths["raw_payload"])):
        ref = commit.get(name)
        actual = _verify_ref(ref, f"measurement transaction {name}")
        if actual != expected_path:
            _fail(f"measurement transaction {name} path drift")
    runtime_rows = read_jsonl(paths["runtime_output"])
    process_rows = read_jsonl(paths["process_log"])
    _validate_runtime_rows(runtime_rows, row_ids)
    _validate_process_rows(process_rows, row_ids)
    raw_bytes = paths["raw_payload"].read_bytes()
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MeasurementFailure("measurement transaction raw payload is invalid") from exc
    if not isinstance(raw, Mapping):
        _fail("measurement transaction raw payload schema drift")
    if raw.get("artifact_type") != "XH202615_A_TUNING_BATCH1_RAW_MEASUREMENT" or raw.get("status") != "BATCH1_RAW_MEASUREMENT_COMPLETE":
        _fail("measurement transaction raw payload incomplete")
    if _canonical(raw.get("measurement_request")) != _canonical(dict(request_ref)):
        _fail("raw measurement frozen request hash drift")
    if _canonical(raw.get("request_authorization")) != _canonical(dict(authorization_ref)):
        _fail("raw measurement request authorization drift")
    transaction = raw.get("transaction")
    if not isinstance(transaction, Mapping) or transaction.get("status") != TRANSACTION_STATUS:
        _fail("raw measurement transaction status drift")
    if resolve(str(transaction.get("directory", ""))) != directory or resolve(str(transaction.get("commit_path", ""))) != paths["commit"]:
        _fail("raw measurement transaction path drift")
    candidate = raw.get("candidate")
    execution = raw.get("execution")
    if not isinstance(candidate, Mapping) or not isinstance(execution, Mapping) or str(candidate.get("candidate_id", "")) != candidate_id:
        _fail("raw measurement candidate/execution drift")
    if _canonical(candidate.get("runtime_output")) != _canonical(commit.get("runtime_output")):
        _fail("raw measurement runtime output transaction drift")
    if _canonical(execution.get("process_log")) != _canonical(commit.get("process_log")):
        _fail("raw measurement process log transaction drift")
    if _canonical(raw.get("input_manifest")) != _canonical(expected_manifest | {"row_ids_sha256": _sha256_bytes(_canonical(row_ids))}):
        _fail("raw measurement input manifest transaction drift")
    return dict(raw), raw_bytes


def _recover_completed_transaction(
    output: Path,
    request_ref: Mapping[str, str],
    authorization_ref: Mapping[str, str],
    candidate_id: str,
    manifest_path: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    raw, payload = _validated_transaction(output, request_ref, authorization_ref, candidate_id, manifest_path, manifest_rows)
    _write_bytes_once(output, payload)
    if output.read_bytes() != payload:
        _fail("raw measurement resume is not byte-identical")
    return raw


def _summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    wall_values = [float(record["wall_seconds"]) for record in records]
    audio_total = sum(float(record["audio_seconds"]) for record in records)
    wall_total = sum(wall_values)
    return {
        "timed_rows": len(records),
        "technical_failures": sum(int(bool(record["technical_failure"])) for record in records),
        "fallback_rows": sum(int(bool(record["fallback_reason"])) for record in records),
        "total_audio_seconds": audio_total,
        "total_wall_seconds": wall_total,
        "rtf": wall_total / audio_total,
        "p50_seconds": _quantile(wall_values, 0.50),
        "p95_seconds": _quantile(wall_values, 0.95),
        "peak_vram_mb": max((float(record["peak_vram_mb"]) for record in records), default=0.0),
        "peak_rss_mb": max((float(record["peak_rss_mb"]) for record in records), default=0.0),
    }


def _commit_transaction(
    output: Path,
    raw: Mapping[str, Any],
    runtime_rows: Sequence[Mapping[str, Any]],
    process_rows: Sequence[Mapping[str, Any]],
    request_ref: Mapping[str, str],
    authorization_ref: Mapping[str, str],
    candidate_id: str,
    manifest_path: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    directory = _transaction_directory(output)
    if directory.exists():
        _fail(f"measurement transaction already exists: {directory}")
    staging = output.with_name(f".{output.stem}.batch1_transaction.{os.getpid()}.{uuid.uuid4().hex}")
    staging.mkdir(parents=True, exist_ok=False)
    paths = _transaction_paths(directory)
    stage_paths = _transaction_paths(staging)
    try:
        runtime_payload = _jsonl_payload(runtime_rows)
        process_payload = _jsonl_payload(process_rows)
        runtime_sha = _write_bytes_once(stage_paths["runtime_output"], runtime_payload)
        process_sha = _write_bytes_once(stage_paths["process_log"], process_payload)
        raw_payload = _canonical(dict(raw)) + b"\n"
        raw_sha = _write_bytes_once(stage_paths["raw_payload"], raw_payload)
        commit = {
            "schema_version": 1,
            "artifact_type": TRANSACTION_ARTIFACT_TYPE,
            "status": TRANSACTION_STATUS,
            "measurement_request": dict(request_ref),
            "request_authorization": dict(authorization_ref),
            "candidate_id": candidate_id,
            "input_manifest": _file_ref(manifest_path, rows=len(manifest_rows)),
            "runtime_output": {"path": str(paths["runtime_output"]), "sha256": runtime_sha, "rows": len(runtime_rows)},
            "process_log": {"path": str(paths["process_log"]), "sha256": process_sha, "rows": len(process_rows)},
            "raw_measurement": {"path": str(paths["raw_payload"]), "sha256": raw_sha},
        }
        _write_json_once(stage_paths["commit"], commit)
        os.replace(staging, directory)
    except Exception:
        # The uncommitted staging directory is deliberately retained for forensic audit.
        raise
    return _recover_completed_transaction(output, request_ref, authorization_ref, candidate_id, manifest_path, manifest_rows)


def measure(
    request_path: str | Path,
    output_path: str | Path,
    authorization_receipt: str | Path,
) -> dict[str, Any]:
    request, frozen_request_path, request_ref = _load_frozen_request(request_path)
    execution, manifest_path, manifest_rows = _request_execution(request)
    candidate = dict(request["candidate"])
    candidate_id = str(candidate["candidate_id"])
    authorization_ref = _require_request_authorization(
        authorization_receipt, frozen_request_path, request_ref, candidate_id
    )
    output = resolve(output_path)
    transaction = _transaction_directory(output)
    if output.exists() or transaction.exists():
        return _recover_completed_transaction(output, request_ref, authorization_ref, candidate_id, manifest_path, manifest_rows)

    template, argv_binding = _validate_argv_binding(execution)
    gpu_index = int(execution.get("gpu_index", 0))
    timeout = float(execution["row_timeout_seconds"])
    expected_device = dict(execution["device"])
    try:
        observed_device: dict[str, Any] | None = _probe_cuda_device(gpu_index)
        _validate_observed_device(expected_device, observed_device)
        device_probe_failure: str | None = None
    except MeasurementFailure as exc:
        observed_device = None
        device_probe_failure = type(exc).__name__
    runtime_rows: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []
    process_rows: list[dict[str, Any]] = []

    scratch = output.with_name(f".{output.stem}.{os.getpid()}.{uuid.uuid4().hex}.rows")
    scratch.mkdir(parents=True, exist_ok=False)
    try:
        for index, row in enumerate(manifest_rows):
            row_id = str(row["row_id"])
            row_input = scratch / f"{index:08d}.input.json"
            row_output = scratch / f"{index:08d}.output.json"
            _write_json_once(row_input, _manifest_runtime_input(row, manifest_path))
            argv = _substitute(
                template,
                {
                    "python": str(_verify_ref(execution["python"], "execution python")),
                    "adapter": str(_verify_ref(execution["adapter"], "execution adapter")),
                    "entrypoint": str(_verify_ref(execution["entrypoint"], "execution entrypoint")),
                    "runtime_config": str(_verify_ref(execution["runtime_config"], "execution runtime_config")),
                    "row_id": row_id,
                    "row_input": str(row_input),
                    "row_output": str(row_output),
                },
            )
            started = time.perf_counter()
            returncode = -1
            reason: str | None = device_probe_failure
            monitor: _ProcessMonitor | None = None
            process: subprocess.Popen[str] | None = None
            try:
                popen_kwargs: dict[str, Any] = {
                    "cwd": str(scratch),
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                    "text": True,
                    "env": {
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": str(expected_device["cuda_visible_devices"]),
                        "CUDA_DEVICE_ORDER": str(expected_device["device_order"]),
                    },
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                else:
                    popen_kwargs["start_new_session"] = True
                process = subprocess.Popen(argv, **popen_kwargs)
                monitor = _ProcessMonitor(process, gpu_index)
                monitor.start()
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                reason = "row_timeout"
                if process is not None:
                    _terminate_process_tree(process)
                    try:
                        returncode = process.wait(timeout=5.0)
                    except (OSError, subprocess.TimeoutExpired):
                        returncode = -1
            except (OSError, ValueError) as exc:
                reason = type(exc).__name__
            orphaned_child_pids: list[int] = []
            if monitor is not None:
                orphaned_child_pids = monitor.surviving_descendant_pids()
                if orphaned_child_pids:
                    remaining_children = _terminate_observed_children(orphaned_child_pids)
                    reason = reason or (
                        "launcher_child_cleanup_failed"
                        if remaining_children
                        else "launcher_left_child_processes"
                    )
            wall = time.perf_counter() - started
            resources = monitor.stop() if monitor is not None else {
                "peak_vram_mb": 0.0,
                "peak_rss_mb": 0.0,
                "observed_pids": [],
                "vram_attributed_pids": [],
                "vram_attribution_observed": False,
            }
            content = ""
            if reason is None and returncode == 0:
                try:
                    content = _read_row_output(row_output, row_id)
                except MeasurementFailure as exc:
                    reason = type(exc).__name__
            elif reason is None:
                reason = f"exit_{returncode}"
            if not bool(resources["vram_attribution_observed"]):
                reason = reason or "vram_pid_attribution_unavailable"
            if float(resources["peak_vram_mb"]) <= 0:
                reason = reason or "vram_pid_memory_unavailable"
            if float(resources["peak_rss_mb"]) <= 0:
                reason = reason or "rss_probe_unavailable"
            output_hash = sha256_file(row_output) if row_output.is_file() else _sha256_bytes(b"")
            technical_failure = reason is not None
            runtime_rows.append({"row_id": row_id, "content": content})
            records.append({
                "row_id": row_id,
                "audio_seconds": float(row["audio_seconds"]),
                "wall_seconds": wall,
                "rtf": wall / float(row["audio_seconds"]),
                "peak_vram_mb": float(resources["peak_vram_mb"]),
                "peak_rss_mb": float(resources["peak_rss_mb"]),
                "gpu_observed_pids": list(resources["observed_pids"]),
                "gpu_attributed_pids": list(resources["vram_attributed_pids"]),
                "gpu_attribution": "pid_tree" if bool(resources["vram_attribution_observed"]) else "unavailable",
                "orphaned_child_pids": orphaned_child_pids,
                "status": "ok" if not technical_failure else "technical_failure",
                "technical_failure": technical_failure,
                "fallback_reason": reason,
            })
            process_rows.append({"row_id": row_id, "exit_code": returncode, "wall_seconds": wall, "output_sha256": output_hash})
    finally:
        for item in sorted(scratch.glob("*")):
            try:
                item.unlink()
            except OSError:
                pass
        try:
            scratch.rmdir()
        except OSError:
            pass

    paths = _transaction_paths(transaction)
    runner = Path(__file__).resolve()
    raw = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_BATCH1_RAW_MEASUREMENT",
        "status": "BATCH1_RAW_MEASUREMENT_COMPLETE",
        "protocol_id": str(request.get("protocol_id", "")),
        "protocol_sha256": str(request.get("protocol_sha256", "")).upper(),
        "measurement_request": dict(request_ref),
        "request_authorization": dict(authorization_ref),
        "transaction": {
            "directory": str(transaction),
            "commit_path": str(paths["commit"]),
            "status": TRANSACTION_STATUS,
        },
        "candidate": {
            "candidate_id": candidate_id,
            "prediction_seal": dict(candidate["prediction_seal"]),
            "sealed_prediction": dict(candidate["sealed_prediction"]),
            "runtime_output": {"path": str(paths["runtime_output"]), "sha256": _sha256_bytes(_jsonl_payload(runtime_rows)), "rows": len(runtime_rows)},
        },
        "input_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "rows": len(manifest_rows),
            "row_ids_sha256": _sha256_bytes(_canonical([str(row["row_id"]) for row in manifest_rows])),
        },
        "execution": {
            "batch_size": 1,
            "timing_scope": "end_to_end_process_per_row_including_model_load",
            "measurement_mode": "subprocess_per_row_observed",
            "measurement_runner": {"path": str(runner), "sha256": sha256_file(runner)},
            "adapter": dict(execution["adapter"]),
            "entrypoint": dict(execution["entrypoint"]),
            "runtime_config": dict(execution["runtime_config"]),
            "python": dict(execution["python"]),
            "command_argv": list(template),
            "argv_binding": argv_binding,
            "io_contract": dict(execution["io_contract"]),
            "device": dict(execution["device"]),
            "observed_device": observed_device,
            "device_probe_failure": device_probe_failure,
            "model_load_seconds": float(execution.get("model_load_seconds", 0.0)),
            "git": dict(execution["git"]),
            "model_artifacts": [dict(model) for model in execution["model_artifacts"]],
            "process_log": {"path": str(paths["process_log"]), "sha256": _sha256_bytes(_jsonl_payload(process_rows)), "rows": len(process_rows)},
        },
        "records": records,
        "summary": _summary(records),
    }
    return _commit_transaction(
        output,
        raw,
        runtime_rows,
        process_rows,
        request_ref,
        authorization_ref,
        candidate_id,
        manifest_path,
        manifest_rows,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--authorization-receipt", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(measure(args.request, args.output, args.authorization_receipt), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
