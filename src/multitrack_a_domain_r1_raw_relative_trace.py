"""A-domain role-blind raw-relative trace and cache materialization.

The A-domain separation stage already sealed the official ClearVoice output,
the model-output RMS and the postscaled RMS for every two-second window.  This
module consumes only those sealed artifacts plus the neutral audio manifest.
It reconstructs the pair-relative representation, writes audit-only local and
pair traces, and materializes a cache for later acoustic association/ASR.  No
Dataset-A key, label, reference text, or split/class information is read here.

The runner is append-only and single-writer.  Source rows are processed in
small atomic shards so an interruption can resume from validated shard
receipts.  The final traces deliberately contain no label-like fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.multitrack_semantic_r3_stage_c_raw_relative_repair import (
    activity_statistics,
    pair_shared_peak_scale,
    recover_raw_relative,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_raw_relative_trace.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_raw_relative_trace.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256_file(path: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with resolve(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path: str | Path) -> dict[str, Any]:
    with resolve(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise R3Failure(f"expected JSON object: {path}")
    return value


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with resolve(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise R3Failure(f"expected JSON object at {path}:{number}")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def _atomic_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(payload)
    if path.exists():
        observed = sha256_file(path)
        if observed != digest:
            raise R3Failure(f"append-only artifact differs: {path}")
        return digest
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return digest


def write_json_new(path: Path, value: Mapping[str, Any]) -> str:
    return _atomic_bytes(path, (canonical(value) + "\n").encode("utf-8"))


def replace_json(path: Path, value: Mapping[str, Any]) -> str:
    """Atomically replace a mutable progress/checkpoint JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical(value) + "\n").encode("utf-8")
    digest = sha256_bytes(payload)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return digest


def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> tuple[str, int]:
    payload = b"".join((canonical(row) + "\n").encode("utf-8") for row in rows)
    return _atomic_bytes(path, payload), sum(1 for line in payload.splitlines() if line.strip())


def verify_hash(path: str | Path, expected: str, label: str) -> dict[str, Any]:
    target = resolve(path)
    if not target.is_file():
        raise R3Failure(f"missing {label}: {target}")
    observed = sha256_file(target)
    if observed != str(expected).upper():
        raise R3Failure(f"{label} hash drift: {observed}/{expected}")
    return {"path": str(target), "sha256": observed, "bytes": target.stat().st_size}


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


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    target = resolve(path)
    spec = read_json(target)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_RAW_RELATIVE_TRACE_SPEC":
        raise R3Failure("A raw-relative trace artifact type drift")
    if not str(spec.get("protocol_id", "")).startswith("XH-202615-A-DOMAIN-RAW-RELATIVE-TRACE-R1"):
        raise R3Failure("A raw-relative trace protocol id drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("a_domain_only")) or int(scope.get("role_key_access", -1)) != 0:
        raise R3Failure("A raw-relative scope drift")
    if int(scope.get("dataset_a_label_access", -1)) != 0 or bool(scope.get("formal_default_modified")):
        raise R3Failure("A raw-relative label/default scope drift")
    representation = spec.get("representation", {})
    if representation.get("recovery_formula") != "track_postscaled * raw_rms / postscaled_rms":
        raise R3Failure("raw-relative recovery formula drift")
    if representation.get("decision_domain") != "model_output_unpostscaled_pair_shared_peak_scaled":
        raise R3Failure("raw-relative decision domain drift")
    if representation.get("embedding_asr_domain") != "official_postscaled_output":
        raise R3Failure("raw-relative embedding/ASR domain drift")
    if not bool(spec["activity_audit"].get("all_actions_audit_only_before_label_join")):
        raise R3Failure("raw-relative activity actions must remain audit-only")
    return spec, target, sha256_file(target)


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["execution"]["output_root"])


def _split_root(spec: Mapping[str, Any], split: str) -> Path:
    if split not in ("dev", "holdout"):
        raise R3Failure(f"unknown A trace partition: {split}")
    return _root(spec) / split


def _freeze_path(spec: Mapping[str, Any]) -> Path:
    return _root(spec) / spec["execution"]["freeze_receipt"]


def _audit_path(spec: Mapping[str, Any]) -> Path:
    name = str(spec["execution"].get("audit_receipt", "A_DOMAIN_R1_RAW_RELATIVE_TRACE_AUDIT_RECEIPT.json"))
    return _root(spec) / name


def _forbidden_hits(value: Any, forbidden: set[str]) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if str(key).casefold() in forbidden:
                hits.add(str(key))
            hits.update(_forbidden_hits(nested, forbidden))
    elif isinstance(value, list):
        for nested in value:
            hits.update(_forbidden_hits(nested, forbidden))
    return hits


def _protected_hashes(spec: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(name): verify_hash(name, expected, f"protected {name}")["sha256"]
        for name, expected in spec["protected_files"].items()
    }


def _verify_input_chain(spec: Mapping[str, Any]) -> dict[str, Any]:
    verified: dict[str, Any] = {}
    for name in ("separation_freeze", "separation_protocol"):
        value = spec["inputs"][name]
        info = verify_hash(value["path"], value["sha256"], name)
        if "required_status" in value and read_json(value["path"]).get("status") != value["required_status"]:
            raise R3Failure(f"{name} status drift")
        verified[name] = info
    freeze = read_json(spec["inputs"]["separation_freeze"]["path"])
    if freeze.get("protocol", {}).get("sha256") != str(spec["inputs"]["separation_protocol"]["sha256"]).upper():
        raise R3Failure("separation protocol binding drift")
    forbidden = {str(v).casefold() for v in spec["execution"]["forbidden_output_keys"]}
    for split in ("dev", "holdout"):
        cfg = spec["inputs"][split]
        sep = cfg["separation_receipt"]
        sep_info = verify_hash(sep["path"], sep["sha256"], f"{split} separation receipt")
        if read_json(sep["path"]).get("status") != sep["required_status"]:
            raise R3Failure(f"{split} separation status drift")
        index_info = verify_hash(cfg["index"]["path"], cfg["index"]["sha256"], f"{split} separation index")
        audio_info = verify_hash(cfg["audio_manifest"]["path"], cfg["audio_manifest"]["sha256"], f"{split} audio manifest")
        index_rows = read_jsonl(cfg["index"]["path"])
        audio_rows = read_jsonl(cfg["audio_manifest"]["path"])
        if len(index_rows) != int(cfg["index"]["rows"]) or len(audio_rows) != int(cfg["audio_manifest"]["rows"]):
            raise R3Failure(f"{split} manifest row count drift")
        if [str(row.get("item_id")) for row in index_rows] != [str(row.get("item_id")) for row in audio_rows]:
            raise R3Failure(f"{split} index/audio order drift")
        if len({str(row["item_id"]) for row in index_rows}) != len(index_rows):
            raise R3Failure(f"{split} duplicate item id")
        if sum(int(row.get("windows", -1)) for row in index_rows) != int(cfg["index"]["windows"]):
            raise R3Failure(f"{split} window count drift")
        hits = _forbidden_hits(index_rows, forbidden) | _forbidden_hits(audio_rows, forbidden)
        if hits:
            raise R3Failure(f"{split} input manifest forbidden fields: {sorted(hits)}")
        verified[split] = {
            "separation_receipt": sep_info,
            "index": index_info,
            "audio_manifest": audio_info,
            "rows": len(index_rows),
            "windows": sum(int(row["windows"]) for row in index_rows),
        }
    return verified


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    verified = _verify_input_chain(spec)
    protected = _protected_hashes(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RAW_RELATIVE_TRACE_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_RAW_RELATIVE_TRACE_INPUTS_VERIFIED",
        "created_at": utc_now(),
        "protocol": {"path": str(spec_path), "sha256": spec_sha},
        "verified_inputs": verified,
        "protected_files": protected,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    target = _audit_path(spec)
    if target.exists():
        prior = read_json(target)
        for key in ("status", "protocol", "verified_inputs", "protected_files"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing A trace audit drift: {key}")
        return prior
    write_json_new(target, receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    root = _root(spec)
    root.mkdir(parents=True, exist_ok=True)
    verified = audit(path)["verified_inputs"]
    protected = _protected_hashes(spec)
    if not TEST_PATH.is_file():
        raise R3Failure(f"missing trace tests before freeze: {TEST_PATH}")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RAW_RELATIVE_TRACE_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_RAW_RELATIVE_TRACE_FROZEN_BEFORE_LABEL_JOIN",
        "created_at": utc_now(),
        "protocol": {"path": str(spec_path), "sha256": spec_sha, "bytes": spec_path.stat().st_size},
        "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": sha256_file(TEST_PATH)},
        "verified_inputs": verified,
        "representation": spec["representation"],
        "protected_files": protected,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    target = _freeze_path(spec)
    if target.exists():
        prior = read_json(target)
        for key in ("protocol", "runner", "tests", "verified_inputs", "protected_files"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing A trace freeze drift: {key}")
        return prior
    write_json_new(target, receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    target = _freeze_path(spec)
    if not target.is_file():
        raise R3Failure("run A trace freeze before materialization")
    receipt = read_json(target)
    if receipt.get("status") != "A_DOMAIN_R1_RAW_RELATIVE_TRACE_FROZEN_BEFORE_LABEL_JOIN":
        raise R3Failure("A trace freeze status drift")
    if receipt.get("protocol", {}).get("sha256") != spec_sha:
        raise R3Failure("A trace freeze protocol drift")
    if receipt.get("runner", {}).get("sha256") != sha256_file(RUNNER_PATH):
        raise R3Failure("A trace runner changed after freeze")
    if receipt.get("tests", {}).get("sha256") != sha256_file(TEST_PATH):
        raise R3Failure("A trace tests changed after freeze")
    _protected_hashes(spec)
    return receipt


def recover_smoke() -> dict[str, float]:
    rng = np.random.default_rng(20260824)
    raw = rng.normal(0, 1, size=(4, 2, 256)).astype(np.float32)
    raw[:, 1] *= 0.01
    raw_rms = np.sqrt(np.mean(raw * raw, axis=2))
    post = raw / np.maximum(raw_rms[:, :, None], 1e-8) * 0.05
    post_rms = np.sqrt(np.mean(post * post, axis=2))
    recovered, _, error = recover_raw_relative(post, raw_rms, post_rms)
    before = np.sqrt(np.mean(raw * raw, axis=2))
    after = np.sqrt(np.mean(recovered * recovered, axis=2))
    return {
        "maximum_rms_error": float(error),
        "maximum_direct_rms_difference": float(np.max(np.abs(before - after))),
        "pair_ratio_difference": float(np.max(np.abs(
            before[:, 1] / before[:, 0] - after[:, 1] / after[:, 0]
        )))
    }


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    result = recover_smoke()
    tolerance = float(spec["representation"]["recovery_rms_absolute_tolerance"])
    if result["maximum_rms_error"] > tolerance or result["maximum_direct_rms_difference"] > tolerance:
        raise R3Failure("A raw-relative synthetic recovery smoke failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RAW_RELATIVE_TRACE_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_RAW_RELATIVE_TRACE_SYNTHETIC_SMOKE_PASS",
        "created_at": utc_now(),
        "protocol": {"path": str(spec_path), "sha256": spec_sha},
        "metrics": result,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    target = _root(spec) / spec["execution"]["smoke_receipt"]
    if target.exists():
        prior = read_json(target)
        if prior.get("protocol") != receipt["protocol"] or prior.get("status") != receipt["status"]:
            raise R3Failure("existing A trace smoke drift")
        return prior
    write_json_new(target, receipt)
    return receipt


def _read_audio(row: Mapping[str, Any]) -> np.ndarray:
    path = resolve(row["audio_path"])
    if sha256_file(path) != str(row["audio_sha256"]).upper():
        raise R3Failure(f"audio hash drift: {row['item_id']}")
    values, rate = sf.read(path, dtype="float64", always_2d=False)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if rate != 16000 or values.ndim != 1 or values.size != int(row["samples"]) or not np.isfinite(values).all():
        raise R3Failure(f"audio geometry drift: {row['item_id']}")
    return values


def _padded_window(audio: np.ndarray, start: int, size: int) -> np.ndarray:
    value = np.asarray(audio[int(start): int(start) + int(size)], dtype=np.float64)
    if value.size < size:
        value = np.pad(value, (0, size - value.size))
    if value.size != size:
        raise R3Failure("window geometry drift")
    return value


def _waveform_cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1).copy()
    b = np.asarray(right, dtype=np.float64).reshape(-1).copy()
    a -= float(a.mean())
    b -= float(b.mean())
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return abs(float(np.dot(a, b) / denominator)) if denominator > 1e-12 else 0.0


def _relative_residual(mixture: np.ndarray, tracks: np.ndarray) -> tuple[float, float]:
    y = np.asarray(mixture, dtype=np.float64).reshape(-1)
    a = np.asarray(tracks[0], dtype=np.float64).reshape(-1)
    b = np.asarray(tracks[1], dtype=np.float64).reshape(-1)
    denominator = max(float(np.linalg.norm(y)), 1e-12)
    matrix = np.stack([a, b], axis=1)
    try:
        coefficients, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        residual = float(np.linalg.norm(matrix @ coefficients - y) / denominator)
    except np.linalg.LinAlgError:
        residual = 1.0
    summed = float(np.linalg.norm(a + b - y) / denominator)
    return min(max(residual, 0.0), 1.0e6), min(max(summed, 0.0), 1.0e6)


def _load_npz(index_row: Mapping[str, Any], window_samples: int) -> dict[str, np.ndarray | str]:
    path = resolve(index_row["path"])
    if sha256_file(path) != str(index_row["sha256"]).upper():
        raise R3Failure(f"separation NPZ hash drift: {index_row['item_id']}")
    with np.load(path, allow_pickle=False) as payload:
        required = {
            "item_id", "technical_status", "starts", "tracks_postscaled", "raw_rms", "raw_peak",
            "raw_clip_fraction_cropped", "raw_clip_fraction_full", "input_rms", "postscaled_rms",
            "postscaled_peak", "shared_serialization_gain", "technical_track_valid", "original_samples"
        }
        if set(payload.files) != required:
            raise R3Failure(f"separation NPZ fields drift: {index_row['item_id']}")
        item_id = str(np.asarray(payload["item_id"]).item())
        status = str(np.asarray(payload["technical_status"]).item())
        starts = np.asarray(payload["starts"], dtype=np.int64)
        tracks = np.asarray(payload["tracks_postscaled"], dtype=np.float32)
        raw_rms = np.asarray(payload["raw_rms"], dtype=np.float64)
        post_rms = np.asarray(payload["postscaled_rms"], dtype=np.float64)
        valid = np.asarray(payload["technical_track_valid"], dtype=np.bool_)
        raw_peak = np.asarray(payload["raw_peak"], dtype=np.float64)
        raw_clip_crop = np.asarray(payload["raw_clip_fraction_cropped"], dtype=np.float64)
        post_peak = np.asarray(payload["postscaled_peak"], dtype=np.float64)
        input_rms = np.asarray(payload["input_rms"], dtype=np.float64)
        shared_serial_gain = np.asarray(payload["shared_serialization_gain"], dtype=np.float64)
        original_samples = int(np.asarray(payload["original_samples"]).item())
    windows = len(starts)
    if item_id != str(index_row["item_id"]) or status != "ok":
        raise R3Failure(f"separation NPZ identity/status drift: {index_row['item_id']}")
    if windows != int(index_row["windows"]):
        raise R3Failure(f"separation NPZ window count drift: {index_row['item_id']}")
    for name, value, shape in (
        ("tracks_postscaled", tracks, (windows, 2, window_samples)),
        ("raw_rms", raw_rms, (windows, 2)),
        ("postscaled_rms", post_rms, (windows, 2)),
        ("technical_track_valid", valid, (windows, 2)),
        ("raw_peak", raw_peak, (windows, 2)),
        ("raw_clip_fraction_cropped", raw_clip_crop, (windows, 2)),
        ("postscaled_peak", post_peak, (windows, 2)),
        ("input_rms", input_rms, (windows,)),
        ("shared_serialization_gain", shared_serial_gain, (windows,)),
    ):
        if value.shape != shape:
            raise R3Failure(f"separation NPZ {name} shape drift: {index_row['item_id']}/{value.shape}/{shape}")
        if not np.isfinite(value).all():
            raise R3Failure(f"separation NPZ {name} nonfinite: {index_row['item_id']}")
    if original_samples != int(index_row["samples"]) or np.any(raw_rms <= 0) or np.any(post_rms <= 1e-12):
        raise R3Failure(f"separation NPZ numeric contract drift: {index_row['item_id']}")
    if windows and (starts[0] != 0 or np.any(np.diff(starts) <= 0) or np.any(starts < 0)):
        raise R3Failure(f"separation NPZ starts drift: {index_row['item_id']}")
    return {
        "item_id": item_id, "starts": starts, "tracks": tracks, "raw_rms": raw_rms,
        "post_rms": post_rms, "valid": valid, "raw_peak": raw_peak,
        "raw_clip_crop": raw_clip_crop, "post_peak": post_peak, "input_rms": input_rms,
        "shared_serial_gain": shared_serial_gain, "original_samples": original_samples,
    }


def _cache_payload(item_id: str, starts: np.ndarray, recovered: np.ndarray, shared: np.ndarray,
                   raw_rms: np.ndarray, post_rms: np.ndarray, scales: np.ndarray,
                   shared_gains: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    # Keep the cache strictly role blind.  The scalar item id is useful for
    # downstream joins; no label-bearing or source-class fields are retained.
    return {
        "item_id": np.asarray(item_id),
        "starts": np.asarray(starts, dtype=np.int32),
        "tracks_raw_relative": np.asarray(recovered, dtype=np.float32),
        "tracks_pair_shared_peak": np.asarray(shared, dtype=np.float32),
        "raw_rms": np.asarray(raw_rms, dtype=np.float32),
        "postscaled_rms": np.asarray(post_rms, dtype=np.float32),
        "recovery_scales": np.asarray(scales, dtype=np.float32),
        "shared_peak_gains": np.asarray(shared_gains, dtype=np.float32),
        "technical_track_valid": np.asarray(valid, dtype=np.bool_),
    }


def _write_npz_new(path: Path, payload: Mapping[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.npz")
    np.savez_compressed(temporary, **payload)
    # ``np.savez_compressed`` closes the file it creates.  Reopen read/write
    # for the durability barrier; opening read-only makes ``fsync`` fail on
    # Windows with ``EBADF`` and would leave an orphan temporary file.
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def _validate_cache(path: Path, item_id: str, windows: int, window_samples: int) -> None:
    if not path.is_file():
        raise R3Failure(f"missing raw-relative cache: {path}")
    with np.load(path, allow_pickle=False) as payload:
        required = {"item_id", "starts", "tracks_raw_relative", "tracks_pair_shared_peak", "raw_rms", "postscaled_rms", "recovery_scales", "shared_peak_gains", "technical_track_valid"}
        if set(payload.files) != required:
            raise R3Failure(f"raw-relative cache fields drift: {path}")
        if str(np.asarray(payload["item_id"]).item()) != item_id:
            raise R3Failure(f"raw-relative cache id drift: {path}")
        if payload["tracks_raw_relative"].shape != (windows, 2, window_samples) or payload["tracks_pair_shared_peak"].shape != (windows, 2, window_samples):
            raise R3Failure(f"raw-relative cache waveform shape drift: {path}")
        for name, shape in (("starts", (windows,)), ("raw_rms", (windows, 2)), ("postscaled_rms", (windows, 2)), ("recovery_scales", (windows, 2)), ("shared_peak_gains", (windows,)), ("technical_track_valid", (windows, 2))):
            if payload[name].shape != shape:
                raise R3Failure(f"raw-relative cache {name} shape drift: {path}")
        for name in ("tracks_raw_relative", "tracks_pair_shared_peak", "raw_rms", "postscaled_rms", "recovery_scales", "shared_peak_gains"):
            if not np.isfinite(payload[name]).all():
                raise R3Failure(f"raw-relative cache nonfinite field: {path}/{name}")


def _source_rows(spec: Mapping[str, Any], split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = spec["inputs"][split]
    index_rows = read_jsonl(cfg["index"]["path"])
    audio_rows = read_jsonl(cfg["audio_manifest"]["path"])
    if len(index_rows) != len(audio_rows):
        raise R3Failure(f"{split} source index/audio count drift")
    for index, audio in zip(index_rows, audio_rows, strict=True):
        if str(index["item_id"]) != str(audio["item_id"]):
            raise R3Failure(f"{split} source order drift")
        if str(index["samples"]) != str(audio["samples"]):
            raise R3Failure(f"{split} source sample count drift")
    return index_rows, audio_rows


def _process_source(spec: Mapping[str, Any], index_row: Mapping[str, Any], audio_row: Mapping[str, Any], cache_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    window_samples = 32000
    item_id = str(index_row["item_id"])
    sample_id = str(audio_row["sample_id"])
    stream = str(audio_row["stream"])
    audio = _read_audio(audio_row)
    data = _load_npz(index_row, window_samples)
    starts = np.asarray(data["starts"], dtype=np.int64)
    tracks = np.asarray(data["tracks"], dtype=np.float32)
    raw_rms = np.asarray(data["raw_rms"], dtype=np.float64)
    post_rms = np.asarray(data["post_rms"], dtype=np.float64)
    raw_peak = np.asarray(data["raw_peak"], dtype=np.float64)
    raw_clip = np.asarray(data["raw_clip_crop"], dtype=np.float64)
    post_peak = np.asarray(data["post_peak"], dtype=np.float64)
    valid = np.asarray(data["valid"], dtype=np.bool_)
    recovered, scales, maximum_error = recover_raw_relative(
        tracks, raw_rms, post_rms, float(spec["representation"]["rms_epsilon"])
    )
    tolerance = float(spec["representation"]["recovery_rms_absolute_tolerance"])
    if maximum_error > tolerance:
        raise R3Failure(f"raw-relative recovery tolerance exceeded: {item_id}/{maximum_error}")
    shared_all: list[np.ndarray] = []
    gains: list[float] = []
    local_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    activity_cfg = spec["activity_audit"]
    for window_index, start in enumerate(starts.tolist()):
        raw_pair = recovered[window_index]
        shared_pair, shared_gain = pair_shared_peak_scale(
            raw_pair, float(spec["representation"]["decision_shared_peak_limit"])
        )
        shared_all.append(shared_pair)
        gains.append(shared_gain)
        pair_ratio = float(min(raw_rms[window_index]) / max(float(max(raw_rms[window_index])), 1e-12))
        energy_sum = float(np.sum(raw_rms[window_index] ** 2))
        energy_fractions = [float(v * v / max(energy_sum, 1e-24)) for v in raw_rms[window_index]]
        mixture = _padded_window(audio, int(start), window_samples)
        ls_residual, sum_residual = _relative_residual(mixture, raw_pair)
        old_ratio_values = post_rms[window_index]
        old_ratio = float(min(old_ratio_values) / max(float(max(old_ratio_values)), 1e-12))
        recovery_errors = np.abs(np.sqrt(np.mean(recovered[window_index] ** 2, axis=1) + 1e-12) - raw_rms[window_index])
        activity_values: list[dict[str, Any]] = []
        for local_id in range(2):
            rel_fraction, rel_seconds, rel_threshold = activity_statistics(
                shared_pair[local_id], int(activity_cfg["frame_samples"]), float(activity_cfg["relative_rms"]), 0.0
            )
            legacy_fraction, legacy_seconds, legacy_threshold = activity_statistics(
                shared_pair[local_id], int(activity_cfg["frame_samples"]), float(activity_cfg["relative_rms"]), float(activity_cfg["legacy_absolute_floor"])
            )
            legacy_s0 = bool(
                legacy_seconds < float(activity_cfg["minimum_activity_seconds"])
                or legacy_fraction < float(activity_cfg["minimum_activity_fraction"])
            )
            activity_values.append({
                "relative_fraction": rel_fraction, "relative_seconds": rel_seconds, "relative_threshold": rel_threshold,
                "legacy_fraction": legacy_fraction, "legacy_seconds": legacy_seconds, "legacy_threshold": legacy_threshold,
                "legacy_s0": legacy_s0,
            })
            counts["legacy_floor_s0_tracks"] += int(legacy_s0)
            local_rows.append({
                "item_id": item_id, "sample_id": sample_id, "stream": stream,
                "window_index": int(window_index), "start_sample": int(start), "local_track_id": int(local_id),
                "technical_valid": bool(valid[window_index, local_id]),
                "recovery_domain": "model_output_unpostscaled_relative_amplitude",
                "decision_domain": "model_output_unpostscaled_pair_shared_peak_scaled",
                "recovery_scale": float(scales[window_index, local_id]),
                "sealed_raw_rms": float(raw_rms[window_index, local_id]),
                "recovered_raw_rms": float(np.sqrt(np.mean(recovered[window_index, local_id] ** 2) + 1e-12)),
                "recovery_rms_abs_error": float(recovery_errors[local_id]),
                "sealed_raw_peak": float(raw_peak[window_index, local_id]),
                "raw_clip_fraction_cropped": float(raw_clip[window_index, local_id]),
                "postscaled_rms": float(post_rms[window_index, local_id]),
                "postscaled_peak": float(post_peak[window_index, local_id]),
                "shared_peak_gain": float(shared_gain),
                "shared_scaled_rms": float(np.sqrt(np.mean(shared_pair[local_id] ** 2) + 1e-12)),
                "shared_scaled_peak": float(np.max(np.abs(shared_pair[local_id]))),
                "pair_raw_rms_ratio": pair_ratio,
                "pair_energy_fraction": energy_fractions[local_id],
                "relative_activity_fraction": float(activity_values[-1]["relative_fraction"]),
                "relative_activity_seconds": float(activity_values[-1]["relative_seconds"]),
                "relative_activity_threshold": float(activity_values[-1]["relative_threshold"]),
                "legacy_floor_activity_fraction": float(activity_values[-1]["legacy_fraction"]),
                "legacy_floor_activity_seconds": float(activity_values[-1]["legacy_seconds"]),
                "legacy_floor_activity_threshold": float(activity_values[-1]["legacy_threshold"]),
                "legacy_floor_s0_audit_trigger": bool(activity_values[-1]["legacy_s0"]),
            })
        pair_rows.append({
            "item_id": item_id, "sample_id": sample_id, "stream": stream,
            "window_index": int(window_index), "start_sample": int(start),
            "pair_raw_rms_ratio": pair_ratio,
            "pair_energy_fraction_track0": energy_fractions[0], "pair_energy_fraction_track1": energy_fractions[1],
            "old_postscaled_pair_rms_ratio": old_ratio,
            "old_postscaled_within_2_percent_audit": bool(old_ratio >= 0.98),
            "shared_peak_gain": float(shared_gain),
            "pair_waveform_cosine_abs": float(_waveform_cosine(raw_pair[0], raw_pair[1])),
            "mixture_lstsq_relative_residual": float(ls_residual),
            "mixture_sum_relative_residual": float(sum_residual),
            "recovery_rms_abs_error_max": float(np.max(recovery_errors)),
            "raw_ratio_below_0_08_audit": bool(pair_ratio < 0.08),
            "track0_legacy_floor_s0_audit": bool(activity_values[0]["legacy_s0"]),
            "track1_legacy_floor_s0_audit": bool(activity_values[1]["legacy_s0"]),
            "cache_item_id": item_id,
        })
        counts["windows"] += 1
        counts["raw_ratio_below_0_08_windows"] += int(pair_ratio < 0.08)
    payload = _cache_payload(item_id, starts, recovered, np.stack(shared_all), raw_rms, post_rms, scales, np.asarray(gains), valid)
    cache_sha = _write_npz_new(cache_path, payload)
    _validate_cache(cache_path, item_id, len(starts), window_samples)
    counts["items"] = 1
    return local_rows, pair_rows, {
        "item_id": item_id, "windows": len(starts), "local_rows": len(local_rows), "cache_path": str(cache_path),
        "cache_sha256": cache_sha, "maximum_recovery_rms_abs_error": float(maximum_error),
        "legacy_floor_s0_tracks": int(counts["legacy_floor_s0_tracks"]),
        "raw_ratio_below_0_08_windows": int(counts["raw_ratio_below_0_08_windows"]),
    }


def _shard_paths(spec: Mapping[str, Any], split: str, index: int) -> tuple[Path, Path, Path, Path]:
    root = _split_root(spec, split) / "shards"
    stem = f"shard_{index:04d}"
    return root / f"{stem}.local.jsonl", root / f"{stem}.pair.jsonl", root / f"{stem}.cache.jsonl", root / f"{stem}.receipt.json"


def _validate_shard(path: Path, spec: Mapping[str, Any], spec_sha: str, source_start: int, source_end: int) -> dict[str, Any]:
    receipt = read_json(path)
    accepted_protocols = {spec_sha}
    prior = spec["execution"].get("accepted_prior_protocol_sha256")
    if prior:
        accepted_protocols.add(str(prior).upper())
    if receipt.get("status") != "A_DOMAIN_R1_RAW_RELATIVE_SHARD_COMPLETE" or str(receipt.get("protocol_sha256", "")).upper() not in accepted_protocols:
        raise R3Failure(f"A trace shard status/spec drift: {path}")
    if list(receipt.get("source_offset_range", [])) != [source_start, source_end - 1]:
        raise R3Failure(f"A trace shard range drift: {path}")
    for name in ("local_trace", "pair_trace", "cache_manifest"):
        info = receipt[name]
        verify_hash(info["path"], info["sha256"], f"A trace shard {name}")
    return receipt


def _run_shard(spec: Mapping[str, Any], spec_sha: str, split: str, shard_index: int, start: int, end: int,
               index_rows: Sequence[Mapping[str, Any]], audio_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    local_path, pair_path, cache_manifest_path, receipt_path = _shard_paths(spec, split, shard_index)
    if receipt_path.exists():
        return _validate_shard(receipt_path, spec, spec_sha, start, end)
    cache_root = _split_root(spec, split) / str(spec["execution"]["cache_dir_name"]).replace("<split>", split)
    local_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    forbidden = {str(v).casefold() for v in spec["execution"]["forbidden_output_keys"]}
    for index_row, audio_row in zip(index_rows[start:end], audio_rows[start:end], strict=True):
        item_id = str(index_row["item_id"])
        cache_path = cache_root / f"{item_id}.npz"
        local, pair, summary = _process_source(spec, index_row, audio_row, cache_path)
        local_rows.extend(local)
        pair_rows.extend(pair)
        cache_rows.append({
            "item_id": item_id, "sample_id": str(audio_row["sample_id"]), "stream": str(audio_row["stream"]),
            "cache_path": str(cache_path), "cache_sha256": summary["cache_sha256"], "windows": summary["windows"]
        })
        summaries.append(summary)
    hits = _forbidden_hits(local_rows, forbidden) | _forbidden_hits(pair_rows, forbidden) | _forbidden_hits(cache_rows, forbidden)
    if hits:
        raise R3Failure(f"A trace shard forbidden fields: {sorted(hits)}")
    local_sha, local_count = write_jsonl_new(local_path, local_rows)
    pair_sha, pair_count = write_jsonl_new(pair_path, pair_rows)
    cache_sha, cache_count = write_jsonl_new(cache_manifest_path, cache_rows)
    receipt = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_RAW_RELATIVE_SHARD_RECEIPT",
        "status": "A_DOMAIN_R1_RAW_RELATIVE_SHARD_COMPLETE", "created_at": utc_now(),
        "protocol_sha256": spec_sha, "partition_name": split, "source_offset_range": [start, end - 1],
        "source_rows": end - start,
        "local_trace": {"path": str(local_path), "sha256": local_sha, "rows": local_count},
        "pair_trace": {"path": str(pair_path), "sha256": pair_sha, "rows": pair_count},
        "cache_manifest": {"path": str(cache_manifest_path), "sha256": cache_sha, "rows": cache_count},
        "summary": {
            "windows": sum(int(v["windows"]) for v in summaries), "local_rows": local_count,
            "raw_ratio_below_0_08_windows": sum(int(v["raw_ratio_below_0_08_windows"]) for v in summaries),
            "maximum_recovery_rms_abs_error": max((float(v["maximum_recovery_rms_abs_error"]) for v in summaries), default=0.0),
        },
        "role_key_access": 0, "dataset_a_label_access": 0, "new_CER_RR": False,
    }
    write_json_new(receipt_path, receipt)
    return receipt


def _merge_files(path: Path, sources: Sequence[Path]) -> tuple[str, int]:
    if path.exists():
        raise R3Failure(f"final append-only trace exists without final receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    digest = hashlib.sha256()
    rows = 0
    with temporary.open("wb") as output:
        for source in sources:
            with source.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
            with source.open("rb") as handle:
                rows += sum(1 for line in handle if line.strip())
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    return digest.hexdigest().upper(), rows


@contextmanager
def writer_lock(spec: Mapping[str, Any]) -> Iterator[None]:
    root = _root(spec)
    root.mkdir(parents=True, exist_ok=True)
    path = root / spec["execution"]["writer_lock"]
    if path.exists():
        raise R3Failure(f"A trace writer lock exists: {path}")
    write_json_new(path, {"pid": os.getpid(), "created_at": utc_now(), "stage": "a_raw_relative_trace"})
    try:
        yield
    finally:
        if path.exists():
            try:
                current = read_json(path)
                if int(current.get("pid", -1)) == os.getpid():
                    path.unlink()
            except Exception:
                pass


def _run_split(spec: Mapping[str, Any], spec_sha: str, split: str) -> dict[str, Any]:
    cfg = spec["inputs"][split]
    root = _split_root(spec, split)
    final_receipt = root / str(spec["execution"]["split_receipt_template"]).replace("<split>", split)
    if final_receipt.exists():
        return read_json(final_receipt)
    index_rows, audio_rows = _source_rows(spec, split)
    width = int(spec["execution"]["source_rows_per_shard"])
    shard_receipts: list[dict[str, Any]] = []
    started = time.perf_counter()
    for shard_index, start in enumerate(range(0, len(index_rows), width)):
        end = min(len(index_rows), start + width)
        receipt = _run_shard(spec, spec_sha, split, shard_index, start, end, index_rows, audio_rows)
        shard_receipts.append(receipt)
        progress = {
            "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_RAW_RELATIVE_TRACE_PROGRESS",
            "updated_at": utc_now(), "pid": os.getpid(), "partition_name": split,
            "completed_source_rows": end, "total_source_rows": len(index_rows),
            "completed_shards": shard_index + 1, "total_shards": math.ceil(len(index_rows) / width),
            "role_key_access": 0, "dataset_a_label_access": 0,
        }
        progress_path = _root(spec) / f"{split}_{spec['execution']['progress_name']}"
        replace_json(progress_path, progress)
        print(json.dumps({"stage": f"A_RAW_RELATIVE_{split}", "done": end, "total": len(index_rows), "pid": os.getpid()}, ensure_ascii=False), flush=True)
    local_paths = [resolve(v["local_trace"]["path"]) for v in shard_receipts]
    pair_paths = [resolve(v["pair_trace"]["path"]) for v in shard_receipts]
    cache_paths = [resolve(v["cache_manifest"]["path"]) for v in shard_receipts]
    local_path = root / str(spec["execution"]["local_trace_name"]).replace("<split>", split)
    pair_path = root / str(spec["execution"]["pair_trace_name"]).replace("<split>", split)
    cache_manifest_path = root / f"A_DOMAIN_R1_{split}_RAW_RELATIVE_CACHE_MANIFEST.jsonl"
    local_sha, local_count = _merge_files(local_path, local_paths)
    pair_sha, pair_count = _merge_files(pair_path, pair_paths)
    cache_sha, cache_count = _merge_files(cache_manifest_path, cache_paths)
    expected_windows = int(cfg["index"]["windows"])
    if pair_count != expected_windows or local_count != expected_windows * 2 or cache_count != len(index_rows):
        raise R3Failure(f"A trace final count drift: {split}/{local_count}/{pair_count}/{cache_count}")
    receipt = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_RAW_RELATIVE_TRACE_RECEIPT",
        "status": "A_DOMAIN_R1_RAW_RELATIVE_TRACE_COMPLETE", "created_at": utc_now(),
        "protocol": {"sha256": spec_sha}, "partition_name": split,
        "source_rows": len(index_rows), "windows": pair_count, "local_rows": local_count,
        "shards": len(shard_receipts),
        "local_trace": {"path": str(local_path), "sha256": local_sha, "rows": local_count},
        "pair_trace": {"path": str(pair_path), "sha256": pair_sha, "rows": pair_count},
        "cache_manifest": {"path": str(cache_manifest_path), "sha256": cache_sha, "rows": cache_count},
        "summary": {
            "maximum_recovery_rms_abs_error": max((float(v["summary"]["maximum_recovery_rms_abs_error"]) for v in shard_receipts), default=0.0),
            "raw_ratio_below_0_08_windows": sum(int(v["summary"]["raw_ratio_below_0_08_windows"]) for v in shard_receipts),
        },
        "runtime_seconds": time.perf_counter() - started,
        "role_key_access": 0, "dataset_a_label_access": 0, "new_CER_RR": False,
        "evidence_class": "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN",
        "formal_default_modified": False, "protected_files": _protected_hashes(spec),
        "git": git_state(),
    }
    write_json_new(final_receipt, receipt)
    return receipt


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    _require_frozen(spec, spec_sha)
    synthetic_smoke(path)
    started = time.perf_counter()
    with writer_lock(spec):
        result = {split: _run_split(spec, spec_sha, split) for split in ("dev", "holdout")}
    result["status"] = "A_DOMAIN_R1_RAW_RELATIVE_TRACE_COMPLETE"
    result["runtime_seconds"] = time.perf_counter() - started
    return result


def _verify_cache_manifest(spec: Mapping[str, Any], split: str, receipt: Mapping[str, Any], index_rows: Sequence[Mapping[str, Any]]) -> None:
    info = receipt["cache_manifest"]
    verify_hash(info["path"], info["sha256"], f"{split} cache manifest")
    rows = read_jsonl(info["path"])
    if len(rows) != len(index_rows):
        raise R3Failure(f"{split} cache manifest count drift")
    expected_ids = [str(row["item_id"]) for row in index_rows]
    if [str(row["item_id"]) for row in rows] != expected_ids:
        raise R3Failure(f"{split} cache manifest order drift")
    forbidden = {str(v).casefold() for v in spec["execution"]["forbidden_output_keys"]}
    if _forbidden_hits(rows, forbidden):
        raise R3Failure(f"{split} cache manifest forbidden fields")
    for row, index_row in zip(rows, index_rows, strict=True):
        cache_path = resolve(row["cache_path"])
        if sha256_file(cache_path) != str(row["cache_sha256"]).upper():
            raise R3Failure(f"{split} cache hash drift: {row['item_id']}")
        _validate_cache(cache_path, str(row["item_id"]), int(index_row["windows"]), 32000)


def _verify_trace_rows(spec: Mapping[str, Any], split: str, receipt: Mapping[str, Any], index_rows: Sequence[Mapping[str, Any]]) -> None:
    forbidden = {str(v).casefold() for v in spec["execution"]["forbidden_output_keys"]}
    local_info, pair_info = receipt["local_trace"], receipt["pair_trace"]
    verify_hash(local_info["path"], local_info["sha256"], f"{split} local trace")
    verify_hash(pair_info["path"], pair_info["sha256"], f"{split} pair trace")
    local = read_jsonl(local_info["path"])
    pair = read_jsonl(pair_info["path"])
    expected_local = []
    expected_pair = []
    for index in index_rows:
        for w in range(int(index["windows"])):
            expected_pair.append((str(index["item_id"]), w))
            expected_local.extend([(str(index["item_id"]), w, 0), (str(index["item_id"]), w, 1)])
    if [(str(row["item_id"]), int(row["window_index"])) for row in pair] != expected_pair:
        raise R3Failure(f"{split} pair trace order/identity drift")
    if [(str(row["item_id"]), int(row["window_index"]), int(row["local_track_id"])) for row in local] != expected_local:
        raise R3Failure(f"{split} local trace order/identity drift")
    if _forbidden_hits(local, forbidden) or _forbidden_hits(pair, forbidden):
        raise R3Failure(f"{split} trace forbidden fields")
    tolerance = float(spec["representation"]["recovery_rms_absolute_tolerance"])
    errors = [float(row["recovery_rms_abs_error"]) for row in local]
    if max(errors, default=0.0) > tolerance or float(receipt["summary"]["maximum_recovery_rms_abs_error"]) > tolerance:
        raise R3Failure(f"{split} recovery error exceeds tolerance")
    if len(local) != int(receipt["local_rows"]) or len(pair) != int(receipt["windows"]):
        raise R3Failure(f"{split} trace row count drift")


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    _require_frozen(spec, spec_sha)
    verified_inputs = _verify_input_chain(spec)
    results: dict[str, Any] = {}
    for split in ("dev", "holdout"):
        root = _split_root(spec, split)
        receipt_path = root / str(spec["execution"]["split_receipt_template"]).replace("<split>", split)
        if not receipt_path.is_file():
            raise R3Failure(f"missing A raw-relative trace receipt: {split}")
        receipt = read_json(receipt_path)
        if receipt.get("status") != "A_DOMAIN_R1_RAW_RELATIVE_TRACE_COMPLETE" or receipt.get("protocol", {}).get("sha256") != spec_sha:
            raise R3Failure(f"{split} trace receipt status/spec drift")
        index_rows, _ = _source_rows(spec, split)
        _verify_trace_rows(spec, split, receipt, index_rows)
        _verify_cache_manifest(spec, split, receipt, index_rows)
        results[split] = {
            "status": "A_DOMAIN_R1_RAW_RELATIVE_TRACE_VERIFIED",
            "source_rows": int(receipt["source_rows"]), "windows": int(receipt["windows"]),
            "local_rows": int(receipt["local_rows"]), "forbidden_field_hits": [],
            "dataset_a_label_access": 0,
        }
    _protected_hashes(spec)
    return {"status": "A_DOMAIN_R1_ALL_RAW_RELATIVE_TRACE_VERIFIED", "protocol_sha256": spec_sha, "inputs": verified_inputs, "splits": results, "role_key_access": 0, "dataset_a_label_access": 0, "new_CER_RR": False}


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    result: dict[str, Any] = {"protocol_sha256": spec_sha, "root": str(_root(spec)), "pid": os.getpid()}
    for name, target in (("audit", _audit_path(spec)), ("freeze", _freeze_path(spec)), ("smoke", _root(spec) / spec["execution"]["smoke_receipt"])):
        result[name] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
    for split in ("dev", "holdout"):
        target = _split_root(spec, split) / str(spec["execution"]["split_receipt_template"]).replace("<split>", split)
        result[split] = {"receipt_exists": target.is_file(), "receipt_sha256": sha256_file(target) if target.is_file() else None}
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "run", "verify", "status"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "synthetic-smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run":
        result = run(args.spec)
    elif args.command == "verify":
        result = verify(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
