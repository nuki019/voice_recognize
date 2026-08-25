"""A-domain track WAV materialization and dual speaker embeddings.

This stage consumes the verified role-blind raw-relative traces and the sealed
ClearVoice NPZ rows.  Pair-relative amplitudes remain the decision domain;
speaker embeddings use the official postscaled waveform because a positive
per-track scalar does not change speaker identity.  Every WAV is serialized
with the already sealed shared pair gain, never with a new per-track gain.

No Dataset-A key, class or reference text is opened.  Artifacts are append-only
except explicit progress checkpoints, and every long stage is resumable from
validated shard receipts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

from src.multitrack_semantic_r3_gate_audit import R3Failure, WriterLock


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_acoustic_tracks.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_acoustic_tracks.py"

MANIFEST_FIELDS = {
    "track_id", "item_id", "sample_id", "stream", "window_index", "start_sample",
    "local_track_id", "technical_valid", "technical_reasons", "wav_path", "wav_sha256",
    "embedding_signal_domain", "decision_signal_domain", "raw_relative_cache_path",
    "sealed_raw_rms", "pair_energy_fraction", "relative_activity_fraction",
    "relative_activity_seconds", "postscaled_rms", "shared_serialization_gain",
    "serialized_pcm_float_rms", "serialized_pcm_float_peak",
}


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


def _atomic_new(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(payload)
    if path.exists():
        if sha256_file(path) != digest:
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
    return _atomic_new(path, (canonical(value) + "\n").encode("utf-8"))


def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> tuple[str, int]:
    payload = b"".join((canonical(row) + "\n").encode("utf-8") for row in rows)
    return _atomic_new(path, payload), sum(1 for line in payload.splitlines() if line.strip())


def replace_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical(value) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_bytes(payload)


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
        "commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
        "dirty": bool(status), "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": sha256_bytes(status.encode("utf-8")), "diff_stat": run("diff", "--stat"),
    }


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    target = resolve(path)
    spec = read_json(target)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_SPEC":
        raise R3Failure("A acoustic-track artifact type drift")
    if spec.get("protocol_id") != "XH-202615-A-DOMAIN-ACOUSTIC-TRACKS-R1-20260824":
        raise R3Failure("A acoustic-track protocol id drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("a_domain_only")) or int(scope.get("role_key_access", -1)) != 0:
        raise R3Failure("A acoustic-track scope drift")
    if int(scope.get("dataset_a_label_access", -1)) != 0 or bool(scope.get("formal_default_modified")):
        raise R3Failure("A acoustic-track label/default scope drift")
    audio = spec.get("audio", {})
    if (int(audio.get("sample_rate_hz", -1)), int(audio.get("window_samples", -1))) != (16000, 32000):
        raise R3Failure("A acoustic-track audio geometry drift")
    if audio.get("embedding_signal_domain") != "official_postscaled_output_times_pair_shared_serialization_gain":
        raise R3Failure("A acoustic-track embedding signal domain drift")
    embeddings = spec.get("embeddings", {})
    if int(embeddings.get("initial_batch", 0)) != 32 or list(map(int, embeddings.get("oom_batch_ladder", []))) != [32, 16, 8, 4, 2, 1]:
        raise R3Failure("A acoustic-track embedding batch ladder drift")
    if int(embeddings.get("official_efficiency_batch", 0)) != 1:
        raise R3Failure("official efficiency batch must remain one")
    return spec, target, sha256_file(target)


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["materialization"]["output_root"])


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
    return {str(name): verify_hash(name, expected, f"protected {name}")["sha256"] for name, expected in spec["protected_files"].items()}


def _verify_chain(spec: Mapping[str, Any]) -> dict[str, Any]:
    verified: dict[str, Any] = {}
    for name in ("raw_relative_protocol", "raw_relative_freeze"):
        value = spec["inputs"][name]
        verified[name] = verify_hash(value["path"], value["sha256"], name)
        required = value.get("required_status")
        if required and read_json(value["path"]).get("status") != required:
            raise R3Failure(f"{name} status drift")
    for partition in ("dev", "holdout"):
        cfg = spec["inputs"][partition]
        current: dict[str, Any] = {}
        for name in ("separation_index", "trace_receipt", "local_trace"):
            value = cfg[name]
            current[name] = verify_hash(value["path"], value["sha256"], f"{partition} {name}")
            required = value.get("required_status")
            if required and read_json(value["path"]).get("status") != required:
                raise R3Failure(f"{partition} {name} status drift")
        index = read_jsonl(cfg["separation_index"]["path"])
        local = read_jsonl(cfg["local_trace"]["path"])
        if len(index) != int(cfg["separation_index"]["source_rows"]):
            raise R3Failure(f"{partition} separation index count drift")
        if sum(int(row["windows"]) for row in index) != int(cfg["separation_index"]["windows"]):
            raise R3Failure(f"{partition} separation window count drift")
        if len(local) != int(cfg["local_trace"]["rows"]) or len(local) != int(cfg["separation_index"]["tracks"]):
            raise R3Failure(f"{partition} local trace count drift")
        expected = []
        for row in index:
            for window in range(int(row["windows"])):
                expected.extend([(str(row["item_id"]), window, 0), (str(row["item_id"]), window, 1)])
        observed = [(str(row["item_id"]), int(row["window_index"]), int(row["local_track_id"])) for row in local]
        if observed != expected:
            raise R3Failure(f"{partition} local trace order drift")
        forbidden = {str(v).casefold() for v in spec["materialization"]["forbidden_output_keys"]}
        if _forbidden_hits(index, forbidden) or _forbidden_hits(local, forbidden):
            raise R3Failure(f"{partition} input forbidden fields")
        current["source_rows"] = len(index)
        current["windows"] = sum(int(row["windows"]) for row in index)
        current["tracks"] = len(local)
        verified[partition] = current
    for backbone, model in spec["embeddings"]["backbones"].items():
        verified[f"model::{backbone}"] = verify_hash(model["checkpoint"], model["checkpoint_sha256"], f"{backbone} checkpoint")
    return verified


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    receipt = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_ACOUSTIC_TRACK_INPUTS_VERIFIED", "created_at": utc_now(),
        "protocol": {"path": str(spec_path), "sha256": spec_sha}, "verified_inputs": _verify_chain(spec),
        "protected_files": _protected_hashes(spec), "role_key_access": 0, "dataset_a_label_access": 0,
        "new_CER_RR": False, "formal_default_modified": False, "git": git_state(),
    }
    target = _root(spec) / spec["materialization"]["audit_receipt"]
    if target.exists():
        prior = read_json(target)
        for key in ("status", "protocol", "verified_inputs", "protected_files"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing A acoustic audit drift: {key}")
        return prior
    write_json_new(target, receipt)
    return receipt


def _track_id(item_id: str, window_index: int, local_track_id: int) -> str:
    value = f"XH202615-A-ACOUSTIC-R1\x1f{item_id}\x1f{window_index}\x1f{local_track_id}".encode("utf-8")
    return f"a1trk_{hashlib.sha256(value).hexdigest()[:32].upper()}"


def _technical_validity(track: np.ndarray, registered: bool, expected_samples: int) -> tuple[bool, list[str]]:
    value = np.asarray(track)
    reasons: list[str] = []
    if value.shape != (expected_samples,):
        reasons.append("shape_or_length")
    if value.dtype.kind != "f" or not np.isfinite(value).all():
        reasons.append("nonfinite_or_nonfloat")
    if value.size == 0 or not np.any(value != 0):
        reasons.append("strict_all_zero")
    if not bool(registered):
        reasons.append("upstream_technical_invalid")
    return not reasons, reasons


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    raw = np.asarray([2.0, 0.02], dtype=np.float32)
    shared = raw * 0.475
    ratio_before = float(raw[1] / raw[0])
    ratio_after = float(shared[1] / shared[0])
    valid, reasons = _technical_validity(np.ones(32000, dtype=np.float32), True, 32000)
    if abs(ratio_before - ratio_after) > 1e-8 or not valid or reasons:
        raise R3Failure("A acoustic-track synthetic smoke failed")
    receipt = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_ACOUSTIC_TRACK_SYNTHETIC_SMOKE_PASS", "created_at": utc_now(),
        "protocol": {"path": str(spec_path), "sha256": spec_sha}, "pair_ratio_before": ratio_before,
        "pair_ratio_after": ratio_after, "technical_validity_pass": True,
        "role_key_access": 0, "dataset_a_label_access": 0, "new_CER_RR": False,
    }
    target = _root(spec) / spec["materialization"]["synthetic_smoke_receipt"]
    if target.exists():
        prior = read_json(target)
        if prior.get("protocol") != receipt["protocol"] or prior.get("status") != receipt["status"]:
            raise R3Failure("existing A acoustic smoke drift")
        return prior
    write_json_new(target, receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    if not TEST_PATH.is_file():
        raise R3Failure(f"missing A acoustic tests before freeze: {TEST_PATH}")
    verified = audit(path)["verified_inputs"]
    receipt = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_ACOUSTIC_TRACKS_FROZEN_BEFORE_MATERIALIZATION", "created_at": utc_now(),
        "protocol": {"path": str(spec_path), "sha256": spec_sha, "bytes": spec_path.stat().st_size},
        "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": sha256_file(TEST_PATH)},
        "verified_inputs": verified, "protected_files": _protected_hashes(spec),
        "research_initial_batch": int(spec["embeddings"]["initial_batch"]),
        "oom_batch_ladder": list(map(int, spec["embeddings"]["oom_batch_ladder"])),
        "official_efficiency_batch": 1, "role_key_access": 0, "dataset_a_label_access": 0,
        "new_CER_RR": False, "formal_default_modified": False, "git": git_state(),
    }
    target = _root(spec) / spec["materialization"]["freeze_receipt"]
    if target.exists():
        prior = read_json(target)
        for key in ("protocol", "runner", "tests", "verified_inputs", "protected_files"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing A acoustic freeze drift: {key}")
        return prior
    write_json_new(target, receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    target = _root(spec) / spec["materialization"]["freeze_receipt"]
    if not target.is_file():
        raise R3Failure("run A acoustic freeze first")
    receipt = read_json(target)
    if receipt.get("status") != "A_DOMAIN_R1_ACOUSTIC_TRACKS_FROZEN_BEFORE_MATERIALIZATION":
        raise R3Failure("A acoustic freeze status drift")
    if receipt.get("protocol", {}).get("sha256") != spec_sha:
        raise R3Failure("A acoustic freeze protocol drift")
    if receipt.get("runner", {}).get("sha256") != sha256_file(RUNNER_PATH) or receipt.get("tests", {}).get("sha256") != sha256_file(TEST_PATH):
        raise R3Failure("A acoustic runner/tests changed after freeze")
    _protected_hashes(spec)
    return receipt


def _write_wav_new(path: Path, audio: np.ndarray, sample_rate: int, subtype: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if path.exists():
        observed, rate = sf.read(path, dtype="float32", always_2d=False)
        observed = np.asarray(observed, dtype=np.float32).reshape(-1)
        if rate != sample_rate or observed.shape != values.shape or not np.allclose(observed, values, atol=1.0 / 32768.0 + 1e-7, rtol=0):
            raise R3Failure(f"existing A track WAV differs: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.wav")
    try:
        sf.write(temporary, values, sample_rate, subtype=subtype)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _shard_paths(spec: Mapping[str, Any], partition: str, shard_index: int) -> tuple[Path, Path]:
    root = _root(spec) / partition / "materialization_shards"
    return root / f"shard_{shard_index:04d}.jsonl", root / f"shard_{shard_index:04d}.receipt.json"


def _validate_materialization_shard(spec: Mapping[str, Any], receipt_path: Path, start: int, end: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    receipt = read_json(receipt_path)
    if receipt.get("status") != "A_DOMAIN_R1_ACOUSTIC_TRACK_SHARD_COMPLETE" or list(receipt.get("source_offset_range", [])) != [start, end - 1]:
        raise R3Failure(f"A acoustic materialization shard drift: {receipt_path}")
    info = receipt["manifest"]
    verify_hash(info["path"], info["sha256"], "A acoustic shard manifest")
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]) or any(set(row) != MANIFEST_FIELDS for row in rows):
        raise R3Failure(f"A acoustic shard schema/count drift: {receipt_path}")
    for row in rows:
        if bool(row["technical_valid"]):
            verify_hash(row["wav_path"], row["wav_sha256"], f"A track WAV {row['track_id']}")
    return receipt, rows


def _materialize_shard(spec: Mapping[str, Any], partition: str, shard_index: int, start: int, end: int,
                       index_rows: Sequence[Mapping[str, Any]], local_rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path, receipt_path = _shard_paths(spec, partition, shard_index)
    if receipt_path.exists():
        return _validate_materialization_shard(spec, receipt_path, start, end)
    window_samples = int(spec["audio"]["window_samples"])
    sample_rate = int(spec["audio"]["sample_rate_hz"])
    output: list[dict[str, Any]] = []
    local_offset = 0
    for row in index_rows[:start]:
        local_offset += 2 * int(row["windows"])
    cursor = local_offset
    started = time.perf_counter()
    for index_row in index_rows[start:end]:
        item_id = str(index_row["item_id"])
        path = resolve(index_row["path"])
        if sha256_file(path) != str(index_row["sha256"]).upper():
            raise R3Failure(f"A separation NPZ hash drift: {item_id}")
        with np.load(path, allow_pickle=False) as payload:
            starts = np.asarray(payload["starts"], dtype=np.int64)
            tracks = np.asarray(payload["tracks_postscaled"], dtype=np.float32)
            upstream_valid = np.asarray(payload["technical_track_valid"], dtype=np.bool_)
            serialization_gain = np.asarray(payload["shared_serialization_gain"], dtype=np.float32)
        windows = int(index_row["windows"])
        if tracks.shape != (windows, 2, window_samples) or starts.shape != (windows,) or upstream_valid.shape != (windows, 2) or serialization_gain.shape != (windows,):
            raise R3Failure(f"A separation NPZ geometry drift: {item_id}")
        for window_index in range(windows):
            for local_track_id in range(2):
                trace = local_rows[cursor]
                cursor += 1
                expected = (item_id, window_index, local_track_id)
                observed = (str(trace["item_id"]), int(trace["window_index"]), int(trace["local_track_id"]))
                if observed != expected:
                    raise R3Failure(f"A local trace mapping drift: {observed}/{expected}")
                track = tracks[window_index, local_track_id]
                serialized = track * float(serialization_gain[window_index])
                valid, reasons = _technical_validity(track, bool(upstream_valid[window_index, local_track_id]), window_samples)
                track_id = _track_id(item_id, window_index, local_track_id)
                wav_path: Path | None = None
                wav_sha: str | None = None
                if valid:
                    wav_path = _root(spec) / partition / "wav" / item_id / f"w{window_index:04d}_t{local_track_id}.wav"
                    wav_sha = _write_wav_new(wav_path, serialized, sample_rate, str(spec["audio"]["serialization_subtype"]))
                current = {
                    "track_id": track_id, "item_id": item_id, "sample_id": str(index_row["sample_id"]),
                    "stream": str(index_row["stream"]), "window_index": int(window_index),
                    "start_sample": int(starts[window_index]), "local_track_id": int(local_track_id),
                    "technical_valid": valid, "technical_reasons": reasons,
                    "wav_path": str(wav_path) if wav_path else None, "wav_sha256": wav_sha,
                    "embedding_signal_domain": str(spec["audio"]["embedding_signal_domain"]),
                    "decision_signal_domain": str(spec["audio"]["decision_signal_domain"]),
                    "raw_relative_cache_path": str(trace.get("cache_item_id", item_id)),
                    "sealed_raw_rms": float(trace["sealed_raw_rms"]),
                    "pair_energy_fraction": float(trace["pair_energy_fraction"]),
                    "relative_activity_fraction": float(trace["relative_activity_fraction"]),
                    "relative_activity_seconds": float(trace["relative_activity_seconds"]),
                    "postscaled_rms": float(trace["postscaled_rms"]),
                    "shared_serialization_gain": float(serialization_gain[window_index]),
                    "serialized_pcm_float_rms": float(np.sqrt(np.mean(serialized.astype(np.float64) ** 2) + 1e-12)),
                    "serialized_pcm_float_peak": float(np.max(np.abs(serialized))),
                }
                if set(current) != MANIFEST_FIELDS:
                    raise R3Failure("internal A acoustic manifest schema drift")
                output.append(current)
    forbidden = {str(v).casefold() for v in spec["materialization"]["forbidden_output_keys"]}
    if _forbidden_hits(output, forbidden):
        raise R3Failure("A acoustic materialization shard forbidden fields")
    manifest_sha, manifest_rows = write_jsonl_new(manifest_path, output)
    receipt = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_SHARD_RECEIPT",
        "status": "A_DOMAIN_R1_ACOUSTIC_TRACK_SHARD_COMPLETE", "created_at": utc_now(),
        "partition_name": partition, "source_offset_range": [start, end - 1], "source_rows": end - start,
        "tracks": manifest_rows, "technical_valid_tracks": sum(bool(row["technical_valid"]) for row in output),
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": manifest_rows},
        "runtime_seconds": time.perf_counter() - started, "role_key_access": 0,
        "dataset_a_label_access": 0, "new_CER_RR": False,
    }
    write_json_new(receipt_path, receipt)
    return receipt, output


def _merge_files(path: Path, sources: Sequence[Path]) -> tuple[str, int]:
    if path.exists():
        raise R3Failure(f"final append-only manifest exists without receipt: {path}")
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


def materialize(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    _require_frozen(spec, spec_sha)
    receipt_path = _root(spec) / spec["materialization"]["receipt"]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "A_DOMAIN_R1_ALL_ACOUSTIC_TRACKS_MATERIALIZED":
            raise R3Failure("A acoustic materialization receipt status drift")
        return receipt
    started = time.perf_counter()
    partition_receipts: dict[str, Any] = {}
    final_partition_manifests: list[Path] = []
    width = int(spec["materialization"]["source_rows_per_shard"])
    with WriterLock(_root(spec), str(spec["materialization"]["writer_lock"])):
        for partition in ("dev", "holdout"):
            cfg = spec["inputs"][partition]
            index_rows = read_jsonl(cfg["separation_index"]["path"])
            local_rows = read_jsonl(cfg["local_trace"]["path"])
            shard_receipts: list[dict[str, Any]] = []
            shard_manifests: list[Path] = []
            for shard_index, start in enumerate(range(0, len(index_rows), width)):
                end = min(len(index_rows), start + width)
                shard, _ = _materialize_shard(spec, partition, shard_index, start, end, index_rows, local_rows)
                shard_receipts.append(shard)
                shard_manifests.append(resolve(shard["manifest"]["path"]))
                replace_json(_root(spec) / f"{partition}_MATERIALIZATION_PROGRESS.json", {
                    "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_PROGRESS",
                    "updated_at": utc_now(), "pid": os.getpid(), "partition_name": partition,
                    "completed_source_rows": end, "total_source_rows": len(index_rows),
                })
                print(json.dumps({"stage": f"A_ACOUSTIC_MATERIALIZE_{partition}", "done": end, "total": len(index_rows), "pid": os.getpid()}, ensure_ascii=False), flush=True)
            partition_manifest = _root(spec) / partition / f"A_DOMAIN_R1_{partition}_ACOUSTIC_TRACK_MANIFEST.jsonl"
            manifest_sha, manifest_rows = _merge_files(partition_manifest, shard_manifests)
            expected_tracks = int(cfg["separation_index"]["tracks"])
            if manifest_rows != expected_tracks:
                raise R3Failure(f"A acoustic partition track count drift: {partition}/{manifest_rows}/{expected_tracks}")
            partition_receipts[partition] = {
                "source_rows": len(index_rows), "windows": int(cfg["separation_index"]["windows"]),
                "tracks": manifest_rows, "technical_valid_tracks": sum(int(v["technical_valid_tracks"]) for v in shard_receipts),
                "manifest": {"path": str(partition_manifest), "sha256": manifest_sha, "rows": manifest_rows},
                "shards": len(shard_receipts),
            }
            final_partition_manifests.append(partition_manifest)
        combined = _root(spec) / spec["materialization"]["combined_manifest"]
        combined_sha, combined_rows = _merge_files(combined, final_partition_manifests)
        expected_total = sum(int(spec["inputs"][p]["separation_index"]["tracks"]) for p in ("dev", "holdout"))
        if combined_rows != expected_total:
            raise R3Failure("A acoustic combined manifest count drift")
        receipt = {
            "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_MATERIALIZATION_RECEIPT",
            "status": "A_DOMAIN_R1_ALL_ACOUSTIC_TRACKS_MATERIALIZED", "created_at": utc_now(),
            "protocol_sha256": spec_sha, "partitions": partition_receipts,
            "combined_manifest": {"path": str(combined), "sha256": combined_sha, "rows": combined_rows},
            "tracks": combined_rows, "technical_valid_tracks": sum(int(v["technical_valid_tracks"]) for v in partition_receipts.values()),
            "runtime_seconds": time.perf_counter() - started, "role_key_access": 0,
            "dataset_a_label_access": 0, "new_CER_RR": False, "formal_default_modified": False,
            "protected_files": _protected_hashes(spec), "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        return receipt


def _embedding_paths(spec: Mapping[str, Any], backbone: str, start: int, end: int) -> tuple[Path, Path]:
    root = _root(spec) / "embeddings" / backbone / "shards"
    stem = f"{start:06d}_{end:06d}"
    return root / f"{stem}.npz", root / f"{stem}.receipt.json"


def _atomic_npz_new(path: Path, *, ids: np.ndarray, embeddings: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.npz")
    np.savez_compressed(temporary, ids=ids, embeddings=embeddings)
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def _validate_embedding_matrix(matrix: np.ndarray, rows: int, dimension: int) -> None:
    value = np.asarray(matrix)
    if value.shape != (rows, dimension) or value.dtype.kind != "f" or not np.isfinite(value).all():
        raise R3Failure(f"invalid A speaker embedding matrix: {value.shape}/{value.dtype}")
    if not np.allclose(np.linalg.norm(value, axis=1), 1.0, atol=1e-4):
        raise R3Failure("A speaker embeddings are not unit normalized")


def _validate_embedding_shard(spec: Mapping[str, Any], backbone: str, receipt_path: Path, expected_ids: Sequence[str]) -> tuple[dict[str, Any], np.ndarray]:
    receipt = read_json(receipt_path)
    if receipt.get("status") != "A_DOMAIN_R1_EMBEDDING_SHARD_COMPLETE":
        raise R3Failure(f"A embedding shard status drift: {receipt_path}")
    info = receipt["embedding_shard"]
    verify_hash(info["path"], info["sha256"], f"A {backbone} embedding shard")
    with np.load(info["path"], allow_pickle=False) as payload:
        if set(payload.files) != {"ids", "embeddings"}:
            raise R3Failure(f"A embedding shard fields drift: {info['path']}")
        ids = payload["ids"].astype(str).tolist()
        matrix = payload["embeddings"].astype(np.float32)
    if ids != list(expected_ids):
        raise R3Failure(f"A embedding shard id drift: {receipt_path}")
    _validate_embedding_matrix(matrix, len(ids), int(spec["embeddings"]["backbones"][backbone]["expected_dimension"]))
    return receipt, matrix


def _is_cuda_capacity_error(error: BaseException, aliases: Sequence[str]) -> bool:
    message = str(error).casefold()
    return isinstance(error, RuntimeError) and any(str(alias).casefold() in message for alias in aliases)


def _next_batch(current: int, ladder: Sequence[int]) -> int | None:
    values = list(map(int, ladder))
    if current not in values:
        raise R3Failure(f"actual batch is not registered: {current}")
    index = values.index(current)
    return values[index + 1] if index + 1 < len(values) else None


def embed(backbone: str, path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    if backbone not in {"campp", "eres2netv2"}:
        raise R3Failure(f"unsupported A speaker backbone: {backbone}")
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    spec, spec_path, spec_sha = load_spec(path)
    _require_frozen(spec, spec_sha)
    materialization_path = _root(spec) / spec["materialization"]["receipt"]
    if not materialization_path.is_file():
        raise R3Failure("materialize A acoustic tracks before embedding")
    materialization = read_json(materialization_path)
    if materialization.get("status") != "A_DOMAIN_R1_ALL_ACOUSTIC_TRACKS_MATERIALIZED":
        raise R3Failure("A acoustic materialization incomplete")
    info = materialization["combined_manifest"]
    verify_hash(info["path"], info["sha256"], "A acoustic combined manifest")
    manifest = read_jsonl(info["path"])
    candidates = [row for row in manifest if bool(row["technical_valid"])]
    if len(candidates) != int(materialization["technical_valid_tracks"]):
        raise R3Failure("A acoustic technical-valid count drift")
    stage_root = _root(spec) / "embeddings" / backbone
    final_path = stage_root / "EMBEDDING_RECEIPT.json"
    if final_path.exists():
        receipt = read_json(final_path)
        if receipt.get("status") != "A_DOMAIN_R1_FULL_TRACK_EMBEDDINGS_COMPLETE":
            raise R3Failure(f"A {backbone} final embedding status drift")
        return receipt
    model_spec = spec["embeddings"]["backbones"][backbone]
    verify_hash(model_spec["checkpoint"], model_spec["checkpoint_sha256"], f"{backbone} checkpoint")
    ladder = list(map(int, spec["embeddings"]["oom_batch_ladder"]))
    current_batch = int(spec["embeddings"]["initial_batch"])
    shard_size = int(spec["embeddings"]["tracks_per_shard"])
    usage: Counter[int] = Counter()
    oom: Counter[int] = Counter()
    scorer: Any = None
    started = time.perf_counter()
    model_load_seconds = 0.0
    lock_name = str(spec["embeddings"]["writer_lock_template"]).format(backbone=backbone)
    with WriterLock(_root(spec), lock_name):
        try:
            load_started = time.perf_counter()
            scorer = FunASRBatchSpeakerScorer(model=str(model_spec["model_id"]), device="cuda", batch_input=True)
            model_load_seconds = time.perf_counter() - load_started
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(candidates), shard_size):
                current = candidates[offset: offset + shard_size]
                end = offset + len(current) - 1
                ids = [str(row["track_id"]) for row in current]
                shard_path, receipt_path = _embedding_paths(spec, backbone, offset, end)
                if receipt_path.exists():
                    shard_receipt, _ = _validate_embedding_shard(spec, backbone, receipt_path, ids)
                    actual = shard_receipt.get("actual_batch")
                    if isinstance(actual, int):
                        current_batch = min(current_batch, actual)
                        usage[actual] += len(current)
                    continue
                paths = [resolve(row["wav_path"]) for row in current]
                if any(not value.is_file() for value in paths):
                    raise R3Failure(f"missing A track WAV in {backbone} shard {offset}")
                attempted: list[int] = []
                oom_events: list[dict[str, Any]] = []
                shard_started = time.perf_counter()
                while True:
                    attempted.append(current_batch)
                    try:
                        embedded = embed_paths_true_batch(scorer, paths, current_batch)
                        break
                    except RuntimeError as error:
                        if not _is_cuda_capacity_error(error, spec["embeddings"]["cuda_capacity_error_aliases"]):
                            raise
                        oom[current_batch] += 1
                        oom_events.append({"failed_batch": current_batch, "error_type": type(error).__name__, "message_sha256": sha256_bytes(str(error).encode("utf-8"))})
                        next_batch = _next_batch(current_batch, ladder)
                        if next_batch is None:
                            raise R3Failure(f"A {backbone} embedding OOM at batch=1") from error
                        current_batch = next_batch
                        gc.collect()
                        torch.cuda.empty_cache()
                matrix = np.stack([embedded[str(value.resolve())] for value in paths]).astype(np.float32)
                _validate_embedding_matrix(matrix, len(ids), int(model_spec["expected_dimension"]))
                shard_sha = _atomic_npz_new(shard_path, ids=np.asarray(ids), embeddings=matrix)
                usage[current_batch] += len(current)
                receipt = {
                    "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_EMBEDDING_SHARD_RECEIPT",
                    "status": "A_DOMAIN_R1_EMBEDDING_SHARD_COMPLETE", "created_at": utc_now(),
                    "backbone": backbone, "offset_range": [offset, end], "rows": len(ids),
                    "actual_batch": current_batch, "attempted_batches": attempted, "oom_events": oom_events,
                    "embedding_shard": {"path": str(shard_path), "sha256": shard_sha, "rows": len(ids)},
                    "runtime_seconds": time.perf_counter() - shard_started,
                    "role_key_access": 0, "dataset_a_label_access": 0, "new_CER_RR": False,
                }
                write_json_new(receipt_path, receipt)
                progress = {
                    "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_EMBEDDING_PROGRESS",
                    "updated_at": utc_now(), "pid": os.getpid(), "backbone": backbone,
                    "completed_tracks": min(offset + len(current), len(candidates)), "total_tracks": len(candidates),
                    "actual_batch": current_batch, "batch_usage": {str(k): v for k, v in sorted(usage.items())},
                    "oom_events": {str(k): v for k, v in sorted(oom.items())},
                }
                replace_json(stage_root / "PROGRESS.json", progress)
                print(json.dumps({"stage": f"A_EMBED_{backbone}", "done": progress["completed_tracks"], "total": len(candidates), "batch": current_batch, "oom": dict(oom)}, ensure_ascii=False), flush=True)
            covered: list[str] = []
            final_shards: list[dict[str, Any]] = []
            for offset in range(0, len(candidates), shard_size):
                current = candidates[offset: offset + shard_size]
                end = offset + len(current) - 1
                ids = [str(row["track_id"]) for row in current]
                _, receipt_path = _embedding_paths(spec, backbone, offset, end)
                shard_receipt, _ = _validate_embedding_shard(spec, backbone, receipt_path, ids)
                covered.extend(ids)
                final_shards.append({"receipt_path": str(receipt_path), "receipt_sha256": sha256_file(receipt_path), **shard_receipt["embedding_shard"], "actual_batch": shard_receipt.get("actual_batch")})
            if covered != [str(row["track_id"]) for row in candidates]:
                raise R3Failure(f"A {backbone} embedding coverage/order drift")
            receipt = {
                "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_TRACK_EMBEDDING_RECEIPT",
                "status": "A_DOMAIN_R1_FULL_TRACK_EMBEDDINGS_COMPLETE", "created_at": utc_now(),
                "backbone": backbone, "protocol": {"path": str(spec_path), "sha256": spec_sha},
                "materialization_receipt": {"path": str(materialization_path), "sha256": sha256_file(materialization_path)},
                "rows": len(covered), "dimension": int(model_spec["expected_dimension"]),
                "requested_initial_batch": int(spec["embeddings"]["initial_batch"]), "oom_batch_ladder": ladder,
                "batch_usage": {str(k): v for k, v in sorted(usage.items())}, "oom_events": {str(k): v for k, v in sorted(oom.items())},
                "shards": final_shards, "model": {"id": model_spec["model_id"], "checkpoint": verify_hash(model_spec["checkpoint"], model_spec["checkpoint_sha256"], f"{backbone} checkpoint")},
                "model_load_seconds": model_load_seconds, "runtime_seconds": time.perf_counter() - started,
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
                "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
                "research_throughput_only": True, "official_efficiency_batch": 1,
                "official_efficiency_not_measured_here": True, "role_key_access": 0,
                "dataset_a_label_access": 0, "new_CER_RR": False, "formal_default_modified": False,
                "protected_files": _protected_hashes(spec), "git": git_state(),
            }
            write_json_new(final_path, receipt)
            return receipt
        finally:
            if scorer is not None:
                del scorer
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def verify(path: str | Path = DEFAULT_SPEC, require_embeddings: bool = True) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    _require_frozen(spec, spec_sha)
    _verify_chain(spec)
    materialization_path = _root(spec) / spec["materialization"]["receipt"]
    if not materialization_path.is_file():
        raise R3Failure("missing A acoustic materialization receipt")
    materialization = read_json(materialization_path)
    if materialization.get("status") != "A_DOMAIN_R1_ALL_ACOUSTIC_TRACKS_MATERIALIZED":
        raise R3Failure("A acoustic materialization status drift")
    info = materialization["combined_manifest"]
    verify_hash(info["path"], info["sha256"], "A acoustic combined manifest")
    manifest = read_jsonl(info["path"])
    if len(manifest) != int(info["rows"]) or any(set(row) != MANIFEST_FIELDS for row in manifest):
        raise R3Failure("A acoustic combined manifest schema/count drift")
    forbidden = {str(v).casefold() for v in spec["materialization"]["forbidden_output_keys"]}
    if _forbidden_hits(manifest, forbidden):
        raise R3Failure("A acoustic combined manifest forbidden fields")
    track_ids = [str(row["track_id"]) for row in manifest]
    if len(track_ids) != len(set(track_ids)):
        raise R3Failure("A acoustic duplicate track id")
    for row in manifest:
        if bool(row["technical_valid"]):
            verify_hash(row["wav_path"], row["wav_sha256"], f"A track WAV {row['track_id']}")
    embedding_results: dict[str, Any] = {}
    if require_embeddings:
        candidates = [row for row in manifest if bool(row["technical_valid"])]
        expected_ids = [str(row["track_id"]) for row in candidates]
        for backbone in ("campp", "eres2netv2"):
            final_path = _root(spec) / "embeddings" / backbone / "EMBEDDING_RECEIPT.json"
            if not final_path.is_file():
                raise R3Failure(f"missing A {backbone} embedding receipt")
            receipt = read_json(final_path)
            if receipt.get("status") != "A_DOMAIN_R1_FULL_TRACK_EMBEDDINGS_COMPLETE" or int(receipt.get("rows", -1)) != len(expected_ids):
                raise R3Failure(f"A {backbone} embedding receipt drift")
            covered: list[str] = []
            for shard in receipt["shards"]:
                verify_hash(shard["receipt_path"], shard["receipt_sha256"], f"A {backbone} shard receipt")
                shard_receipt = read_json(shard["receipt_path"])
                with np.load(shard_receipt["embedding_shard"]["path"], allow_pickle=False) as payload:
                    ids = payload["ids"].astype(str).tolist()
                    matrix = payload["embeddings"].astype(np.float32)
                _validate_embedding_matrix(matrix, len(ids), int(receipt["dimension"]))
                covered.extend(ids)
            if covered != expected_ids:
                raise R3Failure(f"A {backbone} final embedding order drift")
            embedding_results[backbone] = {"status": "VERIFIED", "rows": len(covered), "dimension": int(receipt["dimension"]), "receipt_sha256": sha256_file(final_path)}
    result = {
        "schema_version": 1, "artifact_type": "XH202615_A_DOMAIN_R1_ACOUSTIC_TRACK_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_ACOUSTIC_TRACKS_AND_EMBEDDINGS_VERIFIED" if require_embeddings else "A_DOMAIN_R1_ACOUSTIC_TRACKS_VERIFIED",
        "created_at": utc_now(), "protocol_sha256": spec_sha, "tracks": len(manifest),
        "technical_valid_tracks": sum(bool(row["technical_valid"]) for row in manifest),
        "embeddings": embedding_results, "forbidden_field_hits": [], "role_key_access": 0,
        "dataset_a_label_access": 0, "new_CER_RR": False, "formal_default_modified": False,
        "protected_files": _protected_hashes(spec),
    }
    target = _root(spec) / spec["materialization"]["verify_receipt"]
    if target.exists():
        prior = read_json(target)
        for key in ("status", "protocol_sha256", "tracks", "technical_valid_tracks", "embeddings", "protected_files"):
            if prior.get(key) != result.get(key):
                raise R3Failure(f"existing A acoustic verify drift: {key}")
        return prior
    write_json_new(target, result)
    return result


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    root = _root(spec)
    result: dict[str, Any] = {"protocol_sha256": spec_sha, "root": str(root), "pid": os.getpid()}
    for name, target in (
        ("audit", root / spec["materialization"]["audit_receipt"]),
        ("freeze", root / spec["materialization"]["freeze_receipt"]),
        ("smoke", root / spec["materialization"]["synthetic_smoke_receipt"]),
        ("materialization", root / spec["materialization"]["receipt"]),
        ("verify", root / spec["materialization"]["verify_receipt"]),
    ):
        result[name] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
    for backbone in ("campp", "eres2netv2"):
        target = root / "embeddings" / backbone / "EMBEDDING_RECEIPT.json"
        progress = root / "embeddings" / backbone / "PROGRESS.json"
        result[backbone] = {"receipt_exists": target.is_file(), "progress": read_json(progress) if progress.is_file() else None}
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "materialize", "embed", "verify", "verify-materialization", "status"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--backbone", choices=("campp", "eres2netv2"))
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "synthetic-smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "materialize":
        result = materialize(args.spec)
    elif args.command == "embed":
        if not args.backbone:
            raise SystemExit("--backbone is required for embed")
        result = embed(args.backbone, args.spec)
    elif args.command == "verify":
        result = verify(args.spec, True)
    elif args.command == "verify-materialization":
        result = verify(args.spec, False)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
