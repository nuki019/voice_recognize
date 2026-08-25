"""Materialize A-domain R1 global tracks with exact-length overlap-add.

The stage is role/reference blind.  Missing target activity is represented as
zero and is never filled with another track.  Singleton stability is explicitly
reported as not estimable rather than one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf

from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_bytes,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_global_tracks.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_global_tracks.py"


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


def _out(spec: Mapping[str, Any], key: str) -> Path:
    return _root(spec) / str(spec["outputs"][key])


def _replace_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_bytes(payload)


def _forbidden_hits(value: Any, forbidden: set[str]) -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in forbidden:
                hits.append(str(key))
            hits.extend(_forbidden_hits(child, forbidden))
    elif isinstance(value, (list, tuple)):
        for child in value:
            hits.extend(_forbidden_hits(child, forbidden))
    return hits


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_SPEC":
        raise R3Failure("unexpected global-track artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_ASSOCIATION_BEFORE_RECONSTRUCTION":
        raise R3Failure("global-track protocol status drift")
    scope = spec.get("scope", {})
    if int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("global-track protocol accesses protected labels")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("global-track protocol claims a formal result")
    audio = spec.get("audio", {})
    if int(audio.get("sample_rate_hz", 0)) != 16000 or int(audio.get("window_samples", 0)) != 32000:
        raise R3Failure("global-track audio contract drift")
    if str(audio.get("crossfade")) != "complementary_sine_squared" or str(audio.get("gap_fill")) != "zero":
        raise R3Failure("global-track reconstruction rule drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(path): sha256_file(path) for path in spec["protected_files"]}


def _verify_inputs(spec: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[tuple[str, str], int]]:
    parent_info = spec["inputs"]["association_verify_receipt"]
    verify_hash(parent_info["path"], parent_info["sha256"], "association verify receipt")
    parent = load_json(parent_info["path"])
    if parent.get("status") != parent_info["required_status"] or int(parent.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("association parent receipt drift")
    manifest_info = spec["inputs"]["association_global_manifest"]
    verify_hash(manifest_info["path"], manifest_info["sha256"], "association global manifest")
    rows = read_jsonl(manifest_info["path"])
    if len(rows) != int(manifest_info["rows"]):
        raise R3Failure("association global manifest row drift")
    required = {"sample_id", "stream", "global_track_id", "node_count", "start_samples", "track_ids", "wav_paths"}
    if any(not required.issubset(row) for row in rows):
        raise R3Failure("association global manifest schema drift")
    key_rows: dict[tuple[str, str], int] = {}
    for name in ("dev_separation_index", "holdout_separation_index"):
        info = spec["inputs"][name]
        verify_hash(info["path"], info["sha256"], name)
        index = read_jsonl(info["path"])
        if len(index) != int(info["rows"]):
            raise R3Failure(f"{name} row drift")
        for row in index:
            key = (str(row["sample_id"]), str(row["stream"]))
            if key in key_rows:
                raise R3Failure(f"duplicate sample/stream in separation indices: {key}")
            key_rows[key] = int(row["samples"])
    manifest_keys = {(str(row["sample_id"]), str(row["stream"])) for row in rows}
    if manifest_keys != set(key_rows):
        raise R3Failure(f"global/separation key mismatch: {len(manifest_keys)} != {len(key_rows)}")
    forbidden = {str(value).casefold() for value in spec["forbidden_output_keys"]}
    if _forbidden_hits(rows, forbidden):
        raise R3Failure("forbidden fields in global-track input")
    if _protected(spec) != {str(k): str(v).upper() for k, v in spec["protected_files"].items()}:
        raise R3Failure("protected file hash drift")
    return rows, key_rows


def overlap_add(
    tracks: Sequence[np.ndarray], starts: Sequence[int], output_samples: int, peak_limit: float
) -> tuple[np.ndarray, dict[str, Any]]:
    if len(tracks) != len(starts) or output_samples <= 0 or not tracks:
        raise R3Failure("invalid overlap-add contract")
    order = sorted(range(len(starts)), key=lambda index: (int(starts[index]), index))
    ordered_starts = [int(starts[index]) for index in order]
    ordered_tracks = [np.asarray(tracks[index], dtype=np.float32).reshape(-1) for index in order]
    if any(value.size <= 0 or not np.isfinite(value).all() for value in ordered_tracks):
        raise R3Failure("invalid overlap-add waveform")
    output = np.zeros(output_samples, dtype=np.float64)
    total = np.zeros(output_samples, dtype=np.float64)
    for index, (start, values) in enumerate(zip(ordered_starts, ordered_tracks, strict=True)):
        if start < 0:
            raise R3Failure("negative track start")
        stop = min(output_samples, start + values.size)
        if stop <= start:
            continue
        segment = values[: stop - start].astype(np.float64)
        weights = np.ones(segment.size, dtype=np.float64)
        if index > 0:
            previous_stop = ordered_starts[index - 1] + ordered_tracks[index - 1].size
            overlap = min(segment.size, max(0, previous_stop - start))
            if overlap:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                weights[:overlap] *= np.sin(phase) ** 2
        if index + 1 < len(ordered_starts):
            next_start = ordered_starts[index + 1]
            overlap = min(segment.size, max(0, start + values.size - next_start))
            if overlap:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                weights[-overlap:] *= np.cos(phase) ** 2
        output[start:stop] += segment * weights
        total[start:stop] += weights
    active = total > 1e-12
    output[active] /= total[active]
    output[~active] = 0.0
    if not np.isfinite(output).all():
        raise R3Failure("nonfinite reconstructed global track")
    peak_before = float(np.max(np.abs(output))) if output.size else 0.0
    gain = min(1.0, float(peak_limit) / max(peak_before, 1e-12))
    output *= gain
    return output.astype(np.float32), {
        "peak_before_limit": peak_before,
        "peak_gain": gain,
        "peak_after_limit": float(np.max(np.abs(output))) if output.size else 0.0,
        "active_fraction": float(active.mean()) if active.size else 0.0,
        "covered_samples": int(active.sum()),
    }


def _global_uid(row: Mapping[str, Any]) -> str:
    payload = f"{row['sample_id']}|{row['stream']}|{row['global_track_id']}".encode("utf-8")
    return "a1g_" + hashlib.sha256(payload).hexdigest()[:32].upper()


def _write_wav_new(path: Path, values: np.ndarray, sample_rate: int, subtype: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return sha256_file(path)
    temporary = path.with_name(f"{path.stem}.partial.{os.getpid()}{path.suffix}")
    try:
        sf.write(temporary, np.asarray(values, dtype=np.float32), sample_rate, subtype=subtype, format="WAV")
        with temporary.open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _materialize_row(row: Mapping[str, Any], samples: int, spec: Mapping[str, Any]) -> dict[str, Any]:
    paths = [resolve(value) for value in row["wav_paths"]]
    if len(paths) != int(row["node_count"]) or len(paths) != len(row["start_samples"]):
        raise R3Failure("global track node lineage drift")
    tracks: list[np.ndarray] = []
    for path in paths:
        values, rate = sf.read(path, dtype="float32", always_2d=False)
        wave = np.asarray(values, dtype=np.float32)
        if rate != int(spec["audio"]["sample_rate_hz"]) or wave.ndim != 1 or wave.size != int(spec["audio"]["window_samples"]):
            raise R3Failure(f"invalid local track WAV: {path}")
        tracks.append(wave)
    output, diagnostics = overlap_add(tracks, list(map(int, row["start_samples"])), samples, float(spec["audio"]["peak_limit"]))
    uid = _global_uid(row)
    wav_path = _out(spec, "wav_root") / str(row["stream"]) / str(row["sample_id"]) / f"{uid}.wav"
    wav_sha = _write_wav_new(wav_path, output, int(spec["audio"]["sample_rate_hz"]), str(spec["audio"]["subtype"]))
    return {
        "global_track_uid": uid,
        "sample_id": str(row["sample_id"]),
        "stream": str(row["stream"]),
        "association_track_id": str(row["global_track_id"]),
        "node_count": int(row["node_count"]),
        "singleton_stability": "not_estimable" if int(row["node_count"]) == 1 else "estimable",
        "window_indices": list(map(int, row["window_indices"])),
        "start_samples": list(map(int, row["start_samples"])),
        "track_ids": list(map(str, row["track_ids"])),
        "samples": int(samples),
        "duration_seconds": float(samples / int(spec["audio"]["sample_rate_hz"])),
        "sample_rate_hz": int(spec["audio"]["sample_rate_hz"]),
        "subtype": str(spec["audio"]["subtype"]),
        "peak_before_limit": diagnostics["peak_before_limit"],
        "peak_gain": diagnostics["peak_gain"],
        "peak_after_limit": diagnostics["peak_after_limit"],
        "active_fraction": diagnostics["active_fraction"],
        "covered_samples": diagnostics["covered_samples"],
        "empty_track": bool(not np.any(np.abs(output) > 1e-8)),
        "path_alignment_ok": True,
        "fallback_source": "none",
        "wav_path": str(wav_path),
        "wav_sha256": wav_sha,
    }


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    rows, keys = _verify_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_GLOBAL_TRACK_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(rows),
        "sample_stream_keys": len(keys),
        "wake_rows": sum(str(row["stream"]) == "wake" for row in rows),
        "command_rows": sum(str(row["stream"]) == "command" for row in rows),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "audit_receipt"), receipt)
    return receipt


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    first = np.ones(32000, dtype=np.float32) * 0.1
    second = np.ones(32000, dtype=np.float32) * 0.2
    output, detail = overlap_add([first, second], [0, 16000], 48000, float(spec["audio"]["peak_limit"]))
    if output.size != 48000 or not np.isfinite(output).all() or float(np.max(np.abs(output))) > float(spec["audio"]["peak_limit"]) + 1e-6:
        raise R3Failure("global-track synthetic smoke failed")
    gap, gap_detail = overlap_add([first, second], [0, 40000], 72000, float(spec["audio"]["peak_limit"]))
    if np.any(gap[32000:40000] != 0.0):
        raise R3Failure("global-track zero gap-fill smoke failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_GLOBAL_TRACK_SYNTHETIC_SMOKE_PASS",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "scenarios": {"exact_length": True, "finite": True, "peak_limited": True, "zero_gap_fill": True, "crossfade": detail, "gap": gap_detail},
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
    }
    write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("global-track audit/smoke required before freeze")
    rows, _ = _verify_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_GLOBAL_TRACKS_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "rows": len(rows),
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH),
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def _shard_paths(spec: Mapping[str, Any], index: int) -> tuple[Path, Path]:
    root = _out(spec, "shard_root")
    return root / f"shard_{index:04d}.jsonl", root / f"shard_{index:04d}.receipt.json"


def _existing_shard(spec: Mapping[str, Any], index: int, expected_uids: Sequence[str], spec_sha: str) -> list[dict[str, Any]] | None:
    raw_path, receipt_path = _shard_paths(spec, index)
    if not raw_path.exists() and not receipt_path.exists():
        return None
    if not raw_path.is_file() or not receipt_path.is_file():
        raise R3Failure(f"incomplete global-track shard {index}")
    receipt = load_json(receipt_path)
    if receipt.get("protocol_sha256") != spec_sha or int(receipt.get("shard_index", -1)) != index:
        raise R3Failure(f"global-track shard receipt drift {index}")
    verify_hash(raw_path, receipt["sha256"], f"global-track shard {index}")
    rows = read_jsonl(raw_path)
    if [str(row["global_track_uid"]) for row in rows] != list(expected_uids):
        raise R3Failure(f"global-track shard UID drift {index}")
    return rows


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    freeze_path = _out(spec, "freeze_receipt")
    if not freeze_path.is_file():
        raise R3Failure("freeze global tracks before run")
    frozen = load_json(freeze_path)
    if frozen.get("status") != "A_DOMAIN_R1_GLOBAL_TRACKS_FROZEN_BEFORE_RUN" or frozen.get("protocol_sha256") != spec_sha:
        raise R3Failure("global-track freeze drift")
    if str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)) or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
        raise R3Failure("global-track code changed after freeze")
    rows, key_samples = _verify_inputs(spec)
    size = int(spec["execution"]["rows_per_shard"])
    started = time.perf_counter()
    shards: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        for index, offset in enumerate(range(0, len(rows), size)):
            current = rows[offset: offset + size]
            expected = [_global_uid(row) for row in current]
            output = _existing_shard(spec, index, expected, spec_sha)
            if output is None:
                output = [_materialize_row(row, key_samples[(str(row["sample_id"]), str(row["stream"]))], spec) for row in current]
                forbidden = {str(value).casefold() for value in spec["forbidden_output_keys"]}
                if _forbidden_hits(output, forbidden):
                    raise R3Failure(f"global-track shard forbidden fields {index}")
                raw_path, receipt_path = _shard_paths(spec, index)
                raw_sha = write_jsonl_new(raw_path, output)
                receipt = {
                    "schema_version": 1,
                    "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_SHARD_RECEIPT",
                    "status": "A_DOMAIN_R1_GLOBAL_TRACK_SHARD_COMPLETE",
                    "protocol_sha256": spec_sha,
                    "created_at": utc_now(),
                    "shard_index": index,
                    "offset_range": [offset, offset + len(current) - 1],
                    "rows": len(output),
                    "sha256": raw_sha,
                    "empty_tracks": sum(bool(row["empty_track"]) for row in output),
                    "role_key_access": 0,
                    "dataset_a_label_access": 0,
                    "new_CER_RR": False,
                }
                write_json_new(receipt_path, receipt)
            all_rows.extend(output)
            raw_path, receipt_path = _shard_paths(spec, index)
            shards.append({"path": str(receipt_path), "sha256": sha256_file(receipt_path), "rows": len(output), "raw_path": str(raw_path), "raw_sha256": sha256_file(raw_path)})
            _replace_json(_out(spec, "progress"), {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_PROGRESS",
                "updated_at": utc_now(),
                "pid": os.getpid(),
                "done": offset + len(current),
                "total": len(rows),
                "empty_tracks": sum(bool(row["empty_track"]) for row in all_rows),
            })
            print(json.dumps({"stage": "A_GLOBAL_TRACKS", "done": offset + len(current), "total": len(rows), "empty": sum(bool(row["empty_track"]) for row in all_rows)}, ensure_ascii=False), flush=True)
    manifest_path = _out(spec, "manifest")
    manifest_sha = write_jsonl_new(manifest_path, all_rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_RUN_RECEIPT",
        "status": "A_DOMAIN_R1_GLOBAL_TRACKS_COMPLETE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(all_rows),
        "wake_rows": sum(str(row["stream"]) == "wake" for row in all_rows),
        "command_rows": sum(str(row["stream"]) == "command" for row in all_rows),
        "singleton_rows": sum(str(row["singleton_stability"]) == "not_estimable" for row in all_rows),
        "empty_tracks": sum(bool(row["empty_track"]) for row in all_rows),
        "peak_limited_rows": sum(float(row["peak_gain"]) < 1.0 for row in all_rows),
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(all_rows)},
        "shards": shards,
        "runtime_seconds": time.perf_counter() - started,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "official_efficiency_batch": 1,
        "official_efficiency_measured": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "run_receipt"), receipt)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    run_path = _out(spec, "run_receipt")
    freeze_path = _out(spec, "freeze_receipt")
    if not run_path.is_file() or not freeze_path.is_file():
        raise R3Failure("missing global-track run/freeze receipt")
    run_receipt = load_json(run_path)
    frozen = load_json(freeze_path)
    if run_receipt.get("protocol_sha256") != spec_sha or frozen.get("protocol_sha256") != spec_sha:
        raise R3Failure("global-track protocol drift")
    source_rows, key_samples = _verify_inputs(spec)
    verify_hash(run_receipt["manifest"]["path"], run_receipt["manifest"]["sha256"], "global-track manifest")
    rows = read_jsonl(run_receipt["manifest"]["path"])
    if len(rows) != len(source_rows) or len({str(row["global_track_uid"]) for row in rows}) != len(rows):
        raise R3Failure("global-track manifest coverage/UID drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"global-track forbidden fields: {hits}")
    for row in rows:
        verify_hash(row["wav_path"], row["wav_sha256"], str(row["global_track_uid"]))
        info = sf.info(resolve(row["wav_path"]))
        expected = key_samples[(str(row["sample_id"]), str(row["stream"]))]
        if info.samplerate != int(spec["audio"]["sample_rate_hz"]) or info.frames != expected or info.channels != 1 or info.subtype != str(spec["audio"]["subtype"]):
            raise R3Failure(f"global-track WAV contract drift: {row['global_track_uid']}")
        if float(row["peak_after_limit"]) > float(spec["audio"]["peak_limit"]) + 1e-6 or not bool(row["path_alignment_ok"]):
            raise R3Failure(f"global-track QA failure: {row['global_track_uid']}")
        if int(row["node_count"]) == 1 and str(row["singleton_stability"]) != "not_estimable":
            raise R3Failure("singleton stability incorrectly estimated")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_GLOBAL_TRACK_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_GLOBAL_TRACKS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(rows),
        "wake_rows": sum(str(row["stream"]) == "wake" for row in rows),
        "command_rows": sum(str(row["stream"]) == "command" for row in rows),
        "empty_tracks": sum(bool(row["empty_track"]) for row in rows),
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "verify_receipt"), receipt)
    return receipt


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    result: dict[str, Any] = {"protocol_sha256": spec_sha, "root": str(_root(spec))}
    for key in ("audit_receipt", "synthetic_smoke_receipt", "freeze_receipt", "progress", "manifest", "run_receipt", "verify_receipt"):
        target = _out(spec, key)
        result[key] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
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
