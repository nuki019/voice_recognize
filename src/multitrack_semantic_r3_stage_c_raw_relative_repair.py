"""Role-blind repair trace for ClearVoice per-track RMS postscaling.

The sealed I1 rows retain the postscaled waveform and the RMS measured before
and after ClearVoice's per-track normalization.  Since that normalization is a
positive scalar per track, the cropped pre-normalization waveform is recovered
up to floating-point error by ``postscaled * raw_rms / postscaled_rms``.

This stage is append-only and deliberately stops before any external-dev role
key join.  It produces decision-domain amplitude/activity/reconstruction
features while retaining the already sealed postscaled waveforms as the future
speaker-embedding/ASR content domain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.multitrack_semantic_r3_stage_c_gate_trace import mixture_reconstruction_metrics


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_stage_c_raw_relative_repair.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_semantic_r3_stage_c_raw_relative_repair.py"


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


def canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path: str | Path) -> dict[str, Any]:
    with resolve(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise R3Failure(f"expected JSON object: {path}")
    return value


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with resolve(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise R3Failure(f"expected JSON object at {path}:{line_number}")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def _atomic_write_bytes(path: Path, payload: bytes) -> str:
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
    return _atomic_write_bytes(path, (canonical_json(value) + "\n").encode("utf-8"))


def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    payload = b"".join((canonical_json(row) + "\n").encode("utf-8") for row in rows)
    return _atomic_write_bytes(path, payload)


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
    if spec.get("artifact_type") != "R3_STAGE_C_RAW_RELATIVE_REPAIR_SPEC":
        raise R3Failure("raw-relative repair spec artifact type drift")
    scope = spec.get("scope", {})
    for key in ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
        if int(scope.get(key, -1)) != 0:
            raise R3Failure(f"raw-relative scope access drift: {key}")
    if not bool(scope.get("external_dev_only")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("raw-relative scope must be external-dev only and preserve V5")
    representation = spec["representation"]
    if representation.get("recovery_formula") != "tracks_postscaled * raw_rms / postscaled_rms":
        raise R3Failure("recovery formula drift")
    if representation.get("decision_domain") != "model_output_unpostscaled_pair_shared_peak_scaled":
        raise R3Failure("decision signal domain drift")
    if representation.get("embedding_asr_domain") != "official_postscaled_output":
        raise R3Failure("embedding/ASR signal domain drift")
    if not bool(spec["activity_audit"].get("all_actions_audit_only_before_role_join")):
        raise R3Failure("raw-relative gates must remain audit-only before role join")
    return spec, target, sha256_file(target)


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["execution"]["output_root"])


def _protected_hashes(spec: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative, expected in spec["protected_files"].items():
        result[str(relative)] = verify_hash(relative, expected, f"protected {relative}")["sha256"]
    return result


def _verify_input_chain(spec: Mapping[str, Any]) -> dict[str, Any]:
    verified: dict[str, Any] = {}
    for name, value in spec["inputs"].items():
        verified[name] = verify_hash(value["path"], value["sha256"], name)
        required = value.get("required_status")
        if required is not None:
            receipt = read_json(value["path"])
            if receipt.get("status") != required:
                raise R3Failure(f"{name} status drift: {receipt.get('status')}/{required}")
    i1 = spec["inputs"]["i1_index"]
    if int(i1["rows"]) != 10800 or int(i1["windows"]) != 44020 or int(i1["tracks"]) != 88040:
        raise R3Failure("I1 count contract drift")
    if int(spec["inputs"]["local_track_manifest"]["rows"]) != 88040:
        raise R3Failure("local track count contract drift")
    return verified


def _freeze_path(spec: Mapping[str, Any]) -> Path:
    return _root(spec) / spec["execution"]["freeze_receipt"]


def _halt_path(spec: Mapping[str, Any]) -> Path:
    return _root(spec) / spec["execution"]["propagation_halt_receipt"]


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = load_spec(path)
    root = _root(spec)
    root.mkdir(parents=True, exist_ok=True)
    verified = _verify_input_chain(spec)
    protected = _protected_hashes(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_RAW_RELATIVE_REPAIR_FREEZE_RECEIPT",
        "status": "RAW_RELATIVE_REPAIR_FROZEN_BEFORE_ROLE_KEY_JOIN",
        "created_at": utc_now(),
        "execution_spec": {"path": str(spec_path), "sha256": spec_sha, "bytes": spec_path.stat().st_size},
        "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": sha256_file(TEST_PATH)},
        "verified_inputs": verified,
        "protected_files": protected,
        "recovery_formula": spec["representation"]["recovery_formula"],
        "decision_domain": spec["representation"]["decision_domain"],
        "embedding_asr_domain": spec["representation"]["embedding_asr_domain"],
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    freeze_path = _freeze_path(spec)
    if freeze_path.exists():
        prior = read_json(freeze_path)
        for key in ("execution_spec", "runner", "tests", "verified_inputs", "protected_files"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing raw-relative freeze drift: {key}")
        receipt = prior
    else:
        write_json_new(freeze_path, receipt)

    halt = {
        "schema_version": 1,
        "artifact_type": "R3_POSTSCALE_PROPAGATION_NO_GO_RECEIPT",
        "status": "NO_GO_OLD_POSTSCALED_GLOBAL_TRACK_CHAIN_AS_MAIN_CANDIDATE",
        "created_at": receipt["created_at"],
        "reason": "ClearVoice independently restores each separated track to the input RMS, erasing within-window relative energy and amplifying weak leakage or ghost tracks.",
        "excluded_downstream_artifacts": list(spec["excluded_downstream_artifacts"]),
        "reusable_artifacts": [
            spec["inputs"]["i1_index"]["path"],
            spec["inputs"]["local_track_manifest"]["path"],
            spec["inputs"]["campp_embeddings_receipt"]["path"],
            spec["inputs"]["eres2netv2_embeddings_receipt"]["path"],
        ],
        "required_next_input": "complete sealed role-blind raw-relative trace",
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "freeze_receipt_sha256": sha256_file(freeze_path),
    }
    halt_path = _halt_path(spec)
    if halt_path.exists():
        prior_halt = read_json(halt_path)
        for key in ("status", "reason", "excluded_downstream_artifacts", "reusable_artifacts", "freeze_receipt_sha256"):
            if prior_halt.get(key) != halt.get(key):
                raise R3Failure(f"existing propagation halt receipt drift: {key}")
    else:
        write_json_new(halt_path, halt)
    return receipt


def recover_raw_relative(
    tracks_postscaled: np.ndarray,
    raw_rms: np.ndarray,
    postscaled_rms: np.ndarray,
    epsilon: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    tracks = np.asarray(tracks_postscaled, dtype=np.float32)
    raw = np.asarray(raw_rms, dtype=np.float64)
    post = np.asarray(postscaled_rms, dtype=np.float64)
    if tracks.ndim != 3 or tracks.shape[1] != 2 or raw.shape != tracks.shape[:2] or post.shape != raw.shape:
        raise R3Failure(f"raw-relative recovery shape drift: {tracks.shape}/{raw.shape}/{post.shape}")
    if not np.isfinite(tracks).all() or not np.isfinite(raw).all() or not np.isfinite(post).all():
        raise R3Failure("raw-relative recovery received nonfinite input")
    if np.any(raw <= 0.0) or np.any(post <= epsilon):
        raise R3Failure("raw-relative recovery received nonpositive RMS")
    scales = raw / post
    recovered = tracks.astype(np.float64) * scales[:, :, None]
    recovered_rms = np.sqrt(np.mean(recovered * recovered, axis=2) + epsilon)
    maximum_error = float(np.max(np.abs(recovered_rms - raw)))
    return recovered.astype(np.float32), scales.astype(np.float64), maximum_error


def pair_shared_peak_scale(tracks: np.ndarray, peak_limit: float) -> tuple[np.ndarray, float]:
    values = np.asarray(tracks, dtype=np.float32)
    if values.shape[0] != 2 or values.ndim != 2 or not np.isfinite(values).all():
        raise R3Failure(f"invalid pair for shared scaling: {values.shape}")
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    gain = min(1.0, float(peak_limit) / max(peak, 1e-12))
    return (values * gain).astype(np.float32), float(gain)


def activity_statistics(
    audio: np.ndarray,
    frame_samples: int,
    relative_rms: float,
    absolute_floor: float,
) -> tuple[float, float, float]:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if values.size == 0 or frame_samples <= 0:
        return 0.0, 0.0, 0.0
    padded = np.pad(values, (0, (-values.size) % int(frame_samples)))
    frames = padded.reshape(-1, int(frame_samples))
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    track_rms = float(np.sqrt(np.mean(values * values) + 1e-12))
    threshold = max(float(absolute_floor), float(relative_rms) * track_rms)
    active = frame_rms >= threshold
    fraction = float(active.mean()) if active.size else 0.0
    seconds = float(active.sum() * int(frame_samples) / 16000)
    return fraction, seconds, threshold


def clearvoice_audio_norm(audio: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Reproduce the installed ClearVoice DataReader normalization."""
    values = np.asarray(audio, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise R3Failure("invalid audio for ClearVoice normalization")
    rms = float(np.sqrt(np.mean(values * values)))
    scalar = 10.0 ** (-25.0 / 20.0) / (rms + float(epsilon))
    first = values * scalar
    power = first * first
    selected = power[power > float(power.mean())]
    if selected.size == 0:
        raise R3Failure("ClearVoice normalization has no above-average-power samples")
    rmsx = float(np.sqrt(selected.mean()))
    scalarx = 10.0 ** (-25.0 / 20.0) / (rmsx + float(epsilon))
    result = first * scalarx
    if not np.isfinite(result).all():
        raise R3Failure("ClearVoice normalization produced nonfinite values")
    return result.astype(np.float32)


def _read_input_audio(item: Mapping[str, Any]) -> np.ndarray:
    path = resolve(item["audio_path"])
    if sha256_file(path) != str(item["audio_sha256"]).upper():
        raise R3Failure(f"input audio hash drift: {item['item_id']}")
    audio, sample_rate = sf.read(path, dtype="float64", always_2d=False)
    values = np.asarray(audio, dtype=np.float64)
    if sample_rate != int(item["sample_rate_hz"]) or sample_rate != 16000:
        raise R3Failure(f"input audio sample-rate drift: {item['item_id']}")
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.size != int(item["samples"]) or not np.isfinite(values).all():
        raise R3Failure(f"input audio geometry drift: {item['item_id']}")
    return values


def _window(audio: np.ndarray, start: int, size: int) -> np.ndarray:
    value = np.asarray(audio[int(start) : int(start) + int(size)], dtype=np.float64)
    if value.size < int(size):
        value = np.pad(value, (0, int(size) - value.size))
    if value.size != int(size):
        raise R3Failure("window geometry drift")
    return value


def _waveform_cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    a -= float(a.mean())
    b -= float(b.mean())
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return abs(float(np.dot(a, b) / denominator)) if denominator > 1e-12 else 0.0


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


def _load_inputs(spec: Mapping[str, Any]) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[tuple[int, int], dict[str, Any]]],
    dict[tuple[str, int], dict[str, Any]],
]:
    index_rows = read_jsonl(spec["inputs"]["i1_index"]["path"])
    if len(index_rows) != int(spec["inputs"]["i1_index"]["rows"]):
        raise R3Failure("I1 index row count drift")
    item_rows = read_jsonl(spec["inputs"]["item_index"]["path"])
    items = {str(row["item_id"]): row for row in item_rows}
    if len(items) != len(item_rows) or len(items) != int(spec["inputs"]["item_index"]["rows"]):
        raise R3Failure("item index identity/count drift")
    tracks_by_item: dict[str, dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)
    for row in iter_jsonl(spec["inputs"]["local_track_manifest"]["path"]):
        item_id = str(row["item_id"])
        key = (int(row["window_index"]), int(row["local_track_id"]))
        if key in tracks_by_item[item_id]:
            raise R3Failure(f"duplicate local track key: {item_id}/{key}")
        tracks_by_item[item_id][key] = row
    if sum(len(value) for value in tracks_by_item.values()) != int(spec["inputs"]["local_track_manifest"]["rows"]):
        raise R3Failure("local track manifest count drift")
    pair_meta: dict[tuple[str, int], dict[str, Any]] = {}
    for row in iter_jsonl(spec["inputs"]["old_gate_event_trace"]["path"]):
        if row.get("event_type") != "same_window_pair":
            continue
        key = (str(row["item_id"]), int(row["window_index"]))
        if key in pair_meta:
            raise R3Failure(f"duplicate same-window pair event: {key}")
        pair_meta[key] = row
    if len(pair_meta) != int(spec["inputs"]["i1_index"]["windows"]):
        raise R3Failure(f"same-window pair count drift: {len(pair_meta)}")
    return index_rows, items, tracks_by_item, pair_meta


def _local_row(
    old: Mapping[str, Any],
    item: Mapping[str, Any],
    recovered: np.ndarray,
    shared: np.ndarray,
    recovery_scale: float,
    shared_gain: float,
    pair_raw_rms: Sequence[float],
    activity: Mapping[str, Any],
) -> dict[str, Any]:
    local_id = int(old["local_track_id"])
    other_id = 1 - local_id
    raw = float(pair_raw_rms[local_id])
    other = float(pair_raw_rms[other_id])
    energy_denominator = raw * raw + other * other
    return {
        "case_id": str(item["case_id"]),
        "item_id": str(item["item_id"]),
        "stream": str(item["stream"]),
        "track_id": str(old["track_id"]),
        "window_index": int(old["window_index"]),
        "start_sample": int(old["start_sample"]),
        "local_track_id": local_id,
        "technical_valid": bool(old["technical_valid"]),
        "recovery_domain": "model_output_unpostscaled_relative_amplitude",
        "decision_domain": "model_output_unpostscaled_pair_shared_peak_scaled",
        "recovery_scale": float(recovery_scale),
        "sealed_raw_rms": raw,
        "recovered_raw_rms": float(np.sqrt(np.mean(np.asarray(recovered, dtype=np.float64) ** 2) + 1e-12)),
        "recovered_raw_peak": float(np.max(np.abs(recovered))),
        "pair_shared_gain": float(shared_gain),
        "shared_scaled_rms": float(np.sqrt(np.mean(np.asarray(shared, dtype=np.float64) ** 2) + 1e-12)),
        "shared_scaled_peak": float(np.max(np.abs(shared))),
        "pair_raw_rms_ratio": min(raw, other) / max(raw, other, 1e-12),
        "pair_energy_fraction": (raw * raw / energy_denominator) if energy_denominator > 1e-24 else 0.0,
        "relative_activity_fraction": float(activity["relative_fraction"]),
        "relative_activity_seconds": float(activity["relative_seconds"]),
        "relative_activity_threshold": float(activity["relative_threshold"]),
        "legacy_floor_activity_fraction": float(activity["legacy_fraction"]),
        "legacy_floor_activity_seconds": float(activity["legacy_seconds"]),
        "legacy_floor_activity_threshold": float(activity["legacy_threshold"]),
        "legacy_floor_S0_audit_trigger": bool(activity["legacy_s0"]),
        "old_postscaled_rms": float(old["official_postscaled_rms"]),
        "old_postscaled_activity_fraction": float(old["activity_fraction"]),
        "old_postscaled_activity_seconds": float(old["activity_seconds"]),
        "strict_all_zero_after_shared_scale": bool(np.count_nonzero(shared) == 0),
    }


def _process_rows(
    spec: Mapping[str, Any],
    index_rows: Sequence[Mapping[str, Any]],
    items: Mapping[str, Mapping[str, Any]],
    tracks_by_item: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    pair_meta: Mapping[tuple[str, int], Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    representation = spec["representation"]
    activity_cfg = spec["activity_audit"]
    tolerance = float(representation["recovery_rms_absolute_tolerance"])
    epsilon = float(representation["rms_epsilon"])
    local_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    maximum_error = 0.0
    counts: Counter[str] = Counter()
    started = time.perf_counter()
    for index_row in index_rows:
        item_id = str(index_row["item_id"])
        if item_id not in items or item_id not in tracks_by_item:
            raise R3Failure(f"raw-relative input mapping missing: {item_id}")
        item = items[item_id]
        npz_path = resolve(index_row["path"])
        if sha256_file(npz_path) != str(index_row["sha256"]).upper():
            raise R3Failure(f"sealed I1 NPZ hash drift: {item_id}")
        with np.load(npz_path, allow_pickle=False) as payload:
            starts = payload["starts"].astype(np.int64)
            postscaled = payload["tracks_postscaled"].astype(np.float32)
            raw_rms = payload["raw_rms"].astype(np.float64)
            postscaled_rms = payload["postscaled_rms"].astype(np.float64)
        recovered, scales, error = recover_raw_relative(postscaled, raw_rms, postscaled_rms, epsilon)
        maximum_error = max(maximum_error, error)
        if error > tolerance:
            raise R3Failure(f"raw-relative RMS recovery error: {item_id}/{error}/{tolerance}")
        expected_tracks = tracks_by_item[item_id]
        if len(expected_tracks) != 2 * len(starts):
            raise R3Failure(f"local-track mapping count drift: {item_id}")
        source_audio = _read_input_audio(item)
        for window_index, start in enumerate(starts.tolist()):
            raw_pair = recovered[window_index]
            shared_pair, shared_gain = pair_shared_peak_scale(
                raw_pair, float(representation["decision_shared_peak_limit"])
            )
            normalized_input = clearvoice_audio_norm(_window(source_audio, int(start), int(raw_pair.shape[1])))
            raw_values = raw_rms[window_index].tolist()
            activity_values: list[dict[str, Any]] = []
            for local_id in range(2):
                relative_fraction, relative_seconds, relative_threshold = activity_statistics(
                    shared_pair[local_id],
                    int(activity_cfg["frame_samples"]),
                    float(activity_cfg["relative_rms"]),
                    0.0,
                )
                legacy_fraction, legacy_seconds, legacy_threshold = activity_statistics(
                    shared_pair[local_id],
                    int(activity_cfg["frame_samples"]),
                    float(activity_cfg["relative_rms"]),
                    float(activity_cfg["legacy_absolute_floor"]),
                )
                legacy_s0 = bool(
                    legacy_seconds < float(activity_cfg["minimum_activity_seconds"])
                    or legacy_fraction < float(activity_cfg["minimum_activity_fraction"])
                )
                activity_values.append(
                    {
                        "relative_fraction": relative_fraction,
                        "relative_seconds": relative_seconds,
                        "relative_threshold": relative_threshold,
                        "legacy_fraction": legacy_fraction,
                        "legacy_seconds": legacy_seconds,
                        "legacy_threshold": legacy_threshold,
                        "legacy_s0": legacy_s0,
                    }
                )
                if legacy_s0:
                    counts["legacy_floor_S0"] += 1
                old = expected_tracks[(window_index, local_id)]
                local_rows.append(
                    _local_row(
                        old,
                        item,
                        raw_pair[local_id],
                        shared_pair[local_id],
                        float(scales[window_index, local_id]),
                        shared_gain,
                        raw_values,
                        activity_values[-1],
                    )
                )
            metadata = pair_meta[(item_id, window_index)]
            reconstruction = mixture_reconstruction_metrics(normalized_input, raw_pair[0], raw_pair[1])
            pair_ratio = min(raw_values) / max(max(raw_values), 1e-12)
            pair_rows.append(
                {
                    "case_id": str(item["case_id"]),
                    "item_id": item_id,
                    "stream": str(item["stream"]),
                    "window_index": int(window_index),
                    "start_sample": int(start),
                    "track_ids": [
                        str(expected_tracks[(window_index, 0)]["track_id"]),
                        str(expected_tracks[(window_index, 1)]["track_id"]),
                    ],
                    "pair_raw_rms_ratio": float(pair_ratio),
                    "pair_shared_gain": float(shared_gain),
                    "pair_waveform_cosine": _waveform_cosine(raw_pair[0], raw_pair[1]),
                    "pair_campp_cosine": float(metadata["pair_campp_cosine"]),
                    "pair_eres2netv2_cosine": float(metadata["pair_eres2netv2_cosine"]),
                    "pair_dual_embedding_min_cosine": float(metadata["pair_dual_embedding_min_cosine"]),
                    "raw_ratio_below_0_08_audit": bool(pair_ratio < 0.08),
                    "track0_legacy_floor_S0_audit": bool(activity_values[0]["legacy_s0"]),
                    "track1_legacy_floor_S0_audit": bool(activity_values[1]["legacy_s0"]),
                    **reconstruction,
                }
            )
            if pair_ratio < 0.08:
                counts["raw_ratio_below_0_08"] += 1
            counts["windows"] += 1
        counts["items"] += 1
    return local_rows, pair_rows, {
        "items": counts["items"],
        "windows": counts["windows"],
        "local_tracks": len(local_rows),
        "pair_rows": len(pair_rows),
        "maximum_recovery_rms_absolute_error": maximum_error,
        "legacy_floor_S0_audit_tracks": counts["legacy_floor_S0"],
        "raw_ratio_below_0_08_windows": counts["raw_ratio_below_0_08"],
        "runtime_seconds": time.perf_counter() - started,
    }


def _shard_paths(root: Path, shard_index: int) -> tuple[Path, Path, Path]:
    shard_root = root / "shards"
    stem = f"shard_{shard_index:04d}"
    return shard_root / f"{stem}.local.jsonl", shard_root / f"{stem}.pair.jsonl", shard_root / f"{stem}.receipt.json"


def _validate_shard(spec_sha: str, receipt_path: Path, source_start: int, source_end: int) -> dict[str, Any]:
    receipt = read_json(receipt_path)
    if receipt.get("status") != "RAW_RELATIVE_SHARD_COMPLETE" or receipt.get("execution_spec_sha256") != spec_sha:
        raise R3Failure(f"raw-relative shard receipt drift: {receipt_path}")
    if list(receipt.get("source_offset_range", [])) != [source_start, source_end - 1]:
        raise R3Failure(f"raw-relative shard source range drift: {receipt_path}")
    for name in ("local_trace", "pair_trace"):
        info = receipt[name]
        verify_hash(info["path"], info["sha256"], f"raw-relative shard {name}")
    return receipt


def _run_shard(
    spec: Mapping[str, Any],
    spec_sha: str,
    shard_index: int,
    source_start: int,
    source_end: int,
    index_rows: Sequence[Mapping[str, Any]],
    items: Mapping[str, Mapping[str, Any]],
    tracks_by_item: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    pair_meta: Mapping[tuple[str, int], Mapping[str, Any]],
    root: Path,
) -> dict[str, Any]:
    local_path, pair_path, receipt_path = _shard_paths(root, shard_index)
    if receipt_path.exists():
        return _validate_shard(spec_sha, receipt_path, source_start, source_end)
    local_rows, pair_rows, summary = _process_rows(
        spec, index_rows[source_start:source_end], items, tracks_by_item, pair_meta
    )
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = set()
    for row in [*local_rows, *pair_rows]:
        hits.update(_forbidden_hits(row, forbidden))
    if hits:
        raise R3Failure(f"forbidden raw-relative shard fields: {sorted(hits)}")
    local_sha = write_jsonl_new(local_path, local_rows)
    pair_sha = write_jsonl_new(pair_path, pair_rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_RAW_RELATIVE_REPAIR_SHARD_RECEIPT",
        "status": "RAW_RELATIVE_SHARD_COMPLETE",
        "created_at": utc_now(),
        "execution_spec_sha256": spec_sha,
        "source_offset_range": [source_start, source_end - 1],
        "source_rows": source_end - source_start,
        "local_trace": {"path": str(local_path), "sha256": local_sha, "rows": len(local_rows)},
        "pair_trace": {"path": str(pair_path), "sha256": pair_sha, "rows": len(pair_rows)},
        "summary": summary,
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
    }
    write_json_new(receipt_path, receipt)
    return receipt


def _merge_files_new(path: Path, sources: Sequence[Path]) -> tuple[str, int]:
    if path.exists():
        raise R3Failure(f"final append-only artifact exists without reusable final receipt: {path}")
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


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise R3Failure("cannot summarize empty values")
    return {
        "minimum": float(np.min(array)),
        "p10": float(np.quantile(array, 0.10)),
        "median": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "maximum": float(np.max(array)),
    }


def _summarize_final(local_path: Path, pair_path: Path) -> dict[str, Any]:
    post_ratios_by_window: dict[tuple[str, int], list[float]] = defaultdict(list)
    shared_s0 = 0
    recovery_errors: list[float] = []
    for row in iter_jsonl(local_path):
        post_ratios_by_window[(str(row["item_id"]), int(row["window_index"]))].append(float(row["old_postscaled_rms"]))
        shared_s0 += bool(row["legacy_floor_S0_audit_trigger"])
        recovery_errors.append(abs(float(row["recovered_raw_rms"]) - float(row["sealed_raw_rms"])))
    raw_ratios: list[float] = []
    residuals: list[float] = []
    raw_below = 0
    for row in iter_jsonl(pair_path):
        ratio = float(row["pair_raw_rms_ratio"])
        raw_ratios.append(ratio)
        residuals.append(float(row["least_squares_relative_residual"]))
        raw_below += ratio < 0.08
    post_ratios = [min(v) / max(max(v), 1e-12) for v in post_ratios_by_window.values() if len(v) == 2]
    return {
        "raw_pair_rms_ratio": _quantiles(raw_ratios),
        "old_postscaled_pair_rms_ratio": _quantiles(post_ratios),
        "old_postscaled_pairs_within_2_percent": sum(value >= 0.98 for value in post_ratios),
        "old_postscaled_pairs_within_2_percent_fraction": sum(value >= 0.98 for value in post_ratios) / len(post_ratios),
        "raw_ratio_below_0_08_windows": raw_below,
        "raw_ratio_below_0_08_fraction": raw_below / len(raw_ratios),
        "shared_scaled_legacy_floor_S0_tracks": shared_s0,
        "shared_scaled_legacy_floor_S0_fraction": shared_s0 / len(recovery_errors),
        "least_squares_relative_residual": _quantiles(residuals),
        "maximum_recovery_rms_absolute_error": max(recovery_errors),
    }


@contextmanager
def writer_lock(root: Path, name: str) -> Iterator[None]:
    path = root / name
    root.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise R3Failure(f"raw-relative writer lock exists: {path}")
    payload = {"pid": os.getpid(), "created_at": utc_now(), "stage": "raw_relative_repair"}
    _atomic_write_bytes(path, (canonical_json(payload) + "\n").encode("utf-8"))
    try:
        yield
    finally:
        if path.exists():
            current = read_json(path)
            if int(current.get("pid", -1)) == os.getpid():
                path.unlink()


def smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    freeze(path)
    index_rows, items, tracks_by_item, pair_meta = _load_inputs(spec)
    count = int(spec["execution"]["smoke_source_rows"])
    local_rows, pair_rows, summary = _process_rows(
        spec, index_rows[:count], items, tracks_by_item, pair_meta
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_RAW_RELATIVE_REPAIR_SMOKE_RECEIPT",
        "status": "RAW_RELATIVE_REPAIR_SMOKE_COMPLETE",
        "created_at": utc_now(),
        "execution_spec_sha256": spec_sha,
        "source_rows": count,
        "local_rows": len(local_rows),
        "pair_rows": len(pair_rows),
        "summary": summary,
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
    }
    target = _root(spec) / spec["execution"]["smoke_receipt"]
    if target.exists():
        prior = read_json(target)
        for key in ("execution_spec_sha256", "source_rows", "local_rows", "pair_rows"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing raw-relative smoke drift: {key}")
        return prior
    write_json_new(target, receipt)
    return receipt


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    root = _root(spec)
    receipt_path = root / spec["execution"]["receipt"]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "FULL_ROLE_BLIND_RAW_RELATIVE_REPAIR_TRACE_COMPLETE":
            raise R3Failure("existing raw-relative final receipt status drift")
        verify(path)
        return receipt
    freeze(path)
    smoke(path)
    index_rows, items, tracks_by_item, pair_meta = _load_inputs(spec)
    width = int(spec["execution"]["source_rows_per_shard"])
    shard_receipts: list[dict[str, Any]] = []
    started = time.perf_counter()
    with writer_lock(root, str(spec["execution"]["writer_lock"])):
        for shard_index, source_start in enumerate(range(0, len(index_rows), width)):
            source_end = min(len(index_rows), source_start + width)
            shard_receipts.append(
                _run_shard(
                    spec,
                    spec_sha,
                    shard_index,
                    source_start,
                    source_end,
                    index_rows,
                    items,
                    tracks_by_item,
                    pair_meta,
                    root,
                )
            )
            progress = {
                "schema_version": 1,
                "artifact_type": "R3_STAGE_C_RAW_RELATIVE_REPAIR_PROGRESS",
                "updated_at": utc_now(),
                "completed_source_rows": source_end,
                "total_source_rows": len(index_rows),
                "completed_shards": shard_index + 1,
                "role_key_access": 0,
            }
            progress_path = root / "R3_STAGE_C_RAW_RELATIVE_REPAIR_PROGRESS.json"
            temporary = progress_path.with_name(f".{progress_path.name}.{os.getpid()}.tmp")
            temporary.write_text(canonical_json(progress) + "\n", encoding="utf-8")
            os.replace(temporary, progress_path)

        local_paths = [resolve(value["local_trace"]["path"]) for value in shard_receipts]
        pair_paths = [resolve(value["pair_trace"]["path"]) for value in shard_receipts]
        local_path = root / spec["execution"]["local_trace"]
        pair_path = root / spec["execution"]["pair_trace"]
        local_sha, local_count = _merge_files_new(local_path, local_paths)
        pair_sha, pair_count = _merge_files_new(pair_path, pair_paths)
        expected_local = int(spec["inputs"]["i1_index"]["tracks"])
        expected_pair = int(spec["inputs"]["i1_index"]["windows"])
        if local_count != expected_local or pair_count != expected_pair:
            raise R3Failure(f"raw-relative final row count drift: {local_count}/{pair_count}")
        summary = _summarize_final(local_path, pair_path)
        maximum_shard_error = max(
            float(value["summary"]["maximum_recovery_rms_absolute_error"]) for value in shard_receipts
        )
        if maximum_shard_error > float(spec["representation"]["recovery_rms_absolute_tolerance"]):
            raise R3Failure("raw-relative shard recovery tolerance failure")
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_RAW_RELATIVE_REPAIR_RECEIPT",
            "status": "FULL_ROLE_BLIND_RAW_RELATIVE_REPAIR_TRACE_COMPLETE",
            "created_at": utc_now(),
            "execution_spec_sha256": spec_sha,
            "freeze_receipt_sha256": sha256_file(_freeze_path(spec)),
            "propagation_halt_receipt_sha256": sha256_file(_halt_path(spec)),
            "source_rows": len(index_rows),
            "windows": pair_count,
            "tracks": local_count,
            "shards": len(shard_receipts),
            "local_trace": {"path": str(local_path), "sha256": local_sha, "rows": local_count},
            "pair_trace": {"path": str(pair_path), "sha256": pair_sha, "rows": pair_count},
            "summary": summary,
            "maximum_shard_recovery_rms_absolute_error": maximum_shard_error,
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "protected_files": _protected_hashes(spec),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
    verify(path)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(path)
    receipt_path = _root(spec) / spec["execution"]["receipt"]
    if not receipt_path.is_file():
        raise R3Failure("raw-relative final receipt is missing")
    receipt = read_json(receipt_path)
    if receipt.get("status") != "FULL_ROLE_BLIND_RAW_RELATIVE_REPAIR_TRACE_COMPLETE":
        raise R3Failure("raw-relative final receipt status drift")
    if receipt.get("execution_spec_sha256") != spec_sha:
        raise R3Failure("raw-relative final receipt spec drift")
    if int(receipt.get("role_key_access", -1)) != 0 or int(receipt.get("external_test_access", -1)) != 0:
        raise R3Failure("raw-relative final receipt access drift")
    if int(receipt.get("dataset_a_audio_access", -1)) != 0 or int(receipt.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("raw-relative final receipt Dataset A access drift")
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits: set[str] = set()
    for name, expected_rows in (
        ("local_trace", int(spec["inputs"]["i1_index"]["tracks"])),
        ("pair_trace", int(spec["inputs"]["i1_index"]["windows"])),
    ):
        info = receipt[name]
        verify_hash(info["path"], info["sha256"], f"raw-relative final {name}")
        count = 0
        for row in iter_jsonl(info["path"]):
            count += 1
            hits.update(_forbidden_hits(row, forbidden))
        if count != expected_rows or int(info.get("rows", -1)) != expected_rows:
            raise R3Failure(f"raw-relative final {name} count drift: {count}/{expected_rows}")
    if hits:
        raise R3Failure(f"raw-relative final forbidden fields: {sorted(hits)}")
    if float(receipt["summary"]["maximum_recovery_rms_absolute_error"]) > float(
        spec["representation"]["recovery_rms_absolute_tolerance"]
    ):
        raise R3Failure("raw-relative final recovery error exceeds tolerance")
    _protected_hashes(spec)
    return {
        "status": "RAW_RELATIVE_REPAIR_TRACE_VERIFIED",
        "receipt_sha256": sha256_file(receipt_path),
        "local_rows": int(receipt["local_trace"]["rows"]),
        "pair_rows": int(receipt["pair_trace"]["rows"]),
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "smoke", "run", "verify", "all"])
    parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "smoke":
        result = smoke(args.spec)
    elif args.command == "run":
        result = run(args.spec)
    elif args.command == "verify":
        result = verify(args.spec)
    else:
        freeze(args.spec)
        smoke(args.spec)
        result = run(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
