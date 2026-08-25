from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import soundfile as sf

from src.multitrack_semantic_r2 import overlap_add_selected
from src.multitrack_semantic_r3_gate_audit import R3Failure


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_stage_c_gate_trace.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_semantic_r3_stage_c_gate_trace.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256_file(path: str | Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with resolve(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(resolve(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise R3Failure(f"expected JSON object: {path}")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with resolve(path).open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise R3Failure(f"expected JSON object at {path}:{number}")
            rows.append(value)
    return rows


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _atomic_bytes_new(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_file() and path.read_bytes() == payload:
            return sha256_file(path)
        raise R3Failure(f"immutable artifact already exists with different bytes: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def write_json_new(path: Path, value: Mapping[str, Any]) -> str:
    payload = (json.dumps(dict(value), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return _atomic_bytes_new(path, payload)


def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    return _atomic_bytes_new(path, _jsonl_bytes(rows))


def atomic_npz_new(path: Path, **arrays: Any) -> str:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return _atomic_bytes_new(path, buffer.getvalue())


def _verify_hash(path: str | Path, expected: str, label: str) -> str:
    observed = sha256_file(path)
    if observed != str(expected).upper():
        raise R3Failure(f"{label} hash drift: {observed} != {expected}")
    return observed


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    resolved = resolve(path)
    spec = read_json(resolved)
    if spec.get("artifact_type") != "R3_STAGE_C_ROLE_BLIND_GATE_TRACE_SPEC":
        raise R3Failure("unexpected Stage-C gate-trace spec")
    scope = spec.get("scope", {})
    if any(int(scope.get(key, -1)) != 0 for key in ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access")):
        raise R3Failure("gate trace must be frozen before any protected-data access")
    if not bool(spec.get("counterfactual_gates", {}).get("all_nontechnical_gates_audit_only")):
        raise R3Failure("non-technical gates must remain audit-only")
    ladder = list(map(int, spec.get("firered", {}).get("oom_batch_ladder", [])))
    if ladder != [12, 8, 4, 2, 1]:
        raise R3Failure("FireRed OOM ladder drift")
    return spec, resolved, sha256_file(resolved)


def verify_inputs(spec: Mapping[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name in ("neutral_manifest", "audio_manifest", "track_manifest"):
        item = spec["inputs"][name]
        observed[name] = _verify_hash(item["path"], item["sha256"], name)
        rows = read_jsonl(item["path"])
        if len(rows) != int(item["rows"]):
            raise R3Failure(f"{name} row-count drift: {len(rows)}")
        if "receipt" in item:
            observed[f"{name}_receipt"] = _verify_hash(item["receipt"], item["receipt_sha256"], f"{name} receipt")
    for name in ("campp_embeddings", "eres2netv2_embeddings"):
        item = spec["inputs"][name]
        observed[name] = _verify_hash(item["receipt"], item["receipt_sha256"], name)
        receipt = read_json(item["receipt"])
        if receipt.get("status") != "FULL_ROLE_BLIND_TRACK_EMBEDDINGS_COMPLETE":
            raise R3Failure(f"{name} receipt is not complete")
    observed["r2_config"] = _verify_hash(spec["inputs"]["r2_config"]["path"], spec["inputs"]["r2_config"]["sha256"], "R2 config")
    terminal = spec["inputs"]["nondestructive_text_terminal_receipt"]
    observed["nondestructive_text_terminal_receipt"] = _verify_hash(terminal["path"], terminal["sha256"], "D1 text terminal receipt")
    for name, expected in spec["protected_files"].items():
        observed[f"protected:{name}"] = _verify_hash(name, expected, name)
    return observed


def _forbidden_hits(value: Any, forbidden: set[str]) -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).casefold() in forbidden:
                hits.append(str(key))
            hits.extend(_forbidden_hits(item, forbidden))
    elif isinstance(value, (list, tuple)):
        for item in value:
            hits.extend(_forbidden_hits(item, forbidden))
    return hits


def validate_output_rows(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> None:
    forbidden = {str(value).casefold() for value in spec["trace"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"forbidden role/label fields in role-blind trace: {hits}")


def build_item_index_rows(
    neutral_rows: Sequence[Mapping[str, Any]], audio_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    offset = 0
    for neutral in neutral_rows:
        for stream, path_key, sha_key in (
            ("wake", "wake_audio_path", "wake_audio_sha256"),
            ("command", "command_audio_path", "command_audio_sha256"),
        ):
            if neutral.get(path_key) is None:
                continue
            if offset >= len(audio_rows):
                raise R3Failure("audio manifest ended before neutral manifest")
            audio = audio_rows[offset]
            offset += 1
            if str(audio.get("audio_sha256")) != str(neutral.get(sha_key)):
                raise R3Failure(f"neutral/audio manifest order or hash drift at {neutral.get('neutral_id')}/{stream}")
            output.append(
                {
                    "case_id": str(neutral["neutral_id"]),
                    "item_id": str(audio["item_id"]),
                    "stream": stream,
                    "wake_text": str(neutral["wake_text"]),
                    "audio_path": str(audio["audio_path"]),
                    "audio_sha256": str(audio["audio_sha256"]),
                    "sample_rate_hz": int(audio["sample_rate_hz"]),
                    "samples": int(audio["samples"]),
                    "duration_seconds": float(audio["duration_seconds"]),
                }
            )
    if offset != len(audio_rows):
        raise R3Failure(f"unused audio-manifest rows: {len(audio_rows) - offset}")
    if len({row["item_id"] for row in output}) != len(output):
        raise R3Failure("duplicate item_id in role-blind item index")
    return output


def _embedding_map(receipt_path: str | Path, needed_ids: set[str] | None = None) -> dict[str, np.ndarray]:
    receipt = read_json(receipt_path)
    result: dict[str, np.ndarray] = {}
    for shard in receipt["shards"]:
        _verify_hash(shard["path"], shard["sha256"], "embedding shard")
        with np.load(resolve(shard["path"]), allow_pickle=False) as payload:
            ids = payload["ids"].astype(str)
            matrix = payload["embeddings"].astype(np.float32)
        for track_id, vector in zip(ids, matrix, strict=True):
            if needed_ids is None or track_id in needed_ids:
                result[track_id] = vector
        if needed_ids is not None and len(result) == len(needed_ids):
            break
    expected = int(receipt["tracks"] if "tracks" in receipt else receipt.get("rows", len(result)))
    if needed_ids is None and len(result) != expected:
        raise R3Failure(f"embedding coverage mismatch: {len(result)} != {expected}")
    if needed_ids is not None and set(result) != needed_ids:
        raise R3Failure(f"missing requested embeddings: {len(needed_ids - set(result))}")
    return result


def _read_mono(path: str | Path, sample_rate: int) -> np.ndarray:
    audio, rate = sf.read(resolve(path), dtype="float32", always_2d=False)
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim == 2:
        values = values.mean(axis=1)
    if rate != sample_rate or values.ndim != 1 or not np.isfinite(values).all():
        raise R3Failure(f"invalid audio contract: {path}")
    return values


def _padded_window(audio: np.ndarray, start: int, window: int) -> np.ndarray:
    value = np.asarray(audio[start : start + window], dtype=np.float32)
    if value.size < window:
        value = np.pad(value, (0, window - value.size))
    return value


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def _waveform_cosine(left: np.ndarray, right: np.ndarray) -> float:
    count = min(left.size, right.size)
    if count <= 0:
        return 0.0
    a = np.asarray(left[:count], dtype=np.float64)
    b = np.asarray(right[:count], dtype=np.float64)
    a -= a.mean()
    b -= b.mean()
    return abs(_cosine(a, b))


def mixture_reconstruction_metrics(mixture: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    y = np.asarray(mixture, dtype=np.float64)
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denominator = max(float(np.linalg.norm(y)), 1e-12)
    g00 = float(np.dot(a, a)) + 1e-10
    g01 = float(np.dot(a, b))
    g11 = float(np.dot(b, b)) + 1e-10
    c0 = float(np.dot(a, y))
    c1 = float(np.dot(b, y))
    determinant = g00 * g11 - g01 * g01
    if abs(determinant) <= 1e-18:
        gain_left = gain_right = 0.0
    else:
        gain_left = (c0 * g11 - c1 * g01) / determinant
        gain_right = (c1 * g00 - c0 * g01) / determinant
    fitted = gain_left * a + gain_right * b
    return {
        "least_squares_gain_left": float(gain_left),
        "least_squares_gain_right": float(gain_right),
        "least_squares_relative_residual": float(np.linalg.norm(y - fitted) / denominator),
        "unit_sum_relative_residual": float(np.linalg.norm(y - a - b) / denominator),
    }


def pair_counterfactual(
    left: Mapping[str, Any], right: Mapping[str, Any], left_wave: np.ndarray, right_wave: np.ndarray,
    left_campp: np.ndarray, right_campp: np.ndarray, left_eres: np.ndarray, right_eres: np.ndarray,
    mixture: np.ndarray, spec: Mapping[str, Any],
) -> dict[str, Any]:
    gate = spec["counterfactual_gates"]
    wave = _waveform_cosine(left_wave, right_wave)
    campp = _cosine(left_campp, right_campp)
    eres = _cosine(left_eres, right_eres)
    raw_left = float(left["model_output_unpostscaled_rms"])
    raw_right = float(right["model_output_unpostscaled_rms"])
    weaker = str(left["track_id"] if raw_left < raw_right else right["track_id"])
    stronger = str(right["track_id"] if raw_left < raw_right else left["track_id"])
    ratio = min(raw_left, raw_right) / max(max(raw_left, raw_right), 1e-12)
    duplicate = bool(
        wave >= float(gate["S1_duplicate_waveform_cosine_at_least"])
        and campp >= float(gate["S1_duplicate_campp_cosine_at_least"])
        and eres >= float(gate["S1_duplicate_eres2netv2_cosine_at_least"])
    )
    leakage = bool(
        ratio < float(gate["S2_leakage_raw_rms_ratio_below"])
        and wave >= float(gate["S2_leakage_waveform_cosine_at_least"])
        and campp >= float(gate["S2_leakage_campp_cosine_at_least"])
        and eres >= float(gate["S2_leakage_eres2netv2_cosine_at_least"])
    )
    return {
        "pair_waveform_cosine": wave,
        "pair_campp_cosine": campp,
        "pair_eres2netv2_cosine": eres,
        "pair_dual_embedding_min_cosine": min(campp, eres),
        "pair_raw_rms_ratio": ratio,
        "legacy_stronger_track_id": stronger,
        "legacy_weaker_track_id": weaker,
        "S1_duplicate_audit_trigger": duplicate,
        "S2_leakage_audit_trigger": leakage,
        **mixture_reconstruction_metrics(mixture, left_wave, right_wave),
    }


def legacy_link_score(
    left: Mapping[str, Any], right: Mapping[str, Any], waveform_cosine: float,
    campp_cosine: float, eres_cosine: float, settings: Mapping[str, Any],
) -> float:
    score = float(settings["eres_weight"]) * (
        (eres_cosine - float(settings["eres_center"])) / float(settings["eres_scale"])
    )
    score += float(settings["campp_weight"]) * (
        (campp_cosine - float(settings["campp_center"])) / float(settings["campp_scale"])
    )
    score += float(settings["overlap_waveform_weight"]) * waveform_cosine
    score += float(settings["activity_continuity_weight"]) * min(
        float(left["activity_fraction"]), float(right["activity_fraction"])
    )
    if int(right["window_index"]) - int(left["window_index"]) > 1:
        score -= float(settings["gap_penalty"])
    return float(score)


def _edge_metrics(left: Mapping[str, Any], right: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    window = int(spec["audio"]["window_samples"])
    gap_samples = int(right["start_sample"]) - int(left["start_sample"])
    overlap = max(0, window - gap_samples)
    wave = _waveform_cosine(np.asarray(left["_wave"])[-overlap:], np.asarray(right["_wave"])[:overlap]) if overlap else 0.0
    campp = _cosine(np.asarray(left["campp"]), np.asarray(right["campp"]))
    eres = _cosine(np.asarray(left["eres"]), np.asarray(right["eres"]))
    score = legacy_link_score(left, right, wave, campp, eres, spec["legacy_g0"])
    return {
        "left_track_id": str(left["track_id"]),
        "right_track_id": str(right["track_id"]),
        "window_gap": int(right["window_index"]) - int(left["window_index"]),
        "sample_gap": gap_samples,
        "overlap_samples": overlap,
        "overlap_waveform_cosine": wave,
        "campp_cosine": campp,
        "eres2netv2_cosine": eres,
        "dual_embedding_min_cosine": min(campp, eres),
        "G0_legacy_link_score": score,
        "G0_legacy_link_keep": score >= float(spec["legacy_g0"]["minimum_link_score"]),
    }


def _cluster_nodes_cached(
    nodes: Sequence[dict[str, Any]], edge_map: Mapping[tuple[str, str], Mapping[str, Any]], spec: Mapping[str, Any]
) -> list[dict[str, Any]]:
    by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_window[int(node["window_index"])].append(node)
    clusters: list[dict[str, Any]] = []
    for window_index in sorted(by_window):
        current = sorted(by_window[window_index], key=lambda row: str(row["track_id"]))
        candidates: list[tuple[float, str, int, int]] = []
        for node_index, node in enumerate(current):
            for cluster_index, cluster in enumerate(clusters):
                last = cluster["nodes"][-1]
                gap = window_index - int(last["window_index"])
                if gap not in set(map(int, spec["legacy_g0"]["candidate_window_gaps"])):
                    continue
                edge = edge_map[(str(last["track_id"]), str(node["track_id"]))]
                candidates.append((-float(edge["G0_legacy_link_score"]), str(node["track_id"]), cluster_index, node_index))
        assigned_nodes: set[int] = set()
        assigned_clusters: set[int] = set()
        for negative_score, _signature, cluster_index, node_index in sorted(candidates):
            score = -negative_score
            if score < float(spec["legacy_g0"]["minimum_link_score"]):
                continue
            if node_index in assigned_nodes or cluster_index in assigned_clusters:
                continue
            clusters[cluster_index]["nodes"].append(current[node_index])
            clusters[cluster_index]["edge_scores"].append(score)
            assigned_nodes.add(node_index)
            assigned_clusters.add(cluster_index)
        for node_index, node in enumerate(current):
            if node_index not in assigned_nodes:
                clusters.append({"nodes": [node], "edge_scores": []})
    clusters.sort(key=lambda value: (int(value["nodes"][0]["window_index"]), str(value["nodes"][0]["track_id"])))
    return clusters


def _global_track_id(item_id: str, node_ids: Sequence[str]) -> str:
    digest = hashlib.sha256((item_id + "\x1f" + "\x1f".join(node_ids)).encode("utf-8")).hexdigest()[:32].upper()
    return f"r3g0_{digest}"


def _stability(vectors: Sequence[np.ndarray]) -> float:
    if not vectors:
        return 0.0
    matrix = np.stack(vectors).astype(np.float32)
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    return min(_cosine(row, centroid) for row in matrix)


def _write_wav_new_or_verify(path: Path, audio: np.ndarray, sample_rate: int, subtype: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(audio, dtype=np.float32)
    if path.exists():
        prior = _read_mono(path, sample_rate)
        if prior.size != values.size or not np.allclose(prior, values, atol=1.0 / 32768.0 + 1e-7, rtol=0.0):
            raise R3Failure(f"existing global-track WAV differs: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.wav")
    try:
        sf.write(temporary, values, sample_rate, subtype=subtype)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _item_fingerprint(items: Sequence[Mapping[str, Any]], tracks_by_item: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    payload = [
        {
            "item_id": row["item_id"],
            "audio_sha256": row["audio_sha256"],
            "track_ids": [track["track_id"] for track in tracks_by_item[str(row["item_id"])]],
            "track_sha256": [track["wav_sha256"] for track in tracks_by_item[str(row["item_id"])]],
        }
        for row in items
    ]
    return sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _shard_paths(root: Path, index: int) -> dict[str, Path]:
    base = root / "shards" / f"shard_{index:04d}"
    return {
        "events": base.with_suffix(".events.jsonl"),
        "matrix": base.with_suffix(".matrix.parquet"),
        "globals": base.with_suffix(".globals.jsonl"),
        "prototypes": base.with_suffix(".prototypes.npz"),
        "receipt": base.with_suffix(".receipt.json"),
    }


def _atomic_parquet_new(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist([dict(row) for row in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        pq.write_table(table, temporary, compression="zstd")
        if path.exists():
            if sha256_file(path) != sha256_file(temporary):
                raise R3Failure(f"immutable parquet already exists with different bytes: {path}")
            temporary.unlink()
        else:
            os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _process_shard(
    root: Path,
    shard_index: int,
    items: Sequence[Mapping[str, Any]],
    tracks_by_item: Mapping[str, Sequence[dict[str, Any]]],
    campp: Mapping[str, np.ndarray],
    eres: Mapping[str, np.ndarray],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    paths = _shard_paths(root, shard_index)
    fingerprint = _item_fingerprint(items, tracks_by_item)
    if paths["receipt"].is_file():
        receipt = read_json(paths["receipt"])
        if receipt.get("input_fingerprint") != fingerprint:
            raise R3Failure(f"gate-trace shard input drift: {shard_index}")
        for name in ("events", "matrix", "globals", "prototypes"):
            _verify_hash(receipt[name]["path"], receipt[name]["sha256"], f"gate-trace shard {name}")
        for row in read_jsonl(receipt["globals"]["path"]):
            _verify_hash(row["wav_path"], row["wav_sha256"], "global-track WAV")
        return receipt

    sample_rate = int(spec["audio"]["sample_rate_hz"])
    window_samples = int(spec["audio"]["window_samples"])
    gate = spec["counterfactual_gates"]
    events: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    global_rows: list[dict[str, Any]] = []
    prototype_ids: list[str] = []
    prototype_campp: list[np.ndarray] = []
    prototype_eres: list[np.ndarray] = []
    gate_counts: Counter[str] = Counter()
    edge_count = 0
    for item in items:
        item_id = str(item["item_id"])
        tracks = sorted(
            (dict(row) for row in tracks_by_item[item_id]),
            key=lambda row: (int(row["window_index"]), int(row["local_track_id"])),
        )
        audio = _read_mono(item["audio_path"], sample_rate)
        if audio.size != int(item["samples"]):
            raise R3Failure(f"input sample count drift: {item_id}")
        by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for track in tracks:
            by_window[int(track["window_index"])].append(track)
        nodes: list[dict[str, Any]] = []
        waves_by_window: dict[int, np.ndarray] = {}
        starts: list[int] = []
        pair_by_window: dict[int, dict[str, Any]] = {}
        for window_index in sorted(by_window):
            pair = sorted(by_window[window_index], key=lambda row: int(row["local_track_id"]))
            if len(pair) != 2 or [int(row["local_track_id"]) for row in pair] != [0, 1]:
                raise R3Failure(f"expected exactly two tracks per window: {item_id}/{window_index}")
            start = int(pair[0]["start_sample"])
            if any(int(row["start_sample"]) != start for row in pair):
                raise R3Failure(f"track start mismatch: {item_id}/{window_index}")
            waves = np.stack([_read_mono(row["wav_path"], sample_rate) for row in pair]).astype(np.float32)
            if waves.shape != (2, window_samples):
                raise R3Failure(f"local track WAV shape drift: {item_id}/{window_index}/{waves.shape}")
            mixture = _padded_window(audio, start, window_samples)
            pair_metrics = pair_counterfactual(
                pair[0], pair[1], waves[0], waves[1],
                campp[str(pair[0]["track_id"])], campp[str(pair[1]["track_id"])],
                eres[str(pair[0]["track_id"])], eres[str(pair[1]["track_id"])],
                mixture, spec,
            )
            pair_by_window[window_index] = pair_metrics
            waves_by_window[window_index] = waves
            starts.append(start)
            events.append(
                {
                    "event_type": "same_window_pair",
                    "case_id": item["case_id"],
                    "item_id": item_id,
                    "stream": item["stream"],
                    "window_index": window_index,
                    "start_sample": start,
                    "track_ids": [str(row["track_id"]) for row in pair],
                    **pair_metrics,
                }
            )
            for row, wave in zip(pair, waves, strict=True):
                track_id = str(row["track_id"])
                node = {
                    **row,
                    "campp": campp[track_id],
                    "eres": eres[track_id],
                    "_wave": wave,
                }
                nodes.append(node)
                flags = dict(row["gate_flags_audit_only"])
                legacy_pair_deleted = bool(
                    track_id == pair_metrics["legacy_weaker_track_id"]
                    and (pair_metrics["S1_duplicate_audit_trigger"] or pair_metrics["S2_leakage_audit_trigger"])
                )
                for name, value in flags.items():
                    if value:
                        gate_counts[name] += 1
                if pair_metrics["S1_duplicate_audit_trigger"]:
                    gate_counts["S1_duplicate"] += int(track_id == pair_metrics["legacy_weaker_track_id"])
                if pair_metrics["S2_leakage_audit_trigger"]:
                    gate_counts["S2_leakage"] += int(track_id == pair_metrics["legacy_weaker_track_id"])
                f0_keep = bool(
                    row["technical_valid"]
                    and not flags["A0_input_silence"]
                    and not flags["A1_raw_near_zero"]
                    and not flags["A2_raw_clip"]
                    and not flags["S0_activity"]
                    and not legacy_pair_deleted
                )
                f1_keep = bool(row["technical_valid"] and not flags["A0_input_silence"])
                matrix_rows.append(
                    {
                        "case_id": item["case_id"],
                        "item_id": item_id,
                        "stream": item["stream"],
                        "window_index": window_index,
                        "start_sample": start,
                        "track_id": track_id,
                        "local_track_id": int(row["local_track_id"]),
                        "technical_valid": bool(row["technical_valid"]),
                        "input_pcm_rms": float(row["input_pcm_rms"]),
                        "model_output_unpostscaled_rms": float(row["model_output_unpostscaled_rms"]),
                        "model_output_unpostscaled_peak": float(row["model_output_unpostscaled_peak"]),
                        "model_output_unpostscaled_clip_fraction": float(row["model_output_unpostscaled_clip_fraction_cropped"]),
                        "official_postscaled_rms": float(row["official_postscaled_rms"]),
                        "official_postscaled_peak": float(row["official_postscaled_peak"]),
                        "activity_fraction": float(row["activity_fraction"]),
                        "activity_seconds": float(row["activity_seconds"]),
                        "A0_input_silence_trigger": bool(flags["A0_input_silence"]),
                        "A1_raw_near_zero_trigger": bool(flags["A1_raw_near_zero"]),
                        "A2_raw_clip_trigger": bool(flags["A2_raw_clip"]),
                        "S0_activity_trigger": bool(flags["S0_activity"]),
                        "S1_duplicate_trigger": bool(pair_metrics["S1_duplicate_audit_trigger"]),
                        "S2_leakage_trigger": bool(pair_metrics["S2_leakage_audit_trigger"]),
                        "legacy_pair_deleted_this_track": legacy_pair_deleted,
                        "F0_legacy_local_keep": f0_keep,
                        "F1_representation_safe_local_keep": f1_keep,
                        "CLN0_technical_only_keep": bool(row["technical_valid"]),
                        "pair_waveform_cosine": float(pair_metrics["pair_waveform_cosine"]),
                        "pair_campp_cosine": float(pair_metrics["pair_campp_cosine"]),
                        "pair_eres2netv2_cosine": float(pair_metrics["pair_eres2netv2_cosine"]),
                        "pair_raw_rms_ratio": float(pair_metrics["pair_raw_rms_ratio"]),
                        "least_squares_relative_residual": float(pair_metrics["least_squares_relative_residual"]),
                        "unit_sum_relative_residual": float(pair_metrics["unit_sum_relative_residual"]),
                        "G0_global_track_id": "",
                    }
                )
                events.append(
                    {
                        "event_type": "local_track",
                        **{key: value for key, value in matrix_rows[-1].items() if key != "G0_global_track_id"},
                        "all_nontechnical_gates_audit_only": True,
                    }
                )

        nodes_by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for node in nodes:
            nodes_by_window[int(node["window_index"])].append(node)
        edge_map: dict[tuple[str, str], dict[str, Any]] = {}
        allowed_gaps = set(map(int, spec["legacy_g0"]["candidate_window_gaps"]))
        for left_index in sorted(nodes_by_window):
            for gap in sorted(allowed_gaps):
                right_index = left_index + gap
                if right_index not in nodes_by_window:
                    continue
                for left in nodes_by_window[left_index]:
                    for right in nodes_by_window[right_index]:
                        edge = _edge_metrics(left, right, spec)
                        edge_map[(str(left["track_id"]), str(right["track_id"]))] = edge
        clusters = _cluster_nodes_cached(nodes, edge_map, spec)
        selected_edges: set[tuple[str, str]] = set()
        for cluster in clusters:
            for left, right in zip(cluster["nodes"], cluster["nodes"][1:]):
                selected_edges.add((str(left["track_id"]), str(right["track_id"])))
        for key, edge in sorted(edge_map.items()):
            events.append(
                {
                    "event_type": "cross_window_edge",
                    "case_id": item["case_id"],
                    "item_id": item_id,
                    "stream": item["stream"],
                    **edge,
                    "G0_selected": key in selected_edges,
                }
            )
            edge_count += 1

        tracks_tensor = np.stack([waves_by_window[index] for index in sorted(waves_by_window)]).astype(np.float32)
        track_to_global: dict[str, str] = {}
        for cluster in clusters:
            node_ids = [str(node["track_id"]) for node in cluster["nodes"]]
            global_id = _global_track_id(item_id, node_ids)
            states: list[int | None] = [None] * len(starts)
            for node in cluster["nodes"]:
                states[int(node["window_index"])] = int(node["local_track_id"])
                track_to_global[str(node["track_id"])] = global_id
            audio_out = overlap_add_selected(
                tracks_tensor,
                starts,
                states,
                int(item["samples"]),
                float(spec["audio"]["global_track_peak_limit"]),
            )
            wav_path = root / "global_tracks" / item_id / f"{global_id}.wav"
            wav_sha = _write_wav_new_or_verify(
                wav_path, audio_out, sample_rate, str(spec["audio"]["global_track_subtype"])
            )
            cam_vectors = [np.asarray(node["campp"], dtype=np.float32) for node in cluster["nodes"]]
            eres_vectors = [np.asarray(node["eres"], dtype=np.float32) for node in cluster["nodes"]]
            cam_proto = np.mean(np.stack(cam_vectors), axis=0)
            eres_proto = np.mean(np.stack(eres_vectors), axis=0)
            cam_proto /= max(float(np.linalg.norm(cam_proto)), 1e-8)
            eres_proto /= max(float(np.linalg.norm(eres_proto)), 1e-8)
            prototype_ids.append(global_id)
            prototype_campp.append(cam_proto.astype(np.float32))
            prototype_eres.append(eres_proto.astype(np.float32))
            edge_scores = list(map(float, cluster["edge_scores"]))
            global_row = {
                "case_id": item["case_id"],
                "item_id": item_id,
                "stream": item["stream"],
                "global_track_id": global_id,
                "wav_path": str(wav_path),
                "wav_sha256": wav_sha,
                "node_ids": node_ids,
                "window_indices": [int(node["window_index"]) for node in cluster["nodes"]],
                "local_track_ids": [int(node["local_track_id"]) for node in cluster["nodes"]],
                "node_count": len(cluster["nodes"]),
                "campp_stability": _stability(cam_vectors),
                "eres2netv2_stability": _stability(eres_vectors),
                "dual_embedding_min_stability": min(_stability(cam_vectors), _stability(eres_vectors)),
                "active_seconds_sum": sum(float(node["activity_seconds"]) for node in cluster["nodes"]),
                "edge_score_min": min(edge_scores) if edge_scores else None,
                "edge_score_mean": float(np.mean(edge_scores)) if edge_scores else None,
            }
            global_rows.append(global_row)
            events.append({"event_type": "G0_global_track", **global_row})
        for row in matrix_rows[-len(tracks) :]:
            row["G0_global_track_id"] = track_to_global[str(row["track_id"])]
        events.append(
            {
                "event_type": "item_summary",
                "case_id": item["case_id"],
                "item_id": item_id,
                "stream": item["stream"],
                "wake_text": item["wake_text"],
                "windows": len(by_window),
                "local_tracks": len(tracks),
                "feasible_edges": len(edge_map),
                "G0_global_tracks": len(clusters),
            }
        )

    validate_output_rows(events, spec)
    validate_output_rows(matrix_rows, spec)
    validate_output_rows(global_rows, spec)
    event_sha = write_jsonl_new(paths["events"], events)
    matrix_sha = _atomic_parquet_new(paths["matrix"], matrix_rows)
    global_sha = write_jsonl_new(paths["globals"], global_rows)
    cam_matrix = np.stack(prototype_campp).astype(np.float32) if prototype_campp else np.zeros((0, 192), np.float32)
    eres_matrix = np.stack(prototype_eres).astype(np.float32) if prototype_eres else np.zeros((0, 192), np.float32)
    prototype_sha = atomic_npz_new(
        paths["prototypes"],
        global_track_ids=np.asarray(prototype_ids),
        campp=cam_matrix,
        eres2netv2=eres_matrix,
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_ACOUSTIC_GATE_TRACE_SHARD_RECEIPT",
        "status": "COMPLETE",
        "created_at": utc_now(),
        "shard_index": shard_index,
        "input_fingerprint": fingerprint,
        "items": len(items),
        "local_tracks": len(matrix_rows),
        "events_count": len(events),
        "feasible_edges": edge_count,
        "global_tracks": len(global_rows),
        "gate_trigger_counts_audit_only": dict(sorted(gate_counts.items())),
        "events": {"path": str(paths["events"]), "sha256": event_sha, "rows": len(events)},
        "matrix": {"path": str(paths["matrix"]), "sha256": matrix_sha, "rows": len(matrix_rows)},
        "globals": {"path": str(paths["globals"]), "sha256": global_sha, "rows": len(global_rows)},
        "prototypes": {"path": str(paths["prototypes"]), "sha256": prototype_sha, "rows": len(prototype_ids)},
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
    }
    write_json_new(paths["receipt"], receipt)
    return receipt


def _merge_shards(root: Path, receipts: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> dict[str, Any]:
    import pyarrow.parquet as pq

    trace = spec["trace"]
    item_path = root / trace["item_index"]
    event_path = root / trace["event_trace"]
    matrix_path = root / trace["counterfactual_matrix"]
    global_path = root / trace["global_track_manifest"]
    prototype_path = root / trace["global_track_prototypes"]
    item_sha = write_jsonl_new(item_path, items)
    event_payload = b"".join(resolve(receipt["events"]["path"]).read_bytes() for receipt in receipts)
    event_sha = _atomic_bytes_new(event_path, event_payload)
    global_payload = b"".join(resolve(receipt["globals"]["path"]).read_bytes() for receipt in receipts)
    global_sha = _atomic_bytes_new(global_path, global_payload)
    temporary = matrix_path.with_name(f".{matrix_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    writer = None
    try:
        for receipt in receipts:
            table = pq.read_table(resolve(receipt["matrix"]["path"]))
            if writer is None:
                matrix_path.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
            writer.write_table(table)
        if writer is not None:
            writer.close()
            writer = None
        if matrix_path.exists():
            if sha256_file(matrix_path) != sha256_file(temporary):
                raise R3Failure("final counterfactual matrix already exists with different bytes")
            temporary.unlink()
        else:
            os.replace(temporary, matrix_path)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()
    matrix_sha = sha256_file(matrix_path)
    ids: list[np.ndarray] = []
    cam: list[np.ndarray] = []
    eres: list[np.ndarray] = []
    for receipt in receipts:
        with np.load(resolve(receipt["prototypes"]["path"]), allow_pickle=False) as payload:
            ids.append(payload["global_track_ids"].astype(str))
            cam.append(payload["campp"].astype(np.float32))
            eres.append(payload["eres2netv2"].astype(np.float32))
    all_ids = np.concatenate(ids) if ids else np.asarray([], dtype=str)
    all_cam = np.concatenate(cam) if cam else np.zeros((0, 192), np.float32)
    all_eres = np.concatenate(eres) if eres else np.zeros((0, 192), np.float32)
    if len(set(all_ids.tolist())) != len(all_ids):
        raise R3Failure("duplicate global track ID")
    prototype_sha = atomic_npz_new(
        prototype_path, global_track_ids=all_ids, campp=all_cam, eres2netv2=all_eres
    )
    return {
        "item_index": {"path": str(item_path), "sha256": item_sha, "rows": len(items)},
        "event_trace": {
            "path": str(event_path), "sha256": event_sha,
            "rows": sum(int(receipt["events"]["rows"]) for receipt in receipts),
        },
        "counterfactual_matrix": {
            "path": str(matrix_path), "sha256": matrix_sha,
            "rows": sum(int(receipt["matrix"]["rows"]) for receipt in receipts),
        },
        "global_track_manifest": {
            "path": str(global_path), "sha256": global_sha,
            "rows": sum(int(receipt["globals"]["rows"]) for receipt in receipts),
        },
        "global_track_prototypes": {
            "path": str(prototype_path), "sha256": prototype_sha, "rows": len(all_ids),
        },
    }


@contextmanager
def writer_lock(root: Path, name: str) -> Iterator[None]:
    import psutil

    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if path.exists():
        prior = read_json(path)
        pid = int(prior.get("pid", -1))
        if pid > 0 and psutil.pid_exists(pid):
            raise R3Failure(f"active gate-trace writer exists: PID {pid}")
        stale = root / f"STALE_{name}_{sha256_file(path)[:12]}.json"
        os.replace(path, stale)
    write_json_new(path, {"pid": os.getpid(), "created_at": utc_now()})
    try:
        yield
    finally:
        if path.exists():
            current = read_json(path)
            if int(current.get("pid", -1)) == os.getpid():
                path.unlink()


def _git_state() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True)
    return {
        "commit": commit,
        "dirty": bool(status.strip()),
        "status_lines": len(status.splitlines()),
        "status_sha256": sha256_bytes(status.encode("utf-8")),
    }


def run_trace(spec_path: str | Path = DEFAULT_SPEC, smoke: bool = False) -> dict[str, Any]:
    spec, spec_resolved, spec_sha = load_spec(spec_path)
    root = resolve(spec["smoke_root"] if smoke else spec["output_root"])
    final_receipt_path = root / spec["trace"]["receipt"]
    if final_receipt_path.is_file():
        receipt = read_json(final_receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing gate-trace receipt binds a different spec")
        return receipt
    if not smoke:
        freeze_path = root / spec["trace"]["freeze_receipt"]
        if not freeze_path.is_file():
            raise R3Failure("freeze gate trace before full execution")
        freeze_receipt = read_json(freeze_path)
        if freeze_receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("gate-trace freeze receipt binds a different spec")
    observed = verify_inputs(spec)
    neutral = read_jsonl(spec["inputs"]["neutral_manifest"]["path"])
    audio = read_jsonl(spec["inputs"]["audio_manifest"]["path"])
    items = build_item_index_rows(neutral, audio)
    if smoke:
        items = items[: int(spec["trace"]["smoke_items"])]
    wanted_items = {str(row["item_id"]) for row in items}
    track_rows = read_jsonl(spec["inputs"]["track_manifest"]["path"])
    tracks_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in track_rows:
        item_id = str(row["item_id"])
        if item_id in wanted_items:
            tracks_by_item[item_id].append(row)
    if set(tracks_by_item) != wanted_items:
        raise R3Failure(f"track manifest lacks items: {len(wanted_items - set(tracks_by_item))}")
    needed_ids = {str(row["track_id"]) for values in tracks_by_item.values() for row in values}
    campp = _embedding_map(
        spec["inputs"]["campp_embeddings"]["receipt"], needed_ids if smoke else None
    )
    eres = _embedding_map(
        spec["inputs"]["eres2netv2_embeddings"]["receipt"], needed_ids if smoke else None
    )
    if not smoke and (set(campp) != needed_ids or set(eres) != needed_ids):
        raise R3Failure("full embedding/track ID alignment failed")
    started = time.perf_counter()
    receipts: list[dict[str, Any]] = []
    shard_size = int(spec["trace"]["items_per_shard"])
    with writer_lock(root, str(spec["trace"]["writer_lock"])):
        for shard_index, offset in enumerate(range(0, len(items), shard_size)):
            current = items[offset : offset + shard_size]
            receipt = _process_shard(root, shard_index, current, tracks_by_item, campp, eres, spec)
            receipts.append(receipt)
            progress = {
                "status": "RUNNING",
                "completed_items": offset + len(current),
                "total_items": len(items),
                "completed_shards": len(receipts),
                "global_tracks": sum(int(row["global_tracks"]) for row in receipts),
                "updated_at": utc_now(),
            }
            progress_path = root / "R3_STAGE_C_GATE_TRACE_PROGRESS.json"
            temporary = progress_path.with_name(f".{progress_path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, progress_path)
            print(json.dumps({"stage": "gate-trace-smoke" if smoke else "gate-trace", **progress}, ensure_ascii=False), flush=True)
        merged = _merge_shards(root, receipts, items, spec)
        gate_counts: Counter[str] = Counter()
        for receipt in receipts:
            gate_counts.update({key: int(value) for key, value in receipt["gate_trigger_counts_audit_only"].items()})
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_ACOUSTIC_GATE_TRACE_RECEIPT",
            "status": "SMOKE_COMPLETE" if smoke else "FULL_ROLE_BLIND_ACOUSTIC_GATE_TRACE_COMPLETE",
            "created_at": utc_now(),
            "execution_spec": {"path": str(spec_resolved), "sha256": spec_sha},
            "execution_spec_sha256": spec_sha,
            "runner_sha256": sha256_file(RUNNER_PATH),
            "tests_sha256": sha256_file(TEST_PATH),
            "input_hashes": observed,
            "items": len(items),
            "local_tracks": merged["counterfactual_matrix"]["rows"],
            "global_tracks": merged["global_track_manifest"]["rows"],
            "events": merged["event_trace"]["rows"],
            "gate_trigger_counts_audit_only": dict(sorted(gate_counts.items())),
            "all_nontechnical_gates_audit_only": True,
            "artifacts": merged,
            "shards": [
                {"path": str(_shard_paths(root, index)["receipt"]), "sha256": sha256_file(_shard_paths(root, index)["receipt"])}
                for index in range(len(receipts))
            ],
            "runtime_seconds": time.perf_counter() - started,
            "git": _git_state(),
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(final_receipt_path, receipt)
        if smoke:
            smoke_path = root / spec["trace"]["smoke_receipt"]
            smoke_receipt = {
                **receipt,
                "artifact_type": "R3_STAGE_C_GATE_TRACE_SMOKE_RECEIPT",
                "status": "BOUNDED_ROLE_BLIND_GATE_TRACE_SMOKE_PASS",
            }
            write_json_new(smoke_path, smoke_receipt)
        return receipt


def freeze(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    root = resolve(spec["output_root"])
    receipt_path = root / spec["trace"]["freeze_receipt"]
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing gate-trace freeze binds a different spec")
        return receipt
    smoke_receipt_path = resolve(spec["smoke_root"]) / spec["trace"]["smoke_receipt"]
    if not smoke_receipt_path.is_file():
        raise R3Failure("bounded gate-trace smoke must pass before freeze")
    smoke = read_json(smoke_receipt_path)
    if smoke.get("status") != "BOUNDED_ROLE_BLIND_GATE_TRACE_SMOKE_PASS":
        raise R3Failure("gate-trace smoke is not a pass")
    if smoke.get("execution_spec_sha256") != spec_sha:
        raise R3Failure("gate-trace smoke binds a different spec")
    observed = verify_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_GATE_TRACE_FREEZE_RECEIPT",
        "status": "FROZEN_BEFORE_FULL_ROLE_BLIND_GATE_TRACE",
        "created_at": utc_now(),
        "execution_spec": {"path": str(path), "sha256": spec_sha},
        "execution_spec_sha256": spec_sha,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "tests_sha256": sha256_file(TEST_PATH),
        "smoke_receipt": {"path": str(smoke_receipt_path), "sha256": sha256_file(smoke_receipt_path)},
        "input_hashes": observed,
        "protected_files": {key: sha256_file(key) for key in spec["protected_files"]},
        "git": _git_state(),
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    write_json_new(receipt_path, receipt)
    return receipt


def status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, sha = load_spec(spec_path)
    result: dict[str, Any] = {"spec": {"path": str(path), "sha256": sha}}
    for key, root_value, name in (
        ("smoke", spec["smoke_root"], spec["trace"]["smoke_receipt"]),
        ("freeze", spec["output_root"], spec["trace"]["freeze_receipt"]),
        ("trace", spec["output_root"], spec["trace"]["receipt"]),
    ):
        target = resolve(root_value) / name
        result[key] = {"path": str(target), "sha256": sha256_file(target), "receipt": read_json(target)} if target.is_file() else None
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="XH-202615 R3 Stage-C role-blind acoustic gate trace")
    parser.add_argument("command", choices=["validate", "smoke", "freeze", "run", "status"])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "validate":
        spec, path, sha = load_spec(args.spec)
        result = {"status": "VALID", "path": str(path), "sha256": sha, "inputs": verify_inputs(spec)}
    elif args.command == "smoke":
        result = run_trace(args.spec, smoke=True)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run":
        result = run_trace(args.spec, smoke=False)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
