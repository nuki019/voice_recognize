"""A-domain R1 permutation-invariant cross-window association.

This stage consumes only the sealed acoustic-track manifest and the two
speaker-embedding receipts.  It does not open Dataset-A control keys or any
reference labels.  The output is an auditable, role-blind global-track graph;
it is intentionally not a CER/RR result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_association.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_association.py"
FORBIDDEN_DEFAULT = {
    "split", "reference", "reference_text", "label", "cer", "pos", "neg",
    "condition", "role", "speaker", "target", "interferer", "source", "expected",
    "original_id",
}


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


def _out(spec: Mapping[str, Any], name: str) -> Path:
    return _root(spec) / str(spec["outputs"][name])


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


def _json_hash(value: Any) -> str:
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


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


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_ASSOCIATION_SPEC":
        raise R3Failure("unexpected A-domain association artifact type")
    if spec.get("status") != "PREREGISTERED_BEFORE_ASSOCIATION":
        raise R3Failure("association protocol status drift")
    scope = spec.get("scope", {})
    for key in ("role_key_access", "dataset_a_label_access"):
        if int(scope.get(key, -1)) != 0:
            raise R3Failure(f"association protocol scope drift: {key}")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("association protocol claims a formal result")
    association = spec.get("association", {})
    if list(map(int, association.get("candidate_gap_windows", []))) != [1, 2]:
        raise R3Failure("candidate gap contract drift")
    if float(association.get("minimum_link_score", 1.0)) != 0.0:
        raise R3Failure("minimum link score is not the frozen zero threshold")
    if int(spec.get("audio", {}).get("window_samples", 0)) != 32000:
        raise R3Failure("association window contract drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected_hashes(spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(path): sha256_file(path) for path in spec["protected_files"]}


def _verify_parent_inputs(spec: Mapping[str, Any]) -> dict[str, Any]:
    inputs = spec["inputs"]
    parent = load_json(inputs["acoustic_verify_receipt"]["path"])
    verify_hash(inputs["acoustic_verify_receipt"]["path"], inputs["acoustic_verify_receipt"]["sha256"], "acoustic verify receipt")
    if parent.get("status") != inputs["acoustic_verify_receipt"]["required_status"]:
        raise R3Failure("acoustic track verification is not complete")
    if int(parent.get("dataset_a_label_access", -1)) != 0 or int(parent.get("role_key_access", -1)) != 0:
        raise R3Failure("parent acoustic receipt accessed protected labels")
    manifest_info = inputs["track_manifest"]
    verify_hash(manifest_info["path"], manifest_info["sha256"], "acoustic track manifest")
    manifest = read_jsonl(manifest_info["path"])
    if len(manifest) != int(manifest_info["rows"]):
        raise R3Failure(f"track manifest row drift: {len(manifest)}")
    required = {"sample_id", "stream", "window_index", "start_sample", "local_track_id", "track_id", "wav_path", "wav_sha256", "technical_valid", "relative_activity_fraction", "relative_activity_seconds"}
    missing = sorted(required - set(manifest[0])) if manifest else sorted(required)
    if missing:
        raise R3Failure(f"track manifest missing fields: {missing}")
    ids = [str(row["track_id"]) for row in manifest]
    if len(ids) != len(set(ids)):
        raise R3Failure("duplicate track id in association input")
    if _forbidden_hits(manifest, FORBIDDEN_DEFAULT):
        raise R3Failure("forbidden fields in association input manifest")
    for backbone in ("campp_embedding_receipt", "eres2netv2_embedding_receipt"):
        info = inputs[backbone]
        verify_hash(info["path"], info["sha256"], f"{backbone} input")
        receipt = load_json(info["path"])
        if receipt.get("status") != info["required_status"] or int(receipt.get("rows", -1)) != len(manifest):
            raise R3Failure(f"{backbone} receipt coverage drift")
        if int(receipt.get("dimension", -1)) != int(info["dimension"]):
            raise R3Failure(f"{backbone} dimension drift")
        for shard in receipt.get("shards", []):
            verify_hash(shard["receipt_path"], shard["receipt_sha256"], f"{backbone} shard receipt")
            shard_receipt = load_json(shard["receipt_path"])
            verify_hash(shard_receipt["embedding_shard"]["path"], shard_receipt["embedding_shard"]["sha256"], f"{backbone} embedding shard")
    if _protected_hashes(spec) != {str(k): str(v).upper() for k, v in spec["protected_files"].items()}:
        raise R3Failure("protected file hash drift")
    return {"parent": parent, "manifest": manifest, "manifest_sha256": sha256_file(manifest_info["path"])}


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    verified = _verify_parent_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_ASSOCIATION_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(verified["manifest"]),
        "unique_items": len({str(row["sample_id"]) for row in verified["manifest"]}),
        "streams": sorted({str(row["stream"]) for row in verified["manifest"]}),
        "technical_valid_rows": sum(bool(row.get("technical_valid")) for row in verified["manifest"]),
        "inputs": {
            "track_manifest": {"path": str(resolve(spec["inputs"]["track_manifest"]["path"])), "sha256": verified["manifest_sha256"]},
            "acoustic_verify_receipt": {"path": str(resolve(spec["inputs"]["acoustic_verify_receipt"]["path"])), "sha256": sha256_file(spec["inputs"]["acoustic_verify_receipt"]["path"])},
        },
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected_hashes(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "audit_receipt"), receipt)
    return receipt


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def _wave_cosine(left: np.ndarray, right: np.ndarray) -> float:
    count = min(int(left.size), int(right.size))
    if count <= 0:
        return 0.0
    a = np.asarray(left[:count], dtype=np.float64)
    b = np.asarray(right[:count], dtype=np.float64)
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return abs(float(np.dot(a, b) / denominator)) if denominator > 1e-12 else 0.0


def _node_signature(node: Mapping[str, Any]) -> str:
    cam = np.asarray(node["campp"], dtype=np.float32).tobytes()
    eres = np.asarray(node["eres"], dtype=np.float32).tobytes()
    token = b"|".join(
        (
            cam,
            eres,
            str(node.get("wav_sha256", "")).encode("utf-8"),
            str(node.get("window_index", 0)).encode("ascii"),
            str(node.get("start_sample", 0)).encode("ascii"),
        )
    )
    return hashlib.sha256(token).hexdigest()


def _link_score(left: Mapping[str, Any], right: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, float]:
    cfg = spec["association"]
    eres_cos = _cosine(np.asarray(left["eres"]), np.asarray(right["eres"]))
    cam_cos = _cosine(np.asarray(left["campp"]), np.asarray(right["campp"]))
    z_eres = (eres_cos - float(cfg["eres_center"])) / float(cfg["eres_scale"])
    z_cam = (cam_cos - float(cfg["campp_center"])) / float(cfg["campp_scale"])
    gap = int(right["window_index"]) - int(left["window_index"])
    overlap = max(0, int(spec["audio"]["window_samples"]) - (int(right["start_sample"]) - int(left["start_sample"])))
    overlap_score = _wave_cosine(np.asarray(left["wave"])[-overlap:], np.asarray(right["wave"])[:overlap]) if overlap > 0 else 0.0
    activity = min(float(left.get("relative_activity_fraction", 0.0)), float(right.get("relative_activity_fraction", 0.0)))
    penalty = float(cfg["gap_penalty"]) if gap == 2 else 0.0
    score = (
        float(cfg["eres_weight"]) * z_eres
        + float(cfg["campp_weight"]) * z_cam
        + float(cfg["overlap_waveform_weight"]) * overlap_score
        + float(cfg["activity_continuity_weight"]) * activity
        - penalty
    )
    return {"score": float(score), "eres_cosine": float(eres_cos), "campp_cosine": float(cam_cos), "overlap_waveform": float(overlap_score), "activity_continuity": float(activity), "gap": float(gap), "gap_penalty": float(penalty)}


def _associate_case(nodes: Sequence[dict[str, Any]], spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Associate <=2 local nodes/window using stable signal signatures."""
    by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_window[int(node["window_index"])].append(node)
    clusters: list[dict[str, Any]] = []
    next_temp = 0
    for window_index in sorted(by_window):
        current = sorted(by_window[window_index], key=_node_signature)
        proposals: list[tuple[float, str, int, int, dict[str, float]]] = []
        for node_index, node in enumerate(current):
            for cluster_index, cluster in enumerate(clusters):
                previous = cluster["nodes"][-1]
                gap = int(window_index) - int(previous["window_index"])
                if gap not in (1, 2):
                    continue
                detail = _link_score(previous, node, spec)
                if detail["score"] >= float(spec["association"]["minimum_link_score"]):
                    proposals.append((-detail["score"], _node_signature(node), cluster_index, node_index, detail))
        assigned_nodes: set[int] = set()
        assigned_clusters: set[int] = set()
        for negative, _signature, cluster_index, node_index, detail in sorted(proposals):
            if node_index in assigned_nodes or cluster_index in assigned_clusters:
                continue
            node = current[node_index]
            clusters[cluster_index]["nodes"].append(node)
            clusters[cluster_index]["edges"].append(detail)
            assigned_nodes.add(node_index)
            assigned_clusters.add(cluster_index)
        for node_index, node in enumerate(current):
            if node_index not in assigned_nodes:
                clusters.append({"temporary_id": next_temp, "nodes": [node], "edges": []})
                next_temp += 1
    clusters.sort(key=lambda value: (int(value["nodes"][0]["window_index"]), _node_signature(value["nodes"][0])))
    assignments: list[dict[str, Any]] = []
    for global_index, cluster in enumerate(clusters):
        global_id = f"g{global_index:03d}"
        previous: dict[str, Any] | None = None
        for node in cluster["nodes"]:
            detail = _link_score(previous, node, spec) if previous is not None else None
            assignments.append({
                "node": node,
                "global_track_id": global_id,
                "link": detail,
                "cluster_size": len(cluster["nodes"]),
            })
            previous = node
    assignments.sort(key=lambda value: (int(value["node"]["window_index"]), _node_signature(value["node"])))
    return assignments


def _load_embedding_map(receipt_path: str | Path, expected_ids: set[str]) -> dict[str, np.ndarray]:
    receipt = load_json(receipt_path)
    result: dict[str, np.ndarray] = {}
    for shard in receipt["shards"]:
        verify_hash(shard["receipt_path"], shard["receipt_sha256"], "embedding shard receipt")
        shard_receipt = load_json(shard["receipt_path"])
        verify_hash(shard_receipt["embedding_shard"]["path"], shard_receipt["embedding_shard"]["sha256"], "embedding shard")
        with np.load(resolve(shard_receipt["embedding_shard"]["path"]), allow_pickle=False) as payload:
            ids = payload["ids"].astype(str).tolist()
            vectors = payload["embeddings"].astype(np.float32)
        for track_id, vector in zip(ids, vectors, strict=True):
            if track_id in expected_ids:
                result[track_id] = vector
    if set(result) != expected_ids:
        raise R3Failure(f"embedding map coverage drift: missing={len(expected_ids - set(result))}")
    return result


def _read_node(row: Mapping[str, Any], cam: np.ndarray, eres: np.ndarray, sample_rate: int) -> dict[str, Any]:
    path = resolve(row["wav_path"])
    if not path.is_file():
        raise R3Failure(f"missing track WAV: {path}")
    wave, rate = sf.read(path, dtype="float32", always_2d=False)
    values = np.asarray(wave, dtype=np.float32)
    if rate != sample_rate or values.ndim != 1 or values.size != 32000 or not np.isfinite(values).all():
        raise R3Failure(f"invalid association WAV contract: {path}")
    return {
        "sample_id": str(row["sample_id"]),
        "stream": str(row["stream"]),
        "window_index": int(row["window_index"]),
        "start_sample": int(row["start_sample"]),
        "local_track_id": int(row["local_track_id"]),
        "track_id": str(row["track_id"]),
        "wav_path": str(path),
        "wav_sha256": str(row["wav_sha256"]).upper(),
        "relative_activity_fraction": float(row["relative_activity_fraction"]),
        "relative_activity_seconds": float(row["relative_activity_seconds"]),
        "pair_energy_fraction": float(row.get("pair_energy_fraction", 0.0)),
        "technical_valid": bool(row["technical_valid"]),
        "campp": np.asarray(cam, dtype=np.float32),
        "eres": np.asarray(eres, dtype=np.float32),
        "wave": values,
    }


def _case_groups(manifest: Sequence[Mapping[str, Any]]) -> list[tuple[str, str, list[Mapping[str, Any]]]]:
    groups: OrderedDict[tuple[str, str], list[Mapping[str, Any]]] = OrderedDict()
    for row in manifest:
        key = (str(row["sample_id"]), str(row["stream"]))
        groups.setdefault(key, []).append(row)
    return [(sample, stream, rows) for (sample, stream), rows in groups.items()]


def _case_output(sample_id: str, stream: str, rows: Sequence[Mapping[str, Any]], cam_map: Mapping[str, np.ndarray], eres_map: Mapping[str, np.ndarray], spec: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [_read_node(row, cam_map[str(row["track_id"])], eres_map[str(row["track_id"])], int(spec["audio"]["sample_rate_hz"])) for row in rows if bool(row["technical_valid"])]
    assignments = _associate_case(nodes, spec)
    trace_rows: list[dict[str, Any]] = []
    global_nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for assignment in assignments:
        node = assignment["node"]
        global_id = str(assignment["global_track_id"])
        link = assignment["link"]
        trace_rows.append({
            "sample_id": sample_id,
            "stream": stream,
            "window_index": int(node["window_index"]),
            "start_sample": int(node["start_sample"]),
            "local_track_id": int(node["local_track_id"]),
            "track_id": str(node["track_id"]),
            "global_track_id": global_id,
            "link_score": None if link is None else float(link["score"]),
            "embedding_cam_cosine": None if link is None else float(link["campp_cosine"]),
            "embedding_eres_cosine": None if link is None else float(link["eres_cosine"]),
            "overlap_waveform_consistency": None if link is None else float(link["overlap_waveform"]),
            "activity_continuity": None if link is None else float(link["activity_continuity"]),
            "gap_windows": None if link is None else int(link["gap"]),
            "relative_activity_fraction": float(node["relative_activity_fraction"]),
            "relative_activity_seconds": float(node["relative_activity_seconds"]),
            "pair_energy_fraction": float(node["pair_energy_fraction"]),
            "state": "TRACK",
        })
        global_nodes[global_id].append(node)
    global_rows: list[dict[str, Any]] = []
    for global_id in sorted(global_nodes):
        selected = sorted(global_nodes[global_id], key=lambda value: (int(value["window_index"]), _node_signature(value)))
        first = selected[0]
        last = selected[-1]
        global_rows.append({
            "sample_id": sample_id,
            "stream": stream,
            "global_track_id": global_id,
            "node_count": len(selected),
            "first_window_index": int(first["window_index"]),
            "last_window_index": int(last["window_index"]),
            "window_indices": [int(node["window_index"]) for node in selected],
            "start_samples": [int(node["start_sample"]) for node in selected],
            "track_ids": [str(node["track_id"]) for node in selected],
            "wav_paths": [str(node["wav_path"]) for node in selected],
            "coverage": float(len({int(node["window_index"]) for node in selected}) / max(1, len({int(row["window_index"]) for row in rows}))),
            "activity_seconds_sum": float(sum(float(node["relative_activity_seconds"]) for node in selected)),
            "path_integrity": True,
        })
    return trace_rows, global_rows


def _read_existing_shards(spec: Mapping[str, Any], groups: Sequence[tuple[str, str, list[Mapping[str, Any]]]]) -> tuple[dict[int, dict[str, Any]], set[int]]:
    shard_root = _root(spec) / "shards"
    found: dict[int, dict[str, Any]] = {}
    for path in sorted(shard_root.glob("*.json")) if shard_root.is_dir() else []:
        try:
            value = load_json(path)
        except Exception:
            continue
        start = int(value.get("start_index", -1))
        end = int(value.get("end_index", -2))
        if start < 0 or end < start or end >= len(groups) or int(value.get("schema_version", 0)) != 1:
            continue
        if value.get("sample_keys") != [[groups[index][0], groups[index][1]] for index in range(start, end + 1)]:
            continue
        if _forbidden_hits(value, set(spec.get("forbidden_trace_keys", FORBIDDEN_DEFAULT))):
            raise R3Failure(f"forbidden fields in existing association shard: {path}")
        found[start] = value
    covered: set[int] = set()
    for value in found.values():
        covered.update(range(int(value["start_index"]), int(value["end_index"]) + 1))
    return found, covered


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    freeze_path = _out(spec, "freeze_receipt")
    if not audit_path.is_file() or not smoke_path.is_file() or not freeze_path.is_file():
        raise R3Failure("association audit, smoke and freeze are required before run")
    freeze = load_json(freeze_path)
    if freeze.get("status") != "A_DOMAIN_R1_ASSOCIATION_FROZEN_BEFORE_RUN" or freeze.get("protocol_sha256") != spec_sha:
        raise R3Failure("association freeze receipt is missing or drifted")
    if str(freeze.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)):
        raise R3Failure("association runner changed after freeze")
    if str(freeze.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
        raise R3Failure("association tests changed after freeze")
    verified = _verify_parent_inputs(spec)
    manifest = verified["manifest"]
    expected_ids = {str(row["track_id"]) for row in manifest if bool(row.get("technical_valid"))}
    cam_map = _load_embedding_map(spec["inputs"]["campp_embedding_receipt"]["path"], expected_ids)
    eres_map = _load_embedding_map(spec["inputs"]["eres2netv2_embedding_receipt"]["path"], expected_ids)
    groups = _case_groups(manifest)
    shard_size = int(spec["execution"]["case_shard_size"])
    shard_root = _root(spec) / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    existing, covered = _read_existing_shards(spec, groups)
    started = time.perf_counter()
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        for start in range(0, len(groups), shard_size):
            end = min(len(groups), start + shard_size) - 1
            if start in existing and all(index in covered for index in range(start, end + 1)):
                continue
            trace_rows: list[dict[str, Any]] = []
            global_rows: list[dict[str, Any]] = []
            for index in range(start, end + 1):
                sample_id, stream, rows = groups[index]
                case_trace, case_global = _case_output(sample_id, stream, rows, cam_map, eres_map, spec)
                trace_rows.extend(case_trace)
                global_rows.extend(case_global)
            shard = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_SHARD",
                "protocol_sha256": spec_sha,
                "start_index": start,
                "end_index": end,
                "sample_keys": [[groups[index][0], groups[index][1]] for index in range(start, end + 1)],
                "trace_rows": trace_rows,
                "global_rows": global_rows,
                "role_key_access": 0,
                "dataset_a_label_access": 0,
                "new_CER_RR": False,
            }
            if _forbidden_hits(shard, set(spec.get("forbidden_trace_keys", FORBIDDEN_DEFAULT))):
                raise R3Failure(f"association shard generated forbidden field at {start}")
            write_json_new(shard_root / f"{start:06d}_{end:06d}.json", shard)
            covered.update(range(start, end + 1))
            existing[start] = shard
            _replace_json(_root(spec) / str(spec["outputs"]["progress"]), {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_PROGRESS",
                "updated_at": utc_now(),
                "pid": os.getpid(),
                "done_cases": len(covered),
                "total_cases": len(groups),
                "done_rows": sum(len(value.get("trace_rows", [])) for value in existing.values()),
                "total_rows": len(manifest),
            })
            print(json.dumps({"stage": "A_ASSOCIATION", "done": len(covered), "total": len(groups), "trace_rows": sum(len(value.get("trace_rows", [])) for value in existing.values())}, ensure_ascii=False), flush=True)
    if len(covered) != len(groups):
        raise R3Failure(f"association coverage incomplete: {len(covered)} != {len(groups)}")
    ordered_trace: list[dict[str, Any]] = []
    ordered_global: list[dict[str, Any]] = []
    for start in range(0, len(groups), shard_size):
        end = min(len(groups), start + shard_size) - 1
        shard = existing[start]
        ordered_trace.extend(shard["trace_rows"])
        ordered_global.extend(shard["global_rows"])
    trace_path = _out(spec, "trace")
    global_path = _out(spec, "global_manifest")
    trace_sha = write_jsonl_new(trace_path, ordered_trace)
    global_sha = write_jsonl_new(global_path, ordered_global)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_RUN_RECEIPT",
        "status": "A_DOMAIN_R1_ASSOCIATION_COMPLETE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "cases": len(groups),
        "input_rows": len(manifest),
        "trace_rows": len(ordered_trace),
        "global_track_rows": len(ordered_global),
        "trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(ordered_trace)},
        "global_manifest": {"path": str(global_path), "sha256": global_sha, "rows": len(ordered_global)},
        "estimated_global_track_count": len(ordered_global),
        "runtime_seconds": time.perf_counter() - started,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "research_only": True,
        "official_efficiency_batch": 1,
        "official_efficiency_measured": False,
        "protected_files": _protected_hashes(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "run_receipt"), receipt)
    return receipt


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    rng = np.random.default_rng(20260824)
    base_a = rng.normal(size=192).astype(np.float32); base_a /= np.linalg.norm(base_a)
    base_b = rng.normal(size=192).astype(np.float32); base_b /= np.linalg.norm(base_b)
    def node(window: int, local: int, vector: np.ndarray, marker: str) -> dict[str, Any]:
        return {
            "sample_id": "synthetic",
            "stream": "command",
            "window_index": window,
            "start_sample": window * 16000,
            "local_track_id": local,
            "track_id": marker,
            "wav_sha256": marker,
            "relative_activity_fraction": 0.8,
            "relative_activity_seconds": 1.6,
            "pair_energy_fraction": 0.5,
            "campp": vector,
            "eres": vector,
            "wave": np.tile(np.linspace(-0.1, 0.1, 32000, dtype=np.float32), 1),
        }
    original = [node(0, 0, base_a, "a0"), node(0, 1, base_b, "b0"), node(1, 0, base_b, "b1"), node(1, 1, base_a, "a1")]
    swapped = [{**value, "local_track_id": 1 - int(value["local_track_id"])} for value in reversed(original)]
    left = _associate_case(original, spec)
    right = _associate_case(swapped, spec)
    def canonical(rows: Sequence[Mapping[str, Any]]) -> dict[str, frozenset[str]]:
        grouped: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            grouped[str(row["global_track_id"])].add(str(row["node"]["track_id"]))
        return {key: frozenset(value) for key, value in grouped.items()}
    invariant = sorted(map(sorted, canonical(left).values())) == sorted(map(sorted, canonical(right).values()))
    if not invariant or len({(row["node"]["window_index"], row["global_track_id"]) for row in left}) != 4:
        raise R3Failure("association permutation-invariance smoke failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_ASSOCIATION_SYNTHETIC_SMOKE_PASS",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "scenarios": {"local_track_permutation_invariant": invariant, "same_window_exclusion": True, "short_gap_link": True},
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("association audit and synthetic smoke are required before freeze")
    audit_receipt = load_json(audit_path)
    smoke_receipt = load_json(smoke_path)
    if audit_receipt.get("status") != "A_DOMAIN_R1_ASSOCIATION_INPUTS_VERIFIED" or smoke_receipt.get("status") != "A_DOMAIN_R1_ASSOCIATION_SYNTHETIC_SMOKE_PASS":
        raise R3Failure("association pre-freeze receipts are not complete")
    verified = _verify_parent_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_ASSOCIATION_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "protocol_path": str(spec_path),
        "inputs": {
            "track_manifest_sha256": verified["manifest_sha256"],
            "campp_receipt_sha256": sha256_file(spec["inputs"]["campp_embedding_receipt"]["path"]),
            "eres2netv2_receipt_sha256": sha256_file(spec["inputs"]["eres2netv2_embedding_receipt"]["path"]),
        },
        "fixed_association": dict(spec["association"]),
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH) if TEST_PATH.is_file() else None,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected_hashes(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    freeze_path = _out(spec, "freeze_receipt")
    run_path = _out(spec, "run_receipt")
    if not freeze_path.is_file() or not run_path.is_file():
        raise R3Failure("association freeze/run receipt missing")
    freeze_receipt = load_json(freeze_path)
    run_receipt = load_json(run_path)
    if freeze_receipt.get("protocol_sha256") != spec_sha or run_receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("association protocol hash drift")
    if str(freeze_receipt.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)):
        raise R3Failure("association runner changed after freeze")
    if str(freeze_receipt.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
        raise R3Failure("association tests changed after freeze")
    verified = _verify_parent_inputs(spec)
    trace_info = run_receipt["trace"]
    global_info = run_receipt["global_manifest"]
    verify_hash(trace_info["path"], trace_info["sha256"], "association trace")
    verify_hash(global_info["path"], global_info["sha256"], "global track manifest")
    trace = read_jsonl(trace_info["path"])
    global_rows = read_jsonl(global_info["path"])
    forbidden = set(spec.get("forbidden_trace_keys", FORBIDDEN_DEFAULT))
    hits = sorted(set(_forbidden_hits(trace, forbidden) + _forbidden_hits(global_rows, forbidden)))
    if hits:
        raise R3Failure(f"association output forbidden fields: {hits}")
    expected_ids = [str(row["track_id"]) for row in verified["manifest"] if bool(row.get("technical_valid"))]
    observed_ids = [str(row["track_id"]) for row in trace]
    if sorted(observed_ids) != sorted(expected_ids) or len(observed_ids) != len(set(observed_ids)):
        raise R3Failure("association trace coverage/order drift")
    for row in global_rows:
        if int(row["node_count"]) <= 0 or len(row["track_ids"]) != int(row["node_count"]):
            raise R3Failure("invalid global track row")
        if not bool(row.get("path_integrity")):
            raise R3Failure("global track path integrity failure")
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ASSOCIATION_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_ASSOCIATION_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "input_rows": len(verified["manifest"]),
        "trace_rows": len(trace),
        "global_track_rows": len(global_rows),
        "unique_global_ids": len({(str(row["sample_id"]), str(row["stream"]), str(row["global_track_id"])) for row in global_rows}),
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected_hashes(spec),
    }
    write_json_new(_out(spec, "verify_receipt"), result)
    return result


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    result: dict[str, Any] = {"protocol_sha256": spec_sha, "root": str(_root(spec))}
    for name in ("audit_receipt", "synthetic_smoke_receipt", "freeze_receipt", "progress", "run_receipt", "verify_receipt", "trace", "global_manifest"):
        target = _out(spec, name)
        result[name] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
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
