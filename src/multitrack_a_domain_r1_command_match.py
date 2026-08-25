"""Match anonymous command tracks to frozen wake carrier/other banks without labels."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_command_match.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_command_match.py"


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


def _out(spec: Mapping[str, Any], key: str) -> Path:
    return _root(spec) / str(spec["outputs"][key])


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
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_COMMAND_MATCH_SPEC":
        raise R3Failure("unexpected command-match artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_ENROLLMENT_BEFORE_COMMAND_MATCH":
        raise R3Failure("command-match protocol status drift")
    scope = spec.get("scope", {})
    if int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("command-match isolation drift")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("command-match protocol claims a formal result")
    cfg = spec.get("matching", {})
    required = {
        "carrier_similarity_minimum": 0.45,
        "other_beta": 0.50,
        "other_over_carrier_margin": 0.03,
        "top1_top2_score_margin": 0.05,
        "minimum_adjacent_support_windows": 2,
        "single_window_minimum_activity_seconds": 0.15,
    }
    for key, expected in required.items():
        if not math.isclose(float(cfg.get(key, -999.0)), expected, abs_tol=1e-12):
            raise R3Failure(f"command-match inherited setting drift: {key}")
    if list(cfg.get("modes", [])) != ["carrier_only", "carrier_minus_other"]:
        raise R3Failure("command-match modes drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(path): sha256_file(path) for path in spec["protected_files"]}


def _verify_jsonl(info: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    verify_hash(info["path"], info["sha256"], label)
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"{label} row drift: {len(rows)}")
    return rows


def _embedding_map(info: Mapping[str, Any]) -> dict[str, np.ndarray]:
    verify_hash(info["path"], info["sha256"], "embedding receipt")
    receipt = load_json(info["path"])
    if int(receipt.get("rows", -1)) != int(info["rows"]) or int(receipt.get("dimension", -1)) != int(info["dimension"]):
        raise R3Failure("embedding receipt shape drift")
    result: dict[str, np.ndarray] = {}
    for shard in receipt["shards"]:
        verify_hash(shard["receipt_path"], shard["receipt_sha256"], "embedding shard receipt")
        shard_receipt = load_json(shard["receipt_path"])
        verify_hash(shard_receipt["embedding_shard"]["path"], shard_receipt["embedding_shard"]["sha256"], "embedding shard")
        with np.load(resolve(shard_receipt["embedding_shard"]["path"]), allow_pickle=False) as payload:
            ids = payload["ids"].astype(str).tolist()
            matrix = payload["embeddings"].astype(np.float32)
        for track_id, vector in zip(ids, matrix, strict=True):
            if track_id in result:
                raise R3Failure(f"duplicate embedding id: {track_id}")
            result[track_id] = vector
    if len(result) != int(info["rows"]):
        raise R3Failure("embedding map coverage drift")
    return result


def _verify_inputs(spec: Mapping[str, Any], load_embeddings: bool = False) -> dict[str, Any]:
    inputs = spec["inputs"]
    for name in ("enrollment_verify_receipt", "global_track_verify_receipt"):
        parent = inputs[name]
        verify_hash(parent["path"], parent["sha256"], name)
        receipt = load_json(parent["path"])
        if receipt.get("status") != parent["required_status"] or int(receipt.get("dataset_a_label_access", -1)) != 0:
            raise R3Failure(f"{name} status/isolation drift")
    verify_hash(inputs["enrollment_bank"]["path"], inputs["enrollment_bank"]["sha256"], "enrollment bank")
    values = {
        "association": _verify_jsonl(inputs["association_global_manifest"], "association global manifest"),
        "global_wav": _verify_jsonl(inputs["global_track_wav_manifest"], "global WAV manifest"),
        "acoustic": _verify_jsonl(inputs["acoustic_track_manifest"], "acoustic track manifest"),
        "dev": _verify_jsonl(inputs["dev_neutral_manifest"], "dev neutral manifest"),
        "holdout": _verify_jsonl(inputs["holdout_neutral_manifest"], "holdout neutral manifest"),
    }
    verify_hash(inputs["inherited_r2_protocol"]["path"], inputs["inherited_r2_protocol"]["sha256"], "inherited R2 protocol")
    for name in ("campp_embedding_receipt", "eres2netv2_embedding_receipt"):
        verify_hash(inputs[name]["path"], inputs[name]["sha256"], name)
        receipt = load_json(inputs[name]["path"])
        if int(receipt.get("rows", -1)) != int(inputs[name]["rows"]) or int(receipt.get("dimension", -1)) != int(inputs[name]["dimension"]):
            raise R3Failure(f"{name} coverage drift")
    if load_embeddings:
        values["campp"] = _embedding_map(inputs["campp_embedding_receipt"])
        values["eres"] = _embedding_map(inputs["eres2netv2_embedding_receipt"])
    neutral = values["dev"] + values["holdout"]
    sample_ids = [str(row["sample_id"]) for row in neutral]
    if len(sample_ids) != 1838 or len(set(sample_ids)) != 1838:
        raise R3Failure("neutral manifest coverage/order drift")
    with np.load(resolve(inputs["enrollment_bank"]["path"]), allow_pickle=False) as bank:
        if bank["sample_ids"].astype(str).tolist() != sample_ids:
            raise R3Failure("enrollment bank sample order drift")
        if bank["carrier_campp"].shape != (1838, 2, 192) or bank["other_campp"].shape != (1838, 2, 192):
            raise R3Failure("enrollment bank shape drift")
    association_keys = {
        (str(row["sample_id"]), str(row["stream"]), str(row["global_track_id"]))
        for row in values["association"]
    }
    wav_keys = {
        (str(row["sample_id"]), str(row["stream"]), str(row["association_track_id"]))
        for row in values["global_wav"]
    }
    if association_keys != wav_keys:
        raise R3Failure("association/global-WAV lineage drift")
    command_samples = {str(row["sample_id"]) for row in values["acoustic"] if str(row["stream"]) == "command"}
    if command_samples != set(sample_ids):
        raise R3Failure("command acoustic sample coverage drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    for name in ("association", "global_wav", "acoustic"):
        hits = _forbidden_hits(values[name], forbidden)
        if hits:
            raise R3Failure(f"forbidden fields in {name}: {sorted(set(hits))}")
    if _protected(spec) != {str(k): str(v).upper() for k, v in spec["protected_files"].items()}:
        raise R3Failure("protected file hash drift")
    values["neutral"] = neutral
    return values


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def _prototype(vectors: Sequence[np.ndarray]) -> tuple[np.ndarray, float | None]:
    if not vectors:
        raise R3Failure("cannot build an empty command prototype")
    matrix = np.stack([np.asarray(value, dtype=np.float32) for value in vectors])
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    stability = None if len(matrix) == 1 else float(min(_cosine(vector, centroid) for vector in matrix))
    return centroid.astype(np.float32), stability


def _bank_similarity(
    campp: np.ndarray,
    eres: np.ndarray,
    bank_campp: np.ndarray,
    bank_eres: np.ndarray,
    count: int,
) -> float | None:
    if count <= 0:
        return None
    values = [
        min(_cosine(campp, bank_campp[index]), _cosine(eres, bank_eres[index]))
        for index in range(count)
    ]
    return float(max(values))


def _longest_adjacent(window_indices: Sequence[int]) -> int:
    ordered = sorted(set(map(int, window_indices)))
    longest = current = 0
    previous: int | None = None
    for value in ordered:
        current = current + 1 if previous is not None and value == previous + 1 else 1
        longest = max(longest, current)
        previous = value
    return longest


def _switch_count(window_indices: Sequence[int], local_indices: Sequence[int]) -> int:
    pairs = sorted(zip(map(int, window_indices), map(int, local_indices), strict=True))
    return sum(
        right_window == left_window + 1 and right_local != left_local
        for (left_window, left_local), (right_window, right_local) in zip(pairs, pairs[1:])
    )


def _rank_mode(candidates: Sequence[dict[str, Any]], mode: str, margin_threshold: float) -> dict[str, Any]:
    accepted = sorted(
        (row for row in candidates if bool(row["modes"][mode]["accepted"])),
        key=lambda row: (-float(row["modes"][mode]["score"]), str(row["global_track_uid"])),
    )
    rejected = sorted(
        (row for row in candidates if not bool(row["modes"][mode]["accepted"])),
        key=lambda row: (-float(row["modes"][mode]["score"]), str(row["global_track_uid"])),
    )
    ranked = [*accepted, *rejected]
    margin = None
    if len(accepted) >= 2:
        margin = float(accepted[0]["modes"][mode]["score"] - accepted[1]["modes"][mode]["score"])
    ambiguous = bool(len(accepted) >= 2 and margin is not None and margin < margin_threshold)
    paths: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked[:2], start=1):
        value = row["modes"][mode]
        paths.append({
            "rank": rank,
            "global_track_uid": str(row["global_track_uid"]),
            "association_track_id": str(row["association_track_id"]),
            "score": float(value["score"]),
            "carrier_similarity": row["carrier_similarity"],
            "other_similarity": row["other_similarity"],
            "accepted": bool(value["accepted"]),
            "selected_for_asr": bool(value["accepted"] and (rank == 1 or ambiguous)),
            "node_count": int(row["node_count"]),
            "window_coverage": float(row["window_coverage"]),
            "unknown_fraction": float(row["unknown_fraction"]),
            "longest_adjacent_windows": int(row["longest_adjacent_windows"]),
            "switch_count": int(row["switch_count"]),
            "track_completeness": float(row["track_completeness"]),
            "path_integrity": bool(row["path_integrity"]),
            "wav_path": str(row["wav_path"]),
            "wav_sha256": str(row["wav_sha256"]),
        })
    top = accepted[0] if accepted else None
    return {
        "accepted": bool(top is not None),
        "presence": bool(top is not None),
        "ambiguous": ambiguous,
        "path_margin": margin,
        "coverage": 0.0 if top is None else float(top["window_coverage"]),
        "unknown_fraction": 1.0 if top is None else float(top["unknown_fraction"]),
        "switch_count": 0 if top is None else int(top["switch_count"]),
        "track_completeness": 0.0 if top is None else float(top["track_completeness"]),
        "paths": paths,
    }


def match_sample(
    candidates: Sequence[dict[str, Any]],
    bank: Mapping[str, Any],
    window_count: int,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    cfg = spec["matching"]
    carrier_count = int(bank["carrier_count"])
    other_count = int(bank["other_count"])
    enriched: list[dict[str, Any]] = []
    for raw in candidates:
        row = dict(raw)
        carrier_similarity = _bank_similarity(
            row["campp"], row["eres"], bank["carrier_campp"], bank["carrier_eres2netv2"], carrier_count
        )
        other_similarity = _bank_similarity(
            row["campp"], row["eres"], bank["other_campp"], bank["other_eres2netv2"], other_count
        )
        carrier_score = -1.0 if carrier_similarity is None else float(carrier_similarity)
        minus_score = carrier_score if other_similarity is None else carrier_score - float(cfg["other_beta"]) * float(other_similarity)
        support_ok = bool(
            (window_count == 1 and float(row["active_seconds"]) >= float(cfg["single_window_minimum_activity_seconds"]))
            or (window_count > 1 and int(row["longest_adjacent_windows"]) >= int(cfg["minimum_adjacent_support_windows"]))
        )
        shared_ok = bool(
            carrier_similarity is not None
            and carrier_similarity >= float(cfg["carrier_similarity_minimum"])
            and support_ok
            and bool(row["path_integrity"])
            and not bool(row["empty_track"])
        )
        other_ok = bool(
            shared_ok
            and (other_similarity is None or other_similarity < carrier_similarity + float(cfg["other_over_carrier_margin"]))
        )
        row.update({
            "carrier_similarity": carrier_similarity,
            "other_similarity": other_similarity,
            "modes": {
                "carrier_only": {"score": carrier_score, "accepted": shared_ok},
                "carrier_minus_other": {"score": minus_score, "accepted": other_ok},
            },
        })
        enriched.append(row)
    return {
        "carrier_bank_size": carrier_count,
        "other_bank_size": other_count,
        "command_window_count": int(window_count),
        "command_global_track_count": len(enriched),
        "modes": {
            mode: _rank_mode(enriched, mode, float(cfg["top1_top2_score_margin"]))
            for mode in cfg["modes"]
        },
    }


def _trace_path(path: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in path.items() if key not in {"wav_path", "wav_sha256"}}


def _selection_mode(value: Mapping[str, Any]) -> dict[str, Any]:
    selected = [dict(path) for path in value["paths"] if bool(path["selected_for_asr"])]
    return {
        "accepted": bool(value["accepted"]),
        "ambiguous": bool(value["ambiguous"]),
        "path_margin": value["path_margin"],
        "top1": selected[0] if selected else None,
        "top2": selected[1] if len(selected) > 1 else None,
    }


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    values = _verify_inputs(spec, load_embeddings=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_MATCH_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_MATCH_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": len(values["neutral"]),
        "global_track_rows": len(values["association"]),
        "command_local_track_rows": sum(str(row["stream"]) == "command" for row in values["acoustic"]),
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
    basis = np.eye(3, dtype=np.float32)
    bank = {
        "carrier_count": 1,
        "carrier_campp": np.stack([basis[0], basis[2]]),
        "carrier_eres2netv2": np.stack([basis[0], basis[2]]),
        "other_count": 1,
        "other_campp": np.stack([basis[1], basis[2]]),
        "other_eres2netv2": np.stack([basis[1], basis[2]]),
    }

    def candidate(uid: str, vector: np.ndarray, windows: list[int]) -> dict[str, Any]:
        return {
            "global_track_uid": uid,
            "association_track_id": uid,
            "campp": vector,
            "eres": vector,
            "node_count": len(windows),
            "window_coverage": len(windows) / 2,
            "unknown_fraction": 1.0 - len(windows) / 2,
            "longest_adjacent_windows": _longest_adjacent(windows),
            "switch_count": 0,
            "track_completeness": len(windows) / 2,
            "path_integrity": True,
            "empty_track": False,
            "active_seconds": 0.5,
            "wav_path": f"{uid}.wav",
            "wav_sha256": uid.upper(),
        }

    carrier_like = candidate("g0", basis[0], [0, 1])
    other_like = candidate("g1", (0.72 * basis[0] + 0.69 * basis[1]).astype(np.float32), [0, 1])
    first = match_sample([carrier_like, other_like], bank, 2, spec)
    permuted = match_sample([other_like, carrier_like], bank, 2, spec)
    if first["modes"]["carrier_only"]["paths"][0]["global_track_uid"] != "g0":
        raise R3Failure("synthetic carrier-only match failed")
    if first != permuted:
        raise R3Failure("synthetic track permutation invariance failed")
    suppress_bank = dict(bank)
    weaker_carrier = (0.80 * basis[0] + 0.60 * basis[1]).astype(np.float32)
    suppress_bank["carrier_campp"] = np.stack([weaker_carrier, basis[2]])
    suppress_bank["carrier_eres2netv2"] = np.stack([weaker_carrier, basis[2]])
    suppress_bank["other_campp"] = np.stack([basis[0], basis[2]])
    suppress_bank["other_eres2netv2"] = np.stack([basis[0], basis[2]])
    suppressed = match_sample([carrier_like], suppress_bank, 2, spec)
    if not suppressed["modes"]["carrier_only"]["accepted"] or suppressed["modes"]["carrier_minus_other"]["accepted"]:
        raise R3Failure("synthetic other-bank suppression failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_MATCH_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_MATCH_SYNTHETIC_SMOKE_PASS",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "scenarios": {
            "carrier_only_match": True,
            "other_bank_suppression": True,
            "track_order_permutation_invariant": True,
            "single_writer_inputs_only": True,
        },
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
        raise R3Failure("command-match audit/smoke required before freeze")
    _verify_inputs(spec, load_embeddings=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_MATCH_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_MATCH_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "matching": dict(spec["matching"]),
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


def _bank_row(payload: Mapping[str, np.ndarray], index: int) -> dict[str, Any]:
    return {
        "carrier_count": int(payload["carrier_count"][index]),
        "carrier_campp": payload["carrier_campp"][index],
        "carrier_eres2netv2": payload["carrier_eres2netv2"][index],
        "other_count": int(payload["other_count"][index]),
        "other_campp": payload["other_campp"][index],
        "other_eres2netv2": payload["other_eres2netv2"][index],
        "technical_failure": bool(payload["technical_failure"][index]),
    }


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p05": None, "p25": None, "p50": None, "p75": None, "p95": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        name: float(np.quantile(array, probability))
        for name, probability in (("p05", 0.05), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p95", 0.95))
    }


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    freeze_path = _out(spec, "freeze_receipt")
    if not freeze_path.is_file():
        raise R3Failure("freeze command match before run")
    frozen = load_json(freeze_path)
    if frozen.get("protocol_sha256") != spec_sha or str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)) or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
        raise R3Failure("command-match freeze/code drift")
    values = _verify_inputs(spec, load_embeddings=True)
    neutral = values["neutral"]
    acoustic_by_id = {str(row["track_id"]): row for row in values["acoustic"]}
    wav_by_key = {
        (str(row["sample_id"]), str(row["stream"]), str(row["association_track_id"])): row
        for row in values["global_wav"]
    }
    globals_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in values["association"]:
        if str(row["stream"]) == "command":
            globals_by_sample[str(row["sample_id"])].append(row)
    command_nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in values["acoustic"]:
        if str(row["stream"]) == "command":
            command_nodes[str(row["sample_id"])].append(row)
    traces: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    best_similarities: list[float] = []
    started = time.perf_counter()
    bank_path = resolve(spec["inputs"]["enrollment_bank"]["path"])
    with np.load(bank_path, allow_pickle=False) as payload, WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        for index, neutral_row in enumerate(neutral):
            sample_id = str(neutral_row["sample_id"])
            nodes = command_nodes[sample_id]
            window_count = max(int(row["window_index"]) for row in nodes) + 1
            bank = _bank_row(payload, index)
            candidates: list[dict[str, Any]] = []
            for global_row in globals_by_sample.get(sample_id, []):
                track_ids = list(map(str, global_row["track_ids"]))
                wav_key = (sample_id, "command", str(global_row["global_track_id"]))
                wav_row = wav_by_key.get(wav_key)
                if wav_row is None:
                    raise R3Failure(f"missing command global WAV: {wav_key}")
                campp, campp_stability = _prototype([values["campp"][track_id] for track_id in track_ids])
                eres, eres_stability = _prototype([values["eres"][track_id] for track_id in track_ids])
                local_indices = [int(acoustic_by_id[track_id]["local_track_id"]) for track_id in track_ids]
                windows = list(map(int, global_row["window_indices"]))
                candidates.append({
                    "global_track_uid": str(wav_row["global_track_uid"]),
                    "association_track_id": str(global_row["global_track_id"]),
                    "campp": campp,
                    "eres": eres,
                    "node_count": len(track_ids),
                    "window_coverage": min(1.0, len(set(windows)) / max(window_count, 1)),
                    "unknown_fraction": max(0.0, 1.0 - len(set(windows)) / max(window_count, 1)),
                    "longest_adjacent_windows": _longest_adjacent(windows),
                    "switch_count": _switch_count(windows, local_indices),
                    "track_completeness": float(wav_row["active_fraction"]),
                    "path_integrity": bool(global_row["path_integrity"]) and bool(wav_row["path_alignment_ok"]),
                    "empty_track": bool(wav_row["empty_track"]),
                    "active_seconds": float(global_row["activity_seconds_sum"]),
                    "campp_stability": campp_stability,
                    "eres_stability": eres_stability,
                    "wav_path": str(wav_row["wav_path"]),
                    "wav_sha256": str(wav_row["wav_sha256"]),
                })
            result = match_sample(candidates, bank, window_count, spec)
            result["sample_id"] = sample_id
            result["technical_failure"] = bool(bank["technical_failure"])
            if bank["technical_failure"]:
                for mode in result["modes"].values():
                    mode["accepted"] = False
                    mode["presence"] = False
                    mode["ambiguous"] = False
                    for row in mode["paths"]:
                        row["selected_for_asr"] = False
            for mode in result["modes"].values():
                if mode["paths"] and mode["paths"][0]["carrier_similarity"] is not None:
                    best_similarities.append(float(mode["paths"][0]["carrier_similarity"]))
            traces.append({
                "sample_id": sample_id,
                "carrier_bank_size": result["carrier_bank_size"],
                "other_bank_size": result["other_bank_size"],
                "command_window_count": result["command_window_count"],
                "command_global_track_count": result["command_global_track_count"],
                "technical_failure": result["technical_failure"],
                "modes": {
                    name: {**{key: value for key, value in mode.items() if key != "paths"}, "paths": [_trace_path(value) for value in mode["paths"]]}
                    for name, mode in result["modes"].items()
                },
            })
            selections.append({
                "sample_id": sample_id,
                "technical_failure": result["technical_failure"],
                "modes": {name: _selection_mode(mode) for name, mode in result["modes"].items()},
            })
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden) + _forbidden_hits(selections, forbidden)))
    if hits:
        raise R3Failure(f"command-match forbidden fields: {hits}")
    trace_path = _out(spec, "trace")
    selection_path = _out(spec, "selection")
    trace_sha = write_jsonl_new(trace_path, traces)
    selection_sha = write_jsonl_new(selection_path, selections)
    unique_wavs = {
        str(path["global_track_uid"])
        for row in selections
        for mode in row["modes"].values()
        for path in (mode["top1"], mode["top2"])
        if path is not None
    }
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_MATCH_RUN_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_MATCH_COMPLETE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": len(traces),
        "global_command_tracks": sum(len(value) for value in globals_by_sample.values()),
        "samples_without_carrier": sum(int(row["carrier_bank_size"]) == 0 for row in traces),
        "technical_failures": sum(bool(row["technical_failure"]) for row in traces),
        "mode_counts": {
            name: {
                "accepted": sum(bool(row["modes"][name]["accepted"]) for row in traces),
                "ambiguous_top2": sum(bool(row["modes"][name]["ambiguous"]) for row in traces),
            }
            for name in spec["matching"]["modes"]
        },
        "command_global_track_count_distribution": dict(Counter(str(row["command_global_track_count"]) for row in traces)),
        "best_carrier_similarity_quantiles_unlabeled": _quantiles(best_similarities),
        "unique_selected_wavs": len(unique_wavs),
        "trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(traces)},
        "selection": {"path": str(selection_path), "sha256": selection_sha, "rows": len(selections)},
        "runtime_seconds": time.perf_counter() - started,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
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
        raise R3Failure("command-match run/freeze receipt missing")
    receipt = load_json(run_path)
    frozen = load_json(freeze_path)
    if receipt.get("protocol_sha256") != spec_sha or frozen.get("protocol_sha256") != spec_sha:
        raise R3Failure("command-match protocol drift")
    values = _verify_inputs(spec, load_embeddings=False)
    verify_hash(receipt["trace"]["path"], receipt["trace"]["sha256"], "command-match trace")
    verify_hash(receipt["selection"]["path"], receipt["selection"]["sha256"], "command selection")
    traces = read_jsonl(receipt["trace"]["path"])
    selections = read_jsonl(receipt["selection"]["path"])
    expected_ids = [str(row["sample_id"]) for row in values["neutral"]]
    if [str(row["sample_id"]) for row in traces] != expected_ids or [str(row["sample_id"]) for row in selections] != expected_ids:
        raise R3Failure("command-match output order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden) + _forbidden_hits(selections, forbidden)))
    if hits:
        raise R3Failure(f"command-match forbidden fields: {hits}")
    selected_wavs: dict[str, str] = {}
    for row in selections:
        if set(row["modes"]) != set(spec["matching"]["modes"]):
            raise R3Failure("command-match mode schema drift")
        for mode in row["modes"].values():
            if mode["top2"] is not None and not bool(mode["ambiguous"]):
                raise R3Failure("top2 selected without frozen ambiguity rule")
            for value in (mode["top1"], mode["top2"]):
                if value is not None:
                    selected_wavs[str(value["wav_path"])] = str(value["wav_sha256"])
    for wav_path, wav_sha in selected_wavs.items():
        verify_hash(wav_path, wav_sha, "selected command WAV")
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_MATCH_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_MATCH_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": len(traces),
        "verified_selected_wavs": len(selected_wavs),
        "mode_counts": receipt["mode_counts"],
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "verify_receipt"), result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "run", "verify"))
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
    else:
        result = verify(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
