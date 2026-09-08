"""Replay frozen R2 command-side decisions with R2G1 wake enrollment banks.

This runner is deliberately isolated from the historical R2 gate, text-pool,
and evaluation runners.  It reads only label-free neutral manifests and the
frozen R1/R2 command-side artifacts.  The output is a role-blind score trace;
it is not a CER/RR result and must remain under the A-adapted diagnostic
evidence boundary.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.multitrack_a_domain_r2_gate_recall import (
    _make_track_rows,
    _out as _r2_out,
    _verify_label_free_inputs,
    _load_spec as _load_r2_spec,
    score_recipe,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure, WriterLock
from src.r2g1_wake_multiscale_window import (
    DEFAULT_FORBIDDEN,
    read_json,
    read_jsonl,
    resolve,
    sha256_file,
    write_json_new,
    write_jsonl_new,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = Path(__file__).resolve()
EXPECTED_ROWS = 1838
DEFAULT_CANDIDATES = (
    "W0_current_2s",
    "W1_short_1s_only",
    "W2_dualscale_2s_1s",
    "W3_dualscale_ctc_top2",
    "W4_dualscale_ctc_k4_i3",
    "W5_short_08s_sensitivity",
)


def _forbidden_hits(value: Any, forbidden: Iterable[str] = DEFAULT_FORBIDDEN) -> set[str]:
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


def _jsonable(value: Any) -> Any:
    """Convert arrays/scalars for an append-only JSON trace."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    return value


def _check_hash(ref: Mapping[str, Any] | str | Path, label: str) -> Path:
    if isinstance(ref, Mapping):
        raw_path = ref.get("path")
        expected = ref.get("sha256")
    else:
        raw_path, expected = ref, None
    if not raw_path:
        raise R3Failure(f"{label} path missing")
    path = resolve(str(raw_path))
    if not path.is_file():
        raise R3Failure(f"{label} missing: {path}")
    if expected and sha256_file(path) != str(expected).upper():
        raise R3Failure(f"{label} hash drift: {path}")
    return path


def _read_jsonl_ref(ref: Mapping[str, Any] | str | Path, label: str) -> list[dict[str, Any]]:
    path = _check_hash(ref, label)
    rows = read_jsonl(path)
    if isinstance(ref, Mapping) and ref.get("rows") is not None and len(rows) != int(ref["rows"]):
        raise R3Failure(f"{label} row drift: {len(rows)}")
    return rows


def _nested_path(receipt_ref: Mapping[str, Any] | str | Path, key: str, label: str) -> tuple[Path, dict[str, Any]]:
    """Resolve either a direct JSONL path or a receipt containing ``key``."""

    path = _check_hash(receipt_ref, label)
    if path.suffix.casefold() == ".jsonl":
        return path, {"path": str(path)}
    receipt = read_json(path)
    info = receipt.get(key)
    if not isinstance(info, Mapping):
        raise R3Failure(f"{label} has no {key}")
    target = _check_hash(info, f"{label}.{key}")
    return target, dict(info)


def _load_embedding_map(ref: Mapping[str, Any] | str | Path, label: str) -> dict[str, np.ndarray]:
    path = _check_hash(ref, label)
    receipt = read_json(path)
    shards = receipt.get("shards")
    if not isinstance(shards, list):
        raise R3Failure(f"{label} shard schema drift")
    result: dict[str, np.ndarray] = {}
    dimension = int(receipt.get("dimension", 192))
    for shard_index, raw_shard in enumerate(shards):
        if not isinstance(raw_shard, Mapping):
            raise R3Failure(f"{label} shard {shard_index} is not an object")
        shard_ref: Mapping[str, Any] | str = raw_shard
        receipt_path = raw_shard.get("receipt_path")
        if receipt_path:
            shard_receipt_ref = {"path": receipt_path, "sha256": raw_shard.get("receipt_sha256")}
            shard_receipt_path = _check_hash(shard_receipt_ref, f"{label} shard receipt {shard_index}")
            shard_receipt = read_json(shard_receipt_path)
            nested = shard_receipt.get("embedding_shard") or shard_receipt.get("shard")
            if isinstance(nested, Mapping):
                shard_ref = nested
        if "path" not in raw_shard and isinstance(raw_shard.get("embedding_shard"), Mapping):
            shard_ref = raw_shard["embedding_shard"]
        shard_path = _check_hash(shard_ref, f"{label} shard {shard_index}")
        with np.load(shard_path, allow_pickle=False) as payload:
            if "ids" not in payload or "embeddings" not in payload:
                raise R3Failure(f"{label} shard arrays missing: {shard_path}")
            ids = payload["ids"].astype(str).tolist()
            matrix = np.asarray(payload["embeddings"], dtype=np.float32)
        if matrix.shape != (len(ids), dimension) or not np.isfinite(matrix).all():
            raise R3Failure(f"{label} embedding shape drift: {shard_path}")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise R3Failure(f"{label} embedding normalization drift: {shard_path}")
        for identifier, vector in zip(ids, matrix, strict=True):
            if identifier in result:
                raise R3Failure(f"{label} duplicate track id: {identifier}")
            result[identifier] = vector
    expected_rows = receipt.get("rows")
    if expected_rows is not None and len(result) != int(expected_rows):
        raise R3Failure(f"{label} coverage drift: {len(result)}")
    return result


def _unit_mean(vectors: Sequence[np.ndarray]) -> np.ndarray | None:
    if not vectors:
        return None
    matrix = np.stack([np.asarray(vector, dtype=np.float32).reshape(-1) for vector in vectors])
    centroid = matrix.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-8 or not np.isfinite(norm):
        return None
    return (centroid / norm).astype(np.float32)


def aggregate_identity_prototypes(
    assignments: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    campp: Mapping[str, np.ndarray],
    eres2netv2: Mapping[str, np.ndarray],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate local R2G1 tracks into per-sample/global-identity prototypes."""

    track_map = {str(row["track_id"]): dict(row) for row in track_rows}
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for assignment in assignments:
        sample_id = str(assignment.get("sample_id") or "")
        identity_id = str(assignment.get("global_identity_id") or "")
        track_id = str(assignment.get("track_id") or "")
        if not sample_id or not identity_id or not track_id:
            raise R3Failure("R2G1 association assignment schema drift")
        if track_id not in track_map:
            raise R3Failure(f"R2G1 assignment track missing: {track_id}")
        grouped[(sample_id, identity_id)].append(assignment)

    result: dict[tuple[str, str], dict[str, Any]] = {}
    for key, members in grouped.items():
        cam_vectors = [campp[str(row["track_id"])] for row in members if str(row["track_id"]) in campp]
        eres_vectors = [eres2netv2[str(row["track_id"])] for row in members if str(row["track_id"]) in eres2netv2]
        cam_proto = _unit_mean(cam_vectors)
        eres_proto = _unit_mean(eres_vectors)
        tracks = [track_map[str(row["track_id"])] for row in members]
        active = [float(row.get("active_seconds", 0.0)) for row in tracks]
        valid = all(bool(row.get("technical_valid", True)) for row in tracks)
        result[key] = {
            "sample_id": key[0],
            "global_identity_id": key[1],
            "track_ids": [str(row["track_id"]) for row in members],
            "campp": cam_proto,
            "eres": eres_proto,
            "node_count": len(members),
            "active_seconds": float(sum(active)),
            "activity_fraction": float(np.mean([float(row.get("relative_activity_fraction", 0.0)) for row in tracks])) if tracks else 0.0,
            "path_integrity": valid and cam_proto is not None and eres_proto is not None,
            "empty_track": not valid or cam_proto is None or eres_proto is None,
            "technical_status": "ok" if valid and cam_proto is not None and eres_proto is not None else "failed",
        }
    return result


def _candidate_member(
    candidate: str,
    sample_id: str,
    bank_member: Mapping[str, Any],
    prototype: Mapping[str, Any] | None,
    wake_text: str,
    membership: str,
) -> dict[str, Any] | None:
    if prototype is None or prototype.get("campp") is None or prototype.get("eres") is None:
        return None
    coverage = float(bank_member.get("token_coverage", bank_member.get("wake_phrase_coverage", 0.0)) or 0.0)
    ctc_confidence = float(bank_member.get("ctc_alignment_confidence", bank_member.get("ctc_confidence", 0.0)) or 0.0)
    stability_values = [bank_member.get("campp_stability"), bank_member.get("eres2netv2_stability"), bank_member.get("stability")]
    stability = [float(value) for value in stability_values if value is not None]
    stability_mean = float(np.mean(stability)) if stability else 0.0
    identity_id = str(bank_member.get("global_identity_id") or prototype.get("global_identity_id") or "")
    return {
        "global_track_uid": f"{sample_id}:{identity_id}",
        "association_track_id": identity_id,
        "global_identity_id": identity_id,
        "campp": np.asarray(prototype["campp"], dtype=np.float32),
        "eres": np.asarray(prototype["eres"], dtype=np.float32),
        "bank_membership": membership,
        "asr_status": "ok",
        "asr_text": str(wake_text),
        "wake_phrase_coverage": max(0.0, min(1.0, coverage)),
        "ctc_confidence": max(0.0, min(1.0, ctc_confidence)),
        "node_count": int(prototype.get("node_count", 0)),
        "active_seconds": float(bank_member.get("active_seconds", prototype.get("active_seconds", 0.0)) or 0.0),
        "stability": max(0.0, min(1.0, stability_mean)),
        "energy_mean": max(0.0, float(prototype.get("activity_fraction", 0.0))),
        "path_integrity": bool(prototype.get("path_integrity", False)),
        "empty_track": bool(prototype.get("empty_track", True)),
        "technical_valid": bool(prototype.get("technical_valid", True)) and bool(prototype.get("path_integrity", False)),
        "technical_status": str(prototype.get("technical_status", "failed")),
        "candidate": candidate,
    }


def build_wake_rows(
    candidate: str,
    bank_rows: Sequence[Mapping[str, Any]],
    prototypes: Mapping[tuple[str, str], Mapping[str, Any]],
    wake_text_by_sample: Mapping[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Turn one W-candidate bank manifest into ``score_recipe`` wake rows."""

    rows_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for bank in bank_rows:
        sample_id = str(bank.get("sample_id") or "")
        if not sample_id or str(bank.get("candidate") or candidate) != candidate:
            raise R3Failure(f"R2G1 candidate bank row drift: {candidate}")
        wake_text = str(wake_text_by_sample.get(sample_id, ""))
        for membership, field in (("carrier", "carriers"), ("other", "other_bank")):
            values = bank.get(field, [])
            if not isinstance(values, list):
                raise R3Failure(f"R2G1 candidate bank {field} schema drift")
            for member in values:
                identity_id = str(member.get("global_identity_id") or "")
                prototype = prototypes.get((sample_id, identity_id))
                row = _candidate_member(candidate, sample_id, member, prototype, wake_text, membership)
                if row is not None:
                    rows_by_sample[sample_id].append(row)
        rows_by_sample[sample_id].sort(key=lambda row: (0 if row["bank_membership"] == "carrier" else 1, str(row["global_track_uid"])))
    return dict(rows_by_sample)


def _row_order(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    output = [{"row_id": str(row.get("row_id") or ""), "sample_id": str(row.get("sample_id") or "")} for row in rows]
    expected = [f"row_{index:08d}" for index in range(len(output))]
    if [row["row_id"] for row in output] != expected or any(not row["sample_id"] for row in output):
        raise R3Failure("R2G1 replay row order drift")
    if len(output) != EXPECTED_ROWS or len({row["sample_id"] for row in output}) != EXPECTED_ROWS:
        raise R3Failure("R2G1 replay coverage drift")
    return output


def _candidate_decisions(
    recipes: Mapping[str, Mapping[str, Any]],
    model_receipt: Mapping[str, Any] | None,
    margin_threshold: float = 0.05,
) -> dict[str, dict[str, Any]]:
    if not model_receipt:
        return {}
    models = model_receipt.get("models", {})
    output: dict[str, dict[str, Any]] = {}
    for gate, model in models.items():
        recipe_name = str(model.get("recipe") or "")
        if recipe_name not in recipes:
            continue
        value = recipes[recipe_name]
        score = value.get("score")
        threshold = float(model.get("threshold", 0.0))
        accepted = score is not None and float(score) >= threshold
        paths = list(value.get("top_paths", []))
        top1 = paths[0] if accepted and paths else None
        top2 = None
        if accepted and len(paths) >= 2 and float(paths[0]["score"]) - float(paths[1]["score"]) < float(margin_threshold):
            top2 = paths[1]
        output[str(gate)] = {
            "accepted": bool(accepted),
            "recipe": recipe_name,
            "threshold": threshold,
            "score": score,
            "top1": top1,
            "top2": top2,
        }
    return output


def build_candidate_trace(
    candidate: str,
    row_order: Sequence[Mapping[str, Any]],
    wake_rows_by_sample: Mapping[str, Sequence[Mapping[str, Any]]],
    command_rows_by_sample: Mapping[str, Sequence[Mapping[str, Any]]],
    feature_recipes: Mapping[str, Mapping[str, Any]],
    gate_model_receipt: Mapping[str, Any] | None = None,
    gate_spec: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute deterministic, label-free score rows for one candidate."""

    spec = gate_spec or {"gate": {"top1_top2_score_margin": 0.05}}
    output: list[dict[str, Any]] = []
    for item in _row_order(row_order):
        sample_id = item["sample_id"]
        wake = list(wake_rows_by_sample.get(sample_id, []))
        command = list(command_rows_by_sample.get(sample_id, []))
        recipes = {
            str(name): score_recipe(wake, command, recipe, spec)
            for name, recipe in feature_recipes.items()
        }
        margin_threshold = float(spec.get("gate", {}).get("top1_top2_score_margin", 0.05))
        decisions = _candidate_decisions(recipes, gate_model_receipt, margin_threshold)
        output.append({
            "row_id": item["row_id"],
            "sample_id": sample_id,
            "candidate": candidate,
            "wake_global_track_count": len(wake),
            "command_global_track_count": len(command),
            "recipes": recipes,
            "candidates": decisions,
            "technical_failure": False,
        })
    hits = _forbidden_hits(output)
    if hits:
        raise R3Failure(f"R2G1 replay trace forbidden fields: {sorted(hits)}")
    return _jsonable(output)


def _load_candidate_banks(config: Mapping[str, Any], candidates: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    nested = config.get("r2g1") if isinstance(config.get("r2g1"), Mapping) else {}
    refs = config.get("candidate_banks") or config.get("banks") or nested.get("candidate_banks")
    if refs is None:
        receipt_ref = config.get("candidate_banks_receipt")
        if receipt_ref is None and isinstance(config.get("r2g1"), Mapping):
            receipt_ref = config["r2g1"].get("candidate_banks_receipt")
        if receipt_ref is not None:
            receipt_path = _check_hash(receipt_ref, "R2G1 candidate-bank receipt")
            receipt = read_json(receipt_path)
            refs = receipt.get("candidates")
    if not isinstance(refs, Mapping):
        raise R3Failure("R2G1 replay candidate_banks missing")
    result: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        if candidate not in refs:
            raise R3Failure(f"R2G1 replay candidate bank missing: {candidate}")
        rows = _read_jsonl_ref(refs[candidate], f"{candidate} candidate bank")
        if len(rows) != EXPECTED_ROWS:
            raise R3Failure(f"{candidate} candidate bank coverage drift")
        if any(str(row.get("candidate") or candidate) != candidate for row in rows):
            raise R3Failure(f"{candidate} candidate bank identity drift")
        result[candidate] = rows
    return result


def _load_row_order(config: Mapping[str, Any], r2_spec: Mapping[str, Any], r2_values: Mapping[str, Any]) -> list[dict[str, str]]:
    ref = config.get("row_order")
    if ref:
        return _row_order(_read_jsonl_ref(ref, "R2G1 replay row order"))
    # The neutral manifests are intentionally allowed to use a different
    # order from the frozen R1/R2 hypothesis rows.  Reconstruct the canonical
    # prediction order from the frozen sample_id -> row_id map; enumerating
    # neutral rows here silently pairs the wrong text with the wrong sample.
    raw_map = r2_values.get("row_map")
    if not isinstance(raw_map, Mapping):
        raise R3Failure("R2G1 frozen row_map is missing")
    neutral = list(r2_values.get("neutral", []))
    neutral_ids = {str(row.get("sample_id") or "") for row in neutral}
    if len(neutral_ids) != EXPECTED_ROWS or any(not value for value in neutral_ids):
        raise R3Failure("R2G1 neutral sample coverage drift while rebuilding row order")
    pairs: list[dict[str, str]] = []
    seen_rows: set[str] = set()
    for sample_id, row_id in raw_map.items():
        sample = str(sample_id)
        row = str(row_id)
        if sample not in neutral_ids or row in seen_rows:
            raise R3Failure("R2G1 frozen row_map coverage drift")
        seen_rows.add(row)
        pairs.append({"row_id": row, "sample_id": sample})
    if len(pairs) != EXPECTED_ROWS:
        raise R3Failure("R2G1 frozen row_map row count drift")
    pairs.sort(key=lambda item: item["row_id"])
    return _row_order(pairs)


def _load_r2_model(r2_spec: Mapping[str, Any]) -> dict[str, Any] | None:
    path = _r2_out(r2_spec, "dev_model_receipt")
    if not path.is_file():
        return None
    value = read_json(path)
    if value.get("status") != "A_DOMAIN_R2_GATE_MODELS_FROZEN_FROM_DEV_BEFORE_HOLDOUT_SEAL":
        raise R3Failure("R2 dev model receipt status drift")
    return value


def build_trace(config_path: str | Path) -> dict[str, Any]:
    config_path = resolve(config_path)
    config = read_json(config_path)
    if config.get("evidence_class") not in {None, "A_ADAPTED_POSTHOC_DIAGNOSTIC"}:
        raise R3Failure("R2G1 replay evidence class drift")
    if int(config.get("dataset_a_label_access", 0)) != 0 or bool(config.get("formal_default_modified", False)):
        raise R3Failure("R2G1 replay scope/default drift")
    r2_config = resolve(config.get("r2_gate_config", "configs/multitrack_a_domain_r2_gate_recall.json"))
    r2_spec, _r2_spec_path, r2_spec_sha = _load_r2_spec(r2_config)
    r2_values = _verify_label_free_inputs(r2_spec, load_embeddings=True)
    _wake_by_sample, command_by_sample = _make_track_rows(r2_values)

    r2g1_cfg = config.get("r2g1", config)
    association_ref = r2g1_cfg.get("association_receipt") or r2g1_cfg.get("association")
    track_ref = r2g1_cfg.get("track_manifest_receipt") or r2g1_cfg.get("track_manifest")
    cam_ref = r2g1_cfg.get("campp_embedding_receipt") or r2g1_cfg.get("campp_embeddings")
    eres_ref = r2g1_cfg.get("eres2netv2_embedding_receipt") or r2g1_cfg.get("eres_embeddings")
    if not all((association_ref, track_ref, cam_ref, eres_ref)):
        raise R3Failure("R2G1 replay association/track/embedding inputs missing")
    association_receipt = read_json(_check_hash(association_ref, "R2G1 association receipt"))
    assignments = _read_jsonl_ref(association_receipt["assignments"], "R2G1 association assignments")
    track_receipt = read_json(_check_hash(track_ref, "R2G1 track manifest receipt"))
    track_rows = _read_jsonl_ref(track_receipt["manifest"], "R2G1 track manifest")
    campp = _load_embedding_map(cam_ref, "R2G1 CAM++ embeddings")
    eres = _load_embedding_map(eres_ref, "R2G1 ERes2NetV2 embeddings")
    prototypes = aggregate_identity_prototypes(assignments, track_rows, campp, eres)
    neutral_text = {str(row["sample_id"]): str(row.get("wake_text", "")) for row in r2_values["neutral"]}
    row_order = _load_row_order(config, r2_spec, r2_values)
    candidates = tuple(config.get("candidates") or DEFAULT_CANDIDATES)
    banks = _load_candidate_banks(config, candidates)
    model_receipt = _load_r2_model(r2_spec)
    feature_recipes = r2_spec.get("feature_recipes", {})
    if not isinstance(feature_recipes, Mapping) or not feature_recipes:
        raise R3Failure("R2 feature recipe schema drift")

    output_root = resolve(config.get("output_root") or config.get("outputs", {}).get("output_root") or (REPO_ROOT / "work" / "r2g1_wake_replay"))
    outputs_cfg = config.get("outputs", {}) if isinstance(config.get("outputs", {}), Mapping) else {}
    trace_pattern = str(outputs_cfg.get("trace_pattern", "{candidate}_SCORE_TRACE.jsonl"))
    receipt_pattern = str(outputs_cfg.get("receipt_pattern", "{candidate}_SCORE_TRACE_RECEIPT.json"))
    writer_lock = str(outputs_cfg.get("writer_lock", "R2G1_WAKE_REPLAY_WRITER.lock"))
    result: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_REPLAY_RECEIPT",
        "status": "A_ADAPTED_POSTHOC_DIAGNOSTIC",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config.get("protocol_id", "XH-202615-R2G1-WAKE-REPLAY")),
        "r2_gate_protocol_sha256": r2_spec_sha,
        "candidates": {},
        "rows": len(row_order),
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    with WriterLock(output_root, writer_lock):
        for candidate in candidates:
            wake = build_wake_rows(candidate, banks[candidate], prototypes, neutral_text)
            trace = build_candidate_trace(candidate, row_order, wake, command_by_sample, feature_recipes, model_receipt, r2_spec)
            trace_path = output_root / trace_pattern.format(candidate=candidate)
            trace_sha = write_jsonl_new(trace_path, trace)
            receipt = {
                "schema_version": 1,
                "artifact_type": "XH202615_R2G1_WAKE_REPLAY_CANDIDATE_TRACE_RECEIPT",
                "status": "A_ADAPTED_POSTHOC_DIAGNOSTIC",
                "protocol_id": result["protocol_id"],
                "candidate": candidate,
                "rows": len(trace),
                "trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(trace)},
                "wake_identity_prototypes": sum(len(values) for values in wake.values()),
                "command_rows": sum(len(values) for values in command_by_sample.values()),
                "dataset_a_label_access": 0,
                "new_cer_rr": False,
                "formal_default_modified": False,
            }
            receipt_path = output_root / receipt_pattern.format(candidate=candidate)
            receipt_sha = write_json_new(receipt_path, receipt)
            result["candidates"][candidate] = {"trace": receipt["trace"], "receipt": {"path": str(receipt_path), "sha256": receipt_sha}}
        total_path = output_root / str(outputs_cfg.get("total_receipt", "R2G1_WAKE_REPLAY_RECEIPT.json"))
        result["output_root"] = str(output_root)
        result["runner_sha256"] = sha256_file(RUNNER_PATH)
        result_sha = write_json_new(total_path, result)
    result["receipt"] = {"path": str(total_path), "sha256": result_sha}
    return result


def freeze_protocol(config_path: str | Path) -> dict[str, Any]:
    """Freeze the label-free replay contract before building score traces."""

    config_path = resolve(config_path)
    config = read_json(config_path)
    if config.get("status") != "PREREGISTERED_BEFORE_LABEL_JOIN":
        raise R3Failure("R2G1 replay protocol status drift")
    if str(config.get("evidence_class")) != "A_ADAPTED_POSTHOC_DIAGNOSTIC":
        raise R3Failure("R2G1 replay evidence class drift")
    if int(config.get("dataset_a_label_access", -1)) != 0 or bool(config.get("formal_default_modified")):
        raise R3Failure("R2G1 replay scope/default drift")
    if list(config.get("candidates", [])) != list(DEFAULT_CANDIDATES):
        raise R3Failure("R2G1 replay candidate matrix drift")
    predecessor = config.get("r2g1_protocol")
    if not isinstance(predecessor, Mapping):
        raise R3Failure("R2G1 predecessor protocol reference missing")
    predecessor_path = _check_hash(predecessor.get("freeze_receipt"), "R2G1 V4 freeze receipt")
    if predecessor.get("freeze_receipt_sha256") and sha256_file(predecessor_path) != str(predecessor["freeze_receipt_sha256"]).upper():
        raise R3Failure("R2G1 V4 freeze receipt hash drift")
    protocol_path = _check_hash(predecessor.get("path"), "R2G1 window protocol")
    if predecessor.get("sha256") and sha256_file(protocol_path) != str(predecessor["sha256"]).upper():
        raise R3Failure("R2G1 window protocol hash drift")
    output_root = resolve(config.get("output_root") or REPO_ROOT / "work" / "r2g1_wake_replay")
    receipt_path = output_root / "R2G1_WAKE_REPLAY_FREEZE_RECEIPT.json"
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_REPLAY_FREEZE_RECEIPT",
        "status": "R2G1_WAKE_REPLAY_FROZEN_BEFORE_SCORE_TRACE",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "r2g1_protocol_sha256": sha256_file(protocol_path),
        "r2g1_freeze_receipt_sha256": sha256_file(predecessor_path),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    return {"receipt": receipt, "sha256": write_json_new(receipt_path, receipt)}


def freeze_protocol_v2(config_path: str | Path) -> dict[str, Any]:
    """Append a new code binding after a label-free adapter repair."""

    config_path = resolve(config_path)
    config = read_json(config_path)
    output_root = resolve(config.get("output_root") or REPO_ROOT / "work" / "r2g1_wake_replay")
    predecessor = output_root / "R2G1_WAKE_REPLAY_FREEZE_RECEIPT.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 replay predecessor freeze receipt is required")
    prior = read_json(predecessor)
    if prior.get("config_sha256") != sha256_file(config_path):
        raise R3Failure("R2G1 replay predecessor config hash drift")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_REPLAY_FREEZE_RECEIPT_V2",
        "status": "R2G1_WAKE_REPLAY_FROZEN_BEFORE_SCORE_TRACE_V2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = output_root / "R2G1_WAKE_REPLAY_FREEZE_RECEIPT_V2.json"
    return {"receipt": receipt, "sha256": write_json_new(target, receipt)}


def freeze_protocol_v3(config_path: str | Path) -> dict[str, Any]:
    """Bind the row-map repair without rewriting the earlier freeze receipts."""

    config_path = resolve(config_path)
    config = read_json(config_path)
    output_root = resolve(config.get("output_root") or REPO_ROOT / "work" / "r2g1_wake_replay")
    predecessor = output_root / "R2G1_WAKE_REPLAY_FREEZE_RECEIPT_V2.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 replay V2 freeze receipt is required")
    prior = read_json(predecessor)
    if prior.get("config_sha256") != sha256_file(config_path):
        raise R3Failure("R2G1 replay V2 predecessor config hash drift")
    # Exercise the repaired mapping against the frozen, label-free R2 inputs
    # before writing the new immutable binding.
    r2_config = resolve(config.get("r2_gate_config", "configs/multitrack_a_domain_r2_gate_recall.json"))
    r2_spec, _r2_path, _r2_sha = _load_r2_spec(r2_config)
    r2_values = _verify_label_free_inputs(r2_spec, load_embeddings=False)
    row_order = _load_row_order(config, r2_spec, r2_values)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_REPLAY_FREEZE_RECEIPT_V3",
        "status": "R2G1_WAKE_REPLAY_FROZEN_BEFORE_SCORE_TRACE_V3",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "row_order_binding": {
            "mapping_basis": "frozen_r2_values.row_map",
            "rows": len(row_order),
            "first_row_id": row_order[0]["row_id"],
            "first_sample_id": row_order[0]["sample_id"],
            "last_row_id": row_order[-1]["row_id"],
        },
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = output_root / "R2G1_WAKE_REPLAY_FREEZE_RECEIPT_V3.json"
    return {"receipt": receipt, "sha256": write_json_new(target, receipt)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--config", required=True, type=Path)
    freeze_v2 = sub.add_parser("freeze-v2")
    freeze_v2.add_argument("--config", required=True, type=Path)
    freeze_v3 = sub.add_parser("freeze-v3")
    freeze_v3.add_argument("--config", required=True, type=Path)
    build = sub.add_parser("build-trace")
    build.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        print(json.dumps(freeze_protocol(args.config), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "freeze-v2":
        print(json.dumps(freeze_protocol_v2(args.config), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "freeze-v3":
        print(json.dumps(freeze_protocol_v3(args.config), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "build-trace":
        print(json.dumps(build_trace(args.config), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    raise R3Failure(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
