"""Build wake content-aligned carrier/other enrollment banks without labels."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.multitrack_semantic_r2 import _normalized_similarity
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


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_enrollment.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_enrollment.py"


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


def _atomic_npz_new(path: Path, **arrays: Any) -> str:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    payload = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise R3Failure(f"immutable enrollment bank drift: {path}")
        return sha256_bytes(payload)
    temporary = path.with_name(f"{path.name}.partial")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
    temporary.replace(path)
    return sha256_bytes(payload)


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_ENROLLMENT_SPEC":
        raise R3Failure("unexpected enrollment artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_WAKE_ASR_BEFORE_ENROLLMENT":
        raise R3Failure("enrollment protocol status drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("online_wake_text_allowed")) or int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("enrollment scope drift")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("enrollment protocol claims a formal result")
    selection = spec.get("selection", {})
    if float(selection.get("wake_phrase_coverage_minimum", -1)) != 0.60 or float(selection.get("multi_node_stability_minimum", -1)) != 0.40:
        raise R3Failure("enrollment inherited thresholds drift")
    if str(selection.get("singleton_stability")) != "not_estimable" or not bool(selection.get("singleton_content_fallback_allowed")):
        raise R3Failure("enrollment singleton contract drift")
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
            result[track_id] = vector
    if len(result) != int(info["rows"]):
        raise R3Failure("embedding map coverage drift")
    return result


def _verify_inputs(spec: Mapping[str, Any], load_embeddings: bool = False) -> dict[str, Any]:
    inputs = spec["inputs"]
    parent = inputs["wake_asr_verify_receipt"]
    verify_hash(parent["path"], parent["sha256"], "wake ASR verify receipt")
    parent_receipt = load_json(parent["path"])
    if parent_receipt.get("status") != parent["required_status"] or int(parent_receipt.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("wake ASR parent receipt drift")
    values = {
        "asr": _verify_jsonl(inputs["wake_asr_raw"], "wake ASR raw"),
        "global_wav": _verify_jsonl(inputs["global_track_wav_manifest"], "global WAV manifest"),
        "association": _verify_jsonl(inputs["association_global_manifest"], "association global manifest"),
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
    if len(neutral) != 1838 or len({str(row["sample_id"]) for row in neutral}) != 1838:
        raise R3Failure("neutral online manifest coverage drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    if _forbidden_hits(values["asr"], forbidden) or _forbidden_hits(values["association"], forbidden) or _forbidden_hits(values["acoustic"], forbidden):
        raise R3Failure("forbidden fields in enrollment input")
    if _protected(spec) != {str(k): str(v).upper() for k, v in spec["protected_files"].items()}:
        raise R3Failure("protected file hash drift")
    values["neutral"] = neutral
    return values


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def prototype(vectors: Sequence[np.ndarray]) -> tuple[np.ndarray, float | None]:
    if not vectors:
        raise R3Failure("cannot build empty enrollment prototype")
    matrix = np.stack([np.asarray(value, dtype=np.float32) for value in vectors])
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    stability = None if len(vectors) == 1 else float(min(_cosine(value, centroid) for value in matrix))
    return centroid.astype(np.float32), stability


def select_banks(candidates: Sequence[dict[str, Any]], spec: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = spec["selection"]
    eligible: list[dict[str, Any]] = []
    for row in candidates:
        if str(row["asr_status"]) != "ok" or not str(row["asr_text"]).strip() or float(row["coverage"]) < float(cfg["wake_phrase_coverage_minimum"]):
            continue
        stability = row["stability"]
        if int(row["node_count"]) == 1:
            if not bool(cfg["singleton_content_fallback_allowed"]) or float(row["active_seconds"]) < float(cfg["singleton_minimum_activity_seconds"]):
                continue
            rank_stability = float(cfg["multi_node_stability_minimum"])
        else:
            if stability is None or float(stability) < float(cfg["multi_node_stability_minimum"]):
                continue
            rank_stability = float(stability)
        enriched = dict(row)
        enriched["rank_score"] = 0.70 * float(row["coverage"]) + 0.30 * rank_stability
        eligible.append(enriched)
    eligible.sort(key=lambda row: (-float(row["rank_score"]), str(row["global_track_uid"])))
    carriers = eligible[:1]
    if len(eligible) >= 2 and float(eligible[0]["rank_score"]) - float(eligible[1]["rank_score"]) < float(cfg["retain_top2_score_margin_below"]):
        carriers = eligible[: int(cfg["maximum_carrier_tracks"])]
    selected_ids = {str(row["global_track_uid"]) for row in carriers}
    others = [dict(row) for row in candidates if str(row["global_track_uid"]) not in selected_ids]
    others.sort(key=lambda row: (-(float(row["stability"]) if row["stability"] is not None else float(cfg["multi_node_stability_minimum"])), -float(row["energy_mean"]), str(row["global_track_uid"])))
    return carriers, others[: int(cfg["maximum_other_tracks"])]


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    values = _verify_inputs(spec, load_embeddings=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ENROLLMENT_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_ENROLLMENT_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": len(values["neutral"]),
        "wake_asr_rows": len(values["asr"]),
        "association_rows": len(values["association"]),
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
    base = {"campp": np.ones(192, dtype=np.float32) / np.sqrt(192), "eres": np.ones(192, dtype=np.float32) / np.sqrt(192), "asr_status": "ok", "active_seconds": 0.5, "energy_mean": 0.5}
    candidates = [
        {**base, "global_track_uid": "g0", "asr_text": "你好天天", "coverage": 1.0, "node_count": 1, "stability": None},
        {**base, "global_track_uid": "g1", "asr_text": "天气不错", "coverage": 0.0, "node_count": 2, "stability": 0.9},
    ]
    carriers, others = select_banks(candidates, spec)
    if [row["global_track_uid"] for row in carriers] != ["g0"] or [row["global_track_uid"] for row in others] != ["g1"]:
        raise R3Failure("enrollment synthetic carrier selection failed")
    _, stability = prototype([base["campp"]])
    if stability is not None:
        raise R3Failure("singleton stability must be unestimable")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ENROLLMENT_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_ENROLLMENT_SYNTHETIC_SMOKE_PASS",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "scenarios": {"singleton_stability_not_estimable": True, "content_carrier_selected": True, "noncarrier_retained_as_other": True},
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
        raise R3Failure("enrollment audit/smoke required before freeze")
    _verify_inputs(spec, load_embeddings=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ENROLLMENT_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_ENROLLMENT_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "selection": dict(spec["selection"]),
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


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    freeze_path = _out(spec, "freeze_receipt")
    if not freeze_path.is_file():
        raise R3Failure("freeze enrollment before run")
    frozen = load_json(freeze_path)
    if frozen.get("protocol_sha256") != spec_sha or str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)) or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
        raise R3Failure("enrollment freeze/code drift")
    values = _verify_inputs(spec, load_embeddings=True)
    neutral = values["neutral"]
    neutral_by_id = {str(row["sample_id"]): row for row in neutral}
    asr_by_uid = {str(row["global_track_id"]): row for row in values["asr"]}
    wav_by_key = {(str(row["sample_id"]), str(row["stream"]), str(row["association_track_id"])): row for row in values["global_wav"]}
    acoustic_by_id = {str(row["track_id"]): row for row in values["acoustic"]}
    globals_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in values["association"]:
        if str(row["stream"]) == "wake":
            globals_by_sample[str(row["sample_id"])].append(row)
    count = len(neutral)
    max_carriers = int(spec["selection"]["maximum_carrier_tracks"])
    max_others = int(spec["selection"]["maximum_other_tracks"])
    dim = 192
    carrier_count = np.zeros(count, dtype=np.int8)
    other_count = np.zeros(count, dtype=np.int8)
    carrier_cam = np.zeros((count, max_carriers, dim), dtype=np.float32)
    carrier_eres = np.zeros((count, max_carriers, dim), dtype=np.float32)
    other_cam = np.zeros((count, max_others, dim), dtype=np.float32)
    other_eres = np.zeros((count, max_others, dim), dtype=np.float32)
    carrier_uids = np.full((count, max_carriers), "", dtype="<U40")
    other_uids = np.full((count, max_others), "", dtype="<U40")
    technical_failure = np.zeros(count, dtype=np.int8)
    traces: list[dict[str, Any]] = []
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        for index, neutral_row in enumerate(neutral):
            sample_id = str(neutral_row["sample_id"])
            candidates: list[dict[str, Any]] = []
            for global_row in globals_by_sample.get(sample_id, []):
                key = (sample_id, "wake", str(global_row["global_track_id"]))
                wav_row = wav_by_key.get(key)
                if wav_row is None:
                    raise R3Failure(f"missing global WAV lineage for {key}")
                uid = str(wav_row["global_track_uid"])
                asr = asr_by_uid.get(uid, {"text": "", "status": "missing"})
                track_ids = list(map(str, global_row["track_ids"]))
                cam, cam_stability = prototype([values["campp"][track_id] for track_id in track_ids])
                eres, eres_stability = prototype([values["eres"][track_id] for track_id in track_ids])
                stability = None if cam_stability is None or eres_stability is None else min(cam_stability, eres_stability)
                energies = [float(acoustic_by_id[track_id]["pair_energy_fraction"]) for track_id in track_ids]
                text = str(asr.get("text", ""))
                candidates.append({
                    "global_track_uid": uid,
                    "asr_text": text,
                    "asr_status": str(asr.get("status", "missing")),
                    "coverage": _normalized_similarity(str(neutral_row["wake_text"]), text),
                    "node_count": len(track_ids),
                    "stability": stability,
                    "stability_status": "not_estimable" if stability is None else "estimated",
                    "active_seconds": float(global_row["activity_seconds_sum"]),
                    "energy_mean": float(np.mean(energies)),
                    "energy_minimum": float(np.min(energies)),
                    "campp": cam,
                    "eres": eres,
                })
            carriers, others = select_banks(candidates, spec)
            carrier_count[index] = len(carriers)
            other_count[index] = len(others)
            for slot, row in enumerate(carriers):
                carrier_cam[index, slot] = row["campp"]
                carrier_eres[index, slot] = row["eres"]
                carrier_uids[index, slot] = row["global_track_uid"]
            for slot, row in enumerate(others):
                other_cam[index, slot] = row["campp"]
                other_eres[index, slot] = row["eres"]
                other_uids[index, slot] = row["global_track_uid"]
            technical_failure[index] = int(any(str(row["asr_status"]) != "ok" for row in candidates))
            trace_candidates = []
            carrier_ids = {str(row["global_track_uid"]) for row in carriers}
            other_ids = {str(row["global_track_uid"]) for row in others}
            for row in candidates:
                trace_candidates.append({
                    "global_track_uid": row["global_track_uid"],
                    "asr_text": row["asr_text"],
                    "asr_status": row["asr_status"],
                    "wake_phrase_coverage": row["coverage"],
                    "node_count": row["node_count"],
                    "stability": row["stability"],
                    "stability_status": row["stability_status"],
                    "active_seconds": row["active_seconds"],
                    "energy_mean": row["energy_mean"],
                    "energy_minimum": row["energy_minimum"],
                    "bank_membership": "carrier" if row["global_track_uid"] in carrier_ids else ("other" if row["global_track_uid"] in other_ids else "none"),
                })
            traces.append({
                "sample_id": sample_id,
                "wake_text_sha256": sha256_bytes(str(neutral_row["wake_text"]).encode("utf-8")),
                "global_track_count": len(candidates),
                "carrier_bank_size": len(carriers),
                "other_bank_size": len(others),
                "technical_failure": bool(technical_failure[index]),
                "candidates": trace_candidates,
            })
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden)))
    if hits:
        raise R3Failure(f"enrollment trace forbidden fields: {hits}")
    trace_path = _out(spec, "trace")
    bank_path = _out(spec, "bank")
    trace_sha = write_jsonl_new(trace_path, traces)
    bank_sha = _atomic_npz_new(
        bank_path,
        sample_ids=np.asarray([str(row["sample_id"]) for row in neutral]),
        carrier_count=carrier_count,
        carrier_campp=carrier_cam,
        carrier_eres2netv2=carrier_eres,
        carrier_uids=carrier_uids,
        other_count=other_count,
        other_campp=other_cam,
        other_eres2netv2=other_eres,
        other_uids=other_uids,
        technical_failure=technical_failure,
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ENROLLMENT_RUN_RECEIPT",
        "status": "A_DOMAIN_R1_ENROLLMENT_COMPLETE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": count,
        "global_wake_tracks": sum(len(value) for value in globals_by_sample.values()),
        "carrier_bank_size_counts": dict(Counter(map(str, carrier_count.tolist()))),
        "other_bank_size_counts": dict(Counter(map(str, other_count.tolist()))),
        "samples_without_carrier": int(np.sum(carrier_count == 0)),
        "samples_with_top2_carriers": int(np.sum(carrier_count == 2)),
        "technical_failures": int(technical_failure.sum()),
        "singleton_candidates": sum(row["stability_status"] == "not_estimable" for trace in traces for row in trace["candidates"]),
        "trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(traces)},
        "bank": {"path": str(bank_path), "sha256": bank_sha, "samples": count, "dimension": dim},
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
        raise R3Failure("enrollment run/freeze receipt missing")
    receipt = load_json(run_path)
    frozen = load_json(freeze_path)
    if receipt.get("protocol_sha256") != spec_sha or frozen.get("protocol_sha256") != spec_sha:
        raise R3Failure("enrollment protocol drift")
    values = _verify_inputs(spec, load_embeddings=False)
    verify_hash(receipt["trace"]["path"], receipt["trace"]["sha256"], "enrollment trace")
    verify_hash(receipt["bank"]["path"], receipt["bank"]["sha256"], "enrollment bank")
    traces = read_jsonl(receipt["trace"]["path"])
    expected_ids = [str(row["sample_id"]) for row in values["neutral"]]
    if [str(row["sample_id"]) for row in traces] != expected_ids:
        raise R3Failure("enrollment trace order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden)))
    if hits:
        raise R3Failure(f"enrollment trace forbidden fields: {hits}")
    with np.load(receipt["bank"]["path"], allow_pickle=False) as payload:
        if payload["sample_ids"].astype(str).tolist() != expected_ids:
            raise R3Failure("enrollment bank sample order drift")
        if payload["carrier_campp"].shape != (1838, 2, 192) or payload["other_campp"].shape != (1838, 2, 192):
            raise R3Failure("enrollment bank shape drift")
        if np.any((payload["carrier_count"] < 0) | (payload["carrier_count"] > 2)) or not np.isfinite(payload["carrier_campp"]).all():
            raise R3Failure("invalid enrollment bank values")
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_ENROLLMENT_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_ENROLLMENT_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": len(traces),
        "samples_without_carrier": int(receipt["samples_without_carrier"]),
        "samples_with_top2_carriers": int(receipt["samples_with_top2_carriers"]),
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
