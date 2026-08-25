"""Build R2 text pools for the four dev-frozen acoustic gate operating points."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.multitrack_a_domain_r1_text_pool import (
    ENGINES,
    RAW_FIELDS,
    build_candidates,
    cluster_candidates,
    sample_id_from_pair,
)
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


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r2_text_pool.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r2_text_pool.py"
EXPECTED_ROWS = 1838
POOLS = ("track", "full")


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
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R2_TEXT_POOL_SPEC":
        raise R3Failure("unexpected A-domain R2 text-pool artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_INCREMENTAL_TRACK_ASR_BEFORE_R2_TEXT_POOL":
        raise R3Failure("A-domain R2 text-pool status drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("gate_operating_points_frozen_from_dev")) or bool(scope.get("holdout_results_used_to_change_candidates")):
        raise R3Failure("R2 text-pool gate lineage drift")
    if int(scope.get("dataset_a_label_access", -1)) != 0 or bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("R2 text-pool isolation/default drift")
    gates = ["G1_high_recall", "G2_fpr20", "G3_utility40", "G4_balanced"]
    if list(spec.get("gate_candidates", [])) != gates:
        raise R3Failure("R2 gate candidate order drift")
    matrix = spec.get("candidate_matrix", {})
    expected = {f"R2G{number}_{suffix}" for number in range(1, 5) for suffix in ("track_fixed", "full_fixed", "full_scaffold")}
    if set(matrix) != expected:
        raise R3Failure("R2 text candidate matrix drift")
    routing = spec.get("text_routing", {})
    if float(routing.get("edit_similarity_threshold", -1)) != 0.80 or int(routing.get("short_normalized_text_characters", -1)) != 4:
        raise R3Failure("R2 text overlap routing drift")
    if not bool(routing.get("raw_candidates_require_acoustic_acceptance")):
        raise R3Failure("R2 raw text bypasses acoustic gate")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    actual = {str(path): sha256_file(path) for path in spec["protected_files"]}
    expected = {str(path): str(value).upper() for path, value in spec["protected_files"].items()}
    if actual != expected:
        raise R3Failure("protected file hash drift")
    return actual


def _read_registered(info: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    verify_hash(info["path"], info["sha256"], label)
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"{label} row drift")
    return rows


def gate_mode(value: Mapping[str, Any]) -> dict[str, Any]:
    accepted = bool(value.get("accepted"))
    top1 = value.get("top1")
    top2 = value.get("top2")
    if accepted and top1 is None:
        raise R3Failure("accepted R2 gate has no top-1 path")
    if not accepted and (top1 is not None or top2 is not None):
        raise R3Failure("rejected R2 gate carries a path")

    def convert(path: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if path is None:
            return None
        return {**dict(path), "global_track_uid": str(path["command_track_uid"])}

    margin = None
    if top1 is not None and top2 is not None:
        margin = float(top1["score"]) - float(top2["score"])
    return {
        "accepted": accepted,
        "ambiguous": bool(top2 is not None),
        "path_margin": margin,
        "top1": convert(top1),
        "top2": convert(top2),
    }


def _load_inputs(spec: Mapping[str, Any]) -> dict[str, Any]:
    inputs = spec["inputs"]
    for name in ("clean_manifest_receipt", "gate_verify_receipt", "track_asr_verify_receipt"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        receipt = load_json(info["path"])
        if receipt.get("status") != info["required_status"]:
            raise R3Failure(f"{name} status drift")
        if name == "track_asr_verify_receipt" and int(receipt.get("dataset_a_label_access", -1)) != 0:
            raise R3Failure(f"{name} label isolation drift")
        if name == "gate_verify_receipt" and (
            int(receipt.get("original_dataset_a_key_rereads", -1)) != 0
            or bool(receipt.get("formal_default_modified"))
        ):
            raise R3Failure("gate verify receipt provenance drift")
    for name in ("reused_r1_text_pool_runner", "reused_text_core"):
        verify_hash(inputs[name]["path"], inputs[name]["sha256"], name)
    paired = _read_registered(inputs["paired_manifest"], "paired manifest")
    dev = _read_registered(inputs["dev_neutral_manifest"], "dev neutral manifest")
    holdout = _read_registered(inputs["holdout_neutral_manifest"], "holdout neutral manifest")
    clean = _read_registered(inputs["clean_text_manifest"], "clean text manifest")
    gates = _read_registered(inputs["gate_trace_sealed"], "sealed gate trace")
    track_asr = _read_registered(inputs["track_multi_asr"], "R2 track multi-ASR")
    row_ids = [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]
    if [str(row.get("row_id") or "") for row in paired] != row_ids:
        raise R3Failure("R2 paired manifest order drift")
    if [str(row.get("row_id") or "") for row in clean] != row_ids or [str(row.get("row_id") or "") for row in gates] != row_ids:
        raise R3Failure("R2 clean/gate row order drift")
    pair_to_sample = {str(row["row_id"]): sample_id_from_pair(row) for row in paired}
    neutral_ids = {str(row["sample_id"]) for row in dev + holdout}
    if set(pair_to_sample.values()) != neutral_ids or {str(row["sample_id"]) for row in gates} != neutral_ids:
        raise R3Failure("R2 row/sample alignment drift")
    asr_by_uid = {str(row["global_track_id"]): row for row in track_asr}
    if len(asr_by_uid) != len(track_asr):
        raise R3Failure("duplicate R2 track ASR UID")
    required_uids: set[str] = set()
    for row in gates:
        for gate in spec["gate_candidates"]:
            mode = gate_mode(row["candidates"][gate])
            for rank in ("top1", "top2"):
                path = mode[rank]
                if path is not None:
                    required_uids.add(str(path["global_track_uid"]))
    if not required_uids.issubset(asr_by_uid):
        raise R3Failure("R2 gate path missing from incremental ASR cache")
    for row in track_asr:
        if set(row) != {"global_track_id", "item_id", "texts", "statuses"} or set(row["texts"]) != set(ENGINES) or set(row["statuses"]) != set(ENGINES):
            raise R3Failure("R2 track multi-ASR schema drift")
    required_clean = set(RAW_FIELDS.values())
    if any(not required_clean.issubset(row.get("candidates", {})) for row in clean):
        raise R3Failure("R2 clean text manifest candidate schema drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(gates, forbidden) + _forbidden_hits(track_asr, forbidden)))
    if hits:
        raise R3Failure(f"R2 text-pool upstream forbidden fields: {hits}")
    _protected(spec)
    return {
        "paired": paired,
        "clean": clean,
        "gates_by_row": {str(row["row_id"]): row for row in gates},
        "asr_by_uid": asr_by_uid,
        "row_to_sample": pair_to_sample,
        "evidence": {
            "paired_manifest_sha256": sha256_file(resolve(inputs["paired_manifest"]["path"])),
            "clean_text_manifest_sha256": sha256_file(resolve(inputs["clean_text_manifest"]["path"])),
            "gate_trace_sha256": sha256_file(resolve(inputs["gate_trace_sealed"]["path"])),
            "track_multi_asr_sha256": sha256_file(resolve(inputs["track_multi_asr"]["path"])),
            "required_track_uids": len(required_uids),
        },
    }


def build_row(
    spec: Mapping[str, Any], row_id: str, sample_id: str, clean_row: Mapping[str, Any], gate_row: Mapping[str, Any],
    asr_by_uid: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if str(clean_row.get("row_id")) != row_id or str(gate_row.get("row_id")) != row_id or str(gate_row.get("sample_id")) != sample_id:
        raise R3Failure("R2 text-pool row lineage drift")
    result: dict[str, Any] = {"row_id": row_id, "sample_id": sample_id, "technical_failure": False, "gates": {}}
    for gate in spec["gate_candidates"]:
        mode = gate_mode(gate_row["candidates"][gate])
        gate_result = {
            "acoustic_accepted": bool(mode["accepted"]),
            "ambiguous": bool(mode["ambiguous"]),
            "path_margin": mode["path_margin"],
            "pools": {},
        }
        for pool in POOLS:
            candidates = build_candidates(spec, mode, clean_row["candidates"], asr_by_uid, pool)
            gate_result["pools"][pool] = cluster_candidates(spec, row_id, gate, pool, candidates)
        result["gates"][gate] = gate_result
    return result


def _fixed_candidates(spec: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    return {
        candidate: (str(info["gate"]), str(info["pool"]))
        for candidate, info in spec["candidate_matrix"].items()
        if info["stage"] == "fixed"
    }


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    values = _load_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_TEXT_POOL_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R2_TEXT_POOL_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(values["paired"]),
        "input_evidence": values["evidence"],
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH),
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
    accepted = gate_mode({"accepted": True, "top1": {"command_track_uid": "u0", "score": 0.5}, "top2": None})
    rejected = gate_mode({"accepted": False, "top1": None, "top2": None})
    if accepted["top1"]["global_track_uid"] != "u0" or rejected["top1"] is not None:
        raise R3Failure("R2 gate mode synthetic conversion failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_TEXT_POOL_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R2_TEXT_POOL_SYNTHETIC_SMOKE_PASSED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "accepted_path_conversion": True,
        "rejected_path_is_empty": True,
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH),
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("R2 text-pool audit/smoke required before freeze")
    runner_sha = sha256_file(Path(__file__))
    test_sha = sha256_file(TEST_PATH)
    for receipt, status in ((load_json(audit_path), "A_DOMAIN_R2_TEXT_POOL_INPUTS_VERIFIED"), (load_json(smoke_path), "A_DOMAIN_R2_TEXT_POOL_SYNTHETIC_SMOKE_PASSED")):
        if receipt.get("status") != status or receipt.get("protocol_sha256") != spec_sha or receipt.get("runner_sha256") != runner_sha or receipt.get("test_sha256") != test_sha:
            raise R3Failure("R2 text-pool pre-freeze receipt drift")
    values = _load_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_TEXT_POOL_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R2_TEXT_POOL_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "runner_sha256": runner_sha,
        "test_sha256": test_sha,
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "input_evidence": values["evidence"],
        "candidate_matrix": spec["candidate_matrix"],
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    path = _out(spec, "freeze_receipt")
    if not path.is_file():
        raise R3Failure("freeze R2 text pool before run")
    receipt = load_json(path)
    if receipt.get("protocol_sha256") != spec_sha or receipt.get("runner_sha256") != sha256_file(Path(__file__)) or receipt.get("test_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("R2 text-pool freeze/code/test drift")
    return receipt


def _prediction_paths(spec: Mapping[str, Any], candidate: str) -> tuple[Path, Path]:
    root = _root(spec) / str(spec["outputs"]["fixed_prediction_root"]) / candidate
    return root / "predictions_sealed.jsonl", root / "prediction_seal_receipt.json"


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    values = _load_inputs(spec)
    fixed = _fixed_candidates(spec)
    hypotheses: list[dict[str, Any]] = []
    predictions: dict[str, list[dict[str, str]]] = {candidate: [] for candidate in fixed}
    stats = {f"{gate}/{pool}": Counter() for gate in spec["gate_candidates"] for pool in POOLS}
    started = time.perf_counter()
    for paired, clean in zip(values["paired"], values["clean"], strict=True):
        row_id = str(paired["row_id"])
        sample_id = str(values["row_to_sample"][row_id])
        row = build_row(spec, row_id, sample_id, clean, values["gates_by_row"][row_id], values["asr_by_uid"])
        hypotheses.append(row)
        for gate in spec["gate_candidates"]:
            for pool in POOLS:
                value = row["gates"][gate]["pools"][pool]
                counter = stats[f"{gate}/{pool}"]
                counter["acoustic_accepted"] += int(row["gates"][gate]["acoustic_accepted"])
                counter["nonempty_fixed"] += int(bool(value["fixed"]["content"]))
                counter["low_overlap_rows"] += int(len(value["representatives"]) >= 2)
                counter["guarded_out"] += len(value["guarded_out"])
                counter["eligible_candidates"] += int(value["eligible_candidate_count"])
        for candidate, (gate, pool) in fixed.items():
            predictions[candidate].append({"row_id": row_id, "content": str(row["gates"][gate]["pools"][pool]["fixed"]["content"])})
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(hypotheses, forbidden)))
    if hits:
        raise R3Failure(f"R2 text hypotheses forbidden fields: {hits}")
    hypothesis_path = _out(spec, "hypothesis_manifest")
    hypothesis_sha = write_jsonl_new(hypothesis_path, hypotheses)
    outputs: dict[str, Any] = {}
    for candidate, rows in predictions.items():
        prediction_path, seal_path = _prediction_paths(spec, candidate)
        prediction_sha = write_jsonl_new(prediction_path, rows)
        seal = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R2_FIXED_PREDICTION_SEAL_RECEIPT",
            "status": "A_DOMAIN_R2_FIXED_PREDICTION_SEALED",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "candidate_id": candidate,
            "created_at": utc_now(),
            "prediction": {"path": str(prediction_path), "sha256": prediction_sha, "rows": len(rows)},
            "hypothesis_manifest_sha256": hypothesis_sha,
            "nonempty_predictions": sum(bool(row["content"]) for row in rows),
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
        }
        seal_sha = write_json_new(seal_path, seal)
        outputs[candidate] = {"prediction": seal["prediction"], "seal_receipt": {"path": str(seal_path), "sha256": seal_sha}, "nonempty_predictions": seal["nonempty_predictions"]}
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_TEXT_POOL_RUN_RECEIPT",
        "status": "A_DOMAIN_R2_TEXT_POOL_COMPLETE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(hypotheses),
        "hypothesis_manifest": {"path": str(hypothesis_path), "sha256": hypothesis_sha, "rows": len(hypotheses)},
        "fixed_candidates": outputs,
        "unlabeled_statistics": {name: dict(value) for name, value in stats.items()},
        "forbidden_field_hits": [],
        "runtime_seconds": time.perf_counter() - started,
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
    _require_frozen(spec, spec_sha)
    values = _load_inputs(spec)
    receipt = load_json(_out(spec, "run_receipt"))
    if receipt.get("status") != "A_DOMAIN_R2_TEXT_POOL_COMPLETE" or receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("R2 text-pool run receipt drift")
    verify_hash(receipt["hypothesis_manifest"]["path"], receipt["hypothesis_manifest"]["sha256"], "R2 text hypotheses")
    hypotheses = read_jsonl(receipt["hypothesis_manifest"]["path"])
    row_ids = [str(row["row_id"]) for row in values["paired"]]
    if [str(row["row_id"]) for row in hypotheses] != row_ids:
        raise R3Failure("R2 text hypothesis order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(hypotheses, forbidden)))
    if hits:
        raise R3Failure(f"R2 text hypothesis forbidden fields: {hits}")
    verified: dict[str, Any] = {}
    for candidate, (gate, pool) in _fixed_candidates(spec).items():
        info = receipt["fixed_candidates"][candidate]
        verify_hash(info["prediction"]["path"], info["prediction"]["sha256"], candidate)
        verify_hash(info["seal_receipt"]["path"], info["seal_receipt"]["sha256"], f"{candidate} seal")
        rows = read_jsonl(info["prediction"]["path"])
        if len(rows) != EXPECTED_ROWS or any(set(row) != {"row_id", "content"} for row in rows):
            raise R3Failure(f"{candidate} prediction schema drift")
        expected = [str(row["gates"][gate]["pools"][pool]["fixed"]["content"]) for row in hypotheses]
        if [str(row["content"]) for row in rows] != expected:
            raise R3Failure(f"{candidate} prediction/hypothesis mismatch")
        verified[candidate] = {"rows": len(rows), "nonempty_predictions": sum(bool(row["content"]) for row in rows), "prediction_sha256": sha256_file(resolve(info["prediction"]["path"]))}
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_TEXT_POOL_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R2_TEXT_POOL_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(hypotheses),
        "fixed_candidates": verified,
        "hypothesis_manifest_sha256": sha256_file(resolve(receipt["hypothesis_manifest"]["path"])),
        "forbidden_field_hits": [],
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "verify_receipt"), result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "run", "verify"))
    parser.add_argument("--config", default=str(DEFAULT_SPEC))
    args = parser.parse_args(argv)
    function = {"audit": audit, "synthetic-smoke": synthetic_smoke, "freeze": freeze, "run": run, "verify": verify}[args.command]
    print(json.dumps(function(args.config), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
