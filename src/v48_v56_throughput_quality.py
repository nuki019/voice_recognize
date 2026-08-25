"""Additive throughput-quality completion route for XH-202615 V48-V56.

This runner does not rename any registered candidate and never overwrites the
completed or partial true-batch1 evidence.  It seals the already frozen,
label-free batched-cache rule outputs so the one-time external role join and
Dataset-A evaluation can complete without repeating the common acoustic stack
for every V56 efficiency variant.  These V56 quality outputs are explicitly
not represented as true-batch1 efficiency evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_efficiency_r7 as r7


parent = r7.parent
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/v48_v56_throughput_quality_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v48_v56_throughput_quality.py"
OUTPUT_ROOT = Path("D:/XH-202615_V43_V56")
AMENDMENT_ROOT = OUTPUT_ROOT / "throughput_quality_amendment"
FREEZE_PATH = AMENDMENT_ROOT / "THROUGHPUT_QUALITY_FREEZE_RECEIPT.json"
TAKEOVER_PATH = AMENDMENT_ROOT / "R7_BATCH1_REPETITION_STOPPED_THROUGHPUT_TAKEOVER_RECEIPT.json"
EXTERNAL_SEAL_PATH = AMENDMENT_ROOT / "THROUGHPUT_EXTERNAL_SEAL_AMENDMENT_RECEIPT.json"
EXTERNAL_EVAL_PATH = AMENDMENT_ROOT / "THROUGHPUT_EXTERNAL_EVALUATION_AMENDMENT_RECEIPT.json"
A_SEAL_PATH = AMENDMENT_ROOT / "THROUGHPUT_A_SEAL_AMENDMENT_RECEIPT.json"
TOTAL_AMENDMENT_PATH = AMENDMENT_ROOT / "THROUGHPUT_TOTAL_EVALUATION_AMENDMENT_RECEIPT.json"
V56_CANDIDATES = (
    "V56a_skip_equal_qwen",
    "V56b_skip_track_asr_after_reject",
    "V56c_skip_separation_when_stable",
    "V56d_conflict_only_expensive_path",
)


class ThroughputQualityFailure(RuntimeError):
    pass


def protocol() -> dict[str, Any]:
    return parent.read_json(PROTOCOL_PATH)


def activate() -> None:
    r7.activate()


def cfg() -> dict[str, Any]:
    activate()
    return r7.r3.config()


def _verify_item(item: dict[str, Any], label: str) -> str:
    return parent.require_hash(parent.resolve(str(item["path"])), str(item["sha256"]), label)


def _join_paths(config: dict[str, Any]) -> tuple[Path, Path]:
    role_join = parent.external_root(config) / "fresh_test/EXTERNAL_ROLE_KEY_JOIN_RECEIPT.json"
    label_join = parent.output_root(config) / "dataset_a_evaluation/DATASET_A_LABEL_JOIN_STARTED_RECEIPT.json"
    return role_join, label_join


def _assert_no_join(config: dict[str, Any], *, external_role: bool = True, dataset_a: bool = True) -> None:
    role_join, label_join = _join_paths(config)
    if external_role and role_join.exists():
        raise ThroughputQualityFailure("fresh role key was joined before throughput external seal")
    if dataset_a and label_join.exists():
        raise ThroughputQualityFailure("Dataset A labels were joined before all throughput predictions were sealed")


def _build(config: dict[str, Any], split: str) -> tuple[list[str], dict[str, list[dict[str, str]]], dict[str, list[dict[str, Any]]]]:
    parent._require_frozen_runner(config)
    baseline = parent._v56_baseline(config)
    identifiers, predictions, traces = parent.build_candidate_outputs(config, split, baseline)
    expected = int(config["fresh_external_test"]["rows"]) if split == "fresh_test" else int(parent.master_config()["expected_rows"])
    if len(identifiers) != expected or len(set(identifiers)) != expected:
        raise ThroughputQualityFailure(f"{split} identifier contract drift")
    if not set(V56_CANDIDATES).issubset(predictions) or set(predictions) != set(traces):
        raise ThroughputQualityFailure(f"{split} candidate registry drift")
    forbidden = {str(item).lower() for item in config["forbidden_prediction_fields"]}
    for candidate in predictions:
        rows = predictions[candidate]
        decision_rows = traces[candidate]
        if [str(row.get("row_id") or "") for row in rows] != identifiers:
            raise ThroughputQualityFailure(f"{split}/{candidate} prediction order drift")
        if [str(row.get("row_id") or "") for row in decision_rows] != identifiers:
            raise ThroughputQualityFailure(f"{split}/{candidate} trace order drift")
        if any(set(row) != {"row_id", "content"} for row in rows):
            raise ThroughputQualityFailure(f"{split}/{candidate} strict prediction schema drift")
        hits = parent.forbidden_hits([*rows, *decision_rows], forbidden)
        if hits:
            raise ThroughputQualityFailure(f"{split}/{candidate} forbidden fields: {hits}")
    return identifiers, predictions, traces


def audit() -> dict[str, Any]:
    config = cfg()
    _assert_no_join(config)
    spec = protocol()
    checked = {
        "parent_r7_protocol": _verify_item(spec["parent_r7"]["protocol"], "throughput parent R7 protocol"),
        "parent_r7_runner": _verify_item(spec["parent_r7"]["runner"], "throughput parent R7 runner"),
        "parent_r7_freeze": _verify_item(spec["parent_r7"]["freeze_receipt"], "throughput parent R7 freeze"),
        "v56a_batch1_receipt": _verify_item(spec["preserved_evidence"]["v56a_true_batch1_receipt"], "preserved V56a batch1 receipt"),
        "v56b_partial_checkpoint": _verify_item(spec["preserved_evidence"]["v56b_durable_campp_checkpoint"], "preserved V56b checkpoint"),
        "interrupted_lock_archive": _verify_item(spec["preserved_evidence"]["interrupted_writer_lock_archive"], "archived R7 writer lock"),
    }
    partial = parent.read_jsonl(parent.resolve(spec["preserved_evidence"]["v56b_durable_campp_checkpoint"]["path"]))
    expected_partial = int(spec["preserved_evidence"]["v56b_durable_campp_checkpoint"]["rows"])
    if len(partial) != expected_partial or len({str(row.get("row_id") or "") for row in partial}) != expected_partial:
        raise ThroughputQualityFailure("V56b durable checkpoint row contract drift")
    protected = parent.master_protected_hashes(parent.master_config())
    if protected != spec["protected_files"]:
        raise ThroughputQualityFailure("protected-file hash drift")
    external = _build(config, "fresh_test")
    dataset_a = _build(config, "a")
    return {
        "status": "THROUGHPUT_QUALITY_PREJOIN_AUDIT_PASS",
        "checked_hashes": checked,
        "fresh_test_rows": len(external[0]),
        "dataset_a_rows": len(dataset_a[0]),
        "candidate_count": len(external[1]),
        "v56_candidates": list(V56_CANDIDATES),
        "v56b_durable_batch1_checkpoint_rows": expected_partial,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "protected_files": protected,
    }


def _write_or_verify(path: Path, payload: dict[str, Any], stable_keys: Sequence[str]) -> str:
    return parent.write_or_verify_json(path, payload, stable_keys=tuple(stable_keys))


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit(), ensure_ascii=False, indent=2))


def stage_freeze(_: argparse.Namespace) -> None:
    value = audit()
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_THROUGHPUT_QUALITY_FREEZE_RECEIPT",
        "status": "THROUGHPUT_QUALITY_ROUTE_FROZEN_BEFORE_FRESH_ROLE_OR_DATASET_A_LABEL_JOIN",
        "created_at": parent.utc_now(),
        "protocol": {"path": str(PROTOCOL_PATH), "sha256": parent.sha256_file(PROTOCOL_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": parent.sha256_file(RUNNER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": parent.sha256_file(TEST_PATH)},
        "candidate_names_unchanged": True,
        "quality_prediction_domain": protocol()["execution_contract"]["quality_prediction_domain"],
        "true_batch1_efficiency_claims": ["fresh_test/V56a_skip_equal_qwen"],
        "v56b_partial_checkpoint_rows": value["v56b_durable_batch1_checkpoint_rows"],
        "final_submission_candidate_requires_true_batch1_retest": True,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "protected_files": value["protected_files"],
        "git": parent.git_state(),
    }
    _write_or_verify(
        FREEZE_PATH,
        receipt,
        (
            "status", "protocol", "runner", "tests", "candidate_names_unchanged",
            "quality_prediction_domain", "true_batch1_efficiency_claims",
            "v56b_partial_checkpoint_rows", "final_submission_candidate_requires_true_batch1_retest",
            "fresh_external_test_role_key_joins", "dataset_a_label_access", "protected_files",
        ),
    )
    takeover = {
        "schema_version": 1,
        "artifact_type": "V56_R7_BATCH1_REPETITION_STOPPED_THROUGHPUT_TAKEOVER_RECEIPT",
        "status": "R7_STOPPED_AT_DURABLE_CHECKPOINT_NO_PREDICTION_OR_LABEL_EVIDENCE_DISCARDED",
        "created_at": parent.utc_now(),
        "reason": protocol()["reason_for_takeover"],
        "completed_true_batch1_candidates": ["V56a_skip_equal_qwen"],
        "partial_true_batch1_candidate": "V56b_skip_track_asr_after_reject",
        "partial_checkpoint": protocol()["preserved_evidence"]["v56b_durable_campp_checkpoint"],
        "unrun_true_batch1_candidates": ["V56c_skip_separation_when_stable", "V56d_conflict_only_expensive_path"],
        "candidate_predictions_discarded": 0,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "freeze_receipt_sha256": parent.sha256_file(FREEZE_PATH),
        "protected_files": value["protected_files"],
    }
    _write_or_verify(
        TAKEOVER_PATH,
        takeover,
        (
            "status", "reason", "completed_true_batch1_candidates", "partial_true_batch1_candidate",
            "partial_checkpoint", "unrun_true_batch1_candidates", "candidate_predictions_discarded",
            "fresh_external_test_role_key_joins", "dataset_a_label_access", "freeze_receipt_sha256",
            "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "receipt": str(FREEZE_PATH)}, ensure_ascii=False))


def _require_freeze() -> dict[str, Any]:
    if not FREEZE_PATH.is_file():
        raise ThroughputQualityFailure("freeze throughput-quality route first")
    receipt = parent.read_json(FREEZE_PATH)
    parent.require_hash(PROTOCOL_PATH, str(receipt["protocol"]["sha256"]), "throughput protocol freeze")
    parent.require_hash(RUNNER_PATH, str(receipt["runner"]["sha256"]), "throughput runner freeze")
    parent.require_hash(TEST_PATH, str(receipt["tests"]["sha256"]), "throughput tests freeze")
    return receipt


def stage_seal_external(_: argparse.Namespace) -> None:
    freeze = _require_freeze()
    config = cfg()
    _assert_no_join(config)
    identifiers, predictions, traces = _build(config, "fresh_test")
    bundle = parent._seal_external_bundle(config, "fresh_test", identifiers, predictions, traces)
    bundle_path = parent.external_root(config) / "fresh_test/candidate_bundle/prediction_seal_receipt.json"
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_THROUGHPUT_EXTERNAL_SEAL_AMENDMENT_RECEIPT",
        "status": "ALL_EXTERNAL_QUALITY_PREDICTIONS_SEALED_FROM_FROZEN_BATCHED_CACHES_BEFORE_ROLE_JOIN",
        "created_at": parent.utc_now(),
        "rows": len(identifiers),
        "candidates": len(predictions),
        "v56_candidates": list(V56_CANDIDATES),
        "quality_prediction_domain": protocol()["execution_contract"]["quality_prediction_domain"],
        "parent_bundle_receipt": {"path": str(bundle_path), "sha256": parent.sha256_file(bundle_path)},
        "prediction_sha256": bundle["prediction"]["sha256"],
        "true_batch1_efficiency_status": {
            "V56a_skip_equal_qwen": "COMPLETE_SEPARATE_EVIDENCE_NOT_SUBSTITUTED_IN_BATCHED_QUALITY_BUNDLE",
            "V56b_skip_track_asr_after_reject": "PARTIAL_CHECKPOINT_ONLY",
            "V56c_skip_separation_when_stable": "UNRUN",
            "V56d_conflict_only_expensive_path": "UNRUN"
        },
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "freeze_receipt_sha256": parent.sha256_file(FREEZE_PATH),
        "protected_files": freeze["protected_files"],
    }
    _write_or_verify(
        EXTERNAL_SEAL_PATH,
        receipt,
        (
            "status", "rows", "candidates", "v56_candidates", "quality_prediction_domain",
            "parent_bundle_receipt", "prediction_sha256", "true_batch1_efficiency_status",
            "fresh_external_test_role_key_joins", "dataset_a_label_access", "freeze_receipt_sha256",
            "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "rows": len(identifiers), "candidates": len(predictions)}, ensure_ascii=False))


def stage_evaluate_external(args: argparse.Namespace) -> None:
    _require_freeze()
    config = cfg()
    if not EXTERNAL_SEAL_PATH.is_file():
        raise ThroughputQualityFailure("seal throughput external predictions before role-key evaluation")
    original = parent._efficiency_receipts
    parent._efficiency_receipts = lambda _cfg, _split: {}
    try:
        parent.stage_evaluate_external(args)
    finally:
        parent._efficiency_receipts = original
    evaluation_path = parent.external_root(config) / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    evaluation = parent.read_json(evaluation_path)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_THROUGHPUT_EXTERNAL_EVALUATION_AMENDMENT_RECEIPT",
        "status": "FRESH_EXTERNAL_TEST_EVALUATED_ONCE_FOR_BATCHED_QUALITY_PREDICTIONS",
        "created_at": parent.utc_now(),
        "evaluation": {"path": str(evaluation_path), "sha256": parent.sha256_file(evaluation_path)},
        "candidates": len(evaluation["candidates"]),
        "v56_efficiency_selection_status": "DEFERRED_UNTIL_FINAL_SUBMISSION_CANDIDATE_TRUE_BATCH1_RETEST",
        "fresh_external_test_role_key_joins": 1,
        "dataset_a_label_access": 0,
        "external_seal_amendment_sha256": parent.sha256_file(EXTERNAL_SEAL_PATH),
    }
    _write_or_verify(
        EXTERNAL_EVAL_PATH,
        receipt,
        (
            "status", "evaluation", "candidates", "v56_efficiency_selection_status",
            "fresh_external_test_role_key_joins", "dataset_a_label_access", "external_seal_amendment_sha256",
        ),
    )


def stage_seal_a(_: argparse.Namespace) -> None:
    freeze = _require_freeze()
    config = cfg()
    _, label_join = _join_paths(config)
    if label_join.exists():
        raise ThroughputQualityFailure("Dataset A labels were already joined before throughput A seal")
    external_eval = parent.external_root(config) / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    if not external_eval.is_file() or not EXTERNAL_EVAL_PATH.is_file():
        raise ThroughputQualityFailure("complete one-time fresh external evaluation before Dataset A seal")
    identifiers, predictions, traces = _build(config, "a")
    master = parent.master_config()
    manifest_path = parent.resolve(config["master_campaign"]["clean_manifest"])
    seals: dict[str, Any] = {}
    with parent.writer_lock(parent.output_root(config), "A_CANDIDATE_SEAL_ACTIVE_WRITER.lock", "throughput-seal-a-candidates"):
        seals["V45b_family_external_weight"] = parent._seal_v45b(config, identifiers)
        shared_runtime = {
            "throughput_quality_protocol_sha256": parent.sha256_file(PROTOCOL_PATH),
            "throughput_quality_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "throughput_quality_freeze_receipt_sha256": parent.sha256_file(FREEZE_PATH),
            "quality_prediction_domain": protocol()["execution_contract"]["quality_prediction_domain"],
            "shared_frozen_label_free_caches": True,
            "external_evaluation_receipt_sha256": parent.sha256_file(external_eval),
            "a_feature_track_receipt_sha256": parent.sha256_file(parent.a_root(config) / "derived/FEATURE_AND_TRACK_RECEIPT.json"),
            "v56_baseline": parent._v56_baseline(config),
            "dataset_a_labels_read": False,
        }
        for candidate in predictions:
            runtime = dict(shared_runtime)
            runtime["candidate"] = candidate
            if candidate.startswith("V56"):
                runtime["true_batch1_efficiency_receipt_for_this_a_prediction"] = False
                runtime["submission_eligibility"] = "REQUIRES_FINAL_CANDIDATE_TRUE_BATCH1_RETEST"
            seals[candidate] = parent.seal_candidate(
                master, candidate, manifest_path, predictions[candidate], traces[candidate], runtime
            )
        blocks = {
            "V53b_variable_K_tracker": (
                "BLOCKED_NO_K3_BACKEND",
                "Frozen MossFormer2 backend exposes exactly two tracks; K=3 is required by the pre-registered variable-K contract.",
            ),
            "V53c_recursive_third_track": (
                "BLOCKED_NO_FROZEN_RECURSIVE_RESIDUAL_BACKEND",
                "No externally frozen recursive residual separator with independent third-track validation exists.",
            ),
            "V53d_true_three_speaker_backend": (
                "UNRUN_NO_NATIVE_THREE_SPEAKER_BACKEND",
                "No native three-speaker backend, model receipt, or external identity gate is available.",
            ),
        }
        block_receipts = {
            candidate: parent._write_block_receipt(config, candidate, status, reason)
            for candidate, (status, reason) in blocks.items()
        }
        campaign_receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_DATASET_A_THROUGHPUT_QUALITY_PREDICTION_SEAL_RECEIPT",
            "status": "ALL_RUNNABLE_V48_V56_A_QUALITY_PREDICTIONS_SEALED_AND_REMAINDER_BLOCKED_BEFORE_A_LABEL_JOIN",
            "created_at": parent.utc_now(),
            "rows": len(identifiers),
            "sealed_candidates": {
                candidate: {
                    "status": receipt["status"],
                    "prediction_sha256": receipt["prediction"]["sha256"],
                    "trace_sha256": receipt["decision_trace"]["sha256"],
                }
                for candidate, receipt in seals.items()
            },
            "blocked_candidates": {candidate: receipt["status"] for candidate, receipt in block_receipts.items()},
            "quality_prediction_domain": protocol()["execution_contract"]["quality_prediction_domain"],
            "dataset_a_label_joins": 0,
            "external_role_key_joins": 1,
            "protected_files": parent.master_protected_hashes(master),
            "throughput_quality_protocol_sha256": parent.sha256_file(PROTOCOL_PATH),
            "throughput_quality_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "git": parent.git_state(),
        }
        campaign_path = parent.output_root(config) / "V48_V56_A_PREDICTION_SEAL_RECEIPT.json"
        _write_or_verify(
            campaign_path,
            campaign_receipt,
            (
                "status", "rows", "sealed_candidates", "blocked_candidates", "quality_prediction_domain",
                "protected_files", "throughput_quality_protocol_sha256", "throughput_quality_runner_sha256",
            ),
        )
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_THROUGHPUT_A_SEAL_AMENDMENT_RECEIPT",
        "status": "DATASET_A_BATCHED_QUALITY_PREDICTIONS_SEALED_BEFORE_SINGLE_LABEL_JOIN",
        "created_at": parent.utc_now(),
        "rows": len(identifiers),
        "sealed_candidates": len(seals),
        "blocked_candidates": len(block_receipts),
        "v56_candidates": list(V56_CANDIDATES),
        "dataset_a_label_joins": 0,
        "external_role_key_joins": 1,
        "campaign_seal_receipt_sha256": parent.sha256_file(parent.output_root(config) / "V48_V56_A_PREDICTION_SEAL_RECEIPT.json"),
        "freeze_receipt_sha256": parent.sha256_file(FREEZE_PATH),
        "protected_files": freeze["protected_files"],
    }
    _write_or_verify(
        A_SEAL_PATH,
        receipt,
        (
            "status", "rows", "sealed_candidates", "blocked_candidates", "v56_candidates",
            "dataset_a_label_joins", "external_role_key_joins", "campaign_seal_receipt_sha256",
            "freeze_receipt_sha256", "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "sealed": len(seals), "blocked": len(block_receipts)}, ensure_ascii=False))


def stage_verify_all(args: argparse.Namespace) -> None:
    _require_freeze()
    if not A_SEAL_PATH.is_file():
        raise ThroughputQualityFailure("seal Dataset A throughput predictions before verify-all")
    parent.stage_verify_all(args)


def stage_evaluate_a(args: argparse.Namespace) -> None:
    _require_freeze()
    if not A_SEAL_PATH.is_file():
        raise ThroughputQualityFailure("seal Dataset A throughput predictions before evaluation")
    original_lineage = parent._lineage_class

    def throughput_lineage(candidate: str) -> str:
        if candidate in V56_CANDIDATES:
            return "external_frozen_clean_throughput_batch_quality_diagnostic_requires_batch1_efficiency_retest"
        return original_lineage(candidate)

    parent._lineage_class = throughput_lineage
    try:
        parent.stage_evaluate_a(args)
    finally:
        parent._lineage_class = original_lineage
    total_path = OUTPUT_ROOT / "V43_V56_TOTAL_EVALUATION_RECEIPT.json"
    total = parent.read_json(total_path)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43_V56_THROUGHPUT_TOTAL_EVALUATION_AMENDMENT_RECEIPT",
        "status": "ALL_REGISTERED_CER_RR_AVAILABLE_WITH_V56_THROUGHPUT_EXECUTION_DISCLOSED",
        "created_at": parent.utc_now(),
        "total_evaluation": {"path": str(total_path), "sha256": parent.sha256_file(total_path)},
        "evaluated_candidates": len(total["candidates"]),
        "blocked_candidates": len(total["blocked_candidates"]),
        "v56_quality_execution_domain": protocol()["execution_contract"]["quality_prediction_domain"],
        "v56_true_batch1_submission_status": "ONLY_V56A_FRESH_TEST_COMPLETE; FINAL_SELECTED_CANDIDATE_MUST_BE_RETESTED",
        "dataset_a_label_join_count": 1,
        "fresh_external_test_role_key_joins": 1,
        "protected_files": parent.master_protected_hashes(parent.master_config()),
    }
    _write_or_verify(
        TOTAL_AMENDMENT_PATH,
        receipt,
        (
            "status", "total_evaluation", "evaluated_candidates", "blocked_candidates",
            "v56_quality_execution_domain", "v56_true_batch1_submission_status",
            "dataset_a_label_join_count", "fresh_external_test_role_key_joins", "protected_files",
        ),
    )


def stage_run(args: argparse.Namespace) -> None:
    config = cfg()
    if not FREEZE_PATH.is_file():
        stage_freeze(args)
    if not EXTERNAL_SEAL_PATH.is_file():
        stage_seal_external(args)
    external_evaluation = parent.external_root(config) / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    if not external_evaluation.is_file():
        stage_evaluate_external(args)
    if not A_SEAL_PATH.is_file():
        stage_seal_a(args)
    stage_verify_all(args)
    stage_evaluate_a(args)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("audit", "freeze", "seal-external", "evaluate-external", "seal-a", "verify-all", "evaluate-a", "run"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "freeze": stage_freeze,
        "seal-external": stage_seal_external,
        "evaluate-external": stage_evaluate_external,
        "seal-a": stage_seal_a,
        "verify-all": stage_verify_all,
        "evaluate-a": stage_evaluate_a,
        "run": stage_run,
    }
    handlers[args.stage](args)


if __name__ == "__main__":
    main()
