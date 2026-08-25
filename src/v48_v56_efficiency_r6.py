"""Additive R6 repair for V56 cross-execution-domain validation.

R6 preserves every true batch-size-one model call and frozen candidate rule.
It replaces only the invalid comparison between live batch1 predictions and
historical batched caches with a deterministic replay over the exact live
acoustic, trajectory, and ASR artifacts produced by that candidate run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_efficiency_r5 as r5
from . import v56_batch1_worker_r6 as r6_worker


parent = r5.parent
r3 = r5.r4.r3
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_efficiency_r6_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
WORKER_PATH = ROOT / "src/v56_batch1_worker_r6.py"
TEST_PATH = ROOT / "tests/test_v48_v56_efficiency_r6.py"
CONTROLLER_PATH = ROOT / "src/v48_v56_r6_autorun.py"
OUTPUT_ROOT = Path("D:/XH-202615_V43_V56")
R3_ROOT = OUTPUT_ROOT / "successor_v48_v56_r3"
R6_ROOT = OUTPUT_ROOT / "successor_v48_v56_r6"
SOURCE_V56A = R3_ROOT / "efficiency/fresh_test/V56a_skip_equal_qwen"


class R6Failure(RuntimeError):
    pass


def addendum() -> dict[str, Any]:
    return parent.read_json(CONFIG_PATH)


def _verify(path: str | Path, expected: str, label: str) -> str:
    if str(expected).startswith("__"):
        raise R6Failure(f"unfrozen R6 dependency hash: {label}")
    return parent.require_hash(parent.resolve(path), str(expected), label)


def efficiency_root(_: dict[str, Any], split: str) -> Path:
    return R6_ROOT / "efficiency" / str(split)


def efficiency_receipts(cfg: dict[str, Any], split: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for candidate in r6_worker.CANDIDATES:
        path = efficiency_root(cfg, split) / candidate / "efficiency_receipt.json"
        if not path.is_file():
            raise R6Failure(f"R6 true batch1 receipt missing: {split}/{candidate}")
        receipt = parent.read_json(path)
        if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
            raise R6Failure(f"R6 candidate is not sealable: {split}/{candidate}")
        if receipt.get("artifact_type") != "V56_R6_TRUE_BATCH1_SAME_DOMAIN_EFFICIENCY_RECEIPT":
            raise R6Failure(f"R6 receipt type drift: {split}/{candidate}")
        comparison = dict(receipt.get("live_rule_comparison") or {})
        if int(comparison.get("mismatch_count", -1)) != 0 or int(
            comparison.get("trace_mismatch_count", -1)
        ) != 0:
            raise R6Failure(f"R6 live replay mismatch: {split}/{candidate}")
        if int(receipt.get("dataset_a_label_access", -1)) != 0 or int(
            receipt.get("fresh_external_test_role_key_joins", -1)
        ) != 0:
            raise R6Failure(f"R6 receipt was produced after a forbidden join: {split}/{candidate}")
        parent.require_hash(
            Path(str(receipt["prediction"]["path"])),
            str(receipt["prediction"]["sha256"]),
            f"R6 {split} {candidate} prediction",
        )
        parent.require_hash(
            Path(str(receipt["decision_trace"]["path"])),
            str(receipt["decision_trace"]["sha256"]),
            f"R6 {split} {candidate} trace",
        )
        parent.require_hash(WORKER_PATH, str(receipt["worker_sha256"]), "R6 validation worker")
        result[candidate] = receipt
    return result


def consume_actual_v56(
    cfg: dict[str, Any],
    split: str,
    identifiers: Sequence[str],
    predictions: dict[str, list[dict[str, str]]],
    traces: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Consume live predictions after verifying the R6 same-domain replay.

    The historical-cache disagreement is recomputed and must equal the value
    frozen in the R6 receipt.  This prevents the repair from becoming a broad
    bypass for arbitrary prediction drift.
    """

    receipts = efficiency_receipts(cfg, split)
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    for candidate, receipt in receipts.items():
        actual = parent.read_jsonl(Path(str(receipt["prediction"]["path"])))
        actual_trace = parent.read_jsonl(Path(str(receipt["decision_trace"]["path"])))
        if parent.strict_ids(actual, len(identifiers), f"R6 {split} {candidate} prediction") != list(
            identifiers
        ):
            raise R6Failure(f"R6 prediction order mismatch: {split}/{candidate}")
        if parent.strict_ids(actual_trace, len(identifiers), f"R6 {split} {candidate} trace") != list(
            identifiers
        ):
            raise R6Failure(f"R6 trace order mismatch: {split}/{candidate}")
        if any(set(row) != {"row_id", "content"} for row in actual):
            raise R6Failure(f"R6 strict-final schema mismatch: {split}/{candidate}")
        hits = parent.forbidden_hits([*actual, *actual_trace], forbidden)
        if hits:
            raise R6Failure(f"R6 forbidden fields: {split}/{candidate}: {hits}")
        legacy_mismatches = sum(
            actual_row != cached_row
            for actual_row, cached_row in zip(actual, predictions[candidate], strict=True)
        )
        frozen_legacy = int(receipt["legacy_cache_comparison"]["mismatch_count"])
        if legacy_mismatches != frozen_legacy:
            raise R6Failure(
                f"R6 historical-cache mismatch signature drift: {split}/{candidate}: "
                f"{legacy_mismatches} != {frozen_legacy}"
            )
        predictions[candidate] = actual
        traces[candidate] = actual_trace
    return receipts


def activate() -> None:
    r6_worker.activate()
    parent.V56_WORKER_PATH = WORKER_PATH
    parent._efficiency_root = efficiency_root
    parent._efficiency_receipts = efficiency_receipts
    parent._consume_actual_v56 = consume_actual_v56


def audit() -> dict[str, Any]:
    spec = addendum()
    parent_audit = r5.audit()
    checked: dict[str, str] = {}
    for key, label in (
        ("protocol", "R5 protocol"),
        ("runner", "R5 runner"),
        ("worker", "R5 worker"),
        ("controller", "R5 controller"),
        ("tests", "R5 tests"),
        ("freeze_receipt", "R5 freeze receipt"),
    ):
        item = spec["parent_r5"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    for key, label in (
        ("runner", "R6 runner"),
        ("worker", "R6 worker"),
        ("controller", "R6 controller"),
        ("tests", "R6 tests"),
    ):
        item = spec["implementation"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    observed = spec["observed_failure"]
    for key, label in (
        ("efficiency_receipt", "R5 V56a mismatch receipt"),
        ("prediction", "R5 V56a sealed actual prediction"),
        ("decision_trace", "R5 V56a sealed actual trace"),
        ("controller_no_go", "R5 controller NO_GO receipt"),
    ):
        item = observed[key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    source = parent.read_json(parent.resolve(observed["efficiency_receipt"]["path"]))
    if source.get("status") != "ACTUAL_OUTPUT_RULE_MISMATCH_NO_GO" or int(
        source.get("rule_comparison", {}).get("mismatch_count", -1)
    ) != int(observed["legacy_cache_mismatch_rows"]):
        raise R6Failure("R5 V56a failure signature drift")
    if int(source.get("dataset_a_label_access", -1)) != 0 or int(
        source.get("fresh_external_test_role_key_joins", -1)
    ) != 0:
        raise R6Failure("R6 was not registered before role/label join")
    role_join = parent.external_root(r3.config()) / "fresh_test/EXTERNAL_ROLE_KEY_JOIN_RECEIPT.json"
    label_join = parent.output_root(r3.config()) / "dataset_a_evaluation/DATASET_A_LABEL_JOIN_STARTED_RECEIPT.json"
    if role_join.exists() or label_join.exists():
        raise R6Failure("role key or Dataset A label transaction already started before R6")
    protected = parent.master_protected_hashes(parent.master_config())
    if protected != spec["protected_files"]:
        raise R6Failure("protected-file hash drift before R6")
    return {
        "status": "R6_CROSS_DOMAIN_COMPARATOR_REPAIR_AUDIT_PASS",
        "checked_hashes": checked,
        "parent_audit": parent_audit["status"],
        "legacy_cache_mismatch_rows": int(observed["legacy_cache_mismatch_rows"]),
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "protected_files": protected,
    }


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit(), ensure_ascii=False, indent=2))


def stage_freeze(_: argparse.Namespace) -> None:
    value = audit()
    spec = addendum()
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R6_SAME_DOMAIN_COMPARATOR_FREEZE_RECEIPT",
        "status": "R6_SAME_DOMAIN_REPLAY_FROZEN_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": parent.utc_now(),
        "protocol": {"path": str(CONFIG_PATH), "sha256": parent.sha256_file(CONFIG_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": parent.sha256_file(RUNNER_PATH)},
        "worker": {"path": str(WORKER_PATH), "sha256": parent.sha256_file(WORKER_PATH)},
        "controller": {"path": str(CONTROLLER_PATH), "sha256": parent.sha256_file(CONTROLLER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": parent.sha256_file(TEST_PATH)},
        "repair_scope": spec["repair"],
        "source_v56a_prediction_remains_immutable": True,
        "candidate_actions_unchanged": True,
        "model_calls_unchanged": True,
        "batch_size": 1,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "protected_files": value["protected_files"],
        "git": parent.git_state(),
    }
    path = R6_ROOT / "R6_COMPARATOR_FREEZE_RECEIPT.json"
    parent.write_or_verify_json(
        path,
        receipt,
        stable_keys=(
            "status",
            "protocol",
            "runner",
            "worker",
            "controller",
            "tests",
            "repair_scope",
            "source_v56a_prediction_remains_immutable",
            "candidate_actions_unchanged",
            "model_calls_unchanged",
            "batch_size",
            "dataset_a_label_access",
            "fresh_external_test_role_key_joins",
            "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "receipt": str(path)}, ensure_ascii=False))


def stage_takeover(_: argparse.Namespace) -> None:
    activate()
    freeze_path = R6_ROOT / "R6_COMPARATOR_FREEZE_RECEIPT.json"
    if not freeze_path.is_file():
        raise R6Failure("freeze R6 before validating the immutable R5 attempt")
    cfg = r3.config()
    destination = efficiency_root(cfg, "fresh_test") / "V56a_skip_equal_qwen"
    promoted = r6_worker.promote_attempt(
        cfg, "fresh_test", "V56a_skip_equal_qwen", SOURCE_V56A, destination
    )
    expected = int(addendum()["observed_failure"]["legacy_cache_mismatch_rows"])
    if int(promoted["legacy_cache_comparison"]["mismatch_count"]) != expected:
        raise R6Failure("R6 promoted V56a legacy mismatch count drift")
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R5_CROSS_DOMAIN_NO_GO_R6_TAKEOVER_RECEIPT",
        "status": "R5_CROSS_DOMAIN_COMPARATOR_NO_GO_R6_SAME_DOMAIN_REPLAY_PASS",
        "created_at": parent.utc_now(),
        "source_attempt": {
            "path": str(SOURCE_V56A),
            "efficiency_receipt_sha256": parent.sha256_file(SOURCE_V56A / "efficiency_receipt.json"),
            "prediction_sha256": parent.sha256_file(SOURCE_V56A / "predictions_actual_sealed.jsonl"),
            "decision_trace_sha256": parent.sha256_file(SOURCE_V56A / "decision_trace_actual_sealed.jsonl"),
            "legacy_cache_mismatch_rows": expected,
        },
        "r6_promoted_receipt": {
            "path": str(destination / "efficiency_receipt.json"),
            "sha256": parent.sha256_file(destination / "efficiency_receipt.json"),
            "live_rule_mismatch_rows": 0,
            "live_trace_mismatch_rows": 0,
        },
        "discarded_prediction_rows": 0,
        "rerun_model_calls": 0,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "r6_freeze_receipt_sha256": parent.sha256_file(freeze_path),
        "protected_files": parent.master_protected_hashes(parent.master_config()),
    }
    path = R6_ROOT / "R5_CROSS_DOMAIN_COMPARATOR_NO_GO_R6_TAKEOVER_RECEIPT.json"
    parent.write_or_verify_json(
        path,
        receipt,
        stable_keys=(
            "status",
            "source_attempt",
            "r6_promoted_receipt",
            "discarded_prediction_rows",
            "rerun_model_calls",
            "fresh_external_test_role_key_joins",
            "dataset_a_label_access",
            "r6_freeze_receipt_sha256",
            "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "legacy_mismatches": expected}))


def stage_benchmark_efficiency(args: argparse.Namespace) -> None:
    activate()
    cfg = r3.config()
    parent._require_frozen_runner(cfg)
    split = str(args.split)
    parent._v56_baseline(cfg)
    takeover = R6_ROOT / "R5_CROSS_DOMAIN_COMPARATOR_NO_GO_R6_TAKEOVER_RECEIPT.json"
    if not takeover.is_file():
        raise R6Failure("R6 takeover receipt missing")
    root = efficiency_root(cfg, split)
    root.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    with parent.writer_lock(root, "BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock", f"benchmark-efficiency-r6-{split}"):
        for candidate in r6_worker.CANDIDATES:
            destination = root / candidate
            receipt_path = destination / "efficiency_receipt.json"
            if not receipt_path.is_file():
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(ROOT) + (
                    os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
                )
                command = [
                    sys.executable,
                    "-m",
                    "src.v56_batch1_worker_r6",
                    "--split",
                    split,
                    "--candidate",
                    candidate,
                    "--output",
                    str(destination),
                ]
                print(f"V56 R6 true batch1 start {split} {candidate}", flush=True)
                result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
                if result.returncode != 0:
                    raise R6Failure(f"R6 V56 worker failed: {split}/{candidate}, exit={result.returncode}")
            completed[candidate] = efficiency_receipts(cfg, split)[candidate]
        aggregate = {
            "schema_version": 1,
            "artifact_type": "V56_R6_TRUE_BATCH1_BENCHMARK_STAGE_RECEIPT",
            "status": "ALL_FOUR_V56_R6_TRUE_BATCH1_CANDIDATES_COMPLETE",
            "created_at": parent.utc_now(),
            "split": split,
            "batch_size": 1,
            "independent_process_per_new_candidate": True,
            "fresh_v56a_reuses_immutable_r5_true_batch1_execution": split == "fresh_test",
            "candidates": {
                candidate: {
                    "receipt_path": str(root / candidate / "efficiency_receipt.json"),
                    "receipt_sha256": parent.sha256_file(root / candidate / "efficiency_receipt.json"),
                    "prediction_sha256": receipt["prediction"]["sha256"],
                    "runtime": receipt["runtime"],
                    "legacy_cache_mismatches": receipt["legacy_cache_comparison"]["mismatch_count"],
                }
                for candidate, receipt in completed.items()
            },
            "dataset_a_label_access": 0,
            "fresh_external_test_role_key_joins": 0,
            "r6_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "r6_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "r6_worker_sha256": parent.sha256_file(WORKER_PATH),
            "r6_takeover_receipt_sha256": parent.sha256_file(takeover),
            "protected_files": parent.master_protected_hashes(parent.master_config()),
            "git": parent.git_state(),
        }
        aggregate_path = root / "BENCHMARK_EFFICIENCY_RECEIPT.json"
        parent.write_or_verify_json(
            aggregate_path,
            aggregate,
            stable_keys=(
                "status",
                "split",
                "batch_size",
                "independent_process_per_new_candidate",
                "fresh_v56a_reuses_immutable_r5_true_batch1_execution",
                "candidates",
                "dataset_a_label_access",
                "fresh_external_test_role_key_joins",
                "r6_protocol_sha256",
                "r6_runner_sha256",
                "r6_worker_sha256",
                "r6_takeover_receipt_sha256",
                "protected_files",
            ),
        )
    print(json.dumps({"status": aggregate["status"], "split": split, "candidates": len(completed)}))


def _parent_stage(handler: Any, args: argparse.Namespace) -> None:
    activate()
    handler(args)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in (
        "audit",
        "freeze",
        "takeover",
        "seal-external",
        "evaluate-external",
        "seal-a",
        "verify-all",
        "evaluate-a",
    ):
        stages.add_parser(name)
    efficiency = stages.add_parser("benchmark-efficiency")
    efficiency.add_argument("--split", required=True, choices=("fresh_test", "a"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "freeze": stage_freeze,
        "takeover": stage_takeover,
        "benchmark-efficiency": stage_benchmark_efficiency,
        "seal-external": lambda value: _parent_stage(parent.stage_seal_external, value),
        "evaluate-external": lambda value: _parent_stage(parent.stage_evaluate_external, value),
        "seal-a": lambda value: _parent_stage(parent.stage_seal_a, value),
        "verify-all": lambda value: _parent_stage(parent.stage_verify_all, value),
        "evaluate-a": lambda value: _parent_stage(parent.stage_evaluate_a, value),
    }
    handlers[str(args.stage)](args)


if __name__ == "__main__":
    main()
