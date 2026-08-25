"""Additive R7 orchestration repair for the frozen R6 V56 validator.

R6 correctly validates one candidate but its benchmark loop calls the
all-candidate receipt validator after the first item.  R7 changes only that
loop: validate each current receipt independently, then validate all four
after the loop.  R6's worker, batch size, model calls, predictions, and
same-domain comparison remain immutable.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_efficiency_r6 as r6


parent = r6.parent
r3 = r6.r3
r6_worker = r6.r6_worker
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_efficiency_r7_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v48_v56_efficiency_r7.py"
CONTROLLER_PATH = ROOT / "src/v48_v56_r7_autorun.py"
WORKER_PATH = r6.WORKER_PATH
OUTPUT_ROOT = r6.OUTPUT_ROOT
R3_ROOT = r6.R3_ROOT
R6_ROOT = r6.R6_ROOT
R7_ROOT = OUTPUT_ROOT / "successor_v48_v56_r7"


class R7Failure(RuntimeError):
    pass


def addendum() -> dict[str, Any]:
    return parent.read_json(CONFIG_PATH)


def _verify(path: str | Path, expected: str, label: str) -> str:
    if str(expected).startswith("__"):
        raise R7Failure(f"unfrozen R7 dependency hash: {label}")
    return parent.require_hash(parent.resolve(path), str(expected), label)


def activate() -> None:
    r6.activate()


def one_receipt(cfg: dict[str, Any], split: str, candidate: str) -> dict[str, Any]:
    """Validate one R6 receipt without requiring future loop items."""

    path = r6.efficiency_root(cfg, split) / candidate / "efficiency_receipt.json"
    if not path.is_file():
        raise R7Failure(f"R7 current receipt missing: {split}/{candidate}")
    receipt = parent.read_json(path)
    if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
        raise R7Failure(f"R7 current candidate is not sealable: {split}/{candidate}")
    if receipt.get("artifact_type") != "V56_R6_TRUE_BATCH1_SAME_DOMAIN_EFFICIENCY_RECEIPT":
        raise R7Failure(f"R7 current receipt type drift: {split}/{candidate}")
    comparison = dict(receipt.get("live_rule_comparison") or {})
    if int(comparison.get("mismatch_count", -1)) != 0 or int(
        comparison.get("trace_mismatch_count", -1)
    ) != 0:
        raise R7Failure(f"R7 current live replay mismatch: {split}/{candidate}")
    if int(receipt.get("dataset_a_label_access", -1)) != 0 or int(
        receipt.get("fresh_external_test_role_key_joins", -1)
    ) != 0:
        raise R7Failure(f"R7 current receipt follows a forbidden join: {split}/{candidate}")
    parent.require_hash(
        Path(str(receipt["prediction"]["path"])),
        str(receipt["prediction"]["sha256"]),
        f"R7 {split} {candidate} prediction",
    )
    parent.require_hash(
        Path(str(receipt["decision_trace"]["path"])),
        str(receipt["decision_trace"]["sha256"]),
        f"R7 {split} {candidate} trace",
    )
    parent.require_hash(WORKER_PATH, str(receipt["worker_sha256"]), "frozen R6 worker")
    return receipt


def audit() -> dict[str, Any]:
    spec = addendum()
    parent_audit = r6.audit()
    checked: dict[str, str] = {}
    for key, label in (
        ("protocol", "R6 protocol"),
        ("runner", "R6 runner"),
        ("worker", "R6 worker"),
        ("controller", "R6 controller"),
        ("tests", "R6 tests"),
        ("freeze_receipt", "R6 freeze receipt"),
        ("takeover_receipt", "R6 takeover receipt"),
        ("controller_no_go", "R6 controller NO_GO receipt"),
    ):
        item = spec["parent_r6"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    for key, label in (
        ("runner", "R7 runner"),
        ("controller", "R7 controller"),
        ("tests", "R7 tests"),
    ):
        item = spec["implementation"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    cfg = r3.config()
    role_join = parent.external_root(cfg) / "fresh_test/EXTERNAL_ROLE_KEY_JOIN_RECEIPT.json"
    label_join = parent.output_root(cfg) / "dataset_a_evaluation/DATASET_A_LABEL_JOIN_STARTED_RECEIPT.json"
    if role_join.exists() or label_join.exists():
        raise R7Failure("role key or Dataset A label transaction already started before R7")
    # This is the regression assertion for the R6 loop bug: validating V56a
    # alone must not require V56b/c/d receipts.
    current = one_receipt(cfg, "fresh_test", "V56a_skip_equal_qwen")
    protected = parent.master_protected_hashes(parent.master_config())
    if protected != spec["protected_files"]:
        raise R7Failure("protected-file hash drift before R7")
    return {
        "status": "R7_PER_CANDIDATE_ORCHESTRATION_REPAIR_AUDIT_PASS",
        "checked_hashes": checked,
        "parent_audit": parent_audit["status"],
        "v56a_live_rule_mismatches": current["live_rule_comparison"]["mismatch_count"],
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "protected_files": protected,
    }


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit(), ensure_ascii=False, indent=2))


def stage_freeze(_: argparse.Namespace) -> None:
    value = audit()
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R7_PER_CANDIDATE_ORCHESTRATION_FREEZE_RECEIPT",
        "status": "R7_LOOP_REPAIR_FROZEN_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": parent.utc_now(),
        "protocol": {"path": str(CONFIG_PATH), "sha256": parent.sha256_file(CONFIG_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": parent.sha256_file(RUNNER_PATH)},
        "worker": {"path": str(WORKER_PATH), "sha256": parent.sha256_file(WORKER_PATH)},
        "controller": {"path": str(CONTROLLER_PATH), "sha256": parent.sha256_file(CONTROLLER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": parent.sha256_file(TEST_PATH)},
        "repair_scope": addendum()["repair"],
        "r6_worker_unchanged": True,
        "model_and_prediction_logic_unchanged": True,
        "batch_size": 1,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "protected_files": value["protected_files"],
        "git": parent.git_state(),
    }
    path = R7_ROOT / "R7_ORCHESTRATION_FREEZE_RECEIPT.json"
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
            "r6_worker_unchanged",
            "model_and_prediction_logic_unchanged",
            "batch_size",
            "dataset_a_label_access",
            "fresh_external_test_role_key_joins",
            "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "receipt": str(path)}, ensure_ascii=False))


def stage_benchmark_efficiency(args: argparse.Namespace) -> None:
    activate()
    cfg = r3.config()
    parent._require_frozen_runner(cfg)
    split = str(args.split)
    parent._v56_baseline(cfg)
    freeze = R7_ROOT / "R7_ORCHESTRATION_FREEZE_RECEIPT.json"
    if not freeze.is_file():
        raise R7Failure("freeze R7 before benchmark continuation")
    root = r6.efficiency_root(cfg, split)
    root.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    with parent.writer_lock(root, "BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock", f"benchmark-efficiency-r7-{split}"):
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
                print(f"V56 R7 true batch1 start {split} {candidate}", flush=True)
                result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
                if result.returncode != 0:
                    raise R7Failure(f"R7 V56 worker failed: {split}/{candidate}, exit={result.returncode}")
            # The only behavior changed from R6: validate this loop item, not
            # all future candidates that have not run yet.
            completed[candidate] = one_receipt(cfg, split, candidate)
        all_receipts = r6.efficiency_receipts(cfg, split)
        if set(all_receipts) != set(completed):
            raise R7Failure("R7 final all-candidate receipt set drift")
        aggregate = {
            "schema_version": 1,
            "artifact_type": "V56_R7_TRUE_BATCH1_BENCHMARK_STAGE_RECEIPT",
            "status": "ALL_FOUR_V56_R7_TRUE_BATCH1_CANDIDATES_COMPLETE",
            "created_at": parent.utc_now(),
            "split": split,
            "batch_size": 1,
            "per_candidate_validation_inside_loop": True,
            "all_candidate_validation_after_loop": True,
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
            "r6_worker_sha256": parent.sha256_file(WORKER_PATH),
            "r7_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "r7_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "r7_freeze_receipt_sha256": parent.sha256_file(freeze),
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
                "per_candidate_validation_inside_loop",
                "all_candidate_validation_after_loop",
                "fresh_v56a_reuses_immutable_r5_true_batch1_execution",
                "candidates",
                "dataset_a_label_access",
                "fresh_external_test_role_key_joins",
                "r6_worker_sha256",
                "r7_protocol_sha256",
                "r7_runner_sha256",
                "r7_freeze_receipt_sha256",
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
    for name in ("audit", "freeze", "seal-external", "evaluate-external", "seal-a", "verify-all", "evaluate-a"):
        stages.add_parser(name)
    efficiency = stages.add_parser("benchmark-efficiency")
    efficiency.add_argument("--split", required=True, choices=("fresh_test", "a"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "freeze": stage_freeze,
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
