"""Additive R4 repair for pathological V56 efficiency instrumentation.

R4 does not change candidate actions, model calls, fallbacks, or prediction
checkpoints.  It replaces only the full runtime-snapshot cadence and resumes
the existing, label-free R3 batch-size-one checkpoints in place.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_pragmatics_r3 as r3


parent = r3.parent
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_efficiency_r4_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
WORKER_PATH = ROOT / "src/v56_batch1_worker_r4.py"
TEST_PATH = ROOT / "tests/test_v48_v56_efficiency_r4.py"
CONTROLLER_PATH = ROOT / "src/v48_v56_r4_autorun.py"
OUTPUT_ROOT = Path("D:/XH-202615_V43_V56")
R3_ROOT = OUTPUT_ROOT / "successor_v48_v56_r3"
R4_ROOT = OUTPUT_ROOT / "successor_v48_v56_r4"
R3_STATE_PATH = OUTPUT_ROOT / "autorun_r3_v56/campaign_state.json"


class R4Failure(RuntimeError):
    pass


def addendum() -> dict[str, Any]:
    return parent.read_json(CONFIG_PATH)


def _verify(path: str | Path, expected: str, label: str) -> str:
    if str(expected).startswith("__"):
        raise R4Failure(f"unfrozen R4 dependency hash: {label}")
    return parent.require_hash(parent.resolve(path), str(expected), label)


def activate() -> None:
    r3.activate()
    parent.V56_WORKER_PATH = WORKER_PATH


def audit() -> dict[str, Any]:
    spec = addendum()
    checked: dict[str, str] = {}
    for key, label in (
        ("protocol", "R3 protocol"),
        ("runner", "R3 runner"),
        ("worker", "R3 worker"),
        ("controller", "R3 controller"),
        ("tests", "R3 tests"),
    ):
        item = spec["parent_r3"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    for key, label in (
        ("runner", "R4 runner"),
        ("worker", "R4 worker"),
        ("controller", "R4 controller"),
        ("tests", "R4 tests"),
    ):
        item = spec["implementation"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    protected = parent.master_protected_hashes(parent.master_config())
    if protected != spec["protected_files"]:
        raise R4Failure("protected-file hash drift before R4")
    pragmatic = parent.read_json(R3_ROOT / "shared_qwen_pragmatics/prediction_seal_receipt.json")
    selector = parent.read_json(R3_ROOT / "shared_qwen_selector/prediction_seal_receipt.json")
    if int(pragmatic.get("dataset_a_label_access", -1)) != 0 or int(selector.get("dataset_a_label_access", -1)) != 0:
        raise R4Failure("Dataset A labels were accessed before R4 registration")
    if int(pragmatic.get("fresh_external_test_role_key_joins", -1)) != 0 or int(
        selector.get("fresh_external_test_role_key_joins", -1)
    ) != 0:
        raise R4Failure("fresh-test role key was joined before R4 registration")
    return {
        "status": "R4_ADDITIVE_INSTRUMENTATION_REPAIR_AUDIT_PASS",
        "checked_hashes": checked,
        "protected_files": protected,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
    }


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit(), ensure_ascii=False, indent=2))


def stage_freeze(_: argparse.Namespace) -> None:
    value = audit()
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R4_EFFICIENCY_INSTRUMENTATION_FREEZE_RECEIPT",
        "status": "R4_CHECKPOINT_CADENCE_FROZEN_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": parent.utc_now(),
        "protocol": {"path": str(CONFIG_PATH), "sha256": parent.sha256_file(CONFIG_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": parent.sha256_file(RUNNER_PATH)},
        "worker": {"path": str(WORKER_PATH), "sha256": parent.sha256_file(WORKER_PATH)},
        "controller": {"path": str(CONTROLLER_PATH), "sha256": parent.sha256_file(CONTROLLER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": parent.sha256_file(TEST_PATH)},
        "repair_scope": addendum()["repair"],
        "prediction_logic_unchanged": True,
        "prediction_checkpoint_policy_unchanged": True,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "protected_files": value["protected_files"],
        "git": parent.git_state(),
    }
    path = R4_ROOT / "R4_EFFICIENCY_FREEZE_RECEIPT.json"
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
            "prediction_logic_unchanged",
            "prediction_checkpoint_policy_unchanged",
            "dataset_a_label_access",
            "fresh_external_test_role_key_joins",
            "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "receipt": str(path)}, ensure_ascii=False))


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except Exception:
        return False


def _archive_stale_lock(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = parent.read_json(path)
    pid = int(value.get("pid", -1))
    if _alive(pid):
        raise R4Failure(f"cannot take over a live R3 lock: {path}, pid={pid}")
    digest = parent.sha256_file(path)
    destination = path.with_name(path.name + ".R3_INSTRUMENTATION_NO_GO.stale")
    if destination.is_file():
        parent.require_hash(destination, digest, f"archived stale lock {path.name}")
        path.unlink(missing_ok=True)
    else:
        os.replace(path, destination)
    return {"source": str(path), "archived": str(destination), "sha256": digest, "pid": pid}


def stage_takeover(_: argparse.Namespace) -> None:
    freeze = R4_ROOT / "R4_EFFICIENCY_FREEZE_RECEIPT.json"
    if not freeze.is_file():
        raise R4Failure("freeze R4 before taking over R3 partial checkpoints")
    path = R4_ROOT / "R3_EFFICIENCY_INSTRUMENTATION_NO_GO_RECEIPT.json"
    if path.is_file():
        value = parent.read_json(path)
        print(json.dumps({"status": value["status"], "partial_rows": value["partial_rows"]}))
        return
    state = parent.read_json(R3_STATE_PATH)
    pids = [int(state.get("controller_pid", -1)), int(state.get("child_pid", -1))]
    live = [pid for pid in pids if _alive(pid)]
    if live:
        raise R4Failure(f"R3 controller/child still live; takeover forbidden: {live}")
    candidate = R3_ROOT / "efficiency/fresh_test/V56a_skip_equal_qwen"
    runtime_path = candidate / "runtime_checkpoint.json"
    partial_path = candidate / "wake_track_asr.partial.jsonl"
    runtime = parent.read_json(runtime_path)
    partial_rows = parent.read_jsonl(partial_path)
    locks = []
    for lock_path in (
        OUTPUT_ROOT / "autorun_r3_v56/ACTIVE_WRITER.lock",
        R3_ROOT / "efficiency/fresh_test/BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock",
        candidate / "ACTIVE_WRITER.lock",
    ):
        archived = _archive_stale_lock(lock_path)
        if archived is not None:
            locks.append(archived)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R3_EFFICIENCY_INSTRUMENTATION_NO_GO_RECEIPT",
        "status": "R3_PER_CALL_FULL_SNAPSHOT_FSYNC_NO_GO_R4_RESUME_REQUIRED",
        "created_at": parent.utc_now(),
        "root_cause": addendum()["observed_pathology"]["root_cause"],
        "r3_state": {"path": str(R3_STATE_PATH), "sha256": parent.sha256_file(R3_STATE_PATH), "value": state},
        "runtime_checkpoint": {
            "path": str(runtime_path),
            "sha256": parent.sha256_file(runtime_path),
            "calls": runtime.get("calls", {}),
            "fallbacks": runtime.get("fallbacks", {}),
            "accumulated_wall_seconds": runtime.get("accumulated_wall_seconds"),
        },
        "partial_checkpoint": {"path": str(partial_path), "sha256": parent.sha256_file(partial_path)},
        "partial_rows": len(partial_rows),
        "stale_locks_archived": locks,
        "prediction_rows_discarded": 0,
        "partial_rows_reused_as_live_inference": len(partial_rows),
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "r4_freeze_receipt_sha256": parent.sha256_file(freeze),
        "protected_files": parent.master_protected_hashes(parent.master_config()),
    }
    parent.write_json_new(path, receipt)
    print(json.dumps({"status": receipt["status"], "partial_rows": len(partial_rows)}, ensure_ascii=False))


def stage_benchmark_efficiency(args: argparse.Namespace) -> None:
    activate()
    cfg = r3.config()
    parent._require_frozen_runner(cfg)
    split = str(args.split)
    parent._v56_baseline(cfg)
    takeover = R4_ROOT / "R3_EFFICIENCY_INSTRUMENTATION_NO_GO_RECEIPT.json"
    if not takeover.is_file():
        raise R4Failure("R4 takeover receipt missing")
    candidates = (
        "V56a_skip_equal_qwen",
        "V56b_skip_track_asr_after_reject",
        "V56c_skip_separation_when_stable",
        "V56d_conflict_only_expensive_path",
    )
    root = parent._efficiency_root(cfg, split)
    root.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    with parent.writer_lock(root, "BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock", f"benchmark-efficiency-r4-{split}"):
        for candidate in candidates:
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
                    "src.v56_batch1_worker_r4",
                    "--split",
                    split,
                    "--candidate",
                    candidate,
                    "--output",
                    str(destination),
                ]
                print(f"V56 R4 true batch1 start {split} {candidate}", flush=True)
                result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
                if result.returncode != 0:
                    raise R4Failure(f"R4 V56 worker failed: {split}/{candidate}, exit={result.returncode}")
            receipt = parent.read_json(receipt_path)
            if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
                raise R4Failure(f"R4 output-equivalence gate failed: {split}/{candidate}")
            parent.require_hash(WORKER_PATH, receipt["worker_sha256"], f"R4 worker {split}/{candidate}")
            completed[candidate] = receipt
        aggregate = {
            "schema_version": 1,
            "artifact_type": "V56_R4_TRUE_BATCH1_BENCHMARK_STAGE_RECEIPT",
            "status": "ALL_FOUR_V56_R4_TRUE_BATCH1_CANDIDATES_COMPLETE",
            "created_at": parent.utc_now(),
            "split": split,
            "batch_size": 1,
            "independent_process_per_candidate": True,
            "candidates": {
                candidate: {
                    "receipt_path": str(root / candidate / "efficiency_receipt.json"),
                    "receipt_sha256": parent.sha256_file(root / candidate / "efficiency_receipt.json"),
                    "prediction_sha256": receipt["prediction"]["sha256"],
                    "runtime": receipt["runtime"],
                }
                for candidate, receipt in completed.items()
            },
            "dataset_a_label_access": 0,
            "fresh_external_test_role_key_joins": 0,
            "r3_protocol_sha256": parent.sha256_file(r3.CONFIG_PATH),
            "r4_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "r4_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "r4_worker_sha256": parent.sha256_file(WORKER_PATH),
            "r4_takeover_receipt_sha256": parent.sha256_file(takeover),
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
                "independent_process_per_candidate",
                "candidates",
                "dataset_a_label_access",
                "fresh_external_test_role_key_joins",
                "r3_protocol_sha256",
                "r4_protocol_sha256",
                "r4_runner_sha256",
                "r4_worker_sha256",
                "r4_takeover_receipt_sha256",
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
    for name in ("audit", "freeze", "takeover", "seal-external", "evaluate-external", "seal-a", "verify-all", "evaluate-a"):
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
