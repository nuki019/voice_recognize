"""Additive R5 repair for per-row V56 prediction-checkpoint fsync overhead."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_efficiency_r4 as r4


parent = r4.parent
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_efficiency_r5_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
WORKER_PATH = ROOT / "src/v56_batch1_worker_r5.py"
TEST_PATH = ROOT / "tests/test_v48_v56_efficiency_r5.py"
CONTROLLER_PATH = ROOT / "src/v48_v56_r5_autorun.py"
OUTPUT_ROOT = Path("D:/XH-202615_V43_V56")
R3_ROOT = OUTPUT_ROOT / "successor_v48_v56_r3"
R5_ROOT = OUTPUT_ROOT / "successor_v48_v56_r5"
R4_STATE_PATH = OUTPUT_ROOT / "autorun_r4_v56/campaign_state.json"


class R5Failure(RuntimeError):
    pass


def addendum() -> dict[str, Any]:
    return parent.read_json(CONFIG_PATH)


def _verify(path: str | Path, expected: str, label: str) -> str:
    if str(expected).startswith("__"):
        raise R5Failure(f"unfrozen R5 dependency hash: {label}")
    return parent.require_hash(parent.resolve(path), str(expected), label)


def activate() -> None:
    r4.activate()
    parent.V56_WORKER_PATH = WORKER_PATH


def audit() -> dict[str, Any]:
    spec = addendum()
    parent_audit = r4.audit()
    checked: dict[str, str] = {}
    for key, label in (
        ("protocol", "R4 protocol"),
        ("runner", "R4 runner"),
        ("worker", "R4 worker"),
        ("controller", "R4 controller"),
        ("tests", "R4 tests"),
        ("freeze_receipt", "R4 freeze receipt"),
    ):
        item = spec["parent_r4"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    for key, label in (
        ("runner", "R5 runner"),
        ("worker", "R5 worker"),
        ("controller", "R5 controller"),
        ("tests", "R5 tests"),
    ):
        item = spec["implementation"][key]
        checked[label] = _verify(item["path"], item["sha256"], label)
    protected = parent.master_protected_hashes(parent.master_config())
    if protected != spec["protected_files"]:
        raise R5Failure("protected-file hash drift before R5")
    return {
        "status": "R5_ADDITIVE_ROW_CHECKPOINT_REPAIR_AUDIT_PASS",
        "checked_hashes": checked,
        "parent_audit": parent_audit["status"],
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
        "artifact_type": "V56_R5_ROW_CHECKPOINT_FREEZE_RECEIPT",
        "status": "R5_BOUNDED_ROW_CHECKPOINT_POLICY_FROZEN_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": parent.utc_now(),
        "protocol": {"path": str(CONFIG_PATH), "sha256": parent.sha256_file(CONFIG_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": parent.sha256_file(RUNNER_PATH)},
        "worker": {"path": str(WORKER_PATH), "sha256": parent.sha256_file(WORKER_PATH)},
        "controller": {"path": str(CONTROLLER_PATH), "sha256": parent.sha256_file(CONTROLLER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": parent.sha256_file(TEST_PATH)},
        "repair_scope": addendum()["repair"],
        "prediction_logic_unchanged": True,
        "checkpoint_policy_changed_only_for_grouped_fsync": True,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "protected_files": value["protected_files"],
        "git": parent.git_state(),
    }
    path = R5_ROOT / "R5_EFFICIENCY_FREEZE_RECEIPT.json"
    parent.write_or_verify_json(
        path,
        receipt,
        stable_keys=(
            "status", "protocol", "runner", "worker", "controller", "tests", "repair_scope",
            "prediction_logic_unchanged", "checkpoint_policy_changed_only_for_grouped_fsync",
            "dataset_a_label_access", "fresh_external_test_role_key_joins", "protected_files",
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


def _lock_pid(path: Path) -> int:
    if not path.is_file():
        return -1
    try:
        return int(parent.read_json(path).get("pid", -1))
    except Exception:
        return -1


def _archive_stale_lock(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    pid = _lock_pid(path)
    if _alive(pid):
        raise R5Failure(f"cannot archive a live R4 lock: {path}, pid={pid}")
    digest = parent.sha256_file(path)
    destination = path.with_name(path.name + ".R4_ROW_FSYNC_NO_GO.stale")
    if destination.is_file():
        parent.require_hash(destination, digest, f"archived stale lock {path.name}")
        path.unlink(missing_ok=True)
    else:
        os.replace(path, destination)
    return {"source": str(path), "archived": str(destination), "sha256": digest, "pid": pid}


def stage_takeover(_: argparse.Namespace) -> None:
    freeze = R5_ROOT / "R5_EFFICIENCY_FREEZE_RECEIPT.json"
    if not freeze.is_file():
        raise R5Failure("freeze R5 before taking over R4 partial checkpoints")
    receipt_path = R5_ROOT / "R4_EFFICIENCY_INSTRUMENTATION_NO_GO_RECEIPT.json"
    if receipt_path.is_file():
        value = parent.read_json(receipt_path)
        print(json.dumps({"status": value["status"], "checkpoint_files": len(value["partial_checkpoints"])}))
        return
    state = parent.read_json(R4_STATE_PATH)
    candidate = R3_ROOT / "efficiency/fresh_test/V56a_skip_equal_qwen"
    lock_paths = (
        OUTPUT_ROOT / "autorun_r4_v56/ACTIVE_WRITER.lock",
        R3_ROOT / "efficiency/fresh_test/BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock",
        candidate / "ACTIVE_WRITER.lock",
    )
    pids = {
        int(state.get("controller_pid", -1)),
        int(state.get("child_pid", -1)),
        *(_lock_pid(path) for path in lock_paths),
    }
    live = sorted(pid for pid in pids if _alive(pid))
    if live:
        raise R5Failure(f"R4 controller/child/worker still live; takeover forbidden: {live}")
    partials: dict[str, Any] = {}
    for path in sorted(candidate.glob("*.partial.jsonl")):
        rows = parent.read_jsonl(path)
        row_ids = [str(row.get("row_id") or "") for row in rows]
        if not all(row_ids) or len(row_ids) != len(set(row_ids)):
            raise R5Failure(f"R4 partial is not a unique nonempty-id prefix: {path}")
        partials[path.name] = {"path": str(path), "sha256": parent.sha256_file(path), "rows": len(rows)}
    runtime_path = candidate / "runtime_checkpoint.json"
    runtime = parent.read_json(runtime_path)
    archived = []
    for path in lock_paths:
        item = _archive_stale_lock(path)
        if item is not None:
            archived.append(item)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R4_ROW_CHECKPOINT_INSTRUMENTATION_NO_GO_RECEIPT",
        "status": "R4_PER_ROW_PREDICTION_FSYNC_NO_GO_R5_RESUME_REQUIRED",
        "created_at": parent.utc_now(),
        "root_cause": addendum()["observed_pathology"]["root_cause"],
        "r4_state": {"path": str(R4_STATE_PATH), "sha256": parent.sha256_file(R4_STATE_PATH), "value": state},
        "runtime_checkpoint": {
            "path": str(runtime_path), "sha256": parent.sha256_file(runtime_path),
            "calls": runtime.get("calls", {}), "fallbacks": runtime.get("fallbacks", {}),
        },
        "partial_checkpoints": partials,
        "stale_locks_archived": archived,
        "prediction_rows_discarded": 0,
        "maximum_future_recompute_rows_per_interrupted_phase": 15,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "r5_freeze_receipt_sha256": parent.sha256_file(freeze),
        "protected_files": parent.master_protected_hashes(parent.master_config()),
    }
    parent.write_json_new(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "checkpoint_files": len(partials)}, ensure_ascii=False))


def stage_benchmark_efficiency(args: argparse.Namespace) -> None:
    activate()
    cfg = r4.r3.config()
    parent._require_frozen_runner(cfg)
    split = str(args.split)
    parent._v56_baseline(cfg)
    takeover = R5_ROOT / "R4_EFFICIENCY_INSTRUMENTATION_NO_GO_RECEIPT.json"
    if not takeover.is_file():
        raise R5Failure("R5 takeover receipt missing")
    candidates = (
        "V56a_skip_equal_qwen", "V56b_skip_track_asr_after_reject",
        "V56c_skip_separation_when_stable", "V56d_conflict_only_expensive_path",
    )
    root = parent._efficiency_root(cfg, split)
    root.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    with parent.writer_lock(root, "BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock", f"benchmark-efficiency-r5-{split}"):
        for candidate in candidates:
            destination = root / candidate
            receipt_path = destination / "efficiency_receipt.json"
            if not receipt_path.is_file():
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(ROOT) + (
                    os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
                )
                command = [
                    sys.executable, "-m", "src.v56_batch1_worker_r5", "--split", split,
                    "--candidate", candidate, "--output", str(destination),
                ]
                print(f"V56 R5 true batch1 start {split} {candidate}", flush=True)
                result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
                if result.returncode != 0:
                    raise R5Failure(f"R5 V56 worker failed: {split}/{candidate}, exit={result.returncode}")
            receipt = parent.read_json(receipt_path)
            if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
                raise R5Failure(f"R5 output-equivalence gate failed: {split}/{candidate}")
            parent.require_hash(WORKER_PATH, receipt["worker_sha256"], f"R5 worker {split}/{candidate}")
            completed[candidate] = receipt
        aggregate = {
            "schema_version": 1,
            "artifact_type": "V56_R5_TRUE_BATCH1_BENCHMARK_STAGE_RECEIPT",
            "status": "ALL_FOUR_V56_R5_TRUE_BATCH1_CANDIDATES_COMPLETE",
            "created_at": parent.utc_now(), "split": split, "batch_size": 1,
            "independent_process_per_candidate": True,
            "candidates": {
                candidate: {
                    "receipt_path": str(root / candidate / "efficiency_receipt.json"),
                    "receipt_sha256": parent.sha256_file(root / candidate / "efficiency_receipt.json"),
                    "prediction_sha256": receipt["prediction"]["sha256"], "runtime": receipt["runtime"],
                }
                for candidate, receipt in completed.items()
            },
            "dataset_a_label_access": 0, "fresh_external_test_role_key_joins": 0,
            "r3_protocol_sha256": parent.sha256_file(r4.r3.CONFIG_PATH),
            "r5_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "r5_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "r5_worker_sha256": parent.sha256_file(WORKER_PATH),
            "r5_takeover_receipt_sha256": parent.sha256_file(takeover),
            "protected_files": parent.master_protected_hashes(parent.master_config()), "git": parent.git_state(),
        }
        aggregate_path = root / "BENCHMARK_EFFICIENCY_RECEIPT.json"
        parent.write_or_verify_json(
            aggregate_path,
            aggregate,
            stable_keys=(
                "status", "split", "batch_size", "independent_process_per_candidate", "candidates",
                "dataset_a_label_access", "fresh_external_test_role_key_joins", "r3_protocol_sha256",
                "r5_protocol_sha256", "r5_runner_sha256", "r5_worker_sha256",
                "r5_takeover_receipt_sha256", "protected_files",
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
        "audit": stage_audit, "freeze": stage_freeze, "takeover": stage_takeover,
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
