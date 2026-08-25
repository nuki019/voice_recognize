"""Single-writer, resumable V43r1-V56 campaign controller."""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path("D:/XH-202615_V43_V56")
CONTROL_ROOT = OUTPUT_ROOT / "autorun_r1_v56"
STATE_PATH = CONTROL_ROOT / "campaign_state.json"
LOCK_PATH = CONTROL_ROOT / "ACTIVE_WRITER.lock"
PROGRESS_RE = re.compile(r"(?P<done>\d+)\s*/\s*(?P<total>\d+)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON object required: {path}")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except Exception:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


@contextmanager
def controller_lock() -> Iterator[None]:
    CONTROL_ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.is_file():
        prior = _read_json(LOCK_PATH)
        pid = int(prior.get("pid", -1))
        if _alive(pid):
            raise RuntimeError(f"active campaign controller exists: pid={pid}")
        archived = LOCK_PATH.with_name(f"ACTIVE_WRITER.stale.{utc_now().replace(':', '-')}.lock")
        os.replace(LOCK_PATH, archived)
    descriptor = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, json.dumps({"pid": os.getpid(), "created_at": utc_now()}).encode("utf-8"))
        os.close(descriptor)
        descriptor = -1
        yield
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        LOCK_PATH.unlink(missing_ok=True)


def stages() -> list[dict[str, Any]]:
    module_r1 = [sys.executable, "-m", "src.v43r1_v46r1_campaign"]
    module_successor = [sys.executable, "-m", "src.v48_v56_successor"]
    return [
        {"name": "r1_audit", "command": [*module_r1, "audit"], "receipt": None},
        {
            "name": "r1_synthetic_smoke",
            "command": [*module_r1, "synthetic-smoke"],
            "receipt": OUTPUT_ROOT / "r1_control/SYNTHETIC_SMOKE_PASS_RECEIPT.json",
        },
        {
            "name": "r1_freeze",
            "command": [*module_r1, "freeze"],
            "receipt": OUTPUT_ROOT / "r1_control/R1_CAMPAIGN_FREEZE_RECEIPT.json",
        },
        {
            "name": "r1_run",
            "command": [*module_r1, "run"],
            "receipt": OUTPUT_ROOT / "r1_control/R1_PREDICTION_CAMPAIGN_RECEIPT.json",
        },
        {"name": "r1_verify", "command": [*module_r1, "verify"], "receipt": None},
        {"name": "successor_audit", "command": [*module_successor, "audit"], "receipt": None},
        {
            "name": "successor_freeze",
            "command": [*module_successor, "freeze"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/V48_V56_SUCCESSOR_FREEZE_RECEIPT.json",
        },
        {
            "name": "prepare_external",
            "command": [*module_successor, "prepare-external"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/external/V48_V56_EXTERNAL_PREPARE_RECEIPT.json",
        },
        {
            "name": "external_acoustic",
            "command": [*module_successor, "external-acoustic"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/external/virgin_test/command/CAMPP_COMMAND_SCORE_RECEIPT.json",
        },
        {
            "name": "prepare_a_acoustic",
            "command": [*module_successor, "prepare-a-acoustic"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/a_acoustic/V48_V56_A_ACOUSTIC_PREPARE_RECEIPT.json",
        },
        {
            "name": "a_acoustic",
            "command": [*module_successor, "a-acoustic"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/a_acoustic/command/CAMPP_COMMAND_SCORE_RECEIPT.json",
        },
        {
            "name": "features_tracks_all",
            "command": [*module_successor, "features-tracks", "--split", "all"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/a_acoustic/derived/FEATURE_AND_TRACK_RECEIPT.json",
        },
        {
            "name": "text_cache_all",
            "command": [*module_successor, "text-cache", "--split", "all"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/a_acoustic/derived/text/firered_track_top2_seal_receipt.json",
        },
        {
            "name": "pragmatics_all",
            "command": [*module_successor, "pragmatics", "--split", "all"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/shared_qwen_pragmatics/prediction_seal_receipt.json",
        },
        {
            "name": "train_freeze",
            "command": [*module_successor, "train-freeze"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json",
        },
        {
            "name": "selector",
            "command": [*module_successor, "selector"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/shared_qwen_selector/prediction_seal_receipt.json",
        },
        {
            "name": "freeze_dev_baseline",
            "command": [*module_successor, "freeze-dev-baseline"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/external/dev/V56_QUALITY_BASELINE_FREEZE_RECEIPT.json",
        },
        {
            "name": "benchmark_fresh_test",
            "command": [*module_successor, "benchmark-efficiency", "--split", "fresh_test"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/efficiency/fresh_test/BENCHMARK_EFFICIENCY_RECEIPT.json",
        },
        {
            "name": "seal_external",
            "command": [*module_successor, "seal-external"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/external/fresh_test/candidate_bundle/prediction_seal_receipt.json",
        },
        {
            "name": "evaluate_external",
            "command": [*module_successor, "evaluate-external"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/external/fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json",
        },
        {
            "name": "benchmark_a",
            "command": [*module_successor, "benchmark-efficiency", "--split", "a"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/efficiency/a/BENCHMARK_EFFICIENCY_RECEIPT.json",
        },
        {
            "name": "seal_a",
            "command": [*module_successor, "seal-a"],
            "receipt": OUTPUT_ROOT / "successor_v48_v56/V48_V56_A_PREDICTION_SEAL_RECEIPT.json",
        },
        {"name": "verify_all", "command": [*module_successor, "verify-all"], "receipt": None},
        {
            "name": "evaluate_a",
            "command": [*module_successor, "evaluate-a"],
            "receipt": OUTPUT_ROOT / "V43_V56_TOTAL_EVALUATION_RECEIPT.json",
        },
    ]


def _resource_snapshot(child_pid: int | None) -> dict[str, Any]:
    value: dict[str, Any] = {"gpu_utilization_percent": None, "gpu_memory_used_mb": None, "rss_mb": None}
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.splitlines()[0]
        util, memory = [item.strip() for item in output.split(",")[:2]]
        value["gpu_utilization_percent"] = int(util)
        value["gpu_memory_used_mb"] = int(memory)
    except Exception:
        pass
    if child_pid:
        try:
            import psutil

            process = psutil.Process(child_pid)
            rss = int(process.memory_info().rss)
            for child in process.children(recursive=True):
                try:
                    rss += int(child.memory_info().rss)
                except psutil.Error:
                    pass
            value["rss_mb"] = rss / 1048576
        except Exception:
            pass
    return value


def _initial_state(stage_specs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_type": "V43R1_V56_AUTORUN_STATE",
        "status": "READY",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "controller_pid": os.getpid(),
        "child_pid": None,
        "stage_index": 0,
        "stage": stage_specs[0]["name"] if stage_specs else None,
        "done": 0,
        "total": None,
        "latest_receipt": None,
        "failure_reason": None,
        "completed_stages": [],
        "stage_count": len(stage_specs),
        "resources": _resource_snapshot(None),
    }


def _failure_receipt(stage: str, state: dict[str, Any], returncode: int) -> Path:
    path = CONTROL_ROOT / f"NO_GO_{stage}.json"
    payload = {
        "schema_version": 1,
        "artifact_type": "V43R1_V56_AUTORUN_NO_GO_RECEIPT",
        "status": "AUTORUN_STOPPED_ON_STAGE_FAILURE",
        "created_at": utc_now(),
        "stage": stage,
        "returncode": int(returncode),
        "failure_reason": state.get("failure_reason"),
        "dataset_a_label_access_not_inferred": True,
        "state_path": str(STATE_PATH),
    }
    if path.is_file():
        prior = _read_json(path)
        if prior.get("stage") != stage or prior.get("returncode") != int(returncode):
            raise RuntimeError(f"existing failure receipt drift: {path}")
    else:
        _atomic_json(path, payload)
    return path


def _run_stage(spec: dict[str, Any], state: dict[str, Any]) -> int:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT) + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    process = subprocess.Popen(
        list(map(str, spec["command"])),
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    state.update(
        {
            "status": "RUNNING",
            "stage": spec["name"],
            "child_pid": process.pid,
            "stage_started_at": utc_now(),
            "done": 0,
            "total": None,
            "latest_receipt": str(spec["receipt"]) if spec.get("receipt") else None,
            "failure_reason": None,
            "resources": _resource_snapshot(process.pid),
            "updated_at": utc_now(),
        }
    )
    _atomic_json(STATE_PATH, state)
    stream_done = False
    while not stream_done or process.poll() is None:
        try:
            line = lines.get(timeout=10.0)
        except queue.Empty:
            line = ""
        if line is None:
            stream_done = True
        elif line:
            print(line, end="", flush=True)
            match = PROGRESS_RE.search(line)
            if match:
                state["done"] = int(match.group("done"))
                state["total"] = int(match.group("total"))
        state["resources"] = _resource_snapshot(process.pid)
        state["updated_at"] = utc_now()
        _atomic_json(STATE_PATH, state)
    return int(process.wait())


def run_controller() -> dict[str, Any]:
    specs = stages()
    with controller_lock():
        if STATE_PATH.is_file():
            state = _read_json(STATE_PATH)
            if state.get("status") == "COMPLETE":
                return state
            completed = list(map(str, state.get("completed_stages", [])))
            next_index = len(completed)
            if completed != [str(spec["name"]) for spec in specs[:next_index]]:
                raise RuntimeError("campaign state completed-stage prefix drift")
            state["stage_index"] = next_index
            state["controller_pid"] = os.getpid()
        else:
            state = _initial_state(specs)
            _atomic_json(STATE_PATH, state)
        for index in range(int(state["stage_index"]), len(specs)):
            spec = specs[index]
            receipt = spec.get("receipt")
            returncode = _run_stage(spec, state)
            if returncode != 0:
                state.update(
                    {
                        "status": "STOPPED_NO_GO",
                        "child_pid": None,
                        "failure_reason": f"stage exited with code {returncode}",
                        "updated_at": utc_now(),
                    }
                )
                failure = _failure_receipt(str(spec["name"]), state, returncode)
                state["latest_receipt"] = str(failure)
                _atomic_json(STATE_PATH, state)
                return state
            if receipt is not None and not Path(receipt).is_file():
                state.update(
                    {
                        "status": "STOPPED_NO_GO",
                        "child_pid": None,
                        "failure_reason": f"successful process did not create required receipt: {receipt}",
                        "updated_at": utc_now(),
                    }
                )
                failure = _failure_receipt(str(spec["name"]), state, 0)
                state["latest_receipt"] = str(failure)
                _atomic_json(STATE_PATH, state)
                return state
            state["completed_stages"].append(str(spec["name"]))
            state.update(
                {
                    "status": "STAGE_COMPLETE",
                    "child_pid": None,
                    "stage_index": index + 1,
                    "done": state.get("total") or state.get("done"),
                    "latest_receipt": str(receipt) if receipt is not None else state.get("latest_receipt"),
                    "updated_at": utc_now(),
                }
            )
            _atomic_json(STATE_PATH, state)
        state.update(
            {
                "status": "COMPLETE",
                "stage": None,
                "child_pid": None,
                "stage_index": len(specs),
                "done": len(specs),
                "total": len(specs),
                "failure_reason": None,
                "completed_at": utc_now(),
                "updated_at": utc_now(),
            }
        )
        _atomic_json(STATE_PATH, state)
        return state


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "status":
        value = _read_json(STATE_PATH) if STATE_PATH.is_file() else {"status": "NOT_STARTED", "state_path": str(STATE_PATH)}
    else:
        value = run_controller()
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if value.get("status") == "STOPPED_NO_GO":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
