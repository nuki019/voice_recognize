"""Single-writer resumable controller for the V56 R7 loop repair."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from . import v43r1_v56_autorun as controller


OUTPUT_ROOT = Path("D:/XH-202615_V43_V56")
R3_ROOT = OUTPUT_ROOT / "successor_v48_v56_r3"
R6_ROOT = OUTPUT_ROOT / "successor_v48_v56_r6"
R7_ROOT = OUTPUT_ROOT / "successor_v48_v56_r7"
CONTROL_ROOT = OUTPUT_ROOT / "autorun_r7_v56"


def stages() -> list[dict[str, Any]]:
    module = [sys.executable, "-m", "src.v48_v56_efficiency_r7"]
    shared_external = OUTPUT_ROOT / "successor_v48_v56/external"
    return [
        {"name": "r7_audit", "command": [*module, "audit"], "receipt": None},
        {
            "name": "r7_freeze",
            "command": [*module, "freeze"],
            "receipt": R7_ROOT / "R7_ORCHESTRATION_FREEZE_RECEIPT.json",
        },
        {
            "name": "r7_benchmark_fresh_test",
            "command": [*module, "benchmark-efficiency", "--split", "fresh_test"],
            "receipt": R6_ROOT / "efficiency/fresh_test/BENCHMARK_EFFICIENCY_RECEIPT.json",
        },
        {
            "name": "r7_seal_external",
            "command": [*module, "seal-external"],
            "receipt": shared_external / "fresh_test/candidate_bundle/prediction_seal_receipt.json",
        },
        {
            "name": "r7_evaluate_external",
            "command": [*module, "evaluate-external"],
            "receipt": shared_external / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json",
        },
        {
            "name": "r7_benchmark_a",
            "command": [*module, "benchmark-efficiency", "--split", "a"],
            "receipt": R6_ROOT / "efficiency/a/BENCHMARK_EFFICIENCY_RECEIPT.json",
        },
        {
            "name": "r7_seal_a",
            "command": [*module, "seal-a"],
            "receipt": R3_ROOT / "V48_V56_A_PREDICTION_SEAL_RECEIPT.json",
        },
        {"name": "r7_verify_all", "command": [*module, "verify-all"], "receipt": None},
        {
            "name": "r7_evaluate_a",
            "command": [*module, "evaluate-a"],
            "receipt": OUTPUT_ROOT / "V43_V56_TOTAL_EVALUATION_RECEIPT.json",
        },
    ]


def configure() -> None:
    controller.CONTROL_ROOT = CONTROL_ROOT
    controller.STATE_PATH = CONTROL_ROOT / "campaign_state.json"
    controller.LOCK_PATH = CONTROL_ROOT / "ACTIVE_WRITER.lock"
    controller.stages = stages


def main() -> None:
    configure()
    controller.main()


if __name__ == "__main__":
    main()
