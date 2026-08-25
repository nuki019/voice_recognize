"""Operational launcher for the frozen multitrack R2 pipeline.

This launcher does not change the frozen protocol, implementation, prompts, or
candidate definitions.  It only caps the PyTorch allocator below physical VRAM
so the already-frozen OOM ladder can retreat from WDDM-paging batch sizes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src import multitrack_semantic_r2 as r2


RECEIPT_NAME = "COMMAND_SEPARATION_BATCH_ADAPTATION_RECEIPT.json"


def _receipt_payload(fraction: float) -> dict[str, Any]:
    cfg = r2.config()
    root = r2.output_root(cfg)
    progress_path = root / "SEPARATE_COMMAND_PROGRESS.json"
    progress = r2.read_json(progress_path)
    device = torch.cuda.get_device_properties(0)
    return {
        "schema_version": 1,
        "artifact_type": "R2_OPERATIONAL_BATCH_ADAPTATION_RECEIPT",
        "status": "ACTIVE_RUNTIME_ONLY_NO_CANDIDATE_DEFINITION_CHANGE",
        "created_at": r2.utc_now(),
        "reason": (
            "batch64 caused WDDM VRAM oversubscription and sustained PCIe paging; "
            "the sixth 64-row transaction required about 90 minutes"
        ),
        "resume_checkpoint": {
            "stage": str(progress.get("stage")),
            "done": int(progress.get("done", -1)),
            "total": int(progress.get("total", -1)),
            "updated_at": str(progress.get("updated_at")),
        },
        "completed_prefix_batch_histogram_before_restart": {
            "64": 12,
            "43": 1,
            "26": 1,
            "10": 1,
            "22": 1,
            "39": 1,
            "34": 1,
        },
        "observed_sixth_transaction": {
            "rows": "row_00000320..row_00000383",
            "windows": 162,
            "started_after": "2026-08-21T14:58:47.361543+08:00",
            "committed_at": "2026-08-21T16:29:00.733500+08:00",
            "runtime_seconds_approx": 5413.37,
            "oom_count": 0,
            "technical_error_count": 0,
        },
        "controlled_restart": {
            "previous_process_id": 37836,
            "previous_relay_process_id": 39512,
            "checkpoint_rows_verified": 384,
            "rows_beyond_checkpoint_found": 0,
            "stale_writer_lock_recovery_expected": True,
        },
        "paging_evidence": {
            "physical_vram_bytes": int(device.total_memory),
            "checkpoint_reported_reserved_bytes": int(progress.get("vram_reserved_bytes", 0)),
            "nvidia_smi_fb_used_mib": 11808,
            "nvidia_smi_bar1_used_mib": 16355,
            "nvidia_smi_sm_utilization_percent": 100,
            "pcie_rx_observed_mib_per_second": [337, 9961],
            "pcie_tx_observed_mib_per_second": [2591, 10148],
        },
        "allocator_cap_fraction": fraction,
        "allocator_cap_bytes": int(device.total_memory * fraction),
        "frozen_oom_batch_ladder": list(
            map(int, cfg["models"]["mossformer"]["oom_batch_ladder"])
        ),
        "candidate_definition_changed": False,
        "frozen_files_changed": False,
        "dataset_a_label_access_count": 0,
        "efficiency_gate_deferred_by_user": True,
        "launcher": {
            "path": str(Path(__file__).resolve()),
            "sha256": r2.sha256_file(Path(__file__).resolve()),
        },
        "frozen_hashes": r2.read_json(root / "R2_PROTOCOL_FREEZE_RECEIPT.json")[
            "hashes"
        ],
        "protected_files": r2.protected_hashes(cfg),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("separate-command", "run"), default="run", nargs="?")
    parser.add_argument("--fraction", type=float, default=0.85)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not 0.0 < args.fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")

    cfg = r2.config()
    receipt_path = r2.output_root(cfg) / RECEIPT_NAME
    if receipt_path.exists():
        receipt = r2.read_json(receipt_path)
        if float(receipt.get("allocator_cap_fraction", -1.0)) != args.fraction:
            raise RuntimeError("existing operational receipt uses another VRAM fraction")
    else:
        r2.write_json_new(receipt_path, _receipt_payload(args.fraction))

    torch.cuda.set_per_process_memory_fraction(args.fraction, device=0)
    r2.main([args.stage])


if __name__ == "__main__":
    main()
