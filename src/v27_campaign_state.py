"""Atomic state and access-ledger writer for the XH-202615 V27 campaign.

This module deliberately contains no inference logic.  It records protocol
state, immutable artifact hashes, and Dataset A access events so a resumed
campaign cannot silently repeat or replace a frozen evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_DIR = ROOT / "outputs" / "v27_campaign"
STATE_PATH = CAMPAIGN_DIR / "campaign_state.json"
LEDGER_PATH = CAMPAIGN_DIR / "a_access_ledger.jsonl"
REGISTRY_PATH = CAMPAIGN_DIR / "candidate_registry.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout.strip()


def process_snapshot() -> list[dict[str, Any]]:
    """Return only processes that could own a V27 writer or inference job."""

    if os.name != "nt":
        return []
    command = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine -match 'v27|MossFormer|FireRed|campaign' } | "
        "Select-Object ProcessId,ParentProcessId,Name,CommandLine | "
        "ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    raw = result.stdout.strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return [{"snapshot_parse_error": raw[-500:]}]
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_artifacts() -> dict[str, Any]:
    paths = {
        "v5_config": ROOT / "configs" / "speaker_aware_v5_post_block.yaml",
        "v5_replay_rows": ROOT
        / "outputs"
        / "v25a2"
        / "verification_20260810_identity"
        / "v5_identity_replay_rows.csv",
        "v5_replay_summary": ROOT
        / "outputs"
        / "v25a2"
        / "verification_20260810_identity"
        / "v5_identity_replay_summary.json",
        "v27a_completion_receipt": ROOT
        / "outputs"
        / "v27a_firered_evaluation"
        / "v27a_firered_completion_receipt.json",
        "v27a_raw": ROOT / "outputs" / "v27a_firered_shadow" / "raw.jsonl",
        "v27a_neutral_manifest": ROOT / "work" / "v25a_blind" / "raw_manifest.jsonl",
    }
    return {
        name: {
            "path": str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path),
        }
        for name, path in paths.items()
    }


def git_snapshot() -> dict[str, Any]:
    status = run_git("status", "--porcelain=v1")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "worktree_dirty": bool(status),
        "status_lines": status.splitlines() if status else [],
    }


def initial_state() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "campaign_id": "XH-202615-V27-CER-BREAKTHROUGH",
        "status": "active",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "current_stage": "stage_0_freeze_protocol",
        "default_submission": {
            "script": "run_final.ps1",
            "profile": "v5_post_block",
            "cer": 0.3940285954583684,
            "rr": 0.930379746835443,
            "reference_chars": 9512,
            "negative_rows": 474,
        },
        "frozen_protocol": {
            "dataset_a_may_be_used_for": ["one_pass_blind_shadow_after_external_gate"],
            "dataset_a_may_not_be_used_for": [
                "training",
                "pseudo_labels",
                "threshold_or_decoder_search",
                "prompt_or_selector_search",
                "postprocess_rule_search",
            ],
            "input_policy": "neutral_manifest_without labels, split names, pos/neg paths, or evaluation key",
            "one_writer": True,
            "no_historical_receipt_overwrite": True,
        },
        "git_start": git_snapshot(),
        "frozen_artifacts": frozen_artifacts(),
        "completed_items": [
            {
                "id": "stage_0_protocol_read",
                "status": "completed",
                "evidence": [
                    "docs/v27_sota_cer_breakthrough_plan_2026-08-10.md",
                    "docs/v27_reference_models_listening_math_review_2026-08-10.md",
                ],
            },
            {
                "id": "v27a_fireredasr2_aed",
                "status": "completed_no_go",
                "decision": "NO_GO_FIREREDASR2_KEEP_V5",
                "receipt": str(ROOT / "outputs" / "v27a_firered_evaluation" / "v27a_firered_completion_receipt.json"),
            },
        ],
        "next_action": {
            "candidate": "V27b_MossFormer2_SS_16K_CAMPP_separate_select",
            "action": "verify_official_source_license_revision_weights_and_offline_load_before_any_A_access",
        },
        "candidate_registry": str(REGISTRY_PATH),
        "a_access_ledger": str(LEDGER_PATH),
        "process_info": {
            "checked_at": utc_now(),
            "writer_pid": os.getpid(),
            "host": platform.node(),
            "active_v27_processes": process_snapshot(),
        },
        "writer": {
            "mode": "single_writer",
            "pid": os.getpid(),
            "host": platform.node(),
            "tool": "src/v27_campaign_state.py",
        },
        "failure_retries": {},
        "event_log": [],
    }


def initialize() -> None:
    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_PATH.exists():
        raise SystemExit(f"state already exists: {STATE_PATH}")
    atomic_write_json(STATE_PATH, initial_state())


def update_stage(args: argparse.Namespace) -> None:
    if not STATE_PATH.exists():
        raise SystemExit("campaign state does not exist; run init first")
    state = read_json(STATE_PATH)
    timestamp = utc_now()
    event: dict[str, Any] = {
        "timestamp": timestamp,
        "stage": args.stage,
        "status": args.status,
        "note": args.note or "",
    }
    if args.evidence:
        event["evidence"] = args.evidence
    if args.retry:
        retries = state.setdefault("failure_retries", {})
        retry_count = int(retries.get(args.stage, 0)) + 1
        retries[args.stage] = retry_count
        event["retry_count"] = retry_count
    if args.completed_id:
        item = {
            "id": args.completed_id,
            "status": args.completed_status or args.status,
            "decision": args.decision or "",
            "evidence": list(args.evidence or []),
        }
        completed = state.setdefault("completed_items", [])
        completed[:] = [row for row in completed if row.get("id") != args.completed_id]
        completed.append(item)
    if args.next_action:
        state["next_action"] = {
            "candidate": args.next_candidate or state.get("next_action", {}).get("candidate", ""),
            "action": args.next_action,
        }
    if args.status in {"in_progress", "pending"}:
        state["current_stage"] = args.stage
    state.setdefault("event_log", []).append(event)
    state["updated_at"] = timestamp
    state["process_info"] = {
        "checked_at": timestamp,
        "writer_pid": os.getpid(),
        "host": platform.node(),
        "active_v27_processes": process_snapshot(),
    }
    atomic_write_json(STATE_PATH, state)


def append_ledger(args: argparse.Namespace) -> None:
    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "timestamp": utc_now(),
        "candidate": args.candidate,
        "protocol_id": args.protocol,
        "dataset": "Dataset A",
        "access_type": args.access_type,
        "audio_inference_rows": args.audio_rows,
        "evaluation_rows": args.evaluation_rows,
        "purpose": args.purpose,
        "manifest": args.manifest,
        "raw_output": args.raw_output,
        "labels_read": args.labels_read,
        "evaluation_key_read": args.evaluation_key_read,
        "status": args.status,
        "receipt": args.receipt,
    }
    existing = LEDGER_PATH.read_text(encoding="utf-8") if LEDGER_PATH.exists() else ""
    atomic_write_text(LEDGER_PATH, existing + json.dumps(entry, ensure_ascii=False) + "\n")


def write_registry() -> None:
    registry = {
        "schema_version": 1,
        "campaign_id": "XH-202615-V27-CER-BREAKTHROUGH",
        "policy": "one candidate at a time; no Dataset A access before external source and identity gates",
        "candidates": [
            {
                "id": "V27a_FireRedASR2_AED",
                "status": "NO_GO",
                "receipt": str(ROOT / "outputs" / "v27a_firered_evaluation" / "v27a_firered_completion_receipt.json"),
                "reason": "helped_harmed, output_sanity, and batch1 efficiency gates failed",
            },
            {
                "id": "V27b_MossFormer2_SS_16K_CAMPP_separate_select",
                "status": "PRE_REGISTERED",
                "role": "conditional target-track selection for overlap/gray-zone only",
                "source": "ClearerVoice-Studio official MossFormer2_SS_16K route",
                "external_gate": [
                    "official code and checkpoint source",
                    "license and revision evidence",
                    "offline load",
                    "correct/wrong/random/zero enrollment contrast",
                    "target-absent non-empty rate <= 1%",
                    "target-only CER degradation < 0.005",
                ],
                "a_access": "not_allowed_until_external_gate_passes",
            },
            {
                "id": "V27c_conditional_TSE_or_SE_DiCoW",
                "status": "NOT_STARTED",
                "role": "research-only fallback after V27b no-go",
                "a_access": "not_allowed_until_new_external_evidence",
            },
        ],
    }
    atomic_write_json(REGISTRY_PATH, registry)


def register_candidate(args: argparse.Namespace) -> None:
    """Append one frozen candidate record without replacing historical entries."""

    if not REGISTRY_PATH.exists():
        raise SystemExit(f"candidate registry does not exist: {REGISTRY_PATH}")
    registry = read_json(REGISTRY_PATH)
    candidates = registry.setdefault("candidates", [])
    if any(row.get("id") == args.candidate for row in candidates):
        raise SystemExit(f"candidate already registered: {args.candidate}")
    candidates.append(
        {
            "id": args.candidate,
            "status": args.status,
            "decision": args.decision,
            "role": "single-audio enrollment-conditioned source gate",
            "repository": args.repository,
            "commit": args.commit,
            "receipt": args.receipt,
            "report": args.report,
            "reason": args.reason,
            "a_access": "not_allowed",
        }
    )
    registry["updated_at"] = utc_now()
    atomic_write_json(REGISTRY_PATH, registry)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("registry")
    register = sub.add_parser("register")
    register.add_argument("--candidate", required=True)
    register.add_argument("--status", required=True)
    register.add_argument("--decision", required=True)
    register.add_argument("--repository", required=True)
    register.add_argument("--commit", required=True)
    register.add_argument("--receipt", required=True)
    register.add_argument("--report", required=True)
    register.add_argument("--reason", required=True)
    update = sub.add_parser("update")
    update.add_argument("--stage", required=True)
    update.add_argument("--status", required=True)
    update.add_argument("--note", default="")
    update.add_argument("--evidence", nargs="*", default=[])
    update.add_argument("--retry", action="store_true")
    update.add_argument("--completed-id", default="")
    update.add_argument("--completed-status", default="")
    update.add_argument("--decision", default="")
    update.add_argument("--next-action", default="")
    update.add_argument("--next-candidate", default="")
    ledger = sub.add_parser("ledger")
    ledger.add_argument("--candidate", required=True)
    ledger.add_argument("--protocol", required=True)
    ledger.add_argument("--access-type", required=True)
    ledger.add_argument("--audio-rows", type=int, default=0)
    ledger.add_argument("--evaluation-rows", type=int, default=0)
    ledger.add_argument("--purpose", required=True)
    ledger.add_argument("--manifest", required=True)
    ledger.add_argument("--raw-output", required=True)
    ledger.add_argument("--labels-read", action="store_true")
    ledger.add_argument("--evaluation-key-read", action="store_true")
    ledger.add_argument("--status", required=True)
    ledger.add_argument("--receipt", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "init":
        initialize()
    elif args.command == "registry":
        write_registry()
    elif args.command == "register":
        register_candidate(args)
    elif args.command == "update":
        update_stage(args)
    elif args.command == "ledger":
        append_ledger(args)


if __name__ == "__main__":
    main()
