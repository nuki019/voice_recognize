from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.qwen_track_text_pipeline import text_guard_flags


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_nondestructive_text_terminal.json"


class R3TextTerminalFailure(RuntimeError):
    pass


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with _resolve(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    resolved = _resolve(path)
    spec = json.loads(resolved.read_text(encoding="utf-8"))
    terminal = spec.get("terminal", {})
    if terminal.get("terminal_id") != "D1_acoustic_admitted_nondestructive_selector":
        raise R3TextTerminalFailure("unexpected text-terminal identity")
    if terminal.get("binary_keep_reject_action") != "audit_or_rank_hint_only_never_remove_candidate":
        raise R3TextTerminalFailure("binary semantic decisions must not remove candidates")
    if terminal.get("qwen_reject_or_invalid_action") != "deterministic_existing_candidate_fallback":
        raise R3TextTerminalFailure("Qwen reject/invalid output must use a deterministic existing candidate")
    if len(set(terminal.get("source_priority", []))) != len(terminal.get("source_priority", [])):
        raise R3TextTerminalFailure("source priority contains duplicates")
    return spec, resolved, _sha256(resolved)


def finalize_acoustic_admitted_selection(
    acoustic_admitted: bool,
    candidates: Sequence[Mapping[str, Any]],
    qwen_proposed_id: str | None,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    terminal = spec["terminal"]
    proposed = str(qwen_proposed_id or "")
    if not acoustic_admitted:
        return {
            "content": "",
            "output_candidate_id": "",
            "decision": "acoustic_reject",
            "fallback_reason": "",
            "qwen_proposed_id": proposed,
            "eligible_candidate_ids": [],
            "guard_flags": {},
        }

    priority = {source: index for index, source in enumerate(terminal["source_priority"])}
    seen: set[str] = set()
    eligible: list[dict[str, Any]] = []
    guards: dict[str, list[str]] = {}
    for raw in candidates:
        candidate_id = str(raw.get("candidate_id") or "")
        source = str(raw.get("source") or "")
        text = str(raw.get("text") or "")
        if not candidate_id or candidate_id in seen:
            raise R3TextTerminalFailure("candidate IDs must be non-empty and unique")
        if source not in priority:
            raise R3TextTerminalFailure(f"unregistered candidate source: {source}")
        seen.add(candidate_id)
        flags = text_guard_flags(text)
        guards[candidate_id] = flags
        if not flags:
            eligible.append(
                {
                    "candidate_id": candidate_id,
                    "source": source,
                    "text": text,
                    "priority": priority[source],
                }
            )

    if not eligible:
        return {
            "content": "",
            "output_candidate_id": "",
            "decision": "all_intrinsic_candidates_invalid",
            "fallback_reason": "",
            "qwen_proposed_id": proposed,
            "eligible_candidate_ids": [],
            "guard_flags": guards,
        }

    chosen = next((row for row in eligible if row["candidate_id"] == proposed), None)
    fallback_reason = ""
    if chosen is None:
        chosen = min(eligible, key=lambda row: (row["priority"], row["candidate_id"]))
        fallback_reason = "qwen_reject_invalid_or_unregistered_id"
    return {
        "content": chosen["text"],
        "output_candidate_id": chosen["candidate_id"],
        "decision": "existing_candidate_selected",
        "fallback_reason": fallback_reason,
        "qwen_proposed_id": proposed,
        "eligible_candidate_ids": [row["candidate_id"] for row in eligible],
        "guard_flags": guards,
    }


def _verify_hash(path: str | Path, expected: str, label: str) -> None:
    observed = _sha256(path)
    if observed != str(expected).upper():
        raise R3TextTerminalFailure(f"{label} hash drift: {observed}")


def _git_state() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True)
    return {
        "commit": commit,
        "dirty": bool(status.strip()),
        "status_lines": len(status.splitlines()),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
    }


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise R3TextTerminalFailure(f"refusing to overwrite frozen receipt: {path}")
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def freeze(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    for label, item in spec["evidence"].items():
        _verify_hash(item["path"], item["sha256"], label)
    for protected, expected in spec["protected_files"].items():
        _verify_hash(protected, expected, protected)

    materialization_path = _resolve(spec["freeze"]["stage_c_materialization_receipt"])
    materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
    if materialization.get("role_key_access") != 0:
        raise R3TextTerminalFailure("full external-dev role key was already accessed")
    if materialization.get("external_test_access") != 0:
        raise R3TextTerminalFailure("external test was already accessed")
    if materialization.get("dataset_a_audio_access") != 0 or materialization.get("dataset_a_label_access") != 0:
        raise R3TextTerminalFailure("Dataset A was already accessed")

    bound_files = {
        "spec": {"path": str(path), "sha256": spec_sha},
        "document": {
            "path": str(_resolve(spec["freeze"]["document"])),
            "sha256": _sha256(spec["freeze"]["document"]),
        },
        "implementation": {
            "path": str(_resolve(spec["freeze"]["implementation"])),
            "sha256": _sha256(spec["freeze"]["implementation"]),
        },
        "tests": {
            "path": str(_resolve(spec["freeze"]["tests"])),
            "sha256": _sha256(spec["freeze"]["tests"]),
        },
    }
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_NONDESTRUCTIVE_TEXT_TERMINAL_FREEZE_RECEIPT",
        "status": "NONDESTRUCTIVE_TEXT_TERMINAL_FROZEN_BEFORE_FULL_EXTERNAL_DEV_ROLE_KEY_JOIN",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "terminal_id": spec["terminal"]["terminal_id"],
        "bound_files": bound_files,
        "evidence": spec["evidence"],
        "stage_c_materialization_receipt": {
            "path": str(materialization_path),
            "sha256": _sha256(materialization_path),
            "role_key_access": 0,
        },
        "protected_files": {key: _sha256(key) for key in spec["protected_files"]},
        "shared_stack_binding": spec["shared_stack_binding"],
        "git": _git_state(),
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    receipt_path = _resolve(spec["freeze"]["receipt"])
    _write_json_new(receipt_path, receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze the R3 non-destructive text terminal")
    parser.add_argument("command", choices=["validate", "freeze"])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze(args.spec)
    else:
        spec, path, sha = load_spec(args.spec)
        result = {"status": "VALID", "path": str(path), "sha256": sha, "terminal_id": spec["terminal"]["terminal_id"]}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
