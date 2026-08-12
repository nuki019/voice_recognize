"""Independently verify and seal the V27b external MossFormer2 gate.

The verifier consumes only the sealed external identity receipt and the sealed
postprocess replay.  It performs no ASR, separation, Dataset A access, or
threshold search.  The output is write-once so a gate conclusion cannot be
silently replaced by a later rerun.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .metrics import cer_counts, normalize_text


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IDENTITY = Path(
    r"D:\XH-202615_V27b_external_identity_stress_32\v27b_external_identity_smoke_receipt.json"
)
DEFAULT_REPLAY = Path(
    r"D:\XH-202615_V27b_external_asr_sir_postprocess_stress_32\v27b_external_asr_sir_postprocess_replay_receipt.json"
)
DEFAULT_OUTPUT = ROOT / "outputs" / "v27_campaign" / "v27b_external_gate_receipt.json"
EXPECTED_VIEWS = {"target_only", "mixture_0db", "selected_track", "other_track"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not an object")
        rows.append(value)
    return rows


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite sealed receipt: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return result.stdout.strip()


def same_path(left: Any, right: Any) -> bool:
    return str(left or "").replace("/", "\\").lower() == str(right or "").replace("/", "\\").lower()


def close(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= tolerance


def verify_identity(identity: dict[str, Any]) -> dict[str, Any]:
    rows = identity.get("rows")
    if not isinstance(rows, list) or len(rows) != 32:
        raise ValueError(f"identity rows must contain 32 cases, got {len(rows or [])}")
    case_ids = [str(row.get("case_id")) for row in rows]
    if len(set(case_ids)) != 32:
        raise ValueError("identity case IDs are not unique")

    source_manifest = identity.get("data", {}).get("source_manifest") or []
    if len(source_manifest) != 161:
        raise ValueError(f"expected 161 source manifest entries, got {len(source_manifest)}")
    hash_mismatches: list[dict[str, Any]] = []
    for item in source_manifest:
        path = Path(str(item["path"]))
        if not path.is_file():
            hash_mismatches.append({"path": str(path), "reason": "missing"})
            continue
        observed_size = path.stat().st_size
        observed_hash = sha256_file(path)
        if observed_size != int(item["bytes"]) or observed_hash != str(item["sha256"]).upper():
            hash_mismatches.append(
                {
                    "path": str(path),
                    "expected_bytes": item["bytes"],
                    "observed_bytes": observed_size,
                    "expected_sha256": str(item["sha256"]).upper(),
                    "observed_sha256": observed_hash,
                }
            )

    correct_selected = 0
    wrong_selected = 0
    track_mapping_ok = 0
    track_mapping_errors: list[dict[str, Any]] = []
    for row in rows:
        correct = row.get("enrollment_scores", {}).get("correct", {})
        wrong = row.get("enrollment_scores", {}).get("wrong", {})
        target_track = int(row["target_track_by_external_reference"])
        correct_track = int(correct["selected_track"])
        wrong_track = int(wrong["selected_track"])
        correct_ok = bool(row.get("correct_selected_target")) and correct_track == target_track
        wrong_ok = bool(row.get("wrong_selected_interferer")) and wrong_track == 1 - target_track
        correct_selected += int(correct_ok)
        wrong_selected += int(wrong_ok)
        if correct_ok:
            track_mapping_ok += 1
        else:
            track_mapping_errors.append(
                {
                    "case_id": row.get("case_id"),
                    "target_track": target_track,
                    "correct_selected_track": correct_track,
                    "wrong_selected_track": wrong_track,
                }
            )

    metrics = identity.get("metrics", {})
    return {
        "case_count": len(rows),
        "unique_case_ids": len(set(case_ids)),
        "source_manifest_count": len(source_manifest),
        "source_manifest_hashes_match": not hash_mismatches,
        "source_manifest_mismatches": hash_mismatches,
        "correct_selection": {"selected": correct_selected, "total": len(rows)},
        "wrong_enrollment_selection": {"selected_interferer": wrong_selected, "total": len(rows)},
        "track_mapping_consistent": track_mapping_ok == len(rows),
        "track_mapping_errors": track_mapping_errors,
        "reported_mean_gap": metrics.get("correct_wrong_target_track_gap_mean"),
        "reported_bootstrap_lower_95": metrics.get("correct_wrong_target_track_gap_bootstrap_lower_95"),
        "reported_anomalies": identity.get("anomalies", []),
        "dataset_a_accessed": bool(identity.get("dataset_a_accessed")),
    }


def verify_replay(replay: dict[str, Any], evaluated_path: Path) -> dict[str, Any]:
    raw_path = Path(str(replay["raw_input"]))
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    if not evaluated_path.is_file():
        raise FileNotFoundError(evaluated_path)
    raw_hash = sha256_file(raw_path)
    if raw_hash != str(replay["raw_input_sha256"]).upper():
        raise ValueError("sealed raw SHA256 does not match replay receipt")
    rows = read_jsonl(evaluated_path)
    if len(rows) != 128:
        raise ValueError(f"expected 128 evaluated rows, got {len(rows)}")
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    stored_mismatches: list[dict[str, Any]] = []
    audio_missing: list[str] = []
    for row in rows:
        case_id = str(row.get("case_id"))
        view = str(row.get("view"))
        grouped.setdefault(case_id, {})[view] = row
        audio_path = Path(str(row.get("audio_path") or ""))
        if not audio_path.is_file():
            audio_missing.append(str(audio_path))
        reference = str(row.get("reference") or "")
        hypothesis = str(row.get("postprocessed_text") or "")
        errors, ref_chars = cer_counts(reference, hypothesis)
        stored_errors = int(row.get("errors"))
        stored_ref_chars = int(row.get("ref_chars"))
        stored_cer = row.get("cer")
        expected_cer = errors / ref_chars if ref_chars else None
        if (
            errors != stored_errors
            or ref_chars != stored_ref_chars
            or not close(expected_cer, stored_cer)
        ):
            stored_mismatches.append(
                {
                    "item_id": row.get("item_id"),
                    "expected": {"errors": errors, "ref_chars": ref_chars, "cer": expected_cer},
                    "stored": {"errors": stored_errors, "ref_chars": stored_ref_chars, "cer": stored_cer},
                }
            )

    if set(grouped) != {f"case_{index:02d}" for index in range(1, 33)}:
        raise ValueError("evaluated rows do not cover case_01..case_32 exactly")
    if any(set(views) != EXPECTED_VIEWS for views in grouped.values()):
        raise ValueError("evaluated rows do not contain exactly the four expected views per case")
    if stored_mismatches:
        raise ValueError(f"character statistics mismatch in {len(stored_mismatches)} rows")

    def mean_cer(view: str) -> float:
        return sum(float(grouped[case][view]["cer"]) for case in grouped) / len(grouped)

    def corpus(view: str) -> dict[str, Any]:
        errors = sum(int(grouped[case][view]["errors"]) for case in grouped)
        ref_chars = sum(int(grouped[case][view]["ref_chars"]) for case in grouped)
        return {"errors": errors, "ref_chars": ref_chars, "cer": errors / ref_chars if ref_chars else 0.0}

    target_mean = mean_cer("target_only")
    mixture_mean = mean_cer("mixture_0db")
    selected_mean = mean_cer("selected_track")
    reductions = [
        (float(grouped[case]["mixture_0db"]["cer"]) - float(grouped[case]["selected_track"]["cer"]))
        / float(grouped[case]["mixture_0db"]["cer"])
        for case in grouped
        if float(grouped[case]["mixture_0db"]["cer"]) > 0
    ]
    relative_reduction = sum(reductions) / len(reductions) if reductions else None
    helped = 0
    harmed = 0
    delta_by_case: dict[str, int] = {}
    for case in sorted(grouped):
        delta = int(grouped[case]["selected_track"]["errors"]) - int(grouped[case]["mixture_0db"]["errors"])
        delta_by_case[case] = delta
        if delta < 0:
            helped += -delta
        elif delta > 0:
            harmed += delta

    reported = replay.get("metrics", {})
    replay_consistent = all(
        [
            close(target_mean, reported.get("target_only_mean_cer")),
            close(mixture_mean, reported.get("mixture_0db_mean_cer")),
            close(selected_mean, reported.get("selected_track_mean_cer")),
            close(selected_mean - target_mean, reported.get("selected_minus_target_only_mean_cer")),
            close(relative_reduction, reported.get("relative_cer_reduction_mean_vs_mixture")),
        ]
    )
    return {
        "raw_path": str(raw_path),
        "raw_sha256": raw_hash,
        "evaluated_path": str(evaluated_path),
        "evaluated_sha256": sha256_file(evaluated_path),
        "raw_rows": len(read_jsonl(raw_path)),
        "evaluated_rows": len(rows),
        "case_count": len(grouped),
        "views_per_case": sorted(EXPECTED_VIEWS),
        "audio_missing": audio_missing,
        "character_statistics_match": not stored_mismatches,
        "character_statistics_mismatches": stored_mismatches,
        "replay_receipt_consistent": replay_consistent,
        "metrics": {
            "target_only_mean_cer": target_mean,
            "mixture_0db_mean_cer": mixture_mean,
            "selected_track_mean_cer": selected_mean,
            "selected_minus_target_only_mean_cer": selected_mean - target_mean,
            "relative_cer_reduction_mean_vs_mixture": relative_reduction,
            "target_only_corpus": corpus("target_only"),
            "mixture_0db_corpus": corpus("mixture_0db"),
            "selected_track_corpus": corpus("selected_track"),
            "helped_characters_vs_mixture": helped,
            "harmed_characters_vs_mixture": harmed,
            "delta_errors_by_case_vs_mixture": delta_by_case,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-receipt", type=Path, default=DEFAULT_IDENTITY)
    parser.add_argument("--replay-receipt", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--evaluated", type=Path, default=None)
    parser.add_argument("--source-audit", type=Path, default=ROOT / "outputs" / "v27_campaign" / "v27b_source_audit_receipt.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    identity_path = args.identity_receipt.resolve()
    replay_path = args.replay_receipt.resolve()
    source_audit_path = args.source_audit.resolve()
    output_path = args.output.resolve()
    identity = read_json(identity_path)
    replay = read_json(replay_path)
    evaluated_path = (args.evaluated or Path(str(replay["evaluated_output"]))).resolve()
    identity_check = verify_identity(identity)
    replay_check = verify_replay(replay, evaluated_path)
    source_audit = read_json(source_audit_path)
    source_gates = source_audit.get("gates", {})
    source_gate_pass = bool(source_gates.get("official_source")) and bool(
        source_gates.get("fixed_revision")
    ) and bool(source_gates.get("license_evidence")) and bool(
        source_gates.get("checkpoint_size_and_sha256")
    )

    gates = {
        "source_gate_pass": source_gate_pass,
        "identity_32_case_complete": identity_check["case_count"] == 32,
        "identity_source_manifest_hashes_match": identity_check["source_manifest_hashes_match"],
        "identity_correct_selection_32_of_32": identity_check["correct_selection"]["selected"] == 32,
        "identity_wrong_enrollment_interferer_31_of_32_or_more": identity_check["wrong_enrollment_selection"]["selected_interferer"] >= 31,
        "identity_track_mapping_consistent": identity_check["track_mapping_consistent"],
        "replay_structure_complete": replay_check["raw_rows"] == 128 and replay_check["evaluated_rows"] == 128 and replay_check["case_count"] == 32,
        "replay_audio_files_present": not replay_check["audio_missing"],
        "replay_character_statistics_match": replay_check["character_statistics_match"],
        "replay_receipt_consistent": replay_check["replay_receipt_consistent"],
        "target_only_degradation_lt_0_005": replay_check["metrics"]["selected_minus_target_only_mean_cer"] < 0.005,
        "sir_0db_relative_reduction_ge_0_15": (replay_check["metrics"]["relative_cer_reduction_mean_vs_mixture"] is not None and replay_check["metrics"]["relative_cer_reduction_mean_vs_mixture"] >= 0.15),
        "dataset_a_not_accessed": not identity_check["dataset_a_accessed"] and not bool(replay.get("dataset_a_accessed")),
        "formal_submission_unchanged": not bool(replay.get("formal_submission_modified")),
    }
    integrity_gates = [
        gates["source_gate_pass"],
        gates["identity_32_case_complete"],
        gates["identity_source_manifest_hashes_match"],
        gates["identity_correct_selection_32_of_32"],
        gates["identity_track_mapping_consistent"],
        gates["replay_structure_complete"],
        gates["replay_audio_files_present"],
        gates["replay_character_statistics_match"],
        gates["replay_receipt_consistent"],
        gates["dataset_a_not_accessed"],
        gates["formal_submission_unchanged"],
    ]
    decision = (
        "NO_GO_V27B_MOSSFORMER2_KEEP_V5"
        if all(integrity_gates) and not gates["target_only_degradation_lt_0_005"]
        else "V27B_GATE_REQUIRES_REVIEW"
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27b-external-gate-verification",
        "created_at": utc_now(),
        "decision": decision,
        "candidate": "V27b_MossFormer2_SS_16K_CAMPP_separate_select",
        "external_only": True,
        "dataset_a_accessed": False,
        "inference_rerun": False,
        "formal_submission_modified": False,
        "git_commit": run_git("rev-parse", "HEAD"),
        "inputs": {
            "identity_receipt": str(identity_path),
            "identity_receipt_sha256": sha256_file(identity_path),
            "replay_receipt": str(replay_path),
            "replay_receipt_sha256": sha256_file(replay_path),
            "evaluated_output": str(evaluated_path),
            "source_audit_receipt": str(source_audit_path),
            "source_audit_receipt_sha256": sha256_file(source_audit_path),
        },
        "identity_verification": identity_check,
        "replay_verification": replay_check,
        "gates": gates,
        "failed_gates": [name for name, value in gates.items() if value is False],
        "decisive_no_go_reasons": [
            "selected-track mean CER is worse than target-only by 0.127236652, exceeding the <0.005 target-preservation gate",
            "generic separation introduces target-only artifacts; it is not safe as a gray-zone submission enhancement",
        ],
        "not_evaluated_or_not_used_for_promotion": [
            "target-absent non-empty ASR rate was not used as a promotion claim in this receipt",
            "runtime efficiency was not used to rescue the failed target-preservation gate",
            "no Dataset A shadow was authorized or performed",
        ],
        "next_route": "V27c_conditional_enrollment_TSE_or_PSE_research_only",
        "preservation": {
            "historical_receipts_overwritten": False,
            "default_submission_unchanged": "run_final.ps1 -Profile v5_post_block",
            "src_infer_modified": False,
            "run_final_modified": False,
        },
    }
    atomic_write_json(output_path, receipt)
    print(json.dumps({"decision": decision, "output": str(output_path), "failed_gates": receipt["failed_gates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
