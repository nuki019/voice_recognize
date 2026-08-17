#!/usr/bin/env python3
"""Post-hoc label oracle over V5, FireRed raw, and P0l separated-track ASR.

This is deliberately not an inference candidate.  It opens Dataset-A labels
and selects the output with the lowest reference error on every positive row.
On a negative row it selects an already-existing empty output when available;
it does not invent a fourth reject action.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.metrics import cer_counts, normalize_text


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(r"D:\XH-202615_V30_p0b_waketrack\three_way_oracle_p0m_v1")
V5_PATH = REPO_ROOT / "work" / "v28_blind" / "v5_neutral.jsonl"
FIRERED_PATH = REPO_ROOT / "outputs" / "v27a_firered_shadow" / "raw.jsonl"
P0L_ROWS = Path(r"D:\XH-202615_V30_p0b_waketrack\separated_asr_p0l_v1\p0l_a_evaluation_rows.csv")
KEY_PATH = REPO_ROOT / "work" / "v25a_blind" / "evaluation_key.jsonl"
EXPECTED_HASHES = {
    V5_PATH: "3D78F8C471A5114F8C76187142AF33104257F9CE52A2EF01E85F5E145C40C8AD",
    FIRERED_PATH: "2628E820B2B593C5A69CB2AA2A2C5281BDE7095B6C044201117367699F8688E5",
    P0L_ROWS: "1244CD2398393872799D7A40D81C7A6C0F07ABB619D769C0282ACA6411EE324C",
    KEY_PATH: "94005E82F1B65017ED6E2913A22C382B618A84660049FECF124B7DEFB2B06ED9",
}
PRIORITY = {"v5": 0, "firered_raw": 1, "separated_track": 2}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite oracle receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def git_provenance() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=REPO_ROOT, text=True, encoding="utf-8", errors="replace").strip()
    return {"commit": commit, "dirty": bool(status), "status_entry_count": len(status.splitlines()) if status else 0}


def main() -> None:
    for path, expected in EXPECTED_HASHES.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"oracle input mismatch: {path}")
    receipt_path = OUTPUT_ROOT / "V30_P0M_THREE_WAY_ORACLE_RECEIPT.json"
    rows_path = OUTPUT_ROOT / "three_way_oracle_rows.csv"
    if receipt_path.exists() or rows_path.exists():
        raise RuntimeError(f"oracle artifacts already exist: {OUTPUT_ROOT}")

    v5_rows = read_jsonl(V5_PATH)
    v5 = {str(row["row_id"]): str(row.get("v5_text") or "") for row in v5_rows}
    separated_row_ids = {str(row["row_id"]) for row in v5_rows if bool(row.get("v5_rejected"))}
    fire = {str(row["row_id"]): str(row.get("text") or "") for row in read_jsonl(FIRERED_PATH)}
    with P0L_ROWS.open("r", encoding="utf-8-sig", newline="") as handle:
        p0l = {str(row["row_id"]): row for row in csv.DictReader(handle)}
    keys = read_jsonl(KEY_PATH)
    if not (len(v5) == len(fire) == len(p0l) == len(keys) == 1838):
        raise RuntimeError("oracle input row-count mismatch")

    output_rows: list[dict[str, Any]] = []
    selected = Counter()
    total_errors = total_chars = exact = false_accepts = 0
    v5_errors = fire_errors = 0
    for key in keys:
        row_id = str(key["row_id"])
        split = str(key["split"])
        reference = str(key.get("reference_text") or "")
        candidates = {
            "v5": v5[row_id],
            "firered_raw": fire[row_id],
        }
        separated_available = row_id in separated_row_ids
        if separated_available:
            candidates["separated_track"] = str(p0l[row_id]["separated_text"] or "")

        if split == "pos":
            scored = []
            for name, text in candidates.items():
                errors, chars = cer_counts(reference, text)
                scored.append((errors, PRIORITY[name], name, text))
                if name == "v5":
                    v5_errors += errors
                elif name == "firered_raw":
                    fire_errors += errors
            error_count, _, chosen, chosen_text = min(scored)
            ref_chars = cer_counts(reference, "")[1]
            total_errors += error_count
            total_chars += ref_chars
            exact += int(normalize_text(reference) == normalize_text(chosen_text))
        else:
            chosen, chosen_text = min(
                candidates.items(),
                key=lambda item: (int(bool(normalize_text(item[1]))), PRIORITY[item[0]]),
            )
            error_count = 0
            false_accepts += int(bool(normalize_text(chosen_text)))
        selected[f"{split}:{chosen}"] += 1
        output_rows.append({
            "row_id": row_id,
            "split": split,
            "reference_text": reference,
            "v5_text": candidates["v5"],
            "firered_raw_text": candidates["firered_raw"],
            "separated_available": "separated_track" in candidates,
            "separated_text": candidates.get("separated_track", ""),
            "oracle_source": chosen,
            "oracle_text": chosen_text,
            "oracle_errors": error_count if split == "pos" else "",
        })

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    with rows_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    cer = total_errors / total_chars
    rr = 1.0 - false_accepts / 474.0
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0M_THREE_WAY_LABEL_ORACLE_RECEIPT",
        "created_at": utc_now(),
        "status": "LABEL_ORACLE_COMPLETE_NOT_AN_INFERENCE_CANDIDATE",
        "definition": {
            "positive": "minimum character errors among available V5, FireRed raw, and separated-track outputs",
            "negative": "prefer an already-existing empty output; do not invent a reject action",
            "tie_break": ["v5", "firered_raw", "separated_track"],
        },
        "metrics": {
            "positive_rows": 1364,
            "negative_rows": 474,
            "errors": total_errors,
            "ref_chars": total_chars,
            "cer": cer,
            "exact_match": exact,
            "false_accepts": false_accepts,
            "rr": rr,
            "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
        },
        "reference_metrics": {
            "v5_errors": v5_errors,
            "v5_cer": v5_errors / total_chars,
            "firered_raw_errors": fire_errors,
            "firered_raw_cer": fire_errors / total_chars,
            "oracle_error_reduction_vs_v5": v5_errors - total_errors,
            "oracle_error_reduction_vs_firered_raw": fire_errors - total_errors,
        },
        "selection_counts": dict(sorted(selected.items())),
        "rows": {"path": str(rows_path), "sha256": sha256_file(rows_path), "count": len(output_rows)},
        "inputs": {str(path): expected for path, expected in EXPECTED_HASHES.items()},
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": git_provenance(),
        "formal_v5_modified": False,
        "submission_eligible": False,
        "dataset_a_labels_used_for_selection": True,
    }
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
