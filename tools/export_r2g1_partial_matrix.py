"""Export the R2G1 partial A-adapted matrix without reopening Dataset-A labels.

The first evaluation attempt wrote the human-readable summary before the
aggregate receipt audit rejected the ``cer`` metric key.  This exporter keeps
that summary auditable while explicitly leaving unavailable fields blank.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.r2g1_wake_multiscale_window import sha256_file, write_json_new  # noqa: E402


def _atomic_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> str:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite existing matrix: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, encoding="utf-8", errors="replace"
    ).strip()


def export(output_root: str | Path) -> dict[str, Any]:
    root = Path(output_root)
    markdown_path = root / "R2G1_WAKE_MULTISCALE_EVALUATION.md"
    no_go_path = root / "R2G1_WAKE_MULTISCALE_EVALUATION_NO_GO_RECEIPT.json"
    if not markdown_path.is_file() or not no_go_path.is_file():
        raise RuntimeError("R2G1 partial evaluation artifacts are missing")
    no_go = json.loads(no_go_path.read_text(encoding="utf-8"))
    if no_go.get("status") != "NO_GO_TECHNICAL" or int(no_go.get("dataset_a_label_access_count", -1)) != 1:
        raise RuntimeError("unexpected R2G1 NO_GO receipt")

    partition = ""
    parsed: list[dict[str, Any]] = []
    for raw in markdown_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("## "):
            partition = line[3:].strip()
            continue
        if not line.startswith("|") or line.startswith("|---") or "candidate" in line.lower():
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 5 or partition not in {"all", "dev", "holdout"}:
            continue
        candidate, cer, rr, quality, false_accepts = cells
        parsed.append({
            "candidate": candidate,
            "partition": partition,
            "cer": float(cer),
            "rr": float(rr),
            "equal_weight_quality": float(quality),
            "negative_false_accepts": int(false_accepts),
        })
    if len(parsed) != 21:
        raise RuntimeError(f"partial matrix row drift: {len(parsed)}")

    v5_quality = {row["partition"]: row["equal_weight_quality"] for row in parsed if row["candidate"] == "V5"}
    fields = [
        "created_at", "commit", "protocol_id", "evidence_class", "candidate", "partition",
        "features", "threshold_or_regularization", "model_hash", "cer", "error_characters",
        "reference_characters", "rr", "negative_false_accepts", "equal_weight_quality",
        "bootstrap_replicates", "statistical_test", "runtime_seconds", "peak_vram_mb", "rss_mb",
        "decision",
    ]
    rows: list[dict[str, Any]] = []
    for item in parsed:
        candidate = str(item["candidate"])
        if candidate == "V5":
            decision = "BASELINE"
        elif float(item["equal_weight_quality"]) < float(v5_quality[item["partition"]]):
            decision = "NO_GO_QUALITY_NOT_IMPROVED"
        else:
            decision = "DIAGNOSTIC_POINT_ESTIMATE_ONLY"
        rows.append({
            "created_at": no_go.get("created_at", ""),
            "commit": _git_commit(),
            "protocol_id": no_go.get("protocol_id", ""),
            "evidence_class": "A_ADAPTED_POSTHOC_DIAGNOSTIC_PARTIAL",
            "candidate": candidate,
            "partition": item["partition"],
            "features": "R2G1 multiscale; CAM++; ERes2NetV2; CTC token attribution",
            "threshold_or_regularization": "frozen G1_high_recall; no post-join tuning",
            "model_hash": "see stage receipts",
            "cer": item["cer"],
            "error_characters": "",
            "reference_characters": "",
            "rr": item["rr"],
            "negative_false_accepts": item["negative_false_accepts"],
            "equal_weight_quality": item["equal_weight_quality"],
            "bootstrap_replicates": "",
            "statistical_test": "unavailable_after_receipt_audit_failure",
            "runtime_seconds": "",
            "peak_vram_mb": "",
            "rss_mb": "",
            "decision": decision,
        })

    matrix_path = root / "R2G1_WAKE_MULTISCALE_PARTIAL_EXPERIMENT_MATRIX.csv"
    matrix_sha = _atomic_csv(matrix_path, rows, fields)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_PARTIAL_EXPERIMENT_MATRIX_RECEIPT",
        "status": "PARTIAL_MATRIX_EXPORTED_AFTER_TECHNICAL_NO_GO",
        "created_at": no_go.get("created_at", ""),
        "protocol_id": no_go.get("protocol_id", ""),
        "evidence_class": "A_ADAPTED_POSTHOC_DIAGNOSTIC_PARTIAL",
        "matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(rows)},
        "markdown": {"path": str(markdown_path), "sha256": sha256_file(markdown_path)},
        "no_go": {"path": str(no_go_path), "sha256": sha256_file(no_go_path)},
        "dataset_a_label_access_count_by_exporter": 0,
        "unavailable_fields": ["error_characters", "reference_characters", "bootstrap_replicates", "statistical_test", "runtime_seconds", "peak_vram_mb", "rss_mb"],
        "formal_default_modified": False,
    }
    receipt_path = root / "R2G1_WAKE_MULTISCALE_PARTIAL_EXPERIMENT_MATRIX_RECEIPT.json"
    receipt_sha = write_json_new(receipt_path, receipt)
    return {"receipt": receipt, "sha256": receipt_sha}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(export(args.output_root), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
