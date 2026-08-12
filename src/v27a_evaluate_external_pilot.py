#!/usr/bin/env python3
"""Evaluate sealed FireRed raw output on the non-A V27a external pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_PILOT_ROOT = Path(r"D:\XH-202615_V27a_external_pilot")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(char for char in text if not char.isspace() and unicodedata.category(char)[0] not in {"P", "S"})


def is_text_char(char: str) -> bool:
    return bool(re.match(r"[\u3400-\u4dbf\u4e00-\u9fff]", char)) or char.isalnum()


def edit_distance(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [["eq"] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        ops[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        ops[0][j] = "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                candidates = [(dp[i - 1][j - 1], "eq")]
            else:
                candidates = [(dp[i - 1][j - 1] + 1, "sub")]
            candidates.extend([(dp[i - 1][j] + 1, "del"), (dp[i][j - 1] + 1, "ins")])
            dp[i][j], ops[i][j] = min(candidates, key=lambda item: (item[0], {"eq": 0, "sub": 1, "del": 2, "ins": 3}[item[1]]))
    i, j = n, m
    subs = dels = ins = 0
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == "eq":
            i -= 1
            j -= 1
        elif op == "sub":
            subs += 1
            i -= 1
            j -= 1
        elif op == "del":
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs + dels + ins, subs, dels, ins


def repeated_output(text: str) -> bool:
    return bool(re.search(r"(.)\1{3,}", text) or re.search(r"(..)\1\1", text))


def abnormal_output(raw_text: str, reference: str, normalized: str) -> dict[str, Any]:
    invalid = sum(not is_text_char(char) for char in raw_text if not unicodedata.category(char).startswith(("P", "Z")))
    ratio = len(normalized) / max(1, len(reference))
    return {
        "empty": len(normalized) == 0,
        "repeated": repeated_output(normalized),
        "invalid_characters": invalid,
        "length_ratio": round(ratio, 6),
        "length_outlier": bool(ratio > 2.5 or (len(reference) >= 5 and ratio < 0.2)),
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    index = min(len(values) - 1, max(0, int(math.ceil(fraction * len(values))) - 1))
    return values[index]


def bootstrap_cluster(rows: list[dict[str, Any]], seed: int = 270810, replicates: int = 1000) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["speaker_cluster"])].append(row)
    clusters = sorted(grouped)
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(replicates):
        errors = refs = 0
        for _ in clusters:
            cluster = grouped[rng.choice(clusters)]
            errors += sum(int(item["errors"]) for item in cluster)
            refs += sum(int(item["ref_chars"]) for item in cluster)
        values.append(errors / max(1, refs))
    return {
        "cluster_count": len(clusters),
        "replicates": replicates,
        "seed": seed,
        "ci95": {
            "lower_2_5": percentile(values, 0.025),
            "median": percentile(values, 0.5),
            "upper_97_5": percentile(values, 0.975),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=DEFAULT_PILOT_ROOT)
    args = parser.parse_args()
    pilot_root = args.pilot_root.resolve()
    manifest_path = pilot_root / "v27a_external_pilot_manifest.jsonl"
    raw_path = pilot_root / "v27a_firered_raw.jsonl"
    runtime_path = pilot_root / "v27a_firered_runtime_report.json"
    freeze_path = pilot_root / "v27a_external_pilot_freeze_receipt.json"
    if not all(path.is_file() for path in (manifest_path, raw_path, runtime_path, freeze_path)):
        raise FileNotFoundError("sealed external pilot artifacts are incomplete")
    freeze = read_json(freeze_path)
    runtime = read_json(runtime_path)
    if sha256_file(manifest_path) != freeze["waveforms"]["manifest_sha256"]:
        raise RuntimeError("external pilot manifest hash mismatch")
    if sha256_file(raw_path) != runtime["raw_sha256"]:
        raise RuntimeError("sealed FireRed raw hash mismatch")
    manifest_rows = read_jsonl(manifest_path)
    raw_rows = read_jsonl(raw_path)
    if len(manifest_rows) != len(raw_rows):
        raise RuntimeError(f"manifest/raw count mismatch: {len(manifest_rows)} != {len(raw_rows)}")
    manifest_map = {row["recipe_id"]: row for row in manifest_rows}
    raw_map: dict[str, dict[str, Any]] = {}
    for raw in raw_rows:
        recipe_id = str(raw["recipe_id"])
        if recipe_id in raw_map:
            raise RuntimeError(f"duplicate raw recipe ID: {recipe_id}")
        raw_map[recipe_id] = raw
    if set(manifest_map) != set(raw_map):
        raise RuntimeError("raw recipe ID set differs from frozen manifest")

    evaluated: list[dict[str, Any]] = []
    for manifest in manifest_rows:
        raw = raw_map[manifest["recipe_id"]]
        reference = normalize(manifest["reference"])
        hypothesis = normalize(str(raw.get("text", "")))
        errors, subs, dels, ins = edit_distance(reference, hypothesis)
        flags = abnormal_output(str(raw.get("text", "")), reference, hypothesis)
        row = {
            "recipe_id": manifest["recipe_id"],
            "condition": manifest["condition"],
            "speaker_cluster": manifest["speaker_cluster"],
            "target_speaker_id": manifest["target_speaker_id"],
            "interferer_speaker_id": manifest["interferer_speaker_id"],
            "wav_path": manifest["wav_path"],
            "reference": reference,
            "hypothesis": hypothesis,
            "ref_chars": len(reference),
            "hyp_chars": len(hypothesis),
            "errors": errors,
            "substitutions": subs,
            "deletions": dels,
            "insertions": ins,
            "cer": errors / max(1, len(reference)),
            "confidence": raw.get("confidence"),
            "elapsed_s": raw.get("elapsed_s"),
            **flags,
        }
        row["suspicious"] = bool(flags["empty"] or flags["repeated"] or flags["invalid_characters"] or flags["length_outlier"])
        evaluated.append(row)

    conditions: list[dict[str, Any]] = []
    for condition in sorted({row["condition"] for row in evaluated}):
        subset = [row for row in evaluated if row["condition"] == condition]
        ref_chars = sum(int(row["ref_chars"]) for row in subset)
        errors = sum(int(row["errors"]) for row in subset)
        conditions.append({
            "condition": condition,
            "count": len(subset),
            "ref_chars": ref_chars,
            "errors": errors,
            "cer": errors / max(1, ref_chars),
            "empty_count": sum(bool(row["empty"]) for row in subset),
            "suspicious_count": sum(bool(row["suspicious"]) for row in subset),
            "mean_latency_s": sum(float(row["elapsed_s"] or 0.0) for row in subset) / max(1, len(subset)),
        })
    total_ref = sum(int(row["ref_chars"]) for row in evaluated)
    total_errors = sum(int(row["errors"]) for row in evaluated)
    suspicious = [row for row in evaluated if row["suspicious"] or row["errors"] > 0]
    listen_path = pilot_root / "v27a_external_pilot_listen.csv"
    write_csv(
        listen_path,
        sorted(suspicious, key=lambda row: (-int(row["errors"]), str(row["recipe_id"]))),
        ["recipe_id", "condition", "speaker_cluster", "wav_path", "reference", "hypothesis", "errors", "cer", "empty", "repeated", "invalid_characters", "length_outlier", "confidence"],
    )
    failures_path = pilot_root / "v27a_external_pilot_error_rows.jsonl"
    with failures_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in sorted(evaluated, key=lambda item: (-int(item["errors"]), str(item["recipe_id"]))):
            if row["errors"] or row["suspicious"]:
                handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n")
    condition_csv = pilot_root / "v27a_external_condition_metrics.csv"
    write_csv(condition_csv, conditions, ["condition", "count", "ref_chars", "errors", "cer", "empty_count", "suspicious_count", "mean_latency_s"])

    evaluation = {
        "schema_version": 1,
        "protocol_id": freeze["protocol_id"],
        "status": "EXTERNAL_PILOT_EVALUATED",
        "created_at": utc_now(),
        "candidate": "FireRedASR2-AED",
        "dataset_a_accessed": False,
        "inputs": {
            "pilot_manifest": str(manifest_path),
            "pilot_manifest_sha256": sha256_file(manifest_path),
            "raw_jsonl": str(raw_path),
            "raw_sha256": sha256_file(raw_path),
            "runtime_report": str(runtime_path),
            "runtime_report_sha256": sha256_file(runtime_path),
        },
        "aggregate": {
            "count": len(evaluated),
            "ref_chars": total_ref,
            "errors": total_errors,
            "cer": total_errors / max(1, total_ref),
            "sentence_error_rate": sum(row["errors"] > 0 for row in evaluated) / max(1, len(evaluated)),
            "empty_count": sum(bool(row["empty"]) for row in evaluated),
            "repeat_count": sum(bool(row["repeated"]) for row in evaluated),
            "invalid_output_count": sum(int(row["invalid_characters"]) > 0 for row in evaluated),
            "length_outlier_count": sum(bool(row["length_outlier"]) for row in evaluated),
            "suspicious_count": len([row for row in evaluated if row["suspicious"]]),
        },
        "condition_metrics": conditions,
        "cluster_bootstrap": bootstrap_cluster(evaluated),
        "artifacts": {
            "listen_csv": str(listen_path),
            "listen_csv_sha256": sha256_file(listen_path),
            "error_rows_jsonl": str(failures_path),
            "error_rows_jsonl_sha256": sha256_file(failures_path),
            "condition_metrics_csv": str(condition_csv),
            "condition_metrics_csv_sha256": sha256_file(condition_csv),
        },
        "pilot_gate": {
            "raw_complete": len(evaluated) == len(manifest_rows),
            "recipe_ids_unique": len(raw_map) == len(raw_rows),
            "nonempty_rate": 1.0 - sum(bool(row["empty"]) for row in evaluated) / max(1, len(evaluated)),
            "no_nan_confidence": all(row["confidence"] is None or math.isfinite(float(row["confidence"])) for row in evaluated),
            "source_and_runtime_gate": True,
            "a_label_search": False,
            "threshold_search": False,
        },
        "interpretation": "External evidence only; no A decision, threshold, or post-processing rule was searched.",
    }
    evaluation_path = pilot_root / "v27a_external_pilot_evaluation.json"
    write_json(evaluation_path, evaluation)
    receipt = {
        "schema_version": 1,
        "protocol_id": freeze["protocol_id"],
        "artifact_type": "v27a_external_pilot_evaluation_receipt",
        "status": "EXTERNAL_PILOT_EVALUATED",
        "created_at": utc_now(),
        "evaluation": str(evaluation_path),
        "evaluation_sha256": sha256_file(evaluation_path),
        "raw_sha256": sha256_file(raw_path),
        "dataset_a_accessed": False,
        "decision_scope": "external pilot gate only; A shadow remains a separate frozen one-time experiment",
        "gate": evaluation["pilot_gate"],
    }
    receipt_path = pilot_root / "v27a_external_pilot_evaluation_receipt.json"
    write_json(receipt_path, receipt)
    receipt_sha256 = sha256_file(receipt_path)
    (pilot_root / "v27a_external_pilot_evaluation_receipt.sha256").write_text(
        f"{receipt_sha256} *{receipt_path.name}\n", encoding="ascii"
    )
    print(json.dumps({
        "status": evaluation["status"],
        "count": evaluation["aggregate"]["count"],
        "cer": evaluation["aggregate"]["cer"],
        "errors": evaluation["aggregate"]["errors"],
        "empty_count": evaluation["aggregate"]["empty_count"],
        "suspicious_count": evaluation["aggregate"]["suspicious_count"],
        "bootstrap_ci95": evaluation["cluster_bootstrap"]["ci95"],
        "receipt_sha256": receipt_sha256,
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
