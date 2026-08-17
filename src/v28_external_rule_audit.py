"""Audit a finite, pre-registered presence-rule family on external evidence.

The V27h dev rows are used only to freeze a rule.  The V28 expanded external
test rows are read only after the dev choice is complete and are never used to
select a rule.  Dataset A and the competition inference path are unreachable.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import csv
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEV_ROOT = Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm")
TEST_ROOT = Path(r"D:\XH-202615_V28_expanded_external_presence_gate")
OUTPUT_ROOT = TEST_ROOT / "rule_audit"
PROTOCOL_ID = "XH-202615-V28-external-rule-audit-v1"
RAW_SCHEMA_FORBIDDEN = {"condition", "target_present", "speaker_id", "recipe_id", "reference", "label", "split", "pos", "neg", "cer"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    digest = hashlib.sha256()
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = canonical_json(row) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    os.replace(partial, path)
    return digest.hexdigest().upper()


def artifact(path: Path, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    if rows is not None:
        value["rows"] = rows
    return value


def cp_upper(successes: int, total: int, alpha: float = 0.05) -> float:
    if total <= 0:
        return 1.0
    if successes <= 0:
        return float(1.0 - alpha ** (1.0 / total))
    if successes >= total:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - alpha, successes + 1, total - successes))


def cluster_bootstrap(rows: list[dict[str, Any]], value_key: str, seed: int, replicates: int) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["cluster"])].append(float(row[value_key]))
    clusters = sorted(grouped)
    if not clusters:
        return {"clusters": 0, "replicates": 0, "ci95": [None, None], "mean": None}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        selected = rng.choice(clusters, size=len(clusters), replace=True)
        values = [value for cluster in selected for value in grouped[str(cluster)]]
        samples.append(float(np.mean(values)))
    values = np.asarray(samples, dtype=np.float64)
    return {
        "clusters": len(clusters),
        "replicates": len(samples),
        "mean": float(np.mean([v for values_ in grouped.values() for v in values_])),
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def load_external_rows(root: Path, split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if root == DEV_ROOT:
        recipe_path = root / "recipes" / "dev.jsonl"
        raw_path = root / "raw" / "dev" / "asnorm_raw.jsonl"
        eval_path = root / "calibration" / "dev_evaluated_rows.jsonl"
        raw_receipt_path = root / "raw" / "dev" / "asnorm_raw_receipt.json"
    else:
        recipe_path = root / "recipes.jsonl"
        raw_path = root / "raw" / "campp_asnorm_raw.jsonl"
        eval_path = root / "evaluation" / "evaluated_rows.jsonl"
        raw_receipt_path = root / "raw" / "raw_receipt.json"
    recipes = read_jsonl(recipe_path)
    raw = read_jsonl(raw_path)
    receipt = read_json(raw_receipt_path)
    raw_descriptor = receipt.get("raw_jsonl") or receipt.get("raw") or {}
    if sha256_file(raw_path) != str(raw_descriptor.get("sha256", "")).upper():
        raise RuntimeError(f"raw hash mismatch: {raw_path}")
    if raw and RAW_SCHEMA_FORBIDDEN & set(raw[0]):
        raise RuntimeError(f"forbidden fields in raw: {RAW_SCHEMA_FORBIDDEN & set(raw[0])}")
    # V27h sealed raw stores the primitive score and cohort statistics; V28
    # expanded raw stores the already-computed AS-Norm score.  Normalize both
    # sealed schemas in memory without changing either historical artifact.
    if raw and "correct_asnorm" not in raw[0]:
        for row in raw:
            row["correct_raw"] = float(row["correct_score"])
            row["correct_asnorm"] = 0.5 * (
                (float(row["correct_score"]) - float(row["correct_enrollment_cohort_mean"]))
                / max(float(row["correct_enrollment_cohort_std"]), 0.01)
                + (float(row["correct_score"]) - float(row["command_cohort_mean"]))
                / max(float(row["command_cohort_std"]), 0.01)
            )
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        by_case[str(row["case_id"])].append(row)
    evaluated = read_jsonl(eval_path)
    if len(evaluated) != len(recipes):
        raise RuntimeError(f"recipe/evaluation count mismatch for {root}")
    return recipes, evaluated, {"raw_path": raw_path, "raw_receipt_path": raw_receipt_path, "raw": raw, "by_case": by_case}


def rule_presence(rows: list[dict[str, Any]], rule: str, params: dict[str, Any]) -> bool:
    scores = np.asarray([float(row["correct_asnorm"]) for row in rows], dtype=np.float64)
    raw_scores = np.asarray([float(row["correct_raw"]) for row in rows], dtype=np.float64)
    threshold = float(params["threshold"])
    raw_floor = float(params["raw_floor"])
    if rule == "max_raw":
        evidence = float(np.max(scores)) >= threshold
    elif rule == "top2_mean":
        evidence = float(np.mean(np.sort(scores)[-min(2, len(scores)) :])) >= threshold
    elif rule == "top3_mean":
        evidence = float(np.mean(np.sort(scores)[-min(3, len(scores)) :])) >= threshold
    elif rule == "two_adjacent":
        ordered = sorted((float(row["window_index"]), float(row["correct_asnorm"])) for row in rows)
        evidence = any(a >= threshold and b >= threshold for (_, a), (_, b) in zip(ordered, ordered[1:], strict=False))
    elif rule == "sidak_max":
        # A fixed reference threshold is adjusted upward using the number of
        # windows.  The dev selection compares only this pre-registered family.
        n = max(1, len(scores))
        adjusted = threshold + float(params["sidak_coefficient"]) * math.log(n)
        evidence = float(np.max(scores)) >= adjusted
    else:
        raise ValueError(rule)
    return bool(evidence and np.max(raw_scores) >= raw_floor)


def rule_evidence(rows: list[dict[str, Any]], rule: str, params: dict[str, Any]) -> float:
    scores = np.asarray([float(row["correct_asnorm"]) for row in rows], dtype=np.float64)
    if rule == "max_raw":
        return float(np.max(scores))
    if rule == "top2_mean":
        return float(np.mean(np.sort(scores)[-min(2, len(scores)) :]))
    if rule == "top3_mean":
        return float(np.mean(np.sort(scores)[-min(3, len(scores)) :]))
    if rule == "two_adjacent":
        ordered = sorted((int(row["window_index"]), float(row["correct_asnorm"])) for row in rows)
        if len(ordered) < 2:
            return float("-inf")
        return float(max(min(left[1], right[1]) for left, right in zip(ordered, ordered[1:], strict=False)))
    if rule == "sidak_max":
        return float(np.max(scores) - float(params["sidak_coefficient"]) * math.log(max(1, len(scores))))
    raise ValueError(rule)


def derive_threshold(
    dev_recipes: list[dict[str, Any]],
    dev_raw: dict[str, Any],
    rule: str,
    params: dict[str, Any],
    target_fpr: float,
) -> float:
    # Thresholds are derived only from dev target-absent rows.  Candidate rule
    # shape is fixed before this function is called.
    absent_cases = [
        (index, recipe)
        for index, recipe in enumerate(dev_recipes)
        if not bool(recipe["target_present"])
    ]
    if not absent_cases:
        raise RuntimeError("dev has no target-absent rows")
    raw_by_case = dev_raw["by_case"]
    evidence = []
    for index, _recipe in absent_cases:
        case_id = f"dev_case_{index:04d}"
        evidence.append(rule_evidence(raw_by_case[case_id], rule, params))
    ordered = np.sort(np.asarray(evidence, dtype=np.float64))[::-1]
    allowed = int(math.floor(len(ordered) * target_fpr))
    if allowed >= len(ordered):
        return float(params.get("threshold", 0.0))
    return float(np.nextafter(ordered[allowed], np.inf))


def evaluate_rule(recipes: list[dict[str, Any]], eval_rows: list[dict[str, Any]], raw_info: dict[str, Any], rule: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_by_case: dict[str, list[dict[str, Any]]] = raw_info["by_case"]
    output: list[dict[str, Any]] = []
    for index, (recipe, evaluated) in enumerate(zip(recipes, eval_rows, strict=True)):
        case_id = str(evaluated["case_id"])
        raw_rows = rows_by_case[case_id]
        decision = rule_presence(raw_rows, rule, params)
        output.append({
            "case_id": case_id,
            "condition": str(recipe["condition"]),
            "target_present": bool(recipe["target_present"]),
            "cluster": str(evaluated.get("cluster") or evaluated.get("speaker_id") or (recipe.get("target") or recipe["enrollment"])["speaker_id"]),
            "window_count": len(raw_rows),
            "correct_asnorm_top1": float(max(float(row["correct_asnorm"]) for row in raw_rows)),
            "correct_raw_top1": float(max(float(row["correct_raw"]) for row in raw_rows)),
            "presence": decision,
            "rule": rule,
            "threshold": float(params["threshold"]),
            "raw_floor": float(params["raw_floor"]),
        })
    present = [row for row in output if row["target_present"]]
    target_only = [row for row in output if row["condition"] == "target_only"]
    absent = [row for row in output if not row["target_present"]]
    complex_present = [row for row in present if row["condition"] != "target_only"]
    false_accepts = sum(bool(row["presence"]) for row in absent)
    metrics = {
        "rows": len(output),
        "target_present": len(present),
        "target_absent": len(absent),
        "target_only_recall": float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0,
        "complex_recall": float(np.mean([row["presence"] for row in complex_present])) if complex_present else 0.0,
        "target_present_recall": float(np.mean([row["presence"] for row in present])) if present else 0.0,
        "false_accepts": false_accepts,
        "fpr": false_accepts / max(1, len(absent)),
        "cp_upper_95": cp_upper(false_accepts, len(absent)),
        "bootstrap_present": cluster_bootstrap([{"cluster": row["cluster"], "value": float(row["presence"])} for row in present], "value", 20260813, 2000),
        "bootstrap_absent": cluster_bootstrap([{"cluster": row["cluster"], "value": float(row["presence"])} for row in absent], "value", 20260814, 2000),
    }
    return output, metrics


def git_state() -> dict[str, Any]:
    import subprocess

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    return {"commit": commit, "dirty": bool(dirty), "diff_stat": subprocess.run(["git", "diff", "--stat"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dev-freeze", "test-verify"])
    args = parser.parse_args()
    if args.command == "dev-freeze":
        if OUTPUT_ROOT.exists():
            raise FileExistsError(OUTPUT_ROOT)
        dev_recipes, dev_eval, dev_raw = load_external_rows(DEV_ROOT, "dev")
        target_fpr = 0.01
        candidates = [
            ("max_raw", {"threshold": 2.48622275668442, "raw_floor": 0.34}),
            ("top2_mean", {"threshold": 2.48622275668442, "raw_floor": 0.34}),
            ("top3_mean", {"threshold": 2.48622275668442, "raw_floor": 0.34}),
            ("two_adjacent", {"threshold": 2.48622275668442, "raw_floor": 0.34}),
            ("sidak_max", {"threshold": 2.48622275668442, "raw_floor": 0.34, "sidak_coefficient": 0.05}),
        ]
        candidate_rows = []
        candidate_details = {}
        for rule, base_params in candidates:
            params = dict(base_params)
            params["threshold"] = derive_threshold(dev_recipes, dev_raw, rule, params, target_fpr)
            rows, metrics = evaluate_rule(dev_recipes, dev_eval, dev_raw, rule, params)
            candidate_rows.extend({"dataset": "dev", **row} for row in rows)
            candidate_details[rule] = {"params": params, "metrics": metrics}
        # Fixed selection: FPR upper bound first, then complex recall, then
        # target-only recall. No V28 test values are read here.
        eligible = [
            (rule, details)
            for rule, details in candidate_details.items()
            if details["metrics"]["cp_upper_95"] <= 0.01
        ]
        selected = max(eligible, key=lambda item: (item[1]["metrics"]["complex_recall"], item[1]["metrics"]["target_only_recall"]))[0] if eligible else None
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
        dev_rows_path = OUTPUT_ROOT / "dev_candidate_rows.jsonl"
        dev_rows_sha = write_jsonl(dev_rows_path, candidate_rows)
        freeze = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "artifact_type": "v28_external_rule_dev_freeze",
            "status": "DEV_RULE_FROZEN",
            "created_at": utc_now(),
            "dataset_a_accessed": False,
            "src_infer_imported": False,
            "formal_submission_modified": False,
            "selection_data": "V27h external dev only",
            "test_accessed_during_selection": False,
            "candidate_family": [rule for rule, _ in candidates],
            "candidate_details": candidate_details,
            "selected_rule": selected,
            "selection_order": "CP upper <= 0.01, then complex recall, then target-only recall; no test/A values",
            "dev_inputs": {"recipes": artifact(DEV_ROOT / "recipes" / "dev.jsonl", len(dev_recipes)), "raw": artifact(dev_raw["raw_path"], len(dev_raw["raw"])), "raw_receipt": artifact(dev_raw["raw_receipt_path"])},
            "candidate_rows": {"path": str(dev_rows_path), "sha256": dev_rows_sha, "rows": len(candidate_rows)},
            "git": git_state(),
        }
        write_json(OUTPUT_ROOT / "dev_freeze_receipt.json", freeze)
        print(json.dumps({"status": freeze["status"], "selected_rule": selected, "candidates": candidate_details, "receipt": str(OUTPUT_ROOT / "dev_freeze_receipt.json")}, ensure_ascii=False, indent=2))
    else:
        freeze_path = OUTPUT_ROOT / "dev_freeze_receipt.json"
        if not freeze_path.is_file():
            raise FileNotFoundError(freeze_path)
        freeze = read_json(freeze_path)
        selected = freeze.get("selected_rule")
        if not selected:
            raise RuntimeError("no dev candidate satisfies CP upper-bound gate; test verification is not permitted")
        test_recipes, test_eval, test_raw = load_external_rows(TEST_ROOT, "test")
        params = dict(freeze["candidate_details"][selected]["params"])
        rows, metrics = evaluate_rule(test_recipes, test_eval, test_raw, selected, params)
        eval_path = OUTPUT_ROOT / "test_selected_rows.jsonl"
        eval_sha = write_jsonl(eval_path, rows)
        receipt = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "artifact_type": "v28_external_rule_locked_test_verification",
            "status": "TEST_RULE_VERIFIED",
            "created_at": utc_now(),
            "dataset_a_accessed": False,
            "src_infer_imported": False,
            "formal_submission_modified": False,
            "dev_freeze": artifact(freeze_path),
            "test_selection_after_freeze": True,
            "selected_rule": selected,
            "params": params,
            "test_inputs": {"recipes": artifact(TEST_ROOT / "recipes.jsonl", len(test_recipes)), "raw": artifact(test_raw["raw_path"], len(test_raw["raw"])), "raw_receipt": artifact(test_raw["raw_receipt_path"])},
            "metrics": metrics,
            "gates": {
                "target_absent_count_ge_600": metrics["target_absent"] >= 600,
                "cp_upper_le_0_01": metrics["cp_upper_95"] <= 0.01,
                "target_only_recall_ge_0_97": metrics["target_only_recall"] >= 0.97,
                "complex_recall_ge_0_90": metrics["complex_recall"] >= 0.90,
            },
            "rows": {"path": str(eval_path), "sha256": eval_sha, "rows": len(rows)},
            "git": git_state(),
            "decision": "GO_TO_V28_PROFILE_A_SHADOW_PREP" if metrics["cp_upper_95"] <= 0.01 and metrics["target_only_recall"] >= 0.97 and metrics["complex_recall"] >= 0.90 else "NO_GO_RULE_FAMILY_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        }
        write_json(OUTPUT_ROOT / "test_verification_receipt.json", receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
