"""V37d: externally frozen V28r OR high-confidence Qwen rescue."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from .v37_qwen_acoustic_presence import (
    ROOT,
    group_windows,
    presence_metrics,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_once,
    write_jsonl_once,
    writer_lock,
)


CONFIG_PATH = ROOT / "configs" / "v37d_qwen_v28r_or_rescue_pilot.json"
DEV_NAMES = {"qwen_dev_scores", "qwen_dev_score_receipt", "v28r_dev_candidate_rows"}
TEST_NEUTRAL_NAMES = {"qwen_test_scores", "qwen_test_score_receipt", "v28r_test_raw_neutral"}
TEST_LABEL_NAMES = {"test_recipes", "v28r_test_baseline"}
SEALED_FIELDS = {
    "case_id",
    "v28r_evidence",
    "v28r_raw_max",
    "v28r_presence",
    "qwen_log_odds",
    "qwen_presence",
    "combined_presence",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config() -> dict[str, Any]:
    value = read_json(CONFIG_PATH)
    if value.get("protocol_id") != "XH-202615-V37d-Qwen-V28r-OR-rescue-retrospective-v1":
        raise RuntimeError("unexpected V37d protocol")
    return value


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(str(cfg["output_root"]))


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected.upper():
        raise RuntimeError(f"{label} hash mismatch: {observed} != {expected}")


def verify_names(cfg: dict[str, Any], names: set[str]) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name in sorted(names):
        spec = cfg["inputs"][name]
        path = resolve(str(spec["path"]))
        require_hash(path, str(spec["sha256"]), name)
        checked[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    for relative, expected in cfg["protected_files"].items():
        require_hash(ROOT / relative, str(expected), f"protected {relative}")
    return checked


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
        "diff_stat": run("diff", "--stat"),
    }


def qwen_presence(log_odds: float, threshold: float) -> bool:
    return float(log_odds) >= float(threshold)


def combine_presence(v28r_presence: bool, qwen_value: bool) -> bool:
    return bool(v28r_presence or qwen_value)


def exact_v28r_rows(raw_path: Path, threshold: float, raw_floor: float) -> list[dict[str, Any]]:
    grouped = group_windows(read_jsonl(raw_path))
    expected = [f"case_{index:04d}" for index in range(len(grouped))]
    if list(grouped) != expected:
        raise RuntimeError("neutral raw case ids are not canonical")
    output: list[dict[str, Any]] = []
    for case_id in expected:
        rows = grouped[case_id]
        scores = sorted(float(row["correct_asnorm"]) for row in rows)
        top = scores[-min(2, len(scores)) :]
        evidence = sum(top) / len(top)
        raw_max = max(float(row["correct_raw"]) for row in rows)
        output.append({
            "case_id": case_id,
            "evidence": evidence,
            "raw_max": raw_max,
            "presence": bool(evidence >= threshold and raw_max >= raw_floor),
        })
    return output


def _predictions(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    return [{"case_id": str(row["case_id"]), "presence": int(bool(row[key]))} for row in rows]


def freeze_dev(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        checked = verify_names(cfg, DEV_NAMES)
        rule = cfg["decision_rule"]
        qwen_rows = read_jsonl(resolve(str(cfg["inputs"]["qwen_dev_scores"]["path"])))
        all_v28r = read_jsonl(resolve(str(cfg["inputs"]["v28r_dev_candidate_rows"]["path"])))
        v28r_rows = [row for row in all_v28r if row.get("candidate") == rule["v28r_rule"]]
        if len(qwen_rows) != 1920 or len(v28r_rows) != 1920:
            raise RuntimeError("unexpected dev row count")
        if any(left["case_id"] != right["case_id"] for left, right in zip(qwen_rows, v28r_rows, strict=True)):
            raise RuntimeError("dev ids are misaligned")
        combined: list[dict[str, Any]] = []
        rescued_target_present = 0
        for qwen, base in zip(qwen_rows, v28r_rows, strict=True):
            if float(base["threshold"]) != float(rule["v28r_threshold"]):
                raise RuntimeError("V28r dev threshold differs from frozen rule")
            base_presence = bool(base["presence"])
            q_presence = qwen_presence(float(qwen["log_odds"]), float(rule["qwen_log_odds_threshold"]))
            presence = combine_presence(base_presence, q_presence)
            if bool(base["target_present"]) and not base_presence and q_presence:
                rescued_target_present += 1
            combined.append({"case_id": base["case_id"], "presence": int(presence)})
        base_metrics = presence_metrics(_predictions(v28r_rows, "presence"), v28r_rows)
        combined_metrics = presence_metrics(combined, v28r_rows)
        observed = {
            "v28r_false_accepts": base_metrics["false_accepts"],
            "combined_false_accepts": combined_metrics["false_accepts"],
            "rescued_target_present": rescued_target_present,
            "v28r_target_only_recall": base_metrics["target_only_recall"],
            "combined_target_only_recall": combined_metrics["target_only_recall"],
            "v28r_complex_recall": base_metrics["complex_target_present_recall"],
            "combined_complex_recall": combined_metrics["complex_target_present_recall"],
        }
        expected = cfg["dev_pre_registration"]
        for name, value in observed.items():
            expected_name = f"expected_{name}"
            if expected_name in expected and abs(float(value) - float(expected[expected_name])) > 1e-12:
                raise RuntimeError(f"dev pre-registration mismatch for {name}: {value} != {expected[expected_name]}")
        write_json_once(root / "dev_selection_receipt.json", {
            "artifact_type": "v37d_dev_or_rescue_selection",
            "protocol_id": cfg["protocol_id"],
            "status": "SINGLE_OR_RESCUE_RULE_FROZEN_BEFORE_TEST_COMBINATION",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "historical_test_labels_read": False,
            "decision_rule": rule,
            "observed": observed,
            "v28r_metrics": base_metrics,
            "combined_metrics": combined_metrics,
            "inputs": checked,
            "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "source": {"path": str(Path(__file__)), "sha256": sha256_file(Path(__file__))},
            "git": git_state(),
        })


def seal_test(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    selection = root / "dev_selection_receipt.json"
    if not selection.is_file():
        raise RuntimeError("dev selection receipt required")
    sealed_path = root / "test_combined_predictions.jsonl"
    receipt_path = root / "test_combination_receipt.json"
    if sealed_path.exists() or receipt_path.exists():
        raise FileExistsError("test combination already sealed")
    with writer_lock(root):
        checked = verify_names(cfg, TEST_NEUTRAL_NAMES)
        rule = cfg["decision_rule"]
        score_receipt = read_json(resolve(str(cfg["inputs"]["qwen_test_score_receipt"]["path"])))
        if score_receipt.get("test_labels_read") is not False:
            raise RuntimeError("Qwen test score receipt is not label-free")
        if float(score_receipt["threshold"]) != float(rule["qwen_log_odds_threshold"]):
            raise RuntimeError("Qwen score threshold differs from V37d")
        qwen_rows = read_jsonl(resolve(str(cfg["inputs"]["qwen_test_scores"]["path"])))
        v28r_rows = exact_v28r_rows(
            resolve(str(cfg["inputs"]["v28r_test_raw_neutral"]["path"])),
            float(rule["v28r_threshold"]),
            float(rule["v28r_raw_floor"]),
        )
        if len(qwen_rows) != 1920 or len(v28r_rows) != 1920:
            raise RuntimeError("unexpected test row count")
        output: list[dict[str, Any]] = []
        for qwen, base in zip(qwen_rows, v28r_rows, strict=True):
            if qwen["case_id"] != base["case_id"]:
                raise RuntimeError("test ids are misaligned")
            q_presence = qwen_presence(float(qwen["log_odds"]), float(rule["qwen_log_odds_threshold"]))
            if int(bool(qwen["presence"])) != int(q_presence):
                raise RuntimeError("sealed Qwen presence differs from frozen likelihood threshold")
            output.append({
                "case_id": base["case_id"],
                "v28r_evidence": round(float(base["evidence"]), 10),
                "v28r_raw_max": round(float(base["raw_max"]), 10),
                "v28r_presence": int(bool(base["presence"])),
                "qwen_log_odds": float(qwen["log_odds"]),
                "qwen_presence": int(q_presence),
                "combined_presence": int(combine_presence(bool(base["presence"]), q_presence)),
            })
        prediction_hash = write_jsonl_once(sealed_path, output)
        write_json_once(receipt_path, {
            "artifact_type": "v37d_label_free_test_combination",
            "protocol_id": cfg["protocol_id"],
            "status": "HISTORICAL_TEST_COMBINATION_SEALED_BEFORE_LABEL_JOIN",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "historical_test_labels_read": False,
            "decision_rule": rule,
            "predictions": {"path": str(sealed_path), "sha256": prediction_hash, "rows": len(output)},
            "counts": {
                "v28r_presence": sum(row["v28r_presence"] for row in output),
                "qwen_presence": sum(row["qwen_presence"] for row in output),
                "combined_presence": sum(row["combined_presence"] for row in output),
                "qwen_only_rescues": sum(row["qwen_presence"] and not row["v28r_presence"] for row in output),
            },
            "inputs": checked,
            "dev_selection_receipt_sha256": sha256_file(selection),
            "config_sha256": sha256_file(CONFIG_PATH),
            "source_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        })


def evaluate(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    seal_receipt = root / "test_combination_receipt.json"
    if not seal_receipt.is_file():
        raise RuntimeError("sealed test combination receipt required")
    if (root / "evaluation_receipt.json").exists():
        raise FileExistsError("V37d evaluation already exists")
    with writer_lock(root):
        checked = verify_names(cfg, TEST_LABEL_NAMES)
        rows = read_jsonl(root / "test_combined_predictions.jsonl")
        if len(rows) != 1920 or any(set(row) != SEALED_FIELDS for row in rows):
            raise RuntimeError("sealed V37d prediction schema mismatch")
        recipes = read_jsonl(resolve(str(cfg["inputs"]["test_recipes"]["path"])))
        baseline_reference = read_jsonl(resolve(str(cfg["inputs"]["v28r_test_baseline"]["path"])))
        if len(recipes) != len(rows) or len(baseline_reference) != len(rows):
            raise RuntimeError("test label rows are misaligned")
        if any(str(ref["case_id"]) != row["case_id"] or int(bool(ref["presence"])) != row["v28r_presence"] for ref, row in zip(baseline_reference, rows, strict=True)):
            raise RuntimeError("recomputed V28r decisions differ from frozen test baseline")
        baseline = presence_metrics(_predictions(rows, "v28r_presence"), recipes)
        qwen = presence_metrics(_predictions(rows, "qwen_presence"), recipes)
        combined = presence_metrics(_predictions(rows, "combined_presence"), recipes)
        gates = {
            "fpr_le_0_01": combined["fpr"] <= float(cfg["historical_test_gates"]["fpr_max"]),
            "target_only_recall_above_v28r": combined["target_only_recall"] > baseline["target_only_recall"],
            "complex_recall_above_v28r": combined["complex_target_present_recall"] > baseline["complex_target_present_recall"],
        }
        decision = "PROMISING_REQUIRE_FRESH_EXTERNAL_TEST" if all(gates.values()) else "NO_GO_QWEN_V28R_OR_RESCUE"
        receipt = {
            "artifact_type": "v37d_retrospective_test_evaluation",
            "protocol_id": cfg["protocol_id"],
            "status": decision,
            "decision": decision,
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "historical_test_independent": False,
            "labels_joined_only_after_combination_seal": True,
            "v28r": baseline,
            "qwen_likelihood": qwen,
            "combined_or_rescue": combined,
            "delta_vs_v28r": {
                "false_accepts": combined["false_accepts"] - baseline["false_accepts"],
                "target_only_recall": combined["target_only_recall"] - baseline["target_only_recall"],
                "complex_target_present_recall": combined["complex_target_present_recall"] - baseline["complex_target_present_recall"],
            },
            "gates": gates,
            "inputs": checked,
            "test_combination_receipt_sha256": sha256_file(seal_receipt),
            "config_sha256": sha256_file(CONFIG_PATH),
            "source_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        write_json_once(root / "evaluation_receipt.json", receipt)
        report = (
            "# V37d V28r + Qwen 高置信 OR 救援回顾性结果\n\n"
            f"- 结论：`{decision}`\n"
            f"- V28r：FPR `{baseline['fpr']:.6f}` ({baseline['false_accepts']}/{baseline['target_absent_rows']})，"
            f"target-only `{baseline['target_only_recall']:.6f}`，complex `{baseline['complex_target_present_recall']:.6f}`。\n"
            f"- OR rescue：FPR `{combined['fpr']:.6f}` ({combined['false_accepts']}/{combined['target_absent_rows']})，"
            f"target-only `{combined['target_only_recall']:.6f}`，complex `{combined['complex_target_present_recall']:.6f}`。\n"
            "- Dataset A access：`0`。该 test 为已复用的历史外部集，若通过仍需新鲜外部 test。\n"
        )
        report_path = root / "REPORT.md"
        if report_path.exists():
            raise FileExistsError(report_path)
        report_path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-dev", "seal-test", "evaluate"))
    args = parser.parse_args()
    if args.command == "freeze-dev":
        freeze_dev(args)
    elif args.command == "seal-test":
        seal_test(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
