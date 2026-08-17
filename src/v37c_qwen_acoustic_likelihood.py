"""V37c Qwen likelihood gate over compact CAM++ evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from .v37_qwen_acoustic_presence import (
    ROOT,
    build_messages,
    feature_rows,
    presence_metrics,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_once,
    write_jsonl_atomic,
    write_jsonl_once,
    writer_lock,
)


CONFIG_PATH = ROOT / "configs" / "v37c_qwen_acoustic_likelihood_pilot.json"
SCORE_FIELDS = {"case_id", "logit0", "logit1", "log_odds", "presence", "input_tokens", "elapsed_ms"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cfg() -> dict[str, Any]:
    value = read_json(CONFIG_PATH)
    if value.get("protocol_id") != "XH-202615-V37c-Qwen-acoustic-likelihood-retrospective-pilot-v1":
        raise RuntimeError("unexpected V37c protocol")
    return value


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def output_root(config: dict[str, Any]) -> Path:
    return resolve(str(config["output_root"]))


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected.upper():
        raise RuntimeError(f"{label} hash mismatch: {observed} != {expected}")


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
        "diff_stat": run("diff", "--stat"),
    }


def verify(config: dict[str, Any], *, include_test_labels: bool) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, spec in config["inputs"].items():
        if name in {"test_recipes", "v28r_test_baseline"} and not include_test_labels:
            continue
        path = resolve(str(spec["path"]))
        require_hash(path, str(spec["sha256"]), name)
        checked[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    model = config["model"]
    receipt = resolve(str(model["verification_receipt"]))
    require_hash(receipt, str(model["verification_receipt_sha256"]), "model verification receipt")
    weight = resolve(str(model["local_dir"])) / str(model["weight_file"])
    require_hash(weight, str(model["weight_sha256"]), "Qwen model weight")
    for rel, expected in config["protected_files"].items():
        require_hash(ROOT / rel, str(expected), f"protected {rel}")
    return checked


def prepare(_: argparse.Namespace) -> None:
    config = cfg()
    root = output_root(config)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        checked = verify(config, include_test_labels=False)
        dev_features = feature_rows(resolve(str(config["inputs"]["dev_raw"]["path"])))
        test_features = read_jsonl(resolve(str(config["inputs"]["test_features_neutral"]["path"])))
        if [row["case_id"] for row in dev_features] != [f"case_{index:04d}" for index in range(1920)]:
            raise RuntimeError("dev feature ids differ from expected")
        if [row["case_id"] for row in test_features] != [f"case_{index:04d}" for index in range(1920)]:
            raise RuntimeError("test feature ids differ from expected")
        dev_path = root / "dev_features_neutral.jsonl"
        test_path = root / "test_features_neutral.jsonl"
        dev_hash = write_jsonl_once(dev_path, dev_features)
        test_hash = write_jsonl_once(test_path, test_features)
        write_json_once(root / "prepare_receipt.json", {
            "artifact_type": "v37c_qwen_likelihood_prepare",
            "protocol_id": config["protocol_id"],
            "status": "LIKELIHOOD_INPUTS_FROZEN",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "test_labels_read": False,
            "historical_test_independent": False,
            "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "inputs": checked,
            "neutral": {
                "dev": {"path": str(dev_path), "sha256": dev_hash, "rows": len(dev_features)},
                "test": {"path": str(test_path), "sha256": test_hash, "rows": len(test_features)},
            },
            "git": git_state(),
        })


def load_model(config: dict[str, Any]) -> tuple[Any, Any, Any, str]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    device = str(config["model"]["device"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    local_dir = resolve(str(config["model"]["local_dir"]))
    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        local_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    model.to(device).eval()
    return model, tokenizer, torch, device


def score_split(split: str) -> None:
    config = cfg()
    root = output_root(config)
    if not (root / "prepare_receipt.json").is_file():
        raise RuntimeError("prepare receipt required")
    if split == "test" and not (root / "threshold_receipt.json").is_file():
        raise RuntimeError("threshold must be frozen before test scoring")
    verify(config, include_test_labels=False)
    examples = read_json(resolve(str(config["inputs"]["calibration_examples"]["path"])))["examples"]
    features = read_jsonl(root / f"{split}_features_neutral.jsonl")
    threshold = None
    if split == "test":
        threshold = float(read_json(root / "threshold_receipt.json")["threshold"])
    partial = root / f"{split}_scores.partial.jsonl"
    sealed = root / f"{split}_scores.jsonl"
    receipt_path = root / f"{split}_score_receipt.json"
    if sealed.exists() or receipt_path.exists():
        raise FileExistsError(f"{split} score already sealed")
    rows = read_jsonl(partial) if partial.exists() else []
    if any(set(row) != SCORE_FIELDS for row in rows):
        raise RuntimeError("score partial schema mismatch")
    if [row["case_id"] for row in rows] != [row["case_id"] for row in features[: len(rows)]]:
        raise RuntimeError("score partial prefix mismatch")
    with writer_lock(root):
        model, tokenizer, torch, device = load_model(config)
        scoring = config["scoring"]
        batch_size = int(scoring["batch_size"])
        zero_id = int(scoring["zero_token_id"])
        one_id = int(scoring["one_token_id"])
        prefix = str(scoring["assistant_prefix"])
        started = time.monotonic()
        try:
            for offset in range(len(rows), len(features), batch_size):
                batch_features = features[offset : offset + batch_size]
                rendered = [
                    tokenizer.apply_chat_template(
                        build_messages(examples, feature),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    ) + prefix
                    for feature in batch_features
                ]
                encoded = tokenizer(rendered, return_tensors="pt", padding=True)
                token_counts = [int(value) for value in encoded.attention_mask.sum(dim=1).tolist()]
                if max(token_counts) > int(scoring["max_input_tokens"]):
                    raise RuntimeError("likelihood prompt exceeds token limit")
                inputs = encoded.to(device)
                batch_started = time.monotonic()
                with torch.inference_mode():
                    output = model(**inputs, use_cache=False, logits_to_keep=1)
                elapsed_ms = (time.monotonic() - batch_started) * 1000.0 / len(batch_features)
                logits = output.logits[:, -1, :]
                values0 = logits[:, zero_id].detach().float().cpu().tolist()
                values1 = logits[:, one_id].detach().float().cpu().tolist()
                for feature, tokens, value0, value1 in zip(batch_features, token_counts, values0, values1, strict=True):
                    log_odds = float(value1 - value0)
                    rows.append({
                        "case_id": feature["case_id"],
                        "logit0": round(float(value0), 7),
                        "logit1": round(float(value1), 7),
                        "log_odds": round(log_odds, 7),
                        "presence": None if threshold is None else int(log_odds >= threshold),
                        "input_tokens": tokens,
                        "elapsed_ms": round(elapsed_ms, 3),
                    })
                write_jsonl_atomic(partial, rows)
                print(f"V37c {split} likelihood {len(rows)}/{len(features)}", flush=True)
        finally:
            peak_allocated = float(torch.cuda.max_memory_allocated()) / (1024.0**2)
            peak_reserved = float(torch.cuda.max_memory_reserved()) / (1024.0**2)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        score_hash = write_jsonl_once(sealed, rows)
        partial.unlink(missing_ok=True)
        write_json_once(receipt_path, {
            "artifact_type": f"v37c_qwen_likelihood_{split}_score",
            "protocol_id": config["protocol_id"],
            "status": f"{split.upper()}_LIKELIHOOD_SCORES_SEALED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "test_labels_read": False,
            "threshold": threshold,
            "scores": {"path": str(sealed), "sha256": score_hash, "rows": len(rows)},
            "runtime": {
                "wall_seconds": time.monotonic() - started,
                "amortized_model_seconds": sum(float(row["elapsed_ms"]) for row in rows) / 1000.0,
                "cuda_peak_allocated_mb": peak_allocated,
                "cuda_peak_reserved_mb": peak_reserved,
            },
            "historical_test_independent": False,
            "git": git_state(),
        })


def threshold_for_max_false_accepts(absent_scores: list[float], maximum: int) -> float:
    ordered = sorted((float(value) for value in absent_scores), reverse=True)
    if not ordered:
        raise RuntimeError("no absent dev scores")
    if maximum < 0 or maximum >= len(ordered):
        raise ValueError("maximum false accepts out of range")
    if maximum == 0:
        return math.nextafter(ordered[0], math.inf)
    high = ordered[maximum - 1]
    low = ordered[maximum]
    if high == low:
        return math.nextafter(high, math.inf)
    return (high + low) / 2.0


def calibrate(_: argparse.Namespace) -> None:
    config = cfg()
    root = output_root(config)
    score_receipt = root / "dev_score_receipt.json"
    if not score_receipt.is_file():
        raise RuntimeError("sealed dev scores required")
    if (root / "threshold_receipt.json").exists():
        raise FileExistsError("threshold already frozen")
    scores = read_jsonl(root / "dev_scores.jsonl")
    recipes = read_jsonl(resolve(str(config["inputs"]["dev_recipes"]["path"])))
    examples = read_json(resolve(str(config["inputs"]["calibration_examples"]["path"])))["examples"]
    excluded = {str(row["case_id"]) for row in examples} if config["calibration"]["exclude_in_context_example_rows"] else set()
    absent = [
        float(score["log_odds"])
        for score, recipe in zip(scores, recipes, strict=True)
        if not bool(recipe["target_present"]) and score["case_id"] not in excluded
    ]
    threshold = threshold_for_max_false_accepts(absent, int(config["calibration"]["maximum_dev_false_accepts"]))
    predictions = [
        {"case_id": score["case_id"], "presence": int(float(score["log_odds"]) >= threshold)}
        for score in scores
    ]
    metrics = presence_metrics(predictions, recipes)
    write_json_once(root / "threshold_receipt.json", {
        "artifact_type": "v37c_qwen_likelihood_dev_threshold",
        "protocol_id": config["protocol_id"],
        "status": "DEV_THRESHOLD_FROZEN_BEFORE_TEST_SCORE",
        "created_at": utc_now(),
        "dataset_a_access_count": 0,
        "test_labels_read": False,
        "threshold": threshold,
        "maximum_dev_false_accepts": int(config["calibration"]["maximum_dev_false_accepts"]),
        "excluded_example_case_ids": sorted(excluded),
        "dev_metrics_including_examples": metrics,
        "dev_score_receipt_sha256": sha256_file(score_receipt),
        "git": git_state(),
    })


def evaluate(_: argparse.Namespace) -> None:
    config = cfg()
    root = output_root(config)
    score_receipt = root / "test_score_receipt.json"
    if not score_receipt.is_file():
        raise RuntimeError("sealed test scores required")
    checked = verify(config, include_test_labels=True)
    scores = read_jsonl(root / "test_scores.jsonl")
    if any(set(row) != SCORE_FIELDS or row["presence"] not in (0, 1) for row in scores):
        raise RuntimeError("test score schema invalid")
    recipes = read_jsonl(resolve(str(config["inputs"]["test_recipes"]["path"])))
    qwen = presence_metrics(scores, recipes)
    baseline_rows = read_jsonl(resolve(str(config["inputs"]["v28r_test_baseline"]["path"])))
    baseline = presence_metrics(
        [{"case_id": str(row["case_id"]), "presence": int(bool(row["presence"]))} for row in baseline_rows],
        recipes,
    )
    gates = {
        "fpr_le_0_01": qwen["fpr"] <= float(config["pilot_gates"]["target_absent_fpr_max"]),
        "complex_recall_above_v28r": qwen["complex_target_present_recall"] > baseline["complex_target_present_recall"],
        "target_only_recall_not_below_v28r": qwen["target_only_recall"] >= baseline["target_only_recall"],
    }
    decision = "PROMISING_REQUIRE_FRESH_EXTERNAL_TEST" if all(gates.values()) else "NO_GO_QWEN_LIKELIHOOD_GATE"
    receipt = {
        "artifact_type": "v37c_qwen_likelihood_retrospective_evaluation",
        "protocol_id": config["protocol_id"],
        "status": decision,
        "decision": decision,
        "created_at": utc_now(),
        "dataset_a_access_count": 0,
        "historical_test_independent": False,
        "labels_joined_only_after_test_score_seal": True,
        "threshold": read_json(root / "threshold_receipt.json")["threshold"],
        "qwen_likelihood": qwen,
        "v28r_top2_mean_baseline": baseline,
        "delta": {
            "false_accepts": qwen["false_accepts"] - baseline["false_accepts"],
            "target_only_recall": qwen["target_only_recall"] - baseline["target_only_recall"],
            "complex_target_present_recall": qwen["complex_target_present_recall"] - baseline["complex_target_present_recall"],
        },
        "gates": gates,
        "inputs": checked,
        "test_score_receipt_sha256": sha256_file(score_receipt),
        "git": git_state(),
    }
    write_json_once(root / "evaluation_receipt.json", receipt)
    report = (
        "# V37c Qwen likelihood 声学门回顾性结果\n\n"
        f"- 结论：`{decision}`\n"
        f"- Qwen likelihood：FPR `{qwen['fpr']:.6f}` ({qwen['false_accepts']}/{qwen['target_absent_rows']})，"
        f"target-only `{qwen['target_only_recall']:.6f}`，complex `{qwen['complex_target_present_recall']:.6f}`。\n"
        f"- V28r：FPR `{baseline['fpr']:.6f}` ({baseline['false_accepts']}/{baseline['target_absent_rows']})，"
        f"target-only `{baseline['target_only_recall']:.6f}`，complex `{baseline['complex_target_present_recall']:.6f}`。\n"
        "- Dataset A access：`0`。该 test 为历史复用，不是独立准入证据。\n"
    )
    report_path = root / "REPORT.md"
    if report_path.exists():
        raise FileExistsError(report_path)
    report_path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score-dev", "calibrate", "score-test", "evaluate"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "score-dev":
        score_split("dev")
    elif args.command == "calibrate":
        calibrate(args)
    elif args.command == "score-test":
        score_split("test")
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
