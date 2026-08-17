"""V27f external-only CAM++ cohort presence gate.

V27e established a strong target-vs-wrong-enrollment identity gap but left a
3.125% target-absent false-positive rate.  V27f adds one pre-registered,
train-only cohort reference.  It does not tune V27e thresholds, synthesize
audio, call ASR, or access Dataset A.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer
from .v27e_external_campp_sliding_target_evidence import artifact
from .v27e_external_campp_sliding_target_evidence import atomic_json
from .v27e_external_campp_sliding_target_evidence import canonical_jsonl
from .v27e_external_campp_sliding_target_evidence import cluster_bootstrap
from .v27e_external_campp_sliding_target_evidence import load_frozen_embeddings
from .v27e_external_campp_sliding_target_evidence import read_json
from .v27e_external_campp_sliding_target_evidence import read_jsonl
from .v27e_external_campp_sliding_target_evidence import sha256_file
from .v27e_external_campp_sliding_target_evidence import memory_snapshot


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27f_external_camp_cohort_presence_gate_protocol.json"
V27F_ROOT = Path(r"D:\XH-202615_V27f_external_camp_cohort_presence_gate")
V27D_ROOT = Path(r"D:\XH-202615_V27d_phase_consistent_pse")
V27C_ROOT = Path(r"D:\XH-202615_V27c_external_pse")
V27E_ROOT = Path(r"D:\XH-202615_V27e_external_campp_sliding_target_evidence")
SOURCE_RECIPE = V27D_ROOT / "recipes" / "test.jsonl"
SOURCE_MANIFEST = V27D_ROOT / "test_source_manifest.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config() -> dict[str, Any]:
    value = read_json(CONFIG)
    if value.get("protocol_id") != "XH-202615-V27f-external-campp-cohort-presence-gate-v1":
        raise RuntimeError("unexpected V27f protocol id")
    return value


def validate_boundary(config: dict[str, Any]) -> None:
    boundary = config["dataset_boundary"]
    if sha256_file(SOURCE_RECIPE) != boundary["source_recipe_sha256"]:
        raise RuntimeError("V27f source recipe hash mismatch")
    if sha256_file(SOURCE_MANIFEST) != boundary["source_manifest_sha256"]:
        raise RuntimeError("V27f source manifest hash mismatch")
    window_path = Path(boundary["window_manifest"])
    key_path = Path(boundary["inference_key"])
    if sha256_file(window_path) != boundary["window_manifest_sha256"]:
        raise RuntimeError("V27e window manifest hash mismatch")
    if sha256_file(key_path) != boundary["inference_key_sha256"]:
        raise RuntimeError("V27e inference key hash mismatch")


def freeze(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    if V27F_ROOT.exists() and any(V27F_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite V27f root: {V27F_ROOT}")
    embeddings = load_frozen_embeddings()
    cohort = list(config["fixed_cohort"]["keys"])
    if len(cohort) != 16 or len(set(cohort)) != 16:
        raise RuntimeError("V27f cohort must contain exactly 16 unique keys")
    if any(key not in embeddings for key in cohort):
        raise RuntimeError("V27f cohort key missing from frozen embeddings")
    if any("::train/" not in key for key in cohort):
        raise RuntimeError("V27f cohort contains a non-train enrollment")
    recipes = read_jsonl(SOURCE_RECIPE)
    test_speakers = {
        str(role_value["speaker_id"])
        for row in recipes
        for role in ("target", "enrollment", "wrong_enrollment")
        if (role_value := row.get(role))
    }
    cohort_speakers = {key.split("/", 3)[2] for key in cohort}
    if test_speakers & cohort_speakers:
        raise RuntimeError("V27f cohort overlaps test target speakers")
    V27F_ROOT.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27f_external_cohort_presence_protocol_freeze",
        "status": "FROZEN_EXTERNAL_COHORT_PROTOCOL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "source_recipe": artifact(SOURCE_RECIPE, rows=len(recipes)),
        "source_manifest": artifact(SOURCE_MANIFEST),
        "window_manifest": artifact(Path(config["dataset_boundary"]["window_manifest"])),
        "inference_key": artifact(Path(config["dataset_boundary"]["inference_key"])),
        "base_embeddings": {
            "array": artifact(V27C_ROOT / "embeddings.npz"),
            "manifest": artifact(V27C_ROOT / "embeddings_manifest.json"),
        },
        "fixed_cohort": {
            "keys": cohort,
            "speaker_ids": sorted(cohort_speakers),
            "test_role_speakers": sorted(test_speakers),
            "test_overlap": sorted(test_speakers & cohort_speakers),
        },
        "scoring": config["scoring"],
        "raw_labels_joined": False,
    }
    atomic_json(V27F_ROOT / "protocol_freeze_receipt.json", receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "cohort": len(cohort), "test_speakers": len(test_speakers), "receipt": str(V27F_ROOT / "protocol_freeze_receipt.json")}, ensure_ascii=False, indent=2))


def smoke(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_receipt = V27F_ROOT / "protocol_freeze_receipt.json"
    if not freeze_receipt.is_file():
        raise FileNotFoundError("V27f freeze must complete before smoke")
    output = V27F_ROOT / "smoke" / "cohort_presence_smoke_receipt.json"
    if output.exists():
        raise FileExistsError(output)
    import torch

    window_rows = read_jsonl(Path(config["dataset_boundary"]["window_manifest"]))[:4]
    paths = [Path(row["path"]) for row in window_rows]
    embeddings = load_frozen_embeddings()
    cohort = [embeddings[key] for key in config["fixed_cohort"]["keys"]]
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    diffs = []
    for path in paths:
        left = first[str(path.resolve())].detach().cpu().numpy()
        right = second[str(path.resolve())].detach().cpu().numpy()
        diffs.append(float(np.max(np.abs(left - right))))
    sample_embedding = first[str(paths[0].resolve())].detach().cpu().numpy()
    cohort_scores = [float(np.dot(sample_embedding, value)) for value in cohort]
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27f_external_cohort_presence_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "window_count": len(paths),
        "cohort_count": len(cohort),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "cohort_score_finite": bool(np.isfinite(cohort_scores).all()),
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "batch_details": scorer.last_batch_details,
        "torch_cuda": bool(torch.cuda.is_available()),
    }
    atomic_json(output, receipt, refuse_existing=True)
    if receipt["status"] != "SMOKE_PASS" or not receipt["cohort_score_finite"]:
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def raw(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_receipt_path = V27F_ROOT / "protocol_freeze_receipt.json"
    smoke_path = V27F_ROOT / "smoke" / "cohort_presence_smoke_receipt.json"
    if not freeze_receipt_path.is_file() or not smoke_path.is_file():
        raise FileNotFoundError("V27f freeze and smoke must pass before raw")
    smoke_receipt = read_json(smoke_path)
    if smoke_receipt.get("status") != "SMOKE_PASS":
        raise RuntimeError("V27f smoke did not pass")
    raw_root = V27F_ROOT / "raw"
    raw_path = raw_root / "cohort_presence_raw.jsonl"
    raw_receipt_path = raw_root / "cohort_presence_raw_receipt.json"
    if raw_path.exists() or raw_receipt_path.exists():
        raise FileExistsError("refusing to overwrite V27f raw artifacts")
    import psutil
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    embeddings = load_frozen_embeddings()
    cohort_keys = list(config["fixed_cohort"]["keys"])
    cohort = np.stack([embeddings[key] for key in cohort_keys], axis=0)
    window_rows = read_jsonl(Path(config["dataset_boundary"]["window_manifest"]))
    inference_keys = {str(row["case_id"]): row for row in read_jsonl(Path(config["dataset_boundary"]["inference_key"]))}
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    paths = [Path(row["path"]) for row in window_rows]
    window_embeddings: dict[str, np.ndarray] = {}
    batch_details: list[dict[str, Any]] = []
    inference_started = time.perf_counter()
    for offset in range(0, len(paths), int(args.batch_size)):
        chunk = paths[offset : offset + int(args.batch_size)]
        chunk_started = time.perf_counter()
        values = scorer.embed_many(chunk)
        batch_details.append({"offset": offset, "count": len(chunk), "elapsed_s": round(time.perf_counter() - chunk_started, 6), **scorer.last_batch_details})
        for path in chunk:
            window_embeddings[str(path.resolve())] = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
        print(f"V27f CAM++ cohort progress {min(offset + len(chunk), len(paths))}/{len(paths)}", flush=True)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        by_case[str(row["case_id"])].append(row)
    raw_rows: list[dict[str, Any]] = []
    for case_id in sorted(inference_keys):
        case = inference_keys[case_id]
        correct = embeddings[case["correct_embedding_key"]]
        wrong = embeddings[case["wrong_embedding_key"]]
        for window in sorted(by_case[case_id], key=lambda row: int(row["window_index"])):
            current = window_embeddings[str(Path(window["path"]).resolve())]
            cohort_scores = current @ cohort.T
            raw_rows.append(
                {
                    "schema_version": 1,
                    "row_id": f"{case_id}/window_{int(window['window_index']):03d}",
                    "case_id": case_id,
                    "window_index": int(window["window_index"]),
                    "start_s": float(window["start_s"]),
                    "end_s": float(window["end_s"]),
                    "correct_score": round(float(np.dot(current, correct)), 10),
                    "wrong_score": round(float(np.dot(current, wrong)), 10),
                    "cohort_max_score": round(float(np.max(cohort_scores)), 10),
                    "cohort_mean_score": round(float(np.mean(cohort_scores)), 10),
                    "cohort_top4_mean_score": round(float(np.mean(np.sort(cohort_scores)[-4:])), 10),
                    "cohort_count": len(cohort_keys),
                    "window_rms": float(window["rms"]),
                    "window_peak": float(window["peak"]),
                }
            )
    forbidden = {"condition", "target_present", "speaker_id", "recipe_id", "reference", "label"}
    if not raw_rows or forbidden & set(raw_rows[0]):
        raise RuntimeError("V27f raw schema is invalid")
    raw_sha = canonical_jsonl(raw_path, raw_rows, refuse_existing=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    process = psutil.Process(os.getpid())
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27f_external_camp_cohort_presence_raw",
        "status": "RAW_TEST_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "protocol_freeze_receipt": artifact(freeze_receipt_path),
        "raw_jsonl": {"path": str(raw_path), "sha256": raw_sha, "rows": len(raw_rows)},
        "raw_schema": {"forbidden_evaluation_fields_absent": True, "fields": list(raw_rows[0].keys())},
        "model": {"backend": "funasr_campp", "model": config["base_embeddings"]["model"], "revision": config["base_embeddings"]["revision"], "batch_size": int(args.batch_size)},
        "window_manifest": artifact(Path(config["dataset_boundary"]["window_manifest"]), rows=len(window_rows)),
        "inference_key": artifact(Path(config["dataset_boundary"]["inference_key"]), rows=len(inference_keys)),
        "fixed_cohort": {"keys": cohort_keys, "count": len(cohort_keys)},
        "runtime": {"python": sys.executable, "model_load_seconds": round(model_load_seconds, 6), "embedding_windows": len(paths), "raw_rows": len(raw_rows), "inference_seconds": round(time.perf_counter() - inference_started, 6), "batch_details": batch_details, "memory": memory_snapshot(process, torch)},
        "deterministic": {"smoke_exact_repeat": bool(smoke_receipt.get("exact_repeat")), "max_abs_embedding_diff": smoke_receipt.get("max_abs_embedding_diff")},
        "labels_joined": False,
        "notes": ["Raw rows contain opaque case/window IDs and target/wrong/cohort scores only.", "External recipe conditions and references are joined only by the evaluator after raw sealing.", "No ASR, waveform synthesis, Dataset A, or formal submission path was used."],
    }
    atomic_json(raw_receipt_path, receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "rows": len(raw_rows), "sha256": raw_sha, "receipt": str(raw_receipt_path)}, ensure_ascii=False, indent=2))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "correct_top1": max(float(row["correct_score"]) for row in rows),
        "wrong_top1": max(float(row["wrong_score"]) for row in rows),
        "cohort_top1": max(float(row["cohort_max_score"]) for row in rows),
        "cohort_top4_mean": max(float(row["cohort_top4_mean_score"]) for row in rows),
        "window_count": len(rows),
    }


def evaluate(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    raw_receipt_path = V27F_ROOT / "raw" / "cohort_presence_raw_receipt.json"
    if not raw_receipt_path.is_file():
        raise FileNotFoundError("V27f raw receipt missing")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw_jsonl"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27f raw SHA256 mismatch")
    eval_root = V27F_ROOT / "evaluation"
    evaluated_path = eval_root / "evaluated_rows.jsonl"
    failure_path = eval_root / "failure_rows.jsonl"
    receipt_path = ROOT / "outputs" / "v27_campaign" / "v27f_external_camp_cohort_presence_gate_receipt.json"
    report_path = ROOT / "docs" / "v27f_external_camp_cohort_presence_gate_report_2026-08-10.md"
    if evaluated_path.exists() or failure_path.exists() or receipt_path.exists() or report_path.exists():
        raise FileExistsError("refusing to overwrite V27f evaluation artifacts")
    recipes = read_jsonl(SOURCE_RECIPE)
    raw_rows = read_jsonl(raw_path)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_case[str(row["case_id"])].append(row)
    threshold = float(config["scoring"]["presence_threshold"])
    margin = float(config["scoring"]["cohort_margin_threshold"])
    evaluated: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        summary = summarize(by_case[case_id])
        gap = summary["correct_top1"] - summary["cohort_top1"]
        evaluated.append({
            "case_id": case_id,
            "recipe_id": str(recipe["recipe_id"]),
            "condition": str(recipe["condition"]),
            "target_present": bool(recipe["target_present"]),
            "speaker_id": str(recipe["target"]["speaker_id"]) if recipe.get("target") else "",
            "overlap_percent": int(recipe.get("overlap_percent") or 0),
            "sir_db": recipe.get("sir_db"),
            "snr_db": recipe.get("snr_db"),
            **summary,
            "cohort_gap": gap,
            "threshold": threshold,
            "cohort_margin": margin,
            "presence": bool(summary["correct_top1"] >= threshold and gap >= margin),
            "identity_margin_pass": bool(gap >= margin),
        })
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    target_present = [row for row in evaluated if row["target_present"]]
    target_absent = [row for row in evaluated if not row["target_present"]]
    mixture = [row for row in target_present if row["condition"] != "target_only"]
    bootstrap = cluster_bootstrap([{"cluster": row["speaker_id"], "gap": row["cohort_gap"]} for row in target_present], int(args.bootstrap_seed), int(args.bootstrap_replicates))
    target_only_presence = float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0
    target_absent_nonempty = float(np.mean([row["presence"] for row in target_absent])) if target_absent else 1.0
    identity_accuracy = float(np.mean([row["identity_margin_pass"] for row in target_present])) if target_present else 0.0
    metrics = {
        "rows": {"all": len(evaluated), "target_only": len(target_only), "target_present": len(target_present), "mixture": len(mixture), "target_absent": len(target_absent)},
        "target_only": {"presence_rate": target_only_presence, "mean_correct_top1": float(np.mean([row["correct_top1"] for row in target_only])) if target_only else None, "mean_cohort_top1": float(np.mean([row["cohort_top1"] for row in target_only])) if target_only else None},
        "target_present": {"identity_margin_accuracy": identity_accuracy, "mean_cohort_gap": float(np.mean([row["cohort_gap"] for row in target_present])) if target_present else None, "mean_correct_top1": float(np.mean([row["correct_top1"] for row in target_present])) if target_present else None},
        "mixture": {"rows": len(mixture), "identity_margin_accuracy": float(np.mean([row["identity_margin_pass"] for row in mixture])) if mixture else None, "mean_cohort_gap": float(np.mean([row["cohort_gap"] for row in mixture])) if mixture else None},
        "target_absent": {"nonempty_rate": target_absent_nonempty},
        "cluster_bootstrap": bootstrap,
        "deterministic_exact": bool(raw_receipt.get("deterministic", {}).get("smoke_exact_repeat")),
        "source_hashes_match": bool(sha256_file(SOURCE_RECIPE) == config["dataset_boundary"]["source_recipe_sha256"] and sha256_file(Path(config["dataset_boundary"]["window_manifest"])) == config["dataset_boundary"]["window_manifest_sha256"]),
    }
    gates = {
        "target_only_presence_rate_ge_0_95": target_only_presence >= float(config["gates"]["target_only_presence_rate_min"]),
        "target_absent_nonempty_rate_le_0_01": target_absent_nonempty <= float(config["gates"]["target_absent_nonempty_rate_max"]),
        "target_present_cohort_gap_ge_0_05": float(metrics["target_present"]["mean_cohort_gap"] or -1.0) >= float(config["gates"]["target_present_cohort_gap_min"]),
        "cluster_bootstrap_p_lt_0_05": float(bootstrap["p_value_gap_le_zero"]) < float(config["gates"]["cluster_bootstrap_p_max"]),
        "target_present_identity_accuracy_ge_0_90": identity_accuracy >= float(config["gates"]["target_present_identity_accuracy_min"]),
        "deterministic_exact": metrics["deterministic_exact"],
        "source_hashes_match": metrics["source_hashes_match"],
    }
    failures = []
    for row in evaluated:
        reasons = []
        if row["target_present"] and not row["identity_margin_pass"]:
            reasons.append("correct_enrollment_not_above_fixed_cohort_margin")
        if not row["target_present"] and row["presence"]:
            reasons.append("target_absent_cohort_presence_false_positive")
        if reasons:
            failures.append({**row, "failure_reasons": reasons})
    eval_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    failure_sha = canonical_jsonl(failure_path, failures, refuse_existing=True)
    go = bool(all(gates.values()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27f_external_camp_cohort_presence_gate",
        "candidate_id": "V27f_external_camp_cohort_presence_gate",
        "status": "GO_TO_V27F_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27F_COHORT_PRESENCE_KEEP_V5",
        "decision": "GO_TO_V27F_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27F_COHORT_PRESENCE_KEEP_V5",
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(V27F_ROOT / "protocol_freeze_receipt.json"),
        "raw_receipt": artifact(raw_receipt_path),
        "raw_jsonl": raw_receipt["raw_jsonl"],
        "evaluated_rows": {"path": str(evaluated_path), "sha256": eval_sha, "rows": len(evaluated)},
        "failure_rows": {"path": str(failure_path), "sha256": failure_sha, "rows": len(failures)},
        "fixed_cohort": config["fixed_cohort"],
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "runtime": raw_receipt.get("runtime", {}),
        "notes": ["Raw cohort scores were sealed before external recipe metadata was joined.", "No Dataset A, ASR, waveform synthesis, or formal submission path was used.", "V5 remains unchanged."],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    lines = [
        "# XH-202615 V27f CAM++ 固定 cohort 目标存在性外部门禁报告",
        "",
        "日期：2026-08-10  ",
        "候选：`V27f_external_camp_cohort_presence_gate`  ",
        "默认提交：仍为 `run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        receipt["status"],
        "```",
        "",
        "V27f 在 V27e 的滑窗分数上增加了预注册的 16 个 train-only、与 test speaker disjoint 的",
        "CAM++ cohort。目标存在性要求 `correct_top1 >= 0.34` 且 `correct_top1 - cohort_max >= 0.05`，",
        "两个条件均在推理前固定，未用任何 A 集信息搜索。",
        "",
        "## 指标",
        "",
        "| 指标 | 结果 | 门禁 |",
        "| --- | ---: | --- |",
        f"| target-only presence rate | {metrics['target_only']['presence_rate']:.6f} | >= 0.95 |",
        f"| target-absent 非空率 | {metrics['target_absent']['nonempty_rate']:.6f} | <= 0.01 |",
        f"| target-present cohort gap | {metrics['target_present']['mean_cohort_gap']:.6f} | >= 0.05 |",
        f"| target-present 固定 margin 区分率 | {metrics['target_present']['identity_margin_accuracy']:.6f} | >= 0.90 |",
        f"| cluster bootstrap p | {metrics['cluster_bootstrap']['p_value_gap_le_zero']:.6f} | < 0.05 |",
        f"| cluster bootstrap 95% CI | [{metrics['cluster_bootstrap']['ci95']['lower']:.6f}, {metrics['cluster_bootstrap']['ci95']['upper']:.6f}] | 下界 > 0 |",
        f"| deterministic exact | {metrics['deterministic_exact']} | 必须为 true |",
        "",
        "## 逐条证据",
        "",
        f"- 评估：`{evaluated_path}`，共 `{len(evaluated)}` 条。",
        f"- 失败清单：`{failure_path}`，共 `{len(failures)}` 条。",
        "- raw 不含 condition、target、speaker、reference 或 label 字段。",
        "",
        "V27f 失败则不进入 Dataset A shadow，也不再增加通用 ASR 候选；V5 继续保持正式提交。",
        "",
        f"- 权威 receipt：`{receipt_path}`",
        f"- raw receipt：`{raw_receipt_path}`",
        f"- protocol：`{V27F_ROOT / 'protocol_freeze_receipt.json'}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "gates": receipt["gates"], "receipt": str(receipt_path), "report": str(report_path)}, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--device", default="cuda")
    raw_parser = sub.add_parser("raw")
    raw_parser.add_argument("--device", default="cuda")
    raw_parser.add_argument("--batch-size", type=int, default=32)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--bootstrap-seed", type=int, default=20260810)
    evaluate_parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "raw":
        raw(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
