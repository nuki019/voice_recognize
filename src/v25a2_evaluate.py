"""Independent V25a.2 evaluator with a fixed V5 accept/reject policy."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from .v25a2_replay import (
    candidate_text_from_raw,
    canonical_baseline_id,
    compare_metrics,
    load_key_and_baseline,
    metric,
    parse_bool,
    read_json,
    read_jsonl,
    sha256_file,
    validate_raw_rows,
    write_csv,
    write_json,
)
from .command_lexicon import CommandLexicon


FULL_CER_LIMIT = 0.3720
NET_REDUCTION_LIMIT = 210
RR_EXPECTED = 0.930379746835443
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 20260809


def build_cluster_map(path: str | Path, expected_ids: list[str]) -> dict[str, str]:
    rows = read_jsonl(path)
    mapping = {str(row["row_id"]): str(row["cluster_id"]) for row in rows}
    if list(mapping) != expected_ids or set(mapping) != set(expected_ids):
        raise ValueError("Frozen cluster assignment ids/order do not match evaluation key")
    return mapping


def bootstrap_cluster(
    ids: list[str],
    cluster_by_id: dict[str, str],
    baseline_errors: dict[str, int],
    candidate_errors: dict[str, int],
    ref_chars: dict[str, int],
) -> dict[str, Any]:
    clusters: dict[str, list[str]] = {}
    for row_id in ids:
        clusters.setdefault(cluster_by_id[row_id], []).append(row_id)
    cluster_ids = sorted(clusters)
    rng = random.Random(BOOTSTRAP_SEED)
    deltas: list[float] = []
    for _ in range(BOOTSTRAP_ITERS):
        sampled = [cluster_ids[rng.randrange(len(cluster_ids))] for _ in cluster_ids]
        sampled_ids = [row_id for cluster_id in sampled for row_id in clusters[cluster_id]]
        base_errors = sum(baseline_errors[row_id] for row_id in sampled_ids)
        cand_errors = sum(candidate_errors[row_id] for row_id in sampled_ids)
        sampled_refs = sum(ref_chars[row_id] for row_id in sampled_ids)
        if sampled_refs:
            deltas.append(cand_errors / sampled_refs - base_errors / sampled_refs)
    deltas.sort()
    not_better = sum(delta >= 0.0 for delta in deltas) / len(deltas) if deltas else None
    return {
        "available": bool(deltas),
        "clusters": len(cluster_ids),
        "rows": len(ids),
        "iterations": BOOTSTRAP_ITERS,
        "seed": BOOTSTRAP_SEED,
        "p_candidate_not_better": not_better,
        "delta_cer_ci95": [
            deltas[max(0, int(0.025 * len(deltas)) - 1)] if deltas else None,
            deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))] if deltas else None,
        ],
    }


def bool_nonempty(value: str) -> bool:
    return bool(value.strip())


def build_rows(
    key_rows: list[dict[str, Any]],
    baseline_by_id: dict[str, dict[str, str]],
    baseline_final: dict[str, str],
    candidate_final: dict[str, str],
    references: dict[str, str],
    raw_by_id: dict[str, str],
    accepted_ids: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key_row in key_rows:
        row_id = str(key_row["row_id"])
        base = baseline_by_id[canonical_baseline_id(key_row)]
        base_errors = ""
        cand_errors = ""
        if key_row["split"] == "pos":
            base_errors = metric([row_id], references, baseline_final)["errors"]
            cand_errors = metric([row_id], references, candidate_final)["errors"]
        rows.append(
            {
                "row_id": row_id,
                "split": key_row["split"],
                "original_id": key_row["original_id"],
                "baseline_rejected": parse_bool(base.get("rejected")),
                "accepted_replacement": row_id in accepted_ids,
                "baseline_text": baseline_final[row_id],
                "candidate_raw_text": raw_by_id.get(row_id, ""),
                "candidate_text": candidate_final[row_id],
                "reference_text": references[row_id] if key_row["split"] == "pos" else "",
                "baseline_errors": base_errors,
                "candidate_errors": cand_errors,
                "text_disagrees": baseline_final[row_id].strip() != candidate_final[row_id].strip(),
                "decision_same": bool_nonempty(baseline_final[row_id]) == bool_nonempty(candidate_final[row_id]),
                "audio_path_for_listening": key_row.get("command_source", ""),
            }
        )
    return rows


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    key_rows, baseline_by_id = load_key_and_baseline(
        args.evaluation_key,
        args.baseline_pos_csv,
        args.baseline_neg_csv,
    )
    row_ids = [str(row["row_id"]) for row in key_rows]
    positive_ids = [str(row["row_id"]) for row in key_rows if row["split"] == "pos"]
    negative_ids = [str(row["row_id"]) for row in key_rows if row["split"] == "neg"]
    references = {str(row["row_id"]): str(row.get("reference_text") or "") for row in key_rows}
    accepted_ids = {
        str(row["row_id"])
        for row in key_rows
        if row["split"] == "pos" and not parse_bool(baseline_by_id[canonical_baseline_id(row)].get("rejected"))
    }
    hard_ids = set(positive_ids) - accepted_ids
    if len(accepted_ids) != 1052 or len(hard_ids) != 312:
        raise ValueError("Frozen V5 partition changed")

    raw_rows = read_jsonl(args.candidate_raw)
    validate_raw_rows(raw_rows, row_ids)
    raw_by_id = {str(row["row_id"]): str(row.get("text") or "") for row in raw_rows}
    candidate_receipt = read_json(args.candidate_receipt)
    if candidate_receipt.get("raw_output_sha256") != sha256_file(args.candidate_raw):
        raise ValueError("Candidate raw SHA256 does not match candidate receipt")
    receipt_runtime = candidate_receipt.get("runtime") if isinstance(candidate_receipt.get("runtime"), dict) else {}
    receipt_rows = candidate_receipt.get("rows", receipt_runtime.get("rows", 0))
    receipt_errors = candidate_receipt.get("error_rows", receipt_runtime.get("error_rows", 0))
    if int(receipt_rows or 0) != 1838 or int(receipt_errors or 0) != 0:
        raise ValueError("Candidate raw receipt is incomplete")

    baseline_final: dict[str, str] = {}
    for key_row in key_rows:
        row_id = str(key_row["row_id"])
        baseline_final[row_id] = str(baseline_by_id[canonical_baseline_id(key_row)].get("content") or "")

    lexicon = CommandLexicon.from_file(
        args.lexicon_path,
        max_normalized_distance=0.45,
        max_length_ratio=2.4,
        min_input_chars=2,
    )
    candidate_final = dict(baseline_final)
    for key_row in key_rows:
        row_id = str(key_row["row_id"])
        if row_id in accepted_ids:
            candidate_final[row_id] = candidate_text_from_raw(
                raw_by_id[row_id],
                accepted=True,
                apply_frontend_postprocess=True,
                lexicon=lexicon,
                entity_file=args.entity_file,
            )
        elif row_id in hard_ids:
            candidate_final[row_id] = ""

    full = compare_metrics(positive_ids, references, baseline_final, candidate_final)
    accepted = compare_metrics(list(sorted(accepted_ids)), references, baseline_final, candidate_final)
    hard = compare_metrics(list(sorted(hard_ids)), references, baseline_final, candidate_final)
    baseline_negative = {row_id: baseline_final[row_id] for row_id in negative_ids}
    candidate_negative = {row_id: candidate_final[row_id] for row_id in negative_ids}
    negative_mismatches = [
        row_id
        for row_id in negative_ids
        if bool_nonempty(baseline_negative[row_id]) != bool_nonempty(candidate_negative[row_id])
    ]
    baseline_rr = sum(not bool_nonempty(value) for value in baseline_negative.values()) / len(negative_ids)
    candidate_rr = sum(not bool_nonempty(value) for value in candidate_negative.values()) / len(negative_ids)

    cluster_by_id = build_cluster_map(args.cluster_assignments, row_ids)
    bootstrap = bootstrap_cluster(
        list(sorted(accepted_ids)),
        cluster_by_id,
        accepted["baseline_errors_by_id"],
        accepted["candidate_errors_by_id"],
        accepted["ref_chars_by_id"],
    )
    p_value = bootstrap.get("p_candidate_not_better")
    gate = {
        "identity_replay_passed": bool(args.identity_replay_passed),
        "full_cer": full["candidate"]["cer"] < FULL_CER_LIMIT,
        "full_cer_value": full["candidate"]["cer"],
        "net_reduced_error_chars": full["net_reduced_error_chars"] >= NET_REDUCTION_LIMIT,
        "net_reduced_error_chars_value": full["net_reduced_error_chars"],
        "negative_decision_exact": not negative_mismatches,
        "rr_exact": abs(candidate_rr - RR_EXPECTED) < 1e-12 and abs(baseline_rr - RR_EXPECTED) < 1e-12,
        "candidate_rr": candidate_rr,
        "paired_cluster_bootstrap": p_value is not None and float(p_value) < 0.05,
        "p_candidate_not_better": p_value,
        "harmed_ratio": accepted["harmed_characters"] <= accepted["helped_characters"] * 0.20,
        "helped_characters": accepted["helped_characters"],
        "harmed_characters": accepted["harmed_characters"],
    }
    passed = all(
        gate[key]
        for key in [
            "identity_replay_passed",
            "full_cer",
            "net_reduced_error_chars",
            "negative_decision_exact",
            "rr_exact",
            "paired_cluster_bootstrap",
            "harmed_ratio",
        ]
    )
    decision = "GO_TO_ACCEPTED_SOTA_ASR_INTEGRATION_SHADOW" if passed else "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT"

    detail_rows = build_rows(
        key_rows,
        baseline_by_id,
        baseline_final,
        candidate_final,
        references,
        raw_by_id,
        accepted_ids,
    )
    disagreements = [row for row in detail_rows if row["split"] == "pos" and row["text_disagrees"]]
    disagreements.sort(key=lambda row: abs(int(row["candidate_errors"] or 0) - int(row["baseline_errors"] or 0)), reverse=True)
    write_csv(output_root / "v25a2_disagreements.csv", disagreements)
    write_csv(output_root / "v25a2_all_rows.csv", detail_rows)
    write_csv(output_root / "v25a2_top50_listening.csv", disagreements[:50])

    summary = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-evaluation-20260809",
        "decision": decision,
        "candidate_id": candidate_receipt.get("candidate_id", "mimo_v2_5_asr"),
        "blind_manifest_sha256": sha256_file(args.manifest),
        "evaluation_key_sha256": sha256_file(args.evaluation_key),
        "candidate_raw_sha256": sha256_file(args.candidate_raw),
        "candidate_receipt_sha256": sha256_file(args.candidate_receipt),
        "baseline_pos_csv_sha256": sha256_file(args.baseline_pos_csv),
        "baseline_neg_csv_sha256": sha256_file(args.baseline_neg_csv),
        "rows": {"full": len(row_ids), "positive": len(positive_ids), "negative": len(negative_ids), "accepted": len(accepted_ids), "hard_rejected": len(hard_ids)},
        "baseline_final": {"positive": metric(positive_ids, references, baseline_final), "negative_rr": baseline_rr},
        "candidate_final": {"positive": full, "accepted": accepted, "hard_rejected": hard, "negative_rr": candidate_rr},
        "negative_decision_consistency": {"rows": len(negative_ids), "mismatches": len(negative_mismatches), "mismatch_ids": negative_mismatches},
        "paired_cluster_bootstrap": bootstrap,
        "gate": gate,
        "runtime": candidate_receipt,
        "fixed_policy": {
            "v5_accept_reject_unchanged": True,
            "negative_outputs_copied_from_v5": True,
            "threshold_search": False,
            "lexicon_path": str(Path(args.lexicon_path).resolve()),
            "lexicon_sha256": sha256_file(args.lexicon_path),
            "entity_file": str(Path(args.entity_file).resolve()),
            "entity_file_sha256": sha256_file(args.entity_file),
        },
        "artifacts": {
            "all_rows": str((output_root / "v25a2_all_rows.csv").resolve()),
            "disagreements": str((output_root / "v25a2_disagreements.csv").resolve()),
            "top50_listening": str((output_root / "v25a2_top50_listening.csv").resolve()),
        },
    }
    write_json(output_root / "v25a2_evaluation_summary.json", summary)
    write_json(output_root / "v25a2_gate.json", {"decision": decision, "gate": gate})
    write_report(output_root / "v25a2_evaluation_report.md", summary)
    return summary


def write_report(path: Path, summary: dict[str, Any]) -> None:
    base = summary["baseline_final"]["positive"]
    cand = summary["candidate_final"]["positive"]
    accepted = summary["candidate_final"]["accepted"]
    gate = summary["gate"]
    runtime = summary["runtime"]
    lines = [
        "# XH-202615 V25a.2 MiMo Successor Test",
        "",
        f"> 门禁结论：`{summary['decision']}`",
        "",
        "## 固定口径",
        "",
        "- V5 accept/reject、post-block 和负样本输出均保持不变。",
        f"- 当前 V5 Full A CER：`{base['cer']:.9f}`，错误字符：`{base['errors']}`。",
        f"- 候选 accepted CER：`{accepted['candidate']['cer']:.9f}`。",
        f"- 候选 Full A CER：`{cand['candidate']['cer']:.9f}`，错误字符：`{cand['candidate']['errors']}`。",
        f"- 净减少错误字符：`{cand['net_reduced_error_chars']}`；helped/harmed：`{accepted['helped_characters']}/{accepted['harmed_characters']}`。",
        f"- 负样本 RR：`{summary['candidate_final']['negative_rr']:.12f}`；逐条分歧：`{summary['negative_decision_consistency']['mismatches']}`。",
        "",
        "## 统计与资源",
        "",
        f"- cluster bootstrap p(candidate not better)：`{gate['p_candidate_not_better']}`。",
        f"- 总推理时间：`{runtime.get('total_inference_s')}` s；RTF：`{runtime.get('rtf')}`。",
        f"- CUDA peak allocated/reserved：`{runtime.get('cuda_peak_allocated_mb')}` / `{runtime.get('cuda_peak_reserved_mb')}` MB。",
        f"- RSS peak：`{runtime.get('rss_peak_mb')}` MB；模型加载：`{runtime.get('model_load_s')}` s。",
        "",
        "## 门禁明细",
        "",
    ]
    for key, value in gate.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend([
        "",
        "## 说明",
        "",
        "本报告只评估 accepted rows 的候选文本替换；未通过时不得把候选文本写入正式提交。失败后的固定方向是 conditional enrollment-conditioned TSE/PSE preflight。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent V25a.2 fixed-policy evaluator")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--evaluation-key", required=True)
    parser.add_argument("--candidate-raw", required=True)
    parser.add_argument("--candidate-receipt", required=True)
    parser.add_argument("--baseline-pos-csv", required=True)
    parser.add_argument("--baseline-neg-csv", required=True)
    parser.add_argument("--cluster-assignments", required=True)
    parser.add_argument("--identity-replay-passed", action="store_true")
    parser.add_argument("--lexicon-path", default="configs/commands_from_dev.txt")
    parser.add_argument("--entity-file", default="configs/domain_entities.yaml")
    parser.add_argument("--output-root", default="outputs/v25a2/evaluation")
    return parser.parse_args()


def main() -> None:
    summary = evaluate(parse_args())
    print(json.dumps({"decision": summary["decision"], "gate": summary["gate"]}, ensure_ascii=False))
    if summary["decision"] != "GO_TO_ACCEPTED_SOTA_ASR_INTEGRATION_SHADOW":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
