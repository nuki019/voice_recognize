from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_BASE_ARGS = [
    "--asr-backend",
    "funasr",
    "--asr-model",
    "iic/SenseVoiceSmall",
    "--speaker-backend",
    "funasr_campp",
    "--device",
    "cuda",
    "--vad-model",
    "fsmn-vad",
    "--merge-vad",
    "true",
    "--batch-size-s",
    "60",
    "--language",
    "zh",
    "--use-itn",
    "true",
    "--decision-policy",
    "calibrated_model",
    "--calibrated-model-config",
    "configs/speaker_aware_v4_calibrated.yaml",
    "--gray-zone-low",
    "0.22",
    "--gray-zone-high",
    "0.38",
    "--dynamic-gray-domain-threshold",
    "0.30",
    "--dynamic-high-domain-threshold",
    "0.0",
    "--dynamic-low-domain-threshold",
    "0.65",
    "--dynamic-allow-low-score-rescue",
    "true",
    "--dynamic-low-rescue-min-speaker-score",
    "0.14",
    "--dynamic-max-command-chars",
    "60",
    "--dynamic-min-unique-char-ratio",
    "0.30",
    "--segment-evidence",
    "true",
    "--audio-quality-features",
    "true",
    "--domain-grammar-correction",
    "true",
    "--domain-entity-file",
    "configs/domain_entities.yaml",
    "--post-asr-block-rule",
    "text_len>=11 AND segment_mean_score<=0.28",
    "--with-label",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research-only V22e online batch-prefetch audit for src.infer."
    )
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--input-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--work-prefix", default="outputs/v22e_online_batch_prefetch")
    parser.add_argument("--summary-json", default="outputs/v22e_online_batch_prefetch_summary.json")
    parser.add_argument("--report-md", default="docs/v22e_online_batch_prefetch_results.md")
    parser.add_argument("--extra-infer-arg", action="append", default=None)
    parser.add_argument("--duration-saving-threshold", type=float, default=0.05)
    parser.add_argument("--allow-slower", action="store_true")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    result = subprocess.run(command, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(command)}")


def infer_command(args: argparse.Namespace, mode: str, batch_prefetch: bool) -> dict[str, str]:
    prefix = Path(args.work_prefix)
    output = prefix.with_name(f"{prefix.name}_{mode}.json")
    runtime = prefix.with_name(f"{prefix.name}_{mode}_runtime.json")
    error_csv = prefix.with_name(f"{prefix.name}_{mode}_errors.csv")
    command = [
        args.python,
        "-m",
        "src.infer",
        "--data-root",
        args.data_root,
        "--input-jsonl",
        args.input_jsonl,
        "--output",
        str(output),
        "--runtime-report",
        str(runtime),
        "--error-csv",
        str(error_csv),
    ]
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    command.extend(DEFAULT_BASE_ARGS)
    if args.extra_infer_arg:
        command.extend(args.extra_infer_arg)
    if batch_prefetch:
        command.extend(["--speaker-batch-prefetch", "true"])
    run_command(command)
    return {"output": str(output), "runtime": str(runtime), "error_csv": str(error_csv)}


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_outputs(seq_path: str, batch_path: str) -> dict[str, Any]:
    seq = load_json(seq_path)
    batch = load_json(batch_path)
    seq_rows = seq["result"]["results"]
    batch_rows = batch["result"]["results"]
    mismatches = []
    by_batch = {row["id"]: row.get("content", "") for row in batch_rows}
    for row in seq_rows:
        item_id = row["id"]
        seq_content = row.get("content", "")
        batch_content = by_batch.get(item_id)
        if seq_content != batch_content:
            mismatches.append({"id": item_id, "sequential": seq_content, "batch": batch_content})
    return {
        "row_count_sequential": len(seq_rows),
        "row_count_batch": len(batch_rows),
        "same_row_count": len(seq_rows) == len(batch_rows),
        "content_mismatch_count": len(mismatches),
        "content_mismatch_examples": mismatches[:20],
        "final_cer_sequential": seq["result"].get("final_cer"),
        "final_cer_batch": batch["result"].get("final_cer"),
        "same_final_cer": seq["result"].get("final_cer") == batch["result"].get("final_cer"),
    }


def _metric_equal(left: Any, right: Any, tolerance: float = 1e-12) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    try:
        return abs(float(left) - float(right)) <= tolerance
    except (TypeError, ValueError):
        return left == right


def compare_metrics(seq_runtime_path: str, batch_runtime_path: str) -> dict[str, Any]:
    seq = load_json(seq_runtime_path)
    batch = load_json(batch_runtime_path)
    final_cer_equal = _metric_equal(seq.get("final_cer"), batch.get("final_cer"))
    rr_equal = _metric_equal(seq.get("rr"), batch.get("rr"))
    return {
        "sequential_final_cer": seq.get("final_cer"),
        "batch_final_cer": batch.get("final_cer"),
        "same_final_cer": final_cer_equal,
        "sequential_rr": seq.get("rr"),
        "batch_rr": batch.get("rr"),
        "same_rr": rr_equal,
        "positive_rows": seq.get("positive_rows"),
        "negative_rows": seq.get("negative_rows"),
        "metric_passed": final_cer_equal and rr_equal,
    }


def summarize_runtime(seq_runtime_path: str, batch_runtime_path: str) -> dict[str, Any]:
    seq = load_json(seq_runtime_path)
    batch = load_json(batch_runtime_path)
    seq_duration = float(seq["duration_s"])
    batch_duration = float(batch["duration_s"])
    duration_delta = batch_duration - seq_duration
    saving_ratio = (seq_duration - batch_duration) / seq_duration if seq_duration > 0 else None
    return {
        "sequential_duration_s": seq_duration,
        "batch_duration_s": batch_duration,
        "duration_delta_s": duration_delta,
        "saving_ratio": saving_ratio,
        "sequential_rtf": seq.get("rtf"),
        "batch_rtf": batch.get("rtf"),
        "sequential_cuda_peak_allocated_mb": seq.get("cuda_peak_allocated_mb"),
        "batch_cuda_peak_allocated_mb": batch.get("cuda_peak_allocated_mb"),
        "sequential_cuda_peak_reserved_mb": seq.get("cuda_peak_reserved_mb"),
        "batch_cuda_peak_reserved_mb": batch.get("cuda_peak_reserved_mb"),
        "sequential_stage_seconds": seq.get("stage_seconds"),
        "batch_stage_seconds": batch.get("stage_seconds"),
        "batch_prefetch_pairs": batch.get("speaker_batch_prefetch_pairs"),
        "batch_prefetch_unique_audio_count": batch.get("speaker_batch_prefetch_unique_audio_count"),
        "batch_prefetch_batch_supported": batch.get("speaker_batch_prefetch_batch_supported"),
        "batch_prefetch_batch_fallback": batch.get("speaker_batch_prefetch_batch_fallback"),
        "batch_prefetch_stage_seconds": batch.get("speaker_batch_prefetch_stage_seconds"),
    }


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    compare = summary["output_compare"]
    metrics = summary["metric_compare"]
    runtime = summary["runtime"]
    metric_lines = []
    if metrics["positive_rows"]:
        metric_lines.append(f"| final CER | {fmt(metrics['sequential_final_cer'])} | {fmt(metrics['batch_final_cer'])} |")
    if metrics["negative_rows"]:
        metric_lines.append(f"| RR | {fmt(metrics['sequential_rr'])} | {fmt(metrics['batch_rr'])} |")
    if not metric_lines:
        metric_lines.append("| metric | - | - |")
    lines = [
        "# XH-202615 V22e Online Batch Prefetch Audit",
        "",
        "本文档记录 V22e research-only 在线批量预取审计。该路径只在显式传入 `--speaker-batch-prefetch true` 时启用，不修改 `run_final.ps1` 默认 `v5_post_block`。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- 本审计只验证 full speaker score 与 segment evidence 的 batch-prefetch 能否保持输出一致。",
        "- ASR 仍按当前逐条策略执行，避免把本应拒识的样本额外送入 ASR。",
        "- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计文件。",
        "",
        "## 2. 覆盖",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| input jsonl | `{summary['input_jsonl']}` |",
        f"| limit | {summary['limit']} |",
        f"| sequential rows | {compare['row_count_sequential']} |",
        f"| batch rows | {compare['row_count_batch']} |",
        f"| content mismatch count | {compare['content_mismatch_count']} |",
        f"| positive rows | {metrics['positive_rows']} |",
        f"| negative rows | {metrics['negative_rows']} |",
        f"| same final CER | `{metrics['same_final_cer']}` |",
        f"| same RR | `{metrics['same_rr']}` |",
        f"| batch prefetch pairs | {runtime['batch_prefetch_pairs']} |",
        f"| batch supported | `{runtime['batch_prefetch_batch_supported']}` |",
        f"| batch fallback | `{runtime['batch_prefetch_batch_fallback']}` |",
        "",
        "## 3. Runtime",
        "",
        "| Metric | Sequential | Batch-prefetch |",
        "| --- | ---: | ---: |",
        f"| duration_s | {fmt(runtime['sequential_duration_s'], 3)} | {fmt(runtime['batch_duration_s'], 3)} |",
        f"| RTF | {fmt(runtime['sequential_rtf'])} | {fmt(runtime['batch_rtf'])} |",
        f"| cuda peak allocated MB | {fmt(runtime['sequential_cuda_peak_allocated_mb'], 3)} | {fmt(runtime['batch_cuda_peak_allocated_mb'], 3)} |",
        f"| cuda peak reserved MB | {fmt(runtime['sequential_cuda_peak_reserved_mb'], 3)} | {fmt(runtime['batch_cuda_peak_reserved_mb'], 3)} |",
        "",
        f"- duration saving ratio: `{fmt(runtime['saving_ratio'])}`。",
        "",
        "Metric consistency:",
        "",
        "| Metric | Sequential | Batch-prefetch |",
        "| --- | ---: | ---: |",
        *metric_lines,
        "",
        "## 4. 判定",
        "",
        f"- 当前判定：`{summary['verdict']}`。",
        "- 若输出不一致，不能继续扩大到 Full A。",
        "- 若输出一致但 runtime 未达到 `>=5%` 节省，只能保留为 research-only，不得宣传为效率成果。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    seq_files = infer_command(args, "seq", batch_prefetch=False)
    batch_files = infer_command(args, "batch", batch_prefetch=True)
    output_compare = compare_outputs(seq_files["output"], batch_files["output"])
    metric_compare = compare_metrics(seq_files["runtime"], batch_files["runtime"])
    runtime = summarize_runtime(seq_files["runtime"], batch_files["runtime"])
    output_passed = (
        output_compare["same_row_count"]
        and output_compare["content_mismatch_count"] == 0
        and metric_compare["metric_passed"]
    )
    runtime_passed = (
        runtime["saving_ratio"] is not None
        and runtime["saving_ratio"] >= args.duration_saving_threshold
    )
    if output_passed and runtime_passed:
        verdict = "online_batch_prefetch_passed_runtime_gate_research_only"
    elif output_passed:
        verdict = "online_batch_prefetch_output_equivalent_runtime_gate_not_met"
    else:
        verdict = "online_batch_prefetch_failed_output_equivalence"
    if not args.allow_slower and not output_passed:
        exit_code = 1
    else:
        exit_code = 0

    summary = {
        "schema_version": 1,
        "status": "research_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "input_jsonl": args.input_jsonl,
        "data_root": args.data_root,
        "limit": args.limit,
        "sequential_files": seq_files,
        "batch_files": batch_files,
        "output_compare": output_compare,
        "metric_compare": metric_compare,
        "runtime": runtime,
        "duration_saving_threshold": args.duration_saving_threshold,
        "output_passed": output_passed,
        "runtime_passed": runtime_passed,
        "verdict": verdict,
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(render_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": verdict,
                "output_passed": output_passed,
                "metric_passed": metric_compare["metric_passed"],
                "runtime_passed": runtime_passed,
            },
            indent=2,
        )
    )
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
