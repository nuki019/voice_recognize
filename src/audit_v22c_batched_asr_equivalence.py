from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from .asr import build_asr_backend
from .batched_asr import ASRItem
from .batched_asr import build_batch_asr_backend
from .data import Sample
from .data import read_jsonl
from .data import resolve_audio_path


DEFAULT_MANIFESTS = [
    ("pos", "datasetA/pos.jsonl", "datasetA"),
    ("neg", "datasetA/neg_new.jsonl", "datasetA"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Research-only V22c batched ASR equivalence audit. "
            "Compares the current sequential ASR backend with a batch-oriented wrapper."
        )
    )
    parser.add_argument("--manifest", action="append", default=None, help="Manifest spec SPLIT,JSONL,DATA_ROOT.")
    parser.add_argument("--limit-per-manifest", type=int, default=4)
    parser.add_argument("--backend", choices=["empty", "label_oracle", "funasr"], default="label_oracle")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hotword", default=None)
    parser.add_argument("--vad-model", default=None)
    parser.add_argument("--punc-model", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--use-itn", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--batch-size-s", type=int, default=None)
    parser.add_argument("--merge-vad", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--detail-csv", default="outputs/v22c_batched_asr_equivalence_details.csv")
    parser.add_argument("--summary-json", default="outputs/v22c_batched_asr_equivalence_summary.json")
    parser.add_argument("--report-md", default="docs/v22c_batched_asr_equivalence_results.md")
    return parser.parse_args()


def parse_manifest_specs(values: list[str] | None) -> list[tuple[str, str, str]]:
    if not values:
        return DEFAULT_MANIFESTS
    specs: list[tuple[str, str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",", 2)]
        if len(parts) != 3:
            raise ValueError(f"--manifest must be SPLIT,JSONL,DATA_ROOT, got: {value}")
        specs.append((parts[0], parts[1], parts[2]))
    return specs


def load_samples(specs: list[tuple[str, str, str]], limit_per_manifest: int | None) -> list[tuple[str, str, Sample]]:
    rows: list[tuple[str, str, Sample]] = []
    for split, manifest, data_root in specs:
        if not Path(manifest).exists():
            continue
        for sample in read_jsonl(manifest, data_root, limit=limit_per_manifest):
            rows.append((split, data_root, sample))
    return rows


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    backend = str(summary["backend"])
    device = str(summary["device"])
    model = summary.get("model") or "-"
    if backend == "funasr":
        backend_note = (
            f"- 本次已运行真实 FunASR/SenseVoice 后端，模型为 `{model}`，执行设备为 `{device}`；"
            "若为 CPU，只能证明小样本文本等价性，不能证明官方 GPU 环境的加速收益。"
        )
        verdict_note = (
            "- 当前已完成真实 FunASR/SenseVoice 小样本文本等价性审计；下一步必须进入 CUDA 小样本、"
            "Full A 和 locked stress 门禁后，才允许考虑 online profile。"
        )
        next_step = (
            "1. 在 CUDA 模型环境继续运行："
            "`python -m src.audit_v22c_batched_asr_equivalence --backend funasr --model iic/SenseVoiceSmall "
            "--device cuda --vad-model fsmn-vad --language zh --use-itn --limit-per-manifest 8`。"
        )
    else:
        backend_note = (
            "- `empty` / `label_oracle` 通过只证明接口正确；真实 SenseVoice/FunASR 仍需在模型环境中验证。"
        )
        verdict_note = (
            "- 下一步必须在 `funasr` 后端运行本脚本，确认 SenseVoice/FunASR 批量输入的逐条文本一致性。"
        )
        next_step = (
            "1. 完整模型环境运行："
            "`python -m src.audit_v22c_batched_asr_equivalence --backend funasr --model iic/SenseVoiceSmall "
            "--device cuda --vad-model fsmn-vad --language zh --use-itn --limit-per-manifest 8`。"
        )
    lines = [
        "# XH-202615 V22c Batched ASR Equivalence",
        "",
        "本文档记录 V22c research-only 批量 ASR 接口的等价性审计。本阶段新增批量 ASR wrapper，但不修改默认 `src/asr.py` 逐条推理路径，不接入 `run_final.ps1`，不生成提交 JSON。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- V22c 只验证批量 ASR 接口与当前逐条 ASR 后端输出文本是否一致。",
        backend_note,
        "- 提交 JSON 不得加入本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。",
        "",
        "## 2. 覆盖",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| backend | `{summary['backend']}` |",
        f"| samples | {summary['sample_count']} |",
        f"| mismatch count | {summary['mismatch_count']} |",
        f"| batch supported | `{summary['batch_details'].get('batch_supported', '-')}` |",
        f"| batch fallback | `{summary['batch_details'].get('batch_fallback', '-')}` |",
        "",
        "## 3. 等价性结果",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| exact match count | {summary['exact_match_count']} |",
        f"| mismatch count | {summary['mismatch_count']} |",
        f"| sequential duration | {fmt(summary['sequential_duration_s'], 3)}s |",
        f"| batched duration | {fmt(summary['batched_duration_s'], 3)}s |",
        "",
        "## 4. 判定",
        "",
        f"- 当前判定：`{summary['verdict']}`。",
        "- 该模块可以作为后续 ASR batch generate 的 research 基础，但还不能替代默认 ASR 后端。",
        verdict_note,
        "",
        "## 5. 下一步",
        "",
        next_step,
        "2. 若文本逐条一致，再实现 research-only online batched ASR profile。",
        "3. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    samples = load_samples(parse_manifest_specs(args.manifest), args.limit_per_manifest)
    items = [
        ASRItem(item_id=sample.submit_id, audio_path=resolve_audio_path(data_root, sample.cmd_audio), sample=sample)
        for _, data_root, sample in samples
    ]

    sequential = build_asr_backend(
        args.backend,
        model=args.model,
        device=args.device,
        hotword=args.hotword,
        vad_model=args.vad_model,
        punc_model=args.punc_model,
        language=args.language,
        use_itn=args.use_itn,
        batch_size_s=args.batch_size_s,
        merge_vad=args.merge_vad,
    )
    seq_started = time.perf_counter()
    sequential_results = {
        item.item_id: sequential.transcribe(item.audio_path, sample=item.sample).text
        for item in items
    }
    sequential_duration = time.perf_counter() - seq_started

    batched = build_batch_asr_backend(
        args.backend,
        model=args.model,
        device=args.device,
        hotword=args.hotword,
        vad_model=args.vad_model,
        punc_model=args.punc_model,
        language=args.language,
        use_itn=args.use_itn,
        batch_size_s=args.batch_size_s,
        merge_vad=args.merge_vad,
    )
    batch_started = time.perf_counter()
    batch_results = batched.transcribe_many(items)
    batched_duration = time.perf_counter() - batch_started
    batch_details = getattr(batched, "last_batch_details", {})

    rows: list[dict[str, Any]] = []
    mismatch_count = 0
    for split, _, sample in samples:
        item_id = sample.submit_id
        sequential_text = sequential_results.get(item_id, "")
        batch_text = batch_results[item_id].text
        matches = sequential_text == batch_text
        mismatch_count += 0 if matches else 1
        rows.append(
            {
                "id": item_id,
                "split": split,
                "row_id": sample.row_id,
                "cmd_audio": sample.cmd_audio.as_posix(),
                "label_present": sample.label is not None,
                "sequential_text": sequential_text,
                "batched_text": batch_text,
                "matches": matches,
            }
        )

    verdict = (
        "batched_asr_equivalence_passed_research_only"
        if items and mismatch_count == 0
        else "batched_asr_equivalence_failed_or_no_items"
    )
    summary = {
        "schema_version": 1,
        "profile": "v22c_batched_asr_equivalence",
        "status": "research_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "backend": args.backend,
        "model": args.model,
        "device": args.device,
        "sample_count": len(samples),
        "exact_match_count": len(samples) - mismatch_count,
        "mismatch_count": mismatch_count,
        "sequential_duration_s": sequential_duration,
        "batched_duration_s": batched_duration,
        "batch_details": batch_details,
        "verdict": verdict,
        "detail_csv": args.detail_csv,
        "summary_json": args.summary_json,
        "report_md": args.report_md,
        "notes": [
            "This audit does not alter the default ASR backend.",
            "No-model backends validate plumbing only.",
            "CPU smoke can prove text equivalence only, not official GPU speedup.",
            "CUDA full-run validation is required before any online wiring.",
        ],
    }

    write_csv(args.detail_csv, rows)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "backend": summary["backend"],
                "verdict": summary["verdict"],
                "mismatch_count": summary["mismatch_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"wrote: {args.detail_csv}")
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")


if __name__ == "__main__":
    main()
