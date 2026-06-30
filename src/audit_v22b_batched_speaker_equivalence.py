from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import read_wav_mono
from .audio import write_wav_mono
from .batched_speaker import SpeakerPair
from .batched_speaker import build_batch_speaker_scorer
from .data import Sample
from .data import read_jsonl
from .data import resolve_audio_path
from .segment_evidence import detect_speech_segments
from .segment_evidence import select_longest_segments
from .speaker import build_speaker_verifier


DEFAULT_MANIFESTS = [
    ("pos", "datasetA/pos.jsonl", "datasetA"),
    ("neg", "datasetA/neg_new.jsonl", "datasetA"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Research-only V22b batched speaker scorer equivalence audit. "
            "Compares the reusable batch scorer against the current sequential speaker verifier."
        )
    )
    parser.add_argument("--manifest", action="append", default=None, help="Manifest spec SPLIT,JSONL,DATA_ROOT.")
    parser.add_argument("--limit-per-manifest", type=int, default=4)
    parser.add_argument("--backend", choices=["light", "funasr_campp"], default="light")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include-segments", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-segments-per-sample", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--work-dir", default="work/v22b_batched_speaker_equivalence")
    parser.add_argument("--detail-csv", default="outputs/v22b_batched_speaker_equivalence_details.csv")
    parser.add_argument("--summary-json", default="outputs/v22b_batched_speaker_equivalence_summary.json")
    parser.add_argument("--report-md", default="docs/v22b_batched_speaker_equivalence_results.md")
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


def safe_id(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(":", "_")


def load_samples(specs: list[tuple[str, str, str]], limit_per_manifest: int | None) -> list[tuple[str, str, Sample]]:
    rows: list[tuple[str, str, Sample]] = []
    for split, manifest, data_root in specs:
        if not Path(manifest).exists():
            continue
        for sample in read_jsonl(manifest, data_root, limit=limit_per_manifest):
            rows.append((split, data_root, sample))
    return rows


def collect_pairs(
    samples: list[tuple[str, str, Sample]],
    work_dir: Path,
    include_segments: bool,
    max_segments_per_sample: int,
) -> tuple[list[SpeakerPair], dict[str, dict[str, str]], list[Path]]:
    pairs: list[SpeakerPair] = []
    metadata: dict[str, dict[str, str]] = {}
    temp_paths: list[Path] = []
    for split, data_root, sample in samples:
        kws_path = resolve_audio_path(data_root, sample.kws_audio)
        cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
        full_id = f"{safe_id(sample.submit_id)}::full"
        pairs.append(SpeakerPair(pair_id=full_id, kws_audio=kws_path, cmd_audio=cmd_path))
        metadata[full_id] = {"split": split, "sample_id": sample.submit_id, "pair_type": "full"}

        if not include_segments:
            continue
        try:
            audio, sample_rate = read_wav_mono(cmd_path)
        except Exception:
            continue
        segments = detect_speech_segments(
            audio=audio,
            sample_rate=sample_rate,
            frame_ms=25.0,
            hop_ms=10.0,
            min_rms=0.002,
            threshold_ratio=2.2,
            min_segment_s=0.25,
            merge_gap_s=0.18,
            pad_s=0.08,
        )
        selected = select_longest_segments(segments, max_segments_per_sample)
        for index, segment in enumerate(selected, start=1):
            segment_audio = audio[segment.start : segment.end]
            if segment_audio.size == 0:
                continue
            segment_path = work_dir / safe_id(sample.submit_id) / f"segment_{index:02d}.wav"
            write_wav_mono(segment_path, segment_audio, sample_rate)
            temp_paths.append(segment_path)
            pair_id = f"{safe_id(sample.submit_id)}::segment_{index:02d}"
            pairs.append(SpeakerPair(pair_id=pair_id, kws_audio=kws_path, cmd_audio=segment_path))
            metadata[pair_id] = {"split": split, "sample_id": sample.submit_id, "pair_type": "segment"}
    return pairs, metadata, temp_paths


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
    if backend == "funasr_campp":
        backend_note = (
            f"- 本次已运行真实 CAM++ 后端，执行设备为 `{device}`；"
            "若为 CPU，只能证明小样本等价性，不能证明官方 GPU 环境的加速收益。"
        )
        verdict_note = (
            "- 当前已完成真实 CAM++ 小样本等价性审计；下一步必须进入 CUDA 小样本、"
            "Full A 和 locked stress 门禁后，才允许考虑 online profile。"
        )
        next_step = (
            "1. 在 CUDA 模型环境继续运行："
            "`python -m src.audit_v22b_batched_speaker_equivalence --backend funasr_campp --device cuda "
            "--limit-per-manifest 8 --tolerance 0.00001`。"
        )
    else:
        backend_note = (
            "- 当前为 light 后端，只证明接口和缓存逻辑可用；真实 CAM++ 仍必须在 FunASR 环境中单独验证。"
        )
        verdict_note = (
            "- 下一步必须在 `funasr_campp` 后端运行本脚本，得到 CAM++ score delta 分布后，"
            "才允许考虑 online profile。"
        )
        next_step = (
            "1. 完整模型环境运行："
            "`python -m src.audit_v22b_batched_speaker_equivalence --backend funasr_campp --device cuda "
            "--limit-per-manifest 8 --tolerance 0.00001`。"
        )
    lines = [
        "# XH-202615 V22b Batched Speaker Scorer Equivalence",
        "",
        "本文档记录 V22b research-only 批量 speaker scorer 的等价性审计。本阶段新增可复用批量 scorer 模块，但不修改默认逐条推理路径，不接入 `run_final.ps1`，不生成提交 JSON。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- V22b 只验证批量 scorer 接口与当前逐条 scorer 的分数等价。",
        backend_note,
        "- 提交 JSON 不得加入本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。",
        "",
        "## 2. 覆盖",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| backend | `{summary['backend']}` |",
        f"| samples | {summary['sample_count']} |",
        f"| pairs | {summary['pair_count']} |",
        f"| full pairs | {summary['pair_type_counts'].get('full', 0)} |",
        f"| segment pairs | {summary['pair_type_counts'].get('segment', 0)} |",
        f"| unique audio count | {summary['batch_details'].get('unique_audio_count', '-')} |",
        f"| batch supported | `{summary['batch_details'].get('batch_supported', '-')}` |",
        f"| batch fallback | `{summary['batch_details'].get('batch_fallback', '-')}` |",
        "",
        "## 3. 等价性结果",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| tolerance | {summary['tolerance']} |",
        f"| max abs delta | {fmt(summary['max_abs_delta'])} |",
        f"| mean abs delta | {fmt(summary['mean_abs_delta'])} |",
        f"| failure count | {summary['failure_count']} |",
        f"| sequential duration | {fmt(summary['sequential_duration_s'], 3)}s |",
        f"| batched duration | {fmt(summary['batched_duration_s'], 3)}s |",
        "",
        "## 4. 判定",
        "",
        f"- 当前判定：`{summary['verdict']}`。",
        "- 该模块可以作为后续 batched speaker verifier 的 research 基础，但还不能替代默认 `speaker.py`。",
        verdict_note,
        "",
        "## 5. 下一步",
        "",
        next_step,
        "2. 若 CAM++ 等价性通过，再实现 research-only online batched verifier。",
        "3. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_paths: list[Path] = []
    try:
        samples = load_samples(parse_manifest_specs(args.manifest), args.limit_per_manifest)
        pairs, metadata, temp_paths = collect_pairs(
            samples=samples,
            work_dir=work_dir,
            include_segments=args.include_segments,
            max_segments_per_sample=args.max_segments_per_sample,
        )

        sequential = build_speaker_verifier(args.backend, device=args.device)
        seq_started = time.perf_counter()
        sequential_scores = {pair.pair_id: sequential.score(pair.kws_audio, pair.cmd_audio).score for pair in pairs}
        sequential_duration = time.perf_counter() - seq_started

        batched = build_batch_speaker_scorer(args.backend, device=args.device)
        batch_started = time.perf_counter()
        batch_scores = batched.score_pairs(pairs)
        batched_duration = time.perf_counter() - batch_started
        batch_details = getattr(batched, "last_batch_details", {})

        rows: list[dict[str, Any]] = []
        deltas: list[float] = []
        pair_type_counts: dict[str, int] = {}
        for pair in pairs:
            sequential_score = sequential_scores[pair.pair_id]
            batch_score = batch_scores[pair.pair_id].score
            delta = abs(batch_score - sequential_score)
            deltas.append(delta)
            meta = metadata.get(pair.pair_id, {})
            pair_type = meta.get("pair_type", "unknown")
            pair_type_counts[pair_type] = pair_type_counts.get(pair_type, 0) + 1
            rows.append(
                {
                    "pair_id": pair.pair_id,
                    "split": meta.get("split", ""),
                    "sample_id": meta.get("sample_id", ""),
                    "pair_type": pair_type,
                    "kws_audio": str(pair.kws_audio),
                    "cmd_audio": str(pair.cmd_audio),
                    "sequential_score": sequential_score,
                    "batched_score": batch_score,
                    "abs_delta": delta,
                    "passes_tolerance": delta <= args.tolerance,
                }
            )

        failure_count = sum(1 for value in deltas if value > args.tolerance)
        verdict = (
            "batched_speaker_equivalence_passed_research_only"
            if pairs and failure_count == 0
            else "batched_speaker_equivalence_failed_or_no_pairs"
        )
        summary = {
            "schema_version": 1,
            "profile": "v22b_batched_speaker_equivalence",
            "status": "research_only_not_default",
            "default_profile_unchanged": "v5_post_block",
            "backend": args.backend,
            "device": args.device,
            "sample_count": len(samples),
            "pair_count": len(pairs),
            "pair_type_counts": pair_type_counts,
            "tolerance": args.tolerance,
            "max_abs_delta": max(deltas) if deltas else None,
            "mean_abs_delta": float(np.mean(deltas)) if deltas else None,
            "failure_count": failure_count,
            "sequential_duration_s": sequential_duration,
            "batched_duration_s": batched_duration,
            "batch_details": batch_details,
            "verdict": verdict,
            "detail_csv": args.detail_csv,
            "summary_json": args.summary_json,
            "report_md": args.report_md,
            "notes": [
                "This audit does not alter the default speaker verifier.",
                "CPU smoke can prove text/score equivalence only, not official GPU speedup.",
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
                    "failure_count": summary["failure_count"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"wrote: {args.detail_csv}")
        print(f"wrote: {args.summary_json}")
        print(f"wrote: {args.report_md}")
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)
        for directory in sorted(work_dir.glob("**/*"), reverse=True):
            if directory.is_dir():
                try:
                    directory.rmdir()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
