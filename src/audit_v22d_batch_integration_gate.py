from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .asr import build_asr_backend
from .audio import read_wav_mono
from .audio import write_wav_mono
from .batched_asr import ASRItem
from .batched_asr import build_batch_asr_backend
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
            "Research-only V22d batch integration gate. "
            "Audits ASR batch text, full speaker score, and segment speaker score "
            "before any online batched inference wiring."
        )
    )
    parser.add_argument("--manifest", action="append", default=None, help="Manifest spec SPLIT,JSONL,DATA_ROOT.")
    parser.add_argument("--limit-per-manifest", type=int, default=4)
    parser.add_argument("--asr-backend", choices=["empty", "label_oracle", "funasr"], default="label_oracle")
    parser.add_argument("--asr-model", default=None)
    parser.add_argument("--speaker-backend", choices=["light", "funasr_campp"], default="light")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hotword", default=None)
    parser.add_argument("--vad-model", default=None)
    parser.add_argument("--punc-model", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--use-itn", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--batch-size-s", type=int, default=None)
    parser.add_argument("--merge-vad", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--include-segments", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-segments-per-sample", type=int, default=2)
    parser.add_argument("--speaker-tolerance", type=float, default=1e-6)
    parser.add_argument("--work-dir", default="work/v22d_batch_integration_gate")
    parser.add_argument("--detail-csv", default="outputs/v22d_batch_integration_gate_details.csv")
    parser.add_argument("--summary-json", default="outputs/v22d_batch_integration_gate_summary.json")
    parser.add_argument("--report-md", default="docs/v22d_batch_integration_gate_results.md")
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


def collect_asr_items(samples: list[tuple[str, str, Sample]]) -> list[ASRItem]:
    return [
        ASRItem(item_id=sample.submit_id, audio_path=resolve_audio_path(data_root, sample.cmd_audio), sample=sample)
        for _, data_root, sample in samples
    ]


def collect_speaker_pairs(
    samples: list[tuple[str, str, Sample]],
    work_dir: Path,
    include_segments: bool,
    max_segments_per_sample: int,
) -> tuple[list[SpeakerPair], dict[str, dict[str, str]], list[Path]]:
    pairs: list[SpeakerPair] = []
    metadata: dict[str, dict[str, str]] = {}
    temp_paths: list[Path] = []
    for _, data_root, sample in samples:
        kws_path = resolve_audio_path(data_root, sample.kws_audio)
        cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
        full_id = f"{safe_id(sample.submit_id)}::full"
        pairs.append(SpeakerPair(pair_id=full_id, kws_audio=kws_path, cmd_audio=cmd_path))
        metadata[full_id] = {
            "split": sample.split,
            "sample_id": sample.submit_id,
            "pair_type": "full",
            "cmd_audio": sample.cmd_audio.as_posix(),
        }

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
        for index, segment in enumerate(select_longest_segments(segments, max_segments_per_sample), start=1):
            segment_audio = audio[segment.start : segment.end]
            if segment_audio.size == 0:
                continue
            segment_path = work_dir / safe_id(sample.submit_id) / f"segment_{index:02d}.wav"
            write_wav_mono(segment_path, segment_audio, sample_rate)
            temp_paths.append(segment_path)
            pair_id = f"{safe_id(sample.submit_id)}::segment_{index:02d}"
            pairs.append(SpeakerPair(pair_id=pair_id, kws_audio=kws_path, cmd_audio=segment_path))
            metadata[pair_id] = {
                "split": sample.split,
                "sample_id": sample.submit_id,
                "pair_type": f"segment_{index:02d}",
                "cmd_audio": sample.cmd_audio.as_posix(),
            }
    return pairs, metadata, temp_paths


def audit_asr(args: argparse.Namespace, items: list[ASRItem]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sequential = build_asr_backend(
        args.asr_backend,
        model=args.asr_model,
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
    sequential_text = {
        item.item_id: sequential.transcribe(item.audio_path, sample=item.sample).text
        for item in items
    }
    sequential_duration = time.perf_counter() - seq_started

    batched = build_batch_asr_backend(
        args.asr_backend,
        model=args.asr_model,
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
    for item in items:
        seq_text = sequential_text.get(item.item_id, "")
        batch_text = batch_results[item.item_id].text
        matches = seq_text == batch_text
        mismatch_count += 0 if matches else 1
        rows.append(
            {
                "component": "asr",
                "id": item.item_id,
                "split": item.sample.split if item.sample else "",
                "pair_type": "",
                "sequential_value": seq_text,
                "batched_value": batch_text,
                "abs_delta": "",
                "matches": matches,
                "passes_gate": matches,
            }
        )

    summary = {
        "backend": args.asr_backend,
        "model": args.asr_model,
        "items": len(items),
        "mismatch_count": mismatch_count,
        "sequential_duration_s": sequential_duration,
        "batched_duration_s": batched_duration,
        "batch_details": batch_details,
        "passed": bool(items) and mismatch_count == 0,
    }
    return rows, summary


def audit_speaker(
    args: argparse.Namespace,
    pairs: list[SpeakerPair],
    metadata: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sequential = build_speaker_verifier(args.speaker_backend, device=args.device)
    seq_started = time.perf_counter()
    sequential_scores = {pair.pair_id: sequential.score(pair.kws_audio, pair.cmd_audio).score for pair in pairs}
    sequential_duration = time.perf_counter() - seq_started

    batched = build_batch_speaker_scorer(args.speaker_backend, device=args.device)
    batch_started = time.perf_counter()
    batch_scores = batched.score_pairs(pairs)
    batched_duration = time.perf_counter() - batch_started
    batch_details = getattr(batched, "last_batch_details", {})

    rows: list[dict[str, Any]] = []
    deltas: list[float] = []
    pair_type_counts: dict[str, int] = {}
    for pair in pairs:
        meta = metadata.get(pair.pair_id, {})
        pair_type = meta.get("pair_type", "unknown")
        pair_type_counts[pair_type] = pair_type_counts.get(pair_type, 0) + 1
        sequential_score = sequential_scores[pair.pair_id]
        batch_score = batch_scores[pair.pair_id].score
        delta = abs(batch_score - sequential_score)
        deltas.append(delta)
        passes_gate = delta <= args.speaker_tolerance
        rows.append(
            {
                "component": "speaker",
                "id": meta.get("sample_id", pair.pair_id),
                "split": meta.get("split", ""),
                "pair_type": pair_type,
                "sequential_value": sequential_score,
                "batched_value": batch_score,
                "abs_delta": delta,
                "matches": passes_gate,
                "passes_gate": passes_gate,
            }
        )

    failure_count = sum(1 for value in deltas if value > args.speaker_tolerance)
    summary = {
        "backend": args.speaker_backend,
        "pairs": len(pairs),
        "pair_type_counts": pair_type_counts,
        "tolerance": args.speaker_tolerance,
        "failure_count": failure_count,
        "max_abs_delta": max(deltas) if deltas else None,
        "mean_abs_delta": float(np.mean(deltas)) if deltas else None,
        "sequential_duration_s": sequential_duration,
        "batched_duration_s": batched_duration,
        "batch_details": batch_details,
        "passed": bool(pairs) and failure_count == 0,
    }
    return rows, summary


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    asr = summary["asr"]
    speaker = summary["speaker"]
    lines = [
        "# XH-202615 V22d Batch Integration Gate",
        "",
        "本文档记录 V22d research-only 批处理组件集成门禁。本阶段只审计 ASR、整段 speaker score、segment speaker score 的批处理等价性，不修改 `src/infer.py`，不接入 `run_final.ps1`，不生成提交 JSON。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- 本门禁只证明批处理组件可以作为后续 online wiring 的候选基础。",
        "- CPU 小样本只能证明等价性，不能证明官方 L20 GPU 环境的加速收益。",
        "- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。",
        "",
        "## 2. 覆盖",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| samples | {summary['sample_count']} |",
        f"| ASR backend | `{asr['backend']}` |",
        f"| ASR items | {asr['items']} |",
        f"| ASR mismatch count | {asr['mismatch_count']} |",
        f"| ASR batch supported | `{asr['batch_details'].get('batch_supported', '-')}` |",
        f"| speaker backend | `{speaker['backend']}` |",
        f"| speaker pairs | {speaker['pairs']} |",
        f"| speaker failure count | {speaker['failure_count']} |",
        f"| speaker batch supported | `{speaker['batch_details'].get('batch_supported', '-')}` |",
        "",
        "## 3. 等价性结果",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| ASR sequential duration | {fmt(asr['sequential_duration_s'], 3)}s |",
        f"| ASR batched duration | {fmt(asr['batched_duration_s'], 3)}s |",
        f"| speaker sequential duration | {fmt(speaker['sequential_duration_s'], 3)}s |",
        f"| speaker batched duration | {fmt(speaker['batched_duration_s'], 3)}s |",
        f"| speaker max abs delta | {fmt(speaker['max_abs_delta'])} |",
        f"| speaker mean abs delta | {fmt(speaker['mean_abs_delta'])} |",
        "",
        "## 4. 判定",
        "",
        f"- 当前判定：`{summary['verdict']}`。",
        "- 若该门禁失败，不能实现 online batched profile。",
        "- 若该门禁在 CUDA 小样本、Full A、locked stress 都通过，下一步才允许把 batch executor 接入 research-only online profile。",
        "",
        "## 5. 下一步",
        "",
        "1. CUDA 小样本重跑：`python -m src.audit_v22d_batch_integration_gate --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --language zh --use-itn --limit-per-manifest 8 --speaker-tolerance 0.00001`。",
        "2. 若 CUDA 小样本通过，再实现 research-only online batch executor。",
        "3. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。",
    ]
    return "\n".join(lines) + "\n"


def cleanup_temp_paths(work_dir: Path, temp_paths: list[Path]) -> None:
    for path in temp_paths:
        path.unlink(missing_ok=True)
    for directory in sorted(work_dir.glob("**/*"), reverse=True):
        if directory.is_dir():
            try:
                directory.rmdir()
            except OSError:
                pass


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_paths: list[Path] = []
    try:
        samples = load_samples(parse_manifest_specs(args.manifest), args.limit_per_manifest)
        asr_items = collect_asr_items(samples)
        speaker_pairs, speaker_metadata, temp_paths = collect_speaker_pairs(
            samples=samples,
            work_dir=work_dir,
            include_segments=args.include_segments,
            max_segments_per_sample=args.max_segments_per_sample,
        )

        asr_rows, asr_summary = audit_asr(args, asr_items)
        speaker_rows, speaker_summary = audit_speaker(args, speaker_pairs, speaker_metadata)
        rows = asr_rows + speaker_rows
        verdict = (
            "batch_integration_gate_passed_research_only"
            if asr_summary["passed"] and speaker_summary["passed"]
            else "batch_integration_gate_failed"
        )
        summary = {
            "schema_version": 1,
            "profile": "v22d_batch_integration_gate",
            "status": "research_only_not_default",
            "default_profile_unchanged": "v5_post_block",
            "device": args.device,
            "sample_count": len(samples),
            "asr": asr_summary,
            "speaker": speaker_summary,
            "verdict": verdict,
            "detail_csv": args.detail_csv,
            "summary_json": args.summary_json,
            "report_md": args.report_md,
            "notes": [
                "This audit does not modify src/infer.py or run_final.ps1.",
                "Passing this gate is necessary but not sufficient for online batch wiring.",
                "CUDA full-run validation is required before any online profile.",
            ],
        }

        write_csv(args.detail_csv, rows)
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_md).write_text(render_report(summary), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": summary["status"],
                    "verdict": summary["verdict"],
                    "asr_mismatch_count": asr_summary["mismatch_count"],
                    "speaker_failure_count": speaker_summary["failure_count"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"wrote: {args.detail_csv}")
        print(f"wrote: {args.summary_json}")
        print(f"wrote: {args.report_md}")
    finally:
        cleanup_temp_paths(work_dir, temp_paths)


if __name__ == "__main__":
    main()
