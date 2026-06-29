from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from .audio import analyze_audio_quality
from .segment_evidence import SegmentEvidenceExtractor
from .speaker import build_speaker_verifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check target-speaker preservation for V19b enhanced HardPath audio."
    )
    parser.add_argument("--input-csv", default="outputs/v19_hardpath_runtime.csv")
    parser.add_argument("--output-csv", default="outputs/v19_target_preservation.csv")
    parser.add_argument("--summary-json", default="outputs/v19_target_preservation_summary.json")
    parser.add_argument("--report-md", default="docs/v19b_target_preservation_results.md")
    parser.add_argument("--speaker-backend", default="light")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-snr-improvement-db", type=float, default=1.0)
    parser.add_argument("--max-speaker-drop", type=float, default=0.03)
    parser.add_argument("--max-segment-max-drop", type=float, default=0.03)
    parser.add_argument("--segment-work-dir", default="work/v19_target_preservation_segments")
    parser.add_argument("--segment-evidence-frame-ms", type=float, default=25.0)
    parser.add_argument("--segment-evidence-hop-ms", type=float, default=10.0)
    parser.add_argument("--segment-evidence-min-rms", type=float, default=0.001)
    parser.add_argument("--segment-evidence-threshold-ratio", type=float, default=1.8)
    parser.add_argument("--segment-evidence-min-segment-s", type=float, default=0.18)
    parser.add_argument("--segment-evidence-merge-gap-s", type=float, default=0.25)
    parser.add_argument("--segment-evidence-pad-s", type=float, default=0.12)
    parser.add_argument("--segment-evidence-keep-threshold", type=float, default=0.28)
    parser.add_argument("--segment-evidence-max-segments", type=int, default=8)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def as_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def selected_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    rows = [row for row in read_csv(args.input_csv) if row.get("status") == "enhanced"]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V19b Target Preservation Results",
        "",
        "本文档记录 V19b research-only 增强音频的目标保留性检查。该阶段不执行 ASR 复跑，不生成提交 JSON，也不接入 `run_final.ps1` 默认 profile。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- 默认 speaker backend 为 `light`，只用于快速 smoke；正式候选必须改用 CAM++ 复核。",
        "- 本检查只覆盖 SNR、speaker score、segment max score；ASR 文本不过度变长需要后续在线复跑验证。",
        "",
        "## 2. Summary",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| rows | {summary['rows']} |",
        f"| preservation pass | {summary['preservation_pass']} |",
        f"| preservation pass rate | {summary['preservation_pass_rate']:.6f} |",
        f"| snr pass | {summary['snr_pass']} |",
        f"| speaker pass | {summary['speaker_pass']} |",
        f"| segment max pass | {summary['segment_max_pass']} |",
        f"| mean speaker delta | {summary['mean_speaker_delta']:.6f} |",
        f"| mean segment max delta | {summary['mean_segment_max_delta']:.6f} |",
        f"| speaker backend | `{summary['speaker_backend']}` |",
        "",
        "## 3. 判定",
        "",
        f"- 当前判定：`{summary['verdict']}`。",
        "- 若保留性不过关，V19b 不能进入 ASR 复跑；若保留性过关，也只能进入小样本 research-only ASR 复跑。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = selected_rows(args)
    speaker = build_speaker_verifier(args.speaker_backend, device=args.device)
    segment_extractor = SegmentEvidenceExtractor(
        speaker=speaker,
        work_dir=args.segment_work_dir,
        frame_ms=args.segment_evidence_frame_ms,
        hop_ms=args.segment_evidence_hop_ms,
        min_rms=args.segment_evidence_min_rms,
        threshold_ratio=args.segment_evidence_threshold_ratio,
        min_segment_s=args.segment_evidence_min_segment_s,
        merge_gap_s=args.segment_evidence_merge_gap_s,
        pad_s=args.segment_evidence_pad_s,
        keep_threshold=args.segment_evidence_keep_threshold,
        max_segments=args.segment_evidence_max_segments,
        fallback_to_full_score=True,
    )
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        started = time.perf_counter()
        kws_path = Path(row["kws_audio_path"])
        before_path = Path(row["cmd_audio_path"])
        after_path = Path(row["enhanced_audio_path"])
        before_quality = analyze_audio_quality(before_path)
        after_quality = analyze_audio_quality(after_path)
        before_score = speaker.score(kws_path, before_path)
        after_score = speaker.score(kws_path, after_path)
        before_segment = segment_extractor.extract(
            kws_path,
            before_path,
            f"{row.get('dataset','data')}__{row.get('id','sample')}__before",
            full_score=before_score,
        )
        after_segment = segment_extractor.extract(
            kws_path,
            after_path,
            f"{row.get('dataset','data')}__{row.get('id','sample')}__after",
            full_score=after_score,
        )
        snr_delta = after_quality.snr_db - before_quality.snr_db
        speaker_delta = after_score.score - before_score.score
        before_segment_max = before_segment.max_score
        after_segment_max = after_segment.max_score
        segment_delta = (
            after_segment_max - before_segment_max
            if before_segment_max is not None and after_segment_max is not None
            else None
        )
        snr_pass = snr_delta >= args.min_snr_improvement_db
        speaker_pass = speaker_delta >= -args.max_speaker_drop
        segment_pass = segment_delta is not None and segment_delta >= -args.max_segment_max_drop
        preservation_pass = snr_pass and speaker_pass and segment_pass
        output_rows.append(
            {
                "dataset": row.get("dataset", ""),
                "rule": row.get("rule", ""),
                "id": row.get("id", ""),
                "split": row.get("split", ""),
                "metric_error_type": row.get("metric_error_type", ""),
                "mode": row.get("mode", ""),
                "kws_audio_path": str(kws_path),
                "cmd_audio_path": str(before_path),
                "enhanced_audio_path": str(after_path),
                "snr_before": before_quality.snr_db,
                "snr_after": after_quality.snr_db,
                "snr_delta": snr_delta,
                "snr_pass": snr_pass,
                "speaker_score_before": before_score.score,
                "speaker_score_after": after_score.score,
                "speaker_delta": speaker_delta,
                "speaker_pass": speaker_pass,
                "segment_max_before": before_segment_max,
                "segment_max_after": after_segment_max,
                "segment_max_delta": segment_delta,
                "segment_max_pass": segment_pass,
                "segment_count_before": before_segment.segment_count,
                "segment_count_after": after_segment.segment_count,
                "segment_scored_before": before_segment.scored_segment_count,
                "segment_scored_after": after_segment.scored_segment_count,
                "preservation_pass": preservation_pass,
                "asr_length_check": "not_evaluated",
                "process_ms": (time.perf_counter() - started) * 1000.0,
            }
        )

    speaker_deltas = [float(row["speaker_delta"]) for row in output_rows]
    segment_deltas = [
        float(row["segment_max_delta"])
        for row in output_rows
        if row.get("segment_max_delta") not in {None, ""}
    ]
    preservation_pass = sum(1 for row in output_rows if as_bool(row.get("preservation_pass")))
    summary = {
        "schema_version": 1,
        "profile": "v19b_target_preservation_check",
        "status": "research_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "input_csv": args.input_csv,
        "output_csv": args.output_csv,
        "report_md": args.report_md,
        "speaker_backend": args.speaker_backend,
        "device": args.device,
        "rows": len(output_rows),
        "preservation_pass": preservation_pass,
        "preservation_pass_rate": preservation_pass / len(output_rows) if output_rows else 0.0,
        "snr_pass": sum(1 for row in output_rows if as_bool(row.get("snr_pass"))),
        "speaker_pass": sum(1 for row in output_rows if as_bool(row.get("speaker_pass"))),
        "segment_max_pass": sum(1 for row in output_rows if as_bool(row.get("segment_max_pass"))),
        "mean_speaker_delta": sum(speaker_deltas) / len(speaker_deltas) if speaker_deltas else 0.0,
        "mean_segment_max_delta": sum(segment_deltas) / len(segment_deltas) if segment_deltas else 0.0,
        "min_snr_improvement_db": args.min_snr_improvement_db,
        "max_speaker_drop": args.max_speaker_drop,
        "max_segment_max_drop": args.max_segment_max_drop,
        "verdict": (
            "preservation_smoke_passed_requires_campp_and_asr_validation"
            if output_rows and preservation_pass == len(output_rows)
            else "do_not_promote_preservation_gate_failed_or_incomplete"
        ),
        "notes": [
            "The default light speaker backend is a fast smoke, not final evidence.",
            "ASR length check is not evaluated in this stage.",
            "Do not wire V19b into run_final.ps1 default.",
        ],
    }
    write_csv(args.output_csv, output_rows)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
