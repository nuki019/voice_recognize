from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from .audio import analyze_audio_quality
from .audio import read_wav_mono
from .audio import write_wav_mono
from .data import read_jsonl
from .data import resolve_audio_path
from .frontend_denoise import MODES as DENOISE_MODES
from .frontend_denoise import apply_denoise


DEFAULT_MANIFESTS = [
    ("full_a_pos", "datasetA/pos.jsonl", "datasetA"),
    ("full_a_neg", "datasetA/neg_new.jsonl", "datasetA"),
    ("locked_stress_pos", "outputs/stress_eval_pos_locked_b.jsonl", "."),
    ("locked_stress_neg", "outputs/stress_eval_neg_locked_b.jsonl", "."),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build V19b research-only enhanced audio for selected HardPath trigger samples."
    )
    parser.add_argument("--trigger-csv", default="outputs/v19_hardpath_trigger_samples.csv")
    parser.add_argument("--rule", default="ultra_low_speech_snr6")
    parser.add_argument("--dataset", action="append", default=None, help="Optional dataset filter.")
    parser.add_argument("--manifest", action="append", default=None, help="Manifest spec NAME,JSONL,DATA_ROOT.")
    parser.add_argument("--mode", choices=DENOISE_MODES, default="spectral_gate")
    parser.add_argument("--output-dir", default="outputs/v19_hardpath_enhanced_audio")
    parser.add_argument("--output-csv", default="outputs/v19_hardpath_runtime.csv")
    parser.add_argument("--summary-json", default="outputs/v19_hardpath_enhance_summary.json")
    parser.add_argument("--report-md", default="docs/v19b_hardpath_preservation_results.md")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target-rms", type=float, default=0.045)
    parser.add_argument("--max-agc-gain", type=float, default=3.0)
    parser.add_argument("--noise-quantile", type=float, default=0.20)
    parser.add_argument("--noise-strength", type=float, default=1.0)
    parser.add_argument("--gain-floor", type=float, default=0.08)
    parser.add_argument("--min-snr-improvement-db", type=float, default=1.0)
    return parser.parse_args()


def norm_key(value: str | Path | None) -> str:
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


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


def parse_manifest_specs(values: list[str] | None) -> list[tuple[str, str, str]]:
    if not values:
        return DEFAULT_MANIFESTS
    specs: list[tuple[str, str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",")]
        if len(parts) != 3:
            raise ValueError(f"--manifest must be NAME,JSONL,DATA_ROOT, got: {value}")
        specs.append((parts[0], parts[1], parts[2]))
    return specs


def load_audio_index(manifest_specs: list[tuple[str, str, str]]) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for name, jsonl, data_root in manifest_specs:
        path = Path(jsonl)
        if not path.exists():
            continue
        for sample in read_jsonl(path, data_root):
            cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
            kws_path = resolve_audio_path(data_root, sample.kws_audio)
            entry = {
                "manifest_name": name,
                "manifest_jsonl": jsonl,
                "data_root": data_root,
                "submit_id": sample.submit_id,
                "cmd_audio_path": str(cmd_path),
                "kws_audio_path": str(kws_path),
            }
            keys = {
                sample.submit_id,
                sample.cmd_audio.as_posix(),
                norm_key(cmd_path),
            }
            try:
                keys.add(cmd_path.resolve().relative_to(Path.cwd().resolve()).as_posix())
            except ValueError:
                pass
            for key in keys:
                index[norm_key(key)] = entry
    return index


def lookup_audio(row: dict[str, str], audio_index: dict[str, dict[str, str]]) -> dict[str, str] | None:
    candidates = [row.get("id", ""), row.get("cmd_audio_path", "")]
    for candidate in candidates:
        key = norm_key(candidate)
        if key in audio_index:
            return audio_index[key]
    return None


def selected_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    rows = [row for row in read_csv(args.trigger_csv) if row.get("rule") == args.rule]
    if args.dataset:
        allowed = set(args.dataset)
        rows = [row for row in rows if row.get("dataset") in allowed]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def quality_dict(prefix: str, value: Any) -> dict[str, Any]:
    return {
        f"{prefix}_duration_s": value.duration_s,
        f"{prefix}_rms": value.rms,
        f"{prefix}_peak": value.peak,
        f"{prefix}_speech_ratio": value.speech_ratio,
        f"{prefix}_clipped_ratio": value.clipped_ratio,
        f"{prefix}_snr_db": value.snr_db,
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V19b HardPath Enhancement Preparation",
        "",
        "本文档记录 V19b research-only HardPath 增强音频准备结果。本阶段只生成增强音频和质量统计，不执行 ASR 复跑，不生成提交 JSON，也不接入 `run_final.ps1` 默认 profile。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- 增强只针对 V19 审计推荐的窄触发规则。",
        "- 本报告只证明音频准备链路可运行，不证明 CER/RR 提升。",
        "",
        "## 2. Summary",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| rule | `{summary['rule']}` |",
        f"| mode | `{summary['mode']}` |",
        f"| rows | {summary['rows']} |",
        f"| snr gate passed | {summary['snr_gate_passed']} |",
        f"| mean snr delta | {summary['mean_snr_delta_db']:.6f} |",
        f"| output csv | `{summary['output_csv']}` |",
        "",
        "## 3. 下一步",
        "",
        "1. 运行 `python -m src.target_preservation_check` 计算 speaker/segment 目标保留性。",
        "2. 只有目标保留性通过后，才允许小样本 ASR 复跑。",
        "3. 任一阶段失败都回退原始音频，不进入默认提交。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    audio_index = load_audio_index(parse_manifest_specs(args.manifest))
    rows = selected_rows(args)
    output_dir = Path(args.output_dir)
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        audio_entry = lookup_audio(row, audio_index)
        started = time.perf_counter()
        if audio_entry is None:
            output_rows.append(
                {
                    "dataset": row.get("dataset", ""),
                    "rule": row.get("rule", ""),
                    "id": row.get("id", ""),
                    "status": "missing_audio_mapping",
                }
            )
            continue
        cmd_path = Path(audio_entry["cmd_audio_path"])
        audio, sample_rate = read_wav_mono(cmd_path)
        before = analyze_audio_quality(cmd_path)
        enhanced = apply_denoise(audio, sample_rate, args.mode, args)
        out_name = f"{row.get('dataset','data')}__{args.rule}__{args.mode}__{safe_name(row.get('id','sample'))}.wav"
        enhanced_path = output_dir / out_name
        write_wav_mono(enhanced_path, enhanced, sample_rate)
        after = analyze_audio_quality(enhanced_path)
        snr_delta = after.snr_db - before.snr_db
        out: dict[str, Any] = {
            "dataset": row.get("dataset", ""),
            "rule": row.get("rule", ""),
            "id": row.get("id", ""),
            "split": row.get("split", ""),
            "metric_error_type": row.get("metric_error_type", ""),
            "label": row.get("label", ""),
            "content": row.get("content", ""),
            "mode": args.mode,
            "status": "enhanced",
            "manifest_name": audio_entry["manifest_name"],
            "cmd_audio_path": str(cmd_path),
            "kws_audio_path": audio_entry["kws_audio_path"],
            "enhanced_audio_path": str(enhanced_path),
            "snr_delta_db": snr_delta,
            "snr_gate_passed": snr_delta >= args.min_snr_improvement_db,
            "process_ms": (time.perf_counter() - started) * 1000.0,
        }
        out.update(quality_dict("before", before))
        out.update(quality_dict("after", after))
        output_rows.append(out)

    snr_deltas = [float(row["snr_delta_db"]) for row in output_rows if row.get("status") == "enhanced"]
    summary = {
        "schema_version": 1,
        "profile": "v19b_hardpath_enhance_prepare",
        "status": "research_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "trigger_csv": args.trigger_csv,
        "rule": args.rule,
        "mode": args.mode,
        "rows": len(output_rows),
        "enhanced_rows": sum(1 for row in output_rows if row.get("status") == "enhanced"),
        "missing_audio_mapping": sum(1 for row in output_rows if row.get("status") == "missing_audio_mapping"),
        "snr_gate_passed": sum(1 for row in output_rows if str(row.get("snr_gate_passed")).lower() == "true"),
        "mean_snr_delta_db": sum(snr_deltas) / len(snr_deltas) if snr_deltas else 0.0,
        "min_snr_improvement_db": args.min_snr_improvement_db,
        "output_csv": args.output_csv,
        "report_md": args.report_md,
        "notes": [
            "This script prepares enhanced audio only.",
            "Target preservation and ASR rerun are separate gates.",
            "Do not wire this path into run_final.ps1 default.",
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
