from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from .data import read_jsonl
from .data import resolve_audio_path
from .speaker import build_speaker_verifier
from .target_mask_features import extract_target_mask_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline V7 target-mask feature extraction from JSONL manifests.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--speaker-backend", default="light")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--work-dir", default="work/target_mask")
    parser.add_argument("--window-s", type=float, default=0.8)
    parser.add_argument("--hop-s", type=float, default=0.4)
    parser.add_argument("--active-threshold", type=float, default=0.28)
    parser.add_argument("--low-threshold", type=float, default=0.16)
    parser.add_argument("--min-rms", type=float, default=0.0015)
    parser.add_argument("--max-windows", type=int, default=80)
    return parser.parse_args()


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


def summarize(rows: list[dict[str, Any]], duration_s: float) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "duration_s": duration_s}
    numeric_fields = [
        "v7_window_count",
        "v7_scored_window_count",
        "v7_target_active_ratio",
        "v7_target_confidence_mean",
        "v7_target_confidence_max",
        "v7_target_confidence_top2_mean",
        "v7_non_target_speech_ratio",
        "v7_overlap_risk",
        "v7_target_speech_continuity",
        "v7_low_confidence_run_s",
        "v7_speech_ratio",
        "v7_snr_db",
    ]
    summary: dict[str, Any] = {
        "rows": len(rows),
        "duration_s": duration_s,
        "avg_duration_s_per_row": duration_s / max(len(rows), 1),
        "fallback_rows": sum(1 for row in rows if str(row.get("v7_fallback_used")).lower() == "true"),
    }
    for field in numeric_fields:
        values = [float(row[field]) for row in rows if row.get(field) not in {None, ""}]
        if not values:
            continue
        ordered = sorted(values)
        summary[f"{field}_mean"] = sum(values) / len(values)
        summary[f"{field}_p50"] = ordered[len(ordered) // 2]
        summary[f"{field}_p90"] = ordered[int(0.9 * (len(ordered) - 1))]
    return summary


def main() -> None:
    args = parse_args()
    samples = read_jsonl(args.input_jsonl, args.data_root, limit=args.limit)
    speaker = build_speaker_verifier(args.speaker_backend, device=args.device)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for sample in samples:
        kws_path = resolve_audio_path(args.data_root, sample.kws_audio)
        cmd_path = resolve_audio_path(args.data_root, sample.cmd_audio)
        features = extract_target_mask_features(
            speaker=speaker,
            kws_audio=kws_path,
            cmd_audio=cmd_path,
            submit_id=sample.submit_id,
            work_dir=args.work_dir,
            window_s=args.window_s,
            hop_s=args.hop_s,
            active_threshold=args.active_threshold,
            low_threshold=args.low_threshold,
            min_rms=args.min_rms,
            max_windows=args.max_windows,
        )
        rows.append(
            {
                "id": sample.submit_id,
                "split": sample.split,
                "kws_audio": sample.kws_audio.as_posix(),
                "cmd_audio": sample.cmd_audio.as_posix(),
                "label_available": str(sample.label is not None),
                "v7_enabled": str(features.enabled),
                "v7_window_count": features.window_count,
                "v7_scored_window_count": features.scored_window_count,
                "v7_target_active_ratio": f"{features.target_active_ratio:.8f}",
                "v7_target_active_duration_s": f"{features.target_active_duration_s:.8f}",
                "v7_target_confidence_mean": f"{features.target_confidence_mean:.8f}",
                "v7_target_confidence_max": f"{features.target_confidence_max:.8f}",
                "v7_target_confidence_top2_mean": f"{features.target_confidence_top2_mean:.8f}",
                "v7_target_confidence_std": f"{features.target_confidence_std:.8f}",
                "v7_target_confidence_p10": f"{features.target_confidence_p10:.8f}",
                "v7_target_confidence_p90": f"{features.target_confidence_p90:.8f}",
                "v7_non_target_speech_ratio": f"{features.non_target_speech_ratio:.8f}",
                "v7_overlap_risk": f"{features.overlap_risk:.8f}",
                "v7_target_speech_continuity": f"{features.target_speech_continuity:.8f}",
                "v7_low_confidence_run_s": f"{features.low_confidence_run_s:.8f}",
                "v7_speech_ratio": f"{features.speech_ratio:.8f}",
                "v7_snr_db": f"{features.snr_db:.8f}",
                "v7_fallback_used": str(features.fallback_used),
            }
        )
    duration_s = time.perf_counter() - started
    write_csv(args.output_csv, rows)
    summary = {
        "schema_version": 1,
        "profile": "v7_target_mask_features_offline",
        "status": "offline_research_not_default",
        "default_recommended": False,
        "input_jsonl": args.input_jsonl,
        "data_root": args.data_root,
        "speaker_backend": args.speaker_backend,
        "window_s": args.window_s,
        "hop_s": args.hop_s,
        "active_threshold": args.active_threshold,
        "low_threshold": args.low_threshold,
        "min_rms": args.min_rms,
        "max_windows": args.max_windows,
        "summary": summarize(rows, duration_s),
        "notes": [
            "Offline feature extraction only; it does not change ASR audio, decisions, or submission JSON.",
            "Without frame-level labels this is a sliding-window target evidence proxy, not a trained TS-VAD model.",
        ],
    }
    output = Path(args.summary_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote: {args.output_csv}")
    print(f"wrote: {args.summary_output}")
    print(json.dumps(summary["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
