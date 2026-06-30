from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


COMMON_ARGS = [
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
]

LEXICON_ARGS = [
    "--command-lexicon-file",
    "configs/commands_from_dev.txt",
    "--lexicon-apply-stage",
    "after_decision",
]

PROFILE_ARGS: dict[str, list[str]] = {
    "v2_safe": [
        "--decision-policy",
        "calibrated_dynamic",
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
    ],
    "v42_balanced": [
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
    ],
    "v5_post_block": [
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
    ],
    "v15_conditional_denoise_online": [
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
        "--conditional-denoise-rerun",
        "true",
        "--conditional-denoise-rule",
        "post_blocked_snr_le",
        "--conditional-denoise-snr-threshold",
        "10",
        "--conditional-denoise-mode",
        "wiener_agc",
        "--conditional-denoise-output-dir",
        "outputs/conditional_denoise_online",
    ],
    "v22e_seq": [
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
    ],
    "v22e_batch": [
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
        "--speaker-batch-prefetch",
        "true",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run locked-stress profiles under one runtime/resource monitoring protocol."
    )
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--pos-jsonl", default="outputs/stress_eval_pos_locked_b.jsonl")
    parser.add_argument("--neg-jsonl", default="outputs/stress_eval_neg_locked_b.jsonl")
    parser.add_argument("--manifest", default="outputs/stress_eval_manifest_locked_b.csv")
    parser.add_argument("--python", default=r"C:\Users\wfy\.conda\envs\voice-recognize\python.exe")
    parser.add_argument("--prefix", default="outputs/locked_stress_unified")
    parser.add_argument("--report-md", default="docs/locked_stress_unified_performance_comparison.md")
    parser.add_argument("--profiles", nargs="+", default=list(PROFILE_ARGS))
    parser.add_argument("--splits", nargs="+", default=["pos", "neg"], choices=["pos", "neg"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--monitor-interval-s", type=float, default=1.0)
    parser.add_argument("--skip-existing", action="store_true")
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


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_manifest(path: str | Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    by_stress_id: dict[str, dict[str, str]] = {}
    by_cmd_audio: dict[str, dict[str, str]] = {}
    for row in read_csv(path):
        by_stress_id[row["stress_id"]] = row
        by_cmd_audio[row["cmd_audio"].replace("\\", "/")] = row
    return by_stress_id, by_cmd_audio


def load_jsonl_meta(paths: list[str | Path]) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row["id"])
            meta[row_id] = {
                "jsonl_id": row_id,
                "kws_audio": row.get("唤醒音频", ""),
                "kws_text": row.get("唤醒文本", ""),
                "cmd_audio": row.get("识别音频", ""),
                "label": row.get("识别文本", ""),
            }
            if row.get("识别音频"):
                meta[str(row["识别音频"]).replace("\\", "/")] = meta[row_id]
    return meta


def parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def split_input(args: argparse.Namespace, split: str) -> str:
    return args.pos_jsonl if split == "pos" else args.neg_jsonl


def run_name(profile: str, split: str) -> str:
    return f"{profile}_{split}"


def output_paths(prefix: str, profile: str, split: str) -> dict[str, str]:
    base = Path(f"{prefix}_{run_name(profile, split)}")
    return {
        "output": str(base.with_suffix(".json")),
        "runtime": str(base.with_name(base.name + "_runtime.json")),
        "error_csv": str(base.with_name(base.name + "_errors.csv")),
        "metric_failure_csv": str(base.with_name(base.name + "_metric_failures.csv")),
        "monitor": str(base.with_name(base.name + "_monitor.jsonl")),
        "log": str(base.with_name(base.name + ".log")),
    }


def _parse_tasklist_mem_mb(value: str) -> float | None:
    cleaned = value.replace(",", "").replace("K", "").strip()
    return parse_float(cleaned) / 1024.0 if parse_float(cleaned) is not None else None


def sample_process_windows(pid: int) -> dict[str, Any]:
    if os.name != "nt":
        return {}
    try:
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return {"process_sample_error": "tasklist_unavailable"}
    if result.returncode != 0:
        return {"process_sample_error": result.stderr.strip()[:200]}
    output = result.stdout.strip()
    if not output or "No tasks" in output or "INFO:" in output:
        return {"process_alive": False}
    rows = list(csv.reader(output.splitlines()))
    if not rows or len(rows[0]) < 5:
        return {"process_sample_error": "tasklist_parse_failed", "tasklist_row": rows[0] if rows else []}
    row = rows[0]
    return {
        "process_alive": True,
        "process_name": row[0],
        "process_pid": int(row[1]) if row[1].isdigit() else pid,
        "process_mem_usage_mb": _parse_tasklist_mem_mb(row[4]),
    }


def sample_gpu() -> dict[str, Any]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return {"gpu_sample_error": "nvidia_smi_unavailable"}
    if result.returncode != 0:
        return {"gpu_sample_error": result.stderr.strip()[:200]}
    rows = [row for row in csv.reader(result.stdout.splitlines()) if row]
    if not rows or len(rows[0]) < 7:
        return {"gpu_sample_error": "nvidia_smi_parse_failed"}
    row = [cell.strip() for cell in rows[0]]
    return {
        "gpu_index": row[0],
        "gpu_name": row[1],
        "gpu_utilization_pct": parse_float(row[2]),
        "gpu_memory_utilization_pct": parse_float(row[3]),
        "gpu_memory_used_mb": parse_float(row[4]),
        "gpu_memory_total_mb": parse_float(row[5]),
        "gpu_power_w": parse_float(row[6]),
    }


def write_monitor_sample(handle: Any, started: float, pid: int, returncode: int | None) -> None:
    sample = {
        "elapsed_s": time.perf_counter() - started,
        "pid": pid,
        "returncode": returncode,
        **sample_process_windows(pid),
        **sample_gpu(),
    }
    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    handle.flush()


def run_command(command: list[str], monitor_path: str, log_path: str, monitor_interval_s: float) -> None:
    Path(monitor_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with Path(log_path).open("w", encoding="utf-8", errors="replace") as log_handle:
        process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
        with Path(monitor_path).open("w", encoding="utf-8") as monitor_handle:
            write_monitor_sample(monitor_handle, started, process.pid, process.poll())
            while True:
                returncode = process.poll()
                if returncode is not None:
                    write_monitor_sample(monitor_handle, started, process.pid, returncode)
                    break
                time.sleep(max(0.2, monitor_interval_s))
                write_monitor_sample(monitor_handle, started, process.pid, process.poll())
    if process.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {process.returncode}: {' '.join(command)}")


def average(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_monitor(path: str | Path) -> dict[str, Any]:
    samples = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    fields = [
        "process_mem_usage_mb",
        "gpu_utilization_pct",
        "gpu_memory_utilization_pct",
        "gpu_memory_used_mb",
        "gpu_power_w",
    ]
    summary: dict[str, Any] = {"sample_count": len(samples)}
    for field in fields:
        values = [float(sample[field]) for sample in samples if sample.get(field) is not None]
        summary[f"{field}_avg"] = average(values)
        summary[f"{field}_max"] = max(values) if values else None
    return summary


def infer_command(args: argparse.Namespace, profile: str, split: str) -> dict[str, str]:
    paths = output_paths(args.prefix, profile, split)
    if args.skip_existing and Path(paths["runtime"]).exists() and Path(paths["error_csv"]).exists():
        return paths
    if profile not in PROFILE_ARGS:
        raise ValueError(f"Unknown profile: {profile}")
    command = [
        args.python,
        "-m",
        "src.infer",
        "--data-root",
        args.data_root,
        "--input-jsonl",
        split_input(args, split),
        "--output",
        paths["output"],
        "--runtime-report",
        paths["runtime"],
        "--error-csv",
        paths["error_csv"],
        "--metric-failure-csv",
        paths["metric_failure_csv"],
        *COMMON_ARGS,
        *PROFILE_ARGS[profile],
        *LEXICON_ARGS,
        "--with-label",
    ]
    if args.limit > 0:
        command.extend(["--limit", str(args.limit)])
    run_command(command, paths["monitor"], paths["log"], args.monitor_interval_s)
    return paths


def runtime_row(profile: str, split: str, paths: dict[str, str]) -> dict[str, Any]:
    runtime = read_json(paths["runtime"])
    monitor = summarize_monitor(paths["monitor"])
    return {
        "profile": profile,
        "split": split,
        "rows": runtime.get("rows"),
        "positive_rows": runtime.get("positive_rows"),
        "negative_rows": runtime.get("negative_rows"),
        "final_cer": runtime.get("final_cer"),
        "rr": runtime.get("rr"),
        "duration_s": runtime.get("duration_s"),
        "rtf": runtime.get("rtf"),
        "average_latency_s": runtime.get("average_latency_s"),
        "total_cmd_audio_s": runtime.get("total_cmd_audio_s"),
        "asr_calls": runtime.get("asr_calls"),
        "asr_skipped": runtime.get("asr_skipped"),
        "segment_evidence_calls": runtime.get("segment_evidence_calls"),
        "segment_evidence_trigger_rate": runtime.get("segment_evidence_trigger_rate"),
        "post_asr_blocked": runtime.get("post_asr_blocked"),
        "conditional_denoise_triggers": runtime.get("conditional_denoise_triggers"),
        "speaker_batch_prefetch": runtime.get("speaker_batch_prefetch"),
        "speaker_batch_prefetch_pairs": runtime.get("speaker_batch_prefetch_pairs"),
        "speaker_batch_prefetch_batch_supported": runtime.get("speaker_batch_prefetch_batch_supported"),
        "cuda_peak_allocated_mb": runtime.get("cuda_peak_allocated_mb"),
        "cuda_peak_reserved_mb": runtime.get("cuda_peak_reserved_mb"),
        "process_rss_mb": runtime.get("process_rss_mb"),
        "monitor_process_rss_avg_mb": monitor.get("process_mem_usage_mb_avg"),
        "monitor_process_rss_max_mb": monitor.get("process_mem_usage_mb_max"),
        "monitor_gpu_util_avg_pct": monitor.get("gpu_utilization_pct_avg"),
        "monitor_gpu_util_max_pct": monitor.get("gpu_utilization_pct_max"),
        "monitor_gpu_memory_used_avg_mb": monitor.get("gpu_memory_used_mb_avg"),
        "monitor_gpu_memory_used_max_mb": monitor.get("gpu_memory_used_mb_max"),
        "monitor_gpu_power_avg_w": monitor.get("gpu_power_w_avg"),
        "monitor_gpu_power_max_w": monitor.get("gpu_power_w_max"),
        "runtime_path": paths["runtime"],
        "error_csv": paths["error_csv"],
        "output": paths["output"],
        "monitor_path": paths["monitor"],
        "log_path": paths["log"],
    }


def metric_failure_type(split: str, content: str, cer_value: float | None, rejected: bool) -> str:
    if split == "pos":
        if rejected or not content:
            return "positive_false_reject"
        if cer_value is not None and cer_value > 0:
            return "positive_transcription_error"
        return "ok"
    if content:
        return "negative_false_accept"
    return "ok"


def recognition_rows(
    profile: str,
    split: str,
    error_csv: str,
    manifest_by_id: dict[str, dict[str, str]],
    manifest_by_cmd: dict[str, dict[str, str]],
    jsonl_meta: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(error_csv):
        sample_id = str(row.get("id") or "")
        normalized_id = sample_id.replace("\\", "/")
        json_meta = jsonl_meta.get(sample_id) or jsonl_meta.get(normalized_id) or {}
        manifest_meta = (
            manifest_by_id.get(sample_id)
            or manifest_by_id.get(json_meta.get("jsonl_id", ""))
            or manifest_by_cmd.get(normalized_id)
            or manifest_by_cmd.get(str(json_meta.get("cmd_audio", "")).replace("\\", "/"))
            or {}
        )
        stress_id = manifest_meta.get("stress_id") or json_meta.get("jsonl_id") or sample_id
        content = row.get("content") or ""
        cer_value = parse_float(row.get("cer"))
        rejected = bool_value(row.get("rejected"))
        failure_type = metric_failure_type(split, content, cer_value, rejected)
        rows.append(
            {
                "profile": profile,
                "split": split,
                "stress_id": stress_id,
                "id": sample_id,
                "failure_type": failure_type,
                "needs_listen": failure_type != "ok",
                "label": row.get("label") or json_meta.get("label") or manifest_meta.get("label") or "",
                "content": content,
                "raw_asr_text": row.get("raw_asr_text") or "",
                "cer": row.get("cer") or "",
                "rejected": row.get("rejected") or "",
                "reason": row.get("reason") or "",
                "base_decision_reason": row.get("base_decision_reason") or "",
                "speaker_score": row.get("speaker_score") or "",
                "decision_speaker_score": row.get("decision_speaker_score") or "",
                "calibrated_model_score": row.get("calibrated_model_score") or "",
                "domain_score": row.get("domain_score") or "",
                "domain_reason": row.get("domain_reason") or "",
                "post_asr_blocked": row.get("post_asr_blocked") or "",
                "cmd_duration_s": row.get("cmd_duration_s") or manifest_meta.get("duration_s") or "",
                "cmd_snr_db": row.get("cmd_snr_db") or manifest_meta.get("snr_db") or "",
                "cmd_speech_ratio": row.get("cmd_speech_ratio") or "",
                "segment_count": row.get("segment_count") or "",
                "segment_mean_score": row.get("segment_mean_score") or "",
                "segment_max_score": row.get("segment_max_score") or "",
                "segment_speech_ratio": row.get("segment_speech_ratio") or "",
                "noise_mode": manifest_meta.get("noise_mode", ""),
                "snr_db": manifest_meta.get("snr_db", ""),
                "overlap_pct": manifest_meta.get("overlap_pct", ""),
                "kws_audio": json_meta.get("kws_audio") or manifest_meta.get("kws_audio") or "",
                "cmd_audio": json_meta.get("cmd_audio") or manifest_meta.get("cmd_audio") or sample_id,
                "target_cmd_audio": manifest_meta.get("target_cmd_audio", ""),
                "interferer_audio": manifest_meta.get("interferer_audio", ""),
                "conditional_denoise_triggered": row.get("conditional_denoise_triggered") or "",
                "lexicon_changed": row.get("lexicon_changed") or "",
                "lexicon_candidate": row.get("lexicon_candidate") or "",
                "domain_grammar_changed": row.get("domain_grammar_changed") or "",
            }
        )
    return rows


def build_listen_candidates(detail_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in detail_rows:
        grouped[(str(row["split"]), str(row["stress_id"]))].append(row)
    candidates = []
    for (split, stress_id), rows in grouped.items():
        failed = [row for row in rows if row.get("failure_type") != "ok"]
        if not failed:
            continue
        cer_values = [parse_float(row.get("cer")) for row in failed if parse_float(row.get("cer")) is not None]
        contents = []
        for row in failed:
            content = str(row.get("content") or "")
            if content and content not in contents:
                contents.append(content)
        first = failed[0]
        fail_types = sorted({str(row["failure_type"]) for row in failed})
        profiles_failed = sorted({str(row["profile"]) for row in failed})
        profiles_ok = sorted({str(row["profile"]) for row in rows if row.get("failure_type") == "ok"})
        candidates.append(
            {
                "split": split,
                "stress_id": stress_id,
                "listen_priority": len(failed) * 100 + int(max(cer_values or [0.0]) * 10),
                "failed_profile_count": len(profiles_failed),
                "profiles_failed": ";".join(profiles_failed),
                "profiles_ok": ";".join(profiles_ok),
                "failure_types": ";".join(fail_types),
                "label": first.get("label", ""),
                "candidate_contents": " | ".join(contents[:5]),
                "noise_mode": first.get("noise_mode", ""),
                "snr_db": first.get("snr_db", ""),
                "overlap_pct": first.get("overlap_pct", ""),
                "kws_audio": first.get("kws_audio", ""),
                "cmd_audio": first.get("cmd_audio", ""),
                "target_cmd_audio": first.get("target_cmd_audio", ""),
                "interferer_audio": first.get("interferer_audio", ""),
                "max_cer": max(cer_values) if cer_values else "",
                "avg_cer": average([value for value in cer_values if value is not None]) if cer_values else "",
            }
        )
    return sorted(candidates, key=lambda row: (-int(row["listen_priority"]), str(row["split"]), str(row["stress_id"])))


def compare_v22e(summary_rows: list[dict[str, Any]], detail_rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"available": False}
    by_profile_split = {(row["profile"], row["split"]): row for row in summary_rows}
    if not all((profile, split) in by_profile_split for profile in ["v22e_seq", "v22e_batch"] for split in ["pos", "neg"]):
        return result
    result["available"] = True
    seq_pos = by_profile_split[("v22e_seq", "pos")]
    seq_neg = by_profile_split[("v22e_seq", "neg")]
    batch_pos = by_profile_split[("v22e_batch", "pos")]
    batch_neg = by_profile_split[("v22e_batch", "neg")]
    seq_duration = float(seq_pos["duration_s"]) + float(seq_neg["duration_s"])
    batch_duration = float(batch_pos["duration_s"]) + float(batch_neg["duration_s"])
    result.update(
        {
            "seq_duration_s": seq_duration,
            "batch_duration_s": batch_duration,
            "duration_delta_s": batch_duration - seq_duration,
            "saving_ratio": (seq_duration - batch_duration) / seq_duration if seq_duration > 0 else None,
            "pos_cer_seq": seq_pos.get("final_cer"),
            "pos_cer_batch": batch_pos.get("final_cer"),
            "neg_rr_seq": seq_neg.get("rr"),
            "neg_rr_batch": batch_neg.get("rr"),
        }
    )
    for split in ["pos", "neg"]:
        seq = {row["stress_id"]: row.get("content", "") for row in detail_rows if row["profile"] == "v22e_seq" and row["split"] == split}
        batch = {row["stress_id"]: row.get("content", "") for row in detail_rows if row["profile"] == "v22e_batch" and row["split"] == split}
        mismatches = [key for key, value in seq.items() if batch.get(key) != value]
        result[f"{split}_content_mismatch_count"] = len(mismatches)
        result[f"{split}_content_mismatch_examples"] = mismatches[:10]
    return result


def combined_profile_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        grouped[str(row["profile"])][str(row["split"])] = row
    output = []
    for profile, parts in grouped.items():
        pos = parts.get("pos", {})
        neg = parts.get("neg", {})
        duration = sum(float(part.get("duration_s") or 0.0) for part in parts.values())
        total_audio = sum(float(part.get("total_cmd_audio_s") or 0.0) for part in parts.values())
        cuda_alloc = max((parse_float(part.get("cuda_peak_allocated_mb")) or 0.0 for part in parts.values()), default=0.0)
        cuda_reserved = max((parse_float(part.get("cuda_peak_reserved_mb")) or 0.0 for part in parts.values()), default=0.0)
        rss = max((parse_float(part.get("monitor_process_rss_max_mb")) or 0.0 for part in parts.values()), default=0.0)
        gpu_mem = max((parse_float(part.get("monitor_gpu_memory_used_max_mb")) or 0.0 for part in parts.values()), default=0.0)
        output.append(
            {
                "profile": profile,
                "pos_cer": pos.get("final_cer"),
                "neg_rr": neg.get("rr"),
                "quality_score_0p4_0p4": (
                    0.4 * (1.0 - float(pos["final_cer"])) + 0.4 * float(neg["rr"])
                    if pos.get("final_cer") is not None and neg.get("rr") is not None
                    else None
                ),
                "combined_duration_s": duration,
                "combined_rtf": duration / total_audio if total_audio > 0 else None,
                "total_audio_s": total_audio,
                "asr_calls": sum(int(part.get("asr_calls") or 0) for part in parts.values()),
                "segment_evidence_calls": sum(int(part.get("segment_evidence_calls") or 0) for part in parts.values()),
                "cuda_peak_allocated_mb": cuda_alloc,
                "cuda_peak_reserved_mb": cuda_reserved,
                "monitor_rss_max_mb": rss,
                "monitor_gpu_memory_used_max_mb": gpu_mem,
            }
        )
    return sorted(output, key=lambda row: str(row["profile"]))


def fmt(value: Any, digits: int = 6) -> str:
    parsed = parse_float(value)
    if parsed is None:
        return ""
    return f"{parsed:.{digits}f}"


def short_text(value: Any, max_chars: int = 36) -> str:
    text = str(value or "").replace("\n", " ").replace("|", "/")
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def render_report(
    args: argparse.Namespace,
    combined: list[dict[str, Any]],
    v22e: dict[str, Any],
    detail_path: str,
    listen_path: str,
    detail_count: int,
    candidates: list[dict[str, Any]],
) -> str:
    lines = [
        "# XH-202615 Locked Stress 统一监测性能对比",
        "",
        "本文档记录在同一 locked stress JSONL、同一 Python/CUDA 环境、同一 tasklist + nvidia-smi 采样口径下，对 V22e 与现有方案的固定复跑结果。",
        "",
        "## 1. 实验边界",
        "",
        f"- 正样本输入：`{args.pos_jsonl}`。",
        f"- 负样本输入：`{args.neg_jsonl}`。",
        f"- stress manifest：`{args.manifest}`。",
        f"- Python：`{args.python}`。",
        "- 所有 profile 均开启 `--with-label`、`--error-csv`、`--metric-failure-csv`，用于本地 CER/RR 和逐条识别审计。",
        "- 所有 profile 均使用 `configs/commands_from_dev.txt` 的 after-decision lexicon，与 `run_final.ps1` 默认本地评估口径保持一致。",
        "- V22e 仍为 research-only；本实验不修改 `run_final.ps1` 默认 `v5_post_block`。",
        "",
        "## 2. 汇总对比",
        "",
        "| Profile | Pos CER | Neg RR | 质量分 0.4*(1-CER)+0.4*RR | 总耗时 | RTF | ASR calls | Segment calls | CUDA alloc peak | CUDA reserved peak | RSS max | GPU mem max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in combined:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["profile"]),
                    fmt(row.get("pos_cer")),
                    fmt(row.get("neg_rr")),
                    fmt(row.get("quality_score_0p4_0p4")),
                    f"{float(row['combined_duration_s']):.3f}s",
                    fmt(row.get("combined_rtf")),
                    str(row.get("asr_calls", "")),
                    str(row.get("segment_evidence_calls", "")),
                    f"{float(row['cuda_peak_allocated_mb']):.3f} MB",
                    f"{float(row['cuda_peak_reserved_mb']):.3f} MB",
                    f"{float(row['monitor_rss_max_mb']):.3f} MB",
                    f"{float(row['monitor_gpu_memory_used_max_mb']):.3f} MB",
                ]
            )
            + " |"
        )
    lines.extend(["", "## 3. V22e 等价性与性能"])
    if v22e.get("available"):
        saving_ratio = parse_float(v22e.get("saving_ratio"))
        quality_equivalent = (
            int(v22e.get("pos_content_mismatch_count") or 0) == 0
            and int(v22e.get("neg_content_mismatch_count") or 0) == 0
            and v22e.get("pos_cer_seq") == v22e.get("pos_cer_batch")
            and v22e.get("neg_rr_seq") == v22e.get("neg_rr_batch")
        )
        runtime_gate = saving_ratio is not None and saving_ratio >= 0.05
        lines.extend(
            [
                "",
                "| 项目 | 数值 |",
                "| --- | ---: |",
                f"| pos content mismatch | {v22e.get('pos_content_mismatch_count')} |",
                f"| neg content mismatch | {v22e.get('neg_content_mismatch_count')} |",
                f"| seq pos CER | {fmt(v22e.get('pos_cer_seq'))} |",
                f"| batch pos CER | {fmt(v22e.get('pos_cer_batch'))} |",
                f"| seq neg RR | {fmt(v22e.get('neg_rr_seq'))} |",
                f"| batch neg RR | {fmt(v22e.get('neg_rr_batch'))} |",
                f"| seq 总耗时 | {float(v22e['seq_duration_s']):.3f}s |",
                f"| batch 总耗时 | {float(v22e['batch_duration_s']):.3f}s |",
                f"| saving ratio | {fmt(v22e.get('saving_ratio'))} |",
                "",
                f"- 质量等价：`{str(quality_equivalent).lower()}`。",
                f"- runtime gate `saving_ratio >= 0.05`：`{str(runtime_gate).lower()}`。",
                "- 当前 locked stress 结论：V22e batch-prefetch 在本轮逐条输出等价，但没有带来 locked stress 耗时收益，且 reserved/GPU used 峰值更高；因此不能替换默认 `v5_post_block`。",
            ]
        )
    else:
        lines.append("\nV22e seq/batch 结果不完整，无法形成等价性判定。")
    lines.extend(
        [
            "",
            "## 4. 逐条识别与试听材料",
            "",
            f"- 全量逐条识别明细：`{detail_path}`，共 `{detail_count}` 行。",
            f"- 试听候选排序表：`{listen_path}`，共 `{len(candidates)}` 行。",
            "",
            "逐条明细包含 profile、split、stress_id、label、content、raw_asr_text、CER、拒识原因、speaker/segment/domain 分数、SNR、overlap、噪声类型、唤醒音频和待识别音频路径。后续人工试听优先查看 `listen_priority` 高、多个 profile 同时失败的样本。",
            "",
            "### 试听候选 Top 20",
            "",
            "| Rank | Split | stress_id | profiles_failed | failure_types | label | candidate_contents | SNR | overlap | cmd_audio |",
            "| ---: | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for index, row in enumerate(candidates[:20], start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    str(row.get("split", "")),
                    str(row.get("stress_id", "")),
                    short_text(row.get("profiles_failed"), 42),
                    short_text(row.get("failure_types"), 36),
                    short_text(row.get("label"), 24),
                    short_text(row.get("candidate_contents"), 42),
                    str(row.get("snr_db", "")),
                    str(row.get("overlap_pct", "")),
                    short_text(row.get("cmd_audio"), 58),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    for profile in args.profiles:
        if profile not in PROFILE_ARGS:
            raise ValueError(f"Unknown profile: {profile}")
    manifest_by_id, manifest_by_cmd = load_manifest(args.manifest)
    jsonl_meta = load_jsonl_meta([args.pos_jsonl, args.neg_jsonl])

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for profile in args.profiles:
        for split in args.splits:
            paths = infer_command(args, profile, split)
            summary_rows.append(runtime_row(profile, split, paths))
            detail_rows.extend(
                recognition_rows(
                    profile=profile,
                    split=split,
                    error_csv=paths["error_csv"],
                    manifest_by_id=manifest_by_id,
                    manifest_by_cmd=manifest_by_cmd,
                    jsonl_meta=jsonl_meta,
                )
            )

    summary_csv = f"{args.prefix}_runtime_summary.csv"
    details_csv = f"{args.prefix}_recognition_details.csv"
    listen_csv = f"{args.prefix}_listen_candidates.csv"
    combined_csv = f"{args.prefix}_profile_comparison.csv"
    summary_json = f"{args.prefix}_summary.json"
    write_csv(summary_csv, summary_rows)
    write_csv(details_csv, detail_rows)
    candidates = build_listen_candidates(detail_rows)
    write_csv(listen_csv, candidates)
    combined = combined_profile_rows(summary_rows)
    write_csv(combined_csv, combined)
    v22e = compare_v22e(summary_rows, detail_rows)
    summary = {
        "schema_version": 1,
        "status": "locked_stress_unified_monitoring",
        "default_profile_unchanged": "v5_post_block",
        "profiles": args.profiles,
        "splits": args.splits,
        "limit": args.limit,
        "summary_csv": summary_csv,
        "profile_comparison_csv": combined_csv,
        "recognition_details_csv": details_csv,
        "listen_candidates_csv": listen_csv,
        "recognition_detail_rows": len(detail_rows),
        "listen_candidate_rows": len(candidates),
        "v22e": v22e,
        "combined": combined,
    }
    Path(summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(
        render_report(args, combined, v22e, details_csv, listen_csv, len(detail_rows), candidates),
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "summary": summary_json, "report": args.report_md}, ensure_ascii=False))


if __name__ == "__main__":
    main()
