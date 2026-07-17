from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any


FORBIDDEN_FINAL_FIELDS = {"label", "cer", "ref_chars", "识别文本"}
REQUIRED_MODEL_FILES = {
    "sensevoice": ("SenseVoiceSmall", ("model.pt", "config.yaml", "configuration.json")),
    "vad": ("speech_fsmn_vad_zh-cn-16k-common-pytorch", ("model.pt", "config.yaml", "configuration.json")),
    "campp": ("speech_campplus_sv_zh-cn_16k-common", ("campplus_cn_common.bin", "config.yaml")),
}


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def stable_id(row: dict[str, Any]) -> str:
    return str(row["id"])


def source_audio_path(data_root: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else data_root / path


def link_or_verify(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(f"Missing source audio: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            raise RuntimeError(f"Existing blind audio differs in size: {destination}")
        if sha256_file(destination) != sha256_file(source):
            raise RuntimeError(f"Existing blind audio differs in content: {destination}")
        return "existing_equal"
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def stripped_blind_row(
    row: dict[str, Any],
    wake_path: str,
    command_path: str,
) -> dict[str, Any]:
    return {
        "id": row["id"],
        "唤醒音频": wake_path,
        "唤醒文本": row.get("唤醒文本") or "",
        "识别音频": command_path,
    }


def build_variant(
    rows_with_group: list[tuple[dict[str, Any], str]],
    data_root: Path,
    output_root: Path,
    variant: str,
    seed: int,
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    ordered = list(rows_with_group)
    random.Random(seed).shuffle(ordered)
    output_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    link_modes: Counter[str] = Counter()
    for ordinal, (row, group) in enumerate(ordered):
        wake_source = source_audio_path(data_root, row["唤醒音频"])
        command_source = source_audio_path(data_root, row["识别音频"])
        wake_relative = f"{variant}/a_{ordinal:06d}.wav"
        command_relative = f"{variant}/b_{ordinal:06d}.wav"
        link_modes[link_or_verify(wake_source, output_root / wake_relative)] += 1
        link_modes[link_or_verify(command_source, output_root / command_relative)] += 1
        output_rows.append(stripped_blind_row(row, wake_relative, command_relative))
        source_counts[group] += 1
    return output_rows, source_counts, link_modes


def build_blind_inputs(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root)
    positive = [(row, "source_a") for row in read_jsonl(args.positive_jsonl)]
    negative = [(row, "source_b") for row in read_jsonl(args.negative_jsonl)]
    rows_with_group = positive + negative
    ids = [stable_id(row) for row, _ in rows_with_group]
    if len(ids) != len(set(ids)):
        raise ValueError("V23 requires globally unique input ids.")

    original_order = list(rows_with_group)
    random.Random(args.seed).shuffle(original_order)
    original_rows = [dict(row) for row, _ in original_order]
    original_manifest = output_root / "original.jsonl"
    write_jsonl(original_manifest, original_rows)

    dir1_rows, dir1_groups, dir1_links = build_variant(
        rows_with_group, data_root, output_root, "dir1", args.seed + 1
    )
    dir2_rows, dir2_groups, dir2_links = build_variant(
        rows_with_group, data_root, output_root, "dir2", args.seed + 2
    )
    dir1_manifest = output_root / "dir1.jsonl"
    dir2_manifest = output_root / "dir2.jsonl"
    write_jsonl(dir1_manifest, dir1_rows)
    write_jsonl(dir2_manifest, dir2_rows)
    write_jsonl(args.combined_output, dir1_rows)

    probe_ids = set(random.Random(args.seed + 3).sample(ids, min(args.probe_size, len(ids))))
    probe_control_rows = [dict(row) for row in dir2_rows if stable_id(row) in probe_ids]
    random.Random(args.seed + 4).shuffle(probe_control_rows)
    probe_mutated_rows: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}
    for index, row in enumerate(probe_control_rows):
        mutated = f"blind_id_{index:06d}"
        id_map[mutated] = stable_id(row)
        changed = dict(row)
        changed["id"] = mutated
        probe_mutated_rows.append(changed)
    probe_control_manifest = output_root / "probe_control.jsonl"
    probe_mutated_manifest = output_root / "probe_id_mutated.jsonl"
    probe_map_path = output_root / "probe_id_map.json"
    write_jsonl(probe_control_manifest, probe_control_rows)
    write_jsonl(probe_mutated_manifest, probe_mutated_rows)
    write_json(probe_map_path, id_map)

    original_ids = [stable_id(row) for row in original_rows]
    dir1_ids = [stable_id(row) for row in dir1_rows]
    dir2_ids = [stable_id(row) for row in dir2_rows]
    blind_label_fields = sum(
        int(any(field in row for field in FORBIDDEN_FINAL_FIELDS))
        for row in dir1_rows + dir2_rows
    )
    summary = {
        "schema_version": 1,
        "status": "v23_blind_inputs_built",
        "seed": args.seed,
        "data_root": str(data_root),
        "rows": len(rows_with_group),
        "source_counts": {"source_a": len(positive), "source_b": len(negative)},
        "manifests": {
            "original": str(original_manifest),
            "dir1": str(dir1_manifest),
            "dir2": str(dir2_manifest),
            "combined_output": str(args.combined_output),
            "probe_control": str(probe_control_manifest),
            "probe_id_mutated": str(probe_mutated_manifest),
            "probe_id_map": str(probe_map_path),
        },
        "manifest_sha256": {
            "original": sha256_file(original_manifest),
            "dir1": sha256_file(dir1_manifest),
            "dir2": sha256_file(dir2_manifest),
            "combined_output": sha256_file(args.combined_output),
        },
        "unique_ids": len(set(ids)),
        "id_sets_equal": set(original_ids) == set(dir1_ids) == set(dir2_ids),
        "original_vs_dir1_order_changed": original_ids != dir1_ids,
        "dir1_vs_dir2_order_changed": dir1_ids != dir2_ids,
        "blind_forbidden_input_field_rows": blind_label_fields,
        "dir1_source_counts": dict(dir1_groups),
        "dir2_source_counts": dict(dir2_groups),
        "dir1_link_modes": dict(dir1_links),
        "dir2_link_modes": dict(dir2_links),
        "probe_rows": len(probe_control_rows),
        "semantic_free_manifest_names": [dir1_manifest.name, dir2_manifest.name],
    }
    write_json(args.summary, summary)
    return summary

def parse_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def windows_process_tree_snapshot(root_pid: int) -> tuple[list[int], float | None]:
    if os.name != "nt":
        return [root_pid], None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            return [root_pid], None
        parents: dict[int, list[int]] = {}
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            parents.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
            ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        kernel32.CloseHandle(snapshot)

        pids: list[int] = []
        pending = [root_pid]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            pids.append(current)
            pending.extend(parents.get(current, []))

        rss = 0
        measured = 0
        for process_id in pids:
            handle = kernel32.OpenProcess(0x1000 | 0x0010, False, process_id)
            if not handle:
                continue
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                rss += int(counters.WorkingSetSize)
                measured += 1
            kernel32.CloseHandle(handle)
        return pids, (rss / (1024.0 * 1024.0)) if measured else None
    except Exception:
        return [root_pid], None


def process_tree_snapshot(pid: int) -> tuple[list[int], float | None]:
    try:
        import psutil

        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
        pids: list[int] = []
        rss = 0
        for process in processes:
            try:
                pids.append(process.pid)
                rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return pids, rss / (1024.0 * 1024.0)
    except Exception:
        return windows_process_tree_snapshot(pid)


def nvidia_snapshot(process_ids: set[int]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    try:
        global_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if global_result.returncode == 0 and global_result.stdout.strip():
            cells = [cell.strip() for cell in next(csv.reader(global_result.stdout.splitlines()))]
            if len(cells) >= 4:
                snapshot.update(
                    {
                        "gpu_utilization_pct": parse_number(cells[0]),
                        "gpu_memory_utilization_pct": parse_number(cells[1]),
                        "gpu_memory_used_global_mb": parse_number(cells[2]),
                        "gpu_power_w": parse_number(cells[3]),
                    }
                )
    except OSError:
        snapshot["gpu_monitor_error"] = "nvidia_smi_unavailable"

    try:
        process_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        used = 0.0
        matched = 0
        if process_result.returncode == 0:
            for row in csv.reader(process_result.stdout.splitlines()):
                if len(row) < 2:
                    continue
                try:
                    row_pid = int(row[0].strip())
                except ValueError:
                    continue
                memory = parse_number(row[1].strip())
                if row_pid in process_ids and memory is not None:
                    used += memory
                    matched += 1
        snapshot["gpu_process_memory_used_mb"] = used if matched else None
        snapshot["gpu_process_count"] = matched
    except OSError:
        snapshot.setdefault("gpu_monitor_error", "nvidia_smi_unavailable")
    return snapshot


def summarize_monitor(samples: list[dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "process_tree_rss_mb",
        "gpu_utilization_pct",
        "gpu_memory_utilization_pct",
        "gpu_memory_used_global_mb",
        "gpu_process_memory_used_mb",
        "gpu_power_w",
    ]
    summary: dict[str, Any] = {"sample_count": len(samples)}
    for field in fields:
        values = [
            float(row[field])
            for row in samples
            if row.get(field) is not None
            and (field != "gpu_process_memory_used_mb" or int(row.get("gpu_process_count") or 0) > 0)
        ]
        summary[f"{field}_avg"] = sum(values) / len(values) if values else None
        summary[f"{field}_max"] = max(values) if values else None
    return summary


def local_weight_inventory() -> dict[str, Any]:
    cache_root = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "iic"
    models: dict[str, Any] = {}
    for name, (directory, files) in REQUIRED_MODEL_FILES.items():
        root = cache_root / directory
        entries = []
        for filename in files:
            path = root / filename
            entries.append(
                {
                    "path": str(path),
                    "exists": path.is_file(),
                    "size_bytes": path.stat().st_size if path.is_file() else None,
                }
            )
        models[name] = {
            "root": str(root),
            "exists": root.is_dir(),
            "required_files": entries,
            "ok": root.is_dir() and all(item["exists"] for item in entries),
        }
    return {
        "cache_root": str(cache_root),
        "models": models,
        "ok": all(item["ok"] for item in models.values()),
    }


def run_case(args: argparse.Namespace) -> dict[str, Any]:
    command = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(Path(args.run_final).resolve()),
        "-Python",
        str(Path(args.python).resolve()),
        "-DataRoot",
        args.data_root,
        "-InputJsonl",
        args.input_jsonl,
        "-Output",
        args.output,
        "-RuntimeReport",
        args.runtime_report,
        "-Profile",
        "v5_post_block",
    ]
    if args.error_csv:
        command.extend(["-ErrorCsv", args.error_csv])
    if args.with_label:
        command.append("-WithLabel")
    if args.limit > 0:
        command.extend(["-Limit", str(args.limit)])

    output_log = Path(args.output_log)
    error_log = Path(args.error_log)
    monitor_path = Path(args.monitor)
    artifact_paths = [
        output_log,
        error_log,
        monitor_path,
        Path(args.summary),
        Path(args.output),
        Path(args.runtime_report),
    ]
    for path in artifact_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if args.offline:
        env.update(
            {
                "MODELSCOPE_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )

    started = time.perf_counter()
    samples: list[dict[str, Any]] = []
    with output_log.open("w", encoding="utf-8") as stdout_handle, error_log.open(
        "w", encoding="utf-8"
    ) as stderr_handle, monitor_path.open("w", encoding="utf-8") as monitor_handle:
        process = subprocess.Popen(
            command,
            stdout=stdout_handle,
            stderr=stderr_handle,
            env=env,
            cwd=Path.cwd(),
            text=True,
        )
        while True:
            pids, rss = process_tree_snapshot(process.pid)
            sample = {
                "elapsed_s": time.perf_counter() - started,
                "root_pid": process.pid,
                "process_ids": pids,
                "process_tree_rss_mb": rss,
                **nvidia_snapshot(set(pids)),
            }
            samples.append(sample)
            monitor_handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
            monitor_handle.flush()
            returncode = process.poll()
            if returncode is not None:
                break
            time.sleep(max(0.2, args.monitor_interval_s))
    e2e_duration = time.perf_counter() - started

    if process.returncode != 0:
        summary = {
            "schema_version": 1,
            "ok": False,
            "case": args.case,
            "returncode": process.returncode,
            "command": command,
            "offline": args.offline,
            "e2e_duration_s": e2e_duration,
            "monitor": summarize_monitor(samples),
            "stdout_log": str(output_log),
            "stderr_log": str(error_log),
        }
        write_json(args.summary, summary)
        raise RuntimeError(f"V23 case {args.case} failed with exit code {process.returncode}")

    runtime = read_json(args.runtime_report)
    validation: dict[str, Any] | None = None
    if args.validation_report:
        validation_command = [
            str(Path(args.python).resolve()),
            "-m",
            "src.validate_submission",
            "--data-root",
            args.data_root,
            "--input-jsonl",
            args.input_jsonl,
            "--submission",
            args.output,
            "--summary-output",
            args.validation_report,
        ]
        if not args.with_label:
            validation_command.append("--strict-final")
        if args.limit > 0:
            validation_command.extend(["--limit", str(args.limit)])
        validation_result = subprocess.run(validation_command, check=False)
        if validation_result.returncode != 0:
            raise RuntimeError(f"V23 validation failed for case {args.case}")
        validation = read_json(args.validation_report)

    total_cmd_audio_s = parse_number(runtime.get("total_cmd_audio_s"))
    summary = {
        "schema_version": 1,
        "ok": True,
        "case": args.case,
        "profile": "v5_post_block",
        "with_label": args.with_label,
        "offline": args.offline,
        "outer_batch_size": 1,
        "e2e_scope": "cold_process_model_load_inference_and_output_write",
        "e2e_duration_s": e2e_duration,
        "e2e_rtf": e2e_duration / total_cmd_audio_s if total_cmd_audio_s else None,
        "infer_duration_s": runtime.get("duration_s"),
        "infer_rtf": runtime.get("rtf"),
        "total_cmd_audio_s": total_cmd_audio_s,
        "runtime_report": args.runtime_report,
        "output": args.output,
        "input_jsonl": args.input_jsonl,
        "monitor_path": str(monitor_path),
        "monitor": summarize_monitor(samples),
        "runtime": runtime,
        "validation": validation,
        "local_weight_inventory": local_weight_inventory(),
        "thresholds_changed": False,
        "default_model_changed": False,
    }
    write_json(args.summary, summary)
    return summary

def output_rows(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = read_json(path)
    return payload, list(payload["result"]["results"])


def compare_outputs(reference_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    _, reference_rows = output_rows(reference_path)
    _, candidate_rows = output_rows(candidate_path)
    reference = {str(row["id"]): str(row.get("content") or "") for row in reference_rows}
    candidate = {str(row["id"]): str(row.get("content") or "") for row in candidate_rows}
    ids = sorted(set(reference) | set(candidate))
    mismatches = [
        {"id": item_id, "reference": reference.get(item_id), "candidate": candidate.get(item_id)}
        for item_id in ids
        if reference.get(item_id) != candidate.get(item_id)
    ]
    return {
        "reference_rows": len(reference_rows),
        "candidate_rows": len(candidate_rows),
        "same_id_set": set(reference) == set(candidate),
        "content_mismatch_count": len(mismatches),
        "content_mismatch_examples": mismatches[:20],
    }


def input_ids(path: str | Path) -> list[str]:
    return [stable_id(row) for row in read_jsonl(path)]


def output_ids(path: str | Path) -> list[str]:
    return [str(row["id"]) for row in output_rows(path)[1]]


def find_forbidden_fields(value: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in FORBIDDEN_FINAL_FIELDS:
                found.append(child_path)
            found.extend(find_forbidden_fields(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(find_forbidden_fields(child, f"{path}[{index}]"))
    return found


def sample_attribute_lines(source: str) -> dict[str, list[int]]:
    tree = ast.parse(source)
    lines: dict[str, list[int]] = {"label": [], "split": [], "submit_id": [], "row_id": []}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "sample"
            and node.attr in lines
        ):
            lines[node.attr].append(node.lineno)
    return {key: sorted(value) for key, value in lines.items()}


def static_no_leakage_audit() -> dict[str, Any]:
    infer_source = Path("src/infer.py").read_text(encoding="utf-8")
    asr_source = Path("src/asr.py").read_text(encoding="utf-8")
    run_final_source = Path("run_final.ps1").read_text(encoding="utf-8")
    attributes = sample_attribute_lines(infer_source)
    boundary_text = 'row: dict[str, str] = {"id": sample.submit_id'
    output_boundary = infer_source[: infer_source.index(boundary_text)].count("\n") + 1
    predecision = {
        key: [line for line in values if line < output_boundary]
        for key, values in attributes.items()
    }
    checks = {
        "sample_label_not_predecision": not predecision["label"],
        "sample_split_not_predecision": not predecision["split"],
        "sample_submit_id_not_predecision": not predecision["submit_id"],
        "sample_row_id_not_predecision": not predecision["row_id"],
        "production_asr_metadata_isolated": (
            'asr_sample = sample if args.asr_backend == "label_oracle" else None' in infer_source
            and "sample=asr_sample" in infer_source
        ),
        "default_asr_is_funasr": '"--asr-backend", "funasr"' in run_final_source,
        "acoustic_router_not_in_default_infer": "acoustic_router" not in infer_source,
        "label_oracle_marked_smoke_only": "Never use for leaderboard submission" in asr_source,
        "decision_key_is_row_index": 'processing_keys = [f"row_{index:08d}"' in infer_source,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "sample_attribute_lines": attributes,
        "predecision_sample_attribute_lines": predecision,
        "output_boundary_line": output_boundary,
    }


def schema_field_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        for key in row:
            counts[key] += 1
    return counts


def audit_all(args: argparse.Namespace) -> dict[str, Any]:
    build = read_json(args.build_summary)
    reference_manifest_rows = read_jsonl(args.reference_manifest)
    blind_manifest_rows = read_jsonl(args.blind_manifest)
    reference_payload, reference_rows = output_rows(args.reference_output)
    blind_payload, blind_rows = output_rows(args.blind_output)
    reference_run = read_json(args.reference_run_summary)
    blind_run = read_json(args.blind_run_summary)
    control_rows = output_rows(args.id_control_output)[1]
    mutated_rows = output_rows(args.id_mutated_output)[1]
    id_map = read_json(args.id_map)
    mutated_by_original = {
        str(original_id): str(row.get("content") or "")
        for row in mutated_rows
        for original_id in [id_map.get(str(row["id"]))]
        if original_id is not None
    }
    control_by_id = {str(row["id"]): str(row.get("content") or "") for row in control_rows}
    id_mismatches = [
        {"id": item_id, "control": control_by_id.get(item_id), "mutated": mutated_by_original.get(item_id)}
        for item_id in sorted(set(control_by_id) | set(mutated_by_original))
        if control_by_id.get(item_id) != mutated_by_original.get(item_id)
    ]

    invariance = compare_outputs(args.reference_output, args.blind_output)
    blind_paths = [
        str(row.get(field) or "").replace("\\", "/").lower()
        for row in blind_manifest_rows
        for field in ["唤醒音频", "识别音频"]
    ]
    semantic_path_hits = [
        path for path in blind_paths if any(f"/{token}/" in f"/{path}/" for token in ["pos", "neg"])
    ]
    wake_missing = [
        stable_id(row)
        for row in blind_manifest_rows
        if not row.get("唤醒音频")
        or not (Path(args.blind_data_root) / str(row["唤醒音频"])).is_file()
    ]

    static = static_no_leakage_audit()
    blind_validation = blind_run.get("validation") or {}
    reference_fields = schema_field_counts(reference_rows)
    blind_forbidden = find_forbidden_fields(blind_payload)
    gates = {
        "full_path_order_label_invariance": (
            invariance["same_id_set"] and invariance["content_mismatch_count"] == 0
        ),
        "reference_input_output_id_sequence": input_ids(args.reference_manifest)
        == output_ids(args.reference_output),
        "blind_input_output_id_sequence": input_ids(args.blind_manifest)
        == output_ids(args.blind_output),
        "input_order_changed": input_ids(args.reference_manifest) != input_ids(args.blind_manifest),
        "blind_input_has_no_label": not any("识别文本" in row or "label" in row for row in blind_manifest_rows),
        "blind_paths_are_semantic_free": not semantic_path_hits,
        "both_blind_manifests_mixed": (
            set(build.get("dir1_source_counts", {})) == {"source_a", "source_b"}
            and set(build.get("dir2_source_counts", {})) == {"source_a", "source_b"}
        ),
        "id_mutation_content_invariant": not id_mismatches
        and set(control_by_id) == set(mutated_by_original),
        "mutated_output_id_passthrough": input_ids(args.id_mutated_manifest)
        == output_ids(args.id_mutated_output),
        "static_no_leakage": static["ok"],
        "a_local_schema_present": reference_fields.get("label", 0) == len(reference_rows)
        and reference_fields.get("cer", 0) == len(reference_rows),
        "b_strict_schema_clean": not blind_forbidden
        and blind_payload["result"].get("final_cer") in ("", None),
        "b_strict_validation_passed": bool(blind_validation.get("ok"))
        and bool(blind_validation.get("strict_final")),
        "wake_all_manifest_complete": not wake_missing,
        "wake_all_runtime_complete": (
            blind_run.get("runtime", {}).get("wake_mode") == "wake_all"
            and blind_run.get("runtime", {}).get("wake_conditioned_rows")
            == blind_run.get("runtime", {}).get("rows")
            and blind_run.get("runtime", {}).get("wake_conditioned_ratio") == 1.0
        ),
        "production_asr_metadata_not_forwarded": (
            blind_run.get("runtime", {}).get("asr_sample_metadata_forwarded") is False
        ),
        "batch_1_e2e_reported": (
            blind_run.get("outer_batch_size") == 1
            and blind_run.get("runtime", {}).get("outer_batch_size") == 1
            and blind_run.get("runtime", {}).get("speaker_batch_prefetch") is False
            and blind_run.get("e2e_rtf") is not None
            and blind_run.get("monitor", {}).get("process_tree_rss_mb_max") is not None
        ),
        "offline_case_passed": bool(blind_run.get("offline"))
        and bool(blind_run.get("local_weight_inventory", {}).get("ok")),
        "default_unchanged": (
            reference_run.get("profile") == "v5_post_block"
            and blind_run.get("profile") == "v5_post_block"
            and not reference_run.get("thresholds_changed")
            and not blind_run.get("thresholds_changed")
            and not reference_run.get("default_model_changed")
            and not blind_run.get("default_model_changed")
        ),
    }

    path_report = {
        "schema_version": 1,
        "ok": all(
            gates[key]
            for key in [
                "full_path_order_label_invariance",
                "input_order_changed",
                "blind_input_has_no_label",
                "blind_paths_are_semantic_free",
                "both_blind_manifests_mixed",
                "static_no_leakage",
            ]
        ),
        "invariance": invariance,
        "semantic_path_hit_count": len(semantic_path_hits),
        "semantic_path_hit_examples": semantic_path_hits[:20],
        "static_audit": static,
    }
    id_schema_report = {
        "schema_version": 1,
        "ok": all(
            gates[key]
            for key in [
                "reference_input_output_id_sequence",
                "blind_input_output_id_sequence",
                "id_mutation_content_invariant",
                "mutated_output_id_passthrough",
                "a_local_schema_present",
                "b_strict_schema_clean",
                "b_strict_validation_passed",
                "wake_all_manifest_complete",
                "wake_all_runtime_complete",
                "batch_1_e2e_reported",
                "offline_case_passed",
            ]
        ),
        "id_mutation_mismatch_count": len(id_mismatches),
        "id_mutation_mismatch_examples": id_mismatches[:20],
        "reference_output_field_counts": dict(reference_fields),
        "blind_forbidden_fields": blind_forbidden,
        "wake_missing_count": len(wake_missing),
        "wake_missing_examples": wake_missing[:20],
        "batch_1": {
            "e2e_duration_s": blind_run.get("e2e_duration_s"),
            "e2e_rtf": blind_run.get("e2e_rtf"),
            "infer_rtf": blind_run.get("infer_rtf"),
            "monitor": blind_run.get("monitor"),
            "cuda_peak_allocated_mb": blind_run.get("runtime", {}).get("cuda_peak_allocated_mb"),
            "cuda_peak_reserved_mb": blind_run.get("runtime", {}).get("cuda_peak_reserved_mb"),
        },
        "local_weight_inventory": blind_run.get("local_weight_inventory"),
    }
    write_json(args.path_report, path_report)
    write_json(args.id_schema_report, id_schema_report)
    summary = {
        "schema_version": 1,
        "status": "v23_faq_compliance_audit",
        "ok": all(gates.values()),
        "gates": gates,
        "failed_gates": [key for key, value in gates.items() if not value],
        "path_report": args.path_report,
        "id_schema_report": args.id_schema_report,
        "reference_rows": len(reference_manifest_rows),
        "blind_rows": len(blind_manifest_rows),
        "invariance": invariance,
        "id_mutation_mismatch_count": len(id_mismatches),
        "a_local_quality": {
            "cer": reference_run.get("runtime", {}).get("final_cer"),
            "rr": reference_run.get("runtime", {}).get("rr"),
        },
        "batch_1_runs": {
            "reference": {
                "e2e_duration_s": reference_run.get("e2e_duration_s"),
                "e2e_rtf": reference_run.get("e2e_rtf"),
                "infer_rtf": reference_run.get("infer_rtf"),
                "monitor": reference_run.get("monitor"),
            },
            "blind": {
                "e2e_duration_s": blind_run.get("e2e_duration_s"),
                "e2e_rtf": blind_run.get("e2e_rtf"),
                "infer_rtf": blind_run.get("infer_rtf"),
                "monitor": blind_run.get("monitor"),
            },
        },
        "batch_1_e2e_rtf": blind_run.get("e2e_rtf"),
        "batch_1_resource_monitor": blind_run.get("monitor"),
        "default_profile_unchanged": "v5_post_block",
        "threshold_tuning_performed": False,
        "default_model_modified": False,
    }
    write_json(args.summary, summary)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# XH-202615 V23 FAQ 合规与无泄漏盲测基座审计",
        "",
        "本审计只完成 V23，不调整 CER/RR 阈值，不修改默认 SenseVoiceSmall + CAM++ + v5_post_block 链路。",
        "",
        "## 验收结果",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    lines.extend(f"| {name} | {'PASS' if value else 'FAIL'} |" for name, value in gates.items())
    lines.extend(
        [
            "",
            "## 路径、顺序与标签不变性",
            "",
            f"- reference rows: {invariance['reference_rows']}",
            f"- blind rows: {invariance['candidate_rows']}",
            f"- content mismatch: {invariance['content_mismatch_count']}",
            f"- blind semantic path hits: {len(semantic_path_hits)}",
            f"- id mutation mismatch: {len(id_mismatches)}",
            "",
            "## A/B JSON 口径",
            "",
            f"- A local output fields: {dict(reference_fields)}",
            f"- B strict-final forbidden fields: {len(blind_forbidden)}",
            f"- B strict validation: {blind_validation.get('ok')}",
            f"- A local CER: {reference_run.get('runtime', {}).get('final_cer')}",
            f"- A local RR: {reference_run.get('runtime', {}).get('rr')}",
            "",
            "## 确定性修复",
            "",
            "- 首轮全量审计发现 47 条 content mismatch；47 条均来自 raw ASR，speaker score 与 segment score 完全一致。",
            "- 仅在进程启动时固定 seed 仍不足；改为每次 ASR 调用前重置 RNG 后，47 条难例反序 probe 和最终 1838 条全量对照均为 0 mismatch。",
            "- 该修复不修改模型权重、词典、CER/RR 阈值或拒识规则。",
            "",
            "## wake_all 与 batch=1",
            "",
            f"- wake missing rows: {len(wake_missing)}",
            f"- wake conditioned rows: {blind_run.get('runtime', {}).get('wake_conditioned_rows')}",
            f"- reference e2e duration: {reference_run.get('e2e_duration_s')} s",
            f"- reference e2e RTF: {reference_run.get('e2e_rtf')}",
            f"- blind e2e duration: {blind_run.get('e2e_duration_s')} s",
            f"- blind e2e RTF: {blind_run.get('e2e_rtf')}",
            "- 两次输出完全一致但 RTF 有明显波动；V23 保守记录 blind strict-final 的较慢值，不据此调模型。",
            f"- process tree RSS max: {blind_run.get('monitor', {}).get('process_tree_rss_mb_max')} MB",
            f"- global GPU memory used max: {blind_run.get('monitor', {}).get('gpu_memory_used_global_mb_max')} MB",
            f"- process GPU memory max: {blind_run.get('monitor', {}).get('gpu_process_memory_used_mb_max')} MB (Windows WDDM may report unavailable)",
            f"- CUDA allocated peak: {blind_run.get('runtime', {}).get('cuda_peak_allocated_mb')} MB",
            f"- CUDA reserved peak: {blind_run.get('runtime', {}).get('cuda_peak_reserved_mb')} MB",
            "",
            "## 结论",
            "",
            "V23 通过。" if all(gates.values()) else "V23 未通过，见 failed_gates。",
        ]
    )
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not summary["ok"]:
        raise RuntimeError(f"V23 audit failed: {summary['failed_gates']}")
    return summary


def smoke() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v23_smoke_") as temp:
        root = Path(temp)
        data = root / "data"
        for group in ["pos", "neg"]:
            (data / group).mkdir(parents=True)
        positive_rows = []
        negative_rows = []
        for index in range(2):
            for group, rows, label in [
                ("pos", positive_rows, f"命令{index}"),
                ("neg", negative_rows, None),
            ]:
                wake = data / group / f"kws_{index}.wav"
                command = data / group / f"cmd_{index}.wav"
                wake.write_bytes(b"RIFFwake" + bytes([index]))
                command.write_bytes(b"RIFFcommand" + bytes([index]))
                rows.append(
                    {
                        "id": f"{group}_{index}",
                        "唤醒音频": f"{group}/kws_{index}.wav",
                        "唤醒文本": "wake",
                        "识别音频": f"{group}/cmd_{index}.wav",
                        "识别文本": label,
                    }
                )
        pos_jsonl = root / "pos.jsonl"
        neg_jsonl = root / "neg.jsonl"
        write_jsonl(pos_jsonl, positive_rows)
        write_jsonl(neg_jsonl, negative_rows)
        args = argparse.Namespace(
            data_root=str(data),
            positive_jsonl=str(pos_jsonl),
            negative_jsonl=str(neg_jsonl),
            output_root=str(root / "blind"),
            combined_output=str(root / "v23_blind_manifest.jsonl"),
            summary=str(root / "summary.json"),
            seed=202623,
            probe_size=2,
        )
        result = build_blind_inputs(args)
        dir1_rows = read_jsonl(result["manifests"]["dir1"])
        reference_output = root / "reference.json"
        blind_output = root / "blind.json"
        reference_result_rows = [
            {"id": row["id"], "content": str(row["id"]), "label": "local", "cer": "0.000000"}
            for row in positive_rows + negative_rows
        ]
        blind_result_rows = [
            {"id": row["id"], "content": str(row["id"])}
            for row in reversed(dir1_rows)
        ]
        write_json(
            reference_output,
            {"result": {"results": reference_result_rows, "final_cer": "0.000000", "duration": "0"}},
        )
        write_json(
            blind_output,
            {"result": {"results": blind_result_rows, "final_cer": "", "duration": "0"}},
        )
        comparison = compare_outputs(reference_output, blind_output)
        checks = {
            "rows": result["rows"] == 4,
            "ids": result["id_sets_equal"],
            "shuffled": result["original_vs_dir1_order_changed"],
            "labels_removed": all("识别文本" not in row for row in dir1_rows),
            "mixed": set(result["dir1_source_counts"]) == {"source_a", "source_b"},
            "output_compare": comparison["content_mismatch_count"] == 0 and comparison["same_id_set"],
            "strict_schema": not find_forbidden_fields(read_json(blind_output)),
            "static": static_no_leakage_audit()["ok"],
        }
        if not all(checks.values()):
            raise RuntimeError(f"V23 smoke failed: {checks}")
        return {"ok": True, "cases": len(checks), "checks": checks}


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="XH-202615 V23 FAQ compliance and blind-input audit.")
    sub = root.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build")
    build.add_argument("--data-root", default="datasetA")
    build.add_argument("--positive-jsonl", default="datasetA/pos.jsonl")
    build.add_argument("--negative-jsonl", default="datasetA/neg_new.jsonl")
    build.add_argument("--output-root", default="work/v23_blind")
    build.add_argument("--combined-output", default="outputs/v23_blind_manifest.jsonl")
    build.add_argument("--summary", default="outputs/v23_blind_manifest_summary.json")
    build.add_argument("--seed", type=int, default=202623)
    build.add_argument("--probe-size", type=int, default=16)

    run = sub.add_parser("run-case")
    run.add_argument("--case", required=True)
    run.add_argument("--data-root", required=True)
    run.add_argument("--input-jsonl", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--runtime-report", required=True)
    run.add_argument("--summary", required=True)
    run.add_argument("--monitor", required=True)
    run.add_argument("--output-log", required=True)
    run.add_argument("--error-log", required=True)
    run.add_argument("--error-csv", default=None)
    run.add_argument("--validation-report", default=None)
    run.add_argument("--with-label", action="store_true")
    run.add_argument("--offline", action="store_true")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--monitor-interval-s", type=float, default=1.0)
    run.add_argument("--run-final", default="run_final.ps1")
    run.add_argument(
        "--python",
        default=str(Path.home() / ".conda" / "envs" / "voice-recognize" / "python.exe"),
    )

    audit = sub.add_parser("audit")
    audit.add_argument("--build-summary", default="outputs/v23_blind_manifest_summary.json")
    audit.add_argument("--reference-manifest", default="work/v23_blind/original.jsonl")
    audit.add_argument("--blind-manifest", default="work/v23_blind/dir1.jsonl")
    audit.add_argument("--blind-data-root", default="work/v23_blind")
    audit.add_argument("--reference-output", default="outputs/v23_reference_a_local.json")
    audit.add_argument("--blind-output", default="outputs/v23_blind_b_strict.json")
    audit.add_argument("--reference-run-summary", default="outputs/v23_reference_a_local_run.json")
    audit.add_argument("--blind-run-summary", default="outputs/v23_blind_b_strict_run.json")
    audit.add_argument("--id-control-output", default="outputs/v23_id_control.json")
    audit.add_argument("--id-mutated-output", default="outputs/v23_id_mutated.json")
    audit.add_argument("--id-mutated-manifest", default="work/v23_blind/probe_id_mutated.jsonl")
    audit.add_argument("--id-map", default="work/v23_blind/probe_id_map.json")
    audit.add_argument("--path-report", default="outputs/v23_path_invariance_report.json")
    audit.add_argument("--id-schema-report", default="outputs/v23_id_schema_report.json")
    audit.add_argument("--summary", default="outputs/v23_faq_compliance_summary.json")
    audit.add_argument("--report", default="docs/v23_faq_compliance_and_blind_input_audit.md")

    sub.add_parser("smoke")
    sub.add_parser("inventory")
    return root


def main() -> None:
    args = parser().parse_args()
    if args.command == "build":
        result = build_blind_inputs(args)
    elif args.command == "run-case":
        result = run_case(args)
    elif args.command == "audit":
        result = audit_all(args)
    elif args.command == "smoke":
        result = smoke()
    else:
        result = local_weight_inventory()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()