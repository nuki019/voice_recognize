#!/usr/bin/env python3
"""Isolated V29-P1b6 V5 + FireRed joint-recognition runner.

The initial candidate preserves V5's accept/reject mask and changes text only
inside V5-accepted rows.  P1b5 calibration is used for engineering exploration,
not confirmatory model selection.  No stage reads Dataset A.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from src.metrics import cer_counts, normalize_text


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "v29_p1b6_v5_firered_joint_protocol.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "v29_p1b6_v5_firered_joint" / "smoke48"
FIRERED_CODE = Path(r"D:\XH-202615_V27a_code\repo")
FIRERED_MODEL = Path(r"D:\XH-202615_V27a_source_audit")
FIRERED_WARMUP = FIRERED_CODE / "assets" / "hello_zh.wav"
PROTOCOL_ID = "XH-202615-V29-P1b6-V5-FireRed-joint-v1"
CONDITIONS = (
    "clean_target_present",
    "wake_non_target_louder_command_clean",
    "command_target_non_target_overlap",
    "wake_contamination_command_overlap",
    "target_absent",
    "wrong_enrollment",
)
FORBIDDEN_PATH_MARKERS = ("dataseta", "commands_from_dev.txt", "neg.jsonl")
MODEL_TOKEN_RE = re.compile(r"<[^>]{0,40}>|\[unk\]|<unk>|▁", re.IGNORECASE)
RUN_RE = re.compile(r"(.)\1{5,}")


class P1B6Failure(RuntimeError):
    """Protocol or artifact invariant failed."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_text_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise P1B6Failure(f"拒绝覆盖冻结产物: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_json_new(path: Path, value: Any) -> None:
    atomic_text_new(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def atomic_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_text_new(path, "".join(canonical(row) + "\n" for row in rows))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_registered(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def ensure_non_a_path(path: Path) -> None:
    lowered = str(path.resolve()).replace("\\", "/").lower()
    if any(marker in lowered for marker in FORBIDDEN_PATH_MARKERS):
        raise P1B6Failure(f"禁用路径进入 P1b6: {path}")


def load_protocol() -> dict[str, Any]:
    protocol = read_json(PROTOCOL)
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise P1B6Failure("P1b6 protocol ID 不匹配")
    return protocol


def verify_frozen_inputs(protocol: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name in ("p1b5_closure", "p1b5_recipes", "p1b5_wakes", "firered_model_info"):
        spec = protocol["parents"][name]
        path = resolve_registered(spec["path"])
        if not path.is_file():
            raise P1B6Failure(f"缺少冻结父产物: {path}")
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            raise P1B6Failure(f"冻结父产物哈希漂移: {path}")
        observed[display_path(path)] = digest
    for value, expected in protocol["protected_files"].items():
        path = ROOT / value
        digest = sha256_file(path)
        if digest != expected:
            raise P1B6Failure(f"受保护文件哈希漂移: {path}")
        observed[value] = digest
    return observed


def _select_rows(recipe_rows: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    calibration = [row for row in recipe_rows if row.get("split") == "calibration"]
    if scope == "full":
        selected = sorted(calibration, key=lambda row: str(row["row_id"]))
    else:
        selected = []
        for condition in CONDITIONS:
            candidates = sorted(
                (row for row in calibration if row.get("condition") == condition),
                key=lambda row: str(row["row_id"]),
            )
            if len(candidates) < 8:
                raise P1B6Failure(f"{condition} 少于 8 条 calibration")
            selected.extend(candidates[:8])
    expected = 1800 if scope == "full" else 48
    if len(selected) != expected or len({row["row_id"] for row in selected}) != expected:
        raise P1B6Failure(f"{scope} 行数或 ID 唯一性错误")
    return selected


def build_manifests(
    recipe_rows: list[dict[str, Any]],
    wake_rows: list[dict[str, Any]],
    scope: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a raw-safe official-input manifest and a separate exploratory key."""

    if scope not in {"smoke", "full"}:
        raise ValueError("scope must be smoke or full")
    wake_by_id = {str(row["wake_id"]): row for row in wake_rows}
    if len(wake_by_id) != len(wake_rows):
        raise P1B6Failure("wake ID 不唯一")
    neutral: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for recipe in _select_rows(recipe_rows, scope):
        wake_id = str(recipe["wrong_wake_id"] if recipe["condition"] == "wrong_enrollment" else recipe["wake_id"])
        if wake_id not in wake_by_id:
            raise P1B6Failure(f"recipe 引用不存在的 wake: {wake_id}")
        wake = wake_by_id[wake_id]
        if wake.get("split") != "calibration":
            raise P1B6Failure(f"calibration recipe 跨 split 使用 wake: {wake_id}")
        if recipe["condition"] == "wrong_enrollment" and wake.get("speaker_id") == recipe.get("intended_target_speaker_id"):
            raise P1B6Failure("wrong_enrollment 未真正替换 enrollment speaker")
        neutral.append(
            {
                "id": str(recipe["row_id"]),
                "唤醒音频": str(Path(wake["wake_audio"]).resolve()),
                "唤醒文本": str(wake["wake_text"]),
                "识别音频": str(Path(recipe["command_audio"]).resolve()),
                "_audio_sha256": {
                    "wake": str(wake["wake_audio_sha256"]),
                    "command": str(recipe["command_audio_sha256"]),
                },
            }
        )
        key.append(
            {
                "row_id": str(recipe["row_id"]),
                "split": "calibration",
                "condition": str(recipe["condition"]),
                "target_present": bool(recipe["target_present"]),
                "reference_text": str(recipe["command_text"]) if recipe["target_present"] else None,
                "enrollment_speaker_id": str(wake["speaker_id"]),
                "intended_target_speaker_id": str(recipe["intended_target_speaker_id"]),
            }
        )
    return neutral, key


def validate_neutral_rows(rows: list[dict[str, Any]], verify_audio: bool = True) -> None:
    expected = {"id", "唤醒音频", "唤醒文本", "识别音频", "_audio_sha256"}
    if not rows or len({row.get("id") for row in rows}) != len(rows):
        raise P1B6Failure("中性 manifest 为空或 ID 不唯一")
    for row in rows:
        if set(row) != expected:
            raise P1B6Failure(f"中性 manifest schema 错误: {sorted(row)}")
        for role, field in (("wake", "唤醒音频"), ("command", "识别音频")):
            path = Path(row[field])
            ensure_non_a_path(path)
            if not path.is_file():
                raise P1B6Failure(f"音频不存在: {path}")
            if verify_audio and sha256_file(path) != str(row["_audio_sha256"][role]).upper():
                raise P1B6Failure(f"音频哈希不匹配: {path}")


def prepare_stage(protocol: dict[str, Any], output: Path, scope: str) -> None:
    frozen = verify_frozen_inputs(protocol)
    recipes = read_jsonl(resolve_registered(protocol["parents"]["p1b5_recipes"]["path"]))
    wakes = read_jsonl(resolve_registered(protocol["parents"]["p1b5_wakes"]["path"]))
    neutral, key = build_manifests(recipes, wakes, scope)
    validate_neutral_rows(neutral, verify_audio=True)
    output.mkdir(parents=True, exist_ok=True)
    neutral_path = output / "neutral_manifest.jsonl"
    key_path = output / "exploratory_reference_key.jsonl"
    atomic_jsonl_new(neutral_path, neutral)
    atomic_jsonl_new(key_path, key)
    counts = Counter(row["condition"] for row in key)
    receipt = {
        "schema_version": 1,
        "artifact_type": "P1B6_PREPARE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "created_at": now(),
        "status": "P1B6_EXPLORATORY_MANIFEST_PREPARED",
        "scope": scope,
        "rows": len(neutral),
        "condition_counts": dict(sorted(counts.items())),
        "neutral_manifest": {"path": display_path(neutral_path), "sha256": sha256_file(neutral_path)},
        "reference_key": {"path": display_path(key_path), "sha256": sha256_file(key_path), "raw_stages_must_not_read": True},
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "frozen_inputs": frozen,
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    atomic_json_new(output / "P1B6_PREPARE_RECEIPT.json", receipt)


def _v5_command(manifest: Path, submission: Path, runtime: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.infer",
        "--data-root",
        str(ROOT),
        "--input-jsonl",
        str(manifest),
        "--output",
        str(submission),
        "--runtime-report",
        str(runtime),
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
    ]


def parse_v5_submission(path: Path) -> list[dict[str, str]]:
    payload = read_json(path)
    rows = payload.get("result", {}).get("results")
    if not isinstance(rows, list):
        raise P1B6Failure("V5 submission schema 错误")
    parsed = []
    for row in rows:
        if set(row) != {"id", "content"}:
            raise P1B6Failure(f"V5 raw 行含意外字段: {sorted(row)}")
        parsed.append({"row_id": str(row["id"]), "text": str(row["content"])})
    return parsed


def v5raw_stage(protocol: dict[str, Any], output: Path) -> None:
    verify_frozen_inputs(protocol)
    manifest = output / "neutral_manifest.jsonl"
    rows = read_jsonl(manifest)
    validate_neutral_rows(rows, verify_audio=False)
    submission = output / "v5_core_no_a_lexicon_submission.json"
    runtime = output / "v5_core_no_a_lexicon_runtime.json"
    receipt_path = output / "P1B6_V5RAW_RECEIPT.json"
    if any(path.exists() for path in (submission, runtime, receipt_path)):
        raise P1B6Failure("V5 raw 产物已存在，拒绝覆盖")
    command = _v5_command(manifest, submission, runtime)
    if any("commands_from_dev" in part.lower() for part in command):
        raise P1B6Failure("V5 command 意外启用 A 派生 lexicon")
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise P1B6Failure(f"V5 raw 子进程失败: exit={completed.returncode}")
    parsed = parse_v5_submission(submission)
    if [row["row_id"] for row in parsed] != [str(row["id"]) for row in rows]:
        raise P1B6Failure("V5 raw 行序或 ID 错位")
    runtime_payload = read_json(runtime)
    atomic_json_new(
        receipt_path,
        {
            "schema_version": 1,
            "artifact_type": "P1B6_V5RAW_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "created_at": now(),
            "status": "P1B6_V5_CORE_NO_A_LEXICON_RAW_SEALED",
            "rows": len(rows),
            "accepted": sum(bool(normalize_text(row["text"])) for row in parsed),
            "rejected": sum(not bool(normalize_text(row["text"])) for row in parsed),
            "elapsed_seconds": elapsed,
            "submission": {"path": display_path(submission), "sha256": sha256_file(submission)},
            "runtime": {"path": display_path(runtime), "sha256": sha256_file(runtime), "rtf": runtime_payload.get("rtf")},
            "command": command,
            "lexicon_disabled": True,
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
        },
    )


def text_guard(text: str | None, status: str = "ok") -> dict[str, Any]:
    raw = "" if text is None else str(text)
    reasons: list[str] = []
    if status != "ok":
        reasons.append("model_status_not_ok")
    if MODEL_TOKEN_RE.search(raw):
        reasons.append("forbidden_model_token")
    if any(unicodedata.category(char).startswith("C") for char in raw):
        reasons.append("control_character")
    normalized = normalize_text(raw)
    if not normalized:
        reasons.append("empty")
    if RUN_RE.search(normalized):
        reasons.append("single_character_run")
    for unit_length in range(1, min(8, len(normalized) // 4) + 1):
        suffix = normalized[-unit_length:]
        if len(suffix) * 4 >= 8 and normalized.endswith(suffix * 4):
            reasons.append("periodic_suffix_repetition")
            break
    if any(not (char.isalnum() or "\u3400" <= char <= "\u9fff") for char in normalized):
        reasons.append("illegal_character")
    return {"passed": not reasons, "text": normalized if not reasons else "", "reasons": reasons}


def _exclusive_stage_lock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, canonical({"pid": os.getpid(), "created_at": now()}).encode("utf-8"))
    os.fsync(fd)
    return fd


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(fraction * len(ordered)) - 1))]


def fireredraw_stage(protocol: dict[str, Any], output: Path) -> None:
    verify_frozen_inputs(protocol)
    manifest = output / "neutral_manifest.jsonl"
    rows = read_jsonl(manifest)
    validate_neutral_rows(rows, verify_audio=False)
    raw = output / "firered_raw.jsonl"
    partial = output / "firered_raw.jsonl.partial"
    receipt_path = output / "P1B6_FIREREDRAW_RECEIPT.json"
    if raw.exists() or receipt_path.exists():
        raise P1B6Failure("FireRed raw 已封存，拒绝第二次运行")
    lock = output / "FIREREDRAW_WRITER.lock"
    lock_fd = _exclusive_stage_lock(lock)
    try:
        import psutil
        import torch

        expected_info = read_json(resolve_registered(protocol["parents"]["firered_model_info"]["path"]))
        for item in expected_info["model_files"]:
            path = FIRERED_MODEL / item["relative_path"]
            if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
                raise P1B6Failure(f"FireRed 模型文件漂移: {path}")
        if not torch.cuda.is_available():
            raise P1B6Failure("FireRed smoke 需要 CUDA")
        package_root = FIRERED_CODE / "fireredasr2s"
        if str(package_root) not in sys.path:
            sys.path.insert(0, str(package_root))
        from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

        decode = {
            "use_gpu": True,
            "use_half": True,
            "beam_size": 3,
            "nbest": 1,
            "decode_max_len": 0,
            "softmax_smoothing": 1.25,
            "aed_length_penalty": 0.6,
            "eos_penalty": 1.0,
            "return_timestamp": False,
            "elm_dir": "",
            "elm_weight": 0.0,
        }
        torch.manual_seed(20260816)
        torch.cuda.manual_seed_all(20260816)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        process = psutil.Process(os.getpid())
        load_started = time.perf_counter()
        model = FireRedAsr2.from_pretrained("aed", str(FIRERED_MODEL), FireRedAsr2Config(**decode))
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_started
        warm = model.transcribe(["non_a_warmup"], [str(FIRERED_WARMUP)])
        torch.cuda.synchronize()
        if not warm or warm[0].get("text") != "你好世界":
            raise P1B6Failure(f"FireRed 非 A warmup 失败: {warm}")
        torch.cuda.reset_peak_memory_stats()

        completed_rows: list[dict[str, Any]] = read_jsonl(partial) if partial.exists() else []
        if [row["row_id"] for row in completed_rows] != [str(row["id"]) for row in rows[: len(completed_rows)]]:
            raise P1B6Failure("FireRed partial 不是中性 manifest 的严格前缀")
        mode = "a" if partial.exists() else "x"
        latencies: list[float] = [float(row["asr_latency_ms"]) / 1000.0 for row in completed_rows]
        errors = sum(row.get("status") != "ok" for row in completed_rows)
        started = time.perf_counter()
        with partial.open(mode, encoding="utf-8", newline="\n") as handle:
            for index, manifest_row in enumerate(rows[len(completed_rows) :], start=len(completed_rows)):
                row_started = time.perf_counter()
                status = "ok"
                error_type = None
                item: dict[str, Any]
                try:
                    result = model.transcribe([str(manifest_row["id"])], [str(manifest_row["识别音频"])])
                    if len(result) != 1:
                        raise RuntimeError(f"unexpected result count: {len(result)}")
                    item = result[0]
                except Exception as error:  # row-level fallback is part of the protocol
                    status = "error"
                    error_type = type(error).__name__
                    errors += 1
                    item = {"text": ""}
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - row_started
                raw_row: dict[str, Any] = {
                    "row_id": str(manifest_row["id"]),
                    "status": status,
                    "text": str(item.get("text", "")),
                    "asr_latency_ms": round(elapsed * 1000.0, 3),
                    "asr_call_index": index,
                }
                if error_type:
                    raw_row["error_type"] = error_type
                handle.write(canonical(raw_row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                latencies.append(elapsed)
                print(f"[P1b6 FireRed] {index + 1}/{len(rows)} errors={errors}", flush=True)
        partial.replace(raw)
        total_seconds = time.perf_counter() - started
        atomic_json_new(
            receipt_path,
            {
                "schema_version": 1,
                "artifact_type": "P1B6_FIREREDRAW_RECEIPT",
                "protocol_id": PROTOCOL_ID,
                "created_at": now(),
                "status": "P1B6_FIRERED_BATCH1_RAW_SEALED",
                "rows": len(rows),
                "error_rows": errors,
                "batch_size": 1,
                "model_load_seconds": load_seconds,
                "inference_seconds_this_invocation": total_seconds,
                "latency_seconds": {"p50": _percentile(latencies, 0.50), "p95": _percentile(latencies, 0.95), "max": max(latencies)},
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024),
                "rss_mb": process.memory_info().rss / (1024 * 1024),
                "gpu": torch.cuda.get_device_name(0),
                "raw": {"path": display_path(raw), "sha256": sha256_file(raw)},
                "model_manifest_sha256": expected_info["model_manifest_sha256"],
                "decode": decode,
                "dataset_a_audio_passes": 0,
                "dataset_a_label_joins": 0,
            },
        )
    finally:
        os.close(lock_fd)
        if lock.exists():
            lock.unlink()


def accepted_replace(v5_text: str, firered_text: str, firered_status: str) -> dict[str, Any]:
    v5_normalized = normalize_text(v5_text)
    if not v5_normalized:
        return {"text": "", "source": "v5_rejected", "guard": None}
    guard = text_guard(firered_text, firered_status)
    if guard["passed"]:
        return {"text": guard["text"], "source": "firered", "guard": guard}
    return {"text": v5_normalized, "source": "v5_fallback", "guard": guard}


def evaluate_rows(
    key_rows: list[dict[str, Any]],
    v5_rows: list[dict[str, str]],
    firered_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ids = [str(row["row_id"]) for row in key_rows]
    if ids != [row["row_id"] for row in v5_rows] or ids != [str(row["row_id"]) for row in firered_rows]:
        raise P1B6Failure("key/V5/FireRed 行序或 ID 不一致")
    details: list[dict[str, Any]] = []
    aggregate: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    helped = harmed = unchanged = 0
    mask_mismatches = 0
    for key, v5, fire in zip(key_rows, v5_rows, firered_rows, strict=True):
        joint = accepted_replace(v5["text"], str(fire.get("text", "")), str(fire.get("status", "error")))
        v5_accept = bool(normalize_text(v5["text"]))
        joint_accept = bool(normalize_text(joint["text"]))
        mask_mismatches += v5_accept != joint_accept
        condition = str(key["condition"])
        if key["target_present"]:
            v5_edits, ref_chars = cer_counts(key["reference_text"], v5["text"])
            joint_edits, _ = cer_counts(key["reference_text"], joint["text"])
            aggregate[condition]["positive_rows"] += 1
            aggregate[condition]["ref_chars"] += ref_chars
            aggregate[condition]["v5_edits"] += v5_edits
            aggregate[condition]["joint_edits"] += joint_edits
            if joint_edits < v5_edits:
                helped += 1
            elif joint_edits > v5_edits:
                harmed += 1
            else:
                unchanged += 1
        else:
            v5_edits = joint_edits = ref_chars = None
            aggregate[condition]["negative_rows"] += 1
            aggregate[condition]["v5_rejections"] += int(not v5_accept)
            aggregate[condition]["joint_rejections"] += int(not joint_accept)
        details.append(
            {
                "row_id": key["row_id"],
                "condition": condition,
                "target_present": key["target_present"],
                "reference_text": key["reference_text"],
                "v5_text": v5["text"],
                "firered_text": fire.get("text", ""),
                "firered_status": fire.get("status", "error"),
                "joint_text": joint["text"],
                "joint_source": joint["source"],
                "guard_reasons": None if joint["guard"] is None else joint["guard"]["reasons"],
                "v5_edits": v5_edits,
                "joint_edits": joint_edits,
                "ref_chars": ref_chars,
            }
        )
    conditions: dict[str, Any] = {}
    totals = defaultdict(int)
    for condition in CONDITIONS:
        item = aggregate[condition]
        totals.update()
        for key, value in item.items():
            totals[key] += value
        conditions[condition] = {
            **dict(item),
            "v5_cer": item["v5_edits"] / item["ref_chars"] if item["ref_chars"] else None,
            "joint_cer": item["joint_edits"] / item["ref_chars"] if item["ref_chars"] else None,
            "v5_rr": item["v5_rejections"] / item["negative_rows"] if item["negative_rows"] else None,
            "joint_rr": item["joint_rejections"] / item["negative_rows"] if item["negative_rows"] else None,
        }
    summary = {
        "rows": len(details),
        "mask_mismatches": mask_mismatches,
        "helped": helped,
        "harmed": harmed,
        "unchanged_positive": unchanged,
        "v5_cer": totals["v5_edits"] / totals["ref_chars"] if totals["ref_chars"] else None,
        "joint_cer": totals["joint_edits"] / totals["ref_chars"] if totals["ref_chars"] else None,
        "v5_rr": totals["v5_rejections"] / totals["negative_rows"] if totals["negative_rows"] else None,
        "joint_rr": totals["joint_rejections"] / totals["negative_rows"] if totals["negative_rows"] else None,
        "conditions": conditions,
    }
    return details, summary


def explore_stage(protocol: dict[str, Any], output: Path) -> None:
    verify_frozen_inputs(protocol)
    key_path = output / "exploratory_reference_key.jsonl"
    key = read_jsonl(key_path)
    v5 = parse_v5_submission(output / "v5_core_no_a_lexicon_submission.json")
    firered = read_jsonl(output / "firered_raw.jsonl")
    details, summary = evaluate_rows(key, v5, firered)
    details_path = output / "P1B6_EXPLORATORY_ROW_COMPARISON.jsonl"
    atomic_jsonl_new(details_path, details)
    receipt = {
        "schema_version": 1,
        "artifact_type": "P1B6_EXPLORATORY_SMOKE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "created_at": now(),
        "status": "P1B6_EXPLORATORY_SMOKE_COMPLETE_NOT_CONFIRMATORY",
        "interpretation": "Engineering evidence only; must not authorize Dataset A or a submission change.",
        "summary": summary,
        "row_comparison": {"path": display_path(details_path), "sha256": sha256_file(details_path)},
        "reference_key_sha256": sha256_file(key_path),
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "formal_default_unchanged": True,
    }
    atomic_json_new(output / "P1B6_EXPLORATORY_SMOKE_RECEIPT.json", receipt)


def append_experiment_matrix(output: Path, stage: str, status: str) -> None:
    matrix = output.parent / "experiment_matrix.csv"
    exists = matrix.exists()
    with matrix.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["created_at", "protocol_id", "stage", "scope", "status", "git_commit", "dataset_a_audio_passes", "dataset_a_label_joins"])
        if not exists:
            writer.writeheader()
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
        writer.writerow({"created_at": now(), "protocol_id": PROTOCOL_ID, "stage": stage, "scope": output.name, "status": status, "git_commit": commit, "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "v5raw", "fireredraw", "explore"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scope", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    protocol = load_protocol()
    output = args.output.resolve()
    ensure_non_a_path(output)
    if args.stage == "prepare":
        prepare_stage(protocol, output, args.scope)
    elif args.stage == "v5raw":
        v5raw_stage(protocol, output)
    elif args.stage == "fireredraw":
        fireredraw_stage(protocol, output)
    else:
        explore_stage(protocol, output)
    append_experiment_matrix(output, args.stage, "complete")


if __name__ == "__main__":
    main()
