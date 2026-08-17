#!/usr/bin/env python3
"""V30 P0: external-only short-window speaker-trackability probe.

This runner does not perform ASR and does not promote the historical waveform
separator.  It uses frozen V27b tracks only as a diagnostic scaffold for the
speaker trajectory and open-set rejection mechanisms needed by WakeTrack-ASR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from src.batched_speaker import FunASRBatchSpeakerScorer, SpeakerPair
from src.v29_p1b5_metrics import clopper_pearson_upper


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "v30_waketrack_p0_trackability_protocol.json"
OUTPUT = ROOT / "outputs" / "v30_waketrack_p0_trackability"
PROTOCOL_ID = "XH-202615-V30-WakeTrack-P0-trackability-v1"
FORBIDDEN_RAW_FIELDS = {
    "target",
    "interferer",
    "random",
    "correct",
    "wrong",
    "target_track",
    "split",
    "reference",
    "label",
    "cer",
    "pos",
    "neg",
}


class V30Failure(RuntimeError):
    """A V30 P0 protocol or evidence invariant failed."""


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
        raise V30Failure(f"拒绝覆盖冻结产物: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_json_new(path: Path, value: Any) -> None:
    atomic_text_new(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def atomic_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_text_new(path, "".join(canonical(row) + "\n" for row in rows))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def load_protocol() -> dict[str, Any]:
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise V30Failure("V30 P0 protocol ID 不匹配")
    return protocol


def verify_inputs(protocol: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, spec in protocol["parents"].items():
        path = resolve_path(spec["path"])
        if not path.is_file():
            raise V30Failure(f"缺少父证据: {path}")
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            raise V30Failure(f"父证据哈希漂移: {path}")
        observed[display_path(path)] = digest
    model = resolve_path(protocol["speaker_model"]["checkpoint"])
    if not model.is_file() or sha256_file(model) != protocol["speaker_model"]["checkpoint_sha256"]:
        raise V30Failure("CAM++ checkpoint 缺失或哈希漂移")
    observed[display_path(model)] = protocol["speaker_model"]["checkpoint_sha256"]
    for value, expected in protocol["protected_files"].items():
        path = ROOT / value
        if sha256_file(path) != expected:
            raise V30Failure(f"受保护文件哈希漂移: {path}")
        observed[value] = expected
    return observed


def case_number(case_id: str) -> int:
    prefix, number = case_id.rsplit("_", 1)
    if prefix != "case" or not number.isdigit():
        raise ValueError(f"invalid case ID: {case_id}")
    return int(number)


def case_partition(case_id: str) -> str:
    return "calibration" if case_number(case_id) <= 16 else "evaluation"


def window_bounds(
    sample_count: int,
    sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
    minimum_tail_seconds: float,
) -> list[tuple[int, int]]:
    if sample_count <= 0 or sample_rate <= 0:
        raise ValueError("audio and sample rate must be positive")
    window = max(1, int(round(window_seconds * sample_rate)))
    hop = max(1, int(round(hop_seconds * sample_rate)))
    minimum = max(1, int(round(minimum_tail_seconds * sample_rate)))
    if sample_count <= window:
        return [(0, sample_count)] if sample_count >= minimum else []
    result = [(start, start + window) for start in range(0, sample_count - window + 1, hop)]
    last_end = result[-1][1]
    if sample_count - last_end >= minimum:
        result.append((sample_count - window, sample_count))
    return result


def top2_mean(values: Iterable[float]) -> float:
    ordered = sorted((float(value) for value in values), reverse=True)
    if not ordered or not all(math.isfinite(value) for value in ordered):
        raise ValueError("top2_mean requires finite non-empty scores")
    return float(sum(ordered[:2]) / min(2, len(ordered)))


def calibration_threshold(absent_presence: Iterable[float]) -> float:
    values = [float(value) for value in absent_presence]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("absent calibration scores must be finite and non-empty")
    return float(np.nextafter(max(values), math.inf))


def _validate_neutral_row(row: dict[str, Any], verify_hashes: bool) -> None:
    expected = {"case_id", "enrollments", "tracks", "audio_sha256"}
    if set(row) != expected:
        raise V30Failure(f"neutral manifest schema 错误: {sorted(row)}")
    if set(row["enrollments"]) != {"e0", "e1", "e2"} or set(row["tracks"]) != {"t0", "t1"}:
        raise V30Failure(f"neutral ID 集错误: {row['case_id']}")
    if set(row["audio_sha256"]) != {"e0", "e1", "e2", "t0", "t1"}:
        raise V30Failure(f"audio hash role 集错误: {row['case_id']}")
    for role, value in {**row["enrollments"], **row["tracks"]}.items():
        path = Path(value)
        if not path.is_file():
            raise V30Failure(f"音频不存在: {path}")
        if "dataseta" in str(path).replace("\\", "/").lower():
            raise V30Failure(f"Dataset A 路径进入 V30: {path}")
        if verify_hashes and sha256_file(path) != row["audio_sha256"][role]:
            raise V30Failure(f"音频哈希不匹配: {path}")


def prepare_stage(protocol: dict[str, Any]) -> None:
    frozen = verify_inputs(protocol)
    parent = read_json(resolve_path(protocol["parents"]["v27b_identity_receipt"]["path"]))
    if parent.get("status") != "IDENTITY_SMOKE_COMPLETE" or parent.get("dataset_a_accessed") is not False:
        raise V30Failure("V27b parent receipt 状态不符合冻结诊断条件")
    if len(parent.get("rows", [])) != 32:
        raise V30Failure("V27b parent 必须恰有 32 case")
    neutral: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for row in sorted(parent["rows"], key=lambda item: case_number(str(item["case_id"]))):
        case_id = str(row["case_id"])
        case_root = Path(row["track_files"][0]).parent
        paths = {
            "e0": case_root / "enrollment_correct.wav",
            "e1": case_root / "enrollment_wrong.wav",
            "e2": case_root / "enrollment_random.wav",
            "t0": Path(row["track_files"][0]),
            "t1": Path(row["track_files"][1]),
        }
        neutral_row = {
            "case_id": case_id,
            "enrollments": {key: str(paths[key].resolve()) for key in ("e0", "e1", "e2")},
            "tracks": {key: str(paths[key].resolve()) for key in ("t0", "t1")},
            "audio_sha256": {key: sha256_file(path) for key, path in paths.items()},
        }
        _validate_neutral_row(neutral_row, verify_hashes=False)
        neutral.append(neutral_row)
        target_track = f"t{int(row['target_track_by_external_reference'])}"
        key.append(
            {
                "case_id": case_id,
                "partition": case_partition(case_id),
                "e0_role": "target",
                "e1_role": "interferer",
                "e2_role": "unrelated_absent",
                "e0_expected_track": target_track,
                "e1_expected_track": "t1" if target_track == "t0" else "t0",
                "target_speaker_id": row["target_speaker"],
                "interferer_speaker_id": row["interferer_speaker"],
                "unrelated_speaker_id": row["random_speaker"],
            }
        )
    if len({row["case_id"] for row in neutral}) != 32:
        raise V30Failure("case ID 不唯一")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    neutral_path = OUTPUT / protocol["output"]["neutral_manifest"]
    key_path = OUTPUT / protocol["output"]["role_key"]
    atomic_jsonl_new(neutral_path, neutral)
    atomic_jsonl_new(key_path, key)
    atomic_json_new(
        OUTPUT / "V30_P0_PREPARE_RECEIPT.json",
        {
            "schema_version": 1,
            "artifact_type": "V30_P0_PREPARE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "created_at": now(),
            "status": "V30_P0_NEUTRAL_MANIFEST_PREPARED",
            "cases": 32,
            "calibration_cases": 16,
            "evaluation_cases": 16,
            "neutral_manifest": {"path": display_path(neutral_path), "sha256": sha256_file(neutral_path)},
            "role_key": {"path": display_path(key_path), "sha256": sha256_file(key_path), "raw_stage_must_not_read": True},
            "frozen_inputs": frozen,
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
        },
    )


def _write_windows(
    manifest: list[dict[str, Any]], protocol: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[Path]]:
    windows_root = OUTPUT / "windows"
    if windows_root.exists():
        raise V30Failure("window 目录已存在，拒绝覆盖")
    window_rows: list[dict[str, Any]] = []
    paths: list[Path] = []
    params = protocol["windowing"]
    for row in manifest:
        for track_id, value in row["tracks"].items():
            audio, sample_rate = sf.read(value, dtype="float32", always_2d=False)
            audio = np.asarray(audio, dtype=np.float32)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            if sample_rate != int(params["sample_rate_hz"]):
                raise V30Failure(f"意外采样率 {sample_rate}: {value}")
            bounds = window_bounds(
                int(audio.size),
                sample_rate,
                float(params["window_seconds"]),
                float(params["hop_seconds"]),
                float(params["minimum_tail_seconds"]),
            )
            if not bounds:
                raise V30Failure(f"无有效窗口: {value}")
            for index, (start, end) in enumerate(bounds):
                path = windows_root / row["case_id"] / f"{track_id}_w{index:02d}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, audio[start:end], sample_rate, subtype="PCM_16")
                paths.append(path)
                window_rows.append(
                    {
                        "case_id": row["case_id"],
                        "track_id": track_id,
                        "window_index": index,
                        "start_seconds": start / sample_rate,
                        "end_seconds": end / sample_rate,
                        "path": str(path.resolve()),
                        "sha256": sha256_file(path),
                    }
                )
    return window_rows, paths


def score_stage(protocol: dict[str, Any]) -> None:
    verify_inputs(protocol)
    prepare_receipt = read_json(OUTPUT / "V30_P0_PREPARE_RECEIPT.json")
    neutral_path = OUTPUT / protocol["output"]["neutral_manifest"]
    if sha256_file(neutral_path) != prepare_receipt["neutral_manifest"]["sha256"]:
        raise V30Failure("neutral manifest 哈希漂移")
    manifest = read_jsonl(neutral_path)
    for row in manifest:
        _validate_neutral_row(row, verify_hashes=True)
    raw_path = OUTPUT / protocol["output"]["raw_scores"]
    receipt_path = OUTPUT / "V30_P0_RAW_SCORE_RECEIPT.json"
    if raw_path.exists() or receipt_path.exists():
        raise V30Failure("raw score 已存在，拒绝第二次运行")

    window_rows, window_paths = _write_windows(manifest, protocol)
    windows_by_case_track: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        windows_by_case_track[(row["case_id"], row["track_id"])].append(row)
    pairs: list[SpeakerPair] = []
    pair_meta: dict[str, dict[str, Any]] = {}
    for row in manifest:
        for enrollment_id, enrollment_path in row["enrollments"].items():
            for track_id in ("t0", "t1"):
                for window in windows_by_case_track[(row["case_id"], track_id)]:
                    pair_id = f"{row['case_id']}|{enrollment_id}|{track_id}|w{window['window_index']:02d}"
                    pairs.append(SpeakerPair(pair_id, Path(enrollment_path), Path(window["path"])))
                    pair_meta[pair_id] = {**window, "enrollment_id": enrollment_id}

    import psutil
    import torch

    process = psutil.Process(os.getpid())
    started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device="cuda", batch_input=True)
    scores = scorer.score_pairs(pairs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    raw_rows: list[dict[str, Any]] = []
    for pair in pairs:
        meta = pair_meta[pair.pair_id]
        raw_row = {
            "case_id": meta["case_id"],
            "enrollment_id": meta["enrollment_id"],
            "track_id": meta["track_id"],
            "window_index": meta["window_index"],
            "start_seconds": meta["start_seconds"],
            "end_seconds": meta["end_seconds"],
            "score": scores[pair.pair_id].score,
        }
        if set(raw_row) & FORBIDDEN_RAW_FIELDS:
            raise V30Failure("raw score 含禁用字段")
        if not math.isfinite(float(raw_row["score"])):
            raise V30Failure("raw score 含 NaN/Inf")
        raw_rows.append(raw_row)
    atomic_jsonl_new(raw_path, raw_rows)
    atomic_json_new(
        receipt_path,
        {
            "schema_version": 1,
            "artifact_type": "V30_P0_RAW_SCORE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "created_at": now(),
            "status": "V30_P0_WINDOW_SCORES_RAW_SEALED",
            "cases": len(manifest),
            "windows": len(window_rows),
            "pairs": len(pairs),
            "raw": {"path": display_path(raw_path), "sha256": sha256_file(raw_path)},
            "window_manifest_sha256": hashlib.sha256(
                "".join(canonical(row) + "\n" for row in window_rows).encode("utf-8")
            ).hexdigest().upper(),
            "runtime_seconds": elapsed,
            "embedding_backend": scorer.last_batch_details,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else None,
            "rss_mb": process.memory_info().rss / (1024 * 1024),
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "role_key_read": False,
        },
    )


def aggregate_scores(raw_rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], float]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in raw_rows:
        grouped[(row["case_id"], row["enrollment_id"], row["track_id"])].append(float(row["score"]))
    return {key: top2_mean(values) for key, values in grouped.items()}


def window_consistency(
    raw_rows: list[dict[str, Any]], case_id: str, enrollment_id: str, expected_track: str
) -> float:
    by_window: dict[int, dict[str, float]] = defaultdict(dict)
    for row in raw_rows:
        if row["case_id"] == case_id and row["enrollment_id"] == enrollment_id:
            by_window[int(row["window_index"])][row["track_id"]] = float(row["score"])
    votes: list[bool] = []
    for index in sorted(by_window):
        scores = by_window[index]
        if set(scores) != {"t0", "t1"}:
            continue
        selected = "t0" if scores["t0"] >= scores["t1"] else "t1"
        votes.append(selected == expected_track)
    if not votes:
        raise V30Failure(f"无对齐逐窗票: {case_id}/{enrollment_id}")
    return sum(votes) / len(votes)


def evaluate_stage(protocol: dict[str, Any]) -> None:
    verify_inputs(protocol)
    raw_path = OUTPUT / protocol["output"]["raw_scores"]
    raw_receipt = read_json(OUTPUT / "V30_P0_RAW_SCORE_RECEIPT.json")
    if sha256_file(raw_path) != raw_receipt["raw"]["sha256"]:
        raise V30Failure("raw score 哈希漂移")
    raw_rows = read_jsonl(raw_path)
    key_rows = read_jsonl(OUTPUT / protocol["output"]["role_key"])
    key_by_case = {row["case_id"]: row for row in key_rows}
    if len(key_by_case) != 32:
        raise V30Failure("role key case 数错误")
    aggregates = aggregate_scores(raw_rows)
    case_results: list[dict[str, Any]] = []
    for case_id in sorted(key_by_case, key=case_number):
        key = key_by_case[case_id]
        enrollments: dict[str, Any] = {}
        for enrollment_id in ("e0", "e1", "e2"):
            track_scores = {track: aggregates[(case_id, enrollment_id, track)] for track in ("t0", "t1")}
            selected = "t0" if track_scores["t0"] >= track_scores["t1"] else "t1"
            expected = key.get(f"{enrollment_id}_expected_track")
            enrollments[enrollment_id] = {
                "track_scores": track_scores,
                "selected_track": selected,
                "presence_score": max(track_scores.values()),
                "expected_track": expected,
                "track_correct": None if expected is None else selected == expected,
                "window_consistency": None if expected is None else window_consistency(raw_rows, case_id, enrollment_id, expected),
            }
        case_results.append({"case_id": case_id, "partition": key["partition"], "enrollments": enrollments})

    calibration = [row for row in case_results if row["partition"] == "calibration"]
    evaluation = [row for row in case_results if row["partition"] == "evaluation"]
    threshold = calibration_threshold(row["enrollments"]["e2"]["presence_score"] for row in calibration)

    def partition_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        e0_correct = [bool(row["enrollments"]["e0"]["track_correct"]) for row in rows]
        e1_correct = [bool(row["enrollments"]["e1"]["track_correct"]) for row in rows]
        present_values = [
            row["enrollments"][enrollment]["presence_score"] >= threshold
            for row in rows
            for enrollment in ("e0", "e1")
        ]
        false_accepts = sum(row["enrollments"]["e2"]["presence_score"] >= threshold for row in rows)
        consistencies = [
            float(row["enrollments"][enrollment]["window_consistency"])
            for row in rows
            for enrollment in ("e0", "e1")
        ]
        return {
            "cases": len(rows),
            "e0_track_accuracy": sum(e0_correct) / len(e0_correct),
            "e1_track_accuracy": sum(e1_correct) / len(e1_correct),
            "present_enrollment_recall": sum(present_values) / len(present_values),
            "e2_false_accepts": false_accepts,
            "e2_empirical_fpr": false_accepts / len(rows),
            "e2_fpr_cp_upper_95": clopper_pearson_upper(false_accepts, len(rows)),
            "median_expected_window_vote_consistency": statistics.median(consistencies),
            "minimum_expected_window_vote_consistency": min(consistencies),
        }

    calibration_metrics = partition_metrics(calibration)
    evaluation_metrics = partition_metrics(evaluation)
    gate = protocol["p0_continue_to_p1_gate"]
    checks = {
        "e0_track_accuracy": evaluation_metrics["e0_track_accuracy"] >= gate["evaluation_e0_track_accuracy_ge"],
        "e1_track_accuracy": evaluation_metrics["e1_track_accuracy"] >= gate["evaluation_e1_track_accuracy_ge"],
        "window_consistency": evaluation_metrics["median_expected_window_vote_consistency"] >= gate["median_expected_window_vote_consistency_ge"],
        "empirical_random_fpr": evaluation_metrics["e2_empirical_fpr"] <= gate["evaluation_e2_empirical_false_accept_rate_le"],
        "integrity": len(raw_rows) == raw_receipt["pairs"] and all(math.isfinite(float(row["score"])) for row in raw_rows),
    }
    passed = all(checks.values())
    evaluation_path = OUTPUT / protocol["output"]["evaluation_receipt"]
    atomic_json_new(
        evaluation_path,
        {
            "schema_version": 1,
            "artifact_type": "V30_P0_TRACKABILITY_EVALUATION_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "created_at": now(),
            "status": "V30_P0_TRACKABILITY_EXPLORATORY_PASS" if passed else "V30_P0_TRACKABILITY_EXPLORATORY_NO_GO",
            "evidence_tier": protocol["data"]["evidence_tier"],
            "confirmation_claim": False,
            "presence_threshold": threshold,
            "calibration_metrics": calibration_metrics,
            "evaluation_metrics": evaluation_metrics,
            "gate_checks": checks,
            "case_results": case_results,
            "raw_scores_sha256": sha256_file(raw_path),
            "role_key_sha256": sha256_file(OUTPUT / protocol["output"]["role_key"]),
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "ordinary_mossformer_promoted": False,
            "formal_default_unchanged": True,
        },
    )
    terminal_name = protocol["output"]["pass_receipt"] if passed else protocol["output"]["no_go_receipt"]
    atomic_json_new(
        OUTPUT / terminal_name,
        {
            "schema_version": 1,
            "artifact_type": "V30_P0_TERMINAL_DECISION",
            "protocol_id": PROTOCOL_ID,
            "created_at": now(),
            "status": "PASS_TO_P1_TRACK_HEAD_DEVELOPMENT_ONLY" if passed else "NO_GO_STOP_BEFORE_P1",
            "decision": {
                "p1_track_head_development_authorized": passed,
                "dataset_a_authorized": False,
                "submission_change_authorized": False,
                "ordinary_mossformer_authorized": False,
            },
            "evaluation_receipt": {"path": display_path(evaluation_path), "sha256": sha256_file(evaluation_path)},
            "next": (
                "Build external mixture labels and a shared-encoder speaker activity/attractor head; do not add ASR yet."
                if passed
                else "Reconsider the speaker representation or window duration before any joint ASR implementation."
            ),
        },
    )


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score", "evaluate"))
    args = parser.parse_args()
    protocol = load_protocol()
    if args.stage == "prepare":
        prepare_stage(protocol)
    elif args.stage == "score":
        score_stage(protocol)
    else:
        evaluate_stage(protocol)
    print(canonical({"protocol_id": PROTOCOL_ID, "stage": args.stage, "status": "complete", "git_commit": git_commit()}))


if __name__ == "__main__":
    main()
