"""V30 P0k: conservative dual-speaker rescue with sealed Dataset-A evaluation."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch

from src.batched_speaker import FunASRBatchSpeakerScorer
from src.metrics import cer_counts, normalize_text
from src.v30_waketrack_p0b_train import build_lazy_mixture
from src.v30_waketrack_p0c_campp_temporal import (
    atomic_json, atomic_npz, embed_paths_true_batch, git_provenance, read_json,
    read_jsonl, sha256_file, utc_now, writer_lock,
)
from src.v30_waketrack_p0f_mossformer_gray_cascade import si_sdr
from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model, normalize_raw
from src.v30_waketrack_p0i_dual_speaker_consensus import load_consensus_split


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0k_conservative_rescue.json"
FORBIDDEN_PREDICTION_FIELDS = {"split", "reference", "reference_text", "label", "cer", "pos", "neg"}
CONTROL_RE = re.compile(r"<\|[^|]+\|>")
INVALID_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9%℃°一二三四五六七八九十百千万点负上下左右前后\s]")


def atomic_npz_raw(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]], refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def verify(protocol_path: Path) -> dict[str, Any]:
    requested = read_json(protocol_path.resolve())
    protocol_id = requested.get("protocol_id")
    if protocol_id == "XH-202615-V30-WakeTrack-P0k2-risk-budgeted-rescue-v1":
        successor = requested["successor"]
        base_path = (REPO_ROOT / successor["base_protocol"]).resolve()
        if sha256_file(base_path) != successor["base_protocol_sha256"]:
            raise RuntimeError("P0k2 base protocol hash drift")
        parent = Path(successor["parent_external_receipt"])
        if sha256_file(parent) != successor["parent_external_receipt_sha256"]:
            raise RuntimeError("P0k2 parent external receipt hash drift")
        protocol = read_json(base_path)
        protocol["protocol_id"] = protocol_id
        protocol["output"] = requested["output"]
        protocol["successor"] = successor
    else:
        protocol = requested
    if protocol_id not in {
        "XH-202615-V30-WakeTrack-P0k-conservative-dual-rescue-v1",
        "XH-202615-V30-WakeTrack-P0k2-risk-budgeted-rescue-v1",
    }:
        raise RuntimeError("unexpected P0k protocol")
    checks: list[tuple[Path, str]] = []
    for section in ("parents", "models", "a_inputs"):
        values = protocol[section]
        for key, expected in values.items():
            if not key.endswith("_sha256"):
                continue
            path_key = key[:-7]
            if path_key not in values:
                raise RuntimeError(f"missing path for {section}.{key}")
            candidate = Path(values[path_key])
            if not candidate.is_absolute():
                candidate = (REPO_ROOT / candidate).resolve()
            checks.append((candidate, str(expected)))
    for path, expected in checks:
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    if protocol["boundary"] != {
        "formal_v5_modified": False,
        "accepted_v5_text_replaced": False,
        "dataset_a_labels_before_prediction_seal": 0,
        "dataset_a_threshold_search": False,
        "dataset_a_manual_annotations_used": False,
        "dataset_a_directory_class_used_online": False,
        "failure_fallback": "frozen V5 output",
    }:
        raise RuntimeError("P0k boundary drift")
    return protocol


def p0k2_authorize(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path)
    if protocol["protocol_id"] != "XH-202615-V30-WakeTrack-P0k2-risk-budgeted-rescue-v1":
        raise RuntimeError("P0k2 authorization requires the successor protocol")
    root = Path(protocol["output"]["root"]); root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / protocol["output"]["external_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    parent_path = Path(protocol["successor"]["parent_external_receipt"])
    parent = read_json(parent_path); metrics = parent["metrics"]; by_condition = metrics["by_condition"]
    gate = protocol["successor"]["risk_gate"]
    checks = {
        "target_absent_false_accepts": by_condition["target_absent"]["accepted"] <= int(gate["target_absent_false_accepts_le"]),
        "wrong_enrollment_false_accepts": by_condition["wrong_enrollment"]["accepted"] <= int(gate["wrong_enrollment_false_accepts_le"]),
        "selected_chunk_identity": metrics["selected_chunk_identity"] >= float(gate["selected_chunk_identity_ge"]),
        "target_present_row_coverage": metrics["target_present_row_coverage"] >= float(gate["target_present_row_coverage_ge"]),
        "rule_or_threshold_unchanged": protocol["successor"]["rule_or_threshold_changed"] is False,
    }
    passed = all(checks.values())
    receipt = {
        "schema_version": 1, "artifact_type": "V30_P0K2_RISK_BUDGET_AUTHORIZATION_RECEIPT",
        "created_at": utc_now(), "status": "V30_P0K2_RISK_BUDGET_PASS" if passed else "V30_P0K2_RISK_BUDGET_NO_GO",
        "decision": "GO_A_SHADOW" if passed else "NO_GO_STOP_BEFORE_A",
        "parent_external_receipt": str(parent_path), "parent_external_receipt_sha256": sha256_file(parent_path),
        "parent_metrics": metrics, "gate_checks": checks,
        "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_audio_reads": 0, "dataset_a_label_joins": 0, "formal_v5_modified": False,
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    return receipt


def rule(protocol: dict[str, Any], eres: np.ndarray, campp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg = protocol["frozen_rule"]
    e_choice = eres.argmax(axis=2)
    c_choice = campp.argmax(axis=2)
    e_high = eres.max(axis=2)
    c_high = campp.max(axis=2)
    e_margin = np.diff(np.sort(eres, axis=2), axis=2)[:, :, 0]
    c_margin = np.diff(np.sort(campp, axis=2), axis=2)[:, :, 0]
    good = (
        (e_choice == c_choice)
        & (e_high >= float(cfg["eres_max_ge"]))
        & (c_high >= float(cfg["campp_max_ge"]))
        & (e_margin >= float(cfg["eres_margin_ge"]))
        & (c_margin >= float(cfg["campp_margin_ge"]))
    )
    accepted = good.sum(axis=1) >= int(cfg["minimum_good_chunks"])
    return accepted, good, e_choice


def screen(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["screen_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    p0i = read_json((REPO_ROOT / protocol["parents"]["p0i_protocol"]).resolve())
    data = load_consensus_split(p0i, "dev")
    accepted, good, chosen = rule(protocol, data["eres_scores"], data["campp_scores"])
    present = data["presence"] > 0.5
    valid = data["oracle_track"] >= 0
    selected = good & valid
    correct = chosen == data["oracle_track"]
    conditions = data["conditions"].astype(str)
    metrics = {
        "rows": int(len(present)),
        "target_present_accepted": int(np.sum(accepted & present)),
        "target_present_total": int(np.sum(present)),
        "target_present_row_coverage": float(np.mean(accepted[present])),
        "negative_accepted": int(np.sum(accepted & ~present)),
        "negative_total": int(np.sum(~present)),
        "selected_chunk_correct": int(np.sum(selected & correct)),
        "selected_chunk_total": int(np.sum(selected)),
        "selected_chunk_identity": float(np.mean(correct[selected])),
        "by_condition": {
            value: {"accepted": int(np.sum(accepted & (conditions == value))), "count": int(np.sum(conditions == value))}
            for value in sorted(set(conditions.tolist()))
        },
    }
    receipt = {
        "schema_version": 1, "artifact_type": "V30_P0K_DEV_SCREEN_RECEIPT",
        "created_at": utc_now(), "status": "V30_P0K_DEV_SCREEN_COMPLETE",
        "decision": "GO_UNTOUCHED_EXTERNAL_EVALUATION",
        "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()), "metrics": metrics,
        "evaluation_audio_reads": 0, "dataset_a_audio_reads": 0, "dataset_a_label_joins": 0,
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    return receipt


def load_audio(path: Path, sample_rate: int, samples: int) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != sample_rate:
        import librosa
        audio = librosa.resample(audio, orig_sr=rate, target_sr=sample_rate)
    audio = np.asarray(audio, dtype=np.float32)[:samples]
    return np.pad(audio, (0, max(0, samples - len(audio)))).astype(np.float32)


def separate_batches(model: Any, chunks: np.ndarray, preferred: int) -> tuple[np.ndarray, list[int]]:
    output: list[np.ndarray] = []
    used: list[int] = []
    offset = 0
    candidates = list(dict.fromkeys([preferred, 16, 8, 4, 1]))
    while offset < len(chunks):
        progressed = False
        for batch in candidates:
            size = min(batch, len(chunks) - offset)
            try:
                tensor = torch.from_numpy(chunks[offset:offset + size]).cuda()
                with torch.inference_mode():
                    value = normalize_raw(model(tensor))
                output.append(value)
                used.append(size)
                offset += size
                progressed = True
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if not progressed:
            raise RuntimeError("MossFormer separation failed even at batch=1")
    return np.concatenate(output, axis=0), used


def external_inputs(protocol: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    recipes = read_jsonl((REPO_ROOT / protocol["parents"]["recipes"]).resolve())
    rows = sorted((row for row in recipes if row["split"] == "evaluation"), key=lambda row: row["recipe_id"])
    if len(rows) != 3600:
        raise RuntimeError(f"expected 3600 evaluation rows, found {len(rows)}")
    sources = {
        row["archive_member"]: Path(row["local_path"])
        for row in read_jsonl(Path(protocol["parents"]["source_manifest"]))
    }
    return rows, sources


def a_inputs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    paired_path = (REPO_ROOT / protocol["a_inputs"]["paired_manifest"]).resolve()
    v5_path = (REPO_ROOT / protocol["a_inputs"]["v5_neutral"]).resolve()
    paired = {row["row_id"]: row for row in read_jsonl(paired_path)}
    v5 = read_jsonl(v5_path)
    rows = []
    for value in v5:
        if not bool(value["v5_rejected"]):
            continue
        row = dict(paired[value["row_id"]])
        row["command_file"] = str((paired_path.parent / row["command_audio_path"]).resolve())
        row["wake_file"] = str((paired_path.parent / row["wake_audio_path"]).resolve())
        rows.append(row)
    if len(rows) != 753:
        raise RuntimeError(f"expected 753 frozen V5 rejections, found {len(rows)}")
    return rows


def separation_stage(protocol_path: Path, kind: str) -> dict[str, Any]:
    protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    screen_path = root / (
        protocol["output"]["external_receipt"]
        if protocol["protocol_id"] == "XH-202615-V30-WakeTrack-P0k2-risk-budgeted-rescue-v1"
        else protocol["output"]["screen_receipt"]
    )
    if not screen_path.is_file():
        raise RuntimeError("P0k screen receipt missing")
    if kind == "a":
        external = root / protocol["output"]["external_receipt"]
        if not external.is_file() or read_json(external).get("decision") != "GO_A_SHADOW":
            raise RuntimeError("external evaluation did not authorize A shadow")
    stage_root = root / kind
    receipt_path = stage_root / "SEPARATION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    sample_rate = int(protocol["audio"]["sample_rate_hz"])
    canonical = int(float(protocol["audio"]["canonical_seconds"]) * sample_rate)
    chunk_samples = int(float(protocol["audio"]["chunk_seconds"]) * sample_rate)
    starts = list(map(int, protocol["audio"]["chunk_start_samples"]))
    shard_rows = int(protocol["audio"]["shard_rows"])
    if kind == "external":
        rows, sources = external_inputs(protocol)
    else:
        rows, sources = a_inputs(protocol), {}
    shard_dir = stage_root / "separation_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    microbatches: defaultdict[int, int] = defaultdict(int)
    with writer_lock(stage_root / "SEPARATION_WRITER.lock"):
        wrapper, model = load_separator_model(Path(protocol["models"]["clearvoice_runtime"]))
        for offset in range(0, len(rows), shard_rows):
            end = min(offset + shard_rows, len(rows))
            shard = shard_dir / f"{offset:05d}_{end - 1:05d}.npz"
            if shard.exists():
                continue
            chunk = rows[offset:end]
            enrollments: list[np.ndarray] = []
            commands: list[np.ndarray] = []
            targets: list[np.ndarray] = []
            others: list[np.ndarray] = []
            identifiers: list[str] = []
            conditions: list[str] = []
            presences: list[float] = []
            for row in chunk:
                if kind == "external":
                    mixture, target, other, present = build_lazy_mixture(
                        row, sources, sample_rate, 2.0, float(protocol["audio"]["canonical_seconds"]),
                    )
                    enrollment = load_audio(sources[row["enrollment_archive_member"]], sample_rate, chunk_samples)
                    identifiers.append(str(row["recipe_id"])); conditions.append(str(row["condition"])); presences.append(float(present))
                    targets.append(target); others.append(other)
                else:
                    mixture = load_audio(Path(row["command_file"]), sample_rate, canonical)
                    enrollment = load_audio(Path(row["wake_file"]), sample_rate, chunk_samples)
                    identifiers.append(str(row["row_id"]))
                commands.append(mixture); enrollments.append(enrollment)
            chunk_audio = np.stack([audio[start:start + chunk_samples] for audio in commands for start in starts]).astype(np.float32)
            separated, used = separate_batches(model, chunk_audio, int(protocol["models"]["separation_batch_size"]))
            for value in used:
                microbatches[value] += 1
            tracks = separated.reshape(len(chunk), len(starts), 2, chunk_samples)
            payload: dict[str, Any] = {
                "row_ids": np.asarray(identifiers), "enrollment_audio": np.stack(enrollments).astype(np.float32),
                "tracks": tracks.astype(np.float32),
            }
            if kind == "external":
                oracle = np.full((len(chunk), len(starts)), -1, dtype=np.int8)
                for local in range(len(chunk)):
                    for position, start in enumerate(starts):
                        target = targets[local][start:start + chunk_samples]
                        other = others[local][start:start + chunk_samples]
                        if presences[local] <= 0.5 or np.sqrt(np.mean(target * target) + 1e-12) < 0.005:
                            continue
                        if np.sqrt(np.mean(other * other) + 1e-12) < 0.005:
                            quality = [si_sdr(tracks[local, position, track], target) for track in range(2)]
                        else:
                            quality = [si_sdr(tracks[local, position, track], target) - si_sdr(tracks[local, position, track], other) for track in range(2)]
                        oracle[local, position] = int(np.argmax(quality))
                payload.update({"conditions": np.asarray(conditions), "presence": np.asarray(presences, dtype=np.float32), "oracle_track": oracle})
            atomic_npz_raw(shard, **payload)
            print(f"P0k {kind} separation {end}/{len(rows)}", flush=True)
        del model, wrapper
        gc.collect(); torch.cuda.empty_cache()
        shards = sorted(shard_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1, "artifact_type": f"V30_P0K_{kind.upper()}_SEPARATION_RECEIPT",
            "created_at": utc_now(), "status": "COMPLETE", "rows": len(rows),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "microbatches": {str(key): value for key, value in sorted(microbatches.items())},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_label_joins": 0, "git": git_provenance(),
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def score_stage(protocol_path: Path, kind: str, backbone: str) -> dict[str, Any]:
    protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"]); stage_root = root / kind
    if not (stage_root / "SEPARATION_RECEIPT.json").is_file():
        raise RuntimeError(f"{kind} separation receipt missing")
    output_dir = stage_root / f"{backbone}_score_shards"; output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = stage_root / f"{backbone.upper()}_SCORE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    model_key = "eres_model" if backbone == "eres" else "campp_model"
    batch_key = "eres_batch_size" if backbone == "eres" else "campp_batch_size"
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with writer_lock(stage_root / f"{backbone.upper()}_WRITER.lock"):
        os.environ["MODELSCOPE_OFFLINE"] = "1"; os.environ["HF_HUB_OFFLINE"] = "1"
        scorer = FunASRBatchSpeakerScorer(model=protocol["models"][model_key], device="cuda", batch_input=True)
        shards = sorted((stage_root / "separation_shards").glob("*.npz"))
        completed = 0
        for source in shards:
            destination = output_dir / source.name
            with np.load(source, allow_pickle=False) as payload:
                row_ids = payload["row_ids"]
                if destination.exists():
                    completed += len(row_ids); continue
                enrollments = payload["enrollment_audio"].astype(np.float32)
                tracks = payload["tracks"].astype(np.float32)
            with tempfile.TemporaryDirectory(prefix=f"p0k_{backbone}_", dir=stage_root) as temporary_name:
                temporary = Path(temporary_name); paths: list[Path] = []
                for index, audio in enumerate(enrollments):
                    path = temporary / f"e{index:03d}.wav"; sf.write(path, audio, 16000, subtype="PCM_16"); paths.append(path)
                enrollment_paths = list(paths)
                track_paths: list[Path] = []
                for row in range(len(tracks)):
                    for chunk in range(tracks.shape[1]):
                        for track in range(2):
                            path = temporary / f"r{row:03d}_c{chunk}_t{track}.wav"
                            sf.write(path, tracks[row, chunk, track], 16000, subtype="PCM_16")
                            track_paths.append(path)
                paths.extend(track_paths)
                embedded: dict[str, np.ndarray] = {}
                batch = int(protocol["models"][batch_key])
                for start in range(0, len(paths), batch):
                    current = paths[start:start + batch]
                    embedded.update(embed_paths_true_batch(scorer, current, batch))
                enroll_matrix = np.stack([embedded[str(path.resolve())] for path in enrollment_paths])
                track_matrix = np.stack([embedded[str(path.resolve())] for path in track_paths]).reshape(len(tracks), tracks.shape[1], 2, -1)
                scores = np.einsum("rctd,rd->rct", track_matrix, enroll_matrix).astype(np.float32)
            atomic_npz(destination, row_ids=row_ids, scores=scores)
            completed += len(row_ids)
            print(f"P0k {kind} {backbone} scores {completed}", flush=True)
        del scorer
        gc.collect(); torch.cuda.empty_cache()
        score_shards = sorted(output_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1, "artifact_type": f"V30_P0K_{kind.upper()}_{backbone.upper()}_SCORE_RECEIPT",
            "created_at": utc_now(), "status": "COMPLETE", "rows": completed,
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in score_shards],
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_label_joins": 0, "git": git_provenance(),
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def merged_scores(protocol: dict[str, Any], kind: str) -> dict[str, np.ndarray]:
    root = Path(protocol["output"]["root"]) / kind
    result: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for separation in sorted((root / "separation_shards").glob("*.npz")):
        eres_path = root / "eres_score_shards" / separation.name
        campp_path = root / "campp_score_shards" / separation.name
        if not eres_path.is_file() or not campp_path.is_file():
            raise RuntimeError(f"missing score shard for {separation.name}")
        with np.load(separation, allow_pickle=False) as sep, np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            if not np.array_equal(sep["row_ids"], eres["row_ids"]) or not np.array_equal(sep["row_ids"], campp["row_ids"]):
                raise RuntimeError("score row mismatch")
            result["row_ids"].append(sep["row_ids"]); result["eres"].append(eres["scores"]); result["campp"].append(campp["scores"])
            for key in ("conditions", "presence", "oracle_track"):
                if key in sep.files:
                    result[key].append(sep[key])
    return {key: np.concatenate(value, axis=0) for key, value in result.items()}


def external_evaluate(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path); root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["external_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    data = merged_scores(protocol, "external")
    accepted, good, chosen = rule(protocol, data["eres"], data["campp"])
    present = data["presence"] > 0.5; valid = data["oracle_track"] >= 0
    selected = good & valid; correct = chosen == data["oracle_track"]
    conditions = data["conditions"].astype(str)
    by_condition = {
        value: {"accepted": int(np.sum(accepted & (conditions == value))), "count": int(np.sum(conditions == value))}
        for value in sorted(set(conditions.tolist()))
    }
    metrics = {
        "rows": int(len(present)), "target_present_accepted": int(np.sum(accepted & present)),
        "target_present_total": int(np.sum(present)), "target_present_row_coverage": float(np.mean(accepted[present])),
        "selected_chunk_correct": int(np.sum(selected & correct)), "selected_chunk_total": int(np.sum(selected)),
        "selected_chunk_identity": float(np.mean(correct[selected])) if np.any(selected) else 0.0,
        "by_condition": by_condition,
    }
    gate = protocol["external_gate"]
    checks = {
        "target_absent_false_accepts": by_condition["target_absent"]["accepted"] == int(gate["target_absent_false_accepts_eq"]),
        "wrong_enrollment_false_accepts": by_condition["wrong_enrollment"]["accepted"] == int(gate["wrong_enrollment_false_accepts_eq"]),
        "selected_chunk_identity": metrics["selected_chunk_identity"] >= float(gate["selected_chunk_identity_ge"]),
        "target_present_row_coverage": metrics["target_present_row_coverage"] >= float(gate["target_present_row_coverage_ge"]),
    }
    passed = all(checks.values())
    receipt = {
        "schema_version": 1, "artifact_type": "V30_P0K_EXTERNAL_EVALUATION_RECEIPT",
        "created_at": utc_now(), "status": "V30_P0K_EXTERNAL_PASS" if passed else "V30_P0K_EXTERNAL_NO_GO",
        "decision": "GO_A_SHADOW" if passed else "NO_GO_STOP_BEFORE_A",
        "metrics": metrics, "gate_checks": checks, "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()), "evaluation_audio_reads": 3600,
        "dataset_a_audio_reads": 0, "dataset_a_label_joins": 0, "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "external", "identity": metrics["selected_chunk_identity"],
        "coverage": metrics["target_present_row_coverage"], "target_absent_fa": by_condition["target_absent"]["accepted"],
        "wrong_enrollment_fa": by_condition["wrong_enrollment"]["accepted"], "decision": receipt["decision"],
    })
    return receipt


def guarded_text(text: str) -> tuple[str, bool, str]:
    value = CONTROL_RE.sub("", str(text or ""))
    value = re.sub(r"\s+", "", value).strip()
    normalized = normalize_text(value)
    if not normalized:
        return "", False, "empty"
    if INVALID_RE.search(value):
        return "", False, "invalid_character"
    for size in range(1, min(12, len(normalized) // 2 + 1)):
        suffix = normalized[-size:]
        if len(suffix) * 3 <= len(normalized) and normalized.endswith(suffix * 3):
            return "", False, "repetition"
    return value, True, "pass"


def a_seal(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path); root = Path(protocol["output"]["root"])
    external_path = root / protocol["output"]["external_receipt"]
    if read_json(external_path).get("decision") != "GO_A_SHADOW":
        raise RuntimeError("A shadow is not authorized")
    prediction_path = root / protocol["output"]["a_prediction"]
    receipt_path = root / protocol["output"]["a_seal_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    data = merged_scores(protocol, "a")
    accepted, good, chosen = rule(protocol, data["eres"], data["campp"])
    decision = {str(row_id): bool(value) for row_id, value in zip(data["row_ids"], accepted, strict=True)}
    v5 = read_jsonl((REPO_ROOT / protocol["a_inputs"]["v5_neutral"]).resolve())
    fire = {row["row_id"]: row for row in read_jsonl((REPO_ROOT / protocol["a_inputs"]["firered_raw"]).resolve())}
    predictions: list[dict[str, Any]] = []
    rescued = guard_failed = 0
    for row in v5:
        row_id = str(row["row_id"]); final = str(row["v5_text"] or ""); source = "v5"
        if bool(row["v5_rejected"]) and decision.get(row_id, False):
            candidate, ok, reason = guarded_text(fire[row_id].get("text", ""))
            if ok:
                final = candidate; source = "dual_rescue"; rescued += 1
            else:
                source = "v5_fallback"; guard_failed += 1
        predictions.append({"row_id": row_id, "text": final, "source": source})
    if any(FORBIDDEN_PREDICTION_FIELDS & set(row) for row in predictions):
        raise RuntimeError("forbidden field in A prediction")
    atomic_jsonl(prediction_path, predictions, refuse_existing=True)
    receipt = {
        "schema_version": 1, "artifact_type": "V30_P0K_A_SHADOW_SEAL_RECEIPT",
        "created_at": utc_now(), "status": "A_SHADOW_PREDICTIONS_SEALED",
        "rows": len(predictions), "gate_accepted_rejections": int(np.sum(accepted)), "rescued_rows": rescued,
        "guard_failed_rows": guard_failed, "prediction_path": str(prediction_path),
        "prediction_sha256": sha256_file(prediction_path), "prediction_fields": ["row_id", "text", "source"],
        "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_label_joins": 0, "formal_v5_modified": False, "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    return receipt


def bootstrap_quality(rows: list[dict[str, Any]], iterations: int = 2000, seed: int = 20260816) -> dict[str, Any]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["cluster_id"]].append(row)
    keys = sorted(groups); rng = np.random.default_rng(seed); values = []
    for _ in range(iterations):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        base_err = cand_err = chars = base_reject = cand_reject = neg = 0
        for key in sampled:
            for row in groups[str(key)]:
                if row["is_target"]:
                    base_err += row["base_errors"]; cand_err += row["candidate_errors"]; chars += row["ref_chars"]
                else:
                    neg += 1; base_reject += int(not normalize_text(row["base_text"])); cand_reject += int(not normalize_text(row["candidate_text"]))
        if chars and neg:
            base_quality = 0.5 * (1 - base_err / chars) + 0.5 * (base_reject / neg)
            cand_quality = 0.5 * (1 - cand_err / chars) + 0.5 * (cand_reject / neg)
            values.append(cand_quality - base_quality)
    array = np.asarray(values)
    return {
        "iterations": len(array), "seed": seed, "clusters": len(keys),
        "delta_quality_mean": float(array.mean()), "delta_quality_ci95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
        "p_delta_le_zero": float(np.mean(array <= 0)),
    }


def a_evaluate(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path); root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["a_evaluation_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    seal_path = root / protocol["output"]["a_seal_receipt"]
    seal = read_json(seal_path)
    prediction_path = Path(seal["prediction_path"])
    if sha256_file(prediction_path) != seal["prediction_sha256"]:
        raise RuntimeError("sealed A prediction hash drift")
    predictions = {row["row_id"]: row["text"] for row in read_jsonl(prediction_path)}
    v5 = {row["row_id"]: row["v5_text"] for row in read_jsonl((REPO_ROOT / protocol["a_inputs"]["v5_neutral"]).resolve())}
    key = read_jsonl((REPO_ROOT / protocol["a_inputs"]["evaluation_key"]).resolve())
    clusters = {row["row_id"]: row["cluster_id"] for row in read_jsonl((REPO_ROOT / protocol["a_inputs"]["cluster_assignments"]).resolve())}
    base_errors = candidate_errors = ref_chars = 0
    base_rejects = candidate_rejects = neg_count = 0
    detailed: list[dict[str, Any]] = []
    for row in key:
        row_id = row["row_id"]; base = str(v5[row_id] or ""); candidate = str(predictions[row_id] or "")
        is_target = row["split"] == "pos"
        if is_target:
            be, chars = cer_counts(row["reference_text"], base); ce, _ = cer_counts(row["reference_text"], candidate)
            base_errors += be; candidate_errors += ce; ref_chars += chars
        else:
            be = ce = chars = 0; neg_count += 1
            base_rejects += int(not normalize_text(base)); candidate_rejects += int(not normalize_text(candidate))
        detailed.append({
            "cluster_id": clusters[row_id], "is_target": is_target, "base_text": base, "candidate_text": candidate,
            "base_errors": be, "candidate_errors": ce, "ref_chars": chars,
        })
    baseline = {"errors": base_errors, "ref_chars": ref_chars, "cer": base_errors / ref_chars, "rr": base_rejects / neg_count}
    candidate = {"errors": candidate_errors, "ref_chars": ref_chars, "cer": candidate_errors / ref_chars, "rr": candidate_rejects / neg_count}
    baseline["quality"] = 0.5 * (1 - baseline["cer"]) + 0.5 * baseline["rr"]
    candidate["quality"] = 0.5 * (1 - candidate["cer"]) + 0.5 * candidate["rr"]
    bootstrap = bootstrap_quality(detailed, 2000, 20260816)
    receipt = {
        "schema_version": 1, "artifact_type": "V30_P0K_A_EVALUATION_RECEIPT", "created_at": utc_now(),
        "status": "V30_P0K_A_EVALUATED", "decision": "KEEP_ISOLATED_CANDIDATE" if candidate["quality"] > baseline["quality"] else "NO_GO_KEEP_V5",
        "baseline": baseline, "candidate": candidate,
        "delta": {"cer": candidate["cer"] - baseline["cer"], "rr": candidate["rr"] - baseline["rr"], "quality": candidate["quality"] - baseline["quality"], "net_error_characters": base_errors - candidate_errors},
        "bootstrap": bootstrap, "seal_receipt_sha256": sha256_file(seal_path), "prediction_sha256": seal["prediction_sha256"],
        "dataset_a_audio_passes": 1, "dataset_a_label_joins": 1, "formal_v5_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()), "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "a_evaluation", "cer": candidate["cer"], "rr": candidate["rr"],
        "quality": candidate["quality"], "delta_quality": receipt["delta"]["quality"], "decision": receipt["decision"],
    })
    return receipt


def run_all(protocol_path: Path) -> dict[str, Any]:
    requested = read_json(protocol_path.resolve())
    if requested.get("protocol_id") == "XH-202615-V30-WakeTrack-P0k2-risk-budgeted-rescue-v1":
        authorization = p0k2_authorize(protocol_path)
        if authorization["decision"] != "GO_A_SHADOW":
            return authorization
        separation_stage(protocol_path, "a")
        score_stage(protocol_path, "a", "eres")
        score_stage(protocol_path, "a", "campp")
        a_seal(protocol_path)
        return a_evaluate(protocol_path)
    screen(protocol_path)
    separation_stage(protocol_path, "external")
    score_stage(protocol_path, "external", "eres")
    score_stage(protocol_path, "external", "campp")
    external = external_evaluate(protocol_path)
    if external["decision"] != "GO_A_SHADOW":
        return external
    separation_stage(protocol_path, "a")
    score_stage(protocol_path, "a", "eres")
    score_stage(protocol_path, "a", "campp")
    a_seal(protocol_path)
    return a_evaluate(protocol_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "screen", "external-separate", "external-score-eres", "external-score-campp", "external-evaluate",
        "p0k2-authorize", "a-separate", "a-score-eres", "a-score-campp", "a-seal", "a-evaluate", "run-all",
    ))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    mapping = {
        "screen": lambda: screen(args.protocol),
        "external-separate": lambda: separation_stage(args.protocol, "external"),
        "external-score-eres": lambda: score_stage(args.protocol, "external", "eres"),
        "external-score-campp": lambda: score_stage(args.protocol, "external", "campp"),
        "external-evaluate": lambda: external_evaluate(args.protocol),
        "p0k2-authorize": lambda: p0k2_authorize(args.protocol),
        "a-separate": lambda: separation_stage(args.protocol, "a"),
        "a-score-eres": lambda: score_stage(args.protocol, "a", "eres"),
        "a-score-campp": lambda: score_stage(args.protocol, "a", "campp"),
        "a-seal": lambda: a_seal(args.protocol),
        "a-evaluate": lambda: a_evaluate(args.protocol),
        "run-all": lambda: run_all(args.protocol),
    }
    print(json.dumps(mapping[args.stage](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
