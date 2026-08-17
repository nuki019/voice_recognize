#!/usr/bin/env python3
"""Run the frozen V29 P1 enrollment gate on external dev or untouched test.

The dev command may select one threshold from the pre-registered finite grid.
The test command requires the frozen dev gate and never searches a threshold.
No Dataset A path is accepted by this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch
import torchaudio


REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_ROOT = REPO_ROOT / "outputs" / "v29_campaign"
P1_ROOT = CAMPAIGN_ROOT / "p1_external"
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1_external_enrollment_protocol.json"
P1_PREPARE_RECEIPT = P1_ROOT / "p1_prepare_receipt.json"
FIRERED_CODE_ROOT = Path(r"D:\XH-202615_V27a_code\repo")
FIRERED_MODEL_ROOT = Path(r"D:\XH-202615_V27a_source_audit")
CAMPP_CHECKPOINT_SHA256 = "3388CF5FD3493C9AC9C69851D8E7A8BADCFB4F3DC631020C4961371646D5ADA8"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260815
FORBIDDEN = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "ref_chars"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normal_text(text: str) -> str:
    return "".join(ch for ch in str(text) if "\u4e00" <= ch <= "\u9fff" or ch.isascii() and ch.isalnum())


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k >= n:
        return 1.0 if n <= 0 or k >= n else 0.0
    try:
        from scipy.stats import beta

        return float(beta.ppf(1.0 - alpha, k + 1, n - k))
    except Exception:
        return min(1.0, (k + 1) / n)


def chunks(values: list[Path], size: int) -> list[list[Path]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def load_protocol() -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol["test_threshold_changes_allowed"] if "test_threshold_changes_allowed" in protocol else False:
        raise RuntimeError("invalid P1 protocol flag")
    if protocol["enrollment"]["embedding_checkpoint_sha256"] != CAMPP_CHECKPOINT_SHA256:
        raise RuntimeError("CAM++ checkpoint hash drifted from the frozen P1 protocol")
    return protocol


def load_manifest(split: str) -> list[dict[str, Any]]:
    path = P1_ROOT / split / f"{split}.jsonl"
    rows = read_jsonl(path)
    if not rows:
        raise RuntimeError(f"empty P1 manifest: {path}")
    for row in rows:
        if any(str(key).lower() in FORBIDDEN for key in row if str(key).lower() not in {"split"}):
            raise RuntimeError(f"unexpected forbidden field in external P1 manifest: {row.get('row_id')}")
        for field in ("wake_audio", "command_audio", "wake_text", "target_present", "enrollment_speaker_id"):
            if field not in row:
                raise RuntimeError(f"missing P1 field {field}: {row.get('row_id')}")
        if not Path(row["wake_audio"]).is_file() or not Path(row["command_audio"]).is_file():
            raise FileNotFoundError(row["row_id"])
    if len({row["row_id"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate P1 row IDs")
    return rows


def load_firered() -> Any:
    sys.path.insert(0, str(FIRERED_CODE_ROOT / "fireredasr2s"))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    if not torch.cuda.is_available():
        raise RuntimeError("P1 requires CUDA for the frozen FireRed/CAM++ protocol")
    config = FireRedAsr2Config(
        use_gpu=True,
        use_half=True,
        beam_size=3,
        nbest=1,
        decode_max_len=0,
        softmax_smoothing=1.25,
        aed_length_penalty=0.6,
        eos_penalty=1.0,
        return_timestamp=False,
        elm_dir="",
        elm_weight=0.0,
    )
    return FireRedAsr2.from_pretrained("aed", str(FIRERED_MODEL_ROOT), config)


@torch.no_grad()
def forced_align_wake(model: Any, row_id: str, audio_path: Path, wake_text: str) -> dict[str, Any]:
    feats, lengths, durs, _, _ = model.feat_extractor([str(audio_path)], [row_id])
    if feats is None:
        raise RuntimeError(f"FireRed feature extraction failed: {row_id}")
    feats = feats.cuda()
    lengths = lengths.cuda()
    if model.config.use_half:
        feats = feats.bfloat16() if torch.cuda.is_bf16_supported() else feats.half()
    enc_outputs, enc_lengths, _ = model.model.encoder(feats, lengths)
    logits = model.model.ctc(enc_outputs).float()
    tokens, target_ids = model.tokenizer.tokenize(wake_text, replace_punc=True)
    if not target_ids or any(int(value) == 0 for value in target_ids):
        raise RuntimeError(f"invalid target CTC token sequence: {row_id}")
    target = torch.tensor(target_ids, dtype=torch.long, device=logits.device)
    nlogits = logits[0, : enc_lengths[0]]
    if target.numel() > nlogits.size(0):
        raise RuntimeError(f"wake text longer than CTC frames: {row_id}")
    alignment, _ = torchaudio.functional.forced_align(
        nlogits.unsqueeze(0), target.unsqueeze(0), blank=0
    )
    alignment_list = alignment[0].cpu().tolist()
    starts, ends = model.model.ctc.ctc_alignment_to_timestamp(
        alignment_list,
        model.model.encoder.input_preprocessor.subsampling,
        blank_id=0,
    )
    token_spans = [
        {"token": str(token), "start_s": float(start), "end_s": float(end)}
        for token, start, end in zip(tokens, starts, ends, strict=True)
    ]
    if not token_spans:
        raise RuntimeError(f"empty forced alignment: {row_id}")
    duration_s = float(durs[0])
    span_start = max(0.0, min(item["start_s"] for item in token_spans))
    span_end = min(duration_s, max(item["end_s"] for item in token_spans))
    if span_end - span_start < 0.6:
        raise RuntimeError(f"aligned wake span too short: {row_id}")
    groups = [token_spans]
    midpoint = len(token_spans) // 2
    if midpoint > 0 and midpoint < len(token_spans):
        groups = [token_spans[:midpoint], token_spans[midpoint:]]
    segments = []
    for group in groups:
        start = max(0.0, min(item["start_s"] for item in group))
        end = min(duration_s, max(item["end_s"] for item in group))
        if end - start >= 0.6:
            segments.append({"start_s": start, "end_s": end})
    if not segments:
        segments = [{"start_s": span_start, "end_s": span_end}]
    return {
        "row_id": row_id,
        "audio": str(audio_path.resolve()),
        "audio_sha256": sha256_file(audio_path),
        "wake_text": wake_text,
        "wake_text_normalized": normal_text(wake_text),
        "token_count": len(token_spans),
        "duration_s": duration_s,
        "aligned_span_s": [span_start, span_end],
        "aligned_span_duration_s": span_end - span_start,
        "segments": segments,
        "token_spans": token_spans,
        "equal_duration_fallback_used": False,
    }


def write_audio_segment(source: Path, output: Path, start_s: float, end_s: float) -> None:
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.asarray(audio).mean(axis=1)
    start = max(0, int(round(start_s * sample_rate)))
    end = min(len(audio), int(round(end_s * sample_rate)))
    if end <= start:
        raise RuntimeError(f"empty audio segment: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, np.asarray(audio[start:end], dtype=np.float32), sample_rate, subtype="PCM_16")


def make_enrollment_segments(split: str, alignments: dict[str, dict[str, Any]]) -> dict[str, list[Path]]:
    output: dict[str, list[Path]] = {}
    segment_root = P1_ROOT / split / "enrollment_segments"
    for key, alignment in alignments.items():
        speaker = key.split("::", 1)[0]
        source = Path(alignment["audio"])
        paths: list[Path] = []
        for index, segment in enumerate(alignment["segments"]):
            target = segment_root / f"{speaker}_{index}.wav"
            if not target.exists():
                write_audio_segment(source, target, segment["start_s"], segment["end_s"])
            paths.append(target)
        full = segment_root / f"{speaker}_full.wav"
        if not full.exists():
            write_audio_segment(
                source,
                full,
                alignment["aligned_span_s"][0],
                alignment["aligned_span_s"][1],
            )
        paths.append(full)
        output[speaker] = paths
    return output


def make_command_windows(split: str, rows: list[dict[str, Any]]) -> dict[str, list[Path]]:
    root = P1_ROOT / split / "command_windows"
    result: dict[str, list[Path]] = {}
    window_s = 1.6
    for row in rows:
        row_id = str(row["row_id"])
        source = Path(row["command_audio"])
        audio, sample_rate = sf.read(source, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.asarray(audio).mean(axis=1)
        duration = len(audio) / sample_rate if sample_rate else 0.0
        ranges = [(0.0, duration)]
        if duration > window_s:
            if duration <= 2.0 * window_s:
                ranges = [(0.0, duration)]
            else:
                ranges = [(0.0, window_s), (duration - window_s, duration)]
        paths: list[Path] = []
        for index, (start_s, end_s) in enumerate(ranges):
            target = root / f"{row_id}_{index}.wav"
            if not target.exists():
                write_audio_segment(source, target, start_s, end_s)
            paths.append(target)
        result[row_id] = paths
    return result


def load_campplus() -> Any:
    from funasr import AutoModel

    return AutoModel(
        model="iic/speech_campplus_sv_zh-cn_16k-common",
        device="cuda",
        disable_update=True,
        disable_pbar=True,
        log_level="ERROR",
    )


@torch.no_grad()
def embed_paths(model: Any, paths: list[Path], batch_size: int = 32) -> dict[str, np.ndarray]:
    embeddings: dict[str, np.ndarray] = {}
    for batch in chunks(paths, batch_size):
        outputs = model.generate(input=[str(path) for path in batch], disable_pbar=True)
        if not isinstance(outputs, list) or len(outputs) != len(batch):
            raise RuntimeError(f"CAM++ batch output mismatch: {len(batch)}")
        for path, item in zip(batch, outputs, strict=True):
            if not isinstance(item, dict) or "spk_embedding" not in item:
                raise RuntimeError(f"CAM++ missing embedding: {path}")
            tensor = item["spk_embedding"].detach().float().squeeze(0).cpu().numpy()
            norm = float(np.linalg.norm(tensor))
            if norm <= 1e-8:
                raise RuntimeError(f"CAM++ zero embedding: {path}")
            embeddings[str(path.resolve())] = tensor / norm
    return embeddings


def aggregate_prototypes(segment_paths: dict[str, list[Path]], embeddings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    prototypes: dict[str, np.ndarray] = {}
    for speaker, paths in segment_paths.items():
        vectors = [embeddings[str(path.resolve())] for path in paths]
        vector = np.mean(np.stack(vectors, axis=0), axis=0)
        vector = vector / max(float(np.linalg.norm(vector)), 1e-8)
        prototypes[speaker] = vector.astype(np.float32)
    return prototypes


def make_feature_rows(
    rows: list[dict[str, Any]],
    command_windows: dict[str, list[Path]],
    embeddings: dict[str, np.ndarray],
    prototypes: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    speakers = sorted(prototypes)
    result: list[dict[str, Any]] = []
    for row in rows:
        row_id = str(row["row_id"])
        window_paths = command_windows[row_id]
        window_vectors = [embeddings[str(path.resolve())] for path in window_paths]
        all_window_scores = np.asarray(
            [[float(np.dot(vector, prototypes[speaker])) for speaker in speakers] for vector in window_vectors],
            dtype=np.float32,
        )
        mean_scores = all_window_scores.mean(axis=0)
        target_index = speakers.index(str(row["enrollment_speaker_id"]))
        target_score = float(mean_scores[target_index])
        predicted_index = int(np.argmax(mean_scores))
        other_scores = np.delete(mean_scores, target_index)
        wrong_score = float(np.max(other_scores)) if other_scores.size else -1.0
        result.append(
            {
                "row_id": row_id,
                "condition": row["condition"],
                "target_present": bool(row["target_present"]),
                "enrollment_speaker_id": str(row["enrollment_speaker_id"]),
                "command_speaker_id": str(row["command_speaker_id"]),
                "predicted_speaker_id": speakers[predicted_index],
                "target_similarity": target_score,
                "wrong_enrollment_similarity": wrong_score,
                "wrong_enrollment_margin": target_score - wrong_score,
                "window_scores": [float(value) for value in all_window_scores[:, target_index]],
                "window_count": len(window_paths),
                "command_audio_sha256": row["command_audio_sha256"],
                "wake_audio_sha256": row["wake_audio_sha256"],
                "source_speaker_disjoint": str(row["enrollment_speaker_id"]) != str(row["command_speaker_id"])
                if not row["target_present"]
                else str(row["enrollment_speaker_id"]) == str(row["command_speaker_id"]),
            }
        )
    return result


def evaluate(features: list[dict[str, Any]], threshold: float, margin_threshold: float, min_continuity: float) -> dict[str, Any]:
    decisions: list[bool] = []
    for row in features:
        scores = np.asarray(row["window_scores"], dtype=np.float32)
        continuity = float(np.mean(scores >= threshold)) if scores.size else 0.0
        accepted = (
            row["predicted_speaker_id"] == row["enrollment_speaker_id"]
            and float(row["target_similarity"]) >= threshold
            and float(row["wrong_enrollment_margin"]) >= margin_threshold
            and continuity >= min_continuity
        )
        row["target_continuity"] = continuity
        row["gate_accept"] = bool(accepted)
        decisions.append(bool(accepted))
    absent = [not bool(row["target_present"]) for row in features]
    clean = [row["condition"] == "clean_target_only" for row in features]
    complex_rows = [row["condition"] == "complex_target_plus_non_target_sir0" for row in features]
    present = [bool(row["target_present"]) for row in features]
    wrong = [row["condition"] == "target_absent_wrong_enrollment" for row in features]
    absent_indices = [index for index, value in enumerate(absent) if value]
    clean_indices = [index for index, value in enumerate(clean) if value]
    complex_indices = [index for index, value in enumerate(complex_rows) if value]
    present_indices = [index for index, value in enumerate(present) if value]
    wrong_indices = [index for index, value in enumerate(wrong) if value]
    absent_accepts = sum(decisions[index] for index in absent_indices)
    wrong_accepts = sum(decisions[index] for index in wrong_indices)
    clean_accepts = sum(decisions[index] for index in clean_indices)
    complex_accepts = sum(decisions[index] for index in complex_indices)
    identity_correct = sum(
        features[index]["predicted_speaker_id"] == features[index]["enrollment_speaker_id"]
        for index in present_indices
    )
    return {
        "threshold": threshold,
        "margin_threshold": margin_threshold,
        "minimum_continuity": min_continuity,
        "target_absent": {"n": len(absent_indices), "accepts": absent_accepts, "fpr": absent_accepts / max(1, len(absent_indices)), "cp_upper_95": cp_upper(absent_accepts, len(absent_indices))},
        "wrong_enrollment": {"n": len(wrong_indices), "accepts": wrong_accepts, "error_rate": wrong_accepts / max(1, len(wrong_indices)), "cp_upper_95": cp_upper(wrong_accepts, len(wrong_indices))},
        "clean_target_recall": clean_accepts / max(1, len(clean_indices)),
        "complex_target_recall": complex_accepts / max(1, len(complex_indices)),
        "target_identity_accuracy": identity_correct / max(1, len(present_indices)),
        "accepted_count": sum(decisions),
        "rows": len(features),
    }


def bootstrap_metrics(features: list[dict[str, Any]], threshold: float, margin_threshold: float, min_continuity: float) -> dict[str, Any]:
    speakers = sorted({str(row["enrollment_speaker_id"]) for row in features})
    by_speaker = {speaker: [row for row in features if str(row["enrollment_speaker_id"]) == speaker] for speaker in speakers}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    metrics = {"target_absent_fpr": [], "clean_recall": [], "complex_recall": [], "identity_accuracy": []}
    for _ in range(BOOTSTRAP_REPLICATES):
        selected = [row for speaker in rng.choice(speakers, size=len(speakers), replace=True) for row in by_speaker[str(speaker)]]
        summary = evaluate(selected, threshold, margin_threshold, min_continuity)
        metrics["target_absent_fpr"].append(summary["target_absent"]["fpr"])
        metrics["clean_recall"].append(summary["clean_target_recall"])
        metrics["complex_recall"].append(summary["complex_target_recall"])
        metrics["identity_accuracy"].append(summary["target_identity_accuracy"])
    return {
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "cluster_count": len(speakers),
        "ci95": {
            name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            for name, values in metrics.items()
        },
    }


def run_split(split: str, protocol: dict[str, Any], gate: dict[str, Any] | None = None) -> dict[str, Any]:
    rows = load_manifest(split)
    alignments: dict[str, dict[str, Any]] = {}
    process = psutil.Process(os.getpid())
    align_started = time.perf_counter()
    firered = load_firered()
    unique_enrollments: dict[str, tuple[Path, str]] = {}
    for row in rows:
        key = f"{row['enrollment_speaker_id']}::{row['wake_audio']}"
        unique_enrollments[key] = (Path(row["wake_audio"]), str(row["wake_text"]))
    for key, (audio, text) in sorted(unique_enrollments.items()):
        alignments[key] = forced_align_wake(firered, key, audio, text)
    del firered
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    alignment_seconds = time.perf_counter() - align_started
    segment_paths = make_enrollment_segments(split, alignments)
    command_windows = make_command_windows(split, rows)
    all_paths = sorted({path for paths in segment_paths.values() for path in paths} | {path for paths in command_windows.values() for path in paths}, key=str)
    embed_started = time.perf_counter()
    campp = load_campplus()
    embeddings = embed_paths(campp, all_paths, batch_size=32)
    embed_seconds = time.perf_counter() - embed_started
    prototypes = aggregate_prototypes(segment_paths, embeddings)
    feature_rows = make_feature_rows(rows, command_windows, embeddings, prototypes)
    feature_path = P1_ROOT / split / f"{split}_features.jsonl"
    if feature_path.exists():
        raise RuntimeError(f"feature artifact exists: {feature_path}")
    feature_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in feature_rows),
        encoding="utf-8",
        newline="\n",
    )
    alignment_path = P1_ROOT / split / f"{split}_alignment.json"
    write_json(alignment_path, list(alignments.values()))
    base = {
        "split": split,
        "rows": len(rows),
        "unique_enrollment_files": len(unique_enrollments),
        "alignment_count": len(alignments),
        "alignment_seconds": round(alignment_seconds, 6),
        "embedding_path_count": len(all_paths),
        "embedding_seconds": round(embed_seconds, 6),
        "embedding_checkpoint_sha256": CAMPP_CHECKPOINT_SHA256,
        "feature_path": str(feature_path.resolve()),
        "feature_sha256": sha256_file(feature_path),
        "alignment_path": str(alignment_path.resolve()),
        "alignment_sha256": sha256_file(alignment_path),
        "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3),
        "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
        "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
        "dataset_a_accessed": False,
    }
    if split == "dev":
        best: list[dict[str, Any]] = []
        grid = protocol["dev_selection"]["similarity_threshold_grid"]
        margins = protocol["dev_selection"]["margin_threshold_grid"]
        min_continuity = float(protocol["dev_selection"]["minimum_continuity"])
        for threshold in grid:
            for margin in margins:
                summary = evaluate(feature_rows, float(threshold), float(margin), min_continuity)
                summary["eligible"] = bool(
                    summary["target_absent"]["cp_upper_95"] <= 0.01
                    and summary["wrong_enrollment"]["cp_upper_95"] <= 0.01
                    and summary["clean_target_recall"] >= 0.97
                    and summary["complex_target_recall"] >= 0.90
                    and summary["target_identity_accuracy"] >= 0.99
                )
                best.append(summary)
        eligible = [item for item in best if item["eligible"]]
        if eligible:
            selected = sorted(
                eligible,
                key=lambda item: (
                    -item["clean_target_recall"],
                    -item["complex_target_recall"],
                    -item["target_identity_accuracy"],
                    item["threshold"],
                    item["margin_threshold"],
                ),
            )[0]
            gate_status = "DEV_GATE_FROZEN_PASS"
            gate = {
                "protocol_id": "XH-202615-V29-P1-wake-text-aligned-enrollment-v1",
                "status": gate_status,
                "selected": selected,
                "grid_count": len(best),
                "eligible_count": len(eligible),
                "bootstrap": bootstrap_metrics(feature_rows, selected["threshold"], selected["margin_threshold"], selected["minimum_continuity"]),
                "selection_artifact": "dev_only_external_labels; frozen before test",
            }
        else:
            gate_status = "V29_P1_NO_GO"
            selected = sorted(
                best,
                key=lambda item: (
                    item["target_absent"]["cp_upper_95"],
                    -item["clean_target_recall"],
                    -item["complex_target_recall"],
                ),
            )[0]
            gate = {
                "protocol_id": "XH-202615-V29-P1-wake-text-aligned-enrollment-v1",
                "status": gate_status,
                "selected_best_diagnostic_only": selected,
                "grid_count": len(best),
                "eligible_count": 0,
                "bootstrap": None,
                "selection_artifact": "dev_only_external_labels; no test authorized",
            }
        gate_path = P1_ROOT / "dev" / "dev_gate.json"
        write_json(gate_path, gate)
        base["gate"] = gate
        base["decision"] = gate_status
        receipt_path = P1_ROOT / "P1_DEV_RECEIPT.json"
        write_json(receipt_path, base)
        if gate_status == "V29_P1_NO_GO":
            no_go = {
                "artifact_type": "V29_P1_NO_GO",
                "protocol_id": "XH-202615-V29-P1-wake-text-aligned-enrollment-v1",
                "status": "V29_P1_NO_GO",
                "created_at": "2026-08-15T23:00:00+08:00",
                "a_access_count": 0,
                "dataset_a_accessed": False,
                "failed_stage": "P1_external_dev",
                "failed_gates": {
                    "target_absent_fpr_cp_upper_95_le_0_01": selected["target_absent"]["cp_upper_95"] <= 0.01,
                    "wrong_enrollment_cp_upper_95_le_0_01": selected["wrong_enrollment"]["cp_upper_95"] <= 0.01,
                    "clean_target_recall_ge_0_97": selected["clean_target_recall"] >= 0.97,
                    "complex_target_recall_ge_0_90": selected["complex_target_recall"] >= 0.90,
                    "target_identity_accuracy_ge_0_99": selected["target_identity_accuracy"] >= 0.99,
                },
                "best_diagnostic_only": selected,
                "gate_grid_count": len(best),
                "test_evaluation_count": 0,
                "p2_authorized": False,
                "p3_authorized": False,
                "dataset_a_shadow_authorized": False,
                "next_route": "source/license-gated enrollment-conditioned TSE/PSE; no selector tuning on A",
                "artifacts": {
                    "prepare_receipt": str(P1_PREPARE_RECEIPT.resolve()),
                    "prepare_receipt_sha256": sha256_file(P1_PREPARE_RECEIPT),
                    "dev_gate": str(gate_path.resolve()),
                    "dev_gate_sha256": sha256_file(gate_path),
                    "dev_receipt": str(receipt_path.resolve()),
                    "dev_receipt_sha256": sha256_file(receipt_path),
                },
            }
            no_go_path = CAMPAIGN_ROOT / "V29_P1_NO_GO.json"
            write_json(no_go_path, no_go)
            no_go["receipt_sha256"] = sha256_file(no_go_path)
            write_json(no_go_path, no_go)
            print(json.dumps({"status": gate_status, "receipt": str(no_go_path), "sha256": sha256_file(no_go_path)}, ensure_ascii=True))
            return {"decision": gate_status, "gate": gate, "receipt": str(no_go_path)}
        print(json.dumps({"status": gate_status, "gate": str(gate_path), "sha256": sha256_file(gate_path)}, ensure_ascii=True))
        return {"decision": gate_status, "gate": gate, "receipt": str(receipt_path)}

    if gate is None or gate.get("status") != "DEV_GATE_FROZEN_PASS":
        raise RuntimeError("test requires a frozen passing dev gate")
    selected = gate["selected"]
    summary = evaluate(feature_rows, selected["threshold"], selected["margin_threshold"], selected["minimum_continuity"])
    base["gate"] = gate
    base["test_summary"] = summary
    base["bootstrap"] = bootstrap_metrics(feature_rows, selected["threshold"], selected["margin_threshold"], selected["minimum_continuity"])
    base["decision"] = "P1_TEST_EVALUATED"
    eval_path = P1_ROOT / "test" / "test_eval.json"
    write_json(eval_path, base)
    receipt_path = P1_ROOT / "P1_TEST_RECEIPT.json"
    write_json(receipt_path, base)
    print(json.dumps({"status": base["decision"], "receipt": str(receipt_path), "sha256": sha256_file(receipt_path)}, ensure_ascii=True))
    return {"decision": base["decision"], "summary": summary, "receipt": str(receipt_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    protocol = load_protocol()
    if not P1_PREPARE_RECEIPT.is_file():
        raise FileNotFoundError(P1_PREPARE_RECEIPT)
    if args.split == "test":
        gate_path = P1_ROOT / "dev" / "dev_gate.json"
        if not gate_path.is_file():
            raise FileNotFoundError(gate_path)
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate.get("status") != "DEV_GATE_FROZEN_PASS":
            raise RuntimeError("dev gate is not a passing frozen gate; test is not authorized")
    else:
        gate = None
    result = run_split(args.split, protocol, gate)
    print(json.dumps(result, ensure_ascii=True, default=str))


if __name__ == "__main__":
    main()
