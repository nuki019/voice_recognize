"""V30 P0g: gray-band dynamic track identity with ERes2NetV2."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.batched_speaker import FunASRBatchSpeakerScorer
from src.v30_waketrack_p0b_train import build_lazy_mixture
from src.v30_waketrack_p0c_campp_temporal import (
    atomic_json, atomic_npz, atomic_torch, embed_paths_true_batch, git_provenance,
    load_feature_split, read_json, read_jsonl, sha256_file, split_dev_by_speaker,
    utc_now, window_arrays, writer_lock,
)
from src.v30_waketrack_p0d_dev_score_analysis import collect
from src.v30_waketrack_p0f_mossformer_gray_cascade import (
    COMPLEX_CONDITIONS, NEGATIVE_CONDITIONS, POSITIVE_CONDITIONS, GrayDataset,
    GrayPresenceHead, cascade_metrics, head_scores, load_gray_split, load_p0e_model,
    si_sdr, sigmoid, track_paths,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0g_eres2net_dynamic_track.json"


def verify(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0g-ERes2NetV2-dynamic-track-v1":
        raise RuntimeError("unexpected P0g protocol")
    for key in ("dataset_a_audio_access", "dataset_a_label_access", "evaluation_audio_decode", "evaluation_embedding"):
        if int(protocol["boundary"][key]) != 0:
            raise RuntimeError(f"forbidden access: {key}")
    parents = protocol["parents"]
    checks = {
        (REPO_ROOT / parents["p0f_protocol"]).resolve(): parents["p0f_protocol_sha256"],
        Path(parents["p0f_feature_receipt"]): parents["p0f_feature_receipt_sha256"],
        Path(parents["p0f_no_go_receipt"]): parents["p0f_no_go_receipt_sha256"],
        (REPO_ROOT / parents["feature_protocol"]).resolve(): parents["feature_protocol_sha256"],
        Path(parents["p0e_checkpoint"]): parents["p0e_checkpoint_sha256"],
        (REPO_ROOT / parents["recipes"]).resolve(): parents["recipes_sha256"],
        Path(parents["source_manifest"]): parents["source_manifest_sha256"],
        Path(protocol["eres2net"]["checkpoint"]): protocol["eres2net"]["checkpoint_sha256"],
        Path(protocol["eres2net"]["configuration"]): protocol["eres2net"]["configuration_sha256"],
    }
    for path, expected in checks.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"P0g parent mismatch: {path}")
    p0f_protocol = read_json((REPO_ROOT / parents["p0f_protocol"]).resolve())
    feature_protocol = read_json((REPO_ROOT / parents["feature_protocol"]).resolve())
    return protocol, p0f_protocol, feature_protocol


def dynamic_feature_vector(
    original: np.ndarray, full: np.ndarray, windows: np.ndarray, enrollment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    full_cosine = full @ enrollment
    cosine = np.einsum("twd,d->tw", windows, enrollment)
    high = cosine.max(axis=0)
    low = cosine.min(axis=0)
    margin = high - low
    winner = cosine.argmax(axis=0).astype(np.int8)
    adjacent = (high[:-1] + high[1:]) / 2.0
    vector = np.concatenate([
        original[:5], np.sort(full_cosine)[::-1], np.asarray([abs(full_cosine[0] - full_cosine[1])]),
        high, low, margin,
        np.asarray([
            high.max(), np.sort(high)[-2:].mean(), high.mean(), high.std(), high.min(),
            adjacent.max(), np.sort(adjacent)[-2:].mean(), np.mean(high > 0.25),
            np.mean(high > 0.50), np.mean(high > 0.70), margin.mean(), margin.min(),
            margin.max(), margin.std(), np.mean(winner[1:] != winner[:-1]),
            np.mean(winner == int(np.argmax(full_cosine))),
        ]),
    ]).astype(np.float32)
    return vector, winner, {"full_cosine": full_cosine.tolist(), "window_cosine": cosine.tolist(), "winner": winner.tolist()}


def feature_extract(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, p0f_protocol, feature_protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["feature_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    recipes = read_jsonl((REPO_ROOT / protocol["parents"]["recipes"]).resolve())
    recipe_map = {row["recipe_id"]: row for row in recipes if row["split"] in {"train", "dev"}}
    source_rows = read_jsonl(Path(protocol["parents"]["source_manifest"]))
    source_paths = {row["archive_member"]: Path(row["local_path"]) for row in source_rows}
    sample_rate = int(protocol["data"]["sample_rate_hz"])
    window_count = int(protocol["data"]["window_count"])
    dimension = int(protocol["eres2net"]["embedding_dimension"])
    batch_size = int(protocol["eres2net"]["true_batch_size"])
    feature_dir = root / protocol["output"]["feature_dir"]
    feature_dir.mkdir(parents=True, exist_ok=True)
    with writer_lock(root / protocol["output"]["writer_lock"]):
        os.environ["MODELSCOPE_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        scorer = FunASRBatchSpeakerScorer(
            model=protocol["eres2net"]["model_argument"], device=protocol["eres2net"]["device"], batch_input=True,
        )
        for split in ("train", "dev"):
            source = load_gray_split(p0f_protocol, split)
            full_source = load_feature_split(feature_protocol, split)
            full_index_by_recipe = {
                str(recipe_id): index for index, recipe_id in enumerate(full_source["recipe_ids"])
            }
            shard_rows = int(protocol["data"]["feature_shard_rows"])
            for offset in range(0, len(source["presence"]), shard_rows):
                end = min(offset + shard_rows, len(source["presence"]))
                shard = feature_dir / f"{split}_{offset:05d}_{end - 1:05d}.npz"
                if shard.exists():
                    continue
                with tempfile.TemporaryDirectory(prefix="p0g_", dir=root) as temporary_name:
                    temporary = Path(temporary_name)
                    enroll_paths: list[Path] = []
                    full_paths: list[Path] = []
                    window_paths: list[Path] = []
                    track_waves: dict[tuple[int, int], np.ndarray] = {}
                    target_sources: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                    for local, global_index in enumerate(range(offset, end)):
                        recipe_id = str(source["recipe_ids"][global_index])
                        row = recipe_map[recipe_id]
                        enrollment_audio, rate = sf.read(source_paths[row["enrollment_archive_member"]], dtype="float32")
                        if enrollment_audio.ndim == 2:
                            enrollment_audio = enrollment_audio.mean(axis=1)
                        if rate != sample_rate:
                            import librosa
                            enrollment_audio = librosa.resample(enrollment_audio, orig_sr=rate, target_sr=sample_rate)
                        enrollment_audio = np.pad(enrollment_audio[: 2 * sample_rate], (0, max(0, 2 * sample_rate - len(enrollment_audio))))
                        enrollment_path = temporary / f"r{local:03d}_enroll.wav"
                        sf.write(enrollment_path, enrollment_audio, sample_rate, subtype="PCM_16")
                        enroll_paths.append(enrollment_path)
                        _mixture, target, other, _present = build_lazy_mixture(
                            row, source_paths, sample_rate, float(protocol["data"]["source_segment_seconds"]),
                            float(protocol["data"]["mixture_seconds"]),
                        )
                        target_sources[local] = (target, other)
                        for track in range(2):
                            path = track_paths(
                                Path(p0f_protocol["output"]["root"]), split,
                                int(full_index_by_recipe[recipe_id]), recipe_id,
                            )[track]
                            waveform, track_rate = sf.read(path, dtype="float32")
                            if track_rate != sample_rate:
                                raise RuntimeError("P0f track sample-rate mismatch")
                            track_waves[(local, track)] = waveform
                            full_paths.append(path)
                            windows, *_ = window_arrays(
                                waveform, waveform, np.zeros_like(waveform), sample_rate,
                                float(protocol["data"]["window_seconds"]), float(protocol["data"]["hop_seconds"]),
                            )
                            for window_index, value in enumerate(windows):
                                path_window = temporary / f"r{local:03d}_t{track}_w{window_index}.wav"
                                sf.write(path_window, value, sample_rate, subtype="PCM_16")
                                window_paths.append(path_window)

                    def embed_group(paths: list[Path]) -> dict[str, np.ndarray]:
                        result: dict[str, np.ndarray] = {}
                        for start in range(0, len(paths), batch_size):
                            current = paths[start: start + batch_size]
                            result.update(embed_paths_true_batch(scorer, current, batch_size))
                        return result

                    embedded = {}
                    for group in (enroll_paths, full_paths, window_paths):
                        embedded.update(embed_group(group))
                    rows = end - offset
                    enrollment = np.stack([embedded[str(path.resolve())] for path in enroll_paths])
                    full = np.zeros((rows, 2, dimension), dtype=np.float32)
                    windows = np.zeros((rows, 2, window_count, dimension), dtype=np.float32)
                    for local in range(rows):
                        for track in range(2):
                            full_path = full_paths[local * 2 + track]
                            full[local, track] = embedded[str(full_path.resolve())]
                            for window_index in range(window_count):
                                window_path = temporary / f"r{local:03d}_t{track}_w{window_index}.wav"
                                windows[local, track, window_index] = embedded[str(window_path.resolve())]
                    features = []
                    correct_counts = []
                    valid_counts = []
                    details = []
                    window_samples = int(float(protocol["data"]["window_seconds"]) * sample_rate)
                    hop_samples = int(float(protocol["data"]["hop_seconds"]) * sample_rate)
                    for local, global_index in enumerate(range(offset, end)):
                        vector, winner, detail = dynamic_feature_vector(
                            source["features"][global_index], full[local], windows[local], enrollment[local],
                        )
                        correct = valid = 0
                        if source["presence"][global_index] > 0.5:
                            target, other = target_sources[local]
                            for window_index in range(window_count):
                                start = window_index * hop_samples
                                stop = start + window_samples
                                reference = target[start:stop]
                                if np.sqrt(np.mean(reference * reference) + 1e-12) < 0.005:
                                    continue
                                other_ref = other[start:stop]
                                if np.sqrt(np.mean(other_ref * other_ref) + 1e-12) < 0.005:
                                    quality = [
                                        si_sdr(track_waves[(local, track)][start:stop], reference)
                                        for track in range(2)
                                    ]
                                else:
                                    quality = [
                                        si_sdr(track_waves[(local, track)][start:stop], reference)
                                        - si_sdr(track_waves[(local, track)][start:stop], other_ref)
                                        for track in range(2)
                                    ]
                                oracle = int(np.argmax(quality))
                                correct += int(int(winner[window_index]) == oracle)
                                valid += 1
                        features.append(vector)
                        correct_counts.append(correct)
                        valid_counts.append(valid)
                        details.append(json.dumps(detail, separators=(",", ":")))
                    atomic_npz(
                        shard, recipe_ids=source["recipe_ids"][offset:end], conditions=source["conditions"][offset:end],
                        enrolled_speaker_ids=source["enrolled_speaker_ids"][offset:end],
                        presence=source["presence"][offset:end].astype(np.float32),
                        p0e_probability=source["p0e_probability"][offset:end].astype(np.float32),
                        features=np.stack(features).astype(np.float32),
                        dynamic_correct=np.asarray(correct_counts, dtype=np.int16),
                        dynamic_valid=np.asarray(valid_counts, dtype=np.int16), detail_json=np.asarray(details),
                    )
                print(f"P0g ERes2Net features {split} {end}/{len(source['presence'])}", flush=True)
        shards = sorted(feature_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0G_ERES_DYNAMIC_FEATURE_RECEIPT",
            "created_at": utc_now(), "status": "V30_P0G_ERES_DYNAMIC_FEATURES_COMPLETE",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "rows": sum(len(load_gray_split(protocol, split)["presence"]) for split in ("train", "dev")),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576,
            "git": git_provenance(), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def dynamic_metrics(
    full: dict[str, np.ndarray], gray: dict[str, np.ndarray], scores: np.ndarray,
    full_mask: np.ndarray, gray_mask: np.ndarray, high: float, threshold: float | None,
) -> tuple[dict[str, Any], float]:
    placeholder = dict(gray)
    placeholder["selected_correct"] = np.ones(len(gray["presence"]), dtype=np.int8)
    metrics, threshold_value = cascade_metrics(full, placeholder, scores, full_mask, gray_mask, high, threshold)
    accepted = gray_mask & (gray["presence"] > 0.5) & (scores >= threshold_value) & (gray["dynamic_valid"] > 0)
    valid = int(np.sum(gray["dynamic_valid"][accepted]))
    correct = int(np.sum(gray["dynamic_correct"][accepted]))
    metrics.pop("gray_selected_track_attribution", None)
    metrics["dynamic_window_attribution"] = correct / valid if valid else 0.0
    metrics["dynamic_window_correct"] = correct
    metrics["dynamic_window_valid"] = valid
    return metrics, threshold_value


def train(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, _p0f_protocol, feature_protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    feature_receipt = root / protocol["output"]["feature_receipt"]
    if not feature_receipt.is_file():
        raise RuntimeError("P0g features missing")
    training_root = root / protocol["output"]["training_dir"]
    receipt_path = training_root / protocol["output"]["training_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    training_root.mkdir(parents=True, exist_ok=True)
    train_gray = load_gray_split(protocol, "train")
    dev_gray = load_gray_split(protocol, "dev")
    mean = train_gray["features"].mean(axis=0).astype(np.float32)
    std = np.maximum(train_gray["features"].std(axis=0).astype(np.float32), 1e-4)
    train_features = (train_gray["features"] - mean) / std
    dev_features = (dev_gray["features"] - mean) / std
    seed = int(protocol["head"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_dev = load_feature_split(feature_protocol, "dev")
    p0e = load_p0e_model(protocol, feature_protocol, device)
    original = collect(p0e, full_dev, device)
    del p0e; torch.cuda.empty_cache()
    full_dev = dict(full_dev); full_dev["p0e_probability"] = sigmoid(original["presence_logit"])
    _cal, _hold, partition = split_dev_by_speaker(
        full_dev, int(protocol["dev_partition"]["seed"]), int(protocol["dev_partition"]["calibration_speakers"]),
    )
    cal_speakers = set(partition["calibration_speakers"]); hold_speakers = set(partition["holdout_speakers"])
    full_ids = full_dev["enrolled_speaker_ids"].astype(str); gray_ids = dev_gray["enrolled_speaker_ids"].astype(str)
    full_cal = np.isin(full_ids, list(cal_speakers)); full_hold = np.isin(full_ids, list(hold_speakers))
    gray_cal = np.isin(gray_ids, list(cal_speakers)); gray_hold = np.isin(gray_ids, list(hold_speakers))
    model = GrayPresenceHead(
        train_features.shape[1], int(protocol["head"]["hidden_dimension"]), float(protocol["head"]["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(protocol["head"]["learning_rate"]), weight_decay=float(protocol["head"]["weight_decay"]))
    loader = DataLoader(GrayDataset(train_features, train_gray["presence"]), batch_size=int(protocol["head"]["batch_size"]), shuffle=True, generator=torch.Generator().manual_seed(seed))
    best_key = (-math.inf, -math.inf, -math.inf, -math.inf); history = []; best_epoch = 0
    started = time.perf_counter()
    with writer_lock(root / protocol["output"]["writer_lock"]):
        for epoch in range(1, int(protocol["head"]["epochs"]) + 1):
            model.train(); losses = []
            for features, labels in loader:
                features = features.to(device); labels = labels.to(device); optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(
                    model(features), labels, pos_weight=torch.tensor(float(protocol["head"]["positive_weight"]), device=device),
                )
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step(); losses.append(float(loss.item()))
            scores = head_scores(model, dev_features, device)
            metrics, threshold = dynamic_metrics(full_dev, dev_gray, scores, full_cal, gray_cal, float(protocol["cascade"]["high_probability"]), None)
            key = (min(metrics["clean_target_recall"], metrics["complex_target_recall"]), metrics["overall_present_recall"], metrics["dynamic_window_attribution"], -float(np.mean(losses)))
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "selection_key": list(key), "calibration": metrics})
            if key > best_key:
                best_key = key; best_epoch = epoch
                atomic_torch(training_root / "best.pt", {"model": model.state_dict(), "epoch": epoch, "threshold_logit": threshold, "mean": mean, "std": std})
            if epoch % 5 == 0:
                print(f"P0g epoch {epoch} clean={metrics['clean_target_recall']:.4f} complex={metrics['complex_target_recall']:.4f} attr={metrics['dynamic_window_attribution']:.4f}", flush=True)
        selected = torch.load(training_root / "best.pt", map_location=device, weights_only=False); model.load_state_dict(selected["model"])
        scores = head_scores(model, dev_features, device)
        cal_metrics, _ = dynamic_metrics(full_dev, dev_gray, scores, full_cal, gray_cal, float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]))
        hold_metrics, _ = dynamic_metrics(full_dev, dev_gray, scores, full_hold, gray_hold, float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]))
        gate = protocol["dev_gate"]
        checks = {
            "target_absent_cp_upper": hold_metrics["by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
            "wrong_enrollment_cp_upper": hold_metrics["by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
            "clean_target_recall": hold_metrics["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
            "complex_target_recall": hold_metrics["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
            "overall_present_recall": hold_metrics["overall_present_recall"] >= float(gate["overall_present_recall_ge"]),
            "dynamic_window_attribution": hold_metrics["dynamic_window_attribution"] >= float(gate["dynamic_window_attribution_ge"]),
            "trigger_rate": read_json(Path(protocol["parents"]["p0f_feature_receipt"]))["trigger"]["dev"]["rate"] <= float(gate["trigger_rate_le"]),
        }
        passed = all(checks.values())
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0G_ERES_DYNAMIC_DEV_RECEIPT", "created_at": utc_now(),
            "status": "V30_P0G_ERES_DYNAMIC_DEV_PASS" if passed else "V30_P0G_ERES_DYNAMIC_DEV_NO_GO",
            "decision": "GO_FREEZE_ONE_TIME_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()), "feature_receipt_sha256": sha256_file(feature_receipt),
            "selected_checkpoint": {"path": str(training_root / "best.pt"), "sha256": sha256_file(training_root / "best.pt")},
            "best_epoch": best_epoch, "threshold_logit": float(selected["threshold_logit"]),
            "dev_partition": partition, "dev_metrics": {"calibration": cal_metrics, "holdout": hold_metrics},
            "gate_checks": checks, "history": history, "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576, "git": git_provenance(),
            "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0, "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "train"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    result = feature_extract(args.protocol) if args.stage == "features" else train(args.protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
