"""V30 P0h: identity-score raw MossFormer2 chunks before track stitching."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import tempfile
import time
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
    utc_now, writer_lock,
)
from src.v30_waketrack_p0d_dev_score_analysis import collect
from src.v30_waketrack_p0f_mossformer_gray_cascade import (
    GrayDataset, GrayPresenceHead, head_scores, load_gray_split, load_p0e_model,
    si_sdr, sigmoid,
)
from src.v30_waketrack_p0g_eres2net_dynamic_track import dynamic_metrics


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0h_raw_chunk_identity.json"


def verify(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = read_json(path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0h-raw-chunk-identity-v1":
        raise RuntimeError("unexpected P0h protocol")
    for key in ("dataset_a_audio_access", "dataset_a_label_access", "evaluation_audio_decode", "evaluation_embedding"):
        if int(protocol["boundary"][key]) != 0:
            raise RuntimeError(f"forbidden access: {key}")
    parents = protocol["parents"]
    checks = {
        (REPO_ROOT / parents["p0g_protocol"]).resolve(): parents["p0g_protocol_sha256"],
        Path(parents["p0g_feature_receipt"]): parents["p0g_feature_receipt_sha256"],
        Path(parents["p0g_no_go_receipt"]): parents["p0g_no_go_receipt_sha256"],
        (REPO_ROOT / parents["p0f_protocol"]).resolve(): parents["p0f_protocol_sha256"],
        (REPO_ROOT / parents["feature_protocol"]).resolve(): parents["feature_protocol_sha256"],
        Path(parents["p0e_checkpoint"]): parents["p0e_checkpoint_sha256"],
        (REPO_ROOT / parents["recipes"]).resolve(): parents["recipes_sha256"],
        Path(parents["source_manifest"]): parents["source_manifest_sha256"],
        Path(protocol["models"]["mossformer_checkpoint"]): protocol["models"]["mossformer_checkpoint_sha256"],
        Path(protocol["models"]["eres_checkpoint"]): protocol["models"]["eres_checkpoint_sha256"],
    }
    for candidate, expected in checks.items():
        if not candidate.is_file() or sha256_file(candidate) != expected:
            raise RuntimeError(f"P0h parent mismatch: {candidate}")
    p0f = read_json((REPO_ROOT / parents["p0f_protocol"]).resolve())
    feature = read_json((REPO_ROOT / parents["feature_protocol"]).resolve())
    return protocol, p0f, feature


def chunk_features(original: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scores is [chunks, tracks]; every chunk is independently permutation invariant."""
    high = scores.max(axis=1)
    low = scores.min(axis=1)
    margin = high - low
    winner = scores.argmax(axis=1).astype(np.int8)
    vector = np.concatenate([
        original[:5], high, low, margin,
        np.asarray([
            high.max(), high.mean(), high.std(), high.min(), margin.mean(), margin.min(), margin.max(),
            np.mean(winner[1:] != winner[:-1]),
        ]),
    ]).astype(np.float32)
    return vector, winner


def load_separator_model(runtime: Path) -> Any:
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["MODELSCOPE_OFFLINE"] = "1"
    previous = Path.cwd(); os.chdir(runtime)
    try:
        from clearvoice import ClearVoice
        wrapper = ClearVoice("speech_separation", ["MossFormer2_SS_16K"])
    finally:
        os.chdir(previous)
    return wrapper, wrapper.models[0].model.eval()


def normalize_raw(outputs: list[torch.Tensor]) -> np.ndarray:
    tracks = np.stack([value.detach().cpu().numpy() for value in outputs], axis=1).astype(np.float32)
    rms = np.sqrt(np.mean(tracks * tracks, axis=2, keepdims=True) + 1e-12)
    tracks *= 0.05 / rms
    peak = np.max(np.abs(tracks), axis=2, keepdims=True)
    tracks *= np.minimum(1.0, 0.98 / np.maximum(peak, 1e-8))
    return tracks


def extract(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve(); protocol, p0f, _feature = verify(protocol_path)
    root = Path(protocol["output"]["root"]); receipt_path = root / protocol["output"]["feature_receipt"]
    if receipt_path.exists(): return read_json(receipt_path)
    root.mkdir(parents=True, exist_ok=True); torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
    recipes = {row["recipe_id"]: row for row in read_jsonl((REPO_ROOT / protocol["parents"]["recipes"]).resolve())}
    source_paths = {row["archive_member"]: Path(row["local_path"]) for row in read_jsonl(Path(protocol["parents"]["source_manifest"]))}
    sample_rate = int(protocol["data"]["sample_rate_hz"]); starts = list(map(int, protocol["data"]["chunk_start_samples"]))
    chunk_samples = int(float(protocol["data"]["chunk_seconds"]) * sample_rate)
    feature_dir = root / protocol["output"]["feature_dir"]; feature_dir.mkdir(parents=True, exist_ok=True)
    with writer_lock(root / protocol["output"]["writer_lock"]):
        wrapper, separation_model = load_separator_model(Path(protocol["models"]["clearvoice_runtime"]))
        eres = FunASRBatchSpeakerScorer(model=protocol["models"]["eres_model_argument"], device="cuda", batch_input=True)
        for split in ("train", "dev"):
            source = load_gray_split(p0f, split); shard_rows = int(protocol["data"]["feature_shard_rows"])
            for offset in range(0, len(source["presence"]), shard_rows):
                end = min(offset + shard_rows, len(source["presence"])); shard = feature_dir / f"{split}_{offset:05d}_{end - 1:05d}.npz"
                if shard.exists(): continue
                mixtures = []; targets = []; others = []; enrollments = []
                for index in range(offset, end):
                    row = recipes[str(source["recipe_ids"][index])]
                    mixture, target, other, _present = build_lazy_mixture(
                        row, source_paths, sample_rate, float(protocol["data"]["source_segment_seconds"]),
                        float(protocol["data"]["mixture_seconds"]),
                    )
                    mixtures.append(mixture); targets.append(target); others.append(other)
                    audio, rate = sf.read(source_paths[row["enrollment_archive_member"]], dtype="float32")
                    if audio.ndim == 2: audio = audio.mean(axis=1)
                    if rate != sample_rate:
                        import librosa
                        audio = librosa.resample(audio, orig_sr=rate, target_sr=sample_rate)
                    enrollments.append(np.pad(audio[:chunk_samples], (0, max(0, chunk_samples - len(audio)))))
                chunks = np.stack([mixture[start:start + chunk_samples] for mixture in mixtures for start in starts]).astype(np.float32)
                separated = []
                separation_batch = int(protocol["models"]["separation_true_batch"])
                for batch_start in range(0, len(chunks), separation_batch):
                    tensor = torch.from_numpy(chunks[batch_start:batch_start + separation_batch]).cuda()
                    with torch.inference_mode(): outputs = separation_model(tensor)
                    separated.append(normalize_raw(outputs))
                separated_array = np.concatenate(separated, axis=0)
                with tempfile.TemporaryDirectory(prefix="p0h_", dir=root) as temporary_name:
                    temporary = Path(temporary_name); enrollment_paths = []; track_audio_paths = []
                    for local, audio in enumerate(enrollments):
                        path = temporary / f"r{local:03d}_enroll.wav"; sf.write(path, audio, sample_rate, subtype="PCM_16"); enrollment_paths.append(path)
                    for chunk_index in range(len(chunks)):
                        for track in range(2):
                            path = temporary / f"c{chunk_index:04d}_t{track}.wav"
                            sf.write(path, separated_array[chunk_index, track], sample_rate, subtype="PCM_16"); track_audio_paths.append(path)
                    def embed(paths: list[Path]) -> dict[str, np.ndarray]:
                        result = {}; batch = int(protocol["models"]["eres_true_batch"])
                        for start in range(0, len(paths), batch):
                            current = paths[start:start + batch]; result.update(embed_paths_true_batch(eres, current, batch))
                        return result
                    embeddings = embed(enrollment_paths); embeddings.update(embed(track_audio_paths))
                    features = []; correct_counts = []; valid_counts = []; detail = []
                    for local, global_index in enumerate(range(offset, end)):
                        enrollment = embeddings[str(enrollment_paths[local].resolve())]
                        cosine = np.zeros((len(starts), 2), dtype=np.float32); correct = valid = 0
                        for chunk_position, start in enumerate(starts):
                            chunk_index = local * len(starts) + chunk_position
                            for track in range(2):
                                path = temporary / f"c{chunk_index:04d}_t{track}.wav"
                                cosine[chunk_position, track] = embeddings[str(path.resolve())] @ enrollment
                            target = targets[local][start:start + chunk_samples]; other = others[local][start:start + chunk_samples]
                            if source["presence"][global_index] > 0.5 and np.sqrt(np.mean(target * target) + 1e-12) >= 0.005:
                                if np.sqrt(np.mean(other * other) + 1e-12) < 0.005:
                                    quality = [si_sdr(separated_array[chunk_index, track], target) for track in range(2)]
                                else:
                                    quality = [si_sdr(separated_array[chunk_index, track], target) - si_sdr(separated_array[chunk_index, track], other) for track in range(2)]
                                correct += int(int(np.argmax(cosine[chunk_position])) == int(np.argmax(quality))); valid += 1
                        vector, winner = chunk_features(source["features"][global_index], cosine)
                        features.append(vector); correct_counts.append(correct); valid_counts.append(valid)
                        detail.append(json.dumps({"cosine": cosine.tolist(), "winner": winner.tolist()}, separators=(",", ":")))
                    atomic_npz(
                        shard, recipe_ids=source["recipe_ids"][offset:end], conditions=source["conditions"][offset:end],
                        enrolled_speaker_ids=source["enrolled_speaker_ids"][offset:end], presence=source["presence"][offset:end].astype(np.float32),
                        p0e_probability=source["p0e_probability"][offset:end].astype(np.float32), features=np.stack(features).astype(np.float32),
                        dynamic_correct=np.asarray(correct_counts, dtype=np.int16), dynamic_valid=np.asarray(valid_counts, dtype=np.int16),
                        detail_json=np.asarray(detail),
                    )
                print(f"P0h raw-chunk features {split} {end}/{len(source['presence'])}", flush=True)
        del separation_model, wrapper, eres; gc.collect(); torch.cuda.empty_cache()
        shards = sorted(feature_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0H_RAW_CHUNK_FEATURE_RECEIPT", "created_at": utc_now(),
            "status": "V30_P0H_RAW_CHUNK_FEATURES_COMPLETE", "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256_file(protocol_path), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "rows": sum(len(load_gray_split(protocol, split)["presence"]) for split in ("train", "dev")),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": time.perf_counter() - started, "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576, "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576,
            "git": git_provenance(), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True); return receipt


def train(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve(); protocol, _p0f, feature_protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"]); feature_receipt = root / protocol["output"]["feature_receipt"]
    if not feature_receipt.is_file(): raise RuntimeError("P0h features missing")
    training_root = root / protocol["output"]["training_dir"]; receipt_path = training_root / protocol["output"]["training_receipt"]
    if receipt_path.exists(): return read_json(receipt_path)
    training_root.mkdir(parents=True, exist_ok=True); train_gray = load_gray_split(protocol, "train"); dev_gray = load_gray_split(protocol, "dev")
    mean = train_gray["features"].mean(0).astype(np.float32); std = np.maximum(train_gray["features"].std(0).astype(np.float32), 1e-4)
    x_train = (train_gray["features"] - mean) / std; x_dev = (dev_gray["features"] - mean) / std
    seed = int(protocol["head"]["seed"]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda"); full_dev = load_feature_split(feature_protocol, "dev"); p0e = load_p0e_model(protocol, feature_protocol, device)
    original = collect(p0e, full_dev, device); del p0e; torch.cuda.empty_cache(); full_dev = dict(full_dev); full_dev["p0e_probability"] = sigmoid(original["presence_logit"])
    _a, _b, partition = split_dev_by_speaker(full_dev, int(protocol["dev_partition"]["seed"]), int(protocol["dev_partition"]["calibration_speakers"]))
    cal = set(partition["calibration_speakers"]); hold = set(partition["holdout_speakers"])
    full_ids = full_dev["enrolled_speaker_ids"].astype(str); gray_ids = dev_gray["enrolled_speaker_ids"].astype(str)
    fcal = np.isin(full_ids, list(cal)); fhold = np.isin(full_ids, list(hold)); gcal = np.isin(gray_ids, list(cal)); ghold = np.isin(gray_ids, list(hold))
    model = GrayPresenceHead(x_train.shape[1], int(protocol["head"]["hidden_dimension"]), float(protocol["head"]["dropout"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(protocol["head"]["learning_rate"]), weight_decay=float(protocol["head"]["weight_decay"]))
    loader = DataLoader(GrayDataset(x_train, train_gray["presence"]), batch_size=int(protocol["head"]["batch_size"]), shuffle=True, generator=torch.Generator().manual_seed(seed))
    best = (-math.inf, -math.inf, -math.inf, -math.inf); best_epoch = 0; history = []; started = time.perf_counter()
    with writer_lock(root / protocol["output"]["writer_lock"]):
        for epoch in range(1, int(protocol["head"]["epochs"]) + 1):
            model.train(); losses = []
            for features, labels in loader:
                features = features.to(device); labels = labels.to(device); optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(features), labels, pos_weight=torch.tensor(float(protocol["head"]["positive_weight"]), device=device))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step(); losses.append(float(loss.item()))
            scores = head_scores(model, x_dev, device); metrics, threshold = dynamic_metrics(full_dev, dev_gray, scores, fcal, gcal, float(protocol["cascade"]["high_probability"]), None)
            key = (min(metrics["clean_target_recall"], metrics["complex_target_recall"]), metrics["overall_present_recall"], metrics["dynamic_window_attribution"], -float(np.mean(losses)))
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "selection_key": list(key), "calibration": metrics})
            if key > best:
                best = key; best_epoch = epoch; atomic_torch(training_root / "best.pt", {"model": model.state_dict(), "epoch": epoch, "threshold_logit": threshold, "mean": mean, "std": std})
            if epoch % 5 == 0: print(f"P0h epoch {epoch} clean={metrics['clean_target_recall']:.4f} complex={metrics['complex_target_recall']:.4f} attr={metrics['dynamic_window_attribution']:.4f}", flush=True)
        selected = torch.load(training_root / "best.pt", map_location=device, weights_only=False); model.load_state_dict(selected["model"]); scores = head_scores(model, x_dev, device)
        cal_metrics, _ = dynamic_metrics(full_dev, dev_gray, scores, fcal, gcal, float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]))
        hold_metrics, _ = dynamic_metrics(full_dev, dev_gray, scores, fhold, ghold, float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]))
        gate = protocol["dev_gate"]; trigger = read_json(Path(protocol["parents"]["p0g_feature_receipt"]))
        # P0g and P0h use exactly the P0f gray rows; the frozen P0f receipt owns the trigger rate.
        p0f_receipt = read_json(Path(read_json((REPO_ROOT / protocol["parents"]["p0f_protocol"]).resolve())["output"]["root"]) / "V30_P0F_GRAY_FEATURE_RECEIPT.json")
        checks = {
            "target_absent_cp_upper": hold_metrics["by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
            "wrong_enrollment_cp_upper": hold_metrics["by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
            "clean_target_recall": hold_metrics["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
            "complex_target_recall": hold_metrics["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
            "overall_present_recall": hold_metrics["overall_present_recall"] >= float(gate["overall_present_recall_ge"]),
            "dynamic_chunk_attribution": hold_metrics["dynamic_window_attribution"] >= float(gate["dynamic_chunk_attribution_ge"]),
            "trigger_rate": p0f_receipt["trigger"]["dev"]["rate"] <= float(gate["trigger_rate_le"]),
        }
        passed = all(checks.values()); receipt = {
            "schema_version": 1, "artifact_type": "V30_P0H_RAW_CHUNK_DEV_RECEIPT", "created_at": utc_now(),
            "status": "V30_P0H_RAW_CHUNK_DEV_PASS" if passed else "V30_P0H_RAW_CHUNK_DEV_NO_GO",
            "decision": "GO_FREEZE_ONE_TIME_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "feature_receipt_sha256": sha256_file(feature_receipt), "selected_checkpoint": {"path": str(training_root / "best.pt"), "sha256": sha256_file(training_root / "best.pt")},
            "best_epoch": best_epoch, "threshold_logit": float(selected["threshold_logit"]), "dev_partition": partition,
            "dev_metrics": {"calibration": cal_metrics, "holdout": hold_metrics}, "gate_checks": checks, "history": history,
            "runtime_seconds": time.perf_counter() - started, "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576, "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576,
            "git": git_provenance(), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0, "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True); return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("stage", choices=("features", "train")); parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL); args = parser.parse_args()
    result = extract(args.protocol) if args.stage == "features" else train(args.protocol); print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
