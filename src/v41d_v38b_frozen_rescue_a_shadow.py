"""V41d: apply the pre-A frozen V38b rescue gate to Dataset A once.

This is intentionally isolated from the formal V5 entrypoint.  The V38b rule,
Qwen examples, speaker backbones, and thresholds are immutable.  Dataset A
labels are not read until all 1,838 predictions have been sealed.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import psutil
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v41d_v38b_frozen_rescue_a_shadow.json"
PROTOCOL_ID = "XH-202615-V41d-V38b-frozen-rescue-A-shadow-v1"
FORBIDDEN = {"split", "reference", "reference_text", "label", "cer", "pos", "neg"}


class V41dFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise V41dFailure(f"missing {label}: {path}")
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise V41dFailure(f"{label} hash mismatch: {actual}")


def atomic_json_new(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)
    return sha256_file(path)


@contextmanager
def writer_lock(path: Path, stage: str) -> Iterable[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "stage": stage, "created_at": utc_now()}))
    except FileExistsError as exc:
        raise V41dFailure(f"active writer lock: {path}") from exc
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "created_at", "git_commit", "git_dirty", "stage", "seed", "data_split", "features",
        "thresholds_or_regularization", "model_hashes", "CER", "RR", "statistical_test",
        "runtime_seconds", "peak_vram_allocated_mb", "peak_rss_mb", "decision",
        "dataset_a_audio_access", "dataset_a_label_access", "protocol_sha256", "runner_sha256",
    ]
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False).stdout.strip()

    status = run("git", "status", "--porcelain")
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "branch", "--show-current"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
    }


def load_protocol(path: Path) -> dict[str, Any]:
    value = read_json(path.resolve())
    if value.get("protocol_id") != PROTOCOL_ID:
        raise V41dFailure("unexpected V41d protocol id")
    return value


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["output"]["root"])


def receipt_base(cfg: dict[str, Any], protocol_path: Path) -> dict[str, Any]:
    for relative, expected in cfg["protected_files"].items():
        require_hash(resolve(relative), expected, f"protected file {relative}")
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protected_files": cfg["protected_files"],
        "formal_default_modified": False,
        "git": git_state(),
    }


def verify(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    frozen = cfg["frozen_v38b"]
    for path_key, hash_key, label in [
        ("protocol", "protocol_sha256", "V38b protocol"),
        ("runner", "runner_sha256", "V38b runner"),
        ("freeze_receipt", "freeze_receipt_sha256", "V38b freeze receipt"),
        ("external_test_receipt", "external_test_receipt_sha256", "V38b external test receipt"),
    ]:
        require_hash(resolve(frozen[path_key]), frozen[hash_key], label)
    external = read_json(resolve(frozen["external_test_receipt"]))
    if external.get("status") != frozen["external_status"] or external.get("decision") != frozen["external_decision"]:
        raise V41dFailure("V38b external authorization drift")
    if external.get("frozen_rule") != frozen["rule"] or not all(external.get("gate_checks", {}).values()):
        raise V41dFailure("V38b immutable rule or external gates drift")
    inputs = cfg["inputs"]
    for path_key, hash_key, label in [
        ("v41c_prepare_receipt", "v41c_prepare_receipt_sha256", "V41c prepare receipt"),
        ("rejected_neutral_manifest", "rejected_neutral_manifest_sha256", "rejected neutral manifest"),
        ("full_neutral_candidates", "full_neutral_candidates_sha256", "full neutral candidates"),
        ("v5_neutral", "v5_neutral_sha256", "V5 neutral predictions"),
    ]:
        require_hash(resolve(inputs[path_key]), inputs[hash_key], label)
    models = cfg["models"]
    for key in ("campp", "eres2netv2"):
        require_hash(resolve(models[key]["checkpoint"]), models[key]["checkpoint_sha256"], f"{key} checkpoint")
    require_hash(resolve(models["campp_cohort"]["array"]), models["campp_cohort"]["array_sha256"], "CAM++ cohort")
    require_hash(resolve(models["campp_cohort"]["manifest"]), models["campp_cohort"]["manifest_sha256"], "CAM++ cohort manifest")
    qwen = models["qwen"]
    require_hash(resolve(qwen["local_dir"]) / qwen["weight_file"], qwen["weight_sha256"], "Qwen weight")
    require_hash(resolve(qwen["calibration_examples"]), qwen["calibration_examples_sha256"], "Qwen examples")
    rejected = read_jsonl(resolve(inputs["rejected_neutral_manifest"]))
    candidates = read_jsonl(resolve(inputs["full_neutral_candidates"]))
    if len(rejected) != int(inputs["expected_v5_rejected_rows"]) or len(candidates) != int(inputs["expected_rows"]):
        raise V41dFailure("V41d input row-count drift")
    if len({str(row["row_id"]) for row in rejected}) != len(rejected):
        raise V41dFailure("duplicate rejected row id")
    hits = sorted({key for row in rejected for key in row if key in FORBIDDEN})
    if hits:
        raise V41dFailure(f"forbidden neutral fields: {hits}")
    return {
        "schema_version": 1,
        "artifact_type": "V41D_PROTOCOL_VERIFY_RECEIPT",
        "status": "V41D_PROTOCOL_VERIFIED",
        "rows": len(candidates),
        "v5_rejected_rows": len(rejected),
        "neutral_forbidden_field_hits": hits,
        "evaluation_key_read": False,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }


def window_starts(samples: int, window: int, hop: int) -> list[int]:
    if samples <= window:
        return [0]
    starts = list(range(0, samples - window + 1, hop))
    final = samples - window
    if starts[-1] != final:
        starts.append(final)
    return starts


def prepare(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "PREPARE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    verified = verify(protocol_path)
    rows = read_jsonl(resolve(cfg["inputs"]["rejected_neutral_manifest"]))
    sample_rate = int(cfg["windowing"]["sample_rate_hz"])
    window = int(round(float(cfg["windowing"]["window_seconds"]) * sample_rate))
    hop = int(round(float(cfg["windowing"]["hop_seconds"]) * sample_rate))
    inference: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with writer_lock(root / cfg["output"]["writer_lock"], "prepare"):
        for index, row in enumerate(rows):
            case_id = str(row["row_id"])
            wake_path = Path(str(row["wake_audio"]))
            command_path = Path(str(row["command_audio"]))
            require_hash(wake_path, row["wake_audio_sha256"], f"wake audio {case_id}")
            require_hash(command_path, row["command_audio_sha256"], f"command audio {case_id}")
            waveform, observed_rate = sf.read(command_path, dtype="float32", always_2d=False)
            if observed_rate != sample_rate:
                raise V41dFailure(f"sample-rate drift for {case_id}: {observed_rate}")
            waveform = np.asarray(waveform, dtype=np.float32)
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=1)
            waveform = waveform.reshape(-1)
            starts = window_starts(len(waveform), window, hop)
            directory = root / "audio" / "windows" / case_id
            directory.mkdir(parents=True, exist_ok=True)
            for window_index, start in enumerate(starts):
                clip = waveform[start : start + window]
                if len(clip) < window:
                    clip = np.pad(clip, (0, window - len(clip)))
                path = directory / f"window_{window_index:03d}.wav"
                if not path.exists():
                    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.wav")
                    sf.write(temporary, clip, sample_rate, subtype="PCM_16")
                    os.replace(temporary, path)
                windows.append(
                    {
                        "case_id": case_id,
                        "window_index": window_index,
                        "path": str(path),
                        "rms": float(np.sqrt(np.mean(np.square(clip), dtype=np.float64) + 1e-12)),
                        "peak": float(np.max(np.abs(clip))) if clip.size else 0.0,
                    }
                )
            inference.append(
                {
                    "case_id": case_id,
                    "enrollment_path": str(wake_path.resolve()),
                    "command_path": str(command_path.resolve()),
                    "window_count": len(starts),
                }
            )
            if (index + 1) % 100 == 0 or index + 1 == len(rows):
                print(f"V41d A windows {index + 1}/{len(rows)}", flush=True)
        inference_path = root / "inference_manifest.jsonl"
        window_path = root / "window_manifest.jsonl"
        inference_hash = atomic_jsonl_new(inference_path, inference)
        window_hash = atomic_jsonl_new(window_path, windows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41D_PREPARE_RECEIPT",
            "status": "V41D_A_LABEL_FREE_WINDOWS_COMPLETE",
            "rows": len(inference),
            "windows": len(windows),
            "inference_manifest": {"path": str(inference_path), "sha256": inference_hash},
            "window_manifest": {"path": str(window_path), "sha256": window_hash},
            "source_verify_receipt": verified,
            "runtime_seconds": time.perf_counter() - started,
            "evaluation_key_read": False,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / cfg["output"]["experiment_matrix"],
        {
            "created_at": utc_now(), "git_commit": receipt["git"]["commit"], "git_dirty": receipt["git"]["dirty"],
            "stage": "prepare", "seed": cfg["evaluation"]["bootstrap_seed"], "data_split": "Dataset A neutral V5-rejected",
            "features": "0.8s command windows; raw wake enrollment", "runtime_seconds": receipt["runtime_seconds"],
            "decision": receipt["status"], "dataset_a_audio_access": 1, "dataset_a_label_access": 0,
            "protocol_sha256": receipt["protocol_sha256"], "runner_sha256": receipt["runner_sha256"],
        },
    )
    return receipt


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-8)


def asnorm_score(score: float, enrollment: np.ndarray, command: np.ndarray, cohort: np.ndarray, floor: float) -> float:
    enroll_scores = cohort @ enrollment
    command_scores = cohort @ command
    enroll_mean, enroll_std = float(enroll_scores.mean()), max(float(enroll_scores.std()), floor)
    command_mean, command_std = float(command_scores.mean()), max(float(command_scores.std()), floor)
    return 0.5 * ((score - enroll_mean) / enroll_std + (score - command_mean) / command_std)


def score_backbone(protocol_path: Path, backbone: str) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    if not (root / "PREPARE_RECEIPT.json").is_file():
        raise V41dFailure("V41d prepare receipt required")
    receipt_path = root / f"{backbone.upper()}_SCORE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    if not torch.cuda.is_available():
        raise V41dFailure("V41d scoring requires CUDA")
    model_cfg = cfg["models"][backbone]
    manifests = read_jsonl(root / "inference_manifest.jsonl")
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(root / "window_manifest.jsonl"):
        grouped[str(row["case_id"])].append(row)
    shard_rows = int(cfg["windowing"]["shard_rows"])
    shard_root = root / f"{backbone}_score_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    cohort = None
    floor = 0.01
    if backbone == "campp":
        cohort_cfg = cfg["models"]["campp_cohort"]
        cohort = normalize_rows(np.asarray(np.load(resolve(cohort_cfg["array"]))["embeddings"], dtype=np.float32))
        floor = float(cohort_cfg["std_floor"])
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    started = time.perf_counter()
    with writer_lock(root / f"WRITER_{backbone}.lock", f"score-{backbone}"):
        torch.cuda.reset_peak_memory_stats()
        scorer = FunASRBatchSpeakerScorer(model=model_cfg["id"], device="cuda", batch_input=True)
        for offset in range(0, len(manifests), shard_rows):
            end = min(offset + shard_rows, len(manifests))
            shard = shard_root / f"{offset:05d}_{end - 1:05d}.jsonl"
            current = manifests[offset:end]
            expected = [str(row["case_id"]) for row in current]
            if shard.exists():
                if [str(row["case_id"]) for row in read_jsonl(shard)] != expected:
                    raise V41dFailure(f"existing {backbone} shard coverage drift: {shard}")
                continue
            paths: list[Path] = []
            enrollment_paths: list[Path] = []
            window_paths: list[list[Path]] = []
            for row in current:
                enrollment = Path(str(row["enrollment_path"]))
                values = [Path(str(item["path"])) for item in sorted(grouped[str(row["case_id"])], key=lambda item: int(item["window_index"]))]
                enrollment_paths.append(enrollment)
                window_paths.append(values)
                paths.append(enrollment)
                paths.extend(values)
            embedded: dict[str, np.ndarray] = {}
            batch = int(model_cfg["batch_size"])
            for batch_start in range(0, len(paths), batch):
                current_paths = paths[batch_start : batch_start + batch]
                embedded.update(embed_paths_true_batch(scorer, current_paths, batch))
            values = []
            for row, enrollment_path, case_windows in zip(current, enrollment_paths, window_paths, strict=True):
                enrollment = normalize_rows(np.asarray([embedded[str(enrollment_path.resolve())]]))[0]
                vectors = normalize_rows(np.stack([embedded[str(path.resolve())] for path in case_windows]))
                raw = vectors @ enrollment
                value: dict[str, Any] = {"case_id": row["case_id"], "raw": [round(float(item), 7) for item in raw]}
                if cohort is not None:
                    value["asnorm"] = [
                        round(asnorm_score(float(score), enrollment, vector, cohort, floor), 7)
                        for score, vector in zip(raw, vectors, strict=True)
                    ]
                values.append(value)
            atomic_jsonl_new(shard, values)
            print(f"V41d A {backbone} {end}/{len(manifests)}", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        shards = sorted(shard_root.glob("*.jsonl"))
        rows = sum(len(read_jsonl(path)) for path in shards)
        if rows != len(manifests):
            raise V41dFailure(f"{backbone} score coverage mismatch")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41D_BACKBONE_SCORE_RECEIPT",
            "status": "V41D_LABEL_FREE_BACKBONE_SCORES_SEALED",
            "backbone": backbone,
            "rows": rows,
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "evaluation_key_read": False,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / cfg["output"]["experiment_matrix"],
        {
            "created_at": utc_now(), "git_commit": receipt["git"]["commit"], "git_dirty": receipt["git"]["dirty"],
            "stage": f"score_{backbone}", "seed": cfg["evaluation"]["bootstrap_seed"], "data_split": "Dataset A neutral V5-rejected",
            "features": f"{backbone} wake-to-command-window cosine", "model_hashes": model_cfg["checkpoint_sha256"],
            "runtime_seconds": receipt["runtime_seconds"], "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"],
            "peak_rss_mb": receipt["rss_mb"], "decision": receipt["status"], "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0, "protocol_sha256": receipt["protocol_sha256"], "runner_sha256": receipt["runner_sha256"],
        },
    )
    return receipt


def load_backbone_rows(root: Path, backbone: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / f"{backbone}_score_shards").glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def prepare_qwen(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "QWEN_PREPARE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    if not (root / "CAMPP_SCORE_RECEIPT.json").is_file():
        raise V41dFailure("CAM++ score receipt required")
    from src.v37_qwen_acoustic_presence import feature_rows

    campp = load_backbone_rows(root, "campp")
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(root / "window_manifest.jsonl"):
        grouped[str(row["case_id"])].append(row)
    raw_rows: list[dict[str, Any]] = []
    case_map: list[dict[str, str]] = []
    for case_index, row in enumerate(campp):
        original_id = str(row["case_id"])
        canonical_id = f"case_{case_index:04d}"
        case_map.append({"case_id": canonical_id, "row_id": original_id})
        metadata = sorted(grouped[original_id], key=lambda item: int(item["window_index"]))
        if len(metadata) != len(row["raw"]):
            raise V41dFailure("CAM++/window length mismatch")
        for index, (raw, z, meta) in enumerate(zip(row["raw"], row["asnorm"], metadata, strict=True)):
            raw_rows.append(
                {
                    "schema_version": 1,
                    "case_id": canonical_id,
                    "window_index": index,
                    "correct_raw": raw,
                    "correct_asnorm": z,
                    "wrong_raw": 0.0,
                    "wrong_asnorm": 0.0,
                    "window_rms": meta["rms"],
                    "window_peak": meta["peak"],
                }
            )
    raw_path = root / "campp_qwen_raw.jsonl"
    feature_path = root / "qwen_features_neutral.jsonl"
    case_map_path = root / "qwen_case_map.jsonl"
    raw_hash = atomic_jsonl_new(raw_path, raw_rows)
    case_map_hash = atomic_jsonl_new(case_map_path, case_map)
    features = feature_rows(raw_path)
    feature_hash = atomic_jsonl_new(feature_path, features)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41D_QWEN_PREPARE_RECEIPT",
        "status": "V41D_LABEL_FREE_QWEN_FEATURES_SEALED",
        "rows": len(features),
        "raw": {"path": str(raw_path), "sha256": raw_hash, "rows": len(raw_rows)},
        "features": {"path": str(feature_path), "sha256": feature_hash, "rows": len(features)},
        "case_map": {"path": str(case_map_path), "sha256": case_map_hash, "rows": len(case_map)},
        "engineering_amendment": {
            "reason": "The inherited V37 feature helper requires canonical case_NNNN identifiers; a sealed one-to-one map preserves the neutral Dataset A row ids.",
            "decision_rule_changed": False,
            "feature_values_changed": False,
            "dataset_a_label_access": 0,
        },
        "evaluation_key_read": False,
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    return receipt


def score_qwen(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "QWEN_SCORE_RECEIPT.json"
    sealed_path = root / "qwen_scores.jsonl"
    if receipt_path.exists():
        return read_json(receipt_path)
    if not (root / "QWEN_PREPARE_RECEIPT.json").is_file():
        raise V41dFailure("Qwen prepare receipt required")
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from src.v37_qwen_acoustic_presence import build_messages

    qwen = cfg["models"]["qwen"]
    examples = read_json(resolve(qwen["calibration_examples"]))["examples"]
    features = read_jsonl(root / "qwen_features_neutral.jsonl")
    partial = root / "qwen_scores.partial.jsonl"
    rows = read_jsonl(partial) if partial.exists() else []
    if [row["case_id"] for row in rows] != [row["case_id"] for row in features[: len(rows)]]:
        raise V41dFailure("Qwen partial prefix mismatch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with writer_lock(root / "WRITER_QWEN.lock", "score-qwen"):
        tokenizer = AutoTokenizer.from_pretrained(resolve(qwen["local_dir"]), local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForImageTextToText.from_pretrained(
            resolve(qwen["local_dir"]), torch_dtype=torch.bfloat16, local_files_only=True,
            trust_remote_code=False, low_cpu_mem_usage=True,
        ).to(str(qwen["device"])).eval()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        batch_size = int(qwen["batch_size"])
        try:
            for offset in range(len(rows), len(features), batch_size):
                current = features[offset : offset + batch_size]
                rendered = [
                    tokenizer.apply_chat_template(build_messages(examples, feature), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    + str(qwen["assistant_prefix"])
                    for feature in current
                ]
                encoded = tokenizer(rendered, return_tensors="pt", padding=True)
                tokens = [int(value) for value in encoded.attention_mask.sum(dim=1).tolist()]
                if max(tokens) > int(qwen["max_input_tokens"]):
                    raise V41dFailure("Qwen prompt exceeds token limit")
                batch_started = time.perf_counter()
                with torch.inference_mode():
                    output = model(**encoded.to(str(qwen["device"])), use_cache=False, logits_to_keep=1)
                elapsed_ms = (time.perf_counter() - batch_started) * 1000.0 / len(current)
                logits = output.logits[:, -1, :]
                zero = logits[:, int(qwen["zero_token_id"])].detach().float().cpu().tolist()
                one = logits[:, int(qwen["one_token_id"])].detach().float().cpu().tolist()
                for feature, token_count, value0, value1 in zip(current, tokens, zero, one, strict=True):
                    rows.append(
                        {
                            "case_id": feature["case_id"],
                            "logit0": round(float(value0), 7),
                            "logit1": round(float(value1), 7),
                            "log_odds": round(float(value1 - value0), 7),
                            "input_tokens": token_count,
                            "elapsed_ms": round(elapsed_ms, 3),
                        }
                    )
                temporary = partial.with_name(partial.name + f".tmp.{os.getpid()}")
                with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                os.replace(temporary, partial)
                print(f"V41d A qwen {len(rows)}/{len(features)}", flush=True)
        finally:
            peak_allocated = torch.cuda.max_memory_allocated() / 1048576
            peak_reserved = torch.cuda.max_memory_reserved() / 1048576
            del model
            gc.collect()
            torch.cuda.empty_cache()
        score_hash = atomic_jsonl_new(sealed_path, rows)
        partial.unlink(missing_ok=True)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41D_QWEN_SCORE_RECEIPT",
            "status": "V41D_LABEL_FREE_QWEN_SCORES_SEALED",
            "rows": len(rows),
            "scores": {"path": str(sealed_path), "sha256": score_hash},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": peak_allocated,
            "peak_vram_reserved_mb": peak_reserved,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "evaluation_key_read": False,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / cfg["output"]["experiment_matrix"],
        {
            "created_at": utc_now(), "git_commit": receipt["git"]["commit"], "git_dirty": receipt["git"]["dirty"],
            "stage": "score_qwen", "seed": cfg["evaluation"]["bootstrap_seed"], "data_split": "Dataset A neutral V5-rejected",
            "features": "frozen Qwen3.5-2B acoustic-likelihood log odds", "model_hashes": qwen["weight_sha256"],
            "runtime_seconds": receipt["runtime_seconds"], "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"],
            "peak_rss_mb": receipt["rss_mb"], "decision": receipt["status"], "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0, "protocol_sha256": receipt["protocol_sha256"], "runner_sha256": receipt["runner_sha256"],
        },
    )
    return receipt


def max_run(values: np.ndarray) -> int:
    best = current = 0
    for value in np.asarray(values).astype(bool):
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def frozen_decide(rule: dict[str, Any], campp: dict[str, Any], eres: dict[str, Any], qwen_log_odds: float, rms: list[float]) -> bool:
    raw = np.asarray(campp["raw"], dtype=np.float64)
    z = np.asarray(campp["asnorm"], dtype=np.float64)
    eraw = np.asarray(eres["raw"], dtype=np.float64)
    active = np.asarray(rms, dtype=np.float64) >= float(rule["minimum_active_window_rms"])
    if not (len(raw) == len(z) == len(eraw) == len(active)) or len(raw) == 0:
        raise V41dFailure("V41d feature length mismatch")
    good = active & (raw >= float(rule["campp_raw_threshold"])) & (z >= float(rule["campp_asnorm_threshold"])) & (eraw >= float(rule["eres_raw_threshold"]))
    peaks_aligned = abs(int(np.argmax(z)) - int(np.argmax(eraw))) <= int(rule["maximum_peak_index_distance"])
    return bool(
        qwen_log_odds >= float(rule["qwen_log_odds_threshold"])
        and peaks_aligned
        and max_run(good) >= int(rule["minimum_consecutive_windows"])
    )


def guard_firered(text: Any, status: str) -> tuple[str, list[str]]:
    from src.v29_p1b6_v5_firered_joint import text_guard

    result = text_guard(None if text is None else str(text), status=status)
    return str(result["text"]), list(result["reasons"])


def select_output(*, v5_rejected: bool, v5_text: str, firered_text: str, firered_status: str, gate: bool) -> tuple[str, str, list[str]]:
    if not v5_rejected:
        return str(v5_text), "v5_accepted_preserved", []
    safe, reasons = guard_firered(firered_text, firered_status)
    if gate and not reasons:
        return safe, "v38b_frozen_rescue_firered_guarded", reasons
    return "", "v5_reject_preserved" if not gate else "v5_reject_guard_failure", reasons


def seal(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41D_A_PREDICTION_SEAL_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    required = [root / "CAMPP_SCORE_RECEIPT.json", root / "ERES2NETV2_SCORE_RECEIPT.json", root / "QWEN_SCORE_RECEIPT.json"]
    if not all(path.is_file() for path in required):
        raise V41dFailure("all V41d label-free score receipts are required")
    manifests = read_jsonl(root / "inference_manifest.jsonl")
    ids = [str(row["case_id"]) for row in manifests]
    campp = {str(row["case_id"]): row for row in load_backbone_rows(root, "campp")}
    eres = {str(row["case_id"]): row for row in load_backbone_rows(root, "eres2netv2")}
    qwen_case_map = {str(row["case_id"]): str(row["row_id"]) for row in read_jsonl(root / "qwen_case_map.jsonl")}
    qwen = {qwen_case_map[str(row["case_id"])]: row for row in read_jsonl(root / "qwen_scores.jsonl")}
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(root / "window_manifest.jsonl"):
        grouped[str(row["case_id"])].append(row)
    if set(ids) != set(campp) or set(ids) != set(eres) or set(ids) != set(qwen):
        raise V41dFailure("V41d score id coverage mismatch")
    rule = cfg["frozen_v38b"]["rule"]
    gate: dict[str, bool] = {}
    evidence: dict[str, dict[str, Any]] = {}
    for row_id in ids:
        metadata = sorted(grouped[row_id], key=lambda item: int(item["window_index"]))
        rms = [float(item["rms"]) for item in metadata]
        accepted = frozen_decide(rule, campp[row_id], eres[row_id], float(qwen[row_id]["log_odds"]), rms)
        gate[row_id] = accepted
        evidence[row_id] = {
            "qwen_log_odds": float(qwen[row_id]["log_odds"]),
            "campp_raw_max": float(max(campp[row_id]["raw"])),
            "campp_asnorm_max": float(max(campp[row_id]["asnorm"])),
            "eres_raw_max": float(max(eres[row_id]["raw"])),
        }
    candidates = read_jsonl(resolve(cfg["inputs"]["full_neutral_candidates"]))
    predictions: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    official: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for row in candidates:
        row_id = str(row["row_id"])
        rejected = bool(row["v5_rejected"])
        accepted = bool(gate.get(row_id, False))
        if rejected and row_id not in gate:
            raise V41dFailure(f"missing V38b gate for {row_id}")
        text, source, reasons = select_output(
            v5_rejected=rejected,
            v5_text=str(row["v5_text"]),
            firered_text=str(row["firered_text"]),
            firered_status=str(row["firered_status"]),
            gate=accepted,
        )
        source_counts[source] += 1
        predictions.append({"row_id": row_id, "content": text})
        official.append({"id": row["original_id"], "content": text})
        detail = evidence.get(row_id, {})
        trace.append(
            {
                "row_id": row_id,
                "v5_rejected": rejected,
                "v38b_gate_accepted": accepted if rejected else False,
                "output_source": source,
                "guard_reasons": reasons,
                **detail,
            }
        )
    forbidden_hits = sorted({key for row in [*predictions, *trace] for key in row if key in FORBIDDEN})
    if forbidden_hits:
        raise V41dFailure(f"forbidden sealed prediction fields: {forbidden_hits}")
    prediction_path = root / "testA_predictions_v41d_sealed.jsonl"
    trace_path = root / "testA_decision_trace_v41d_sealed.jsonl"
    official_path = root / "testA_result_v41d_sealed.json"
    atomic_jsonl_new(prediction_path, predictions)
    atomic_jsonl_new(trace_path, trace)
    atomic_json_new(official_path, {"result": {"results": official, "final_cer": "", "duration": ""}})
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41D_A_PREDICTION_SEAL_RECEIPT",
        "status": "V41D_A_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
        "candidate_count": 1,
        "rows": len(predictions),
        "v5_rejected_rows": len(ids),
        "gate_accepted_rejected_rows": int(sum(gate.values())),
        "frozen_rule": rule,
        "source_counts": dict(source_counts),
        "forbidden_field_hits": forbidden_hits,
        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "decision_trace": {"path": str(trace_path), "sha256": sha256_file(trace_path)},
        "official_result": {"path": str(official_path), "sha256": sha256_file(official_path)},
        "score_receipts": {path.name: sha256_file(path) for path in required},
        "v38b_external_test_receipt_sha256": cfg["frozen_v38b"]["external_test_receipt_sha256"],
        "evaluation_key_read": False,
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    return receipt


def _metrics(baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]], positives: list[str], negatives: list[str]) -> dict[str, Any]:
    from src.metrics import normalize_text

    baseline_errors = sum(int(baseline[row_id]["errors"]) for row_id in positives)
    candidate_errors = sum(int(candidate[row_id]["errors"]) for row_id in positives)
    reference_characters = sum(int(candidate[row_id]["characters"]) for row_id in positives)
    baseline_false_accepts = sum(bool(normalize_text(str(baseline[row_id]["text"]))) for row_id in negatives)
    false_accepts = sum(bool(normalize_text(str(candidate[row_id]["text"]))) for row_id in negatives)
    baseline_cer = baseline_errors / reference_characters
    cer = candidate_errors / reference_characters
    baseline_rr = 1.0 - baseline_false_accepts / len(negatives)
    rr = 1.0 - false_accepts / len(negatives)
    return {
        "cer": cer,
        "errors": candidate_errors,
        "reference_characters": reference_characters,
        "rr": rr,
        "false_accepts": false_accepts,
        "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
        "quality_weighted_80": 0.4 * (1.0 - cer) + 0.4 * rr,
        "baseline_cer": baseline_cer,
        "baseline_errors": baseline_errors,
        "baseline_rr": baseline_rr,
        "baseline_false_accepts": baseline_false_accepts,
        "baseline_quality_equal": 0.5 * (1.0 - baseline_cer) + 0.5 * baseline_rr,
    }


def _bootstrap_summary(values: list[float], higher_is_better: bool) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "replicates": int(len(array)),
        "median": float(np.median(array)),
        "ci95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
        "p_not_better": float(np.mean(array <= 0.0) if higher_is_better else np.mean(array >= 0.0)),
    }


def evaluate(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41D_A_EVALUATION_RECEIPT.json"
    if receipt_path.exists():
        raise V41dFailure("V41d Dataset A evaluation was already performed")
    seal_path = root / "V41D_A_PREDICTION_SEAL_RECEIPT.json"
    if not seal_path.is_file():
        raise V41dFailure("sealed V41d predictions are required")
    sealed = read_json(seal_path)
    prediction_path = Path(str(sealed["prediction"]["path"]))
    require_hash(prediction_path, sealed["prediction"]["sha256"], "sealed V41d prediction")
    evaluation = cfg["evaluation"]
    key_path = resolve(evaluation["evaluation_key"])
    cluster_path = resolve(evaluation["cluster_assignments"])
    require_hash(key_path, evaluation["evaluation_key_sha256"], "Dataset A evaluation key")
    require_hash(cluster_path, evaluation["cluster_assignments_sha256"], "Dataset A cluster assignments")
    predictions = read_jsonl(prediction_path)
    key = read_jsonl(key_path)
    v5 = read_jsonl(resolve(cfg["inputs"]["v5_neutral"]))
    trace = read_jsonl(Path(str(sealed["decision_trace"]["path"])))
    ids = [str(row["row_id"]) for row in predictions]
    if ids != [str(row["row_id"]) for row in key] or ids != [str(row["row_id"]) for row in v5]:
        raise V41dFailure("sealed prediction/evaluation-key/V5 order mismatch")
    by_key = {str(row["row_id"]): row for row in key}
    by_prediction = {str(row["row_id"]): row for row in predictions}
    by_v5 = {str(row["row_id"]): row for row in v5}
    by_trace = {str(row["row_id"]): row for row in trace}
    positives = [row_id for row_id in ids if str(by_key[row_id]["split"]) == "pos"]
    negatives = [row_id for row_id in ids if str(by_key[row_id]["split"]) == "neg"]
    from src.metrics import cer_counts, normalize_text

    baseline: dict[str, dict[str, Any]] = {}
    candidate: dict[str, dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    for row_id in ids:
        base_text = str(by_v5[row_id].get("v5_text", ""))
        candidate_text = str(by_prediction[row_id].get("content", ""))
        base_errors = candidate_errors = characters = 0
        if row_id in positives:
            base_errors, characters = cer_counts(str(by_key[row_id]["reference_text"]), base_text)
            candidate_errors, candidate_characters = cer_counts(str(by_key[row_id]["reference_text"]), candidate_text)
            if candidate_characters != characters:
                raise V41dFailure("reference denominator drift")
        baseline[row_id] = {"text": base_text, "errors": base_errors, "characters": characters}
        candidate[row_id] = {"text": candidate_text, "errors": candidate_errors, "characters": characters}
        details.append(
            {
                "row_id": row_id,
                "original_id": by_key[row_id]["original_id"],
                "split": by_key[row_id]["split"],
                "reference_text": str(by_key[row_id].get("reference_text") or "") if row_id in positives else "",
                "v5_text": base_text,
                "v41d_text": candidate_text,
                "v5_errors": base_errors if row_id in positives else "",
                "v41d_errors": candidate_errors if row_id in positives else "",
                "error_delta_v41d_minus_v5": candidate_errors - base_errors if row_id in positives else "",
                "helped": bool(row_id in positives and candidate_errors < base_errors),
                "harmed": bool(row_id in positives and candidate_errors > base_errors),
                "v5_rejected": bool(by_v5[row_id]["v5_rejected"]),
                "v38b_gate_accepted": bool(by_trace[row_id]["v38b_gate_accepted"]),
                "qwen_log_odds": by_trace[row_id].get("qwen_log_odds", ""),
                "output_source": by_trace[row_id]["output_source"],
            }
        )
    metrics = _metrics(baseline, candidate, positives, negatives)
    cluster_rows = read_jsonl(cluster_path)
    clusters: dict[str, str] = {}
    for row in cluster_rows:
        value = row.get("cluster_id", row.get("cluster", row.get("speaker_cluster")))
        if value is None:
            raise V41dFailure("cluster assignment schema lacks cluster field")
        clusters[str(row["row_id"])] = str(value)
    if set(clusters) != set(ids):
        raise V41dFailure("cluster assignments do not cover exact Dataset A rows")
    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for row_id in ids:
        grouped[clusters[row_id]].append(row_id)
    rng = random.Random(int(evaluation["bootstrap_seed"]))
    group_ids = sorted(grouped)
    cer_delta: list[float] = []
    rr_delta: list[float] = []
    quality_delta: list[float] = []
    positive_set, negative_set = set(positives), set(negatives)
    for _ in range(int(evaluation["bootstrap_replicates"])):
        sampled_groups = [rng.choice(group_ids) for _ in group_ids]
        sampled = [row_id for group in sampled_groups for row_id in grouped[group]]
        sampled_pos = [row_id for row_id in sampled if row_id in positive_set]
        sampled_neg = [row_id for row_id in sampled if row_id in negative_set]
        if not sampled_pos or not sampled_neg:
            continue
        denominator = sum(int(candidate[row_id]["characters"]) for row_id in sampled_pos)
        base_cer = sum(int(baseline[row_id]["errors"]) for row_id in sampled_pos) / denominator
        cand_cer = sum(int(candidate[row_id]["errors"]) for row_id in sampled_pos) / denominator
        base_rr = np.mean([not bool(normalize_text(str(baseline[row_id]["text"]))) for row_id in sampled_neg])
        cand_rr = np.mean([not bool(normalize_text(str(candidate[row_id]["text"]))) for row_id in sampled_neg])
        cer_delta.append(float(cand_cer - base_cer))
        rr_delta.append(float(cand_rr - base_rr))
        quality_delta.append(float(0.5 * (1.0 - cand_cer) + 0.5 * cand_rr - (0.5 * (1.0 - base_cer) + 0.5 * base_rr)))
    bootstrap = {
        "seed": int(evaluation["bootstrap_seed"]),
        "requested_replicates": int(evaluation["bootstrap_replicates"]),
        "clusters": len(group_ids),
        "cer_delta_candidate_minus_v5": _bootstrap_summary(cer_delta, higher_is_better=False),
        "rr_delta_candidate_minus_v5": _bootstrap_summary(rr_delta, higher_is_better=True),
        "quality_delta_candidate_minus_v5": _bootstrap_summary(quality_delta, higher_is_better=True),
    }
    from scipy.stats import binomtest

    positive_better = sum(candidate[row_id]["errors"] < baseline[row_id]["errors"] for row_id in positives)
    positive_worse = sum(candidate[row_id]["errors"] > baseline[row_id]["errors"] for row_id in positives)
    negative_base_only_correct = sum(
        (not bool(normalize_text(str(baseline[row_id]["text"])))) and bool(normalize_text(str(candidate[row_id]["text"])))
        for row_id in negatives
    )
    negative_candidate_only_correct = sum(
        bool(normalize_text(str(baseline[row_id]["text"]))) and (not bool(normalize_text(str(candidate[row_id]["text"]))))
        for row_id in negatives
    )
    mcnemar = {
        "positive_error_better_rows": positive_better,
        "positive_error_worse_rows": positive_worse,
        "positive_two_sided_sign_test_p": float(binomtest(positive_better, positive_better + positive_worse, 0.5).pvalue if positive_better + positive_worse else 1.0),
        "negative_v5_only_correct": negative_base_only_correct,
        "negative_v41d_only_correct": negative_candidate_only_correct,
        "negative_exact_mcnemar_p": float(
            binomtest(negative_base_only_correct, negative_base_only_correct + negative_candidate_only_correct, 0.5).pvalue
            if negative_base_only_correct + negative_candidate_only_correct else 1.0
        ),
    }
    new_false_accepts = int(metrics["false_accepts"] - metrics["baseline_false_accepts"])
    error_reduction = int(metrics["baseline_errors"] - metrics["errors"])
    reduction_per_fa = None if new_false_accepts <= 0 else error_reduction / new_false_accepts
    quality_boot = bootstrap["quality_delta_candidate_minus_v5"]
    gates = {
        "cer_improvement_ge_0_03": float(metrics["baseline_cer"] - metrics["cer"]) >= float(evaluation["minimum_cer_absolute_improvement"]),
        "rr_ge_0_92": float(metrics["rr"]) >= float(evaluation["minimum_rr"]),
        "quality_ci_positive": float(quality_boot["ci95"][0]) > 0.0,
        "quality_p_lt_0_05": float(quality_boot["p_not_better"]) < 0.05,
        "false_accept_cost_gate": new_false_accepts <= 0 or float(reduction_per_fa or 0.0) >= float(evaluation["minimum_error_reduction_per_new_false_accept"]),
    }
    decision = "V41D_A_SHADOW_GO" if all(gates.values()) else "V41D_A_SHADOW_NO_GO"
    detail_path = root / "v41d_a_evaluation_rows.csv"
    with detail_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41D_A_SHADOW_EVALUATION_RECEIPT",
        "status": decision,
        "candidate_count": 1,
        "labels_joined_only_after_prediction_seal": True,
        "virgin_dataset_a_claim": False,
        "dataset_a_label_access": 1,
        "metrics": {"v5": {key: value for key, value in metrics.items() if key.startswith("baseline_")}, "v41d": metrics},
        "cer_absolute_improvement": float(metrics["baseline_cer"] - metrics["cer"]),
        "rr_delta": float(metrics["rr"] - metrics["baseline_rr"]),
        "quality_equal_delta": float(metrics["quality_equal"] - metrics["baseline_quality_equal"]),
        "new_false_accepts": new_false_accepts,
        "net_cer_error_reduction": error_reduction,
        "error_reduction_per_new_false_accept": reduction_per_fa,
        "paired_cluster_bootstrap": bootstrap,
        "mcnemar_and_sign_tests": mcnemar,
        "gates": gates,
        "sealed_prediction": sealed["prediction"],
        "evaluation_key": {"path": str(key_path), "sha256": sha256_file(key_path)},
        "cluster_assignments": {"path": str(cluster_path), "sha256": sha256_file(cluster_path)},
        "detail_rows": {"path": str(detail_path), "sha256": sha256_file(detail_path), "rows": len(details)},
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    atomic_json_new(root / ("V41D_A_SHADOW_GO.json" if decision.endswith("_GO") else "V41D_A_SHADOW_NO_GO.json"), receipt)
    runtimes = [read_json(path).get("runtime_seconds", 0.0) for path in [root / "PREPARE_RECEIPT.json", root / "CAMPP_SCORE_RECEIPT.json", root / "ERES2NETV2_SCORE_RECEIPT.json", root / "QWEN_SCORE_RECEIPT.json"]]
    append_matrix(
        root / cfg["output"]["experiment_matrix"],
        {
            "created_at": utc_now(), "git_commit": receipt["git"]["commit"], "git_dirty": receipt["git"]["dirty"],
            "stage": "sealed_evaluation", "seed": evaluation["bootstrap_seed"], "data_split": "Dataset A after immutable prediction seal",
            "features": "V38b CAM++ AS-Norm + ERes2NetV2 + temporal + Qwen acoustic likelihood",
            "thresholds_or_regularization": json.dumps(cfg["frozen_v38b"]["rule"], ensure_ascii=False, separators=(",", ":")),
            "model_hashes": ";".join([cfg["models"]["campp"]["checkpoint_sha256"], cfg["models"]["eres2netv2"]["checkpoint_sha256"], cfg["models"]["qwen"]["weight_sha256"]]),
            "CER": metrics["cer"], "RR": metrics["rr"],
            "statistical_test": json.dumps(bootstrap, ensure_ascii=False, separators=(",", ":")),
            "runtime_seconds": sum(map(float, runtimes)), "decision": decision, "dataset_a_audio_access": 1,
            "dataset_a_label_access": 1, "protocol_sha256": receipt["protocol_sha256"], "runner_sha256": receipt["runner_sha256"],
        },
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "stage",
        choices=["verify", "prepare", "score-campp", "score-eres", "prepare-qwen", "score-qwen", "seal", "evaluate"],
    )
    args = parser.parse_args()
    actions = {
        "verify": lambda: verify(args.protocol),
        "prepare": lambda: prepare(args.protocol),
        "score-campp": lambda: score_backbone(args.protocol, "campp"),
        "score-eres": lambda: score_backbone(args.protocol, "eres2netv2"),
        "prepare-qwen": lambda: prepare_qwen(args.protocol),
        "score-qwen": lambda: score_qwen(args.protocol),
        "seal": lambda: seal(args.protocol),
        "evaluate": lambda: evaluate(args.protocol),
    }
    print(json.dumps(actions[args.stage](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
