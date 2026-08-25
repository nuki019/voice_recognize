from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
import torchaudio

from src.multitrack_semantic_r3_gate_audit import (
    R3Failure,
    WriterLock,
    file_tree_manifest_sha256,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_bytes,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_stage_c_execution.json"
EXECUTION_ID = "XH-202615-R3-STAGE-C-FULL-EXTERNAL-DEV-20260822"
FREEZE_RECEIPT = "R3_STAGE_C_EXECUTION_FREEZE_RECEIPT.json"
CTC_RECEIPT = "R3_STAGE_C_CTC_PROJECTION_RECEIPT.json"
MATERIALIZATION_RECEIPT = "R3_EXTERNAL_DEV_MATERIALIZATION_RECEIPT.json"


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("execution_id") != EXECUTION_ID:
        raise R3Failure(f"unexpected Stage C execution_id: {spec.get('execution_id')}")
    scope = spec.get("scope", {})
    if not bool(scope.get("external_dev_only")):
        raise R3Failure("Stage C preparation must remain external-dev only")
    for key in ("external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
        if int(scope.get(key, -1)) != 0:
            raise R3Failure(f"Stage C preparation access boundary drift: {key}")
    if bool(scope.get("formal_default_modified")) or bool(scope.get("new_CER_RR")):
        raise R3Failure("Stage C preparation cannot modify V5 or claim CER/RR")
    if int(spec["dev_assignment"]["rows"]) != 7200:
        raise R3Failure("Stage C dev assignment must retain all 7200 cases")
    projection = spec["ctc_projection"]
    if int(projection["expected_cases"]) != 600 or int(projection["expected_items"]) != 1200:
        raise R3Failure("Stage C CTC projection must retain 600 cases / 1200 sources")
    if projection["phrase_token_location"] != "earliest_exact_token_subsequence":
        raise R3Failure("Stage C phrase occurrence policy drift")
    if int(projection["context_padding_samples"]) != 0:
        raise R3Failure("Stage C CTC phrase crop must not add unregistered context")
    if spec["batch_acceleration_no_go_receipt"]["certified_separator"] != "I1_clearvoice_file_b1_float":
        raise R3Failure("Stage C must use certified I1 separator after I3 No-Go")
    return spec, spec_path, sha256_file(spec_path)


def _git_commit_if_available(directory: str | Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(resolve(directory)), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _verify_stage_b(receipt_path: str | Path, required_status: str) -> dict[str, Any]:
    receipt = load_json(receipt_path)
    if receipt.get("status") != required_status or not bool(receipt.get("passed")):
        raise R3Failure(f"Stage B did not authorize Stage C: {receipt.get('status')}")
    if int(receipt.get("external_test_access", -1)) != 0:
        raise R3Failure("Stage B external-test access drift")
    if int(receipt.get("dataset_a_audio_access", -1)) != 0 or int(receipt.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("Stage B Dataset-A access drift")
    if bool(receipt.get("formal_default_modified")):
        raise R3Failure("Stage B protected-default drift")
    return receipt


def verify_execution_chain(spec: Mapping[str, Any]) -> dict[str, Any]:
    frozen: dict[str, Any] = {}
    for key in (
        "parent_protocol",
        "stage_b_go_receipt",
        "batch_acceleration_no_go_receipt",
        "recipe_assignment_receipt",
        "dev_assignment",
    ):
        value = spec[key]
        frozen[key] = verify_hash(value["path"], value["sha256"], key)
    _verify_stage_b(spec["stage_b_go_receipt"]["path"], spec["stage_b_go_receipt"]["required_status"])
    acceleration = load_json(spec["batch_acceleration_no_go_receipt"]["path"])
    if acceleration.get("status") != "I3_NO_GO_I1_BATCH1_CERTIFIED_FALLBACK_REQUIRED":
        raise R3Failure(f"unexpected I3 acceleration status: {acceleration.get('status')}")
    if bool(acceleration.get("passed")):
        raise R3Failure("I3 acceleration receipt unexpectedly claims pass")
    if acceleration.get("acceleration_failure_action") != "WRITE_R3_BATCH_ACCELERATION_NO_GO_AND_CONTINUE_WITH_I1_BATCH1":
        raise R3Failure("batch-acceleration No-Go receipt fallback action drift")
    for key in ("external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
        if int(acceleration.get(key, -1)) != 0:
            raise R3Failure(f"batch-acceleration receipt access drift: {key}")
    assignment_receipt = load_json(spec["recipe_assignment_receipt"]["path"])
    dev = assignment_receipt.get("artifacts", {}).get("dev", {})
    if int(dev.get("rows", -1)) != int(spec["dev_assignment"]["rows"]):
        raise R3Failure("external-dev assignment receipt row drift")
    if int(dev.get("source_slots", -1)) != int(spec["dev_assignment"]["source_slots"]):
        raise R3Failure("external-dev assignment receipt source-slot drift")
    if str(dev.get("sha256", "")).upper() != str(spec["dev_assignment"]["sha256"]).upper():
        raise R3Failure("external-dev assignment receipt hash binding drift")
    if assignment_receipt.get("ctc_projection_status") != "PENDING_BEFORE_AUDIO_MATERIALIZATION":
        raise R3Failure("expected the append-only assignment receipt to retain pending CTC status")
    protected: dict[str, Any] = {}
    for path, expected in spec["protected_files"].items():
        protected[path] = verify_hash(path, expected, f"protected file {path}")
    frozen["protected_files"] = protected
    firered = spec["firered"]
    observed_code_commit = _git_commit_if_available(firered["code_root"])
    if observed_code_commit is not None and observed_code_commit != firered["code_commit"]:
        raise R3Failure(f"FireRed code commit drift: {observed_code_commit}")
    file_count, tree_sha = file_tree_manifest_sha256(firered["code_root"])
    if file_count != int(firered["code_tree_file_count"]) or tree_sha != firered["code_tree_manifest_sha256"]:
        raise R3Failure(f"FireRed code tree drift: {file_count}/{tree_sha}")
    assets: dict[str, Any] = {}
    model_root = resolve(firered["model_root"])
    for name, expected in firered["assets"].items():
        assets[name] = verify_hash(model_root / name, expected, f"FireRed asset {name}")
    frozen["firered"] = {
        "code_root": str(resolve(firered["code_root"])),
        "declared_source_commit": firered["code_commit"],
        "observed_live_git_commit": observed_code_commit,
        "code_tree_file_count": file_count,
        "code_tree_manifest_sha256": tree_sha,
        "assets": assets,
    }
    return frozen


def freeze_stage_c(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    root = resolve(spec["output_root"])
    receipt_path = root / FREEZE_RECEIPT
    if receipt_path.is_file():
        receipt = load_json(receipt_path)
        if receipt.get("execution_spec", {}).get("sha256") != spec_sha:
            raise R3Failure("existing Stage C freeze receipt binds a different execution spec")
        return receipt
    with WriterLock(root, spec["execution"]["writer_lock"]):
        frozen = verify_execution_chain(spec)
        assignment = read_jsonl(spec["dev_assignment"]["path"])
        if len(assignment) != int(spec["dev_assignment"]["rows"]):
            raise R3Failure("external-dev assignment row count drift")
        conditions = Counter(str(row["condition"]) for row in assignment)
        if len(conditions) != 12 or set(conditions.values()) != {600}:
            raise R3Failure(f"external-dev condition cells drift: {dict(conditions)}")
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_EXECUTION_FREEZE_RECEIPT",
            "execution_id": spec["execution_id"],
            "status": "STAGE_C_EXECUTION_FROZEN_BEFORE_GPU_AND_AUDIO_MATERIALIZATION",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha, "bytes": path.stat().st_size},
            "frozen_inputs": frozen,
            "external_dev": {
                "rows": len(assignment),
                "condition_counts": dict(sorted(conditions.items())),
                "ctc_projection_cases": int(spec["ctc_projection"]["expected_cases"]),
                "ctc_projection_items": int(spec["ctc_projection"]["expected_items"]),
            },
            "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))},
            "git": git_state(),
            "gpu_inference_started": False,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(receipt_path, receipt)
        return receipt


def require_freeze(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    receipt_path = resolve(spec["output_root"]) / FREEZE_RECEIPT
    if not receipt_path.is_file():
        raise R3Failure("run Stage C freeze before any GPU or audio materialization")
    receipt = load_json(receipt_path)
    if receipt.get("execution_spec", {}).get("sha256") != spec_sha:
        raise R3Failure("Stage C execution spec changed after freeze")
    if receipt.get("status") != "STAGE_C_EXECUTION_FROZEN_BEFORE_GPU_AND_AUDIO_MATERIALIZATION":
        raise R3Failure("unexpected Stage C freeze status")
    if receipt.get("runner", {}).get("sha256") != sha256_file(Path(__file__)):
        raise R3Failure("Stage C runner changed after execution freeze")
    verify_execution_chain(spec)
    return receipt


def set_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)


def ctc_token_runs(alignment_ids: Sequence[int], blank_id: int = 0) -> list[dict[str, int]]:
    runs: list[dict[str, int]] = []
    active_token: int | None = None
    active_start = 0
    for index, raw in enumerate(alignment_ids):
        token = int(raw)
        if token == blank_id:
            if active_token is not None:
                runs.append({"token_id": active_token, "frame_start": active_start, "frame_end": index})
                active_token = None
            continue
        if token == active_token:
            continue
        if active_token is not None:
            runs.append({"token_id": active_token, "frame_start": active_start, "frame_end": index})
        active_token = token
        active_start = index
    if active_token is not None:
        runs.append({"token_id": active_token, "frame_start": active_start, "frame_end": len(alignment_ids)})
    return runs


def subsequence_starts(values: Sequence[int], pattern: Sequence[int]) -> list[int]:
    if not pattern or len(pattern) > len(values):
        return []
    width = len(pattern)
    return [index for index in range(len(values) - width + 1) if list(values[index : index + width]) == list(pattern)]


def earliest_phrase_token_span(full_ids: Sequence[int], phrase_ids: Sequence[int]) -> tuple[int, int, int]:
    starts = subsequence_starts(full_ids, phrase_ids)
    if not starts:
        raise R3Failure("wake phrase is not an exact token subsequence of the official transcript")
    start = starts[0]
    return start, start + len(phrase_ids), len(starts)


def project_frame_span_to_samples(
    frame_start: int,
    frame_end: int,
    frame_count: int,
    waveform_samples: int,
) -> tuple[int, int]:
    if frame_count <= 0 or waveform_samples <= 0:
        raise R3Failure("nonpositive CTC frame count or waveform length")
    if not 0 <= frame_start < frame_end <= frame_count:
        raise R3Failure("invalid CTC frame span")
    start = int(round(frame_start * waveform_samples / frame_count))
    end = int(round(frame_end * waveform_samples / frame_count))
    if not 0 <= start < end <= waveform_samples:
        raise R3Failure("CTC projection would require boundary clipping")
    return start, end


def projection_items(assignment: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    cfg = spec["ctc_projection"]
    rows = [row for row in assignment if row.get("condition") == cfg["condition"]]
    if len(rows) != int(cfg["expected_cases"]):
        raise R3Failure(f"CTC projection case-count drift: {len(rows)}")
    items: list[dict[str, Any]] = []
    expected_roles = set(map(str, cfg["expected_roles"]))
    for row in rows:
        if row.get("wake_text_alignment") != cfg["required_alignment_marker"]:
            raise R3Failure(f"CTC alignment marker drift: {row.get('row_id')}")
        phrase = str(row["wake_text"])
        if len(phrase) != int(cfg["phrase_characters"]):
            raise R3Failure(f"shared phrase length drift: {row.get('row_id')}/{phrase}")
        slots = {str(slot["role"]): slot for slot in row["source_slots"]}
        if set(slots) != expected_roles:
            raise R3Failure(f"CTC carrier-role drift: {row.get('row_id')}/{set(slots)}")
        for role in cfg["expected_roles"]:
            slot = slots[role]
            transcript = str(slot["text"])
            if phrase not in transcript:
                raise R3Failure(f"shared phrase absent from official transcript: {row.get('row_id')}/{role}")
            items.append(
                {
                    "projection_id": f"{row['row_id']}__{role}",
                    "row_id": str(row["row_id"]),
                    "role": str(role),
                    "speaker_id": str(slot["speaker_id"]),
                    "source_path": str(resolve(slot["path"])),
                    "source_sha256": str(slot["sha256"]).upper(),
                    "official_transcript": transcript,
                    "wake_text": phrase,
                }
            )
    items.sort(key=lambda row: (row["row_id"], row["role"]))
    if len(items) != int(cfg["expected_items"]):
        raise R3Failure(f"CTC projection item-count drift: {len(items)}")
    if len({row["projection_id"] for row in items}) != len(items):
        raise R3Failure("duplicate CTC projection_id")
    if len({row["source_sha256"] for row in items}) != len(items):
        raise R3Failure("CTC projection sources are not audio-SHA unique")
    return items


def _load_firered(spec: Mapping[str, Any]) -> Any:
    cfg = spec["firered"]
    if not torch.cuda.is_available():
        raise R3Failure("Stage C FireRed CTC projection requires CUDA")
    package_root = resolve(cfg["code_root"]) / "fireredasr2s"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    model_config = FireRedAsr2Config(
        use_gpu=bool(cfg["use_gpu"]),
        use_half=bool(cfg["use_half"]),
        beam_size=int(cfg["beam_size"]),
        nbest=int(cfg["nbest"]),
        decode_max_len=0,
        softmax_smoothing=1.25,
        aed_length_penalty=0.6,
        eos_penalty=1.0,
        return_timestamp=False,
        elm_dir="",
        elm_weight=0.0,
    )
    wrapper = FireRedAsr2.from_pretrained("aed", str(resolve(cfg["model_root"])), model_config)
    wrapper.model.eval()
    return wrapper


def _is_cuda_capacity_error(error: BaseException, aliases: Sequence[str]) -> bool:
    message = f"{type(error).__name__}: {error}".casefold()
    return any(str(alias).casefold() in message for alias in aliases)


def _write_wav_new_or_verify(path: Path, audio: np.ndarray, sample_rate: int, subtype: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.partial.{os.getpid()}{path.suffix}")
    sf.write(temporary, np.asarray(audio, dtype=np.float32), sample_rate, subtype=subtype)
    temporary_sha = sha256_file(temporary)
    if path.exists():
        existing_sha = sha256_file(path)
        temporary.unlink()
        if existing_sha != temporary_sha:
            raise R3Failure(f"frozen audio drift: {path}")
        return existing_sha
    os.replace(temporary, path)
    return temporary_sha


@torch.no_grad()
def _project_batch(wrapper: Any, items: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    cfg = spec["ctc_projection"]
    ids = [str(row["projection_id"]) for row in items]
    paths = [str(row["source_path"]) for row in items]
    by_id = {str(row["projection_id"]): row for row in items}
    feats, lengths, _, _, ordered_ids = wrapper.feat_extractor(paths, ids)
    if feats is None or lengths is None or len(ordered_ids) != len(items):
        raise R3Failure("FireRed feature extractor returned an incomplete CTC batch")
    feats = feats.cuda()
    lengths = lengths.cuda()
    if wrapper.config.use_half:
        feats = feats.bfloat16() if torch.cuda.is_bf16_supported() else feats.half()
    enc_outputs, enc_lengths, _ = wrapper.model.encoder(feats, lengths)
    log_probs = wrapper.model.ctc(enc_outputs).float()
    result: list[dict[str, Any]] = []
    blank_id = int(cfg["blank_id"])
    for index, raw_id in enumerate(ordered_ids):
        projection_id = str(raw_id)
        item = by_id[projection_id]
        source = resolve(item["source_path"])
        if sha256_file(source) != item["source_sha256"]:
            raise R3Failure(f"CTC source hash drift: {projection_id}")
        info = sf.info(source)
        if int(info.samplerate) != int(spec["materialization"]["sample_rate_hz"]):
            raise R3Failure(f"CTC source sample-rate drift: {projection_id}/{info.samplerate}")
        if int(info.frames) <= 0 or int(info.channels) != 1:
            raise R3Failure(f"invalid CTC source waveform: {projection_id}")
        full_tokens, full_raw_ids = wrapper.tokenizer.tokenize(item["official_transcript"], replace_punc=True)
        phrase_tokens, phrase_raw_ids = wrapper.tokenizer.tokenize(item["wake_text"], replace_punc=True)
        full_ids = [int(value) for value in full_raw_ids]
        phrase_ids = [int(value) for value in phrase_raw_ids]
        if not full_ids or not phrase_ids or any(value == blank_id for value in full_ids):
            raise R3Failure(f"invalid FireRed transcript tokens: {projection_id}")
        phrase_start, phrase_end, occurrence_count = earliest_phrase_token_span(full_ids, phrase_ids)
        encoder_frames = int(enc_lengths[index].item())
        if len(full_ids) > encoder_frames or encoder_frames <= 0:
            raise R3Failure(f"invalid CTC target/frame geometry: {projection_id}")
        target = torch.tensor(full_ids, dtype=torch.long, device=log_probs.device).unsqueeze(0)
        alignment, path_scores = torchaudio.functional.forced_align(
            log_probs[index, :encoder_frames].unsqueeze(0), target, blank=blank_id
        )
        alignment_ids = [int(value) for value in alignment[0].detach().cpu().tolist()]
        runs = ctc_token_runs(alignment_ids, blank_id)
        if [row["token_id"] for row in runs] != full_ids:
            raise R3Failure(f"forced CTC collapse does not match official transcript: {projection_id}")
        selected_runs = runs[phrase_start:phrase_end]
        if [row["token_id"] for row in selected_runs] != phrase_ids:
            raise R3Failure(f"selected CTC phrase tokens drift: {projection_id}")
        frame_start = int(selected_runs[0]["frame_start"])
        frame_end = int(selected_runs[-1]["frame_end"])
        start_sample, end_sample = project_frame_span_to_samples(
            frame_start, frame_end, encoder_frames, int(info.frames)
        )
        if int(cfg["context_padding_samples"]) != 0:
            raise R3Failure("nonzero CTC context padding is not implemented by the frozen contract")
        waveform, observed_rate = sf.read(source, dtype="float32", always_2d=False)
        values = np.asarray(waveform, dtype=np.float32)
        if observed_rate != int(info.samplerate) or values.ndim != 1 or values.size != int(info.frames):
            raise R3Failure(f"CTC source decode geometry drift: {projection_id}")
        segment = values[start_sample:end_sample]
        if segment.size == 0 or not np.isfinite(segment).all():
            raise R3Failure(f"invalid projected phrase segment: {projection_id}")
        segment_path = resolve(spec["output_root"]) / "ctc_projection" / "segments" / f"{projection_id}.wav"
        segment_sha = _write_wav_new_or_verify(
            segment_path, segment, int(info.samplerate), str(cfg["segment_subtype"])
        )
        scores = path_scores[0].detach().float().cpu()
        phrase_score_values: list[float] = []
        for run in selected_runs:
            phrase_score_values.extend(scores[run["frame_start"] : run["frame_end"]].tolist())
        result.append(
            {
                "projection_id": projection_id,
                "row_id": item["row_id"],
                "role": item["role"],
                "speaker_id": item["speaker_id"],
                "source_path": str(source),
                "source_sha256": item["source_sha256"],
                "official_transcript": item["official_transcript"],
                "wake_text": item["wake_text"],
                "full_tokens": [str(value) for value in full_tokens],
                "phrase_tokens": [str(value) for value in phrase_tokens],
                "phrase_token_start": phrase_start,
                "phrase_token_end": phrase_end,
                "phrase_occurrence_count": occurrence_count,
                "selected_phrase_occurrence": 0,
                "encoder_frame_count": encoder_frames,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "source_samples": int(info.frames),
                "start_sample": start_sample,
                "end_sample": end_sample,
                "duration_seconds": float((end_sample - start_sample) / info.samplerate),
                "frame_clock": cfg["frame_clock"],
                "boundary_clipping_used": False,
                "human_rewrite_used": False,
                "phrase_path_mean_logprob": float(np.mean(phrase_score_values)),
                "phrase_path_min_logprob": float(np.min(phrase_score_values)),
                "segment_path": str(segment_path),
                "segment_sha256": segment_sha,
                "segment_sample_rate_hz": int(info.samplerate),
                "segment_samples": int(segment.size),
            }
        )
    result.sort(key=lambda row: row["projection_id"])
    return result


def _shard_fingerprint(items: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            "projection_id": row["projection_id"],
            "source_sha256": row["source_sha256"],
            "official_transcript": row["official_transcript"],
            "wake_text": row["wake_text"],
        }
        for row in items
    ]
    return sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _validate_ctc_shard(receipt_path: Path, spec_sha: str, expected_items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    receipt = load_json(receipt_path)
    if receipt.get("execution_spec_sha256") != spec_sha:
        raise R3Failure(f"CTC shard binds a different Stage C spec: {receipt_path}")
    if receipt.get("input_fingerprint") != _shard_fingerprint(expected_items):
        raise R3Failure(f"CTC shard input drift: {receipt_path}")
    result = receipt["result"]
    verify_hash(result["path"], result["sha256"], f"CTC shard result {receipt_path.name}")
    rows = read_jsonl(result["path"])
    if len(rows) != len(expected_items) or int(result["rows"]) != len(rows):
        raise R3Failure(f"CTC shard row-count drift: {receipt_path}")
    if [row["projection_id"] for row in rows] != sorted(row["projection_id"] for row in expected_items):
        raise R3Failure(f"CTC shard ID drift: {receipt_path}")
    for row in rows:
        verify_hash(row["segment_path"], row["segment_sha256"], f"CTC segment {row['projection_id']}")
    return rows


def run_ctc_projection(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(spec_path)
    require_freeze(spec, spec_sha)
    root = resolve(spec["output_root"])
    final_receipt_path = root / CTC_RECEIPT
    if final_receipt_path.is_file():
        receipt = load_json(final_receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing CTC projection receipt binds a different spec")
        return receipt
    with WriterLock(root, spec["execution"]["writer_lock"]):
        set_determinism(int(spec["execution"]["seed"]))
        assignment = read_jsonl(spec["dev_assignment"]["path"])
        items = projection_items(assignment, spec)
        input_key_path = root / "ctc_projection" / "R3_STAGE_C_CTC_PROJECTION_INPUT_KEY.jsonl"
        input_key_sha = write_jsonl_new(input_key_path, items)
        cfg = spec["ctc_projection"]
        shard_size = int(cfg["shard_items"])
        shards = [items[offset : offset + shard_size] for offset in range(0, len(items), shard_size)]
        all_rows: list[dict[str, Any]] = []
        aggregate_histogram: Counter[int] = Counter()
        aggregate_oom: list[dict[str, Any]] = []
        shard_artifacts: list[dict[str, Any]] = []
        wrapper: Any | None = None
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for shard_index, shard_items in enumerate(shards):
            shard_root = root / "ctc_projection" / "shards"
            receipt_path = shard_root / f"shard_{shard_index:04d}.receipt.json"
            if receipt_path.is_file():
                rows = _validate_ctc_shard(receipt_path, spec_sha, shard_items)
                prior = load_json(receipt_path)
                for key, value in prior.get("batch_histogram", {}).items():
                    aggregate_histogram[int(key)] += int(value)
                aggregate_oom.extend(prior.get("oom_events", []))
                all_rows.extend(rows)
                shard_artifacts.append(
                    {"path": str(receipt_path), "sha256": sha256_file(receipt_path), "rows": len(rows)}
                )
                continue
            if wrapper is None:
                wrapper = _load_firered(spec)
            rows: list[dict[str, Any]] = []
            histogram: Counter[int] = Counter()
            oom_events: list[dict[str, Any]] = []
            ladder = [int(value) for value in spec["firered"]["oom_batch_ladder"]]
            current_batch = int(spec["firered"]["preferred_batch"])
            if current_batch not in ladder:
                raise R3Failure("FireRed preferred batch is absent from its OOM ladder")
            offset = 0
            while offset < len(shard_items):
                block = shard_items[offset : offset + current_batch]
                try:
                    batch_rows = _project_batch(wrapper, block, spec)
                except (RuntimeError, torch.AcceleratorError) as error:
                    if not _is_cuda_capacity_error(error, spec["firered"]["cuda_capacity_error_aliases"]):
                        raise
                    next_values = [value for value in ladder if value < current_batch]
                    if not next_values:
                        raise R3Failure(f"FireRed CTC projection OOM at batch=1: {error}") from error
                    next_batch = next_values[0]
                    oom_events.append(
                        {
                            "at_projection_id": block[0]["projection_id"],
                            "attempted_batch": current_batch,
                            "fallback_batch": next_batch,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                    current_batch = next_batch
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                histogram[len(block)] += 1
                rows.extend(batch_rows)
                offset += len(block)
                print(
                    json.dumps(
                        {
                            "stage": "R3_stage_c_ctc_projection",
                            "shard": shard_index,
                            "done_in_shard": offset,
                            "shard_items": len(shard_items),
                            "total_completed": len(all_rows) + len(rows),
                            "total_items": len(items),
                            "batch": len(block),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            rows.sort(key=lambda row: row["projection_id"])
            result_path = shard_root / f"shard_{shard_index:04d}.jsonl"
            result_sha = write_jsonl_new(result_path, rows)
            receipt = {
                "schema_version": 1,
                "artifact_type": "R3_STAGE_C_CTC_PROJECTION_SHARD_RECEIPT",
                "execution_spec_sha256": spec_sha,
                "shard_index": shard_index,
                "created_at": utc_now(),
                "input_fingerprint": _shard_fingerprint(shard_items),
                "result": {"path": str(result_path), "sha256": result_sha, "rows": len(rows)},
                "batch_histogram": {str(key): value for key, value in sorted(histogram.items())},
                "oom_events": oom_events,
                "all_segments_verified": True,
            }
            write_json_new(receipt_path, receipt)
            aggregate_histogram.update(histogram)
            aggregate_oom.extend(oom_events)
            all_rows.extend(rows)
            shard_artifacts.append(
                {"path": str(receipt_path), "sha256": sha256_file(receipt_path), "rows": len(rows)}
            )
        if wrapper is not None:
            del wrapper
            gc.collect()
            torch.cuda.empty_cache()
        all_rows.sort(key=lambda row: row["projection_id"])
        if len(all_rows) != int(cfg["expected_items"]):
            raise R3Failure(f"incomplete CTC projection: {len(all_rows)}")
        if len({row["projection_id"] for row in all_rows}) != len(all_rows):
            raise R3Failure("duplicate projection ID after shard merge")
        if any(row["boundary_clipping_used"] or row["human_rewrite_used"] for row in all_rows):
            raise R3Failure("CTC projection used a forbidden crop/rewrite")
        if any(str(row["wake_text"]) not in str(row["official_transcript"]) for row in all_rows):
            raise R3Failure("projected wake text is not a literal official-transcript substring")
        manifest_path = root / "ctc_projection" / "R3_STAGE_C_CTC_PROJECTION_MANIFEST.jsonl"
        manifest_sha = write_jsonl_new(manifest_path, all_rows)
        elapsed = time.perf_counter() - started
        peak_allocated = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
        peak_reserved = float(torch.cuda.max_memory_reserved() / (1024**2)) if torch.cuda.is_available() else 0.0
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_CTC_PROJECTION_RECEIPT",
            "execution_id": spec["execution_id"],
            "execution_spec_sha256": spec_sha,
            "status": "FULL_EXTERNAL_DEV_CTC_PHRASE_PROJECTION_COMPLETE",
            "created_at": utc_now(),
            "input_key": {"path": str(input_key_path), "sha256": input_key_sha, "rows": len(items)},
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(all_rows)},
            "shards": shard_artifacts,
            "cases": len({row["row_id"] for row in all_rows}),
            "items": len(all_rows),
            "literal_four_character_phrases": sum(len(str(row["wake_text"])) == 4 for row in all_rows),
            "sources_with_repeated_phrase_occurrence": sum(int(row["phrase_occurrence_count"]) > 1 for row in all_rows),
            "phrase_occurrence_policy": cfg["phrase_token_location"],
            "frame_clock": cfg["frame_clock"],
            "boundary_clipping_count": 0,
            "human_rewrite_count": 0,
            "technical_failure_count": 0,
            "requested_preferred_batch": int(spec["firered"]["preferred_batch"]),
            "actual_batch_histogram": {str(key): value for key, value in sorted(aggregate_histogram.items())},
            "oom_events": aggregate_oom,
            "runtime_seconds": elapsed,
            "peak_vram_allocated_mb": peak_allocated,
            "peak_vram_reserved_mb": peak_reserved,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(final_receipt_path, receipt)
        return receipt


def read_mono_wav(path: str | Path, sample_rate: int) -> np.ndarray:
    audio, observed = sf.read(resolve(path), dtype="float32", always_2d=False)
    values = np.asarray(audio, dtype=np.float32)
    if observed != sample_rate or values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise R3Failure(f"invalid mono {sample_rate} Hz audio: {path}/{observed}/{values.shape}")
    return values


def audio_rms(audio: np.ndarray) -> float:
    values = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values))) if values.size else 0.0


def exact_tail_head_overlap_offset(target_samples: int, interferer_samples: int, overlap_fraction: float) -> int:
    if target_samples <= 0 or interferer_samples <= 0:
        raise R3Failure("overlap components must be nonempty")
    if not 0.0 < overlap_fraction <= 1.0:
        raise R3Failure(f"invalid overlap fraction: {overlap_fraction}")
    desired = int(round(overlap_fraction * min(target_samples, interferer_samples)))
    desired = min(max(desired, 1), min(target_samples, interferer_samples))
    return target_samples - desired


def mix_components(
    components: Mapping[str, np.ndarray],
    gains: Mapping[str, float],
    offsets: Mapping[str, int],
    peak_limit: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not components or set(components) != set(gains) or set(components) != set(offsets):
        raise R3Failure("component/gain/offset key mismatch")
    prepared: dict[str, np.ndarray] = {}
    output_samples = 0
    for role, audio in components.items():
        values = np.asarray(audio, dtype=np.float64)
        gain = float(gains[role])
        offset = int(offsets[role])
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise R3Failure(f"invalid materialization component: {role}")
        if not math.isfinite(gain) or gain < 0.0 or offset < 0:
            raise R3Failure(f"invalid component gain/offset: {role}/{gain}/{offset}")
        prepared[role] = values * gain
        output_samples = max(output_samples, offset + values.size)
    mixture = np.zeros(output_samples, dtype=np.float64)
    for role, values in prepared.items():
        offset = int(offsets[role])
        mixture[offset : offset + values.size] += values
    raw_peak = float(np.max(np.abs(mixture)))
    shared_gain = min(1.0, float(peak_limit) / max(raw_peak, 1e-12))
    output = (mixture * shared_gain).astype(np.float32)
    if output.size == 0 or not np.isfinite(output).all():
        raise R3Failure("nonfinite or empty materialized mixture")
    return output, {
        "component_samples": {role: int(np.asarray(audio).size) for role, audio in components.items()},
        "component_rms_before_gain": {role: audio_rms(audio) for role, audio in components.items()},
        "component_gains": {role: float(gains[role]) for role in components},
        "component_offsets": {role: int(offsets[role]) for role in components},
        "mixture_samples": int(output.size),
        "raw_mixture_peak": raw_peak,
        "shared_serialization_gain": shared_gain,
        "serialized_float_peak": float(np.max(np.abs(output))),
    }


def mix_at_sir(
    target: np.ndarray,
    interferer: np.ndarray,
    sir_db: float,
    offset: int,
    peak_limit: float,
    epsilon: float,
    target_role: str,
    interferer_role: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    target_rms = audio_rms(target)
    interferer_rms = audio_rms(interferer)
    if target_rms <= epsilon or interferer_rms <= epsilon:
        raise R3Failure("near-silent source cannot define SIR")
    gain = target_rms / (interferer_rms * (10.0 ** (float(sir_db) / 20.0)))
    output, trace = mix_components(
        {target_role: target, interferer_role: interferer},
        {target_role: 1.0, interferer_role: gain},
        {target_role: 0, interferer_role: int(offset)},
        peak_limit,
    )
    achieved = 20.0 * math.log10(target_rms / max(interferer_rms * gain, epsilon))
    trace.update({"requested_sir_db": float(sir_db), "achieved_active_sir_db": achieved})
    return output, trace


def _source_audio(slot: Mapping[str, Any], sample_rate: int) -> np.ndarray:
    path = resolve(slot["path"])
    if sha256_file(path) != str(slot["sha256"]).upper():
        raise R3Failure(f"source hash drift: {slot.get('role')}/{path}")
    return read_mono_wav(path, sample_rate)


def _single_component(audio: np.ndarray, role: str, peak_limit: float) -> tuple[np.ndarray, dict[str, Any]]:
    return mix_components({role: audio}, {role: 1.0}, {role: 0}, peak_limit)


def materialize_recipe_row(
    row: Mapping[str, Any],
    projected: Mapping[tuple[str, str], Mapping[str, Any]],
    spec: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    cfg = spec["materialization"]
    sample_rate = int(cfg["sample_rate_hz"])
    peak_limit = float(cfg["shared_peak_limit"])
    epsilon = float(cfg["silence_rms_epsilon"])
    slots = {str(slot["role"]): slot for slot in row["source_slots"]}
    if len(slots) != len(row["source_slots"]):
        raise R3Failure(f"duplicate source role: {row.get('row_id')}")
    condition = str(row["condition"])
    traces: dict[str, Any] = {"condition": condition}

    if condition == "clean_single_carrier":
        wake, wake_trace = _single_component(_source_audio(slots["carrier"], sample_rate), "carrier", peak_limit)
        command = None
    elif condition in {
        "carrier_plus_interferer_sir_plus5",
        "carrier_plus_interferer_sir_0",
        "carrier_plus_interferer_sir_minus5",
    }:
        carrier = _source_audio(slots["carrier"], sample_rate)
        interferer = _source_audio(slots["interferer"], sample_rate)
        wake, wake_trace = mix_at_sir(
            carrier,
            interferer,
            float(row["sir_db"]),
            0,
            peak_limit,
            epsilon,
            "carrier",
            "interferer",
        )
        command = None
    elif condition == "two_independent_carriers_same_reference":
        left = projected[(str(row["row_id"]), "carrier_a")]
        right = projected[(str(row["row_id"]), "carrier_b")]
        verify_hash(left["segment_path"], left["segment_sha256"], f"projected carrier_a {row['row_id']}")
        verify_hash(right["segment_path"], right["segment_sha256"], f"projected carrier_b {row['row_id']}")
        carrier_a = read_mono_wav(left["segment_path"], sample_rate)
        carrier_b = read_mono_wav(right["segment_path"], sample_rate)
        rms_a = audio_rms(carrier_a)
        rms_b = audio_rms(carrier_b)
        if rms_a <= epsilon or rms_b <= epsilon:
            raise R3Failure(f"near-silent projected carrier: {row['row_id']}")
        gain_b = rms_a / rms_b
        wake, wake_trace = mix_components(
            {"carrier_a": carrier_a, "carrier_b": carrier_b},
            {"carrier_a": 1.0, "carrier_b": gain_b},
            {"carrier_a": 0, "carrier_b": 0},
            peak_limit,
        )
        wake_trace["requested_dual_carrier_sir_db"] = 0.0
        wake_trace["achieved_dual_carrier_sir_db"] = 20.0 * math.log10(rms_a / (rms_b * gain_b))
        wake_trace["ctc_projection_ids"] = [left["projection_id"], right["projection_id"]]
        command = None
    elif condition == "reference_absent_wrong_phrase":
        wake, wake_trace = _single_component(
            _source_audio(slots["present_wrong_phrase"], sample_rate), "present_wrong_phrase", peak_limit
        )
        wake_trace["reference_source_not_mixed"] = True
        command = None
    elif condition in {
        "clean_target_present",
        "wake_contaminated_command_clean",
        "command_overlap",
        "wake_contaminated_command_overlap",
        "target_absent",
        "wrong_enrollment",
    }:
        if condition == "wrong_enrollment":
            wake, wake_trace = _single_component(
                _source_audio(slots["wrong_enrollment_wake"], sample_rate), "wake_input", peak_limit
            )
            command, command_trace = _single_component(
                _source_audio(slots["intended_target_command"], sample_rate), "command_input", peak_limit
            )
        else:
            target_wake = _source_audio(slots["target_wake"], sample_rate)
            if condition in {"wake_contaminated_command_clean", "wake_contaminated_command_overlap"}:
                wake_interferer = _source_audio(slots["wake_interferer"], sample_rate)
                wake, wake_trace = mix_at_sir(
                    target_wake,
                    wake_interferer,
                    float(row["sir_db"]),
                    0,
                    peak_limit,
                    epsilon,
                    "wake_primary",
                    "wake_secondary",
                )
            else:
                wake, wake_trace = _single_component(target_wake, "wake_input", peak_limit)
            if condition == "target_absent":
                command, command_trace = _single_component(
                    _source_audio(slots["non_target_command"], sample_rate), "command_input", peak_limit
                )
            else:
                target_command = _source_audio(slots["target_command"], sample_rate)
                if condition in {"command_overlap", "wake_contaminated_command_overlap"}:
                    command_interferer = _source_audio(slots["command_interferer"], sample_rate)
                    offset = exact_tail_head_overlap_offset(
                        int(target_command.size), int(command_interferer.size), float(row["overlap_fraction"])
                    )
                    command, command_trace = mix_at_sir(
                        target_command,
                        command_interferer,
                        float(row["sir_db"]),
                        offset,
                        peak_limit,
                        epsilon,
                        "command_primary",
                        "command_secondary",
                    )
                    desired = int(round(float(row["overlap_fraction"]) * min(target_command.size, command_interferer.size)))
                    actual = min(target_command.size, offset + command_interferer.size) - offset
                    command_trace["requested_overlap_fraction"] = float(row["overlap_fraction"])
                    command_trace["desired_overlap_samples"] = desired
                    command_trace["actual_overlap_samples"] = int(actual)
                else:
                    command, command_trace = _single_component(target_command, "command_input", peak_limit)
        traces["command"] = command_trace
    else:
        raise R3Failure(f"unsupported full external-dev condition: {condition}")
    traces["wake"] = wake_trace
    return wake, command, traces


def _neutral_id(spec_sha: str, row_id: str) -> str:
    value = hashlib.sha256(f"{spec_sha}\x1f{row_id}".encode("utf-8")).hexdigest()[:24].upper()
    return f"r3dev_{value}"


def validate_neutral_row(row: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    cfg = spec["materialization"]
    allowed = set(map(str, cfg["neutral_manifest_allowed_fields"]))
    if set(row) != allowed:
        raise R3Failure(f"neutral manifest schema drift: {set(row) ^ allowed}")
    for key in row:
        lowered = str(key).casefold()
        for fragment in cfg["neutral_manifest_forbidden_key_fragments"]:
            if str(fragment).casefold() in lowered:
                raise R3Failure(f"forbidden neutral-manifest key fragment: {key}/{fragment}")


def _materialization_shard_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            "row_id": row["row_id"],
            "wake_text": row["wake_text"],
            "source_sha256": [slot["sha256"] for slot in row["source_slots"]],
        }
        for row in rows
    ]
    return sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _validate_materialization_shard(
    receipt_path: Path, spec_sha: str, expected_rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    receipt = load_json(receipt_path)
    if receipt.get("execution_spec_sha256") != spec_sha:
        raise R3Failure(f"materialization shard binds a different spec: {receipt_path}")
    if receipt.get("input_fingerprint") != _materialization_shard_fingerprint(expected_rows):
        raise R3Failure(f"materialization shard input drift: {receipt_path}")
    verify_hash(receipt["neutral"]["path"], receipt["neutral"]["sha256"], f"neutral shard {receipt_path.name}")
    verify_hash(receipt["role_key"]["path"], receipt["role_key"]["sha256"], f"role-key shard {receipt_path.name}")
    neutral = read_jsonl(receipt["neutral"]["path"])
    role_key = read_jsonl(receipt["role_key"]["path"])
    if len(neutral) != len(expected_rows) or len(role_key) != len(expected_rows):
        raise R3Failure(f"materialization shard row-count drift: {receipt_path}")
    for row in neutral:
        validate_neutral_row(row, spec)
        verify_hash(row["wake_audio_path"], row["wake_audio_sha256"], f"wake audio {row['neutral_id']}")
        if row["command_audio_path"] is not None:
            verify_hash(row["command_audio_path"], row["command_audio_sha256"], f"command audio {row['neutral_id']}")
    return neutral, role_key


def run_materialize_dev(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = load_spec(spec_path)
    require_freeze(spec, spec_sha)
    root = resolve(spec["output_root"])
    ctc_receipt_path = root / CTC_RECEIPT
    if not ctc_receipt_path.is_file():
        raise R3Failure("complete the 1200-item CTC phrase projection before full dev materialization")
    ctc_receipt = load_json(ctc_receipt_path)
    if ctc_receipt.get("status") != "FULL_EXTERNAL_DEV_CTC_PHRASE_PROJECTION_COMPLETE":
        raise R3Failure("CTC projection receipt is not complete")
    if ctc_receipt.get("execution_spec_sha256") != spec_sha:
        raise R3Failure("CTC projection receipt binds a different Stage C spec")
    verify_hash(ctc_receipt["manifest"]["path"], ctc_receipt["manifest"]["sha256"], "CTC projection manifest")
    final_receipt_path = root / MATERIALIZATION_RECEIPT
    if final_receipt_path.is_file():
        receipt = load_json(final_receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing dev materialization receipt binds a different spec")
        return receipt
    with WriterLock(root, spec["execution"]["writer_lock"]):
        assignment = read_jsonl(spec["dev_assignment"]["path"])
        if len(assignment) != int(spec["materialization"]["expected_rows"]):
            raise R3Failure("full external-dev assignment row drift")
        projection_rows = read_jsonl(ctc_receipt["manifest"]["path"])
        projected = {(str(row["row_id"]), str(row["role"])): row for row in projection_rows}
        if len(projected) != int(spec["ctc_projection"]["expected_items"]):
            raise R3Failure("CTC projection lookup is incomplete")
        shard_size = int(spec["materialization"]["shard_rows"])
        shards = [assignment[offset : offset + shard_size] for offset in range(0, len(assignment), shard_size)]
        all_neutral: list[dict[str, Any]] = []
        all_role_key: list[dict[str, Any]] = []
        shard_artifacts: list[dict[str, Any]] = []
        started = time.perf_counter()
        sample_rate = int(spec["materialization"]["sample_rate_hz"])
        for shard_index, shard_rows in enumerate(shards):
            shard_root = root / "materialization" / "shards"
            receipt_path = shard_root / f"shard_{shard_index:04d}.receipt.json"
            if receipt_path.is_file():
                neutral, role_key = _validate_materialization_shard(receipt_path, spec_sha, shard_rows, spec)
                all_neutral.extend(neutral)
                all_role_key.extend(role_key)
                shard_artifacts.append(
                    {"path": str(receipt_path), "sha256": sha256_file(receipt_path), "rows": len(neutral)}
                )
                continue
            neutral_rows: list[dict[str, Any]] = []
            role_rows: list[dict[str, Any]] = []
            for row in shard_rows:
                neutral_id = _neutral_id(spec_sha, str(row["row_id"]))
                wake, command, trace = materialize_recipe_row(row, projected, spec)
                wake_path = root / "materialization" / "audio" / "wake" / f"{neutral_id}.wav"
                wake_sha = _write_wav_new_or_verify(
                    wake_path, wake, sample_rate, str(spec["materialization"]["wav_subtype"])
                )
                command_path: Path | None = None
                command_sha: str | None = None
                if command is not None:
                    command_path = root / "materialization" / "audio" / "command" / f"{neutral_id}.wav"
                    command_sha = _write_wav_new_or_verify(
                        command_path, command, sample_rate, str(spec["materialization"]["wav_subtype"])
                    )
                neutral = {
                    "neutral_id": neutral_id,
                    "wake_audio_path": str(wake_path),
                    "wake_audio_sha256": wake_sha,
                    "wake_text": str(row["wake_text"]),
                    "command_audio_path": str(command_path) if command_path is not None else None,
                    "command_audio_sha256": command_sha,
                }
                validate_neutral_row(neutral, spec)
                neutral_rows.append(neutral)
                role_rows.append(
                    {
                        "neutral_id": neutral_id,
                        "row_id": row["row_id"],
                        "task": row["task"],
                        "condition": row["condition"],
                        "sir_db": row.get("sir_db"),
                        "overlap_fraction": row.get("overlap_fraction"),
                        "wake_text_alignment": row.get("wake_text_alignment"),
                        "expected_carrier_state": row.get("expected_carrier_state"),
                        "target_present": row.get("target_present"),
                        "target_speaker_id": row.get("target_speaker_id"),
                        "source_slots": row["source_slots"],
                        "materialization": trace,
                        "wake_audio_sha256": wake_sha,
                        "command_audio_sha256": command_sha,
                    }
                )
            neutral_path = shard_root / f"shard_{shard_index:04d}.neutral.jsonl"
            role_path = shard_root / f"shard_{shard_index:04d}.role_key.jsonl"
            neutral_sha = write_jsonl_new(neutral_path, neutral_rows)
            role_sha = write_jsonl_new(role_path, role_rows)
            receipt = {
                "schema_version": 1,
                "artifact_type": "R3_EXTERNAL_DEV_MATERIALIZATION_SHARD_RECEIPT",
                "execution_spec_sha256": spec_sha,
                "shard_index": shard_index,
                "created_at": utc_now(),
                "input_fingerprint": _materialization_shard_fingerprint(shard_rows),
                "neutral": {"path": str(neutral_path), "sha256": neutral_sha, "rows": len(neutral_rows)},
                "role_key": {"path": str(role_path), "sha256": role_sha, "rows": len(role_rows)},
                "audio_files": sum(1 + int(row["command_audio_path"] is not None) for row in neutral_rows),
            }
            write_json_new(receipt_path, receipt)
            all_neutral.extend(neutral_rows)
            all_role_key.extend(role_rows)
            shard_artifacts.append(
                {"path": str(receipt_path), "sha256": sha256_file(receipt_path), "rows": len(neutral_rows)}
            )
            print(
                json.dumps(
                    {
                        "stage": "R3_stage_c_materialize_dev",
                        "shard": shard_index,
                        "completed_rows": len(all_neutral),
                        "total_rows": len(assignment),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if len(all_neutral) != int(spec["materialization"]["expected_rows"]):
            raise R3Failure(f"incomplete external-dev neutral manifest: {len(all_neutral)}")
        if len(all_role_key) != len(all_neutral):
            raise R3Failure("external-dev neutral/role-key row mismatch")
        if len({row["neutral_id"] for row in all_neutral}) != len(all_neutral):
            raise R3Failure("duplicate external-dev neutral ID")
        command_files = sum(row["command_audio_path"] is not None for row in all_neutral)
        if command_files != int(spec["materialization"]["expected_command_audio_files"]):
            raise R3Failure(f"external-dev command-audio count drift: {command_files}")
        wake_files = len(all_neutral)
        if wake_files != int(spec["materialization"]["expected_wake_audio_files"]):
            raise R3Failure(f"external-dev wake-audio count drift: {wake_files}")
        neutral_path = root / "materialization" / "R3_EXTERNAL_DEV_NEUTRAL_MANIFEST.jsonl"
        role_path = root / "materialization" / "R3_EXTERNAL_DEV_ROLE_KEY.jsonl"
        neutral_sha = write_jsonl_new(neutral_path, all_neutral)
        role_sha = write_jsonl_new(role_path, all_role_key)
        shared_gains = [
            float(trace[side]["shared_serialization_gain"])
            for trace in (row["materialization"] for row in all_role_key)
            for side in ("wake", "command")
            if side in trace
        ]
        sir_errors = [
            abs(float(side_trace["requested_sir_db"]) - float(side_trace["achieved_active_sir_db"]))
            for trace in (row["materialization"] for row in all_role_key)
            for side_trace in (trace.get("wake"), trace.get("command"))
            if side_trace is not None and "requested_sir_db" in side_trace
        ]
        overlap_errors = [
            abs(int(side_trace["desired_overlap_samples"]) - int(side_trace["actual_overlap_samples"]))
            for trace in (row["materialization"] for row in all_role_key)
            for side_trace in (trace.get("command"),)
            if side_trace is not None and "desired_overlap_samples" in side_trace
        ]
        conditions = Counter(str(row["condition"]) for row in all_role_key)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_EXTERNAL_DEV_MATERIALIZATION_RECEIPT",
            "execution_id": spec["execution_id"],
            "execution_spec_sha256": spec_sha,
            "status": "FULL_7200_EXTERNAL_DEV_NEUTRAL_INPUTS_MATERIALIZED",
            "created_at": utc_now(),
            "ctc_projection_receipt": {
                "path": str(ctc_receipt_path),
                "sha256": sha256_file(ctc_receipt_path),
                "items": len(projection_rows),
            },
            "neutral_manifest": {"path": str(neutral_path), "sha256": neutral_sha, "rows": len(all_neutral)},
            "role_key": {
                "path": str(role_path),
                "sha256": role_sha,
                "rows": len(all_role_key),
                "join_count": 0,
            },
            "shards": shard_artifacts,
            "condition_counts": dict(sorted(conditions.items())),
            "audio": {
                "wake_files": wake_files,
                "command_files": command_files,
                "total_files": wake_files + command_files,
                "sample_rate_hz": sample_rate,
                "subtype": spec["materialization"]["wav_subtype"],
                "shared_peak_limit": float(spec["materialization"]["shared_peak_limit"]),
                "minimum_shared_serialization_gain": min(shared_gains),
                "maximum_active_sir_absolute_error_db": max(sir_errors, default=0.0),
                "maximum_overlap_sample_error": max(overlap_errors, default=0),
            },
            "runtime_seconds": time.perf_counter() - started,
            "technical_failure_count": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(final_receipt_path, receipt)
        return receipt


def stage_c_status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    root = resolve(spec["output_root"])
    result: dict[str, Any] = {
        "execution_spec": {"path": str(path), "sha256": spec_sha},
        "output_root": str(root),
    }
    for key, name in (
        ("freeze", FREEZE_RECEIPT),
        ("ctc_projection", CTC_RECEIPT),
        ("materialization", MATERIALIZATION_RECEIPT),
    ):
        receipt_path = root / name
        result[key] = (
            {"path": str(receipt_path), "sha256": sha256_file(receipt_path), "receipt": load_json(receipt_path)}
            if receipt_path.is_file()
            else None
        )
    return result


def run_preparation(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    freeze_stage_c(spec_path)
    run_ctc_projection(spec_path)
    run_materialize_dev(spec_path)
    return stage_c_status(spec_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="XH-202615 R3 Stage C full external-dev preparation")
    parser.add_argument(
        "command",
        choices=["freeze", "ctc-project", "materialize-dev", "prepare-all", "status"],
    )
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "freeze":
        result = freeze_stage_c(args.spec)
    elif args.command == "ctc-project":
        result = run_ctc_projection(args.spec)
    elif args.command == "materialize-dev":
        result = run_materialize_dev(args.spec)
    elif args.command == "prepare-all":
        result = run_preparation(args.spec)
    else:
        result = stage_c_status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
