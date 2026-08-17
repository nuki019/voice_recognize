#!/usr/bin/env python3
"""Strict, standalone P1b timestamp-adapter verification.

This successor deliberately does not import or call the invalidated V29 P1
runner.  It uses CTC token-run indices produced by forced alignment, projects
those indices onto the *measured* source waveform duration, and rejects every
invalid boundary rather than clipping it.  This file performs no Dataset A
access and has no submission-path dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# Must be set before the first CUDA context/BLAS handle is created.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import soundfile as sf
import torch
import torchaudio


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b_wake_text_aligned_enrollment_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b_wake_text_aligned_successor"
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93")
FIRERED_CODE_ROOT = Path(r"D:\XH-202615_V27a_code\repo")
FIRERED_MODEL_ROOT = Path(r"D:\XH-202615_V27a_source_audit")
CAMPP_CHECKPOINT_SHA256 = "3388CF5FD3493C9AC9C69851D8E7A8BADCFB4F3DC631020C4961371646D5ADA8"
BLANK_ID = 0
HISTORY_PREFIXES = ("XH-202615_V25b", "XH-202615_V26b", "XH-202615_V27", "XH-202615_V28")
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".yml"}
SKIP_HISTORY_DIRS = {
    ".git",
    "__pycache__",
    "archives",
    "cache",
    "command_windows",
    "enrollment_segments",
    "generated_audio",
    "models",
    "node_modules",
    "repo",
    "runtime",
    "source_audio",
    "windows",
}
SPEAKER_RE = re.compile(r"\bSSB\d{4}\b", re.IGNORECASE)
AUDIO_BASENAME_RE = re.compile(r"\bSSB\d{8}\.wav\b", re.IGNORECASE)
SHA256_RE = re.compile(r"\b[A-Fa-f0-9]{64}\b")


class ValidationFailure(RuntimeError):
    """A protocol validity check failed; this is a scientific implementation No-Go."""


class InfrastructureFailure(RuntimeError):
    """A recoverable machine/runtime failure occurred before a scientific result."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def stable_int(*parts: object) -> int:
    value = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_write_new(path: Path, content: str) -> None:
    """Write exactly once; a pre-existing evidence file is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise InfrastructureFailure(f"refusing to overwrite existing artifact: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise InfrastructureFailure(f"artifact appeared during atomic write: {path}")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json_new(path: Path, value: Any) -> None:
    atomic_write_new(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_new(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows),
    )


def command_output(command: list[str]) -> str:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return result.stdout.strip()


def git_provenance() -> dict[str, Any]:
    return {
        "commit": command_output(["git", "rev-parse", "HEAD"]),
        "dirty": bool(command_output(["git", "status", "--porcelain"])),
        "dirty_diff_summary": command_output(["git", "diff", "--stat"]),
        "status_summary": command_output(["git", "status", "--short"]),
    }


def protected_hashes() -> dict[str, str]:
    paths = (
        REPO_ROOT / "src" / "infer.py",
        REPO_ROOT / "run_final.ps1",
        REPO_ROOT / "configs" / "speaker_aware_v5_post_block.yaml",
    )
    return {str(path.relative_to(REPO_ROOT)).replace("\\", "/"): sha256_file(path) for path in paths}


def hardware_provenance() -> dict[str, Any]:
    cuda_ready = bool(torch.cuda.is_available())
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "torch_version": torch.__version__,
        "torchaudio_version": getattr(torchaudio, "__version__", "unknown"),
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_ready,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ready else None,
        "gpu_properties": (
            {
                "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                "major": int(torch.cuda.get_device_properties(0).major),
                "minor": int(torch.cuda.get_device_properties(0).minor),
            }
            if cuda_ready
            else None
        ),
    }


def load_protocol() -> dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise InfrastructureFailure(f"protocol missing: {PROTOCOL_PATH}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b-wake-text-aligned-enrollment-successor-v1":
        raise ValidationFailure("unexpected P1b protocol ID")
    if protocol["timestamp_adapter"]["forbidden_legacy_method"] != "ctc_alignment_to_timestamp_fixed_10ms_times_subsampling":
        raise ValidationFailure("legacy timestamp method was not explicitly forbidden")
    if int(protocol["adapter_probe"]["wake_count"]) < 100:
        raise ValidationFailure("P1b probe must contain at least 100 wakes")
    return protocol


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)


def historical_roots() -> list[Path]:
    disk = Path("D:/")
    roots = [
        item
        for item in disk.iterdir()
        if item.is_dir() and item.name.startswith(HISTORY_PREFIXES)
    ]
    roots.append(REPO_ROOT / "outputs" / "v29_campaign")
    return sorted({path.resolve() for path in roots if path.exists()}, key=lambda path: str(path).lower())


def iter_history_text_files(root: Path) -> Iterable[Path]:
    for current, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name.lower() not in SKIP_HISTORY_DIRS]
        for name in sorted(names):
            path = Path(current) / name
            if path.suffix.lower() in TEXT_SUFFIXES and path.is_file() and path.stat().st_size <= 64 * 1024 * 1024:
                yield path


def build_history_exclusion_ledger(protocol: dict[str, Any]) -> dict[str, Any]:
    speakers: set[str] = set()
    audio_basenames: set[str] = set()
    hashes: set[str] = set()
    manifest_rows: list[dict[str, Any]] = []
    root_rows: list[dict[str, Any]] = []
    for root in historical_roots():
        count = 0
        matches = 0
        for path in iter_history_text_files(root):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError as error:
                raise InfrastructureFailure(f"cannot read historical ledger input {path}: {error}") from error
            file_speakers = sorted({value.upper() for value in SPEAKER_RE.findall(text)})
            file_audio = sorted({value.upper() for value in AUDIO_BASENAME_RE.findall(text)})
            file_hashes = sorted({value.upper() for value in SHA256_RE.findall(text)})
            speakers.update(file_speakers)
            audio_basenames.update(file_audio)
            hashes.update(file_hashes)
            count += 1
            if file_speakers or file_audio or file_hashes:
                matches += 1
                manifest_rows.append(
                    {
                        "path": str(path.resolve()),
                        "sha256": sha256_file(path),
                        "speaker_matches": len(file_speakers),
                        "audio_basename_matches": len(file_audio),
                        "sha256_token_matches": len(file_hashes),
                    }
                )
        root_rows.append(
            {
                "root": str(root),
                "text_files_scanned": count,
                "text_files_with_exclusion_identifiers": matches,
            }
        )
    if not speakers:
        raise ValidationFailure("historical ledger did not find any historical speaker identifier")
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "purpose": "safe_over_exclusion_of_all_historical_V25b_V26b_V27_V28_V29_external_test_assets",
        "roots": root_rows,
        "text_file_manifest": manifest_rows,
        "historical_speaker_ids": sorted(speakers),
        "historical_audio_basenames": sorted(audio_basenames),
        "historical_sha256_tokens": sorted(hashes),
        "counts": {
            "roots": len(root_rows),
            "text_files_with_identifiers": len(manifest_rows),
            "speaker_ids": len(speakers),
            "audio_basenames": len(audio_basenames),
            "sha256_tokens": len(hashes),
        },
    }


def official_transcripts() -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for partition in ("train", "test"):
        path = SOURCE_ROOT / partition / "content.txt"
        if not path.is_file():
            raise InfrastructureFailure(f"official transcript missing: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            filename, text = line.split("\t", 1)
            cleaned = "".join(character for character in text if "\u4e00" <= character <= "\u9fff")
            if cleaned:
                transcripts[filename] = cleaned
    return transcripts


def prepare_probe_rows(protocol: dict[str, Any], ledger: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if SOURCE_ROOT != Path(protocol["source"]["source_root"]):
        raise ValidationFailure("source root drifted from frozen protocol")
    transcripts = official_transcripts()
    exclusion_speakers = set(ledger["historical_speaker_ids"])
    exclusion_audio = set(ledger["historical_audio_basenames"])
    exclusion_hashes = set(ledger["historical_sha256_tokens"])
    required = int(protocol["adapter_probe"]["wake_count"])
    minimum_duration = float(protocol["adapter_probe"]["minimum_source_duration_seconds"])
    minimum_chars = int(protocol["adapter_probe"]["minimum_cjk_characters"])
    seed = int(protocol["adapter_probe"]["selection_seed"])
    speakers: list[tuple[str, Path, str]] = []
    for partition in protocol["source"]["allowed_partitions"]:
        wav_root = SOURCE_ROOT / partition / "wav"
        if not wav_root.is_dir():
            raise InfrastructureFailure(f"AISHELL-3 wav root missing: {wav_root}")
        for directory in wav_root.iterdir():
            if directory.is_dir() and directory.name.upper() not in exclusion_speakers:
                speakers.append((directory.name.upper(), directory, str(partition)))
    selected: list[dict[str, Any]] = []
    counts = {"candidate_speakers": len(speakers), "historical_speaker_excluded": len(exclusion_speakers), "eligible_speakers": 0}
    for speaker, directory, partition in sorted(speakers, key=lambda item: stable_int(seed, "speaker", item[0])):
        candidates: list[dict[str, Any]] = []
        paths = sorted(directory.glob("*.wav"), key=lambda path: stable_int(seed, speaker, path.name))
        for audio_path in paths:
            if audio_path.name.upper() in exclusion_audio:
                continue
            text = transcripts.get(audio_path.name, "")
            if len(text) < minimum_chars:
                continue
            info = sf.info(audio_path)
            if info.frames <= 0 or info.samplerate <= 0:
                continue
            duration = float(info.frames / info.samplerate)
            if duration < minimum_duration:
                continue
            digest = sha256_file(audio_path)
            if digest in exclusion_hashes:
                continue
            candidates.append(
                {
                    "speaker_id": speaker,
                    "wake_audio": str(audio_path.resolve()),
                    "wake_audio_sha256": digest,
                    "wake_text": text,
                    "duration_seconds": round(duration, 9),
                    "sample_rate": int(info.samplerate),
                    "source_partition": partition,
                }
            )
        if candidates:
            counts["eligible_speakers"] += 1
            chosen = candidates[0]
            chosen["row_id"] = f"p1b_adapter_{len(selected):03d}"
            selected.append(chosen)
        if len(selected) >= required:
            break
    if len(selected) != required:
        raise ValidationFailure(f"only {len(selected)} non-historical wakes available; required {required}")
    if len({row["speaker_id"] for row in selected}) != required:
        raise ValidationFailure("P1b adapter probe must contain one wake per speaker")
    for row in selected:
        if row["speaker_id"] in exclusion_speakers:
            raise ValidationFailure("historical speaker entered adapter probe")
        if Path(row["wake_audio"]).name.upper() in exclusion_audio:
            raise ValidationFailure("historical audio basename entered adapter probe")
        if row["wake_audio_sha256"] in exclusion_hashes:
            raise ValidationFailure("historical audio hash entered adapter probe")
    return selected, counts


def ctc_token_runs(alignment_ids: list[int], blank_id: int = BLANK_ID) -> list[dict[str, int]]:
    """Return one CTC frame run per nonblank, collapsed target token."""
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
        if active_token == token:
            continue
        if active_token is not None:
            runs.append({"token_id": active_token, "frame_start": active_start, "frame_end": index})
        active_token = token
        active_start = index
    if active_token is not None:
        runs.append({"token_id": active_token, "frame_start": active_start, "frame_end": len(alignment_ids)})
    return runs


def frame_span_to_seconds(frame_start: int, frame_end: int, frame_count: int, waveform_duration: float) -> tuple[float, float]:
    """Map already-aligned CTC frame bounds to the measured waveform clock.

    This is not an equal-duration text fallback: token frame locations still
    come solely from CTC forced alignment.  The mapping only replaces the
    known-invalid fixed 10 ms/subsampling clock with the true source duration.
    """
    if frame_count <= 0 or waveform_duration <= 0.0:
        raise ValidationFailure("nonpositive encoder frame count or waveform duration")
    if not 0 <= frame_start < frame_end <= frame_count:
        raise ValidationFailure("CTC token frame bounds are invalid")
    return (
        float(frame_start) * waveform_duration / float(frame_count),
        float(frame_end) * waveform_duration / float(frame_count),
    )


def token_spans_from_alignment(
    alignment_ids: list[int],
    target_ids: list[int],
    tokens: list[str],
    waveform_duration: float,
    tolerance_seconds: float,
) -> list[dict[str, Any]]:
    if len(tokens) != len(target_ids) or not target_ids:
        raise ValidationFailure("token text/ID sequence is empty or mismatched")
    runs = ctc_token_runs(alignment_ids, blank_id=BLANK_ID)
    run_ids = [run["token_id"] for run in runs]
    if run_ids != target_ids:
        raise ValidationFailure("forced CTC alignment collapse does not exactly equal wake target IDs")
    spans: list[dict[str, Any]] = []
    previous_end = 0.0
    for index, (run, token, token_id) in enumerate(zip(runs, tokens, target_ids, strict=True)):
        start_s, end_s = frame_span_to_seconds(
            run["frame_start"], run["frame_end"], len(alignment_ids), waveform_duration
        )
        if not (0.0 <= start_s < end_s <= waveform_duration + tolerance_seconds):
            raise ValidationFailure(f"timestamp out of bounds for token index {index}")
        if start_s + 1e-9 < previous_end:
            raise ValidationFailure(f"nonmonotonic token timestamps at token index {index}")
        spans.append(
            {
                "token_index": index,
                "token": str(token),
                "token_id": int(token_id),
                "frame_start": int(run["frame_start"]),
                "frame_end": int(run["frame_end"]),
                "start_seconds": round(start_s, 9),
                "end_seconds": round(end_s, 9),
            }
        )
        previous_end = end_s
    return spans


def choose_three_segments(token_spans: list[dict[str, Any]], minimum_seconds: float) -> list[dict[str, Any]] | None:
    if len(token_spans) < 2:
        return None
    full_start = float(token_spans[0]["start_seconds"])
    full_end = float(token_spans[-1]["end_seconds"])
    candidates: list[tuple[float, int, list[dict[str, Any]]]] = []
    for split in range(1, len(token_spans)):
        left_end = float(token_spans[split - 1]["end_seconds"])
        right_start = float(token_spans[split]["start_seconds"])
        left_duration = left_end - full_start
        right_duration = full_end - right_start
        if left_duration >= minimum_seconds and right_duration >= minimum_seconds:
            segments = [
                {"segment_id": "full", "token_start": 0, "token_end": len(token_spans), "start_seconds": full_start, "end_seconds": full_end},
                {"segment_id": "left_tokens", "token_start": 0, "token_end": split, "start_seconds": full_start, "end_seconds": left_end},
                {"segment_id": "right_tokens", "token_start": split, "token_end": len(token_spans), "start_seconds": right_start, "end_seconds": full_end},
            ]
            candidates.append((abs(split - len(token_spans) / 2.0), split, segments))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (item[0], item[1]))[0][2]


def load_firered() -> Any:
    if not torch.cuda.is_available():
        raise InfrastructureFailure("P1b strict timestamp adapter requires CUDA")
    if not (FIRERED_CODE_ROOT / "fireredasr2s").is_dir() or not FIRERED_MODEL_ROOT.is_dir():
        raise InfrastructureFailure("frozen FireRed code or model root is unavailable")
    sys.path.insert(0, str(FIRERED_CODE_ROOT / "fireredasr2s"))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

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
    model = FireRedAsr2.from_pretrained("aed", str(FIRERED_MODEL_ROOT), config)
    model.model.eval()
    return model


@torch.no_grad()
def strict_forced_align(model: Any, row: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    source = Path(row["wake_audio"])
    if not source.is_file():
        raise InfrastructureFailure(f"adapter wake source disappeared: {source}")
    info = sf.info(source)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValidationFailure(f"invalid waveform metadata: {source}")
    actual_duration = float(info.frames / info.samplerate)
    if sha256_file(source) != row["wake_audio_sha256"]:
        raise ValidationFailure(f"wake audio hash drift: {row['row_id']}")
    feats, lengths, _, _, _ = model.feat_extractor([str(source)], [str(row["row_id"])])
    if feats is None:
        raise ValidationFailure(f"FireRed feature extraction failed: {row['row_id']}")
    feats = feats.cuda()
    lengths = lengths.cuda()
    if model.config.use_half:
        feats = feats.bfloat16() if torch.cuda.is_bf16_supported() else feats.half()
    enc_outputs, enc_lengths, _ = model.model.encoder(feats, lengths)
    logits = model.model.ctc(enc_outputs).float()
    tokens, target_ids_raw = model.tokenizer.tokenize(str(row["wake_text"]), replace_punc=True)
    target_ids = [int(value) for value in target_ids_raw]
    tokens = [str(value) for value in tokens]
    if any(value == BLANK_ID for value in target_ids):
        raise ValidationFailure(f"wake text yielded blank CTC target: {row['row_id']}")
    encoder_frames = int(enc_lengths[0].item())
    if not target_ids or len(target_ids) > encoder_frames:
        raise ValidationFailure(f"invalid CTC target/frame relation: {row['row_id']}")
    nlogits = logits[0, :encoder_frames].contiguous()
    target = torch.tensor(target_ids, dtype=torch.long, device=nlogits.device)
    alignment, _ = torchaudio.functional.forced_align(
        nlogits.unsqueeze(0), target.unsqueeze(0), blank=BLANK_ID
    )
    alignment_ids = [int(value) for value in alignment[0].detach().cpu().tolist()]
    token_spans = token_spans_from_alignment(
        alignment_ids,
        target_ids,
        tokens,
        actual_duration,
        float(protocol["timestamp_adapter"]["timestamp_tolerance_seconds"]),
    )
    segments = choose_three_segments(
        token_spans, float(protocol["adapter_probe"]["minimum_token_subsegment_seconds"])
    )
    return {
        "row_id": str(row["row_id"]),
        "speaker_id": str(row["speaker_id"]),
        "wake_audio": str(source.resolve()),
        "wake_audio_sha256": str(row["wake_audio_sha256"]),
        "wake_text_sha256": sha256_bytes(str(row["wake_text"]).encode("utf-8")),
        "waveform_frames": int(info.frames),
        "sample_rate": int(info.samplerate),
        "waveform_duration_seconds": round(actual_duration, 9),
        "encoder_frame_count": encoder_frames,
        "frame_clock": "encoder_frame_index_scaled_to_verified_waveform_duration",
        "legacy_fixed_clock_used": False,
        "token_spans": token_spans,
        "all_token_bounds_valid": True,
        "all_token_order_monotonic": True,
        "silent_clipping_used": False,
        "three_segments": segments,
        "three_segments_eligible": segments is not None,
    }


def write_segment_without_clipping(source: Path, output: Path, start_seconds: float, end_seconds: float) -> dict[str, Any]:
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.asarray(audio).mean(axis=1)
    waveform = np.asarray(audio, dtype=np.float32)
    start_sample = int(round(start_seconds * sample_rate))
    end_sample = int(round(end_seconds * sample_rate))
    if start_sample < 0 or end_sample > waveform.size or end_sample <= start_sample:
        raise ValidationFailure(f"segment would require silent clipping: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise InfrastructureFailure(f"refusing to overwrite segment: {output}")
    sf.write(output, waveform[start_sample:end_sample], sample_rate, subtype="PCM_16")
    return {
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "start_sample": start_sample,
        "end_sample": end_sample,
        "sample_rate": int(sample_rate),
        "duration_seconds": round((end_sample - start_sample) / sample_rate, 9),
    }


def export_segments(alignments: list[dict[str, Any]], protocol: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    expected = int(protocol["adapter_probe"]["required_three_segment_rows"])
    if sum(bool(item["three_segments_eligible"]) for item in alignments) != expected:
        raise ValidationFailure("not every registered adapter wake produced full plus two valid token segments")
    for alignment in alignments:
        segments = alignment["three_segments"]
        if not isinstance(segments, list) or len(segments) != 3:
            raise ValidationFailure(f"missing registered three segments: {alignment['row_id']}")
        source = Path(alignment["wake_audio"])
        file_hashes: set[str] = set()
        boundaries: set[tuple[int, int]] = set()
        for segment in segments:
            target = OUTPUT_ROOT / "segments" / alignment["row_id"] / f"{segment['segment_id']}.wav"
            result = write_segment_without_clipping(
                source,
                target,
                float(segment["start_seconds"]),
                float(segment["end_seconds"]),
            )
            if result["sha256"] in file_hashes:
                raise ValidationFailure(f"duplicate segment audio hash: {alignment['row_id']}")
            boundary = (int(result["start_sample"]), int(result["end_sample"]))
            if boundary in boundaries:
                raise ValidationFailure(f"duplicate segment bounds: {alignment['row_id']}")
            file_hashes.add(result["sha256"])
            boundaries.add(boundary)
            rows.append(
                {
                    "row_id": alignment["row_id"],
                    "speaker_id": alignment["speaker_id"],
                    "segment_id": segment["segment_id"],
                    "token_start": segment["token_start"],
                    "token_end": segment["token_end"],
                    "requested_start_seconds": segment["start_seconds"],
                    "requested_end_seconds": segment["end_seconds"],
                    **result,
                }
            )
    if len(rows) != expected * 3:
        raise ValidationFailure("segment export count differs from registered full-plus-two protocol")
    return rows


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
def embed_segments(model: Any, segment_rows: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    records: list[dict[str, Any]] = []
    vectors: dict[str, np.ndarray] = {}
    for row in segment_rows:
        set_determinism(seed)
        path = Path(row["path"])
        output = model.generate(input=[str(path)], disable_pbar=True)
        if not isinstance(output, list) or len(output) != 1 or not isinstance(output[0], dict):
            raise ValidationFailure(f"CAM++ output schema mismatch: {path}")
        item = output[0]
        if "spk_embedding" not in item:
            raise ValidationFailure(f"CAM++ missing speaker embedding: {path}")
        value = item["spk_embedding"]
        if not hasattr(value, "detach"):
            raise ValidationFailure(f"CAM++ embedding tensor missing: {path}")
        vector = np.ascontiguousarray(value.detach().float().squeeze(0).cpu().numpy(), dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValidationFailure(f"CAM++ embedding invalid: {path}")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            raise ValidationFailure(f"CAM++ embedding has zero norm: {path}")
        normalized = np.ascontiguousarray(vector / norm, dtype=np.float32)
        key = str(path.resolve())
        vectors[key] = normalized
        records.append(
            {
                "row_id": row["row_id"],
                "segment_id": row["segment_id"],
                "path": key,
                "segment_sha256": row["sha256"],
                "dimension": int(vector.size),
                "raw_float32_sha256": sha256_bytes(vector.tobytes(order="C")),
                "normalized_float32_sha256": sha256_bytes(normalized.tobytes(order="C")),
                "l2_norm": norm,
                "finite": True,
            }
        )
    return records, vectors


def model_manifest() -> dict[str, Any]:
    files = []
    for name in ("model.pth.tar", "train_bpe1000.model", "cmvn.ark", "configuration.json", "dict.txt"):
        path = FIRERED_MODEL_ROOT / name
        if not path.is_file():
            raise InfrastructureFailure(f"frozen FireRed asset missing: {path}")
        files.append({"relative_path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return {
        "fire_red_code_root": str(FIRERED_CODE_ROOT),
        "fire_red_model_root": str(FIRERED_MODEL_ROOT),
        "files": files,
        "files_canonical_sha256": sha256_bytes(canonical_json(files).encode("utf-8")),
        "campplus_checkpoint_sha256": CAMPP_CHECKPOINT_SHA256,
    }


def make_initial_receipt(protocol: dict[str, Any], writer_id: str) -> dict[str, Any]:
    legacy = {
        "old_protocol_sha256": sha256_file(REPO_ROOT / "configs" / "v29_p1_external_enrollment_protocol.json"),
        "old_runner_sha256": sha256_file(REPO_ROOT / "src" / "v29_p1_enrollment_eval.py"),
        "invalidated_defects": [
            "fixed-clock CTC timestamps could exceed waveform duration and were silently clipped",
            "short token groups could fall back to a full span",
            "segment output naming by speaker overwrote multi-wake prototypes",
            "closed-set real-speaker prototype comparison leaked evaluation identity",
            "clean downstream CER and repeat-exact hard gates were not enforced",
            "historical test/wake reuse and hard-coded receipt timestamps",
        ],
    }
    return {
        "schema_version": 1,
        "artifact_type": "v29_p1b_successor_initialization_receipt",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "P1B_TIMESTAMP_ADAPTER_ACTIVE",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "legacy": legacy,
        "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "active"},
        "provenance": {
            "git": git_provenance(),
            "protected_file_sha256": protected_hashes(),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
            "environment": hardware_provenance(),
            "model": model_manifest(),
        },
        "declared_input_policy": {
            "source": "only official AISHELL-3 audio and transcripts plus historical external manifests for exclusion",
            "dataset_a_labels_read": False,
            "commands_from_dev_read": False,
            "old_neg_jsonl_read": False,
            "manual_listening_labels_read": False,
        },
    }


def write_terminal_state(status: str, writer_id: str) -> None:
    write_json_new(
        OUTPUT_ROOT / "WRITER_FINAL_STATE.json",
        {
            "protocol_id": "XH-202615-V29-P1b-wake-text-aligned-enrollment-successor-v1",
            "writer_id": writer_id,
            "state": "closed",
            "status": status,
            "closed_at": utc_now(),
            "a_access_count": 0,
        },
    )


def write_validation_no_go(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    receipt = {
        "schema_version": 1,
        "artifact_type": "V29_P1B_IMPLEMENTATION_INVALID_NO_GO",
        "protocol_id": protocol["protocol_id"],
        "status": "IMPLEMENTATION_INVALID_NO_GO",
        "decision": "NO_GO",
        "created_at": utc_now(),
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "failed_stage": "STRICT_TIMESTAMP_ADAPTER",
        "failure": {"type": type(error).__name__, "message": str(error)},
        "prohibition": "do not construct dev/test or tune any enrollment rule under this P1b protocol",
        "next_route": "new independently registered enrollment implementation after root-cause review; no Dataset A access",
        "provenance": {
            "git": git_provenance(),
            "protected_file_sha256": protected_hashes(),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
    }
    write_json_new(OUTPUT_ROOT / "V29_P1B_IMPLEMENTATION_INVALID_NO_GO.json", receipt)
    write_terminal_state(receipt["status"], writer_id)


def verify_timestamp_adapter(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise InfrastructureFailure(f"P1b output root already exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    lock = {
        "protocol_id": protocol["protocol_id"],
        "writer_id": writer_id,
        "pid": os.getpid(),
        "started_at": utc_now(),
        "stage": "strict_timestamp_adapter",
        "state": "active_single_writer",
        "a_access_count": 0,
    }
    write_json_new(OUTPUT_ROOT / "WRITER.lock", lock)
    write_json_new(OUTPUT_ROOT / "P1B_SUCCESSOR_INITIALIZATION_RECEIPT.json", make_initial_receipt(protocol, writer_id))
    try:
        ledger = build_history_exclusion_ledger(protocol)
        write_json_new(OUTPUT_ROOT / "P1B_HISTORICAL_EXCLUSION_LEDGER.json", ledger)
        probe_rows, selection_counts = prepare_probe_rows(protocol, ledger)
        write_jsonl_new(OUTPUT_ROOT / "adapter_probe_manifest.jsonl", probe_rows)
        prepare_receipt = {
            "schema_version": 1,
            "artifact_type": "v29_p1b_timestamp_adapter_prepare_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B_TIMESTAMP_ADAPTER_PREPARED",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "historical_exclusion_ledger": {
                "path": "P1B_HISTORICAL_EXCLUSION_LEDGER.json",
                "sha256": sha256_file(OUTPUT_ROOT / "P1B_HISTORICAL_EXCLUSION_LEDGER.json"),
                "counts": ledger["counts"],
            },
            "probe_manifest": {
                "path": "adapter_probe_manifest.jsonl",
                "sha256": sha256_file(OUTPUT_ROOT / "adapter_probe_manifest.jsonl"),
                "rows": len(probe_rows),
                "unique_speakers": len({row["speaker_id"] for row in probe_rows}),
                "selection_counts": selection_counts,
            },
            "no_historical_overlap": True,
            "next_action": "execute exactly two deterministic alignment passes and two deterministic CAM++ embedding passes",
            "provenance": {
                "git": git_provenance(),
                "protected_file_sha256": protected_hashes(),
                "protocol_sha256": sha256_file(PROTOCOL_PATH),
                "runner_sha256": sha256_file(Path(__file__)),
            },
        }
        write_json_new(OUTPUT_ROOT / "P1B_TIMESTAMP_ADAPTER_PREPARE_RECEIPT.json", prepare_receipt)

        seed = int(protocol["determinism"]["seed"])
        set_determinism(seed)
        model = load_firered()
        alignment_runs: list[list[dict[str, Any]]] = []
        for run_index in range(int(protocol["determinism"]["repeat_alignment_runs"])):
            set_determinism(seed)
            run_rows = [strict_forced_align(model, row, protocol) for row in probe_rows]
            alignment_runs.append(run_rows)
            write_jsonl_new(OUTPUT_ROOT / f"alignment_run_{run_index + 1}.jsonl", run_rows)
        if len(alignment_runs) != 2 or canonical_json(alignment_runs[0]) != canonical_json(alignment_runs[1]):
            raise ValidationFailure("two forced-alignment structured outputs are not exactly identical")
        segment_rows = export_segments(alignment_runs[0], protocol)
        write_jsonl_new(OUTPUT_ROOT / "segments_manifest.jsonl", segment_rows)

        campplus = load_campplus()
        embedding_runs: list[list[dict[str, Any]]] = []
        vector_runs: list[dict[str, np.ndarray]] = []
        for run_index in range(int(protocol["determinism"]["repeat_embedding_runs"])):
            records, vectors = embed_segments(campplus, segment_rows, seed)
            embedding_runs.append(records)
            vector_runs.append(vectors)
            write_jsonl_new(OUTPUT_ROOT / f"embedding_run_{run_index + 1}.jsonl", records)
        if len(embedding_runs) != 2 or canonical_json(embedding_runs[0]) != canonical_json(embedding_runs[1]):
            raise ValidationFailure("two CAM++ embedding structured outputs are not exactly identical")
        for path in sorted(vector_runs[0]):
            if path not in vector_runs[1] or not np.array_equal(vector_runs[0][path], vector_runs[1][path]):
                raise ValidationFailure(f"CAM++ float32 embedding bytes changed between repeats: {path}")

        pass_receipt = {
            "schema_version": 1,
            "artifact_type": "v29_p1b_timestamp_adapter_pass_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B_TIMESTAMP_ADAPTER_PASS_TO_EXTERNAL_DATA_PREPARE",
            "decision": "PASS",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "validation": {
                "registered_wakes": len(probe_rows),
                "registered_unique_speakers": len({row["speaker_id"] for row in probe_rows}),
                "token_count": sum(len(row["token_spans"]) for row in alignment_runs[0]),
                "all_token_bounds_valid": all(row["all_token_bounds_valid"] for row in alignment_runs[0]),
                "all_token_order_monotonic": all(row["all_token_order_monotonic"] for row in alignment_runs[0]),
                "silent_clipping_used": any(row["silent_clipping_used"] for row in alignment_runs[0]),
                "three_segment_rows": sum(bool(row["three_segments_eligible"]) for row in alignment_runs[0]),
                "segment_rows": len(segment_rows),
                "alignment_repeat_exact": True,
                "embedding_repeat_exact": True,
                "embedding_float32_bytes_exact": True,
            },
            "artifacts": {
                name: {"path": name, "sha256": sha256_file(OUTPUT_ROOT / name)}
                for name in (
                    "P1B_HISTORICAL_EXCLUSION_LEDGER.json",
                    "adapter_probe_manifest.jsonl",
                    "alignment_run_1.jsonl",
                    "alignment_run_2.jsonl",
                    "segments_manifest.jsonl",
                    "embedding_run_1.jsonl",
                    "embedding_run_2.jsonl",
                )
            },
            "provenance": {
                "git": git_provenance(),
                "protected_file_sha256": protected_hashes(),
                "protocol_sha256": sha256_file(PROTOCOL_PATH),
                "runner_sha256": sha256_file(Path(__file__)),
                "environment": hardware_provenance(),
                "model": model_manifest(),
            },
            "next_action": "freeze the ledger and construct a new 60+60 speaker, source-disjoint external dev/test; no old P1 test reuse and no Dataset A",
        }
        write_json_new(OUTPUT_ROOT / "P1B_TIMESTAMP_ADAPTER_PASS_RECEIPT.json", pass_receipt)
        closure = {
            "schema_version": 1,
            "artifact_type": "v29_p1b_timestamp_adapter_closure_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": pass_receipt["status"],
            "decision": "PASS_TO_EXTERNAL_DATA_PREPARE_ONLY",
            "a_access_count": 0,
            "adapter_pass_receipt": {
                "path": "P1B_TIMESTAMP_ADAPTER_PASS_RECEIPT.json",
                "sha256": sha256_file(OUTPUT_ROOT / "P1B_TIMESTAMP_ADAPTER_PASS_RECEIPT.json"),
            },
            "guard": "This is adapter validation only; it is not a P1b dev/test metric, P2 approval, or Dataset A authorization.",
            "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
        }
        write_json_new(OUTPUT_ROOT / "P1B_TIMESTAMP_ADAPTER_CLOSURE_RECEIPT.json", closure)
        write_terminal_state(pass_receipt["status"], writer_id)
        return 0
    except ValidationFailure as error:
        write_validation_no_go(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = verify_timestamp_adapter(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
