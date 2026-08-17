"""V41e: content-selected-only enrollment tracker on new AISHELL-1 speakers.

The implementation deliberately reuses the expensive, receipt-bearing V41b
separation/ASR/embedding stages, but replaces its learned presence head.  The
online decision is a small frozen rule: both CAM++ and ERes2NetV2 must match
the wake-text-selected separated wake track on the same command track for at
least two consecutive windows.  Raw wake embeddings are never consulted.
"""
from __future__ import annotations

import argparse
import copy
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import soundfile as sf

from . import v41b_chinese_enrollment_tracker as core


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v41e_aishell1_content_selected_tracker.json"
PROTOCOL_ID = "XH-202615-V41e-AISHELL1-content-selected-only-tracker-v1"
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


class V41eFailure(RuntimeError):
    pass


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    return core.sha256_file(path, block_size)


def output_root(cfg: dict[str, Any]) -> Path:
    path = resolve(cfg["output"]["root"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _runtime_split_path(cfg: dict[str, Any]) -> Path:
    return output_root(cfg) / "source" / "V41E_SPEAKER_SPLIT.json"


def _verify_file(path: Path, expected_hash: str, expected_bytes: int | None = None) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if expected_bytes is not None and path.stat().st_size != int(expected_bytes):
        raise V41eFailure(f"byte-size drift: {path}: {path.stat().st_size} != {expected_bytes}")
    actual = sha256_file(path)
    if actual != str(expected_hash).upper():
        raise V41eFailure(f"SHA256 drift: {path}: {actual} != {expected_hash}")


def load_protocol(path: Path, *, verify_inputs: bool = True) -> dict[str, Any]:
    cfg = read_json(path.resolve())
    if cfg.get("protocol_id") != PROTOCOL_ID:
        raise V41eFailure("unexpected V41e protocol id")
    if bool(cfg["wake_track"]["raw_wake_embedding_allowed"]):
        raise V41eFailure("V41e forbids raw-wake enrollment")
    family = cfg["fixed_rule_family"]
    campp = list(map(float, family["campp_selected_track_thresholds"]))
    eres = list(map(float, family["eres_selected_track_thresholds"]))
    if not bool(family["paired_thresholds_only"]) or campp != eres or campp != sorted(set(campp)):
        raise V41eFailure("V41e threshold family must be unique paired thresholds")
    if int(family["minimum_consecutive_windows"]) != 2:
        raise V41eFailure("V41e frozen temporal rule drift")
    if not bool(family["raw_wake_score_forbidden"]):
        raise V41eFailure("V41e raw-wake score prohibition drift")
    if verify_inputs:
        for relative, expected in cfg["protected_files"].items():
            _verify_file(resolve(relative), expected)
        models = cfg["models"]
        for key in ("mossformer_checkpoint", "eres_checkpoint", "campp_checkpoint"):
            _verify_file(resolve(models[key]), models[f"{key}_sha256"])
    split_path = _runtime_split_path(cfg)
    if split_path.is_file():
        split = read_json(split_path)
        cfg["calibration"] = {
            "expected_rows": int(cfg["splits"]["calibration"]["rows"]),
            "expected_speakers": int(cfg["speaker_split"]["dev_speakers"]),
            "recipes": str(output_root(cfg) / cfg["output"]["calibration_manifest"]),
            "wakes": str(output_root(cfg) / cfg["output"]["calibration_wakes"]),
        }
        cfg["virgin_test"] = {
            "seed": int(cfg["speaker_split"]["seed"]) + 1,
            "speakers": list(map(str, split["test_speakers"])),
            "rows": int(cfg["splits"]["virgin_test"]["rows"]),
            "conditions": cfg["splits"]["virgin_test"]["conditions"],
            "wake_files_per_speaker": int(cfg["materialization"]["wake_files_per_speaker"]),
            "sir_db_cycle": cfg["materialization"]["sir_db_cycle"],
            "overlap_fraction_cycle": cfg["materialization"]["overlap_fraction_cycle"],
            "source_file_reuse_max": int(cfg["materialization"]["source_file_reuse_max"]),
        }
    return cfg


@contextmanager
def core_v41e_context() -> Iterator[None]:
    old_id = core.PROTOCOL_ID
    old_loader = core.load_protocol
    core.PROTOCOL_ID = PROTOCOL_ID
    core.load_protocol = load_protocol
    try:
        yield
    finally:
        core.PROTOCOL_ID = old_id
        core.load_protocol = old_loader


def _download(url: str, destination: Path, expected_bytes: int, expected_hash: str) -> None:
    if destination.is_file():
        _verify_file(destination, expected_hash, expected_bytes)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    sequential_partial = destination.with_suffix(destination.suffix + ".partial")
    if sequential_partial.exists():
        legacy = sequential_partial.with_name(
            sequential_partial.name + f".interrupted_sequential_{int(time.time())}"
        )
        os.replace(sequential_partial, legacy)
    part_size = 128 * 1024 * 1024
    ranges = [
        (index, start, min(expected_bytes - 1, start + part_size - 1))
        for index, start in enumerate(range(0, expected_bytes, part_size))
    ]
    parts_root = destination.with_name(destination.name + ".parts")
    parts_root.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[int, int, int]) -> tuple[int, Path]:
        index, start, end = item
        part = parts_root / f"{index:05d}_{start:012d}_{end:012d}.part"
        wanted = end - start + 1
        if part.is_file() and part.stat().st_size == wanted:
            return index, part
        temporary = part.with_suffix(".partial")
        prefix = f"{index:05d}_{start:012d}_{end:012d}.partial"
        candidates = [
            path
            for path in parts_root.glob(prefix + "*")
            if path.is_file() and ".resume_" not in path.name
        ]
        if candidates:
            best = max(candidates, key=lambda path: path.stat().st_size)
            if best != temporary:
                if temporary.exists():
                    stale = temporary.with_name(temporary.name + f".shorter_{int(time.time())}_{os.getpid()}")
                    os.replace(temporary, stale)
                os.replace(best, temporary)
        if temporary.exists() and temporary.stat().st_size > wanted:
            raise V41eFailure(f"range partial exceeds contract: {temporary}")
        no_progress = 0
        while not temporary.exists() or temporary.stat().st_size < wanted:
            have = temporary.stat().st_size if temporary.exists() else 0
            request_start = start + have
            resume_piece = temporary.with_name(temporary.name + f".resume_{os.getpid()}")
            if resume_piece.exists():
                stale = resume_piece.with_name(resume_piece.name + f".stale_{int(time.time())}")
                os.replace(resume_piece, stale)
            command = [
                "curl.exe",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "2",
                "--retry-all-errors",
                "--connect-timeout",
                "20",
                "--max-time",
                "300",
                "--range",
                f"{request_start}-{end}",
                "--output",
                str(resume_piece),
                url,
            ]
            completed = subprocess.run(command, check=False)
            gained = resume_piece.stat().st_size if resume_piece.exists() else 0
            if gained > wanted - have:
                raise V41eFailure(f"resume response exceeds requested range: {resume_piece}")
            if gained:
                mode = "ab" if temporary.exists() else "wb"
                with temporary.open(mode) as target, resume_piece.open("rb") as source:
                    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                resume_piece.unlink()
                no_progress = 0
            else:
                no_progress += 1
                if resume_piece.exists():
                    resume_piece.unlink()
                if no_progress >= 10:
                    raise V41eFailure(
                        f"range download made no progress after retries: {request_start}-{end}; exit={completed.returncode}"
                    )
                time.sleep(min(30, no_progress * 2))
        if temporary.stat().st_size != wanted:
            raise V41eFailure(f"range byte-size drift: {temporary}: {temporary.stat().st_size} != {wanted}")
        os.replace(temporary, part)
        return index, part

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(ranges))) as executor:
        futures = [executor.submit(fetch, item) for item in ranges]
        for future in concurrent.futures.as_completed(futures):
            index, _ = future.result()
            completed += 1
            print(f"V41e source ranges {completed}/{len(ranges)} (part {index})", flush=True)
    parts = [parts_root / f"{index:05d}_{start:012d}_{end:012d}.part" for index, start, end in ranges]
    assembling = destination.with_name(destination.name + ".assembling")
    if assembling.exists():
        stale = assembling.with_name(assembling.name + f".stale_{int(time.time())}")
        os.replace(assembling, stale)
    with assembling.open("wb") as target:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    _verify_file(assembling, expected_hash, expected_bytes)
    os.replace(assembling, destination)
    resolved_parts = parts_root.resolve()
    if resolved_parts.parent != destination.parent.resolve() or resolved_parts.name != destination.name + ".parts":
        raise V41eFailure(f"unsafe temporary part cleanup target: {resolved_parts}")
    shutil.rmtree(resolved_parts)


def _speaker_archive_metadata(path: Path) -> dict[str, Any]:
    speaker = path.name.split(".", 1)[0]
    with tarfile.open(path, "r:gz") as handle:
        members = handle.getmembers()
    if not members:
        raise V41eFailure(f"empty nested AISHELL-1 speaker archive: {path}")
    roots: set[tuple[str, str]] = set()
    for member in members:
        normalized = member.name.replace("\\", "/").strip("/")
        parts = normalized.split("/")
        if len(parts) < 2 or parts[0] not in {"train", "dev", "test"} or parts[1] != speaker:
            raise V41eFailure(f"unexpected nested AISHELL-1 member path: {path}: {member.name}")
        if any(part in {"", ".", ".."} for part in parts) or member.issym() or member.islnk():
            raise V41eFailure(f"unsafe nested AISHELL-1 member: {path}: {member.name}")
        roots.add((parts[0], parts[1]))
    if len(roots) != 1:
        raise V41eFailure(f"nested AISHELL-1 archive spans multiple roots: {path}: {sorted(roots)}")
    partition, archive_speaker = next(iter(roots))
    wav_members = sum(member.isfile() and member.name.lower().endswith(".wav") for member in members)
    return {
        "speaker_id": archive_speaker,
        "partition": partition,
        "archive_name": path.name,
        "archive_bytes": path.stat().st_size,
        "wav_members": int(wav_members),
    }


def _extract_official_train_speaker_archives(extract_root: Path) -> dict[str, Any]:
    wav_root = extract_root / "data_aishell" / "wav"
    archives = sorted(wav_root.glob("S[0-9][0-9][0-9][0-9].tar.gz"))
    if not archives:
        raise V41eFailure(f"AISHELL-1 nested speaker archives missing under {wav_root}")
    metadata = [_speaker_archive_metadata(path) for path in archives]
    partition_counts = dict(Counter(str(row["partition"]) for row in metadata))
    train_items = [(path, row) for path, row in zip(archives, metadata, strict=True) if row["partition"] == "train"]
    if len(train_items) < 120:
        raise V41eFailure(f"AISHELL-1 has only {len(train_items)} official train speaker archives")
    train_root = wav_root / "train"
    train_root.mkdir(parents=True, exist_ok=True)
    staging_root = wav_root / ".v41e_nested_extract"
    staging_root.mkdir(parents=True, exist_ok=True)

    def extract_one(item: tuple[Path, dict[str, Any]]) -> tuple[str, int]:
        archive, row = item
        speaker = str(row["speaker_id"])
        destination = train_root / speaker
        if destination.is_dir():
            count = sum(1 for _ in destination.glob("*.wav"))
            if count != int(row["wav_members"]):
                raise V41eFailure(f"existing extracted speaker count drift: {speaker}: {count} != {row['wav_members']}")
            return speaker, count
        with tempfile.TemporaryDirectory(prefix=f"{speaker}_", dir=staging_root) as temporary_name:
            temporary = Path(temporary_name)
            with tarfile.open(archive, "r:gz") as handle:
                members = handle.getmembers()
                temporary_resolved = temporary.resolve()
                for member in members:
                    target = (temporary / member.name).resolve()
                    if target != temporary_resolved and temporary_resolved not in target.parents:
                        raise V41eFailure(f"nested archive path escapes staging root: {archive}: {member.name}")
                handle.extractall(temporary, members=members)
            extracted = temporary / "train" / speaker
            count = sum(1 for _ in extracted.glob("*.wav"))
            if not extracted.is_dir() or count != int(row["wav_members"]):
                raise V41eFailure(f"nested speaker extraction incomplete: {speaker}: {count} != {row['wav_members']}")
            os.replace(extracted, destination)
        return speaker, count

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(extract_one, item) for item in train_items]
        for future in concurrent.futures.as_completed(futures):
            speaker, _ = future.result()
            completed += 1
            if completed % 20 == 0 or completed == len(train_items):
                print(f"V41e nested train speakers {completed}/{len(train_items)} ({speaker})", flush=True)
    manifest = {
        "schema_version": 1,
        "artifact_type": "V41E_AISHELL1_NESTED_SPEAKER_ARCHIVE_MANIFEST",
        "official_partition_counts": partition_counts,
        "archives": metadata,
    }
    manifest_path = extract_root / "V41E_NESTED_SPEAKER_ARCHIVE_MANIFEST.json"
    if manifest_path.is_file():
        if read_json(manifest_path) != manifest:
            raise V41eFailure("AISHELL-1 nested archive manifest drift")
    else:
        core.atomic_json_new(manifest_path, manifest)
    return {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "official_partition_counts": partition_counts,
        "train_speaker_archives": len(train_items),
    }


def materialize_source(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    source_root = root / "source"
    receipt_path = source_root / "V41E_SOURCE_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    with core.writer_lock(source_root / "SOURCE_WRITER.lock", "v41e-source"):
        source = cfg["source"]
        archive = resolve(source["archive_path"])
        resource_archive = resolve(source["resource_archive_path"])
        _download(source["archive_url"], archive, int(source["archive_bytes"]), source["archive_sha256"])
        _download(
            source["resource_archive_url"],
            resource_archive,
            int(source["resource_archive_bytes"]),
            source["resource_archive_sha256"],
        )
        extract_root = resolve(source["extract_root"])
        transcript = extract_root / source["transcript_relative_path"]
        speaker_info = extract_root / source["speaker_info_relative_path"]
        if not transcript.is_file():
            extract_root.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(extract_root)], check=True)
        if not speaker_info.is_file():
            extract_root.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(resource_archive), "-C", str(extract_root)], check=True)
        if not transcript.is_file() or not speaker_info.is_file():
            raise V41eFailure("AISHELL-1 transcript or speaker.info missing after extraction")
        train_root = extract_root / source["audio_relative_root"]
        nested_manifest = _extract_official_train_speaker_archives(extract_root)
        speakers = sorted(path.name for path in train_root.glob("S[0-9][0-9][0-9][0-9]") if path.is_dir())
        if len(speakers) < 120:
            raise V41eFailure(f"AISHELL-1 train has only {len(speakers)} speaker directories")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41E_AISHELL1_SOURCE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "SOURCE_MATERIALIZED_AND_VERIFIED",
            "created_at": core.utc_now(),
            "license": source["license"],
            "official_page": source["official_page"],
            "download_source": source["download_source"],
            "download_source_revision": source["download_source_revision"],
            "archive_url": source["archive_url"],
            "resource_archive_url": source["resource_archive_url"],
            "fallback_mirror_repo": source["fallback_mirror_repo"],
            "fallback_mirror_repo_commit": source["fallback_mirror_repo_commit"],
            "archives": [
                {"path": str(archive), "bytes": archive.stat().st_size, "sha256": sha256_file(archive)},
                {
                    "path": str(resource_archive),
                    "bytes": resource_archive.stat().st_size,
                    "sha256": sha256_file(resource_archive),
                },
            ],
            "transcript": {"path": str(transcript), "sha256": sha256_file(transcript)},
            "speaker_info": {"path": str(speaker_info), "sha256": sha256_file(speaker_info)},
            "nested_speaker_archives": nested_manifest,
            "train_speaker_directories": len(speakers),
            "train_speaker_ids_sha256": hashlib.sha256("\n".join(speakers).encode()).hexdigest().upper(),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "git": core.git_state(),
        }
        core.atomic_json_new(receipt_path, receipt)
        return receipt


def _transcripts(cfg: dict[str, Any]) -> dict[str, str]:
    path = resolve(cfg["source"]["extract_root"]) / cfg["source"]["transcript_relative_path"]
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        text = "".join(CJK_RE.findall("".join(parts[1:])))
        if text:
            result[(parts[0] + ".WAV").upper()] = text
    return result


def _speaker_gender(cfg: dict[str, Any]) -> dict[str, str]:
    path = resolve(cfg["source"]["extract_root"]) / cfg["source"]["speaker_info_relative_path"]
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].upper() in {"M", "F"}:
            result[f"S{int(parts[0]):04d}"] = parts[1].upper()
    return result


def _choose_speakers(cfg: dict[str, Any]) -> dict[str, Any]:
    source = cfg["source"]
    train_root = resolve(source["extract_root"]) / source["audio_relative_root"]
    available = {path.name for path in train_root.glob("S[0-9][0-9][0-9][0-9]") if path.is_dir()}
    gender = _speaker_gender(cfg)
    minimum = int(source["minimum_eligible_files_per_speaker"])
    eligible = {
        speaker
        for speaker in available
        if speaker in gender and sum(1 for _ in (train_root / speaker).glob("*.wav")) >= minimum
    }
    seed = int(cfg["speaker_split"]["seed"])
    grouped: dict[str, list[str]] = {}
    for sex in ("M", "F"):
        grouped[sex] = sorted(
            (speaker for speaker in eligible if gender[speaker] == sex),
            key=lambda speaker: core.stable_int(seed, sex, speaker),
        )
    dev_total = int(cfg["speaker_split"]["dev_speakers"])
    test_total = int(cfg["speaker_split"]["test_speakers"])
    dev_quota = {"M": dev_total // 2, "F": dev_total - dev_total // 2}
    test_quota = {"M": test_total // 2, "F": test_total - test_total // 2}
    forced = list(map(str, cfg["speaker_split"]["dev_force_include"]))
    dev: list[str] = []
    for speaker in forced:
        if speaker not in eligible:
            raise V41eFailure(f"forced dev speaker is not eligible: {speaker}")
        dev.append(speaker)
        grouped[gender[speaker]].remove(speaker)
        dev_quota[gender[speaker]] -= 1
    for sex in ("M", "F"):
        dev.extend(grouped[sex][: dev_quota[sex]])
        grouped[sex] = grouped[sex][dev_quota[sex] :]
    test: list[str] = []
    for sex in ("M", "F"):
        test.extend(grouped[sex][: test_quota[sex]])
    if len(dev) != dev_total or len(test) != test_total or set(dev) & set(test):
        raise V41eFailure("speaker split cardinality/disjointness failure")
    return {
        "schema_version": 1,
        "artifact_type": "V41E_SPEAKER_SPLIT",
        "protocol_id": PROTOCOL_ID,
        "seed": seed,
        "selection": cfg["speaker_split"]["selection"],
        "eligible_train_speakers": len(eligible),
        "eligible_by_gender": {sex: sum(gender[s] == sex for s in eligible) for sex in ("M", "F")},
        "dev_speakers": sorted(dev),
        "test_speakers": sorted(test),
        "dev_gender": dict(Counter(gender[speaker] for speaker in dev)),
        "test_gender": dict(Counter(gender[speaker] for speaker in test)),
        "speaker_intersection": [],
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
    }


def _source_pool(cfg: dict[str, Any], speakers: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    source = cfg["source"]
    train_root = resolve(source["extract_root"]) / source["audio_relative_root"]
    transcripts = _transcripts(cfg)
    minimum_duration = float(source["minimum_duration_seconds"])
    maximum_duration = float(source["maximum_duration_seconds"])
    minimum_chars = int(source["minimum_cjk_characters"])
    seed = int(cfg["speaker_split"]["seed"])
    result: dict[str, list[dict[str, Any]]] = {}
    for speaker in speakers:
        candidates: list[dict[str, Any]] = []
        for path in (train_root / speaker).glob("*.wav"):
            basename = path.name.upper()
            text = transcripts.get(basename, "")
            if len(text) < minimum_chars:
                continue
            info = sf.info(path)
            duration = float(info.frames / info.samplerate)
            if not minimum_duration <= duration <= maximum_duration:
                continue
            candidates.append(
                {
                    "speaker_id": speaker,
                    "path": str(path.resolve()),
                    "basename": basename,
                    "sha256": sha256_file(path),
                    "text": text,
                    "duration_s": duration,
                    "sample_rate": int(info.samplerate),
                }
            )
        candidates.sort(key=lambda row: core.stable_int(seed, speaker, row["basename"]))
        if len(candidates) < int(source["minimum_eligible_files_per_speaker"]):
            raise V41eFailure(f"speaker {speaker} has only {len(candidates)} eligible files")
        result[speaker] = candidates
    return result


def _materialize_with_pool(
    cfg: dict[str, Any], speakers: list[str], pool: dict[str, list[dict[str, Any]]], split: str, root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    runtime = copy.deepcopy(cfg)
    split_cfg = cfg["splits"][split]
    runtime["virgin_test"] = {
        "speakers": speakers,
        "seed": int(cfg["speaker_split"]["seed"]) + (0 if split == "calibration" else 1),
        "rows": int(split_cfg["rows"]),
        "conditions": split_cfg["conditions"],
        "wake_files_per_speaker": int(cfg["materialization"]["wake_files_per_speaker"]),
        "sir_db_cycle": cfg["materialization"]["sir_db_cycle"],
        "overlap_fraction_cycle": cfg["materialization"]["overlap_fraction_cycle"],
        "source_file_reuse_max": int(cfg["materialization"]["source_file_reuse_max"]),
    }
    old = core.build_source_pool
    core.build_source_pool = lambda _protocol: pool
    try:
        return core.materialize_virgin_test(runtime, root / f"materialized_{split}")
    finally:
        core.build_source_pool = old


def prepare(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / cfg["output"]["prepare_receipt"]
    if receipt_path.is_file():
        return read_json(receipt_path)
    source_receipt = root / "source" / "V41E_SOURCE_RECEIPT.json"
    if not source_receipt.is_file():
        raise V41eFailure("V41e source must be materialized first")
    with core.writer_lock(root / cfg["output"]["writer_lock"], "v41e-prepare"):
        split = _choose_speakers(cfg)
        split_path = _runtime_split_path(cfg)
        core.atomic_json_new(split_path, split)
        all_speakers = split["dev_speakers"] + split["test_speakers"]
        pool = _source_pool(cfg, all_speakers)
        dev_pool = {speaker: pool[speaker] for speaker in split["dev_speakers"]}
        test_pool = {speaker: pool[speaker] for speaker in split["test_speakers"]}
        dev_neutral, dev_roles, dev_wakes, dev_provenance = _materialize_with_pool(
            cfg, split["dev_speakers"], dev_pool, "calibration", root
        )
        test_neutral, test_roles, test_wakes, test_provenance = _materialize_with_pool(
            cfg, split["test_speakers"], test_pool, "virgin_test", root
        )
        dev_role_by_id = {str(row["row_id"]): row for row in dev_roles}
        calibration: list[dict[str, Any]] = []
        for neutral in dev_neutral:
            role = dev_role_by_id[str(neutral["row_id"])]
            calibration.append(
                {
                    **neutral,
                    "split": "dev",
                    "condition": role["condition"],
                    "target_present": role["target_present"],
                    "enrollment_speaker_id": role["enrollment_speaker_id"],
                    "command_speaker_id": role["command_speaker_id"],
                    "command_text": role["command_text"],
                    "wake_id": role["wake_id"],
                    "command_source_audio": role["target_source_audio"],
                    "interferer_source_audio": role["interferer_source_audio"],
                }
            )
        paths = {
            "calibration_manifest": root / cfg["output"]["calibration_manifest"],
            "calibration_wakes": root / cfg["output"]["calibration_wakes"],
            "virgin_neutral_manifest": root / cfg["output"]["virgin_neutral_manifest"],
            "virgin_wakes": root / cfg["output"]["virgin_wakes"],
            "virgin_role_key": root / cfg["output"]["virgin_role_key"],
        }
        core.atomic_jsonl_new(paths["calibration_manifest"], calibration)
        core.atomic_jsonl_new(paths["calibration_wakes"], dev_wakes)
        core.atomic_jsonl_new(paths["virgin_neutral_manifest"], test_neutral)
        core.atomic_jsonl_new(paths["virgin_wakes"], test_wakes)
        core.atomic_jsonl_new(paths["virgin_role_key"], test_roles)
        forbidden = {"condition", "target_present", "split", "speaker_id", "command_text", "label", "reference", "cer"}
        hits = sorted({key for row in test_neutral for key in row if key in forbidden})
        if hits:
            raise V41eFailure(f"forbidden untouched-test neutral fields: {hits}")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41E_PREPARE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "DEV_AND_UNTOUCHED_TEST_MATERIALIZED_SPEAKER_DISJOINT",
            "created_at": core.utc_now(),
            "speaker_split": {"path": str(split_path), "sha256": sha256_file(split_path), **split},
            "dev": {"rows": len(calibration), "wakes": len(dev_wakes), **dev_provenance},
            "untouched_test": {
                "rows": len(test_neutral),
                "wakes": len(test_wakes),
                "neutral_forbidden_field_hits": hits,
                **test_provenance,
            },
            "artifacts": {
                key: {"path": str(path), "sha256": sha256_file(path), "rows": len(read_jsonl(path))}
                for key, path in paths.items()
            },
            "source_receipt_sha256": sha256_file(source_receipt),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "git": core.git_state(),
        }
        core.atomic_json_new(receipt_path, receipt)
        return receipt


def run_split(protocol_path: Path, split: str) -> None:
    if split not in {"calibration", "virgin_test"}:
        raise ValueError(split)
    with core_v41e_context():
        core.separate(protocol_path, split, "wake")
        core.reconstruct_wakes(protocol_path, split)
        core.wake_asr(protocol_path, split)
        core.score_wakes(protocol_path, split, "eres")
        core.score_wakes(protocol_path, split, "campp")
        core.separate(protocol_path, split, "command")
        core.score_commands(protocol_path, split, "eres")
        core.score_commands(protocol_path, split, "campp")


def _paired_score_rows(cfg: dict[str, Any], split: str) -> Iterator[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]]:
    stage = output_root(cfg) / split / "command"
    eres_paths = sorted((stage / "eres_score_shards").glob("*.npz"))
    campp_paths = sorted((stage / "campp_score_shards").glob("*.npz"))
    if not eres_paths or [path.name for path in eres_paths] != [path.name for path in campp_paths]:
        raise V41eFailure(f"{split} paired score shards are incomplete")
    for eres_path, campp_path in zip(eres_paths, campp_paths, strict=True):
        with np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            ids = eres["ids"].astype(str)
            if ids.tolist() != campp["ids"].astype(str).tolist():
                raise V41eFailure(f"score shard ID drift: {eres_path.name}")
            for index, row_id in enumerate(ids):
                yield row_id, core._row_from_score_payload(eres, index), core._row_from_score_payload(campp, index)


def fixed_rule_detail(
    eres: dict[str, np.ndarray], campp: dict[str, np.ndarray], threshold: float, minimum_consecutive: int = 2
) -> dict[str, Any]:
    selected_eres = int(eres["wake_content_selected_track"])
    selected_campp = int(campp["wake_content_selected_track"])
    if selected_eres != selected_campp:
        raise V41eFailure("wake content-selected track differs across backbones")
    selected = selected_eres
    eres_scores = np.asarray(eres["tracks_to_wake_tracks"], dtype=np.float64)[..., selected]
    campp_scores = np.asarray(campp["tracks_to_wake_tracks"], dtype=np.float64)[..., selected]
    if eres_scores.shape != campp_scores.shape or eres_scores.ndim != 2 or eres_scores.shape[1] != 2:
        raise V41eFailure("unexpected selected-track score shape")
    joint = (eres_scores >= float(threshold)) & (campp_scores >= float(threshold))
    window_evidence = joint.any(axis=1)
    joint_strength = np.minimum(eres_scores, campp_scores)
    best_track = joint_strength.argmax(axis=1).astype(np.int8)
    path = [int(track) if bool(present) else 2 for track, present in zip(best_track, window_evidence, strict=True)]
    longest = 0
    current = 0
    for present in window_evidence:
        current = current + 1 if bool(present) else 0
        longest = max(longest, current)
    return {
        "accepted": bool(longest >= int(minimum_consecutive)),
        "longest_consecutive_windows": int(longest),
        "evidence_windows": int(window_evidence.sum()),
        "tracker_path": path,
        "selected_wake_track": selected,
        "eres_selected_max": float(eres_scores.max()),
        "campp_selected_max": float(campp_scores.max()),
        "joint_strength_max": float(joint_strength.max()),
    }


def _presence_metrics(predictions: list[bool], roles: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = np.asarray(predictions, dtype=bool)
    labels = np.asarray([bool(row["target_present"]) for row in roles], dtype=bool)
    target = int(labels.sum())
    absent = int((~labels).sum())
    true_accepts = int((accepted & labels).sum())
    false_accepts = int((accepted & ~labels).sum())
    by_condition: dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in roles}):
        indexes = np.asarray([str(row["condition"]) == condition for row in roles], dtype=bool)
        count = int(indexes.sum())
        count_accepted = int((accepted & indexes).sum())
        by_condition[condition] = {
            "rows": count,
            "target_present": int((labels & indexes).sum()),
            "accepted": count_accepted,
            "accept_rate": count_accepted / count,
        }
    return {
        "rows": len(roles),
        "target_present": target,
        "target_absent": absent,
        "true_accepts": true_accepts,
        "false_accepts": false_accepts,
        "target_recall": true_accepts / target,
        "fpr": false_accepts / absent,
        "fpr_cp_upper_95_one_sided": core._cp_upper(false_accepts, absent),
        "by_condition": by_condition,
    }


def freeze_dev_rule(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "models" / "V41E_FIXED_RULE_FREEZE_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    rows = read_jsonl(root / cfg["output"]["calibration_manifest"])
    score_rows = list(_paired_score_rows(cfg, "calibration"))
    if [row_id for row_id, _, _ in score_rows] != [str(row["row_id"]) for row in rows]:
        raise V41eFailure("calibration score/role order mismatch")
    candidates: list[dict[str, Any]] = []
    minimum = int(cfg["fixed_rule_family"]["minimum_consecutive_windows"])
    for threshold in map(float, cfg["fixed_rule_family"]["campp_selected_track_thresholds"]):
        decisions = [fixed_rule_detail(eres, campp, threshold, minimum)["accepted"] for _, eres, campp in score_rows]
        metrics = _presence_metrics(decisions, rows)
        negative_counts = {
            condition: int(metrics["by_condition"][condition]["accepted"])
            for condition in ("target_absent", "wrong_enrollment")
        }
        constraint = cfg["fixed_rule_family"]["dev_selection"]
        eligible = (
            float(metrics["fpr_cp_upper_95_one_sided"]) <= 0.01
            and max(negative_counts.values()) <= int(constraint["per_negative_condition_false_accepts_max"])
        )
        candidates.append(
            {
                "threshold": threshold,
                "minimum_consecutive_windows": minimum,
                "eligible": eligible,
                "negative_false_accepts": negative_counts,
                "metrics": metrics,
            }
        )
    eligible = [row for row in candidates if row["eligible"]]
    if not eligible:
        best = min(candidates, key=lambda row: (row["metrics"]["fpr_cp_upper_95_one_sided"], -row["threshold"]))
        status = "DEV_NO_GO_NO_UNTOUCHED_TEST"
    else:
        best = max(eligible, key=lambda row: (row["metrics"]["target_recall"], row["threshold"]))
        status = "DEV_RULE_FROZEN_FOR_ONE_UNTOUCHED_TEST"
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41E_FIXED_RULE_FREEZE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": status,
        "created_at": core.utc_now(),
        "rule": {
            "threshold": best["threshold"],
            "minimum_consecutive_windows": minimum,
            "same_command_track_required_within_window": True,
            "enrollment": "wake-text-selected separated wake track only",
            "raw_wake_embedding_used": False,
            "qwen_or_hgb_used": False,
        },
        "selected_dev_metrics": best["metrics"],
        "candidate_results": candidates,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "untouched_test_role_key_joins": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": core.git_state(),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    core.atomic_json_new(receipt_path, receipt)
    return receipt


def seal_test_predictions(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    freeze_path = root / "models" / "V41E_FIXED_RULE_FREEZE_RECEIPT.json"
    if not freeze_path.is_file():
        raise V41eFailure("V41e dev freeze receipt missing")
    freeze = read_json(freeze_path)
    if freeze["status"] != "DEV_RULE_FROZEN_FOR_ONE_UNTOUCHED_TEST":
        raise V41eFailure("V41e dev rule did not pass; untouched test is forbidden")
    receipt_path = root / "virgin_test" / "V41E_TEST_PREDICTION_SEAL_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    neutral = read_jsonl(root / cfg["output"]["virgin_neutral_manifest"])
    score_rows = list(_paired_score_rows(cfg, "virgin_test"))
    if [row_id for row_id, _, _ in score_rows] != [str(row["row_id"]) for row in neutral]:
        raise V41eFailure("test score/neutral order mismatch")
    threshold = float(freeze["rule"]["threshold"])
    minimum = int(freeze["rule"]["minimum_consecutive_windows"])
    predictions: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for row_id, eres, campp in score_rows:
        detail = fixed_rule_detail(eres, campp, threshold, minimum)
        predictions.append({"row_id": row_id, **{key: value for key, value in detail.items() if key != "tracker_path"}})
        diagnostics.append({"row_id": row_id, "tracker_path": detail["tracker_path"]})
    forbidden = {"condition", "target_present", "split", "speaker_id", "command_text", "reference", "label", "cer"}
    hits = sorted({key for row in predictions for key in row if key in forbidden})
    if hits:
        raise V41eFailure(f"forbidden sealed prediction fields: {hits}")
    prediction_path = root / "virgin_test" / "v41e_presence_predictions.jsonl"
    diagnostic_path = root / "virgin_test" / "command" / "v41b_neutral_diagnostics.jsonl"
    core.atomic_jsonl_new(prediction_path, predictions)
    core.atomic_jsonl_new(diagnostic_path, diagnostics)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41E_TEST_PREDICTION_SEAL_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "UNTOUCHED_TEST_PREDICTIONS_SEALED_BEFORE_ROLE_KEY_JOIN",
        "created_at": core.utc_now(),
        "rows": len(predictions),
        "accepted": sum(bool(row["accepted"]) for row in predictions),
        "rule": freeze["rule"],
        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "identity_diagnostics": {"path": str(diagnostic_path), "sha256": sha256_file(diagnostic_path)},
        "forbidden_field_hits": hits,
        "freeze_receipt_sha256": sha256_file(freeze_path),
        "untouched_test_role_key_joins": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": core.git_state(),
    }
    core.atomic_json_new(receipt_path, receipt)
    return receipt


def _cluster_bootstrap(roles: list[dict[str, Any]], accepted: np.ndarray, iterations: int, seed: int) -> dict[str, Any]:
    clusters: defaultdict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(roles):
        clusters[str(row["enrollment_speaker_id"])].append(index)
    names = sorted(clusters)
    rng = random.Random(seed)
    recalls: list[float] = []
    fprs: list[float] = []
    for _ in range(iterations):
        indexes: list[int] = []
        for name in (rng.choice(names) for _ in names):
            indexes.extend(clusters[name])
        labels = np.asarray([bool(roles[index]["target_present"]) for index in indexes])
        values = accepted[indexes]
        recalls.append(float((values & labels).sum() / max(1, labels.sum())))
        fprs.append(float((values & ~labels).sum() / max(1, (~labels).sum())))
    return {
        "clusters": len(names),
        "replicates": iterations,
        "seed": seed,
        "target_recall_ci95": list(map(float, np.quantile(recalls, [0.025, 0.975]))),
        "fpr_ci95": list(map(float, np.quantile(fprs, [0.025, 0.975]))),
    }


def evaluate_test(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    seal_path = root / "virgin_test" / "V41E_TEST_PREDICTION_SEAL_RECEIPT.json"
    receipt_path = root / "virgin_test" / "V41E_UNTOUCHED_TEST_EVALUATION_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    if not seal_path.is_file():
        raise V41eFailure("V41e untouched-test prediction seal missing")
    seal = read_json(seal_path)
    prediction_path = Path(str(seal["prediction"]["path"]))
    _verify_file(prediction_path, seal["prediction"]["sha256"])
    predictions = read_jsonl(prediction_path)
    role_path = root / cfg["output"]["virgin_role_key"]
    roles = read_jsonl(role_path)
    if [str(row["row_id"]) for row in predictions] != [str(row["row_id"]) for row in roles]:
        raise V41eFailure("test prediction/role order mismatch")
    accepted = np.asarray([bool(row["accepted"]) for row in predictions])
    metrics = _presence_metrics(accepted.tolist(), roles)
    for condition in ("target_absent", "wrong_enrollment"):
        item = metrics["by_condition"][condition]
        item["fpr"] = item["accept_rate"]
        item["fpr_cp_upper_95_one_sided"] = core._cp_upper(int(item["accepted"]), int(item["rows"]))
    with core_v41e_context():
        identity = core.virgin_identity_metrics(cfg, roles)
    report = cfg["test_reporting"]
    gate = report["promotion_diagnostic"]
    gates = {
        "target_recall": float(metrics["target_recall"]) >= float(gate["target_recall_ge"]),
        "clean_recall": float(metrics["by_condition"]["clean_target_present"]["accept_rate"])
        >= float(gate["clean_recall_ge"]),
        "fpr_cp_upper": float(metrics["fpr_cp_upper_95_one_sided"])
        <= float(gate["fpr_cp_upper_95_one_sided_le"]),
        "selected_target_identity": float(identity["selected_target_identity_precision"])
        >= float(gate["selected_target_identity_ge"]),
    }
    bootstrap = _cluster_bootstrap(
        roles,
        accepted,
        int(report["bootstrap_iterations"]),
        int(report["bootstrap_seed"]),
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41E_UNTOUCHED_TEST_EVALUATION_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "V41E_EXTERNAL_GO" if all(gates.values()) else "V41E_EXTERNAL_NO_GO",
        "created_at": core.utc_now(),
        "metrics": metrics,
        "identity": identity,
        "speaker_cluster_bootstrap": bootstrap,
        "diagnostic_gates": gates,
        "diagnostic_gate_pass": all(gates.values()),
        "seal_receipt_sha256": sha256_file(seal_path),
        "role_key": {"path": str(role_path), "sha256": sha256_file(role_path)},
        "untouched_test_role_key_joins": 1,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": core.git_state(),
    }
    core.atomic_json_new(receipt_path, receipt)
    return receipt


def verify(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    return {
        "protocol_id": PROTOCOL_ID,
        "status": "V41E_PROTOCOL_VERIFIED",
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protected_files": {relative: sha256_file(resolve(relative)) for relative in cfg["protected_files"]},
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
    }


def run_all(protocol_path: Path) -> dict[str, Any]:
    materialize_source(protocol_path)
    prepare(protocol_path)
    run_split(protocol_path, "calibration")
    freeze = freeze_dev_rule(protocol_path)
    if freeze["status"] != "DEV_RULE_FROZEN_FOR_ONE_UNTOUCHED_TEST":
        return freeze
    run_split(protocol_path, "virgin_test")
    seal_test_predictions(protocol_path)
    return evaluate_test(protocol_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify")
    subparsers.add_parser("source")
    subparsers.add_parser("prepare")
    split_parser = subparsers.add_parser("run-split")
    split_parser.add_argument("split", choices=["calibration", "virgin_test"])
    subparsers.add_parser("dev-freeze")
    subparsers.add_parser("test-seal")
    subparsers.add_parser("test-evaluate")
    subparsers.add_parser("run-all")
    args = parser.parse_args()
    protocol = args.protocol.resolve()
    if args.command == "verify":
        result = verify(protocol)
    elif args.command == "source":
        result = materialize_source(protocol)
    elif args.command == "prepare":
        result = prepare(protocol)
    elif args.command == "run-split":
        run_split(protocol, args.split)
        result = {"status": "COMPLETE", "split": args.split}
    elif args.command == "dev-freeze":
        result = freeze_dev_rule(protocol)
    elif args.command == "test-seal":
        result = seal_test_predictions(protocol)
    elif args.command == "test-evaluate":
        result = evaluate_test(protocol)
    else:
        result = run_all(protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
