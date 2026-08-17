"""V41b Chinese enrollment-separation and target-speaker tracking campaign.

The runner keeps the historically exposed 60-speaker AISHELL-3 material as
calibration only and materializes a file-disjoint 48-speaker virgin test.  The
test inference path reads only a neutral competition-shaped manifest; role and
presence labels live in a separate key that is joined only after a prediction
seal.

Stages are append-only and resumable.  This module is isolated from
``src.infer`` and ``run_final.ps1``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v41b_chinese_enrollment_tracker_protocol.json"
PROTOCOL_ID = "XH-202615-V41b-Chinese-enrollment-tracker-v1"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class V41bFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_int(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_text_new(path: Path, value: str) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def atomic_json_new(path: Path, value: Any) -> None:
    atomic_text_new(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def atomic_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_text_new(path, "".join(canonical(row) + "\n" for row in rows))


def atomic_npz_new(path: Path, **arrays: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()

    status = run("status", "--short")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
        "diff_stat": run("diff", "--stat"),
    }


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@contextmanager
def writer_lock(path: Path, stage: str) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        prior = read_json(path)
        if process_alive(int(prior.get("pid", -1))):
            raise V41bFailure(f"active V41b writer exists: {prior}")
        stale = path.with_name(path.name + f".stale.{int(time.time())}")
        os.replace(path, stale)
    atomic_json_new(path, {"pid": os.getpid(), "stage": stage, "created_at": utc_now()})
    try:
        yield
    finally:
        if path.exists():
            current = read_json(path)
            if int(current.get("pid", -1)) == os.getpid():
                path.unlink()


def load_protocol(protocol_path: Path, *, verify_inputs: bool = True) -> dict[str, Any]:
    protocol = read_json(protocol_path.resolve())
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise V41bFailure("unexpected V41b protocol id")
    if int(protocol["evidence_boundary"]["dataset_a_audio_access"]) != 0:
        raise V41bFailure("Dataset A audio boundary drift")
    if int(protocol["evidence_boundary"]["dataset_a_label_access"]) != 0:
        raise V41bFailure("Dataset A label boundary drift")
    if len(protocol["virgin_test"]["speakers"]) != 48:
        raise V41bFailure("V41b virgin speaker contract drift")
    if sum(map(int, protocol["virgin_test"]["conditions"].values())) != int(protocol["virgin_test"]["rows"]):
        raise V41bFailure("V41b condition row contract drift")
    if verify_inputs:
        checks: list[tuple[Path, str]] = []
        for section in ("calibration", "source", "models"):
            values = protocol[section]
            for key, expected in values.items():
                if key.endswith("_sha256"):
                    source_key = key[:-7]
                    if source_key in values:
                        checks.append((resolve(values[source_key]), str(expected).upper()))
        checks.extend((resolve(path), str(expected).upper()) for path, expected in protocol["protected_files"].items())
        for path, expected in checks:
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256_file(path)
            if actual != expected:
                raise V41bFailure(f"hash drift: {path}: {actual} != {expected}")
    return protocol


def output_root(protocol: dict[str, Any]) -> Path:
    path = resolve(protocol["output"]["root"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def transcript_map(protocol: dict[str, Any]) -> dict[str, str]:
    source_root = resolve(protocol["source"]["root"])
    result: dict[str, str] = {}
    for relative in protocol["source"]["transcripts"]:
        path = source_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            name, raw = line.split("\t", 1)
            text = "".join(CJK_RE.findall(raw))
            if text:
                result[name.upper()] = text
    return result


def mono(path: Path) -> tuple[np.ndarray, int]:
    samples, rate = sf.read(path, dtype="float32", always_2d=False)
    value = np.asarray(samples, dtype=np.float32)
    if value.ndim == 2:
        value = value.mean(axis=1)
    if value.ndim != 1 or value.size == 0 or not np.isfinite(value).all():
        raise V41bFailure(f"invalid audio: {path}")
    return value, int(rate)


def load_audio(path: Path, sample_rate: int, samples: int) -> np.ndarray:
    audio, rate = mono(path)
    if rate != sample_rate:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=sample_rate).astype(np.float32)
    audio = np.asarray(audio[:samples], dtype=np.float32)
    return np.pad(audio, (0, max(0, samples - len(audio)))).astype(np.float32)


def mix_speech(target: Path, interferer: Path, output: Path, sir_db: float, overlap_fraction: float) -> None:
    target_audio, target_rate = mono(target)
    other_audio, other_rate = mono(interferer)
    if target_rate != other_rate:
        import librosa

        other_audio = librosa.resample(other_audio, orig_sr=other_rate, target_sr=target_rate).astype(np.float32)
    target_audio = target_audio - float(target_audio.mean())
    other_audio = other_audio - float(other_audio.mean())
    wanted = max(1, int(round(target_audio.size * overlap_fraction)))
    if other_audio.size < wanted:
        other_audio = np.tile(other_audio, int(math.ceil(wanted / max(1, other_audio.size))))
    other_audio = other_audio[:wanted]
    start = 0 if overlap_fraction >= 0.999 else max(0, (target_audio.size - wanted) // 2)
    target_rms = float(np.sqrt(np.mean(target_audio[start : start + wanted] ** 2)) + 1e-8)
    other_rms = float(np.sqrt(np.mean(other_audio**2)) + 1e-8)
    scale = target_rms / (other_rms * (10.0 ** (sir_db / 20.0)))
    mixture = target_audio.copy()
    mixture[start : start + wanted] += other_audio * scale
    peak = float(np.max(np.abs(mixture)))
    if peak > 0.98:
        mixture *= 0.98 / peak
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, mixture, target_rate, subtype="PCM_16")


def build_source_pool(protocol: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    source_cfg = protocol["source"]
    source_root = resolve(source_cfg["root"])
    transcripts = transcript_map(protocol)
    ledger = read_json(resolve(source_cfg["history_ledger"]))
    historical_speakers = set(map(str, ledger["historical_speaker_ids"]))
    historical_names = set(map(str.upper, ledger["historical_audio_basenames"]))
    historical_hashes = set(map(str.upper, ledger["historical_sha256_tokens"]))
    test_speakers = list(map(str, protocol["virgin_test"]["speakers"]))
    overlap = historical_speakers & set(test_speakers)
    if overlap:
        raise V41bFailure(f"virgin speakers appear in history ledger: {sorted(overlap)}")
    minimum_duration = float(source_cfg["minimum_duration_seconds"])
    maximum_duration = float(source_cfg["maximum_duration_seconds"])
    minimum_chars = int(source_cfg["minimum_cjk_characters"])
    seed = int(protocol["virgin_test"]["seed"])
    result: dict[str, list[dict[str, Any]]] = {}
    for speaker in test_speakers:
        candidates: list[dict[str, Any]] = []
        for partition in source_cfg["partitions"]:
            directory = source_root / partition / "wav" / speaker
            for path in directory.glob("*.wav"):
                basename = path.name.upper()
                if basename in historical_names:
                    raise V41bFailure(f"virgin basename appears in history ledger: {basename}")
                text = transcripts.get(basename, "")
                if len(text) < minimum_chars:
                    continue
                info = sf.info(path)
                duration = float(info.frames / info.samplerate)
                if not (minimum_duration <= duration <= maximum_duration):
                    continue
                digest = sha256_file(path)
                if digest in historical_hashes:
                    raise V41bFailure(f"virgin source hash appears in history ledger: {path}")
                candidates.append(
                    {
                        "speaker_id": speaker,
                        "path": str(path.resolve()),
                        "basename": basename,
                        "sha256": digest,
                        "text": text,
                        "duration_s": duration,
                        "sample_rate": int(info.samplerate),
                    }
                )
        candidates.sort(key=lambda row: stable_int(seed, speaker, row["basename"]))
        if len(candidates) < 150:
            raise V41bFailure(f"speaker {speaker} has only {len(candidates)} eligible virgin files")
        result[speaker] = candidates
    return result


def calibration_rows(protocol: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_rows = read_jsonl(resolve(protocol["calibration"]["recipes"]))
    wake_rows = read_jsonl(resolve(protocol["calibration"]["wakes"]))
    if len(source_rows) != int(protocol["calibration"]["expected_rows"]):
        raise V41bFailure("calibration row count drift")
    wake_by_id = {str(row["wake_id"]): row for row in wake_rows}
    normalized: list[dict[str, Any]] = []
    for row in source_rows:
        wake = wake_by_id[str(row["wake_id"])]
        normalized.append(
            {
                "row_id": str(row["row_id"]),
                "split": "calibration",
                "source_subsplit": str(row["split"]),
                "condition": str(row["condition"]),
                "target_present": bool(row["target_present"]),
                "enrollment_speaker_id": str(row["enrollment_speaker_id"]),
                "command_speaker_id": str(row["command_speaker_id"]),
                "wake_id": str(row["wake_id"]),
                "wake_audio": str(wake["wake_audio"]),
                "wake_audio_sha256": str(wake["wake_audio_sha256"]),
                "wake_text": str(wake["wake_text"]),
                "command_audio": str(row["command_audio"]),
                "command_audio_sha256": str(row["command_audio_sha256"]),
                "command_text": str(row.get("command_text", "")),
                "command_source_audio": str(row.get("command_source_audio", "")),
                "interferer_source_audio": row.get("interferer_source_audio"),
            }
        )
    speakers = {row["enrollment_speaker_id"] for row in normalized}
    if len(speakers) != int(protocol["calibration"]["expected_speakers"]):
        raise V41bFailure("calibration speaker count drift")
    condition_counts = Counter(row["condition"] for row in normalized)
    if set(condition_counts.values()) != {600} or len(condition_counts) != 6:
        raise V41bFailure(f"calibration condition count drift: {condition_counts}")
    return normalized, wake_rows


def materialize_virgin_test(
    protocol: dict[str, Any], root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    test_cfg = protocol["virgin_test"]
    speakers = list(map(str, test_cfg["speakers"]))
    seed = int(test_cfg["seed"])
    pool = build_source_pool(protocol)
    used: set[str] = set()
    cursor: defaultdict[str, int] = defaultdict(int)

    def take(speaker: str, *, minimum_duration: float = 1.0) -> dict[str, Any]:
        rows = pool[speaker]
        index = cursor[speaker]
        while index < len(rows):
            row = rows[index]
            index += 1
            if row["path"] in used or float(row["duration_s"]) < minimum_duration:
                continue
            used.add(row["path"])
            cursor[speaker] = index
            return row
        raise V41bFailure(f"source pool exhausted for {speaker}")

    materialized = root / "materialized_virgin_test"
    wake_rows: list[dict[str, Any]] = []
    wake_ids: dict[tuple[str, int, str], str] = {}
    wake_sources: dict[tuple[str, int], dict[str, Any]] = {}
    for speaker_index, speaker in enumerate(speakers):
        for wake_index in range(int(test_cfg["wake_files_per_speaker"])):
            source = take(speaker, minimum_duration=float(protocol["source"]["minimum_wake_duration_seconds"]))
            wake_sources[(speaker, wake_index)] = source
            clean_id = f"v41b_wake_{speaker}_{wake_index}_clean"
            clean = {
                "wake_id": clean_id,
                "speaker_id": speaker,
                "kind": "clean",
                "wake_audio": source["path"],
                "wake_audio_sha256": source["sha256"],
                "wake_text": source["text"],
                "source_audio": source["path"],
                "source_audio_sha256": source["sha256"],
                "interferer_speaker_id": None,
                "interferer_source": None,
                "interferer_source_sha256": None,
                "sir_db": None,
            }
            wake_rows.append(clean)
            wake_ids[(speaker, wake_index, "clean")] = clean_id
            other_speaker = speakers[(speaker_index + 1 + wake_index * 7) % len(speakers)]
            interferer = take(other_speaker)
            sir = float(test_cfg["sir_db_cycle"][wake_index % len(test_cfg["sir_db_cycle"])])
            contaminated_path = materialized / "wakes" / speaker / f"wake_{wake_index}_contaminated.wav"
            mix_speech(Path(source["path"]), Path(interferer["path"]), contaminated_path, sir, 1.0)
            contaminated_id = f"v41b_wake_{speaker}_{wake_index}_contaminated"
            contaminated = {
                "wake_id": contaminated_id,
                "speaker_id": speaker,
                "kind": "contaminated",
                "wake_audio": str(contaminated_path.resolve()),
                "wake_audio_sha256": sha256_file(contaminated_path),
                "wake_text": source["text"],
                "source_audio": source["path"],
                "source_audio_sha256": source["sha256"],
                "interferer_speaker_id": other_speaker,
                "interferer_source": interferer["path"],
                "interferer_source_sha256": interferer["sha256"],
                "sir_db": sir,
            }
            wake_rows.append(contaminated)
            wake_ids[(speaker, wake_index, "contaminated")] = contaminated_id

    wake_by_id = {row["wake_id"]: row for row in wake_rows}
    neutral: list[dict[str, Any]] = []
    role_key: list[dict[str, Any]] = []
    condition_rows: Counter[str] = Counter()
    sir_cycle = list(map(float, test_cfg["sir_db_cycle"]))
    overlap_cycle = list(map(float, test_cfg["overlap_fraction_cycle"]))
    global_index = 0
    for condition, count_raw in test_cfg["conditions"].items():
        for local_index in range(int(count_raw)):
            enrollment_index = (local_index + stable_int(seed, condition) % len(speakers)) % len(speakers)
            enrollment_speaker = speakers[enrollment_index]
            wake_index = (local_index // len(speakers)) % int(test_cfg["wake_files_per_speaker"])
            wake_kind = "contaminated" if "wake_contaminated" in condition else "clean"
            wake = wake_by_id[wake_ids[(enrollment_speaker, wake_index, wake_kind)]]
            target_present = condition not in {"target_absent", "wrong_enrollment"}
            if target_present:
                command_speaker = enrollment_speaker
            else:
                command_speaker = speakers[(enrollment_index + 11 + local_index % 17) % len(speakers)]
                if command_speaker == enrollment_speaker:
                    raise AssertionError("negative command speaker collision")
            command_source = take(command_speaker)
            interferer: dict[str, Any] | None = None
            sir: float | None = None
            overlap: float | None = None
            command_audio = Path(command_source["path"])
            if condition in {"command_overlap", "wake_contaminated_command_overlap"}:
                other_index = (speakers.index(command_speaker) + 5 + local_index % 23) % len(speakers)
                other_speaker = speakers[other_index]
                if other_speaker == command_speaker:
                    raise AssertionError("interferer speaker collision")
                interferer = take(other_speaker)
                sir = sir_cycle[local_index % len(sir_cycle)]
                overlap = overlap_cycle[local_index % len(overlap_cycle)]
                command_audio = materialized / "commands" / condition / f"{local_index:04d}.wav"
                mix_speech(Path(command_source["path"]), Path(interferer["path"]), command_audio, sir, overlap)
            row_id = f"v41b_{condition}_{local_index:04d}"
            neutral.append(
                {
                    "row_id": row_id,
                    "wake_audio": str(Path(wake["wake_audio"]).resolve()),
                    "wake_audio_sha256": str(wake["wake_audio_sha256"]),
                    "wake_text": str(wake["wake_text"]),
                    "command_audio": str(command_audio.resolve()),
                    "command_audio_sha256": sha256_file(command_audio),
                }
            )
            role_key.append(
                {
                    "row_id": row_id,
                    "condition": condition,
                    "target_present": target_present,
                    "enrollment_speaker_id": enrollment_speaker,
                    "command_speaker_id": command_speaker,
                    "command_text": command_source["text"] if target_present else "",
                    "wake_id": wake["wake_id"],
                    "wake_kind": wake["kind"],
                    "target_source_audio": command_source["path"] if target_present else None,
                    "target_source_sha256": command_source["sha256"] if target_present else None,
                    "interferer_source_audio": interferer["path"] if interferer else None,
                    "interferer_source_sha256": interferer["sha256"] if interferer else None,
                    "sir_db": sir,
                    "overlap_fraction": overlap,
                }
            )
            condition_rows[condition] += 1
            global_index += 1

    if global_index != int(test_cfg["rows"]):
        raise V41bFailure("virgin test row count drift")
    if condition_rows != Counter({key: int(value) for key, value in test_cfg["conditions"].items()}):
        raise V41bFailure(f"virgin condition count drift: {condition_rows}")
    if len({row["row_id"] for row in neutral}) != len(neutral):
        raise V41bFailure("duplicate virgin row id")
    provenance = {
        "eligible_files_by_speaker": {speaker: len(rows) for speaker, rows in pool.items()},
        "consumed_unique_source_files": len(used),
        "minimum_eligible_files_per_speaker": min(map(len, pool.values())),
        "source_reuse_max": 1,
        "derived_wake_rows": len(wake_rows),
        "condition_counts": dict(condition_rows),
    }
    return neutral, role_key, wake_rows, provenance


def prepare(protocol_path: Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    receipt_path = root / protocol["output"]["prepare_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    with writer_lock(root / protocol["output"]["writer_lock"], "prepare"):
        calibration, calibration_wakes = calibration_rows(protocol)
        neutral, role_key, virgin_wakes, provenance = materialize_virgin_test(protocol, root)
        calibration_path = root / protocol["output"]["calibration_manifest"]
        calibration_wake_path = root / protocol["output"]["calibration_wakes"]
        neutral_path = root / protocol["output"]["virgin_neutral_manifest"]
        virgin_wake_path = root / protocol["output"]["virgin_wakes"]
        role_path = root / protocol["output"]["virgin_role_key"]
        atomic_jsonl_new(calibration_path, calibration)
        atomic_jsonl_new(calibration_wake_path, calibration_wakes)
        atomic_jsonl_new(neutral_path, neutral)
        atomic_jsonl_new(virgin_wake_path, virgin_wakes)
        atomic_jsonl_new(role_path, role_key)
        forbidden = {"condition", "target_present", "split", "speaker_id", "command_text", "label", "reference", "cer"}
        forbidden_hits = sorted({key for row in neutral for key in row if key in forbidden})
        if forbidden_hits:
            raise V41bFailure(f"forbidden test-neutral fields: {forbidden_hits}")
        artifacts = {}
        for name, path in {
            "calibration_manifest": calibration_path,
            "calibration_wakes": calibration_wake_path,
            "virgin_neutral_manifest": neutral_path,
            "virgin_wakes": virgin_wake_path,
            "virgin_role_key": role_path,
        }.items():
            artifacts[name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "rows": sum(1 for _ in path.open("r", encoding="utf-8-sig")),
            }
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41B_PREPARE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "V41B_CALIBRATION_BOUND_AND_VIRGIN_TEST_MATERIALIZED",
            "created_at": utc_now(),
            "calibration": {
                "rows": len(calibration),
                "speakers": len({row["enrollment_speaker_id"] for row in calibration}),
                "condition_counts": dict(Counter(row["condition"] for row in calibration)),
                "evidence_tier": "historically exposed external calibration only",
            },
            "virgin_test": {
                "rows": len(neutral),
                "speakers": len(protocol["virgin_test"]["speakers"]),
                "neutral_forbidden_field_hits": forbidden_hits,
                **provenance,
            },
            "speaker_intersection": [],
            "artifacts": artifacts,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "git": git_state(),
        }
        atomic_json_new(receipt_path, receipt)
        append_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "stage": "prepare",
                "commit": receipt["git"]["commit"],
                "seed": protocol["virgin_test"]["seed"],
                "rows": len(neutral),
                "cer": "NA",
                "rr": "NA",
                "decision": receipt["status"],
            },
        )
        return receipt


def _split_rows(protocol: dict[str, Any], split: str, kind: str) -> list[dict[str, Any]]:
    root = output_root(protocol)
    if split == "calibration":
        name = protocol["output"]["calibration_wakes"] if kind == "wake" else protocol["output"]["calibration_manifest"]
    elif split == "virgin_test":
        name = protocol["output"]["virgin_neutral_manifest"]
    else:
        raise ValueError(split)
    path = root / name
    if not path.is_file():
        raise V41bFailure("V41b prepare receipt and manifests are required")
    rows = read_jsonl(path)
    if split == "virgin_test" and kind == "wake":
        unique: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in rows:
            key = (str(row["wake_audio"]), str(row["wake_audio_sha256"]), str(row["wake_text"]))
            if key not in unique:
                opaque = hashlib.sha256("\0".join(key).encode("utf-8")).hexdigest()[:24]
                unique[key] = {
                    "wake_id": f"v41b_neutral_wake_{opaque}",
                    "wake_audio": key[0],
                    "wake_audio_sha256": key[1],
                    "wake_text": key[2],
                }
        rows = sorted(unique.values(), key=lambda row: row["wake_id"])
    expected = (360 if split == "calibration" else 288) if kind == "wake" else 3600
    if len(rows) != expected:
        raise V41bFailure(f"unexpected {split} {kind} rows: {len(rows)}")
    return rows


def _separator_batches(model: Any, chunks: np.ndarray, preferred: int) -> tuple[np.ndarray, list[int]]:
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import normalize_raw

    output: list[np.ndarray] = []
    usage: list[int] = []
    offset = 0
    candidates = list(dict.fromkeys([preferred, 16, 8, 4, 2, 1]))
    while offset < len(chunks):
        progressed = False
        for candidate in candidates:
            size = min(candidate, len(chunks) - offset)
            try:
                tensor = torch.from_numpy(chunks[offset : offset + size]).cuda()
                with torch.inference_mode():
                    separated = normalize_raw(model(tensor))
                if separated.shape != (size, 2, chunks.shape[1]):
                    raise V41bFailure(f"separator shape drift: {separated.shape}")
                output.append(separated.astype(np.float32))
                usage.append(size)
                offset += size
                progressed = True
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if not progressed:
            raise V41bFailure("MossFormer separation failed even at batch=1")
    return np.concatenate(output, axis=0), usage


def separate(protocol_path: Path, split: str, kind: str) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    if not (root / protocol["output"]["prepare_receipt"]).is_file():
        raise V41bFailure("V41b prepare receipt missing")
    stage_root = root / split / kind
    receipt_path = stage_root / "SEPARATION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    rows = _split_rows(protocol, split, kind)
    sample_rate = int(protocol["audio"]["sample_rate_hz"])
    canonical_samples = int(round(float(protocol["audio"]["canonical_seconds"]) * sample_rate))
    chunk_samples = int(protocol["audio"]["chunk_samples"])
    starts = list(map(int, protocol["audio"]["chunk_start_samples"]))
    shard_rows = int(protocol["audio"]["shard_rows"])
    shard_dir = stage_root / "separation_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    lock = root / f"WRITER_{split}_{kind}.lock"
    started = time.perf_counter()
    import psutil
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    if not torch.cuda.is_available():
        raise V41bFailure("V41b separation requires CUDA")
    usage: Counter[int] = Counter()
    with writer_lock(lock, f"separate-{split}-{kind}"):
        wrapper, model = load_separator_model(resolve(protocol["models"]["clearvoice_runtime"]))
        torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(rows), shard_rows):
            end = min(offset + shard_rows, len(rows))
            shard = shard_dir / f"{offset:05d}_{end - 1:05d}.npz"
            identifiers = [str(row["wake_id"] if kind == "wake" else row["row_id"]) for row in rows[offset:end]]
            if shard.exists():
                with np.load(shard, allow_pickle=False) as payload:
                    if payload["ids"].astype(str).tolist() != identifiers or payload["tracks"].shape != (
                        len(identifiers), len(starts), 2, chunk_samples
                    ):
                        raise V41bFailure(f"existing shard contract drift: {shard}")
                continue
            waveforms = []
            for row in rows[offset:end]:
                raw_path = Path(str(row["wake_audio"] if kind == "wake" else row["command_audio"]))
                waveforms.append(load_audio(raw_path, sample_rate, canonical_samples))
            audio = np.stack(waveforms).astype(np.float32)
            chunks = np.stack([value[start : start + chunk_samples] for value in audio for start in starts]).astype(np.float32)
            tracks, used = _separator_batches(model, chunks, int(protocol["models"]["separation_batch_size"]))
            usage.update(used)
            reshaped = tracks.reshape(len(identifiers), len(starts), 2, chunk_samples)
            atomic_npz_new(
                shard,
                ids=np.asarray(identifiers),
                starts=np.asarray(starts, dtype=np.int32),
                tracks=reshaped.astype(np.float32),
            )
            print(f"V41b {split} {kind} separation {end}/{len(rows)}", flush=True)
        del model, wrapper
        gc.collect()
        torch.cuda.empty_cache()
        shards = sorted(shard_dir.glob("*.npz"))
        covered: list[str] = []
        for shard in shards:
            with np.load(shard, allow_pickle=False) as payload:
                covered.extend(payload["ids"].astype(str).tolist())
        expected_ids = [str(row["wake_id"] if kind == "wake" else row["row_id"]) for row in rows]
        if covered != expected_ids:
            raise V41bFailure(f"{split} {kind} shard coverage mismatch")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41B_SEPARATION_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "COMPLETE",
            "created_at": utc_now(),
            "split": split,
            "kind": kind,
            "rows": len(rows),
            "windows_per_row": len(starts),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "microbatches": {str(key): value for key, value in sorted(usage.items())},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "git": git_state(),
        }
        atomic_json_new(receipt_path, receipt)
        append_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "stage": f"separate_{split}_{kind}",
                "commit": receipt["git"]["commit"],
                "seed": protocol["virgin_test"]["seed"],
                "rows": len(rows),
                "cer": "NA",
                "rr": "NA",
                "decision": "COMPLETE",
            },
        )
        return receipt


def continuity_orders(tracks: np.ndarray, starts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Map anonymous tracks into two physical paths using overlap correlation."""
    from src.v41_enrollment_anchored_tracker import overlap_continuity

    value = np.asarray(tracks, dtype=np.float32)
    matrices = overlap_continuity(value, starts)
    orders = np.zeros((len(value), 2), dtype=np.int8)
    orders[0] = (0, 1)
    for window in range(1, len(value)):
        previous = orders[window - 1]
        identity = float(matrices[window - 1, previous[0], 0] + matrices[window - 1, previous[1], 1])
        swapped = float(matrices[window - 1, previous[0], 1] + matrices[window - 1, previous[1], 0])
        orders[window] = (1, 0) if swapped > identity else (0, 1)
    return orders, matrices


def overlap_add_physical_tracks(
    tracks: np.ndarray, starts: list[int], canonical_samples: int, peak_limit: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    value = np.asarray(tracks, dtype=np.float32)
    if value.ndim != 3 or value.shape[1] != 2:
        raise ValueError("tracks must have shape [windows,2,samples]")
    orders, matrices = continuity_orders(value, starts)
    output = np.zeros((2, canonical_samples), dtype=np.float64)
    weight = np.zeros((2, canonical_samples), dtype=np.float64)
    chunk_samples = value.shape[-1]
    for window, start in enumerate(starts):
        end = min(canonical_samples, start + chunk_samples)
        width = end - start
        envelope = np.ones(width, dtype=np.float64)
        if window > 0:
            overlap = max(0, starts[window - 1] + chunk_samples - start)
            overlap = min(overlap, width)
            if overlap:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                envelope[:overlap] *= np.sin(phase) ** 2
        if window + 1 < len(starts):
            overlap = max(0, start + chunk_samples - starts[window + 1])
            overlap = min(overlap, width)
            if overlap:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                envelope[-overlap:] *= np.cos(phase) ** 2
        for physical in range(2):
            anonymous = int(orders[window, physical])
            output[physical, start:end] += value[window, anonymous, :width] * envelope
            weight[physical, start:end] += envelope
    output = np.divide(output, np.maximum(weight, 1e-8)).astype(np.float32)
    peak = float(np.max(np.abs(output)))
    if peak > peak_limit:
        output *= float(peak_limit / peak)
    return output, orders, matrices


def reconstruct_wakes(protocol_path: Path, split: str) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    stage_root = root / split / "wake"
    separation_receipt = stage_root / "SEPARATION_RECEIPT.json"
    if not separation_receipt.is_file():
        raise V41bFailure(f"{split} wake separation is incomplete")
    receipt_path = stage_root / "RECONSTRUCTION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    manifest_path = stage_root / "reconstructed_wakes.jsonl"
    starts = list(map(int, protocol["audio"]["chunk_start_samples"]))
    canonical_samples = int(round(float(protocol["audio"]["canonical_seconds"]) * int(protocol["audio"]["sample_rate_hz"])))
    sample_rate = int(protocol["audio"]["sample_rate_hz"])
    peak_limit = float(protocol["audio"]["peak_limit"])
    output_dir = stage_root / "reconstructed_tracks"
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with writer_lock(root / f"WRITER_{split}_wake_reconstruct.lock", f"reconstruct-{split}-wake"):
        for shard in sorted((stage_root / "separation_shards").glob("*.npz")):
            with np.load(shard, allow_pickle=False) as payload:
                ids = payload["ids"].astype(str)
                tracks = payload["tracks"].astype(np.float32)
            for row_id, row_tracks in zip(ids, tracks, strict=True):
                directory = output_dir / row_id
                paths = [directory / "track_0.wav", directory / "track_1.wav"]
                if not all(path.is_file() for path in paths):
                    reconstructed, orders, matrices = overlap_add_physical_tracks(row_tracks, starts, canonical_samples, peak_limit)
                    directory.mkdir(parents=True, exist_ok=True)
                    for index, path in enumerate(paths):
                        temporary = path.with_name(path.name + f".tmp.{os.getpid()}.wav")
                        sf.write(temporary, reconstructed[index], sample_rate, subtype="PCM_16")
                        os.replace(temporary, path)
                else:
                    _, orders, matrices = overlap_add_physical_tracks(row_tracks, starts, canonical_samples, peak_limit)
                rows.append(
                    {
                        "wake_id": row_id,
                        "track_0": str(paths[0]),
                        "track_0_sha256": sha256_file(paths[0]),
                        "track_1": str(paths[1]),
                        "track_1_sha256": sha256_file(paths[1]),
                        "anonymous_track_orders": orders.tolist(),
                        "continuity": matrices.tolist(),
                    }
                )
        expected = len(_split_rows(protocol, split, "wake"))
        if len(rows) != expected or len({row["wake_id"] for row in rows}) != expected:
            raise V41bFailure(f"{split} wake reconstruction coverage mismatch")
        atomic_jsonl_new(manifest_path, rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41B_WAKE_RECONSTRUCTION_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "COMPLETE",
            "created_at": utc_now(),
            "split": split,
            "rows": len(rows),
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "separation_receipt_sha256": sha256_file(separation_receipt),
            "runtime_seconds": time.perf_counter() - started,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "git": git_state(),
        }
        atomic_json_new(receipt_path, receipt)
        append_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "stage": f"reconstruct_{split}_wake",
                "commit": receipt["git"]["commit"],
                "seed": protocol["virgin_test"]["seed"],
                "rows": len(rows),
                "cer": "NA",
                "rr": "NA",
                "decision": "COMPLETE",
            },
        )
        return receipt


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def wake_asr(protocol_path: Path, split: str) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    stage_root = root / split / "wake"
    reconstruction_receipt = stage_root / "RECONSTRUCTION_RECEIPT.json"
    if not reconstruction_receipt.is_file():
        raise V41bFailure(f"{split} wake reconstruction missing")
    receipt_path = stage_root / "WAKE_TRACK_ASR_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import psutil
    import torch
    from src.v30_waketrack_p0l_separated_asr import prepare_firered, transcribe_batch

    cfg = protocol["models"]
    code_root = resolve(cfg["firered_code_root"])
    model_root = resolve(cfg["firered_model_root"])
    if _git_commit(code_root) not in (None, cfg["firered_code_commit"]):
        raise V41bFailure("FireRed code commit drift")
    if _git_commit(model_root) not in (None, cfg["firered_model_commit"]):
        raise V41bFailure("FireRed model commit drift")
    prepare_firered(code_root)
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    manifest_path = stage_root / "reconstructed_wakes.jsonl"
    manifest = read_jsonl(manifest_path)
    output_path = stage_root / "wake_track_asr.jsonl"
    lock = root / f"WRITER_{split}_wake_asr.lock"
    with writer_lock(lock, f"wake-asr-{split}"):
        torch.manual_seed(20260818)
        torch.cuda.manual_seed_all(20260818)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        load_started = time.perf_counter()
        model = FireRedAsr2.from_pretrained("aed", str(model_root), FireRedAsr2Config(**cfg["firered_decode"]))
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_started
        smoke = model.transcribe(["v41b_warmup"], [str(resolve(cfg["firered_smoke_wav"]))])
        if not smoke or str(smoke[0].get("text", "")) != "你好世界":
            raise V41bFailure(f"FireRed smoke mismatch: {smoke}")
        ids: list[str] = []
        paths: list[str] = []
        for row in manifest:
            ids.extend([f"{row['wake_id']}::0", f"{row['wake_id']}::1"])
            paths.extend([str(row["track_0"]), str(row["track_1"])])
        batch_sizes = [int(cfg["firered_preferred_batch_size"]), *map(int, cfg["firered_fallback_batch_sizes"])]
        batch_sizes = list(dict.fromkeys(batch_sizes))
        raw: dict[str, dict[str, Any]] = {}
        usage: Counter[int] = Counter()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        block = max(batch_sizes) * 8
        for offset in range(0, len(ids), block):
            current_ids = ids[offset : offset + block]
            current_paths = paths[offset : offset + block]
            values, used = transcribe_batch(model, current_ids, current_paths, batch_sizes)
            usage.update(used)
            for item_id, value in zip(current_ids, values, strict=True):
                raw[item_id] = {"text": str(value.get("text", "")), "status": "ok"}
            print(f"V41b {split} wake track FireRed {min(offset + block, len(ids))}/{len(ids)}", flush=True)
        torch.cuda.synchronize()
        rows = []
        for row in manifest:
            wake_id = str(row["wake_id"])
            rows.append(
                {
                    "wake_id": wake_id,
                    "track_0_text": raw[f"{wake_id}::0"]["text"],
                    "track_1_text": raw[f"{wake_id}::1"]["text"],
                    "track_0_status": raw[f"{wake_id}::0"]["status"],
                    "track_1_status": raw[f"{wake_id}::1"]["status"],
                }
            )
        if len(rows) != len(manifest):
            raise V41bFailure(f"{split} wake ASR coverage mismatch")
        atomic_jsonl_new(output_path, rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41B_WAKE_TRACK_ASR_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "COMPLETE",
            "created_at": utc_now(),
            "split": split,
            "rows": len(rows),
            "track_transcriptions": len(ids),
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "reconstruction_receipt_sha256": sha256_file(reconstruction_receipt),
            "load_seconds": load_seconds,
            "runtime_seconds": time.perf_counter() - started,
            "batch_usage": {str(key): value for key, value in sorted(usage.items())},
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "git": git_state(),
        }
        atomic_json_new(receipt_path, receipt)
        append_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "stage": f"wake_asr_{split}",
                "commit": receipt["git"]["commit"],
                "seed": protocol["virgin_test"]["seed"],
                "rows": len(rows),
                "cer": "NA",
                "rr": "NA",
                "decision": "COMPLETE",
            },
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return receipt


def normalized_text_similarity(reference: str, hypothesis: str) -> float:
    from src.metrics import cer_counts, normalize_text

    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    errors, _ = cer_counts(ref, hyp)
    return float(max(0.0, 1.0 - errors / max(len(ref), len(hyp), 1)))


def _embedding_matrix(embedded: dict[str, np.ndarray], paths: list[Path]) -> np.ndarray:
    matrix = np.stack([embedded[str(path.resolve())] for path in paths]).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise V41bFailure("non-finite speaker embedding")
    return matrix


def score_wakes(protocol_path: Path, split: str, backbone: str) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    stage_root = root / split / "wake"
    reconstruction_receipt = stage_root / "RECONSTRUCTION_RECEIPT.json"
    asr_receipt = stage_root / "WAKE_TRACK_ASR_RECEIPT.json"
    if not reconstruction_receipt.is_file() or not asr_receipt.is_file():
        raise V41bFailure(f"{split} wake reconstruction/ASR incomplete")
    receipt_path = stage_root / f"{backbone.upper()}_WAKE_EMBEDDING_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    wake_rows = _split_rows(protocol, split, "wake")
    reconstructed = {str(row["wake_id"]): row for row in read_jsonl(stage_root / "reconstructed_wakes.jsonl")}
    asr = {str(row["wake_id"]): row for row in read_jsonl(stage_root / "wake_track_asr.jsonl")}
    ids = [str(row["wake_id"]) for row in wake_rows]
    if set(ids) != set(reconstructed) or set(ids) != set(asr):
        raise V41bFailure(f"{split} wake artifact key mismatch")
    raw_paths = [Path(str(row["wake_audio"])) for row in wake_rows]
    track_paths = [Path(str(reconstructed[wake_id][f"track_{track}"])) for wake_id in ids for track in range(2)]
    model_key = "eres_model" if backbone == "eres" else "campp_model"
    batch_key = "eres_batch_size" if backbone == "eres" else "campp_batch_size"
    output_path = stage_root / f"{backbone}_wake_embeddings.npz"
    lock = root / f"WRITER_{split}_{backbone}_wake_score.lock"
    with writer_lock(lock, f"score-wake-{split}-{backbone}"):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        scorer = FunASRBatchSpeakerScorer(model=protocol["models"][model_key], device="cuda", batch_input=True)
        all_paths = raw_paths + track_paths
        embedded: dict[str, np.ndarray] = {}
        batch = int(protocol["models"][batch_key])
        block = max(batch, 256)
        for offset in range(0, len(all_paths), block):
            current = all_paths[offset : offset + block]
            embedded.update(embed_paths_true_batch(scorer, current, batch))
            print(f"V41b {split} {backbone} wake embeddings {min(offset + block, len(all_paths))}/{len(all_paths)}", flush=True)
        raw_matrix = _embedding_matrix(embedded, raw_paths)
        track_matrix = _embedding_matrix(embedded, track_paths).reshape(len(ids), 2, -1)
        content = np.asarray(
            [
                [
                    normalized_text_similarity(str(row["wake_text"]), str(asr[row["wake_id"]]["track_0_text"])),
                    normalized_text_similarity(str(row["wake_text"]), str(asr[row["wake_id"]]["track_1_text"])),
                ]
                for row in wake_rows
            ],
            dtype=np.float32,
        )
        raw_track_similarity = np.einsum("rtd,rd->rt", track_matrix, raw_matrix).astype(np.float32)
        selected = content.argmax(axis=1).astype(np.int8)
        margins = np.abs(content[:, 0] - content[:, 1]).astype(np.float32)
        atomic_npz_new(
            output_path,
            wake_ids=np.asarray(ids),
            wake_audio_keys=np.asarray([str(path.resolve()) for path in raw_paths]),
            raw_embeddings=raw_matrix,
            track_embeddings=track_matrix,
            content_similarity=content,
            content_selected_track=selected,
            content_margin=margins,
            raw_track_similarity=raw_track_similarity,
        )
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41B_WAKE_EMBEDDING_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "COMPLETE",
            "created_at": utc_now(),
            "split": split,
            "backbone": backbone,
            "rows": len(ids),
            "embedding_dimension": int(raw_matrix.shape[1]),
            "content_selected_track_counts": dict(Counter(map(str, selected.tolist()))),
            "content_margin_below_dual_hypothesis": int(
                np.sum(margins < float(protocol["wake_track"]["retain_two_hypotheses_if_margin_below"]))
            ),
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "git": git_state(),
        }
        atomic_json_new(receipt_path, receipt)
        append_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "stage": f"score_wake_{split}_{backbone}",
                "commit": receipt["git"]["commit"],
                "seed": protocol["virgin_test"]["seed"],
                "rows": len(ids),
                "cer": "NA",
                "rr": "NA",
                "decision": "COMPLETE",
            },
        )
        return receipt


def evaluate_calibration_wake_selection(protocol_path: Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    stage_root = root / "calibration" / "wake"
    receipt_path = stage_root / "V41B_CALIBRATION_WAKE_SELECTION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    required = [stage_root / "RECONSTRUCTION_RECEIPT.json", stage_root / "WAKE_TRACK_ASR_RECEIPT.json"]
    if not all(path.is_file() for path in required):
        raise V41bFailure("calibration wake reconstruction/ASR incomplete")
    from src.v30_waketrack_p0f_mossformer_gray_cascade import si_sdr

    wakes = _split_rows(protocol, "calibration", "wake")
    reconstructed = {str(row["wake_id"]): row for row in read_jsonl(stage_root / "reconstructed_wakes.jsonl")}
    asr = {str(row["wake_id"]): row for row in read_jsonl(stage_root / "wake_track_asr.jsonl")}
    counters: defaultdict[str, Counter[str]] = defaultdict(Counter)
    details: defaultdict[str, list[tuple[float, float, float]]] = defaultdict(list)
    sample_rate = int(protocol["audio"]["sample_rate_hz"])
    canonical = int(round(float(protocol["audio"]["canonical_seconds"]) * sample_rate))
    for wake in wakes:
        wake_id = str(wake["wake_id"])
        target = load_audio(Path(str(wake["source_audio"])), sample_rate, canonical)
        tracks = [
            load_audio(Path(str(reconstructed[wake_id][f"track_{index}"])), sample_rate, canonical) for index in range(2)
        ]
        quality = [si_sdr(track, target) for track in tracks]
        oracle = int(np.argmax(quality))
        content = [
            normalized_text_similarity(str(wake["wake_text"]), str(asr[wake_id][f"track_{index}_text"]))
            for index in range(2)
        ]
        selected = int(np.argmax(content))
        kind = str(wake.get("kind", "unknown"))
        counters[kind]["rows"] += 1
        counters[kind]["correct"] += int(selected == oracle)
        details[kind].append((max(content), abs(content[0] - content[1]), quality[oracle] - quality[1 - oracle]))
    by_kind = {}
    for kind, counts in sorted(counters.items()):
        values = np.asarray(details[kind], dtype=np.float64)
        by_kind[kind] = {
            "rows": int(counts["rows"]),
            "content_selected_identity_correct": int(counts["correct"]),
            "content_selected_identity_accuracy": counts["correct"] / counts["rows"],
            "best_content_similarity_mean": float(values[:, 0].mean()),
            "content_margin_mean": float(values[:, 1].mean()),
            "oracle_sisdr_margin_mean_db": float(values[:, 2].mean()),
        }
    total = sum(item["rows"] for item in by_kind.values())
    correct = sum(item["content_selected_identity_correct"] for item in by_kind.values())
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41B_CALIBRATION_WAKE_SELECTION_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "CALIBRATION_DIAGNOSTIC_COMPLETE_NOT_VIRGIN_TEST",
        "created_at": utc_now(),
        "rows": total,
        "identity_correct": correct,
        "identity_accuracy": correct / total,
        "by_kind": by_kind,
        "selection_inputs": "official wake text and two separated-track FireRed predictions only",
        "role_key_use": "calibration target source used only to score identity after track decisions",
        "input_receipts": {path.name: sha256_file(path) for path in required},
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "virgin_test_role_key_joins": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "git": git_state(),
    }
    atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / protocol["output"]["experiment_matrix"],
        {
            "created_at": receipt["created_at"],
            "stage": "calibration_wake_selection",
            "commit": receipt["git"]["commit"],
            "seed": protocol["virgin_test"]["seed"],
            "rows": total,
            "cer": "NA",
            "rr": "NA",
            "decision": "CONTINUE",
        },
    )
    return receipt


def _load_wake_embedding_map(path: Path) -> dict[str, dict[str, np.ndarray | float | int]]:
    with np.load(path, allow_pickle=False) as payload:
        keys = payload["wake_audio_keys"].astype(str)
        raw = payload["raw_embeddings"].astype(np.float32)
        tracks = payload["track_embeddings"].astype(np.float32)
        content = payload["content_similarity"].astype(np.float32)
        selected = payload["content_selected_track"].astype(np.int8)
        margins = payload["content_margin"].astype(np.float32)
    return {
        str(key): {
            "raw": raw[index],
            "tracks": tracks[index],
            "content": content[index],
            "selected": int(selected[index]),
            "margin": float(margins[index]),
        }
        for index, key in enumerate(keys)
    }


def score_commands(protocol_path: Path, split: str, backbone: str) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    stage_root = root / split / "command"
    separation_receipt = stage_root / "SEPARATION_RECEIPT.json"
    wake_embedding_path = root / split / "wake" / f"{backbone}_wake_embeddings.npz"
    wake_receipt = root / split / "wake" / f"{backbone.upper()}_WAKE_EMBEDDING_RECEIPT.json"
    if not separation_receipt.is_file() or not wake_embedding_path.is_file() or not wake_receipt.is_file():
        raise V41bFailure(f"{split} separation/wake embeddings incomplete for {backbone}")
    receipt_path = stage_root / f"{backbone.upper()}_COMMAND_SCORE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch
    from src.v41_enrollment_anchored_tracker import overlap_continuity

    rows = _split_rows(protocol, split, "command")
    row_by_id = {str(row["row_id"]): row for row in rows}
    wake_embeddings = _load_wake_embedding_map(wake_embedding_path)
    output_dir = stage_root / f"{backbone}_score_shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_key = "eres_model" if backbone == "eres" else "campp_model"
    batch_key = "eres_batch_size" if backbone == "eres" else "campp_batch_size"
    batch = int(protocol["models"][batch_key])
    sample_rate = int(protocol["audio"]["sample_rate_hz"])
    starts = list(map(int, protocol["audio"]["chunk_start_samples"]))
    lock = root / f"WRITER_{split}_{backbone}_command_score.lock"
    with writer_lock(lock, f"score-command-{split}-{backbone}"):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        scorer = FunASRBatchSpeakerScorer(model=protocol["models"][model_key], device="cuda", batch_input=True)
        completed = 0
        for separation_path in sorted((stage_root / "separation_shards").glob("*.npz")):
            destination = output_dir / separation_path.name
            with np.load(separation_path, allow_pickle=False) as payload:
                ids = payload["ids"].astype(str)
                tracks = payload["tracks"].astype(np.float32)
            if destination.exists():
                with np.load(destination, allow_pickle=False) as prior:
                    if prior["ids"].astype(str).tolist() != ids.tolist():
                        raise V41bFailure(f"existing score shard id drift: {destination}")
                completed += len(ids)
                continue
            current_rows = [row_by_id[row_id] for row_id in ids]
            wake_values = []
            for row in current_rows:
                key = str(Path(str(row["wake_audio"])).resolve())
                if key not in wake_embeddings:
                    raise V41bFailure(f"missing wake embedding for {key}")
                wake_values.append(wake_embeddings[key])
            raw_paths = [Path(str(row["command_audio"])) for row in current_rows]
            with tempfile.TemporaryDirectory(prefix=f"v41b_{split}_{backbone}_", dir=stage_root) as temporary_name:
                temporary = Path(temporary_name)
                track_paths: list[Path] = []
                for row_index, row_id in enumerate(ids):
                    for window in range(tracks.shape[1]):
                        for track in range(2):
                            path = temporary / f"{row_index:03d}_{window}_{track}.wav"
                            sf.write(path, tracks[row_index, window, track], sample_rate, subtype="PCM_16")
                            track_paths.append(path)
                all_paths = raw_paths + track_paths
                embedded: dict[str, np.ndarray] = {}
                block = max(batch, 256)
                for offset in range(0, len(all_paths), block):
                    current = all_paths[offset : offset + block]
                    embedded.update(embed_paths_true_batch(scorer, current, batch))
                raw_matrix = _embedding_matrix(embedded, raw_paths)
                track_matrix = _embedding_matrix(embedded, track_paths).reshape(len(ids), tracks.shape[1], 2, -1)
            wake_raw = np.stack([np.asarray(value["raw"], dtype=np.float32) for value in wake_values])
            wake_tracks = np.stack([np.asarray(value["tracks"], dtype=np.float32) for value in wake_values])
            content = np.stack([np.asarray(value["content"], dtype=np.float32) for value in wake_values])
            selected = np.asarray([int(value["selected"]) for value in wake_values], dtype=np.int8)
            margin = np.asarray([float(value["margin"]) for value in wake_values], dtype=np.float32)
            raw_to_raw = np.einsum("rd,rd->r", raw_matrix, wake_raw).astype(np.float32)
            raw_to_wake_tracks = np.einsum("rd,rtd->rt", raw_matrix, wake_tracks).astype(np.float32)
            tracks_to_raw = np.einsum("rctd,rd->rct", track_matrix, wake_raw).astype(np.float32)
            tracks_to_wake_tracks = np.einsum("rctd,rkd->rctk", track_matrix, wake_tracks).astype(np.float32)
            activity = np.sqrt(np.mean(tracks * tracks, axis=-1) + 1e-12).astype(np.float32)
            continuity = np.stack([overlap_continuity(row_tracks, starts) for row_tracks in tracks]).astype(np.float32)
            atomic_npz_new(
                destination,
                ids=ids,
                raw_to_raw=raw_to_raw,
                raw_to_wake_tracks=raw_to_wake_tracks,
                tracks_to_raw=tracks_to_raw,
                tracks_to_wake_tracks=tracks_to_wake_tracks,
                wake_content_similarity=content,
                wake_content_selected_track=selected,
                wake_content_margin=margin,
                activity=activity,
                continuity=continuity,
            )
            completed += len(ids)
            print(f"V41b {split} {backbone} command scores {completed}/{len(rows)}", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        shards = sorted(output_dir.glob("*.npz"))
        covered: list[str] = []
        for path in shards:
            with np.load(path, allow_pickle=False) as payload:
                covered.extend(payload["ids"].astype(str).tolist())
        if covered != [str(row["row_id"]) for row in rows]:
            raise V41bFailure(f"{split} {backbone} command-score coverage mismatch")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41B_COMMAND_SCORE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "COMPLETE",
            "created_at": utc_now(),
            "split": split,
            "backbone": backbone,
            "rows": len(rows),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "separation_receipt_sha256": sha256_file(separation_receipt),
            "wake_embedding_receipt_sha256": sha256_file(wake_receipt),
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "git": git_state(),
        }
        atomic_json_new(receipt_path, receipt)
        append_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "stage": f"score_command_{split}_{backbone}",
                "commit": receipt["git"]["commit"],
                "seed": protocol["virgin_test"]["seed"],
                "rows": len(rows),
                "cer": "NA",
                "rr": "NA",
                "decision": "COMPLETE",
            },
        )
        return receipt


def _summary(prefix: str, values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    ordered = np.sort(flat)
    return {
        f"{prefix}_mean": float(flat.mean()),
        f"{prefix}_median": float(np.median(flat)),
        f"{prefix}_min": float(flat.min()),
        f"{prefix}_max": float(flat.max()),
        f"{prefix}_top2_mean": float(ordered[-min(2, len(ordered)) :].mean()),
        f"{prefix}_std": float(flat.std()),
    }


def _tracker_diagnostic(
    eres: np.ndarray,
    campp: np.ndarray,
    continuity: np.ndarray,
    activity: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    from src.v41_enrollment_anchored_tracker import decode_tracker

    decoder_cfg = {
        "eres_weight": float(cfg["eres_weight"]),
        "campp_weight": float(cfg["campp_weight"]),
        "eres_center": 0.35,
        "campp_center": 0.25,
        "eres_scale": 0.20,
        "campp_scale": 0.15,
        "dual_backbone_agreement_bonus": 0.12,
        "overlap_continuity_weight": float(cfg["overlap_continuity_weight"]),
        "target_to_off_penalty": float(cfg["target_to_off_penalty"]),
        "off_to_target_penalty": float(cfg["off_to_target_penalty"]),
        "unknown_transition_penalty": float(cfg["unknown_transition_penalty"]),
        "off_emission": 0.0,
        "unknown_emission_bias": -0.15,
        "unknown_ambiguity_scale": 0.35,
        "beam_width": int(cfg["beam_width"]),
        "top2_margin_abstain_below": float(cfg["top2_margin_abstain_below"]),
    }
    result = decode_tracker(eres, campp, decoder_cfg, continuity=continuity, activity=activity)
    target_states = np.asarray([state if state < 2 else -1 for state in result.path], dtype=np.int8)
    runs = []
    current = 0
    for state in target_states:
        if state >= 0:
            current += 1
            runs.append(current)
        else:
            current = 0
    selected_continuity = []
    for index in range(1, len(target_states)):
        if target_states[index - 1] >= 0 and target_states[index] >= 0:
            selected_continuity.append(
                float(continuity[index - 1, target_states[index - 1], target_states[index]])
            )
    return {
        "path": result.path,
        "score": result.score,
        "margin": result.top2_margin,
        "abstain": result.abstain,
        "target_windows": result.target_windows,
        "longest_target_run": max(runs, default=0),
        "selected_continuity_mean": float(np.mean(selected_continuity)) if selected_continuity else 0.0,
    }


def v41b_feature_row(
    eres: dict[str, np.ndarray], campp: dict[str, np.ndarray], protocol: dict[str, Any]
) -> tuple[dict[str, float], dict[str, Any]]:
    if int(eres["wake_content_selected_track"]) != int(campp["wake_content_selected_track"]):
        raise V41bFailure("wake content selector differs across speaker backbones")
    selected = int(eres["wake_content_selected_track"])
    content = np.asarray(eres["wake_content_similarity"], dtype=np.float64)
    margin = float(eres["wake_content_margin"])
    dual = margin < float(protocol["wake_track"]["retain_two_hypotheses_if_margin_below"])
    values: dict[str, float] = {}
    effective: dict[str, np.ndarray] = {}
    bank_by_backbone: dict[str, np.ndarray] = {}
    other_by_backbone: dict[str, np.ndarray] = {}
    for name, row in (("eres", eres), ("campp", campp)):
        raw = np.asarray(row["tracks_to_raw"], dtype=np.float64)
        wake_tracks = np.asarray(row["tracks_to_wake_tracks"], dtype=np.float64)
        chosen = wake_tracks[..., selected]
        other = wake_tracks[..., 1 - selected]
        if dual:
            chosen = wake_tracks.max(axis=-1)
            other = wake_tracks.min(axis=-1)
        bank = np.maximum(raw, chosen)
        penalty = float(protocol["tracker"]["negative_prototype_penalty"]) * other
        effective[name] = bank - penalty
        bank_by_backbone[name] = bank
        other_by_backbone[name] = other
        maximum = bank.max(axis=1)
        minimum = bank.min(axis=1)
        margins = maximum - minimum
        selected_other = other[np.arange(len(bank)), bank.argmax(axis=1)]
        values.update(_summary(f"{name}_bank_max", maximum))
        values.update(_summary(f"{name}_bank_margin", margins))
        values.update(_summary(f"{name}_selected_other", selected_other))
        values.update(_summary(f"{name}_effective_max", effective[name].max(axis=1)))
        values[f"{name}_raw_command_to_raw_wake"] = float(row["raw_to_raw"])
        raw_tracks = np.sort(np.asarray(row["raw_to_wake_tracks"], dtype=np.float64))
        values[f"{name}_raw_command_to_wake_track_max"] = float(raw_tracks[-1])
        values[f"{name}_raw_command_to_wake_track_min"] = float(raw_tracks[0])
        values[f"{name}_raw_command_to_wake_track_margin"] = float(raw_tracks[-1] - raw_tracks[0])
    emax = effective["eres"].max(axis=1)
    cmax = effective["campp"].max(axis=1)
    combined = float(protocol["tracker"]["eres_weight"]) * effective["eres"] + float(
        protocol["tracker"]["campp_weight"]
    ) * effective["campp"]
    values.update(_summary("combined_effective_max", combined.max(axis=1)))
    values.update(_summary("combined_effective_margin", combined.max(axis=1) - combined.min(axis=1)))
    agreement = effective["eres"].argmax(axis=1) == effective["campp"].argmax(axis=1)
    values["backbone_agreement_mean"] = float(agreement.mean())
    values["backbone_agreement_count"] = float(agreement.sum())
    values["dual_wake_hypothesis"] = float(dual)
    ordered_content = np.sort(content)
    values["wake_content_best"] = float(ordered_content[-1])
    values["wake_content_second"] = float(ordered_content[0])
    values["wake_content_margin"] = float(margin)
    continuity = np.asarray(eres["continuity"], dtype=np.float64)
    activity = np.asarray(eres["activity"], dtype=np.float64)
    if not np.allclose(continuity, campp["continuity"], atol=1e-6) or not np.allclose(
        activity, campp["activity"], atol=1e-6
    ):
        raise V41bFailure("audio-derived command diagnostics differ across backbones")
    tracker = _tracker_diagnostic(effective["eres"], effective["campp"], continuity, activity, protocol["tracker"])
    values["tracker_score"] = float(tracker["score"])
    values["tracker_top2_margin"] = float(tracker["margin"])
    values["tracker_abstain"] = float(tracker["abstain"])
    values["tracker_target_windows"] = float(tracker["target_windows"])
    values["tracker_longest_target_run"] = float(tracker["longest_target_run"])
    values["tracker_selected_continuity_mean"] = float(tracker["selected_continuity_mean"])
    values.update(_summary("track_activity", activity))
    values.update(_summary("eres_window_max", emax))
    values.update(_summary("campp_window_max", cmax))
    diagnostics = {
        "tracker_path": list(map(int, tracker["path"])),
        "tracker_abstain": bool(tracker["abstain"]),
        "dual_wake_hypothesis": bool(dual),
    }
    return values, diagnostics


def _row_from_score_payload(payload: Any, index: int) -> dict[str, np.ndarray]:
    return {key: np.asarray(payload[key][index]) for key in payload.files if key != "ids"}


def extract_features(protocol_path: Path, split: str) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    stage_root = root / split / "command"
    receipts = [stage_root / f"{name.upper()}_COMMAND_SCORE_RECEIPT.json" for name in ("eres", "campp")]
    if not all(path.is_file() for path in receipts):
        raise V41bFailure(f"{split} dual-backbone command scores incomplete")
    receipt_path = stage_root / "FEATURE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    feature_path = stage_root / "v41b_features.npz"
    diagnostic_path = stage_root / "v41b_neutral_diagnostics.jsonl"
    identifiers: list[str] = []
    feature_rows: list[dict[str, float]] = []
    diagnostics: list[dict[str, Any]] = []
    started = time.perf_counter()
    eres_paths = sorted((stage_root / "eres_score_shards").glob("*.npz"))
    campp_paths = sorted((stage_root / "campp_score_shards").glob("*.npz"))
    if [path.name for path in eres_paths] != [path.name for path in campp_paths]:
        raise V41bFailure(f"{split} dual-backbone shard names differ")
    for eres_path, campp_path in zip(eres_paths, campp_paths, strict=True):
        with np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            ids = eres["ids"].astype(str)
            if ids.tolist() != campp["ids"].astype(str).tolist():
                raise V41bFailure(f"score row mismatch: {eres_path.name}")
            for index, row_id in enumerate(ids):
                features, detail = v41b_feature_row(
                    _row_from_score_payload(eres, index), _row_from_score_payload(campp, index), protocol
                )
                identifiers.append(row_id)
                feature_rows.append(features)
                diagnostics.append({"row_id": row_id, **detail})
    if not feature_rows:
        raise V41bFailure(f"no {split} V41b features")
    names = sorted(feature_rows[0])
    if any(sorted(row) != names for row in feature_rows):
        raise V41bFailure("V41b feature schema drift across rows")
    matrix = np.asarray([[row[name] for name in names] for row in feature_rows], dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise V41bFailure("V41b feature matrix contains NaN/Inf")
    expected_ids = [str(row["row_id"]) for row in _split_rows(protocol, split, "command")]
    if identifiers != expected_ids:
        raise V41bFailure(f"{split} V41b feature coverage mismatch")
    atomic_npz_new(feature_path, ids=np.asarray(identifiers), feature_names=np.asarray(names), features=matrix)
    atomic_jsonl_new(diagnostic_path, diagnostics)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41B_FEATURE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "COMPLETE",
        "created_at": utc_now(),
        "split": split,
        "rows": len(identifiers),
        "feature_dimension": len(names),
        "feature_names": names,
        "features": {"path": str(feature_path), "sha256": sha256_file(feature_path)},
        "neutral_diagnostics": {"path": str(diagnostic_path), "sha256": sha256_file(diagnostic_path)},
        "score_receipts": {path.name: sha256_file(path) for path in receipts},
        "runtime_seconds": time.perf_counter() - started,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "git": git_state(),
    }
    atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / protocol["output"]["experiment_matrix"],
        {
            "created_at": receipt["created_at"],
            "stage": f"features_{split}",
            "commit": receipt["git"]["commit"],
            "seed": protocol["virgin_test"]["seed"],
            "rows": len(identifiers),
            "cer": "NA",
            "rr": "NA",
            "decision": "COMPLETE",
        },
    )
    return receipt


def _binary_presence_metrics(
    probabilities: np.ndarray, labels: np.ndarray, threshold: float, conditions: list[str] | None = None
) -> dict[str, Any]:
    accepted = np.asarray(probabilities) >= float(threshold)
    target = np.asarray(labels, dtype=bool)
    true_accepts = int(np.sum(accepted & target))
    false_accepts = int(np.sum(accepted & ~target))
    positives = int(np.sum(target))
    negatives = int(np.sum(~target))
    recall = true_accepts / positives if positives else 0.0
    fpr = false_accepts / negatives if negatives else 0.0
    result: dict[str, Any] = {
        "threshold": float(threshold),
        "rows": int(len(target)),
        "target_present": positives,
        "target_absent": negatives,
        "true_accepts": true_accepts,
        "false_accepts": false_accepts,
        "target_recall": recall,
        "fpr": fpr,
        "utility": 0.55 * recall + 0.45 * (1.0 - fpr),
    }
    if conditions is not None:
        by_condition = {}
        values = np.asarray(conditions)
        for condition in sorted(set(conditions)):
            mask = values == condition
            by_condition[condition] = {
                "rows": int(mask.sum()),
                "target_present": int(np.sum(target[mask])),
                "accepted": int(np.sum(accepted[mask])),
                "accept_rate": float(np.mean(accepted[mask])),
            }
        result["by_condition"] = by_condition
    return result


def _model_from_spec(spec: dict[str, Any], seed: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if spec["kind"] == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=float(spec["C"]), max_iter=3000, solver="lbfgs", random_state=seed
                    ),
                ),
            ]
        )
    if spec["kind"] == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=int(spec["max_leaf_nodes"]),
            l2_regularization=float(spec["l2_regularization"]),
            early_stopping=False,
            random_state=seed,
        )
    raise V41bFailure(f"unknown presence model: {spec}")


def _select_threshold(
    probabilities: np.ndarray, labels: np.ndarray, maximum_fpr: float, conditions: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    finite = np.asarray(probabilities, dtype=np.float64)
    candidates = [float(np.nextafter(finite.max(), np.inf)), *sorted(set(map(float, finite)), reverse=True)]
    rows = [_binary_presence_metrics(probabilities, labels, threshold, conditions) for threshold in candidates]
    feasible = [row for row in rows if float(row["fpr"]) <= maximum_fpr + 1e-12]
    pool = feasible if feasible else rows
    selected = max(
        pool,
        key=lambda row: (
            float(row["utility"]),
            float(row["target_recall"]),
            -float(row["fpr"]),
            float(row["threshold"]),
        ),
    )
    pareto: list[dict[str, Any]] = []
    best_recall = -1.0
    for row in sorted(rows, key=lambda item: (item["fpr"], -item["target_recall"])):
        if float(row["target_recall"]) > best_recall + 1e-12:
            pareto.append({key: value for key, value in row.items() if key != "by_condition"})
            best_recall = float(row["target_recall"])
    return selected, pareto


def _atomic_pickle_new(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def fit_presence_head(protocol_path: Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    feature_receipt_path = root / "calibration" / "command" / "FEATURE_RECEIPT.json"
    if not feature_receipt_path.is_file():
        raise V41bFailure("calibration features are incomplete")
    models_root = root / "models"
    receipt_path = models_root / "V41B_PRESENCE_HEAD_FREEZE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    from sklearn.model_selection import GroupKFold

    feature_path = root / "calibration" / "command" / "v41b_features.npz"
    with np.load(feature_path, allow_pickle=False) as payload:
        ids = payload["ids"].astype(str)
        names = payload["feature_names"].astype(str).tolist()
        features = payload["features"].astype(np.float32)
    rows = _split_rows(protocol, "calibration", "command")
    if ids.tolist() != [str(row["row_id"]) for row in rows]:
        raise V41bFailure("calibration feature/label row mismatch")
    labels = np.asarray([bool(row["target_present"]) for row in rows], dtype=np.int8)
    groups = np.asarray([str(row["enrollment_speaker_id"]) for row in rows])
    conditions = [str(row["condition"]) for row in rows]
    seed = int(protocol["presence_head"]["seed"])
    folds = GroupKFold(n_splits=int(protocol["presence_head"]["group_folds"]))
    maximum_fpr = float(protocol["presence_head"]["maximum_oof_fpr"])
    summaries: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    pareto_by_model: dict[str, list[dict[str, Any]]] = {}
    started = time.perf_counter()
    for index, spec in enumerate(protocol["presence_head"]["candidate_models"]):
        key = f"candidate_{index:02d}_{spec['kind']}"
        oof = np.full(len(rows), np.nan, dtype=np.float64)
        fold_speakers = []
        for fold_index, (train_indices, test_indices) in enumerate(folds.split(features, labels, groups)):
            model = _model_from_spec(spec, seed + fold_index)
            model.fit(features[train_indices], labels[train_indices])
            oof[test_indices] = model.predict_proba(features[test_indices])[:, 1]
            fold_speakers.append(sorted(set(groups[test_indices].tolist())))
        if not np.isfinite(oof).all():
            raise V41bFailure(f"incomplete OOF probabilities for {key}")
        selected, pareto = _select_threshold(oof, labels, maximum_fpr, conditions)
        summaries.append({"key": key, "spec": spec, "fold_speakers": fold_speakers, **selected})
        predictions[key] = oof
        pareto_by_model[key] = pareto
    best = max(
        summaries,
        key=lambda row: (
            float(row["utility"]),
            float(row["target_recall"]),
            -float(row["fpr"]),
            -int(row["key"].split("_")[1]),
        ),
    )
    best_index = int(best["key"].split("_")[1])
    selected_spec = protocol["presence_head"]["candidate_models"][best_index]
    final_model = _model_from_spec(selected_spec, seed)
    final_model.fit(features, labels)
    head_path = models_root / "v41b_presence_head.pkl"
    _atomic_pickle_new(
        head_path,
        {
            "model": final_model,
            "threshold": float(best["threshold"]),
            "feature_names": names,
            "selected_spec": selected_spec,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
        },
    )
    oof_path = models_root / "v41b_oof_predictions.jsonl"
    oof = predictions[best["key"]]
    atomic_jsonl_new(
        oof_path,
        (
            {
                "row_id": str(row["row_id"]),
                "speaker_id": str(row["enrollment_speaker_id"]),
                "condition": str(row["condition"]),
                "target_present": bool(row["target_present"]),
                "probability": float(probability),
                "accepted": bool(probability >= float(best["threshold"])),
            }
            for row, probability in zip(rows, oof, strict=True)
        ),
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41B_PRESENCE_HEAD_FREEZE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "V41B_HEAD_AND_THRESHOLD_FROZEN_BEFORE_VIRGIN_TEST_FEATURE_ACCESS",
        "created_at": utc_now(),
        "selection": "speaker-grouped 5-fold OOF on 60 historically exposed Chinese calibration speakers",
        "maximum_oof_fpr": maximum_fpr,
        "selected": best,
        "all_candidates": summaries,
        "selected_pareto": pareto_by_model[best["key"]],
        "head": {"path": str(head_path), "sha256": sha256_file(head_path)},
        "oof_predictions": {"path": str(oof_path), "sha256": sha256_file(oof_path)},
        "feature_receipt_sha256": sha256_file(feature_receipt_path),
        "runtime_seconds": time.perf_counter() - started,
        "virgin_test_feature_access_before_freeze": 0,
        "virgin_test_role_key_joins": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": git_state(),
    }
    atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / protocol["output"]["experiment_matrix"],
        {
            "created_at": receipt["created_at"],
            "stage": "presence_head_freeze",
            "commit": receipt["git"]["commit"],
            "seed": seed,
            "rows": len(rows),
            "cer": "NA",
            "rr": 1.0 - float(best["fpr"]),
            "decision": receipt["status"],
        },
    )
    return receipt


def seal_virgin_predictions(protocol_path: Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    freeze_path = root / "models" / "V41B_PRESENCE_HEAD_FREEZE_RECEIPT.json"
    feature_receipt_path = root / "virgin_test" / "command" / "FEATURE_RECEIPT.json"
    if not freeze_path.is_file() or not feature_receipt_path.is_file():
        raise V41bFailure("frozen V41b head and virgin features are required")
    receipt_path = root / "virgin_test" / "V41B_VIRGIN_PREDICTION_SEAL_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    freeze = read_json(freeze_path)
    head_path = Path(str(freeze["head"]["path"]))
    if sha256_file(head_path) != str(freeze["head"]["sha256"]):
        raise V41bFailure("frozen V41b head hash drift")
    with head_path.open("rb") as handle:
        head = pickle.load(handle)
    feature_path = root / "virgin_test" / "command" / "v41b_features.npz"
    with np.load(feature_path, allow_pickle=False) as payload:
        ids = payload["ids"].astype(str)
        names = payload["feature_names"].astype(str).tolist()
        features = payload["features"].astype(np.float32)
    if names != list(head["feature_names"]):
        raise V41bFailure("virgin V41b feature schema differs from frozen head")
    probability = head["model"].predict_proba(features)[:, 1]
    threshold = float(head["threshold"])
    predictions = [
        {"row_id": row_id, "accepted": bool(score >= threshold), "presence_probability": float(score)}
        for row_id, score in zip(ids, probability, strict=True)
    ]
    forbidden = {"condition", "target_present", "split", "speaker_id", "command_text", "reference", "label", "cer"}
    hits = sorted({key for row in predictions for key in row if key in forbidden})
    if hits:
        raise V41bFailure(f"forbidden virgin prediction fields: {hits}")
    prediction_path = root / "virgin_test" / "v41b_presence_predictions.jsonl"
    atomic_jsonl_new(prediction_path, predictions)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41B_VIRGIN_PREDICTION_SEAL_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "V41B_VIRGIN_PREDICTIONS_SEALED_BEFORE_ROLE_KEY_JOIN",
        "created_at": utc_now(),
        "rows": len(predictions),
        "accepted": int(sum(row["accepted"] for row in predictions)),
        "threshold": threshold,
        "forbidden_field_hits": hits,
        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "head_freeze_receipt_sha256": sha256_file(freeze_path),
        "feature_receipt_sha256": sha256_file(feature_receipt_path),
        "virgin_test_role_key_joins": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": git_state(),
    }
    atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / protocol["output"]["experiment_matrix"],
        {
            "created_at": receipt["created_at"],
            "stage": "virgin_prediction_seal",
            "commit": receipt["git"]["commit"],
            "seed": protocol["virgin_test"]["seed"],
            "rows": len(predictions),
            "cer": "SEALED",
            "rr": "SEALED",
            "decision": receipt["status"],
        },
    )
    return receipt


def _cp_upper(errors: int, total: int, confidence: float = 0.95) -> float:
    from scipy.stats import beta

    if total <= 0:
        return float("nan")
    if errors >= total:
        return 1.0
    return float(beta.ppf(confidence, errors + 1, total - errors))


def virgin_identity_metrics(protocol: dict[str, Any], role_rows: list[dict[str, Any]]) -> dict[str, Any]:
    from src.v30_waketrack_p0f_mossformer_gray_cascade import si_sdr

    root = output_root(protocol)
    stage_root = root / "virgin_test" / "command"
    diagnostics = {str(row["row_id"]): row for row in read_jsonl(stage_root / "v41b_neutral_diagnostics.jsonl")}
    role_by_id = {str(row["row_id"]): row for row in role_rows}
    sample_rate = int(protocol["audio"]["sample_rate_hz"])
    canonical = int(round(float(protocol["audio"]["canonical_seconds"]) * sample_rate))
    starts = list(map(int, protocol["audio"]["chunk_start_samples"]))
    chunk_samples = int(protocol["audio"]["chunk_samples"])
    valid_windows = selected_windows = correct_windows = 0
    transitions = switch_errors = 0
    by_condition: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for shard in sorted((stage_root / "separation_shards").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as payload:
            ids = payload["ids"].astype(str)
            tracks = payload["tracks"].astype(np.float32)
        for row_id, row_tracks in zip(ids, tracks, strict=True):
            role = role_by_id[row_id]
            if not bool(role["target_present"]):
                continue
            target_path = role.get("target_source_audio")
            if not target_path:
                raise V41bFailure(f"positive virgin row lacks target source: {row_id}")
            target = load_audio(Path(str(target_path)), sample_rate, canonical)
            path = list(map(int, diagnostics[row_id]["tracker_path"]))
            if len(path) != len(starts):
                raise V41bFailure(f"tracker path length drift: {row_id}")
            oracle: list[int] = []
            condition = str(role["condition"])
            for window, start in enumerate(starts):
                reference = target[start : start + chunk_samples]
                if float(np.sqrt(np.mean(reference * reference) + 1e-12)) < 0.003:
                    oracle.append(-1)
                    continue
                quality = [si_sdr(row_tracks[window, track], reference) for track in range(2)]
                target_track = int(np.argmax(quality))
                oracle.append(target_track)
                valid_windows += 1
                by_condition[condition]["valid"] += 1
                if path[window] < 2:
                    selected_windows += 1
                    by_condition[condition]["selected"] += 1
                    if path[window] == target_track:
                        correct_windows += 1
                        by_condition[condition]["correct"] += 1
            for window in range(1, len(starts)):
                if oracle[window - 1] < 0 or oracle[window] < 0 or path[window - 1] >= 2 or path[window] >= 2:
                    continue
                transitions += 1
                by_condition[condition]["transitions"] += 1
                if path[window - 1] != oracle[window - 1] or path[window] != oracle[window]:
                    switch_errors += 1
                    by_condition[condition]["switch_errors"] += 1
    return {
        "valid_target_windows": valid_windows,
        "selected_target_windows": selected_windows,
        "selected_target_identity_correct": correct_windows,
        "target_window_selection_recall": selected_windows / valid_windows if valid_windows else 0.0,
        "selected_target_identity_precision": correct_windows / selected_windows if selected_windows else 0.0,
        "correct_target_window_recall": correct_windows / valid_windows if valid_windows else 0.0,
        "valid_selected_transitions": transitions,
        "track_switch_error_count": switch_errors,
        "track_switch_error_rate": switch_errors / transitions if transitions else 0.0,
        "by_condition": {
            condition: {
                "valid_target_windows": int(counts["valid"]),
                "selected_target_windows": int(counts["selected"]),
                "correct_target_windows": int(counts["correct"]),
                "selection_recall": counts["selected"] / counts["valid"] if counts["valid"] else 0.0,
                "identity_precision": counts["correct"] / counts["selected"] if counts["selected"] else 0.0,
                "track_switch_error_rate": counts["switch_errors"] / counts["transitions"]
                if counts["transitions"]
                else 0.0,
            }
            for condition, counts in sorted(by_condition.items())
        },
    }


def evaluate_virgin(protocol_path: Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    root = output_root(protocol)
    seal_path = root / "virgin_test" / "V41B_VIRGIN_PREDICTION_SEAL_RECEIPT.json"
    receipt_path = root / "virgin_test" / "V41B_VIRGIN_TEST_EVALUATION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    if not seal_path.is_file():
        raise V41bFailure("virgin prediction seal missing")
    seal = read_json(seal_path)
    prediction_path = Path(str(seal["prediction"]["path"]))
    if sha256_file(prediction_path) != str(seal["prediction"]["sha256"]):
        raise V41bFailure("virgin sealed prediction hash drift")
    predictions = {str(row["row_id"]): row for row in read_jsonl(prediction_path)}
    role_key_path = root / protocol["output"]["virgin_role_key"]
    role_rows = read_jsonl(role_key_path)
    probabilities = np.asarray([float(predictions[str(row["row_id"])]["presence_probability"]) for row in role_rows])
    labels = np.asarray([bool(row["target_present"]) for row in role_rows], dtype=np.int8)
    conditions = [str(row["condition"]) for row in role_rows]
    metrics = _binary_presence_metrics(probabilities, labels, float(seal["threshold"]), conditions)
    metrics["fpr_cp_upper_95_one_sided"] = _cp_upper(int(metrics["false_accepts"]), int(metrics["target_absent"]))
    by_condition = metrics["by_condition"]
    for condition in ("target_absent", "wrong_enrollment"):
        item = by_condition[condition]
        item["fpr"] = float(item["accept_rate"])
        item["fpr_cp_upper_95_one_sided"] = _cp_upper(int(item["accepted"]), int(item["rows"]))
    gate = protocol["test_reporting"]["promotion_diagnostic"]
    positive_conditions = [condition for condition in by_condition if condition not in {"target_absent", "wrong_enrollment"}]
    complex_conditions = [condition for condition in positive_conditions if condition != "clean_target_present"]
    complex_rows = sum(int(by_condition[condition]["rows"]) for condition in complex_conditions)
    complex_accepts = sum(int(by_condition[condition]["accepted"]) for condition in complex_conditions)
    complex_recall = complex_accepts / complex_rows
    identity = virgin_identity_metrics(protocol, role_rows)
    gates = {
        "target_recall": float(metrics["target_recall"]) >= float(gate["target_recall_ge"]),
        "clean_recall": float(by_condition["clean_target_present"]["accept_rate"]) >= float(gate["clean_recall_ge"]),
        "fpr": float(metrics["fpr"]) <= float(gate["fpr_le"]),
        "selected_target_identity": float(identity["selected_target_identity_precision"])
        >= float(gate["selected_target_identity_ge"]),
    }
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41B_VIRGIN_TEST_EVALUATION_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "V41B_VIRGIN_TEST_EVALUATED_ONCE",
        "created_at": utc_now(),
        "metrics": metrics,
        "complex_recall": complex_recall,
        "identity": identity,
        "diagnostic_gates": gates,
        "diagnostic_gate_pass": all(gates.values()),
        "seal_receipt_sha256": sha256_file(seal_path),
        "role_key": {"path": str(role_key_path), "sha256": sha256_file(role_key_path)},
        "virgin_test_role_key_joins": 1,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": git_state(),
    }
    atomic_json_new(receipt_path, receipt)
    append_matrix(
        root / protocol["output"]["experiment_matrix"],
        {
            "created_at": receipt["created_at"],
            "stage": "virgin_test_evaluation",
            "commit": receipt["git"]["commit"],
            "seed": protocol["virgin_test"]["seed"],
            "rows": len(role_rows),
            "cer": "NA",
            "rr": 1.0 - float(metrics["fpr"]),
            "decision": "GO_NEXT_STAGE" if all(gates.values()) else "NO_GO",
        },
    )
    return receipt


def verify(protocol_path: Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    return {
        "status": "V41B_PROTOCOL_VERIFIED",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "protected_files": {path: sha256_file(resolve(path)) for path in protocol["protected_files"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "verify",
            "prepare",
            "calibration-wake-separate",
            "calibration-command-separate",
            "virgin-wake-separate",
            "virgin-command-separate",
            "calibration-wake-reconstruct",
            "virgin-wake-reconstruct",
            "calibration-wake-asr",
            "virgin-wake-asr",
            "calibration-wake-score-eres",
            "calibration-wake-score-campp",
            "virgin-wake-score-eres",
            "virgin-wake-score-campp",
            "calibration-wake-evaluate",
            "calibration-command-score-eres",
            "calibration-command-score-campp",
            "virgin-command-score-eres",
            "virgin-command-score-campp",
            "calibration-features",
            "virgin-features",
            "fit-presence",
            "virgin-seal",
            "virgin-evaluate",
        ),
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    mapping = {
        "verify": lambda: verify(args.protocol),
        "prepare": lambda: prepare(args.protocol),
        "calibration-wake-separate": lambda: separate(args.protocol, "calibration", "wake"),
        "calibration-command-separate": lambda: separate(args.protocol, "calibration", "command"),
        "virgin-wake-separate": lambda: separate(args.protocol, "virgin_test", "wake"),
        "virgin-command-separate": lambda: separate(args.protocol, "virgin_test", "command"),
        "calibration-wake-reconstruct": lambda: reconstruct_wakes(args.protocol, "calibration"),
        "virgin-wake-reconstruct": lambda: reconstruct_wakes(args.protocol, "virgin_test"),
        "calibration-wake-asr": lambda: wake_asr(args.protocol, "calibration"),
        "virgin-wake-asr": lambda: wake_asr(args.protocol, "virgin_test"),
        "calibration-wake-score-eres": lambda: score_wakes(args.protocol, "calibration", "eres"),
        "calibration-wake-score-campp": lambda: score_wakes(args.protocol, "calibration", "campp"),
        "virgin-wake-score-eres": lambda: score_wakes(args.protocol, "virgin_test", "eres"),
        "virgin-wake-score-campp": lambda: score_wakes(args.protocol, "virgin_test", "campp"),
        "calibration-wake-evaluate": lambda: evaluate_calibration_wake_selection(args.protocol),
        "calibration-command-score-eres": lambda: score_commands(args.protocol, "calibration", "eres"),
        "calibration-command-score-campp": lambda: score_commands(args.protocol, "calibration", "campp"),
        "virgin-command-score-eres": lambda: score_commands(args.protocol, "virgin_test", "eres"),
        "virgin-command-score-campp": lambda: score_commands(args.protocol, "virgin_test", "campp"),
        "calibration-features": lambda: extract_features(args.protocol, "calibration"),
        "virgin-features": lambda: extract_features(args.protocol, "virgin_test"),
        "fit-presence": lambda: fit_presence_head(args.protocol),
        "virgin-seal": lambda: seal_virgin_predictions(args.protocol),
        "virgin-evaluate": lambda: evaluate_virgin(args.protocol),
    }
    result = mapping[args.stage]()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
