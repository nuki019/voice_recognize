"""V29-P1b5 role-aware external-dev-only A0/A1/A2 evaluation.

This successor never rewrites P1b4, never reads Dataset A, and never claims an
untouched external test.  It deliberately reuses dev-exposed speaker identities
while requiring newly selected source files relative to the frozen P1b4 ledger.
Long GPU work is split into resumable alignment and embedding stages.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from src.batched_speaker import FunASRBatchSpeakerScorer
from src import v29_p1b4_wake_text_aligned_enrollment as p1b4
from src import v29_p1b5_metrics as p1b5_metrics


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v29_p1b5_role_aware_dev_protocol.json"
OUTPUT = ROOT / "outputs" / "v29_p1b5_role_aware_dev"
PROTOCOL_ID = "XH-202615-V29-P1b5-role-aware-dev-only-A2-v1"
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93")
V28R_FREEZE = Path(r"D:\XH-202615_V28r_external_rule_family\protocol_freeze_receipt.json")
CAMPP = Path(r"C:\Users\wfy\.cache\modelscope\hub\models\iic\speech_campplus_sv_zh-cn_16k-common\campplus_cn_common.bin")
SPLIT_MATERIALIZE_RECEIPT = OUTPUT / "P1B5_SPLIT_SEALED_MATERIALIZE_RECEIPT.json"
SPLIT_WAKE_MANIFEST = OUTPUT / "wake_manifest_split_sealed.jsonl"
SPLIT_DEV_MANIFEST = OUTPUT / "dev_recipes_split_sealed.jsonl"
SPLIT_WINDOW_MANIFEST = OUTPUT / "window_manifest_split_sealed.jsonl"


class P1B5Failure(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def stable_int(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise P1B5Failure(f"refusing to overwrite frozen artifact: {path}")
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def atomic_json_new(path: Path, value: Any) -> None:
    atomic_write_new(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def atomic_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_new(path, "".join(canonical(row) + "\n" for row in rows))


def atomic_write_new_or_verify(path: Path, text: str) -> None:
    """Create an immutable artifact, or verify an identical resumed artifact."""

    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise P1B5Failure(f"existing resumed artifact differs: {path}")
        return
    atomic_write_new(path, text)


def atomic_json_new_or_verify(path: Path, value: Any) -> None:
    atomic_write_new_or_verify(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def atomic_jsonl_new_or_verify(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_new_or_verify(path, "".join(canonical(row) + "\n" for row in rows))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_config() -> dict[str, Any]:
    config = read_json(CONFIG)
    if config.get("protocol_id") != PROTOCOL_ID:
        raise P1B5Failure("P1b5 protocol ID drift")
    if config.get("status") != "PRE_REGISTERED_BEFORE_P1B5_DEV_MATERIALIZATION":
        raise P1B5Failure("P1b5 protocol was not frozen before materialization")
    if int(config["dev"]["speakers"]) != 60 or int(config["dev"]["rows"]) != 3600:
        raise P1B5Failure("P1b5 60-speaker/3600-row contract drift")
    if set(config["dev"]["conditions"].values()) != {600}:
        raise P1B5Failure("P1b5 condition cells are not six by 600")
    selected = set(config["role_policy"]["selected_dev_speakers"])
    protected = set(config["role_policy"]["protected_test_speakers"])
    if len(selected) != 60 or len(protected) != 92 or selected & protected:
        raise P1B5Failure("role-aware speaker sets are invalid or overlap")
    return config


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
        "diff_stat": run("diff", "--stat"),
    }


def protected_hashes(config: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in config["protected_files"].items():
        path = ROOT / relative
        digest = sha256_file(path)
        if digest != expected:
            raise P1B5Failure(f"protected file hash drift: {relative}")
        observed[relative] = digest
    return observed


def validate_parents(config: dict[str, Any]) -> dict[str, Any]:
    observed: dict[str, Any] = {}
    pairs = (
        ("p1b4_no_go", "p1b4_no_go_sha256"),
        ("p1b4_stage_a", "p1b4_stage_a_sha256"),
        ("p1b4_history_ledger", "p1b4_history_ledger_sha256"),
    )
    for path_key, sha_key in pairs:
        path = ROOT / config["parents"][path_key]
        digest = sha256_file(path)
        if digest != config["parents"][sha_key]:
            raise P1B5Failure(f"parent receipt hash drift: {path}")
        observed[path_key] = {"path": str(path.resolve()), "sha256": digest}
    if not V28R_FREEZE.is_file():
        raise P1B5Failure(f"V28r freeze receipt missing: {V28R_FREEZE}")
    v28r = read_json(V28R_FREEZE)
    selected = set(config["role_policy"]["selected_dev_speakers"])
    v28r_dev = set(v28r["speaker_split"]["dev"])
    v28r_test = set(v28r["speaker_split"]["test"])
    if not selected <= v28r_dev or selected & v28r_test:
        raise P1B5Failure("selected P1b5 speakers are not a safe subset of frozen V28r dev")
    observed["v28r_freeze"] = {"path": str(V28R_FREEZE), "sha256": sha256_file(V28R_FREEZE)}
    return observed


def process_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        return False


def acquire_writer(writer_id: str, stage: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / "WRITER.lock"
    if lock.exists():
        previous = read_json(lock)
        pid = int(previous.get("pid", -1))
        if pid != os.getpid() and process_alive(pid):
            raise P1B5Failure(f"another P1b5 writer is active: pid={pid}")
    temp = lock.with_name(f".{lock.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(canonical({"protocol_id": PROTOCOL_ID, "writer_id": writer_id, "pid": os.getpid(), "stage": stage, "updated_at": now()}) + "\n", encoding="utf-8")
    temp.replace(lock)


def terminal(writer_id: str, stage: str, status: str, error: str | None = None) -> None:
    path = OUTPUT / f"TERMINAL_{stage}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    atomic_json_new(path, {"protocol_id": PROTOCOL_ID, "writer_id": writer_id, "stage": stage, "status": status, "error": error, "created_at": now()})


def append_matrix(stage: str, status: str, notes: dict[str, Any]) -> None:
    path = OUTPUT / "experiment_matrix.csv"
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(["timestamp_utc", "protocol_id", "stage", "status", "commit", "seed", "dataset_a_audio_passes", "dataset_a_label_joins", "notes"])
        writer.writerow([now(), PROTOCOL_ID, stage, status, git_state()["commit"], 20260816, 0, 0, canonical(notes)])


def transcript_map() -> dict[str, str]:
    result: dict[str, str] = {}
    for partition in ("train", "test"):
        path = SOURCE_ROOT / partition / "content.txt"
        if not path.is_file():
            raise P1B5Failure(f"official transcript missing: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            name, raw = line.split("\t", 1)
            text = "".join(character for character in raw if "\u4e00" <= character <= "\u9fff")
            if text:
                result[name.upper()] = text
    return result


def source_pool(config: dict[str, Any], blocked_names: set[str], blocked_hashes: set[str]) -> dict[str, list[dict[str, Any]]]:
    transcripts = transcript_map()
    seed = int(config["dev"]["seed"])
    minimum_command = float(config["source"]["minimum_command_duration_seconds"])
    maximum_source = float(config["source"]["maximum_source_duration_seconds"])
    minimum_chars = int(config["source"]["minimum_cjk_characters"])
    result: dict[str, list[dict[str, Any]]] = {}
    source_speakers = list(config["role_policy"]["selected_dev_speakers"]) + list(config["role_policy"]["reserve_dev_speakers"])
    for speaker in source_speakers:
        candidates: list[dict[str, Any]] = []
        for partition in config["source"]["partitions"]:
            directory = SOURCE_ROOT / partition / "wav" / speaker
            for path in directory.glob("*.wav"):
                if path.name.upper() in blocked_names:
                    continue
                text = transcripts.get(path.name.upper(), "")
                if len(text) < minimum_chars:
                    continue
                info = sf.info(path)
                duration = float(info.frames / info.samplerate) if info.frames > 0 and info.samplerate > 0 else 0.0
                if duration < minimum_command or duration > maximum_source:
                    continue
                candidates.append({
                    "speaker_id": speaker,
                    "path": str(path.resolve()),
                    "basename": path.name.upper(),
                    "utterance_id": path.stem.upper(),
                    "text": text,
                    "duration_s": round(duration, 9),
                    "sample_rate": int(info.samplerate),
                })
        candidates.sort(key=lambda row: stable_int(seed, speaker, row["basename"]))
        verified: list[dict[str, Any]] = []
        for row in candidates:
            digest = sha256_file(Path(row["path"]))
            if digest in blocked_hashes:
                continue
            verified.append({**row, "sha256": digest})
        if len(verified) < 60:
            raise P1B5Failure(f"speaker {speaker} has only {len(verified)} new eligible files")
        result[speaker] = verified
    return result


def mono(path: Path) -> tuple[np.ndarray, int]:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if np.asarray(samples).ndim > 1:
        samples = np.asarray(samples).mean(axis=1)
    return np.asarray(samples, dtype=np.float32), int(sample_rate)


def mix_speech(target: Path, interferer: Path, output: Path, sir_db: float, overlap_fraction: float) -> None:
    target_audio, target_sr = mono(target)
    other_audio, other_sr = mono(interferer)
    if target_sr != other_sr:
        raise P1B5Failure(f"sample-rate mismatch: {target} vs {interferer}")
    target_audio = target_audio - float(np.mean(target_audio))
    other_audio = other_audio - float(np.mean(other_audio))
    wanted = max(1, int(round(target_audio.size * overlap_fraction)))
    if other_audio.size < wanted:
        other_audio = np.tile(other_audio, int(math.ceil(wanted / max(1, other_audio.size))))
    other_audio = other_audio[:wanted]
    start = 0 if overlap_fraction >= 0.999 else max(0, (target_audio.size - wanted) // 2)
    target_rms = float(np.sqrt(np.mean(target_audio[start:start + wanted] ** 2)) + 1e-8)
    other_rms = float(np.sqrt(np.mean(other_audio ** 2)) + 1e-8)
    scale = target_rms / (other_rms * (10.0 ** (sir_db / 20.0)))
    mixture = target_audio.copy()
    mixture[start:start + wanted] += other_audio * scale
    peak = float(np.max(np.abs(mixture))) if mixture.size else 0.0
    if peak > 0.98:
        mixture *= 0.98 / peak
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, mixture, target_sr, subtype="PCM_16")


def make_windows(source: Path, output_dir: Path, window_s: float = 0.8, hop_s: float = 0.2) -> list[dict[str, Any]]:
    samples, sample_rate = mono(source)
    width = max(1, int(round(window_s * sample_rate)))
    hop = max(1, int(round(hop_s * sample_rate)))
    if samples.size <= width:
        starts = [0]
    else:
        starts = list(range(0, samples.size - width + 1, hop))
        tail = samples.size - width
        if starts[-1] != tail:
            starts.append(tail)
    rows: list[dict[str, Any]] = []
    for index, start in enumerate(starts):
        end = min(samples.size, start + width)
        chunk = samples[start:end]
        if chunk.size < width:
            chunk = np.pad(chunk, (0, width - chunk.size))
        path = output_dir / f"window_{index:03d}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, chunk, sample_rate, subtype="PCM_16")
        rows.append({"window_index": index, "path": str(path.resolve()), "sha256": sha256_file(path), "start_sample": start, "end_sample": end})
    return rows


def stage_prepare(config: dict[str, Any]) -> None:
    receipt = SPLIT_MATERIALIZE_RECEIPT
    if receipt.exists():
        print(canonical({"status": "PREPARE_ALREADY_COMPLETE", "receipt": str(receipt), "sha256": sha256_file(receipt)}))
        return
    material_root = OUTPUT / "materialized_split_sealed"
    parents = validate_parents(config)
    protected = protected_hashes(config)
    ledger_path = ROOT / config["parents"]["p1b4_history_ledger"]
    ledger = read_json(ledger_path)
    blocked_names = set(ledger["historical_audio_basenames"])
    blocked_hashes = set(ledger["historical_sha256_tokens"])
    role_receipt = OUTPUT / config["output"]["role_receipt"]
    if not role_receipt.exists():
        atomic_json_new(role_receipt, {
            "artifact_type": "P1B5_ROLE_AND_CAPACITY_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "ROLE_AWARE_DEV_CAPACITY_PASS",
            "created_at": now(),
            "evidence_tier": config["evidence_tier"],
            "selected_dev_speakers": config["role_policy"]["selected_dev_speakers"],
            "protected_test_speakers": config["role_policy"]["protected_test_speakers"],
            "speaker_intersection": [],
            "history_counts": config["role_policy"]["history_counts"],
            "test_claim": "none",
            "parents": parents,
            "protected_files": protected,
            "git": git_state(),
            "dataset_a_accessed": False,
        })
    pool = source_pool(config, blocked_names, blocked_hashes)
    speakers = list(config["role_policy"]["selected_dev_speakers"])
    seed = int(config["dev"]["seed"])
    split_order = sorted(speakers, key=lambda speaker: stable_int(seed, "calibration-evaluation", speaker))
    split_speakers = {
        "calibration": split_order[:30],
        "evaluation": split_order[30:],
    }
    reserve_speakers = sorted(config["role_policy"]["reserve_dev_speakers"])
    split_reserve = {
        "calibration": reserve_speakers[:2],
        "evaluation": reserve_speakers[2:],
    }
    speaker_split = {
        speaker: split_name
        for split_name in split_speakers
        for speaker in split_speakers[split_name] + split_reserve[split_name]
    }
    source_speakers = speakers + reserve_speakers
    wake_minimum = float(config["source"]["minimum_wake_duration_seconds"])
    wake_sources: dict[str, list[dict[str, Any]]] = {}
    source_used_as_wake: set[str] = set()
    for speaker in speakers:
        eligible = [row for row in pool[speaker] if float(row["duration_s"]) >= wake_minimum]
        if len(eligible) < 3:
            raise P1B5Failure(f"speaker {speaker} lacks three new wake files")
        wake_sources[speaker] = eligible[:3]
        source_used_as_wake.update(row["path"] for row in eligible[:3])

    command_used: set[str] = set(source_used_as_wake)
    per_speaker_cursor = {speaker: 0 for speaker in source_speakers}
    interferer_counts: Counter[str] = Counter()

    def take_command(speaker: str) -> dict[str, Any]:
        rows = pool[speaker]
        cursor = per_speaker_cursor[speaker]
        while cursor < len(rows):
            row = rows[cursor]
            cursor += 1
            if row["path"] in command_used:
                continue
            command_used.add(row["path"])
            per_speaker_cursor[speaker] = cursor
            return row
        raise P1B5Failure(f"unique command pool exhausted for {speaker}")

    interferer_order = [row for speaker in source_speakers for row in pool[speaker] if row["path"] not in source_used_as_wake]
    interferer_order.sort(key=lambda row: stable_int(seed, "interferer", row["speaker_id"], row["basename"]))
    interferer_cursor = {"calibration": 0, "evaluation": 0}

    def take_interferer(forbidden_speaker: str, split_name: str) -> dict[str, Any]:
        for offset in range(len(interferer_order)):
            index = (interferer_cursor[split_name] + offset) % len(interferer_order)
            row = interferer_order[index]
            if speaker_split[row["speaker_id"]] != split_name or row["speaker_id"] == forbidden_speaker or interferer_counts[row["path"]] >= 2:
                continue
            interferer_counts[row["path"]] += 1
            interferer_cursor[split_name] = (index + 1) % len(interferer_order)
            return row
        raise P1B5Failure("interferer pool exhausted under max-reuse=2")

    auxiliary_order = [row for speaker in source_speakers for row in pool[speaker] if row["path"] not in source_used_as_wake]
    auxiliary_order.sort(key=lambda row: stable_int(seed, "auxiliary-command", row["speaker_id"], row["basename"]))
    auxiliary_cursor = {"calibration": 0, "evaluation": 0}

    def take_auxiliary_command(forbidden_speaker: str, split_name: str) -> dict[str, Any]:
        for offset in range(len(auxiliary_order)):
            index = (auxiliary_cursor[split_name] + offset) % len(auxiliary_order)
            row = auxiliary_order[index]
            if speaker_split[row["speaker_id"]] != split_name or row["speaker_id"] == forbidden_speaker or row["path"] in command_used:
                continue
            command_used.add(row["path"])
            auxiliary_cursor[split_name] = (index + 1) % len(auxiliary_order)
            return row
        raise P1B5Failure("shared dev-only auxiliary command pool exhausted")

    wake_rows: list[dict[str, Any]] = []
    wake_index: dict[tuple[str, int, str], dict[str, Any]] = {}
    for speaker_index, speaker in enumerate(speakers):
        for wake_number, source in enumerate(wake_sources[speaker]):
            clean_id = f"wake_{speaker}_{wake_number}_clean"
            clean = {"wake_id": clean_id, "speaker_id": speaker, "split": speaker_split[speaker], "kind": "clean", "wake_audio": source["path"], "wake_audio_sha256": source["sha256"], "wake_text": source["text"], "wake_text_sha256": hashlib.sha256(source["text"].encode("utf-8")).hexdigest().upper(), "source_audio": source["path"], "source_audio_sha256": source["sha256"], "sir_db": None, "interferer_speaker_id": None, "interferer_source": None}
            wake_rows.append(clean)
            wake_index[(speaker, wake_number, "clean")] = clean
            split_name = speaker_split[speaker]
            interferer = take_interferer(speaker, split_name)
            sir = [-5.0, 0.0, 5.0][wake_number % 3]
            contaminated_path = material_root / "wakes" / speaker / f"wake_{wake_number}_contaminated.wav"
            mix_speech(Path(source["path"]), Path(interferer["path"]), contaminated_path, sir, 1.0)
            contaminated_id = f"wake_{speaker}_{wake_number}_contaminated"
            contaminated = {"wake_id": contaminated_id, "speaker_id": speaker, "split": split_name, "kind": "contaminated", "wake_audio": str(contaminated_path.resolve()), "wake_audio_sha256": sha256_file(contaminated_path), "wake_text": source["text"], "wake_text_sha256": hashlib.sha256(source["text"].encode("utf-8")).hexdigest().upper(), "source_audio": source["path"], "source_audio_sha256": source["sha256"], "sir_db": sir, "interferer_speaker_id": interferer["speaker_id"], "interferer_source": interferer["path"], "interferer_source_sha256": interferer["sha256"]}
            wake_rows.append(contaminated)
            wake_index[(speaker, wake_number, "contaminated")] = contaminated

    conditions = list(config["dev"]["conditions"])
    rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    sir_cycle = list(map(float, config["dev"]["speech_sir_db_cycle"]))
    overlap_cycle = list(map(float, config["dev"]["overlap_fraction_cycle"]))
    for condition in conditions:
        for cell_index in range(600):
            speaker_index = cell_index % len(speakers)
            intended_target_speaker = speakers[speaker_index]
            split_name = speaker_split[intended_target_speaker]
            split_members = split_speakers[split_name]
            split_member_index = split_members.index(intended_target_speaker)
            wake_number = (cell_index // len(speakers)) % 3
            wake_kind = "contaminated" if condition in {"wake_non_target_louder_command_clean", "wake_contamination_command_overlap"} else "clean"
            wrong_speaker = split_members[(split_member_index + 7) % len(split_members)]
            enrollment_speaker = wrong_speaker if condition == "wrong_enrollment" else intended_target_speaker
            wake = wake_index[(enrollment_speaker, wake_number, "clean" if condition == "wrong_enrollment" else wake_kind)]
            target_present = condition not in {"target_absent", "wrong_enrollment"}
            if target_present or condition == "wrong_enrollment":
                command_speaker = intended_target_speaker
                command_source = take_command(command_speaker)
            else:
                command_source = take_auxiliary_command(enrollment_speaker, split_name)
                command_speaker = str(command_source["speaker_id"])
            command_path = Path(command_source["path"])
            interferer = None
            sir = None
            overlap = None
            if condition in {"command_target_non_target_overlap", "wake_contamination_command_overlap"}:
                interferer = take_interferer(command_speaker, split_name)
                sir = sir_cycle[cell_index % len(sir_cycle)]
                overlap = overlap_cycle[cell_index % len(overlap_cycle)]
                generated = material_root / "commands" / condition / f"{cell_index:04d}.wav"
                mix_speech(command_path, Path(interferer["path"]), generated, sir, overlap)
                command_path = generated
            row_id = f"p1b5_{condition}_{cell_index:04d}"
            comparator_speaker = split_members[(split_members.index(enrollment_speaker) + 11) % len(split_members)]
            wrong_wake = wake_index[(comparator_speaker, wake_number, "clean")]
            row = {
                "row_id": row_id,
                "split": split_name,
                "condition": condition,
                "target_present": target_present,
                "intended_target_speaker_id": intended_target_speaker,
                "enrollment_speaker_id": enrollment_speaker,
                "command_speaker_id": command_speaker,
                "wrong_enrollment_intervention": condition == "wrong_enrollment",
                "wake_id": wake["wake_id"],
                "wrong_wake_id": wrong_wake["wake_id"],
                "command_audio": str(command_path.resolve()),
                "command_audio_sha256": sha256_file(command_path),
                "command_text": command_source["text"] if target_present else "",
                "command_source_audio": command_source["path"],
                "command_source_sha256": command_source["sha256"],
                "interferer_source_audio": interferer["path"] if interferer else None,
                "interferer_speaker_id": interferer["speaker_id"] if interferer else None,
                "interferer_source_sha256": interferer["sha256"] if interferer else None,
                "sir_db": sir,
                "overlap_fraction": overlap,
            }
            rows.append(row)
            created = make_windows(
                command_path,
                material_root / "windows" / row_id,
                window_s=float(config["dev"]["command_window_seconds"]),
                hop_s=float(config["dev"]["command_window_hop_seconds"]),
            )
            for item in created:
                window_rows.append({"row_id": row_id, **item})

    if len(rows) != 3600 or Counter(row["condition"] for row in rows) != Counter(config["dev"]["conditions"]):
        raise P1B5Failure("materialized dev condition contract mismatch")
    if len({row["command_source_audio"] for row in rows}) != 3600:
        raise P1B5Failure("command source files are not globally unique")
    if max(interferer_counts.values(), default=0) > 2:
        raise P1B5Failure("interferer source reuse exceeded two")
    cross_split_violations = []
    wake_by_id = {row["wake_id"]: row for row in wake_rows}
    for row in rows:
        expected_split = row["split"]
        observed_speakers = {
            row["enrollment_speaker_id"],
            row["command_speaker_id"],
            wake_by_id[row["wake_id"]]["speaker_id"],
        }
        if row["interferer_speaker_id"]:
            observed_speakers.add(row["interferer_speaker_id"])
        if any(speaker_split[speaker] != expected_split for speaker in observed_speakers):
            cross_split_violations.append(row["row_id"])
    if cross_split_violations:
        raise P1B5Failure(f"split-sealed recipe violations: {cross_split_violations[:5]}")
    wake_manifest = SPLIT_WAKE_MANIFEST
    dev_manifest = SPLIT_DEV_MANIFEST
    windows_manifest = SPLIT_WINDOW_MANIFEST
    atomic_jsonl_new(wake_manifest, wake_rows)
    atomic_jsonl_new(dev_manifest, rows)
    atomic_jsonl_new(windows_manifest, window_rows)
    summary = {
        "artifact_type": "P1B5_SPLIT_SEALED_MATERIALIZE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "SPLIT_SEALED_DEV_MATERIALIZED",
        "created_at": now(),
        "dataset_a_accessed": False,
        "speaker_count": len(speakers),
        "internal_split": {
            "algorithm": "stable_int(seed, calibration-evaluation, speaker), first 30 calibration, last 30 evaluation",
            "calibration_speakers": split_speakers["calibration"],
            "evaluation_speakers": split_speakers["evaluation"],
            "calibration_reserve": split_reserve["calibration"],
            "evaluation_reserve": split_reserve["evaluation"],
            "cross_split_violations": 0,
        },
        "wrong_enrollment_definition": "command is spoken by the intended target speaker while the provided enrollment wake is from a different same-split speaker",
        "supersedes_for_future_gpu_stages": {
            "path": str(OUTPUT / config["output"]["materialize_receipt"]),
            "sha256": sha256_file(OUTPUT / config["output"]["materialize_receipt"]),
            "reason": "the earlier CPU-only materialization allowed calibration/evaluation speaker-role crossover and used a target-absent-equivalent wrong-enrollment construction",
        },
        "wake_rows": len(wake_rows),
        "clean_wakes": sum(row["kind"] == "clean" for row in wake_rows),
        "contaminated_wakes": sum(row["kind"] == "contaminated" for row in wake_rows),
        "dev_rows": len(rows),
        "condition_counts": dict(Counter(row["condition"] for row in rows)),
        "unique_command_sources": len({row["command_source_audio"] for row in rows}),
        "unique_interferer_sources": len(interferer_counts),
        "max_interferer_reuse": max(interferer_counts.values(), default=0),
        "window_rows": len(window_rows),
        "source_capacity": {speaker: len(pool[speaker]) for speaker in source_speakers},
        "auxiliary_source_speakers": list(config["role_policy"]["reserve_dev_speakers"]),
        "artifacts": {
            "wake_manifest": {"path": str(wake_manifest), "sha256": sha256_file(wake_manifest)},
            "dev_recipes": {"path": str(dev_manifest), "sha256": sha256_file(dev_manifest)},
            "window_manifest": {"path": str(windows_manifest), "sha256": sha256_file(windows_manifest)},
            "role_receipt": {"path": str(role_receipt), "sha256": sha256_file(role_receipt)},
        },
        "protected_files": protected,
        "git": git_state(),
        "implementation": {
            "protocol": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
            "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
            "metrics": {"path": str((ROOT / "src" / "v29_p1b5_metrics.py").resolve()), "sha256": sha256_file(ROOT / "src" / "v29_p1b5_metrics.py")},
        },
    }
    atomic_json_new(receipt, summary)
    append_matrix("prepare", "PASS", {"rows": 3600, "windows": len(window_rows)})
    print(canonical({"status": summary["status"], "receipt": str(receipt), "sha256": sha256_file(receipt)}))


def append_progress(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def stage_align(config: dict[str, Any]) -> None:
    receipt = OUTPUT / config["output"]["alignment_receipt"]
    if receipt.exists():
        print(canonical({"status": "ALIGN_ALREADY_COMPLETE", "receipt": str(receipt), "sha256": sha256_file(receipt)}))
        return
    prepare = SPLIT_MATERIALIZE_RECEIPT
    if not prepare.is_file():
        raise P1B5Failure("alignment requires completed materialization")
    if read_json(prepare).get("status") != "SPLIT_SEALED_DEV_MATERIALIZED":
        raise P1B5Failure("split-sealed materialization receipt is not complete")
    wake_rows = read_jsonl(SPLIT_WAKE_MANIFEST)
    progress = OUTPUT / "alignment_progress.jsonl"
    completed_rows = read_jsonl(progress) if progress.exists() else []
    completed = {row["wake_id"] for row in completed_rows}
    if len(completed) != len(completed_rows):
        raise P1B5Failure("duplicate wake IDs in alignment progress")
    model = p1b4.load_firered()
    adapter_protocol = {
        "timestamp_adapter": {"timestamp_tolerance_seconds": 0.02},
        "stage_a": {"minimum_token_subsegment_seconds": float(config["alignment"]["minimum_token_subsegment_seconds"])},
    }
    started = time.perf_counter()
    for index, wake in enumerate(wake_rows):
        if wake["wake_id"] in completed:
            continue
        row = {"row_id": wake["wake_id"], "speaker_id": wake["speaker_id"], "wake_audio": wake["wake_audio"], "wake_audio_sha256": wake["wake_audio_sha256"], "wake_text": wake["wake_text"], "wake_text_sha256": wake["wake_text_sha256"]}
        try:
            alignment = p1b4.strict_forced_align(model, row, adapter_protocol)
            alignment["mapping_claim"] = "length_normalized_encoder_lattice_approximation_not_exact_acoustic_timestamp"
            temp_root = OUTPUT / "segments" / f"._tmp_{wake['wake_id']}"
            final_root = OUTPUT / "segments" / wake["wake_id"]
            if temp_root.exists():
                if OUTPUT.resolve() not in temp_root.resolve().parents or not temp_root.name.startswith("._tmp_"):
                    raise P1B5Failure(f"unsafe temporary segment path: {temp_root}")
                shutil.rmtree(temp_root)
            segment_rows = p1b4.export_segments([alignment], temp_root, adapter_protocol)
            if final_root.exists():
                raise P1B5Failure(f"orphan final segment directory: {final_root}")
            produced = temp_root / wake["wake_id"]
            produced.replace(final_root)
            for segment in segment_rows:
                old = Path(segment["path"])
                segment["path"] = str((final_root / old.name).resolve())
            result = {"wake_id": wake["wake_id"], "speaker_id": wake["speaker_id"], "kind": wake["kind"], "valid": True, "alignment": alignment, "segments": segment_rows, "error_type": None, "error": None}
        except Exception as error:
            result = {"wake_id": wake["wake_id"], "speaker_id": wake["speaker_id"], "kind": wake["kind"], "valid": False, "alignment": None, "segments": [], "error_type": type(error).__name__, "error": str(error)}
        append_progress(progress, result)
        print(f"P1b5 align {index + 1}/{len(wake_rows)} valid={result['valid']}", flush=True)
    results = read_jsonl(progress)
    if [row["wake_id"] for row in results] != [row["wake_id"] for row in wake_rows]:
        raise P1B5Failure("alignment progress order/completeness mismatch")
    valid = [row for row in results if row["valid"]]
    invalid = [row for row in results if not row["valid"]]
    summary = {
        "artifact_type": "P1B5_ALIGNMENT_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "ALIGNMENT_COMPLETE_WITH_EXPLICIT_INVALID_ROWS",
        "created_at": now(),
        "dataset_a_accessed": False,
        "mapping_claim": config["alignment"]["scientific_scope"],
        "known_uncertainty": config["alignment"]["known_uncertainty"],
        "wake_rows": len(results),
        "valid": len(valid),
        "invalid": len(invalid),
        "valid_clean": sum(row["valid"] and row["kind"] == "clean" for row in results),
        "valid_contaminated": sum(row["valid"] and row["kind"] == "contaminated" for row in results),
        "invalid_by_error": dict(Counter(row["error_type"] for row in invalid)),
        "runtime_seconds": time.perf_counter() - started,
        "progress": {"path": str(progress), "sha256": sha256_file(progress)},
        "split_materialize_receipt": {"path": str(prepare), "sha256": sha256_file(prepare)},
        "implementation": {"protocol_sha256": sha256_file(CONFIG), "runner_sha256": sha256_file(Path(__file__).resolve())},
        "protected_files": protected_hashes(config),
        "git": git_state(),
    }
    atomic_json_new(receipt, summary)
    append_matrix("align", "PASS", {"valid": len(valid), "invalid": len(invalid)})
    print(canonical({"status": summary["status"], "receipt": str(receipt), "sha256": sha256_file(receipt)}))


def stage_embed(config: dict[str, Any], batch_size: int) -> None:
    receipt = OUTPUT / config["output"]["embedding_receipt"]
    if receipt.exists():
        print(canonical({"status": "EMBED_ALREADY_COMPLETE", "receipt": str(receipt), "sha256": sha256_file(receipt)}))
        return
    align_receipt = OUTPUT / config["output"]["alignment_receipt"]
    if not align_receipt.is_file():
        raise P1B5Failure("embedding requires completed alignment")
    if read_json(align_receipt).get("status") != "ALIGNMENT_COMPLETE_WITH_EXPLICIT_INVALID_ROWS":
        raise P1B5Failure("alignment receipt status is not complete")
    wake_rows = read_jsonl(SPLIT_WAKE_MANIFEST)
    alignments = read_jsonl(OUTPUT / "alignment_progress.jsonl")
    windows = read_jsonl(SPLIT_WINDOW_MANIFEST)
    paths = {str(Path(row["wake_audio"]).resolve()) for row in wake_rows}
    for row in alignments:
        for segment in row["segments"]:
            paths.add(str(Path(segment["path"]).resolve()))
    paths.update(str(Path(row["path"]).resolve()) for row in windows)
    ordered = sorted(paths)
    batch_root = OUTPUT / "embedding_batches"
    batch_root.mkdir(parents=True, exist_ok=True)
    import psutil
    import torch
    if not torch.cuda.is_available():
        raise P1B5Failure("P1b5 embedding requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device="cuda", batch_input=True)
    load_seconds = time.perf_counter() - load_started
    started = time.perf_counter()
    batch_artifacts: list[dict[str, Any]] = []
    for offset in range(0, len(ordered), batch_size):
        chunk = ordered[offset:offset + batch_size]
        batch_index = offset // batch_size
        target = batch_root / f"batch_{batch_index:05d}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as payload:
                stored = payload["paths"].tolist()
                matrix = np.asarray(payload["embeddings"], dtype=np.float32)
            if stored != chunk or matrix.shape[0] != len(chunk):
                raise P1B5Failure(f"existing embedding batch mismatch: {target}")
        else:
            values = scorer.embed_many([Path(value) for value in chunk])
            matrix = np.stack([values[str(Path(value).resolve())].detach().cpu().numpy().astype(np.float32, copy=False) for value in chunk])
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
            temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp.npz")
            np.savez(temp, paths=np.asarray(chunk), embeddings=np.asarray(matrix, dtype=np.float32))
            temp.replace(target)
        batch_artifacts.append({"index": batch_index, "path": str(target), "sha256": sha256_file(target), "rows": len(chunk)})
        print(f"P1b5 embed {min(offset + len(chunk), len(ordered))}/{len(ordered)}", flush=True)
    torch.cuda.synchronize()
    process = psutil.Process()
    summary = {
        "artifact_type": "P1B5_EMBEDDING_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "EMBEDDINGS_SEALED",
        "created_at": now(),
        "dataset_a_accessed": False,
        "unique_audio_paths": len(ordered),
        "batch_size": batch_size,
        "batch_count": len(batch_artifacts),
        "model_load_seconds": load_seconds,
        "inference_seconds": time.perf_counter() - started,
        "peak_rss_mb": process.memory_info().rss / (1024 * 1024),
        "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "peak_cuda_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024),
        "campplus": {"path": str(CAMPP), "sha256": sha256_file(CAMPP)},
        "batches": batch_artifacts,
        "alignment_receipt": {"path": str(align_receipt), "sha256": sha256_file(align_receipt)},
        "implementation": {"protocol_sha256": sha256_file(CONFIG), "runner_sha256": sha256_file(Path(__file__).resolve())},
        "protected_files": protected_hashes(config),
        "git": git_state(),
    }
    atomic_json_new(receipt, summary)
    append_matrix("embed", "PASS", {"audio": len(ordered), "batches": len(batch_artifacts)})
    print(canonical({"status": summary["status"], "receipt": str(receipt), "sha256": sha256_file(receipt)}))


def normalized_path(value: str | Path) -> str:
    return os.path.normcase(str(Path(value).resolve()))


def load_sealed_embeddings(config: dict[str, Any]) -> dict[str, np.ndarray]:
    receipt_path = OUTPUT / config["output"]["embedding_receipt"]
    if not receipt_path.is_file():
        raise P1B5Failure("evaluation requires sealed embeddings")
    receipt = read_json(receipt_path)
    if receipt.get("status") != "EMBEDDINGS_SEALED":
        raise P1B5Failure("embedding receipt is not sealed")
    vectors: dict[str, np.ndarray] = {}
    for artifact in receipt["batches"]:
        path = Path(artifact["path"])
        if sha256_file(path) != artifact["sha256"]:
            raise P1B5Failure(f"embedding batch hash drift: {path}")
        with np.load(path, allow_pickle=False) as payload:
            paths = payload["paths"].tolist()
            matrix = np.asarray(payload["embeddings"], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(paths):
            raise P1B5Failure(f"embedding batch schema mismatch: {path}")
        if not np.isfinite(matrix).all():
            raise P1B5Failure(f"non-finite embedding batch: {path}")
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-4):
            raise P1B5Failure(f"embedding normalization drift: {path}")
        for raw_path, vector in zip(paths, matrix, strict=True):
            key = normalized_path(raw_path)
            if key in vectors:
                raise P1B5Failure(f"duplicate sealed embedding path: {raw_path}")
            vectors[key] = np.ascontiguousarray(vector, dtype=np.float32)
    if len(vectors) != int(receipt["unique_audio_paths"]):
        raise P1B5Failure("sealed embedding count mismatch")
    return vectors


def build_prototype_path_index(
    wake_rows: list[dict[str, Any]],
    alignments: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[str] | None], dict[str, Any]]:
    alignment_index = {row["wake_id"]: row for row in alignments}
    if len(alignment_index) != len(alignments):
        raise P1B5Failure("duplicate wake IDs in alignment results")
    result: dict[tuple[str, str], list[str] | None] = {}
    invalid_by_profile = {"A0": 0, "A1": 0, "A2": 0}
    for wake in wake_rows:
        wake_id = wake["wake_id"]
        result[(wake_id, "A0")] = [wake["wake_audio"]]
        alignment = alignment_index.get(wake_id)
        if alignment is None:
            raise P1B5Failure(f"alignment missing wake ID: {wake_id}")
        if alignment.get("speaker_id") != wake["speaker_id"] or alignment.get("kind") != wake["kind"]:
            raise P1B5Failure(f"alignment speaker/kind binding drift: {wake_id}")
        if alignment.get("valid") and alignment.get("alignment", {}).get("wake_audio_sha256") not in (None, wake["wake_audio_sha256"]):
            raise P1B5Failure(f"alignment wake hash binding drift: {wake_id}")
        if not alignment["valid"]:
            result[(wake_id, "A1")] = None
            result[(wake_id, "A2")] = None
            invalid_by_profile["A1"] += 1
            invalid_by_profile["A2"] += 1
            continue
        segments = {row["segment_id"]: row["path"] for row in alignment["segments"]}
        if set(segments) != {"full", "left_tokens", "right_tokens"}:
            raise P1B5Failure(f"aligned segment set mismatch: {wake_id}")
        result[(wake_id, "A1")] = [segments["full"]]
        result[(wake_id, "A2")] = [
            segments["full"],
            segments["left_tokens"],
            segments["right_tokens"],
        ]
    return result, invalid_by_profile


def validate_evaluation_receipt_chain(config: dict[str, Any]) -> dict[str, Any]:
    materialize_path = SPLIT_MATERIALIZE_RECEIPT
    alignment_path = OUTPUT / config["output"]["alignment_receipt"]
    embedding_path = OUTPUT / config["output"]["embedding_receipt"]
    materialize = read_json(materialize_path)
    alignment = read_json(alignment_path)
    embedding = read_json(embedding_path)
    if materialize.get("protocol_id") != PROTOCOL_ID or materialize.get("status") != "SPLIT_SEALED_DEV_MATERIALIZED":
        raise P1B5Failure("materialization receipt identity/status drift")
    if alignment.get("protocol_id") != PROTOCOL_ID or alignment.get("status") != "ALIGNMENT_COMPLETE_WITH_EXPLICIT_INVALID_ROWS":
        raise P1B5Failure("alignment receipt identity/status drift")
    if embedding.get("protocol_id") != PROTOCOL_ID or embedding.get("status") != "EMBEDDINGS_SEALED":
        raise P1B5Failure("embedding receipt identity/status drift")
    expected_materialized = {
        "wake_manifest": SPLIT_WAKE_MANIFEST,
        "dev_recipes": SPLIT_DEV_MANIFEST,
        "window_manifest": SPLIT_WINDOW_MANIFEST,
        "role_receipt": OUTPUT / config["output"]["role_receipt"],
    }
    for name, path in expected_materialized.items():
        artifact = materialize["artifacts"].get(name)
        if artifact is None or sha256_file(path) != artifact.get("sha256"):
            raise P1B5Failure(f"materialized artifact hash drift: {name}")
    progress_path = OUTPUT / "alignment_progress.jsonl"
    if sha256_file(progress_path) != alignment["progress"]["sha256"]:
        raise P1B5Failure("alignment progress hash drift")
    return {
        "materialize": {"path": str(materialize_path), "sha256": sha256_file(materialize_path)},
        "alignment": {"path": str(alignment_path), "sha256": sha256_file(alignment_path)},
        "embedding": {"path": str(embedding_path), "sha256": sha256_file(embedding_path)},
    }


def ensure_allowed_audio_path(path: str | Path) -> None:
    resolved = Path(path).resolve()
    allowed_roots = (
        SOURCE_ROOT.resolve(),
        (OUTPUT / "materialized_split_sealed" / "wakes").resolve(),
        (OUTPUT / "materialized_split_sealed" / "windows").resolve(),
        (OUTPUT / "segments").resolve(),
    )
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        raise P1B5Failure(f"audio path outside frozen AISHELL-3/P1b5 roots: {resolved}")
    lowered = str(resolved).lower().replace("_", "").replace("-", "")
    if "dataseta" in lowered or "v28blind" in lowered or "ashadow" in lowered:
        raise P1B5Failure(f"forbidden Dataset A/shadow path in external dev: {resolved}")


def all_speaker_comparator_evidence(
    command_vectors: np.ndarray,
    comparator_vectors: np.ndarray,
    comparator_speakers: np.ndarray,
    excluded_speaker: str,
    allowed_speakers: set[str],
    aggregation: str,
    rules: tuple[str, ...],
    length_coefficient: float,
    required_other_speakers: int,
) -> tuple[dict[str, float], bool]:
    keep = (comparator_speakers != excluded_speaker) & np.isin(
        comparator_speakers, np.asarray(sorted(allowed_speakers))
    )
    speakers = comparator_speakers[keep]
    vectors = comparator_vectors[keep]
    if len(set(speakers.tolist())) != required_other_speakers:
        return {rule: -1_000_000.0 for rule in rules}, False
    windows = np.asarray(command_vectors, dtype=np.float64)
    prototypes = np.asarray(vectors, dtype=np.float64)
    if aggregation == "centroid":
        centroids = prototypes.mean(axis=1)
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
        wake_scores = centroids @ windows.T
    else:
        similarities = np.einsum("wd,npd->npw", windows, prototypes, optimize=True)
        if aggregation == "max":
            wake_scores = np.max(similarities, axis=1)
        elif aggregation == "top2_mean":
            count = min(2, similarities.shape[1])
            wake_scores = np.mean(
                np.partition(similarities, similarities.shape[1] - count, axis=1)[:, -count:, :],
                axis=1,
            )
        else:
            raise P1B5Failure(f"unknown prototype aggregation: {aggregation}")
    result: dict[str, float] = {}
    for rule in rules:
        if rule == "max":
            values = np.max(wake_scores, axis=1)
        elif rule == "top2_mean":
            count = min(2, wake_scores.shape[1])
            values = np.mean(
                np.partition(wake_scores, wake_scores.shape[1] - count, axis=1)[:, -count:],
                axis=1,
            )
        elif rule == "adjacent_min":
            values = wake_scores[:, 0] if wake_scores.shape[1] == 1 else np.max(
                np.minimum(wake_scores[:, :-1], wake_scores[:, 1:]), axis=1
            )
        elif rule == "length_corrected_max":
            values = np.max(wake_scores, axis=1) - float(length_coefficient) * math.log(wake_scores.shape[1])
        else:
            raise P1B5Failure(f"unknown window evidence rule: {rule}")
        result[rule] = float(np.max(values))
    return result, True


def stage_evaluate(config: dict[str, Any]) -> None:
    receipt_path = OUTPUT / config["output"]["dev_receipt"]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        decision_name = config["output"]["candidate_freeze"] if receipt.get("status") == "DEV_GATE_PASS" else config["output"]["dev_no_go"]
        decision_path = OUTPUT / decision_name
        if receipt.get("protocol_id") != PROTOCOL_ID or not decision_path.is_file():
            raise P1B5Failure("incomplete or corrupt prior evaluate receipt/decision chain")
        print(canonical({"status": "EVALUATE_ALREADY_COMPLETE", "receipt": str(receipt_path), "sha256": sha256_file(receipt_path)}))
        return
    alignment_receipt = OUTPUT / config["output"]["alignment_receipt"]
    embedding_receipt = OUTPUT / config["output"]["embedding_receipt"]
    if not alignment_receipt.is_file() or not embedding_receipt.is_file():
        raise P1B5Failure("evaluation requires completed alignment and embedding receipts")

    input_receipts = validate_evaluation_receipt_chain(config)

    rows = read_jsonl(SPLIT_DEV_MANIFEST)
    wake_rows = read_jsonl(SPLIT_WAKE_MANIFEST)
    alignments = read_jsonl(OUTPUT / "alignment_progress.jsonl")
    window_rows = read_jsonl(SPLIT_WINDOW_MANIFEST)
    if len(rows) != 3600 or len(wake_rows) != 360 or len(alignments) != 360:
        raise P1B5Failure("evaluation input cardinality drift")
    if Counter(row["condition"] for row in rows) != Counter(config["dev"]["conditions"]):
        raise P1B5Failure("evaluation condition cardinality drift")

    for row in wake_rows:
        ensure_allowed_audio_path(row["wake_audio"])
    for row in alignments:
        for segment in row["segments"]:
            ensure_allowed_audio_path(segment["path"])
            if sha256_file(Path(segment["path"])) != segment["audio_sha256"]:
                raise P1B5Failure(f"aligned segment audio hash drift: {segment['path']}")
    for row in window_rows:
        ensure_allowed_audio_path(row["path"])
        if sha256_file(Path(row["path"])) != row["sha256"]:
            raise P1B5Failure(f"command window audio hash drift: {row['path']}")

    vectors = load_sealed_embeddings(config)
    prototype_paths, invalid_by_profile = build_prototype_path_index(wake_rows, alignments)
    windows_by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in window_rows:
        windows_by_row[item["row_id"]].append(item)
    for row_id, items in windows_by_row.items():
        items.sort(key=lambda item: int(item["window_index"]))
        observed_indices = [int(item["window_index"]) for item in items]
        if observed_indices != list(range(len(items))):
            raise P1B5Failure(f"non-contiguous command window indices: {row_id}")
    if set(windows_by_row) != {row["row_id"] for row in rows}:
        raise P1B5Failure("window rows do not cover exactly the dev recipes")
    expected_embedding_paths = {
        normalized_path(row["wake_audio"]) for row in wake_rows
    } | {
        normalized_path(segment["path"])
        for row in alignments
        for segment in row["segments"]
    } | {
        normalized_path(row["path"]) for row in window_rows
    }
    if set(vectors) != expected_embedding_paths:
        raise P1B5Failure("sealed embedding key set does not exactly match frozen inputs")

    profiles = ("A0", "A1", "A2")
    aggregations = tuple(config["dev_selection"]["prototype_aggregation"])
    rules = tuple(config["dev_selection"]["window_evidence"])
    coefficient = float(config["dev_selection"]["length_correction_coefficient"])
    invalid_evidence = -1_000_000.0
    evidence_store: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    selected_speakers = tuple(config["role_policy"]["selected_dev_speakers"])
    frozen_split = read_json(SPLIT_MATERIALIZE_RECEIPT)["internal_split"]
    split_speakers_for_evaluation = {
        "calibration": tuple(frozen_split["calibration_speakers"]),
        "evaluation": tuple(frozen_split["evaluation_speakers"]),
    }
    clean_wake_ids_by_speaker: dict[str, list[str]] = defaultdict(list)
    for wake in wake_rows:
        if wake["kind"] == "clean":
            clean_wake_ids_by_speaker[wake["speaker_id"]].append(wake["wake_id"])
    if any(len(clean_wake_ids_by_speaker[speaker]) != 3 for speaker in selected_speakers):
        raise P1B5Failure("all-speaker identity comparator requires three clean wakes per speaker")

    for profile in profiles:
        comparator_speakers_list: list[str] = []
        comparator_vector_groups: list[np.ndarray] = []
        for speaker in selected_speakers:
            for wake_id in sorted(clean_wake_ids_by_speaker[speaker]):
                paths = prototype_paths[(wake_id, profile)]
                if paths is None:
                    continue
                comparator_speakers_list.append(speaker)
                comparator_vector_groups.append(
                    np.stack([vectors[normalized_path(path)] for path in paths], axis=0)
                )
        comparator_counts = Counter(comparator_speakers_list)
        if any(comparator_counts[speaker] != 3 for speaker in selected_speakers):
            raise P1B5Failure(f"profile {profile} does not have all three valid clean comparator wakes per speaker")
        comparator_vectors = np.stack(comparator_vector_groups, axis=0)
        comparator_speakers = np.asarray(comparator_speakers_list)
        for aggregation in aggregations:
            target_values = {rule: np.full(len(rows), invalid_evidence, dtype=np.float64) for rule in rules}
            wrong_values = {rule: np.full(len(rows), invalid_evidence, dtype=np.float64) for rule in rules}
            best_other_values = {rule: np.full(len(rows), invalid_evidence, dtype=np.float64) for rule in rules}
            target_valid = np.zeros(len(rows), dtype=np.bool_)
            wrong_valid = np.zeros(len(rows), dtype=np.bool_)
            best_other_valid = np.zeros(len(rows), dtype=np.bool_)
            for row_index, row in enumerate(rows):
                command_vectors = np.stack(
                    [vectors[normalized_path(item["path"])] for item in windows_by_row[row["row_id"]]],
                    axis=0,
                )
                for side, wake_id, value_map, valid_map in (
                    ("target", row["wake_id"], target_values, target_valid),
                    ("wrong", row["wrong_wake_id"], wrong_values, wrong_valid),
                ):
                    paths = prototype_paths[(wake_id, profile)]
                    if paths is None:
                        continue
                    try:
                        prototype_vectors = np.stack(
                            [vectors[normalized_path(path)] for path in paths], axis=0
                        )
                    except KeyError as error:
                        raise P1B5Failure(f"missing sealed {side} prototype embedding: {error}") from error
                    scores = p1b5_metrics.score_windows_against_prototypes(
                        command_vectors, prototype_vectors, aggregation
                    )
                    for rule in rules:
                        value_map[rule][row_index] = p1b5_metrics.window_evidence(
                            scores, rule, coefficient
                        )
                    valid_map[row_index] = True
                if bool(row["target_present"]):
                    comparator_evidence, comparator_complete = all_speaker_comparator_evidence(
                        command_vectors,
                        comparator_vectors,
                        comparator_speakers,
                        row["enrollment_speaker_id"],
                        set(split_speakers_for_evaluation[row["split"]]),
                        aggregation,
                        rules,
                        coefficient,
                        len(split_speakers_for_evaluation[row["split"]]) - 1,
                    )
                    for rule in rules:
                        best_other_values[rule][row_index] = comparator_evidence[rule]
                    best_other_valid[row_index] = comparator_complete
            for rule in rules:
                evidence_store[(profile, aggregation, rule)] = {
                    "target": target_values[rule],
                    "wrong": wrong_values[rule],
                    "best_other": best_other_values[rule],
                    "target_valid": target_valid.copy(),
                    "wrong_valid": wrong_valid.copy(),
                    "best_other_valid": best_other_valid.copy(),
                }

    cp_limit = float(config["dev_gate"]["target_absent_fpr_cp_upper_95_le"])
    wrong_cp_limit = float(config["dev_gate"]["wrong_enrollment_error_cp_upper_95_le"])
    if cp_limit != wrong_cp_limit:
        raise P1B5Failure("current joint-threshold implementation requires equal registered CP limits")
    condition_array = np.asarray([row["condition"] for row in rows])
    target_present = np.asarray([bool(row["target_present"]) for row in rows], dtype=np.bool_)
    absent_mask = condition_array == "target_absent"
    wrong_enrollment_mask = condition_array == "wrong_enrollment"
    calibration_speakers = set(split_speakers_for_evaluation["calibration"])
    evaluation_speakers = set(split_speakers_for_evaluation["evaluation"])
    if len(calibration_speakers) != 30 or len(evaluation_speakers) != 30 or calibration_speakers & evaluation_speakers:
        raise P1B5Failure("calibration/evaluation speaker split invalid")
    calibration_mask = np.asarray([row["split"] == "calibration" for row in rows], dtype=np.bool_)
    evaluation_mask = ~calibration_mask
    for mask, split_name in ((calibration_mask, "calibration"), (evaluation_mask, "evaluation")):
        counts = Counter(condition_array[mask].tolist())
        if counts != Counter({condition: 300 for condition in config["dev"]["conditions"]}):
            raise P1B5Failure(f"{split_name} condition balance drift: {counts}")
    all_metrics: list[dict[str, Any]] = []
    combination_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for profile in profiles:
        for aggregation_index, aggregation in enumerate(aggregations):
            for rule_index, rule in enumerate(rules):
                key = (profile, aggregation, rule)
                store = evidence_store[key]
                threshold_result = p1b5_metrics.select_joint_cp_threshold(
                    store["target"][absent_mask & calibration_mask],
                    store["target"][wrong_enrollment_mask & calibration_mask],
                    cp_limit=cp_limit,
                )
                if not threshold_result["feasible"]:
                    raise P1B5Failure(f"unexpected 300+300 calibration CP threshold infeasibility: {key}")
                threshold = float(threshold_result["threshold"])
                identity = (
                    store["target_valid"]
                    & store["best_other_valid"]
                    & (store["target"] > store["best_other"])
                )
                split_summaries: dict[str, Any] = {}
                split_gates: dict[str, Any] = {}
                for split_name, mask in (("calibration", calibration_mask), ("evaluation", evaluation_mask)):
                    metric_rows = [
                        {
                            "condition": row["condition"],
                            "target_present": bool(row["target_present"]),
                            "evidence": float(store["target"][index]),
                            "identity_correct": bool(identity[index]),
                        }
                        for index, row in enumerate(rows)
                        if bool(mask[index])
                    ]
                    summary = p1b5_metrics.evaluate_presence_rows(metric_rows, threshold)
                    gates = {
                        "target_absent_cp95": summary["fpr_cp_upper"] <= float(config["dev_gate"]["target_absent_fpr_cp_upper_95_le"]),
                        "wrong_enrollment_cp95": summary["wrong_enrollment_cp_upper"] <= float(config["dev_gate"]["wrong_enrollment_error_cp_upper_95_le"]),
                        "clean_recall": summary["clean_recall"] >= float(config["dev_gate"]["clean_target_recall_ge"]),
                        "complex_recall": summary["complex_recall"] >= float(config["dev_gate"]["complex_target_recall_ge"]),
                        "identity_accuracy": summary["identity_accuracy"] >= float(config["dev_gate"]["target_identity_accuracy_ge"]),
                    }
                    split_summaries[split_name] = summary
                    split_gates[split_name] = gates
                record = {
                    "profile": profile,
                    "prototype_aggregation": aggregation,
                    "window_evidence": rule,
                    "aggregation_order": aggregation_index,
                    "rule_order": rule_index,
                    "invalid_evidence_sentinel": invalid_evidence,
                    "threshold_selection": threshold_result,
                    "metrics": split_summaries,
                    "primary_gates": split_gates,
                    "calibration_gate_pass": all(split_gates["calibration"].values()),
                    "evaluation_gate_pass": all(split_gates["evaluation"].values()),
                }
                all_metrics.append(record)
                combination_index[key] = record

    def rank(record: dict[str, Any]) -> tuple[Any, ...]:
        summary = record["metrics"]["calibration"]
        gates = record["primary_gates"]["calibration"]
        return (
            sum(bool(value) for value in gates.values()),
            float(summary["complex_recall"]),
            float(summary["clean_recall"]),
            float(summary["identity_accuracy"]),
            float(summary["target_present_recall"]),
            -int(record["aggregation_order"]),
            -int(record["rule_order"]),
        )

    a2_records = [record for record in all_metrics if record["profile"] == "A2"]
    eligible = [record for record in a2_records if record["calibration_gate_pass"]]
    selected = max(eligible if eligible else a2_records, key=rank)
    selected_key = (
        "A2",
        selected["prototype_aggregation"],
        selected["window_evidence"],
    )
    selected_store = evidence_store[selected_key]
    selected_threshold = float(selected["threshold_selection"]["threshold"])

    bootstrap_rows: list[dict[str, Any]] = []
    joint_bootstrap_rows: list[dict[str, Any]] = []
    decisions: dict[str, dict[str, np.ndarray]] = {}
    for profile in profiles:
        key = (profile, selected["prototype_aggregation"], selected["window_evidence"])
        store = evidence_store[key]
        threshold = float(combination_index[key]["threshold_selection"]["threshold"])
        accepted = store["target"] >= threshold
        identity = store["target_valid"] & store["best_other_valid"] & (store["target"] > store["best_other"])
        presence_correct = np.where(target_present, accepted, ~accepted).astype(np.float64)
        joint_correct = np.where(target_present, accepted & identity, ~accepted).astype(np.float64)
        decisions[profile] = {
            "accepted": accepted,
            "identity": identity,
            "presence_correct": presence_correct,
            "joint_correct": joint_correct,
        }
    command_bootstrap_rows: list[dict[str, Any]] = []
    command_joint_bootstrap_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not evaluation_mask[index]:
            continue
        bootstrap_rows.append({"speaker_id": row["enrollment_speaker_id"], **{profile: float(decisions[profile]["presence_correct"][index]) for profile in profiles}})
        joint_bootstrap_rows.append({"speaker_id": row["enrollment_speaker_id"], **{profile: float(decisions[profile]["joint_correct"][index]) for profile in profiles}})
        command_bootstrap_rows.append({"speaker_id": row["command_speaker_id"], **{profile: float(decisions[profile]["presence_correct"][index]) for profile in profiles}})
        command_joint_bootstrap_rows.append({"speaker_id": row["command_speaker_id"], **{profile: float(decisions[profile]["joint_correct"][index]) for profile in profiles}})
    replicates = int(config["dev_gate"]["speaker_cluster_bootstrap_replicates"])
    bootstrap = p1b5_metrics.speaker_cluster_paired_bootstrap(
        bootstrap_rows, seed=int(config["dev"]["seed"]), replicates=replicates
    )
    joint_bootstrap = p1b5_metrics.speaker_cluster_paired_bootstrap(
        joint_bootstrap_rows, seed=int(config["dev"]["seed"]), replicates=replicates
    )
    command_bootstrap = p1b5_metrics.speaker_cluster_paired_bootstrap(
        command_bootstrap_rows, seed=int(config["dev"]["seed"]) + 1, replicates=replicates
    )
    command_joint_bootstrap = p1b5_metrics.speaker_cluster_paired_bootstrap(
        command_joint_bootstrap_rows, seed=int(config["dev"]["seed"]) + 1, replicates=replicates
    )
    bootstrap_reports = {
        "enrollment_presence": bootstrap,
        "enrollment_joint_identity": joint_bootstrap,
        "command_presence": command_bootstrap,
        "command_joint_identity": command_joint_bootstrap,
    }
    bootstrap_gate = all(
        comparison["ci95"][0] >= 0.0
        for report in bootstrap_reports.values()
        for comparison in report["comparisons"].values()
    )
    selected_accepted = decisions["A2"]["accepted"]
    negative_cluster_bounds: dict[str, Any] = {}
    for condition in ("target_absent", "wrong_enrollment"):
        negative_rows = [
            {
                "enrollment_speaker": row["enrollment_speaker_id"],
                "command_speaker": row["command_speaker_id"],
                "error": int(selected_accepted[index]),
            }
            for index, row in enumerate(rows)
            if evaluation_mask[index] and row["condition"] == condition
        ]
        negative_cluster_bounds[condition] = {
            cluster_key: p1b5_metrics.cluster_bootstrap_rate_upper(
                negative_rows,
                cluster_key=cluster_key,
                seed=int(config["dev"]["seed"]) + (10 if cluster_key == "enrollment_speaker" else 20),
                replicates=replicates,
            )
            for cluster_key in ("enrollment_speaker", "command_speaker")
        }
    dev_pass = (
        bool(eligible)
        and bool(selected["evaluation_gate_pass"])
        and bootstrap_gate
    )

    selected_errors: list[dict[str, Any]] = []
    selected_predictions: list[dict[str, Any]] = []
    accepted = decisions["A2"]["accepted"]
    identity = decisions["A2"]["identity"]
    for index, row in enumerate(rows):
        if row["target_present"]:
            outcome = "correct" if accepted[index] and identity[index] else ("false_reject" if not accepted[index] else "identity_error")
        else:
            outcome = "false_accept" if accepted[index] else "correct_reject"
        prediction = {
            "row_id": row["row_id"],
            "split": "calibration" if calibration_mask[index] else "evaluation",
            "speaker_id": row["enrollment_speaker_id"],
            "condition": row["condition"],
            "target_present": bool(row["target_present"]),
            "target_evidence": float(selected_store["target"][index]),
            "wrong_evidence": float(selected_store["wrong"][index]),
            "best_other_speaker_evidence": float(selected_store["best_other"][index]),
            "target_enrollment_valid": bool(selected_store["target_valid"][index]),
            "wrong_comparator_valid": bool(selected_store["wrong_valid"][index]),
            "all_other_speakers_comparator_valid": bool(selected_store["best_other_valid"][index]),
            "accepted": bool(accepted[index]),
            "identity_correct": bool(identity[index]),
            "outcome": outcome,
        }
        selected_predictions.append(prediction)
        if outcome not in {"correct", "correct_reject"}:
            selected_errors.append(prediction)

    metrics_path = OUTPUT / "P1B5_ALL_COMBINATION_METRICS.json"
    predictions_path = OUTPUT / "P1B5_A2_SELECTED_DEV_PREDICTIONS.jsonl"
    errors_path = OUTPUT / "P1B5_A2_CONDITION_ERROR_ROWS.jsonl"
    evaluation_created_at = (
        str(read_json(metrics_path)["created_at"])
        if metrics_path.exists()
        else now()
    )
    metrics_payload = {
        "artifact_type": "P1B5_ALL_COMBINATION_METRICS",
        "protocol_id": PROTOCOL_ID,
        "created_at": evaluation_created_at,
        "dataset_a_accessed": False,
        "combination_count": len(all_metrics),
        "internal_split": {
            "method": "speaker-disjoint deterministic 30 calibration / 30 evaluation split frozen before GPU metrics",
            "calibration_speakers": sorted(calibration_speakers),
            "evaluation_speakers": sorted(evaluation_speakers),
        },
        "identity_definition": "target wake evidence strictly greater than the maximum evidence from every other enrolled speaker, using all valid clean wakes; all 59 other speakers must be represented and invalid target enrollment is incorrect",
        "invalid_alignment_policy": "A0 remains valid; A1/A2 use a finite reject sentinel and invalid target enrollment is rejected",
        "combinations": all_metrics,
    }
    atomic_json_new_or_verify(metrics_path, metrics_payload)
    atomic_jsonl_new_or_verify(predictions_path, selected_predictions)
    atomic_jsonl_new_or_verify(errors_path, selected_errors)

    receipt = {
        "artifact_type": "P1B5_DEV_GATE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "DEV_GATE_PASS" if dev_pass else "DEV_GATE_NO_GO",
        "created_at": now(),
        "evidence_tier": config["evidence_tier"],
        "dataset_a_accessed": False,
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "external_test_claim": "none",
        "dev_rows": len(rows),
        "speaker_clusters": len({row["enrollment_speaker_id"] for row in rows}),
        "calibration_speakers": sorted(calibration_speakers),
        "evaluation_speakers": sorted(evaluation_speakers),
        "invalid_alignments_by_profile": invalid_by_profile,
        "selection_rule": "using calibration speakers only, among A2 primary-gate passes maximize complex recall, then clean recall, identity accuracy, target-present recall, then protocol order; evaluation speakers never affect selection",
        "selected_a2": selected,
        "selected_a2_was_calibration_eligible": bool(eligible),
        "selected_a2_evaluation_gate_pass": bool(selected["evaluation_gate_pass"]),
        "cluster_bootstrap": bootstrap_reports,
        "negative_rate_cluster_bootstrap_sensitivity_not_confidence_bound": negative_cluster_bounds,
        "bootstrap_gate_pass": bootstrap_gate,
        "dev_gate_pass": dev_pass,
        "error_counts_by_condition": dict(Counter(row["condition"] for row in selected_errors)),
        "artifacts": {
            "all_combination_metrics": {"path": str(metrics_path), "sha256": sha256_file(metrics_path)},
            "selected_predictions": {"path": str(predictions_path), "sha256": sha256_file(predictions_path)},
            "condition_error_rows": {"path": str(errors_path), "sha256": sha256_file(errors_path)},
            "alignment_receipt": {"path": str(alignment_receipt), "sha256": sha256_file(alignment_receipt)},
            "embedding_receipt": {"path": str(embedding_receipt), "sha256": sha256_file(embedding_receipt)},
        },
        "code": {
            "protocol": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
            "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
            "metrics": {"path": str((ROOT / "src" / "v29_p1b5_metrics.py").resolve()), "sha256": sha256_file(ROOT / "src" / "v29_p1b5_metrics.py")},
        },
        "protected_files": protected_hashes(config),
        "git": git_state(),
        "formal_default": config["failure_policy"]["formal_default_remains"],
        "input_receipts": input_receipts,
    }
    decision_created_at: str
    if dev_pass:
        decision_path = OUTPUT / config["output"]["candidate_freeze"]
        decision_created_at = str(read_json(decision_path)["created_at"]) if decision_path.exists() else now()
        decision = {
            "artifact_type": "P1B5_A2_CANDIDATE_FREEZE",
            "protocol_id": PROTOCOL_ID,
            "status": "A2_FROZEN_FOR_EXTERNAL_DEV_FIRERED_CER_ONLY",
            "created_at": decision_created_at,
            "dataset_a_accessed": False,
            "candidate": {
                "profile": "A2",
                "prototype_aggregation": selected["prototype_aggregation"],
                "window_evidence": selected["window_evidence"],
                "threshold": selected_threshold,
                "length_correction_coefficient": coefficient,
            },
            "dev_receipt_path": str(receipt_path),
            "authorization_boundary": "authorizes only downstream external-dev FireRed CER; a separate post-CER receipt is required before any Dataset A audio or label access",
        }
        atomic_json_new_or_verify(decision_path, decision)
    else:
        decision_path = OUTPUT / config["output"]["dev_no_go"]
        decision_created_at = str(read_json(decision_path)["created_at"]) if decision_path.exists() else now()
        decision = {
            "artifact_type": "P1B5_DEV_NO_GO",
            "protocol_id": PROTOCOL_ID,
            "status": "DEV_NO_GO_STOP_BEFORE_DATASET_A",
            "created_at": decision_created_at,
            "failed_calibration_gates": [name for name, passed in selected["primary_gates"]["calibration"].items() if not passed],
            "failed_evaluation_gates": [name for name, passed in selected["primary_gates"]["evaluation"].items() if not passed],
            "bootstrap_gate_pass": bootstrap_gate,
            "dataset_a_accessed": False,
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "dev_receipt_path": str(receipt_path),
            "formal_default": config["failure_policy"]["formal_default_remains"],
        }
        atomic_json_new_or_verify(decision_path, decision)
    receipt["artifacts"]["decision"] = {"path": str(decision_path), "sha256": sha256_file(decision_path)}
    atomic_json_new(receipt_path, receipt)
    if dev_pass:
        append_matrix("evaluate", "PASS", {"candidate": decision["candidate"], "dataset_a_accessed": False, "next": "external_dev_firered_cer"})
    else:
        append_matrix("evaluate", "NO_GO", {"failed_calibration_gates": decision["failed_calibration_gates"], "failed_evaluation_gates": decision["failed_evaluation_gates"], "bootstrap_gate_pass": bootstrap_gate})
    print(canonical({"status": receipt["status"], "receipt": str(receipt_path), "sha256": sha256_file(receipt_path), "decision": str(decision_path)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "align", "embed", "evaluate"])
    parser.add_argument("--writer-id", default=f"codex-v29-p1b5-{uuid.uuid4().hex[:12]}")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    config = load_config()
    acquire_writer(args.writer_id, args.stage)
    try:
        if args.stage == "prepare":
            stage_prepare(config)
        elif args.stage == "align":
            stage_align(config)
        elif args.stage == "embed":
            stage_embed(config, args.batch_size)
        else:
            stage_evaluate(config)
        terminal(args.writer_id, args.stage, "COMPLETE")
    except Exception as error:
        terminal(args.writer_id, args.stage, "FAILED", f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
