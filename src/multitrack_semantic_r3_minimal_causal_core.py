from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from .multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    stable_int,
    utc_now,
    verify_hash,
    write_jsonl_new,
    write_receipt_once,
)


DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "multitrack_semantic_r3_minimal_causal_core_addendum.json"
DEFAULT_MATERIALIZATION_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_minimal_causal_materialization.json"
DEFAULT_E1_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_interface_equivalence_e1.json"
DEFAULT_E1_EXECUTION_AMENDMENT = (
    REPO_ROOT / "configs" / "multitrack_semantic_r3_e1_throughput_execution_amendment_v3.json"
)
PROTOCOL_ID = "XH-202615-MULTITRACK-R3-MINIMAL-CAUSAL-CORE-ADDENDUM-20260821"
MATERIALIZATION_SPEC_ID = "XH-202615-R3-MINIMAL-CAUSAL-MATERIALIZATION-20260821"
E1_SPEC_ID = "XH-202615-R3-INTERFACE-EQUIVALENCE-E1-20260821"
E1_EXECUTION_AMENDMENT_ID = "XH-202615-R3-E1-THROUGHPUT-EXECUTION-AMENDMENT-20260821"
E1_EXECUTION_AMENDMENT_V2_ID = "XH-202615-R3-E1-THROUGHPUT-EXECUTION-AMENDMENT-V2-20260821"
E1_EXECUTION_AMENDMENT_V3_ID = "XH-202615-R3-E1-THROUGHPUT-EXECUTION-AMENDMENT-V3-20260821"


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> tuple[dict[str, Any], Path, str]:
    protocol_path = resolve(path)
    cfg = load_json(protocol_path)
    if cfg.get("protocol_id") != PROTOCOL_ID:
        raise R3Failure(f"unexpected minimal causal-core protocol_id: {cfg.get('protocol_id')}")
    if cfg.get("scope", {}).get("external_dev_only") is not True:
        raise R3Failure("minimal causal core must remain external-dev only")
    for key in ("external_test_access_allowed", "dataset_a_audio_access_allowed", "dataset_a_label_access_allowed"):
        if cfg["scope"].get(key) is not False:
            raise R3Failure(f"minimal causal-core scope drift: {key}")
    expected_arms = [
        "D00_legacy_clip_on",
        "D01_legacy_clip_audit",
        "D10_official_clip_on",
        "D11_official_clip_audit",
        "D12_minimal_safe",
    ]
    if list(cfg.get("diagnostic_arms", {})) != expected_arms:
        raise R3Failure("diagnostic arm order or membership drift")
    if sum(map(int, cfg["causal_probe"]["conditions"].values())) != int(cfg["causal_probe"]["total_rows"]):
        raise R3Failure("causal-probe condition counts do not sum to total_rows")
    return cfg, protocol_path, sha256_file(protocol_path)


def read_speaker_gender(path: str | Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in resolve(path).read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if len(fields) != 2 or fields[1] not in {"F", "M"}:
            raise R3Failure(f"invalid AISHELL speaker.info row: {line!r}")
        speaker = fields[0] if fields[0].startswith("S") else f"S{fields[0]}"
        if speaker in mapping:
            raise R3Failure(f"duplicate speaker.info speaker: {speaker}")
        mapping[speaker] = fields[1]
    if not mapping:
        raise R3Failure("empty AISHELL speaker.info")
    return mapping


def primary_carrier_speaker(row: dict[str, Any]) -> str:
    preferred_roles = ("carrier", "present_wrong_phrase")
    for role in preferred_roles:
        matches = [str(slot["speaker_id"]) for slot in row["source_slots"] if slot.get("role") == role]
        if len(matches) == 1:
            return matches[0]
    raise R3Failure(f"row does not have exactly one primary carrier: {row.get('row_id')}")


def _balanced_select_gender(
    candidates: Sequence[dict[str, Any]],
    speaker_gender: dict[str, str],
    gender: str,
    count: int,
    seed: int,
    condition: str,
) -> list[dict[str, Any]]:
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        speaker = primary_carrier_speaker(row)
        if speaker_gender.get(speaker) == gender:
            by_speaker[speaker].append(row)
    speakers = sorted(by_speaker, key=lambda value: stable_int(seed, condition, gender, value))
    if not speakers:
        raise R3Failure(f"no {gender} speakers for causal condition {condition}")
    for speaker, rows in by_speaker.items():
        rows.sort(key=lambda row: stable_int(seed, condition, gender, speaker, row["row_id"]))
    selected: list[dict[str, Any]] = []
    round_index = 0
    while len(selected) < count:
        progress = False
        for speaker in speakers:
            if len(selected) >= count:
                break
            rows = by_speaker[speaker]
            if round_index < len(rows):
                selected.append(rows[round_index])
                progress = True
        if not progress:
            raise R3Failure(f"insufficient {gender} rows for {condition}: {len(selected)}/{count}")
        round_index += 1
    return selected


def select_causal_probe(
    rows: Sequence[dict[str, Any]], speaker_gender: dict[str, str], condition_counts: dict[str, int], seed: int
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    row_ids: set[str] = set()
    for condition, count_value in condition_counts.items():
        count = int(count_value)
        if count % 2:
            raise R3Failure(f"gender-balanced condition count must be even: {condition}={count}")
        candidates = [
            row
            for row in rows
            if row.get("task") == "wake_registration" and row.get("condition") == condition
        ]
        if len(candidates) < count:
            raise R3Failure(f"insufficient rows for {condition}: {len(candidates)}/{count}")
        condition_selected = _balanced_select_gender(
            candidates, speaker_gender, "F", count // 2, seed, condition
        ) + _balanced_select_gender(candidates, speaker_gender, "M", count // 2, seed, condition)
        condition_selected.sort(key=lambda row: stable_int(seed, condition, row["row_id"]))
        for row in condition_selected:
            row_id = str(row["row_id"])
            if row_id in row_ids:
                raise R3Failure(f"duplicate causal-probe row_id: {row_id}")
            row_ids.add(row_id)
            selected.append(row)
    selected.sort(key=lambda row: stable_int(seed, row["condition"], row["row_id"]))
    return selected


def _verify_frozen_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    evidence["main_protocol"] = verify_hash(
        cfg["main_protocol"]["path"], cfg["main_protocol"]["sha256"], "R3 main protocol"
    )
    evidence["design_addendum"] = verify_hash(
        cfg["design_addendum"]["path"], cfg["design_addendum"]["sha256"], "minimal causal-core addendum"
    )
    for name, item in cfg["frozen_inputs"].items():
        evidence[name] = verify_hash(item["path"], item["sha256"], f"frozen input {name}")
    for path, expected in cfg["protected_files"].items():
        evidence[f"protected:{path}"] = verify_hash(path, expected, f"protected file {path}")
    return evidence


def freeze_causal_probe(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    cfg, path, cfg_sha = load_protocol(protocol_path)
    output_root = resolve(cfg["output_root"])
    with WriterLock(output_root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        evidence = _verify_frozen_inputs(cfg)
        assignment = read_jsonl(cfg["frozen_inputs"]["external_dev_assignment"]["path"])
        if len(assignment) != int(cfg["frozen_inputs"]["external_dev_assignment"]["rows"]):
            raise R3Failure("external dev assignment row-count drift")
        speaker_gender = read_speaker_gender(cfg["frozen_inputs"]["speaker_info"]["path"])
        probe_rows = select_causal_probe(
            assignment,
            speaker_gender,
            cfg["causal_probe"]["conditions"],
            int(cfg["causal_probe"]["selection_seed"]),
        )
        if len(probe_rows) != int(cfg["causal_probe"]["total_rows"]):
            raise R3Failure(f"causal-probe row-count drift: {len(probe_rows)}")
        selection_path = output_root / "R3_MINIMAL_CAUSAL_PROBE_SELECTION_KEY.jsonl"
        selection_sha = write_jsonl_new(selection_path, probe_rows)

        condition_counts = Counter(str(row["condition"]) for row in probe_rows)
        condition_gender_counts: dict[str, dict[str, int]] = {}
        condition_speaker_histograms: dict[str, dict[str, int]] = {}
        for condition in cfg["causal_probe"]["conditions"]:
            condition_rows = [row for row in probe_rows if row["condition"] == condition]
            speakers = [primary_carrier_speaker(row) for row in condition_rows]
            condition_gender_counts[condition] = dict(
                sorted(Counter(speaker_gender[speaker] for speaker in speakers).items())
            )
            speaker_counts = Counter(speakers)
            condition_speaker_histograms[condition] = dict(sorted(Counter(speaker_counts.values()).items()))
            if max(speaker_counts.values()) - min(speaker_counts.values()) > 1:
                raise R3Failure(f"speaker imbalance exceeds one row in {condition}")

        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_CORE_FREEZE_RECEIPT",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "protocol_path": str(path),
            "status": "CAUSAL_PROBE_SELECTION_FROZEN_BEFORE_GPU_NO_A_OR_EXTERNAL_TEST_ACCESS",
            "created_at": utc_now(),
            "selection": {
                "path": str(selection_path),
                "sha256": selection_sha,
                "rows": len(probe_rows),
                "unique_row_ids": len({row["row_id"] for row in probe_rows}),
                "condition_counts": dict(sorted(condition_counts.items())),
                "condition_gender_counts": condition_gender_counts,
                "condition_speaker_count_histograms": condition_speaker_histograms,
            },
            "diagnostic_arms": list(cfg["diagnostic_arms"]),
            "frozen_evidence": evidence,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "gpu_inference_started": False,
            "formal_default_modified": False,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(output_root / "R3_MINIMAL_CAUSAL_CORE_FREEZE_RECEIPT.json", receipt)


def load_materialization_spec(path: str | Path = DEFAULT_MATERIALIZATION_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    cfg = load_json(spec_path)
    if cfg.get("spec_id") != MATERIALIZATION_SPEC_ID:
        raise R3Failure(f"unexpected materialization spec_id: {cfg.get('spec_id')}")
    if int(cfg.get("sample_rate_hz", 0)) != 16000 or int(cfg.get("channels", 0)) != 1:
        raise R3Failure("minimal causal materialization must be mono 16 kHz")
    if cfg.get("wav_subtype") != "PCM_16":
        raise R3Failure("minimal causal materialization must use PCM_16")
    if int(cfg.get("external_test_access", -1)) != 0:
        raise R3Failure("materialization may not access external test")
    if int(cfg.get("dataset_a_audio_access", -1)) != 0 or int(cfg.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("materialization may not access Dataset A")
    return cfg, spec_path, sha256_file(spec_path)


def read_mono_wav(path: str | Path, sample_rate: int) -> np.ndarray:
    target = resolve(path)
    audio, observed_rate = sf.read(target, dtype="float32", always_2d=False)
    values = np.asarray(audio, dtype=np.float32)
    if observed_rate != sample_rate:
        raise R3Failure(f"sample-rate drift for {target}: {observed_rate}/{sample_rate}")
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise R3Failure(f"invalid mono finite audio contract: {target} {values.shape}")
    return values


def _rms(audio: np.ndarray) -> float:
    values = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values))) if values.size else 0.0


def mix_probe_row(row: dict[str, Any], spec: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    sample_rate = int(spec["sample_rate_hz"])
    epsilon = float(spec["silence_rms_epsilon"])
    sources: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    for slot in row["source_slots"]:
        role = str(slot["role"])
        if role in sources:
            raise R3Failure(f"duplicate role in {row['row_id']}: {role}")
        observed_sha = sha256_file(slot["path"])
        if observed_sha != str(slot["sha256"]).upper():
            raise R3Failure(f"source hash drift in {row['row_id']}/{role}")
        sources[role] = (slot, read_mono_wav(slot["path"], sample_rate))

    condition = str(row["condition"])
    component_gains: dict[str, float]
    if condition == "clean_single_carrier":
        carrier = sources["carrier"][1]
        components = {"carrier": carrier}
        component_gains = {"carrier": 1.0}
    elif condition in {"carrier_plus_interferer_sir_0", "carrier_plus_interferer_sir_minus5"}:
        carrier = sources["carrier"][1]
        interferer = sources["interferer"][1]
        carrier_rms = _rms(carrier)
        interferer_rms = _rms(interferer)
        if carrier_rms <= epsilon or interferer_rms <= epsilon:
            raise R3Failure(f"near-silent source in {row['row_id']}")
        requested_sir = float(row["sir_db"])
        interferer_gain = carrier_rms / (interferer_rms * (10.0 ** (requested_sir / 20.0)))
        components = {"carrier": carrier, "interferer": interferer * interferer_gain}
        component_gains = {"carrier": 1.0, "interferer": float(interferer_gain)}
    elif condition == "reference_absent_wrong_phrase":
        carrier = sources["present_wrong_phrase"][1]
        components = {"present_wrong_phrase": carrier}
        component_gains = {"present_wrong_phrase": 1.0, "reference_source_not_present": 0.0}
    else:
        raise R3Failure(f"unsupported minimal causal condition: {condition}")

    samples = max(value.size for value in components.values())
    mixture = np.zeros(samples, dtype=np.float64)
    padded_components: dict[str, np.ndarray] = {}
    for role, audio in components.items():
        padded = np.pad(np.asarray(audio, dtype=np.float64), (0, samples - audio.size))
        padded_components[role] = padded
        mixture += padded
    raw_peak = float(np.max(np.abs(mixture)))
    peak_limit = float(spec["shared_peak_limit"])
    shared_gain = min(1.0, peak_limit / max(raw_peak, 1e-12))
    output = (mixture * shared_gain).astype(np.float32)
    if not np.isfinite(output).all() or output.size == 0:
        raise R3Failure(f"invalid materialized mixture for {row['row_id']}")

    trace: dict[str, Any] = {
        "condition": condition,
        "component_gains": component_gains,
        "component_samples": {role: int(audio.size) for role, audio in components.items()},
        "mixture_samples": int(output.size),
        "raw_mixture_peak": raw_peak,
        "shared_serialization_gain": float(shared_gain),
        "pre_serialization_peak": float(np.max(np.abs(output))),
    }
    if "carrier" in components and "interferer" in components:
        active_sir = 20.0 * np.log10(_rms(components["carrier"]) / _rms(components["interferer"]))
        padded_sir = 20.0 * np.log10(
            _rms(padded_components["carrier"]) / _rms(padded_components["interferer"])
        )
        trace["requested_sir_db"] = float(row["sir_db"])
        trace["achieved_active_sir_db"] = float(active_sir)
        trace["achieved_padded_sir_db"] = float(padded_sir)
    return output, trace


def _neutral_id(parent_protocol_sha256: str, row_id: str) -> str:
    payload = f"{parent_protocol_sha256}\x1f{row_id}".encode("utf-8")
    return f"mcc_{hashlib.sha256(payload).hexdigest()[:24].upper()}"


def _write_wav_new(path: Path, audio: np.ndarray, sample_rate: int, subtype: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.partial.{os.getpid()}{path.suffix}")
    sf.write(temporary, np.asarray(audio, dtype=np.float32), sample_rate, subtype=subtype)
    temporary_sha = sha256_file(temporary)
    if path.exists():
        existing_sha = sha256_file(path)
        temporary.unlink()
        if existing_sha != temporary_sha:
            raise R3Failure(f"frozen neutral audio drift: {path}")
        return existing_sha
    os.replace(temporary, path)
    return temporary_sha


def materialize_probe(spec_path: str | Path = DEFAULT_MATERIALIZATION_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_materialization_spec(spec_path)
    output_root = resolve(spec["output_root"])
    with WriterLock(output_root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        frozen = {
            "parent_protocol": verify_hash(
                spec["parent_protocol"]["path"], spec["parent_protocol"]["sha256"], "causal-core protocol"
            ),
            "parent_freeze_receipt": verify_hash(
                spec["parent_freeze_receipt"]["path"],
                spec["parent_freeze_receipt"]["sha256"],
                "causal-core freeze receipt",
            ),
            "selection_key": verify_hash(
                spec["selection_key"]["path"], spec["selection_key"]["sha256"], "causal-probe selection key"
            ),
        }
        selection = read_jsonl(spec["selection_key"]["path"])
        if len(selection) != int(spec["selection_key"]["rows"]):
            raise R3Failure("causal-probe selection row-count drift before materialization")
        neutral_rows: list[dict[str, Any]] = []
        key_rows: list[dict[str, Any]] = []
        audio_hashes: set[str] = set()
        serialization_gains: list[float] = []
        active_sir_errors: list[float] = []
        audio_root = output_root / str(spec["audio_directory"])
        for row in selection:
            neutral_id = _neutral_id(spec["parent_protocol"]["sha256"], str(row["row_id"]))
            audio, trace = mix_probe_row(row, spec)
            audio_path = audio_root / f"{neutral_id}.wav"
            audio_sha = _write_wav_new(
                audio_path, audio, int(spec["sample_rate_hz"]), str(spec["wav_subtype"])
            )
            if audio_sha in audio_hashes:
                raise R3Failure(f"duplicate materialized audio SHA: {neutral_id}")
            audio_hashes.add(audio_sha)
            serialized = read_mono_wav(audio_path, int(spec["sample_rate_hz"]))
            if float(np.max(np.abs(serialized))) > float(spec["shared_peak_limit"]) + 1.0 / 32768.0:
                raise R3Failure(f"serialized peak contract drift: {neutral_id}")
            neutral_rows.append(
                {
                    "neutral_id": neutral_id,
                    "audio_path": str(audio_path),
                    "audio_sha256": audio_sha,
                    "sample_rate_hz": int(spec["sample_rate_hz"]),
                    "samples": int(serialized.size),
                    "duration_seconds": float(serialized.size / int(spec["sample_rate_hz"])),
                    "wake_text": str(row["wake_text"]),
                }
            )
            key_rows.append(
                {
                    "neutral_id": neutral_id,
                    "row_id": row["row_id"],
                    "condition": row["condition"],
                    "expected_carrier_state": row["expected_carrier_state"],
                    "sir_db": row["sir_db"],
                    "wake_text_alignment": row["wake_text_alignment"],
                    "source_slots": row["source_slots"],
                    "materialization": trace,
                    "audio_sha256": audio_sha,
                }
            )
            serialization_gains.append(float(trace["shared_serialization_gain"]))
            if "achieved_active_sir_db" in trace:
                active_sir_errors.append(abs(float(trace["achieved_active_sir_db"]) - float(trace["requested_sir_db"])))

        allowed = set(map(str, spec["neutral_manifest_allowed_fields"]))
        for row in neutral_rows:
            if set(row) != allowed:
                raise R3Failure(f"neutral manifest field drift: {set(row) ^ allowed}")
            lowered_keys = " ".join(row).lower()
            for fragment in spec["neutral_manifest_forbidden_fragments"]:
                if str(fragment).lower() in lowered_keys:
                    raise R3Failure(f"forbidden neutral-manifest key fragment: {fragment}")
        if len({row["neutral_id"] for row in neutral_rows}) != len(neutral_rows):
            raise R3Failure("duplicate neutral_id")

        neutral_path = output_root / "R3_MINIMAL_CAUSAL_PROBE_NEUTRAL_MANIFEST.jsonl"
        key_path = output_root / "R3_MINIMAL_CAUSAL_PROBE_ROLE_KEY.jsonl"
        neutral_sha = write_jsonl_new(neutral_path, neutral_rows)
        key_sha = write_jsonl_new(key_path, key_rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_PROBE_MATERIALIZATION_RECEIPT",
            "spec_id": spec["spec_id"],
            "spec_sha256": spec_sha,
            "spec_path": str(path),
            "status": "NEUTRAL_AUDIO_AND_ROLE_KEY_MATERIALIZED_NO_GPU_NO_A_NO_EXTERNAL_TEST",
            "created_at": utc_now(),
            "frozen_inputs": frozen,
            "neutral_manifest": {"path": str(neutral_path), "sha256": neutral_sha, "rows": len(neutral_rows)},
            "role_key": {"path": str(key_path), "sha256": key_sha, "rows": len(key_rows), "join_count": 0},
            "audio": {
                "directory": str(audio_root),
                "files": len(audio_hashes),
                "unique_audio_sha256": len(audio_hashes),
                "sample_rate_hz": int(spec["sample_rate_hz"]),
                "subtype": spec["wav_subtype"],
                "duration_seconds_min": min(row["duration_seconds"] for row in neutral_rows),
                "duration_seconds_max": max(row["duration_seconds"] for row in neutral_rows),
                "shared_serialization_gain_min": min(serialization_gains),
                "shared_serialization_gain_max": max(serialization_gains),
                "active_sir_absolute_error_db_max": max(active_sir_errors, default=0.0),
            },
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "gpu_inference_started": False,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(output_root / "R3_MINIMAL_CAUSAL_PROBE_MATERIALIZATION_RECEIPT.json", receipt)


def load_e1_spec(path: str | Path = DEFAULT_E1_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    cfg = load_json(spec_path)
    if cfg.get("spec_id") != E1_SPEC_ID:
        raise R3Failure(f"unexpected E1 spec_id: {cfg.get('spec_id')}")
    generation = cfg["case_generation"]
    total = int(generation["strict_silence_rows"]) + int(generation["near_silence_rows"]) + int(
        generation["normal_rows"]
    )
    if total != int(generation["total_rows"]):
        raise R3Failure(f"E1 case-generation count drift: {total}")
    if int(cfg.get("external_test_access", -1)) != 0:
        raise R3Failure("E1 may not access external test")
    if int(cfg.get("dataset_a_audio_access", -1)) != 0 or int(cfg.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("E1 may not access Dataset A")
    return cfg, spec_path, sha256_file(spec_path)


def transform_e1_audio(
    source: np.ndarray,
    case_kind: str,
    target_samples: int,
    gain_db: float,
    near_silence_amplitude: float,
    crop_seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(source, dtype=np.float32).reshape(-1)
    if values.size == 0 or target_samples <= 0 or not np.isfinite(values).all():
        raise R3Failure("invalid E1 transform input")
    crop_start = 0
    if case_kind == "strict_silence":
        output = np.zeros(target_samples, dtype=np.float32)
    elif case_kind == "near_silence":
        signs = np.where(np.arange(target_samples) % 2 == 0, 1.0, -1.0)
        output = (signs * float(near_silence_amplitude)).astype(np.float32)
    elif case_kind == "normal":
        if values.size > target_samples:
            crop_start = int(crop_seed % (values.size - target_samples + 1))
            output = values[crop_start : crop_start + target_samples].copy()
        else:
            output = np.pad(values, (0, target_samples - values.size)).astype(np.float32)
        output *= float(10.0 ** (gain_db / 20.0))
    else:
        raise R3Failure(f"unknown E1 case kind: {case_kind}")
    if output.size != target_samples or not np.isfinite(output).all():
        raise R3Failure("E1 transform output contract drift")
    return output, {
        "case_kind": case_kind,
        "source_samples": int(values.size),
        "target_samples": int(target_samples),
        "crop_start": crop_start,
        "right_zero_padding": max(0, target_samples - values.size) if case_kind == "normal" else 0,
        "gain_db": float(gain_db),
        "input_rms_before_serialization": _rms(output),
        "input_peak_before_serialization": float(np.max(np.abs(output))),
    }


def prepare_e1_cases(spec_path: str | Path = DEFAULT_E1_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_e1_spec(spec_path)
    output_root = resolve(spec["output_root"])
    with WriterLock(output_root, "R3_E1_WRITER.lock"):
        frozen = {
            "main_protocol": verify_hash(
                spec["main_protocol"]["path"], spec["main_protocol"]["sha256"], "R3 main protocol"
            ),
            "causal_core_protocol": verify_hash(
                spec["causal_core_protocol"]["path"],
                spec["causal_core_protocol"]["sha256"],
                "causal-core protocol",
            ),
            "materialization_receipt": verify_hash(
                spec["materialization_receipt"]["path"],
                spec["materialization_receipt"]["sha256"],
                "causal materialization receipt",
            ),
            "neutral_source_manifest": verify_hash(
                spec["neutral_source_manifest"]["path"],
                spec["neutral_source_manifest"]["sha256"],
                "neutral source manifest",
            ),
        }
        source_rows = read_jsonl(spec["neutral_source_manifest"]["path"])
        if len(source_rows) != int(spec["neutral_source_manifest"]["rows"]):
            raise R3Failure("neutral source manifest row-count drift before E1")
        generation = spec["case_generation"]
        seed = int(generation["seed"])
        source_rows.sort(key=lambda row: stable_int(seed, row["neutral_id"]))
        strict_count = int(generation["strict_silence_rows"])
        near_count = int(generation["near_silence_rows"])
        durations = list(map(float, generation["duration_seconds"]))
        gains = list(map(float, generation["input_gain_db"]))
        sample_rate = int(generation["sample_rate_hz"])
        neutral_rows: list[dict[str, Any]] = []
        key_rows: list[dict[str, Any]] = []
        audio_hash_kinds: dict[str, list[str]] = defaultdict(list)
        audio_root = output_root / "input_audio"
        for index, source_row in enumerate(source_rows):
            case_kind = "strict_silence" if index < strict_count else (
                "near_silence" if index < strict_count + near_count else "normal"
            )
            duration = durations[index % len(durations)]
            gain_db = gains[(index // len(durations)) % len(gains)]
            target_samples = int(round(duration * sample_rate))
            source = read_mono_wav(source_row["audio_path"], sample_rate)
            transformed, trace = transform_e1_audio(
                source,
                case_kind,
                target_samples,
                gain_db,
                float(generation["near_silence_pcm16_amplitude"]),
                stable_int(seed, source_row["neutral_id"], duration, gain_db),
            )
            case_payload = f"{spec_sha}\x1f{source_row['neutral_id']}\x1f{index}".encode("utf-8")
            case_id = f"e1_{hashlib.sha256(case_payload).hexdigest()[:24].upper()}"
            audio_path = audio_root / f"{case_id}.wav"
            audio_sha = _write_wav_new(
                audio_path, transformed, sample_rate, str(generation["serialization_subtype"])
            )
            prior_kinds = audio_hash_kinds[audio_sha]
            if prior_kinds and (case_kind == "normal" or "normal" in prior_kinds):
                raise R3Failure(f"duplicate normal E1 audio SHA: {case_id}")
            prior_kinds.append(case_kind)
            serialized = read_mono_wav(audio_path, sample_rate)
            neutral_rows.append(
                {
                    "case_id": case_id,
                    "audio_path": str(audio_path),
                    "audio_sha256": audio_sha,
                    "sample_rate_hz": sample_rate,
                    "samples": int(serialized.size),
                }
            )
            trace["serialized_rms"] = _rms(serialized)
            trace["serialized_peak"] = float(np.max(np.abs(serialized)))
            key_rows.append(
                {
                    "case_id": case_id,
                    "source_neutral_id": source_row["neutral_id"],
                    "source_audio_sha256": source_row["audio_sha256"],
                    "duration_seconds": duration,
                    "gain_db": gain_db,
                    "transform": trace,
                }
            )
        if len(neutral_rows) != int(generation["total_rows"]):
            raise R3Failure("E1 prepared row-count drift")
        manifest_path = output_root / "R3_E1_NEUTRAL_MANIFEST.jsonl"
        key_path = output_root / "R3_E1_CASE_KEY.jsonl"
        manifest_sha = write_jsonl_new(manifest_path, neutral_rows)
        key_sha = write_jsonl_new(key_path, key_rows)
        kind_counts = Counter(row["transform"]["case_kind"] for row in key_rows)
        duration_counts = Counter(str(row["duration_seconds"]) for row in key_rows)
        gain_counts = Counter(str(row["gain_db"]) for row in key_rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_E1_CASE_PREPARATION_RECEIPT",
            "spec_id": spec["spec_id"],
            "spec_sha256": spec_sha,
            "spec_path": str(path),
            "status": "E1_CASES_FROZEN_BEFORE_GPU_NO_A_NO_EXTERNAL_TEST",
            "created_at": utc_now(),
            "frozen_inputs": frozen,
            "neutral_manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(neutral_rows)},
            "case_key": {"path": str(key_path), "sha256": key_sha, "rows": len(key_rows), "join_count": 0},
            "audio": {
                "directory": str(audio_root),
                "files": len(neutral_rows),
                "unique_sha256": len(audio_hash_kinds),
                "duplicate_sha_groups": sum(1 for kinds in audio_hash_kinds.values() if len(kinds) > 1),
                "duplicate_sha_kinds": sorted(
                    {kind for kinds in audio_hash_kinds.values() if len(kinds) > 1 for kind in kinds}
                ),
            },
            "case_kind_counts": dict(sorted(kind_counts.items())),
            "duration_counts": dict(sorted(duration_counts.items())),
            "gain_counts": dict(sorted(gain_counts.items())),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "gpu_inference_started": False,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(output_root / "R3_E1_CASE_PREPARATION_RECEIPT.json", receipt)


def _atomic_npz_new(path: Path, **arrays: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as payload:
            if set(payload.files) != set(arrays):
                raise R3Failure(f"frozen npz field drift: {path}")
            for name, expected in arrays.items():
                if payload[name].shape != expected.shape or not np.array_equal(payload[name], expected):
                    raise R3Failure(f"frozen npz content drift: {path}/{name}")
        return sha256_file(path)
    temporary = path.with_name(f"{path.stem}.partial.{os.getpid()}{path.suffix}")
    with temporary.open("xb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def _validate_track_npz(path: Path, samples: int) -> np.ndarray:
    if not path.is_file():
        raise R3Failure(f"missing E1 track output: {path}")
    with np.load(path, allow_pickle=False) as payload:
        if payload.files != ["tracks"]:
            raise R3Failure(f"E1 track npz field drift: {path}")
        tracks = np.asarray(payload["tracks"], dtype=np.float32)
    if tracks.shape != (2, samples) or not np.isfinite(tracks).all():
        raise R3Failure(f"E1 track output contract drift: {path} {tracks.shape}")
    return tracks


def _load_e1_chain(spec_path: str | Path) -> tuple[dict[str, Any], str, Path, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    spec, _, spec_sha = load_e1_spec(spec_path)
    root = resolve(spec["output_root"])
    preparation_path = root / "R3_E1_CASE_PREPARATION_RECEIPT.json"
    if not preparation_path.is_file():
        raise R3Failure("prepare E1 cases before GPU inference")
    preparation = load_json(preparation_path)
    if preparation.get("spec_sha256") != spec_sha:
        raise R3Failure("E1 preparation/spec hash mismatch")
    manifest_info = preparation["neutral_manifest"]
    key_info = preparation["case_key"]
    verify_hash(manifest_info["path"], manifest_info["sha256"], "E1 neutral manifest")
    verify_hash(key_info["path"], key_info["sha256"], "E1 case key")
    manifest = read_jsonl(manifest_info["path"])
    keys = read_jsonl(key_info["path"])
    if len(manifest) != int(spec["case_generation"]["total_rows"]) or len(keys) != len(manifest):
        raise R3Failure("E1 manifest/key row-count drift")
    key_by_id = {str(row["case_id"]): row for row in keys}
    manifest_ids = [str(row["case_id"]) for row in manifest]
    if len(key_by_id) != len(keys) or set(manifest_ids) != set(key_by_id):
        raise R3Failure("E1 manifest/key ID drift")
    return spec, spec_sha, root, manifest, key_by_id


def _official_tracks(wrapper: Any, audio_path: str | Path, samples: int) -> np.ndarray:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        output = wrapper(str(audio_path))
    if not isinstance(output, list) or len(output) != 2:
        raise R3Failure(f"official ClearVoice separation return drift: {type(output)}")
    tracks = np.stack([np.asarray(value, dtype=np.float32).reshape(-1) for value in output])
    if tracks.shape != (2, samples) or not np.isfinite(tracks).all():
        raise R3Failure(f"official ClearVoice output contract drift: {tracks.shape}/{samples}")
    return tracks


def run_e1_reference(spec_path: str | Path = DEFAULT_E1_SPEC) -> dict[str, Any]:
    import gc
    import time

    import psutil
    import torch

    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    spec, spec_sha, root, manifest, key_by_id = _load_e1_chain(spec_path)
    receipt_path = root / "R3_E1_I1_REFERENCE_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    main = load_json(spec["main_protocol"]["path"])
    output_root = root / "i1_reference"
    output_root.mkdir(parents=True, exist_ok=True)
    with WriterLock(root, "R3_E1_WRITER.lock"):
        started = time.perf_counter()
        load_started = time.perf_counter()
        wrapper, model = load_separator_model(resolve(main["models"]["mossformer"]["runtime"]))
        model_load_seconds = time.perf_counter() - load_started
        torch.cuda.reset_peak_memory_stats()
        process = psutil.Process(os.getpid())
        new_rows = 0
        resumed_rows = 0
        strict_rejects = 0
        trace_rows: list[dict[str, Any]] = []
        for index, row in enumerate(manifest, start=1):
            case_id = str(row["case_id"])
            case_kind = str(key_by_id[case_id]["transform"]["case_kind"])
            output_path = output_root / f"{case_id}.npz"
            if case_kind == "strict_silence":
                if output_path.exists():
                    raise R3Failure(f"strict-silence I1 output must not exist: {output_path}")
                strict_rejects += 1
                trace_rows.append({"case_id": case_id, "decision": "technical_reject_strict_silence"})
            else:
                if output_path.is_file():
                    tracks = _validate_track_npz(output_path, int(row["samples"]))
                    resumed_rows += 1
                else:
                    tracks = _official_tracks(wrapper, row["audio_path"], int(row["samples"]))
                    _atomic_npz_new(output_path, tracks=tracks.astype(np.float32))
                    new_rows += 1
                trace_rows.append(
                    {
                        "case_id": case_id,
                        "decision": "decoded",
                        "track_rms": [_rms(tracks[0]), _rms(tracks[1])],
                        "track_peak": [float(np.max(np.abs(tracks[0]))), float(np.max(np.abs(tracks[1])))],
                        "output_sha256": sha256_file(output_path),
                    }
                )
            if index % 8 == 0 or index == len(manifest):
                print(
                    json.dumps(
                        {"stage": "E1_I1_reference", "done": index, "total": len(manifest), "new": new_rows, "resumed": resumed_rows}
                    ),
                    flush=True,
                )
        trace_path = root / "R3_E1_I1_REFERENCE_TRACE.jsonl"
        trace_sha = write_jsonl_new(trace_path, trace_rows)
        del model, wrapper
        gc.collect()
        torch.cuda.empty_cache()
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_E1_I1_REFERENCE_RECEIPT",
            "spec_id": spec["spec_id"],
            "spec_sha256": spec_sha,
            "status": "I1_OFFICIAL_FILE_MODE_REFERENCE_COMPLETE",
            "created_at": utc_now(),
            "reference_id": spec["reference"]["id"],
            "rows": len(manifest),
            "decoded_rows": len(manifest) - strict_rejects,
            "strict_silence_technical_rejects": strict_rejects,
            "new_rows_this_run": new_rows,
            "resumed_rows_this_run": resumed_rows,
            "output_directory": str(output_root),
            "trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(trace_rows)},
            "model": {
                "checkpoint": verify_hash(
                    main["models"]["mossformer"]["checkpoint"],
                    main["models"]["mossformer"]["checkpoint_sha256"],
                    "MossFormer checkpoint",
                ),
                "model_load_seconds": model_load_seconds,
            },
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": process.memory_info().rss / 1048576.0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(receipt_path, receipt)


def _merge_count_maps(target: Counter[int], values: dict[str, Any]) -> None:
    for key, value in values.items():
        target[int(key)] += int(value)


def load_e1_execution_amendment(
    path: str | Path = DEFAULT_E1_EXECUTION_AMENDMENT,
) -> tuple[dict[str, Any], Path, str]:
    amendment_path = resolve(path)
    cfg = load_json(amendment_path)
    amendment_id = cfg.get("amendment_id")
    if amendment_id not in {
        E1_EXECUTION_AMENDMENT_ID,
        E1_EXECUTION_AMENDMENT_V2_ID,
        E1_EXECUTION_AMENDMENT_V3_ID,
    }:
        raise R3Failure(f"unexpected E1 execution amendment_id: {cfg.get('amendment_id')}")
    verify_hash(
        cfg["parent_e1_spec"]["path"], cfg["parent_e1_spec"]["sha256"], "E1 parent spec for throughput amendment"
    )
    change = cfg["execution_only_changes"]
    expected = (
        (16, [16, 8, 4, 2, 1])
        if amendment_id == E1_EXECUTION_AMENDMENT_ID
        else (32, [32, 16, 8, 4, 2, 1])
    )
    if amendment_id == E1_EXECUTION_AMENDMENT_ID:
        verify_hash(
            cfg["batch64_preflight_receipt"]["path"],
            cfg["batch64_preflight_receipt"]["sha256"],
            "batch64 throughput preflight receipt",
        )
    elif amendment_id == E1_EXECUTION_AMENDMENT_V2_ID:
        verify_hash(
            cfg["parent_execution_amendment"]["path"],
            cfg["parent_execution_amendment"]["sha256"],
            "parent E1 throughput amendment",
        )
        verify_hash(
            cfg["batch_switch_receipt"]["path"],
            cfg["batch_switch_receipt"]["sha256"],
            "batch16-to-batch32 switch receipt",
        )
    else:
        verify_hash(
            cfg["parent_execution_amendment"]["path"],
            cfg["parent_execution_amendment"]["sha256"],
            "parent E1 throughput amendment v2",
        )
        verify_hash(
            cfg["effective_oom_recovery_receipt"]["path"],
            cfg["effective_oom_recovery_receipt"]["sha256"],
            "batch32 WDDM effective-OOM recovery receipt",
        )
    if int(change["primary_preferred_batch"]) != expected[0] or list(map(int, change["primary_oom_batch_ladder"])) != expected[1]:
        raise R3Failure("unexpected E1 throughput-only batch amendment")
    if amendment_id == E1_EXECUTION_AMENDMENT_V3_ID:
        policy = change.get("length_aware_batch_policy", {})
        if policy.get("task_length_batch_caps") != {"32000": 32, "56000": 16}:
            raise R3Failure("unexpected E1 WDDM task-length batch caps")
        if list(map(int, policy.get("cuda_oom_batch_ladder", []))) != expected[1]:
            raise R3Failure("unexpected E1 WDDM CUDA OOM ladder")
        if not bool(policy.get("require_registered_task_length")):
            raise R3Failure("E1 WDDM policy must fail closed on unknown task lengths")
    return cfg, amendment_path, sha256_file(amendment_path)


def run_e1_i3(
    spec_path: str | Path = DEFAULT_E1_SPEC,
    execution_amendment_path: str | Path = DEFAULT_E1_EXECUTION_AMENDMENT,
) -> dict[str, Any]:
    import gc
    import time

    import psutil
    import torch

    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    from .multitrack_semantic_r3_gate_audit import decode_i3_batched, i3_effective_batch_limit

    spec, spec_sha, root, manifest, key_by_id = _load_e1_chain(spec_path)
    amendment, amendment_path, amendment_sha = load_e1_execution_amendment(execution_amendment_path)
    if amendment["parent_e1_spec"]["sha256"] != spec_sha:
        raise R3Failure("E1 execution amendment/loaded spec mismatch")
    reference_receipt = root / "R3_E1_I1_REFERENCE_RECEIPT.json"
    if not reference_receipt.is_file() or load_json(reference_receipt).get("status") != "I1_OFFICIAL_FILE_MODE_REFERENCE_COMPLETE":
        raise R3Failure("complete I1 reference before I3")
    receipt_path = root / "R3_E1_I3_CANDIDATE_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    main = load_json(spec["main_protocol"]["path"])
    primary_root = root / "i3_primary"
    primary_root.mkdir(parents=True, exist_ok=True)
    non_strict = [
        row for row in manifest if key_by_id[str(row["case_id"])]["transform"]["case_kind"] != "strict_silence"
    ]
    with WriterLock(root, "R3_E1_WRITER.lock"):
        started = time.perf_counter()
        load_started = time.perf_counter()
        wrapper, model = load_separator_model(resolve(main["models"]["mossformer"]["runtime"]))
        model_load_seconds = time.perf_counter() - load_started
        torch.cuda.reset_peak_memory_stats()
        process = psutil.Process(os.getpid())
        new_rows = 0
        resumed_rows = 0
        batch_usage: Counter[int] = Counter()
        oom_events: Counter[int] = Counter()
        clip_fraction_max = 0.0
        primary_batch = int(amendment["execution_only_changes"]["primary_preferred_batch"])
        shard_size = int(amendment["execution_only_changes"]["source_rows_per_checkpoint_shard"])
        execution_policy = amendment["execution_only_changes"].get("length_aware_batch_policy")
        effective_oom_preemptions: Counter[str] = Counter()
        for offset in range(0, len(non_strict), shard_size):
            current = non_strict[offset : offset + shard_size]
            missing = [row for row in current if not (primary_root / f"{row['case_id']}.npz").is_file()]
            for row in current:
                path = primary_root / f"{row['case_id']}.npz"
                if path.is_file():
                    _validate_track_npz(path, int(row["samples"]))
                    resumed_rows += 1
            if missing:
                audios = [read_mono_wav(row["audio_path"], int(row["sample_rate_hz"])) for row in missing]
                outputs, qa = decode_i3_batched(
                    model,
                    torch,
                    audios,
                    main,
                    primary_batch,
                    execution_policy,
                )
                if len(outputs) != len(missing):
                    raise R3Failure("I3 primary output row-count drift")
                for row, tracks in zip(missing, outputs, strict=True):
                    _atomic_npz_new(primary_root / f"{row['case_id']}.npz", tracks=tracks.astype(np.float32))
                    new_rows += 1
                _merge_count_maps(batch_usage, qa["batch_usage"])
                _merge_count_maps(oom_events, qa.get("oom_events", {}))
                for length, detail in qa.get("length_batch_execution", {}).items():
                    if detail.get("preemptive_effective_oom_cap_applied"):
                        signature = (
                            f"samples={length}:preferred={detail['requested_preferred_batch']}"
                            f"->effective={detail['effective_max_batch']}"
                        )
                        effective_oom_preemptions[signature] += 1
                clip_fraction_max = max(clip_fraction_max, float(qa["unpostscaled_clip_fraction_max"]))
            done = min(offset + len(current), len(non_strict))
            print(
                json.dumps(
                    {"stage": "E1_I3_primary", "done": done, "total": len(non_strict), "new": new_rows, "resumed": resumed_rows, "batch_usage": dict(sorted(batch_usage.items()))},
                ),
                flush=True,
            )

        seed = int(spec["case_generation"]["seed"])
        composition_count = int(spec["accelerated_candidate"]["composition_subset_rows"])
        composition_rows = [
            row
            for row in non_strict
            if key_by_id[str(row["case_id"])]["transform"]["case_kind"] == "normal"
            and float(key_by_id[str(row["case_id"])]["duration_seconds"]) == 2.0
        ]
        composition_rows.sort(key=lambda row: stable_int(seed, "composition", row["case_id"]))
        composition_rows = composition_rows[:composition_count]
        if len(composition_rows) != composition_count:
            raise R3Failure(f"insufficient same-duration composition rows: {len(composition_rows)}")
        composition_manifest = root / "R3_E1_COMPOSITION_SUBSET.jsonl"
        composition_sha = write_jsonl_new(
            composition_manifest,
            [{"case_id": row["case_id"], "samples": row["samples"]} for row in composition_rows],
        )
        composition_receipts: dict[str, Any] = {}
        composition_audios = [read_mono_wav(row["audio_path"], int(row["sample_rate_hz"])) for row in composition_rows]
        for preferred_batch in map(int, spec["accelerated_candidate"]["composition_batch_sizes"]):
            batch_root = root / f"i3_composition_b{preferred_batch}"
            batch_root.mkdir(parents=True, exist_ok=True)
            expected_paths = [batch_root / f"{row['case_id']}.npz" for row in composition_rows]
            if all(path.is_file() for path in expected_paths):
                for row, output_path in zip(composition_rows, expected_paths, strict=True):
                    _validate_track_npz(output_path, int(row["samples"]))
                composition_receipts[str(preferred_batch)] = {
                    "resumed": True,
                    "runtime_qa_reconstructed": False,
                    "batch_usage": {},
                    "oom_events": {},
                    "registered_task_samples": 56000,
                    "requested_preferred_batch": preferred_batch,
                    "registered_effective_max_batch": i3_effective_batch_limit(
                        56000, preferred_batch, execution_policy
                    ),
                }
                continue
            outputs, qa = decode_i3_batched(
                model,
                torch,
                composition_audios,
                main,
                preferred_batch,
                execution_policy,
            )
            for row, tracks in zip(composition_rows, outputs, strict=True):
                output_path = batch_root / f"{row['case_id']}.npz"
                if output_path.is_file():
                    existing = _validate_track_npz(output_path, int(row["samples"]))
                    if not np.array_equal(existing, tracks.astype(np.float32)):
                        raise R3Failure(f"composition resume drift: b{preferred_batch}/{row['case_id']}")
                else:
                    _atomic_npz_new(output_path, tracks=tracks.astype(np.float32))
            _merge_count_maps(batch_usage, qa["batch_usage"])
            _merge_count_maps(oom_events, qa.get("oom_events", {}))
            for length, detail in qa.get("length_batch_execution", {}).items():
                if detail.get("preemptive_effective_oom_cap_applied"):
                    signature = (
                        f"samples={length}:preferred={detail['requested_preferred_batch']}"
                        f"->effective={detail['effective_max_batch']}"
                    )
                    effective_oom_preemptions[signature] += 1
            clip_fraction_max = max(clip_fraction_max, float(qa["unpostscaled_clip_fraction_max"]))
            composition_receipts[str(preferred_batch)] = {
                "resumed": False,
                "batch_usage": qa["batch_usage"],
                "oom_events": qa.get("oom_events", {}),
                "length_batch_execution": qa.get("length_batch_execution", {}),
            }
            print(
                json.dumps({"stage": "E1_I3_composition", "preferred_batch": preferred_batch, "qa": qa}),
                flush=True,
            )
        del model, wrapper
        gc.collect()
        torch.cuda.empty_cache()
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_E1_I3_CANDIDATE_RECEIPT",
            "spec_id": spec["spec_id"],
            "spec_sha256": spec_sha,
            "status": "I3_BATCHED_CANDIDATE_COMPLETE_PENDING_EQUIVALENCE",
            "created_at": utc_now(),
            "candidate_id": spec["accelerated_candidate"]["id"],
            "throughput_execution_amendment": {
                "path": str(amendment_path),
                "sha256": amendment_sha,
                "primary_preferred_batch": primary_batch,
                "length_aware_batch_policy": execution_policy,
                "lineage_receipt": amendment.get(
                    "effective_oom_recovery_receipt",
                    amendment.get("batch_switch_receipt", amendment.get("batch64_preflight_receipt")),
                ),
            },
            "primary_rows": len(non_strict),
            "new_primary_rows_this_run": new_rows,
            "resumed_primary_rows_this_run": resumed_rows,
            "primary_output_directory": str(primary_root),
            "composition_subset": {
                "path": str(composition_manifest),
                "sha256": composition_sha,
                "rows": len(composition_rows),
                "preferred_batches": composition_receipts,
            },
            "aggregate_batch_usage": {str(key): value for key, value in sorted(batch_usage.items())},
            "aggregate_oom_events": {str(key): value for key, value in sorted(oom_events.items())},
            "aggregate_preempted_effective_oom_events": dict(sorted(effective_oom_preemptions.items())),
            "unpostscaled_clip_fraction_max_audit_only": clip_fraction_max,
            "unpostscaled_clip_triggered_rejects": 0,
            "model_load_seconds": model_load_seconds,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": process.memory_info().rss / 1048576.0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "decode_i3_runner_sha256": sha256_file(REPO_ROOT / "src" / "multitrack_semantic_r3_gate_audit.py"),
            "git": git_state(),
        }
        return write_receipt_once(receipt_path, receipt)


def _track_pair_metrics(reference: np.ndarray, candidate: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    from .multitrack_semantic_r3_gate_audit import align_two_tracks, waveform_cosine

    aligned, permutation, alignment_cosine = align_two_tracks(reference, candidate)
    cosine = [waveform_cosine(reference[index], aligned[index]) for index in range(2)]
    rms_relative_error = []
    maximum_absolute_error = []
    for index in range(2):
        reference_rms = _rms(reference[index])
        candidate_rms = _rms(aligned[index])
        rms_relative_error.append(abs(candidate_rms - reference_rms) / max(reference_rms, 1e-12))
        maximum_absolute_error.append(float(np.max(np.abs(aligned[index] - reference[index]))))
    return (
        {
            "permutation": list(permutation),
            "alignment_cosine": alignment_cosine,
            "waveform_cosine": cosine,
            "rms_relative_error": rms_relative_error,
            "maximum_absolute_error": maximum_absolute_error,
        },
        aligned,
    )


def compare_e1_waveforms(spec_path: str | Path = DEFAULT_E1_SPEC) -> dict[str, Any]:
    spec, spec_sha, root, manifest, key_by_id = _load_e1_chain(spec_path)
    reference_receipt = load_json(root / "R3_E1_I1_REFERENCE_RECEIPT.json")
    candidate_receipt = load_json(root / "R3_E1_I3_CANDIDATE_RECEIPT.json")
    if reference_receipt.get("status") != "I1_OFFICIAL_FILE_MODE_REFERENCE_COMPLETE":
        raise R3Failure("I1 reference is incomplete")
    if candidate_receipt.get("status") != "I3_BATCHED_CANDIDATE_COMPLETE_PENDING_EQUIVALENCE":
        raise R3Failure("I3 candidate is incomplete")
    receipt_path = root / "R3_E1_WAVEFORM_EQUIVALENCE_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    with WriterLock(root, "R3_E1_WRITER.lock"):
        comparison_rows: list[dict[str, Any]] = []
        min_cosine = 1.0
        max_rms_error = 0.0
        max_abs_error = 0.0
        technical_match = True
        for row in manifest:
            case_id = str(row["case_id"])
            kind = str(key_by_id[case_id]["transform"]["case_kind"])
            if kind == "strict_silence":
                reference_exists = (root / "i1_reference" / f"{case_id}.npz").exists()
                candidate_exists = (root / "i3_primary" / f"{case_id}.npz").exists()
                matched = not reference_exists and not candidate_exists
                technical_match = technical_match and matched
                comparison_rows.append({"case_id": case_id, "case_kind": kind, "technical_reject_match": matched})
                continue
            reference = _validate_track_npz(root / "i1_reference" / f"{case_id}.npz", int(row["samples"]))
            candidate = _validate_track_npz(root / "i3_primary" / f"{case_id}.npz", int(row["samples"]))
            metrics, _ = _track_pair_metrics(reference, candidate)
            min_cosine = min(min_cosine, *metrics["waveform_cosine"])
            max_rms_error = max(max_rms_error, *metrics["rms_relative_error"])
            max_abs_error = max(max_abs_error, *metrics["maximum_absolute_error"])
            comparison_rows.append({"case_id": case_id, "case_kind": kind, **metrics})

        composition_rows = read_jsonl(candidate_receipt["composition_subset"]["path"])
        composition_summary: dict[str, Any] = {}
        composition_min_cosine = 1.0
        composition_max_rms_error = 0.0
        composition_max_abs_error = 0.0
        for preferred_batch in map(int, spec["accelerated_candidate"]["composition_batch_sizes"]):
            per_batch_min_cosine = 1.0
            per_batch_max_rms = 0.0
            per_batch_max_abs = 0.0
            for row in composition_rows:
                case_id = str(row["case_id"])
                primary = _validate_track_npz(root / "i3_primary" / f"{case_id}.npz", int(row["samples"]))
                composed = _validate_track_npz(
                    root / f"i3_composition_b{preferred_batch}" / f"{case_id}.npz", int(row["samples"])
                )
                metrics, _ = _track_pair_metrics(primary, composed)
                per_batch_min_cosine = min(per_batch_min_cosine, *metrics["waveform_cosine"])
                per_batch_max_rms = max(per_batch_max_rms, *metrics["rms_relative_error"])
                per_batch_max_abs = max(per_batch_max_abs, *metrics["maximum_absolute_error"])
            composition_summary[str(preferred_batch)] = {
                "waveform_cosine_min": per_batch_min_cosine,
                "rms_relative_error_max": per_batch_max_rms,
                "maximum_absolute_error_max": per_batch_max_abs,
            }
            composition_min_cosine = min(composition_min_cosine, per_batch_min_cosine)
            composition_max_rms_error = max(composition_max_rms_error, per_batch_max_rms)
            composition_max_abs_error = max(composition_max_abs_error, per_batch_max_abs)

        gates = spec["hard_gates"]
        checks = {
            "technical_decision_exact_match": technical_match,
            "waveform_cosine": min_cosine >= float(gates["waveform_cosine_min"]),
            "postscaled_rms_relative_error": max_rms_error <= float(gates["postscaled_rms_relative_error_max"]),
            "maximum_absolute_error": max_abs_error <= float(gates["maximum_absolute_error_max"]),
            "batch_composition_waveform_cosine": composition_min_cosine >= float(gates["waveform_cosine_min"]),
            "batch_composition_rms_relative_error": composition_max_rms_error
            <= float(gates["postscaled_rms_relative_error_max"]),
            "batch_composition_maximum_absolute_error": composition_max_abs_error
            <= float(gates["maximum_absolute_error_max"]),
            "unpostscaled_clip_never_rejected": int(candidate_receipt["unpostscaled_clip_triggered_rejects"]) == 0,
        }
        passed = all(checks.values())
        comparison_path = root / "R3_E1_WAVEFORM_EQUIVALENCE_ROWS.jsonl"
        comparison_sha = write_jsonl_new(comparison_path, comparison_rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_E1_WAVEFORM_EQUIVALENCE_RECEIPT",
            "spec_id": spec["spec_id"],
            "spec_sha256": spec_sha,
            "status": "E1_WAVEFORM_EQUIVALENCE_GO_PENDING_EMBEDDINGS" if passed else "E1_I3_ACCELERATION_NO_GO_FALLBACK_I1",
            "created_at": utc_now(),
            "rows": len(manifest),
            "decoded_rows": len(manifest) - int(spec["case_generation"]["strict_silence_rows"]),
            "metrics": {
                "waveform_cosine_min": min_cosine,
                "postscaled_rms_relative_error_max": max_rms_error,
                "maximum_absolute_error_max": max_abs_error,
                "composition_waveform_cosine_min": composition_min_cosine,
                "composition_rms_relative_error_max": composition_max_rms_error,
                "composition_maximum_absolute_error_max": composition_max_abs_error,
            },
            "composition_by_preferred_batch": composition_summary,
            "gate_checks": checks,
            "passed": passed,
            "comparison_rows": {"path": str(comparison_path), "sha256": comparison_sha, "rows": len(comparison_rows)},
            "unpostscaled_clip_fraction_max_audit_only": candidate_receipt[
                "unpostscaled_clip_fraction_max_audit_only"
            ],
            "acceleration_failure_action": None if passed else spec["failure_actions"]["I3_any_gate_failure"],
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        result = write_receipt_once(receipt_path, receipt)
        if not passed:
            failure = {
                **receipt,
                "artifact_type": "R3_BATCH_ACCELERATION_NO_GO_RECEIPT",
                "status": "I3_NO_GO_I1_BATCH1_CERTIFIED_FALLBACK_REQUIRED",
            }
            main = load_json(spec["main_protocol"]["path"])
            write_receipt_once(
                resolve(main["output_root"]) / "R3_BATCH_ACCELERATION_NO_GO_RECEIPT.json", failure
            )
        return result


def status(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    cfg, path, cfg_sha = load_protocol(protocol_path)
    output_root = resolve(cfg["output_root"])
    names = (
        "R3_MINIMAL_CAUSAL_CORE_FREEZE_RECEIPT.json",
        "R3_MINIMAL_CAUSAL_PROBE_SELECTION_KEY.jsonl",
        "R3_MINIMAL_CAUSAL_PROBE_MATERIALIZATION_RECEIPT.json",
        "R3_MINIMAL_CAUSAL_PROBE_NEUTRAL_MANIFEST.jsonl",
        "R3_MINIMAL_CAUSAL_PROBE_ROLE_KEY.jsonl",
        "R3_INTERFACE_EQUIVALENCE_RECEIPT.json",
        "R3_MINIMAL_CAUSAL_CORE_RECEIPT.json",
    )
    return {
        "protocol": str(path),
        "protocol_sha256": cfg_sha,
        "output_root": str(output_root),
        "artifacts": {
            name: {
                "exists": (output_root / name).is_file(),
                "sha256": sha256_file(output_root / name) if (output_root / name).is_file() else None,
            }
            for name in names
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Freeze and run the XH-202615 R3 minimal causal core")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--materialization-spec", type=Path, default=DEFAULT_MATERIALIZATION_SPEC)
    parser.add_argument("--e1-spec", type=Path, default=DEFAULT_E1_SPEC)
    parser.add_argument("--e1-execution", type=Path, default=DEFAULT_E1_EXECUTION_AMENDMENT)
    parser.add_argument(
        "command",
        choices=(
            "freeze-probe",
            "materialize-probe",
            "prepare-e1",
            "e1-reference",
            "e1-i3",
            "e1-compare-waveform",
            "run-e1-waveform",
            "status",
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "freeze-probe":
        result = freeze_causal_probe(args.protocol)
    elif args.command == "materialize-probe":
        result = materialize_probe(args.materialization_spec)
    elif args.command == "prepare-e1":
        result = prepare_e1_cases(args.e1_spec)
    elif args.command == "e1-reference":
        result = run_e1_reference(args.e1_spec)
    elif args.command == "e1-i3":
        result = run_e1_i3(args.e1_spec, args.e1_execution)
    elif args.command == "e1-compare-waveform":
        result = compare_e1_waveforms(args.e1_spec)
    elif args.command == "run-e1-waveform":
        run_e1_reference(args.e1_spec)
        run_e1_i3(args.e1_spec, args.e1_execution)
        result = compare_e1_waveforms(args.e1_spec)
    else:
        result = status(args.protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
