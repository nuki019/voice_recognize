from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "multitrack_semantic_r3_gate_audit_protocol.json"
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


class R3Failure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (REPO_ROOT / value).resolve()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(resolve(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in resolve(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with resolve(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stable_int(*parts: Any) -> int:
    value = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big", signed=False)


def _atomic_write_new(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise R3Failure(f"frozen artifact drift: {path}")
        return sha256_bytes(payload)
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_bytes(payload)


def write_json_new(path: str | Path, value: Any) -> str:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _atomic_write_new(resolve(path), payload)


def write_jsonl_new(path: str | Path, rows: Iterable[dict[str, Any]]) -> str:
    payload = b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )
    return _atomic_write_new(resolve(path), payload)


def write_receipt_once(path: str | Path, receipt: dict[str, Any]) -> dict[str, Any]:
    target = resolve(path)
    if target.exists():
        prior = load_json(target)
        for key in ("schema_version", "artifact_type", "protocol_id", "protocol_sha256"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing receipt drift for {key}: {target}")
        return prior
    write_json_new(target, receipt)
    return receipt


def verify_hash(path: str | Path, expected: str, label: str) -> dict[str, Any]:
    target = resolve(path)
    if not target.is_file():
        raise R3Failure(f"missing {label}: {target}")
    actual = sha256_file(target)
    if actual != str(expected).upper():
        raise R3Failure(f"{label} hash drift: expected {expected}, got {actual}: {target}")
    return {"path": str(target), "sha256": actual, "bytes": target.stat().st_size}


def git_state() -> dict[str, Any]:
    def command(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, check=True, text=True, capture_output=True, encoding="utf-8"
        ).stdout.strip()

    status = command("status", "--short")
    return {
        "commit": command("rev-parse", "HEAD"),
        "branch": command("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": sha256_bytes(status.encode("utf-8")),
        "diff_stat": command("diff", "--stat"),
    }


class WriterLock(AbstractContextManager["WriterLock"]):
    def __init__(self, root: Path, name: str) -> None:
        self.path = root / name

    def __enter__(self) -> "WriterLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"pid": os.getpid(), "created_at": utc_now(), "cwd": str(Path.cwd()), "host": os.environ.get("COMPUTERNAME", "")},
            ensure_ascii=False,
            indent=2,
        )
        try:
            with self.path.open("x", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        except FileExistsError as error:
            raise R3Failure(f"active or stale R3 writer lock requires audit: {self.path}") from error
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.path.is_file():
            self.path.unlink()


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> tuple[dict[str, Any], Path, str]:
    protocol_path = resolve(path)
    cfg = load_json(protocol_path)
    if cfg.get("protocol_id") != "XH-202615-MULTITRACK-R3-GATE-AUDIT-20260821":
        raise R3Failure("unexpected R3 protocol_id")
    expected_domains = [
        "input_pcm",
        "normalized_input",
        "model_output_unpostscaled",
        "official_postscaled_output",
        "serialization_limited_output",
    ]
    if cfg.get("signal_domains") != expected_domains:
        raise R3Failure("R3 signal-domain registry drift")
    candidates = [row.get("id") for row in cfg.get("a_candidates", [])]
    if candidates != ["R3a_interface_control", "R3b_gate_aware_external_frozen"]:
        raise R3Failure(f"R3 A candidate set drift: {candidates}")
    if any(row.get("text_downstream") != "D0_p2_text_frozen" for row in cfg["a_candidates"]):
        raise R3Failure("both R3 A candidates must share D0_p2_text_frozen")
    return cfg, protocol_path, sha256_file(protocol_path)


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


def file_tree_manifest_sha256(root: str | Path) -> tuple[int, str]:
    directory = resolve(root)
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".git" in path.parts:
            continue
        rows.append(
            {
                "relative_path": path.relative_to(directory).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = json.dumps(rows, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return len(rows), sha256_bytes(payload)


def historical_exclusions(cfg: dict[str, Any]) -> tuple[set[str], list[dict[str, Any]]]:
    excluded: set[str] = set()
    evidence: list[dict[str, Any]] = []
    for source in cfg["historical_exclusion_sources"]:
        verified = verify_hash(source["path"], source["sha256"], source["scope"])
        row = {**source, **verified}
        speakers: list[str] = []
        if source.get("speaker_fields"):
            payload = load_json(source["path"])
            for field in source["speaker_fields"]:
                values = list(map(str, payload.get(field, [])))
                speakers.extend(values)
            overlap = excluded.intersection(speakers)
            if overlap:
                raise R3Failure(f"historical AISHELL-1 speaker overlap not declared: {sorted(overlap)[:5]}")
            excluded.update(speakers)
            row["excluded_speaker_count"] = len(speakers)
            row["excluded_speakers_sha256"] = sha256_bytes("\n".join(sorted(speakers)).encode("utf-8"))
        evidence.append(row)
    return excluded, evidence


def _p2_subconfig(r2: dict[str, Any]) -> dict[str, Any]:
    prompts = r2["prompts"]
    return {
        "schema_version": 1,
        "freeze_id": "D0_p2_text_frozen",
        "parent_candidate": "P2_answer_scaffold_binary_or",
        "lineage": "a2 target ASR and later only; R2 acoustic masks and caches are excluded",
        "models": {key: r2["models"][key] for key in ("firered", "sensevoice", "paraformer", "qwen")},
        "text_routing": r2["text_routing"],
        "prompts": {
            key: prompts[key]
            for key in (
                "overlap_system",
                "overlap_user_template",
                "binary_system",
                "binary_scaffold_user_template",
                "final_system",
                "final_user_template",
            )
        },
        "binary_style": "scaffold",
        "single_hypothesis_only": False,
        "fixed_final_selector": False,
        "final_output_contract": "copy one existing ASR candidate byte-for-byte or emit empty",
        "generated_answer_text_submittable": False,
    }


def run_audit(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    cfg, cfg_path, cfg_sha = load_protocol(protocol_path)
    root = resolve(cfg["output_root"])
    with WriterLock(root, cfg["execution"]["writer_lock"]):
        verified: dict[str, Any] = {}
        verified["design"] = verify_hash(cfg["design"]["path"], cfg["design"]["sha256"], "R3 design")
        parent = cfg["parent_r2"]
        verified["r2_protocol"] = verify_hash(parent["protocol_path"], parent["protocol_sha256"], "R2 protocol")
        verified["r2_completion"] = verify_hash(
            parent["completion_receipt"], parent["completion_receipt_sha256"], "R2 completion receipt"
        )
        verified["r2_wake_bank"] = verify_hash(
            parent["wake_bank_receipt"], parent["wake_bank_receipt_sha256"], "R2 wake bank receipt"
        )
        verified["r2_total_evaluation"] = verify_hash(
            parent["total_evaluation_receipt"], parent["total_evaluation_receipt_sha256"], "R2 total evaluation"
        )
        verified["protected_files"] = {
            path: verify_hash(path, expected, f"protected file {path}")
            for path, expected in cfg["protected_files"].items()
        }
        contract = cfg["clearvoice_contract"]
        verified["clearvoice"] = {
            key: verify_hash(contract[key], contract[key.replace("_path", "_sha256")], f"ClearVoice {key}")
            for key in ("dataloader_path", "networks_path", "decode_path", "decode_batch_path", "inference_yaml_path")
        }
        models = cfg["models"]
        verified["models"] = {
            "mossformer": verify_hash(
                models["mossformer"]["checkpoint"], models["mossformer"]["checkpoint_sha256"], "MossFormer checkpoint"
            ),
            "campp": verify_hash(models["campp"]["checkpoint"], models["campp"]["checkpoint_sha256"], "CAM++ checkpoint"),
            "eres2netv2": verify_hash(
                models["eres2netv2"]["checkpoint"], models["eres2netv2"]["checkpoint_sha256"], "ERes2NetV2 checkpoint"
            ),
            "qwen": verify_hash(
                Path(models["qwen"]["model_dir"]) / models["qwen"]["weight_file"],
                models["qwen"]["weight_sha256"],
                "Qwen weight",
            ),
        }
        firered = models["firered"]
        reconciliation_file = verify_hash(
            firered["source_reconciliation"], firered["source_reconciliation_sha256"], "FireRed source reconciliation"
        )
        model_info_file = verify_hash(
            firered["model_info_receipt"], firered["model_info_receipt_sha256"], "FireRed model-info receipt"
        )
        reconciliation = load_json(firered["source_reconciliation"])
        model_info = load_json(firered["model_info_receipt"])
        code_count, code_tree_sha = file_tree_manifest_sha256(firered["code_root"])
        code_observed = _git_commit_if_available(firered["code_root"])
        model_observed = _git_commit_if_available(firered["model_root"])
        if code_tree_sha != firered["code_tree_manifest_sha256"]:
            raise R3Failure(f"FireRed code-tree drift: {code_tree_sha}")
        if code_observed is not None and code_observed != firered["code_commit"]:
            raise R3Failure(f"FireRed code commit drift: {code_observed}")
        if model_observed != firered["model_commit"]:
            raise R3Failure(f"FireRed model commit drift: {model_observed}")
        if reconciliation["official_sources"]["code"]["expected_commit"] != firered["code_commit"]:
            raise R3Failure("FireRed reconciliation expected code commit drift")
        if model_info.get("official_code_commit_expected") != firered["code_commit"]:
            raise R3Failure("FireRed model-info expected code commit drift")
        if model_info.get("model_manifest_sha256") != firered["model_manifest_sha256"]:
            raise R3Failure("FireRed model manifest drift")
        verified["firered_provenance"] = {
            "code_commit_expected": firered["code_commit"],
            "code_commit_observed": code_observed,
            "code_git_metadata_present": code_observed is not None,
            "code_file_count": code_count,
            "code_tree_manifest_sha256": code_tree_sha,
            "model_commit_observed": model_observed,
            "model_manifest_sha256": firered["model_manifest_sha256"],
            "source_reconciliation": reconciliation_file,
            "model_info_receipt": model_info_file,
        }
        excluded, exclusion_evidence = historical_exclusions(cfg)
        if len(excluded) != 156:
            raise R3Failure(f"expected 156 historical AISHELL-1 speakers, got {len(excluded)}")

        gate_registry = {
            "schema_version": 1,
            "artifact_type": "R3_GATE_REGISTRY",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "signal_domains": cfg["signal_domains"],
            "gates": cfg["gate_registry"],
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
        }
        gate_sha = write_json_new(root / "R3_GATE_REGISTRY.json", gate_registry)

        r2 = load_json(parent["protocol_path"])
        p2 = _p2_subconfig(r2)
        p2_sha = write_json_new(root / "R3_P2_TEXT_SUBCONFIG.json", p2)
        p2_receipt = {
            "schema_version": 1,
            "artifact_type": "R3_P2_TEXT_SUBCONFIG_FREEZE_RECEIPT",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "status": "P2_TEXT_DOWNSTREAM_FROZEN_SHARED_BY_R3A_R3B",
            "created_at": utc_now(),
            "subconfig": {"path": str(root / "R3_P2_TEXT_SUBCONFIG.json"), "sha256": p2_sha},
            "parent_r2_protocol_sha256": parent["protocol_sha256"],
            "r2_runner_sha256": sha256_file(REPO_ROOT / "src" / "multitrack_semantic_r2.py"),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
        }
        write_receipt_once(root / "R3_P2_TEXT_SUBCONFIG_FREEZE_RECEIPT.json", p2_receipt)

        ledger = {
            "schema_version": 1,
            "artifact_type": "R3_GLOBAL_HISTORY_EXCLUSION_LEDGER",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "status": "HISTORICAL_SOURCES_VERIFIED",
            "sources": exclusion_evidence,
            "aishell1_excluded_speaker_count": len(excluded),
            "aishell1_excluded_speakers": sorted(excluded),
            "aishell1_excluded_speakers_sha256": sha256_bytes("\n".join(sorted(excluded)).encode("utf-8")),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
        }
        ledger_sha = write_json_new(root / "R3_GLOBAL_HISTORY_EXCLUSION_LEDGER.json", ledger)

        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_READ_ONLY_AUDIT_RECEIPT",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "status": "E0_READ_ONLY_AUDIT_COMPLETE_NO_A_ACCESS",
            "created_at": utc_now(),
            "verified": verified,
            "gate_registry": {"path": str(root / "R3_GATE_REGISTRY.json"), "sha256": gate_sha},
            "history_ledger": {"path": str(root / "R3_GLOBAL_HISTORY_EXCLUSION_LEDGER.json"), "sha256": ledger_sha},
            "p2_text_subconfig": {"path": str(root / "R3_P2_TEXT_SUBCONFIG.json"), "sha256": p2_sha},
            "clearvoice_contract_finding": {
                "datareader_scalar_restored_for_separation_list": False,
                "official_signal_domain": "official_postscaled_output",
                "raw_clip_gate_action": "audit_only_never_reject",
            },
            "git": git_state(),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
        }
        return write_receipt_once(root / "R3_READ_ONLY_AUDIT_RECEIPT.json", receipt)


def _transcripts(cfg: dict[str, Any]) -> dict[str, str]:
    source = cfg["external_source"]
    path = resolve(source["extract_root"]) / source["transcript_relative_path"]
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
    source = cfg["external_source"]
    path = resolve(source["extract_root"]) / source["speaker_info_relative_path"]
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            result[f"S{int(parts[0]):04d}"] = parts[1].upper()
    return result


def _wav_duration(path: Path) -> tuple[float, int, int]:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
    return frames / sample_rate, sample_rate, channels


def scan_external_pool(cfg: dict[str, Any], excluded: set[str]) -> dict[str, list[dict[str, Any]]]:
    source = cfg["external_source"]
    train_root = resolve(source["extract_root"]) / source["audio_relative_root"]
    transcripts = _transcripts(cfg)
    minimum_duration = float(source["minimum_duration_seconds"])
    maximum_duration = float(source["maximum_duration_seconds"])
    minimum_chars = int(source["minimum_cjk_characters"])
    pool: dict[str, list[dict[str, Any]]] = {}
    for directory in sorted(train_root.glob("S[0-9][0-9][0-9][0-9]")):
        speaker = directory.name
        if speaker in excluded:
            continue
        rows: list[dict[str, Any]] = []
        for path in sorted(directory.glob("*.wav")):
            basename = path.name.upper()
            text = transcripts.get(basename, "")
            if len(text) < minimum_chars:
                continue
            duration, sample_rate, channels = _wav_duration(path)
            if sample_rate != int(cfg["audio"]["sample_rate_hz"]) or channels != 1:
                continue
            if not minimum_duration <= duration <= maximum_duration:
                continue
            rows.append(
                {
                    "dataset_id": source["dataset_id"],
                    "speaker_id": speaker,
                    "basename": basename,
                    "path": str(path.resolve()),
                    "text": text,
                    "duration_seconds": duration,
                    "sample_rate_hz": sample_rate,
                }
            )
        rows.sort(key=lambda row: stable_int(cfg["external_split"]["selection_seed"], speaker, row["basename"]))
        pool[speaker] = rows
    return pool


def _select_speakers(
    cfg: dict[str, Any], pool: dict[str, list[dict[str, Any]]], genders: dict[str, str]
) -> tuple[list[str], list[str], dict[str, int]]:
    minimum = int(cfg["external_source"]["minimum_eligible_files_per_selected_speaker"])
    eligible = {speaker for speaker, rows in pool.items() if len(rows) >= minimum and genders.get(speaker) in {"M", "F"}}
    seed = int(cfg["external_split"]["selection_seed"])
    dev_total = int(cfg["external_split"]["dev_speakers"])
    test_total = int(cfg["external_split"]["test_speakers"])
    if dev_total % 2 or test_total % 2:
        raise R3Failure("gender-balanced R3 split requires even speaker counts")
    dev: list[str] = []
    test: list[str] = []
    counts: dict[str, int] = {}
    for sex in ("M", "F"):
        values = sorted((s for s in eligible if genders[s] == sex), key=lambda s: stable_int(seed, sex, s))
        counts[sex] = len(values)
        dev_quota = dev_total // 2
        test_quota = test_total // 2
        if len(values) < dev_quota + test_quota:
            raise R3Failure(f"not enough fresh eligible {sex} speakers: {len(values)}")
        dev.extend(values[:dev_quota])
        test.extend(values[dev_quota : dev_quota + test_quota])
    if set(dev) & set(test) or len(dev) != dev_total or len(test) != test_total:
        raise R3Failure("R3 speaker split disjointness/cardinality failure")
    return sorted(dev), sorted(test), counts


def _crossfit_folds(cfg: dict[str, Any], speakers: Sequence[str], genders: dict[str, str]) -> dict[str, int]:
    folds = int(cfg["external_split"]["crossfit_folds"])
    seed = int(cfg["external_split"]["crossfit_seed"])
    result: dict[str, int] = {}
    for sex in ("M", "F"):
        values = sorted((s for s in speakers if genders[s] == sex), key=lambda s: stable_int(seed, sex, s))
        for index, speaker in enumerate(values):
            result[speaker] = index % folds
    if Counter(result.values()) != Counter({fold: len(speakers) // folds for fold in range(folds)}):
        raise R3Failure(f"unbalanced 5-fold speaker split: {Counter(result.values())}")
    return result


def source_slot_budget(cfg: dict[str, Any]) -> dict[str, Any]:
    rows = int(cfg["external_recipes"]["wake_registration"]["rows_per_condition"])
    wake_slots = {
        "clean_single_carrier": 1,
        "carrier_plus_interferer_sir_plus5": 2,
        "carrier_plus_interferer_sir_0": 2,
        "carrier_plus_interferer_sir_minus5": 2,
        "two_independent_carriers_same_reference": 2,
        "reference_absent_wrong_phrase": 2,
    }
    end_slots = {
        "clean_target_present": 2,
        "wake_contaminated_command_clean": 3,
        "command_overlap": 3,
        "wake_contaminated_command_overlap": 4,
        "target_absent": 2,
        "wrong_enrollment": 2,
    }
    wake_total = rows * sum(wake_slots.values())
    end_total = rows * sum(end_slots.values())
    return {
        "rows_per_condition": rows,
        "wake_registration_slots_by_condition": wake_slots,
        "end_to_end_slots_by_condition": end_slots,
        "wake_registration_source_slots": wake_total,
        "end_to_end_source_slots": end_total,
        "required_speech_source_slots_per_split": wake_total + end_total,
        "noise_source_slots_per_split": 0,
        "rir_source_slots_per_split": 0,
    }


def run_capacity(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    cfg, _, cfg_sha = load_protocol(protocol_path)
    root = resolve(cfg["output_root"])
    audit_path = root / "R3_READ_ONLY_AUDIT_RECEIPT.json"
    if not audit_path.is_file():
        raise R3Failure("run audit before capacity")
    if load_json(audit_path).get("protocol_sha256") != cfg_sha:
        raise R3Failure("audit/config hash mismatch")
    with WriterLock(root, cfg["execution"]["writer_lock"]):
        excluded, _ = historical_exclusions(cfg)
        pool = scan_external_pool(cfg, excluded)
        genders = _speaker_gender(cfg)
        dev, test, eligible_gender = _select_speakers(cfg, pool, genders)
        folds = _crossfit_folds(cfg, dev, genders)
        selected = set(dev) | set(test)
        selected_rows = [row for speaker in sorted(selected) for row in pool[speaker]]
        pool_sha = write_jsonl_new(root / "R3_EXTERNAL_SELECTED_SOURCE_POOL.jsonl", selected_rows)
        budget = source_slot_budget(cfg)
        available = {
            "dev": sum(len(pool[speaker]) for speaker in dev),
            "test": sum(len(pool[speaker]) for speaker in test),
        }
        required = int(budget["required_speech_source_slots_per_split"])
        if min(available.values()) < required:
            raise R3Failure(f"external source-slot aggregate capacity failure: {available} < {required}")
        split = {
            "schema_version": 1,
            "artifact_type": "R3_EXTERNAL_SPEAKER_SPLIT",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "selection_seed": cfg["external_split"]["selection_seed"],
            "crossfit_seed": cfg["external_split"]["crossfit_seed"],
            "historical_excluded_speaker_count": len(excluded),
            "remaining_speaker_directories": len(pool),
            "eligible_fresh_speakers_by_gender": eligible_gender,
            "dev_speakers": dev,
            "test_speakers": test,
            "dev_gender": dict(Counter(genders[speaker] for speaker in dev)),
            "test_gender": dict(Counter(genders[speaker] for speaker in test)),
            "dev_crossfit_fold": folds,
            "dev_crossfit_fold_counts": dict(sorted(Counter(folds.values()).items())),
            "eligible_files_by_selected_speaker": {speaker: len(pool[speaker]) for speaker in sorted(selected)},
            "speaker_intersection": sorted(set(dev) & set(test)),
            "intersection_with_history": sorted(selected & excluded),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
        }
        split_sha = write_json_new(root / "R3_EXTERNAL_SPEAKER_SPLIT.json", split)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_EXTERNAL_CAPACITY_RECEIPT",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "status": "AGGREGATE_SOURCE_SLOT_CAPACITY_GO_RECIPE_ASSIGNMENT_PENDING",
            "created_at": utc_now(),
            "source_archive": verify_hash(
                cfg["external_source"]["archive_path"], cfg["external_source"]["archive_sha256"], "AISHELL-1 archive"
            ),
            "source_receipt": verify_hash(
                cfg["external_source"]["source_receipt"], cfg["external_source"]["source_receipt_sha256"], "AISHELL-1 source receipt"
            ),
            "speaker_split": {"path": str(root / "R3_EXTERNAL_SPEAKER_SPLIT.json"), "sha256": split_sha},
            "selected_source_pool": {
                "path": str(root / "R3_EXTERNAL_SELECTED_SOURCE_POOL.jsonl"),
                "sha256": pool_sha,
                "rows": len(selected_rows),
            },
            "source_slot_budget": budget,
            "available_eligible_files": available,
            "aggregate_spare_files": {key: value - required for key, value in available.items()},
            "source_file_reuse_assignment_verified": False,
            "noise_files": [],
            "rir_files": [],
            "noise_rir_dev_test_intersection": [],
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
        }
        return write_receipt_once(root / "R3_EXTERNAL_CAPACITY_RECEIPT.json", receipt)


def _cjk_ngrams(text: str) -> set[str]:
    value = "".join(CJK_RE.findall(str(text)))
    result: set[str] = set()
    for width in (4, 3, 2):
        result.update(value[index : index + width] for index in range(max(0, len(value) - width + 1)))
    return result


def _slot(record: dict[str, Any], role: str) -> dict[str, Any]:
    return {
        "role": role,
        "dataset_id": record["dataset_id"],
        "speaker_id": record["speaker_id"],
        "basename": record["basename"],
        "path": record["path"],
        "text": record["text"],
        "duration_seconds": record["duration_seconds"],
    }


def _shared_phrase_pairs(
    speakers: Sequence[str], pool: dict[str, list[dict[str, Any]]], used: set[str], rows: int, seed: int
) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    index: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for speaker in speakers:
        mapping: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in pool[speaker]:
            for phrase in _cjk_ngrams(record["text"]):
                mapping[phrase].append(record)
        for phrase, values in mapping.items():
            values.sort(key=lambda row: stable_int(seed, speaker, phrase, row["basename"]))
        index[speaker] = mapping
    pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    count = len(speakers)
    for row_index in range(rows):
        left_speaker = speakers[row_index % count]
        right_speaker = speakers[(row_index + 17) % count]
        phrases = set(index[left_speaker]).intersection(index[right_speaker])
        ordered = sorted(phrases, key=lambda phrase: (-len(phrase), stable_int(seed, row_index, phrase)))
        selected: tuple[dict[str, Any], dict[str, Any], str] | None = None
        for phrase in ordered:
            left = next((row for row in index[left_speaker][phrase] if row["path"] not in used), None)
            right = next((row for row in index[right_speaker][phrase] if row["path"] not in used), None)
            if left is not None and right is not None:
                selected = (left, right, phrase)
                break
        if selected is None:
            raise R3Failure(f"cannot allocate shared wake phrase for {left_speaker}/{right_speaker} row {row_index}")
        used.add(selected[0]["path"])
        used.add(selected[1]["path"])
        pairs.append(selected)
    return pairs


def _assign_split_recipes(
    cfg: dict[str, Any], split: str, speakers: Sequence[str], pool: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    rows_per_condition = int(cfg["external_recipes"]["wake_registration"]["rows_per_condition"])
    seed = int(cfg["external_split"]["selection_seed"])
    used: set[str] = set()
    shared_pairs = _shared_phrase_pairs(speakers, pool, used, rows_per_condition, stable_int(seed, split, "shared"))
    pointers = {speaker: 0 for speaker in speakers}

    def take(speaker: str) -> dict[str, Any]:
        values = pool[speaker]
        while pointers[speaker] < len(values):
            value = values[pointers[speaker]]
            pointers[speaker] += 1
            if value["path"] not in used:
                used.add(value["path"])
                return value
        raise R3Failure(f"source pool exhausted for {split}/{speaker}")

    assignments: list[dict[str, Any]] = []
    wake_conditions = list(cfg["external_recipes"]["wake_registration"]["conditions"])
    for condition_index, condition in enumerate(wake_conditions):
        for index in range(rows_per_condition):
            row_id = f"r3_{split}_wake_{condition_index:02d}_{index:04d}"
            if condition == "two_independent_carriers_same_reference":
                left, right, phrase = shared_pairs[index]
                slots = [_slot(left, "carrier_a"), _slot(right, "carrier_b")]
                wake_text = phrase
                expected = "top2_carriers"
                sir_db = 0.0
                alignment = "CTC_PROJECTION_REQUIRED"
            else:
                base = (index + condition_index * 7) % len(speakers)
                carrier_speaker = speakers[base]
                other_speaker = speakers[(base + 17) % len(speakers)]
                if condition == "clean_single_carrier":
                    carrier = take(carrier_speaker)
                    slots = [_slot(carrier, "carrier")]
                    wake_text = carrier["text"]
                    expected = "single_carrier"
                    sir_db = None
                elif condition.startswith("carrier_plus_interferer"):
                    carrier = take(carrier_speaker)
                    interferer = take(other_speaker)
                    slots = [_slot(carrier, "carrier"), _slot(interferer, "interferer")]
                    wake_text = carrier["text"]
                    expected = "single_carrier"
                    sir_db = {
                        "carrier_plus_interferer_sir_plus5": 5.0,
                        "carrier_plus_interferer_sir_0": 0.0,
                        "carrier_plus_interferer_sir_minus5": -5.0,
                    }[condition]
                elif condition == "reference_absent_wrong_phrase":
                    present = take(carrier_speaker)
                    reference = take(other_speaker)
                    slots = [_slot(present, "present_wrong_phrase"), _slot(reference, "reference_source_not_present")]
                    wake_text = reference["text"]
                    expected = "reference_absent"
                    sir_db = None
                else:
                    raise R3Failure(f"unknown wake condition: {condition}")
                alignment = "FULL_UTTERANCE_IDENTITY_SPAN"
            assignments.append(
                {
                    "row_id": row_id,
                    "task": "wake_registration",
                    "condition": condition,
                    "wake_text": wake_text,
                    "sir_db": sir_db,
                    "expected_carrier_state": expected,
                    "wake_text_alignment": alignment,
                    "source_slots": slots,
                }
            )

    end_conditions = list(cfg["external_recipes"]["end_to_end"]["conditions"])
    for condition_index, condition in enumerate(end_conditions):
        for index in range(rows_per_condition):
            base = (index + condition_index * 7) % len(speakers)
            target_speaker = speakers[base]
            other_a = speakers[(base + 17) % len(speakers)]
            other_b = speakers[(base + 31) % len(speakers)]
            if condition == "clean_target_present":
                wake = take(target_speaker)
                command = take(target_speaker)
                slots = [_slot(wake, "target_wake"), _slot(command, "target_command")]
                target_present = True
            elif condition == "wake_contaminated_command_clean":
                wake = take(target_speaker)
                wake_interferer = take(other_a)
                command = take(target_speaker)
                slots = [
                    _slot(wake, "target_wake"),
                    _slot(wake_interferer, "wake_interferer"),
                    _slot(command, "target_command"),
                ]
                target_present = True
            elif condition == "command_overlap":
                wake = take(target_speaker)
                command = take(target_speaker)
                command_interferer = take(other_a)
                slots = [
                    _slot(wake, "target_wake"),
                    _slot(command, "target_command"),
                    _slot(command_interferer, "command_interferer"),
                ]
                target_present = True
            elif condition == "wake_contaminated_command_overlap":
                wake = take(target_speaker)
                wake_interferer = take(other_a)
                command = take(target_speaker)
                command_interferer = take(other_b)
                slots = [
                    _slot(wake, "target_wake"),
                    _slot(wake_interferer, "wake_interferer"),
                    _slot(command, "target_command"),
                    _slot(command_interferer, "command_interferer"),
                ]
                target_present = True
            elif condition == "target_absent":
                wake = take(target_speaker)
                command = take(other_a)
                slots = [_slot(wake, "target_wake"), _slot(command, "non_target_command")]
                target_present = False
            elif condition == "wrong_enrollment":
                wrong_wake = take(other_a)
                intended_command = take(target_speaker)
                slots = [_slot(wrong_wake, "wrong_enrollment_wake"), _slot(intended_command, "intended_target_command")]
                target_present = False
            else:
                raise R3Failure(f"unknown end-to-end condition: {condition}")
            assignments.append(
                {
                    "row_id": f"r3_{split}_e2e_{condition_index:02d}_{index:04d}",
                    "task": "end_to_end",
                    "condition": condition,
                    "target_present": target_present,
                    "target_speaker_id": target_speaker,
                    "wake_text": wake["text"] if condition != "wrong_enrollment" else wrong_wake["text"],
                    "sir_db": [-5.0, 0.0, 5.0][index % 3],
                    "overlap_fraction": [0.5, 1.0][index % 2],
                    "source_slots": slots,
                }
            )
    required = int(source_slot_budget(cfg)["required_speech_source_slots_per_split"])
    paths = [slot["path"] for row in assignments for slot in row["source_slots"]]
    if len(paths) != required or len(set(paths)) != required:
        raise R3Failure(f"{split} source assignment coverage/reuse failure: {len(paths)}/{len(set(paths))}/{required}")
    return assignments


def _hash_recipe_sources(assignments: Sequence[dict[str, Any]], workers: int = 16) -> dict[str, str]:
    paths = sorted({slot["path"] for row in assignments for slot in row["source_slots"]})
    with ThreadPoolExecutor(max_workers=workers) as executor:
        hashes = list(executor.map(sha256_file, paths))
    result = dict(zip(paths, hashes, strict=True))
    for row in assignments:
        for slot in row["source_slots"]:
            slot["sha256"] = result[slot["path"]]
    return result


def run_assign_recipes(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    cfg, _, cfg_sha = load_protocol(protocol_path)
    root = resolve(cfg["output_root"])
    capacity_path = root / "R3_EXTERNAL_CAPACITY_RECEIPT.json"
    split_path = root / "R3_EXTERNAL_SPEAKER_SPLIT.json"
    pool_path = root / "R3_EXTERNAL_SELECTED_SOURCE_POOL.jsonl"
    if not capacity_path.is_file() or not split_path.is_file() or not pool_path.is_file():
        raise R3Failure("run E0 capacity before assigning recipes")
    if load_json(capacity_path).get("protocol_sha256") != cfg_sha:
        raise R3Failure("capacity/config hash mismatch")
    with WriterLock(root, cfg["execution"]["writer_lock"]):
        split = load_json(split_path)
        rows = read_jsonl(pool_path)
        pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            pool[str(row["speaker_id"])].append(row)
        for speaker, values in pool.items():
            values.sort(key=lambda row: stable_int(cfg["external_split"]["selection_seed"], speaker, row["basename"]))
        assignments = {
            "dev": _assign_split_recipes(cfg, "dev", split["dev_speakers"], pool),
            "test": _assign_split_recipes(cfg, "test", split["test_speakers"], pool),
        }
        all_assignments = assignments["dev"] + assignments["test"]
        hashes = _hash_recipe_sources(all_assignments)
        split_hashes: dict[str, set[str]] = {}
        artifacts: dict[str, Any] = {}
        budget = source_slot_budget(cfg)
        required = int(budget["required_speech_source_slots_per_split"])
        for name, values in assignments.items():
            path = root / f"R3_EXTERNAL_{name.upper()}_SOURCE_ASSIGNMENT.jsonl"
            artifact_sha = write_jsonl_new(path, values)
            source_hashes = [slot["sha256"] for row in values for slot in row["source_slots"]]
            if len(source_hashes) != required or len(set(source_hashes)) != required:
                raise R3Failure(f"{name} duplicate audio SHA in source assignment")
            split_hashes[name] = set(source_hashes)
            role_counts = Counter(slot["role"] for row in values for slot in row["source_slots"])
            speaker_counts = Counter(slot["speaker_id"] for row in values for slot in row["source_slots"])
            artifacts[name] = {
                "path": str(path),
                "sha256": artifact_sha,
                "rows": len(values),
                "source_slots": len(source_hashes),
                "unique_paths": len({slot["path"] for row in values for slot in row["source_slots"]}),
                "unique_audio_sha256": len(set(source_hashes)),
                "role_counts": dict(sorted(role_counts.items())),
                "speaker_source_slot_histogram": dict(sorted(Counter(speaker_counts.values()).items())),
                "speaker_source_slot_min": min(speaker_counts.values()),
                "speaker_source_slot_max": max(speaker_counts.values()),
            }
        cross_split_sha = sorted(split_hashes["dev"] & split_hashes["test"])
        if cross_split_sha:
            raise R3Failure(f"dev/test audio SHA overlap: {cross_split_sha[:3]}")
        shared_phrase_counts = {
            split_name: Counter(
                row["wake_text"]
                for row in values
                if row["task"] == "wake_registration" and row["condition"] == "two_independent_carriers_same_reference"
            )
            for split_name, values in assignments.items()
        }
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_EXTERNAL_RECIPE_ASSIGNMENT_RECEIPT",
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": cfg_sha,
            "status": "SOURCE_SLOT_ASSIGNMENT_COMPLETE_FILE_AND_AUDIO_SHA_DISJOINT",
            "created_at": utc_now(),
            "artifacts": artifacts,
            "source_slot_budget": budget,
            "total_unique_source_paths": len(hashes),
            "dev_test_path_intersection": [],
            "dev_test_audio_sha256_intersection": cross_split_sha,
            "shared_phrase_unique_counts": {key: len(value) for key, value in shared_phrase_counts.items()},
            "shared_phrase_minimum_characters": 2,
            "ctc_projection_status": "PENDING_BEFORE_AUDIO_MATERIALIZATION",
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(root / "R3_EXTERNAL_RECIPE_ASSIGNMENT_RECEIPT.json", receipt)


def clearvoice_audio_norm(audio: np.ndarray, target_db: float = -25.0, eps: float = 1e-6) -> tuple[np.ndarray, float]:
    values = np.asarray(audio, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise R3Failure("audio_norm requires a non-empty finite waveform")
    rms = float(np.sqrt(np.mean(values * values)))
    if rms <= eps:
        raise R3Failure("audio_norm rejects strict or near digital silence before model inference")
    target = 10.0 ** (target_db / 20.0)
    scalar = target / (rms + eps)
    normalized = values * scalar
    power = normalized * normalized
    above = power[power > float(power.mean())]
    if above.size == 0:
        raise R3Failure("audio_norm has no above-average-power samples")
    rms_high = float(np.sqrt(above.mean()))
    scalar_high = target / (rms_high + eps)
    normalized = normalized * scalar_high
    restoration_scalar = 1.0 / (scalar * scalar_high + eps)
    return normalized.astype(np.float32), float(restoration_scalar)


def official_padded_length(samples: int, window: int, stride: int) -> int:
    if samples < window:
        return window
    if samples < window + stride:
        return window + stride
    remainder = (samples - window) % stride
    if remainder:
        padding = samples - ((samples - window) // stride) * stride
        return samples + padding
    return samples


def waveform_cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    count = min(a.size, b.size)
    if count == 0:
        return 0.0
    a = a[:count]
    b = b[:count]
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def align_two_tracks(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, tuple[int, int], float]:
    ref = np.asarray(reference, dtype=np.float32)
    cand = np.asarray(candidate, dtype=np.float32)
    if ref.shape[0] != 2 or cand.shape[0] != 2:
        raise R3Failure("two-track alignment requires shape [2,time]")
    direct = waveform_cosine(ref[0], cand[0]) + waveform_cosine(ref[1], cand[1])
    swapped = waveform_cosine(ref[0], cand[1]) + waveform_cosine(ref[1], cand[0])
    permutation = (0, 1) if direct >= swapped else (1, 0)
    aligned = cand[list(permutation)]
    return aligned, permutation, max(direct, swapped) / 2.0


def shared_serialization_gain(tracks: np.ndarray, peak_limit: float = 0.98) -> tuple[np.ndarray, float]:
    values = np.asarray(tracks, dtype=np.float32)
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    gain = min(1.0, peak_limit / max(peak, 1e-12))
    return (values * gain).astype(np.float32), float(gain)


@dataclass
class DecodeItem:
    normalized: np.ndarray
    original_samples: int
    padded_samples: int
    input_rms: float
    restoration_scalar_audit_only: float
    segmented: bool
    starts: list[int]


def _decode_item(audio: np.ndarray, cfg: dict[str, Any]) -> DecodeItem:
    contract = cfg["clearvoice_contract"]
    normalized, scalar = clearvoice_audio_norm(
        audio, float(contract["audio_norm_target_db"]), float(contract["audio_norm_eps"])
    )
    original = int(normalized.size)
    window = int(float(contract["decode_window_seconds"]) * int(contract["sample_rate_hz"]))
    stride = int(window * 0.75)
    padded = official_padded_length(original, window, stride)
    segmented = original > int(float(contract["one_time_decode_seconds"]) * int(contract["sample_rate_hz"]))
    starts = list(range(0, padded - window + 1, stride)) if segmented else [0]
    return DecodeItem(
        normalized=normalized,
        original_samples=original,
        padded_samples=padded,
        input_rms=float(np.sqrt(np.mean(normalized.astype(np.float64) ** 2))),
        restoration_scalar_audit_only=scalar,
        segmented=segmented,
        starts=starts,
    )


def i3_effective_batch_limit(
    task_samples: int,
    preferred_batch: int,
    execution_policy: dict[str, Any] | None = None,
) -> int:
    """Return the pre-allocation batch limit for one separator task length.

    CUDA OOM is not the only unsafe state on Windows/WDDM: once dedicated
    memory is exhausted, allocations can spill into shared system memory and
    stall without raising ``torch.cuda.OutOfMemoryError``.  A frozen execution
    policy can therefore cap known task lengths before the CUDA call.  This is
    an operational guard only; it does not alter any audio or equivalence gate.
    """

    requested = int(preferred_batch)
    if requested < 1:
        raise R3Failure(f"preferred batch must be positive: {preferred_batch}")
    if not execution_policy:
        return requested
    caps = execution_policy.get("task_length_batch_caps", {})
    key = str(int(task_samples))
    if key not in caps:
        if bool(execution_policy.get("require_registered_task_length", False)):
            raise R3Failure(f"unregistered I3 task length for WDDM batch policy: {task_samples}")
        return requested
    cap = int(caps[key])
    if cap < 1:
        raise R3Failure(f"invalid I3 task-length batch cap: {task_samples} -> {cap}")
    return min(requested, cap)


def decode_i3_batched(
    model: Any,
    torch: Any,
    audios: Sequence[np.ndarray],
    cfg: dict[str, Any],
    preferred_batch: int,
    execution_policy: dict[str, Any] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    items = [_decode_item(audio, cfg) for audio in audios]
    window = int(cfg["audio"]["window_samples"])
    stride = int(window * 0.75)
    tasks_by_length: dict[int, list[tuple[int, int, np.ndarray]]] = defaultdict(list)
    for item_index, item in enumerate(items):
        padded = np.pad(item.normalized, (0, item.padded_samples - item.original_samples))
        if item.segmented:
            for start in item.starts:
                tasks_by_length[window].append((item_index, start, padded[start : start + window]))
        else:
            tasks_by_length[item.padded_samples].append((item_index, 0, padded))
    task_outputs: dict[tuple[int, int], np.ndarray] = {}
    usage: Counter[int] = Counter()
    oom_events: Counter[int] = Counter()
    unpostscaled_clip: list[float] = []
    length_batch_execution: dict[str, dict[str, Any]] = {}
    configured_ladder = (
        execution_policy.get("cuda_oom_batch_ladder")
        if execution_policy and execution_policy.get("cuda_oom_batch_ladder")
        else cfg["models"]["mossformer"]["oom_batch_ladder"]
    )
    for length, tasks in sorted(tasks_by_length.items()):
        effective_preferred = i3_effective_batch_limit(length, preferred_batch, execution_policy)
        ladder = [int(value) for value in configured_ladder if int(value) <= effective_preferred]
        if effective_preferred not in ladder:
            ladder.insert(0, effective_preferred)
        ladder = list(dict.fromkeys(ladder))
        if 1 not in ladder:
            ladder.append(1)
        length_batch_execution[str(length)] = {
            "task_count": len(tasks),
            "requested_preferred_batch": int(preferred_batch),
            "effective_max_batch": effective_preferred,
            "preemptive_effective_oom_cap_applied": effective_preferred < int(preferred_batch),
            "cap_reason": (
                execution_policy.get("cap_reason")
                if effective_preferred < int(preferred_batch) and execution_policy
                else None
            ),
            "cuda_oom_batch_ladder": ladder,
        }
        offset = 0
        ladder_index = 0
        while offset < len(tasks):
            batch = min(ladder[ladder_index], len(tasks) - offset)
            current = tasks[offset : offset + batch]
            tensor = None
            raw = None
            try:
                tensor = torch.from_numpy(np.stack([task[2] for task in current]).astype(np.float32)).cuda()
                with torch.inference_mode():
                    raw = model(tensor)
                output = np.stack([value.detach().float().cpu().numpy() for value in raw], axis=1)
            except torch.cuda.OutOfMemoryError:
                oom_events[batch] += 1
                del raw, tensor
                torch.cuda.empty_cache()
                ladder_index += 1
                if ladder_index >= len(ladder):
                    raise
                continue
            if output.shape != (batch, 2, length) or not np.isfinite(output).all():
                raise R3Failure(f"I3 separator output contract drift: {output.shape}, expected {(batch, 2, length)}")
            for index, (item_index, start, _) in enumerate(current):
                value = output[index]
                task_outputs[(item_index, start)] = value
                unpostscaled_clip.extend(np.mean(np.abs(value) >= 0.999, axis=1).tolist())
            usage[batch] += 1
            offset += batch
            del tensor, raw
    results: list[np.ndarray] = []
    for item_index, item in enumerate(items):
        output = np.zeros((2, item.padded_samples), dtype=np.float32)
        if item.segmented:
            give_up = (window - stride) // 2
            for start in item.starts:
                segment = task_outputs[(item_index, start)]
                if start == 0:
                    output[:, : window - give_up] = segment[:, :-give_up]
                else:
                    output[:, start + give_up : start + window - give_up] = segment[:, give_up:-give_up]
        else:
            output = task_outputs[(item_index, 0)].copy()
        for track in range(2):
            rms = float(np.sqrt(np.mean(output[track].astype(np.float64) ** 2)))
            if rms <= 1e-12:
                raise R3Failure("I3 separator produced a strict-zero track")
            output[track] *= item.input_rms / rms
        results.append(output[:, : item.original_samples].astype(np.float32))
    qa = {
        "batch_usage": {str(key): value for key, value in sorted(usage.items())},
        "oom_events": {str(key): value for key, value in sorted(oom_events.items())},
        "length_batch_execution": length_batch_execution,
        "unpostscaled_clip_fraction_max": max(unpostscaled_clip, default=0.0),
        "unpostscaled_clip_fraction_audit_only": True,
        "restoration_scalars_audit_only": [item.restoration_scalar_audit_only for item in items],
        "padded_samples": [item.padded_samples for item in items],
        "segmented": [item.segmented for item in items],
    }
    return results, qa


def run_status(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    cfg, path, cfg_sha = load_protocol(protocol_path)
    root = resolve(cfg["output_root"])
    artifacts = {}
    for name in (
        "R3_READ_ONLY_AUDIT_RECEIPT.json",
        "R3_GLOBAL_HISTORY_EXCLUSION_LEDGER.json",
        "R3_GATE_REGISTRY.json",
        "R3_P2_TEXT_SUBCONFIG_FREEZE_RECEIPT.json",
        "R3_EXTERNAL_CAPACITY_RECEIPT.json",
        "R3_EXTERNAL_RECIPE_ASSIGNMENT_RECEIPT.json",
        "R3_INTERFACE_EQUIVALENCE_RECEIPT.json",
    ):
        target = root / name
        artifacts[name] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
    return {"protocol": str(path), "protocol_sha256": cfg_sha, "output_root": str(root), "artifacts": artifacts}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="XH-202615 R3 gate-aware causal repair runner")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "capacity", "assign-recipes", "e0", "status"):
        subparsers.add_parser(name)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "audit":
        result = run_audit(args.protocol)
    elif args.command == "capacity":
        result = run_capacity(args.protocol)
    elif args.command == "assign-recipes":
        result = run_assign_recipes(args.protocol)
    elif args.command == "e0":
        run_audit(args.protocol)
        result = run_capacity(args.protocol)
    elif args.command == "status":
        result = run_status(args.protocol)
    else:
        raise R3Failure(f"unknown command: {args.command}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
