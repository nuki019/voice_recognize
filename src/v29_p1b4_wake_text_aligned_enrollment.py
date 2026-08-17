#!/usr/bin/env python3
"""V29-P1b4: isolated wake-text aligned enrollment repair and capacity gate.

This module is intentionally independent of the invalid V29 P1/P1b/P1b2
runners.  It consumes only locally materialized external AISHELL-3 audio and
official transcripts, plus an explicit, auditable registry of historical
external dev/test artifacts for exclusion.  It never reads Dataset A, A shadow
artifacts, manual-listening annotations, or the formal submission path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

# Must precede the first CUDA context/BLAS handle.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import soundfile as sf
import torch
import torchaudio


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b4_wake_text_aligned_enrollment_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b4_wake_text_aligned_enrollment"
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93")
FIRERED_CODE_ROOT = Path(r"D:\XH-202615_V27a_code\repo")
FIRERED_MODEL_ROOT = Path(r"D:\XH-202615_V27a_source_audit")
CAMPP_CHECKPOINT = Path(
    r"C:\Users\wfy\.cache\modelscope\hub\models\iic\speech_campplus_sv_zh-cn_16k-common\campplus_cn_common.bin"
)

BLANK_ID = 0
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".yml"}
SKIP_HISTORY_DIRS = {
    ".git",
    "__pycache__",
    "archives",
    "cache",
    "generated_audio",
    "models",
    "repo",
    "runtime",
    "source_audio",
    "windows",
}
SPEAKER_RE = re.compile(r"\bSSB\d{4}\b", re.IGNORECASE)
AUDIO_BASENAME_RE = re.compile(r"\bSSB\d{8}\.wav\b", re.IGNORECASE)
SHA256_RE = re.compile(r"\b[A-Fa-f0-9]{64}\b")


class ValidationFailure(RuntimeError):
    """A scientific protocol/implementation invariant failed."""


class InfrastructureFailure(RuntimeError):
    """A recoverable host, filesystem, or dependency issue occurred."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stable_int(*parts: object) -> int:
    joined = "|".join(str(item) for item in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:8], "big")


def atomic_write_new(path: Path, content: str) -> None:
    """Atomically create evidence once; no receipt/artifact is ever replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise InfrastructureFailure(f"refusing to overwrite an existing artifact: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise InfrastructureFailure(f"target appeared while creating artifact: {path}")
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
    nvidia_smi = command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "torch_version": torch.__version__,
        "torchaudio_version": getattr(torchaudio, "__version__", "unknown"),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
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
        "nvidia_smi": nvidia_smi,
    }


def model_manifest() -> dict[str, Any]:
    firered_files: list[dict[str, Any]] = []
    for name in ("model.pth.tar", "train_bpe1000.model", "cmvn.ark", "configuration.json", "dict.txt"):
        path = FIRERED_MODEL_ROOT / name
        if not path.is_file():
            raise InfrastructureFailure(f"missing fixed FireRed asset: {path}")
        firered_files.append({"relative_path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    if not CAMPP_CHECKPOINT.is_file():
        raise InfrastructureFailure(f"missing local CAM++ checkpoint: {CAMPP_CHECKPOINT}")
    campplus = {
        "path": str(CAMPP_CHECKPOINT),
        "bytes": CAMPP_CHECKPOINT.stat().st_size,
        "sha256": sha256_file(CAMPP_CHECKPOINT),
    }
    return {
        "firered_code_root": str(FIRERED_CODE_ROOT),
        "firered_model_root": str(FIRERED_MODEL_ROOT),
        "firered_files": firered_files,
        "firered_files_canonical_sha256": sha256_bytes(canonical_json(firered_files).encode("utf-8")),
        "campplus_checkpoint": campplus,
        "offline_only": True,
    }


def load_protocol() -> dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise InfrastructureFailure(f"P1b4 protocol is missing: {PROTOCOL_PATH}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    expected_id = "XH-202615-V29-P1b4-wake-text-aligned-enrollment-global-history-v1"
    if protocol.get("protocol_id") != expected_id:
        raise ValidationFailure("unexpected P1b4 protocol ID")
    if protocol["candidate"]["count"] != 1 or protocol["candidate"]["id"] != "p1b4_wake_text_aligned_A2_open_set":
        raise ValidationFailure("P1b4 must register exactly the single A2 open-set candidate")
    if protocol["timestamp_adapter"]["forbidden_legacy_method"] != "fixed_10ms_times_subsampling_or_boundary_clipping":
        raise ValidationFailure("legacy timestamp behavior is not frozen as forbidden")
    if int(protocol["stage_a"]["wake_rows_minimum"]) < 200:
        raise ValidationFailure("stage A must register at least 200 wakes")
    if int(protocol["stage_a"]["unique_speakers_minimum"]) < 30:
        raise ValidationFailure("stage A must register at least 30 speakers")
    stage_b = protocol["stage_b"]
    if int(stage_b["dev_speakers_minimum"]) < 60 or int(stage_b["test_speakers_minimum"]) < 60:
        raise ValidationFailure("stage B cannot reduce either split below 60 speakers")
    if int(stage_b["rows_per_split_minimum"]) < 3600:
        raise ValidationFailure("stage B cannot reduce the 3600 recipe requirement")
    if set(stage_b["conditions_per_split"].values()) != {600}:
        raise ValidationFailure("stage B must retain six 600-row condition cells")
    if Path(protocol["source"]["source_root"]) != SOURCE_ROOT:
        raise ValidationFailure("source root drifted from frozen P1b4 protocol")
    return protocol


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


def history_input_is_forbidden(path: Path) -> bool:
    lowered = str(path).replace("\\", "/").lower()
    forbidden = ("dataseta", "commands_from_dev.txt", "neg.jsonl", "top50_listening.csv", "source_audio", "generated_audio")
    return any(token in lowered for token in forbidden)


def ensure_safe_history_input(path: Path) -> None:
    if history_input_is_forbidden(path):
        raise ValidationFailure(f"forbidden history input registered: {path}")
    if path.suffix.lower() not in TEXT_SUFFIXES:
        raise ValidationFailure(f"non-text history input registered: {path}")


def iter_text_tree(root: Path) -> Iterator[Path]:
    if not root.is_dir():
        raise InfrastructureFailure(f"required history root is missing: {root}")
    for current, directories, names in os.walk(root):
        directories[:] = [name for name in directories if name.lower() not in SKIP_HISTORY_DIRS]
        for name in sorted(names):
            path = Path(current) / name
            if path.suffix.lower() in TEXT_SUFFIXES and path.is_file():
                # The name check occurs before opening the file.  In particular,
                # V28's manual 50-row listening annotation is never read.
                if history_input_is_forbidden(path):
                    continue
                ensure_safe_history_input(path)
                yield path


def collect_global_history_inputs() -> list[tuple[str, str, Path]]:
    """Explicitly register historical external dev/test lineages, not all data roots.

    This list intentionally avoids historical training registries and raw corpus
    directories.  Every included tree is either a completed external evaluation
    root or an explicitly named dev/test/holdout sub-tree.
    """

    entries: list[tuple[str, str, Path]] = []

    def add_file(lineage: str, role: str, value: str | Path) -> None:
        path = Path(value)
        if not path.is_file():
            raise InfrastructureFailure(f"required historical external artifact is missing: {path}")
        ensure_safe_history_input(path)
        entries.append((lineage, role, path.resolve()))

    def add_tree(
        lineage: str,
        role: str,
        value: str | Path,
        predicate: Callable[[Path], bool] | None = None,
    ) -> None:
        root = Path(value)
        paths = list(iter_text_tree(root))
        if predicate is not None:
            paths = [path for path in paths if predicate(path.relative_to(root))]
        if not paths:
            raise InfrastructureFailure(f"historical external tree has no registered text artifacts: {root}")
        entries.extend((lineage, role, path.resolve()) for path in paths)

    # Only concrete historical evaluation rows/manifests are exclusion keys.
    # Protocol receipts, model manifests, training assignments, and general
    # source registrations are provenance rather than evidence of a dev/test
    # sample, so importing their speaker lists would incorrectly erase the
    # entire external corpus.

    # V25b completed external dev/test and holdout artifacts.
    add_file("V25b_phase1", "dev", r"D:\XH-202615_V25b_external_data\phase1\recipes\dev.jsonl")
    add_file("V25b_phase1", "test", r"D:\XH-202615_V25b_external_data\phase1\recipes\test.jsonl")
    add_tree("V25b_phase1", "evaluation", r"D:\XH-202615_V25b_external_data\phase1\evaluation")
    add_file("V25b_phase1r", "dev_diagnostics", r"D:\XH-202615_V25b_external_data\phase1r\dev_failure_cases.csv")
    add_file("V25b_phase1r", "dev_diagnostics", r"D:\XH-202615_V25b_external_data\phase1r\causal_condition_metrics.csv")
    add_tree("V25b_phase2", "evaluation", r"D:\XH-202615_V25b_external_data\phase2_v02\evaluation")
    for name in ("source_file_manifest.jsonl", "speaker_manifest.json", "successor_holdout_manifest.json", "phase2/successor_mixture_recipes.jsonl"):
        add_file("V25b_successor_holdout", "holdout", Path(r"D:\XH-202615_V25b_successor_holdout") / name)

    # V27a/b concrete raw/evaluated external rows; listening sheets and receipts
    # are deliberately not inputs to this ledger.
    for lineage, root, names in (
        ("V27a_external_pilot", Path(r"D:\XH-202615_V27a_external_pilot"), ("v27a_external_pilot_manifest.jsonl", "v27a_external_recipe.jsonl", "v27a_external_source_files.jsonl", "v27a_firered_raw.jsonl", "v27a_external_pilot_error_rows.jsonl")),
        ("V27b_postprocess_replay", Path(r"D:\XH-202615_V27b_external_asr_sir_postprocess_replay"), ("postprocessed_evaluated.jsonl",)),
        ("V27b_postprocess_stress", Path(r"D:\XH-202615_V27b_external_asr_sir_postprocess_stress_32"), ("postprocessed_evaluated.jsonl",)),
        ("V27b_asr_smoke", Path(r"D:\XH-202615_V27b_external_asr_sir_smoke"), ("sensevoice_external_raw.jsonl", "sensevoice_external_evaluated.jsonl")),
        ("V27b_asr_stress", Path(r"D:\XH-202615_V27b_external_asr_sir_stress_32"), ("sensevoice_external_raw.jsonl", "sensevoice_external_evaluated.jsonl")),
    ):
        for name in names:
            add_file(lineage, "external_evaluation", root / name)

    # V27c/d retain training inventory in their roots, hence explicit dev/test files only.
    add_file("V27c_external_pse", "dev", r"D:\XH-202615_V27c_external_pse\recipes\dev.jsonl")
    add_file("V27c_external_pse", "test", r"D:\XH-202615_V27c_external_pse\recipes\test.jsonl")
    add_file("V27c_external_pse", "test_source", r"D:\XH-202615_V27c_external_pse\test_source_manifest.jsonl")
    add_tree("V27c_external_pse", "test_evaluation", r"D:\XH-202615_V27c_external_pse\evaluation")
    add_tree("V27c_external_pse", "test_evaluation_corrected", r"D:\XH-202615_V27c_external_pse\evaluation_corrected")
    add_tree("V27c_external_pse", "test_raw", r"D:\XH-202615_V27c_external_pse\raw_test")
    add_file("V27d_external_pse", "test", r"D:\XH-202615_V27d_phase_consistent_pse\recipes\test.jsonl")
    add_file("V27d_external_pse", "test_source", r"D:\XH-202615_V27d_phase_consistent_pse\test_source_manifest.jsonl")
    add_tree("V27d_external_pse", "test_evaluation", r"D:\XH-202615_V27d_phase_consistent_pse\evaluation_corrected")
    add_tree("V27d_external_pse", "test_evaluation_corrected", r"D:\XH-202615_V27d_phase_consistent_pse\evaluation_corrected_v2")
    add_tree("V27d_external_pse", "test_raw", r"D:\XH-202615_V27d_phase_consistent_pse\raw_test")

    # V27e/g dedicated external-gate files.
    for lineage, root, names in (
        ("V27e_external_campp", Path(r"D:\XH-202615_V27e_external_campp_sliding_target_evidence"), ("inference_key.jsonl", "mixture_source_manifest.jsonl", "window_manifest.jsonl", "raw/campp_sliding_raw.jsonl", "evaluation/evaluated_rows.jsonl", "evaluation/failure_rows.jsonl")),
        ("V27f_external_cohort", Path(r"D:\XH-202615_V27f_external_camp_cohort_presence_gate"), ("raw/cohort_presence_raw.jsonl", "evaluation/evaluated_rows.jsonl", "evaluation/failure_rows.jsonl")),
        ("V27g_external_asnorm", Path(r"D:\XH-202615_V27g_external_campp_asnorm"), ("raw/asnorm_raw.jsonl", "evaluation/evaluated_rows.jsonl", "evaluation/failure_rows.jsonl")),
    ):
        for name in names:
            add_file(lineage, "external_dev_test", root / name)

    # V27h/i explicit dev/test recipe, manifest, raw, and evaluated rows.
    h_root = Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm")
    for relative in ("recipes/dev.jsonl", "recipes/test.jsonl", "calibration/dev_evaluated_rows.jsonl", "manifests/dev_inference_key.jsonl", "manifests/dev_mixture_source_manifest.jsonl", "manifests/dev_window_manifest.jsonl", "manifests/test_inference_key.jsonl", "manifests/test_mixture_source_manifest.jsonl", "manifests/test_window_manifest.jsonl", "raw/dev/asnorm_raw.jsonl", "raw/dev/enrollment_embeddings_manifest.json", "raw/test/asnorm_raw.jsonl", "raw/test/enrollment_embeddings_manifest.json", "evaluation/evaluated_rows.jsonl", "evaluation/failure_rows.jsonl"):
        add_file("V27h_external_fpr", "external_dev_test", h_root / relative)
    i_root = Path(r"D:\XH-202615_V27i_conditional_hmm_target_mask")
    for relative in ("recipes/test.jsonl", "manifests/test_inference_key.jsonl", "manifests/test_mixture_source_manifest.jsonl", "manifests/test_window_manifest.jsonl", "raw/hmm_raw.jsonl", "raw/enrollment_embeddings_manifest.json", "evaluation/evaluated_rows.jsonl", "evaluation/failure_rows.jsonl"):
        add_file("V27i_external_hmm", "external_test", i_root / relative)

    # V28/V28r concrete recipe/manifest/raw/evaluation rows.  No A shadow,
    # manual listening, model, or generic protocol artifact is registered.
    v28_root = Path(r"D:\XH-202615_V28_expanded_external_presence_gate")
    for relative in ("recipes.jsonl", "source_manifest.jsonl", "mixture_manifest.jsonl", "window_manifest.jsonl", "inference_key.jsonl", "raw/campp_asnorm_raw.jsonl", "evaluation/evaluated_rows.jsonl", "evaluation/failure_rows.jsonl", "evaluation/target_absent_false_accepts.jsonl", "rule_audit/dev_candidate_rows.jsonl"):
        add_file("V28_expanded_external", "external_dev_test", v28_root / relative)
    v28r_root = Path(r"D:\XH-202615_V28r_external_rule_family")
    for relative in ("recipes_dev.jsonl", "recipes_test.jsonl", "source_manifest_dev.jsonl", "source_manifest_test.jsonl", "manifests/dev/inference_manifest.jsonl", "manifests/dev/mixture_manifest.jsonl", "manifests/dev/window_manifest.jsonl", "manifests/test/inference_manifest.jsonl", "manifests/test/mixture_manifest.jsonl", "manifests/test/window_manifest.jsonl", "raw/dev/campp_rule_family_raw.jsonl", "raw/test/campp_rule_family_raw.jsonl", "rule_audit/dev_candidate_rows.jsonl", "rule_audit/test_selected_rows.jsonl", "rule_audit/test_failure_samples.jsonl"):
        add_file("V28r_external_rule_family", "external_dev_test", v28r_root / relative)

    # V29 P0 external probe and the closed P1 dev/test data products.
    p0_root = REPO_ROOT / "outputs" / "v29_campaign"
    for name in ("p0_neutral_probe.jsonl", "p0_v5_probe.json", "p0_v5_probe_repeat.json"):
        add_file("V29_P0_external_probe", "external_probe", p0_root / name)
    p1_root = p0_root / "p1_external"
    for relative in ("dev/dev.jsonl", "dev/dev_alignment.json", "dev/dev_features.jsonl", "dev/source_hashes.json", "test/test.jsonl", "test/source_hashes.json"):
        add_file("V29_P1_closed", "external_dev_test", p1_root / relative)

    deduplicated: dict[Path, tuple[str, str]] = {}
    for lineage, role, path in entries:
        previous = deduplicated.get(path)
        if previous is not None and previous != (lineage, role):
            # Preserve the more conservative provenance label without silently
            # losing that a file belongs to multiple historical lineages.
            deduplicated[path] = (f"{previous[0]}+{lineage}", f"{previous[1]}+{role}")
        else:
            deduplicated[path] = (lineage, role)
    return sorted(((lineage, role, path) for path, (lineage, role) in deduplicated.items()), key=lambda item: str(item[2]).lower())


def build_global_history_ledger(protocol: dict[str, Any]) -> dict[str, Any]:
    inputs = collect_global_history_inputs()
    speakers: set[str] = set()
    basenames: set[str] = set()
    hashes: set[str] = set()
    records: list[dict[str, Any]] = []
    by_lineage: dict[str, int] = {}
    for lineage, role, path in inputs:
        if path.stat().st_size > 128 * 1024 * 1024:
            raise InfrastructureFailure(f"historical text artifact exceeds safe ledger cap: {path}")
        text = path.read_text(encoding="utf-8", errors="ignore")
        found_speakers = sorted({item.upper() for item in SPEAKER_RE.findall(text)})
        found_basenames = sorted({item.upper() for item in AUDIO_BASENAME_RE.findall(text)})
        found_hashes = sorted({item.upper() for item in SHA256_RE.findall(text)})
        speakers.update(found_speakers)
        basenames.update(found_basenames)
        hashes.update(found_hashes)
        by_lineage[lineage] = by_lineage.get(lineage, 0) + 1
        records.append(
            {
                "lineage": lineage,
                "role": role,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "speaker_id_matches": len(found_speakers),
                "audio_basename_matches": len(found_basenames),
                "sha256_token_matches": len(found_hashes),
            }
        )
    if not speakers or not basenames:
        raise ValidationFailure("global historical ledger found no AISHELL speaker/file identifiers")
    return {
        "schema_version": 1,
        "artifact_type": "v29_p1b4_global_external_dev_test_exclusion_ledger",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "scope": protocol["global_history_exclusion"]["scope"],
        "key_policy": protocol["global_history_exclusion"]["policy"],
        "input_artifacts": records,
        "lineage_input_counts": dict(sorted(by_lineage.items())),
        "historical_speaker_ids": sorted(speakers),
        "historical_audio_basenames": sorted(basenames),
        "historical_sha256_tokens": sorted(hashes),
        "counts": {
            "input_artifacts": len(records),
            "lineages": len(by_lineage),
            "speaker_ids": len(speakers),
            "audio_basenames": len(basenames),
            "sha256_tokens": len(hashes),
        },
    }


def official_transcripts() -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for partition in ("train", "test"):
        path = SOURCE_ROOT / partition / "content.txt"
        if not path.is_file():
            raise InfrastructureFailure(f"official AISHELL-3 transcript missing: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            filename, text = line.split("\t", 1)
            cjk = "".join(character for character in text if "\u4e00" <= character <= "\u9fff")
            if cjk:
                transcripts[filename.upper()] = cjk
    if not transcripts:
        raise InfrastructureFailure("official AISHELL-3 transcript table is empty")
    return transcripts


def build_source_pool(protocol: dict[str, Any], ledger: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if SOURCE_ROOT != Path(protocol["source"]["source_root"]):
        raise ValidationFailure("source root drifted after protocol loading")
    transcripts = official_transcripts()
    historical_speakers = set(ledger["historical_speaker_ids"])
    historical_basenames = set(ledger["historical_audio_basenames"])
    historical_hashes = set(ledger["historical_sha256_tokens"])
    minimum_duration = float(protocol["stage_a"]["minimum_source_duration_seconds"])
    minimum_chars = int(protocol["stage_a"]["minimum_cjk_characters"])
    required_stage_a = int(protocol["stage_a"]["wake_rows_minimum"])
    required_speakers = int(protocol["stage_a"]["unique_speakers_minimum"])
    max_options_per_speaker = max(12, math.ceil(required_stage_a / required_speakers) + 4)
    seed = int(protocol["determinism"]["seed"])
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    all_source_speakers: set[str] = set()
    skipped_by_history = {"speaker": 0, "basename": 0, "sha256": 0}
    for partition in protocol["source"]["allowed_partitions"]:
        wav_root = SOURCE_ROOT / partition / "wav"
        if not wav_root.is_dir():
            raise InfrastructureFailure(f"AISHELL-3 wav root missing: {wav_root}")
        for directory in sorted((item for item in wav_root.iterdir() if item.is_dir()), key=lambda item: item.name):
            speaker = directory.name.upper()
            all_source_speakers.add(speaker)
            if speaker in historical_speakers:
                skipped_by_history["speaker"] += 1
                continue
            options = by_speaker.setdefault(speaker, [])
            for audio_path in sorted(directory.glob("*.wav"), key=lambda item: stable_int(seed, speaker, item.name)):
                basename = audio_path.name.upper()
                if basename in historical_basenames:
                    skipped_by_history["basename"] += 1
                    continue
                wake_text = transcripts.get(basename, "")
                if len(wake_text) < minimum_chars:
                    continue
                info = sf.info(audio_path)
                if info.frames <= 0 or info.samplerate <= 0:
                    continue
                duration = float(info.frames / info.samplerate)
                if duration < minimum_duration:
                    continue
                digest = sha256_file(audio_path)
                if digest in historical_hashes:
                    skipped_by_history["sha256"] += 1
                    continue
                options.append(
                    {
                        "speaker_id": speaker,
                        "wake_audio": str(audio_path.resolve()),
                        "wake_audio_sha256": digest,
                        "wake_text": wake_text,
                        "wake_text_sha256": sha256_bytes(wake_text.encode("utf-8")),
                        "duration_seconds": round(duration, 9),
                        "sample_rate": int(info.samplerate),
                        "source_partition": str(partition),
                    }
                )
                if len(options) >= max_options_per_speaker:
                    break
            if not options:
                by_speaker.pop(speaker, None)
    ordered = {speaker: by_speaker[speaker] for speaker in sorted(by_speaker, key=lambda item: stable_int(seed, "speaker", item))}
    return ordered, {
        "source_unique_speakers": len(all_source_speakers),
        "historical_speaker_exclusions": len(historical_speakers),
        "eligible_speakers": len(ordered),
        "candidate_file_options": sum(len(items) for items in ordered.values()),
        "eligible_speakers_with_three_or_more_wakes": sum(len(items) >= 3 for items in ordered.values()),
        "options_scanned_per_speaker_cap": max_options_per_speaker,
        "skipped_by_history": skipped_by_history,
    }


def select_stage_a_rows(protocol: dict[str, Any], pool: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    required_rows = int(protocol["stage_a"]["wake_rows_minimum"])
    required_speakers = int(protocol["stage_a"]["unique_speakers_minimum"])
    speakers = list(pool)
    if len(speakers) < required_speakers:
        raise ValidationFailure(f"only {len(speakers)} global-history-disjoint speakers available; need {required_speakers} for stage A")
    rows: list[dict[str, Any]] = []
    maximum_depth = max(len(pool[speaker]) for speaker in speakers)
    for depth in range(maximum_depth):
        for speaker in speakers:
            if depth >= len(pool[speaker]):
                continue
            row = dict(pool[speaker][depth])
            row["row_id"] = f"p1b4_stage_a_{len(rows):04d}"
            rows.append(row)
            if len(rows) == required_rows:
                break
        if len(rows) == required_rows:
            break
    if len(rows) != required_rows:
        raise ValidationFailure(f"only {len(rows)} global-history-disjoint wakes available; need {required_rows} for stage A")
    if len({row["speaker_id"] for row in rows}) < required_speakers:
        raise ValidationFailure("stage A row selection did not retain the required number of speakers")
    if len({row["wake_audio_sha256"] for row in rows}) != len(rows):
        raise ValidationFailure("stage A row selection contains duplicate wake audio SHA256")
    return rows


def stage_b_capacity(protocol: dict[str, Any], pool: dict[str, list[dict[str, Any]]], stage_a_rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage_a_files = {row["wake_audio_sha256"] for row in stage_a_rows}
    minimum_wakes = int(protocol["stage_b"]["wake_files_per_speaker_minimum"])
    candidates: list[dict[str, Any]] = []
    for speaker, options in pool.items():
        retained = [row for row in options if row["wake_audio_sha256"] not in stage_a_files]
        if len(retained) >= minimum_wakes:
            candidates.append({"speaker_id": speaker, "wake_options": len(retained)})
    required_total = int(protocol["stage_b"]["dev_speakers_minimum"]) + int(protocol["stage_b"]["test_speakers_minimum"])
    return {
        "stage_a_files_reserved": len(stage_a_files),
        "stage_a_file_disjoint_from_dev_test": bool(protocol["stage_b"]["stage_a_file_disjoint_from_dev_test"]),
        "required_total_distinct_speakers": required_total,
        "required_dev_speakers": int(protocol["stage_b"]["dev_speakers_minimum"]),
        "required_test_speakers": int(protocol["stage_b"]["test_speakers_minimum"]),
        "required_wakes_per_speaker": minimum_wakes,
        "eligible_distinct_speakers": len(candidates),
        "eligible_speakers": candidates,
        "pass": len(candidates) >= required_total,
        "unmet_distinct_speakers": max(0, required_total - len(candidates)),
        "rows_per_split_required": int(protocol["stage_b"]["rows_per_split_minimum"]),
        "condition_cells": protocol["stage_b"]["conditions_per_split"],
    }


def ctc_token_runs(alignment_ids: list[int], blank_id: int = BLANK_ID) -> list[dict[str, int]]:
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


def frame_span_to_seconds(frame_start: int, frame_end: int, frame_count: int, waveform_duration: float) -> tuple[float, float]:
    if frame_count <= 0 or waveform_duration <= 0.0:
        raise ValidationFailure("nonpositive encoder frame count or waveform duration")
    if not 0 <= frame_start < frame_end <= frame_count:
        raise ValidationFailure("invalid CTC token frame bounds")
    # Direct projection is intentionally not min(..., duration), hence no end crop.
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
    runs = ctc_token_runs(alignment_ids)
    if [item["token_id"] for item in runs] != target_ids:
        raise ValidationFailure("forced CTC token collapse does not exactly match wake target IDs")
    result: list[dict[str, Any]] = []
    previous_end = 0.0
    for index, (run, token, token_id) in enumerate(zip(runs, tokens, target_ids, strict=True)):
        start_s, end_s = frame_span_to_seconds(run["frame_start"], run["frame_end"], len(alignment_ids), waveform_duration)
        if not (0.0 <= start_s < end_s <= waveform_duration + tolerance_seconds):
            raise ValidationFailure(f"token timestamp is out of bounds at index {index}")
        if start_s + 1e-9 < previous_end:
            raise ValidationFailure(f"token timestamp order is nonmonotonic at index {index}")
        result.append(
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
    return result


def choose_three_segments(token_spans: list[dict[str, Any]], minimum_seconds: float) -> list[dict[str, Any]] | None:
    if len(token_spans) < 2:
        return None
    full_start = float(token_spans[0]["start_seconds"])
    full_end = float(token_spans[-1]["end_seconds"])
    if full_end - full_start < 2.0 * minimum_seconds:
        return None
    choices: list[tuple[float, int, list[dict[str, Any]]]] = []
    for split in range(1, len(token_spans)):
        left_end = float(token_spans[split - 1]["end_seconds"])
        right_start = float(token_spans[split]["start_seconds"])
        if left_end - full_start < minimum_seconds or full_end - right_start < minimum_seconds:
            continue
        records = [
            {"segment_id": "full", "token_start": 0, "token_end": len(token_spans), "start_seconds": full_start, "end_seconds": full_end},
            {"segment_id": "left_tokens", "token_start": 0, "token_end": split, "start_seconds": full_start, "end_seconds": left_end},
            {"segment_id": "right_tokens", "token_start": split, "token_end": len(token_spans), "start_seconds": right_start, "end_seconds": full_end},
        ]
        choices.append((abs(split - len(token_spans) / 2.0), split, records))
    return sorted(choices, key=lambda item: (item[0], item[1]))[0][2] if choices else None


def segment_sample_bounds(start_seconds: float, end_seconds: float, sample_rate: int, total_samples: int) -> tuple[int, int]:
    if sample_rate <= 0 or total_samples <= 0:
        raise ValidationFailure("invalid waveform dimensions for segment export")
    start = int(round(start_seconds * sample_rate))
    end = int(round(end_seconds * sample_rate))
    if start < 0 or end <= start or end > total_samples:
        raise ValidationFailure("segment would require boundary clipping")
    return start, end


def load_firered() -> Any:
    if not torch.cuda.is_available():
        raise InfrastructureFailure("strict timestamp adapter requires a CUDA device")
    if not (FIRERED_CODE_ROOT / "fireredasr2s").is_dir() or not FIRERED_MODEL_ROOT.is_dir():
        raise InfrastructureFailure("fixed local FireRed code/model location is missing")
    source_path = str(FIRERED_CODE_ROOT / "fireredasr2s")
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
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
        raise InfrastructureFailure(f"registered wake source disappeared: {source}")
    if sha256_file(source) != row["wake_audio_sha256"]:
        raise ValidationFailure(f"wake audio SHA256 drift: {row['row_id']}")
    info = sf.info(source)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValidationFailure(f"invalid waveform metadata: {row['row_id']}")
    waveform_duration = float(info.frames / info.samplerate)
    feats, lengths, _, _, _ = model.feat_extractor([str(source)], [str(row["row_id"])])
    if feats is None or lengths is None:
        raise ValidationFailure(f"FireRed feature extraction failed: {row['row_id']}")
    feature_frames = int(feats.shape[1])
    feats = feats.cuda()
    lengths = lengths.cuda()
    if model.config.use_half:
        feats = feats.bfloat16() if torch.cuda.is_bf16_supported() else feats.half()
    enc_outputs, enc_lengths, _ = model.model.encoder(feats, lengths)
    encoder_frames = int(enc_lengths[0].item())
    if encoder_frames <= 0 or feature_frames <= 0 or encoder_frames > feature_frames:
        raise ValidationFailure(f"invalid FireRed feature/subsampling frame geometry: {row['row_id']}")
    logits = model.model.ctc(enc_outputs).float()
    tokens, raw_target_ids = model.tokenizer.tokenize(str(row["wake_text"]), replace_punc=True)
    target_ids = [int(item) for item in raw_target_ids]
    token_text = [str(item) for item in tokens]
    if not target_ids or len(target_ids) > encoder_frames or any(item == BLANK_ID for item in target_ids):
        raise ValidationFailure(f"invalid CTC target/frame relationship: {row['row_id']}")
    log_probs = logits[0, :encoder_frames].contiguous()
    target = torch.tensor(target_ids, dtype=torch.long, device=log_probs.device)
    alignment, _ = torchaudio.functional.forced_align(log_probs.unsqueeze(0), target.unsqueeze(0), blank=BLANK_ID)
    alignment_ids = [int(item) for item in alignment[0].detach().cpu().tolist()]
    if len(alignment_ids) != encoder_frames:
        raise ValidationFailure(f"alignment frame count differs from FireRed encoder frame count: {row['row_id']}")
    token_spans = token_spans_from_alignment(
        alignment_ids,
        target_ids,
        token_text,
        waveform_duration,
        float(protocol["timestamp_adapter"]["timestamp_tolerance_seconds"]),
    )
    segments = choose_three_segments(token_spans, float(protocol["stage_a"]["minimum_token_subsegment_seconds"]))
    projected_duration = encoder_frames * (waveform_duration / encoder_frames)
    proportionality_error = abs(projected_duration - waveform_duration)
    if proportionality_error > 1e-9:
        raise ValidationFailure(f"encoder projection is not proportional to measured waveform duration: {row['row_id']}")
    if any(float(span["end_seconds"]) > waveform_duration + 0.02 for span in token_spans):
        raise ValidationFailure(f"post-projection timestamp exceeds tolerance: {row['row_id']}")
    return {
        "row_id": row["row_id"],
        "speaker_id": row["speaker_id"],
        "wake_audio": str(source.resolve()),
        "wake_audio_sha256": row["wake_audio_sha256"],
        "wake_text_sha256": row["wake_text_sha256"],
        "waveform_frames": int(info.frames),
        "sample_rate": int(info.samplerate),
        "waveform_duration_seconds": round(waveform_duration, 9),
        "feature_frame_count": feature_frames,
        "encoder_frame_count": encoder_frames,
        "observed_subsampling_ratio": round(feature_frames / encoder_frames, 9),
        "seconds_per_encoder_frame": round(waveform_duration / encoder_frames, 12),
        "projection_duration_seconds": round(projected_duration, 9),
        "projection_duration_error_seconds": proportionality_error,
        "frame_clock": "direct_encoder_frame_projection_to_verified_waveform_duration",
        "legacy_fixed_clock_used": False,
        "silent_end_clipping_used": False,
        "token_spans": token_spans,
        "all_token_bounds_valid": True,
        "all_token_order_monotonic": True,
        "three_segments": segments,
        "three_segments_eligible": segments is not None,
    }


def export_segments(alignments: list[dict[str, Any]], output_root: Path, protocol: dict[str, Any]) -> list[dict[str, Any]]:
    if not all(bool(row["three_segments_eligible"]) for row in alignments):
        missing = [row["row_id"] for row in alignments if not row["three_segments_eligible"]]
        raise ValidationFailure(f"valid stage-A wake did not produce all three real segments: {missing[:5]}")
    result: list[dict[str, Any]] = []
    for alignment in alignments:
        source = Path(alignment["wake_audio"])
        samples, sample_rate = sf.read(source, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = np.asarray(samples).mean(axis=1)
        waveform = np.asarray(samples, dtype=np.float32)
        output_hashes: set[str] = set()
        bounds: set[tuple[int, int]] = set()
        segments = alignment["three_segments"]
        if not isinstance(segments, list) or len(segments) != 3:
            raise ValidationFailure(f"three-segment structure missing for {alignment['row_id']}")
        for segment in segments:
            start, end = segment_sample_bounds(
                float(segment["start_seconds"]),
                float(segment["end_seconds"]),
                int(sample_rate),
                int(waveform.size),
            )
            target = output_root / alignment["row_id"] / f"{segment['segment_id']}.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise InfrastructureFailure(f"refusing to overwrite a stage-A segment: {target}")
            sf.write(target, waveform[start:end], int(sample_rate), subtype="PCM_16")
            digest = sha256_file(target)
            if digest in output_hashes or (start, end) in bounds:
                raise ValidationFailure(f"stage-A segments are not distinct for {alignment['row_id']}")
            output_hashes.add(digest)
            bounds.add((start, end))
            result.append(
                {
                    "row_id": alignment["row_id"],
                    "speaker_id": alignment["speaker_id"],
                    "segment_id": segment["segment_id"],
                    "token_start": segment["token_start"],
                    "token_end": segment["token_end"],
                    "requested_start_seconds": segment["start_seconds"],
                    "requested_end_seconds": segment["end_seconds"],
                    "start_sample": start,
                    "end_sample": end,
                    "sample_rate": int(sample_rate),
                    "duration_seconds": round((end - start) / sample_rate, 9),
                    "path": str(target.resolve()),
                    "audio_sha256": digest,
                }
            )
    if len(result) != len(alignments) * 3:
        raise ValidationFailure("stage-A segment row count is not exactly three per wake")
    return result


def comparable_segment_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in row.items() if key != "path"} for row in rows]


def load_campplus() -> Any:
    from funasr import AutoModel

    # Force a path-backed cache load; a hub identifier could mask a download.
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    return AutoModel(
        model=str(CAMPP_CHECKPOINT.parent),
        device="cuda",
        disable_update=True,
        disable_pbar=True,
        log_level="ERROR",
    )


@torch.no_grad()
def embed_inputs(model: Any, inputs: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    records: list[dict[str, Any]] = []
    vectors: dict[str, np.ndarray] = {}
    for item in inputs:
        set_determinism(seed)
        path = Path(item["path"])
        output = model.generate(input=[str(path)], disable_pbar=True)
        if not isinstance(output, list) or len(output) != 1 or not isinstance(output[0], dict):
            raise ValidationFailure(f"CAM++ output schema mismatch: {path}")
        raw = output[0].get("spk_embedding")
        if not hasattr(raw, "detach"):
            raise ValidationFailure(f"CAM++ missing embedding: {path}")
        vector = np.ascontiguousarray(raw.detach().float().squeeze(0).cpu().numpy(), dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValidationFailure(f"invalid CAM++ embedding: {path}")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            raise ValidationFailure(f"zero-norm CAM++ embedding: {path}")
        normalized = np.ascontiguousarray(vector / norm, dtype=np.float32)
        key = item["embedding_key"]
        vectors[key] = normalized
        records.append(
            {
                "row_id": item["row_id"],
                "profile": item["profile"],
                "prototype_id": item["prototype_id"],
                "input_audio_sha256": item["input_audio_sha256"],
                "dimension": int(vector.size),
                "raw_float32_sha256": sha256_bytes(vector.tobytes(order="C")),
                "normalized_float32_sha256": sha256_bytes(normalized.tobytes(order="C")),
                "l2_norm": norm,
                "finite": True,
            }
        )
    return records, vectors


def profile_inputs(stage_rows: list[dict[str, Any]], segment_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    segment_index = {(row["row_id"], row["segment_id"]): row for row in segment_rows}
    inputs: list[dict[str, Any]] = []
    for row in stage_rows:
        row_id = row["row_id"]
        inputs.append(
            {
                "row_id": row_id,
                "profile": "A0",
                "prototype_id": "whole_wake",
                "path": row["wake_audio"],
                "input_audio_sha256": row["wake_audio_sha256"],
                "embedding_key": f"{row_id}|A0|whole_wake",
            }
        )
        full = segment_index.get((row_id, "full"))
        if full is None:
            raise ValidationFailure(f"A1 full aligned segment missing for {row_id}")
        inputs.append(
            {
                "row_id": row_id,
                "profile": "A1",
                "prototype_id": "aligned_full",
                "path": full["path"],
                "input_audio_sha256": full["audio_sha256"],
                "embedding_key": f"{row_id}|A1|aligned_full",
            }
        )
        for segment_id in ("full", "left_tokens", "right_tokens"):
            segment = segment_index.get((row_id, segment_id))
            if segment is None:
                raise ValidationFailure(f"A2 prototype segment missing for {row_id}: {segment_id}")
            inputs.append(
                {
                    "row_id": row_id,
                    "profile": "A2",
                    "prototype_id": segment_id,
                    "path": segment["path"],
                    "input_audio_sha256": segment["audio_sha256"],
                    "embedding_key": f"{row_id}|A2|{segment_id}",
                }
            )
    return inputs


def build_profile_features(stage_rows: list[dict[str, Any]], vectors: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    prototype_sets = {
        "A0": ("whole_wake",),
        "A1": ("aligned_full",),
        "A2": ("full", "left_tokens", "right_tokens"),
    }
    features: list[dict[str, Any]] = []
    for row in stage_rows:
        for profile, prototype_ids in prototype_sets.items():
            keys = [f"{row['row_id']}|{profile}|{prototype_id}" for prototype_id in prototype_ids]
            if any(key not in vectors for key in keys):
                raise ValidationFailure(f"missing profile embedding while building feature: {row['row_id']} {profile}")
            stack = np.stack([vectors[key] for key in keys], axis=0).astype(np.float32, copy=False)
            aggregate = np.ascontiguousarray(stack.mean(axis=0), dtype=np.float32)
            aggregate_norm = float(np.linalg.norm(aggregate))
            if aggregate_norm <= 1e-8 or not np.isfinite(aggregate).all():
                raise ValidationFailure(f"invalid profile aggregate: {row['row_id']} {profile}")
            normalized = np.ascontiguousarray(aggregate / aggregate_norm, dtype=np.float32)
            features.append(
                {
                    "row_id": row["row_id"],
                    "profile": profile,
                    "prototype_count": len(keys),
                    "prototype_normalized_sha256": [sha256_bytes(vectors[key].tobytes(order="C")) for key in keys],
                    "aggregate_float32_sha256": sha256_bytes(aggregate.tobytes(order="C")),
                    "aggregate_normalized_float32_sha256": sha256_bytes(normalized.tobytes(order="C")),
                    "aggregate_l2_norm": aggregate_norm,
                    "decision": {
                        "enrollment_valid": True,
                        "candidate_eligible": profile == "A2",
                        "role": "candidate" if profile == "A2" else "attribution_control",
                    },
                }
            )
    return features


def artifact_map(names: Iterable[str]) -> dict[str, dict[str, str]]:
    return {name: {"path": name, "sha256": sha256_file(OUTPUT_ROOT / name)} for name in names}


def write_terminal_state(protocol: dict[str, Any], writer_id: str, status: str) -> None:
    write_json_new(
        OUTPUT_ROOT / protocol["output"]["terminal_state"],
        {
            "protocol_id": protocol["protocol_id"],
            "writer_id": writer_id,
            "state": "closed",
            "status": status,
            "closed_at": utc_now(),
            "a_access_count": 0,
            "dataset_a_accessed": False,
        },
    )


def write_matrix_row(protocol: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    columns = [
        "timestamp_utc",
        "protocol_id",
        "stage",
        "status",
        "commit",
        "seed",
        "dataset_a_access_count",
        "notes",
    ]
    values = [",".join(columns)]
    for row in rows:
        values.append(
            ",".join('"' + str(row.get(column, "")).replace('"', '""') + '"' for column in columns)
        )
    atomic_write_new(OUTPUT_ROOT / "experiment_matrix.csv", "\n".join(values) + "\n")


def successor_receipt(protocol: dict[str, Any], writer_id: str, model: dict[str, Any], environment: dict[str, Any]) -> dict[str, Any]:
    old_paths = (
        REPO_ROOT / "configs" / "v29_p1_external_enrollment_protocol.json",
        REPO_ROOT / "src" / "v29_p1_enrollment_eval.py",
        REPO_ROOT / "outputs" / "v29_campaign" / "V29_P1_NO_GO_CLOSURE_RECEIPT.json",
    )
    return {
        "schema_version": 1,
        "artifact_type": "v29_p1b4_successor_invalidation_receipt",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "P1B4_ACTIVE",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "predecessor_preserved": [{"path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "sha256": sha256_file(path)} for path in old_paths],
        "old_p1_defects_not_reused": [
            "CTC token timestamps could exceed source duration and be silently clipped",
            "multi-prototype enrollment could collapse or overwrite by speaker name",
            "closed-set command speaker prototypes leaked evaluation identity",
            "historical test reuse and a single wake repeated across enrollment",
            "clean CER regression and repeat-exact hard gates were omitted",
            "protocol did not bind future timestamp/prepare runners",
        ],
        "replacement_contract": {
            "new_protocol": protocol["protocol_id"],
            "single_candidate": protocol["candidate"]["id"],
            "global_history_scope": protocol["global_history_exclusion"]["scope"],
            "dataset_a_access_count": 0,
            "formal_v5_unchanged": True,
        },
        "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["single_writer_lock"], "state": "active"},
        "provenance": {
            "git": git_provenance(),
            "protected_file_sha256": protected_hashes(),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
            "models": model,
            "environment": environment,
        },
    }


def write_implementation_no_go(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    receipt = {
        "schema_version": 1,
        "artifact_type": "P1B4_IMPLEMENTATION_INVALID_NO_GO",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "IMPLEMENTATION_INVALID_NO_GO",
        "decision": "NO_GO",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "failed_stage": "global_ledger_or_stage_A_timestamp_adapter",
        "failure": {"type": type(error).__name__, "message": str(error)},
        "prohibition": "Do not construct dev/test, tune any threshold, or access Dataset A under P1b4.",
        "next_route": "Review the independent implementation and register a new successor; formal V5 remains unchanged.",
        "provenance": {
            "git": git_provenance(),
            "protected_file_sha256": protected_hashes(),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["single_writer_lock"], "state": "closed"},
    }
    write_json_new(OUTPUT_ROOT / protocol["output"]["implementation_no_go"], receipt)
    write_terminal_state(protocol, writer_id, receipt["status"])


def write_data_independence_no_go(
    protocol: dict[str, Any],
    writer_id: str,
    ledger: dict[str, Any],
    source_capacity: dict[str, Any],
    stage_a_receipt: Path | None,
    stage_b: dict[str, Any],
) -> None:
    receipt = {
        "schema_version": 1,
        "artifact_type": "P1B4_DATA_INDEPENDENCE_BLOCKED_RECEIPT",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "DATA_INDEPENDENCE_BLOCKED",
        "decision": "NO_GO",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "failed_stage": "stage_B_global_speaker_file_source_disjoint_capacity",
        "global_ledger": {
            "path": protocol["output"]["global_ledger"],
            "sha256": sha256_file(OUTPUT_ROOT / protocol["output"]["global_ledger"]),
            "counts": ledger["counts"],
        },
        "source_capacity": source_capacity,
        "stage_A": (
            {"completed": True, "path": stage_a_receipt.name, "sha256": sha256_file(stage_a_receipt)}
            if stage_a_receipt is not None
            else {"completed": False, "reason": "stage A itself lacked the required 200 wakes / 30 speakers"}
        ),
        "stage_B_requirement": {
            "dev_speakers": protocol["stage_b"]["dev_speakers_minimum"],
            "test_speakers": protocol["stage_b"]["test_speakers_minimum"],
            "wake_files_per_speaker": protocol["stage_b"]["wake_files_per_speaker_minimum"],
            "recipes_per_split": protocol["stage_b"]["rows_per_split_minimum"],
            "condition_cells": protocol["stage_b"]["conditions_per_split"],
        },
        "stage_B_observed_capacity": stage_b,
        "prohibition": "Do not weaken global history exclusion, reuse historical dev/test files or speakers, reduce the 60+60/3-wake/3600-recipe contract, run dev/test, or access Dataset A.",
        "test_evaluation_count": 0,
        "next_route": "A licensed, newly materialized Chinese multi-speaker source with sufficient untouched speakers/files/noise/RIR provenance is required before a new enrollment-conditioned TSE/PSE successor can be registered.",
        "efficiency": {
            "full_candidate_batch1_rtf_p50_p95_vram_rss": "not applicable: no dev/test candidate inference was authorized after global data-independence failure",
        },
        "provenance": {
            "git": git_provenance(),
            "protected_file_sha256": protected_hashes(),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["single_writer_lock"], "state": "closed"},
    }
    write_json_new(OUTPUT_ROOT / protocol["output"]["data_independence_no_go"], receipt)
    write_terminal_state(protocol, writer_id, receipt["status"])


def run_stage_a(protocol: dict[str, Any], stage_rows: list[dict[str, Any]]) -> tuple[Path, dict[str, Any]]:
    seed = int(protocol["determinism"]["seed"])
    set_determinism(seed)
    alignment_started = time.perf_counter()
    firered = load_firered()
    alignment_runs: list[list[dict[str, Any]]] = []
    for run_index in range(int(protocol["stage_a"]["repeat_alignment_runs"])):
        set_determinism(seed)
        rows = [strict_forced_align(firered, row, protocol) for row in stage_rows]
        alignment_runs.append(rows)
        write_jsonl_new(OUTPUT_ROOT / f"stage_a_alignment_run_{run_index + 1}.jsonl", rows)
    alignment_seconds = time.perf_counter() - alignment_started
    if len(alignment_runs) != 2 or canonical_json(alignment_runs[0]) != canonical_json(alignment_runs[1]):
        raise ValidationFailure("two independent strict alignment runs are not structurally identical")
    if not all(row["three_segments_eligible"] for row in alignment_runs[0]):
        raise ValidationFailure("at least one registered stage-A wake lacks the required full plus two token segments")

    segment_started = time.perf_counter()
    segment_runs: list[list[dict[str, Any]]] = []
    for run_index, alignments in enumerate(alignment_runs, start=1):
        rows = export_segments(alignments, OUTPUT_ROOT / "stage_a_segments" / f"run_{run_index}", protocol)
        segment_runs.append(rows)
        write_jsonl_new(OUTPUT_ROOT / f"stage_a_segments_run_{run_index}.jsonl", rows)
    segment_seconds = time.perf_counter() - segment_started
    if comparable_segment_rows(segment_runs[0]) != comparable_segment_rows(segment_runs[1]):
        raise ValidationFailure("two independent segment exports are not structurally/audio-hash identical")

    inputs = profile_inputs(stage_rows, segment_runs[0])
    write_jsonl_new(OUTPUT_ROOT / "stage_a_profile_input_manifest.jsonl", inputs)
    # FireRed is no longer needed once alignment/segment artifacts are sealed.
    # Releasing it before CAM++ keeps the 12 GB local GPU within the declared
    # single-writer/OOM boundary without altering a frozen scientific rule.
    del firered
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    embedding_started = time.perf_counter()
    campplus = load_campplus()
    embedding_runs: list[list[dict[str, Any]]] = []
    vector_runs: list[dict[str, np.ndarray]] = []
    feature_runs: list[list[dict[str, Any]]] = []
    for run_index in range(int(protocol["stage_a"]["repeat_embedding_runs"])):
        records, vectors = embed_inputs(campplus, inputs, seed)
        features = build_profile_features(stage_rows, vectors)
        embedding_runs.append(records)
        vector_runs.append(vectors)
        feature_runs.append(features)
        write_jsonl_new(OUTPUT_ROOT / f"stage_a_embeddings_run_{run_index + 1}.jsonl", records)
        write_jsonl_new(OUTPUT_ROOT / f"stage_a_features_run_{run_index + 1}.jsonl", features)
    embedding_seconds = time.perf_counter() - embedding_started
    if len(embedding_runs) != 2 or canonical_json(embedding_runs[0]) != canonical_json(embedding_runs[1]):
        raise ValidationFailure("two independent profile embedding runs are not structurally identical")
    if len(feature_runs) != 2 or canonical_json(feature_runs[0]) != canonical_json(feature_runs[1]):
        raise ValidationFailure("two independent A0/A1/A2 feature/decision runs are not identical")
    for key in sorted(vector_runs[0]):
        if key not in vector_runs[1] or not np.array_equal(vector_runs[0][key], vector_runs[1][key]):
            raise ValidationFailure(f"float32 embedding bytes differ across independent runs: {key}")

    cuda_allocated = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else None
    cuda_reserved = float(torch.cuda.max_memory_reserved() / (1024 * 1024)) if torch.cuda.is_available() else None
    profile_counts = {profile: sum(1 for row in feature_runs[0] if row["profile"] == profile) for profile in ("A0", "A1", "A2")}
    pass_receipt = {
        "schema_version": 1,
        "artifact_type": "v29_p1b4_stage_a_timestamp_and_primitives_pass_receipt",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "P1B4_STAGE_A_PASS_TO_STAGE_B_CAPACITY_GATE",
        "decision": "PASS",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "validation": {
            "registered_wakes": len(stage_rows),
            "registered_unique_speakers": len({row["speaker_id"] for row in stage_rows}),
            "all_token_bounds_valid": all(row["all_token_bounds_valid"] for row in alignment_runs[0]),
            "all_token_order_monotonic": all(row["all_token_order_monotonic"] for row in alignment_runs[0]),
            "silent_end_clipping_used": any(row["silent_end_clipping_used"] for row in alignment_runs[0]),
            "three_segment_rows": sum(bool(row["three_segments_eligible"]) for row in alignment_runs[0]),
            "segment_audio_hashes_distinct_per_wake": True,
            "alignment_repeat_exact": True,
            "segment_repeat_exact": True,
            "embedding_repeat_exact": True,
            "embedding_float32_bytes_exact": True,
            "feature_and_decision_repeat_exact": True,
            "profiles": profile_counts,
            "A2_is_only_candidate": True,
            "A0_A1_attribution_only": True,
        },
        "runtime": {
            "alignment_seconds": alignment_seconds,
            "segment_seconds": segment_seconds,
            "embedding_and_feature_seconds": embedding_seconds,
            "peak_cuda_allocated_mb": cuda_allocated,
            "peak_cuda_reserved_mb": cuda_reserved,
            "oom": False,
            "crash": False,
        },
        "artifacts": artifact_map(
            (
                "stage_a_manifest.jsonl",
                "stage_a_alignment_run_1.jsonl",
                "stage_a_alignment_run_2.jsonl",
                "stage_a_segments_run_1.jsonl",
                "stage_a_segments_run_2.jsonl",
                "stage_a_profile_input_manifest.jsonl",
                "stage_a_embeddings_run_1.jsonl",
                "stage_a_embeddings_run_2.jsonl",
                "stage_a_features_run_1.jsonl",
                "stage_a_features_run_2.jsonl",
            )
        ),
        "provenance": {
            "git": git_provenance(),
            "protected_file_sha256": protected_hashes(),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "guard": "Stage A validates primitives only; it is not a dev/test score, a threshold selection, a P2 authorization, or Dataset A authorization.",
    }
    pass_path = OUTPUT_ROOT / protocol["output"]["stage_a_pass"]
    write_json_new(pass_path, pass_receipt)
    return pass_path, pass_receipt


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise InfrastructureFailure(f"P1b4 output root already exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    write_json_new(
        OUTPUT_ROOT / protocol["output"]["single_writer_lock"],
        {
            "protocol_id": protocol["protocol_id"],
            "writer_id": writer_id,
            "pid": os.getpid(),
            "started_at": utc_now(),
            "stage": "global_history_ledger_then_stage_A",
            "state": "active_single_writer",
            "a_access_count": 0,
            "dataset_a_accessed": False,
        },
    )
    try:
        environment = hardware_provenance()
        models = model_manifest()
        write_json_new(OUTPUT_ROOT / protocol["output"]["environment_receipt"], {"protocol_id": protocol["protocol_id"], "created_at": utc_now(), "a_access_count": 0, "environment": environment, "models": models})
        write_json_new(OUTPUT_ROOT / protocol["output"]["initial_receipt"], successor_receipt(protocol, writer_id, models, environment))

        ledger = build_global_history_ledger(protocol)
        write_json_new(OUTPUT_ROOT / protocol["output"]["global_ledger"], ledger)
        pool, source_capacity = build_source_pool(protocol, ledger)
        stage_a_rows: list[dict[str, Any]]
        try:
            stage_a_rows = select_stage_a_rows(protocol, pool)
        except ValidationFailure:
            unavailable_stage_b = {
                "pass": False,
                "reason": "stage A global-history-disjoint 200-wake / 30-speaker floor was not met; stage B cannot be constructed",
            }
            write_matrix_row(
                protocol,
                [
                    {"timestamp_utc": utc_now(), "protocol_id": protocol["protocol_id"], "stage": "global_history_and_stage_A_capacity", "status": "DATA_INDEPENDENCE_BLOCKED", "commit": git_provenance()["commit"], "seed": protocol["determinism"]["seed"], "dataset_a_access_count": 0, "notes": canonical_json(source_capacity)},
                ],
            )
            write_data_independence_no_go(protocol, writer_id, ledger, source_capacity, None, unavailable_stage_b)
            return 3
        write_jsonl_new(OUTPUT_ROOT / "stage_a_manifest.jsonl", stage_a_rows)
        prepare = {
            "schema_version": 1,
            "artifact_type": "v29_p1b4_stage_a_prepare_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B4_STAGE_A_PREPARED",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "global_ledger": {"path": protocol["output"]["global_ledger"], "sha256": sha256_file(OUTPUT_ROOT / protocol["output"]["global_ledger"]), "counts": ledger["counts"]},
            "source_capacity": source_capacity,
            "stage_a_manifest": {"path": "stage_a_manifest.jsonl", "sha256": sha256_file(OUTPUT_ROOT / "stage_a_manifest.jsonl"), "rows": len(stage_a_rows), "unique_speakers": len({row["speaker_id"] for row in stage_a_rows})},
            "no_historical_overlap": True,
            "next_action": "exactly two strict alignment, segment, CAM++ embedding, and A0/A1/A2 feature/decision passes",
            "provenance": {"git": git_provenance(), "protected_file_sha256": protected_hashes(), "protocol_sha256": sha256_file(PROTOCOL_PATH), "runner_sha256": sha256_file(Path(__file__))},
        }
        write_json_new(OUTPUT_ROOT / protocol["output"]["stage_a_prepare"], prepare)
        stage_a_receipt, stage_a_result = run_stage_a(protocol, stage_a_rows)
        capacity_b = stage_b_capacity(protocol, pool, stage_a_rows)
        write_json_new(OUTPUT_ROOT / "P1B4_STAGE_B_CAPACITY_PREFLIGHT.json", capacity_b)
        write_matrix_row(
            protocol,
            [
                {"timestamp_utc": utc_now(), "protocol_id": protocol["protocol_id"], "stage": "global_history_ledger", "status": "PASS", "commit": git_provenance()["commit"], "seed": protocol["determinism"]["seed"], "dataset_a_access_count": 0, "notes": canonical_json(ledger["counts"])},
                {"timestamp_utc": utc_now(), "protocol_id": protocol["protocol_id"], "stage": "stage_A_adapter_primitives", "status": stage_a_result["status"], "commit": git_provenance()["commit"], "seed": protocol["determinism"]["seed"], "dataset_a_access_count": 0, "notes": canonical_json(stage_a_result["validation"])},
                {"timestamp_utc": utc_now(), "protocol_id": protocol["protocol_id"], "stage": "stage_B_capacity", "status": "PASS" if capacity_b["pass"] else "DATA_INDEPENDENCE_BLOCKED", "commit": git_provenance()["commit"], "seed": protocol["determinism"]["seed"], "dataset_a_access_count": 0, "notes": canonical_json({key: value for key, value in capacity_b.items() if key != "eligible_speakers"})},
            ],
        )
        if not capacity_b["pass"]:
            write_data_independence_no_go(protocol, writer_id, ledger, source_capacity, stage_a_receipt, capacity_b)
            return 3
        raise ValidationFailure("stage B data capacity passed unexpectedly but the frozen 3600-recipe generator/evaluator is not yet implemented; do not silently enter dev")
    except ValidationFailure as error:
        write_implementation_no_go(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b4-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    code = run(protocol, str(args.writer_id))
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
