"""Build the explicitly non-submittable V39 Dataset-A-fit replay package.

The package reproduces the frozen Dataset A score from cached candidates and
Qwen embeddings.  It is intentionally not an end-to-end hidden-test runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("D:/XH-202615_UPLOAD_PACKAGES/XH-202615_V39_A_FIT_2026-08-17_NON_SUBMITTABLE")
V36_PACKAGE = Path("D:/XH-202615_UPLOAD_PACKAGES/XH-202615_V36_2026-08-17")
V39_ROOT = ROOT / "outputs/v39_qwen_semantic_gate_a_tuned"
REPLAY_ROOT = V39_ROOT / "package_replay_20260817"
MODEL_ZIPS = {
    "02_model_v5.zip": "602800E21941ABB2C33913B27E59A011802C32D7ADC0461477AAAE8AADEE3594",
    "03_model_firered.zip": "562B9CEE4E2F7A15CE2AFAD4A046E463FCFB5A938548CE145EE1B7FAADAE5E9D",
    "04_model_qwen35.zip": "042F442CEC6F5C9074B19668BF053DED2E1CBB7A94394ED7ACC745367E611416",
}
PROTECTED_HASHES = {
    "src/infer.py": "09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B",
    "run_final.ps1": "1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F",
    "configs/speaker_aware_v5_post_block.yaml": "D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def all_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts)


def git_state() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"], text=True)
    return {
        "commit": commit,
        "dirty": bool(status.strip()),
        "status_entry_count": len([line for line in status.splitlines() if line.strip()]),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
    }


def validate_replay() -> tuple[dict[str, Any], dict[str, Any]]:
    audit_path = REPLAY_ROOT / "testA_replay_audit.json"
    result_path = REPLAY_ROOT / "testA_result_v39_A_fit_replayed.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    metrics = audit["metrics"]
    if metrics["errors"] != 1821 or metrics["reference_characters"] != 9512:
        raise RuntimeError("replay CER evidence mismatch")
    if metrics["false_accepts"] != 0 or metrics["rr"] != 1.0:
        raise RuntimeError("replay RR evidence mismatch")
    rows = result["result"]["results"]
    if len(rows) != 1838 or len({str(row["id"]) for row in rows}) != 1838:
        raise RuntimeError("replay result must contain 1838 unique IDs")
    if any(set(row) != {"id", "content"} for row in rows):
        raise RuntimeError("result rows must contain only id/content")
    if result["result"]["final_cer"] != "0.191442":
        raise RuntimeError("rounded result CER mismatch")
    expected_inputs = {
        "candidate_csv_sha256": "5CF63C35675855E4571044110593BBCBACDF46B2B86083F13F6219BBB5161C9E",
        "embeddings_sha256": "A8B93E05F86234011ABF7CE6C408812DD6134EDE11D2439F2F59F7E2FECC1C0E",
        "frozen_prediction_sha256": "6D0DC14918A19E83BEB6CFC4B30D9D9D94A134E1BBF24BC4D831AB9D85B86D91",
    }
    if audit["inputs"] != expected_inputs:
        raise RuntimeError("replay inputs differ from frozen V39 evidence")
    return audit, result


def validate_protected_files() -> dict[str, str]:
    current = {relative: sha256_file(ROOT / relative) for relative in PROTECTED_HASHES}
    if current != PROTECTED_HASHES:
        raise RuntimeError(f"protected file hash mismatch: {current}")
    return current


def stage_contents(stage: Path, audit: dict[str, Any], result: dict[str, Any]) -> list[str]:
    sources = {
        ROOT / "scripts/replay_v39_a_fit.py": stage / "scripts/replay_v39_a_fit.py",
        ROOT / "src/v39_qwen_semantic_gate_a_tuned.py": stage / "src/v39_qwen_semantic_gate_a_tuned.py",
        ROOT / "configs/v39_qwen_semantic_gate_a_tuned.json": stage / "configs/v39_qwen_semantic_gate_a_tuned.json",
        ROOT / "docs/V39_A_FIT_PACKAGE_README.md": stage / "README_UPLOAD.md",
        V39_ROOT / "qwen35_core_semantic_embeddings.npz": stage / "artifacts/qwen35_core_semantic_embeddings.npz",
        ROOT / "outputs/v36_qwen_smart_home_selector/oracle_gap_audit_v3/all_model_outputs.csv": stage / "artifacts/all_model_outputs.csv",
        V39_ROOT / "probe_predictions_full_A_fit_and_eval_best_quality.jsonl": stage / "artifacts/probe_predictions_full_A_fit_and_eval_best_quality.jsonl",
        REPLAY_ROOT / "v39_full_A_fit_head.npz": stage / "models/v39_full_A_fit_head.npz",
        V39_ROOT / "V39_A_TUNED_NEAR_ORACLE_RECEIPT.json": stage / "receipts/V39_A_TUNED_NEAR_ORACLE_RECEIPT.json",
        V39_ROOT / "A_TUNED_QWEN_PROBE_RECEIPT.json": stage / "receipts/A_TUNED_QWEN_PROBE_RECEIPT.json",
        V39_ROOT / "embedding_receipt.json": stage / "receipts/embedding_receipt.json",
        REPLAY_ROOT / "testA_replay_audit.json": stage / "receipts/testA_replay_audit.json",
    }
    for source, target in sources.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        copy_file(source, target)

    runtime = {
        "schema_version": 1,
        "artifact_type": "historical_component_runtime_for_v39_dataset_a_fit_replay",
        "created_at": utc_now(),
        "sample_count": 1838,
        "reported_result_duration_s": float(result["result"]["duration"]),
        "reported_result_duration_scope": "cached Qwen embedding plus linear-head refit and replay only",
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
            "is_l20": False,
            "l20_measurement_available": False,
        },
        "components": {
            "v5_positive_batch1": {"seconds": 389.81009699999413, "rows": 1364},
            "v5_negative_batch1": {"seconds": 116.14455230000021, "rows": 474},
            "firered_original_audio_batch1": {
                "seconds": 750.985463,
                "rows": 1838,
                "peak_vram_allocated_mb": 2283.668,
                "rss_mb": 9027.254,
            },
            "separated_track_reconstruction_cached_inputs": {
                "seconds": 4.621438699949067,
                "rows": 753,
            },
            "firered_separated_track": {
                "seconds": 138.6218998999684,
                "rows": 753,
                "preferred_batch_size": 8,
                "peak_vram_allocated_mb": 2476.32666015625,
                "rss_mb": 9309.8125,
            },
            "qwen35_embedding_cached_candidate_text": {
                "seconds": 82.28200000000652,
                "rows": 1838,
                "batch_size": 24,
            },
            "linear_head_refit_and_replay": {
                "seconds": audit["elapsed_seconds_cached_embedding_head_fit_and_replay"],
                "rows": 1838,
            },
        },
        "measurement_scope": "historical component receipts from separate runs; components overlap and must not be summed as an end-to-end runtime",
        "official_batch1_end_to_end_runtime_available": False,
        "warnings": [
            "Qwen embedding used batch size 24, not the official batch size 1.",
            "Separated candidates use a Dataset-A-only cache and do not form an arbitrary Dataset-B audio pipeline.",
            "No L20 timing, P50/P95, peak VRAM, or peak RSS exists for the complete V39 chain.",
        ],
        "source_receipts": {
            "qwen_embedding": "receipts/embedding_receipt.json",
            "v5_and_firered_original": "documented in the prior V36 package and source runtime receipts",
            "separated_reconstruction": "D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/V30_P0L_RECONSTRUCTION_RECEIPT.json",
            "separated_firered": "D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/V30_P0L_FIRERED_RAW_SEAL_RECEIPT.json",
        },
    }
    metrics = {
        "schema_version": 1,
        "artifact_type": "v39_dataset_a_same_rows_fit_metrics",
        "status": "A_TUNED_EXPLORATORY_NON_SUBMITTABLE",
        "dataset": "Dataset A; the same 1838 rows were used to train and evaluate the selector head",
        "rows": {"positive": 1364, "negative": 474, "reference_characters": 9512},
        "v39_full_A_fit": audit["metrics"],
        "selector": {
            "backbone": "frozen Qwen3.5-2B final hidden state",
            "head": "multinomial logistic regression",
            "C": 10.0,
            "threshold": 2.5835953528027225,
            "decision_atol_for_threshold_tie": 1e-10,
            "head_sha256": audit["head"]["sha256"],
        },
        "core_label_oracle": {
            "errors": 1761,
            "cer": 0.18513456686291002,
            "rr": 1.0,
            "gap_errors": 60,
        },
        "honest_generalization_diagnostic": {
            "name": "5-fold OOF on Dataset A; C and threshold still selected on A",
            "errors": 3544,
            "cer": 0.3725820016820858,
            "rr": 0.8924050632911392,
            "false_accepts": 51,
            "quality_equal": 0.7599115308045268,
        },
        "disclosure": audit["disclosure"],
        "eligible_for_submission_or_dataset_b_claim": False,
    }
    write_json(stage / "results/testA_result_v39_A_fit.json", result)
    write_json(stage / "results/testA_runtime_v39_A_fit.json", runtime)
    write_json(stage / "results/testA_metrics_v39_A_fit.json", metrics)
    (stage / "requirements-v39-replay.txt").write_text(
        "numpy==2.2.6\nscipy==1.15.3\nscikit-learn==1.7.2\n", encoding="utf-8"
    )
    contents = {
        "schema_version": 1,
        "created_at": utc_now(),
        "protocol": "XH-202615-V39-Dataset-A-fit-replay-package-v1",
        "status": "A_TUNED_EXPLORATORY_NON_SUBMITTABLE",
        "git": git_state(),
        "metrics": audit["metrics"],
        "protected_files": validate_protected_files(),
        "frozen_inputs": audit["inputs"],
        "limitations": [
            "Dataset A labels and references directly supervise the head and threshold.",
            "The same A rows are used for fit and evaluation.",
            "The package replays cached candidates/embeddings and is not a hidden-B end-to-end runner.",
            "The three model ZIPs do not make the Dataset-A-only separated-cache path deployable on arbitrary input.",
        ],
        "formal_default_changed": False,
        "formal_default": "run_final.ps1 -Profile v5_post_block",
    }
    write_json(stage / "PACKAGE_CONTENTS.json", contents)
    return [
        "results/testA_result_v39_A_fit.json",
        "results/testA_runtime_v39_A_fit.json",
        "results/testA_metrics_v39_A_fit.json",
        "README_UPLOAD.md",
    ]


def make_code_zip(stage: Path, output: Path) -> None:
    files = all_files(stage)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(stage).as_posix())


def hardlink_or_copy(source: Path, target: Path) -> str:
    if sha256_file(source) != MODEL_ZIPS[source.name]:
        raise RuntimeError(f"source model ZIP hash mismatch: {source}")
    try:
        os.link(source, target)
        mode = "ntfs_hardlink"
    except OSError:
        shutil.copy2(source, target)
        mode = "byte_copy"
    if sha256_file(target) != MODEL_ZIPS[source.name]:
        raise RuntimeError(f"linked/copied model ZIP hash mismatch: {target}")
    return mode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty package directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    stage = output / "_code_stage"
    stage.mkdir()
    audit, result = validate_replay()
    exported = stage_contents(stage, audit, result)
    code_zip = output / "01_code_results_v39_A_FIT_ONLY.zip"
    make_code_zip(stage, code_zip)
    link_modes = {}
    for name in MODEL_ZIPS:
        source = V36_PACKAGE / name
        if not source.is_file():
            raise FileNotFoundError(source)
        target = output / name
        link_modes[name] = hardlink_or_copy(source, target)
    for relative in exported:
        copy_file(stage / relative, output / Path(relative).name)
    shutil.rmtree(stage)

    artifact_names = [code_zip.name, *MODEL_ZIPS, "testA_result_v39_A_fit.json", "testA_runtime_v39_A_fit.json", "testA_metrics_v39_A_fit.json", "README_UPLOAD.md"]
    artifacts = [
        {"file": name, "bytes": (output / name).stat().st_size, "sha256": sha256_file(output / name)}
        for name in artifact_names
    ]
    manifest = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "PACKAGE_COMPLETE_A_TUNED_EXPLORATORY_NON_SUBMITTABLE",
        "upload_page": "https://ai.midea.com/#/match-detail",
        "upload_action_performed": False,
        "claimed_dataset_a_metrics": {"cer": 0.19144238856181664, "rr": 1.0},
        "same_dataset_fit_and_evaluation": True,
        "hidden_b_end_to_end_supported": False,
        "model_zip_materialization": link_modes,
        "instructions": "For archival/reproduction only. Do not submit this A-fitted package as a hidden-B generalization system.",
        "artifacts": artifacts,
    }
    write_json(output / "UPLOAD_MANIFEST.json", manifest)
    sums = [f'{item["sha256"]}  {item["file"]}' for item in artifacts]
    sums.append(f'{sha256_file(output / "UPLOAD_MANIFEST.json")}  UPLOAD_MANIFEST.json')
    (output / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"V39_A_FIT_PACKAGE_COMPLETE: {output}")


if __name__ == "__main__":
    main()
