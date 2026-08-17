"""Build the split ZIP upload package required by the Midea contest page."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("D:/XH-202615_UPLOAD_PACKAGES/XH-202615_V36_2026-08-17")
V5_MODELS = [
    Path.home() / ".cache/modelscope/hub/models/iic/SenseVoiceSmall",
    Path.home() / ".cache/modelscope/hub/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    Path.home() / ".cache/modelscope/hub/models/iic/speech_campplus_sv_zh-cn_16k-common",
]
FIRERED_CODE = Path("D:/XH-202615_V27a_code/repo")
FIRERED_MODEL = Path("D:/XH-202615_V27a_source_audit")
QWEN_MODEL = Path("D:/XH-202615_LLM_models/v34_qwen_selector/Qwen3.5-2B")
FIRERED_MODEL_FILES = ["model.pth.tar", "train_bpe1000.model", "cmvn.ark", "configuration.json", "dict.txt"]
CORE_SRC = [
    "__init__.py",
    "asr.py",
    "audio.py",
    "batched_speaker.py",
    "calibrated_model.py",
    "command_lexicon.py",
    "data.py",
    "decision.py",
    "domain_grammar.py",
    "enhance.py",
    "frontend_denoise.py",
    "infer.py",
    "metrics.py",
    "post_asr_block.py",
    "postprocess.py",
    "runtime_guard.py",
    "segment_evidence.py",
    "soft_segment_gate.py",
    "speaker.py",
    "submission.py",
    "submission_v36_end_to_end.py",
    "submission_v36_v5_runner.py",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def all_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and ".git" not in path.parts and "__pycache__" not in path.parts)


def model_manifest(entries: Iterable[tuple[Path, str]]) -> dict[str, Any]:
    rows = []
    for path, archive_path in entries:
        rows.append({"path": archive_path.replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return {"file_count": len(rows), "total_bytes": sum(row["bytes"] for row in rows), "files": rows}


def add_file(zf: zipfile.ZipFile, source: Path, archive_path: str) -> None:
    zf.write(source, archive_path.replace("\\", "/"))


def zip_entries(output: Path, entries: list[tuple[Path, str]]) -> None:
    print(f"[zip] {output.name}: {len(entries)} files", flush=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for index, (source, archive_path) in enumerate(entries, start=1):
            add_file(zf, source, archive_path)
            if index % 100 == 0 or index == len(entries):
                print(f"[zip] {output.name}: {index}/{len(entries)}", flush=True)


def copy_code_stage(stage: Path) -> None:
    for name in CORE_SRC:
        source = ROOT / "src" / name
        target = stage / "src" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for relative in [
        "run_upload_v36.ps1",
        "requirements-upload.txt",
        "configs/speaker_aware_v4_calibrated.yaml",
        "configs/domain_entities.yaml",
    ]:
        source = ROOT / relative
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(ROOT / "docs/V36_UPLOAD_README.md", stage / "README_UPLOAD.md")
    fire_target = stage / "third_party/FireRedASR2S"
    shutil.copytree(FIRERED_CODE / "fireredasr2s", fire_target / "fireredasr2s")
    for name in ["LICENSE", "README.md", "pyproject.toml", "requirements.txt"]:
        shutil.copy2(FIRERED_CODE / name, fire_target / name)


def historical_results(stage: Path) -> dict[str, Any]:
    audit_csv = ROOT / "outputs/v36_qwen_smart_home_selector/oracle_gap_audit_v3/all_model_outputs.csv"
    with audit_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    results = [{"id": str(row["original_id"]), "content": str(row["qwen3_5_2b_text"] or "")} for row in rows]
    if len(results) != 1838 or len({row["id"] for row in results}) != 1838:
        raise RuntimeError("historical V36 result rows/IDs are not the frozen 1838-row set")
    v5_pos = json.loads((ROOT / "outputs/pos_v5_post_block_online_full_runtime.json").read_text(encoding="utf-8"))
    v5_neg = json.loads((ROOT / "outputs/neg_v5_post_block_online_full_runtime.json").read_text(encoding="utf-8"))
    fire = json.loads((ROOT / "outputs/v27a_firered_shadow/runtime.json").read_text(encoding="utf-8"))
    selection_path = ROOT / "outputs/v36_qwen_smart_home_selector/qwen3_5_2b_smart_home_selector/selection.jsonl"
    selector_rows = [json.loads(line) for line in selection_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selector_seconds = sum(float(row.get("elapsed_ms") or 0.0) for row in selector_rows) / 1000.0
    duration = float(v5_pos["duration_s"]) + float(v5_neg["duration_s"]) + float(fire["inference_seconds"]) + selector_seconds
    evaluation = json.loads((ROOT / "outputs/v36_qwen_smart_home_selector/evaluation_receipt.json").read_text(encoding="utf-8"))
    metric = evaluation["metrics"]["qwen3_5_2b_smart_home_selector"]
    result_payload = {"result": {"results": results, "final_cer": f'{float(metric["cer"]):.6f}', "duration": f"{duration:.6f}"}}
    runtime_payload = {
        "schema_version": 1,
        "artifact_type": "historical_component_runtime_for_v36_testA_result",
        "created_at": utc_now(),
        "batch_size": 1,
        "sample_count": 1838,
        "duration_s": duration,
        "measurement_scope": "sum of three frozen batch=1 component measurements; not one unified process replay",
        "hardware": {"gpu": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "is_l20": False, "l20_measurement_available": False},
        "components": {
            "v5_positive": {"seconds": v5_pos["duration_s"], "rows": 1364, "source_sha256": sha256_file(ROOT / "outputs/pos_v5_post_block_online_full_runtime.json")},
            "v5_negative": {"seconds": v5_neg["duration_s"], "rows": 474, "source_sha256": sha256_file(ROOT / "outputs/neg_v5_post_block_online_full_runtime.json")},
            "firered_all_a": {"seconds": fire["inference_seconds"], "rows": 1838, "cuda_peak_allocated_mb": fire["inference_memory"]["cuda_peak_allocated_mb"], "rss_mb": fire["inference_memory"]["rss_mb"], "source_sha256": sha256_file(ROOT / "outputs/v27a_firered_shadow/runtime.json")},
            "qwen35_selector": {"seconds": selector_seconds, "calls": sum(row.get("selection_status") == "selected" for row in selector_rows), "cuda_peak_allocated_mb": 4266.4599609375, "loaded_parameter_count": 2213241664, "stored_safetensors_elements": 2274069824, "source_sha256": sha256_file(selection_path)},
        },
        "warning": "The historical V36 A texts inherited the old V5 A-derived lexicon. The clean upload runner excludes that lexicon, so this is evidence of the historical experiment rather than an exact replay claim for the clean B runner.",
    }
    metrics_payload = {
        "schema_version": 1,
        "artifact_type": "historical_v36_datasetA_metrics",
        "dataset": "Dataset A development shadow, not Dataset B",
        "rows": {"positive": 1364, "negative": 474, "reference_characters": 9512},
        "v36_qwen35": metric,
        "v5_baseline": evaluation["metrics"]["v5_neutral_hard_gate"],
        "bootstrap": evaluation["paired_cluster_assignment_bootstrap"]["qwen3_5_2b_smart_home_selector"],
        "decision": evaluation["status"],
        "evaluation_receipt_sha256": sha256_file(ROOT / "outputs/v36_qwen_smart_home_selector/evaluation_receipt.json"),
        "generalization_note": "A shadow is development evidence only; final selection is based on Dataset B and script verification.",
    }
    results_root = stage / "results"
    write_json(results_root / "testA_result_v36.json", result_payload)
    write_json(results_root / "testA_runtime_v36.json", runtime_payload)
    write_json(results_root / "testA_metrics_v36.json", metrics_payload)
    return {"duration_s": duration, "result_rows": len(results), "metrics": metric}


def git_state() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"], text=True)
    return {"commit": commit, "dirty": bool(status.strip()), "status_short": status}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force-empty", action="store_true", help="Allow an existing but empty output directory")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty package directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    stage = output / "_code_stage"
    stage.mkdir(parents=False, exist_ok=False)
    for path in [*V5_MODELS, FIRERED_CODE, FIRERED_MODEL, QWEN_MODEL]:
        if not path.exists():
            raise FileNotFoundError(path)
    copy_code_stage(stage)
    historical = historical_results(stage)

    v5_entries: list[tuple[Path, str]] = []
    for model_dir in V5_MODELS:
        for path in all_files(model_dir):
            v5_entries.append((path, f"models/v5/{model_dir.name}/{path.relative_to(model_dir).as_posix()}"))
    fire_entries = [(FIRERED_MODEL / name, f"models/firered/{name}") for name in FIRERED_MODEL_FILES]
    qwen_entries = [(path, f"models/qwen/Qwen3.5-2B/{path.relative_to(QWEN_MODEL).as_posix()}") for path in all_files(QWEN_MODEL)]
    model_manifests = {
        "v5": model_manifest(v5_entries),
        "firered": model_manifest(fire_entries),
        "qwen35": model_manifest(qwen_entries),
    }
    protected = {
        relative: sha256_file(ROOT / relative)
        for relative in ["src/infer.py", "run_final.ps1", "configs/speaker_aware_v5_post_block.yaml"]
    }
    package_contents = {
        "schema_version": 1,
        "created_at": utc_now(),
        "protocol": "XH-202615-V36-clean-end-to-end-upload-v1",
        "git": git_state(),
        "historical_testA": historical,
        "model_manifests": model_manifests,
        "protected_files_unchanged": protected,
        "excluded": ["datasetA", "recognition labels", "configs/commands_from_dev.txt", "V39 full-A fitted head", "A-only separated cache"],
    }
    write_json(stage / "PACKAGE_CONTENTS.json", package_contents)

    zips = [
        (output / "01_code_results.zip", [(path, path.relative_to(stage).as_posix()) for path in all_files(stage)]),
        (output / "02_model_v5.zip", v5_entries),
        (output / "03_model_firered.zip", fire_entries),
        (output / "04_model_qwen35.zip", qwen_entries),
    ]
    for zip_path, entries in zips:
        zip_entries(zip_path, entries)
    for name in ["README_UPLOAD.md", "results/testA_result_v36.json", "results/testA_runtime_v36.json", "results/testA_metrics_v36.json"]:
        shutil.copy2(stage / name, output / Path(name).name)
    shutil.rmtree(stage)
    artifacts = []
    for path, _ in zips:
        artifacts.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    for name in ["testA_result_v36.json", "testA_runtime_v36.json", "testA_metrics_v36.json", "README_UPLOAD.md"]:
        path = output / name
        artifacts.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "UPLOAD_PACKAGE_COMPLETE",
        "upload_page": "https://ai.midea.com/#/match-detail",
        "upload_action_performed": False,
        "instructions": "Upload the four ZIP files plus the three JSON files. Extract all ZIP files into one directory for verification.",
        "artifacts": artifacts,
    }
    write_json(output / "UPLOAD_MANIFEST.json", manifest)
    sums = [f'{item["sha256"]}  {item["file"]}' for item in artifacts]
    sums.append(f'{sha256_file(output / "UPLOAD_MANIFEST.json")}  UPLOAD_MANIFEST.json')
    (output / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"UPLOAD_PACKAGE_COMPLETE: {output}")


if __name__ == "__main__":
    main()
