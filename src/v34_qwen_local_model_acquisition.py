"""Resumable acquisition and offline metadata verification for V34 Qwen models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v34_qwen_local_model_acquisition_protocol.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def write_json_once(path: Path, payload: dict[str, Any]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return sha256_file(path)


def git_state() -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)),
        "dirty_diff_summary": subprocess.check_output(["git", "-C", str(ROOT), "diff", "--stat"], text=True),
    }


def protected_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    return {item: sha256_file(ROOT / item) for item in cfg["protected_files"]}


@contextmanager
def writer_lock(root: Path) -> Any:
    lock = root / "WRITER.lock"
    if lock.exists():
        raise RuntimeError(f"active or stale writer lock: {lock}")
    lock.write_text(json.dumps({"pid": os.getpid(), "created_at": utc_now()}) + "\n", encoding="utf-8")
    try:
        yield
    finally:
        if lock.exists():
            lock.unlink()


def model_root(cfg: dict[str, Any]) -> Path:
    return resolve(str(cfg["models"][0]["local_dir"])).parents[0]


def file_manifest(directory: Path) -> dict[str, Any]:
    files = [path for path in directory.rglob("*") if path.is_file()]
    rows = []
    for path in sorted(files):
        rows.append({"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return {"files": rows, "file_count": len(rows), "total_bytes": sum(row["bytes"] for row in rows)}


def stage_preflight(_: argparse.Namespace) -> None:
    cfg = read_json(CONFIG)
    out = resolve(str(cfg["output_root"]))
    if out.exists():
        raise FileExistsError(f"V34 output already exists: {out}")
    if shutil.which("modelscope") is None:
        raise RuntimeError("modelscope CLI is unavailable")
    target_root = model_root(cfg)
    disk = shutil.disk_usage(target_root.anchor)
    required = int(sum(int(item["expected_snapshot_bytes"]) for item in cfg["models"]) * float(cfg["download"]["minimum_free_disk_multiplier"]))
    if disk.free < required:
        raise RuntimeError(f"insufficient D: free space: {disk.free} < {required}")
    if any(resolve(str(item["local_dir"])).exists() for item in cfg["models"]):
        raise FileExistsError("a model destination already exists; refusing to mix an old partial snapshot into V34")
    out.mkdir(parents=True, exist_ok=False)
    with writer_lock(out):
        write_json_once(out / "preflight_receipt.json", {
            "artifact_type": "v34_qwen_model_acquisition_preflight",
            "protocol_id": cfg["protocol_id"],
            "status": "DOWNLOAD_PREFLIGHT_PASSED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "modelscope_executable": shutil.which("modelscope"),
            "target_root": str(target_root),
            "disk": {"free_bytes": disk.free, "required_bytes": required},
            "models": cfg["models"],
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def stage_download(_: argparse.Namespace) -> None:
    cfg = read_json(CONFIG)
    out = resolve(str(cfg["output_root"]))
    preflight = out / "preflight_receipt.json"
    receipt = out / "download_receipt.json"
    if not preflight.is_file() or receipt.exists():
        raise RuntimeError("preflight is missing or V34 download has already been sealed")
    with writer_lock(out):
        records: list[dict[str, Any]] = []
        for model in cfg["models"]:
            destination = resolve(str(model["local_dir"]))
            if destination.exists():
                raise FileExistsError(f"destination unexpectedly exists: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            log = out / (model["id"].replace("/", "__").replace(".", "_") + ".download.log")
            command = [
                "modelscope", "download", "--model", str(model["id"]), "--revision", str(model["revision"]),
                "--local_dir", str(destination), "--max-workers", str(cfg["download"]["max_workers"]),
            ]
            started_at = utc_now()
            with log.open("w", encoding="utf-8", newline="\n") as handle:
                completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False)
            if completed.returncode != 0:
                write_json_once(out / "DOWNLOAD_FAILED_RECEIPT.json", {
                    "artifact_type": "v34_qwen_model_download_failure",
                    "protocol_id": cfg["protocol_id"],
                    "status": "DOWNLOAD_FAILED",
                    "created_at": utc_now(),
                    "model": model["id"],
                    "return_code": completed.returncode,
                    "log": str(log),
                    "dataset_a_access_count": 0,
                    "recovery": "Keep the partial destination untouched for forensic inspection; start a new protocol/output root for any retry.",
                })
                raise RuntimeError(f"download failed for {model['id']}; see {log}")
            records.append({"model": model["id"], "revision_requested": model["revision"], "destination": str(destination), "started_at": started_at, "finished_at": utc_now(), "download_log": str(log), "download_log_sha256": sha256_file(log)})
        write_json_once(receipt, {
            "artifact_type": "v34_qwen_model_download",
            "protocol_id": cfg["protocol_id"],
            "status": "MODELS_DOWNLOADED_PENDING_OFFLINE_VERIFY",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "records": records,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def stage_verify(_: argparse.Namespace) -> None:
    cfg = read_json(CONFIG)
    out = resolve(str(cfg["output_root"]))
    download = out / "download_receipt.json"
    receipt = out / "verification_receipt.json"
    if not download.is_file() or receipt.exists():
        raise RuntimeError("download receipt missing or offline verification already recorded")
    with writer_lock(out):
        environment = {str(key): str(value) for key, value in cfg["verification"]["offline_environment"].items()}
        old_environment = {key: os.environ.get(key) for key in environment}
        os.environ.update(environment)
        try:
            from transformers import AutoConfig
            models: list[dict[str, Any]] = []
            for model in cfg["models"]:
                destination = resolve(str(model["local_dir"]))
                manifest = file_manifest(destination)
                if manifest["total_bytes"] < int(int(model["expected_snapshot_bytes"]) * 0.95):
                    raise RuntimeError(f"downloaded snapshot smaller than expected for {model['id']}")
                loaded = AutoConfig.from_pretrained(destination, local_files_only=True, trust_remote_code=False)
                models.append({
                    "id": model["id"],
                    "revision_requested": model["revision"],
                    "official_url": model["official_url"],
                    "license": model["license"],
                    "destination": str(destination),
                    "auto_config_class": type(loaded).__name__,
                    "model_type": str(getattr(loaded, "model_type", "")),
                    "manifest": manifest,
                })
        finally:
            for key, value in old_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        write_json_once(receipt, {
            "artifact_type": "v34_qwen_model_offline_verification",
            "protocol_id": cfg["protocol_id"],
            "status": "MODELS_ACQUIRED_AND_OFFLINE_CONFIG_VERIFIED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "dataset_a_labels_read": False,
            "model_weights_loaded": False,
            "offline_environment": environment,
            "models": models,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def stage_smoke_local(_: argparse.Namespace) -> None:
    cfg = read_json(CONFIG)
    out = resolve(str(cfg["output_root"]))
    verification = out / "verification_receipt.json"
    receipt = out / "local_gpu_smoke_receipt.json"
    if not verification.is_file() or receipt.exists():
        raise RuntimeError("offline verification is missing or local smoke already recorded")
    with writer_lock(out):
        environment = {str(key): str(value) for key, value in cfg["verification"]["offline_environment"].items()}
        old_environment = {key: os.environ.get(key) for key in environment}
        results: list[dict[str, Any]] = []
        os.environ.update(environment)
        try:
            import gc
            import psutil
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable for the bounded local smoke")
            smoke = cfg["local_smoke"]
            device = str(smoke["device"])
            device_index = int(torch.device(device).index or 0)
            torch.cuda.set_device(device_index)
            if torch.cuda.current_device() != device_index:
                raise RuntimeError("requested CUDA device did not become current")
            for model in cfg["models"]:
                instance: Any = None
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device_index)
                    destination = resolve(str(model["local_dir"]))
                    tokenizer = AutoTokenizer.from_pretrained(destination, local_files_only=True, trust_remote_code=False)
                    loader = AutoModelForCausalLM if model["architecture"] == "Qwen3ForCausalLM" else AutoModelForImageTextToText
                    started = torch.cuda.Event(enable_timing=True)
                    finished = torch.cuda.Event(enable_timing=True)
                    started.record()
                    instance = loader.from_pretrained(destination, torch_dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True)
                    instance.to(device).eval()
                    after_load_mb = torch.cuda.memory_allocated(device_index) / (1024 * 1024)
                    prompt = str(smoke["input"]) + "\nCandidates: [0] 打开空调 [1] 打开灯。Only return a JSON object with one choice index."
                    messages = [{"role": "user", "content": prompt}]
                    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    inputs = tokenizer(rendered, return_tensors="pt").to(device)
                    with torch.inference_mode():
                        generated = instance.generate(**inputs, max_new_tokens=int(smoke["max_new_tokens"]), do_sample=bool(smoke["do_sample"]), use_cache=True)
                    finished.record()
                    torch.cuda.synchronize(device_index)
                    output = tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    results.append({
                        "id": model["id"], "status": "LOCAL_BF16_SMOKE_PASSED", "output": output,
                        "wall_gpu_milliseconds": float(started.elapsed_time(finished)),
                        "cuda_allocated_after_load_mb": after_load_mb,
                        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device_index) / (1024 * 1024),
                        "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device_index) / (1024 * 1024),
                        "rss_mb": psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
                    })
                except Exception as error:  # a bounded smoke must record, not hide, an OOM or loader failure
                    results.append({"id": model["id"], "status": "LOCAL_BF16_SMOKE_FAILED", "error_type": type(error).__name__, "error": str(error)})
                finally:
                    if instance is not None:
                        del instance
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device_index)
        finally:
            for key, value in old_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        passed = all(row["status"] == "LOCAL_BF16_SMOKE_PASSED" for row in results)
        write_json_once(receipt, {
            "artifact_type": "v34_qwen_bounded_local_gpu_smoke",
            "protocol_id": cfg["protocol_id"],
            "status": "LOCAL_BF16_SMOKE_PASSED" if passed else "LOCAL_BF16_SMOKE_PARTIAL_OR_FAILED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "model_weights_loaded_sequentially": True,
            "results": results,
            "evidence_label": cfg["local_smoke"]["evidence_label"],
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def stage_qwen3_amendment(_: argparse.Namespace) -> None:
    """Append-only rerun for the Qwen3-4B timer-instrumentation failure."""
    cfg = read_json(CONFIG)
    out = resolve(str(cfg["output_root"]))
    original = out / "local_gpu_smoke_receipt.json"
    amendment = out / "LOCAL_GPU_SMOKE_QWEN3_4B_AMENDMENT.json"
    if not original.is_file() or amendment.exists():
        raise RuntimeError("original smoke is missing or Qwen3-4B amendment already exists")
    original_data = read_json(original)
    original_result = next((row for row in original_data.get("results", []) if row.get("id") == "Qwen/Qwen3-4B"), None)
    if not original_result or original_result.get("status") != "LOCAL_BF16_SMOKE_FAILED":
        raise RuntimeError("Qwen3-4B is not eligible for this narrow instrumentation amendment")
    with writer_lock(out):
        environment = {str(key): str(value) for key, value in cfg["verification"]["offline_environment"].items()}
        old_environment = {key: os.environ.get(key) for key in environment}
        os.environ.update(environment)
        instance: Any = None
        try:
            import gc
            import psutil
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device = str(cfg["local_smoke"]["device"])
            device_index = int(torch.device(device).index or 0)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device_index)
            destination = resolve(str(cfg["models"][0]["local_dir"]))
            tokenizer = AutoTokenizer.from_pretrained(destination, local_files_only=True, trust_remote_code=False)
            began = time.perf_counter()
            instance = AutoModelForCausalLM.from_pretrained(destination, torch_dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True)
            instance.to(device).eval()
            after_load_mb = torch.cuda.memory_allocated(device_index) / (1024 * 1024)
            prompt = str(cfg["local_smoke"]["input"]) + "\nCandidates: [0] 打开空调 [1] 打开灯。Only return a JSON object with one choice index."
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(rendered, return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = instance.generate(**inputs, max_new_tokens=int(cfg["local_smoke"]["max_new_tokens"]), do_sample=False, use_cache=True)
            torch.cuda.synchronize(device_index)
            result = {
                "id": "Qwen/Qwen3-4B", "status": "LOCAL_BF16_SMOKE_PASSED", "output": tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True),
                "wall_seconds_load_and_generate": time.perf_counter() - began,
                "cuda_allocated_after_load_mb": after_load_mb,
                "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device_index) / (1024 * 1024),
                "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device_index) / (1024 * 1024),
                "rss_mb": psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
            }
        except Exception as error:
            result = {"id": "Qwen/Qwen3-4B", "status": "LOCAL_BF16_SMOKE_FAILED", "error_type": type(error).__name__, "error": str(error)}
        finally:
            if instance is not None:
                del instance
            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception:
                pass
            for key, value in old_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        write_json_once(amendment, {
            "artifact_type": "v34_qwen3_4b_local_gpu_smoke_amendment",
            "protocol_id": cfg["protocol_id"],
            "status": result["status"],
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "amends": {"path": str(original), "sha256": sha256_file(original), "original_failure": original_result},
            "reason": "The original generic smoke recorded Invalid device argument before Qwen3-4B weight loading. This rerun replaces CUDA Event timing with perf_counter; model and generation settings are otherwise unchanged.",
            "result": result,
            "evidence_label": cfg["local_smoke"]["evidence_label"],
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def stage_qwen3_amendment2(_: argparse.Namespace) -> None:
    """Append-only retry after explicitly selecting the CUDA device."""
    cfg = read_json(CONFIG)
    out = resolve(str(cfg["output_root"]))
    prior = out / "LOCAL_GPU_SMOKE_QWEN3_4B_AMENDMENT.json"
    amendment = out / "LOCAL_GPU_SMOKE_QWEN3_4B_DEVICE_INIT_AMENDMENT.json"
    if not prior.is_file() or amendment.exists():
        raise RuntimeError("first amendment is missing or device-init amendment already exists")
    prior_data = read_json(prior)
    if prior_data.get("status") != "LOCAL_BF16_SMOKE_FAILED":
        raise RuntimeError("a successful first amendment must not be rerun")
    with writer_lock(out):
        environment = {str(key): str(value) for key, value in cfg["verification"]["offline_environment"].items()}
        old_environment = {key: os.environ.get(key) for key in environment}
        os.environ.update(environment)
        instance: Any = None
        try:
            import gc
            import psutil
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device = str(cfg["local_smoke"]["device"])
            device_index = int(torch.device(device).index or 0)
            torch.cuda.set_device(device_index)
            if torch.cuda.current_device() != device_index:
                raise RuntimeError("requested CUDA device did not become current")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device_index)
            destination = resolve(str(cfg["models"][0]["local_dir"]))
            tokenizer = AutoTokenizer.from_pretrained(destination, local_files_only=True, trust_remote_code=False)
            began = time.perf_counter()
            instance = AutoModelForCausalLM.from_pretrained(destination, torch_dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True)
            instance.to(device).eval()
            after_load_mb = torch.cuda.memory_allocated(device_index) / (1024 * 1024)
            prompt = str(cfg["local_smoke"]["input"]) + "\nCandidates: [0] 打开空调 [1] 打开灯。Only return a JSON object with one choice index."
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(rendered, return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = instance.generate(**inputs, max_new_tokens=int(cfg["local_smoke"]["max_new_tokens"]), do_sample=False, use_cache=True)
            torch.cuda.synchronize(device_index)
            result = {
                "id": "Qwen/Qwen3-4B", "status": "LOCAL_BF16_SMOKE_PASSED", "output": tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True),
                "wall_seconds_load_and_generate": time.perf_counter() - began,
                "cuda_allocated_after_load_mb": after_load_mb,
                "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device_index) / (1024 * 1024),
                "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device_index) / (1024 * 1024),
                "rss_mb": psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
            }
        except Exception as error:
            result = {"id": "Qwen/Qwen3-4B", "status": "LOCAL_BF16_SMOKE_FAILED", "error_type": type(error).__name__, "error": str(error)}
        finally:
            if instance is not None:
                del instance
            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception:
                pass
            for key, value in old_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        write_json_once(amendment, {
            "artifact_type": "v34_qwen3_4b_device_initialization_smoke_amendment",
            "protocol_id": cfg["protocol_id"],
            "status": result["status"],
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "amends": {"path": str(prior), "sha256": sha256_file(prior), "prior_failure": prior_data.get("result")},
            "reason": "The first amendment still called CUDA memory statistics before explicitly making cuda:0 current. This retry adds only torch.cuda.set_device(0) plus the existing non-data smoke.",
            "result": result,
            "evidence_label": cfg["local_smoke"]["evidence_label"],
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("preflight")
    stages.add_parser("download")
    stages.add_parser("verify-offline")
    stages.add_parser("smoke-local")
    stages.add_parser("smoke-qwen3-4b-amendment")
    stages.add_parser("smoke-qwen3-4b-device-init-amendment")
    args = parser.parse_args()
    {"preflight": stage_preflight, "download": stage_download, "verify-offline": stage_verify, "smoke-local": stage_smoke_local, "smoke-qwen3-4b-amendment": stage_qwen3_amendment, "smoke-qwen3-4b-device-init-amendment": stage_qwen3_amendment2}[args.stage](args)


if __name__ == "__main__":
    main()
