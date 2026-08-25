from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

from src.multitrack_semantic_r3_gate_audit import R3Failure, file_tree_manifest_sha256
from src.multitrack_semantic_r3_stage_c_gate_trace import (
    _forbidden_hits,
    _git_state,
    _verify_hash,
    read_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    write_json_new,
    write_jsonl_new,
    writer_lock,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_stage_c_wake_asr.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_semantic_r3_stage_c_wake_asr.py"


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    resolved = resolve(path)
    spec = read_json(resolved)
    if spec.get("artifact_type") != "R3_STAGE_C_ROLE_BLIND_WAKE_FIRERED_ASR_SPEC":
        raise R3Failure("unexpected Stage-C wake-ASR spec")
    scope = spec.get("scope", {})
    protected = ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access")
    if any(int(scope.get(key, -1)) != 0 for key in protected):
        raise R3Failure("wake ASR must remain role-blind and protected-data blind")
    ladder = list(map(int, spec.get("firered", {}).get("oom_batch_ladder", [])))
    if ladder != [12, 8, 4, 2, 1] or int(spec["firered"]["initial_batch"]) != 12:
        raise R3Failure("FireRed OOM ladder drift")
    if int(spec["execution"]["rows_per_shard"]) % ladder[0] != 0:
        raise R3Failure("rows_per_shard must be divisible by initial batch")
    return spec, resolved, sha256_file(resolved)


def _verify_model_assets(spec: Mapping[str, Any]) -> dict[str, Any]:
    model_input = spec["inputs"]["firered_model_info"]
    _verify_hash(model_input["path"], model_input["sha256"], "FireRed model info")
    info = read_json(model_input["path"])
    if str(info.get("model_manifest_sha256")) != str(model_input["model_manifest_sha256"]):
        raise R3Failure("FireRed model manifest identity drift")
    model_root = resolve(spec["firered"]["model_root"])
    verified: list[dict[str, Any]] = []
    for row in info.get("model_files", []):
        path = model_root / str(row["relative_path"])
        observed = _verify_hash(path, row["sha256"], f"FireRed model asset {path.name}")
        if path.stat().st_size != int(row["bytes"]):
            raise R3Failure(f"FireRed model asset size drift: {path}")
        verified.append({"relative_path": str(row["relative_path"]), "sha256": observed, "bytes": path.stat().st_size})
    code_count, code_sha = file_tree_manifest_sha256(spec["firered"]["code_root"])
    if code_count != int(spec["firered"]["code_tree_file_count"]):
        raise R3Failure(f"FireRed code tree file-count drift: {code_count}")
    if code_sha != str(spec["firered"]["code_tree_manifest_sha256"]):
        raise R3Failure(f"FireRed code tree hash drift: {code_sha}")
    return {
        "model_info_sha256": str(model_input["sha256"]),
        "model_manifest_sha256": str(info["model_manifest_sha256"]),
        "model_files": verified,
        "code_tree_file_count": code_count,
        "code_tree_manifest_sha256": code_sha,
    }


def verify_inputs(spec: Mapping[str, Any], *, verify_wavs: bool = True) -> dict[str, Any]:
    trace_input = spec["inputs"]["gate_trace_receipt"]
    trace_sha = _verify_hash(trace_input["path"], trace_input["sha256"], "gate trace receipt")
    trace = read_json(trace_input["path"])
    if trace.get("status") != trace_input["required_status"]:
        raise R3Failure("gate trace is not complete")
    if any(int(trace.get(key, -1)) != 0 for key in ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access")):
        raise R3Failure("gate trace protected-data boundary drift")
    manifest_input = spec["inputs"]["global_track_manifest"]
    manifest_sha = _verify_hash(manifest_input["path"], manifest_input["sha256"], "global track manifest")
    artifact = trace.get("artifacts", {}).get("global_track_manifest", {})
    if artifact.get("sha256") != manifest_sha or int(artifact.get("rows", -1)) != int(manifest_input["rows"]):
        raise R3Failure("gate trace/global manifest binding drift")
    rows = read_jsonl(manifest_input["path"])
    tasks = build_wake_tasks(rows, expected=int(manifest_input["wake_rows"]), verify_wavs=verify_wavs)
    observed = {
        "gate_trace_receipt_sha256": trace_sha,
        "global_track_manifest_sha256": manifest_sha,
        "global_track_rows": len(rows),
        "wake_rows": len(tasks),
        "firered": _verify_model_assets(spec),
    }
    for name, expected in spec["protected_files"].items():
        observed[f"protected:{name}"] = _verify_hash(name, expected, name)
    return observed


def build_wake_tasks(
    rows: Sequence[Mapping[str, Any]], *, expected: int | None = None, verify_wavs: bool = False
) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for row in rows:
        if str(row.get("stream")) != "wake":
            continue
        task = {
            "global_track_id": str(row.get("global_track_id") or ""),
            "item_id": str(row.get("item_id") or ""),
            "wav_path": str(row.get("wav_path") or ""),
            "wav_sha256": str(row.get("wav_sha256") or "").upper(),
        }
        if not all(task.values()):
            raise R3Failure("incomplete wake global-track task")
        if verify_wavs:
            _verify_hash(task["wav_path"], task["wav_sha256"], task["global_track_id"])
        tasks.append(task)
    ids = [row["global_track_id"] for row in tasks]
    if len(ids) != len(set(ids)):
        raise R3Failure("duplicate wake global_track_id")
    if expected is not None and len(tasks) != int(expected):
        raise R3Failure(f"wake global-track count drift: {len(tasks)} != {expected}")
    return tasks


def is_capacity_error(error: BaseException, aliases: Sequence[str]) -> bool:
    message = f"{type(error).__name__}: {error}".casefold()
    return any(str(alias).casefold() in message for alias in aliases)


def _empty_cuda_cache() -> None:
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        return


def transcribe_tasks(
    model: Any,
    tasks: Sequence[Mapping[str, str]],
    ladder: Sequence[int],
    aliases: Sequence[str],
    state: MutableMapping[str, int],
    *,
    empty_cache: Callable[[], None] = _empty_cuda_cache,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    calls: Counter[int] = Counter()
    rows_by_batch: Counter[int] = Counter()
    oom_by_batch: Counter[int] = Counter()
    row_errors: Counter[str] = Counter()
    offset = 0
    while offset < len(tasks):
        progressed = False
        start_index = min(int(state.get("ladder_index", 0)), len(ladder) - 1)
        for ladder_index in range(start_index, len(ladder)):
            batch = int(ladder[ladder_index])
            size = min(batch, len(tasks) - offset)
            current = tasks[offset : offset + size]
            ids = [str(row["global_track_id"]) for row in current]
            paths = [str(row["wav_path"]) for row in current]
            started = time.perf_counter()
            try:
                values = model.transcribe(ids, paths)
                if len(values) != size:
                    raise RuntimeError(f"FireRed returned {len(values)} rows for batch {size}")
            except Exception as error:
                if is_capacity_error(error, aliases):
                    oom_by_batch[batch] += 1
                    empty_cache()
                    if ladder_index == len(ladder) - 1:
                        raise R3Failure(f"FireRed capacity failure at batch=1: {error}") from error
                    state["ladder_index"] = ladder_index + 1
                    continue
                if size > 1:
                    state["ladder_index"] = min(ladder_index + 1, len(ladder) - 1)
                    continue
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                row_errors[type(error).__name__] += 1
                task = current[0]
                rows.append(
                    {
                        "global_track_id": str(task["global_track_id"]),
                        "item_id": str(task["item_id"]),
                        "text": "",
                        "status": f"error:{type(error).__name__}",
                        "batch_size": 1,
                        "latency_ms_amortized": elapsed_ms,
                    }
                )
                calls[1] += 1
                rows_by_batch[1] += 1
                offset += 1
                progressed = True
                break
            elapsed_ms = (time.perf_counter() - started) * 1000.0 / max(size, 1)
            for task, value in zip(current, values, strict=True):
                rows.append(
                    {
                        "global_track_id": str(task["global_track_id"]),
                        "item_id": str(task["item_id"]),
                        "text": str(value.get("text", "")),
                        "status": "ok",
                        "batch_size": size,
                        "latency_ms_amortized": elapsed_ms,
                    }
                )
            calls[size] += 1
            rows_by_batch[size] += size
            offset += size
            state["ladder_index"] = ladder_index
            progressed = True
            break
        if not progressed:
            raise R3Failure("FireRed ASR made no progress")
    return rows, {
        "calls_by_batch": {str(key): value for key, value in sorted(calls.items())},
        "rows_by_batch": {str(key): value for key, value in sorted(rows_by_batch.items())},
        "capacity_failures_by_batch": {str(key): value for key, value in sorted(oom_by_batch.items())},
        "row_errors": dict(sorted(row_errors.items())),
        "next_ladder_index": int(state.get("ladder_index", 0)),
    }


def validate_output_rows(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> None:
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"forbidden role/label fields in wake ASR: {hits}")
    expected = {"global_track_id", "item_id", "text", "status", "batch_size", "latency_ms_amortized"}
    if any(set(row) != expected for row in rows):
        raise R3Failure("wake ASR output schema drift")


def _load_model(spec: Mapping[str, Any]) -> tuple[Any, Any, float]:
    import torch

    if not torch.cuda.is_available():
        raise R3Failure("Stage-C wake FireRed ASR requires CUDA")
    package_root = resolve(spec["firered"]["code_root"]) / "fireredasr2s"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    seed = int(spec["execution"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.perf_counter()
    model = FireRedAsr2.from_pretrained(
        "aed", str(resolve(spec["firered"]["model_root"])), FireRedAsr2Config(**spec["firered"]["decode"])
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    smoke = model.transcribe(["r3_stage_c_warmup"], [str(resolve(spec["firered"]["smoke_wav"]))])
    expected = str(spec["firered"]["smoke_expected_text"])
    if not smoke or str(smoke[0].get("text", "")) != expected:
        raise R3Failure(f"FireRed warmup mismatch: {smoke}")
    return model, torch, load_seconds


def _shard_paths(root: Path, index: int) -> tuple[Path, Path]:
    directory = root / "shards"
    return directory / f"shard_{index:04d}.jsonl", directory / f"shard_{index:04d}.receipt.json"


def _validate_existing_shard(
    root: Path, index: int, tasks: Sequence[Mapping[str, str]], spec_sha: str
) -> dict[str, Any] | None:
    raw_path, receipt_path = _shard_paths(root, index)
    if not receipt_path.is_file() and not raw_path.is_file():
        return None
    if not receipt_path.is_file() or not raw_path.is_file():
        raise R3Failure(f"incomplete wake-ASR shard pair: {index}")
    receipt = read_json(receipt_path)
    if receipt.get("execution_spec_sha256") != spec_sha or int(receipt.get("shard_index", -1)) != index:
        raise R3Failure(f"wake-ASR shard receipt drift: {index}")
    rows = read_jsonl(raw_path)
    ids = [str(row.get("global_track_id")) for row in rows]
    expected = [str(row["global_track_id"]) for row in tasks]
    if ids != expected or int(receipt.get("rows", -1)) != len(expected):
        raise R3Failure(f"wake-ASR shard ID drift: {index}")
    _verify_hash(raw_path, receipt["raw_sha256"], f"wake-ASR shard {index}")
    return receipt


def _atomic_progress(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _merge_counter(target: Counter[int], values: Mapping[str, Any]) -> None:
    target.update({int(key): int(value) for key, value in values.items()})


def run_asr(spec_path: str | Path = DEFAULT_SPEC, *, smoke: bool = False) -> dict[str, Any]:
    spec, spec_resolved, spec_sha = load_spec(spec_path)
    root = resolve(spec["smoke_root"] if smoke else spec["output_root"])
    final_receipt_path = root / spec["execution"]["receipt"]
    if final_receipt_path.is_file():
        receipt = read_json(final_receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing wake-ASR receipt binds a different spec")
        return receipt
    if not smoke:
        freeze_path = root / spec["execution"]["freeze_receipt"]
        if not freeze_path.is_file() or read_json(freeze_path).get("execution_spec_sha256") != spec_sha:
            raise R3Failure("freeze wake ASR before full execution")
    observed = verify_inputs(spec, verify_wavs=True)
    tasks = build_wake_tasks(
        read_jsonl(spec["inputs"]["global_track_manifest"]["path"]),
        expected=int(spec["inputs"]["global_track_manifest"]["wake_rows"]),
        verify_wavs=False,
    )
    if smoke:
        tasks = tasks[: int(spec["execution"]["smoke_rows"])]
    model, torch, load_seconds = _load_model(spec)
    torch.cuda.reset_peak_memory_stats()
    ladder = list(map(int, spec["firered"]["oom_batch_ladder"]))
    aliases = list(map(str, spec["firered"]["capacity_error_aliases"]))
    state: dict[str, int] = {"ladder_index": 0}
    shard_receipts: list[dict[str, Any]] = []
    calls: Counter[int] = Counter()
    rows_by_batch: Counter[int] = Counter()
    capacity_failures: Counter[int] = Counter()
    row_errors: Counter[str] = Counter()
    started = time.perf_counter()
    try:
        with writer_lock(root, str(spec["execution"]["writer_lock"])):
            size = int(spec["execution"]["rows_per_shard"])
            for index, offset in enumerate(range(0, len(tasks), size)):
                current = tasks[offset : offset + size]
                existing = _validate_existing_shard(root, index, current, spec_sha)
                if existing is None:
                    rows, stats = transcribe_tasks(model, current, ladder, aliases, state)
                    validate_output_rows(rows, spec)
                    raw_path, receipt_path = _shard_paths(root, index)
                    raw_sha = write_jsonl_new(raw_path, rows)
                    receipt = {
                        "schema_version": 1,
                        "artifact_type": "R3_STAGE_C_WAKE_FIRERED_SHARD_RECEIPT",
                        "status": "COMPLETE",
                        "created_at": utc_now(),
                        "execution_spec_sha256": spec_sha,
                        "shard_index": index,
                        "rows": len(rows),
                        "first_global_track_id": rows[0]["global_track_id"],
                        "last_global_track_id": rows[-1]["global_track_id"],
                        "raw_path": str(raw_path),
                        "raw_sha256": raw_sha,
                        "stats": stats,
                    }
                    write_json_new(receipt_path, receipt)
                else:
                    receipt = existing
                    state["ladder_index"] = int(receipt["stats"].get("next_ladder_index", state["ladder_index"]))
                shard_receipts.append(receipt)
                _merge_counter(calls, receipt["stats"].get("calls_by_batch", {}))
                _merge_counter(rows_by_batch, receipt["stats"].get("rows_by_batch", {}))
                _merge_counter(capacity_failures, receipt["stats"].get("capacity_failures_by_batch", {}))
                row_errors.update({str(k): int(v) for k, v in receipt["stats"].get("row_errors", {}).items()})
                progress = {
                    "status": "RUNNING",
                    "completed_rows": offset + len(current),
                    "total_rows": len(tasks),
                    "completed_shards": len(shard_receipts),
                    "selected_batch": ladder[state["ladder_index"]],
                    "capacity_failures_by_batch": {str(k): v for k, v in sorted(capacity_failures.items())},
                    "updated_at": utc_now(),
                }
                _atomic_progress(root / spec["execution"]["progress"], progress)
                print(json.dumps({"stage": "wake-asr-smoke" if smoke else "wake-asr", **progress}, ensure_ascii=False), flush=True)
            all_rows: list[dict[str, Any]] = []
            for index in range(len(shard_receipts)):
                all_rows.extend(read_jsonl(_shard_paths(root, index)[0]))
            if [row["global_track_id"] for row in all_rows] != [row["global_track_id"] for row in tasks]:
                raise R3Failure("merged wake-ASR ID coverage drift")
            validate_output_rows(all_rows, spec)
            raw_path = root / spec["execution"]["raw_output"]
            raw_sha = write_jsonl_new(raw_path, all_rows)
            status = "BOUNDED_ROLE_BLIND_WAKE_ASR_SMOKE_PASS" if smoke else "FULL_ROLE_BLIND_WAKE_ASR_COMPLETE"
            receipt = {
                "schema_version": 1,
                "artifact_type": "R3_STAGE_C_WAKE_FIRERED_ASR_RECEIPT",
                "status": status,
                "created_at": utc_now(),
                "execution_spec": {"path": str(spec_resolved), "sha256": spec_sha},
                "execution_spec_sha256": spec_sha,
                "runner_sha256": sha256_file(RUNNER_PATH),
                "tests_sha256": sha256_file(TEST_PATH),
                "input_evidence": observed,
                "rows": len(all_rows),
                "ok_rows": sum(str(row["status"]) == "ok" for row in all_rows),
                "error_rows": sum(str(row["status"]) != "ok" for row in all_rows),
                "empty_ok_rows": sum(str(row["status"]) == "ok" and not str(row["text"]).strip() for row in all_rows),
                "raw_output": {"path": str(raw_path), "sha256": raw_sha},
                "shards": [
                    {"path": str(_shard_paths(root, index)[1]), "sha256": sha256_file(_shard_paths(root, index)[1])}
                    for index in range(len(shard_receipts))
                ],
                "initial_batch": ladder[0],
                "final_selected_batch": ladder[state["ladder_index"]],
                "calls_by_batch": {str(k): v for k, v in sorted(calls.items())},
                "rows_by_batch": {str(k): v for k, v in sorted(rows_by_batch.items())},
                "capacity_failures_by_batch": {str(k): v for k, v in sorted(capacity_failures.items())},
                "row_errors": dict(sorted(row_errors.items())),
                "model_load_seconds": load_seconds,
                "runtime_seconds": time.perf_counter() - started,
                "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "git": _git_state(),
                "role_key_access": 0,
                "external_test_access": 0,
                "dataset_a_audio_access": 0,
                "dataset_a_label_access": 0,
                "new_CER_RR": False,
                "formal_default_modified": False,
            }
            write_json_new(final_receipt_path, receipt)
            if smoke:
                smoke_path = root / spec["execution"]["smoke_receipt"]
                write_json_new(smoke_path, {**receipt, "artifact_type": "R3_STAGE_C_WAKE_FIRERED_SMOKE_RECEIPT"})
            return receipt
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def freeze(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    root = resolve(spec["output_root"])
    receipt_path = root / spec["execution"]["freeze_receipt"]
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing wake-ASR freeze binds a different spec")
        return receipt
    smoke_path = resolve(spec["smoke_root"]) / spec["execution"]["smoke_receipt"]
    if not smoke_path.is_file():
        raise R3Failure("wake-ASR smoke must pass before freeze")
    smoke = read_json(smoke_path)
    if smoke.get("status") != "BOUNDED_ROLE_BLIND_WAKE_ASR_SMOKE_PASS" or int(smoke.get("error_rows", -1)) != 0:
        raise R3Failure("wake-ASR smoke is not a clean pass")
    if smoke.get("execution_spec_sha256") != spec_sha:
        raise R3Failure("wake-ASR smoke binds a different spec")
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_WAKE_FIRERED_FREEZE_RECEIPT",
        "status": "FROZEN_BEFORE_FULL_ROLE_BLIND_WAKE_ASR",
        "created_at": utc_now(),
        "execution_spec": {"path": str(path), "sha256": spec_sha},
        "execution_spec_sha256": spec_sha,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "tests_sha256": sha256_file(TEST_PATH),
        "smoke_receipt": {"path": str(smoke_path), "sha256": sha256_file(smoke_path)},
        "input_evidence": verify_inputs(spec, verify_wavs=False),
        "protected_files": {key: sha256_file(key) for key in spec["protected_files"]},
        "git": _git_state(),
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    write_json_new(receipt_path, receipt)
    return receipt


def status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    result: dict[str, Any] = {"spec": {"path": str(path), "sha256": spec_sha}}
    for key, root_value, name in (
        ("smoke", spec["smoke_root"], spec["execution"]["smoke_receipt"]),
        ("freeze", spec["output_root"], spec["execution"]["freeze_receipt"]),
        ("run", spec["output_root"], spec["execution"]["receipt"]),
    ):
        target = resolve(root_value) / name
        result[key] = {"path": str(target), "sha256": sha256_file(target), "receipt": read_json(target)} if target.is_file() else None
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="XH-202615 R3 Stage-C role-blind wake FireRed ASR")
    parser.add_argument("command", choices=["validate", "smoke", "freeze", "run", "status"])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "validate":
        spec, path, spec_sha = load_spec(args.spec)
        result = {"status": "VALID", "path": str(path), "sha256": spec_sha, "inputs": verify_inputs(spec, verify_wavs=False)}
    elif args.command == "smoke":
        result = run_asr(args.spec, smoke=True)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run":
        result = run_asr(args.spec, smoke=False)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
