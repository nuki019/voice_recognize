"""FireRed ASR for verified A-domain R1 wake global tracks."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_bytes,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)
from src.multitrack_semantic_r3_stage_c_wake_asr import (
    _load_model,
    _verify_model_assets,
    transcribe_tasks,
)


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_wake_asr.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_wake_asr.py"


def _root(spec: Mapping[str, Any], smoke: bool = False) -> Path:
    return resolve(spec["smoke_root"] if smoke else spec["output_root"])


def _replace_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_bytes(payload)


def _forbidden_hits(value: Any, forbidden: set[str]) -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in forbidden:
                hits.append(str(key))
            hits.extend(_forbidden_hits(child, forbidden))
    elif isinstance(value, (list, tuple)):
        for child in value:
            hits.extend(_forbidden_hits(child, forbidden))
    return hits


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_WAKE_ASR_SPEC":
        raise R3Failure("unexpected A-domain wake ASR artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_GLOBAL_TRACK_VERIFY_BEFORE_WAKE_ASR":
        raise R3Failure("wake ASR protocol status drift")
    scope = spec.get("scope", {})
    if int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("wake ASR protocol accesses labels")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("wake ASR protocol claims a formal result")
    ladder = list(map(int, spec.get("firered", {}).get("oom_batch_ladder", [])))
    if ladder != [12, 8, 4, 2, 1] or int(spec["firered"]["initial_batch"]) != 12:
        raise R3Failure("wake ASR batch ladder drift")
    if int(spec["execution"]["rows_per_shard"]) % 12 != 0:
        raise R3Failure("wake ASR shard size must divide initial batch")
    return spec, spec_path, sha256_file(spec_path)


def build_tasks(rows: Sequence[Mapping[str, Any]], verify_wavs: bool = False) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for row in rows:
        if str(row.get("stream")) != "wake":
            continue
        task = {
            "global_track_id": str(row.get("global_track_uid") or ""),
            "item_id": str(row.get("sample_id") or ""),
            "wav_path": str(row.get("wav_path") or ""),
            "wav_sha256": str(row.get("wav_sha256") or "").upper(),
        }
        if not all(task.values()):
            raise R3Failure("incomplete wake ASR task")
        if verify_wavs:
            verify_hash(task["wav_path"], task["wav_sha256"], task["global_track_id"])
        tasks.append(task)
    ids = [row["global_track_id"] for row in tasks]
    if len(ids) != len(set(ids)):
        raise R3Failure("duplicate wake ASR global-track UID")
    return tasks


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(path): sha256_file(path) for path in spec["protected_files"]}


def verify_inputs(spec: Mapping[str, Any], verify_wavs: bool) -> tuple[list[dict[str, str]], dict[str, Any]]:
    parent_info = spec["inputs"]["global_track_verify_receipt"]
    verify_hash(parent_info["path"], parent_info["sha256"], "global-track verify receipt")
    parent = load_json(parent_info["path"])
    if parent.get("status") != parent_info["required_status"] or int(parent.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("global-track parent receipt drift")
    manifest_info = spec["inputs"]["global_track_manifest"]
    verify_hash(manifest_info["path"], manifest_info["sha256"], "global-track WAV manifest")
    rows = read_jsonl(manifest_info["path"])
    if len(rows) != int(manifest_info["rows"]):
        raise R3Failure("global-track manifest row drift")
    tasks = build_tasks(rows, verify_wavs=verify_wavs)
    if len(tasks) != int(manifest_info["wake_rows"]):
        raise R3Failure(f"wake ASR task count drift: {len(tasks)}")
    core = spec["inputs"]["reused_asr_core"]
    verify_hash(core["path"], core["sha256"], "reused ASR core")
    assets = _verify_model_assets(spec)
    if _protected(spec) != {str(k): str(v).upper() for k, v in spec["protected_files"].items()}:
        raise R3Failure("protected file hash drift")
    return tasks, {"parent_receipt_sha256": sha256_file(parent_info["path"]), "manifest_sha256": sha256_file(manifest_info["path"]), "wake_rows": len(tasks), "firered": assets, "reused_asr_core_sha256": sha256_file(core["path"])}


def validate_output(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> None:
    expected = {"global_track_id", "item_id", "text", "status", "batch_size", "latency_ms_amortized"}
    if any(set(row) != expected for row in rows):
        raise R3Failure("wake ASR output schema drift")
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"wake ASR forbidden fields: {hits}")


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    tasks, evidence = verify_inputs(spec, verify_wavs=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_WAKE_ASR_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_WAKE_ASR_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "tasks": len(tasks),
        "input_evidence": evidence,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_root(spec) / "A_DOMAIN_R1_WAKE_ASR_AUDIT_RECEIPT.json", receipt)
    return receipt


def _shard_paths(root: Path, index: int) -> tuple[Path, Path]:
    return root / "shards" / f"shard_{index:04d}.jsonl", root / "shards" / f"shard_{index:04d}.receipt.json"


def _existing_shard(root: Path, index: int, tasks: Sequence[Mapping[str, str]], spec_sha: str) -> dict[str, Any] | None:
    raw_path, receipt_path = _shard_paths(root, index)
    if not raw_path.exists() and not receipt_path.exists():
        return None
    if not raw_path.is_file() or not receipt_path.is_file():
        raise R3Failure(f"incomplete wake ASR shard {index}")
    receipt = load_json(receipt_path)
    if receipt.get("protocol_sha256") != spec_sha or int(receipt.get("shard_index", -1)) != index:
        raise R3Failure(f"wake ASR shard receipt drift {index}")
    verify_hash(raw_path, receipt["raw_sha256"], f"wake ASR shard {index}")
    rows = read_jsonl(raw_path)
    if [str(row["global_track_id"]) for row in rows] != [str(row["global_track_id"]) for row in tasks]:
        raise R3Failure(f"wake ASR shard ID drift {index}")
    return receipt


def _merge_counter(target: Counter[int], values: Mapping[str, Any]) -> None:
    target.update({int(key): int(value) for key, value in values.items()})


def run_asr(path: str | Path = DEFAULT_SPEC, smoke: bool = False) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    root = _root(spec, smoke)
    final_path = root / str(spec["execution"]["receipt"])
    if final_path.is_file():
        receipt = load_json(final_path)
        if receipt.get("protocol_sha256") != spec_sha:
            raise R3Failure("existing wake ASR result binds another protocol")
        return receipt
    if not smoke:
        freeze_path = _root(spec) / str(spec["execution"]["freeze_receipt"])
        if not freeze_path.is_file():
            raise R3Failure("freeze wake ASR before full run")
        frozen = load_json(freeze_path)
        if frozen.get("protocol_sha256") != spec_sha or str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)) or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
            raise R3Failure("wake ASR freeze/code drift")
    tasks, evidence = verify_inputs(spec, verify_wavs=True)
    if smoke:
        tasks = tasks[: int(spec["execution"]["smoke_rows"])]
    model, torch, load_seconds = _load_model(spec)
    torch.cuda.reset_peak_memory_stats()
    ladder = list(map(int, spec["firered"]["oom_batch_ladder"]))
    state: MutableMapping[str, int] = {"ladder_index": 0}
    calls: Counter[int] = Counter()
    rows_by_batch: Counter[int] = Counter()
    capacity: Counter[int] = Counter()
    errors: Counter[str] = Counter()
    shard_receipts: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        with WriterLock(root, str(spec["execution"]["writer_lock"])):
            size = int(spec["execution"]["rows_per_shard"])
            for index, offset in enumerate(range(0, len(tasks), size)):
                current = tasks[offset: offset + size]
                receipt = _existing_shard(root, index, current, spec_sha)
                if receipt is None:
                    rows, stats = transcribe_tasks(model, current, ladder, list(map(str, spec["firered"]["capacity_error_aliases"])), state)
                    validate_output(rows, spec)
                    raw_path, receipt_path = _shard_paths(root, index)
                    raw_sha = write_jsonl_new(raw_path, rows)
                    receipt = {
                        "schema_version": 1,
                        "artifact_type": "XH202615_A_DOMAIN_R1_WAKE_ASR_SHARD_RECEIPT",
                        "status": "A_DOMAIN_R1_WAKE_ASR_SHARD_COMPLETE",
                        "created_at": utc_now(),
                        "protocol_sha256": spec_sha,
                        "shard_index": index,
                        "rows": len(rows),
                        "raw_sha256": raw_sha,
                        "stats": stats,
                        "role_key_access": 0,
                        "dataset_a_label_access": 0,
                        "new_CER_RR": False,
                    }
                    write_json_new(receipt_path, receipt)
                else:
                    state["ladder_index"] = int(receipt["stats"].get("next_ladder_index", state["ladder_index"]))
                shard_receipts.append(receipt)
                _merge_counter(calls, receipt["stats"].get("calls_by_batch", {}))
                _merge_counter(rows_by_batch, receipt["stats"].get("rows_by_batch", {}))
                _merge_counter(capacity, receipt["stats"].get("capacity_failures_by_batch", {}))
                errors.update({str(k): int(v) for k, v in receipt["stats"].get("row_errors", {}).items()})
                _replace_json(root / str(spec["execution"]["progress"]), {
                    "schema_version": 1,
                    "artifact_type": "XH202615_A_DOMAIN_R1_WAKE_ASR_PROGRESS",
                    "updated_at": utc_now(),
                    "pid": os.getpid(),
                    "completed_rows": offset + len(current),
                    "total_rows": len(tasks),
                    "selected_batch": ladder[int(state["ladder_index"])],
                    "capacity_failures_by_batch": {str(k): v for k, v in sorted(capacity.items())},
                })
                print(json.dumps({"stage": "A_WAKE_ASR_SMOKE" if smoke else "A_WAKE_ASR", "done": offset + len(current), "total": len(tasks), "batch": ladder[int(state["ladder_index"])], "oom": dict(capacity)}, ensure_ascii=False), flush=True)
            all_rows: list[dict[str, Any]] = []
            for index in range(len(shard_receipts)):
                all_rows.extend(read_jsonl(_shard_paths(root, index)[0]))
            if [str(row["global_track_id"]) for row in all_rows] != [str(row["global_track_id"]) for row in tasks]:
                raise R3Failure("wake ASR merged ID coverage drift")
            validate_output(all_rows, spec)
            raw_path = root / str(spec["execution"]["raw_output"])
            raw_sha = write_jsonl_new(raw_path, all_rows)
            receipt = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_WAKE_ASR_RECEIPT",
                "status": "A_DOMAIN_R1_WAKE_ASR_SMOKE_PASS" if smoke else "A_DOMAIN_R1_WAKE_ASR_COMPLETE",
                "protocol_id": spec["protocol_id"],
                "protocol_sha256": spec_sha,
                "protocol_path": str(spec_path),
                "created_at": utc_now(),
                "runner_sha256": sha256_file(Path(__file__)),
                "test_sha256": sha256_file(TEST_PATH),
                "input_evidence": evidence,
                "rows": len(all_rows),
                "ok_rows": sum(str(row["status"]) == "ok" for row in all_rows),
                "error_rows": sum(str(row["status"]) != "ok" for row in all_rows),
                "empty_ok_rows": sum(str(row["status"]) == "ok" and not str(row["text"]).strip() for row in all_rows),
                "raw_output": {"path": str(raw_path), "sha256": raw_sha, "rows": len(all_rows)},
                "shards": [{"path": str(_shard_paths(root, index)[1]), "sha256": sha256_file(_shard_paths(root, index)[1])} for index in range(len(shard_receipts))],
                "initial_batch": ladder[0],
                "final_selected_batch": ladder[int(state["ladder_index"])],
                "calls_by_batch": {str(k): v for k, v in sorted(calls.items())},
                "rows_by_batch": {str(k): v for k, v in sorted(rows_by_batch.items())},
                "capacity_failures_by_batch": {str(k): v for k, v in sorted(capacity.items())},
                "row_errors": dict(sorted(errors.items())),
                "model_load_seconds": load_seconds,
                "runtime_seconds": time.perf_counter() - started,
                "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "research_batch_only": True,
                "official_efficiency_batch": 1,
                "role_key_access": 0,
                "dataset_a_label_access": 0,
                "new_CER_RR": False,
                "formal_default_modified": False,
                "protected_files": _protected(spec),
                "git": git_state(),
            }
            write_json_new(final_path, receipt)
            if smoke:
                write_json_new(root / str(spec["execution"]["smoke_receipt"]), receipt)
            return receipt
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    smoke_path = _root(spec, True) / str(spec["execution"]["smoke_receipt"])
    audit_path = _root(spec) / "A_DOMAIN_R1_WAKE_ASR_AUDIT_RECEIPT.json"
    if not smoke_path.is_file() or not audit_path.is_file():
        raise R3Failure("wake ASR audit/smoke required before freeze")
    smoke = load_json(smoke_path)
    if smoke.get("status") != "A_DOMAIN_R1_WAKE_ASR_SMOKE_PASS" or int(smoke.get("error_rows", -1)) != 0 or smoke.get("protocol_sha256") != spec_sha:
        raise R3Failure("wake ASR smoke is not a clean pass")
    tasks, evidence = verify_inputs(spec, verify_wavs=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_WAKE_ASR_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_WAKE_ASR_FROZEN_BEFORE_FULL_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "tasks": len(tasks),
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH),
        "smoke_receipt_sha256": sha256_file(smoke_path),
        "audit_receipt_sha256": sha256_file(audit_path),
        "input_evidence": evidence,
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_root(spec) / str(spec["execution"]["freeze_receipt"]), receipt)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    receipt_path = _root(spec) / str(spec["execution"]["receipt"])
    freeze_path = _root(spec) / str(spec["execution"]["freeze_receipt"])
    if not receipt_path.is_file() or not freeze_path.is_file():
        raise R3Failure("wake ASR full/freeze receipt missing")
    receipt = load_json(receipt_path)
    frozen = load_json(freeze_path)
    if receipt.get("protocol_sha256") != spec_sha or frozen.get("protocol_sha256") != spec_sha:
        raise R3Failure("wake ASR protocol drift")
    tasks, _ = verify_inputs(spec, verify_wavs=False)
    verify_hash(receipt["raw_output"]["path"], receipt["raw_output"]["sha256"], "wake ASR raw output")
    rows = read_jsonl(receipt["raw_output"]["path"])
    validate_output(rows, spec)
    if [str(row["global_track_id"]) for row in rows] != [str(row["global_track_id"]) for row in tasks]:
        raise R3Failure("wake ASR output task order drift")
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_WAKE_ASR_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_WAKE_ASR_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(rows),
        "ok_rows": sum(str(row["status"]) == "ok" for row in rows),
        "error_rows": sum(str(row["status"]) != "ok" for row in rows),
        "empty_ok_rows": sum(str(row["status"]) == "ok" and not str(row["text"]).strip() for row in rows),
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_root(spec) / "A_DOMAIN_R1_WAKE_ASR_VERIFY_RECEIPT.json", result)
    return result


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    result: dict[str, Any] = {"protocol_sha256": spec_sha}
    for key, target in (
        ("audit", _root(spec) / "A_DOMAIN_R1_WAKE_ASR_AUDIT_RECEIPT.json"),
        ("smoke", _root(spec, True) / str(spec["execution"]["smoke_receipt"])),
        ("freeze", _root(spec) / str(spec["execution"]["freeze_receipt"])),
        ("progress", _root(spec) / str(spec["execution"]["progress"])),
        ("run", _root(spec) / str(spec["execution"]["receipt"])),
        ("verify", _root(spec) / "A_DOMAIN_R1_WAKE_ASR_VERIFY_RECEIPT.json"),
    ):
        result[key] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "smoke", "freeze", "run", "verify", "status"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "smoke":
        result = run_asr(args.spec, smoke=True)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run":
        result = run_asr(args.spec, smoke=False)
    elif args.command == "verify":
        result = verify(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
