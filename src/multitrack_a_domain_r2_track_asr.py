"""Incremental multi-ASR for the dev-frozen R2 G1 acoustic gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.multitrack_semantic_r2 import (
    _run_firered_cache,
    _run_funasr_cache,
    _write_global_error_text_cache,
)
from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)
from src.multitrack_semantic_r3_stage_c_wake_asr import _verify_model_assets


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r2_track_asr.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r2_track_asr.py"
ENGINES = ("firered", "sensevoice", "paraformer")


def _root(spec: Mapping[str, Any], smoke: bool = False) -> Path:
    return resolve(spec["smoke_root"] if smoke else spec["output_root"])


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
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R2_INCREMENTAL_TRACK_ASR_SPEC":
        raise R3Failure("unexpected A-domain R2 incremental ASR artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_G1_GATE_SEAL_BEFORE_INCREMENTAL_TRACK_ASR":
        raise R3Failure("A-domain R2 incremental ASR status drift")
    scope = spec.get("scope", {})
    if scope.get("downstream_gate_candidate") != "G1_high_recall" or bool(scope.get("holdout_results_used_to_change_gate")):
        raise R3Failure("R2 downstream gate lineage drift")
    if int(scope.get("dataset_a_label_access", -1)) != 0 or bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("R2 incremental ASR isolation/default drift")
    if tuple(spec["execution"].get("engines", [])) != ENGINES:
        raise R3Failure("R2 incremental ASR engine family drift")
    if list(map(int, spec["firered"].get("oom_batch_ladder", []))) != [12, 8, 4, 2, 1]:
        raise R3Failure("R2 FireRed OOM ladder drift")
    if int(spec["models"]["firered"]["preferred_batch_size"]) != 12:
        raise R3Failure("R2 FireRed batch drift")
    if int(spec["models"]["sensevoice"]["batch_rows"]) != 32 or int(spec["models"]["paraformer"]["batch_rows"]) != 32:
        raise R3Failure("R2 FunASR batch drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    actual = {str(path): sha256_file(path) for path in spec["protected_files"]}
    expected = {str(path): str(value).upper() for path, value in spec["protected_files"].items()}
    if actual != expected:
        raise R3Failure("protected file hash drift")
    return actual


def build_tasks(rows: Sequence[Mapping[str, Any]], candidate: str, *, verify_wavs: bool = False) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    seen: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        value = row.get("candidates", {}).get(candidate)
        if not sample_id or not isinstance(value, Mapping):
            raise R3Failure("R2 gate trace candidate/sample drift")
        if not bool(value.get("accepted")):
            if value.get("top1") is not None or value.get("top2") is not None:
                raise R3Failure("rejected R2 gate row carries an ASR path")
            continue
        for rank in ("top1", "top2"):
            path = value.get(rank)
            if path is None:
                continue
            task = {
                "global_track_id": str(path.get("command_track_uid") or ""),
                "item_id": sample_id,
                "wav_path": str(path.get("wav_path") or ""),
                "wav_sha256": str(path.get("wav_sha256") or "").upper(),
            }
            if not all(task.values()):
                raise R3Failure("incomplete R2 selected track task")
            prior = seen.get(task["global_track_id"])
            if prior is not None:
                if prior != task:
                    raise R3Failure("R2 selected track UID lineage drift")
                continue
            if verify_wavs:
                verify_hash(task["wav_path"], task["wav_sha256"], task["global_track_id"])
            seen[task["global_track_id"]] = task
            tasks.append(task)
    return tasks


def merge_reused_and_new(
    tasks: Sequence[Mapping[str, str]], engine: str,
    reused: Mapping[str, Mapping[str, Any]], new_rows: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, str]], int, int]:
    output: list[dict[str, str]] = []
    reused_count = new_count = 0
    for task in tasks:
        uid = str(task["global_track_id"])
        if uid in reused:
            value = reused[uid]
            output.append({"item_id": uid, "text": str(value["texts"][engine]), "status": str(value["statuses"][engine])})
            reused_count += 1
        elif uid in new_rows:
            value = new_rows[uid]
            output.append({"item_id": uid, "text": str(value["text"]), "status": str(value["status"])})
            new_count += 1
        else:
            raise R3Failure(f"missing R2 ASR result for {uid}/{engine}")
    return output, reused_count, new_count


def _validate_engine_rows(rows: Sequence[Mapping[str, Any]], tasks: Sequence[Mapping[str, str]], spec: Mapping[str, Any]) -> None:
    if any(set(row) != {"item_id", "text", "status"} for row in rows):
        raise R3Failure("R2 engine output schema drift")
    if [str(row["item_id"]) for row in rows] != [str(task["global_track_id"]) for task in tasks]:
        raise R3Failure("R2 engine output order drift")
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"R2 engine output forbidden fields: {hits}")


def _load_reused(spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    info = spec["inputs"]["r1_track_multi_asr"]
    verify_hash(info["path"], info["sha256"], "R1 track ASR cache")
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure("R1 track ASR cache row drift")
    result = {str(row["global_track_id"]): row for row in rows}
    if len(result) != len(rows):
        raise R3Failure("duplicate R1 track ASR UID")
    return result


def verify_inputs(
    spec: Mapping[str, Any], *, verify_wavs: bool = False, verify_models: bool = True,
) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]], dict[str, Any]]:
    inputs = spec["inputs"]
    for name in ("gate_verify_receipt", "dev_frozen_gate_models", "r1_track_asr_verify_receipt"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        receipt = load_json(info["path"])
        if receipt.get("status") != info["required_status"]:
            raise R3Failure(f"{name} status drift")
    model_receipt = load_json(inputs["dev_frozen_gate_models"]["path"])
    if model_receipt.get("downstream_track_asr_candidate") != inputs["gate_trace_sealed"]["candidate"]:
        raise R3Failure("R2 gate choice changed after dev freeze")
    trace_info = inputs["gate_trace_sealed"]
    verify_hash(trace_info["path"], trace_info["sha256"], "R2 sealed gate trace")
    trace = read_jsonl(trace_info["path"])
    if len(trace) != int(trace_info["rows"]):
        raise R3Failure("R2 sealed gate trace row drift")
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(trace, forbidden)))
    if hits:
        raise R3Failure(f"R2 sealed gate forbidden fields: {hits}")
    tasks = build_tasks(trace, str(trace_info["candidate"]), verify_wavs=verify_wavs)
    if len(tasks) != int(trace_info["unique_selected_wavs"]) or len(tasks) != int(spec["execution"]["expected_unique_selected_wavs"]):
        raise R3Failure(f"R2 selected WAV count drift: {len(tasks)}")
    reused = _load_reused(spec)
    reused_count = sum(str(task["global_track_id"]) in reused for task in tasks)
    if reused_count != int(spec["execution"]["expected_reused_wavs"]):
        raise R3Failure(f"R2 reused WAV count drift: {reused_count}")
    if len(tasks) - reused_count != int(spec["execution"]["expected_new_wavs"]):
        raise R3Failure("R2 new WAV count drift")
    evidence: dict[str, Any] = {
        "gate_trace_sha256": sha256_file(resolve(trace_info["path"])),
        "tasks": len(tasks),
        "reused_tasks": reused_count,
        "new_tasks": len(tasks) - reused_count,
        "r1_track_asr_sha256": sha256_file(resolve(inputs["r1_track_multi_asr"]["path"])),
    }
    for name in ("firered_core", "funasr_core", "reused_multi_asr_core"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        evidence[f"{name}_sha256"] = sha256_file(info["path"])
    if verify_models:
        evidence["firered"] = _verify_model_assets(spec)
        for engine in ("sensevoice", "paraformer"):
            model = spec["models"][engine]
            weight = resolve(model["model_path"]) / str(model["weight_file"])
            verify_hash(weight, model["weight_sha256"], f"{engine} model weight")
            evidence[engine] = {"model_id": model["model_id"], "weight_sha256": sha256_file(weight)}
    _protected(spec)
    return tasks, reused, evidence


def _wrapper_path(spec: Mapping[str, Any], engine: str, *, smoke: bool) -> Path:
    return _root(spec, smoke) / f"A_DOMAIN_R2_G1_TRACK_{engine.upper()}_WRAPPER_RECEIPT.json"


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    tasks, _, evidence = verify_inputs(spec, verify_wavs=False, verify_models=True)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_TRACK_ASR_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R2_G1_INCREMENTAL_TRACK_ASR_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "tasks": len(tasks),
        "reused_tasks": evidence["reused_tasks"],
        "new_tasks": evidence["new_tasks"],
        "input_evidence": evidence,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_root(spec) / str(spec["execution"]["audit_receipt"]), receipt)
    return receipt


def _run_core(
    spec: dict[str, Any], engine: str, tasks: Sequence[Mapping[str, str]],
    output_path: Path, core_receipt_path: Path, receipt_tag: str,
) -> tuple[dict[str, Any], str | None]:
    tuples = [(str(task["global_track_id"]), resolve(task["wav_path"])) for task in tasks]
    cfg = dict(spec)
    global_error: str | None = None
    try:
        if engine == "firered":
            core = _run_firered_cache(cfg, tuples, output_path, core_receipt_path, receipt_tag)
        else:
            core = _run_funasr_cache(cfg, engine, tuples, output_path, core_receipt_path)
    except Exception as error:
        global_error = f"{type(error).__name__}:{error}"
        core = _write_global_error_text_cache(tuples, output_path, core_receipt_path, receipt_tag, engine, error)
    return core, global_error


def _run_engine(spec: dict[str, Any], spec_sha: str, engine: str, *, smoke: bool) -> dict[str, Any]:
    if engine not in ENGINES:
        raise R3Failure(f"unregistered R2 track ASR engine: {engine}")
    wrapper_path = _wrapper_path(spec, engine, smoke=smoke)
    if wrapper_path.is_file():
        prior = load_json(wrapper_path)
        if prior.get("protocol_sha256") != spec_sha:
            raise R3Failure(f"existing R2 {engine} wrapper binds another protocol")
        return prior
    if not smoke:
        freeze_path = _root(spec) / str(spec["execution"]["freeze_receipt"])
        if not freeze_path.is_file():
            raise R3Failure("freeze R2 track ASR before full run")
        frozen = load_json(freeze_path)
        if (
            frozen.get("protocol_sha256") != spec_sha
            or str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__))
            or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH)
        ):
            raise R3Failure("R2 track ASR freeze/code/test drift")
    tasks, reused, evidence = verify_inputs(spec, verify_wavs=True, verify_models=False)
    root = _root(spec, smoke)
    engine_root = root / engine
    core_output = engine_root / ("smoke_raw.jsonl" if smoke else "new_raw.jsonl")
    core_receipt_path = engine_root / ("SMOKE_CORE_RECEIPT.json" if smoke else "NEW_CORE_RECEIPT.json")
    final_output = engine_root / "raw.jsonl"
    with WriterLock(root, f"A_DOMAIN_R2_G1_TRACK_{engine.upper()}_WRITER.lock"):
        if smoke:
            selected = tasks[: int(spec["execution"]["smoke_rows"])]
            core, global_error = _run_core(spec, engine, selected, core_output, core_receipt_path, f"A_DOMAIN_R2_G1_TRACK_{engine.upper()}_SMOKE_CORE_RECEIPT")
            verify_hash(core_output, core["output"]["sha256"], f"R2 {engine} smoke output")
            rows = read_jsonl(core_output)
            _validate_engine_rows(rows, selected, spec)
            final_sha = write_jsonl_new(final_output, rows)
            reused_count = 0
            new_count = len(rows)
            final_tasks = selected
        else:
            missing = [task for task in tasks if str(task["global_track_id"]) not in reused]
            core, global_error = _run_core(spec, engine, missing, core_output, core_receipt_path, f"A_DOMAIN_R2_G1_TRACK_{engine.upper()}_NEW_CORE_RECEIPT")
            verify_hash(core_output, core["output"]["sha256"], f"R2 {engine} new output")
            new_rows_list = read_jsonl(core_output)
            _validate_engine_rows(new_rows_list, missing, spec)
            new_rows = {str(row["item_id"]): row for row in new_rows_list}
            rows, reused_count, new_count = merge_reused_and_new(tasks, engine, reused, new_rows)
            _validate_engine_rows(rows, tasks, spec)
            final_sha = write_jsonl_new(final_output, rows)
            final_tasks = tasks
    global_failure = bool(core.get("global_model_failure"))
    status = (
        "A_DOMAIN_R2_G1_TRACK_ASR_SMOKE_ENGINE_PASS"
        if smoke and not global_failure and int(core.get("errors", -1)) == 0
        else ("A_DOMAIN_R2_G1_TRACK_ASR_ENGINE_COMPLETE" if not global_failure else "A_DOMAIN_R2_G1_TRACK_ASR_ENGINE_PARTIAL_GLOBAL_FALLBACK")
    )
    wrapper = {
        "schema_version": 1,
        "artifact_type": f"XH202615_A_DOMAIN_R2_G1_TRACK_{engine.upper()}_WRAPPER_RECEIPT",
        "status": status,
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "engine": engine,
        "rows": len(final_tasks),
        "reused_rows": reused_count,
        "new_rows": new_count,
        "ok_rows": sum(str(row["status"]) == "ok" for row in rows),
        "error_rows": sum(str(row["status"]) != "ok" for row in rows),
        "empty_ok_rows": sum(str(row["status"]) == "ok" and not str(row["text"]).strip() for row in rows),
        "global_model_failure_on_new_rows": global_failure,
        "global_error": global_error,
        "output": {"path": str(final_output), "sha256": final_sha, "rows": len(rows)},
        "new_core_output": {"path": str(core_output), "sha256": sha256_file(core_output), "rows": new_count},
        "core_receipt": {"path": str(core_receipt_path), "sha256": sha256_file(core_receipt_path)},
        "input_evidence": evidence,
        "research_batch_only": True,
        "official_efficiency_batch": 1,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(wrapper_path, wrapper)
    return wrapper


def smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    engines = {engine: _run_engine(spec, spec_sha, engine, smoke=True) for engine in ENGINES}
    passed = all(value["status"] == "A_DOMAIN_R2_G1_TRACK_ASR_SMOKE_ENGINE_PASS" for value in engines.values())
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_G1_TRACK_ASR_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R2_G1_TRACK_ASR_SMOKE_PASS" if passed else "A_DOMAIN_R2_G1_TRACK_ASR_SMOKE_NO_GO",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "engines": {name: {"status": value["status"], "rows": value["rows"]} for name, value in engines.items()},
        "dataset_a_label_access": 0,
    }
    write_json_new(_root(spec, True) / str(spec["execution"]["smoke_receipt"]), receipt)
    if not passed:
        raise R3Failure("R2 G1 multi-ASR smoke NO_GO")
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _root(spec) / str(spec["execution"]["audit_receipt"])
    smoke_path = _root(spec, True) / str(spec["execution"]["smoke_receipt"])
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("R2 track ASR audit/smoke required before freeze")
    smoke_receipt = load_json(smoke_path)
    if smoke_receipt.get("status") != "A_DOMAIN_R2_G1_TRACK_ASR_SMOKE_PASS" or smoke_receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("R2 track ASR smoke is not a clean pass")
    tasks, _, evidence = verify_inputs(spec, verify_wavs=False, verify_models=True)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_G1_TRACK_ASR_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R2_G1_TRACK_ASR_FROZEN_BEFORE_FULL_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "tasks": len(tasks),
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH),
        "audit_receipt_sha256": sha256_file(audit_path),
        "smoke_receipt_sha256": sha256_file(smoke_path),
        "input_evidence": evidence,
        "research_batches": {name: int(value.get("preferred_batch_size", value.get("batch_rows", 1))) for name, value in spec["models"].items()},
        "official_efficiency_batch": 1,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_root(spec) / str(spec["execution"]["freeze_receipt"]), receipt)
    return receipt


def run_all(path: str | Path = DEFAULT_SPEC, engine: str | None = None) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    selected = [engine] if engine else list(ENGINES)
    return {name: _run_engine(spec, spec_sha, name, smoke=False) for name in selected}


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    tasks, _, _ = verify_inputs(spec, verify_wavs=False, verify_models=False)
    caches: dict[str, list[dict[str, Any]]] = {}
    wrappers: dict[str, dict[str, Any]] = {}
    for engine in ENGINES:
        wrapper_path = _wrapper_path(spec, engine, smoke=False)
        if not wrapper_path.is_file():
            raise R3Failure(f"missing R2 track ASR wrapper: {engine}")
        wrapper = load_json(wrapper_path)
        if wrapper.get("protocol_sha256") != spec_sha:
            raise R3Failure(f"R2 track ASR protocol drift: {engine}")
        verify_hash(wrapper["output"]["path"], wrapper["output"]["sha256"], f"R2 {engine} output")
        rows = read_jsonl(wrapper["output"]["path"])
        _validate_engine_rows(rows, tasks, spec)
        caches[engine] = rows
        wrappers[engine] = wrapper
    combined: list[dict[str, Any]] = []
    for index, task in enumerate(tasks):
        combined.append({
            "global_track_id": str(task["global_track_id"]),
            "item_id": str(task["item_id"]),
            "texts": {engine: str(caches[engine][index]["text"]) for engine in ENGINES},
            "statuses": {engine: str(caches[engine][index]["status"]) for engine in ENGINES},
        })
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(combined, forbidden)))
    if hits:
        raise R3Failure(f"R2 combined ASR forbidden fields: {hits}")
    combined_path = _root(spec) / str(spec["execution"]["combined_output"])
    combined_sha = write_jsonl_new(combined_path, combined)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_G1_TRACK_ASR_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R2_G1_INCREMENTAL_TRACK_MULTI_ASR_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(combined),
        "reused_rows": int(spec["execution"]["expected_reused_wavs"]),
        "new_rows": int(spec["execution"]["expected_new_wavs"]),
        "engine_counts": {
            engine: {
                "ok_rows": int(wrappers[engine]["ok_rows"]),
                "error_rows": int(wrappers[engine]["error_rows"]),
                "empty_ok_rows": int(wrappers[engine]["empty_ok_rows"]),
                "global_model_failure_on_new_rows": bool(wrappers[engine]["global_model_failure_on_new_rows"]),
            }
            for engine in ENGINES
        },
        "combined_output": {"path": str(combined_path), "sha256": combined_sha, "rows": len(combined)},
        "forbidden_field_hits": [],
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_root(spec) / str(spec["execution"]["verify_receipt"]), receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "smoke", "freeze", "run-all", "run-engine", "verify"))
    parser.add_argument("--engine", choices=ENGINES)
    parser.add_argument("--config", default=str(DEFAULT_SPEC))
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.config)
    elif args.command == "smoke":
        result = smoke(args.config)
    elif args.command == "freeze":
        result = freeze(args.config)
    elif args.command == "run-all":
        result = run_all(args.config)
    elif args.command == "run-engine":
        if args.engine is None:
            parser.error("run-engine requires --engine")
        result = run_all(args.config, args.engine)
    else:
        result = verify(args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
