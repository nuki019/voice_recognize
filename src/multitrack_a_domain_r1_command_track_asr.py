"""Run FireRed, SenseVoice, and Paraformer on frozen selected command tracks."""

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


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_command_track_asr.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_command_track_asr.py"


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
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_COMMAND_TRACK_MULTI_ASR_SPEC":
        raise R3Failure("unexpected command-track ASR artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_COMMAND_MATCH_BEFORE_TRACK_ASR":
        raise R3Failure("command-track ASR protocol status drift")
    scope = spec.get("scope", {})
    if int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("command-track ASR isolation drift")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("command-track ASR protocol claims a formal result")
    if list(spec["execution"].get("engines", [])) != ["firered", "sensevoice", "paraformer"]:
        raise R3Failure("command-track ASR engine set drift")
    if list(map(int, spec["firered"].get("oom_batch_ladder", []))) != [12, 8, 4, 2, 1]:
        raise R3Failure("command-track FireRed ladder drift")
    if int(spec["models"]["firered"]["preferred_batch_size"]) != 12 or int(spec["models"]["sensevoice"]["batch_rows"]) != 32 or int(spec["models"]["paraformer"]["batch_rows"]) != 32:
        raise R3Failure("command-track research batch drift")
    if spec["models"]["firered"]["decode"] != spec["firered"]["decode"]:
        raise R3Failure("duplicated FireRed decode config drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(path): sha256_file(path) for path in spec["protected_files"]}


def build_tasks(
    rows: Sequence[Mapping[str, Any]],
    mode_priority: Sequence[str],
    *,
    verify_wavs: bool = False,
) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    seen: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            raise R3Failure("command-track selection missing sample id")
        modes = row.get("modes", {})
        if set(modes) != set(mode_priority):
            raise R3Failure("command-track selection mode drift")
        for mode in mode_priority:
            for rank in ("top1", "top2"):
                value = modes[mode].get(rank)
                if value is None:
                    continue
                task = {
                    "global_track_id": str(value.get("global_track_uid") or ""),
                    "item_id": sample_id,
                    "wav_path": str(value.get("wav_path") or ""),
                    "wav_sha256": str(value.get("wav_sha256") or "").upper(),
                }
                if not all(task.values()):
                    raise R3Failure("incomplete selected command-track task")
                prior = seen.get(task["global_track_id"])
                if prior is not None:
                    if prior != task:
                        raise R3Failure("selected command-track UID lineage drift")
                    continue
                if verify_wavs:
                    verify_hash(task["wav_path"], task["wav_sha256"], task["global_track_id"])
                seen[task["global_track_id"]] = task
                tasks.append(task)
    return tasks


def _validate_core_rows(rows: Sequence[Mapping[str, Any]], tasks: Sequence[Mapping[str, str]], spec: Mapping[str, Any]) -> None:
    if any(set(row) != {"item_id", "text", "status"} for row in rows):
        raise R3Failure("command-track core ASR output schema drift")
    if [str(row["item_id"]) for row in rows] != [str(task["global_track_id"]) for task in tasks]:
        raise R3Failure("command-track core ASR output order drift")
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"command-track ASR forbidden fields: {hits}")


def verify_inputs(spec: Mapping[str, Any], *, verify_wavs: bool = False, verify_models: bool = True) -> tuple[list[dict[str, str]], dict[str, Any]]:
    parent_info = spec["inputs"]["command_match_verify_receipt"]
    verify_hash(parent_info["path"], parent_info["sha256"], "command-match verify receipt")
    parent = load_json(parent_info["path"])
    if parent.get("status") != parent_info["required_status"] or int(parent.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("command-match parent receipt drift")
    selection_info = spec["inputs"]["command_selection"]
    verify_hash(selection_info["path"], selection_info["sha256"], "command-track selection")
    selection = read_jsonl(selection_info["path"])
    if len(selection) != int(selection_info["rows"]):
        raise R3Failure("command-track selection row drift")
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(selection, forbidden)))
    if hits:
        raise R3Failure(f"command-track selection forbidden fields: {hits}")
    tasks = build_tasks(selection, list(map(str, spec["execution"]["mode_priority"])), verify_wavs=verify_wavs)
    if len(tasks) != int(selection_info["unique_selected_wavs"]):
        raise R3Failure(f"command-track ASR task count drift: {len(tasks)}")
    evidence: dict[str, Any] = {
        "command_match_verify_receipt_sha256": sha256_file(parent_info["path"]),
        "command_selection_sha256": sha256_file(selection_info["path"]),
        "tasks": len(tasks),
    }
    for name in ("firered_core", "funasr_core", "reused_multi_asr_core"):
        core = spec["inputs"][name]
        evidence[f"{name}_sha256"] = sha256_file(core["path"])
        verify_hash(core["path"], core["sha256"], name)
    if verify_models:
        evidence["firered"] = _verify_model_assets(spec)
        for engine in ("sensevoice", "paraformer"):
            model = spec["models"][engine]
            weight = resolve(model["model_path"]) / str(model["weight_file"])
            verify_hash(weight, model["weight_sha256"], f"{engine} model weight")
            evidence[engine] = {
                "model_id": str(model["model_id"]),
                "weight_path": str(weight),
                "weight_sha256": sha256_file(weight),
            }
    if _protected(spec) != {str(k): str(v).upper() for k, v in spec["protected_files"].items()}:
        raise R3Failure("protected file hash drift")
    return tasks, evidence


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    tasks, evidence = verify_inputs(spec, verify_wavs=False, verify_models=True)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_TRACK_ASR_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_TRACK_ASR_INPUTS_VERIFIED",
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
    write_json_new(_root(spec) / str(spec["execution"]["audit_receipt"]), receipt)
    return receipt


def _wrapper_path(root: Path, engine: str) -> Path:
    return root / f"A_DOMAIN_R1_COMMAND_TRACK_{engine.upper()}_WRAPPER_RECEIPT.json"


def _run_engine(spec: dict[str, Any], spec_sha: str, engine: str, *, smoke: bool) -> dict[str, Any]:
    if engine not in spec["execution"]["engines"]:
        raise R3Failure(f"unregistered command-track ASR engine: {engine}")
    root = _root(spec, smoke)
    wrapper_path = _wrapper_path(root, engine)
    if wrapper_path.is_file():
        prior = load_json(wrapper_path)
        if prior.get("protocol_sha256") != spec_sha:
            raise R3Failure(f"existing {engine} wrapper binds another protocol")
        return prior
    if not smoke:
        freeze_path = _root(spec) / str(spec["execution"]["freeze_receipt"])
        if not freeze_path.is_file():
            raise R3Failure("freeze command-track ASR before full inference")
        frozen = load_json(freeze_path)
        if frozen.get("protocol_sha256") != spec_sha or str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__)) or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH):
            raise R3Failure("command-track ASR freeze/code drift")
    tasks, evidence = verify_inputs(spec, verify_wavs=True, verify_models=False)
    if smoke:
        tasks = tasks[: int(spec["execution"]["smoke_rows"])]
    tuples = [(str(task["global_track_id"]), resolve(task["wav_path"])) for task in tasks]
    engine_root = root / engine
    output_path = engine_root / "raw.jsonl"
    core_receipt_path = engine_root / "CORE_RECEIPT.json"
    cfg = dict(spec)
    cfg["output_root"] = str(root)
    global_error: str | None = None
    with WriterLock(root, f"A_DOMAIN_R1_COMMAND_TRACK_{engine.upper()}_WRITER.lock"):
        try:
            if engine == "firered":
                core = _run_firered_cache(cfg, tuples, output_path, core_receipt_path, "A_DOMAIN_R1_COMMAND_TRACK_FIRERED_CORE_RECEIPT")
            else:
                core = _run_funasr_cache(cfg, engine, tuples, output_path, core_receipt_path)
        except Exception as error:
            global_error = f"{type(error).__name__}:{error}"
            core = _write_global_error_text_cache(
                tuples,
                output_path,
                core_receipt_path,
                f"A_DOMAIN_R1_COMMAND_TRACK_{engine.upper()}_CORE_RECEIPT",
                engine,
                error,
            )
    verify_hash(output_path, core["output"]["sha256"], f"{engine} command-track raw")
    rows = read_jsonl(output_path)
    _validate_core_rows(rows, tasks, spec)
    wrapper = {
        "schema_version": 1,
        "artifact_type": f"XH202615_A_DOMAIN_R1_COMMAND_TRACK_{engine.upper()}_WRAPPER_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_TRACK_ASR_SMOKE_ENGINE_PASS" if smoke and not bool(core.get("global_model_failure")) and int(core.get("errors", -1)) == 0 else ("A_DOMAIN_R1_COMMAND_TRACK_ASR_ENGINE_COMPLETE" if not bool(core.get("global_model_failure")) else "A_DOMAIN_R1_COMMAND_TRACK_ASR_ENGINE_GLOBAL_FALLBACK"),
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "engine": engine,
        "rows": len(rows),
        "ok_rows": sum(str(row["status"]) == "ok" for row in rows),
        "error_rows": sum(str(row["status"]) != "ok" for row in rows),
        "empty_ok_rows": sum(str(row["status"]) == "ok" and not str(row["text"]).strip() for row in rows),
        "global_model_failure": bool(core.get("global_model_failure")),
        "global_error": global_error,
        "output": {"path": str(output_path), "sha256": sha256_file(output_path), "rows": len(rows)},
        "core_receipt": {"path": str(core_receipt_path), "sha256": sha256_file(core_receipt_path)},
        "input_evidence": evidence,
        "research_batch_only": True,
        "official_efficiency_batch": 1,
        "role_key_access": 0,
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
    engines = {engine: _run_engine(spec, spec_sha, engine, smoke=True) for engine in spec["execution"]["engines"]}
    passed = all(value["status"] == "A_DOMAIN_R1_COMMAND_TRACK_ASR_SMOKE_ENGINE_PASS" for value in engines.values())
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_TRACK_ASR_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_TRACK_ASR_SMOKE_PASS" if passed else "A_DOMAIN_R1_COMMAND_TRACK_ASR_SMOKE_NO_GO",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "engines": {
            name: {"status": value["status"], "rows": value["rows"], "error_rows": value["error_rows"], "wrapper_sha256": sha256_file(_wrapper_path(_root(spec, True), name))}
            for name, value in engines.items()
        },
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
    }
    write_json_new(_root(spec, True) / str(spec["execution"]["smoke_receipt"]), receipt)
    if not passed:
        raise R3Failure("command-track multi-ASR smoke NO_GO")
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _root(spec) / str(spec["execution"]["audit_receipt"])
    smoke_path = _root(spec, True) / str(spec["execution"]["smoke_receipt"])
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("command-track ASR audit/smoke required before freeze")
    smoke_receipt = load_json(smoke_path)
    if smoke_receipt.get("status") != "A_DOMAIN_R1_COMMAND_TRACK_ASR_SMOKE_PASS" or smoke_receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("command-track ASR smoke is not a clean pass")
    tasks, evidence = verify_inputs(spec, verify_wavs=False, verify_models=True)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_TRACK_ASR_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_TRACK_ASR_FROZEN_BEFORE_FULL_RUN",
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
        "engines": list(spec["execution"]["engines"]),
        "research_batches": {name: int(value.get("preferred_batch_size", value.get("batch_rows", 1))) for name, value in spec["models"].items()},
        "official_efficiency_batch": 1,
        "role_key_access": 0,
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
    selected = [engine] if engine else list(spec["execution"]["engines"])
    return {name: _run_engine(spec, spec_sha, name, smoke=False) for name in selected}


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    tasks, _ = verify_inputs(spec, verify_wavs=False, verify_models=False)
    caches: dict[str, list[dict[str, Any]]] = {}
    wrappers: dict[str, dict[str, Any]] = {}
    for engine in spec["execution"]["engines"]:
        wrapper_path = _wrapper_path(_root(spec), engine)
        if not wrapper_path.is_file():
            raise R3Failure(f"missing command-track ASR wrapper: {engine}")
        wrapper = load_json(wrapper_path)
        if wrapper.get("protocol_sha256") != spec_sha:
            raise R3Failure(f"command-track ASR protocol drift: {engine}")
        verify_hash(wrapper["output"]["path"], wrapper["output"]["sha256"], f"{engine} output")
        verify_hash(wrapper["core_receipt"]["path"], wrapper["core_receipt"]["sha256"], f"{engine} core receipt")
        rows = read_jsonl(wrapper["output"]["path"])
        _validate_core_rows(rows, tasks, spec)
        caches[engine] = rows
        wrappers[engine] = wrapper
    combined: list[dict[str, Any]] = []
    for index, task in enumerate(tasks):
        combined.append({
            "global_track_id": str(task["global_track_id"]),
            "item_id": str(task["item_id"]),
            "texts": {engine: str(caches[engine][index]["text"]) for engine in spec["execution"]["engines"]},
            "statuses": {engine: str(caches[engine][index]["status"]) for engine in spec["execution"]["engines"]},
        })
    forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
    hits = sorted(set(_forbidden_hits(combined, forbidden)))
    if hits:
        raise R3Failure(f"combined command-track ASR forbidden fields: {hits}")
    combined_path = _root(spec) / str(spec["execution"]["combined_output"])
    combined_sha = write_jsonl_new(combined_path, combined)
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_COMMAND_TRACK_ASR_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_COMMAND_TRACK_MULTI_ASR_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(combined),
        "engine_counts": {
            engine: {
                "ok_rows": int(wrappers[engine]["ok_rows"]),
                "error_rows": int(wrappers[engine]["error_rows"]),
                "empty_ok_rows": int(wrappers[engine]["empty_ok_rows"]),
                "global_model_failure": bool(wrappers[engine]["global_model_failure"]),
            }
            for engine in spec["execution"]["engines"]
        },
        "combined_output": {"path": str(combined_path), "sha256": combined_sha, "rows": len(combined)},
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_root(spec) / str(spec["execution"]["verify_receipt"]), result)
    return result


def status(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    result: dict[str, Any] = {"protocol_sha256": spec_sha}
    for key, target in (
        ("audit", _root(spec) / str(spec["execution"]["audit_receipt"])),
        ("smoke", _root(spec, True) / str(spec["execution"]["smoke_receipt"])),
        ("freeze", _root(spec) / str(spec["execution"]["freeze_receipt"])),
        ("verify", _root(spec) / str(spec["execution"]["verify_receipt"])),
    ):
        result[key] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
    result["engines"] = {engine: {"exists": _wrapper_path(_root(spec), engine).is_file()} for engine in spec["execution"]["engines"]}
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "smoke", "freeze", "run-all", "run-engine", "verify", "status"))
    parser.add_argument("--engine", choices=("firered", "sensevoice", "paraformer"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "smoke":
        result = smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run-all":
        result = run_all(args.spec)
    elif args.command == "run-engine":
        if args.engine is None:
            parser.error("run-engine requires --engine")
        result = run_all(args.spec, args.engine)
    elif args.command == "verify":
        result = verify(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
