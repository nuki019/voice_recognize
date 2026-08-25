"""Run restricted Qwen binary decisions and anonymous-ID selection for A-domain R1."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.multitrack_semantic_r2 import (
    _load_qwen,
    _qwen_generate,
    _run_qwen_request_cache,
    binary_messages,
    parse_binary_output,
    selector_messages,
    sha256_text,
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


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_qwen.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_qwen.py"
RUNNER_PATH = Path(__file__).resolve()
EXPECTED_ROWS = 1838
MODES = ("carrier_only", "carrier_minus_other")
STYLES = ("direct", "scaffold")
Q_CANDIDATES = {
    "Q0_carrier_only_full_direct": ("carrier_only", "direct"),
    "Q1_carrier_only_full_scaffold": ("carrier_only", "scaffold"),
    "Q2_carrier_minus_other_full_direct": ("carrier_minus_other", "direct"),
    "Q3_carrier_minus_other_full_scaffold": ("carrier_minus_other", "scaffold"),
}


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["output_root"])


def _out(spec: Mapping[str, Any], key: str) -> Path:
    return _root(spec) / str(spec["outputs"][key])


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
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_SPEC":
        raise R3Failure("unexpected A-domain restricted-Qwen artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_TEXT_POOL_BEFORE_QWEN":
        raise R3Failure("A-domain restricted-Qwen protocol status drift")
    scope = spec.get("scope", {})
    if int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("restricted-Qwen isolation drift")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("restricted-Qwen protocol claims a formal result")
    execution = spec.get("execution", {})
    if list(map(str, execution.get("styles", []))) != list(STYLES):
        raise R3Failure("restricted-Qwen style set drift")
    if list(map(str, execution.get("modes", []))) != list(MODES) or execution.get("pool") != "full":
        raise R3Failure("restricted-Qwen acoustic mode/pool drift")
    if not bool(execution.get("binary_exact_prompt_dedup")):
        raise R3Failure("restricted-Qwen exact-prompt dedup drift")
    expected_policies = {
        "zero_keep_policy": "reject_to_empty",
        "one_keep_policy": "copy_existing_candidate_text",
        "multi_keep_policy": "qwen_select_existing_anonymous_candidate_id",
        "binary_parse_failure_policy": "row_fallback_to_pre_qwen_fixed_candidate",
        "selector_parse_failure_policy": "fixed_best_among_kept",
        "global_model_failure_policy": "candidate_fallback_to_pre_qwen_fixed_predictions",
    }
    if any(execution.get(key) != value for key, value in expected_policies.items()):
        raise R3Failure("restricted-Qwen fallback policy drift")
    model = spec.get("models", {}).get("qwen", {})
    if model.get("model_id") != "Qwen/Qwen3.5-2B" or model.get("dtype") != "bfloat16":
        raise R3Failure("restricted-Qwen model identity/dtype drift")
    if bool(model.get("do_sample")) or bool(model.get("enable_thinking")):
        raise R3Failure("restricted-Qwen deterministic decode drift")
    if int(model.get("initial_batch_size", -1)) != 32 or list(map(int, model.get("oom_batch_ladder", []))) != [32, 24, 16, 8, 4, 2, 1]:
        raise R3Failure("restricted-Qwen batch ladder drift")
    if set(spec.get("candidate_matrix", {})) != set(Q_CANDIDATES):
        raise R3Failure("restricted-Qwen candidate matrix drift")
    for candidate_id, (mode, style) in Q_CANDIDATES.items():
        row = spec["candidate_matrix"][candidate_id]
        if row.get("mode") != mode or row.get("style") != style:
            raise R3Failure("restricted-Qwen candidate binding drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    actual = {str(path): sha256_file(path) for path in spec["protected_files"]}
    expected = {str(path): str(value).upper() for path, value in spec["protected_files"].items()}
    if actual != expected:
        raise R3Failure("protected file hash drift")
    return actual


def _verify_model_assets(spec: Mapping[str, Any]) -> dict[str, Any]:
    model = spec["models"]["qwen"]
    directory = resolve(model["model_dir"])
    if not directory.is_dir():
        raise R3Failure(f"missing Qwen model directory: {directory}")
    weight = directory / str(model["weight_file"])
    verify_hash(weight, model["weight_sha256"], "Qwen weight")
    assets: dict[str, str] = {str(model["weight_file"]): sha256_file(weight)}
    for name, expected in model["asset_sha256"].items():
        path = directory / str(name)
        verify_hash(path, expected, f"Qwen asset {name}")
        assets[str(name)] = sha256_file(path)
    return {
        "model_id": str(model["model_id"]),
        "model_dir": str(directory),
        "assets": assets,
    }


def _verify_inputs(spec: Mapping[str, Any], *, verify_model: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    inputs = spec["inputs"]
    for name in ("text_pool_freeze_receipt", "text_pool_verify_receipt"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        receipt = load_json(info["path"])
        if receipt.get("status") != info["required_status"] or int(receipt.get("dataset_a_label_access", -1)) != 0:
            raise R3Failure(f"{name} status/isolation drift")
    verify_hash(inputs["reused_qwen_core"]["path"], inputs["reused_qwen_core"]["sha256"], "reused Qwen core")
    info = inputs["hypothesis_manifest"]
    verify_hash(info["path"], info["sha256"], "text hypothesis manifest")
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]) or len(rows) != EXPECTED_ROWS:
        raise R3Failure("restricted-Qwen hypothesis row drift")
    expected_ids = [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]
    if [str(row.get("row_id") or "") for row in rows] != expected_ids:
        raise R3Failure("restricted-Qwen hypothesis order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(rows, forbidden)))
    if hits:
        raise R3Failure(f"restricted-Qwen hypothesis forbidden fields: {hits}")
    for row in rows:
        if set(row.get("modes", {})) != set(MODES):
            raise R3Failure("restricted-Qwen hypothesis mode drift")
        for mode_name in MODES:
            mode = row["modes"][mode_name]
            if "full" not in mode.get("pools", {}):
                raise R3Failure("restricted-Qwen full pool missing")
            pool = mode["pools"]["full"]
            representatives = pool.get("representatives", [])
            identifiers = [str(value.get("candidate_id") or "") for value in representatives]
            if len(identifiers) != len(set(identifiers)) or any(not value.startswith("cand_") for value in identifiers):
                raise R3Failure("restricted-Qwen anonymous candidate ID drift")
            if not bool(mode.get("acoustic_accepted")) and (representatives or str(pool["fixed"].get("content") or "")):
                raise R3Failure("restricted-Qwen hypothesis bypasses acoustic rejection")
            for value in representatives:
                if set(value) != {"candidate_id", "text", "family_support", "normalized_length"}:
                    raise R3Failure("restricted-Qwen representative schema drift")
                if not str(value.get("text") or ""):
                    raise R3Failure("restricted-Qwen empty representative")
    evidence: dict[str, Any] = {
        "text_pool_freeze_receipt_sha256": sha256_file(resolve(inputs["text_pool_freeze_receipt"]["path"])),
        "text_pool_verify_receipt_sha256": sha256_file(resolve(inputs["text_pool_verify_receipt"]["path"])),
        "hypothesis_manifest_sha256": sha256_file(resolve(info["path"])),
        "hypothesis_rows": len(rows),
        "representatives": {
            mode: sum(len(row["modes"][mode]["pools"]["full"]["representatives"]) for row in rows)
            for mode in MODES
        },
    }
    if verify_model:
        evidence["qwen"] = _verify_model_assets(spec)
    _protected(spec)
    return rows, evidence


def _binary_request_id(style: str, text: str) -> str:
    digest = hashlib.sha256((style + "\x1f" + text).encode("utf-8")).hexdigest().upper()
    return f"bin_{style}_{digest[:24]}"


def build_binary_requests(
    spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], style: str,
) -> list[dict[str, Any]]:
    if style not in STYLES:
        raise R3Failure(f"unregistered Qwen binary style: {style}")
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        for mode_name in MODES:
            for representative in row["modes"][mode_name]["pools"]["full"]["representatives"]:
                text = str(representative["text"])
                request_id = _binary_request_id(style, text)
                request = {
                    "request_id": request_id,
                    "kind": "binary",
                    "style": style,
                    "allowed_ids": [],
                    "messages": binary_messages(dict(spec), text, style),
                    "text_sha256": sha256_text(text),
                }
                prior = unique.setdefault(request_id, request)
                if prior["text_sha256"] != request["text_sha256"]:
                    raise R3Failure("binary exact-text dedup hash collision")
    return list(unique.values())


def _public_request(request: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "request_id": str(request["request_id"]),
        "kind": str(request["kind"]),
        "style": str(request.get("style") or ""),
        "mode": str(request.get("mode") or ""),
        "row_id": str(request.get("row_id") or ""),
        "allowed_ids": list(map(str, request.get("allowed_ids", []))),
        "text_sha256": str(request.get("text_sha256") or ""),
        "messages_sha256": sha256_text(json.dumps(request["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
    }


def _binary_dir(spec: Mapping[str, Any], style: str) -> Path:
    return _root(spec) / str(spec["outputs"]["binary_root"]) / style


def _selector_dir(spec: Mapping[str, Any], style: str) -> Path:
    return _root(spec) / str(spec["outputs"]["selector_root"]) / style


def _wrapper_path(directory: Path) -> Path:
    return directory / "WRAPPER_RECEIPT.json"


def _load_response_wrapper(directory: Path, label: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    wrapper_path = _wrapper_path(directory)
    if not wrapper_path.is_file():
        raise R3Failure(f"missing {label} wrapper receipt")
    wrapper = load_json(wrapper_path)
    verify_hash(wrapper["response_cache"]["path"], wrapper["response_cache"]["sha256"], f"{label} response cache")
    rows = read_jsonl(wrapper["response_cache"]["path"])
    identifiers = [str(row.get("request_id") or "") for row in rows]
    if len(identifiers) != len(set(identifiers)) or len(rows) != int(wrapper["requests"]):
        raise R3Failure(f"{label} response coverage drift")
    return {str(row["request_id"]): row for row in rows}, wrapper


def _binary_for_representatives(
    style: str, representatives: Sequence[Mapping[str, Any]], responses: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    kept: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    invalid = False
    for representative in representatives:
        request_id = _binary_request_id(style, str(representative["text"]))
        response = responses.get(request_id, {})
        parse_status = str(response.get("parse_status") or "missing")
        decision = str(response.get("decision") or "unknown")
        valid = parse_status == "ok" and decision in {"keep", "reject"}
        invalid = invalid or not valid
        if valid and decision == "keep":
            kept.append(dict(representative))
        trace.append({
            "candidate_id": str(representative["candidate_id"]),
            "request_id": request_id,
            "parse_status": parse_status,
            "decision": decision,
            "effective_keep": bool(valid and decision == "keep"),
        })
    return kept, trace, invalid


def build_selector_requests(
    spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], style: str,
    binary_responses: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for row in rows:
        row_id = str(row["row_id"])
        for mode_name in MODES:
            representatives = row["modes"][mode_name]["pools"]["full"]["representatives"]
            kept, _, invalid = _binary_for_representatives(style, representatives, binary_responses)
            if invalid or len(kept) < 2:
                continue
            options = [{"candidate_id": str(value["candidate_id"]), "text": str(value["text"])} for value in kept]
            request_id = f"sel_{style}_{mode_name}_{row_id}"
            requests.append({
                "request_id": request_id,
                "kind": "selector",
                "style": style,
                "mode": mode_name,
                "row_id": row_id,
                "allowed_ids": [str(value["candidate_id"]) for value in kept],
                "messages": selector_messages(dict(spec), options, "final"),
                "text_sha256": "",
            })
    identifiers = [str(row["request_id"]) for row in requests]
    if len(identifiers) != len(set(identifiers)):
        raise R3Failure("duplicate restricted-Qwen selector request IDs")
    return requests


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    rows, evidence = _verify_inputs(spec, verify_model=True)
    binary_counts = {style: len(build_binary_requests(spec, rows, style)) for style in STYLES}
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_RESTRICTED_QWEN_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "input_evidence": evidence,
        "deduplicated_binary_requests": binary_counts,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "audit_receipt"), receipt)
    return receipt


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _verify_inputs(spec, verify_model=True)
    examples = [
        ("把卧室灯调暗", "keep"),
        ("后天北京天气怎么样", "keep"),
        ("有关部门听取事故处理情况汇报", "reject"),
        ("本台记者报道机器人产业的新进展", "reject"),
        ("在那个里面然后", "reject"),
    ]
    requests = [(style, text, decision) for style in STYLES for text, decision in examples]
    model = tokenizer = torch = None
    load_seconds = 0.0
    started = time.perf_counter()
    try:
        load_started = time.perf_counter()
        model, tokenizer, torch = _load_qwen(spec)
        load_seconds = time.perf_counter() - load_started
        torch.cuda.reset_peak_memory_stats()
        raw_values = _qwen_generate(
            spec, model, tokenizer, torch,
            [binary_messages(spec, text, style) for style, text, _ in requests],
            int(spec["models"]["qwen"]["binary_max_new_tokens"]),
        )
        parsed = [parse_binary_output(value) for value in raw_values]
        legal = sum(value["parse_status"] == "ok" for value in parsed)
        correct = sum(
            value["parse_status"] == "ok" and value["decision"] == decision
            for value, (_, _, decision) in zip(parsed, requests, strict=True)
        )
        if legal != len(requests) or correct != len(requests):
            raise R3Failure(f"restricted-Qwen live synthetic smoke failed: legal={legal}, correct={correct}, total={len(requests)}")
        checks = {
            "requests": len(requests),
            "legal_fixed_json": legal,
            "classification_agreements": correct,
            "direct_requests": len(examples),
            "scaffold_requests": len(examples),
            "raw_output_sha256": [sha256_text(value) for value in raw_values],
        }
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_RESTRICTED_QWEN_SYNTHETIC_SMOKE_PASSED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "checks": checks,
        "model_load_seconds": load_seconds,
        "runtime_seconds": time.perf_counter() - started,
        "peak_vram_allocated_bytes": peak_allocated,
        "peak_vram_reserved_bytes": peak_reserved,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("restricted-Qwen audit/live smoke required before freeze")
    runner_sha = sha256_file(RUNNER_PATH)
    test_sha = sha256_file(TEST_PATH)
    for receipt, status in (
        (load_json(audit_path), "A_DOMAIN_R1_RESTRICTED_QWEN_INPUTS_VERIFIED"),
        (load_json(smoke_path), "A_DOMAIN_R1_RESTRICTED_QWEN_SYNTHETIC_SMOKE_PASSED"),
    ):
        if receipt.get("status") != status or receipt.get("protocol_sha256") != spec_sha:
            raise R3Failure("restricted-Qwen pre-freeze receipt drift")
        if receipt.get("runner_sha256") != runner_sha or receipt.get("test_sha256") != test_sha:
            raise R3Failure("restricted-Qwen code/test changed after pre-freeze evidence")
    rows, evidence = _verify_inputs(spec, verify_model=True)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_RESTRICTED_QWEN_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "runner_sha256": runner_sha,
        "test_sha256": test_sha,
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "input_evidence": evidence,
        "candidate_matrix": spec["candidate_matrix"],
        "deduplicated_binary_requests": {style: len(build_binary_requests(spec, rows, style)) for style in STYLES},
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    path = _out(spec, "freeze_receipt")
    if not path.is_file():
        raise R3Failure("freeze restricted Qwen before run")
    receipt = load_json(path)
    if receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("restricted-Qwen frozen protocol drift")
    if receipt.get("runner_sha256") != sha256_file(RUNNER_PATH) or receipt.get("test_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("restricted-Qwen frozen runner/test drift")
    return receipt


def run_binary(path: str | Path = DEFAULT_SPEC, style: str = "direct") -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    rows, _ = _verify_inputs(spec, verify_model=False)
    requests = build_binary_requests(spec, rows, style)
    directory = _binary_dir(spec, style)
    wrapper_path = _wrapper_path(directory)
    if wrapper_path.is_file():
        prior = load_json(wrapper_path)
        if prior.get("protocol_sha256") != spec_sha or prior.get("style") != style:
            raise R3Failure("existing binary wrapper drift")
        return prior
    public_rows = [_public_request(value) for value in requests]
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        request_path = directory / "requests.jsonl"
        request_sha = write_jsonl_new(request_path, public_rows)
        response_path = directory / "responses.jsonl"
        core_receipt_path = directory / "CACHE_RECEIPT.json"
        cache = _run_qwen_request_cache(
            spec, requests, response_path, core_receipt_path, "binary",
            int(spec["models"]["qwen"]["binary_max_new_tokens"]),
        )
        wrapper = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_BINARY_WRAPPER_RECEIPT",
            "status": "A_DOMAIN_R1_RESTRICTED_QWEN_BINARY_COMPLETE",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "style": style,
            "requests": len(requests),
            "request_manifest": {"path": str(request_path), "sha256": request_sha, "rows": len(requests)},
            "response_cache": {"path": str(response_path), "sha256": str(cache["output"]["sha256"]), "rows": len(requests)},
            "core_receipt": {"path": str(core_receipt_path), "sha256": sha256_file(core_receipt_path)},
            "valid_parses": int(cache["valid_parses"]),
            "global_model_failure": bool(cache["global_model_failure"]),
            "batch_usage": cache["batch_usage"],
            "model_load_seconds": cache["model_load_seconds"],
            "runtime_seconds": cache["runtime_seconds"],
            "peak_vram_allocated_bytes": cache["peak_vram_allocated_bytes"],
            "peak_vram_reserved_bytes": cache["peak_vram_reserved_bytes"],
            "role_key_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
        }
        write_json_new(wrapper_path, wrapper)
    return wrapper


def run_selector(path: str | Path = DEFAULT_SPEC, style: str = "direct") -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    rows, _ = _verify_inputs(spec, verify_model=False)
    binary_responses, binary_wrapper = _load_response_wrapper(_binary_dir(spec, style), f"{style} binary")
    requests = build_selector_requests(spec, rows, style, binary_responses)
    directory = _selector_dir(spec, style)
    wrapper_path = _wrapper_path(directory)
    if wrapper_path.is_file():
        prior = load_json(wrapper_path)
        if prior.get("protocol_sha256") != spec_sha or prior.get("style") != style:
            raise R3Failure("existing selector wrapper drift")
        return prior
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        request_path = directory / "requests.jsonl"
        request_sha = write_jsonl_new(request_path, [_public_request(value) for value in requests])
        response_path = directory / "responses.jsonl"
        core_receipt_path = directory / "CACHE_RECEIPT.json"
        if requests:
            cache = _run_qwen_request_cache(
                spec, requests, response_path, core_receipt_path, "selector",
                int(spec["models"]["qwen"]["selector_max_new_tokens"]),
            )
            response_sha = str(cache["output"]["sha256"])
            valid_parses = int(cache["valid_parses"])
            global_failure = bool(cache["global_model_failure"])
            batch_usage = cache["batch_usage"]
            load_seconds = cache["model_load_seconds"]
            runtime_seconds = cache["runtime_seconds"]
            peak_allocated = cache["peak_vram_allocated_bytes"]
            peak_reserved = cache["peak_vram_reserved_bytes"]
            core_receipt = {"path": str(core_receipt_path), "sha256": sha256_file(core_receipt_path)}
        else:
            response_sha = write_jsonl_new(response_path, [])
            valid_parses = 0
            global_failure = bool(binary_wrapper.get("global_model_failure"))
            batch_usage = {}
            load_seconds = runtime_seconds = 0.0
            peak_allocated = peak_reserved = 0
            core_receipt = None
        wrapper = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_SELECTOR_WRAPPER_RECEIPT",
            "status": "A_DOMAIN_R1_RESTRICTED_QWEN_SELECTOR_COMPLETE",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "style": style,
            "requests": len(requests),
            "request_manifest": {"path": str(request_path), "sha256": request_sha, "rows": len(requests)},
            "response_cache": {"path": str(response_path), "sha256": response_sha, "rows": len(requests)},
            "core_receipt": core_receipt,
            "valid_parses": valid_parses,
            "global_model_failure": global_failure,
            "upstream_binary_global_failure": bool(binary_wrapper.get("global_model_failure")),
            "batch_usage": batch_usage,
            "model_load_seconds": load_seconds,
            "runtime_seconds": runtime_seconds,
            "peak_vram_allocated_bytes": peak_allocated,
            "peak_vram_reserved_bytes": peak_reserved,
            "role_key_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
        }
        write_json_new(wrapper_path, wrapper)
    return wrapper


def derive_candidate_row(
    row: Mapping[str, Any], mode_name: str, style: str,
    binary_responses: Mapping[str, Mapping[str, Any]], binary_global_failure: bool,
    selector_responses: Mapping[str, Mapping[str, Any]], selector_global_failure: bool,
) -> tuple[str, dict[str, Any]]:
    mode = row["modes"][mode_name]
    pool = mode["pools"]["full"]
    fixed_content = str(pool["fixed"].get("content") or "")
    fixed_id = str(pool["fixed"].get("candidate_id") or "")
    representatives = [dict(value) for value in pool["representatives"]]
    base_trace: dict[str, Any] = {
        "acoustic_accepted": bool(mode["acoustic_accepted"]),
        "representative_count": len(representatives),
        "fixed_candidate_id": fixed_id,
        "binary": [],
        "kept_ids": [],
        "selector": {"called": False, "parse_status": "not_called", "selected_id": ""},
        "output_candidate_id": "",
        "fallback_reason": "",
        "output_nonempty": False,
    }
    if not bool(mode["acoustic_accepted"]):
        base_trace["fallback_reason"] = "acoustic_reject"
        return "", base_trace
    if binary_global_failure or selector_global_failure:
        base_trace["output_candidate_id"] = fixed_id
        base_trace["fallback_reason"] = "global_qwen_failure_to_fixed"
        base_trace["output_nonempty"] = bool(fixed_content)
        return fixed_content, base_trace
    kept, binary_trace, invalid = _binary_for_representatives(style, representatives, binary_responses)
    base_trace["binary"] = binary_trace
    base_trace["kept_ids"] = [str(value["candidate_id"]) for value in kept]
    if invalid:
        base_trace["output_candidate_id"] = fixed_id
        base_trace["fallback_reason"] = "binary_parse_failure_to_fixed"
        base_trace["output_nonempty"] = bool(fixed_content)
        return fixed_content, base_trace
    if not kept:
        base_trace["fallback_reason"] = "zero_keep_reject"
        return "", base_trace
    if len(kept) == 1:
        selected = kept[0]
        base_trace["output_candidate_id"] = str(selected["candidate_id"])
        base_trace["fallback_reason"] = "single_keep_copy"
        base_trace["output_nonempty"] = True
        return str(selected["text"]), base_trace
    request_id = f"sel_{style}_{mode_name}_{row['row_id']}"
    response = selector_responses.get(request_id, {})
    allowed = [str(value["candidate_id"]) for value in kept]
    parse_status = str(response.get("parse_status") or "missing")
    winner = str(response.get("decision") or "")
    selected = next((value for value in kept if str(value["candidate_id"]) == winner), kept[0])
    if parse_status != "ok" or winner not in allowed:
        winner = str(selected["candidate_id"])
        fallback_reason = "selector_parse_failure_to_fixed_kept"
    else:
        fallback_reason = "selector_existing_id"
    base_trace["selector"] = {
        "called": True,
        "request_id": request_id,
        "parse_status": parse_status,
        "allowed_ids": allowed,
        "selected_id": winner,
    }
    base_trace["output_candidate_id"] = str(selected["candidate_id"])
    base_trace["fallback_reason"] = fallback_reason
    base_trace["output_nonempty"] = True
    return str(selected["text"]), base_trace


def _prediction_paths(spec: Mapping[str, Any], candidate_id: str) -> tuple[Path, Path]:
    root = _root(spec) / str(spec["outputs"]["prediction_root"]) / candidate_id
    return root / "predictions_sealed.jsonl", root / "prediction_seal_receipt.json"


def seal(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    rows, _ = _verify_inputs(spec, verify_model=False)
    caches: dict[str, dict[str, Any]] = {}
    wrappers: dict[str, dict[str, Any]] = {}
    for style in STYLES:
        binary, binary_wrapper = _load_response_wrapper(_binary_dir(spec, style), f"{style} binary")
        selector, selector_wrapper = _load_response_wrapper(_selector_dir(spec, style), f"{style} selector")
        caches[f"binary/{style}"] = binary
        caches[f"selector/{style}"] = selector
        wrappers[f"binary/{style}"] = binary_wrapper
        wrappers[f"selector/{style}"] = selector_wrapper
    prediction_rows: dict[str, list[dict[str, str]]] = {name: [] for name in Q_CANDIDATES}
    traces: list[dict[str, Any]] = []
    reason_counts: dict[str, Counter[str]] = {name: Counter() for name in Q_CANDIDATES}
    started = time.perf_counter()
    for row in rows:
        trace = {"row_id": str(row["row_id"]), "sample_id": str(row["sample_id"]), "candidates": {}}
        for candidate_id, (mode_name, style) in Q_CANDIDATES.items():
            binary_wrapper = wrappers[f"binary/{style}"]
            selector_wrapper = wrappers[f"selector/{style}"]
            content, decision_trace = derive_candidate_row(
                row, mode_name, style,
                caches[f"binary/{style}"], bool(binary_wrapper.get("global_model_failure")),
                caches[f"selector/{style}"], bool(selector_wrapper.get("global_model_failure")),
            )
            prediction_rows[candidate_id].append({"row_id": str(row["row_id"]), "content": content})
            trace["candidates"][candidate_id] = decision_trace
            reason_counts[candidate_id][str(decision_trace["fallback_reason"])] += 1
        traces.append(trace)
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden)))
    if hits:
        raise R3Failure(f"restricted-Qwen semantic trace forbidden fields: {hits}")
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        trace_path = _out(spec, "semantic_trace")
        trace_sha = write_jsonl_new(trace_path, traces)
        candidate_outputs: dict[str, Any] = {}
        for candidate_id, values in prediction_rows.items():
            prediction_path, seal_path = _prediction_paths(spec, candidate_id)
            prediction_sha = write_jsonl_new(prediction_path, values)
            seal_receipt = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_QWEN_PREDICTION_SEAL_RECEIPT",
                "status": "A_DOMAIN_R1_QWEN_PREDICTION_SEALED",
                "protocol_id": spec["protocol_id"],
                "protocol_sha256": spec_sha,
                "candidate_id": candidate_id,
                "created_at": utc_now(),
                "prediction": {"path": str(prediction_path), "sha256": prediction_sha, "rows": len(values)},
                "semantic_trace_sha256": trace_sha,
                "nonempty_predictions": sum(bool(value["content"]) for value in values),
                "decision_reasons": dict(reason_counts[candidate_id]),
                "role_key_access": 0,
                "dataset_a_label_access": 0,
                "new_CER_RR": False,
                "formal_default_modified": False,
                "protected_files": _protected(spec),
            }
            seal_sha = write_json_new(seal_path, seal_receipt)
            candidate_outputs[candidate_id] = {
                "prediction": seal_receipt["prediction"],
                "seal_receipt": {"path": str(seal_path), "sha256": seal_sha},
                "nonempty_predictions": seal_receipt["nonempty_predictions"],
                "decision_reasons": seal_receipt["decision_reasons"],
            }
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_SEAL_RECEIPT",
            "status": "A_DOMAIN_R1_RESTRICTED_QWEN_ALL_CANDIDATES_SEALED",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "rows": len(traces),
            "semantic_trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(traces)},
            "candidates": candidate_outputs,
            "forbidden_field_hits": [],
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
            "git": git_state(),
        }
        write_json_new(_out(spec, "seal_receipt"), receipt)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    rows, _ = _verify_inputs(spec, verify_model=False)
    seal_path = _out(spec, "seal_receipt")
    if not seal_path.is_file():
        raise R3Failure("restricted-Qwen seal receipt missing")
    receipt = load_json(seal_path)
    if receipt.get("status") != "A_DOMAIN_R1_RESTRICTED_QWEN_ALL_CANDIDATES_SEALED" or receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("restricted-Qwen seal receipt drift")
    verify_hash(receipt["semantic_trace"]["path"], receipt["semantic_trace"]["sha256"], "restricted-Qwen semantic trace")
    traces = read_jsonl(receipt["semantic_trace"]["path"])
    row_ids = [str(row["row_id"]) for row in rows]
    if [str(row.get("row_id") or "") for row in traces] != row_ids:
        raise R3Failure("restricted-Qwen semantic trace order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden)))
    if hits:
        raise R3Failure(f"restricted-Qwen semantic trace forbidden fields: {hits}")
    verified: dict[str, Any] = {}
    for candidate_id, (mode_name, _style) in Q_CANDIDATES.items():
        info = receipt["candidates"][candidate_id]
        verify_hash(info["prediction"]["path"], info["prediction"]["sha256"], f"{candidate_id} prediction")
        verify_hash(info["seal_receipt"]["path"], info["seal_receipt"]["sha256"], f"{candidate_id} seal")
        candidate_seal = load_json(info["seal_receipt"]["path"])
        if candidate_seal.get("status") != "A_DOMAIN_R1_QWEN_PREDICTION_SEALED" or candidate_seal.get("candidate_id") != candidate_id:
            raise R3Failure(f"{candidate_id} prediction seal drift")
        predictions = read_jsonl(info["prediction"]["path"])
        if len(predictions) != EXPECTED_ROWS or any(set(value) != {"row_id", "content"} for value in predictions):
            raise R3Failure(f"{candidate_id} prediction schema/coverage drift")
        if [str(value["row_id"]) for value in predictions] != row_ids:
            raise R3Failure(f"{candidate_id} prediction order drift")
        for row, prediction in zip(rows, predictions, strict=True):
            mode = row["modes"][mode_name]
            allowed_texts = {""} | {str(value["text"]) for value in mode["pools"]["full"]["representatives"]}
            if str(prediction["content"]) not in allowed_texts:
                raise R3Failure(f"{candidate_id} emitted non-candidate text")
            if not bool(mode["acoustic_accepted"]) and str(prediction["content"]):
                raise R3Failure(f"{candidate_id} bypassed acoustic rejection")
        verified[candidate_id] = {
            "rows": len(predictions),
            "nonempty_predictions": sum(bool(value["content"]) for value in predictions),
            "prediction_sha256": sha256_file(resolve(info["prediction"]["path"])),
            "decision_reasons": info["decision_reasons"],
        }
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_RESTRICTED_QWEN_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_RESTRICTED_QWEN_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(rows),
        "candidates": verified,
        "semantic_trace_sha256": sha256_file(resolve(receipt["semantic_trace"]["path"])),
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "verify_receipt"), result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("audit", "synthetic-smoke", "freeze", "run-binary", "run-selector", "seal", "verify"),
    )
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--style", choices=STYLES, default="direct")
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "synthetic-smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run-binary":
        result = run_binary(args.spec, args.style)
    elif args.command == "run-selector":
        result = run_selector(args.spec, args.style)
    elif args.command == "seal":
        result = seal(args.spec)
    else:
        result = verify(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
