"""Additive V43r1/V46r1 pragmatic repair campaign.

The original V43/V46 seals are immutable.  This runner fixes only the prompt
renderer, writes six new candidate IDs, and never opens the Dataset A key.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from .metrics import normalize_text
from . import v43_v56_campaign as base


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v43r1_v46r1_addendum_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v43r1_v46r1_campaign.py"


class R1Failure(RuntimeError):
    pass


def config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise R1Failure(f"missing {label}: {path}")
    actual = sha256_file(path)
    if actual.upper() != str(expected).upper():
        raise R1Failure(f"{label} hash drift: {actual} != {expected}")
    return actual


def addendum_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["output_root"]) / "r1_control"


def augmented_master(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or config()
    base_cfg = json.loads(resolve(cfg["base_campaign"]["protocol"]).read_text(encoding="utf-8"))
    result = copy.deepcopy(base_cfg)
    additions = cfg["candidate_additions"]
    original_names = {name for names in result["candidates"].values() for name in names}
    added_names = [name for names in additions.values() for name in names]
    if original_names.intersection(added_names) or len(set(added_names)) != len(added_names):
        raise R1Failure("R1 candidate IDs overlap or repeat")
    for version, names in additions.items():
        if version in result["candidates"]:
            raise R1Failure(f"R1 version key overlaps base campaign: {version}")
        result["candidates"][version] = list(map(str, names))
    count = sum(len(names) for names in result["candidates"].values())
    if count != int(cfg["expected_augmented_candidate_count"]):
        raise R1Failure(f"augmented candidate count drift: {count}")
    result["protocol_id"] = cfg["protocol_id"]
    result["r1_addendum_protocol"] = str(CONFIG_PATH)
    result["r1_addendum_protocol_sha256"] = sha256_file(CONFIG_PATH)
    return result


def audit_inputs(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or config()
    inherited = cfg["base_campaign"]
    hashes = {
        "base_protocol": require_hash(resolve(inherited["protocol"]), inherited["protocol_sha256"], "base protocol"),
        "base_runner": require_hash(resolve(inherited["runner"]), inherited["runner_sha256"], "base runner"),
        "base_tests": require_hash(resolve(inherited["tests"]), inherited["tests_sha256"], "base tests"),
        "base_freeze_receipt": require_hash(
            resolve(inherited["freeze_receipt"]), inherited["freeze_receipt_sha256"], "base freeze receipt"
        ),
    }
    master = augmented_master(cfg)
    freeze = json.loads(resolve(inherited["freeze_receipt"]).read_text(encoding="utf-8"))
    clean_manifest = resolve(master["clean_manifest"]["path"])
    require_hash(clean_manifest, freeze["clean_manifest"]["sha256"], "base clean manifest")
    rows = base.read_jsonl(clean_manifest)
    ids = [str(row.get("row_id") or "") for row in rows]
    if len(rows) != int(cfg["expected_rows"]) or len(set(ids)) != len(rows):
        raise R1Failure("base clean manifest row count or uniqueness drift")
    protected = {
        name: require_hash(resolve(name), digest, f"protected file {name}")
        for name, digest in cfg["protected_files"].items()
    }
    original_failures = {}
    for candidate in ("V43a_v5_text", "V43b_firered_raw", "V43c_vote_text"):
        receipt = resolve(cfg["output_root"]) / "v43" / candidate / "prediction_seal_receipt.json"
        if not receipt.is_file():
            raise R1Failure(f"missing immutable original V43 seal: {candidate}")
        original_failures[candidate] = sha256_file(receipt)
    return {
        "status": "R1_AUDIT_PASS",
        "base_hashes": hashes,
        "clean_manifest": {"path": str(clean_manifest), "sha256": sha256_file(clean_manifest), "rows": len(rows)},
        "original_v43_seals": original_failures,
        "augmented_candidates": int(cfg["expected_augmented_candidate_count"]),
        "protected_files": protected,
        "dataset_a_label_access": 0,
    }


def render_user_prompt(cfg: dict[str, Any], utterance: str) -> str:
    prompt = cfg["prompt"]
    template = str(prompt["user_template"])
    placeholder = str(prompt["placeholder"])
    if template.count(placeholder) != 1:
        raise R1Failure("prompt must contain exactly one literal placeholder")
    return template.replace(placeholder, str(utterance))


def pragmatic_messages(cfg: dict[str, Any], utterance: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": str(cfg["prompt"]["system"])},
        {"role": "user", "content": render_user_prompt(cfg, utterance)},
    ]


def load_qwen(cfg: dict[str, Any]):
    master = augmented_master(cfg)
    return base.load_qwen(master)


def generate_pragmatic_batch(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, utterances: Sequence[str]
) -> list[str]:
    rendered = [
        tokenizer.apply_chat_template(
            pragmatic_messages(cfg, utterance),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(cfg["runtime"]["enable_thinking"]),
        )
        for utterance in utterances
    ]
    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(cfg["runtime"]["max_input_tokens"]),
    ).to(str(augmented_master(cfg)["qwen"]["device"]))
    width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(cfg["runtime"]["max_new_tokens"]),
            do_sample=bool(cfg["runtime"]["do_sample"]),
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def _run_qwen(cfg: dict[str, Any], utterances: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model = tokenizer = torch = None
    started = time.perf_counter()
    peak_rss = 0
    try:
        model, tokenizer, torch = load_qwen(cfg)
        torch.manual_seed(int(cfg["runtime"]["seed"]))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg["runtime"]["seed"]))
            torch.cuda.reset_peak_memory_stats()
        try:
            import psutil

            process = psutil.Process()
        except Exception:
            process = None
        records: list[dict[str, Any]] = []
        batch_size = int(cfg["runtime"]["batch_size"])
        for offset in range(0, len(utterances), batch_size):
            current = list(utterances[offset : offset + batch_size])
            batch_started = time.perf_counter()
            raw_values = generate_pragmatic_batch(cfg, model, tokenizer, torch, current)
            torch.cuda.synchronize()
            latency = 1000.0 * (time.perf_counter() - batch_started) / max(1, len(current))
            for utterance, raw in zip(current, raw_values, strict=True):
                parsed = base.parse_pragmatic_output(raw, utterance)
                records.append(
                    {
                        "text_sha256": sha256_text(utterance),
                        "utterance": utterance,
                        "raw_output": raw,
                        "error": "",
                        **parsed,
                        "elapsed_ms_per_item": latency,
                    }
                )
            if process is not None:
                peak_rss = max(peak_rss, int(process.memory_info().rss))
        runtime = {
            "runtime_seconds": time.perf_counter() - started,
            "peak_allocated_vram_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "peak_rss_bytes": peak_rss,
            "global_model_error": None,
        }
        return records, runtime
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _write_failure_receipt(path: Path, status: str, error: BaseException) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "artifact_type": "V43R1_V46R1_NO_GO_RECEIPT",
        "status": status,
        "created_at": base.utc_now(),
        "error": f"{type(error).__name__}:{error}",
        "dataset_a_label_access": 0,
    }
    if not path.exists():
        base.write_json_new(path, payload)


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit_inputs(), ensure_ascii=False, indent=2))


def stage_synthetic_smoke(_: argparse.Namespace) -> None:
    cfg = config()
    root = addendum_root(cfg)
    pass_path = root / "SYNTHETIC_SMOKE_PASS_RECEIPT.json"
    if pass_path.is_file():
        value = json.loads(pass_path.read_text(encoding="utf-8"))
        print(json.dumps({"status": value["status"], "rows": value["rows"]}, ensure_ascii=False))
        return
    cases = list(cfg["synthetic_smoke"])
    try:
        records, runtime = _run_qwen(cfg, [str(row["utterance"]) for row in cases])
        results = []
        for expected, record in zip(cases, records, strict=True):
            valid = record["parse_status"] == "valid"
            matched = record["effective_action"] == expected["decision"]
            results.append(
                {
                    "utterance": expected["utterance"],
                    "expected_decision": expected["decision"],
                    "actual_decision": record["effective_action"],
                    "parse_status": record["parse_status"],
                    "valid": valid,
                    "matched": matched,
                }
            )
        if not all(row["valid"] and row["matched"] for row in results):
            raise R1Failure(f"synthetic semantic/schema mismatch: {results}")
        payload = {
            "schema_version": 1,
            "artifact_type": "V43R1_V46R1_SYNTHETIC_SMOKE_RECEIPT",
            "status": "SYNTHETIC_QWEN_SCHEMA_AND_DECISIONS_PASS",
            "created_at": base.utc_now(),
            "rows": len(results),
            "results": results,
            "runtime": runtime,
            "addendum_protocol_sha256": sha256_file(CONFIG_PATH),
            "dataset_a_label_access": 0,
        }
        base.write_json_new(pass_path, payload)
        print(json.dumps({"status": payload["status"], "rows": len(results)}, ensure_ascii=False))
    except Exception as error:
        failure = root / f"SYNTHETIC_SMOKE_NO_GO_{int(time.time())}_RECEIPT.json"
        _write_failure_receipt(failure, "SYNTHETIC_QWEN_SMOKE_NO_GO", error)
        raise


def candidate_protocol(cfg: dict[str, Any], version: str, candidate: str) -> dict[str, Any]:
    source = {
        "V43r1a_v5_text": "v5",
        "V43r1b_firered_raw": "firered_raw",
        "V43r1c_vote_text": "exact_nonempty_vote",
        "V46r1a_raw_vote_plus_v43r1": "exact_nonempty_vote_then_pragmatics",
        "V46r1b_family_vote_plus_v43r1": "family_equal_vote_then_pragmatics",
        "V46r1c_concentrated_vote_fastpath": "family_equal_vote_with_concentrated_fastpath_then_pragmatics",
    }[candidate]
    return {
        "schema_version": 1,
        "protocol_id": cfg["protocol_id"],
        "candidate": candidate,
        "version": version,
        "source": source,
        "prompt_sha256": sha256_text(json.dumps(cfg["prompt"], ensure_ascii=False, sort_keys=True)),
        "invalid_output_policy": "keep_input_text",
        "global_failure_policy": "seal_conservative_fallback_and_write_technical_no_go",
        "dataset_a_label_access": 0,
        "addendum_protocol_sha256": sha256_file(CONFIG_PATH),
    }


def _require_frozen(cfg: dict[str, Any]) -> dict[str, Any]:
    root = addendum_root(cfg)
    receipt_path = root / "R1_CAMPAIGN_FREEZE_RECEIPT.json"
    if not receipt_path.is_file():
        raise R1Failure("run freeze before R1 prediction generation")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    require_hash(CONFIG_PATH, receipt["addendum_protocol"]["sha256"], "frozen R1 protocol")
    require_hash(RUNNER_PATH, receipt["runner"]["sha256"], "frozen R1 runner")
    require_hash(TEST_PATH, receipt["tests"]["sha256"], "frozen R1 tests")
    audit_inputs(cfg)
    return receipt


def stage_freeze(_: argparse.Namespace) -> None:
    cfg = config()
    audit = audit_inputs(cfg)
    root = addendum_root(cfg)
    smoke_path = root / "SYNTHETIC_SMOKE_PASS_RECEIPT.json"
    if not smoke_path.is_file():
        raise R1Failure("synthetic smoke must pass before R1 freeze")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if smoke.get("status") != "SYNTHETIC_QWEN_SCHEMA_AND_DECISIONS_PASS":
        raise R1Failure("synthetic smoke receipt is not PASS")
    master = augmented_master(cfg)
    protocols = {}
    for version, names in cfg["candidate_additions"].items():
        for candidate in names:
            path = resolve(cfg["output_root"]) / version / candidate / "protocol.json"
            payload = candidate_protocol(cfg, version, candidate)
            if path.is_file():
                current = json.loads(path.read_text(encoding="utf-8"))
                if current != payload:
                    raise R1Failure(f"R1 candidate protocol drift: {candidate}")
            else:
                base.write_json_new(path, payload)
            protocols[candidate] = {"path": str(path), "sha256": sha256_file(path)}
    payload = {
        "schema_version": 1,
        "artifact_type": "V43R1_V46R1_ADDITIVE_CAMPAIGN_FREEZE_RECEIPT",
        "status": "R1_PROTOCOL_RUNNER_TESTS_AND_SIX_CANDIDATES_FROZEN_BEFORE_R1_PREDICTIONS",
        "created_at": base.utc_now(),
        "addendum_protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": sha256_file(TEST_PATH)},
        "base_freeze_receipt": {
            "path": cfg["base_campaign"]["freeze_receipt"],
            "sha256": cfg["base_campaign"]["freeze_receipt_sha256"],
        },
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "candidate_protocols": protocols,
        "augmented_candidate_count": sum(len(names) for names in master["candidates"].values()),
        "audit": audit,
        "dataset_a_label_join_count": 0,
        "git": base.git_state(),
    }
    path = root / "R1_CAMPAIGN_FREEZE_RECEIPT.json"
    if path.is_file():
        current = json.loads(path.read_text(encoding="utf-8"))
        for key in ("status", "addendum_protocol", "runner", "tests", "candidate_protocols", "augmented_candidate_count"):
            if current.get(key) != payload.get(key):
                raise R1Failure(f"R1 freeze receipt drift: {key}")
        payload = current
    else:
        base.write_json_new(path, payload)
    print(json.dumps({"status": payload["status"], "candidates": len(protocols)}, ensure_ascii=False))


def _partial_rows(path: Path, expected: Sequence[str]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = base.read_jsonl(path)
    values = [str(row.get("utterance") or "") for row in rows]
    if values != list(expected[: len(values)]) or len(values) != len(set(values)):
        raise R1Failure("R1 pragmatic partial is not an exact prefix")
    return rows


def run_pragmatic_cache(cfg: dict[str, Any], texts: Iterable[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    root = addendum_root(cfg) / "shared_qwen_cache"
    final_path = root / "qwen_unique_decisions_sealed.jsonl"
    partial_path = root / "qwen_unique_decisions.partial.jsonl"
    receipt_path = root / "prediction_seal_receipt.json"
    unique = sorted({base.clean_text(value) for value in texts if normalize_text(base.clean_text(value))})
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require_hash(final_path, receipt["prediction"]["sha256"], "R1 pragmatic cache")
        rows = base.read_jsonl(final_path)
        if [str(row["utterance"]) for row in rows] != unique:
            raise R1Failure("R1 pragmatic cache universe drift")
        return {str(row["utterance"]): row for row in rows}, dict(receipt["runtime"])
    existing = _partial_rows(partial_path, unique)
    pending = unique[len(existing) :]
    started = time.perf_counter()
    global_error: str | None = None
    new_rows: list[dict[str, Any]] = []
    try:
        if pending:
            new_rows, runtime = _run_qwen(cfg, pending)
        else:
            runtime = {"runtime_seconds": 0.0, "peak_allocated_vram_bytes": 0, "peak_rss_bytes": 0, "global_model_error": None}
    except Exception as error:
        global_error = f"{type(error).__name__}:{error}"
        new_rows = [
            {
                "text_sha256": sha256_text(utterance),
                "utterance": utterance,
                "raw_output": "",
                "error": global_error,
                "speech_act": "unknown",
                "response_obligation": "unknown",
                "grounded_request": "",
                "decision": "keep",
                "effective_action": "keep",
                "parse_status": "runtime_error_fail_open",
                "elapsed_ms_per_item": 0.0,
            }
            for utterance in pending
        ]
        runtime = {"runtime_seconds": time.perf_counter() - started, "peak_allocated_vram_bytes": 0, "peak_rss_bytes": 0, "global_model_error": global_error}
    if new_rows:
        base.append_partial(partial_path, new_rows)
    rows = [*existing, *new_rows]
    if [str(row["utterance"]) for row in rows] != unique:
        raise R1Failure("R1 pragmatic final order drift")
    base.write_jsonl_new(final_path, rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43R1_SHARED_QWEN_PRAGMATIC_CACHE_SEAL",
        "status": "R1_QWEN_PRAGMATIC_DECISIONS_SEALED_BEFORE_A_LABEL_JOIN",
        "created_at": base.utc_now(),
        "rows": len(rows),
        "valid": sum(str(row["parse_status"]) == "valid" for row in rows),
        "actions": dict(Counter(str(row["effective_action"]) for row in rows)),
        "parse_status": dict(Counter(str(row["parse_status"]) for row in rows)),
        "prediction": {"path": str(final_path), "sha256": sha256_file(final_path)},
        "runtime": {**runtime, "resumed_rows": len(existing), "new_rows": len(new_rows)},
        "dataset_a_label_access": 0,
    }
    base.write_json_new(receipt_path, receipt)
    if global_error:
        _write_failure_receipt(root / "GLOBAL_MODEL_TECHNICAL_NO_GO_RECEIPT.json", "R1_GLOBAL_MODEL_FAILURE_FALLBACK_SEALED", RuntimeError(global_error))
    return {str(row["utterance"]): row for row in rows}, dict(receipt["runtime"])


def derive_rows(master: dict[str, Any]) -> tuple[Path, list[dict[str, Any]]]:
    manifest_path = resolve(master["clean_manifest"]["path"])
    rows = base.read_jsonl(manifest_path)
    priority = list(master["source_priority"])
    derived = []
    for row in rows:
        candidates = {str(key): str(value or "") for key, value in dict(row["candidates"]).items()}
        derived.append(
            {
                "row_id": str(row["row_id"]),
                "candidates": candidates,
                "raw_vote": base.exact_vote(candidates, priority, include_empty=False),
                "family_vote": base.family_vote(candidates, master),
            }
        )
    return manifest_path, derived


def build_r1_outputs(
    rows: Sequence[dict[str, Any]], decisions: dict[str, dict[str, Any]]
) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[dict[str, Any]]]]:
    def pragmatic(text: str) -> dict[str, Any]:
        text = base.clean_text(text)
        if not normalize_text(text):
            return {
                "speech_act": "fragment",
                "response_obligation": "none",
                "grounded_request": "",
                "decision": "reject",
                "effective_action": "reject",
                "parse_status": "empty_without_model",
                "error": "",
            }
        return decisions[text]

    predictions: dict[str, list[dict[str, str]]] = {
        name: []
        for name in (
            "V43r1a_v5_text",
            "V43r1b_firered_raw",
            "V43r1c_vote_text",
            "V46r1a_raw_vote_plus_v43r1",
            "V46r1b_family_vote_plus_v43r1",
            "V46r1c_concentrated_vote_fastpath",
        )
    }
    traces: dict[str, list[dict[str, Any]]] = {name: [] for name in predictions}
    v43_sources = {
        "V43r1a_v5_text": lambda row: row["candidates"]["v5"],
        "V43r1b_firered_raw": lambda row: row["candidates"]["firered_raw"],
        "V43r1c_vote_text": lambda row: row["raw_vote"]["winner_text"],
    }
    for row in rows:
        row_id = str(row["row_id"])
        for candidate, getter in v43_sources.items():
            text = base.clean_text(getter(row))
            decision = pragmatic(text)
            predictions[candidate].append({"row_id": row_id, "content": text if decision["effective_action"] == "keep" else ""})
            traces[candidate].append(
                {
                    "row_id": row_id,
                    "input_text": text,
                    "speech_act": decision["speech_act"],
                    "response_obligation": decision["response_obligation"],
                    "grounded_request": decision["grounded_request"],
                    "decision": decision["decision"],
                    "effective_action": decision["effective_action"],
                    "parse_status": decision["parse_status"],
                    "runtime_error": decision.get("error") or "",
                }
            )
        specs = {
            "V46r1a_raw_vote_plus_v43r1": "raw_vote",
            "V46r1b_family_vote_plus_v43r1": "family_vote",
            "V46r1c_concentrated_vote_fastpath": "family_vote",
        }
        for candidate, key in specs.items():
            vote = row[key]
            text = base.clean_text(vote["winner_text"])
            concentrated = bool(
                candidate == "V46r1c_concentrated_vote_fastpath"
                and normalize_text(text)
                and int(row["family_vote"]["supporting_family_count"]) >= 3
                and int(row["family_vote"]["vote_margin"]) >= 2
            )
            decision = (
                {
                    "speech_act": "unknown",
                    "response_obligation": "unknown",
                    "grounded_request": "",
                    "decision": "keep",
                    "effective_action": "keep",
                    "parse_status": "concentrated_fastpath",
                }
                if concentrated
                else pragmatic(text)
            )
            predictions[candidate].append({"row_id": row_id, "content": text if decision["effective_action"] == "keep" else ""})
            traces[candidate].append(
                {
                    "row_id": row_id,
                    "vote_source": key,
                    "winner_votes": int(vote["winner_votes"]),
                    "second_votes": int(vote["second_votes"]),
                    "vote_margin": int(vote["vote_margin"]),
                    "supporting_family_count": int(row["family_vote"]["supporting_family_count"]),
                    "input_text": text,
                    "concentrated_fastpath": concentrated,
                    "speech_act": decision["speech_act"],
                    "response_obligation": decision["response_obligation"],
                    "effective_action": decision["effective_action"],
                    "parse_status": decision["parse_status"],
                }
            )
    return predictions, traces


def stage_run(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen(cfg)
    master = augmented_master(cfg)
    manifest_path, rows = derive_rows(master)
    required = []
    for row in rows:
        required.extend(
            [
                row["candidates"]["v5"],
                row["candidates"]["firered_raw"],
                row["raw_vote"]["winner_text"],
                row["family_vote"]["winner_text"],
            ]
        )
    decisions, runtime = run_pragmatic_cache(cfg, required)
    predictions, traces = build_r1_outputs(rows, decisions)
    seals = {}
    for candidate in predictions:
        seals[candidate] = base.seal_candidate(master, candidate, manifest_path, predictions[candidate], traces[candidate], runtime)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43R1_V46R1_PREDICTION_CAMPAIGN_RECEIPT",
        "status": "SIX_R1_CANDIDATES_SEALED_BEFORE_A_LABEL_JOIN",
        "created_at": base.utc_now(),
        "candidates": {name: value["prediction"]["sha256"] for name, value in seals.items()},
        "pragmatic_valid": sum(bool(value.get("valid", value.get("parse_status") == "valid")) for value in decisions.values()),
        "dataset_a_label_access": 0,
    }
    path = addendum_root(cfg) / "R1_PREDICTION_CAMPAIGN_RECEIPT.json"
    if not path.is_file():
        base.write_json_new(path, receipt)
    print(json.dumps({"status": receipt["status"], "sealed": len(seals), "valid": receipt["pragmatic_valid"]}, ensure_ascii=False))


def stage_verify(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen(cfg)
    master = augmented_master(cfg)
    root = resolve(cfg["output_root"])
    expected = int(cfg["expected_rows"])
    forbidden = {str(value).lower() for value in cfg["forbidden_prediction_fields"]}
    result = {}
    for version, names in cfg["candidate_additions"].items():
        for candidate in names:
            directory = root / version / candidate
            receipt = json.loads((directory / "prediction_seal_receipt.json").read_text(encoding="utf-8"))
            prediction_path = Path(receipt["prediction"]["path"])
            trace_path = Path(receipt["decision_trace"]["path"])
            require_hash(prediction_path, receipt["prediction"]["sha256"], f"{candidate} prediction")
            require_hash(trace_path, receipt["decision_trace"]["sha256"], f"{candidate} trace")
            predictions = base.read_jsonl(prediction_path)
            traces = base.read_jsonl(trace_path)
            ids = [str(row.get("row_id") or "") for row in predictions]
            trace_ids = [str(row.get("row_id") or "") for row in traces]
            if len(ids) != expected or len(set(ids)) != expected or ids != trace_ids:
                raise R1Failure(f"{candidate} row identity/order drift")
            if any(set(row) != {"row_id", "content"} for row in predictions):
                raise R1Failure(f"{candidate} strict final schema drift")
            hits = base.forbidden_hits([*predictions, *traces], forbidden)
            if hits:
                raise R1Failure(f"{candidate} forbidden fields: {hits}")
            result[candidate] = {"rows": len(ids), "prediction_sha256": sha256_file(prediction_path)}
    print(
        json.dumps(
            {
                "status": "R1_SEALS_VERIFIED",
                "candidate_count": len(result),
                "candidates": result,
                "protected_files": base.protected_hashes(master),
                "dataset_a_label_access": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "synthetic-smoke", "freeze", "run", "verify"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "synthetic-smoke": stage_synthetic_smoke,
        "freeze": stage_freeze,
        "run": stage_run,
        "verify": stage_verify,
    }
    handlers[str(args.stage)](args)


if __name__ == "__main__":
    main()
