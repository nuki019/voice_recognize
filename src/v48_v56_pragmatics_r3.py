"""Additive R3 repair for the V48-V56 pragmatic adapter.

The frozen parent successor is never modified.  R3 changes only the adapter
between the already-frozen pragmatic parser and its consumers, writes every
new learned/cache artifact under an isolated output root, and reuses the
large label-free acoustic/text artifacts read-only.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import v43r1_v46r1_campaign as r1
from . import v48_v56_successor as parent


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_pragmatics_r3_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v48_v56_pragmatics_r3.py"
R3_WORKER_PATH = ROOT / "src/v56_batch1_worker_r3.py"
PARENT_PARSE_PRAGMATIC_OUTPUT = parent.parse_pragmatic_output


class R3Failure(RuntimeError):
    pass


def addendum() -> dict[str, Any]:
    return parent.read_json(CONFIG_PATH)


def _verify_addendum_dependency(path: str, expected: str, label: str) -> str:
    if str(expected).startswith("__"):
        raise R3Failure(f"unfrozen R3 dependency hash: {label}")
    return parent.require_hash(parent.resolve(path), expected, label)


def config() -> dict[str, Any]:
    spec = addendum()
    boundary = spec["parent_successor"]
    _verify_addendum_dependency(boundary["protocol"], boundary["protocol_sha256"], "R3 parent protocol")
    cfg = copy.deepcopy(parent.read_json(parent.resolve(boundary["protocol"])))
    cfg["protocol_id"] = str(spec["protocol_id"])
    cfg["status"] = str(spec["status"])
    cfg["output"]["root"] = str(spec["repair"]["output_root"])
    cfg["output"]["freeze_receipt"] = "R3_SUCCESSOR_FREEZE_RECEIPT.json"
    cfg["output"]["runner_freeze_receipt"] = "R3_RUNNER_FREEZE_RECEIPT.json"
    cfg["output"]["experiment_matrix"] = "experiment_matrix_r3.csv"
    cfg["r3_pragmatics_repair"] = copy.deepcopy(spec)
    for name, item in spec["implementation_dependencies"].items():
        cfg["implementation_dependencies"][str(name)] = {
            "path": str(item["path"]),
            "sha256": str(item["sha256"]),
        }
    return cfg


def parse_pragmatic_output(raw: str, utterance: str) -> dict[str, Any]:
    """Adapt the frozen parser schema without weakening any validation rule."""

    value = dict(PARENT_PARSE_PRAGMATIC_OUTPUT(raw, utterance))
    value["valid"] = str(value.get("parse_status") or "") == "valid"
    return value


def activate() -> None:
    """Redirect the frozen parent runner to R3's immutable boundaries."""

    parent.CONFIG_PATH = CONFIG_PATH
    parent.RUNNER_PATH = RUNNER_PATH
    parent.TEST_PATH = TEST_PATH
    parent.V56_WORKER_PATH = R3_WORKER_PATH
    parent.config = config
    parent.parse_pragmatic_output = parse_pragmatic_output
    parent.run_pragmatic_cache = run_pragmatic_cache


def audit_parent_failure() -> dict[str, Any]:
    spec = addendum()
    checked: dict[str, str] = {}
    for key, label in (
        ("protocol", "parent protocol"),
        ("runner", "parent runner"),
        ("tests", "parent tests"),
        ("freeze_receipt", "parent protocol freeze receipt"),
        ("runner_freeze_receipt", "parent runner freeze receipt"),
    ):
        checked[label] = _verify_addendum_dependency(
            spec["parent_successor"][key],
            spec["parent_successor"][f"{key}_sha256"],
            f"R3 {label}",
        )
    invalid = spec["invalidated_parent_artifacts"]
    for key, label in (
        ("pragmatic_receipt", "invalid pragmatic receipt"),
        ("pragmatic_predictions", "invalid pragmatic predictions"),
        ("derived_model_receipt", "invalid derived model receipt"),
    ):
        checked[label] = _verify_addendum_dependency(
            invalid[key], invalid[f"{key}_sha256"], f"R3 {label}"
        )
    receipt = parent.read_json(parent.resolve(invalid["pragmatic_receipt"]))
    rows = parent.read_jsonl(parent.resolve(invalid["pragmatic_predictions"]))
    observed_valid = sum(bool(row.get("valid")) for row in rows)
    if len(rows) != int(invalid["expected_texts"]) or observed_valid != int(invalid["expected_valid"]):
        raise R3Failure("parent pragmatic failure signature changed")
    if int(receipt.get("dataset_a_label_access", -1)) != 0 or int(receipt.get("fresh_external_test_role_key_joins", -1)) != 0:
        raise R3Failure("R3 repair was not registered before label/role-key access")
    if any(float(row.get("latency_ms", -1.0)) != 0.0 for row in rows):
        raise R3Failure("parent all-fallback latency signature changed")
    cfg = config()
    base_audit = parent.audit_inputs(cfg)
    return {
        "status": "R3_PARENT_SYSTEMATIC_PRAGMATICS_FAILURE_CONFIRMED_BEFORE_ANY_LABEL_JOIN",
        "parent_texts": len(rows),
        "parent_valid": observed_valid,
        "parent_all_fail_open": all(
            str(row.get("decision")) == "keep"
            and str(row.get("speech_act")) == "unknown"
            and str(row.get("response_obligation")) == "unknown"
            for row in rows
        ),
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "checked_hashes": checked,
        "base_audit": base_audit,
    }


def _parent_no_go_payload() -> dict[str, Any]:
    spec = addendum()
    invalid = spec["invalidated_parent_artifacts"]
    return {
        "schema_version": 1,
        "artifact_type": "V48_V56_PARENT_PRAGMATICS_SYSTEMATIC_NO_GO_RECEIPT",
        "status": "PARENT_SUCCESSOR_PRAGMATICS_AND_DERIVED_MODELS_NO_GO",
        "created_at": parent.utc_now(),
        "root_cause": invalid["root_cause"],
        "invalidated_artifacts": {
            "pragmatic_receipt": {
                "path": invalid["pragmatic_receipt"],
                "sha256": invalid["pragmatic_receipt_sha256"],
            },
            "pragmatic_predictions": {
                "path": invalid["pragmatic_predictions"],
                "sha256": invalid["pragmatic_predictions_sha256"],
            },
            "derived_model_receipt": {
                "path": invalid["derived_model_receipt"],
                "sha256": invalid["derived_model_receipt_sha256"],
            },
        },
        "parent_texts": int(invalid["expected_texts"]),
        "parent_valid": int(invalid["expected_valid"]),
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "r3_protocol_sha256": parent.sha256_file(CONFIG_PATH),
        "protected_files": parent.master_protected_hashes(parent.master_config()),
    }


def stage_audit(_: argparse.Namespace) -> None:
    value = audit_parent_failure()
    print(json.dumps(value, ensure_ascii=False, indent=2))


def stage_synthetic_smoke(_: argparse.Namespace) -> None:
    cfg = config()
    root = parent.output_root(cfg)
    receipt_path = root / "R3_SYNTHETIC_SMOKE_PASS_RECEIPT.json"
    if receipt_path.is_file():
        prior = parent.read_json(receipt_path)
        print(json.dumps({"status": prior["status"], "valid": prior["valid"]}, ensure_ascii=False))
        return
    cases = r1.config()["synthetic_smoke"]
    model = tokenizer = torch = None
    started = time.perf_counter()
    try:
        model, tokenizer, torch = r1.load_qwen(r1.config())
        raw_values = r1.generate_pragmatic_batch(
            r1.config(), model, tokenizer, torch, [str(row["utterance"]) for row in cases]
        )
        torch.cuda.synchronize()
        parsed = [
            parse_pragmatic_output(raw, str(case["utterance"]))
            for case, raw in zip(cases, raw_values, strict=True)
        ]
        if not all(bool(row["valid"]) for row in parsed):
            raise R3Failure("R3 live synthetic smoke produced an invalid pragmatic record")
        if [str(row["decision"]) for row in parsed] != [str(row["decision"]) for row in cases]:
            raise R3Failure("R3 live synthetic smoke decision mismatch")
        payload = {
            "schema_version": 1,
            "artifact_type": "V48_V56_R3_SYNTHETIC_SMOKE_RECEIPT",
            "status": "R3_LIVE_QWEN_AND_VALID_ADAPTER_SMOKE_PASS",
            "created_at": parent.utc_now(),
            "rows": len(cases),
            "valid": sum(bool(row["valid"]) for row in parsed),
            "decisions": [str(row["decision"]) for row in parsed],
            "runtime_seconds": time.perf_counter() - started,
            "dataset_a_label_access": 0,
            "fresh_external_test_role_key_joins": 0,
            "r3_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "r3_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "protected_files": parent.master_protected_hashes(parent.master_config()),
        }
        parent.write_json_new(receipt_path, payload)
        print(json.dumps({"status": payload["status"], "valid": payload["valid"]}, ensure_ascii=False))
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def stage_freeze(_: argparse.Namespace) -> None:
    audit_parent_failure()
    smoke = parent.output_root(config()) / "R3_SYNTHETIC_SMOKE_PASS_RECEIPT.json"
    if not smoke.is_file():
        raise R3Failure("run R3 live synthetic smoke before freeze")
    parent.stage_freeze(argparse.Namespace())
    root = parent.output_root(config())
    no_go_path = root / "PARENT_PRAGMATICS_AND_MODELS_NO_GO_RECEIPT.json"
    parent.write_or_verify_json(
        no_go_path,
        _parent_no_go_payload(),
        stable_keys=(
            "status",
            "root_cause",
            "invalidated_artifacts",
            "parent_texts",
            "parent_valid",
            "fresh_external_test_role_key_joins",
            "dataset_a_label_access",
            "r3_protocol_sha256",
            "protected_files",
        ),
    )
    print(json.dumps({"status": "R3_FROZEN_WITH_PARENT_NO_GO", "no_go": str(no_go_path)}, ensure_ascii=False))


def _fallback_row(key: str) -> dict[str, Any]:
    return {
        "text_key": key,
        "speech_act": "unknown",
        "response_obligation": "unknown",
        "grounded_request": "",
        "decision": "keep",
        "valid": False,
        "latency_ms": 0.0,
    }


def run_pragmatic_cache(cfg: dict[str, Any], splits: Sequence[str]) -> dict[str, Any]:
    root = parent.output_root(cfg) / "shared_qwen_pragmatics"
    final_path = root / "pragmatic_decisions_sealed.jsonl"
    receipt_path = root / "prediction_seal_receipt.json"
    texts = parent._all_online_texts(cfg, splits)
    ordered = sorted(texts.items())
    if receipt_path.is_file():
        receipt = parent.read_json(receipt_path)
        parent.require_hash(final_path, receipt["output"]["sha256"], "R3 pragmatic cache")
        rows = parent.read_jsonl(final_path)
        if [str(row["text_key"]) for row in rows] != [key for key, _ in ordered]:
            raise R3Failure("R3 pragmatic cache text universe changed")
        if int(receipt.get("valid", 0)) <= 0:
            raise R3Failure("sealed R3 pragmatic cache is a systematic NO_GO")
        return receipt
    partial_path = root / "pragmatic_decisions.partial.jsonl"
    existing = parent.read_jsonl(partial_path) if partial_path.is_file() else []
    if [str(row.get("text_key") or "") for row in existing] != [key for key, _ in ordered[: len(existing)]]:
        raise R3Failure("R3 pragmatic partial cache is not an exact prefix")
    model = tokenizer = torch = None
    global_model_error: str | None = None
    errors: Counter[str] = Counter()
    batch_size = int(cfg["models"]["qwen"]["batch_size"])
    started = time.perf_counter()
    try:
        try:
            model, tokenizer, torch = parent.load_qwen(r1.config())
            torch.manual_seed(int(r1.config()["runtime"]["seed"]))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(r1.config()["runtime"]["seed"]))
                torch.cuda.reset_peak_memory_stats()
        except Exception as error:
            global_model_error = f"{type(error).__name__}:{error}"
        if global_model_error is not None:
            missing = [_fallback_row(key) for key, _ in ordered[len(existing) :]]
            parent.append_jsonl_checkpoint(partial_path, missing)
            existing.extend(missing)
        else:
            for offset in range(len(existing), len(ordered), batch_size):
                current = ordered[offset : offset + batch_size]
                rows: list[dict[str, Any]] = []
                batch_started = time.perf_counter()
                try:
                    raw_values = r1.generate_pragmatic_batch(
                        r1.config(), model, tokenizer, torch, [text for _, text in current]
                    )
                    torch.cuda.synchronize()
                    latency = (time.perf_counter() - batch_started) * 1000.0 / max(1, len(current))
                    for (key, text), raw in zip(current, raw_values, strict=True):
                        parsed = parse_pragmatic_output(raw, text)
                        rows.append(
                            {
                                "text_key": key,
                                "speech_act": parsed["speech_act"],
                                "response_obligation": parsed["response_obligation"],
                                "grounded_request": parsed["grounded_request"],
                                "decision": parsed["decision"],
                                "valid": bool(parsed["valid"]),
                                "latency_ms": latency,
                            }
                        )
                except Exception as batch_error:
                    errors[f"batch:{type(batch_error).__name__}"] += 1
                    for key, text in current:
                        single_started = time.perf_counter()
                        try:
                            raw = r1.generate_pragmatic_batch(r1.config(), model, tokenizer, torch, [text])[0]
                            torch.cuda.synchronize()
                            parsed = parse_pragmatic_output(raw, text)
                            rows.append(
                                {
                                    "text_key": key,
                                    "speech_act": parsed["speech_act"],
                                    "response_obligation": parsed["response_obligation"],
                                    "grounded_request": parsed["grounded_request"],
                                    "decision": parsed["decision"],
                                    "valid": bool(parsed["valid"]),
                                    "latency_ms": (time.perf_counter() - single_started) * 1000.0,
                                }
                            )
                        except Exception as row_error:
                            errors[f"row:{type(row_error).__name__}"] += 1
                            rows.append(_fallback_row(key))
                parent.append_jsonl_checkpoint(partial_path, rows)
                existing.extend(rows)
                print(f"V48-V56 R3 pragmatics {len(existing)}/{len(ordered)}", flush=True)
        forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
        hits = parent.forbidden_hits(existing, forbidden)
        if hits:
            raise R3Failure(f"R3 pragmatic cache forbidden fields: {hits}")
        parent.write_jsonl_new(final_path, existing)
        valid_count = sum(bool(row["valid"]) for row in existing)
        latencies = [float(row["latency_ms"]) for row in existing if float(row.get("latency_ms", 0.0)) > 0.0]
        status = (
            "R3_PRAGMATIC_DECISIONS_SEALED_BEFORE_ROLE_OR_A_LABEL_JOIN"
            if valid_count > 0 and global_model_error is None
            else "R3_PRAGMATICS_SYSTEMATIC_NO_GO"
        )
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_R3_PRAGMATIC_CACHE_SEAL_RECEIPT",
            "status": status,
            "created_at": parent.utc_now(),
            "texts": len(existing),
            "valid": valid_count,
            "invalid": len(existing) - valid_count,
            "output": {"path": str(final_path), "sha256": parent.sha256_file(final_path)},
            "runtime_seconds": time.perf_counter() - started,
            "global_model_error": global_model_error,
            "error_histogram": dict(sorted(errors.items())),
            "latency_ms_p50": float(np.quantile(latencies, 0.5)) if latencies else 0.0,
            "latency_ms_p95": float(np.quantile(latencies, 0.95)) if latencies else 0.0,
            "peak_vram_allocated_mb": (
                torch.cuda.max_memory_allocated() / 1048576
                if torch is not None and torch.cuda.is_available()
                else 0.0
            ),
            "peak_vram_reserved_mb": (
                torch.cuda.max_memory_reserved() / 1048576
                if torch is not None and torch.cuda.is_available()
                else 0.0
            ),
            "forbidden_field_hits": hits,
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_access": 0,
            "r3_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "r3_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "parent_no_go_receipt_sha256": parent.sha256_file(
                parent.output_root(cfg) / "PARENT_PRAGMATICS_AND_MODELS_NO_GO_RECEIPT.json"
            ),
            "protected_files": parent.master_protected_hashes(parent.master_config()),
            "git": parent.git_state(),
        }
        parent.write_json_new(receipt_path, receipt)
        if status != "R3_PRAGMATIC_DECISIONS_SEALED_BEFORE_ROLE_OR_A_LABEL_JOIN":
            raise R3Failure("R3 pragmatic cache is a systematic NO_GO; model training is forbidden")
        return receipt
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def stage_pragmatics(args: argparse.Namespace) -> None:
    cfg = config()
    parent._require_frozen_runner(cfg)
    if str(args.split) != "all":
        raise R3Failure("R3 pragmatics must freeze dev/fresh/A together")
    receipt = run_pragmatic_cache(cfg, ("dev", "fresh_test", "a"))
    print(json.dumps({"status": receipt["status"], "texts": receipt["texts"], "valid": receipt["valid"]}))


def stage_benchmark_efficiency(args: argparse.Namespace) -> None:
    cfg = config()
    parent._require_frozen_runner(cfg)
    split = str(args.split)
    parent._v56_baseline(cfg)
    if not R3_WORKER_PATH.is_file():
        raise R3Failure(f"R3 V56 batch1 worker missing: {R3_WORKER_PATH}")
    root = parent._efficiency_root(cfg, split)
    root.mkdir(parents=True, exist_ok=True)
    candidates = (
        "V56a_skip_equal_qwen",
        "V56b_skip_track_asr_after_reject",
        "V56c_skip_separation_when_stable",
        "V56d_conflict_only_expensive_path",
    )
    completed: dict[str, dict[str, Any]] = {}
    with parent.writer_lock(root, "BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock", f"benchmark-efficiency-r3-{split}"):
        for candidate in candidates:
            destination = root / candidate
            receipt_path = destination / "efficiency_receipt.json"
            if not receipt_path.is_file():
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(ROOT) + (
                    os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
                )
                command = [
                    sys.executable,
                    "-m",
                    "src.v56_batch1_worker_r3",
                    "--split",
                    split,
                    "--candidate",
                    candidate,
                    "--output",
                    str(destination),
                ]
                print(f"V56 R3 true batch1 start {split} {candidate}", flush=True)
                result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
                if result.returncode != 0:
                    raise R3Failure(f"R3 V56 batch1 worker failed: {split}/{candidate}, exit={result.returncode}")
            receipt = parent.read_json(receipt_path)
            if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
                raise R3Failure(f"R3 V56 output-equivalence gate failed: {split}/{candidate}")
            completed[candidate] = receipt
        aggregate = {
            "schema_version": 1,
            "artifact_type": "V56_R3_TRUE_BATCH1_BENCHMARK_STAGE_RECEIPT",
            "status": "ALL_FOUR_V56_R3_TRUE_BATCH1_CANDIDATES_COMPLETE",
            "created_at": parent.utc_now(),
            "split": split,
            "batch_size": 1,
            "independent_process_per_candidate": True,
            "candidates": {
                candidate: {
                    "receipt_path": str(root / candidate / "efficiency_receipt.json"),
                    "receipt_sha256": parent.sha256_file(root / candidate / "efficiency_receipt.json"),
                    "prediction_sha256": receipt["prediction"]["sha256"],
                    "runtime": receipt["runtime"],
                }
                for candidate, receipt in completed.items()
            },
            "dataset_a_label_access": 0,
            "fresh_external_test_role_key_joins": 0,
            "successor_protocol_sha256": parent.sha256_file(CONFIG_PATH),
            "runner_sha256": parent.sha256_file(RUNNER_PATH),
            "worker_sha256": parent.sha256_file(R3_WORKER_PATH),
            "protected_files": parent.master_protected_hashes(parent.master_config()),
            "git": parent.git_state(),
        }
        aggregate_path = root / "BENCHMARK_EFFICIENCY_RECEIPT.json"
        parent.write_or_verify_json(
            aggregate_path,
            aggregate,
            stable_keys=(
                "status",
                "split",
                "batch_size",
                "independent_process_per_candidate",
                "candidates",
                "dataset_a_label_access",
                "fresh_external_test_role_key_joins",
                "successor_protocol_sha256",
                "runner_sha256",
                "worker_sha256",
                "protected_files",
            ),
        )
    print(json.dumps({"status": aggregate["status"], "split": split, "candidates": len(completed)}))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in (
        "audit",
        "synthetic-smoke",
        "freeze",
        "train-freeze",
        "selector",
        "freeze-dev-baseline",
        "seal-external",
        "evaluate-external",
        "seal-a",
        "verify-all",
        "evaluate-a",
    ):
        stages.add_parser(name)
    pragmatics = stages.add_parser("pragmatics")
    pragmatics.add_argument("--split", choices=("all",), default="all")
    efficiency = stages.add_parser("benchmark-efficiency")
    efficiency.add_argument("--split", required=True, choices=("fresh_test", "a"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    activate()
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "synthetic-smoke": stage_synthetic_smoke,
        "freeze": stage_freeze,
        "pragmatics": stage_pragmatics,
        "train-freeze": parent.stage_train_freeze,
        "selector": parent.stage_selector,
        "freeze-dev-baseline": parent.stage_freeze_dev_baseline,
        "benchmark-efficiency": stage_benchmark_efficiency,
        "seal-external": parent.stage_seal_external,
        "evaluate-external": parent.stage_evaluate_external,
        "seal-a": parent.stage_seal_a,
        "verify-all": parent.stage_verify_all,
        "evaluate-a": parent.stage_evaluate_a,
    }
    handlers[str(args.stage)](args)


if __name__ == "__main__":
    main()
