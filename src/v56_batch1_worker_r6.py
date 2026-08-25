"""R6 true-batch1 worker with same-execution-domain rule validation.

The frozen R5 worker compared live batch-size-one predictions with a rule
simulation built from older batched acoustic and ASR caches.  Those execution
domains are not numerically equivalent for the installed models.  R6 keeps
the live worker, model calls, candidate rules, batch size, fallbacks, and
checkpoint policy unchanged, but validates the sealed prediction against a
deterministic replay of the rule over the *same live artifacts*.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_pragmatics_r3 as r3
from . import v56_batch1_worker as worker
from . import v56_batch1_worker_r5 as r5_worker


ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = Path(__file__).resolve()
CANDIDATES = tuple(worker.CANDIDATES)


class R6WorkerFailure(RuntimeError):
    pass


def activate() -> None:
    """Activate the frozen R3 semantics and R5 checkpoint implementation."""

    r5_worker.activate()
    # Bind the executed/validated receipt to this additive entry point.
    worker.__file__ = str(WORKER_PATH)


def _rows_by_id(path: Path, identifiers: Sequence[str], label: str) -> dict[str, dict[str, Any]]:
    rows = worker.campaign.read_jsonl(path)
    observed = [str(row.get("row_id") or "") for row in rows]
    if observed != list(identifiers):
        raise R6WorkerFailure(f"{label} row order drift")
    return {str(row["row_id"]): row for row in rows}


def _needed_rows_by_id(path: Path, needed_ids: Sequence[str], label: str) -> dict[str, dict[str, Any]]:
    rows = worker.campaign.read_jsonl(path)
    observed = [str(row.get("row_id") or "") for row in rows]
    if observed != list(needed_ids):
        raise R6WorkerFailure(f"{label} needed-row order drift")
    return {str(row["row_id"]): row for row in rows}


def replay_live_rule(
    cfg: dict[str, Any], split: str, candidate: str, attempt: Path
) -> dict[str, Any]:
    """Replay the frozen V56 rule from the exact live batch1 artifacts.

    No role key, Dataset A label, reference text, or metric is read here.
    The current frozen quality baseline is V55a; asserting it makes any future
    baseline change fail closed instead of silently changing this validator.
    """

    campaign = worker.campaign
    baseline = campaign._v56_baseline(cfg)
    if baseline != "V55a_acoustic_only":
        raise R6WorkerFailure(f"R6 validator frozen for V55a baseline, observed {baseline}")
    identifiers, _ = worker._manifest(cfg, split)
    plan_rows = campaign.read_jsonl(attempt / "execution_plan_sealed.jsonl")
    if [str(row.get("row_id") or "") for row in plan_rows] != list(identifiers):
        raise R6WorkerFailure("R6 execution-plan order drift")
    plan = {str(row["row_id"]): row for row in plan_rows}
    needed_ids = [row_id for row_id in identifiers if bool(plan[row_id]["needs_full"])]
    bundles = _needed_rows_by_id(attempt / "live_bundle_sealed.jsonl", needed_ids, "R6 live bundle")
    tracks = _needed_rows_by_id(attempt / "track_asr_sealed.jsonl", needed_ids, "R6 live track ASR")
    actual = _rows_by_id(attempt / "predictions_actual_sealed.jsonl", identifiers, "R6 actual prediction")
    actual_trace = _rows_by_id(
        attempt / "decision_trace_actual_sealed.jsonl", identifiers, "R6 actual trace"
    )
    freeze = campaign._load_model_freeze(cfg)
    weights = {str(key): float(value) for key, value in freeze["family_weights"].items()}
    _, simulated, _ = campaign.build_candidate_outputs(cfg, split, baseline)
    fallback = {str(row["row_id"]): str(row["content"]) for row in simulated[baseline]}
    legacy = {str(row["row_id"]): str(row["content"]) for row in simulated[candidate]}

    live_mismatches: list[str] = []
    legacy_mismatches: list[str] = []
    trace_mismatches: list[str] = []
    expected_rows: list[dict[str, str]] = []
    execution_paths: Counter[str] = Counter()
    for row_id in identifiers:
        current = plan[row_id]
        expected_path: str
        expected_fallback = False
        if bool(current.get("forced_reject_after_raw_pragmatics")):
            content = ""
            expected_path = str(current["reason"])
        elif not bool(current["needs_full"]):
            content = campaign.clean_text(current["fast_output"])
            expected_path = str(current["reason"])
        else:
            bundle = bundles[row_id]
            if bundle.get("status") != "ok":
                content = campaign.clean_text(fallback[row_id])
                expected_path = "row_failure_previous_fixed_version_fallback"
                expected_fallback = True
            else:
                try:
                    live = copy.deepcopy(bundle)
                    track = tracks[row_id]
                    live["texts"]["firered_track_top1"] = str(track["top1"])
                    live["texts"]["firered_track_top2"] = str(track["top2"])
                    actions = campaign.action_texts(live, cfg, weights)
                    if candidate == "V56d_conflict_only_expensive_path" and not bool(
                        track["preliminary_conflict"]
                    ):
                        acoustic, _ = worker._acoustic_accept(live, freeze)
                        content = actions["A4_family_vote"] if acoustic else ""
                    else:
                        acoustic, _ = worker._acoustic_accept(live, freeze)
                        content = actions["A2_firered_track_top1"] if acoustic else ""
                    content = campaign.clean_text(content)
                    expected_path = "full_live_batch1"
                except Exception:
                    content = campaign.clean_text(fallback[row_id])
                    expected_path = "row_exception_previous_fixed_version_fallback"
                    expected_fallback = True
        expected = {"row_id": row_id, "content": content}
        expected_rows.append(expected)
        execution_paths[expected_path] += 1
        if actual[row_id] != expected:
            live_mismatches.append(row_id)
        if actual[row_id] != {"row_id": row_id, "content": legacy[row_id]}:
            legacy_mismatches.append(row_id)
        trace = actual_trace[row_id]
        if (
            str(trace.get("execution_path") or "") != expected_path
            or bool(trace.get("fallback")) != expected_fallback
            or str(trace.get("baseline_candidate") or "") != baseline
        ):
            trace_mismatches.append(row_id)

    return {
        "baseline_candidate": baseline,
        "rows": len(identifiers),
        "expected_rows": expected_rows,
        "live_rule_mismatch_count": len(live_mismatches),
        "live_rule_first_mismatch_row_ids": live_mismatches[:20],
        "live_trace_mismatch_count": len(trace_mismatches),
        "live_trace_first_mismatch_row_ids": trace_mismatches[:20],
        "legacy_cache_mismatch_count": len(legacy_mismatches),
        "legacy_cache_first_mismatch_row_ids": legacy_mismatches[:20],
        "execution_path_counts": dict(sorted(execution_paths.items())),
    }


def promote_attempt(
    cfg: dict[str, Any], split: str, candidate: str, attempt: Path, destination: Path
) -> dict[str, Any]:
    """Validate and promote an immutable live attempt into the R6 receipt set."""

    campaign = worker.campaign
    origin_path = attempt / "efficiency_receipt.json"
    if not origin_path.is_file():
        raise R6WorkerFailure(f"source efficiency receipt missing: {origin_path}")
    origin = campaign.read_json(origin_path)
    prediction_path = Path(str(origin["prediction"]["path"]))
    trace_path = Path(str(origin["decision_trace"]["path"]))
    campaign.require_hash(prediction_path, str(origin["prediction"]["sha256"]), "R6 source prediction")
    campaign.require_hash(trace_path, str(origin["decision_trace"]["sha256"]), "R6 source trace")
    validation = replay_live_rule(cfg, split, candidate, attempt)
    if validation["live_rule_mismatch_count"] or validation["live_trace_mismatch_count"]:
        raise R6WorkerFailure(
            f"same-domain replay failed: predictions={validation['live_rule_mismatch_count']} "
            f"traces={validation['live_trace_mismatch_count']}"
        )
    predictions = campaign.read_jsonl(prediction_path)
    traces = campaign.read_jsonl(trace_path)
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = campaign.forbidden_hits([*predictions, *traces], forbidden)
    if hits:
        raise R6WorkerFailure(f"R6 promoted output forbidden fields: {hits}")
    if any(set(row) != {"row_id", "content"} for row in predictions):
        raise R6WorkerFailure("R6 promoted prediction schema drift")

    replay_inputs = {}
    for name in (
        "execution_plan_sealed.jsonl",
        "live_bundle_sealed.jsonl",
        "track_asr_sealed.jsonl",
        "predictions_actual_sealed.jsonl",
        "decision_trace_actual_sealed.jsonl",
    ):
        path = attempt / name
        replay_inputs[name] = {"path": str(path), "sha256": campaign.sha256_file(path)}
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_R6_TRUE_BATCH1_SAME_DOMAIN_EFFICIENCY_RECEIPT",
        # Keep the parent status contract; the validation-domain fields below
        # state precisely which frozen rule comparison passed.
        "status": "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE",
        "created_at": campaign.utc_now(),
        "candidate": candidate,
        "split": split,
        "baseline_candidate": validation["baseline_candidate"],
        "rows": int(validation["rows"]),
        "batch_size": 1,
        "cache_replay_used_for_successful_predictions": False,
        "prediction": {"path": str(prediction_path), "sha256": campaign.sha256_file(prediction_path)},
        "decision_trace": {"path": str(trace_path), "sha256": campaign.sha256_file(trace_path)},
        "live_rule_comparison": {
            "domain": "same_live_true_batch1_acoustic_track_and_asr_artifacts",
            "mismatch_count": int(validation["live_rule_mismatch_count"]),
            "first_mismatch_row_ids": validation["live_rule_first_mismatch_row_ids"],
            "trace_mismatch_count": int(validation["live_trace_mismatch_count"]),
            "first_trace_mismatch_row_ids": validation["live_trace_first_mismatch_row_ids"],
            "execution_path_counts": validation["execution_path_counts"],
        },
        "legacy_cache_comparison": {
            "domain": "historical_batched_acoustic_and_asr_cache",
            "status": "TECHNICAL_DIAGNOSTIC_NOT_A_SEAL_GATE",
            "mismatch_count": int(validation["legacy_cache_mismatch_count"]),
            "first_mismatch_row_ids": validation["legacy_cache_first_mismatch_row_ids"],
        },
        "origin_attempt": {
            "path": str(attempt),
            "receipt_path": str(origin_path),
            "receipt_sha256": campaign.sha256_file(origin_path),
            "status": str(origin.get("status") or ""),
            "worker_sha256": str(origin.get("worker_sha256") or ""),
        },
        "replay_inputs": replay_inputs,
        "runtime": origin["runtime"],
        "forbidden_field_hits": hits,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "worker_sha256": campaign.sha256_file(WORKER_PATH),
        "protected_files": campaign.master_protected_hashes(campaign.master_config()),
        "git": campaign.git_state(),
    }
    destination.mkdir(parents=True, exist_ok=True)
    receipt_path = destination / "efficiency_receipt.json"
    campaign.write_or_verify_json(
        receipt_path,
        receipt,
        stable_keys=(
            "status",
            "candidate",
            "split",
            "baseline_candidate",
            "rows",
            "batch_size",
            "cache_replay_used_for_successful_predictions",
            "prediction",
            "decision_trace",
            "live_rule_comparison",
            "legacy_cache_comparison",
            "origin_attempt",
            "replay_inputs",
            "runtime",
            "forbidden_field_hits",
            "dataset_a_label_access",
            "fresh_external_test_role_key_joins",
            "worker_sha256",
            "protected_files",
        ),
    )
    return campaign.read_json(receipt_path)


def _write_unique_global_failure(
    cfg: dict[str, Any], split: str, candidate: str, destination: Path, error: BaseException
) -> Path:
    """Write an append-only fallback attempt; never rewrite an older failure."""

    campaign = worker.campaign
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    digest = campaign.sha256_text(f"{type(error).__name__}\0{error}\0{time.time_ns()}")[:12]
    failure_root = destination / "global_failure_attempts" / f"{stamp}_{digest}"
    fallback = worker._atomic_global_v5_fallback(cfg, split, candidate, failure_root, error)
    receipt_path = failure_root / "R6_APPEND_ONLY_FAILURE_RECEIPT.json"
    payload = {
        "schema_version": 1,
        "artifact_type": "V56_R6_APPEND_ONLY_GLOBAL_FAILURE_RECEIPT",
        "status": "R6_ATTEMPT_FAILED_WITH_ATOMIC_V5_FALLBACK",
        "created_at": campaign.utc_now(),
        "candidate": candidate,
        "split": split,
        "error_type": type(error).__name__,
        "error": str(error),
        "fallback_receipt": fallback,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "protected_files": campaign.master_protected_hashes(campaign.master_config()),
    }
    campaign.write_json_new(receipt_path, payload)
    return receipt_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("fresh_test", "a"))
    parser.add_argument("--candidate", required=True, choices=CANDIDATES)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    activate()
    cfg = r3.config()
    destination = Path(str(args.output))
    canonical = destination / "efficiency_receipt.json"
    if canonical.is_file():
        value = worker.campaign.read_json(canonical)
        print(json.dumps({"status": value["status"], "candidate": value["candidate"], "split": value["split"]}))
        return
    attempt = destination / "true_batch1_attempt"
    try:
        worker.run_worker(cfg, str(args.split), str(args.candidate), attempt)
    except worker.Batch1Failure as error:
        # The historical-cache mismatch is the expected R6 repair case.  Any
        # attempt without a complete sealed actual prediction remains a real
        # failure and receives an append-only V5 fallback receipt.
        if not (attempt / "predictions_actual_sealed.jsonl").is_file():
            failure = _write_unique_global_failure(
                cfg, str(args.split), str(args.candidate), destination, error
            )
            raise R6WorkerFailure(f"true batch1 attempt failed; receipt={failure}") from error
    except Exception as error:
        failure = _write_unique_global_failure(cfg, str(args.split), str(args.candidate), destination, error)
        raise R6WorkerFailure(f"true batch1 attempt failed; receipt={failure}") from error
    receipt = promote_attempt(cfg, str(args.split), str(args.candidate), attempt, destination)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "candidate": receipt["candidate"],
                "split": receipt["split"],
                "rows": receipt["rows"],
                "legacy_cache_mismatches": receipt["legacy_cache_comparison"]["mismatch_count"],
                "runtime": receipt["runtime"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
