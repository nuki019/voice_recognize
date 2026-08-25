"""A-adapted R2 acoustic-gate recall study on frozen R1 separation assets.

The feature stage is label free.  Dataset-A dev labels are opened only by
``fit-dev``.  The immutable R1 evaluation snapshot is opened only after the
complete R2 gate trace has been sealed, so the holdout decision path cannot be
changed by holdout outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.multitrack_a_domain_r1_command_match import (
    _cosine,
    _embedding_map,
    _longest_adjacent,
    _prototype,
    _switch_count,
)
from src.metrics import normalize_text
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


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r2_gate_recall.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r2_gate_recall.py"
EXPECTED_ROWS = 1838
EXPECTED_DEV_ROWS = 1287
EXPECTED_HOLDOUT_ROWS = 551


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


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
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R2_GATE_RECALL_SPEC":
        raise R3Failure("unexpected A-domain R2 gate artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_R1_EVALUATION_FOR_A_ADAPTED_R2":
        raise R3Failure("A-domain R2 gate protocol status drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("a_domain_only")) or scope.get("evidence_class") != "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN":
        raise R3Failure("A-domain R2 evidence boundary drift")
    if int(scope.get("original_dataset_a_key_rereads", -1)) != 0 or bool(scope.get("formal_default_modified")):
        raise R3Failure("A-domain R2 isolation/default drift")
    expected_recipes = {
        "strict_carrier_min", "relaxed040_min", "relaxed040_mean",
        "relaxed020_mean", "coverage_top1_mean", "energy_top1_mean", "any_wake_mean",
    }
    if set(spec.get("feature_recipes", {})) != expected_recipes:
        raise R3Failure("A-domain R2 recipe family drift")
    expected_candidates = {
        "G0_r1_fixed_control", "G1_high_recall", "G2_fpr20", "G3_utility40", "G4_balanced",
    }
    if set(spec.get("dev_selection", {}).get("candidate_policies", {})) != expected_candidates:
        raise R3Failure("A-domain R2 candidate family drift")
    grid = spec["gate"]["threshold_grid"]
    if not (
        math.isclose(float(grid["start"]), 0.10)
        and math.isclose(float(grid["stop"]), 0.70)
        and math.isclose(float(grid["step"]), 0.01)
    ):
        raise R3Failure("A-domain R2 threshold grid drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    actual = {str(path): sha256_file(path) for path in spec["protected_files"]}
    expected = {str(path): str(value).upper() for path, value in spec["protected_files"].items()}
    if actual != expected:
        raise R3Failure("protected file hash drift")
    return actual


def _verify_jsonl(info: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    verify_hash(info["path"], info["sha256"], label)
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"{label} row drift: {len(rows)}")
    return rows


def _verify_label_free_inputs(spec: Mapping[str, Any], *, load_embeddings: bool) -> dict[str, Any]:
    inputs = spec["inputs"]
    parent = inputs["r1_total_evaluation_receipt"]
    verify_hash(parent["path"], parent["sha256"], "R1 total evaluation receipt")
    if load_json(parent["path"]).get("status") != parent["required_status"]:
        raise R3Failure("R1 total evaluation receipt status drift")
    verify_hash(inputs["r1_evaluation_snapshot"]["path"], inputs["r1_evaluation_snapshot"]["sha256"], "R1 evaluation snapshot")
    verify_hash(inputs["dev_key_snapshot"]["path"], inputs["dev_key_snapshot"]["sha256"], "dev key snapshot")
    verify_hash(inputs["reused_command_match_runner"]["path"], inputs["reused_command_match_runner"]["sha256"], "reused command-match runner")
    values = {
        "dev": _verify_jsonl(inputs["dev_neutral_manifest"], "dev neutral manifest"),
        "holdout": _verify_jsonl(inputs["holdout_neutral_manifest"], "holdout neutral manifest"),
        "association": _verify_jsonl(inputs["association_global_manifest"], "association global manifest"),
        "global_wav": _verify_jsonl(inputs["global_track_wav_manifest"], "global track WAV manifest"),
        "acoustic": _verify_jsonl(inputs["acoustic_track_manifest"], "acoustic track manifest"),
        "enrollment": _verify_jsonl(inputs["enrollment_trace"], "enrollment trace"),
        "r1_match": _verify_jsonl(inputs["r1_command_match_trace"], "R1 command-match trace"),
        "hypotheses": _verify_jsonl(inputs["r1_text_hypothesis_manifest"], "R1 text hypothesis manifest"),
    }
    neutral = values["dev"] + values["holdout"]
    sample_ids = [str(row["sample_id"]) for row in neutral]
    if len(sample_ids) != EXPECTED_ROWS or len(set(sample_ids)) != EXPECTED_ROWS:
        raise R3Failure("R2 neutral sample coverage/order drift")
    for name in ("enrollment", "r1_match"):
        if [str(row["sample_id"]) for row in values[name]] != sample_ids:
            raise R3Failure(f"{name} sample order drift")
    row_map = {str(row["sample_id"]): str(row["row_id"]) for row in values["hypotheses"]}
    if len(row_map) != EXPECTED_ROWS or set(row_map) != set(sample_ids):
        raise R3Failure("R1 row/sample mapping drift")
    expected_row_ids = {f"row_{index:08d}" for index in range(EXPECTED_ROWS)}
    if set(row_map.values()) != expected_row_ids:
        raise R3Failure("R1 row ID coverage drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    for name in ("association", "global_wav", "acoustic", "enrollment", "r1_match"):
        hits = sorted(set(_forbidden_hits(values[name], forbidden)))
        if hits:
            raise R3Failure(f"forbidden fields in {name}: {hits}")
    for name in ("campp_embedding_receipt", "eres2netv2_embedding_receipt"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        receipt = load_json(info["path"])
        if int(receipt.get("rows", -1)) != int(info["rows"]) or int(receipt.get("dimension", -1)) != int(info["dimension"]):
            raise R3Failure(f"{name} shape drift")
    if load_embeddings:
        values["campp"] = _embedding_map(inputs["campp_embedding_receipt"])
        values["eres"] = _embedding_map(inputs["eres2netv2_embedding_receipt"])
    values["neutral"] = neutral
    values["row_map"] = row_map
    _protected(spec)
    return values


def _write_csv_new(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    if path.exists():
        raise R3Failure(f"append-only CSV already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def _candidate_rank_stability(row: Mapping[str, Any], spec: Mapping[str, Any]) -> float | None:
    if int(row["node_count"]) == 1:
        if float(row["active_seconds"]) < float(spec["gate"]["singleton_minimum_activity_seconds"]):
            return None
        return float(spec["gate"]["multi_node_stability_minimum"])
    stability = row.get("stability")
    if stability is None or float(stability) < float(spec["gate"]["multi_node_stability_minimum"]):
        return None
    return float(stability)


def select_wake_candidates(policy: str, rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    values = [dict(row) for row in rows]
    if policy == "r1_carrier":
        return [row for row in values if row.get("bank_membership") == "carrier"]
    if policy in {"coverage_040", "coverage_020"}:
        minimum = float(spec["gate"]["coverage_thresholds"][policy])
        eligible: list[dict[str, Any]] = []
        for row in values:
            rank_stability = _candidate_rank_stability(row, spec)
            if (
                str(row.get("asr_status")) != "ok"
                or not str(row.get("asr_text") or "").strip()
                or float(row.get("wake_phrase_coverage", 0.0)) < minimum
                or rank_stability is None
            ):
                continue
            row["rank_score"] = 0.70 * float(row["wake_phrase_coverage"]) + 0.30 * rank_stability
            eligible.append(row)
        eligible.sort(key=lambda row: (-float(row["rank_score"]), str(row["global_track_uid"])))
        selected = eligible[:1]
        if len(eligible) >= 2 and float(eligible[0]["rank_score"]) - float(eligible[1]["rank_score"]) < float(spec["gate"]["retain_top2_rank_margin_below"]):
            selected = eligible[:2]
        return selected
    if policy == "coverage_top1":
        eligible = [
            row for row in values
            if str(row.get("asr_status")) == "ok" and str(row.get("asr_text") or "").strip()
            and float(row.get("active_seconds", 0.0)) >= float(spec["gate"]["singleton_minimum_activity_seconds"])
        ]
        eligible.sort(key=lambda row: (-float(row.get("wake_phrase_coverage", 0.0)), -float(row.get("energy_mean", 0.0)), str(row["global_track_uid"])))
        return eligible[:1]
    if policy == "energy_top1":
        values.sort(key=lambda row: (-float(row.get("energy_mean", 0.0)), -float(row.get("wake_phrase_coverage", 0.0)), str(row["global_track_uid"])))
        return values[:1]
    if policy == "any_wake":
        return sorted(values, key=lambda row: str(row["global_track_uid"]))
    raise R3Failure(f"unknown R2 wake carrier policy: {policy}")


def _fusion(left: float, right: float, name: str) -> float:
    if name == "minimum":
        return min(left, right)
    if name == "mean":
        return 0.5 * (left + right)
    raise R3Failure(f"unknown R2 fusion: {name}")


def score_recipe(
    wake_rows: Sequence[Mapping[str, Any]], command_rows: Sequence[Mapping[str, Any]],
    recipe: Mapping[str, Any], spec: Mapping[str, Any],
) -> dict[str, Any]:
    carriers = select_wake_candidates(str(recipe["carrier_policy"]), wake_rows, spec)
    per_command: list[dict[str, Any]] = []
    for command in command_rows:
        if not bool(command["support_ok"]):
            continue
        pairs: list[dict[str, Any]] = []
        for wake in carriers:
            campp = _cosine(np.asarray(wake["campp"]), np.asarray(command["campp"]))
            eres = _cosine(np.asarray(wake["eres"]), np.asarray(command["eres"]))
            pairs.append({
                "score": _fusion(campp, eres, str(recipe["fusion"])),
                "campp_similarity": campp,
                "eres2netv2_similarity": eres,
                "wake_track_uid": str(wake["global_track_uid"]),
            })
        if not pairs:
            continue
        best_pair = sorted(pairs, key=lambda row: (-float(row["score"]), str(row["wake_track_uid"])))[0]
        per_command.append({
            **best_pair,
            "command_track_uid": str(command["global_track_uid"]),
            "association_track_id": str(command["association_track_id"]),
            "wav_path": str(command["wav_path"]),
            "wav_sha256": str(command["wav_sha256"]),
            "node_count": int(command["node_count"]),
            "window_coverage": float(command["window_coverage"]),
            "longest_adjacent_windows": int(command["longest_adjacent_windows"]),
            "switch_count": int(command["switch_count"]),
            "path_integrity": bool(command["path_integrity"]),
        })
    per_command.sort(key=lambda row: (-float(row["score"]), str(row["command_track_uid"])))
    return {
        "carrier_policy": str(recipe["carrier_policy"]),
        "fusion": str(recipe["fusion"]),
        "wake_candidate_count": len(carriers),
        "score": None if not per_command else float(per_command[0]["score"]),
        "top_paths": per_command[:2],
    }


def _make_track_rows(values: Mapping[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    acoustic = {str(row["track_id"]): row for row in values["acoustic"]}
    wav = {
        (str(row["sample_id"]), str(row["stream"]), str(row["association_track_id"])): row
        for row in values["global_wav"]
    }
    enrollment = {str(row["sample_id"]): row for row in values["enrollment"]}
    command_window_counts: dict[str, int] = defaultdict(int)
    for row in values["acoustic"]:
        if str(row["stream"]) == "command":
            sample_id = str(row["sample_id"])
            command_window_counts[sample_id] = max(command_window_counts[sample_id], int(row["window_index"]) + 1)
    wake_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    command_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for global_row in values["association"]:
        sample_id = str(global_row["sample_id"])
        stream = str(global_row["stream"])
        key = (sample_id, stream, str(global_row["global_track_id"]))
        wav_row = wav.get(key)
        if wav_row is None:
            raise R3Failure(f"missing global WAV for R2 feature: {key}")
        track_ids = list(map(str, global_row["track_ids"]))
        campp, _ = _prototype([values["campp"][track_id] for track_id in track_ids])
        eres, _ = _prototype([values["eres"][track_id] for track_id in track_ids])
        base = {
            "global_track_uid": str(wav_row["global_track_uid"]),
            "association_track_id": str(global_row["global_track_id"]),
            "campp": campp,
            "eres": eres,
            "node_count": len(track_ids),
            "wav_path": str(wav_row["wav_path"]),
            "wav_sha256": str(wav_row["wav_sha256"]),
            "path_integrity": bool(global_row["path_integrity"]) and bool(wav_row["path_alignment_ok"]) and not bool(wav_row["empty_track"]),
        }
        if stream == "wake":
            metadata = {
                str(row["global_track_uid"]): row
                for row in enrollment[sample_id]["candidates"]
            }.get(base["global_track_uid"])
            if metadata is None:
                raise R3Failure(f"missing wake enrollment metadata: {base['global_track_uid']}")
            wake_by_sample[sample_id].append({**base, **dict(metadata)})
        else:
            windows = list(map(int, global_row["window_indices"]))
            local_indices = [int(acoustic[track_id]["local_track_id"]) for track_id in track_ids]
            window_count = max(1, command_window_counts[sample_id])
            longest = _longest_adjacent(windows)
            support_ok = bool(
                base["path_integrity"]
                and (
                    (window_count == 1 and float(global_row["activity_seconds_sum"]) >= 0.15)
                    or (window_count > 1 and longest >= 2)
                )
            )
            command_by_sample[sample_id].append({
                **base,
                "window_coverage": min(1.0, len(set(windows)) / window_count),
                "longest_adjacent_windows": longest,
                "switch_count": _switch_count(windows, local_indices),
                "support_ok": support_ok,
            })
    return wake_by_sample, command_by_sample


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    values = _verify_label_free_inputs(spec, load_embeddings=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R2_GATE_LABEL_FREE_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "samples": len(values["neutral"]),
        "recipes": list(spec["feature_recipes"]),
        "dataset_a_label_content_reads": 0,
        "original_dataset_a_key_rereads": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "audit_receipt"), receipt)
    return receipt


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    basis = np.eye(3, dtype=np.float32)
    wake = [
        {
            "global_track_uid": "w0", "campp": basis[0], "eres": basis[0],
            "bank_membership": "other", "asr_status": "ok", "asr_text": "你好天天",
            "wake_phrase_coverage": 0.5, "node_count": 1, "active_seconds": 0.5,
            "stability": None, "energy_mean": 0.8,
        },
        {
            "global_track_uid": "w1", "campp": basis[1], "eres": basis[1],
            "bank_membership": "other", "asr_status": "ok", "asr_text": "天气不错",
            "wake_phrase_coverage": 0.0, "node_count": 1, "active_seconds": 0.5,
            "stability": None, "energy_mean": 0.2,
        },
    ]
    command = [
        {
            "global_track_uid": "c0", "association_track_id": "g0", "campp": basis[0], "eres": basis[0],
            "support_ok": True, "wav_path": "c0.wav", "wav_sha256": "A" * 64, "node_count": 2,
            "window_coverage": 1.0, "longest_adjacent_windows": 2, "switch_count": 0, "path_integrity": True,
        }
    ]
    strict = score_recipe(wake, command, spec["feature_recipes"]["strict_carrier_min"], spec)
    relaxed = score_recipe(wake, command, spec["feature_recipes"]["relaxed040_mean"], spec)
    if strict["score"] is not None or not math.isclose(float(relaxed["score"]), 1.0, abs_tol=1e-9):
        raise R3Failure("A-domain R2 synthetic carrier recovery failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R2_GATE_SYNTHETIC_SMOKE_PASS",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "strict_rejects_without_carrier": True,
        "relaxed_content_recovers_matching_track": True,
        "dataset_a_label_content_reads": 0,
    }
    write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("R2 gate audit and smoke are required before freeze")
    _verify_label_free_inputs(spec, load_embeddings=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R2_GATE_PROTOCOL_CODE_TEST_FROZEN_BEFORE_FEATURES",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "protocol_path": str(spec_path),
        "created_at": utc_now(),
        "runner_sha256": sha256_file(Path(__file__)),
        "test_sha256": sha256_file(TEST_PATH),
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "candidate_policies": spec["dev_selection"]["candidate_policies"],
        "dataset_a_label_content_reads": 0,
        "original_dataset_a_key_rereads": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    path = _out(spec, "freeze_receipt")
    if not path.is_file():
        raise R3Failure("freeze R2 gate before running")
    frozen = load_json(path)
    if (
        frozen.get("status") != "A_DOMAIN_R2_GATE_PROTOCOL_CODE_TEST_FROZEN_BEFORE_FEATURES"
        or frozen.get("protocol_sha256") != spec_sha
        or str(frozen.get("runner_sha256", "")).upper() != sha256_file(Path(__file__))
        or str(frozen.get("test_sha256", "")).upper() != sha256_file(TEST_PATH)
    ):
        raise R3Failure("R2 gate freeze/code/test drift")
    return frozen


def features(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    values = _verify_label_free_inputs(spec, load_embeddings=True)
    wake_by_sample, command_by_sample = _make_track_rows(values)
    r1_match = {str(row["sample_id"]): row for row in values["r1_match"]}
    traces: list[dict[str, Any]] = []
    started = time.perf_counter()
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        for index, neutral in enumerate(values["neutral"]):
            sample_id = str(neutral["sample_id"])
            recipes = {
                name: score_recipe(wake_by_sample[sample_id], command_by_sample[sample_id], recipe, spec)
                for name, recipe in spec["feature_recipes"].items()
            }
            strict_score = recipes["strict_carrier_min"]["score"]
            strict_accept = strict_score is not None and float(strict_score) >= float(spec["gate"]["fixed_control"]["threshold"])
            r1_accept = bool(r1_match[sample_id]["modes"]["carrier_only"]["accepted"])
            if strict_accept != r1_accept:
                raise R3Failure(f"R2 strict control does not replay R1 at {sample_id}")
            traces.append({
                "row_id": values["row_map"][sample_id],
                "sample_id": sample_id,
                "wake_global_track_count": len(wake_by_sample[sample_id]),
                "command_global_track_count": len(command_by_sample[sample_id]),
                "r1_carrier_bank_size": int(r1_match[sample_id]["carrier_bank_size"]),
                "r1_reference_accept": r1_accept,
                "recipes": recipes,
            })
            if (index + 1) % 256 == 0 or index + 1 == EXPECTED_ROWS:
                print(json.dumps({"stage": "A_DOMAIN_R2_GATE_FEATURES", "done": index + 1, "total": EXPECTED_ROWS, "pid": os.getpid()}, ensure_ascii=False), flush=True)
    traces.sort(key=lambda row: str(row["row_id"]))
    if [str(row["row_id"]) for row in traces] != [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]:
        raise R3Failure("R2 feature trace row order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(traces, forbidden)))
    if hits:
        raise R3Failure(f"R2 feature trace forbidden fields: {hits}")
    feature_path = _out(spec, "feature_trace")
    feature_sha = write_jsonl_new(feature_path, traces)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_FEATURE_RECEIPT",
        "status": "A_DOMAIN_R2_LABEL_FREE_GATE_FEATURES_COMPLETE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(traces),
        "r1_fixed_control_accepts": sum(bool(row["r1_reference_accept"]) for row in traces),
        "recipe_non_null_scores": {
            recipe: sum(row["recipes"][recipe]["score"] is not None for row in traces)
            for recipe in spec["feature_recipes"]
        },
        "feature_trace": {"path": str(feature_path), "sha256": feature_sha, "rows": len(traces)},
        "runtime_seconds": time.perf_counter() - started,
        "dataset_a_label_content_reads": 0,
        "original_dataset_a_key_rereads": 0,
        "forbidden_field_hits": [],
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "feature_receipt"), receipt)
    return receipt


def _thresholds(spec: Mapping[str, Any]) -> list[float]:
    grid = spec["gate"]["threshold_grid"]
    start = int(round(float(grid["start"]) * 100))
    stop = int(round(float(grid["stop"]) * 100))
    step = int(round(float(grid["step"]) * 100))
    return [value / 100.0 for value in range(start, stop + 1, step)]


def _gate_metrics(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, Any]], recipe: str, threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    accepted_positive_characters = total_positive_characters = 0
    for row in rows:
        sample_id = str(row["sample_id"])
        label = labels[sample_id]
        score = row["recipes"][recipe]["score"]
        accepted = score is not None and float(score) >= threshold
        positive = str(label["class"]) == "positive"
        if positive:
            chars = len(normalize_text(str(label.get("reference_text") or "")))
            total_positive_characters += chars
            accepted_positive_characters += chars if accepted else 0
            tp += int(accepted)
            fn += int(not accepted)
        else:
            fp += int(accepted)
            tn += int(not accepted)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": recall, "fpr": fpr, "rr": 1.0 - fpr,
        "balanced_accuracy": 0.5 * (recall + 1.0 - fpr),
        "accepted_positive_characters": accepted_positive_characters,
        "total_positive_characters": total_positive_characters,
        "positive_character_recall": accepted_positive_characters / max(1, total_positive_characters),
        "false_reject_characters": total_positive_characters - accepted_positive_characters,
    }


def choose_model(policy: Mapping[str, Any], points: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(policy["kind"])
    if kind == "fixed_control":
        recipe = str(spec["gate"]["fixed_control"]["recipe"])
        threshold = float(spec["gate"]["fixed_control"]["threshold"])
        selected = next(row for row in points if row["recipe"] == recipe and math.isclose(float(row["threshold"]), threshold, abs_tol=1e-12))
        return {**dict(selected), "constraint_met": True, "selection_kind": kind}
    if kind == "minimum_fpr_at_recall":
        minimum = float(policy["minimum_recall"])
        eligible = [row for row in points if float(row["recall"]) >= minimum]
        if eligible:
            selected = min(eligible, key=lambda row: (float(row["fpr"]), -float(row["recall"]), -float(row["threshold"]), str(row["recipe"])))
            met = True
        else:
            selected = min(points, key=lambda row: (-float(row["recall"]), float(row["fpr"]), -float(row["threshold"]), str(row["recipe"])))
            met = False
        return {**dict(selected), "constraint_met": met, "selection_kind": kind, "minimum_recall": minimum}
    if kind == "maximum_recall_at_fpr":
        maximum = float(policy["maximum_fpr"])
        eligible = [row for row in points if float(row["fpr"]) <= maximum]
        selected = min(eligible or points, key=lambda row: (-float(row["recall"]), float(row["fpr"]), -float(row["threshold"]), str(row["recipe"])))
        return {**dict(selected), "constraint_met": bool(eligible), "selection_kind": kind, "maximum_fpr": maximum}
    if kind == "minimum_proxy_cost":
        penalty = float(policy["negative_accept_penalty_characters"])
        selected = min(points, key=lambda row: (float(row["false_reject_characters"]) + penalty * int(row["fp"]), float(row["fpr"]), -float(row["recall"]), -float(row["threshold"]), str(row["recipe"])))
        return {**dict(selected), "constraint_met": True, "selection_kind": kind, "negative_accept_penalty_characters": penalty, "proxy_cost": float(selected["false_reject_characters"]) + penalty * int(selected["fp"])}
    if kind == "maximum_balanced_accuracy":
        selected = min(points, key=lambda row: (-float(row["balanced_accuracy"]), float(row["fpr"]), -float(row["recall"]), -float(row["threshold"]), str(row["recipe"])))
        return {**dict(selected), "constraint_met": True, "selection_kind": kind}
    raise R3Failure(f"unknown R2 dev selection policy: {kind}")


def fit_dev(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    feature_receipt = load_json(_out(spec, "feature_receipt"))
    if feature_receipt.get("status") != "A_DOMAIN_R2_LABEL_FREE_GATE_FEATURES_COMPLETE":
        raise R3Failure("R2 label-free features required before dev fit")
    verify_hash(feature_receipt["feature_trace"]["path"], feature_receipt["feature_trace"]["sha256"], "R2 feature trace")
    feature_rows = read_jsonl(feature_receipt["feature_trace"]["path"])
    dev_samples = {str(row["sample_id"]) for row in _verify_jsonl(spec["inputs"]["dev_neutral_manifest"], "dev neutral manifest")}
    dev_features = [row for row in feature_rows if str(row["sample_id"]) in dev_samples]
    if len(dev_features) != EXPECTED_DEV_ROWS:
        raise R3Failure("R2 dev feature coverage drift")
    # This is the only dev-label content read in the R2 gate fit transaction.
    labels_rows = _verify_jsonl(spec["inputs"]["dev_key_snapshot"], "dev key snapshot")
    labels = {str(row["sample_id"]): row for row in labels_rows}
    if set(labels) != dev_samples:
        raise R3Failure("R2 dev key/neutral sample drift")
    sweep: list[dict[str, Any]] = []
    for recipe in spec["feature_recipes"]:
        for threshold in _thresholds(spec):
            metrics = _gate_metrics(dev_features, labels, recipe, threshold)
            sweep.append({"recipe": recipe, "threshold": threshold, **metrics})
    models = {
        candidate: choose_model(policy, sweep, spec)
        for candidate, policy in spec["dev_selection"]["candidate_policies"].items()
    }
    fields = list(sweep[0])
    sweep_path = _out(spec, "dev_sweep")
    sweep_sha = _write_csv_new(sweep_path, sweep, fields)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_DEV_FROZEN_GATE_MODELS",
        "status": "A_DOMAIN_R2_GATE_MODELS_FROZEN_FROM_DEV_BEFORE_HOLDOUT_SEAL",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "models": models,
        "downstream_track_asr_candidate": "G1_high_recall",
        "dev_sweep": {"path": str(sweep_path), "sha256": sweep_sha, "rows": len(sweep)},
        "dev_key_snapshot_sha256": sha256_file(resolve(spec["inputs"]["dev_key_snapshot"]["path"])),
        "dev_key_content_reads": 1,
        "holdout_label_content_reads": 0,
        "original_dataset_a_key_rereads": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "dev_model_receipt"), receipt)
    return receipt


def seal(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    feature_receipt = load_json(_out(spec, "feature_receipt"))
    model_receipt = load_json(_out(spec, "dev_model_receipt"))
    if model_receipt.get("status") != "A_DOMAIN_R2_GATE_MODELS_FROZEN_FROM_DEV_BEFORE_HOLDOUT_SEAL":
        raise R3Failure("R2 dev model receipt missing or invalid")
    if model_receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("R2 dev model protocol drift")
    verify_hash(feature_receipt["feature_trace"]["path"], feature_receipt["feature_trace"]["sha256"], "R2 feature trace")
    rows = read_jsonl(feature_receipt["feature_trace"]["path"])
    sealed: list[dict[str, Any]] = []
    for row in rows:
        candidates: dict[str, Any] = {}
        for candidate, model in model_receipt["models"].items():
            recipe = str(model["recipe"])
            threshold = float(model["threshold"])
            value = row["recipes"][recipe]
            score = value["score"]
            accepted = score is not None and float(score) >= threshold
            paths = list(value["top_paths"])
            top1 = paths[0] if accepted and paths else None
            top2 = None
            if accepted and len(paths) >= 2 and float(paths[0]["score"]) - float(paths[1]["score"]) < float(spec["gate"]["top1_top2_score_margin"]):
                top2 = paths[1]
            candidates[candidate] = {
                "accepted": accepted,
                "recipe": recipe,
                "threshold": threshold,
                "score": score,
                "top1": top1,
                "top2": top2,
            }
        sealed.append({"row_id": str(row["row_id"]), "sample_id": str(row["sample_id"]), "candidates": candidates})
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(sealed, forbidden)))
    if hits:
        raise R3Failure(f"R2 sealed gate trace forbidden fields: {hits}")
    trace_path = _out(spec, "gate_trace_sealed")
    trace_sha = write_jsonl_new(trace_path, sealed)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_SEAL_RECEIPT",
        "status": "A_DOMAIN_R2_ALL_GATE_CANDIDATES_SEALED_BEFORE_HOLDOUT_LABEL_JOIN",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(sealed),
        "candidate_accept_counts_unlabeled": {
            candidate: sum(bool(row["candidates"][candidate]["accepted"]) for row in sealed)
            for candidate in model_receipt["models"]
        },
        "gate_trace": {"path": str(trace_path), "sha256": trace_sha, "rows": len(sealed)},
        "dev_model_receipt_sha256": sha256_file(_out(spec, "dev_model_receipt")),
        "holdout_label_content_reads": 0,
        "original_dataset_a_key_rereads": 0,
        "forbidden_field_hits": [],
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "gate_seal_receipt"), receipt)
    return receipt


def _cp_upper(failures: int, trials: int, confidence: float = 0.95) -> float:
    if trials <= 0:
        return 1.0
    if failures >= trials:
        return 1.0
    try:
        from scipy.stats import beta

        return float(beta.ppf(confidence, failures + 1, trials - failures))
    except Exception:
        # Conservative Wilson-like fallback; exact SciPy path is used in the project env.
        p = failures / trials
        z = 1.6448536269514722
        return min(1.0, p + z * math.sqrt(max(0.0, p * (1.0 - p) / trials)) + z * z / (2 * trials))


def _evaluate_candidate(rows: Sequence[Mapping[str, Any]], snapshot: Mapping[str, Mapping[str, Any]], candidate: str) -> dict[str, Any]:
    tp = fp = tn = fn = positive_characters = accepted_positive_characters = 0
    for row in rows:
        key = snapshot[str(row["sample_id"])]
        accepted = bool(row["candidates"][candidate]["accepted"])
        positive = str(key["class"]) == "positive"
        if positive:
            chars = len(normalize_text(str(key["reference_text"])))
            positive_characters += chars
            accepted_positive_characters += chars if accepted else 0
            tp += int(accepted)
            fn += int(not accepted)
        else:
            fp += int(accepted)
            tn += int(not accepted)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return {
        "positive_accepts": tp,
        "positive_rejects": fn,
        "negative_false_accepts": fp,
        "negative_correct_rejects": tn,
        "target_recall": recall,
        "false_accept_rate": fpr,
        "rr_if_gate_were_final": 1.0 - fpr,
        "false_accept_cp95_one_sided_upper": _cp_upper(fp, fp + tn),
        "accepted_positive_characters": accepted_positive_characters,
        "positive_characters": positive_characters,
        "positive_character_recall": accepted_positive_characters / max(1, positive_characters),
    }


def _result_markdown(receipt: Mapping[str, Any]) -> str:
    lines = [
        "# XH-202615 A-domain R2 声学 gate 召回评估", "",
        "本轮只评估声学 gate；尚未产生新的端到端 CER/RR。模型只由 dev 冻结，holdout 结果未反馈修改模型。", "",
    ]
    for partition in ("holdout", "dev", "all"):
        lines.extend([f"## {partition}", "", "| 候选 | Recall | FPR | Gate-RR | 正样本字符召回 |", "|---|---:|---:|---:|---:|"])
        for candidate, metric in receipt["metrics"][partition].items():
            lines.append(f"| {candidate} | {metric['target_recall']:.6f} | {metric['false_accept_rate']:.6f} | {metric['rr_if_gate_were_final']:.6f} | {metric['positive_character_recall']:.6f} |")
        lines.append("")
    lines.extend([
        f"下游新增轨 ASR 已在 dev 冻结为 `{receipt['downstream_track_asr_candidate']}`，不会按 holdout 指标改选。", "",
        "证据等级：`A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN`。正式 V5 未修改。", "",
    ])
    return "\n".join(lines)


def evaluate(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    seal_receipt = load_json(_out(spec, "gate_seal_receipt"))
    if seal_receipt.get("status") != "A_DOMAIN_R2_ALL_GATE_CANDIDATES_SEALED_BEFORE_HOLDOUT_LABEL_JOIN":
        raise R3Failure("R2 gate seal required before evaluation")
    started = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_HOLDOUT_LABEL_JOIN_STARTED_RECEIPT",
        "status": "A_DOMAIN_R2_HOLDOUT_LABEL_JOIN_STARTED_AFTER_GATE_SEAL",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "gate_seal_receipt_sha256": sha256_file(_out(spec, "gate_seal_receipt")),
        "gate_trace_sha256": str(seal_receipt["gate_trace"]["sha256"]),
        "original_dataset_a_key_rereads": 0,
        "evaluation_snapshot_content_reads_before_this_receipt": 0,
    }
    write_json_new(_out(spec, "label_join_started_receipt"), started)
    verify_hash(seal_receipt["gate_trace"]["path"], seal_receipt["gate_trace"]["sha256"], "R2 sealed gate trace")
    gate_rows = read_jsonl(seal_receipt["gate_trace"]["path"])
    # Holdout labels are read only here, from the already immutable R1 snapshot.
    snapshot_rows = _verify_jsonl(spec["inputs"]["r1_evaluation_snapshot"], "R1 evaluation snapshot")
    snapshot = {str(row["sample_id"]): row for row in snapshot_rows}
    if set(snapshot) != {str(row["sample_id"]) for row in gate_rows}:
        raise R3Failure("R2 gate/snapshot coverage drift")
    model_receipt = load_json(_out(spec, "dev_model_receipt"))
    metrics: dict[str, dict[str, Any]] = {}
    subsets = {
        "all": gate_rows,
        "dev": [row for row in gate_rows if str(snapshot[str(row["sample_id"])]["partition"]) == "dev"],
        "holdout": [row for row in gate_rows if str(snapshot[str(row["sample_id"])]["partition"]) == "holdout"],
    }
    for partition, rows in subsets.items():
        metrics[partition] = {
            candidate: _evaluate_candidate(rows, snapshot, candidate)
            for candidate in model_receipt["models"]
        }
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_EVALUATION_RECEIPT",
        "status": "A_DOMAIN_R2_GATE_RECALL_HOLDOUT_EVALUATED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "evidence_class": "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN",
        "metrics": metrics,
        "models_frozen_from_dev": model_receipt["models"],
        "downstream_track_asr_candidate": model_receipt["downstream_track_asr_candidate"],
        "holdout_results_used_to_change_models": False,
        "snapshot": {
            "path": str(resolve(spec["inputs"]["r1_evaluation_snapshot"]["path"])),
            "sha256": sha256_file(resolve(spec["inputs"]["r1_evaluation_snapshot"]["path"])),
            "rows": len(snapshot_rows),
            "content_reads_in_this_transaction": 1,
        },
        "original_dataset_a_key_rereads": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    markdown = _result_markdown(receipt)
    result_path = _out(spec, "result_markdown")
    if result_path.exists():
        raise R3Failure(f"append-only result already exists: {result_path}")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(markdown, encoding="utf-8")
    receipt["result_markdown"] = {"path": str(result_path), "sha256": sha256_file(result_path)}
    write_json_new(_out(spec, "evaluation_receipt"), receipt)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    frozen = _require_frozen(spec, spec_sha)
    feature = load_json(_out(spec, "feature_receipt"))
    models = load_json(_out(spec, "dev_model_receipt"))
    seal_receipt = load_json(_out(spec, "gate_seal_receipt"))
    evaluation = load_json(_out(spec, "evaluation_receipt"))
    if feature.get("status") != "A_DOMAIN_R2_LABEL_FREE_GATE_FEATURES_COMPLETE":
        raise R3Failure("R2 feature receipt drift")
    if models.get("status") != "A_DOMAIN_R2_GATE_MODELS_FROZEN_FROM_DEV_BEFORE_HOLDOUT_SEAL":
        raise R3Failure("R2 dev model receipt drift")
    if seal_receipt.get("status") != "A_DOMAIN_R2_ALL_GATE_CANDIDATES_SEALED_BEFORE_HOLDOUT_LABEL_JOIN":
        raise R3Failure("R2 seal receipt drift")
    if evaluation.get("status") != "A_DOMAIN_R2_GATE_RECALL_HOLDOUT_EVALUATED":
        raise R3Failure("R2 evaluation receipt drift")
    if any(value.get("protocol_sha256") != spec_sha for value in (frozen, feature, models, seal_receipt, evaluation)):
        raise R3Failure("R2 protocol SHA drift across receipts")
    verify_hash(feature["feature_trace"]["path"], feature["feature_trace"]["sha256"], "R2 feature trace")
    verify_hash(seal_receipt["gate_trace"]["path"], seal_receipt["gate_trace"]["sha256"], "R2 gate trace")
    gate_rows = read_jsonl(seal_receipt["gate_trace"]["path"])
    if len(gate_rows) != EXPECTED_ROWS or [str(row["row_id"]) for row in gate_rows] != [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]:
        raise R3Failure("R2 sealed gate coverage/order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(gate_rows, forbidden)))
    if hits:
        raise R3Failure(f"R2 sealed gate forbidden fields: {hits}")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_GATE_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R2_GATE_RECALL_EXPERIMENT_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(gate_rows),
        "candidates": list(models["models"]),
        "feature_trace_sha256": sha256_file(resolve(feature["feature_trace"]["path"])),
        "gate_trace_sha256": sha256_file(resolve(seal_receipt["gate_trace"]["path"])),
        "evaluation_receipt_sha256": sha256_file(_out(spec, "evaluation_receipt")),
        "forbidden_field_hits": [],
        "original_dataset_a_key_rereads": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(_out(spec, "verify_receipt"), receipt)
    return receipt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "features", "fit-dev", "seal", "evaluate", "verify", "all"))
    parser.add_argument("--config", default=str(DEFAULT_SPEC))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = {
        "audit": audit,
        "synthetic-smoke": synthetic_smoke,
        "freeze": freeze,
        "features": features,
        "fit-dev": fit_dev,
        "seal": seal,
        "evaluate": evaluate,
        "verify": verify,
    }
    if args.command == "all":
        result: Mapping[str, Any] = {}
        for name in ("audit", "synthetic-smoke", "freeze", "features", "fit-dev", "seal", "evaluate", "verify"):
            result = commands[name](args.config)
    else:
        result = commands[args.command](args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
