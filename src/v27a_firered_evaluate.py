#!/usr/bin/env python3
"""Independent post-hoc evaluator for the frozen V27a FireRed A shadow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .command_lexicon import CommandLexicon
from .domain_grammar import correct_domain_text
from .metrics import cer_counts, normalize_text
from .postprocess import postprocess_text


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK_ROOT = Path("work/v25a_blind")
DEFAULT_RAW_ROOT = Path("outputs/v27a_firered_shadow")
DEFAULT_OUTPUT_ROOT = Path("outputs/v27a_firered_evaluation")
DEFAULT_EXTERNAL_EVAL = Path(r"D:\XH-202615_V27a_external_pilot\v27a_external_pilot_evaluation.json")
DEFAULT_CLUSTER = Path("outputs/v25a/evaluation/cluster_assignments.jsonl")
DEFAULT_BASELINE_POS = Path("outputs/pos_v5_post_block_online_full_errors.csv")
DEFAULT_BASELINE_NEG = Path("outputs/neg_v5_post_block_online_full_errors.csv")
DEFAULT_FROZEN_V5_REPLAY_ROWS = Path("outputs/v25a2/verification_20260810_identity/v5_identity_replay_rows.csv")
DEFAULT_FROZEN_V5_REPLAY_SUMMARY = Path("outputs/v25a2/verification_20260810_identity/v5_identity_replay_summary.json")
DEFAULT_V5_POS_RUNTIME = Path("outputs/run_final_v5_full_pos_runtime.json")
DEFAULT_V5_NEG_RUNTIME = Path("outputs/run_final_v5_full_neg_runtime.json")
LEXICON_PATH = Path("configs/commands_from_dev.txt")
ENTITY_PATH = Path("configs/domain_entities.yaml")
RAW_FIELDS = {"row_id", "text", "status", "asr_latency_ms", "audio_duration_s", "asr_call_index", "error_type"}
FORBIDDEN_RAW_FIELDS = {"label", "cer", "ref_chars", "reference_text", "split", "pos", "neg", "识别文本"}
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def metric_text(value: Any) -> str:
    return CONTROL_TOKEN_RE.sub("", str(value or ""))


def canonical_baseline_id(key_row: dict[str, Any]) -> str:
    return f"{key_row['split']}/cmd_{key_row['original_id']}.wav"


def load_baseline(pos_path: Path, neg_path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(pos_path) + read_csv(neg_path)
    result = {str(row.get("id")): row for row in rows}
    if len(result) != 1838:
        raise RuntimeError(f"expected 1838 V5 baseline rows, got {len(result)}")
    return result


def load_frozen_v5_replay(
    rows_path: Path,
    summary_path: Path,
    expected_row_ids: list[str],
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """Load the sealed V5 final text/decision partition without using mutable CSVs.

    The current online CSVs are deliberately not authoritative for V27: later
    development runs changed two accepted texts.  The V25a.2 verification
    replay is the frozen baseline artifact and already records the exact
    after-decision replay result.
    """
    rows = read_csv(rows_path)
    if len(rows) != len(expected_row_ids):
        raise RuntimeError(f"frozen V5 replay row count mismatch: {len(rows)}")
    required = {
        "row_id",
        "baseline_rejected",
        "baseline_text",
        "candidate_text",
        "same_decision",
    }
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("frozen V5 replay rows have an incomplete schema")
    actual_ids = [str(row["row_id"]) for row in rows]
    if actual_ids != expected_row_ids or len(set(actual_ids)) != len(actual_ids):
        raise RuntimeError("frozen V5 replay row IDs/order do not match the blind key")
    if any(not parse_bool(row.get("same_decision")) for row in rows):
        raise RuntimeError("frozen V5 identity replay contains a decision mismatch")
    text_mismatches = [
        row["row_id"]
        for row in rows
        if normalize_text(row.get("baseline_text") or "")
        != normalize_text(row.get("candidate_text") or "")
    ]
    if text_mismatches:
        raise RuntimeError(f"frozen V5 identity replay text mismatch: {len(text_mismatches)}")
    summary = read_json(summary_path)
    replay = summary.get("v5_identity_replay", {})
    if replay.get("row_count") != len(expected_row_ids) or replay.get("mismatch_rows") != 0:
        raise RuntimeError("V25a.2 frozen identity summary is not a zero-mismatch receipt")
    return {str(row["row_id"]): row for row in rows}, {
        "rows_path": str(rows_path.resolve()),
        "rows_sha256": sha256_file(rows_path),
        "summary_path": str(summary_path.resolve()),
        "summary_sha256": sha256_file(summary_path),
        "summary_protocol_id": summary.get("protocol_id"),
        "summary_baseline_pos_csv_sha256": summary.get("baseline_pos_csv_sha256"),
        "summary_baseline_neg_csv_sha256": summary.get("baseline_neg_csv_sha256"),
        "summary_v5_identity_replay": replay,
    }


def validate_raw(raw_path: Path, manifest_rows: list[dict[str, Any]]) -> dict[str, str]:
    raw_rows = read_jsonl(raw_path)
    expected_ids = [str(row["row_id"]) for row in manifest_rows]
    actual_ids = [str(row.get("row_id")) for row in raw_rows]
    if actual_ids != expected_ids:
        raise RuntimeError("FireRed raw row IDs/order do not match frozen neutral manifest")
    texts: dict[str, str] = {}
    for index, row in enumerate(raw_rows):
        if set(row) - RAW_FIELDS or set(row) & FORBIDDEN_RAW_FIELDS:
            raise RuntimeError(f"FireRed raw row {index} contains forbidden/local fields")
        texts[str(row["row_id"])] = str(row.get("text") or "")
    if len(texts) != len(raw_rows):
        raise RuntimeError("FireRed raw row IDs are not unique")
    return texts


def post_decision_text(text: str, lexicon: CommandLexicon, entity_file: Path) -> str:
    if not text:
        return ""
    corrected = lexicon.correct(text).text
    return correct_domain_text(corrected, entity_file=entity_file).text


def candidate_text_from_raw(raw_text: str, lexicon: CommandLexicon, entity_file: Path) -> str:
    text = postprocess_text(metric_text(raw_text))
    return post_decision_text(text, lexicon, entity_file)


def metric(ids: list[str], refs: dict[str, str], hyps: dict[str, str]) -> dict[str, Any]:
    errors_by_id: dict[str, int] = {}
    refs_by_id: dict[str, int] = {}
    exact = 0
    for row_id in ids:
        errors, ref_chars = cer_counts(refs[row_id], hyps.get(row_id, ""))
        errors_by_id[row_id] = errors
        refs_by_id[row_id] = ref_chars
        exact += int(normalize_text(refs[row_id]) == normalize_text(hyps.get(row_id, "")))
    errors = sum(errors_by_id.values())
    ref_chars = sum(refs_by_id.values())
    return {
        "rows": len(ids),
        "errors": errors,
        "ref_chars": ref_chars,
        "cer": errors / max(1, ref_chars),
        "exact_match": exact,
        "errors_by_id": errors_by_id,
        "ref_chars_by_id": refs_by_id,
    }


def compare(ids: list[str], refs: dict[str, str], baseline: dict[str, str], candidate: dict[str, str]) -> dict[str, Any]:
    base = metric(ids, refs, baseline)
    cand = metric(ids, refs, candidate)
    helped = harmed = helped_rows = harmed_rows = 0
    delta_by_id: dict[str, int] = {}
    for row_id in ids:
        delta = cand["errors_by_id"][row_id] - base["errors_by_id"][row_id]
        delta_by_id[row_id] = delta
        if delta < 0:
            helped += -delta
            helped_rows += 1
        elif delta > 0:
            harmed += delta
            harmed_rows += 1
    return {
        "baseline": {key: value for key, value in base.items() if not key.endswith("_by_id")},
        "candidate": {key: value for key, value in cand.items() if not key.endswith("_by_id")},
        "net_reduced_error_chars": base["errors"] - cand["errors"],
        "helped_characters": helped,
        "harmed_characters": harmed,
        "helped_rows": helped_rows,
        "harmed_rows": harmed_rows,
        "delta_errors_by_id": delta_by_id,
        "baseline_errors_by_id": base["errors_by_id"],
        "candidate_errors_by_id": cand["errors_by_id"],
        "ref_chars_by_id": cand["ref_chars_by_id"],
    }


def load_clusters(path: Path, row_ids: list[str]) -> tuple[dict[str, str], dict[str, Any]]:
    rows = read_jsonl(path)
    mapping = {str(row["row_id"]): str(row["cluster_id"]) for row in rows}
    if set(mapping) != set(row_ids):
        raise RuntimeError("frozen cluster assignment does not cover the A manifest exactly")
    sizes: dict[str, int] = defaultdict(int)
    for cluster in mapping.values():
        sizes[cluster] += 1
    return mapping, {
        "method": "frozen CAM++ wake embedding connected-components",
        "assignment_sha256": sha256_file(path),
        "clusters": len(sizes),
        "singleton_clusters": sum(size == 1 for size in sizes.values()),
        "largest_cluster": max(sizes.values()) if sizes else 0,
        "assignment_path": str(path.resolve()),
    }


def bootstrap_delta(ids: list[str], cluster_by_id: dict[str, str], baseline_errors: dict[str, int], candidate_errors: dict[str, int], refs_by_id: dict[str, int], seed: int = 20260810, iterations: int = 1000) -> dict[str, Any]:
    clusters: dict[str, list[str]] = defaultdict(list)
    for row_id in ids:
        clusters[cluster_by_id[row_id]].append(row_id)
    cluster_ids = sorted(clusters)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        sampled = [rng.choice(cluster_ids) for _ in cluster_ids]
        sampled_ids = [row_id for cluster in sampled for row_id in clusters[cluster]]
        ref_total = max(1, sum(refs_by_id[row_id] for row_id in sampled_ids))
        deltas.append(sum(candidate_errors[row_id] - baseline_errors[row_id] for row_id in sampled_ids) / ref_total)
    ordered = sorted(deltas)
    lower = ordered[max(0, int(0.025 * (len(ordered) - 1)))]
    upper = ordered[min(len(ordered) - 1, int(0.975 * (len(ordered) - 1)))]
    p_not_better = sum(value >= 0 for value in deltas) / max(1, len(deltas))
    return {
        "available": len(cluster_ids) >= 2,
        "clusters": len(cluster_ids),
        "rows": len(ids),
        "iterations": iterations,
        "seed": seed,
        "delta_definition": "candidate CER - V5 CER on fixed V5 accepted rows",
        "delta_cer_ci95": [lower, upper],
        "p_candidate_not_better": p_not_better,
        "pass": bool(upper < 0 or p_not_better < 0.05),
    }


def suspicious_text(text: str, reference: str) -> dict[str, Any]:
    normalized = normalize_text(text)
    repeated = bool(re.search(r"(.)\1{3,}", normalized) or re.search(r"(..)\1\1", normalized))
    invalid = 0
    for char in str(text):
        category = unicodedata.category(char)
        if char.isspace() or category[0] in {"P", "S"}:
            continue
        if not (char.isalnum() or re.match(r"[\u3400-\u4dbf\u4e00-\u9fff]", char)):
            invalid += 1
    ratio = len(normalized) / max(1, len(normalize_text(reference)))
    return {
        "empty": not bool(normalized),
        "repeated": repeated,
        "invalid_characters": invalid,
        "length_ratio": ratio,
        "length_outlier": bool(ratio > 2.5 or (len(normalize_text(reference)) >= 5 and ratio < 0.2)),
    }


def read_runtime_seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    value = read_json(path).get("duration_s")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def git_provenance(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip() or None
        result["dirty"] = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--external-evaluation", type=Path, default=DEFAULT_EXTERNAL_EVAL)
    parser.add_argument("--cluster-assignments", type=Path, default=DEFAULT_CLUSTER)
    parser.add_argument("--baseline-pos", type=Path, default=DEFAULT_BASELINE_POS)
    parser.add_argument("--baseline-neg", type=Path, default=DEFAULT_BASELINE_NEG)
    parser.add_argument("--frozen-v5-replay-rows", type=Path, default=DEFAULT_FROZEN_V5_REPLAY_ROWS)
    parser.add_argument("--frozen-v5-replay-summary", type=Path, default=DEFAULT_FROZEN_V5_REPLAY_SUMMARY)
    parser.add_argument("--v5-pos-runtime", type=Path, default=DEFAULT_V5_POS_RUNTIME)
    parser.add_argument("--v5-neg-runtime", type=Path, default=DEFAULT_V5_NEG_RUNTIME)
    args = parser.parse_args()
    work_root = args.work_root.resolve()
    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    manifest_path = work_root / "raw_manifest.jsonl"
    key_path = work_root / "evaluation_key.jsonl"
    raw_path = raw_root / "raw.jsonl"
    raw_receipt_path = raw_root / "receipt.json"
    if not all(path.is_file() for path in (
        manifest_path,
        key_path,
        raw_path,
        raw_receipt_path,
        args.external_evaluation.resolve(),
        args.frozen_v5_replay_rows.resolve(),
        args.frozen_v5_replay_summary.resolve(),
    )):
        raise FileNotFoundError("frozen V27a/A shadow inputs are incomplete")
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"V27a evaluation output is not empty: {output_root}")

    manifest_rows = read_jsonl(manifest_path)
    key_rows = read_jsonl(key_path)
    if len(manifest_rows) != 1838 or len(key_rows) != 1838:
        raise RuntimeError("V27a evaluation requires the frozen 1838-row manifest/key")
    row_ids = [str(row["row_id"]) for row in manifest_rows]
    key_ids = [str(row["row_id"]) for row in key_rows]
    if row_ids != key_ids or len(set(row_ids)) != len(row_ids):
        raise RuntimeError("manifest/key row IDs or order differ")
    key_by_id = {str(row["row_id"]): row for row in key_rows}
    positive_ids = [row_id for row_id in row_ids if key_by_id[row_id]["split"] == "pos"]
    negative_ids = [row_id for row_id in row_ids if key_by_id[row_id]["split"] == "neg"]
    if len(positive_ids) != 1364 or len(negative_ids) != 474:
        raise RuntimeError("unexpected A split counts")
    refs = {row_id: str(key_by_id[row_id].get("reference_text") or "") for row_id in positive_ids}
    frozen_v5_rows, frozen_v5_provenance = load_frozen_v5_replay(
        args.frozen_v5_replay_rows.resolve(),
        args.frozen_v5_replay_summary.resolve(),
        row_ids,
    )
    current_v5_csv = {}
    for name, path in (("pos", args.baseline_pos.resolve()), ("neg", args.baseline_neg.resolve())):
        current_v5_csv[name] = {
            "path": str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
            "used_for_metrics": False,
        }
    current_csv_matches_frozen_receipt = (
        current_v5_csv["pos"]["sha256"] == frozen_v5_provenance.get("summary_baseline_pos_csv_sha256")
        and current_v5_csv["neg"]["sha256"] == frozen_v5_provenance.get("summary_baseline_neg_csv_sha256")
    )
    baseline_final = {row_id: str(frozen_v5_rows[row_id].get("baseline_text") or "") for row_id in row_ids}
    rejected_by_id = {row_id: parse_bool(frozen_v5_rows[row_id].get("baseline_rejected")) for row_id in row_ids}
    accepted_ids = [row_id for row_id in positive_ids if not rejected_by_id[row_id]]
    hard_ids = [row_id for row_id in positive_ids if rejected_by_id[row_id]]
    if len(accepted_ids) != 1052 or len(hard_ids) != 312:
        raise RuntimeError(f"unexpected frozen V5 partition: accepted={len(accepted_ids)} hard={len(hard_ids)}")
    if sum(not bool(normalize_text(baseline_final[row_id])) for row_id in negative_ids) != 441:
        raise RuntimeError("frozen V5 negative RR does not equal 441/474")

    raw_texts = validate_raw(raw_path, manifest_rows)
    raw_receipt = read_json(raw_receipt_path)
    if sha256_file(raw_path) != str(raw_receipt["raw_output_sha256"]):
        raise RuntimeError("V27a raw output SHA256 mismatch")
    external_eval_path = args.external_evaluation.resolve()
    external_eval = read_json(external_eval_path)
    external_gate = external_eval.get("pilot_gate", {})
    external_gate_pass = bool(external_gate.get("raw_complete") and external_gate.get("recipe_ids_unique") and external_gate.get("no_nan_confidence"))

    lexicon_path = (REPO_ROOT / LEXICON_PATH).resolve()
    entity_path = (REPO_ROOT / ENTITY_PATH).resolve()
    lexicon = CommandLexicon.from_file(lexicon_path, max_normalized_distance=0.45, max_length_ratio=2.4, min_input_chars=2)
    # Identity replay is a hard precondition.  The V25a.2 zero-mismatch
    # artifact is already frozen; do not re-read mutable development CSV text.
    identity_final = {
        row_id: str(frozen_v5_rows[row_id].get("candidate_text") or "")
        for row_id in row_ids
    }
    identity_mismatches = [
        row_id
        for row_id in row_ids
        if normalize_text(identity_final[row_id]) != normalize_text(baseline_final[row_id])
    ]
    if identity_mismatches:
        raise RuntimeError(f"V5 identity replay failed with {len(identity_mismatches)} mismatches")

    candidate_final = dict(baseline_final)
    postprocess_changed = 0
    for row_id in accepted_ids:
        candidate = candidate_text_from_raw(raw_texts[row_id], lexicon, entity_path)
        candidate_final[row_id] = candidate
        if normalize_text(candidate) != normalize_text(metric_text(raw_texts[row_id])):
            postprocess_changed += 1
    for row_id in hard_ids:
        candidate_final[row_id] = ""
    # Negative rows are copied byte-for-text from V5; no new negative decision
    # is computed, and the evaluator still verifies all 474 rows explicitly.
    negative_rows: list[dict[str, Any]] = []
    for row_id in negative_ids:
        base_nonempty = bool(normalize_text(baseline_final[row_id]))
        candidate_nonempty = bool(normalize_text(candidate_final[row_id]))
        negative_rows.append({
            "row_id": row_id,
            "original_id": key_by_id[row_id]["original_id"],
            "baseline_nonempty": base_nonempty,
            "candidate_nonempty": candidate_nonempty,
            "same_decision": base_nonempty == candidate_nonempty,
            "command_audio": key_by_id[row_id]["command_source"],
            "wake_audio": key_by_id[row_id]["wake_source"],
        })
    negative_mismatches = [row for row in negative_rows if not row["same_decision"]]
    v5_rr = sum(not row["baseline_nonempty"] for row in negative_rows) / len(negative_rows)
    candidate_rr = sum(not row["candidate_nonempty"] for row in negative_rows) / len(negative_rows)

    accepted_compare = compare(accepted_ids, refs, baseline_final, candidate_final)
    full_compare = compare(positive_ids, refs, baseline_final, candidate_final)
    hard_compare = compare(hard_ids, refs, baseline_final, candidate_final)
    cluster_by_id, cluster_summary = load_clusters(args.cluster_assignments.resolve(), row_ids)
    bootstrap = bootstrap_delta(
        accepted_ids,
        cluster_by_id,
        accepted_compare["baseline_errors_by_id"],
        accepted_compare["candidate_errors_by_id"],
        accepted_compare["ref_chars_by_id"],
    )

    detail_rows: list[dict[str, Any]] = []
    listen_rows: list[dict[str, Any]] = []
    for row_id in row_ids:
        key = key_by_id[row_id]
        reference = refs.get(row_id, "")
        raw_text = raw_texts.get(row_id, "")
        candidate_text = candidate_final[row_id]
        baseline_text = baseline_final[row_id]
        base_err = metric([row_id], refs, baseline_final)["errors"] if key["split"] == "pos" else 0
        candidate_err = metric([row_id], refs, candidate_final)["errors"] if key["split"] == "pos" else 0
        flags = suspicious_text(candidate_text, reference) if key["split"] == "pos" else {"empty": False, "repeated": False, "invalid_characters": 0, "length_ratio": 0.0, "length_outlier": False}
        detail = {
            "row_id": row_id,
            "original_id": key["original_id"],
            "split": key["split"],
            "v5_rejected": rejected_by_id[row_id],
            "v5_text": baseline_text,
            "firered_raw_text": raw_text,
            "firered_final_text": candidate_text,
            "reference_text": reference if key["split"] == "pos" else "",
            "v5_errors": base_err if key["split"] == "pos" else "",
            "firered_errors": candidate_err if key["split"] == "pos" else "",
            "delta_errors": candidate_err - base_err if key["split"] == "pos" else "",
            "command_audio": key["command_source"],
            "wake_audio": key["wake_source"],
            "cluster_id": cluster_by_id[row_id],
            **flags,
        }
        detail_rows.append(detail)
        if key["split"] == "pos" and (base_err != candidate_err or flags["empty"] or flags["repeated"] or flags["invalid_characters"] or flags["length_outlier"]):
            listen_rows.append(detail)

    output_root.mkdir(parents=True, exist_ok=False)
    detail_path = output_root / "v27a_firered_vs_v5_rows.csv"
    listen_path = output_root / "v27a_firered_listen.csv"
    negative_path = output_root / "v27a_firered_negative_decisions.csv"
    write_csv(detail_path, detail_rows, list(detail_rows[0].keys()))
    write_csv(listen_path, sorted(listen_rows, key=lambda row: (-abs(int(row["delta_errors"] or 0)), row["row_id"])), list(detail_rows[0].keys()))
    write_csv(negative_path, negative_rows, list(negative_rows[0].keys()))

    runtime = read_json(raw_root / "runtime.json")
    model_info = read_json(raw_root / "model_info.json")
    project_git = git_provenance(REPO_ROOT)
    v5_pos_seconds = read_runtime_seconds(args.v5_pos_runtime.resolve())
    v5_neg_seconds = read_runtime_seconds(args.v5_neg_runtime.resolve())
    v5_total_seconds = (v5_pos_seconds + v5_neg_seconds) if v5_pos_seconds is not None and v5_neg_seconds is not None else None
    candidate_seconds = float(runtime.get("inference_seconds"))
    runtime_ratio = candidate_seconds / v5_total_seconds if v5_total_seconds else None
    baseline_full_cer = full_compare["baseline"]["cer"]
    candidate_full_cer = full_compare["candidate"]["cer"]
    quality_gates = {
        "external_pilot_pass": external_gate_pass,
        "full_cer_absolute_improvement_ge_0_015": candidate_full_cer < baseline_full_cer - 0.015,
        "helped_at_least_three_times_harmed": accepted_compare["helped_characters"] >= 3 * accepted_compare["harmed_characters"],
        "paired_cluster_bootstrap_pass": bool(bootstrap["pass"]),
        "negative_decisions_exactly_match": len(negative_mismatches) == 0 and abs(candidate_rr - v5_rr) < 1e-12,
        "no_empty_or_repeated_or_invalid_or_length_outlier_accepted": not any(
            row["empty"] or row["repeated"] or row["invalid_characters"] or row["length_outlier"] for row in detail_rows if row["split"] == "pos" and not row["v5_rejected"]
        ),
        "batch1_runtime_increase_le_20pct_vs_v5_reported_total": runtime_ratio is not None and runtime_ratio <= 1.20,
    }
    accepted_detail_rows = [
        row for row in detail_rows if row["split"] == "pos" and not row["v5_rejected"]
    ]
    suspicious_accepted_rows = [
        row for row in accepted_detail_rows
        if row["empty"] or row["repeated"] or row["invalid_characters"] or row["length_outlier"]
    ]
    suspicious_counts = {
        "accepted_rows": len(accepted_detail_rows),
        "empty": sum(bool(row["empty"]) for row in accepted_detail_rows),
        "repeated": sum(bool(row["repeated"]) for row in accepted_detail_rows),
        "invalid_characters": sum(int(row["invalid_characters"]) > 0 for row in accepted_detail_rows),
        "length_outlier": sum(bool(row["length_outlier"]) for row in accepted_detail_rows),
        "union_rows": len(suspicious_accepted_rows),
        "sample_ids": [row["row_id"] for row in suspicious_accepted_rows],
    }
    decision = "GO_TO_V27B_CONDITIONAL_SEPARATE_SELECT" if all(quality_gates.values()) else "NO_GO_FIREREDASR2_KEEP_V5"
    latency = runtime.get("latency_seconds", {})
    inference_memory = runtime.get("inference_memory", {})
    gpu = runtime.get("gpu", {})
    matrix_path = output_root / "experiment_matrix.csv"
    matrix_fields = [
        "experiment_id",
        "protocol_id",
        "decision",
        "project_git_commit",
        "project_git_dirty",
        "candidate",
        "baseline_profile",
        "manifest_rows",
        "positive_rows",
        "negative_rows",
        "accepted_rows",
        "hard_rejected_rows",
        "ref_chars",
        "baseline_cer",
        "candidate_raw_cer",
        "candidate_accepted_cer",
        "candidate_full_cer",
        "baseline_rr",
        "candidate_rr",
        "negative_decision_mismatches",
        "helped_characters",
        "harmed_characters",
        "net_reduced_error_chars",
        "bootstrap_p_candidate_not_better",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "candidate_inference_seconds",
        "v5_reported_total_seconds",
        "candidate_to_v5_ratio",
        "candidate_rtf",
        "candidate_p50_seconds",
        "candidate_p95_seconds",
        "candidate_cuda_peak_allocated_mb",
        "candidate_cuda_peak_reserved_mb",
        "candidate_rss_mb",
        "candidate_model_load_seconds",
        "candidate_parameter_count",
        "raw_sha256",
        "neutral_manifest_sha256",
        "evaluation_key_sha256",
        "frozen_v5_replay_rows_sha256",
        "gate_external_pilot",
        "gate_cer",
        "gate_helped_harmed",
        "gate_bootstrap",
        "gate_rr",
        "gate_output_sanity",
        "gate_runtime",
    ]
    write_csv(
        matrix_path,
        [{
            "experiment_id": "v27a_fireredasr2_a_shadow",
            "protocol_id": "XH-202615-V27a-FireRedASR2-AED-A-shadow",
            "decision": decision,
            "project_git_commit": project_git.get("commit"),
            "project_git_dirty": project_git.get("dirty"),
            "candidate": "FireRedASR2-AED",
            "baseline_profile": "v5_post_block_frozen_v25a2_identity",
            "manifest_rows": len(row_ids),
            "positive_rows": len(positive_ids),
            "negative_rows": len(negative_ids),
            "accepted_rows": len(accepted_ids),
            "hard_rejected_rows": len(hard_ids),
            "ref_chars": full_compare["baseline"]["ref_chars"],
            "baseline_cer": baseline_full_cer,
            "candidate_raw_cer": metric(positive_ids, refs, raw_texts)["cer"],
            "candidate_accepted_cer": accepted_compare["candidate"]["cer"],
            "candidate_full_cer": candidate_full_cer,
            "baseline_rr": v5_rr,
            "candidate_rr": candidate_rr,
            "negative_decision_mismatches": len(negative_mismatches),
            "helped_characters": accepted_compare["helped_characters"],
            "harmed_characters": accepted_compare["harmed_characters"],
            "net_reduced_error_chars": full_compare["net_reduced_error_chars"],
            "bootstrap_p_candidate_not_better": bootstrap["p_candidate_not_better"],
            "bootstrap_ci_lower": bootstrap["delta_cer_ci95"][0],
            "bootstrap_ci_upper": bootstrap["delta_cer_ci95"][1],
            "candidate_inference_seconds": candidate_seconds,
            "v5_reported_total_seconds": v5_total_seconds,
            "candidate_to_v5_ratio": runtime_ratio,
            "candidate_rtf": runtime.get("rtf"),
            "candidate_p50_seconds": latency.get("p50"),
            "candidate_p95_seconds": latency.get("p95"),
            "candidate_cuda_peak_allocated_mb": inference_memory.get("cuda_peak_allocated_mb"),
            "candidate_cuda_peak_reserved_mb": inference_memory.get("cuda_peak_reserved_mb"),
            "candidate_rss_mb": inference_memory.get("rss_mb"),
            "candidate_model_load_seconds": runtime.get("model_load_seconds"),
            "candidate_parameter_count": model_info.get("parameter_count"),
            "raw_sha256": sha256_file(raw_path),
            "neutral_manifest_sha256": runtime.get("neutral_manifest_sha256"),
            "evaluation_key_sha256": sha256_file(key_path),
            "frozen_v5_replay_rows_sha256": frozen_v5_provenance["rows_sha256"],
            "gate_external_pilot": quality_gates["external_pilot_pass"],
            "gate_cer": quality_gates["full_cer_absolute_improvement_ge_0_015"],
            "gate_helped_harmed": quality_gates["helped_at_least_three_times_harmed"],
            "gate_bootstrap": quality_gates["paired_cluster_bootstrap_pass"],
            "gate_rr": quality_gates["negative_decisions_exactly_match"],
            "gate_output_sanity": quality_gates["no_empty_or_repeated_or_invalid_or_length_outlier_accepted"],
            "gate_runtime": quality_gates["batch1_runtime_increase_le_20pct_vs_v5_reported_total"],
        }],
        matrix_fields,
    )
    summary = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27a-FireRedASR2-AED-A-shadow",
        "status": "V27A_EVALUATED",
        "decision": decision,
        "created_at": utc_now(),
        "candidate": "FireRedASR2-AED",
        "baseline": {
            "profile": "v5_post_block",
            "positive_errors": full_compare["baseline"]["errors"],
            "positive_ref_chars": full_compare["baseline"]["ref_chars"],
            "positive_cer": baseline_full_cer,
            "accepted_rows": len(accepted_ids),
            "hard_rejected_rows": len(hard_ids),
            "negative_rows": len(negative_ids),
            "rr": v5_rr,
            "identity_replay_matching_rows": len(row_ids) - len(identity_mismatches),
            "identity_replay_mismatch_rows": len(identity_mismatches),
            "frozen_replay_rows": frozen_v5_provenance,
            "mutable_current_v5_csv": current_v5_csv,
            "current_csv_matches_frozen_receipt": current_csv_matches_frozen_receipt,
        },
        "candidate": {
            "raw_sha256": sha256_file(raw_path),
            "raw_receipt_sha256": sha256_file(raw_receipt_path),
            "raw_positive_cer": metric(positive_ids, refs, raw_texts)["cer"],
            "accepted": accepted_compare,
            "hard_rejected": hard_compare,
            "full_positive": full_compare,
            "postprocess_changed_accepted_rows": postprocess_changed,
            "output_sanity": suspicious_counts,
            "model_info": {
                "parameter_count": model_info.get("parameter_count"),
                "model_manifest_sha256": model_info.get("model_manifest_sha256"),
                "license": model_info.get("license"),
                "offline_load": model_info.get("offline_load"),
            },
        },
        "negative": {
            "rows": len(negative_rows),
            "v5_rr": v5_rr,
            "candidate_rr": candidate_rr,
            "decision_mismatches": len(negative_mismatches),
            "mismatch_ids": [row["row_id"] for row in negative_mismatches],
        },
        "bootstrap": bootstrap,
        "cluster": cluster_summary,
        "git": project_git,
        "runtime": {
            "candidate_inference_seconds": candidate_seconds,
            "v5_pos_duration_seconds": v5_pos_seconds,
            "v5_neg_duration_seconds": v5_neg_seconds,
            "v5_reported_total_seconds": v5_total_seconds,
            "candidate_to_v5_reported_ratio": runtime_ratio,
            "candidate_rtf": runtime.get("rtf"),
            "candidate_latency_seconds": latency,
            "candidate_load_memory": runtime.get("load_memory"),
            "candidate_inference_memory": inference_memory,
            "candidate_gpu": gpu,
            "candidate_model_load_seconds": runtime.get("model_load_seconds"),
            "candidate_parameter_count": model_info.get("parameter_count"),
            "comparison_note": "V5 duration includes speaker evidence/decision stages; FireRed raw shadow measures the replacement ASR pass. Ratio is a conservative audit signal, not a full L20 submission benchmark.",
            "candidate_runtime_report": str((raw_root / "runtime.json").resolve()),
            "candidate_model_info": str((raw_root / "model_info.json").resolve()),
        },
        "gates": quality_gates,
        "artifacts": {
            "rows_csv": str(detail_path.resolve()),
            "rows_csv_sha256": sha256_file(detail_path),
            "listen_csv": str(listen_path.resolve()),
            "listen_csv_sha256": sha256_file(listen_path),
            "negative_decisions_csv": str(negative_path.resolve()),
            "negative_decisions_csv_sha256": sha256_file(negative_path),
            "experiment_matrix": str(matrix_path.resolve()),
            "experiment_matrix_sha256": sha256_file(matrix_path),
            "frozen_v5_replay_rows": str(args.frozen_v5_replay_rows.resolve()),
            "frozen_v5_replay_rows_sha256": frozen_v5_provenance["rows_sha256"],
            "frozen_v5_replay_summary": str(args.frozen_v5_replay_summary.resolve()),
            "frozen_v5_replay_summary_sha256": frozen_v5_provenance["summary_sha256"],
            "external_evaluation": str(external_eval_path),
            "external_evaluation_sha256": sha256_file(external_eval_path),
            "evaluation_key": str(key_path),
            "evaluation_key_sha256": sha256_file(key_path),
            "cluster_assignments": str(args.cluster_assignments.resolve()),
            "cluster_assignments_sha256": sha256_file(args.cluster_assignments.resolve()),
            "lexicon": str(lexicon_path),
            "lexicon_sha256": sha256_file(lexicon_path),
            "entity_file": str(entity_path),
            "entity_file_sha256": sha256_file(entity_path),
        },
        "hard_boundary": {
            "decision_recomputed": False,
            "speaker_scores_read": False,
            "threshold_search": False,
            "post_block_changed": False,
            "negative_text_replaced": False,
            "dataset_a_labels_used_for_inference": False,
            "src_infer_modified": False,
            "run_final_modified": False,
            "formal_submission_json_modified": False,
            "frozen_v5_replay_used_for_metrics": True,
            "mutable_current_v5_csv_used_for_metrics": False,
            "identity_replay_reused_zero_mismatch_receipt": True,
        },
    }
    summary_path = output_root / "v27a_firered_evaluation.json"
    write_json(summary_path, summary)
    receipt = {
        "schema_version": 1,
        "protocol_id": summary["protocol_id"],
        "artifact_type": "v27a_firered_a_shadow_completion_receipt",
        "status": decision,
        "created_at": utc_now(),
        "summary": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "decision": decision,
        "gates": quality_gates,
        "baseline_cer": baseline_full_cer,
        "candidate_cer": candidate_full_cer,
        "baseline_rr": v5_rr,
        "candidate_rr": candidate_rr,
        "frozen_v5_replay_rows_sha256": frozen_v5_provenance["rows_sha256"],
        "frozen_v5_replay_summary_sha256": frozen_v5_provenance["summary_sha256"],
        "current_v5_csv_matches_frozen_receipt": current_csv_matches_frozen_receipt,
        "experiment_matrix": str(matrix_path),
        "experiment_matrix_sha256": sha256_file(matrix_path),
        "project_git_commit": project_git.get("commit"),
        "raw_sha256": sha256_file(raw_path),
        "dataset_a_inference_policy": "raw ASR only on frozen neutral manifest; labels/key opened only in this evaluator",
    }
    receipt_path = output_root / "v27a_firered_completion_receipt.json"
    write_json(receipt_path, receipt)
    receipt_sha256 = sha256_file(receipt_path)
    (output_root / "v27a_firered_completion_receipt.sha256").write_text(f"{receipt_sha256} *{receipt_path.name}\n", encoding="ascii")
    print(json.dumps({
        "decision": decision,
        "baseline_cer": baseline_full_cer,
        "candidate_cer": candidate_full_cer,
        "accepted_cer": accepted_compare["candidate"]["cer"],
        "raw_positive_cer": metric(positive_ids, refs, raw_texts)["cer"],
        "helped_characters": accepted_compare["helped_characters"],
        "harmed_characters": accepted_compare["harmed_characters"],
        "negative_decision_mismatches": len(negative_mismatches),
        "candidate_rr": candidate_rr,
        "runtime_ratio_vs_v5_reported_total": runtime_ratio,
        "receipt_sha256": receipt_sha256,
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
