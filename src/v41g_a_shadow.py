"""Run the externally frozen V41g primary presence head on Dataset A.

This isolated shadow runner consumes only the existing label-free V41c score
cache until all 1,838 text predictions are sealed.  Dataset A labels are read
only by the explicit ``evaluate`` stage.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from scipy.stats import binomtest

from . import v41e_aishell1_content_selected_tracker as v41e
from . import v41f_content_selected_rescue_a_shadow as v41f
from . import v41g_external_linear_acoustic_head as v41g
from .metrics import cer_counts, normalize_text


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v41g_a_shadow_protocol.json"
PROTOCOL_ID = "XH-202615-V41g-on-A-shadow-v1"
FORBIDDEN = {"split", "reference", "reference_text", "label", "cer", "condition", "target_present", "speaker_id"}


class V41gAShadowFailure(RuntimeError):
    pass


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return v41e.sha256_file(path)


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise V41gAShadowFailure(f"{label} hash drift: {actual} != {expected}: {path}")


def load_protocol(path: Path) -> dict[str, Any]:
    cfg = read_json(path.resolve())
    if cfg.get("protocol_id") != PROTOCOL_ID:
        raise V41gAShadowFailure("unexpected V41g-on-A protocol id")
    boundary, candidate = cfg["evidence_boundary"], cfg["candidate"]
    if int(boundary["candidate_count"]) != 1 or not bool(boundary["balanced_and_wide_operating_points_forbidden"]):
        raise V41gAShadowFailure("V41g-on-A must contain exactly one primary operating point")
    if bool(boundary["dataset_a_threshold_selection"]) or bool(candidate["threshold_mutable"]):
        raise V41gAShadowFailure("Dataset A threshold selection is forbidden")
    if candidate["operating_point"] != "primary_knee_5fa" or bool(candidate["dataset_a_model_selection"]):
        raise V41gAShadowFailure("only the frozen V41g primary point is permitted")
    return cfg


def output_root(cfg: dict[str, Any]) -> Path:
    root = resolve(cfg["output"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    return root


def protected_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    actual = {relative: sha256_file(resolve(relative)) for relative in cfg["protected_files"]}
    expected = {relative: str(value).upper() for relative, value in cfg["protected_files"].items()}
    if actual != expected:
        raise V41gAShadowFailure(f"protected file hash drift: {actual}")
    return actual


def receipt_base(cfg: dict[str, Any], protocol_path: Path) -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protected_files": protected_hashes(cfg),
        "formal_default_modified": False,
        "git": v41e.core.git_state(),
    }


def _score_receipt(cfg: dict[str, Any], backbone: str) -> tuple[dict[str, Any], list[Path]]:
    inputs = cfg["inputs"]
    receipt_path = resolve(inputs[f"{backbone}_score_receipt"])
    require_hash(receipt_path, inputs[f"{backbone}_score_receipt_sha256"], f"{backbone} score receipt")
    receipt = read_json(receipt_path)
    if receipt.get("status") != "COMPLETE" or int(receipt.get("rows", -1)) != int(inputs["expected_v5_rejected_rows"]):
        raise V41gAShadowFailure(f"invalid {backbone} score receipt")
    root = resolve(inputs[f"{backbone}_score_root"])
    paths = [Path(str(item["path"])) for item in receipt["shards"]]
    if any(path.parent.resolve() != root for path in paths):
        raise V41gAShadowFailure(f"{backbone} score shard root drift")
    for path, item in zip(paths, receipt["shards"], strict=True):
        require_hash(path, item["sha256"], f"{backbone} score shard")
    return receipt, paths


def verify(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    frozen = cfg["frozen_v41g"]
    for key, label in (
        ("protocol", "V41g protocol"),
        ("runner", "V41g runner"),
        ("freeze_receipt", "V41g freeze receipt"),
        ("model", "V41g model"),
        ("external_evaluation_receipt", "V41g external evaluation"),
        ("role_key_correction_receipt", "V41g role-key correction"),
    ):
        require_hash(resolve(frozen[key]), frozen[f"{key}_sha256"], label)
    freeze = read_json(resolve(frozen["freeze_receipt"]))
    external = read_json(resolve(frozen["external_evaluation_receipt"]))
    primary = next(row for row in freeze["operating_points"] if bool(row["primary"]))
    if freeze.get("status") != "V41G_HEAD_AND_THREE_OPERATING_POINTS_FROZEN_BEFORE_FRESH_TEST":
        raise V41gAShadowFailure("invalid V41g head freeze status")
    if primary["name"] != cfg["candidate"]["operating_point"]:
        raise V41gAShadowFailure("V41g primary point name drift")
    if abs(float(primary["oof_metrics"]["threshold"]) - float(cfg["candidate"]["threshold"])) > 1e-12:
        raise V41gAShadowFailure("V41g primary threshold drift")
    if external.get("status") != frozen["external_status"] or not bool(external.get("primary_diagnostic_gate_pass")):
        raise V41gAShadowFailure("V41g external evidence is not GO")
    inputs = cfg["inputs"]
    require_hash(resolve(inputs["full_neutral_candidates"]), inputs["full_neutral_candidates_sha256"], "A neutral candidates")
    require_hash(resolve(inputs["v5_neutral"]), inputs["v5_neutral_sha256"], "V5 neutral predictions")
    eres_receipt, eres_paths = _score_receipt(cfg, "eres")
    campp_receipt, campp_paths = _score_receipt(cfg, "campp")
    if [path.name for path in eres_paths] != [path.name for path in campp_paths]:
        raise V41gAShadowFailure("paired score shard names differ")
    return {
        "schema_version": 1,
        "artifact_type": "V41G_A_SHADOW_VERIFY_RECEIPT",
        "status": "READY_TO_SEAL_WITHOUT_A_LABEL_ACCESS",
        "candidate_count": 1,
        "operating_point": cfg["candidate"]["operating_point"],
        "threshold": cfg["candidate"]["threshold"],
        "score_rows": int(eres_receipt["rows"]),
        "score_shards": len(eres_paths),
        "paired_campp_rows": int(campp_receipt["rows"]),
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }


def _paired_scores(cfg: dict[str, Any]) -> Iterator[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]]:
    _, eres_paths = _score_receipt(cfg, "eres")
    _, campp_paths = _score_receipt(cfg, "campp")
    fields = (
        "wake_content_selected_track",
        "tracks_to_wake_tracks",
        "wake_content_similarity",
        "wake_content_margin",
    )
    for eres_path, campp_path in zip(eres_paths, campp_paths, strict=True):
        with np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            ids = eres["ids"].astype(str)
            if ids.tolist() != campp["ids"].astype(str).tolist():
                raise V41gAShadowFailure(f"paired score IDs differ: {eres_path.name}")
            for index, row_id in enumerate(ids):
                yield str(row_id), {field: eres[field][index] for field in fields}, {
                    field: campp[field][index] for field in fields
                }


def select_output(row: dict[str, Any], gate: bool) -> tuple[str, str, list[str]]:
    from src.v29_p1b6_v5_firered_joint import text_guard

    guarded = text_guard(str(row.get("firered_text") or ""), status=str(row.get("firered_status") or ""))
    safe, reasons = str(guarded["text"]), list(guarded["reasons"])
    if not bool(row["v5_rejected"]):
        return (safe, "firered_guarded_v5_accepted", reasons) if not reasons else (
            str(row.get("v5_text") or ""), "v5_fallback_guard_failure", reasons
        )
    if gate and not reasons:
        return safe, "v41g_primary_rescue_firered_guarded", reasons
    return "", "v5_reject_preserved" if not gate else "v5_reject_guard_failure", reasons


def seal(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41G_A_PREDICTION_SEAL_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    with v41e.core.writer_lock(root / cfg["output"]["writer_lock"], "v41g-a-shadow-seal"):
        if receipt_path.is_file():
            return read_json(receipt_path)
        verified = verify(protocol_path)
        model_path = resolve(cfg["frozen_v41g"]["model"])
        row_ids: list[str] = []
        features: list[np.ndarray] = []
        for row_id, eres, campp in _paired_scores(cfg):
            row_ids.append(row_id)
            features.append(v41g.feature_vector(eres, campp))
        matrix = np.stack(features).astype(np.float64)
        if matrix.shape != (int(cfg["inputs"]["expected_v5_rejected_rows"]), 71):
            raise V41gAShadowFailure(f"unexpected A feature matrix: {matrix.shape}")
        probabilities = v41g._predict_model(model_path, matrix)
        threshold = float(cfg["candidate"]["threshold"])
        gates = {
            row_id: {"probability": float(probability), "accepted": bool(probability >= threshold)}
            for row_id, probability in zip(row_ids, probabilities, strict=True)
        }
        candidates = read_jsonl(resolve(cfg["inputs"]["full_neutral_candidates"]))
        if len(candidates) != int(cfg["inputs"]["expected_rows"]):
            raise V41gAShadowFailure("A neutral candidate row count drift")
        rejected_ids = [str(row["row_id"]) for row in candidates if bool(row["v5_rejected"])]
        if rejected_ids != row_ids:
            raise V41gAShadowFailure("A rejected row/score coverage mismatch")
        predictions: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        official: list[dict[str, Any]] = []
        source_counts: Counter[str] = Counter()
        for row in candidates:
            row_id = str(row["row_id"])
            detail = gates.get(row_id)
            accepted = bool(detail and detail["accepted"])
            text, source, reasons = select_output(row, accepted)
            source_counts[source] += 1
            predictions.append({"row_id": row_id, "content": text})
            official.append({"id": row["original_id"], "content": text})
            trace.append(
                {
                    "row_id": row_id,
                    "v5_rejected": bool(row["v5_rejected"]),
                    "presence_accepted": accepted,
                    "presence_probability": None if detail is None else detail["probability"],
                    "threshold": threshold,
                    "operating_point": cfg["candidate"]["operating_point"],
                    "output_source": source,
                    "guard_reasons": reasons,
                }
            )
        forbidden_hits = sorted({key for row in [*predictions, *trace] for key in row if key in FORBIDDEN})
        if forbidden_hits:
            raise V41gAShadowFailure(f"forbidden sealed fields: {forbidden_hits}")
        prediction_path = root / "testA_predictions_v41g_sealed.jsonl"
        trace_path = root / "testA_decision_trace_v41g_sealed.jsonl"
        official_path = root / "testA_result_v41g_sealed.json"
        v41e.core.atomic_jsonl_new(prediction_path, predictions)
        v41e.core.atomic_jsonl_new(trace_path, trace)
        v41e.core.atomic_json_new(official_path, {"result": {"results": official, "final_cer": "", "duration": ""}})
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41G_A_PREDICTION_SEAL_RECEIPT",
            "status": "V41G_A_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
            "candidate_count": 1,
            "rows": len(predictions),
            "v5_rejected_rows": len(gates),
            "presence_accepted_rejected_rows": sum(value["accepted"] for value in gates.values()),
            "operating_point": cfg["candidate"]["operating_point"],
            "threshold": threshold,
            "source_counts": dict(source_counts),
            "forbidden_field_hits": forbidden_hits,
            "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
            "decision_trace": {"path": str(trace_path), "sha256": sha256_file(trace_path)},
            "official_result": {"path": str(official_path), "sha256": sha256_file(official_path)},
            "verified_external_status": cfg["frozen_v41g"]["external_status"],
            "verified_inputs_receipt": verified,
            "evaluation_key_read": False,
            "dataset_a_audio_access": "existing_label_free_score_cache_only",
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        v41e.core.atomic_json_new(receipt_path, receipt)
        return receipt


def evaluate(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41G_A_EVALUATION_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    with v41e.core.writer_lock(root / cfg["output"]["writer_lock"], "v41g-a-shadow-evaluate"):
        if receipt_path.is_file():
            return read_json(receipt_path)
        seal_path = root / "V41G_A_PREDICTION_SEAL_RECEIPT.json"
        if not seal_path.is_file():
            raise V41gAShadowFailure("V41g A predictions must be sealed before label join")
        sealed = read_json(seal_path)
        prediction_path = Path(str(sealed["prediction"]["path"]))
        trace_path = Path(str(sealed["decision_trace"]["path"]))
        require_hash(prediction_path, sealed["prediction"]["sha256"], "sealed V41g A predictions")
        require_hash(trace_path, sealed["decision_trace"]["sha256"], "sealed V41g A trace")
        evaluation = cfg["evaluation"]
        key_path = resolve(evaluation["evaluation_key"])
        cluster_path = resolve(evaluation["cluster_assignments"])
        require_hash(key_path, evaluation["evaluation_key_sha256"], "Dataset A evaluation key")
        require_hash(cluster_path, evaluation["cluster_assignments_sha256"], "Dataset A cluster assignments")
        predictions, trace = read_jsonl(prediction_path), read_jsonl(trace_path)
        key, v5 = read_jsonl(key_path), read_jsonl(resolve(cfg["inputs"]["v5_neutral"]))
        ids = [str(row["row_id"]) for row in predictions]
        if ids != [str(row["row_id"]) for row in key] or ids != [str(row["row_id"]) for row in v5]:
            raise V41gAShadowFailure("prediction/evaluation-key/V5 order mismatch")
        by_key = {str(row["row_id"]): row for row in key}
        by_prediction = {str(row["row_id"]): row for row in predictions}
        by_v5 = {str(row["row_id"]): row for row in v5}
        by_trace = {str(row["row_id"]): row for row in trace}
        positives = [row_id for row_id in ids if str(by_key[row_id]["split"]) == "pos"]
        negatives = [row_id for row_id in ids if str(by_key[row_id]["split"]) == "neg"]
        baseline: dict[str, dict[str, Any]] = {}
        candidate: dict[str, dict[str, Any]] = {}
        details: list[dict[str, Any]] = []
        for row_id in ids:
            base_text = str(by_v5[row_id].get("v5_text") or "")
            candidate_text = str(by_prediction[row_id].get("content") or "")
            base_errors = candidate_errors = characters = 0
            if row_id in positives:
                base_errors, characters = cer_counts(str(by_key[row_id]["reference_text"]), base_text)
                candidate_errors, candidate_characters = cer_counts(str(by_key[row_id]["reference_text"]), candidate_text)
                if candidate_characters != characters:
                    raise V41gAShadowFailure("reference denominator drift")
            baseline[row_id] = {"text": base_text, "errors": base_errors, "characters": characters}
            candidate[row_id] = {"text": candidate_text, "errors": candidate_errors, "characters": characters}
            details.append(
                {
                    "row_id": row_id,
                    "original_id": by_key[row_id]["original_id"],
                    "split": by_key[row_id]["split"],
                    "reference_text": str(by_key[row_id].get("reference_text") or "") if row_id in positives else "",
                    "v5_text": base_text,
                    "v41g_text": candidate_text,
                    "v5_errors": base_errors if row_id in positives else "",
                    "v41g_errors": candidate_errors if row_id in positives else "",
                    "error_delta_v41g_minus_v5": candidate_errors - base_errors if row_id in positives else "",
                    "helped": bool(row_id in positives and candidate_errors < base_errors),
                    "harmed": bool(row_id in positives and candidate_errors > base_errors),
                    "v5_rejected": bool(by_v5[row_id]["v5_rejected"]),
                    "presence_accepted": bool(by_trace[row_id]["presence_accepted"]),
                    "presence_probability": by_trace[row_id]["presence_probability"],
                    "output_source": by_trace[row_id]["output_source"],
                }
            )
        metrics = v41f._metrics(baseline, candidate, positives, negatives)
        clusters = {str(row["row_id"]): str(row["cluster_id"]) for row in read_jsonl(cluster_path)}
        if set(clusters) != set(ids):
            raise V41gAShadowFailure("cluster assignments do not cover exact A rows")
        grouped: defaultdict[str, list[str]] = defaultdict(list)
        for row_id in ids:
            grouped[clusters[row_id]].append(row_id)
        rng = random.Random(int(evaluation["bootstrap_seed"]))
        group_ids = sorted(grouped)
        positive_set, negative_set = set(positives), set(negatives)
        cer_delta: list[float] = []
        rr_delta: list[float] = []
        quality_delta: list[float] = []
        for _ in range(int(evaluation["bootstrap_replicates"])):
            sampled = [row_id for group in (rng.choice(group_ids) for _ in group_ids) for row_id in grouped[group]]
            sampled_pos = [row_id for row_id in sampled if row_id in positive_set]
            sampled_neg = [row_id for row_id in sampled if row_id in negative_set]
            if not sampled_pos or not sampled_neg:
                continue
            denominator = sum(int(candidate[row_id]["characters"]) for row_id in sampled_pos)
            base_cer = sum(int(baseline[row_id]["errors"]) for row_id in sampled_pos) / denominator
            cand_cer = sum(int(candidate[row_id]["errors"]) for row_id in sampled_pos) / denominator
            base_rr = float(np.mean([not bool(normalize_text(str(baseline[row_id]["text"]))) for row_id in sampled_neg]))
            cand_rr = float(np.mean([not bool(normalize_text(str(candidate[row_id]["text"]))) for row_id in sampled_neg]))
            cer_delta.append(cand_cer - base_cer)
            rr_delta.append(cand_rr - base_rr)
            quality_delta.append(0.5 * (base_cer - cand_cer + cand_rr - base_rr))
        bootstrap = {
            "seed": int(evaluation["bootstrap_seed"]),
            "requested_replicates": int(evaluation["bootstrap_replicates"]),
            "clusters": len(group_ids),
            "cer_delta_candidate_minus_v5": v41f._bootstrap_summary(cer_delta, False),
            "rr_delta_candidate_minus_v5": v41f._bootstrap_summary(rr_delta, True),
            "quality_delta_candidate_minus_v5": v41f._bootstrap_summary(quality_delta, True),
        }
        positive_better = sum(candidate[row_id]["errors"] < baseline[row_id]["errors"] for row_id in positives)
        positive_worse = sum(candidate[row_id]["errors"] > baseline[row_id]["errors"] for row_id in positives)
        negative_v5_only = sum(
            not bool(normalize_text(str(baseline[row_id]["text"]))) and bool(normalize_text(str(candidate[row_id]["text"])))
            for row_id in negatives
        )
        negative_candidate_only = sum(
            bool(normalize_text(str(baseline[row_id]["text"]))) and not bool(normalize_text(str(candidate[row_id]["text"])))
            for row_id in negatives
        )
        mcnemar = {
            "positive_error_better_rows": positive_better,
            "positive_error_worse_rows": positive_worse,
            "positive_two_sided_sign_test_p": float(binomtest(positive_better, positive_better + positive_worse, 0.5).pvalue),
            "negative_v5_only_correct": negative_v5_only,
            "negative_v41g_only_correct": negative_candidate_only,
            "negative_exact_mcnemar_p": float(binomtest(negative_v5_only, negative_v5_only + negative_candidate_only, 0.5).pvalue)
            if negative_v5_only + negative_candidate_only
            else 1.0,
        }
        new_false_accepts = int(metrics["false_accepts"] - metrics["baseline_false_accepts"])
        error_reduction = int(metrics["baseline_errors"] - metrics["errors"])
        ratio = None if new_false_accepts <= 0 else error_reduction / new_false_accepts
        quality_boot = bootstrap["quality_delta_candidate_minus_v5"]
        gates = {
            "cer_improvement_ge_0_03": metrics["baseline_cer"] - metrics["cer"] >= float(evaluation["minimum_cer_absolute_improvement"]),
            "rr_ge_0_92": metrics["rr"] >= float(evaluation["minimum_rr"]),
            "quality_ci_positive": quality_boot["ci95"][0] > 0.0,
            "quality_p_lt_0_05": quality_boot["p_not_better"] < 0.05,
            "false_accept_cost_gate": new_false_accepts <= 0 or float(ratio or 0.0) >= float(evaluation["minimum_error_reduction_per_new_false_accept"]),
        }
        decision = "V41G_A_SHADOW_GO" if all(gates.values()) else "V41G_A_SHADOW_NO_GO"
        detail_path = root / "v41g_a_evaluation_rows.csv"
        with detail_path.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41G_A_SHADOW_EVALUATION_RECEIPT",
            "status": decision,
            "candidate_count": 1,
            "labels_joined_only_after_prediction_seal": True,
            "dataset_a_label_access": 1,
            "metrics": {"v5": {key: value for key, value in metrics.items() if key.startswith("baseline_")}, "v41g": metrics},
            "cer_absolute_improvement": metrics["baseline_cer"] - metrics["cer"],
            "rr_delta": metrics["rr"] - metrics["baseline_rr"],
            "quality_equal_delta": metrics["quality_equal"] - metrics["baseline_quality_equal"],
            "new_false_accepts": new_false_accepts,
            "net_cer_error_reduction": error_reduction,
            "error_reduction_per_new_false_accept": ratio,
            "paired_cluster_bootstrap": bootstrap,
            "mcnemar_and_sign_tests": mcnemar,
            "gates": gates,
            "helped_rows": [row["row_id"] for row in details if row["helped"]],
            "harmed_rows": [row["row_id"] for row in details if row["harmed"]],
            "sealed_prediction": sealed["prediction"],
            "sealed_decision_trace": sealed["decision_trace"],
            "evaluation_key": {"path": str(key_path), "sha256": sha256_file(key_path)},
            "cluster_assignments": {"path": str(cluster_path), "sha256": sha256_file(cluster_path)},
            "detail_rows": {"path": str(detail_path), "sha256": sha256_file(detail_path), "rows": len(details)},
            **receipt_base(cfg, protocol_path),
        }
        v41e.core.atomic_json_new(receipt_path, receipt)
        v41e.core.atomic_json_new(root / ("V41G_A_SHADOW_GO.json" if all(gates.values()) else "V41G_A_SHADOW_NO_GO.json"), receipt)
        matrix_path = root / cfg["output"]["experiment_matrix"]
        with matrix_path.open("x", encoding="utf-8-sig", newline="") as handle:
            row = {
                "created_at": v41e.core.utc_now(),
                "git_commit": receipt["git"]["commit"],
                "data_split": "Dataset A after prediction seal",
                "candidate": cfg["candidate"]["name"],
                "operating_point": cfg["candidate"]["operating_point"],
                "threshold": cfg["candidate"]["threshold"],
                "cer": metrics["cer"],
                "rr": metrics["rr"],
                "quality_equal": metrics["quality_equal"],
                "false_accepts": metrics["false_accepts"],
                "bootstrap": json.dumps(bootstrap, ensure_ascii=False, separators=(",", ":")),
                "decision": decision,
            }
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return receipt


def run_all(protocol_path: Path) -> dict[str, Any]:
    seal(protocol_path)
    return evaluate(protocol_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("stage", choices=["verify", "seal", "evaluate", "run-all"])
    args = parser.parse_args()
    result = {"verify": verify, "seal": seal, "evaluate": evaluate, "run-all": run_all}[args.stage](args.protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
