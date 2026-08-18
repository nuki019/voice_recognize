"""V41g: externally trained linear acoustic presence head with a fresh test.

The head consumes only statistics derived from the wake-text-selected separated
enrollment track.  Dataset A, raw-wake speaker scores, Qwen features and
reference-text features are forbidden.  The three operating points are fixed
from speaker-grouped out-of-fold predictions on the already exposed V41e
calibration split, then sealed together on 48 previously unused AISHELL-1
speakers before the fresh-test role key is joined.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import v41b_chinese_enrollment_tracker as core
from . import v41e_aishell1_content_selected_tracker as v41e


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v41g_external_linear_acoustic_head.json"
PROTOCOL_ID = "XH-202615-V41g-external-linear-acoustic-head-v1"
NEGATIVE_CONDITIONS = ("target_absent", "wrong_enrollment")
FORBIDDEN_SEAL_FIELDS = {
    "condition",
    "target_present",
    "split",
    "speaker_id",
    "enrollment_speaker_id",
    "command_speaker_id",
    "command_text",
    "reference",
    "reference_text",
    "label",
    "cer",
    "pos",
    "neg",
}


class V41gFailure(RuntimeError):
    pass


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return core.sha256_file(path)


def _verify(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise V41gFailure(f"SHA256 drift: {path}: {actual} != {expected}")


def _primary_name(cfg: dict[str, Any]) -> str:
    values = [str(row["name"]) for row in cfg["linear_head"]["operating_points"] if bool(row["primary"])]
    if len(values) != 1:
        raise V41gFailure("exactly one primary operating point is required")
    return values[0]


def load_protocol(path: Path, *, verify_inputs: bool = True) -> dict[str, Any]:
    cfg = read_json(path.resolve())
    if cfg.get("protocol_id") != PROTOCOL_ID:
        raise V41gFailure("unexpected V41g protocol id")
    boundary = cfg["evidence_boundary"]
    for key in ("dataset_a_audio_access", "dataset_a_label_access"):
        if int(boundary[key]) != 0:
            raise V41gFailure(f"V41g evidence boundary drift: {key}")
    if bool(boundary["dataset_a_threshold_selection"]) or bool(boundary["old_v41e_test_used_for_selection"]):
        raise V41gFailure("V41g selection data boundary drift")
    head = cfg["linear_head"]
    if int(head["feature_count"]) != 71:
        raise V41gFailure("V41g feature-count drift")
    if not bool(head["raw_wake_scores_forbidden"]) or not bool(head["qwen_features_forbidden"]):
        raise V41gFailure("V41g forbidden feature contract drift")
    estimator = head["estimator"]
    expected_estimator = {
        "scaler": "StandardScaler",
        "classifier": "LogisticRegression",
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 3000,
        "random_state": 20260825,
    }
    if estimator != expected_estimator:
        raise V41gFailure("V41g estimator drift")
    points = list(head["operating_points"])
    if [int(row["false_accept_budget_of_1200"]) for row in points] != [5, 8, 10]:
        raise V41gFailure("V41g pre-registered operating-point drift")
    _primary_name(cfg)
    if sum(map(int, cfg["fresh_test"]["conditions"].values())) != int(cfg["fresh_test"]["rows"]):
        raise V41gFailure("fresh-test condition contract drift")
    if int(cfg["fresh_test"]["speakers"]) != 48:
        raise V41gFailure("fresh-test speaker-count drift")
    if verify_inputs:
        base = cfg["base_v41e"]
        for key in (
            "protocol",
            "source_receipt",
            "speaker_split",
            "prepare_receipt",
            "calibration_manifest",
            "eres_score_receipt",
            "campp_score_receipt",
        ):
            path_key = "protocol_path" if key == "protocol" else key
            _verify(resolve(base[path_key]), str(base[f"{key}_sha256"]))
        for relative, expected in cfg["protected_files"].items():
            _verify(resolve(relative), str(expected))
        v41e.load_protocol(resolve(base["protocol_path"]), verify_inputs=True)
    return cfg


def output_root(cfg: dict[str, Any]) -> Path:
    path = resolve(cfg["fresh_test"]["output_root"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _split_path(cfg: dict[str, Any]) -> Path:
    return output_root(cfg) / str(cfg["fresh_test"]["speaker_split_file"])


def _runtime_protocol(protocol_path: Path, *, verify_inputs: bool = True) -> dict[str, Any]:
    cfg = load_protocol(protocol_path, verify_inputs=verify_inputs)
    base = v41e.load_protocol(resolve(cfg["base_v41e"]["protocol_path"]), verify_inputs=verify_inputs)
    runtime = copy.deepcopy(base)
    fresh = cfg["fresh_test"]
    runtime["protocol_id"] = PROTOCOL_ID
    runtime["evidence_boundary"] = {
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
    }
    # v41e._materialize_with_pool adds one for the virgin-test seed.
    runtime["speaker_split"]["seed"] = int(fresh["materialization_seed"]) - 1
    runtime["speaker_split"]["dev_speakers"] = 0
    runtime["speaker_split"]["test_speakers"] = int(fresh["speakers"])
    runtime["speaker_split"]["dev_force_include"] = []
    runtime["splits"]["virgin_test"] = {
        "rows": int(fresh["rows"]),
        "conditions": copy.deepcopy(fresh["conditions"]),
    }
    runtime["output"].update(
        {
            "root": str(output_root(cfg)),
            "virgin_neutral_manifest": str(fresh["neutral_manifest"]),
            "virgin_wakes": str(fresh["wake_manifest"]),
            "virgin_role_key": str(fresh["role_key"]),
            "prepare_receipt": str(fresh["prepare_receipt"]),
            "writer_lock": str(fresh["writer_lock"]),
            # Core stages have a compact schema; V41g writes the detailed matrix separately.
            "experiment_matrix": "core_stage_matrix.csv",
        }
    )
    split_path = _split_path(cfg)
    if split_path.is_file():
        split = read_json(split_path)
        runtime["virgin_test"] = {
            "seed": int(fresh["materialization_seed"]),
            "speakers": list(map(str, split["fresh_test_speakers"])),
            "rows": int(fresh["rows"]),
            "conditions": copy.deepcopy(fresh["conditions"]),
            "wake_files_per_speaker": int(runtime["materialization"]["wake_files_per_speaker"]),
            "sir_db_cycle": list(runtime["materialization"]["sir_db_cycle"]),
            "overlap_fraction_cycle": list(runtime["materialization"]["overlap_fraction_cycle"]),
            "source_file_reuse_max": int(runtime["materialization"]["source_file_reuse_max"]),
        }
    else:
        runtime.pop("virgin_test", None)
    return runtime


@contextmanager
def core_v41g_context(protocol_path: Path) -> Iterator[None]:
    old_id = core.PROTOCOL_ID
    old_loader = core.load_protocol
    core.PROTOCOL_ID = PROTOCOL_ID
    core.load_protocol = lambda path, verify_inputs=True: _runtime_protocol(
        Path(path), verify_inputs=verify_inputs
    )
    try:
        yield
    finally:
        core.PROTOCOL_ID = old_id
        core.load_protocol = old_loader


def feature_names(score_thresholds: Iterable[float] = (0.3, 0.35, 0.4, 0.45, 0.5)) -> list[str]:
    names: list[str] = []
    for family in ("eres_selected", "campp_selected", "joint_min"):
        names.extend(
            [
                f"{family}_flat_max",
                f"{family}_flat_top2_mean",
                f"{family}_flat_top3_mean",
                f"{family}_flat_mean",
                f"{family}_flat_min",
            ]
        )
        names.extend(f"{family}_window_max_rank_{rank}" for rank in range(3))
        names.extend(f"{family}_window_min_rank_{rank}" for rank in range(3))
        for threshold in score_thresholds:
            suffix = str(threshold).replace(".", "p")
            names.extend((f"{family}_hit_fraction_ge_{suffix}", f"{family}_consecutive_window_ge_{suffix}"))
    for backbone in ("eres", "campp"):
        names.extend(
            (
                f"{backbone}_wake_selected_content_similarity",
                f"{backbone}_wake_other_content_similarity",
                f"{backbone}_wake_content_similarity_margin",
                f"{backbone}_wake_reported_content_margin",
            )
        )
    return names


def feature_vector(
    eres: dict[str, np.ndarray],
    campp: dict[str, np.ndarray],
    score_thresholds: Iterable[float] = (0.3, 0.35, 0.4, 0.45, 0.5),
) -> np.ndarray:
    selected = int(eres["wake_content_selected_track"])
    if selected != int(campp["wake_content_selected_track"]):
        raise V41gFailure("content-selected wake track differs across backbones")
    if selected not in (0, 1):
        raise V41gFailure("invalid content-selected wake track")
    eres_scores = np.asarray(eres["tracks_to_wake_tracks"], dtype=np.float64)[..., selected]
    campp_scores = np.asarray(campp["tracks_to_wake_tracks"], dtype=np.float64)[..., selected]
    if eres_scores.shape != (3, 2) or campp_scores.shape != (3, 2):
        raise V41gFailure("unexpected selected-track score shape")
    values: list[float] = []
    for array in (eres_scores, campp_scores, np.minimum(eres_scores, campp_scores)):
        flat = np.sort(array.ravel())[::-1]
        window_max = np.sort(array.max(axis=1))[::-1]
        window_min = np.sort(array.min(axis=1))[::-1]
        values.extend(
            (
                float(flat[0]),
                float(flat[:2].mean()),
                float(flat[:3].mean()),
                float(flat.mean()),
                float(flat[-1]),
                *map(float, window_max),
                *map(float, window_min),
            )
        )
        for threshold in score_thresholds:
            hits = array >= float(threshold)
            windows = hits.any(axis=1)
            values.extend(
                (
                    float(hits.sum() / hits.size),
                    float(np.any(windows[:-1] & windows[1:])),
                )
            )
    for payload in (eres, campp):
        similarity = np.asarray(payload["wake_content_similarity"], dtype=np.float64)
        if similarity.shape != (2,):
            raise V41gFailure("unexpected wake-content similarity shape")
        values.extend(
            (
                float(similarity[selected]),
                float(similarity[1 - selected]),
                float(similarity[selected] - similarity[1 - selected]),
                float(payload["wake_content_margin"]),
            )
        )
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (71,) or not np.isfinite(result).all():
        raise V41gFailure(f"invalid V41g feature vector: {result.shape}")
    return result


def _extract_features(
    score_cfg: dict[str, Any], split: str, expected_ids: list[str]
) -> tuple[np.ndarray, list[str]]:
    row_ids: list[str] = []
    features: list[np.ndarray] = []
    for row_id, eres, campp in v41e._paired_score_rows(score_cfg, split):
        row_ids.append(str(row_id))
        features.append(feature_vector(eres, campp))
    if row_ids != expected_ids:
        raise V41gFailure(f"{split} score/manifest order mismatch")
    matrix = np.stack(features).astype(np.float64)
    if matrix.shape != (len(expected_ids), 71):
        raise V41gFailure(f"unexpected feature matrix shape: {matrix.shape}")
    return matrix, row_ids


def _make_estimator(cfg: dict[str, Any]) -> Pipeline:
    values = cfg["linear_head"]["estimator"]
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=float(values["C"]),
                    max_iter=int(values["max_iter"]),
                    class_weight=str(values["class_weight"]),
                    random_state=int(values["random_state"]),
                ),
            ),
        ]
    )


def _point_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    conditions: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    accepted = probabilities >= float(threshold)
    negative = labels == 0
    positive = labels == 1
    false_accepts = int((accepted & negative).sum())
    by_condition = {
        condition: int((accepted & (conditions == condition)).sum()) for condition in NEGATIVE_CONDITIONS
    }
    return {
        "threshold": float(threshold),
        "target_recall": float(accepted[positive].mean()),
        "true_accepts": int((accepted & positive).sum()),
        "target_present": int(positive.sum()),
        "false_accepts": false_accepts,
        "target_absent": int(negative.sum()),
        "fpr": float(false_accepts / max(1, negative.sum())),
        "fpr_cp_upper_95_one_sided": float(core._cp_upper(false_accepts, int(negative.sum()))),
        "negative_false_accepts_by_condition": by_condition,
    }


def select_operating_point(
    probabilities: np.ndarray,
    labels: np.ndarray,
    conditions: np.ndarray,
    false_accept_budget: int,
    per_condition_max: int,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for threshold in sorted(set(map(float, probabilities))):
        metrics = _point_metrics(probabilities, labels, conditions, threshold)
        if int(metrics["false_accepts"]) > int(false_accept_budget):
            continue
        if max(metrics["negative_false_accepts_by_condition"].values()) > int(per_condition_max):
            continue
        candidates.append(metrics)
    if not candidates:
        raise V41gFailure(f"no OOF operating point satisfies false-accept budget {false_accept_budget}")
    # A lower threshold is deliberately preferred on a recall tie: the user
    # requested that the new gate not silently collapse back to a hard gate.
    return max(candidates, key=lambda row: (float(row["target_recall"]), -float(row["threshold"])))


def _git_state() -> dict[str, Any]:
    return core.git_state()


DETAILED_MATRIX_FIELDS = [
    "created_at",
    "stage",
    "commit",
    "dirty",
    "seed",
    "data_split",
    "rows",
    "speakers",
    "features",
    "threshold_or_regularization",
    "model_hash",
    "cer",
    "rr",
    "target_recall",
    "fpr",
    "statistical_test",
    "elapsed_seconds",
    "peak_vram_mb",
    "peak_rss_mb",
    "decision",
]


def _append_detailed_matrix(cfg: dict[str, Any], row: dict[str, Any]) -> None:
    path = output_root(cfg) / str(cfg["fresh_test"]["experiment_matrix"])
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    values = {key: row.get(key, "NA") for key in DETAILED_MATRIX_FIELDS}
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAILED_MATRIX_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(values)


def _atomic_model(path: Path, model: Pipeline, names: list[str]) -> None:
    if path.exists():
        raise FileExistsError(path)
    scaler: StandardScaler = model.named_steps["scaler"]
    classifier: LogisticRegression = model.named_steps["classifier"]
    core.atomic_npz_new(
        path,
        feature_names=np.asarray(names),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        classifier_coef=np.asarray(classifier.coef_, dtype=np.float64),
        classifier_intercept=np.asarray(classifier.intercept_, dtype=np.float64),
        classifier_classes=np.asarray(classifier.classes_, dtype=np.int64),
    )


def _predict_model(path: Path, features: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        names = payload["feature_names"].astype(str).tolist()
        if names != feature_names():
            raise V41gFailure("serialized V41g feature-name drift")
        mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
        scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
        coef = np.asarray(payload["classifier_coef"], dtype=np.float64)
        intercept = np.asarray(payload["classifier_intercept"], dtype=np.float64)
        classes = np.asarray(payload["classifier_classes"], dtype=np.int64)
    if classes.tolist() != [0, 1] or coef.shape != (1, features.shape[1]) or intercept.shape != (1,):
        raise V41gFailure("serialized V41g classifier contract drift")
    standardized = (features - mean) / scale
    logits = standardized @ coef[0] + intercept[0]
    probabilities = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_values = np.exp(logits[~positive])
    probabilities[~positive] = exp_values / (1.0 + exp_values)
    return probabilities


def freeze_linear_head(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    fresh = cfg["fresh_test"]
    model_path = root / str(fresh["model_file"])
    receipt_path = root / str(fresh["freeze_receipt"])
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        _verify(model_path, receipt["model"]["sha256"])
        return receipt
    if model_path.exists():
        raise V41gFailure("unreceipted V41g model exists")
    started = time.perf_counter()
    base_cfg = v41e.load_protocol(resolve(cfg["base_v41e"]["protocol_path"]))
    roles = read_jsonl(resolve(cfg["base_v41e"]["calibration_manifest"]))
    expected = int(cfg["base_v41e"]["expected_calibration_rows"])
    if len(roles) != expected:
        raise V41gFailure("V41e calibration row-count drift")
    row_ids = [str(row["row_id"]) for row in roles]
    features, _ = _extract_features(base_cfg, "calibration", row_ids)
    labels = np.asarray([bool(row["target_present"]) for row in roles], dtype=np.int64)
    groups = np.asarray([str(row["enrollment_speaker_id"]) for row in roles])
    conditions = np.asarray([str(row["condition"]) for row in roles])
    if len(set(groups)) != int(cfg["base_v41e"]["expected_calibration_speakers"]):
        raise V41gFailure("V41e calibration speaker-count drift")
    oof = np.zeros(len(labels), dtype=np.float64)
    folds = GroupKFold(n_splits=int(cfg["linear_head"]["cross_validation"]["folds"]))
    fold_assignments = np.full(len(labels), -1, dtype=np.int8)
    for fold, (train, validation) in enumerate(folds.split(features, labels, groups)):
        model = _make_estimator(cfg)
        model.fit(features[train], labels[train])
        oof[validation] = model.predict_proba(features[validation])[:, 1]
        fold_assignments[validation] = fold
    if (fold_assignments < 0).any():
        raise V41gFailure("incomplete V41g OOF predictions")
    operating_points: list[dict[str, Any]] = []
    for definition in cfg["linear_head"]["operating_points"]:
        metrics = select_operating_point(
            oof,
            labels,
            conditions,
            int(definition["false_accept_budget_of_1200"]),
            int(definition["per_negative_condition_false_accepts_max"]),
        )
        operating_points.append({**definition, "oof_metrics": metrics})
    final_model = _make_estimator(cfg)
    final_model.fit(features, labels)
    _atomic_model(model_path, final_model, feature_names())
    oof_path = root / "models" / "v41g_dev_oof_predictions.jsonl"
    core.atomic_jsonl_new(
        oof_path,
        (
            {
                "row_id": row_id,
                "fold": int(fold),
                "target_present": bool(label),
                "condition": str(condition),
                "enrollment_speaker_id": str(group),
                "oof_probability": float(probability),
            }
            for row_id, fold, label, condition, group, probability in zip(
                row_ids, fold_assignments, labels, conditions, groups, oof, strict=True
            )
        ),
    )
    elapsed = time.perf_counter() - started
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41G_LINEAR_HEAD_FREEZE_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "V41G_HEAD_AND_THREE_OPERATING_POINTS_FROZEN_BEFORE_FRESH_TEST",
        "created_at": core.utc_now(),
        "training": {
            "dataset": "V41e external AISHELL-1 calibration only",
            "rows": len(roles),
            "speakers": len(set(groups)),
            "speaker_grouped_oof_folds": int(cfg["linear_head"]["cross_validation"]["folds"]),
            "feature_version": cfg["linear_head"]["feature_version"],
            "feature_count": features.shape[1],
            "estimator": cfg["linear_head"]["estimator"],
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "old_v41e_test_used_for_selection": False,
        },
        "operating_points": operating_points,
        "primary_operating_point": _primary_name(cfg),
        "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
        "oof_predictions": {"path": str(oof_path), "sha256": sha256_file(oof_path)},
        "elapsed_seconds": elapsed,
        "base_artifacts": {
            key: {
                "path": str(resolve(cfg["base_v41e"][key])),
                "sha256": cfg["base_v41e"][
                    "protocol_sha256" if key == "protocol_path" else f"{key}_sha256"
                ],
            }
            for key in (
                "protocol_path",
                "source_receipt",
                "speaker_split",
                "prepare_receipt",
                "calibration_manifest",
                "eres_score_receipt",
                "campp_score_receipt",
            )
        },
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protected_files": {relative: sha256_file(resolve(relative)) for relative in cfg["protected_files"]},
        "formal_default_modified": False,
        "git": _git_state(),
    }
    core.atomic_json_new(receipt_path, receipt)
    state = receipt["git"]
    _append_detailed_matrix(
        cfg,
        {
            "created_at": receipt["created_at"],
            "stage": "freeze_external_group_oof_linear_head",
            "commit": state["commit"],
            "dirty": state["dirty"],
            "seed": cfg["linear_head"]["estimator"]["random_state"],
            "data_split": "V41e_AISHELL1_external_calibration",
            "rows": len(roles),
            "speakers": len(set(groups)),
            "features": cfg["linear_head"]["feature_version"],
            "threshold_or_regularization": json.dumps(
                {row["name"]: row["oof_metrics"]["threshold"] for row in operating_points}, sort_keys=True
            ),
            "model_hash": receipt["model"]["sha256"],
            "target_recall": next(
                row["oof_metrics"]["target_recall"] for row in operating_points if row["primary"]
            ),
            "fpr": next(row["oof_metrics"]["fpr"] for row in operating_points if row["primary"]),
            "statistical_test": "speaker-grouped 5-fold OOF; CP95 reported in receipt",
            "elapsed_seconds": elapsed,
            "decision": receipt["status"],
        },
    )
    return receipt


def _select_fresh_speakers(cfg: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    old = read_json(resolve(cfg["base_v41e"]["speaker_split"]))
    excluded = set(map(str, old["dev_speakers"])) | set(map(str, old["test_speakers"]))
    source = runtime["source"]
    train_root = resolve(source["extract_root"]) / str(source["audio_relative_root"])
    gender = v41e._speaker_gender(runtime)
    minimum = int(source["minimum_eligible_files_per_speaker"])
    available = {
        path.name
        for path in train_root.glob("S[0-9][0-9][0-9][0-9]")
        if path.is_dir() and path.name in gender and sum(1 for _ in path.glob("*.wav")) >= minimum
    }
    remaining = available - excluded
    seed = int(cfg["fresh_test"]["selection_seed"])
    quotas = {key: int(value) for key, value in cfg["fresh_test"]["gender_balance"].items()}
    selected: list[str] = []
    for sex in ("M", "F"):
        ordered = sorted(
            (speaker for speaker in remaining if gender[speaker] == sex),
            key=lambda speaker: core.stable_int(seed, sex, speaker),
        )
        if len(ordered) < quotas[sex]:
            raise V41gFailure(f"insufficient unused AISHELL-1 {sex} speakers")
        selected.extend(ordered[: quotas[sex]])
    if len(selected) != int(cfg["fresh_test"]["speakers"]) or set(selected) & excluded:
        raise V41gFailure("fresh speaker selection overlap/cardinality failure")
    return {
        "schema_version": 1,
        "artifact_type": "V41G_FRESH_SPEAKER_SPLIT",
        "protocol_id": PROTOCOL_ID,
        "selection_seed": seed,
        "selection": cfg["fresh_test"]["selection"],
        "eligible_train_speakers": len(available),
        "excluded_v41e_speakers": sorted(excluded),
        "excluded_v41e_speaker_count": len(excluded),
        "remaining_eligible_speakers": len(remaining),
        "fresh_test_speakers": sorted(selected),
        "fresh_test_gender": {sex: sum(gender[speaker] == sex for speaker in selected) for sex in ("M", "F")},
        "intersection_with_v41e": sorted(set(selected) & excluded),
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
    }


def prepare_fresh_test(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    fresh = cfg["fresh_test"]
    receipt_path = root / str(fresh["prepare_receipt"])
    if receipt_path.is_file():
        return read_json(receipt_path)
    with core.writer_lock(root / str(fresh["writer_lock"]), "v41g-prepare-fresh-test"):
        runtime = _runtime_protocol(protocol_path)
        split = _select_fresh_speakers(cfg, runtime)
        split_path = _split_path(cfg)
        core.atomic_json_new(split_path, split)
        runtime = _runtime_protocol(protocol_path)
        speakers = list(map(str, split["fresh_test_speakers"]))
        pool = v41e._source_pool(runtime, speakers)
        with core_v41g_context(protocol_path):
            neutral, roles, wakes, provenance = v41e._materialize_with_pool(
                runtime, speakers, pool, "virgin_test", root
            )
        neutral_path = root / str(fresh["neutral_manifest"])
        wakes_path = root / str(fresh["wake_manifest"])
        role_path = root / str(fresh["role_key"])
        hits = sorted({key for row in neutral for key in row if key in FORBIDDEN_SEAL_FIELDS})
        if hits:
            raise V41gFailure(f"fresh neutral manifest has forbidden fields: {hits}")
        core.atomic_jsonl_new(neutral_path, neutral)
        core.atomic_jsonl_new(wakes_path, wakes)
        core.atomic_jsonl_new(role_path, roles)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41G_PREPARE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "V41G_FRESH_TEST_MATERIALIZED_SPEAKER_AND_FILE_DISJOINT",
            "created_at": core.utc_now(),
            "speaker_split": {"path": str(split_path), "sha256": sha256_file(split_path), **split},
            "fresh_test": {
                "rows": len(neutral),
                "role_rows": len(roles),
                "wakes": len(wakes),
                "neutral_forbidden_field_hits": hits,
                **provenance,
            },
            "artifacts": {
                "neutral_manifest": {"path": str(neutral_path), "sha256": sha256_file(neutral_path)},
                "wake_manifest": {"path": str(wakes_path), "sha256": sha256_file(wakes_path)},
                "role_key": {"path": str(role_path), "sha256": sha256_file(role_path)},
            },
            "role_key_joins": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "old_v41e_test_audio_access": 0,
            "formal_default_modified": False,
            "protocol_sha256": sha256_file(protocol_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "git": _git_state(),
        }
        core.atomic_json_new(receipt_path, receipt)
        return receipt


def run_fresh_inference(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    if not (root / str(cfg["fresh_test"]["prepare_receipt"])).is_file():
        raise V41gFailure("V41g prepare receipt missing")
    with core_v41g_context(protocol_path):
        core.separate(protocol_path, "virgin_test", "wake")
        core.reconstruct_wakes(protocol_path, "virgin_test")
        core.wake_asr(protocol_path, "virgin_test")
        core.score_wakes(protocol_path, "virgin_test", "eres")
        core.score_wakes(protocol_path, "virgin_test", "campp")
        core.separate(protocol_path, "virgin_test", "command")
        core.score_commands(protocol_path, "virgin_test", "eres")
        core.score_commands(protocol_path, "virgin_test", "campp")
    return {"status": "V41G_FRESH_RAW_INFERENCE_COMPLETE", "root": str(root)}


def seal_fresh_predictions(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    fresh = cfg["fresh_test"]
    seal_path = root / str(fresh["seal_receipt"])
    if seal_path.is_file():
        return read_json(seal_path)
    freeze_path = root / str(fresh["freeze_receipt"])
    if not freeze_path.is_file():
        raise V41gFailure("V41g head freeze receipt missing")
    freeze = read_json(freeze_path)
    model_path = Path(str(freeze["model"]["path"]))
    _verify(model_path, freeze["model"]["sha256"])
    neutral_path = root / str(fresh["neutral_manifest"])
    neutral = read_jsonl(neutral_path)
    row_ids = [str(row["row_id"]) for row in neutral]
    runtime = _runtime_protocol(protocol_path)
    features, _ = _extract_features(runtime, "virgin_test", row_ids)
    probabilities = _predict_model(model_path, features)
    thresholds = {
        str(row["name"]): float(row["oof_metrics"]["threshold"]) for row in freeze["operating_points"]
    }
    predictions = [
        {
            "row_id": row_id,
            "presence_probability": float(probability),
            "accepted": {name: bool(probability >= threshold) for name, threshold in thresholds.items()},
        }
        for row_id, probability in zip(row_ids, probabilities, strict=True)
    ]
    hits = sorted({key for row in predictions for key in row if key in FORBIDDEN_SEAL_FIELDS})
    if hits:
        raise V41gFailure(f"forbidden sealed prediction fields: {hits}")
    prediction_path = root / str(fresh["prediction_file"])
    core.atomic_jsonl_new(prediction_path, predictions)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41G_FRESH_TEST_PREDICTION_SEAL_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "V41G_THREE_OPERATING_POINTS_SEALED_BEFORE_FRESH_ROLE_KEY_JOIN",
        "created_at": core.utc_now(),
        "rows": len(predictions),
        "operating_points": {
            name: {"threshold": threshold, "accepted": sum(row["accepted"][name] for row in predictions)}
            for name, threshold in thresholds.items()
        },
        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "forbidden_field_hits": hits,
        "freeze_receipt_sha256": sha256_file(freeze_path),
        "neutral_manifest_sha256": sha256_file(neutral_path),
        "fresh_test_role_key_joins": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": _git_state(),
    }
    core.atomic_json_new(seal_path, receipt)
    return receipt


def _identity_tracker_path(eres: dict[str, np.ndarray], campp: dict[str, np.ndarray]) -> list[int]:
    """Choose the strongest command track per window without labels.

    V41g makes the sample-level presence decision with its linear head.  This
    path is only the deterministic track-identity diagnostic needed by the
    external evaluator; it is never used to alter the sealed accept/reject
    prediction.
    """
    selected = int(eres["wake_content_selected_track"])
    if selected != int(campp["wake_content_selected_track"]):
        raise V41gFailure("identity diagnostic wake-track mismatch")
    eres_scores = np.asarray(eres["tracks_to_wake_tracks"], dtype=np.float64)[..., selected]
    campp_scores = np.asarray(campp["tracks_to_wake_tracks"], dtype=np.float64)[..., selected]
    if eres_scores.shape != (3, 2) or campp_scores.shape != (3, 2):
        raise V41gFailure("identity diagnostic score-shape drift")
    return np.minimum(eres_scores, campp_scores).argmax(axis=1).astype(int).tolist()


def ensure_identity_diagnostics(protocol_path: Path, seal: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    fresh = cfg["fresh_test"]
    seal_path = root / str(fresh["seal_receipt"])
    if seal is None:
        if not seal_path.is_file():
            raise V41gFailure("prediction seal is required before identity diagnostics")
        seal = read_json(seal_path)
    stage = root / "virgin_test" / "command"
    diagnostic_path = stage / "v41b_neutral_diagnostics.jsonl"
    receipt_path = stage / "V41G_LABEL_FREE_IDENTITY_DIAGNOSTICS_RECEIPT.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        _verify(diagnostic_path, receipt["diagnostics"]["sha256"])
        return receipt
    if diagnostic_path.exists():
        raise V41gFailure("unreceipted V41g identity diagnostics exist")
    neutral = read_jsonl(root / str(fresh["neutral_manifest"]))
    expected_ids = [str(row["row_id"]) for row in neutral]
    runtime = _runtime_protocol(protocol_path)
    rows: list[dict[str, Any]] = []
    score_ids: list[str] = []
    for row_id, eres, campp in v41e._paired_score_rows(runtime, "virgin_test"):
        score_ids.append(str(row_id))
        rows.append({"row_id": str(row_id), "tracker_path": _identity_tracker_path(eres, campp)})
    if score_ids != expected_ids:
        raise V41gFailure("identity diagnostic score/neutral order mismatch")
    hits = sorted({key for row in rows for key in row if key in FORBIDDEN_SEAL_FIELDS})
    if hits:
        raise V41gFailure(f"identity diagnostic forbidden fields: {hits}")
    core.atomic_jsonl_new(diagnostic_path, rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41G_LABEL_FREE_IDENTITY_DIAGNOSTICS_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": "POST_PREDICTION_SEAL_LABEL_FREE_DIAGNOSTICS_COMPLETE",
        "created_at": core.utc_now(),
        "rows": len(rows),
        "path_rule": "per window argmax over command tracks of min(ERes2NetV2, CAM++) similarity to the content-selected separated wake track",
        "prediction_effect": "none; diagnostics do not alter sealed probabilities or accept/reject decisions",
        "diagnostics": {"path": str(diagnostic_path), "sha256": sha256_file(diagnostic_path)},
        "forbidden_field_hits": hits,
        "seal_receipt_sha256": sha256_file(seal_path),
        "fresh_test_role_key_joins": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": _git_state(),
    }
    core.atomic_json_new(receipt_path, receipt)
    return receipt


def _metrics_with_negative_cp(predictions: list[bool], roles: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = v41e._presence_metrics(predictions, roles)
    for condition in NEGATIVE_CONDITIONS:
        item = metrics["by_condition"][condition]
        item["fpr"] = item["accept_rate"]
        item["fpr_cp_upper_95_one_sided"] = core._cp_upper(int(item["accepted"]), int(item["rows"]))
    metrics["rr_presence_proxy"] = 1.0 - float(metrics["fpr"])
    metrics["equal_presence_proxy"] = 0.5 * float(metrics["target_recall"]) + 0.5 * (
        1.0 - float(metrics["fpr"])
    )
    return metrics


def evaluate_fresh_test(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    fresh = cfg["fresh_test"]
    receipt_path = root / str(fresh["evaluation_receipt"])
    if receipt_path.is_file():
        return read_json(receipt_path)
    seal_path = root / str(fresh["seal_receipt"])
    if not seal_path.is_file():
        raise V41gFailure("fresh predictions must be sealed before evaluation")
    seal = read_json(seal_path)
    prediction_path = Path(str(seal["prediction"]["path"]))
    _verify(prediction_path, seal["prediction"]["sha256"])
    identity_diagnostic_receipt = ensure_identity_diagnostics(protocol_path, seal)
    predictions = read_jsonl(prediction_path)
    role_path = root / str(fresh["role_key"])
    roles = read_jsonl(role_path)
    if [str(row["row_id"]) for row in predictions] != [str(row["row_id"]) for row in roles]:
        raise V41gFailure("fresh prediction/role order mismatch")
    results: dict[str, Any] = {}
    reporting = cfg["reporting"]
    for name in seal["operating_points"]:
        accepted = np.asarray([bool(row["accepted"][name]) for row in predictions], dtype=bool)
        metrics = _metrics_with_negative_cp(accepted.tolist(), roles)
        bootstrap = v41e._cluster_bootstrap(
            roles,
            accepted,
            int(reporting["bootstrap_iterations"]),
            int(reporting["bootstrap_seed"]),
        )
        results[name] = {
            "threshold": float(seal["operating_points"][name]["threshold"]),
            "metrics": metrics,
            "speaker_cluster_bootstrap": bootstrap,
        }
    runtime = _runtime_protocol(protocol_path)
    with core_v41g_context(protocol_path):
        identity = core.virgin_identity_metrics(runtime, roles)
    primary = _primary_name(cfg)
    primary_metrics = results[primary]["metrics"]
    gate = reporting["primary_diagnostic"]
    gates = {
        "target_recall": float(primary_metrics["target_recall"]) >= float(gate["target_recall_ge"]),
        "clean_recall": float(primary_metrics["by_condition"]["clean_target_present"]["accept_rate"])
        >= float(gate["clean_recall_ge"]),
        "empirical_fpr": float(primary_metrics["fpr"]) <= float(gate["empirical_fpr_le"]),
        "selected_target_identity": float(identity["selected_target_identity_precision"])
        >= float(gate["selected_target_identity_ge"]),
    }
    diagnostic_best = max(
        results,
        key=lambda name: (
            float(results[name]["metrics"]["equal_presence_proxy"]),
            float(results[name]["metrics"]["rr_presence_proxy"]),
        ),
    )
    status = "V41G_FRESH_EXTERNAL_GO" if all(gates.values()) else "V41G_FRESH_EXTERNAL_NO_GO"
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41G_FRESH_TEST_EVALUATION_RECEIPT",
        "protocol_id": PROTOCOL_ID,
        "status": status,
        "created_at": core.utc_now(),
        "primary_operating_point": primary,
        "operating_point_results": results,
        "post_test_diagnostic_best_equal_presence_proxy": diagnostic_best,
        "post_test_selection_warning": "The diagnostic best point is not a new untouched-test freeze. The pre-registered primary remains the V41g decision unless another unused-speaker confirmation is run.",
        "identity": identity,
        "identity_diagnostics": identity_diagnostic_receipt,
        "primary_diagnostic_gates": gates,
        "primary_diagnostic_gate_pass": all(gates.values()),
        "seal_receipt_sha256": sha256_file(seal_path),
        "role_key": {"path": str(role_path), "sha256": sha256_file(role_path)},
        "fresh_test_role_key_joins": 1,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": _git_state(),
    }
    core.atomic_json_new(receipt_path, receipt)
    state = receipt["git"]
    _append_detailed_matrix(
        cfg,
        {
            "created_at": receipt["created_at"],
            "stage": "fresh_external_evaluation_primary",
            "commit": state["commit"],
            "dirty": state["dirty"],
            "seed": fresh["selection_seed"],
            "data_split": "AISHELL1_48_new_speakers_fresh_test",
            "rows": len(roles),
            "speakers": len({str(row["enrollment_speaker_id"]) for row in roles}),
            "features": cfg["linear_head"]["feature_version"],
            "threshold_or_regularization": results[primary]["threshold"],
            "model_hash": read_json(root / str(fresh["freeze_receipt"]))["model"]["sha256"],
            "target_recall": primary_metrics["target_recall"],
            "fpr": primary_metrics["fpr"],
            "statistical_test": json.dumps(results[primary]["speaker_cluster_bootstrap"]),
            "decision": status,
        },
    )
    return receipt


def verify(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    return {
        "protocol_id": PROTOCOL_ID,
        "status": "V41G_PROTOCOL_VERIFIED",
        "feature_count": len(feature_names()),
        "primary_operating_point": _primary_name(cfg),
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protected_files": {relative: sha256_file(resolve(relative)) for relative in cfg["protected_files"]},
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
    }


def run_all(protocol_path: Path) -> dict[str, Any]:
    freeze_linear_head(protocol_path)
    prepare_fresh_test(protocol_path)
    run_fresh_inference(protocol_path)
    seal_fresh_predictions(protocol_path)
    return evaluate_fresh_test(protocol_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "verify",
        "freeze-head",
        "prepare-fresh",
        "run-fresh",
        "seal-fresh",
        "identity-diagnostics",
        "evaluate-fresh",
        "run-all",
    ):
        subparsers.add_parser(name)
    args = parser.parse_args()
    protocol = args.protocol.resolve()
    if args.command == "verify":
        result = verify(protocol)
    elif args.command == "freeze-head":
        result = freeze_linear_head(protocol)
    elif args.command == "prepare-fresh":
        result = prepare_fresh_test(protocol)
    elif args.command == "run-fresh":
        result = run_fresh_inference(protocol)
    elif args.command == "seal-fresh":
        result = seal_fresh_predictions(protocol)
    elif args.command == "identity-diagnostics":
        result = ensure_identity_diagnostics(protocol)
    elif args.command == "evaluate-fresh":
        result = evaluate_fresh_test(protocol)
    else:
        result = run_all(protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
