from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .domain_grammar import score_domain_command
from .metrics import cer_counts, edit_distance, normalize_text


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
WHITESPACE_RE = re.compile(r"\s+")
ALLOWED_TEXT_RE = re.compile(r"^[\u3400-\u9fffA-Za-z0-9，。！？、,.!?%％+\-:：;；()（）℃°]*$")

NUMERIC_FEATURES = [
    "speaker_score",
    "decision_speaker_score",
    "calibrated_model_score",
    "segment_mean_score",
    "segment_max_score",
    "segment_top2_mean_score",
    "segment_kept_ratio",
    "domain_score",
    "domain_grammar_score",
    "v5_text_len",
    "v5_unique_ratio",
    "v5_domain_score_recomputed",
    "firered_text_len",
    "firered_unique_ratio",
    "firered_domain_score",
    "cross_asr_similarity",
    "cross_asr_length_ratio",
    "cmd_duration_s",
    "cmd_snr_db",
    "cmd_speech_ratio",
    "firered_guard_pass",
]

MODEL_SPECS = (
    "logistic_l2_c0.1",
    "logistic_l2_c1.0",
    "hist_gradient_boosting_leaf7",
    "hist_gradient_boosting_leaf15",
    "extra_trees_leaf10",
    "extra_trees_leaf20",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def sanitize_firered(text: Any) -> str:
    value = CONTROL_TOKEN_RE.sub("", str(text or ""))
    return WHITESPACE_RE.sub("", value).strip()


def repetition_ratio(text: str) -> float:
    if len(text) < 4:
        return 0.0
    worst = 0.0
    for width in range(1, min(8, len(text) // 2) + 1):
        chunks = [text[index : index + width] for index in range(0, len(text) - width + 1)]
        counts = Counter(chunks)
        most = max(counts.values(), default=1)
        worst = max(worst, (most * width) / max(len(text), 1))
    return worst


def guard_text(text: str) -> bool:
    if not text or len(text) > 80 or not ALLOWED_TEXT_RE.fullmatch(text):
        return False
    if repetition_ratio(text) > 0.72:
        return False
    return True


def unique_ratio(text: str) -> float:
    return len(set(text)) / max(len(text), 1) if text else 0.0


def text_similarity(left: str, right: str) -> float:
    left_norm = normalize_text(left)
    right_norm = normalize_text(right)
    denom = max(len(left_norm), len(right_norm), 1)
    return max(0.0, 1.0 - edit_distance(left_norm, right_norm) / denom)


def parse_original_id(value: Any) -> int:
    match = re.search(r"cmd_(\d+)\.wav$", str(value).replace("\\", "/"))
    if not match:
        raise ValueError(f"cannot parse command id from {value!r}")
    return int(match.group(1))


def load_joined(feature_csv: Path, joint_csv: Path) -> pd.DataFrame:
    feature = pd.read_csv(feature_csv, encoding="utf-8-sig")
    joint = pd.read_csv(joint_csv, encoding="utf-8-sig")
    feature["original_id"] = feature["id"].map(parse_original_id)
    key = ["split", "original_id"]
    if feature.duplicated(key).any() or joint.duplicated(key).any():
        raise RuntimeError("split/original_id is not unique")
    merged = joint.merge(feature, on=key, how="left", suffixes=("", "_v5"), validate="one_to_one")
    if len(merged) != 1838 or merged["id"].isna().any():
        raise RuntimeError(f"V5/FireRed join incomplete: rows={len(merged)}, missing={int(merged['id'].isna().sum())}")
    if int((merged["split"] == "pos").sum()) != 1364 or int((merged["split"] == "neg").sum()) != 474:
        raise RuntimeError("unexpected Dataset A split counts")
    if int(merged["v5_rejected"].astype(bool).sum()) != 753:
        raise RuntimeError("unexpected V5 rejected count")
    return merged


def build_features(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rejected = frame[frame["v5_rejected"].astype(bool)].copy().reset_index(drop=True)
    v5_raw = rejected["raw_asr_text"].fillna("").map(str)
    fire_raw = rejected["firered_raw_text"].fillna("").map(sanitize_firered)
    feature_values: dict[str, Any] = {}
    for name in NUMERIC_FEATURES[:9]:
        feature_values[name] = pd.to_numeric(rejected[name], errors="coerce")
    feature_values.update(
        {
            "v5_text_len": v5_raw.map(lambda value: len(normalize_text(value))),
            "v5_unique_ratio": v5_raw.map(lambda value: unique_ratio(normalize_text(value))),
            "v5_domain_score_recomputed": v5_raw.map(lambda value: score_domain_command(value).score),
            "firered_text_len": fire_raw.map(lambda value: len(normalize_text(value))),
            "firered_unique_ratio": fire_raw.map(lambda value: unique_ratio(normalize_text(value))),
            "firered_domain_score": fire_raw.map(lambda value: score_domain_command(value).score),
            "cross_asr_similarity": [text_similarity(left, right) for left, right in zip(v5_raw, fire_raw, strict=True)],
            "cross_asr_length_ratio": [
                min(len(normalize_text(left)), len(normalize_text(right)))
                / max(len(normalize_text(left)), len(normalize_text(right)), 1)
                for left, right in zip(v5_raw, fire_raw, strict=True)
            ],
            "cmd_duration_s": pd.to_numeric(rejected["cmd_duration_s"], errors="coerce"),
            "cmd_snr_db": pd.to_numeric(rejected["cmd_snr_db"], errors="coerce"),
            "cmd_speech_ratio": pd.to_numeric(rejected["cmd_speech_ratio"], errors="coerce"),
            "firered_guard_pass": fire_raw.map(lambda value: float(guard_text(value))),
        }
    )
    values = pd.DataFrame(feature_values, columns=NUMERIC_FEATURES).to_numpy(dtype=np.float64)
    target = (rejected["split"] == "pos").to_numpy(dtype=np.int64)
    groups = rejected["cluster_id"].fillna(rejected["row_id"]).map(str).to_numpy()
    return values, target, groups, fire_raw.tolist()


def make_model(spec: str, seed: int) -> Pipeline:
    if spec.startswith("logistic"):
        c_value = 0.1 if spec.endswith("0.1") else 1.0
        estimator: Any = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=seed,
        )
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", estimator)])
    if spec.startswith("hist_gradient"):
        leaves = 7 if spec.endswith("leaf7") else 15
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=240,
            max_leaf_nodes=leaves,
            min_samples_leaf=16,
            l2_regularization=2.0,
            random_state=seed,
        )
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", estimator)])
    if spec.startswith("extra_trees"):
        leaf = 10 if spec.endswith("leaf10") else 20
        estimator = ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=leaf,
            max_features=0.75,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", estimator)])
    raise ValueError(spec)


def sample_weights(target: np.ndarray) -> np.ndarray:
    return np.where(target == 0, 3.0, 1.0).astype(np.float64)


def fit_model(model: Pipeline, features: np.ndarray, target: np.ndarray) -> Pipeline:
    last = model.steps[-1][0]
    model.fit(features, target, **{f"{last}__sample_weight": sample_weights(target)})
    return model


def probability(model: Pipeline, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


@dataclass(frozen=True)
class UtilityInputs:
    positive_saved: np.ndarray
    negative: np.ndarray
    guard: np.ndarray


def utility_inputs(frame: pd.DataFrame, fire_text: list[str]) -> UtilityInputs:
    rejected = frame[frame["v5_rejected"].astype(bool)].copy().reset_index(drop=True)
    saved: list[int] = []
    negative: list[bool] = []
    guard: list[bool] = []
    for row, text in zip(rejected.to_dict("records"), fire_text, strict=True):
        is_pos = row["split"] == "pos"
        if is_pos:
            fire_errors, _ = cer_counts(row.get("reference_text") or "", text)
            saved.append(int(row["v5_errors"]) - fire_errors)
        else:
            saved.append(0)
        negative.append(not is_pos)
        guard.append(guard_text(text))
    return UtilityInputs(
        positive_saved=np.asarray(saved, dtype=np.int64),
        negative=np.asarray(negative, dtype=bool),
        guard=np.asarray(guard, dtype=bool),
    )


def threshold_grid(probabilities: np.ndarray) -> np.ndarray:
    quantiles = np.quantile(probabilities, np.linspace(0.0, 1.0, 201))
    return np.unique(np.concatenate(([math.inf], quantiles, [0.5, 0.9, 0.95, 0.99])))[::-1]


def select_threshold(
    probabilities: np.ndarray,
    utility: UtilityInputs,
    indices: np.ndarray,
    maximum_added_false_accept_rate: float,
    maximum_added_false_accepts: int | None,
    false_accept_cost_chars: float,
) -> tuple[float, dict[str, Any]]:
    best: tuple[tuple[float, int, int, float], float, dict[str, Any]] | None = None
    neg_count = max(int(utility.negative[indices].sum()), 1)
    for threshold in threshold_grid(probabilities[indices]):
        rescue = (probabilities[indices] >= threshold) & utility.guard[indices]
        added_fa = int((rescue & utility.negative[indices]).sum())
        added_fa_rate = added_fa / neg_count
        saved_chars = int(utility.positive_saved[indices][rescue & ~utility.negative[indices]].sum())
        safe_utility = saved_chars - false_accept_cost_chars * added_fa
        count_feasible = maximum_added_false_accepts is None or added_fa <= maximum_added_false_accepts
        feasible = added_fa_rate <= maximum_added_false_accept_rate + 1e-12 and count_feasible and safe_utility > 0
        rank = (float(feasible), safe_utility, saved_chars, -added_fa, float(threshold))
        detail = {
            "saved_chars": saved_chars,
            "added_false_accepts": added_fa,
            "added_false_accept_rate": added_fa_rate,
            "safe_utility": safe_utility,
            "feasible": feasible,
        }
        if best is None or rank > best[0]:
            best = (rank, float(threshold), detail)
    assert best is not None
    if not best[2]["feasible"]:
        return math.inf, {
            "saved_chars": 0,
            "added_false_accepts": 0,
            "added_false_accept_rate": 0.0,
            "safe_utility": 0.0,
            "feasible": True,
            "fallback": "no_rescue",
        }
    return best[1], best[2]


def make_splits(target: np.ndarray, groups: np.ndarray, folds: int, seed: int):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(target)), target, groups))


def inner_oof(
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    train_indices: np.ndarray,
    spec: str,
    folds: int,
    seed: int,
) -> np.ndarray:
    result = np.full(len(target), np.nan, dtype=np.float64)
    local_y = target[train_indices]
    local_g = groups[train_indices]
    for inner_train_local, inner_valid_local in make_splits(local_y, local_g, folds, seed):
        inner_train = train_indices[inner_train_local]
        inner_valid = train_indices[inner_valid_local]
        model = fit_model(make_model(spec, seed), features[inner_train], target[inner_train])
        result[inner_valid] = probability(model, features[inner_valid])
    if np.isnan(result[train_indices]).any():
        raise RuntimeError("inner OOF prediction is incomplete")
    return result


def nested_repeat(
    frame: pd.DataFrame,
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    utility: UtilityInputs,
    seed: int,
    outer_folds: int,
    inner_folds: int,
    model_specs: tuple[str, ...],
    maximum_added_false_accept_rate: float,
    maximum_added_false_accepts: int | None,
    false_accept_cost_chars: float,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, list[str], np.ndarray]:
    oof_prob = np.full(len(target), np.nan, dtype=np.float64)
    oof_rescue = np.zeros(len(target), dtype=bool)
    selected_specs: list[str] = [""] * len(target)
    selected_thresholds = np.full(len(target), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []
    for fold, (train_indices, valid_indices) in enumerate(make_splits(target, groups, outer_folds, seed)):
        best: tuple[tuple[float, int, int, float], str, float, dict[str, Any], np.ndarray] | None = None
        for spec_index, spec in enumerate(model_specs):
            inner_prob = inner_oof(features, target, groups, train_indices, spec, inner_folds, seed + 1000 + fold)
            threshold, detail = select_threshold(
                inner_prob,
                utility,
                train_indices,
                maximum_added_false_accept_rate,
                maximum_added_false_accepts,
                false_accept_cost_chars,
            )
            rank = (
                float(detail["feasible"]),
                float(detail["safe_utility"]),
                int(detail["saved_chars"]),
                -int(detail["added_false_accepts"]),
                -spec_index,
            )
            if best is None or rank > best[0]:
                best = (rank, spec, threshold, detail, inner_prob)
        assert best is not None
        _, spec, threshold, inner_detail, _ = best
        model = fit_model(make_model(spec, seed + fold), features[train_indices], target[train_indices])
        valid_prob = probability(model, features[valid_indices])
        rescue = (valid_prob >= threshold) & utility.guard[valid_indices]
        oof_prob[valid_indices] = valid_prob
        oof_rescue[valid_indices] = rescue
        selected_thresholds[valid_indices] = threshold
        for index in valid_indices:
            selected_specs[index] = spec
        fold_rows.append(
            {
                "seed": seed,
                "fold": fold,
                "selected_model": spec,
                "selected_threshold": threshold,
                "inner_saved_chars": inner_detail["saved_chars"],
                "inner_added_false_accepts": inner_detail["added_false_accepts"],
                "outer_rescued_positive": int((rescue & (target[valid_indices] == 1)).sum()),
                "outer_added_false_accepts": int((rescue & (target[valid_indices] == 0)).sum()),
                "outer_auc": roc_auc_score(target[valid_indices], valid_prob),
            }
        )
    if np.isnan(oof_prob).any():
        raise RuntimeError("outer OOF prediction is incomplete")
    return fold_rows, oof_prob, oof_rescue, selected_specs, selected_thresholds


def metrics(frame: pd.DataFrame, rejected_rescue: np.ndarray, fire_text: list[str]) -> dict[str, Any]:
    rejected = frame[frame["v5_rejected"].astype(bool)].copy().reset_index(drop=True)
    rescue_by_row = dict(zip(rejected["row_id"], rejected_rescue, strict=True))
    fire_by_row = dict(zip(rejected["row_id"], fire_text, strict=True))
    errors = 0
    ref_chars = 0
    false_accepts = 0
    rescued_positive = 0
    saved_chars = 0
    added_false_accepts = 0
    for row in frame.to_dict("records"):
        is_pos = row["split"] == "pos"
        baseline_accept = not bool(row["v5_rejected"])
        rescue = bool(rescue_by_row.get(row["row_id"], False))
        if is_pos:
            ref = row.get("reference_text") or ""
            if baseline_accept:
                row_errors = int(row["v5_errors"])
            elif rescue:
                row_errors, _ = cer_counts(ref, fire_by_row[row["row_id"]])
                rescued_positive += 1
                saved_chars += int(row["v5_errors"]) - row_errors
            else:
                row_errors = int(row["v5_errors"])
            errors += row_errors
            ref_chars += len(normalize_text(ref))
        else:
            accepted = baseline_accept or rescue
            false_accepts += int(accepted)
            added_false_accepts += int(rescue and not baseline_accept)
    cer = errors / max(ref_chars, 1)
    rr = 1.0 - false_accepts / 474
    quality = 0.5 * (1.0 - cer) + 0.5 * rr
    return {
        "errors": errors,
        "ref_chars": ref_chars,
        "cer": cer,
        "rr": rr,
        "quality_score": quality,
        "false_accepts": false_accepts,
        "added_false_accepts": added_false_accepts,
        "rescued_positive_rows": rescued_positive,
        "saved_error_chars": saved_chars,
        "saved_chars_per_added_false_accept": None if added_false_accepts == 0 else saved_chars / added_false_accepts,
    }


def paired_bootstrap(
    frame: pd.DataFrame,
    rejected_rescue: np.ndarray,
    fire_text: list[str],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    rejected = frame[frame["v5_rejected"].astype(bool)].copy().reset_index(drop=True)
    rescue_by_row = dict(zip(rejected["row_id"], rejected_rescue, strict=True))
    fire_by_row = dict(zip(rejected["row_id"], fire_text, strict=True))
    pos = frame[frame["split"] == "pos"].reset_index(drop=True)
    neg = frame[frame["split"] == "neg"].reset_index(drop=True)
    base_pos_errors: list[int] = []
    cand_pos_errors: list[int] = []
    pos_chars: list[int] = []
    for row in pos.to_dict("records"):
        base_error = int(row["v5_errors"])
        cand_error = base_error
        if bool(row["v5_rejected"]) and rescue_by_row.get(row["row_id"], False):
            cand_error, _ = cer_counts(row.get("reference_text") or "", fire_by_row[row["row_id"]])
        base_pos_errors.append(base_error)
        cand_pos_errors.append(cand_error)
        pos_chars.append(len(normalize_text(row.get("reference_text") or "")))
    base_neg_accept = (~neg["v5_rejected"].astype(bool)).to_numpy(dtype=np.int64)
    cand_neg_accept = np.asarray(
        [int((not bool(row["v5_rejected"])) or rescue_by_row.get(row["row_id"], False)) for row in neg.to_dict("records")],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        p = rng.integers(0, len(pos), len(pos))
        n = rng.integers(0, len(neg), len(neg))
        chars = max(int(np.asarray(pos_chars)[p].sum()), 1)
        base_cer = float(np.asarray(base_pos_errors)[p].sum() / chars)
        cand_cer = float(np.asarray(cand_pos_errors)[p].sum() / chars)
        base_rr = 1.0 - float(base_neg_accept[n].mean())
        cand_rr = 1.0 - float(cand_neg_accept[n].mean())
        deltas.append(0.5 * ((1.0 - cand_cer) + cand_rr) - 0.5 * ((1.0 - base_cer) + base_rr))
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {
        "iterations": iterations,
        "seed": seed,
        "quality_delta_mean": float(np.mean(deltas)),
        "quality_delta_ci95": [float(low), float(high)],
        "probability_delta_le_zero": float(np.mean(np.asarray(deltas) <= 0.0)),
    }


def full_inner_selection(
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    utility: UtilityInputs,
    folds: int,
    seed: int,
    model_specs: tuple[str, ...],
    maximum_added_false_accept_rate: float,
    maximum_added_false_accepts: int | None,
    false_accept_cost_chars: float,
) -> tuple[str, float, dict[str, Any], Pipeline]:
    indices = np.arange(len(target))
    best: tuple[tuple[float, int, int, float], str, float, dict[str, Any]] | None = None
    for spec_index, spec in enumerate(model_specs):
        prob = inner_oof(features, target, groups, indices, spec, folds, seed)
        threshold, detail = select_threshold(
            prob,
            utility,
            indices,
            maximum_added_false_accept_rate,
            maximum_added_false_accepts,
            false_accept_cost_chars,
        )
        rank = (
            float(detail["feasible"]),
            float(detail["safe_utility"]),
            int(detail["saved_chars"]),
            -int(detail["added_false_accepts"]),
            -spec_index,
        )
        if best is None or rank > best[0]:
            best = (rank, spec, threshold, detail)
    assert best is not None
    _, spec, threshold, detail = best
    model = fit_model(make_model(spec, seed), features, target)
    return spec, threshold, detail, model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested-CV V5/FireRed rescue study on Dataset A development data")
    parser.add_argument("--protocol", default="configs/v31a_joint_a_cv_protocol.json")
    parser.add_argument("--output", default="outputs/v31a_joint_a_cv")
    parser.add_argument("--bootstrap-iters", type=int, default=5000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol_path = (REPO_ROOT / args.protocol).resolve()
    output = (REPO_ROOT / args.output).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    artifact_prefix = str(protocol.get("artifact_prefix") or "V31A").upper()
    version_tag = artifact_prefix.lower()
    feature_csv = (REPO_ROOT / protocol["inputs"]["v5_feature_csv"]).resolve()
    joint_csv = (REPO_ROOT / protocol["inputs"]["joint_rows_csv"]).resolve()
    raw_jsonl = (REPO_ROOT / protocol["inputs"]["firered_raw_jsonl"]).resolve()
    protected = [(REPO_ROOT / item).resolve() for item in protocol["promotion_gate"]["production_files_must_remain_unchanged"]]
    input_hashes = {str(path): sha256_file(path) for path in [protocol_path, feature_csv, joint_csv, raw_jsonl, *protected]}
    write_json(
        output / f"{artifact_prefix}_PROTOCOL_FREEZE_RECEIPT.json",
        {
            "status": "PROTOCOL_FROZEN_BEFORE_V31A_MODEL_SELECTION",
            "created_at": utc_now(),
            "protocol_id": protocol["protocol_id"],
            "git_commit": git_commit(),
            "input_hashes": input_hashes,
            "dataset_a_role": protocol["dataset_policy"]["dataset_a_role"],
            "dataset_b_access": 0,
        },
    )
    frame = load_joined(feature_csv, joint_csv)
    features, target, groups, fire_text = build_features(frame)
    utility = utility_inputs(frame, fire_text)
    outer_folds = int(protocol["validation"]["outer_folds"])
    inner_folds = int(protocol["validation"]["inner_folds"])
    seeds = [int(value) for value in protocol["validation"]["outer_seeds"]]
    model_specs = tuple(str(value) for value in protocol["validation"]["model_families"])
    unknown_specs = sorted(set(model_specs) - set(MODEL_SPECS))
    if unknown_specs:
        raise RuntimeError(f"unsupported model specs: {unknown_specs}")
    maximum_added_false_accept_rate = float(protocol["validation"]["maximum_added_false_accept_rate"])
    raw_max_fa = protocol["validation"].get("maximum_added_false_accepts_inner_oof")
    maximum_added_false_accepts = None if raw_max_fa is None else int(raw_max_fa)
    false_accept_cost_chars = float(protocol["validation"].get("false_accept_cost_chars", 40.14))
    all_fold_rows: list[dict[str, Any]] = []
    repeat_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    repeat_rescue: list[np.ndarray] = []
    for seed in seeds:
        folds, probabilities, rescue, specs, thresholds = nested_repeat(
            frame,
            features,
            target,
            groups,
            utility,
            seed,
            outer_folds,
            inner_folds,
            model_specs,
            maximum_added_false_accept_rate,
            maximum_added_false_accepts,
            false_accept_cost_chars,
        )
        all_fold_rows.extend(folds)
        result = metrics(frame, rescue, fire_text)
        result["seed"] = seed
        result["selected_models"] = json.dumps(Counter(specs), ensure_ascii=False, sort_keys=True)
        repeat_rows.append(result)
        repeat_rescue.append(rescue)
        rejected = frame[frame["v5_rejected"].astype(bool)].reset_index(drop=True)
        for index, row in rejected.iterrows():
            oof_rows.append(
                {
                    "seed": seed,
                    "row_id": row["row_id"],
                    "split": row["split"],
                    "cluster_id": row["cluster_id"],
                    "probability": probabilities[index],
                    "threshold": thresholds[index],
                    "selected_model": specs[index],
                    "guard_pass": bool(utility.guard[index]),
                    "rescue": bool(rescue[index]),
                    "saved_error_chars_if_rescued": int(utility.positive_saved[index]),
                }
            )
    consensus_rescue = np.sum(np.stack(repeat_rescue), axis=0) >= 2
    consensus_metrics = metrics(frame, consensus_rescue, fire_text)
    bootstrap = paired_bootstrap(frame, consensus_rescue, fire_text, args.bootstrap_iters, seeds[0])
    final_spec, final_threshold, final_selection, final_model = full_inner_selection(
        features,
        target,
        groups,
        utility,
        outer_folds,
        seeds[0] + 9000,
        model_specs,
        maximum_added_false_accept_rate,
        maximum_added_false_accepts,
        false_accept_cost_chars,
    )
    model_path = output / f"{version_tag}_final_presence_model.joblib"
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    policy_path = output / f"{version_tag}_final_policy.json"
    write_json(
        policy_path,
        {
            "protocol_id": protocol["protocol_id"],
            "status": "A_DEVELOPMENT_MODEL_NOT_YET_DEFAULT",
            "feature_names": NUMERIC_FEATURES,
            "model_spec": final_spec,
            "threshold": final_threshold,
            "selection_oof": final_selection,
            "accepted_policy": "keep_v5",
            "rejected_policy": "rescue_with_guarded_firered_raw",
            "model_sha256": sha256_file(model_path),
        },
    )
    write_csv(output / "nested_cv_folds.csv", all_fold_rows, list(all_fold_rows[0]))
    write_csv(output / "nested_cv_repeat_metrics.csv", repeat_rows, list(repeat_rows[0]))
    write_csv(output / "nested_cv_oof_rows.csv", oof_rows, list(oof_rows[0]))
    protected_after = {str(path): sha256_file(path) for path in protected}
    protected_unchanged = all(input_hashes[str(path)] == protected_after[str(path)] for path in protected)
    baseline = {
        "errors": 3748,
        "ref_chars": 9512,
        "cer": 3748 / 9512,
        "rr": 441 / 474,
        "quality_score": 0.5 * (1.0 - 3748 / 9512) + 0.5 * (441 / 474),
        "false_accepts": 33,
    }
    mean_cer = float(np.mean([row["cer"] for row in repeat_rows]))
    mean_rr = float(np.mean([row["rr"] for row in repeat_rows]))
    mean_added_fa = float(np.mean([row["added_false_accepts"] for row in repeat_rows]))
    all_quality_above = all(row["quality_score"] > baseline["quality_score"] for row in repeat_rows)
    gates = {
        "all_repeats_quality_score_above_v5": all_quality_above,
        "mean_absolute_cer_improvement_ge_0_01": baseline["cer"] - mean_cer >= 0.01,
        "aggregate_rr_ge_0_92": mean_rr >= 0.92,
        "mean_added_false_accepts_le_4": mean_added_fa <= 4.0,
        "paired_bootstrap_quality_ci_low_gt_zero": bootstrap["quality_delta_ci95"][0] > 0,
        "production_files_unchanged": protected_unchanged,
    }
    decision = "A_CV_GO_TO_ISOLATED_INTEGRATION" if all(gates.values()) else "A_CV_NO_GO_KEEP_V5"
    receipt_path = output / f"{artifact_prefix}_NESTED_CV_RECEIPT.json"
    receipt = {
        "status": decision,
        "created_at": utc_now(),
        "protocol_id": protocol["protocol_id"],
        "evidence_scope": protocol["evidence_scope"],
        "git_commit": git_commit(),
        "rows": len(frame),
        "positive_rows": int((frame["split"] == "pos").sum()),
        "negative_rows": int((frame["split"] == "neg").sum()),
        "rejected_training_rows": len(target),
        "features": NUMERIC_FEATURES,
        "baseline": baseline,
        "repeat_metrics": repeat_rows,
        "consensus_metrics_diagnostic": consensus_metrics,
        "paired_bootstrap_consensus_diagnostic": bootstrap,
        "final_full_a_model": {
            "spec": final_spec,
            "threshold": final_threshold,
            "selection": final_selection,
            "model_path": str(model_path),
            "model_sha256": sha256_file(model_path),
            "policy_path": str(policy_path),
            "policy_sha256": sha256_file(policy_path),
        },
        "gates": gates,
        "manual_annotations_used_as_features": False,
        "dataset_b_access": 0,
        "production_files_unchanged": protected_unchanged,
        "input_hashes": input_hashes,
    }
    write_json(receipt_path, receipt)
    print(json.dumps({"decision": decision, "baseline": baseline, "repeat_metrics": repeat_rows, "gates": gates}, ensure_ascii=False, indent=2))
    return 0 if protected_unchanged else 2


if __name__ == "__main__":
    raise SystemExit(main())
