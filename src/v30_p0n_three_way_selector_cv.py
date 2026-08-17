#!/usr/bin/env python3
"""Dataset-A nested-CV study for an online-only three-way rejected-row selector.

The selector never changes a V5-accepted row.  On a frozen V5 rejection it may
keep the empty output, use FireRed on the original command, or use FireRed on
the enrollment-selected separated track.  Dataset-A labels are training and
evaluation targets only; ``build_online_features`` is deliberately isolated
from every label/oracle column.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .domain_grammar import score_domain_command
from .metrics import cer_counts, edit_distance, normalize_text


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
WHITESPACE_RE = re.compile(r"\s+")
ALLOWED_TEXT_RE = re.compile(r"^[\u3400-\u9fffA-Za-z0-9，。！？、,.!?%％+\-:：;；()（）℃°]*$")

ACTION_REJECT = 0
ACTION_FIRERED_RAW = 1
ACTION_SEPARATED = 2
ACTION_NAMES = {
    ACTION_REJECT: "reject",
    ACTION_FIRERED_RAW: "firered_raw",
    ACTION_SEPARATED: "separated_track",
}

BASE_NUMERIC_FEATURES = [
    "speaker_score",
    "decision_speaker_score",
    "calibrated_model_score",
    "segment_mean_score",
    "segment_max_score",
    "segment_top2_mean_score",
    "segment_kept_ratio",
    "domain_score",
    "domain_grammar_score",
    "cmd_duration_s",
    "cmd_snr_db",
    "cmd_speech_ratio",
]

TEXT_FEATURES = [
    "v5raw_text_len",
    "v5raw_unique_ratio",
    "v5raw_domain_score",
    "firered_text_len",
    "firered_unique_ratio",
    "firered_domain_score",
    "separated_text_len",
    "separated_unique_ratio",
    "separated_domain_score",
    "v5raw_firered_similarity",
    "v5raw_separated_similarity",
    "firered_separated_similarity",
    "v5raw_firered_length_ratio",
    "v5raw_separated_length_ratio",
    "firered_separated_length_ratio",
    "firered_guard_pass",
    "separated_guard_pass",
]

RECONSTRUCTION_FEATURES = [
    "reconstruction_rms",
    "reconstruction_agreement_chunks",
    "reconstruction_eres_max_median",
    "reconstruction_campp_max_median",
    "reconstruction_eres_margin_median",
    "reconstruction_campp_margin_median",
    "reconstruction_track_switches",
]

TRACK_FEATURES: list[str] = []
for _model in ("eres", "campp"):
    for _chunk in range(3):
        TRACK_FEATURES.extend(
            [
                f"{_model}_chunk{_chunk}_max",
                f"{_model}_chunk{_chunk}_min",
                f"{_model}_chunk{_chunk}_margin",
            ]
        )
    TRACK_FEATURES.extend(
        [
            f"{_model}_max_mean",
            f"{_model}_max_std",
            f"{_model}_margin_mean",
            f"{_model}_margin_std",
            f"{_model}_winner_switches",
        ]
    )
TRACK_FEATURES.extend(
    [
        "cross_model_winner_agreement_count",
        "cross_model_winner_agreement_ratio",
        "cross_model_max_abs_diff_mean",
        "cross_model_margin_abs_diff_mean",
    ]
)

ONLINE_FEATURE_NAMES = BASE_NUMERIC_FEATURES + TEXT_FEATURES + RECONSTRUCTION_FEATURES + TRACK_FEATURES
FORBIDDEN_ONLINE_TOKENS = {
    "split",
    "reference",
    "label",
    "cer",
    "oracle",
    "manual",
    "directory",
    "pos",
    "neg",
    "error",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def git_provenance() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, capture_output=True, check=False
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=REPO_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    ).stdout.strip()
    return {
        "commit": commit or "unknown",
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
    }


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes"}


def sanitize_text(value: Any) -> str:
    text = CONTROL_TOKEN_RE.sub("", str(value or ""))
    return WHITESPACE_RE.sub("", text).strip()


def repetition_ratio(text: str) -> float:
    if len(text) < 4:
        return 0.0
    worst = 0.0
    for width in range(1, min(8, len(text) // 2) + 1):
        chunks = [text[index : index + width] for index in range(0, len(text) - width + 1)]
        counts = Counter(chunks)
        worst = max(worst, max(counts.values(), default=1) * width / max(len(text), 1))
    return worst


def guard_text(text: str) -> bool:
    return bool(text) and len(text) <= 80 and ALLOWED_TEXT_RE.fullmatch(text) is not None and repetition_ratio(text) <= 0.72


def unique_ratio(text: str) -> float:
    normalized = normalize_text(text)
    return len(set(normalized)) / max(len(normalized), 1) if normalized else 0.0


def text_similarity(left: str, right: str) -> float:
    left_norm = normalize_text(left)
    right_norm = normalize_text(right)
    return max(0.0, 1.0 - edit_distance(left_norm, right_norm) / max(len(left_norm), len(right_norm), 1))


def text_length_ratio(left: str, right: str) -> float:
    left_len = len(normalize_text(left))
    right_len = len(normalize_text(right))
    return min(left_len, right_len) / max(left_len, right_len, 1)


def parse_original_id(value: Any) -> int:
    match = re.search(r"cmd_(\d+)\.wav$", str(value).replace("\\", "/"))
    if match is None:
        raise ValueError(f"cannot parse command id from {value!r}")
    return int(match.group(1))


def validate_online_schema(feature_names: list[str]) -> None:
    if len(feature_names) != len(set(feature_names)):
        raise RuntimeError("duplicate online feature names")
    violations = [
        name
        for name in feature_names
        if any(token in name.lower().split("_") for token in FORBIDDEN_ONLINE_TOKENS)
    ]
    if violations:
        raise RuntimeError(f"forbidden online feature names: {violations}")


def load_score_shards(directory: Path) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            row_ids = shard["row_ids"]
            scores = shard["scores"]
            if scores.ndim != 3 or scores.shape[1:] != (3, 2) or len(row_ids) != len(scores):
                raise RuntimeError(f"invalid score shard shape: {path}: {scores.shape}")
            for row_id, score in zip(row_ids.tolist(), scores, strict=True):
                key = str(row_id)
                if key in result:
                    raise RuntimeError(f"duplicate score row: {key}")
                result[key] = np.asarray(score, dtype=np.float64)
    if not result:
        raise RuntimeError(f"no score shards: {directory}")
    return result


def score_features(prefix: str, scores: np.ndarray) -> dict[str, float]:
    if scores.shape != (3, 2) or not np.isfinite(scores).all():
        raise RuntimeError(f"invalid {prefix} scores")
    maxima = scores.max(axis=1)
    minima = scores.min(axis=1)
    margins = maxima - minima
    winners = scores.argmax(axis=1)
    result: dict[str, float] = {}
    for chunk in range(3):
        result[f"{prefix}_chunk{chunk}_max"] = float(maxima[chunk])
        result[f"{prefix}_chunk{chunk}_min"] = float(minima[chunk])
        result[f"{prefix}_chunk{chunk}_margin"] = float(margins[chunk])
    result[f"{prefix}_max_mean"] = float(maxima.mean())
    result[f"{prefix}_max_std"] = float(maxima.std())
    result[f"{prefix}_margin_mean"] = float(margins.mean())
    result[f"{prefix}_margin_std"] = float(margins.std())
    result[f"{prefix}_winner_switches"] = float(np.count_nonzero(winners[1:] != winners[:-1]))
    return result


def track_pair_features(eres: np.ndarray, campp: np.ndarray) -> dict[str, float]:
    result = score_features("eres", eres)
    result.update(score_features("campp", campp))
    eres_winner = eres.argmax(axis=1)
    campp_winner = campp.argmax(axis=1)
    eres_max = eres.max(axis=1)
    campp_max = campp.max(axis=1)
    eres_margin = eres_max - eres.min(axis=1)
    campp_margin = campp_max - campp.min(axis=1)
    agreement = eres_winner == campp_winner
    result.update(
        {
            "cross_model_winner_agreement_count": float(agreement.sum()),
            "cross_model_winner_agreement_ratio": float(agreement.mean()),
            "cross_model_max_abs_diff_mean": float(np.abs(eres_max - campp_max).mean()),
            "cross_model_margin_abs_diff_mean": float(np.abs(eres_margin - campp_margin).mean()),
        }
    )
    return result


def load_joined(protocol: dict[str, Any]) -> pd.DataFrame:
    inputs = protocol["inputs"]
    feature = pd.read_csv(REPO_ROOT / inputs["v5_feature_csv"], encoding="utf-8-sig")
    joint = pd.read_csv(REPO_ROOT / inputs["joint_rows_csv"], encoding="utf-8-sig")
    p0l = pd.read_csv(Path(inputs["p0l_rows_csv"]), encoding="utf-8-sig")
    p0l["separated_text"] = p0l["separated_text"].fillna("").map(str)
    reconstruction = pd.DataFrame(read_jsonl(Path(inputs["p0l_reconstruction_manifest"])))
    feature["original_id"] = feature["id"].map(parse_original_id)
    keys = ["split", "original_id"]
    if feature.duplicated(keys).any() or joint.duplicated(keys).any():
        raise RuntimeError("Dataset A join key is not unique")
    frame = joint.merge(feature, on=keys, how="left", suffixes=("", "_v5"), validate="one_to_one")
    frame["v5_rejected"] = frame["v5_rejected"].map(parse_bool)
    p0l_columns = ["row_id", "separated_text", "guard_ok", "guard_reason"]
    frame = frame.merge(p0l[p0l_columns], on="row_id", how="left", validate="one_to_one")
    reconstruction = reconstruction.rename(
        columns={
            "rms": "reconstruction_rms",
            "agreement_chunks": "reconstruction_agreement_chunks",
            "eres_max_median": "reconstruction_eres_max_median",
            "campp_max_median": "reconstruction_campp_max_median",
            "eres_margin_median": "reconstruction_eres_margin_median",
            "campp_margin_median": "reconstruction_campp_margin_median",
        }
    )
    reconstruction["reconstruction_track_switches"] = reconstruction["selected_tracks"].map(
        lambda values: sum(int(left != right) for left, right in zip(values, values[1:]))
    )
    recon_columns = ["row_id", *RECONSTRUCTION_FEATURES]
    frame = frame.merge(reconstruction[recon_columns], on="row_id", how="left", validate="one_to_one")
    if len(frame) != 1838 or int((frame["split"] == "pos").sum()) != 1364 or int((frame["split"] == "neg").sum()) != 474:
        raise RuntimeError("unexpected Dataset A row counts")
    rejected = frame[frame["v5_rejected"]]
    if len(rejected) != 753:
        raise RuntimeError("rejected-row P0l join is incomplete")
    return frame


def build_online_features(
    rejected: pd.DataFrame,
    eres_scores: dict[str, np.ndarray],
    campp_scores: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str], list[str], np.ndarray, np.ndarray]:
    """Return online features and guarded candidate texts without label columns."""
    validate_online_schema(ONLINE_FEATURE_NAMES)
    records: list[dict[str, float]] = []
    fire_texts: list[str] = []
    separated_texts: list[str] = []
    fire_guards: list[bool] = []
    separated_guards: list[bool] = []
    for row in rejected.to_dict("records"):
        row_id = str(row["row_id"])
        if row_id not in eres_scores or row_id not in campp_scores:
            raise RuntimeError(f"missing enrollment-relative score row: {row_id}")
        v5raw = sanitize_text(row.get("raw_asr_text"))
        fire = sanitize_text(row.get("firered_raw_text"))
        separated = sanitize_text(row.get("separated_text"))
        fire_guard = guard_text(fire)
        separated_guard = guard_text(separated)
        record: dict[str, float] = {}
        for name in BASE_NUMERIC_FEATURES:
            record[name] = float(pd.to_numeric(pd.Series([row.get(name)]), errors="coerce").iloc[0])
        record.update(
            {
                "v5raw_text_len": float(len(normalize_text(v5raw))),
                "v5raw_unique_ratio": unique_ratio(v5raw),
                "v5raw_domain_score": float(score_domain_command(v5raw).score),
                "firered_text_len": float(len(normalize_text(fire))),
                "firered_unique_ratio": unique_ratio(fire),
                "firered_domain_score": float(score_domain_command(fire).score),
                "separated_text_len": float(len(normalize_text(separated))),
                "separated_unique_ratio": unique_ratio(separated),
                "separated_domain_score": float(score_domain_command(separated).score),
                "v5raw_firered_similarity": text_similarity(v5raw, fire),
                "v5raw_separated_similarity": text_similarity(v5raw, separated),
                "firered_separated_similarity": text_similarity(fire, separated),
                "v5raw_firered_length_ratio": text_length_ratio(v5raw, fire),
                "v5raw_separated_length_ratio": text_length_ratio(v5raw, separated),
                "firered_separated_length_ratio": text_length_ratio(fire, separated),
                "firered_guard_pass": float(fire_guard),
                "separated_guard_pass": float(separated_guard),
            }
        )
        for name in RECONSTRUCTION_FEATURES:
            record[name] = float(row.get(name))
        record.update(track_pair_features(eres_scores[row_id], campp_scores[row_id]))
        records.append(record)
        fire_texts.append(fire)
        separated_texts.append(separated)
        fire_guards.append(fire_guard)
        separated_guards.append(separated_guard)
    values = pd.DataFrame(records, columns=ONLINE_FEATURE_NAMES).to_numpy(dtype=np.float64)
    return (
        values,
        fire_texts,
        separated_texts,
        np.asarray(fire_guards, dtype=bool),
        np.asarray(separated_guards, dtype=bool),
    )


def offline_targets(
    rejected: pd.DataFrame,
    fire_texts: list[str],
    separated_texts: list[str],
    fire_guards: np.ndarray,
    separated_guards: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    presence = (rejected["split"] == "pos").to_numpy(dtype=np.int64)
    source = np.zeros(len(rejected), dtype=np.int64)
    candidate_errors = np.zeros((len(rejected), 3), dtype=np.int64)
    for index, (row, fire, separated) in enumerate(
        zip(rejected.to_dict("records"), fire_texts, separated_texts, strict=True)
    ):
        if row["split"] != "pos":
            continue
        reference = str(row.get("reference_text") or "")
        reject_errors = int(row["v5_errors"])
        fire_errors = cer_counts(reference, fire)[0] if fire_guards[index] else reject_errors + 10_000
        separated_errors = cer_counts(reference, separated)[0] if separated_guards[index] else reject_errors + 10_000
        candidate_errors[index] = [reject_errors, fire_errors, separated_errors]
        source[index] = min(range(3), key=lambda action: (candidate_errors[index, action], action))
    groups = rejected["cluster_id"].fillna(rejected["row_id"]).map(str).to_numpy()
    return presence, source, candidate_errors, groups


def make_presence_model(seed: int) -> Pipeline:
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=240,
        max_leaf_nodes=7,
        min_samples_leaf=16,
        l2_regularization=2.0,
        random_state=seed,
    )
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def make_source_model(seed: int) -> Pipeline:
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=240,
        max_leaf_nodes=7,
        min_samples_leaf=10,
        l2_regularization=2.0,
        random_state=seed,
    )
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def fit_presence(features: np.ndarray, target: np.ndarray, indices: np.ndarray, seed: int) -> Pipeline:
    model = make_presence_model(seed)
    weights = np.where(target[indices] == 0, 3.0, 1.0)
    model.fit(features[indices], target[indices], model__sample_weight=weights)
    return model


def fit_source(features: np.ndarray, target: np.ndarray, source: np.ndarray, indices: np.ndarray, seed: int) -> Pipeline:
    positive = indices[target[indices] == 1]
    if len(np.unique(source[positive])) < 2:
        raise RuntimeError("source model training fold has fewer than two classes")
    model = make_source_model(seed)
    model.fit(features[positive], source[positive])
    return model


def aligned_source_probability(model: Pipeline, features: np.ndarray) -> np.ndarray:
    raw = model.predict_proba(features)
    classes = model.named_steps["model"].classes_
    result = np.zeros((len(features), 3), dtype=np.float64)
    for column, action in enumerate(classes.tolist()):
        result[:, int(action)] = raw[:, column]
    return result


def make_splits(target: np.ndarray, groups: np.ndarray, folds: int, seed: int):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(target)), target, groups))


def oof_predictions(
    features: np.ndarray,
    presence: np.ndarray,
    source: np.ndarray,
    groups: np.ndarray,
    indices: np.ndarray,
    folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    presence_probability = np.full(len(presence), np.nan, dtype=np.float64)
    source_probability = np.full((len(presence), 3), np.nan, dtype=np.float64)
    local_presence = presence[indices]
    local_groups = groups[indices]
    for fold, (train_local, valid_local) in enumerate(make_splits(local_presence, local_groups, folds, seed)):
        train = indices[train_local]
        valid = indices[valid_local]
        presence_model = fit_presence(features, presence, train, seed + fold)
        source_model = fit_source(features, presence, source, train, seed + 100 + fold)
        presence_probability[valid] = presence_model.predict_proba(features[valid])[:, 1]
        source_probability[valid] = aligned_source_probability(source_model, features[valid])
    if np.isnan(presence_probability[indices]).any() or np.isnan(source_probability[indices]).any():
        raise RuntimeError("inner OOF prediction is incomplete")
    return presence_probability, source_probability


def source_actions(
    policy: str,
    probabilities: np.ndarray,
    fire_guards: np.ndarray,
    separated_guards: np.ndarray,
) -> np.ndarray:
    if policy == "firered_raw_only":
        return np.where(fire_guards, ACTION_FIRERED_RAW, ACTION_REJECT).astype(np.int64)
    if policy != "learned_reject_raw_separated":
        raise ValueError(policy)
    actions = np.zeros(len(probabilities), dtype=np.int64)
    for index, row in enumerate(probabilities):
        allowed = [ACTION_REJECT]
        if fire_guards[index]:
            allowed.append(ACTION_FIRERED_RAW)
        if separated_guards[index]:
            allowed.append(ACTION_SEPARATED)
        actions[index] = max(allowed, key=lambda action: (float(row[action]), -action))
    return actions


def select_threshold(
    presence_probability: np.ndarray,
    proposed_actions: np.ndarray,
    presence: np.ndarray,
    candidate_errors: np.ndarray,
    indices: np.ndarray,
    maximum_added_false_accepts: int,
    false_accept_cost_chars: float,
    quantiles: int,
) -> tuple[float, dict[str, Any]]:
    grid = np.quantile(presence_probability[indices], np.linspace(0.0, 1.0, quantiles))
    grid = np.unique(np.concatenate(([math.inf], grid, [0.5, 0.9, 0.95, 0.99])))[::-1]
    best: tuple[tuple[float, float, int, int, float], float, dict[str, Any]] | None = None
    for threshold in grid:
        selected = np.where(presence_probability >= threshold, proposed_actions, ACTION_REJECT)
        local = selected[indices]
        local_presence = presence[indices]
        added_false_accepts = int(((local_presence == 0) & (local != ACTION_REJECT)).sum())
        positive_mask = local_presence == 1
        positive_indices = indices[positive_mask]
        selected_positive = local[positive_mask]
        saved_chars = int(
            sum(
                int(candidate_errors[row_index, ACTION_REJECT] - candidate_errors[row_index, action])
                for row_index, action in zip(positive_indices, selected_positive, strict=True)
            )
        )
        safe_utility = saved_chars - false_accept_cost_chars * added_false_accepts
        feasible = added_false_accepts <= maximum_added_false_accepts and safe_utility > 0
        rank = (float(feasible), float(safe_utility), saved_chars, -added_false_accepts, float(threshold))
        detail = {
            "saved_chars": saved_chars,
            "added_false_accepts": added_false_accepts,
            "safe_utility": float(safe_utility),
            "feasible": feasible,
        }
        if best is None or rank > best[0]:
            best = (rank, float(threshold), detail)
    assert best is not None
    if not best[2]["feasible"]:
        return math.inf, {
            "saved_chars": 0,
            "added_false_accepts": 0,
            "safe_utility": 0.0,
            "feasible": True,
            "fallback": "no_rescue",
        }
    return best[1], best[2]


def nested_repeat(
    features: np.ndarray,
    presence: np.ndarray,
    source: np.ndarray,
    groups: np.ndarray,
    candidate_errors: np.ndarray,
    fire_guards: np.ndarray,
    separated_guards: np.ndarray,
    candidate: dict[str, Any],
    outer_folds: int,
    inner_folds: int,
    seed: int,
    false_accept_cost_chars: float,
    threshold_quantiles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    final_presence_probability = np.full(len(presence), np.nan, dtype=np.float64)
    final_source_probability = np.full((len(presence), 3), np.nan, dtype=np.float64)
    final_actions = np.zeros(len(presence), dtype=np.int64)
    fold_rows: list[dict[str, Any]] = []
    for fold, (train, valid) in enumerate(make_splits(presence, groups, outer_folds, seed)):
        inner_presence, inner_source = oof_predictions(
            features, presence, source, groups, train, inner_folds, seed + 1000 + fold
        )
        inner_actions = source_actions(
            str(candidate["source_policy"]), inner_source, fire_guards, separated_guards
        )
        threshold, inner_detail = select_threshold(
            inner_presence,
            inner_actions,
            presence,
            candidate_errors,
            train,
            int(candidate["maximum_inner_added_false_accepts"]),
            false_accept_cost_chars,
            threshold_quantiles,
        )
        presence_model = fit_presence(features, presence, train, seed + fold)
        source_model = fit_source(features, presence, source, train, seed + 100 + fold)
        outer_presence = presence_model.predict_proba(features[valid])[:, 1]
        outer_source = aligned_source_probability(source_model, features[valid])
        proposed = source_actions(
            str(candidate["source_policy"]), outer_source, fire_guards[valid], separated_guards[valid]
        )
        selected = np.where(outer_presence >= threshold, proposed, ACTION_REJECT)
        final_presence_probability[valid] = outer_presence
        final_source_probability[valid] = outer_source
        final_actions[valid] = selected
        fold_rows.append(
            {
                "candidate": candidate["id"],
                "seed": seed,
                "fold": fold,
                "threshold": threshold,
                "inner_saved_chars": inner_detail["saved_chars"],
                "inner_added_false_accepts": inner_detail["added_false_accepts"],
                "outer_presence_auc": roc_auc_score(presence[valid], outer_presence),
                "outer_rescued_positive": int(((presence[valid] == 1) & (selected != ACTION_REJECT)).sum()),
                "outer_added_false_accepts": int(((presence[valid] == 0) & (selected != ACTION_REJECT)).sum()),
            }
        )
    if np.isnan(final_presence_probability).any() or np.isnan(final_source_probability).any():
        raise RuntimeError("outer OOF prediction is incomplete")
    return final_presence_probability, final_source_probability, final_actions, fold_rows


def evaluate_actions(
    frame: pd.DataFrame,
    rejected: pd.DataFrame,
    actions: np.ndarray,
    candidate_errors: np.ndarray,
) -> dict[str, Any]:
    action_by_row = dict(zip(rejected["row_id"].map(str), actions.tolist(), strict=True))
    error_by_row = dict(zip(rejected["row_id"].map(str), candidate_errors.tolist(), strict=True))
    errors = ref_chars = false_accepts = added_false_accepts = rescued_positive = 0
    action_counts = Counter()
    saved_chars = 0
    for row in frame.to_dict("records"):
        is_positive = row["split"] == "pos"
        rejected_row = bool(row["v5_rejected"])
        action = action_by_row.get(str(row["row_id"]), ACTION_REJECT)
        action_counts[f"{row['split']}:{ACTION_NAMES[action]}"] += 1
        if is_positive:
            baseline_error = int(row["v5_errors"])
            row_error = baseline_error
            if rejected_row:
                row_error = int(error_by_row[str(row["row_id"])][action])
                if action != ACTION_REJECT:
                    rescued_positive += 1
                    saved_chars += baseline_error - row_error
            errors += row_error
            ref_chars += len(normalize_text(str(row.get("reference_text") or "")))
        else:
            accepted = (not rejected_row) or action != ACTION_REJECT
            false_accepts += int(accepted)
            added_false_accepts += int(rejected_row and action != ACTION_REJECT)
    cer = errors / ref_chars
    rr = 1.0 - false_accepts / 474.0
    return {
        "errors": errors,
        "ref_chars": ref_chars,
        "cer": cer,
        "rr": rr,
        "quality_score": 0.5 * (1.0 - cer) + 0.5 * rr,
        "false_accepts": false_accepts,
        "added_false_accepts": added_false_accepts,
        "rescued_positive_rows": rescued_positive,
        "saved_error_chars": saved_chars,
        "saved_chars_per_added_false_accept": None if added_false_accepts == 0 else saved_chars / added_false_accepts,
        "action_counts": dict(sorted(action_counts.items())),
    }


def majority_actions(action_runs: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(action_runs)
    result = np.zeros(stacked.shape[1], dtype=np.int64)
    for index in range(stacked.shape[1]):
        counts = Counter(stacked[:, index].tolist())
        result[index] = max(range(3), key=lambda action: (counts[action], -action))
    return result


def paired_cluster_bootstrap(
    frame: pd.DataFrame,
    rejected: pd.DataFrame,
    actions: np.ndarray,
    candidate_errors: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    action_by_row = dict(zip(rejected["row_id"].map(str), actions.tolist(), strict=True))
    error_by_row = dict(zip(rejected["row_id"].map(str), candidate_errors.tolist(), strict=True))
    cluster_rows: dict[str, list[dict[str, Any]]] = {}
    for row in frame.to_dict("records"):
        cluster_rows.setdefault(str(row.get("cluster_id") or row["row_id"]), []).append(row)
    aggregates: list[tuple[int, int, int, int, int, int]] = []
    for rows in cluster_rows.values():
        base_errors = cand_errors = chars = base_fa = cand_fa = neg_count = 0
        for row in rows:
            rejected_row = bool(row["v5_rejected"])
            if row["split"] == "pos":
                base = int(row["v5_errors"])
                action = action_by_row.get(str(row["row_id"]), ACTION_REJECT)
                cand = base if not rejected_row else int(error_by_row[str(row["row_id"])][action])
                base_errors += base
                cand_errors += cand
                chars += len(normalize_text(str(row.get("reference_text") or "")))
            else:
                action = action_by_row.get(str(row["row_id"]), ACTION_REJECT)
                base_accept = int(not rejected_row)
                cand_accept = int((not rejected_row) or action != ACTION_REJECT)
                base_fa += base_accept
                cand_fa += cand_accept
                neg_count += 1
        aggregates.append((base_errors, cand_errors, chars, base_fa, cand_fa, neg_count))
    matrix = np.asarray(aggregates, dtype=np.int64)
    rng = np.random.default_rng(seed)
    deltas = np.zeros(iterations, dtype=np.float64)
    for iteration in range(iterations):
        sample = rng.integers(0, len(matrix), len(matrix))
        totals = matrix[sample].sum(axis=0)
        if totals[2] <= 0 or totals[5] <= 0:
            continue
        base_quality = 0.5 * (1.0 - totals[0] / totals[2]) + 0.5 * (1.0 - totals[3] / totals[5])
        cand_quality = 0.5 * (1.0 - totals[1] / totals[2]) + 0.5 * (1.0 - totals[4] / totals[5])
        deltas[iteration] = cand_quality - base_quality
    low, high = np.quantile(deltas, [0.025, 0.975])
    sizes = [len(rows) for rows in cluster_rows.values()]
    return {
        "iterations": iterations,
        "seed": seed,
        "cluster_count": len(cluster_rows),
        "singleton_cluster_fraction": float(np.mean(np.asarray(sizes) == 1)),
        "quality_delta_mean": float(deltas.mean()),
        "quality_delta_ci95": [float(low), float(high)],
        "probability_delta_le_zero": float(np.mean(deltas <= 0.0)),
        "grouping_limitation": "wake-embedding clusters are nearly sample-level and are not verified speaker identities",
    }


def fit_full_models(
    features: np.ndarray,
    presence: np.ndarray,
    source: np.ndarray,
    groups: np.ndarray,
    candidate_errors: np.ndarray,
    fire_guards: np.ndarray,
    separated_guards: np.ndarray,
    candidate: dict[str, Any],
    folds: int,
    seed: int,
    false_accept_cost_chars: float,
    threshold_quantiles: int,
) -> tuple[Pipeline, Pipeline, float, dict[str, Any]]:
    indices = np.arange(len(presence))
    oof_presence, oof_source = oof_predictions(features, presence, source, groups, indices, folds, seed)
    proposed = source_actions(str(candidate["source_policy"]), oof_source, fire_guards, separated_guards)
    threshold, selection = select_threshold(
        oof_presence,
        proposed,
        presence,
        candidate_errors,
        indices,
        int(candidate["maximum_inner_added_false_accepts"]),
        false_accept_cost_chars,
        threshold_quantiles,
    )
    return (
        fit_presence(features, presence, indices, seed + 100),
        fit_source(features, presence, source, indices, seed + 200),
        threshold,
        selection,
    )


def resolve_input_paths(protocol: dict[str, Any], protocol_path: Path) -> list[Path]:
    paths = [protocol_path]
    for key, value in protocol["inputs"].items():
        path = Path(value)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if key.endswith("_dir"):
            paths.extend(sorted(path.glob("*.npz")))
        else:
            paths.append(path)
    for value in protocol["promotion_gate"]["protected_files_unchanged"]:
        paths.append(REPO_ROOT / value)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing P0n inputs: {missing}")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="V30 P0n online-only three-way selector nested CV")
    parser.add_argument("--protocol", default="configs/v30_p0n_three_way_selector_cv.json")
    parser.add_argument("--output", default="")
    parser.add_argument("--bootstrap-iters", type=int, default=0)
    args = parser.parse_args()

    protocol_path = (REPO_ROOT / args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output = Path(args.output).resolve() if args.output else (REPO_ROOT / protocol["output"]["root"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty P0n output root: {output}")
    output.mkdir(parents=True, exist_ok=True)
    input_paths = resolve_input_paths(protocol, protocol_path)
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    protected = [(REPO_ROOT / value).resolve() for value in protocol["promotion_gate"]["protected_files_unchanged"]]

    frame = load_joined(protocol)
    rejected = frame[frame["v5_rejected"]].copy().reset_index(drop=True)
    eres_scores = load_score_shards(Path(protocol["inputs"]["eres_score_dir"]))
    campp_scores = load_score_shards(Path(protocol["inputs"]["campp_score_dir"]))
    expected_row_ids = set(rejected["row_id"].map(str))
    if set(eres_scores) != expected_row_ids or set(campp_scores) != expected_row_ids:
        raise RuntimeError("score shard row IDs do not exactly match frozen V5 rejected rows")
    features, fire_texts, separated_texts, fire_guards, separated_guards = build_online_features(
        rejected, eres_scores, campp_scores
    )
    presence, source, candidate_errors, groups = offline_targets(
        rejected, fire_texts, separated_texts, fire_guards, separated_guards
    )
    baseline = evaluate_actions(frame, rejected, np.zeros(len(rejected), dtype=np.int64), candidate_errors)
    if baseline["errors"] != 3748 or baseline["ref_chars"] != 9512 or baseline["false_accepts"] != 33:
        raise RuntimeError(f"baseline mismatch: {baseline}")

    validation = protocol["validation"]
    outer_folds = int(validation["outer_folds"])
    inner_folds = int(validation["inner_folds"])
    seeds = [int(value) for value in validation["outer_seeds"]]
    false_accept_cost_chars = float(validation["false_accept_cost_chars"])
    threshold_quantiles = int(validation["threshold_grid_quantiles"])
    bootstrap_iterations = int(args.bootstrap_iters or validation["bootstrap_iterations"])
    all_fold_rows: list[dict[str, Any]] = []
    all_oof_rows: list[dict[str, Any]] = []
    all_repeat_rows: list[dict[str, Any]] = []
    candidate_summaries: dict[str, Any] = {}
    candidate_actions: dict[str, list[np.ndarray]] = {}

    for candidate in validation["candidate_policies"]:
        candidate_id = str(candidate["id"])
        action_runs: list[np.ndarray] = []
        repeat_metrics: list[dict[str, Any]] = []
        for seed in seeds:
            probability, source_probability, actions, fold_rows = nested_repeat(
                features,
                presence,
                source,
                groups,
                candidate_errors,
                fire_guards,
                separated_guards,
                candidate,
                outer_folds,
                inner_folds,
                seed,
                false_accept_cost_chars,
                threshold_quantiles,
            )
            all_fold_rows.extend(fold_rows)
            action_runs.append(actions)
            result = evaluate_actions(frame, rejected, actions, candidate_errors)
            result.update({"candidate": candidate_id, "seed": seed})
            repeat_metrics.append(result)
            all_repeat_rows.append(result)
            for index, row in rejected.iterrows():
                all_oof_rows.append(
                    {
                        "candidate": candidate_id,
                        "seed": seed,
                        "row_id": row["row_id"],
                        "cluster_id": row["cluster_id"],
                        "presence_probability": probability[index],
                        "source_reject_probability": source_probability[index, ACTION_REJECT],
                        "source_firered_probability": source_probability[index, ACTION_FIRERED_RAW],
                        "source_separated_probability": source_probability[index, ACTION_SEPARATED],
                        "selected_action": ACTION_NAMES[int(actions[index])],
                    }
                )
        consensus = majority_actions(action_runs)
        consensus_metrics = evaluate_actions(frame, rejected, consensus, candidate_errors)
        bootstrap = paired_cluster_bootstrap(
            frame,
            rejected,
            consensus,
            candidate_errors,
            bootstrap_iterations,
            int(validation["bootstrap_seed"]),
        )
        mean_cer = float(np.mean([row["cer"] for row in repeat_metrics]))
        mean_rr = float(np.mean([row["rr"] for row in repeat_metrics]))
        mean_quality = float(np.mean([row["quality_score"] for row in repeat_metrics]))
        mean_added_fa = float(np.mean([row["added_false_accepts"] for row in repeat_metrics]))
        gates = {
            "all_repeats_quality_score_above_v5": all(
                row["quality_score"] > baseline["quality_score"] for row in repeat_metrics
            ),
            "mean_absolute_cer_improvement_ge_min": baseline["cer"] - mean_cer
            >= float(protocol["promotion_gate"]["mean_absolute_cer_improvement_min"]),
            "mean_rr_ge_min": mean_rr >= float(protocol["promotion_gate"]["mean_rr_min"]),
            "mean_added_false_accepts_le_max": mean_added_fa
            <= float(protocol["promotion_gate"]["mean_added_false_accepts_max"]),
            "paired_cluster_bootstrap_quality_ci_low_gt_zero": bootstrap["quality_delta_ci95"][0] > 0.0,
            "online_schema_has_no_forbidden_fields": True,
        }
        candidate_summaries[candidate_id] = {
            "candidate": candidate,
            "mean_metrics": {
                "cer": mean_cer,
                "rr": mean_rr,
                "quality_score": mean_quality,
                "added_false_accepts": mean_added_fa,
                "absolute_cer_improvement": baseline["cer"] - mean_cer,
            },
            "repeat_metrics": repeat_metrics,
            "consensus_metrics_diagnostic": consensus_metrics,
            "paired_cluster_bootstrap_consensus_diagnostic": bootstrap,
            "gates": gates,
            "go": all(gates.values()),
        }
        candidate_actions[candidate_id] = action_runs

    ranked = sorted(
        candidate_summaries,
        key=lambda candidate_id: (
            candidate_summaries[candidate_id]["go"],
            candidate_summaries[candidate_id]["mean_metrics"]["quality_score"],
            -candidate_summaries[candidate_id]["mean_metrics"]["added_false_accepts"],
        ),
        reverse=True,
    )
    selected_id = ranked[0]
    selected_candidate = next(item for item in validation["candidate_policies"] if item["id"] == selected_id)
    presence_model, source_model, final_threshold, final_selection = fit_full_models(
        features,
        presence,
        source,
        groups,
        candidate_errors,
        fire_guards,
        separated_guards,
        selected_candidate,
        outer_folds,
        seeds[0] + 9000,
        false_accept_cost_chars,
        threshold_quantiles,
    )
    presence_model_path = output / "p0n_presence_model.joblib"
    source_model_path = output / "p0n_source_model.joblib"
    joblib.dump(presence_model, presence_model_path)
    joblib.dump(source_model, source_model_path)
    policy_path = output / "p0n_final_policy.json"
    atomic_json(
        policy_path,
        {
            "protocol_id": protocol["protocol_id"],
            "status": "A_DEVELOPMENT_MODEL_REQUIRES_DATASET_B_CONFIRMATION"
            if candidate_summaries[selected_id]["go"]
            else "A_DEVELOPMENT_NO_GO_DIAGNOSTIC_MODEL_ONLY",
            "selected_candidate": selected_candidate,
            "feature_names": ONLINE_FEATURE_NAMES,
            "presence_threshold": final_threshold,
            "full_a_oof_selection": final_selection,
            "presence_model_sha256": sha256_file(presence_model_path),
            "source_model_sha256": sha256_file(source_model_path),
            "accepted_policy": "keep_v5",
            "rejected_actions": ACTION_NAMES,
            "commands_from_dev_used_by_selector": False,
        },
    )
    atomic_csv(output / protocol["output"]["fold_rows"], all_fold_rows, list(all_fold_rows[0]))
    atomic_csv(output / protocol["output"]["oof_rows"], all_oof_rows, list(all_oof_rows[0]))
    flattened_repeat_rows = []
    for row in all_repeat_rows:
        flattened = dict(row)
        flattened["action_counts"] = json.dumps(flattened["action_counts"], ensure_ascii=False, sort_keys=True)
        flattened_repeat_rows.append(flattened)
    atomic_csv(
        output / protocol["output"]["repeat_metrics"],
        flattened_repeat_rows,
        list(flattened_repeat_rows[0]),
    )
    experiment_rows = [
        {
            "created_at": utc_now(),
            "candidate": candidate_id,
            **summary["mean_metrics"],
            "decision": "GO" if summary["go"] else "NO_GO",
        }
        for candidate_id, summary in candidate_summaries.items()
    ]
    atomic_csv(output / protocol["output"]["experiment_matrix"], experiment_rows, list(experiment_rows[0]))
    protected_unchanged = all(input_hashes[str(path)] == sha256_file(path) for path in protected)
    overall_go = bool(candidate_summaries[selected_id]["go"] and protected_unchanged)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0N_THREE_WAY_SELECTOR_NESTED_CV_RECEIPT",
        "created_at": utc_now(),
        "status": "A_CV_GO_TO_ISOLATED_B_SUBMISSION_CANDIDATE" if overall_go else "A_CV_NO_GO_KEEP_V5",
        "protocol_id": protocol["protocol_id"],
        "evidence_scope": protocol["evidence_scope"],
        "dataset_a_role": protocol["data_roles"]["dataset_a"],
        "dataset_b_access": 0,
        "rows": len(frame),
        "rejected_rows": len(rejected),
        "rejected_positive_rows": int(presence.sum()),
        "rejected_negative_rows": int((presence == 0).sum()),
        "online_feature_names": ONLINE_FEATURE_NAMES,
        "online_feature_count": len(ONLINE_FEATURE_NAMES),
        "offline_only_fields": ["split", "reference_text", "v5_errors", "source_oracle", "candidate_errors"],
        "source_oracle_counts_positive": {
            ACTION_NAMES[action]: int(((presence == 1) & (source == action)).sum()) for action in range(3)
        },
        "baseline": baseline,
        "candidates": candidate_summaries,
        "selected_candidate": selected_id,
        "selected_candidate_passed": candidate_summaries[selected_id]["go"],
        "final_models": {
            "presence_model": str(presence_model_path),
            "presence_model_sha256": sha256_file(presence_model_path),
            "source_model": str(source_model_path),
            "source_model_sha256": sha256_file(source_model_path),
            "policy": str(policy_path),
            "policy_sha256": sha256_file(policy_path),
        },
        "group_audit": {
            "cluster_count_all_rows": int(frame["cluster_id"].nunique()),
            "cluster_count_rejected": int(rejected["cluster_id"].nunique()),
            "rejected_singleton_cluster_fraction": float(
                np.mean(rejected.groupby("cluster_id").size().to_numpy() == 1)
            ),
            "speaker_disjoint_claim": False,
            "reason": "frozen wake-embedding clusters are not verified real speaker identities",
        },
        "known_v31_engineering_issue": "src/v31b_joint_infer.py passes commands_from_dev.txt despite the V31b protocol saying it is forbidden; P0n selector features do not use that lexicon and P0n does not modify V31b.",
        "protected_files_unchanged": protected_unchanged,
        "input_hashes": input_hashes,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": git_provenance(),
        "formal_v5_modified": False,
        "submission_eligible": overall_go,
    }
    receipt_path = output / protocol["output"]["receipt"]
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
