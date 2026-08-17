"""V41 enrollment-anchored sequence tracker and relaxed V5-reject rescue.

The first executable candidate deliberately reuses frozen V30 dual-backbone
score caches.  It replaces a hard conjunction of per-window thresholds with a
calibrated, permutation-invariant presence head.  Track identity is decoded by
a four-state beam search whose transition score uses overlap continuity rather
than the separator's anonymous track number.

The legacy LibriSpeech evaluation split has already been observed by older
experiments, so its result is exploratory.  Dataset-A labels are unavailable to
``fit-legacy`` and ``seal-a``; only ``evaluate-a`` joins the sealed prediction
with the evaluation key.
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
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.metrics import cer_counts, normalize_text


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v41_enrollment_anchored_tracker_protocol.json"
STATE_T0 = 0
STATE_T1 = 1
STATE_OFF = 2
STATE_UNKNOWN = 3
STATE_NAMES = ("TARGET_TRACK_0", "TARGET_TRACK_1", "OFF", "UNKNOWN")
CONTROL_RE = re.compile(r"<\|[^|]+\|>")
INVALID_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9%℃°一二三四五六七八九十百千万点负上下左右前后\s]")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, value: Any, *, refuse_existing: bool = True) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, refuse_existing: bool = True) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def git_provenance() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8").strip()

    status = run("status", "--short")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
    }


def verify_protocol(protocol_path: Path) -> dict[str, Any]:
    protocol = read_json(protocol_path.resolve())
    if protocol.get("protocol_id") != "XH-202615-V41-enrollment-anchored-tracker-legacy-external-v1":
        raise RuntimeError("unexpected V41 protocol id")
    if protocol["evidence_boundary"]["dataset_a_labels_before_prediction_seal"] != 0:
        raise RuntimeError("V41 Dataset-A isolation boundary drift")
    for section in ("legacy_external", "a_shadow"):
        values = protocol[section]
        for key, expected in values.items():
            if not key.endswith("_sha256"):
                continue
            source_key = key[:-7]
            if source_key not in values:
                raise RuntimeError(f"missing path for {section}.{key}")
            path = resolve(values[source_key])
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256_file(path)
            if actual != str(expected).upper():
                raise RuntimeError(f"hash mismatch for {path}: {actual} != {expected}")
    for name, expected in protocol["protected_files"].items():
        path = resolve(name)
        actual = sha256_file(path)
        if actual != str(expected).upper():
            raise RuntimeError(f"protected file drift: {path}: {actual} != {expected}")
    return protocol


def output_root(protocol: dict[str, Any]) -> Path:
    root = resolve(protocol["output"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    return root


FEATURE_NAMES = (
    "eres_max_mean", "eres_max_median", "eres_max_min", "eres_max_max", "eres_max_top2_mean",
    "campp_max_mean", "campp_max_median", "campp_max_min", "campp_max_max", "campp_max_top2_mean",
    "eres_margin_mean", "eres_margin_min", "campp_margin_mean", "campp_margin_min",
    "backbone_agreement_mean", "backbone_agreement_count", "max_product_mean", "max_minimum_mean",
    "eres_window_0", "eres_window_1", "eres_window_2",
    "campp_window_0", "campp_window_1", "campp_window_2",
)


def presence_features(eres: np.ndarray, campp: np.ndarray) -> np.ndarray:
    """Return 24 permutation-invariant row features for three two-track windows."""
    eres = np.asarray(eres, dtype=np.float64)
    campp = np.asarray(campp, dtype=np.float64)
    if eres.shape != campp.shape or eres.ndim != 3 or eres.shape[1:] != (3, 2):
        raise ValueError(f"expected [rows,3,2] score tensors, got {eres.shape} and {campp.shape}")
    emax = eres.max(axis=2)
    cmax = campp.max(axis=2)
    emin = eres.min(axis=2)
    cmin = campp.min(axis=2)
    agreement = (eres.argmax(axis=2) == campp.argmax(axis=2)).astype(np.float64)
    result = np.column_stack(
        [
            emax.mean(axis=1), np.median(emax, axis=1), emax.min(axis=1), emax.max(axis=1),
            np.sort(emax, axis=1)[:, -2:].mean(axis=1),
            cmax.mean(axis=1), np.median(cmax, axis=1), cmax.min(axis=1), cmax.max(axis=1),
            np.sort(cmax, axis=1)[:, -2:].mean(axis=1),
            (emax - emin).mean(axis=1), (emax - emin).min(axis=1),
            (cmax - cmin).mean(axis=1), (cmax - cmin).min(axis=1),
            agreement.mean(axis=1), agreement.sum(axis=1), (emax * cmax).mean(axis=1),
            np.minimum(emax, cmax).mean(axis=1),
            emax[:, 0], emax[:, 1], emax[:, 2], cmax[:, 0], cmax[:, 1], cmax[:, 2],
        ]
    )
    if result.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("presence feature contract drift")
    return result.astype(np.float32)


@dataclass(frozen=True)
class TrackerResult:
    path: tuple[int, ...]
    path_names: tuple[str, ...]
    score: float
    second_score: float
    top2_margin: float
    abstain: bool
    target_windows: int


def overlap_continuity(tracks: np.ndarray, starts: Sequence[int]) -> np.ndarray:
    """Absolute overlap correlation for every adjacent anonymous-track pair."""
    tracks = np.asarray(tracks, dtype=np.float32)
    if tracks.ndim != 3 or tracks.shape[1] != 2:
        raise ValueError(f"expected [windows,2,samples] tracks, got {tracks.shape}")
    if len(starts) != len(tracks):
        raise ValueError("window starts and track count differ")
    matrices = np.zeros((max(0, len(tracks) - 1), 2, 2), dtype=np.float32)
    for window in range(len(tracks) - 1):
        delta = int(starts[window + 1]) - int(starts[window])
        overlap = tracks.shape[-1] - delta
        if overlap <= 0:
            continue
        for previous in range(2):
            left = tracks[window, previous, -overlap:].astype(np.float64)
            left -= left.mean()
            left_norm = float(np.linalg.norm(left))
            for current in range(2):
                right = tracks[window + 1, current, :overlap].astype(np.float64)
                right -= right.mean()
                denominator = left_norm * float(np.linalg.norm(right))
                matrices[window, previous, current] = abs(float(left @ right / denominator)) if denominator > 1e-10 else 0.0
    return matrices


def _target_emissions(eres: np.ndarray, campp: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    eres = np.asarray(eres, dtype=np.float64)
    campp = np.asarray(campp, dtype=np.float64)
    if eres.shape != campp.shape or eres.ndim != 2 or eres.shape[1] != 2:
        raise ValueError("tracker scores must have shape [windows,2]")
    values = (
        float(cfg["eres_weight"]) * (eres - float(cfg["eres_center"])) / float(cfg["eres_scale"])
        + float(cfg["campp_weight"]) * (campp - float(cfg["campp_center"])) / float(cfg["campp_scale"])
    )
    for window in range(len(values)):
        # A tied argmax has no speaker evidence.  Giving NumPy's track-0 tie
        # break an agreement bonus would violate separator permutation
        # invariance and would turn an ambiguous top-2 path into false
        # confidence.
        unique_eres = not np.isclose(eres[window, 0], eres[window, 1])
        unique_campp = not np.isclose(campp[window, 0], campp[window, 1])
        if unique_eres and unique_campp and int(np.argmax(eres[window])) == int(np.argmax(campp[window])):
            values[window, int(np.argmax(eres[window]))] += float(cfg["dual_backbone_agreement_bonus"])
    return values


def decode_tracker(
    eres: np.ndarray,
    campp: np.ndarray,
    cfg: dict[str, Any],
    *,
    continuity: np.ndarray | None = None,
    activity: np.ndarray | None = None,
) -> TrackerResult:
    """Decode TARGET(track), OFF and UNKNOWN with top-2 beam evidence."""
    target = _target_emissions(eres, campp, cfg)
    windows = target.shape[0]
    if continuity is None:
        continuity = np.zeros((max(0, windows - 1), 2, 2), dtype=np.float32)
    continuity = np.asarray(continuity, dtype=np.float64)
    if continuity.shape != (max(0, windows - 1), 2, 2):
        raise ValueError("continuity shape mismatch")
    if activity is None:
        activity = np.ones((windows, 2), dtype=np.float64)
    activity = np.asarray(activity, dtype=np.float64)
    if activity.shape != (windows, 2):
        raise ValueError("activity shape mismatch")
    target = target + np.where(activity >= 0.003, 0.0, -0.75)

    emissions = np.zeros((windows, 4), dtype=np.float64)
    emissions[:, :2] = target
    high = target.max(axis=1)
    ambiguity = np.abs(target[:, 0] - target[:, 1])
    emissions[:, STATE_OFF] = float(cfg["off_emission"]) - np.maximum(high, 0.0) * 0.25
    emissions[:, STATE_UNKNOWN] = (
        float(cfg["unknown_emission_bias"])
        + float(cfg["unknown_ambiguity_scale"]) * np.maximum(high, 0.0)
        - ambiguity
    )

    beam: list[tuple[float, tuple[int, ...]]] = [(float(emissions[0, state]), (state,)) for state in range(4)]
    width = int(cfg["beam_width"])
    for window in range(1, windows):
        candidates: list[tuple[float, tuple[int, ...]]] = []
        for score, path in beam:
            previous = path[-1]
            for current in range(4):
                transition = 0.0
                if previous < 2 and current < 2:
                    transition += float(cfg["overlap_continuity_weight"]) * float(continuity[window - 1, previous, current])
                elif previous < 2 and current == STATE_OFF:
                    transition -= float(cfg["target_to_off_penalty"])
                elif previous == STATE_OFF and current < 2:
                    transition -= float(cfg["off_to_target_penalty"])
                if previous == STATE_UNKNOWN or current == STATE_UNKNOWN:
                    transition -= float(cfg["unknown_transition_penalty"])
                candidates.append((score + transition + float(emissions[window, current]), path + (current,)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = candidates[:width]
    best = beam[0]
    second = next((item for item in beam[1:] if item[1] != best[1]), (float("-inf"), ()))
    margin = float(best[0] - second[0])
    return TrackerResult(
        path=best[1],
        path_names=tuple(STATE_NAMES[state] for state in best[1]),
        score=float(best[0]),
        second_score=float(second[0]),
        top2_margin=margin,
        abstain=margin < float(cfg["top2_margin_abstain_below"]),
        target_windows=sum(state < 2 for state in best[1]),
    )


def load_dev_features(protocol: dict[str, Any]) -> dict[str, np.ndarray]:
    cfg = protocol["legacy_external"]
    files = sorted(resolve(cfg["development_feature_root"]).glob(cfg["development_feature_glob"]))
    if not files:
        raise FileNotFoundError("V41 development feature shards")
    keys = ("recipe_ids", "conditions", "enrolled_speaker_ids", "presence", "eres_scores", "campp_scores", "oracle_track")
    result: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for path in files:
        with np.load(path, allow_pickle=False) as payload:
            for key in keys:
                result[key].append(payload[key])
    return {key: np.concatenate(values, axis=0) for key, values in result.items()}


def load_score_cache(root: Path, *, include_tracks: bool = False) -> dict[str, np.ndarray]:
    result: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for separation_path in sorted((root / "separation_shards").glob("*.npz")):
        eres_path = root / "eres_score_shards" / separation_path.name
        campp_path = root / "campp_score_shards" / separation_path.name
        if not eres_path.is_file() or not campp_path.is_file():
            raise FileNotFoundError(f"missing score shard for {separation_path.name}")
        with np.load(separation_path, allow_pickle=False) as sep, np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            if not np.array_equal(sep["row_ids"], eres["row_ids"]) or not np.array_equal(sep["row_ids"], campp["row_ids"]):
                raise RuntimeError(f"cache row mismatch: {separation_path}")
            result["row_ids"].append(sep["row_ids"])
            result["eres_scores"].append(eres["scores"])
            result["campp_scores"].append(campp["scores"])
            for key in ("conditions", "presence", "oracle_track"):
                if key in sep.files:
                    result[key].append(sep[key])
            if include_tracks:
                result["tracks"].append(sep["tracks"])
    if not result:
        raise FileNotFoundError(f"no score cache at {root}")
    return {key: np.concatenate(values, axis=0) for key, values in result.items()}


def _sigmoid(logit: np.ndarray) -> np.ndarray:
    clipped = np.clip(logit, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def load_head(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key].copy() for key in payload.files}


def head_probability(head: dict[str, Any], features: np.ndarray) -> np.ndarray:
    scaled = (np.asarray(features, dtype=np.float64) - head["mean"]) / head["scale"]
    return _sigmoid(scaled @ head["coef"] + float(head["intercept"]))


def binary_metrics(probability: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=bool)
    accepted = probability >= threshold
    positive = labels
    negative = ~labels
    return {
        "threshold": float(threshold),
        "rows": int(len(labels)),
        "target_present": int(positive.sum()),
        "target_absent": int(negative.sum()),
        "true_accepts": int(np.sum(accepted & positive)),
        "false_accepts": int(np.sum(accepted & negative)),
        "target_recall": float(np.mean(accepted[positive])) if np.any(positive) else None,
        "fpr": float(np.mean(accepted[negative])) if np.any(negative) else None,
        "equal_presence_quality": float(0.5 * np.mean(accepted[positive]) + 0.5 * np.mean(~accepted[negative])) if np.any(positive) and np.any(negative) else None,
    }


def cp_upper_one_sided(false_accepts: int, total: int, confidence: float = 0.95) -> float:
    if total <= 0:
        return float("nan")
    if false_accepts >= total:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(confidence, false_accepts + 1, total - false_accepts))


def _track_diagnostics(data: dict[str, np.ndarray], accepted: np.ndarray, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    starts = list(map(int, cfg["chunk_start_samples"]))
    rows: list[dict[str, Any]] = []
    correct = total = chosen = transition_error = transition_total = 0
    for index, row_id in enumerate(data["row_ids"].astype(str)):
        tracks = data["tracks"][index]
        continuity = overlap_continuity(tracks, starts)
        activity = np.sqrt(np.mean(np.square(tracks.astype(np.float64)), axis=2) + 1e-12)
        result = decode_tracker(data["eres_scores"][index], data["campp_scores"][index], cfg, continuity=continuity, activity=activity)
        record = {
            "row_id": row_id,
            "accepted": bool(accepted[index]),
            "tracker_path": list(result.path_names),
            "tracker_top2_margin": result.top2_margin,
            "tracker_abstain": result.abstain,
        }
        if "oracle_track" in data:
            oracle = data["oracle_track"][index]
            for window, state in enumerate(result.path):
                if not accepted[index] or state >= 2 or int(oracle[window]) < 0:
                    continue
                chosen += 1
                total += 1
                correct += int(state == int(oracle[window]))
            for window in range(1, len(result.path)):
                if not accepted[index] or result.path[window - 1] >= 2 or result.path[window] >= 2:
                    continue
                if int(oracle[window - 1]) < 0 or int(oracle[window]) < 0:
                    continue
                transition_total += 1
                predicted_switch = result.path[window - 1] != result.path[window]
                oracle_switch = int(oracle[window - 1]) != int(oracle[window])
                transition_error += int(predicted_switch != oracle_switch)
        rows.append(record)
    return rows, {
        "selected_target_windows": chosen,
        "selected_target_identity_correct": correct,
        "selected_target_identity_precision": float(correct / total) if total else None,
        "valid_selected_target_windows": total,
        "track_switch_error_rate": float(transition_error / transition_total) if transition_total else None,
        "track_switch_error_count": transition_error,
        "valid_target_transitions": transition_total,
    }


def fit_legacy(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    receipt_path = root / protocol["output"]["legacy_receipt"]
    freeze_path = root / protocol["output"]["freeze_receipt"]
    if receipt_path.exists() and freeze_path.exists():
        return read_json(receipt_path)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    dev = load_dev_features(protocol)
    external = load_score_cache(resolve(protocol["legacy_external"]["evaluation_root"]), include_tracks=True)
    dev_features = presence_features(dev["eres_scores"], dev["campp_scores"])
    external_features = presence_features(external["eres_scores"], external["campp_scores"])
    dev_labels = dev["presence"] > 0.5
    external_labels = external["presence"] > 0.5
    cfg = protocol["presence_head"]
    scaler = StandardScaler()
    dev_scaled = scaler.fit_transform(dev_features)
    classifier = LogisticRegression(
        C=float(cfg["C"]),
        class_weight={0: float(cfg["negative_class_weight"]), 1: float(cfg["positive_class_weight"])},
        max_iter=3000,
        solver="lbfgs",
        random_state=int(cfg["random_seed"]),
    )
    classifier.fit(dev_scaled, dev_labels.astype(np.int8))
    if classifier.coef_.shape != (1, len(FEATURE_NAMES)):
        raise RuntimeError("unexpected V41 logistic head shape")
    dev_probability = classifier.predict_proba(dev_scaled)[:, 1]
    quantile = 1.0 - float(cfg["negative_fpr_quantile"])
    threshold = float(np.quantile(dev_probability[~dev_labels], quantile, method="higher"))
    head_path = root / protocol["output"]["head"]
    atomic_npz(
        head_path,
        mean=scaler.mean_.astype(np.float64),
        scale=scaler.scale_.astype(np.float64),
        coef=classifier.coef_[0].astype(np.float64),
        intercept=np.asarray(classifier.intercept_[0], dtype=np.float64),
        threshold=np.asarray(threshold, dtype=np.float64),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    head = load_head(head_path)
    external_probability = head_probability(head, external_features)
    accepted = external_probability >= threshold
    tracker_rows, tracker_metrics = _track_diagnostics(external, accepted, protocol["tracker"])
    predictions: list[dict[str, Any]] = []
    for index, tracker in enumerate(tracker_rows):
        predictions.append(
            {
                **tracker,
                "condition": str(external["conditions"][index]),
                "target_present": bool(external_labels[index]),
                "presence_probability": float(external_probability[index]),
            }
        )
    prediction_path = root / protocol["output"]["legacy_predictions"]
    atomic_jsonl(prediction_path, predictions)
    by_condition = {}
    for condition in sorted(set(external["conditions"].astype(str).tolist())):
        mask = external["conditions"].astype(str) == condition
        by_condition[condition] = {
            "rows": int(mask.sum()),
            "accepted": int(np.sum(accepted[mask])),
            "accept_rate": float(np.mean(accepted[mask])),
        }
    external_metrics = binary_metrics(external_probability, external_labels, threshold)
    negative_total = int((~external_labels).sum())
    external_metrics["fpr_cp_upper_95_one_sided"] = cp_upper_one_sided(external_metrics["false_accepts"], negative_total)
    external_metrics["by_condition"] = by_condition
    external_metrics.update(tracker_metrics)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41_LEGACY_EXTERNAL_EXPLORATION_RECEIPT",
        "status": "LEGACY_EXTERNAL_EXPLORATION_COMPLETE_NOT_CONFIRMATORY",
        "created_at": utc_now(),
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "head": {"path": str(head_path), "sha256": sha256_file(head_path), "threshold": threshold, "features": list(FEATURE_NAMES)},
        "development_metrics": binary_metrics(dev_probability, dev_labels, threshold),
        "legacy_evaluation_metrics": external_metrics,
        "legacy_predictions": {"path": str(prediction_path), "sha256": sha256_file(prediction_path), "rows": len(predictions)},
        "dataset_a_audio_reads": 0,
        "dataset_a_label_joins": 0,
        "interpretation": "The head and threshold use legacy dev only; the evaluation split was observed by older V30 work, so this is exploratory evidence and not a fresh generalization claim.",
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt)
    freeze = {
        "schema_version": 1,
        "artifact_type": "V41_CANDIDATE_FREEZE_RECEIPT",
        "status": "V41_SINGLE_CANDIDATE_FROZEN_FOR_DIAGNOSTIC_A_SHADOW",
        "created_at": utc_now(),
        "protocol_sha256": receipt["protocol_sha256"],
        "runner_sha256": receipt["runner_sha256"],
        "head": receipt["head"],
        "candidate_policy": protocol["a_shadow"]["candidate_policy"],
        "legacy_external_metrics": external_metrics,
        "dataset_a_audio_reads": 0,
        "dataset_a_label_joins": 0,
        "formal_default_modified": False,
        "scientific_boundary": "Diagnostic A shadow authorized by the active user goal; legacy external test is not represented as untouched confirmation.",
        "git": git_provenance(),
    }
    atomic_json(freeze_path, freeze)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "legacy_external", "commit": receipt["git"]["commit"],
        "threshold": threshold, "target_recall": external_metrics["target_recall"], "fpr": external_metrics["fpr"],
        "cer": "NA", "rr": "NA", "decision": freeze["status"],
    })
    return receipt


def guarded_text(text: str) -> tuple[str, bool, str]:
    value = CONTROL_RE.sub("", str(text or ""))
    value = re.sub(r"\s+", "", value).strip()
    normalized = normalize_text(value)
    if not normalized:
        return "", False, "empty"
    if INVALID_RE.search(value):
        return "", False, "invalid_character"
    for size in range(1, min(12, len(normalized) // 2 + 1)):
        suffix = normalized[-size:]
        if len(suffix) * 3 <= len(normalized) and normalized.endswith(suffix * 3):
            return "", False, "repetition"
    return value, True, "pass"


def seal_a(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    freeze_path = root / protocol["output"]["freeze_receipt"]
    if not freeze_path.is_file():
        raise RuntimeError("V41 candidate is not frozen")
    freeze = read_json(freeze_path)
    head_path = Path(freeze["head"]["path"])
    if sha256_file(head_path) != freeze["head"]["sha256"]:
        raise RuntimeError("V41 frozen head hash drift")
    head = load_head(head_path)
    threshold = float(head["threshold"])
    cache = load_score_cache(resolve(protocol["a_shadow"]["cache_root"]), include_tracks=True)
    features = presence_features(cache["eres_scores"], cache["campp_scores"])
    probability = head_probability(head, features)
    accepted = probability >= threshold
    tracker_rows, _ = _track_diagnostics(cache, accepted, protocol["tracker"])
    gate: dict[str, dict[str, Any]] = {}
    diagnostics: list[dict[str, Any]] = []
    for index, row_id in enumerate(cache["row_ids"].astype(str)):
        gate[row_id] = {"accepted": bool(accepted[index]), "probability": float(probability[index])}
        diagnostics.append(
            {
                "row_id": row_id,
                "presence_probability": float(probability[index]),
                "accepted": bool(accepted[index]),
                "tracker_path": tracker_rows[index]["tracker_path"],
                "tracker_top2_margin": tracker_rows[index]["tracker_top2_margin"],
                "tracker_abstain": tracker_rows[index]["tracker_abstain"],
            }
        )
    v5_rows = read_jsonl(resolve(protocol["a_shadow"]["v5_neutral"]))
    firered = {str(row["row_id"]): row for row in read_jsonl(resolve(protocol["a_shadow"]["firered_raw"]))}
    predictions: list[dict[str, Any]] = []
    rescued = guard_failed = missing_cache = 0
    for row in v5_rows:
        row_id = str(row["row_id"])
        text = str(row.get("v5_text", "") or "")
        source = "v5"
        if bool(row.get("v5_rejected", False)):
            decision = gate.get(row_id)
            if decision is None:
                missing_cache += 1
                source = "v5_fallback_missing_cache"
            elif decision["accepted"]:
                candidate, ok, _ = guarded_text(str(firered.get(row_id, {}).get("text", "")))
                if ok:
                    text = candidate
                    source = "v41_presence_firered_raw"
                    rescued += 1
                else:
                    source = "v5_fallback_text_guard"
                    guard_failed += 1
        predictions.append({"row_id": row_id, "text": text, "source": source})
    forbidden = set(protocol["a_shadow"]["prediction_forbidden_fields"])
    if any(forbidden & set(row) for row in predictions):
        raise RuntimeError("forbidden field in V41 A prediction")
    prediction_path = root / protocol["output"]["a_predictions"]
    diagnostic_path = root / protocol["output"]["a_neutral_diagnostics"]
    atomic_jsonl(diagnostic_path, diagnostics)
    atomic_jsonl(prediction_path, predictions)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41_A_SHADOW_SEAL_RECEIPT",
        "status": "V41_A_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
        "created_at": utc_now(),
        "rows": len(predictions),
        "rejected_branch_cache_rows": len(cache["row_ids"]),
        "gate_accepted": int(accepted.sum()),
        "rescued_rows": rescued,
        "guard_failed_rows": guard_failed,
        "missing_cache_rows": missing_cache,
        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path), "fields": ["row_id", "text", "source"]},
        "neutral_diagnostics": {"path": str(diagnostic_path), "sha256": sha256_file(diagnostic_path)},
        "freeze_receipt": {"path": str(freeze_path), "sha256": sha256_file(freeze_path)},
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_label_joins": 0,
        "formal_default_modified": False,
        "git": git_provenance(),
    }
    atomic_json(root / protocol["output"]["a_seal_receipt"], receipt)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "a_seal", "commit": receipt["git"]["commit"],
        "threshold": threshold, "target_recall": "NA", "fpr": "NA", "cer": "SEALED", "rr": "SEALED",
        "decision": receipt["status"],
    })
    return receipt


def _system_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    errors = ref_chars = false_accepts = 0
    for row in rows:
        if row["split"] == "pos":
            error, count = cer_counts(row["reference_text"], row[field])
            errors += error
            ref_chars += count
        else:
            false_accepts += int(bool(normalize_text(row[field])))
    negatives = sum(row["split"] == "neg" for row in rows)
    cer = errors / ref_chars
    rr = (negatives - false_accepts) / negatives
    return {
        "errors": errors, "reference_characters": ref_chars, "cer": cer,
        "false_accepts": false_accepts, "negative_rows": negatives, "rr": rr,
        "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
    }


def _bootstrap(rows: list[dict[str, Any]], iterations: int, seed: int) -> dict[str, Any]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["cluster_id"])].append(row)
    keys = np.asarray(sorted(groups))
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        sample = rng.choice(keys, size=len(keys), replace=True)
        selected = [row for key in sample for row in groups[str(key)]]
        base = _system_metrics(selected, "v5_text")
        candidate = _system_metrics(selected, "candidate_text")
        deltas.append(candidate["quality_equal"] - base["quality_equal"])
    values = np.asarray(deltas, dtype=np.float64)
    return {
        "iterations": int(len(values)), "seed": seed, "clusters": int(len(keys)),
        "delta_quality_mean": float(values.mean()),
        "delta_quality_ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "p_delta_le_zero": float(np.mean(values <= 0.0)),
    }


def evaluate_a(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    receipt_path = root / protocol["output"]["a_evaluation_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    seal_path = root / protocol["output"]["a_seal_receipt"]
    seal = read_json(seal_path)
    prediction_path = Path(seal["prediction"]["path"])
    if sha256_file(prediction_path) != seal["prediction"]["sha256"]:
        raise RuntimeError("V41 sealed A prediction hash drift")
    predictions = {str(row["row_id"]): row for row in read_jsonl(prediction_path)}
    v5 = {str(row["row_id"]): str(row.get("v5_text", "") or "") for row in read_jsonl(resolve(protocol["a_shadow"]["v5_neutral"]))}
    keys = read_jsonl(resolve(protocol["evaluation"]["key"]))
    clusters = {str(row["row_id"]): str(row["cluster_id"]) for row in read_jsonl(resolve(protocol["evaluation"]["cluster_assignments"]))}
    joined: list[dict[str, Any]] = []
    for key in keys:
        row_id = str(key["row_id"])
        candidate = predictions[row_id]
        base_text = v5[row_id]
        candidate_text = str(candidate["text"] or "")
        base_error = candidate_error = 0
        ref_chars = 0
        if key["split"] == "pos":
            base_error, ref_chars = cer_counts(key["reference_text"], base_text)
            candidate_error, _ = cer_counts(key["reference_text"], candidate_text)
        joined.append(
            {
                "row_id": row_id, "cluster_id": clusters[row_id], "split": str(key["split"]),
                "reference_text": str(key.get("reference_text", "") or ""), "v5_text": base_text,
                "candidate_text": candidate_text, "source": candidate["source"], "ref_chars": ref_chars,
                "v5_errors": base_error, "candidate_errors": candidate_error,
                "delta_errors": candidate_error - base_error,
            }
        )
    base = _system_metrics(joined, "v5_text")
    candidate = _system_metrics(joined, "candidate_text")
    bootstrap = _bootstrap(joined, int(protocol["evaluation"]["bootstrap_iterations"]), int(protocol["evaluation"]["bootstrap_seed"]))
    detail_path = root / protocol["output"]["a_evaluation_rows"]
    with detail_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(joined[0]))
        writer.writeheader()
        writer.writerows(joined)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41_A_EVALUATION_RECEIPT",
        "status": "V41_A_DIAGNOSTIC_COMPLETE",
        "created_at": utc_now(),
        "v5": base,
        "v41": candidate,
        "delta": {
            "errors": candidate["errors"] - base["errors"],
            "cer": candidate["cer"] - base["cer"],
            "false_accepts": candidate["false_accepts"] - base["false_accepts"],
            "rr": candidate["rr"] - base["rr"],
            "quality_equal": candidate["quality_equal"] - base["quality_equal"],
        },
        "bootstrap": bootstrap,
        "seal": {"path": str(seal_path), "sha256": sha256_file(seal_path)},
        "prediction_sha256": seal["prediction"]["sha256"],
        "evaluation_rows": {"path": str(detail_path), "sha256": sha256_file(detail_path), "rows": len(joined)},
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_label_joins": 1,
        "formal_default_modified": False,
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "a_evaluation", "commit": receipt["git"]["commit"],
        "threshold": float(load_head(root / protocol["output"]["head"])["threshold"]),
        "target_recall": "NA", "fpr": "NA", "cer": candidate["cer"], "rr": candidate["rr"],
        "decision": "CONTINUE" if receipt["delta"]["quality_equal"] > 0 else "NO_GO",
    })
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "fit-legacy", "seal-a", "evaluate-a", "all"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    if args.stage == "verify":
        result = {"status": "V41_PROTOCOL_VERIFIED", "protocol_id": verify_protocol(args.protocol)["protocol_id"]}
    elif args.stage == "fit-legacy":
        result = fit_legacy(args.protocol)
    elif args.stage == "seal-a":
        result = seal_a(args.protocol)
    elif args.stage == "evaluate-a":
        result = evaluate_a(args.protocol)
    else:
        fit_legacy(args.protocol)
        seal_a(args.protocol)
        result = evaluate_a(args.protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
