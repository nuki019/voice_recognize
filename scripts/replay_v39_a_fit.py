"""Refit and replay the explicitly Dataset-A-supervised V39 linear head.

This script is for development-result reproduction only.  It consumes Dataset A
references/error counts and must not be used as a hidden-test inference entry.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


SOURCE_FIELDS = {
    "v5": ("v5_text", "v5_errors"),
    "firered": ("firered_raw_text", "firered_raw_errors"),
    "separated": ("separated_text", "separated_errors"),
}
THRESHOLD = 2.5835953528027225
C_VALUE = 10.0
# The selected threshold is exactly the margin of row_00000817 in the frozen
# run.  A refit can move that equality by a few ulps because BLAS reductions
# are not bit-identical, so preserve the original >= tie decision explicitly.
DECISION_ATOL = 1e-10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_inputs(candidate_csv: Path, embeddings: Path) -> tuple[list[dict[str, str]], np.ndarray, list[list[str]]]:
    with candidate_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    payload = np.load(embeddings)
    features = payload["features"].astype(np.float32)
    row_ids = payload["row_ids"].tolist()
    candidate_sources = [json.loads(value) for value in payload["candidate_sources"].tolist()]
    if len(rows) != 1838 or features.shape != (1838, 2048):
        raise RuntimeError("unexpected frozen V39 input shape")
    if row_ids != [row["row_id"] for row in rows] or len(candidate_sources) != len(rows):
        raise RuntimeError("candidate/embedding row order mismatch")
    return rows, features, candidate_sources


def oracle_targets(rows: list[dict[str, str]], candidate_sources: list[list[str]]) -> np.ndarray:
    targets: list[int] = []
    for row, sources in zip(rows, candidate_sources, strict=True):
        if row["split"] == "neg":
            targets.append(0)
            continue
        best_index = min(range(len(sources)), key=lambda index: int(row[SOURCE_FIELDS[sources[index]][1]]))
        targets.append(best_index + 1)
    return np.asarray(targets, dtype=np.int64)


def decisions_from_logits(candidate_sources: list[list[str]], logits: np.ndarray, classes: np.ndarray) -> list[tuple[bool, str | None, float]]:
    class_to_column = {int(value): index for index, value in enumerate(classes)}
    decisions: list[tuple[bool, str | None, float]] = []
    for index, sources in enumerate(candidate_sources):
        reject_score = float(logits[index, class_to_column[0]])
        candidates = [
            (float(logits[index, class_to_column[position + 1]]), source)
            for position, source in enumerate(sources)
            if position + 1 in class_to_column
        ]
        if not candidates:
            decisions.append((False, None, -math.inf))
            continue
        best_score, source = max(candidates)
        margin = best_score - reject_score
        accepted = margin >= THRESHOLD - DECISION_ATOL
        decisions.append((accepted, source if accepted else None, margin))
    return decisions


def score(rows: list[dict[str, str]], decisions: list[tuple[bool, str | None, float]]) -> dict[str, Any]:
    errors = false_accepts = accepted_positive = 0
    source_counts: dict[str, int] = {}
    for row, (accepted, source, _) in zip(rows, decisions, strict=True):
        if row["split"] == "neg":
            false_accepts += int(accepted)
            continue
        if not accepted or source is None:
            errors += len("".join(char for char in row["reference_text"] if not char.isspace()))
        else:
            errors += int(row[SOURCE_FIELDS[source][1]])
            accepted_positive += 1
            source_counts[source] = source_counts.get(source, 0) + 1
    cer = errors / 9512
    rr = (474 - false_accepts) / 474
    return {
        "errors": errors,
        "reference_characters": 9512,
        "cer": cer,
        "rr": rr,
        "false_accepts": false_accepts,
        "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
        "accepted_positive_rows": accepted_positive,
        "source_counts_positive": source_counts,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rows, features, candidate_sources = load_inputs(args.candidate_csv, args.embeddings)
    targets = oracle_targets(rows, candidate_sources)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    classifier = LogisticRegression(C=C_VALUE, max_iter=3000, solver="lbfgs", random_state=20260817)
    classifier.fit(scaled, targets)
    logits = scaled @ classifier.coef_.T + classifier.intercept_
    decisions = decisions_from_logits(candidate_sources, logits, classifier.classes_)
    metrics = score(rows, decisions)
    if metrics["errors"] != 1821 or metrics["false_accepts"] != 0:
        raise RuntimeError(f"V39 frozen score mismatch: {metrics}")
    selected_rows: list[dict[str, Any]] = []
    strict_rows: list[dict[str, str]] = []
    for row, (accepted, source, margin) in zip(rows, decisions, strict=True):
        text = row[SOURCE_FIELDS[source][0]] if accepted and source else ""
        selected_rows.append(
            {
                "row_id": row["row_id"],
                "accepted": accepted,
                "selected_source": source,
                "selected_text": text,
                "margin": margin,
            }
        )
        strict_rows.append({"id": str(row["original_id"]), "content": text})
    if args.frozen_prediction:
        frozen = read_jsonl(args.frozen_prediction)
        comparable = [(bool(row["accepted"]), row.get("selected_source"), str(row.get("selected_text") or "")) for row in frozen]
        replayed = [(bool(row["accepted"]), row.get("selected_source"), str(row.get("selected_text") or "")) for row in selected_rows]
        if comparable != replayed:
            mismatch = next(index for index, pair in enumerate(zip(comparable, replayed)) if pair[0] != pair[1])
            raise RuntimeError(f"serialized head replay differs from frozen prediction at row {mismatch}")
    args.head_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.head_output,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        classifier_coef=classifier.coef_,
        classifier_intercept=classifier.intercept_,
        classifier_classes=classifier.classes_,
        threshold=np.asarray([THRESHOLD], dtype=np.float64),
        decision_atol=np.asarray([DECISION_ATOL], dtype=np.float64),
        c_value=np.asarray([C_VALUE], dtype=np.float64),
    )
    elapsed = time.perf_counter() - started
    atomic_json(
        args.output,
        {"result": {"results": strict_rows, "final_cer": f'{metrics["cer"]:.6f}', "duration": f"{elapsed:.6f}"}},
    )
    audit = {
        "artifact_type": "v39_dataset_a_fit_replay",
        "status": "A_TUNED_EXPLORATORY_NON_SUBMITTABLE",
        "elapsed_seconds_cached_embedding_head_fit_and_replay": elapsed,
        "metrics": metrics,
        "head": {
            "path": str(args.head_output),
            "sha256": sha256_file(args.head_output),
            "C": C_VALUE,
            "threshold": THRESHOLD,
            "decision_atol": DECISION_ATOL,
            "classes": classifier.classes_.tolist(),
            "feature_dim": int(features.shape[1]),
        },
        "inputs": {
            "candidate_csv_sha256": sha256_file(args.candidate_csv),
            "embeddings_sha256": sha256_file(args.embeddings),
            "frozen_prediction_sha256": sha256_file(args.frozen_prediction) if args.frozen_prediction else None,
        },
        "disclosure": {
            "dataset_a_labels_and_references_used_for_fit": True,
            "fit_and_evaluation_same_rows": True,
            "hidden_b_audio_inference_supported": False,
            "eligible_for_submission_or_generalization_claim": False,
        },
    }
    atomic_json(args.audit_output, audit)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--frozen-prediction", type=Path)
    parser.add_argument("--head-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    for name in ["candidate_csv", "embeddings", "frozen_prediction", "head_output", "output", "audit_output"]:
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    return args


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
