from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .metrics import cer_counts
from .metrics import normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired CER bootstrap and RR McNemar comparison for two error CSVs.")
    parser.add_argument("--baseline-pos-csv", required=True)
    parser.add_argument("--baseline-neg-csv", required=True)
    parser.add_argument("--candidate-pos-csv", required=True)
    parser.add_argument("--candidate-neg-csv", required=True)
    parser.add_argument("--output", default="outputs/paired_significance.json")
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=202615)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mcnemar_p_value(baseline_correct: np.ndarray, candidate_correct: np.ndarray) -> float:
    b = int((baseline_correct & ~candidate_correct).sum())
    c = int((~baseline_correct & candidate_correct).sum())
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * prob)


def text_accepted(row: dict[str, str]) -> bool:
    return bool(normalize_text(row.get("content") or ""))


def label_for(row: dict[str, str]) -> str:
    return row.get("label") or row.get("识别文本") or ""


def compare_pos(
    baseline_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    iterations: int,
    seed: int,
) -> dict[str, object]:
    candidate_by_id = {row["id"]: row for row in candidate_rows}
    ids: list[str] = []
    ref_chars: list[int] = []
    baseline_edits: list[int] = []
    candidate_edits: list[int] = []
    baseline_false_rejects = 0
    candidate_false_rejects = 0
    for baseline in baseline_rows:
        item_id = baseline["id"]
        candidate = candidate_by_id[item_id]
        label = label_for(baseline) or label_for(candidate)
        base_edit, chars = cer_counts(label, baseline.get("content") or "")
        cand_edit, _ = cer_counts(label, candidate.get("content") or "")
        ids.append(item_id)
        ref_chars.append(chars)
        baseline_edits.append(base_edit)
        candidate_edits.append(cand_edit)
        baseline_false_rejects += int(not text_accepted(baseline))
        candidate_false_rejects += int(not text_accepted(candidate))

    ref = np.asarray(ref_chars, dtype=np.int64)
    base = np.asarray(baseline_edits, dtype=np.int64)
    cand = np.asarray(candidate_edits, dtype=np.int64)
    total_ref = max(int(ref.sum()), 1)
    rng = np.random.default_rng(seed)
    worse_or_equal = 0
    for _ in range(max(iterations, 1)):
        sample = rng.choice(len(ids), size=len(ids), replace=True)
        sample_ref = max(int(ref[sample].sum()), 1)
        base_cer = float(base[sample].sum() / sample_ref)
        cand_cer = float(cand[sample].sum() / sample_ref)
        if cand_cer >= base_cer:
            worse_or_equal += 1

    return {
        "rows": len(ids),
        "ref_chars": int(ref.sum()),
        "baseline_edits": int(base.sum()),
        "candidate_edits": int(cand.sum()),
        "baseline_cer": float(base.sum() / total_ref),
        "candidate_cer": float(cand.sum() / total_ref),
        "delta_cer": float(cand.sum() / total_ref) - float(base.sum() / total_ref),
        "baseline_false_rejects": baseline_false_rejects,
        "candidate_false_rejects": candidate_false_rejects,
        "bootstrap_p_value_candidate_better": worse_or_equal / max(iterations, 1),
    }


def compare_neg(
    baseline_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
) -> dict[str, object]:
    candidate_by_id = {row["id"]: row for row in candidate_rows}
    baseline_correct: list[bool] = []
    candidate_correct: list[bool] = []
    baseline_false_accepts = 0
    candidate_false_accepts = 0
    for baseline in baseline_rows:
        candidate = candidate_by_id[baseline["id"]]
        base_accept = text_accepted(baseline)
        cand_accept = text_accepted(candidate)
        baseline_correct.append(not base_accept)
        candidate_correct.append(not cand_accept)
        baseline_false_accepts += int(base_accept)
        candidate_false_accepts += int(cand_accept)

    base_correct = np.asarray(baseline_correct, dtype=bool)
    cand_correct = np.asarray(candidate_correct, dtype=bool)
    rows = len(baseline_correct)
    return {
        "rows": rows,
        "baseline_rr": float(base_correct.mean()) if rows else 0.0,
        "candidate_rr": float(cand_correct.mean()) if rows else 0.0,
        "delta_rr": (float(cand_correct.mean()) - float(base_correct.mean())) if rows else 0.0,
        "baseline_false_accepts": baseline_false_accepts,
        "candidate_false_accepts": candidate_false_accepts,
        "mcnemar_p_value": mcnemar_p_value(base_correct, cand_correct),
    }


def main() -> None:
    args = parse_args()
    result = {
        "schema_version": 1,
        "bootstrap_iters": args.bootstrap_iters,
        "seed": args.seed,
        "baseline_pos_csv": args.baseline_pos_csv,
        "baseline_neg_csv": args.baseline_neg_csv,
        "candidate_pos_csv": args.candidate_pos_csv,
        "candidate_neg_csv": args.candidate_neg_csv,
        "positive": compare_pos(
            read_csv(args.baseline_pos_csv),
            read_csv(args.candidate_pos_csv),
            args.bootstrap_iters,
            args.seed,
        ),
        "negative": compare_neg(
            read_csv(args.baseline_neg_csv),
            read_csv(args.candidate_neg_csv),
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote: {output}")
    print(json.dumps(result["positive"], ensure_ascii=False))
    print(json.dumps(result["negative"], ensure_ascii=False))


if __name__ == "__main__":
    main()
