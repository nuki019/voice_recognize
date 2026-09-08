"""Seal and evaluate the cache 0.85 challenger on full Dataset A.

Follows tools/run_r2g4_a_shadow.py: prepare (label-free) -> seal -> one label join.
Does not rerun GPU. Predictions already exist from cache replay.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import run_r2g4_a_shadow as shadow  # noqa: E402

SRC_MANIFEST = ROOT / "work" / "v28_blind" / "paired_manifest.jsonl"
PRED_SRC = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
)
G3_ROWS = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/evaluation_r2/candidates/"
    r"R2G3_track_fixed/evaluation_rows.csv"
)
LABELS = Path(r"D:/XH-202615_V43_V56/successor_v48_v56_r3/dataset_a_evaluation/dataset_a_join_snapshot.jsonl")
OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_q085_fullA_shadow_20260828"
)
CANDIDATE = "r2g3_raw_fr_challenger"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred_rows = []
    with PRED_SRC.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            pred_rows.append({"row_id": row["row_id"], "content": row.get("prediction_text") or ""})
    pred_path = OUT / "candidate_predictions.jsonl"
    _write_jsonl(pred_path, pred_rows)

    baseline_rows = []
    with G3_ROWS.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            baseline_rows.append({"row_id": row["row_id"], "content": row.get("prediction_text") or ""})
    baseline_path = OUT / "r2g3_track_fixed_baseline_predictions.jsonl"
    _write_jsonl(baseline_path, baseline_rows)

    manifest = OUT / "neutral_manifest.jsonl"
    prepare = shadow.prepare_neutral_manifest(
        SRC_MANIFEST,
        manifest,
        OUT / "neutral_manifest_receipt.json",
        candidate=CANDIDATE,
    )
    print("prepare", prepare["status"], prepare["manifest"]["rows"])
    seal = shadow.seal_predictions(
        manifest,
        pred_path,
        OUT,
        candidate=CANDIDATE,
        receipt_path=OUT / "prediction_seal_receipt.json",
        sealed_path=OUT / "predictions_sealed.jsonl",
        official_path=OUT / "official_result_sealed.json",
    )
    print("seal", seal["status"], seal["sealed_prediction"]["path"])
    evaluation = shadow.evaluate_sealed(
        manifest,
        LABELS,
        LABELS,
        OUT / "prediction_seal_receipt.json",
        baseline_predictions_path=baseline_path,
        output_path=OUT / "evaluation_receipt.json",
        candidate=CANDIDATE,
        bootstrap_iters=2000,
        seed=202615,
    )
    metrics = evaluation["metrics"]["candidate"]
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("delta", json.dumps(evaluation.get("delta_candidate_minus_baseline"), ensure_ascii=False, indent=2))
    boot = evaluation.get("paired_cluster_bootstrap") or {}
    print("bootstrap keys", sorted(boot.keys())[:20])
    print("wrote", OUT / "evaluation_receipt.json")


if __name__ == "__main__":
    main()
