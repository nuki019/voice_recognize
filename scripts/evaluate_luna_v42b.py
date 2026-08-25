"""Evaluate sealed Luna V42b predictions once against the frozen A key."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import cer_counts, normalize_text
from src.v35_qwen_constrained_selector import bootstrap_metrics, load_clusters, summarize_candidate
from src.v42b_qwen35_all_expert_adjudicator import config, load_all_sources, read_jsonl, sha256_file


ROOT = Path(__file__).resolve().parents[1]
LUNA_ROOT = Path(r"D:\XH-202615_V42b_luna_replacement")
KEY_PATH = ROOT / "work/v25a_blind/evaluation_key.jsonl"
CLUSTER_PATH = ROOT / "outputs/v25a/evaluation/cluster_assignments.jsonl"
PRED_PATH = LUNA_ROOT / "luna_predictions_sealed.jsonl"
ADJ_PATH = LUNA_ROOT / "luna_adjudications_sealed.jsonl"
OUT_RECEIPT = LUNA_ROOT / "LUNA_EVALUATION_RECEIPT_2026-08-19.json"
OUT_ROWS = LUNA_ROOT / "luna_a_evaluation_rows_2026-08-19.csv"
OUT_MATRIX = LUNA_ROOT / "experiment_matrix_2026-08-19.csv"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_once(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv_once(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(path)
    fields = ["row_id", "split", "reference_text", "v5_text", "luna_text", "oracle_text", "v5_errors", "luna_errors", "oracle_errors"]
    tmp = path.with_name(f".{path.name}.partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def metric_map(keys: list[dict], texts: dict[str, str]) -> dict[str, dict]:
    result = {}
    for key in keys:
        row_id = str(key["row_id"])
        text = str(texts.get(row_id, "") or "")
        if key["split"] == "pos":
            errors, chars = cer_counts(str(key.get("reference_text") or ""), text)
        else:
            errors, chars = 0, 0
        result[row_id] = {"text": text, "errors": errors, "chars": chars}
    return result


def main() -> None:
    if OUT_RECEIPT.exists() or OUT_ROWS.exists() or OUT_MATRIX.exists():
        raise SystemExit("evaluation artifacts already exist; refusing overwrite")
    cfg = config()
    keys = read_jsonl(KEY_PATH)
    predictions = read_jsonl(PRED_PATH)
    adjudications = read_jsonl(ADJ_PATH)
    if len(keys) != 1838 or len(predictions) != 1838 or len(adjudications) != 1838:
        raise RuntimeError(f"row count mismatch: key={len(keys)} predictions={len(predictions)} adjudications={len(adjudications)}")
    ids = [str(row["row_id"]) for row in keys]
    if [str(row["row_id"]) for row in predictions] != ids:
        raise RuntimeError("prediction/key row order mismatch")
    if [str(row["row_id"]) for row in adjudications] != ids:
        raise RuntimeError("adjudication/key row order mismatch")
    key_by_id = {str(row["row_id"]): row for row in keys}
    pos_ids = [row_id for row_id in ids if key_by_id[row_id]["split"] == "pos"]
    neg_ids = [row_id for row_id in ids if key_by_id[row_id]["split"] == "neg"]
    if (len(pos_ids), len(neg_ids)) != (1364, 474):
        raise RuntimeError(f"unexpected A split: pos={len(pos_ids)} neg={len(neg_ids)}")

    source_ids, sources = load_all_sources(cfg)
    if source_ids != ids:
        raise RuntimeError("candidate source/key row order mismatch")
    v5_texts = sources["v5"]
    luna_texts = {str(row["row_id"]): str(row.get("prediction") or "") for row in predictions}
    oracle_texts: dict[str, str] = {}
    oracle_sources: dict[str, str] = {}
    for row_id in ids:
        if key_by_id[row_id]["split"] == "neg":
            oracle_texts[row_id] = ""
            oracle_sources[row_id] = "reject"
            continue
        reference = str(key_by_id[row_id].get("reference_text") or "")
        candidates = [(name, sources[name][row_id]) for name in cfg["candidate_sources"] if normalize_text(sources[name][row_id])]
        if not candidates:
            oracle_texts[row_id] = ""
            oracle_sources[row_id] = "reject"
        else:
            source, text = min(candidates, key=lambda item: cer_counts(reference, item[1])[0])
            oracle_texts[row_id] = text
            oracle_sources[row_id] = source

    v5 = metric_map(keys, v5_texts)
    luna = metric_map(keys, luna_texts)
    oracle = metric_map(keys, oracle_texts)
    v5_metric = summarize_candidate(v5, v5, pos_ids, neg_ids)
    luna_metric = summarize_candidate(v5, luna, pos_ids, neg_ids)
    oracle_metric = summarize_candidate(v5, oracle, pos_ids, neg_ids)
    clusters, cluster_summary = load_clusters(CLUSTER_PATH, ids)
    bootstrap = bootstrap_metrics(v5, luna, set(pos_ids), set(neg_ids), clusters, 20260819, 2000)

    rows = []
    for row_id in ids:
        key = key_by_id[row_id]
        rows.append({
            "row_id": row_id,
            "split": key["split"],
            "reference_text": str(key.get("reference_text") or "") if key["split"] == "pos" else "",
            "v5_text": v5[row_id]["text"],
            "luna_text": luna[row_id]["text"],
            "oracle_text": oracle[row_id]["text"],
            "v5_errors": v5[row_id]["errors"] if key["split"] == "pos" else "",
            "luna_errors": luna[row_id]["errors"] if key["split"] == "pos" else "",
            "oracle_errors": oracle[row_id]["errors"] if key["split"] == "pos" else "",
        })
    write_csv_once(OUT_ROWS, rows)
    action_counts = Counter(str(row.get("action") or "") for row in adjudications)
    status_counts = Counter(str(row.get("status") or "") for row in adjudications)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    payload = {
        "artifact_type": "XH202615_LUNA_V42B_A_SHADOW_EVALUATION",
        "status": "A_SHADOW_EVALUATED_ONCE_AFTER_SEAL",
        "created_at": now(),
        "protocol": "V42b sealed ten-expert candidates; Luna prediction text only",
        "model": {"id": "gpt-5.6-luna", "provider_base_url": "https://vvw.wvv.pp.ua", "reasoning_effort": "xhigh"},
        "labels_joined_only_after_prediction_seal": True,
        "evaluation_key_sha256": sha256_file(KEY_PATH),
        "cluster_assignments_sha256": sha256_file(CLUSTER_PATH),
        "prediction_seal_sha256": sha256_file(LUNA_ROOT / "LUNA_PREDICTION_SEAL_RECEIPT.json"),
        "prediction_sha256": sha256_file(PRED_PATH),
        "manifest_sha256": sha256_file(LUNA_ROOT / "neutral_all_expert_manifest.jsonl"),
        "v5": v5_metric,
        "luna": luna_metric,
        "candidate_oracle": oracle_metric,
        "distance_to_oracle_errors": int(luna_metric["errors"]) - int(oracle_metric["errors"]),
        "action_counts": dict(action_counts),
        "status_counts": dict(status_counts),
        "paired_cluster_bootstrap": bootstrap,
        "cluster_summary": cluster_summary,
        "details": {"path": str(OUT_ROWS), "sha256": sha256_file(OUT_ROWS), "rows": len(rows)},
        "git_commit": commit,
        "formal_v5_post_block_modified": False,
        "interpretation_boundary": "Luna sees text candidates only; target-speaker identity is absent from the adjudication input.",
    }
    write_json_once(OUT_RECEIPT, payload)
    matrix = [
        {"scheme": "V5", "CER": f'{v5_metric["cer"]:.10f}', "RR": f'{v5_metric["rr"]:.10f}', "error_characters": v5_metric["errors"], "negative_false_accepts": v5_metric["false_accepts"], "equal_weight_quality": f'{v5_metric["quality_equal"]:.10f}', "evaluation_status": "sealed_A_evaluation"},
        {"scheme": "Qwen3.5-2B_V42b", "CER": "0.4563708999", "RR": "0.2890295359", "error_characters": 4341, "negative_false_accepts": 337, "equal_weight_quality": "0.4163293170", "evaluation_status": "prior_receipt"},
        {"scheme": "Luna_gpt-5.6-luna", "CER": f'{luna_metric["cer"]:.10f}', "RR": f'{luna_metric["rr"]:.10f}', "error_characters": luna_metric["errors"], "negative_false_accepts": luna_metric["false_accepts"], "equal_weight_quality": f'{luna_metric["quality_equal"]:.10f}', "evaluation_status": "sealed_A_evaluation"},
        {"scheme": "candidate_oracle", "CER": f'{oracle_metric["cer"]:.10f}', "RR": f'{oracle_metric["rr"]:.10f}', "error_characters": oracle_metric["errors"], "negative_false_accepts": oracle_metric["false_accepts"], "equal_weight_quality": f'{oracle_metric["quality_equal"]:.10f}', "evaluation_status": "sealed_A_evaluation"},
    ]
    with OUT_MATRIX.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader(); writer.writerows(matrix)
    print(json.dumps({"v5": v5_metric, "luna": luna_metric, "candidate_oracle": oracle_metric, "distance_to_oracle_errors": payload["distance_to_oracle_errors"], "bootstrap": bootstrap}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
