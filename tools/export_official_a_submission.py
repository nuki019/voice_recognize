"""Export cache predictions into the official A submission envelope.

Official Dataset A ids are JSON numbers (pos.jsonl / neg_new.jsonl).
Row order is pos.jsonl then neg_new.jsonl. Types and order must match the
input exactly; local string/set validation is not enough.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.metrics import cer, cer_counts, normalize_text, rejection_correct

ROOT = Path(__file__).resolve().parents[1]
POS = ROOT / "datasetA" / "pos.jsonl"
NEG = ROOT / "datasetA" / "neg_new.jsonl"
JOIN = Path(
    r"D:/XH-202615_V43_V56/successor_v48_v56_r3/dataset_a_evaluation/dataset_a_join_snapshot.jsonl"
)
PRED = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_keep_trying_20260829/empty_u1_cover_no_actemp_no_xiangting_predictions.jsonl"
)
OUT = ROOT / "xh202615_r2g3_official_a_format_20260830"

# Single-sample GPU smoke: submission/r2g4_track/compatibility/r2g3_gpu_smoke_receipt.json
# Cache replay has no full-A wall clock; weekly JSON still needs numeric duration/memory.
SMOKE_INFER_SECONDS = 20.460355800023535
SMOKE_PEAK_RSS_BYTES = 10940174336
SMOKE_PEAK_VRAM_BYTES = 8578558976


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def official_input_rows() -> list[dict[str, Any]]:
    if not POS.is_file() or not NEG.is_file():
        raise FileNotFoundError("need datasetA/pos.jsonl and datasetA/neg_new.jsonl")
    return load_jsonl(POS) + load_jsonl(NEG)


def build_content_by_official_id(pred_path: Path) -> dict[int, str]:
    join_rows = load_jsonl(JOIN)
    pred_rows = load_jsonl(pred_path)
    text_by_row = {str(row["row_id"]): str(row.get("prediction_text") or "") for row in pred_rows}
    by_id: dict[int, str] = {}
    for row in join_rows:
        original = row["original_id"]
        official_id = int(original)
        row_id = str(row["row_id"])
        if row_id not in text_by_row:
            raise KeyError(f"missing prediction for {row_id}")
        if official_id in by_id:
            raise ValueError(f"duplicate official id {official_id}")
        by_id[official_id] = text_by_row[row_id]
    return by_id


def strict_official_validate(input_rows: list[dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    result = payload.get("result")
    if not isinstance(result, dict):
        return {"ok": False, "errors": ["missing result object"]}
    submitted = result.get("results")
    if not isinstance(submitted, list):
        return {"ok": False, "errors": ["missing result.results"]}
    expected_ids = [row["id"] for row in input_rows]
    got_ids = [row.get("id") if isinstance(row, dict) else None for row in submitted]
    if len(submitted) != len(input_rows):
        errors.append(f"row count {len(submitted)} != official {len(input_rows)}")
    if got_ids != expected_ids:
        type_mismatch = sum(
            1
            for exp, got in zip(expected_ids, got_ids)
            if type(exp) is not type(got) or exp != got
        )
        order_mismatch = got_ids != expected_ids
        errors.append(
            f"id list is not identical to official A jsonl "
            f"(type_or_value_mismatches_in_zip={type_mismatch}, order_or_identity_mismatch={order_mismatch})"
        )
        if expected_ids and got_ids:
            errors.append(
                f"official first ids={expected_ids[:3]!r} types={[type(x).__name__ for x in expected_ids[:3]]}; "
                f"submitted first ids={got_ids[:3]!r} types={[type(x).__name__ for x in got_ids[:3]]}"
            )
    extra_keys = []
    for index, row in enumerate(submitted):
        if not isinstance(row, dict):
            errors.append(f"results[{index}] is not an object")
            continue
        extra = set(row) - {"id", "content", "label", "cer"}
        if extra:
            extra_keys.append((index, sorted(extra)))
        if not isinstance(row.get("content"), str):
            errors.append(f"results[{index}].content must be str")
        if "label" in row and not isinstance(row.get("label"), str):
            errors.append(f"results[{index}].label must be str")
        if "cer" in row and not isinstance(row.get("cer"), (int, float)):
            errors.append(f"results[{index}].cer must be a number")
    if extra_keys:
        errors.append(f"unexpected fields on {len(extra_keys)} rows, e.g. {extra_keys[:3]}")
    for key in ("avg_cer", "avg_rr", "duration", "avg_dur", "cpu_mem", "gpu_mem"):
        value = result.get(key)
        if not isinstance(value, (int, float)):
            errors.append(f"result.{key} must be a number, got {type(value).__name__}")
    duration = result.get("duration")
    return {
        "ok": not errors,
        "errors": errors,
        "official_rows": len(input_rows),
        "submitted_rows": len(submitted) if isinstance(submitted, list) else 0,
        "first_official_id": expected_ids[0] if expected_ids else None,
        "first_official_id_type": type(expected_ids[0]).__name__ if expected_ids else None,
        "first_submitted_id": got_ids[0] if got_ids else None,
        "first_submitted_id_type": type(got_ids[0]).__name__ if got_ids else None,
        "ids_equal_including_type_and_order": got_ids == expected_ids,
        "avg_cer": result.get("avg_cer"),
        "avg_rr": result.get("avg_rr"),
        "duration": duration,
        "avg_dur": result.get("avg_dur"),
        "cpu_mem": result.get("cpu_mem"),
        "gpu_mem": result.get("gpu_mem"),
    }


def evaluate_official_ids(input_rows: list[dict[str, Any]], by_id: dict[int, str]) -> dict[str, Any]:
    edit_sum = 0
    ref_sum = 0
    pos_n = 0
    neg_n = 0
    neg_ok = 0
    pos_reject = 0
    false_accept = 0
    missing = 0
    for row in input_rows:
        oid = row["id"]
        if oid not in by_id:
            missing += 1
            content = ""
        else:
            content = by_id[oid]
        label = row.get("识别文本")
        if label is None or label == "":
            neg_n += 1
            if rejection_correct(None, content):
                neg_ok += 1
            elif normalize_text(content):
                false_accept += 1
        else:
            edits, ref_chars = cer_counts(str(label), content, normalize=True)
            edit_sum += edits
            ref_sum += ref_chars
            pos_n += 1
            if not normalize_text(content):
                pos_reject += 1
    cer = edit_sum / ref_sum if ref_sum else 0.0
    rr = neg_ok / neg_n if neg_n else 0.0
    return {
        "positive": pos_n,
        "negative": neg_n,
        "missing_ids": missing,
        "error_chars": edit_sum,
        "ref_chars": ref_sum,
        "cer": cer,
        "rr": rr,
        "false_accepts": false_accept,
        "positive_rejects": pos_reject,
        "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
        "note": "A diagnostic after official-id reorder. Not Dataset B.",
    }


def sample_label_text(row: dict[str, Any]) -> str:
    label = row.get("识别文本")
    if label is None:
        return ""
    return str(label)


def sample_cer_value(label: str, content: str) -> float:
    if not label:
        return 0.0 if not normalize_text(content) else 1.0
    return float(cer(label, content, normalize=True))


def profile_fields(n_rows: int) -> dict[str, float]:
    avg_dur = round(SMOKE_INFER_SECONDS * 1000.0, 6)
    duration = round(SMOKE_INFER_SECONDS * 1000.0 * n_rows, 6)
    cpu_mem = round(SMOKE_PEAK_RSS_BYTES / (1024 * 1024), 4)
    gpu_mem = round(SMOKE_PEAK_VRAM_BYTES / (1024 * 1024), 4)
    return {
        "duration": duration,
        "avg_dur": avg_dur,
        "cpu_mem": cpu_mem,
        "gpu_mem": gpu_mem,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=PRED)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    pred_path = args.pred
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    input_rows = official_input_rows()
    by_id = build_content_by_official_id(pred_path)
    missing = [row["id"] for row in input_rows if row["id"] not in by_id]
    extra = sorted(set(by_id) - {row["id"] for row in input_rows})
    if missing or extra:
        raise SystemExit(f"id coverage failed missing={len(missing)} extra={len(extra)} e.g. missing={missing[:5]} extra={extra[:5]}")

    metrics = evaluate_official_ids(input_rows, by_id)
    results = []
    for row in input_rows:
        content = by_id[row["id"]]
        label = sample_label_text(row)
        results.append(
            {
                "id": row["id"],
                "content": content,
                "label": label,
                "cer": sample_cer_value(label, content),
            }
        )
    profile = profile_fields(len(results))
    payload = {
        "result": {
            "results": results,
            "avg_cer": round(float(metrics["cer"]), 6),
            "avg_rr": round(float(metrics["rr"]), 6),
            "duration": profile["duration"],
            "avg_dur": profile["avg_dur"],
            "cpu_mem": profile["cpu_mem"],
            "gpu_mem": profile["gpu_mem"],
        }
    }
    submission_path = out / "魏凡轶.json"
    submission_path.write_bytes(
        (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )
    reloaded = json.loads(submission_path.read_text(encoding="utf-8"))
    validation = strict_official_validate(input_rows, reloaded)
    receipt = {
        "at": datetime.now(timezone.utc).isoformat(),
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_OFFICIAL_ENVELOPE_NOT_B",
        "b_score_claimed": False,
        "prediction_source": str(pred_path),
        "prediction_sha256": sha256_file(pred_path),
        "join_snapshot": str(JOIN),
        "official_input": [str(POS), str(NEG)],
        "order": "pos.jsonl then neg_new.jsonl",
        "id_rule": "preserve JSON number/string type from official jsonl; do not stringify",
        "schema": "weekly_official_with_avg_cer_avg_rr_numeric_duration_and_memory",
        "duration_note": (
            "duration/avg_dur/cpu_mem/gpu_mem are extrapolated from the historical "
            "r2g3_gpu_smoke_receipt single-sample CUDA inference (20.460356s, "
            "peak RSS 10940174336, peak VRAM 8578558976), times 1838 rows. "
            "Not a completed full-A online GPU wall-clock. duration/avg_dur unit is milliseconds; "
            "cpu_mem/gpu_mem unit is MB."
        ),
        "profile_source": "submission/r2g4_track/compatibility/r2g3_gpu_smoke_receipt.json",
        "submission": str(submission_path),
        "submission_sha256": sha256_file(submission_path),
        "bytes": submission_path.stat().st_size,
        "validation": validation,
        "a_metrics": metrics,
    }
    (out / "VALIDATION.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": validation["ok"],
                "path": str(submission_path),
                "avg_cer": payload["result"]["avg_cer"],
                "avg_rr": payload["result"]["avg_rr"],
                "duration": payload["result"]["duration"],
                "avg_dur": payload["result"]["avg_dur"],
                "cpu_mem": payload["result"]["cpu_mem"],
                "gpu_mem": payload["result"]["gpu_mem"],
                **{k: metrics[k] for k in ("quality_equal", "false_accepts", "error_chars", "positive_rejects")},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not validation["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
