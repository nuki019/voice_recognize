"""Fixed-policy V25a.2 replay and metric audit.

This module never invokes an ASR model.  It replays the sealed V5 decision
partition and the current after-decision text processing on already sealed
texts.  It is intentionally separate from ``src.infer`` and the submission
runner.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from .command_lexicon import CommandLexicon
from .domain_grammar import correct_domain_text
from .metrics import cer_counts, normalize_text
from .postprocess import postprocess_text


FORBIDDEN_RAW_FIELDS = {
    "label",
    "cer",
    "ref_chars",
    "reference_text",
    "split",
    "pos",
    "neg",
    "识别文本",
}
RAW_FIELDS = {
    "row_id",
    "text",
    "status",
    "asr_latency_ms",
    "audio_duration_s",
    "error_type",
    "asr_call_index",
}
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not an object")
        rows.append(value)
    return rows


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0].keys())
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def canonical_baseline_id(key_row: dict[str, Any]) -> str:
    split = str(key_row["split"])
    original_id = str(key_row["original_id"])
    return f"{split}/cmd_{original_id}.wav"


def load_key_and_baseline(
    evaluation_key_path: str | Path,
    baseline_pos_path: str | Path,
    baseline_neg_path: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    key_rows = read_jsonl(evaluation_key_path)
    if len(key_rows) != 1838:
        raise ValueError(f"Expected 1838 evaluation rows, got {len(key_rows)}")
    baseline_rows = [*read_csv(baseline_pos_path), *read_csv(baseline_neg_path)]
    baseline_by_id = {str(row.get("id")): row for row in baseline_rows}
    if len(baseline_by_id) != 1838:
        raise ValueError(f"Expected 1838 unique V5 baseline rows, got {len(baseline_by_id)}")
    for key_row in key_rows:
        baseline_id = canonical_baseline_id(key_row)
        if baseline_id not in baseline_by_id:
            raise ValueError(f"Missing V5 baseline row for {baseline_id}")
    return key_rows, baseline_by_id


def validate_raw_rows(raw_rows: list[dict[str, Any]], expected_ids: list[str]) -> None:
    actual_ids = [str(row.get("row_id")) for row in raw_rows]
    if actual_ids != expected_ids:
        raise ValueError("Raw row ids/order do not match the frozen blind manifest")
    for index, row in enumerate(raw_rows):
        if set(row) - RAW_FIELDS or set(row) & FORBIDDEN_RAW_FIELDS:
            raise ValueError(f"Raw row {index} contains forbidden/local fields: {sorted(row)}")
        if "text" not in row:
            raise ValueError(f"Raw row {index} has no text field")


def post_decision_text(text: str, lexicon: CommandLexicon, entity_file: str | Path) -> str:
    if not text:
        return ""
    corrected = lexicon.correct(text).text
    return correct_domain_text(corrected, entity_file=entity_file).text


def candidate_text_from_raw(
    raw_text: str,
    *,
    accepted: bool,
    apply_frontend_postprocess: bool,
    lexicon: CommandLexicon,
    entity_file: str | Path,
) -> str:
    if not accepted:
        return ""
    text = postprocess_text(raw_text) if apply_frontend_postprocess else raw_text
    return post_decision_text(text, lexicon, entity_file)


def metric(ids: list[str], references: dict[str, str], hypotheses: dict[str, str]) -> dict[str, Any]:
    errors = 0
    ref_chars = 0
    exact = 0
    errors_by_id: dict[str, int] = {}
    refs_by_id: dict[str, int] = {}
    for row_id in ids:
        edit_count, ref_count = cer_counts(references[row_id], hypotheses.get(row_id, ""))
        errors += edit_count
        ref_chars += ref_count
        exact += int(normalize_text(references[row_id]) == normalize_text(hypotheses.get(row_id, "")))
        errors_by_id[row_id] = edit_count
        refs_by_id[row_id] = ref_count
    return {
        "rows": len(ids),
        "errors": errors,
        "ref_chars": ref_chars,
        "cer": errors / ref_chars if ref_chars else 0.0,
        "exact_match": exact,
        "errors_by_id": errors_by_id,
        "ref_chars_by_id": refs_by_id,
    }


def compare_metrics(
    ids: list[str],
    references: dict[str, str],
    baseline: dict[str, str],
    candidate: dict[str, str],
) -> dict[str, Any]:
    base = metric(ids, references, baseline)
    cand = metric(ids, references, candidate)
    helped = 0
    harmed = 0
    delta_by_id: dict[str, int] = {}
    for row_id in ids:
        delta = cand["errors_by_id"][row_id] - base["errors_by_id"][row_id]
        delta_by_id[row_id] = delta
        if delta < 0:
            helped += -delta
        elif delta > 0:
            harmed += delta
    return {
        "baseline": {key: value for key, value in base.items() if not key.endswith("_by_id")},
        "candidate": {key: value for key, value in cand.items() if not key.endswith("_by_id")},
        "net_reduced_error_chars": base["errors"] - cand["errors"],
        "helped_characters": helped,
        "harmed_characters": harmed,
        "delta_errors_by_id": delta_by_id,
        "baseline_errors_by_id": base["errors_by_id"],
        "candidate_errors_by_id": cand["errors_by_id"],
        "ref_chars_by_id": cand["ref_chars_by_id"],
    }


def build_replay(
    *,
    evaluation_key_path: str | Path,
    baseline_pos_path: str | Path,
    baseline_neg_path: str | Path,
    raw_path: str | Path | None,
    raw_kind: str,
    output_root: str | Path,
    lexicon_path: str | Path = "configs/commands_from_dev.txt",
    entity_file: str | Path = "configs/domain_entities.yaml",
) -> dict[str, Any]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    key_rows, baseline_by_id = load_key_and_baseline(
        evaluation_key_path,
        baseline_pos_path,
        baseline_neg_path,
    )
    row_ids = [str(row["row_id"]) for row in key_rows]
    references = {str(row["row_id"]): str(row.get("reference_text") or "") for row in key_rows}
    positive_ids = [str(row["row_id"]) for row in key_rows if row["split"] == "pos"]
    negative_ids = [str(row["row_id"]) for row in key_rows if row["split"] == "neg"]
    accepted_ids = [
        str(row["row_id"])
        for row in key_rows
        if row["split"] == "pos" and not parse_bool(baseline_by_id[canonical_baseline_id(row)].get("rejected"))
    ]
    hard_ids = [row_id for row_id in positive_ids if row_id not in set(accepted_ids)]
    if len(accepted_ids) != 1052 or len(hard_ids) != 312:
        raise ValueError(f"Unexpected V5 partition: accepted={len(accepted_ids)} hard={len(hard_ids)}")

    lexicon = CommandLexicon.from_file(
        lexicon_path,
        max_normalized_distance=0.45,
        max_length_ratio=2.4,
        min_input_chars=2,
    )

    baseline_final: dict[str, str] = {}
    baseline_preprocessed: dict[str, str] = {}
    for key_row in key_rows:
        row_id = str(key_row["row_id"])
        base = baseline_by_id[canonical_baseline_id(key_row)]
        baseline_final[row_id] = str(base.get("content") or "")
        baseline_preprocessed[row_id] = str(base.get("raw_asr_text") or "")

    identity_candidate: dict[str, str] = {}
    for key_row in key_rows:
        row_id = str(key_row["row_id"])
        if key_row["split"] == "neg":
            identity_candidate[row_id] = baseline_final[row_id]
        else:
            identity_candidate[row_id] = candidate_text_from_raw(
                baseline_preprocessed[row_id],
                accepted=row_id in set(accepted_ids),
                apply_frontend_postprocess=False,
                lexicon=lexicon,
                entity_file=entity_file,
            )
    identity_mismatches = [
        row_id
        for row_id in row_ids
        if normalize_text(identity_candidate[row_id]) != normalize_text(baseline_final[row_id])
    ]
    identity_metrics = {
        "row_count": len(row_ids),
        "matching_rows": len(row_ids) - len(identity_mismatches),
        "mismatch_rows": len(identity_mismatches),
        "mismatch_ids": identity_mismatches[:100],
    }

    raw_summary: dict[str, Any] = {}
    for raw_name in ("sensevoice_small", "paraformer_large"):
        candidate_raw_path = Path(f"outputs/v25a/raw/{raw_name}/raw.jsonl")
        if not candidate_raw_path.is_file():
            continue
        raw_rows = read_jsonl(candidate_raw_path)
        validate_raw_rows(raw_rows, row_ids)
        raw_by_id = {str(row["row_id"]): str(row.get("text") or "") for row in raw_rows}
        raw_metric_texts = {
            row_id: CONTROL_TOKEN_RE.sub("", text)
            for row_id, text in raw_by_id.items()
        }
        raw_metric = metric(positive_ids, references, raw_metric_texts)
        raw_summary[raw_name] = {
            "raw_output": str(candidate_raw_path.resolve()),
            "raw_output_sha256": sha256_file(candidate_raw_path),
            "errors": raw_metric["errors"],
            "ref_chars": raw_metric["ref_chars"],
            "cer": raw_metric["cer"],
        }

    candidate_final = dict(baseline_final)
    candidate_name = "v5_identity"
    candidate_raw_sha = None
    if raw_path is not None:
        raw_path = Path(raw_path)
        raw_rows = read_jsonl(raw_path)
        validate_raw_rows(raw_rows, row_ids)
        raw_by_id = {str(row["row_id"]): str(row.get("text") or "") for row in raw_rows}
        for key_row in key_rows:
            row_id = str(key_row["row_id"])
            if row_id in set(accepted_ids):
                candidate_final[row_id] = candidate_text_from_raw(
                    raw_by_id[row_id],
                    accepted=True,
                    apply_frontend_postprocess=True,
                    lexicon=lexicon,
                    entity_file=entity_file,
                )
            else:
                candidate_final[row_id] = "" if row_id in set(hard_ids) else baseline_final[row_id]
        candidate_name = raw_kind
        candidate_raw_sha = sha256_file(raw_path)

    pos_metric = compare_metrics(positive_ids, references, baseline_final, candidate_final)
    accepted_metric = compare_metrics(accepted_ids, references, baseline_final, candidate_final)
    hard_metric = compare_metrics(hard_ids, references, baseline_final, candidate_final)
    negative_decisions = [
        {
            "row_id": row_id,
            "baseline_nonempty": bool(normalize_text(baseline_final[row_id])),
            "candidate_nonempty": bool(normalize_text(candidate_final[row_id])),
            "same_decision": bool(normalize_text(baseline_final[row_id])) == bool(normalize_text(candidate_final[row_id])),
        }
        for row_id in negative_ids
    ]
    negative_mismatches = [row for row in negative_decisions if not row["same_decision"]]
    baseline_rr = sum(not row["baseline_nonempty"] for row in negative_decisions) / len(negative_decisions)
    candidate_rr = sum(not row["candidate_nonempty"] for row in negative_decisions) / len(negative_decisions)

    detail_rows: list[dict[str, Any]] = []
    for key_row in key_rows:
        row_id = str(key_row["row_id"])
        base = baseline_by_id[canonical_baseline_id(key_row)]
        detail_rows.append(
            {
                "row_id": row_id,
                "split": key_row["split"],
                "original_id": key_row["original_id"],
                "baseline_rejected": parse_bool(base.get("rejected")),
                "baseline_text": baseline_final[row_id],
                "candidate_text": candidate_final[row_id],
                "candidate_raw_text": "" if raw_path is None else raw_by_id.get(row_id, ""),
                "reference_text": references[row_id] if key_row["split"] == "pos" else "",
                "baseline_errors": "" if key_row["split"] == "neg" else metric([row_id], references, baseline_final)["errors"],
                "candidate_errors": "" if key_row["split"] == "neg" else metric([row_id], references, candidate_final)["errors"],
                "same_decision": row_id not in {row["row_id"] for row in negative_mismatches},
                "audio_path_for_listening": key_row.get("command_source", ""),
            }
        )
    write_csv(output_root / f"{candidate_name}_replay_rows.csv", detail_rows)

    summary = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-fixed-replay-20260809",
        "candidate": candidate_name,
        "evaluation_key_sha256": sha256_file(evaluation_key_path),
        "baseline_pos_csv_sha256": sha256_file(baseline_pos_path),
        "baseline_neg_csv_sha256": sha256_file(baseline_neg_path),
        "raw_input": str(Path(raw_path).resolve()) if raw_path else None,
        "raw_input_sha256": candidate_raw_sha,
        "fixed_policy": {
            "accepted_positive_rows": len(accepted_ids),
            "hard_rejected_positive_rows": len(hard_ids),
            "negative_rows_copied_from_v5": len(negative_ids),
            "lexicon_path": str(Path(lexicon_path).resolve()),
            "lexicon_sha256": sha256_file(lexicon_path),
            "entity_file": str(Path(entity_file).resolve()),
            "entity_file_sha256": sha256_file(entity_file),
            "lexicon_parameters": {
                "max_normalized_distance": 0.45,
                "max_length_ratio": 2.4,
                "min_input_chars": 2,
            },
            "recomputed_decision": False,
            "threshold_search": False,
        },
        "v5_identity_replay": identity_metrics,
        "raw_metrics": raw_summary,
        "positive": {
            "full": pos_metric,
            "accepted": accepted_metric,
            "hard_rejected": hard_metric,
        },
        "negative": {
            "rows": len(negative_decisions),
            "baseline_rr": baseline_rr,
            "candidate_rr": candidate_rr,
            "decision_mismatches": len(negative_mismatches),
            "mismatch_ids": [row["row_id"] for row in negative_mismatches],
        },
        "artifacts": {
            "detail_csv": str((output_root / f"{candidate_name}_replay_rows.csv").resolve()),
        },
    }
    write_json(output_root / f"{candidate_name}_replay_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed V25a.2 replay; never runs ASR")
    parser.add_argument("--evaluation-key", required=True)
    parser.add_argument("--baseline-pos-csv", required=True)
    parser.add_argument("--baseline-neg-csv", required=True)
    parser.add_argument("--raw-path", default=None, help="Frozen candidate raw JSONL; omit for identity replay")
    parser.add_argument("--raw-kind", default="paraformer_replay")
    parser.add_argument("--output-root", default="outputs/v25a2/replay")
    parser.add_argument("--lexicon-path", default="configs/commands_from_dev.txt")
    parser.add_argument("--entity-file", default="configs/domain_entities.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_replay(
        evaluation_key_path=args.evaluation_key,
        baseline_pos_path=args.baseline_pos_csv,
        baseline_neg_path=args.baseline_neg_csv,
        raw_path=args.raw_path,
        raw_kind=args.raw_kind,
        output_root=args.output_root,
        lexicon_path=args.lexicon_path,
        entity_file=args.entity_file,
    )
    print(json.dumps({
        "candidate": summary["candidate"],
        "identity_mismatch_rows": summary["v5_identity_replay"]["mismatch_rows"],
        "full_cer": summary["positive"]["full"]["candidate"]["cer"],
        "candidate_rr": summary["negative"]["candidate_rr"],
        "output_root": str(Path(args.output_root).resolve()),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
