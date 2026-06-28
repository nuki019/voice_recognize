from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .data import read_jsonl


FORBIDDEN_FINAL_FIELDS = {"label", "cer", "ref_chars", "识别文本"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a submission JSON against an input jsonl manifest.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--limit", type=int, default=0, help="Validate against the first N input rows.")
    parser.add_argument("--strict-final", action="store_true", help="Require final hidden-test row schema: id/content only.")
    parser.add_argument("--summary-output", default=None, help="Optional JSON validation summary path.")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_payload(path: Path, errors: list[str]) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"submission is not valid JSON: {exc}")
        return {}
    if not isinstance(payload, dict):
        errors.append("submission top-level value must be an object")
        return {}
    return payload


def duplicate_counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return {value: count for value, count in counts.items() if count > 1}


def find_forbidden_fields(value: Any, path: str = "$", limit: int = 20) -> list[str]:
    hits: list[str] = []
    if limit <= 0:
        return hits
    if isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{path}.{key}"
            if key in FORBIDDEN_FINAL_FIELDS:
                hits.append(child_path)
                if len(hits) >= limit:
                    return hits
            hits.extend(find_forbidden_fields(item, child_path, limit - len(hits)))
            if len(hits) >= limit:
                return hits
    elif isinstance(value, list):
        for index, item in enumerate(value):
            hits.extend(find_forbidden_fields(item, f"{path}[{index}]", limit - len(hits)))
            if len(hits) >= limit:
                return hits
    return hits


def validate_submission(args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    submission_path = Path(args.submission)
    if not submission_path.exists():
        errors.append(f"submission file does not exist: {submission_path}")
        payload: dict[str, Any] = {}
        submission_sha256 = None
    else:
        submission_sha256 = sha256_file(submission_path)
        payload = load_payload(submission_path, errors)

    forbidden_field_examples = find_forbidden_fields(payload)
    if forbidden_field_examples:
        message = (
            "submission contains local/evaluation-only fields: "
            + ", ".join(forbidden_field_examples[:5])
        )
        if args.strict_final:
            errors.append(message)
        else:
            warnings.append(message)

    limit = args.limit if args.limit > 0 else None
    samples = read_jsonl(args.input_jsonl, args.data_root, limit=limit)
    expected_ids = [sample.submit_id for sample in samples]
    expected_set = set(expected_ids)
    input_duplicates = duplicate_counts(expected_ids)
    if input_duplicates:
        errors.append(f"input manifest has duplicate submit ids: {len(input_duplicates)}")

    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        errors.append("submission must contain object field result")
        result = {}

    rows = result.get("results") if isinstance(result, dict) else None
    if not isinstance(rows, list):
        errors.append("submission must contain list field result.results")
        rows = []

    if "final_cer" not in result:
        warnings.append("result.final_cer is missing")
    elif args.strict_final and result.get("final_cer") not in ("", None):
        errors.append("strict final submission must leave result.final_cer empty")
    result_final_cer_empty = result.get("final_cer") in ("", None)

    if "duration" not in result:
        warnings.append("result.duration is missing")
    elif not isinstance(result.get("duration"), str):
        warnings.append("result.duration should be a string")
    result_duration_present = "duration" in result

    submitted_ids: list[str] = []
    row_schema_errors = 0
    strict_extra_rows = 0
    allowed_final_keys = {"id", "content"}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            row_schema_errors += 1
            if row_schema_errors <= 5:
                errors.append(f"result.results[{index}] must be an object")
            continue

        row_id = row.get("id")
        content = row.get("content")
        if not isinstance(row_id, str):
            row_schema_errors += 1
            if row_schema_errors <= 5:
                errors.append(f"result.results[{index}].id must be a string")
        else:
            submitted_ids.append(row_id)
        if not isinstance(content, str):
            row_schema_errors += 1
            if row_schema_errors <= 5:
                errors.append(f"result.results[{index}].content must be a string")

        extra_keys = set(row) - allowed_final_keys
        if extra_keys:
            if args.strict_final:
                strict_extra_rows += 1
                if strict_extra_rows <= 5:
                    errors.append(
                        f"result.results[{index}] has non-final fields: {', '.join(sorted(extra_keys))}"
                    )
            else:
                warnings.append(
                    f"result.results[{index}] has non-final fields: {', '.join(sorted(extra_keys))}"
                )

    duplicate_submitted = duplicate_counts(submitted_ids)
    submitted_set = set(submitted_ids)
    missing_ids = sorted(expected_set - submitted_set)
    extra_ids = sorted(submitted_set - expected_set)

    if len(rows) != len(samples):
        errors.append(f"row count mismatch: expected {len(samples)}, got {len(rows)}")
    if duplicate_submitted:
        errors.append(f"submission has duplicate ids: {len(duplicate_submitted)}")
    if missing_ids:
        errors.append(f"submission is missing expected ids: {len(missing_ids)}")
    if extra_ids:
        errors.append(f"submission has extra ids not present in input: {len(extra_ids)}")

    summary: dict[str, Any] = {
        "ok": not errors,
        "strict_final": bool(args.strict_final),
        "data_root": args.data_root,
        "input_jsonl": args.input_jsonl,
        "submission": str(submission_path),
        "submission_sha256": submission_sha256,
        "input_rows": len(samples),
        "submission_rows": len(rows),
        "unique_expected_ids": len(expected_set),
        "unique_submitted_ids": len(submitted_set),
        "input_duplicate_id_count": len(input_duplicates),
        "submission_duplicate_id_count": len(duplicate_submitted),
        "missing_count": len(missing_ids),
        "extra_count": len(extra_ids),
        "row_schema_error_count": row_schema_errors,
        "strict_extra_field_rows": strict_extra_rows,
        "forbidden_final_field_count": len(forbidden_field_examples),
        "forbidden_final_field_examples": forbidden_field_examples[:10],
        "result_final_cer_empty": result_final_cer_empty,
        "result_duration_present": result_duration_present,
        "missing_examples": missing_ids[:10],
        "extra_examples": extra_ids[:10],
        "duplicate_examples": list(duplicate_submitted)[:10],
        "errors": errors,
        "warnings": warnings[:20],
    }
    return not errors, summary


def main() -> None:
    args = parse_args()
    ok, summary = validate_submission(args)
    if args.summary_output:
        output = Path(args.summary_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
