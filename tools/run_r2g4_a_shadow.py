"""Protocol-safe Dataset-A shadow evaluator for an R2G4 candidate.

The runner deliberately separates three operations:

``prepare``
    Build a neutral, label-free manifest from official input records.
``seal``
    Validate and atomically seal candidate predictions without opening labels.
``evaluate``
    Verify the seal, then perform one label join and report CER/RR plus a
    paired speaker-cluster bootstrap.  Re-running an evaluated output returns
    the existing receipt without opening the label file again.

No model code is imported here.  Predictions can therefore be produced by a
separate offline runtime and audited independently of this evaluator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_SEED = 202615

# These names are checked recursively in raw and sealed *row* artifacts.  A
# receipt may mention label access and metrics after the explicit evaluation
# boundary, but no such field is allowed in a neutral manifest or prediction.
FORBIDDEN_KEYS = frozenset(
    {
        "split",
        "class",
        "subset",
        "partition",
        "reference",
        "ref",
        "reference_text",
        "label",
        "label_type",
        "pos_neg",
        "is_positive",
        "is_negative",
        "is_target",
        "target",
        "cer",
        "pos",
        "neg",
        "positive",
        "negative",
        "ground_truth",
        "groundtruth",
        "target_text",
        "target_present",
        "condition",
        "speaker_id",
        "speakerid",
        "识别文本",
        "参考文本",
        "标签",
        "类别",
        "正样本",
        "负样本",
    }
)
# Compatibility alias used by the older shadow runners and their tests.
FORBIDDEN = FORBIDDEN_KEYS


class ShadowError(RuntimeError):
    """Raised when an A-shadow protocol invariant is violated."""


def _normal_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"[\s_\-./\\:]+", "", text)


_FORBIDDEN_NORMALIZED = {_normal_key(key) for key in FORBIDDEN_KEYS}
_ID_KEYS = ("row_id", "id", "sample_id", "original_id", "uid", "编号", "样本id", "原始id")
_CONTENT_KEYS = (
    "content",
    "text",
    "prediction",
    "hypothesis",
    "transcript",
    "result_text",
    "output",
    "文本",
)
_REFERENCE_KEYS = (
    "reference_text",
    "reference",
    "ref",
    "target_text",
    "transcript",
    "识别文本",
    "参考文本",
    "label",
    "text",
)
_CLASS_KEYS = (
    "split",
    "class",
    "subset",
    "label",
    "label_type",
    "pos_neg",
    "is_positive",
    "is_target",
    "is_negative",
    "target",
    "target_present",
    "类别",
)
_CLUSTER_KEYS = ("cluster_id", "speaker_cluster", "speaker", "speaker_id", "group", "cluster", "说话人")
_OFFICIAL_ID_KEYS = ("id", "row_id", "sample_id", "uid", "编号", "样本id")
_WAKE_AUDIO_KEYS = ("唤醒音频", "wake_audio", "wake_audio_path", "wake")
_WAKE_TEXT_KEYS = ("唤醒文本", "wake_text", "kws_text", "wake")
_COMMAND_AUDIO_KEYS = ("识别音频", "command_audio", "command_audio_path", "audio", "wav")


def _path(value: str | os.PathLike[str]) -> Path:
    return Path(value).expanduser().resolve()


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    target = _path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


sha256 = sha256_file


def _runner_hash() -> str:
    # The function is called after the module has been loaded; hashing the
    # source gives receipts a reproducible binding to this runner revision.
    try:
        return sha256_file(Path(__file__))
    except OSError:
        return ""


def id_key(value: Any) -> str:
    """Return a type-sensitive canonical ID key.

    ``1`` and ``"1"`` intentionally have different keys.  This avoids the
    common ``str(id)`` collision while retaining the original JSON value in
    every emitted artifact.
    """

    if value is None:
        raise ShadowError("row ID cannot be null")
    if isinstance(value, bool):
        tag = "bool"
    elif isinstance(value, int):
        tag = "int"
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ShadowError("row ID must be finite")
        tag = "float"
    elif isinstance(value, str):
        tag = "str"
    else:
        raise ShadowError(f"row ID must be a scalar JSON value: {type(value).__name__}")
    return tag + ":" + json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _extract(row: Mapping[str, Any], keys: Sequence[str]) -> tuple[bool, Any]:
    for key in keys:
        if key in row:
            return True, row[key]
    # Accept case-insensitive aliases, but never coerce values.
    normalized = {_normal_key(key): key for key in row}
    for key in keys:
        found = normalized.get(_normal_key(key))
        if found is not None:
            return True, row[found]
    return False, None


def _official_neutral_row(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Project a source row onto the organizer-visible, label-free schema."""

    found_id, value_id = _extract(row, _OFFICIAL_ID_KEYS)
    row_id = value_id if found_id and value_id is not None else f"row_{index:08d}"
    output: dict[str, Any] = {"id": row_id, "row_id": row_id}
    for output_key, aliases in (
        ("唤醒音频", _WAKE_AUDIO_KEYS),
        ("唤醒文本", _WAKE_TEXT_KEYS),
        ("识别音频", _COMMAND_AUDIO_KEYS),
    ):
        found, value = _extract(row, aliases)
        if found and value is not None:
            output[output_key] = value
    output.setdefault("唤醒文本", "")
    return output


def extract_id(row: Mapping[str, Any], *, required: bool = True) -> Any:
    found, value = _extract(row, _ID_KEYS)
    if not found or value is None:
        if required:
            raise ShadowError(f"record has no usable ID: {row!r}")
        return None
    return value


def extract_content(row: Mapping[str, Any]) -> str:
    found, value = _extract(row, _CONTENT_KEYS)
    if not found or value is None:
        return ""
    if isinstance(value, (dict, list)):
        raise ShadowError("prediction content must be a scalar string/number")
    return str(value)


def _iter_json_object(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                raise ShadowError("JSON record arrays must contain objects")
            yield item
        return
    if isinstance(value, dict):
        # Official result files commonly wrap rows as result.results.
        for key in ("records", "results", "items", "samples", "data"):
            if key in value and isinstance(value[key], list):
                yield from _iter_json_object(value[key])
                return
        if "result" in value and isinstance(value["result"], (dict, list)):
            yield from _iter_json_object(value["result"])
            return
        yield value
        return
    raise ShadowError("JSON input must be an object or an array of objects")


def read_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read JSONL, JSON arrays, or common official result envelopes."""

    target = _path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    text = target.read_text(encoding="utf-8-sig")
    if target.suffix.lower() in {".jsonl", ".ndjson"}:
        records: list[dict[str, Any]] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ShadowError(f"invalid JSONL at {target}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ShadowError(f"JSONL row must be an object at {target}:{line_number}")
            records.append(value)
        return records
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        # Be liberal about extension-less JSONL files produced by small
        # offline runtimes, while still reporting a useful parse error.
        records: list[dict[str, Any]] = []
        try:
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ShadowError(f"JSONL row must be an object at {target}:{line_number}")
                records.append(item)
        except (json.JSONDecodeError, ShadowError) as line_exc:
            raise ShadowError(f"invalid JSON/JSONL: {target}: {exc}") from line_exc
        if records:
            return records
        raise ShadowError(f"invalid JSON: {target}: {exc}") from exc
    return list(_iter_json_object(value))


# The project historically called the JSONL reader ``read_jsonl``.  Keep the
# alias so small protocol tests can migrate without importing a model runner.
read_jsonl = read_records


def forbidden_hits(value: Any, *, _path_prefix: str = "$") -> list[str]:
    """Find forbidden field names recursively, retaining useful JSON paths."""

    hits: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = _normal_key(key)
            if normalized in _FORBIDDEN_NORMALIZED:
                hits.append(f"{_path_prefix}.{key}")
            hits.extend(forbidden_hits(child, _path_prefix=f"{_path_prefix}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(forbidden_hits(child, _path_prefix=f"{_path_prefix}[{index}]"))
    return hits


def assert_label_free(rows: Iterable[Mapping[str, Any]], context: str) -> None:
    hits: list[str] = []
    for index, row in enumerate(rows):
        hits.extend(forbidden_hits(row, _path_prefix=f"$[{index}]"))
    if hits:
        raise ShadowError(f"{context} contains forbidden label fields: {hits[:12]}")


def _sequence_digest(ids: Sequence[Any]) -> str:
    payload = "\n".join(id_key(value) for value in ids).encode("utf-8")
    return sha256_bytes(payload)


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    chunks = [
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    ]
    return ("\n".join(chunks) + ("\n" if chunks else "")).encode("utf-8")


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> str:
    """Write once with fsync+replace; identical retries are idempotent."""

    target = _path(path)
    if target.exists():
        existing = target.read_bytes()
        if existing == data:
            return sha256_bytes(existing)
        raise ShadowError(f"refusing to overwrite an existing artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.partial.", dir=str(target.parent))
        temporary = Path(name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.replace(temporary, target)
        except FileExistsError:
            # A concurrent writer won the race.  It is safe only if it wrote
            # the exact same bytes.
            if target.read_bytes() != data:
                raise ShadowError(f"concurrent artifact differs: {target}")
        return sha256_bytes(data)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_write_jsonl(path: str | os.PathLike[str], rows: Sequence[Mapping[str, Any]]) -> str:
    return atomic_write_bytes(path, _jsonl_bytes(rows))


def atomic_write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> str:
    data = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return atomic_write_bytes(path, data)


EXPERIMENT_MATRIX_FIELDS = (
    "created_at",
    "evaluation_class",
    "candidate",
    "partition",
    "rows",
    "ref_chars",
    "errors",
    "cer",
    "rr",
    "quality_equal",
    "quality_contribution_80pct",
    "false_rejects",
    "false_accepts",
    "accepted_positive",
    "baseline_candidate",
    "delta_cer_vs_baseline",
    "delta_rr_vs_baseline",
    "delta_quality_vs_baseline",
    "error_characters_reduced",
    "new_false_accepts",
    "bootstrap_iterations",
    "bootstrap_cer_ci95_low",
    "bootstrap_cer_ci95_high",
    "bootstrap_rr_ci95_low",
    "bootstrap_rr_ci95_high",
    "bootstrap_quality_ci95_low",
    "bootstrap_quality_ci95_high",
    "bootstrap_quality_p_not_better",
    "seed",
    "manifest_sha256",
    "runner_sha256",
    "decision",
)


def write_experiment_matrix(path: str | os.PathLike[str], rows: Sequence[Mapping[str, Any]]) -> str:
    """Atomically write the append-only, label-derived experiment matrix."""

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(EXPERIMENT_MATRIX_FIELDS), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in EXPERIMENT_MATRIX_FIELDS})
    return atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


atomic_jsonl_new = atomic_write_jsonl
atomic_json_new = atomic_write_json
atomic_jsonl = atomic_write_jsonl
atomic_json = atomic_write_json


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    target = _path(path)
    try:
        value = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShadowError(f"cannot read JSON receipt: {target}: {exc}") from exc
    if not isinstance(value, dict):
        raise ShadowError(f"receipt must be a JSON object: {target}")
    return value


def _verify_artifact(path: str | os.PathLike[str], expected: str, label: str) -> None:
    actual = sha256_file(path)
    if actual.lower() != str(expected).lower():
        raise ShadowError(f"{label} hash mismatch: {actual} != {expected}")


def _safe_receipt(path: Path, artifact_type: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    receipt = read_json(path)
    if receipt.get("artifact_type") != artifact_type:
        raise ShadowError(f"unexpected receipt type at {path}: {receipt.get('artifact_type')!r}")
    return receipt


def _manifest_ids(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    ids = [extract_id(row) for row in rows]
    keys = [id_key(value) for value in ids]
    if len(set(keys)) != len(keys):
        raise ShadowError("duplicate IDs in manifest")
    return ids


def _row_alias_ids(row: Mapping[str, Any]) -> list[Any]:
    values: list[Any] = []
    for key in _ID_KEYS:
        if key in row and row[key] is not None:
            value = row[key]
            if id_key(value) not in {id_key(item) for item in values}:
                values.append(value)
    return values


def _align_to_manifest(
    manifest_rows: Sequence[Mapping[str, Any]],
    incoming_rows: Sequence[Mapping[str, Any]],
    *,
    context: str,
) -> list[dict[str, Any]]:
    """Align a file to manifest order, accepting row_id or original id aliases."""

    if len(incoming_rows) != len(manifest_rows):
        raise ShadowError(f"{context} row count mismatch: {len(incoming_rows)} != {len(manifest_rows)}")
    aligned: list[dict[str, Any]] = []
    used: set[str] = set()
    for index, (expected, incoming) in enumerate(zip(manifest_rows, incoming_rows)):
        incoming_id = extract_id(incoming)
        accepted = {id_key(value) for value in _row_alias_ids(expected)}
        incoming_key = id_key(incoming_id)
        if incoming_key not in accepted:
            raise ShadowError(
                f"{context} ID/order mismatch at index {index}: {incoming_id!r} does not match {sorted(accepted)!r}"
            )
        expected_id = extract_id(expected)
        expected_key = id_key(expected_id)
        if expected_key in used:
            raise ShadowError(f"{context} duplicate aligned ID: {expected_id!r}")
        used.add(expected_key)
        aligned.append(dict(incoming))
    return aligned


def _official_id(row: Mapping[str, Any]) -> Any:
    for key in ("original_id", "id", "sample_id", "uid", "row_id"):
        if key in row and row[key] is not None:
            return row[key]
    return extract_id(row)


def _default_receipt(path: Path, name: str) -> Path:
    return path.with_name(name)


def prepare_neutral_manifest(
    input_path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str],
    receipt_path: str | os.PathLike[str] | None = None,
    *,
    candidate: str = "r2g4",
) -> dict[str, Any]:
    """Create a label-free manifest and an append-only preparation receipt."""

    source = _path(input_path)
    manifest = _path(manifest_path)
    receipt = _path(receipt_path) if receipt_path is not None else _default_receipt(manifest, "neutral_manifest_receipt.json")
    if source in {manifest, receipt} or manifest == receipt:
        raise ShadowError("input and output paths must be distinct")

    existing = _safe_receipt(receipt, "R2G4_A_NEUTRAL_MANIFEST_RECEIPT")
    if existing is not None:
        if existing.get("candidate") != candidate:
            raise ShadowError(f"neutral receipt candidate mismatch: {existing.get('candidate')!r} != {candidate!r}")
        if _path(existing["source"]["path"]) != source or _path(existing["manifest"]["path"]) != manifest:
            raise ShadowError("neutral receipt paths do not match requested inputs")
        _verify_artifact(manifest, existing["manifest"]["sha256"], "neutral manifest")
        _verify_artifact(source, existing["source"]["sha256"], "neutral source")
        return existing

    source_hash_before = sha256_file(source)
    source_rows = read_records(source)
    source_hash_after = sha256_file(source)
    if source_hash_before != source_hash_after:
        raise ShadowError("neutral source changed while it was being read")
    if not source_rows:
        raise ShadowError("cannot prepare an empty neutral manifest")
    # A source containing labels is rejected rather than silently stripped.
    assert_label_free(source_rows, "neutral source")

    output_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, source_row in enumerate(source_rows):
        row = _official_neutral_row(source_row, index)
        row_id = row["row_id"]
        key = id_key(row_id)
        if key in seen:
            raise ShadowError(f"duplicate source ID: {row_id!r}")
        seen.add(key)
        output_rows.append(row)
    assert_label_free(output_rows, "neutral manifest")

    manifest_hash = atomic_write_jsonl(manifest, output_rows)
    ids = [extract_id(row) for row in output_rows]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "R2G4_A_NEUTRAL_MANIFEST_RECEIPT",
        "status": "NEUTRAL_MANIFEST_READY",
        "candidate": candidate,
        "created_at": utc_now(),
        "source": {"path": str(source), "sha256": source_hash_after, "rows": len(source_rows)},
        "manifest": {"path": str(manifest), "sha256": manifest_hash, "rows": len(output_rows)},
        "row_id_sequence_sha256": _sequence_digest(ids),
        "forbidden_field_hits": [],
        "source_projection": "official_input_fields_only",
        "dataset_a_label_access": 0,
        "labels_joined_only_after_prediction_seal": False,
        "runner_sha256": _runner_hash(),
    }
    atomic_write_json(receipt, payload)
    return payload


def _load_manifest(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    rows = read_records(path)
    if not rows:
        raise ShadowError("neutral manifest is empty")
    assert_label_free(rows, "neutral manifest")
    _manifest_ids(rows)
    return rows


def seal_predictions(
    manifest_path: str | os.PathLike[str],
    predictions_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    candidate: str = "r2g4",
    receipt_path: str | os.PathLike[str] | None = None,
    sealed_path: str | os.PathLike[str] | None = None,
    official_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate and atomically seal label-free candidate predictions."""

    manifest = _path(manifest_path)
    predictions = _path(predictions_path)
    if manifest == predictions:
        raise ShadowError("manifest and predictions must be distinct")
    root = _path(output_dir) if output_dir is not None else manifest.parent
    root.mkdir(parents=True, exist_ok=True)
    seal_receipt = _path(receipt_path) if receipt_path is not None else root / "prediction_seal_receipt.json"
    sealed = _path(sealed_path) if sealed_path is not None else root / "predictions_sealed.jsonl"
    official = _path(official_path) if official_path is not None else root / "official_result_sealed.json"
    output_paths = (seal_receipt, sealed, official)
    if len({str(path) for path in output_paths}) != len(output_paths) or any(path in {manifest, predictions} for path in output_paths):
        raise ShadowError("seal outputs must be distinct from each other and from inputs")

    existing = _safe_receipt(seal_receipt, "R2G4_A_PREDICTION_SEAL_RECEIPT")
    if existing is not None:
        if existing.get("candidate") != candidate:
            raise ShadowError(f"prediction seal candidate mismatch: {existing.get('candidate')!r} != {candidate!r}")
        if _path(existing["manifest"]["path"]) != manifest or _path(existing["prediction_source"]["path"]) != predictions:
            raise ShadowError("prediction seal paths do not match requested inputs")
        for item, label in ((existing["manifest"], "neutral manifest"), (existing["prediction_source"], "prediction source"), (existing["sealed_prediction"], "sealed prediction"), (existing["official_result"], "official result")):
            _verify_artifact(item["path"], item["sha256"], label)
        return existing

    manifest_rows = _load_manifest(manifest)
    prediction_hash_before = sha256_file(predictions)
    prediction_rows = read_records(predictions)
    prediction_hash_after = sha256_file(predictions)
    if prediction_hash_before != prediction_hash_after:
        raise ShadowError("candidate predictions changed while they were being read")
    assert_label_free(prediction_rows, "candidate predictions")
    aligned = _align_to_manifest(manifest_rows, prediction_rows, context="candidate predictions")
    sealed_rows: list[dict[str, Any]] = []
    official_rows: list[dict[str, Any]] = []
    for manifest_row, prediction_row in zip(manifest_rows, aligned):
        row_id = extract_id(manifest_row)
        content = extract_content(prediction_row)
        sealed_rows.append({"row_id": row_id, "content": content})
        official_rows.append({"id": _official_id(manifest_row), "content": content})
    assert_label_free(sealed_rows, "sealed predictions")
    sealed_hash = atomic_write_jsonl(sealed, sealed_rows)
    # final_cer is intentionally blank: it is not an evaluation result at the
    # seal boundary.  The result rows themselves remain label-free.
    official_payload = {"result": {"results": official_rows, "final_cer": "", "duration": ""}}
    official_hash = atomic_write_json(official, official_payload)
    receipt_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "R2G4_A_PREDICTION_SEAL_RECEIPT",
        "status": "PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
        "candidate": candidate,
        "created_at": utc_now(),
        "rows": len(sealed_rows),
        "manifest": {"path": str(manifest), "sha256": sha256_file(manifest), "rows": len(manifest_rows)},
        "prediction_source": {"path": str(predictions), "sha256": prediction_hash_after, "rows": len(prediction_rows)},
        "sealed_prediction": {"path": str(sealed), "sha256": sealed_hash, "rows": len(sealed_rows)},
        "official_result": {"path": str(official), "sha256": official_hash, "rows": len(official_rows)},
        "row_id_sequence_sha256": _sequence_digest([extract_id(row) for row in manifest_rows]),
        "forbidden_field_hits": [],
        "dataset_a_label_access": 0,
        "labels_joined_only_after_prediction_seal": True,
        "runner_sha256": _runner_hash(),
    }
    atomic_write_json(seal_receipt, receipt_payload)
    return receipt_payload


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).strip()
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|]", "", value)
    return value.lower()


def edit_distance(reference: str, hypothesis: str) -> int:
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            cost = 0 if ref_char == hyp_char else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def cer_counts(reference: Any, hypothesis: Any) -> tuple[int, int]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    return edit_distance(ref, hyp), len(ref)


def _class_value(row: Mapping[str, Any]) -> tuple[bool, bool]:
    found, value = _extract(row, _CLASS_KEYS)
    if found:
        normalized_keys = {_normal_key(key): key for key in row}
        source_key = next(
            (normalized_keys.get(_normal_key(key)) for key in _CLASS_KEYS if _normal_key(key) in normalized_keys),
            "",
        )
        if _normal_key(source_key) == _normal_key("is_negative"):
            if not isinstance(value, bool):
                raise ShadowError(f"is_negative must be boolean: {value!r}")
            return not value, True
        if isinstance(value, bool):
            return bool(value), True
        text = _normal_key(value)
        if text in {"pos", "positive", "1", "true", "target", "present", "yes", "正样本"}:
            return True, True
        if text in {"neg", "negative", "0", "false", "non_target", "nontarget", "absent", "no", "负样本"}:
            return False, True
        # Some legacy evaluation keys use ``label`` for the reference text
        # and omit an explicit split.  Let _reference_value handle that form;
        # unknown values in an actual split/class field remain hard failures.
        found_key, _ = _extract(row, ("label",))
        if found_key and not _extract(row, ("split", "class", "subset", "label_type"))[0]:
            return False, False
        raise ShadowError(f"unknown positive/negative class value: {value!r}")
    return False, False


def _reference_value(row: Mapping[str, Any]) -> str | None:
    found, value = _extract(row, _REFERENCE_KEYS)
    if not found or value is None:
        return None
    if isinstance(value, (dict, list)):
        raise ShadowError("reference text must be scalar")
    return str(value)


def _cluster_value(row: Mapping[str, Any]) -> Any | None:
    found, value = _extract(row, _CLUSTER_KEYS)
    return value if found else None


def _parse_labels(manifest_rows: Sequence[Mapping[str, Any]], label_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    aligned = _align_to_manifest(manifest_rows, label_rows, context="evaluation labels")
    joined: list[dict[str, Any]] = []
    for manifest_row, label_row in zip(manifest_rows, aligned):
        positive, explicit = _class_value(label_row)
        reference = _reference_value(label_row)
        if not explicit:
            if reference is None:
                raise ShadowError(f"label row has neither class nor reference: {label_row!r}")
            positive = True
        if positive and reference is None:
            raise ShadowError(f"positive label is missing reference text for {extract_id(manifest_row)!r}")
        cluster = _cluster_value(label_row)
        split_found, split_value = _extract(label_row, ("split", "subset", "partition"))
        joined.append(
            {
                "row_id": extract_id(manifest_row),
                "positive": bool(positive),
                "reference": reference or "",
                "cluster_id": cluster,
                "label_split": str(split_value) if split_found and split_value is not None else None,
            }
        )
    return joined


def _parse_clusters(
    manifest_rows: Sequence[Mapping[str, Any]],
    label_join: list[dict[str, Any]],
    cluster_path: str | os.PathLike[str] | None,
    *,
    preloaded_records: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    if cluster_path is None:
        if all(item["cluster_id"] is not None for item in label_join):
            for item in label_join:
                item["cluster_id"] = item["cluster_id"]
            return
        raise ShadowError("speaker-cluster assignments are required for bootstrap")
    cluster_records = list(preloaded_records) if preloaded_records is not None else read_records(cluster_path)
    # A map-shaped JSON file is accepted by read_records as one object; detect
    # it before treating it as a row.
    if len(cluster_records) == 1 and not any(key in cluster_records[0] for key in (*_ID_KEYS, *_CLUSTER_KEYS)):
        mapping = cluster_records[0]
        cluster_records = [{"row_id": key, "cluster_id": value} for key, value in mapping.items()]
    aligned = _align_to_manifest(manifest_rows, cluster_records, context="cluster assignments")
    by_id = {id_key(extract_id(manifest_row)): cluster for manifest_row, cluster in zip(manifest_rows, aligned)}
    for item in label_join:
        cluster = _cluster_value(by_id[id_key(item["row_id"])])
        if cluster is None:
            raise ShadowError(f"missing cluster assignment for {item['row_id']!r}")
        item["cluster_id"] = cluster


def _parse_prediction_file(
    manifest_rows: Sequence[Mapping[str, Any]],
    path: str | os.PathLike[str],
    *,
    label_free: bool = True,
) -> list[str]:
    rows = read_records(path)
    if label_free:
        assert_label_free(rows, f"predictions {path}")
    aligned = _align_to_manifest(manifest_rows, rows, context=f"predictions {path}")
    return [extract_content(row) for row in aligned]


def _metric_rows(joined: Sequence[Mapping[str, Any]], texts: Sequence[str]) -> dict[str, Any]:
    if len(joined) != len(texts):
        raise ShadowError("metric row/text length mismatch")
    errors = ref_chars = false_rejects = accepted_positive = false_accepts = 0
    positive_rows = negative_rows = 0
    for item, text in zip(joined, texts):
        accepted = bool(normalize_text(text))
        if bool(item["positive"]):
            positive_rows += 1
            edits, chars = cer_counts(item["reference"], text)
            errors += edits
            ref_chars += chars
            accepted_positive += int(accepted)
            false_rejects += int(not accepted)
        else:
            negative_rows += 1
            false_accepts += int(accepted)
    cer_value = errors / max(ref_chars, 1)
    rr_value = (negative_rows - false_accepts) / negative_rows if negative_rows else 0.0
    quality = 0.5 * (1.0 - cer_value) + 0.5 * rr_value
    return {
        "rows": len(joined),
        "positive_rows": positive_rows,
        "negative_rows": negative_rows,
        "errors": errors,
        "ref_chars": ref_chars,
        "cer": cer_value,
        "false_rejects": false_rejects,
        "accepted_positive": accepted_positive,
        "false_accepts": false_accepts,
        "rr": rr_value,
        "quality_equal": quality,
        "quality_contribution_80pct": 0.8 * quality,
    }


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _bootstrap_summary(values: Sequence[float], *, lower_is_better: bool) -> dict[str, Any]:
    if not values:
        return {"valid_replicates": 0, "mean": None, "median": None, "ci95": [None, None], "p_not_better": None}
    not_better = sum(value >= 0.0 for value in values) if lower_is_better else sum(value <= 0.0 for value in values)
    return {
        "valid_replicates": len(values),
        "mean": sum(values) / len(values),
        "median": _quantile(values, 0.5),
        "ci95": [_quantile(values, 0.025), _quantile(values, 0.975)],
        "p_not_better": not_better / len(values),
        "direction": "lower_is_better" if lower_is_better else "higher_is_better",
    }


def _row_metric_stat(item: Mapping[str, Any], text: str) -> tuple[int, int, int, int]:
    """Return (edits, reference_chars, false_accept, class_count) for one row."""

    if bool(item["positive"]):
        edits, chars = cer_counts(item["reference"], text)
        return edits, chars, 0, 0
    return 0, 0, int(bool(normalize_text(text))), 1


def paired_cluster_bootstrap(
    joined: Sequence[Mapping[str, Any]],
    candidate_texts: Sequence[str],
    baseline_texts: Sequence[str] | None = None,
    *,
    iterations: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired bootstrap over speaker clusters with deterministic RNG.

    Candidate and baseline are evaluated on the same resampled rows in every
    replicate.  If a cluster contains only one class, redraws continue until
    both CER and RR denominators are represented; the receipt records both the
    requested and valid replicate counts.
    """

    if len(joined) != len(candidate_texts):
        raise ShadowError("bootstrap row/text length mismatch")
    if baseline_texts is not None and len(baseline_texts) != len(joined):
        raise ShadowError("baseline/bootstrap row length mismatch")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(joined):
        cluster = item.get("cluster_id")
        if cluster is None:
            raise ShadowError(f"missing cluster for bootstrap row {item.get('row_id')!r}")
        groups[id_key(cluster)].append(index)
    keys = sorted(groups)
    if not keys:
        raise ShadowError("no speaker clusters available")
    requested = max(0, int(iterations))
    rng = random.Random(int(seed))
    cer_values: list[float] = []
    rr_values: list[float] = []
    quality_values: list[float] = []
    candidate_cer_values: list[float] = []
    candidate_rr_values: list[float] = []
    candidate_quality_values: list[float] = []
    candidate_stats = [_row_metric_stat(item, text) for item, text in zip(joined, candidate_texts)]
    baseline_stats = (
        None
        if baseline_texts is None
        else [_row_metric_stat(item, text) for item, text in zip(joined, baseline_texts)]
    )
    attempts = 0
    max_attempts = max(requested * 100, 100)
    while len(candidate_quality_values) < requested and attempts < max_attempts:
        attempts += 1
        sampled_keys = [rng.choice(keys) for _ in keys]
        sampled_indices = [index for key in sampled_keys for index in groups[key]]
        if not any(bool(joined[index]["positive"]) for index in sampled_indices):
            continue
        if not any(not bool(joined[index]["positive"]) for index in sampled_indices):
            continue
        cand_errors = cand_chars = cand_false_accepts = cand_negatives = 0
        for index in sampled_indices:
            edits, chars, false_accept, negative = candidate_stats[index]
            cand_errors += edits
            cand_chars += chars
            cand_false_accepts += false_accept
            cand_negatives += negative
        cand_cer = cand_errors / max(cand_chars, 1)
        cand_rr = (cand_negatives - cand_false_accepts) / cand_negatives if cand_negatives else 0.0
        cand_quality = 0.5 * (1.0 - cand_cer) + 0.5 * cand_rr
        candidate_cer_values.append(float(cand_cer))
        candidate_rr_values.append(float(cand_rr))
        candidate_quality_values.append(float(cand_quality))
        if baseline_stats is not None:
            base_errors = base_chars = base_false_accepts = base_negatives = 0
            for index in sampled_indices:
                edits, chars, false_accept, negative = baseline_stats[index]
                base_errors += edits
                base_chars += chars
                base_false_accepts += false_accept
                base_negatives += negative
            base_cer = base_errors / max(base_chars, 1)
            base_rr = (base_negatives - base_false_accepts) / base_negatives if base_negatives else 0.0
            base_quality = 0.5 * (1.0 - base_cer) + 0.5 * base_rr
            cer_values.append(float(cand_cer) - float(base_cer))
            rr_values.append(float(cand_rr) - float(base_rr))
            quality_values.append(float(cand_quality) - float(base_quality))
    if requested and len(candidate_quality_values) < requested:
        raise ShadowError(
            f"could not draw {requested} valid cluster replicates; got {len(candidate_quality_values)} after {attempts} attempts"
        )
    result: dict[str, Any] = {
        "paired": baseline_texts is not None,
        "seed": int(seed),
        "requested_replicates": requested,
        "valid_replicates": len(candidate_quality_values),
        "clusters": len(keys),
        "attempts": attempts,
        "candidate": {
            "cer": _bootstrap_summary(candidate_cer_values, lower_is_better=True),
            "rr": _bootstrap_summary(candidate_rr_values, lower_is_better=False),
            "quality_equal": _bootstrap_summary(candidate_quality_values, lower_is_better=False),
        },
    }
    if baseline_texts is not None:
        result["delta_candidate_minus_baseline"] = {
            "cer": _bootstrap_summary(cer_values, lower_is_better=True),
            "rr": _bootstrap_summary(rr_values, lower_is_better=False),
            "quality_equal": _bootstrap_summary(quality_values, lower_is_better=False),
        }
    return result


def _binom_two_sided(successes: int, trials: int) -> float:
    if trials <= 0:
        return 1.0
    successes = max(0, min(int(successes), int(trials)))
    observed = math.comb(trials, successes)
    numerator = sum(
        math.comb(trials, index)
        for index in range(trials + 1)
        if math.comb(trials, index) <= observed
    )
    # Use an integer denominator: converting 2**n to a float first overflows
    # for the 1,364 positive rows in Dataset A.
    return min(1.0, numerator / (1 << trials))


def _paired_row_deltas(
    joined: Sequence[Mapping[str, Any]],
    candidate_texts: Sequence[str],
    baseline_texts: Sequence[str] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    details: list[dict[str, Any]] = []
    if baseline_texts is None:
        return details, {}
    positive_better = positive_worse = negative_base_only = negative_candidate_only = 0
    for item, candidate, baseline in zip(joined, candidate_texts, baseline_texts):
        accepted_candidate = bool(normalize_text(candidate))
        accepted_baseline = bool(normalize_text(baseline))
        detail: dict[str, Any] = {
            "row_id": item["row_id"],
            "positive": bool(item["positive"]),
            "cluster_id": item["cluster_id"],
            "candidate_accepted": accepted_candidate,
            "baseline_accepted": accepted_baseline,
        }
        if bool(item["positive"]):
            base_edit, chars = cer_counts(item["reference"], baseline)
            candidate_edit, candidate_chars = cer_counts(item["reference"], candidate)
            if chars != candidate_chars:
                raise ShadowError("reference denominator differs between paired predictions")
            detail.update(
                {
                    "reference_chars": chars,
                    "baseline_edits": base_edit,
                    "candidate_edits": candidate_edit,
                    "edit_delta_candidate_minus_baseline": candidate_edit - base_edit,
                    "helped": candidate_edit < base_edit,
                    "harmed": candidate_edit > base_edit,
                }
            )
            positive_better += int(candidate_edit < base_edit)
            positive_worse += int(candidate_edit > base_edit)
        else:
            base_correct = not accepted_baseline
            candidate_correct = not accepted_candidate
            detail.update(
                {
                    "baseline_correct_reject": base_correct,
                    "candidate_correct_reject": candidate_correct,
                    "false_accept_change": int(accepted_candidate) - int(accepted_baseline),
                }
            )
            negative_base_only += int(base_correct and not candidate_correct)
            negative_candidate_only += int(candidate_correct and not base_correct)
        details.append(detail)
    positive_trials = positive_better + positive_worse
    negative_trials = negative_base_only + negative_candidate_only
    return details, {
        "positive_error_better_rows": positive_better,
        "positive_error_worse_rows": positive_worse,
        "positive_two_sided_sign_test_p": _binom_two_sided(positive_better, positive_trials),
        "negative_baseline_only_correct": negative_base_only,
        "negative_candidate_only_correct": negative_candidate_only,
        "negative_exact_mcnemar_p": _binom_two_sided(negative_candidate_only, negative_trials),
    }


def evaluate_sealed(
    manifest_path: str | os.PathLike[str],
    labels_path: str | os.PathLike[str],
    cluster_path: str | os.PathLike[str] | None = None,
    seal_receipt_path: str | os.PathLike[str] | None = None,
    *,
    baseline_predictions_path: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    candidate: str = "r2g4",
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Join labels exactly once after a verified prediction seal."""

    manifest = _path(manifest_path)
    root = manifest.parent
    seal_receipt = _path(seal_receipt_path) if seal_receipt_path is not None else root / "prediction_seal_receipt.json"
    output = _path(output_path) if output_path is not None else root / "evaluation_receipt.json"
    label_join_marker = output.with_name(output.name + ".label_join_started.json")
    if output in {_path(labels_path), manifest, seal_receipt} or label_join_marker in {_path(labels_path), manifest, seal_receipt}:
        raise ShadowError("evaluation output/marker must not overwrite an input or seal receipt")

    # This check intentionally precedes labels_path existence/read.  A retry
    # therefore cannot consume the label file a second time.
    existing = _safe_receipt(output, "R2G4_A_SHADOW_EVALUATION_RECEIPT")
    if existing is not None:
        if existing.get("candidate") != candidate:
            raise ShadowError(f"evaluation receipt candidate mismatch: {existing.get('candidate')!r} != {candidate!r}")
        if _path(existing["manifest"]["path"]) != manifest or _path(existing["evaluation_key"]["path"]) != _path(labels_path):
            raise ShadowError("evaluation receipt paths do not match requested inputs")
        if "manifest" in existing:
            _verify_artifact(existing["manifest"]["path"], existing["manifest"]["sha256"], "evaluated manifest")
        if "prediction_seal_receipt" in existing:
            _verify_artifact(
                existing["prediction_seal_receipt"]["path"],
                existing["prediction_seal_receipt"]["sha256"],
                "evaluated seal receipt",
            )
        return existing
    seal = _safe_receipt(seal_receipt, "R2G4_A_PREDICTION_SEAL_RECEIPT")
    if seal is None:
        raise ShadowError("prediction seal receipt is required before Dataset-A label join")
    seal_manifest_path = _path(seal["manifest"]["path"])
    if seal_manifest_path != manifest:
        raise ShadowError(f"seal belongs to a different manifest: {seal_manifest_path} != {manifest}")
    _verify_artifact(seal["manifest"]["path"], seal["manifest"]["sha256"], "sealed manifest")
    _verify_artifact(seal["sealed_prediction"]["path"], seal["sealed_prediction"]["sha256"], "sealed prediction")
    if int(seal.get("dataset_a_label_access", -1)) != 0:
        raise ShadowError("prediction seal already reports label access")
    if seal.get("status") != "PREDICTIONS_SEALED_BEFORE_LABEL_JOIN":
        raise ShadowError(f"invalid prediction seal status: {seal.get('status')!r}")
    if label_join_marker.is_file():
        marker = read_json(label_join_marker)
        raise ShadowError(
            "Dataset-A labels were already consumed by an unfinished evaluation; "
            f"inspect the append-only marker: {label_join_marker} ({marker.get('status')})"
        )

    manifest_rows = _load_manifest(manifest)
    sealed_predictions = _parse_prediction_file(manifest_rows, seal["sealed_prediction"]["path"])
    # Mark the one-time boundary *before* opening/parsing labels.  A crash or
    # malformed key after this point must fail closed rather than reconsume A.
    label_hash = sha256_file(labels_path)
    marker_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "R2G4_A_LABEL_JOIN_STARTED_RECEIPT",
        "status": "LABEL_JOIN_STARTED",
        "created_at": utc_now(),
        "labels_joined_only_after_prediction_seal": True,
        "dataset_a_label_access": 1,
        "label_join_count": 1,
        "evaluation_key": {"path": str(_path(labels_path)), "sha256": label_hash},
        "prediction_seal_receipt": {"path": str(seal_receipt), "sha256": sha256_file(seal_receipt)},
        "runner_sha256": _runner_hash(),
    }
    # This write is the point of no return for label access.  If any later
    # validation fails, a retry sees the marker and refuses to read labels a
    # second time.
    atomic_write_json(label_join_marker, marker_payload)
    # Only now open/parse labels.  This is the sole parsed label read in a
    # fresh evaluation.
    labels = read_records(labels_path)
    if sha256_file(labels_path) != label_hash:
        raise ShadowError("evaluation key changed while it was being read")
    joined = _parse_labels(manifest_rows, labels)
    same_label_cluster_file = cluster_path is not None and _path(cluster_path) == _path(labels_path)
    _parse_clusters(
        manifest_rows,
        joined,
        cluster_path,
        preloaded_records=labels if same_label_cluster_file else None,
    )
    baseline: list[str] | None = None
    if baseline_predictions_path is not None:
        baseline = _parse_prediction_file(manifest_rows, baseline_predictions_path)

    candidate_metrics = _metric_rows(joined, sealed_predictions)
    baseline_metrics = _metric_rows(joined, baseline) if baseline is not None else None
    delta: dict[str, Any] | None = None
    if baseline_metrics is not None:
        delta = {
            "cer": candidate_metrics["cer"] - baseline_metrics["cer"],
            "rr": candidate_metrics["rr"] - baseline_metrics["rr"],
            "quality_equal": candidate_metrics["quality_equal"] - baseline_metrics["quality_equal"],
            "error_characters_reduced": baseline_metrics["errors"] - candidate_metrics["errors"],
            "new_false_accepts": candidate_metrics["false_accepts"] - baseline_metrics["false_accepts"],
        }
        new_false_accepts = int(delta["new_false_accepts"])
        delta["error_reduction_per_new_false_accept"] = (
            None if new_false_accepts <= 0 else delta["error_characters_reduced"] / new_false_accepts
        )

    bootstrap = paired_cluster_bootstrap(
        joined,
        sealed_predictions,
        baseline,
        iterations=bootstrap_iters,
        seed=seed,
    )
    row_deltas, tests = _paired_row_deltas(joined, sealed_predictions, baseline)
    receipt_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "R2G4_A_SHADOW_EVALUATION_RECEIPT",
        "status": "A_SHADOW_EVALUATED",
        "candidate": candidate,
        "created_at": utc_now(),
        "labels_joined_only_after_prediction_seal": True,
        "dataset_a_label_access": 1,
        "label_join_count": 1,
        "manifest": {"path": str(manifest), "sha256": sha256_file(manifest), "rows": len(manifest_rows)},
        "prediction_seal_receipt": {"path": str(seal_receipt), "sha256": sha256_file(seal_receipt)},
        "evaluation_key": {"path": str(_path(labels_path)), "sha256": sha256_file(labels_path), "rows": len(labels)},
        "label_join_receipt": {"path": str(label_join_marker), "sha256": sha256_file(label_join_marker)},
        "cluster_assignments": None
        if cluster_path is None
        else {
            "path": str(_path(cluster_path)),
            "sha256": sha256_file(cluster_path),
            "rows": len(labels) if same_label_cluster_file else len(read_records(cluster_path)),
        },
        "metrics": {"candidate": candidate_metrics, "baseline": baseline_metrics},
        "delta_candidate_minus_baseline": delta,
        "paired_cluster_bootstrap": bootstrap,
        "paired_tests": tests,
        "row_deltas": row_deltas,
        "forbidden_field_hits": [],
        "runner_sha256": _runner_hash(),
    }
    atomic_write_json(output, receipt_payload)
    return receipt_payload


def _partition_map(path: str | os.PathLike[str] | None, manifest_rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Read a pre-registered, label-free partition map for all/dev/holdout."""

    if path is None:
        return {id_key(extract_id(row)): "all" for row in manifest_rows}
    records = read_records(path)
    result: dict[str, str] = {}
    for record in records:
        row_id = extract_id(record)
        value = record.get("partition", record.get("role", record.get("subset")))
        if value is None:
            raise ShadowError(f"partition map row lacks partition: {record!r}")
        text = str(value).strip().lower()
        if text not in {"dev", "holdout", "all"}:
            raise ShadowError(f"invalid partition {value!r}")
        key = id_key(row_id)
        if key in result:
            raise ShadowError(f"duplicate partition map ID: {row_id!r}")
        result[key] = text
    expected = {id_key(extract_id(row)) for row in manifest_rows}
    if set(result) != expected:
        missing = expected - set(result)
        extra = set(result) - expected
        raise ShadowError(f"partition map IDs differ; missing={len(missing)} extra={len(extra)}")
    return result


def _metric_for_indices(joined: Sequence[Mapping[str, Any]], texts: Sequence[str], indices: Sequence[int]) -> dict[str, Any]:
    return _metric_rows([joined[index] for index in indices], [texts[index] for index in indices])


def _pareto_front(metrics: Mapping[str, Mapping[str, Any]]) -> list[str]:
    names = list(metrics)
    front: list[str] = []
    for name in names:
        candidate = metrics[name]
        dominated = False
        for other_name in names:
            if other_name == name:
                continue
            other = metrics[other_name]
            no_worse = float(other["cer"]) <= float(candidate["cer"]) and float(other["rr"]) >= float(candidate["rr"])
            strict = float(other["cer"]) < float(candidate["cer"]) or float(other["rr"]) > float(candidate["rr"])
            if no_worse and strict:
                dominated = True
                break
        if not dominated:
            front.append(name)
    return front


def evaluate_matrix(
    manifest_path: str | os.PathLike[str],
    labels_path: str | os.PathLike[str],
    seal_receipts: Mapping[str, str | os.PathLike[str]],
    *,
    baseline_candidate: str = "V5_clean_fallback",
    cluster_path: str | os.PathLike[str] | None = None,
    partition_path: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate all sealed candidates after one and only one A-label read.

    All seal hashes and prediction rows are verified before opening
    ``labels_path``.  The marker is written immediately after that read, so a
    crash cannot silently trigger a second join on retry.
    """

    if not seal_receipts:
        raise ShadowError("at least one candidate seal is required")
    manifest = _path(manifest_path)
    output = _path(output_path) if output_path is not None else manifest.parent / "matrix_evaluation_receipt.json"
    marker = output.with_name(output.name + ".label_join_started.json")
    labels_target = _path(labels_path)
    if output in {manifest, labels_target} or marker in {manifest, labels_target}:
        raise ShadowError("matrix output/marker must not overwrite manifest or labels")
    existing = _safe_receipt(output, "R2G4_A_SHADOW_MATRIX_EVALUATION_RECEIPT")
    if existing is not None:
        if existing.get("dataset_a_label_access") != 1:
            raise ShadowError("existing matrix receipt has invalid label access count")
        _verify_artifact(existing["manifest"]["path"], existing["manifest"]["sha256"], "matrix manifest")
        return existing
    if marker.is_file():
        raise ShadowError(f"matrix label join already started; refusing to re-read labels: {marker}")

    manifest_rows = _load_manifest(manifest)
    candidate_texts: dict[str, list[str]] = {}
    seal_meta: dict[str, Any] = {}
    for candidate, receipt_value in seal_receipts.items():
        name = str(candidate)
        seal_path = _path(receipt_value)
        seal = _safe_receipt(seal_path, "R2G4_A_PREDICTION_SEAL_RECEIPT")
        if seal is None:
            raise ShadowError(f"missing prediction seal for {name}")
        if seal.get("status") != "PREDICTIONS_SEALED_BEFORE_LABEL_JOIN" or int(seal.get("dataset_a_label_access", -1)) != 0:
            raise ShadowError(f"candidate {name} is not sealed before label join")
        _verify_artifact(seal["manifest"]["path"], seal["manifest"]["sha256"], f"{name} manifest")
        _verify_artifact(seal["sealed_prediction"]["path"], seal["sealed_prediction"]["sha256"], f"{name} sealed prediction")
        _verify_artifact(seal_path, sha256_file(seal_path), f"{name} seal receipt")
        candidate_texts[name] = _parse_prediction_file(manifest_rows, seal["sealed_prediction"]["path"])
        seal_meta[name] = {"path": str(seal_path), "sha256": sha256_file(seal_path), "rows": seal.get("rows")}
    if baseline_candidate not in candidate_texts:
        raise ShadowError(f"baseline candidate {baseline_candidate!r} is not sealed")

    # Resolve all non-label grouping inputs before the one-way label boundary.
    partitions = _partition_map(partition_path, manifest_rows)
    if cluster_path is not None:
        cluster_records = read_records(cluster_path)
        cluster_digest = sha256_file(cluster_path)
    else:
        cluster_records = None
        cluster_digest = None

    labels = read_records(labels_target)
    marker_payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "R2G4_A_SHADOW_MATRIX_LABEL_JOIN_STARTED_RECEIPT",
        "status": "LABEL_JOIN_CONSUMED",
        "created_at": utc_now(),
        "candidate_names": list(candidate_texts),
        "labels_joined_only_after_all_prediction_seals": True,
        "dataset_a_label_access": 1,
        "label_join_count": 1,
        "evaluation_key": {"path": str(labels_target), "sha256": sha256_file(labels_target), "rows": len(labels)},
        "partition_map": None if partition_path is None else {"path": str(_path(partition_path)), "sha256": sha256_file(partition_path)},
        "cluster_map": None if cluster_path is None else {"path": str(_path(cluster_path)), "sha256": cluster_digest, "rows": len(cluster_records or [])},
        "runner_sha256": _runner_hash(),
    }
    atomic_write_json(marker, marker_payload)

    joined = _parse_labels(manifest_rows, labels)
    _parse_clusters(manifest_rows, joined, cluster_path)
    index_by_partition: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(joined):
        index_by_partition[partitions[id_key(item["row_id"])]].append(index)
    index_by_partition.setdefault("all", list(range(len(joined))))
    if not index_by_partition.get("dev"):
        index_by_partition["dev"] = []
    if not index_by_partition.get("holdout"):
        index_by_partition["holdout"] = []

    baseline_text = candidate_texts[baseline_candidate]
    metrics: dict[str, Any] = {}
    partition_metrics: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    row_deltas: dict[str, Any] = {}
    for candidate, texts in candidate_texts.items():
        metrics[candidate] = _metric_rows(joined, texts)
        partition_metrics[candidate] = {
            partition: _metric_for_indices(joined, texts, indices) if indices else None
            for partition, indices in sorted(index_by_partition.items())
        }
        delta = {
            "cer": metrics[candidate]["cer"] - metrics[baseline_candidate]["cer"],
            "rr": metrics[candidate]["rr"] - metrics[baseline_candidate]["rr"],
            "quality_equal": metrics[candidate]["quality_equal"] - metrics[baseline_candidate]["quality_equal"],
            "error_characters_reduced": metrics[baseline_candidate]["errors"] - metrics[candidate]["errors"],
            "new_false_accepts": metrics[candidate]["false_accepts"] - metrics[baseline_candidate]["false_accepts"],
        }
        new_false_accepts = int(delta["new_false_accepts"])
        delta["error_reduction_per_new_false_accept"] = None if new_false_accepts <= 0 else delta["error_characters_reduced"] / new_false_accepts
        paired[candidate] = {"delta": delta}
        if candidate != baseline_candidate:
            paired[candidate]["bootstrap"] = paired_cluster_bootstrap(
                joined, texts, baseline_text, iterations=bootstrap_iters, seed=seed
            )
            row_deltas[candidate], paired[candidate]["tests"] = _paired_row_deltas(joined, texts, baseline_text)
        else:
            paired[candidate]["bootstrap"] = None
            row_deltas[candidate] = []
            paired[candidate]["tests"] = {}

    created_at = utc_now()
    matrix_rows: list[dict[str, Any]] = []
    for candidate, candidate_metrics in metrics.items():
        delta = paired[candidate]["delta"]
        bootstrap = paired[candidate].get("bootstrap") or {}
        delta_bootstrap = bootstrap.get("delta_candidate_minus_baseline") or {}
        if candidate == baseline_candidate:
            decision = "BASELINE"
        elif float(delta["quality_equal"]) > 0 and float(delta["cer"]) <= 0 and float(delta["rr"]) >= 0:
            decision = "QUALITY_IMPROVED"
        else:
            decision = "QUALITY_NOT_IMPROVED"
        for partition, partition_metric in partition_metrics[candidate].items():
            if partition_metric is None:
                continue
            row: dict[str, Any] = {
                "created_at": created_at,
                "evaluation_class": "A_ADAPTED_NOT_B_CLEAN",
                "candidate": candidate,
                "partition": partition,
                **partition_metric,
                "baseline_candidate": baseline_candidate,
                "delta_cer_vs_baseline": delta["cer"] if partition == "all" else "",
                "delta_rr_vs_baseline": delta["rr"] if partition == "all" else "",
                "delta_quality_vs_baseline": delta["quality_equal"] if partition == "all" else "",
                "error_characters_reduced": delta["error_characters_reduced"] if partition == "all" else "",
                "new_false_accepts": delta["new_false_accepts"] if partition == "all" else "",
                "bootstrap_iterations": bootstrap.get("valid_replicates", "") if partition == "all" else "",
                "bootstrap_cer_ci95_low": (delta_bootstrap.get("cer") or {}).get("ci95", ["", ""])[0] if partition == "all" else "",
                "bootstrap_cer_ci95_high": (delta_bootstrap.get("cer") or {}).get("ci95", ["", ""])[1] if partition == "all" else "",
                "bootstrap_rr_ci95_low": (delta_bootstrap.get("rr") or {}).get("ci95", ["", ""])[0] if partition == "all" else "",
                "bootstrap_rr_ci95_high": (delta_bootstrap.get("rr") or {}).get("ci95", ["", ""])[1] if partition == "all" else "",
                "bootstrap_quality_ci95_low": (delta_bootstrap.get("quality_equal") or {}).get("ci95", ["", ""])[0] if partition == "all" else "",
                "bootstrap_quality_ci95_high": (delta_bootstrap.get("quality_equal") or {}).get("ci95", ["", ""])[1] if partition == "all" else "",
                "bootstrap_quality_p_not_better": (delta_bootstrap.get("quality_equal") or {}).get("p_not_better", "") if partition == "all" else "",
                "seed": seed,
                "manifest_sha256": sha256_file(manifest),
                "runner_sha256": _runner_hash(),
                "decision": decision if partition == "all" else "PARTITION_DIAGNOSTIC",
            }
            matrix_rows.append(row)
    matrix_path = output.with_name("experiment_matrix.csv")
    matrix_sha = write_experiment_matrix(matrix_path, matrix_rows)

    receipt_payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "R2G4_A_SHADOW_MATRIX_EVALUATION_RECEIPT",
        "status": "A_SHADOW_MATRIX_EVALUATED",
        "evaluation_class": "A_ADAPTED_NOT_B_CLEAN",
        "created_at": created_at,
        "candidate_names": list(candidate_texts),
        "baseline_candidate": baseline_candidate,
        "labels_joined_only_after_all_prediction_seals": True,
        "dataset_a_label_access": 1,
        "label_join_count": 1,
        "manifest": {"path": str(manifest), "sha256": sha256_file(manifest), "rows": len(manifest_rows)},
        "prediction_seals": seal_meta,
        "evaluation_key": {"path": str(labels_target), "sha256": sha256_file(labels_target), "rows": len(labels)},
        "label_join_receipt": {"path": str(marker), "sha256": sha256_file(marker)},
        "metrics": metrics,
        "partition_metrics": partition_metrics,
        "paired": paired,
        "row_deltas": row_deltas,
        "pareto_front": _pareto_front(metrics),
        "partition_definition": "pre_registered label-free row hash map; empty dev/holdout means no map was supplied",
        "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(matrix_rows)},
        "forbidden_field_hits": [],
        "runner_sha256": _runner_hash(),
    }
    atomic_write_json(output, receipt_payload)
    return receipt_payload


# Short aliases make the stage API convenient for callers and tests.
prepare = prepare_neutral_manifest
seal = seal_predictions
evaluate = evaluate_sealed
prepare_manifest = prepare_neutral_manifest
seal_predictions_before_labels = seal_predictions
evaluate_after_seal = evaluate_sealed


def run_all(
    input_path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str],
    predictions_path: str | os.PathLike[str],
    labels_path: str | os.PathLike[str],
    cluster_path: str | os.PathLike[str] | None = None,
    *,
    baseline_predictions_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    candidate: str = "r2g4",
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Convenience API preserving the same prepare -> seal -> evaluate order."""

    prepare_receipt = prepare_neutral_manifest(input_path, manifest_path, candidate=candidate)
    seal_receipt = seal_predictions(manifest_path, predictions_path, output_dir, candidate=candidate)
    seal_root = _path(output_dir) if output_dir is not None else _path(manifest_path).parent
    evaluation = evaluate_sealed(
        manifest_path,
        labels_path,
        cluster_path,
        seal_receipt_path=seal_root / "prediction_seal_receipt.json",
        baseline_predictions_path=baseline_predictions_path,
        output_path=output_path,
        candidate=candidate,
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )
    return {"prepare": prepare_receipt, "seal": seal_receipt, "evaluation": evaluation}
evaluate_all_candidates = evaluate_matrix


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--input", required=True, dest="input_path")
    prepare_parser.add_argument("--manifest", required=True, dest="manifest_path")
    prepare_parser.add_argument("--receipt", dest="receipt_path")
    prepare_parser.add_argument("--candidate", default="r2g4")

    seal_parser = sub.add_parser("seal")
    seal_parser.add_argument("--manifest", required=True, dest="manifest_path")
    seal_parser.add_argument("--predictions", required=True, dest="predictions_path")
    seal_parser.add_argument("--output-dir", dest="output_dir")
    seal_parser.add_argument("--receipt", dest="receipt_path")
    seal_parser.add_argument("--sealed", dest="sealed_path")
    seal_parser.add_argument("--official", dest="official_path")
    seal_parser.add_argument("--candidate", default="r2g4")

    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--manifest", required=True, dest="manifest_path")
    evaluate_parser.add_argument("--labels", required=True, dest="labels_path")
    evaluate_parser.add_argument("--clusters", dest="cluster_path")
    evaluate_parser.add_argument("--seal-receipt", dest="seal_receipt_path")
    evaluate_parser.add_argument("--baseline", dest="baseline_predictions_path")
    evaluate_parser.add_argument("--output", dest="output_path")
    evaluate_parser.add_argument("--candidate", default="r2g4")
    evaluate_parser.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    evaluate_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    all_parser = sub.add_parser("run-all")
    all_parser.add_argument("--input", required=True, dest="input_path")
    all_parser.add_argument("--manifest", required=True, dest="manifest_path")
    all_parser.add_argument("--predictions", required=True, dest="predictions_path")
    all_parser.add_argument("--labels", required=True, dest="labels_path")
    all_parser.add_argument("--clusters", dest="cluster_path")
    all_parser.add_argument("--baseline", dest="baseline_predictions_path")
    all_parser.add_argument("--output-dir", dest="output_dir")
    all_parser.add_argument("--output", dest="output_path")
    all_parser.add_argument("--candidate", default="r2g4")
    all_parser.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    all_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.stage == "prepare":
        result = prepare_neutral_manifest(args.input_path, args.manifest_path, args.receipt_path, candidate=args.candidate)
    elif args.stage == "seal":
        result = seal_predictions(
            args.manifest_path,
            args.predictions_path,
            args.output_dir,
            candidate=args.candidate,
            receipt_path=args.receipt_path,
            sealed_path=args.sealed_path,
            official_path=args.official_path,
        )
    elif args.stage == "evaluate":
        result = evaluate_sealed(
            args.manifest_path,
            args.labels_path,
            args.cluster_path,
            args.seal_receipt_path,
            baseline_predictions_path=args.baseline_predictions_path,
            output_path=args.output_path,
            candidate=args.candidate,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
        )
    else:
        manifest_receipt = prepare_neutral_manifest(args.input_path, args.manifest_path, candidate=args.candidate)
        seal_receipt = seal_predictions(args.manifest_path, args.predictions_path, args.output_dir, candidate=args.candidate)
        output_dir = args.output_dir or str(Path(args.manifest_path).resolve().parent)
        result = evaluate_sealed(
            args.manifest_path,
            args.labels_path,
            args.cluster_path,
            seal_receipt_path=str(Path(output_dir).resolve() / "prediction_seal_receipt.json"),
            baseline_predictions_path=args.baseline_predictions_path,
            output_path=args.output_path,
            candidate=args.candidate,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
        )
        result = {"prepare": manifest_receipt, "seal": seal_receipt, "evaluation": result}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
