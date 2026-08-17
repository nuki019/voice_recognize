"""V33: deterministic text-only MBR/ROVER replay over sealed ASR outputs.

prepare-audit and seal-predictions read only frozen, label-free predictions.
evaluate-once is deliberately the sole command that opens the Dataset A key,
and it refuses to run before a verified prediction seal or more than once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .metrics import cer_counts, edit_distance, normalize_text


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v33_mbr_rover_existing_predictions_protocol.json"
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
RAW_FIELDS = {"row_id", "text", "status", "asr_latency_ms", "audio_duration_s", "asr_call_index", "error_type"}
FORBIDDEN_SOURCE_FIELDS = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id"}
PREDICTION_TEXT_FIELDS = (
    "mbr_core_v5_hard_gate_deduplicated",
    "rover_core_v5_hard_gate_deduplicated",
    "mbr_all_frozen_v5_hard_gate_deduplicated",
    "rover_all_frozen_v5_hard_gate_deduplicated",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json_once(path: Path, payload: dict[str, Any]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return sha256_file(path)


def write_jsonl_once(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite predictions: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    digest = hashlib.sha256()
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    os.replace(temp, path)
    return digest.hexdigest().upper()


def write_csv_once(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite evaluation rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)
    return sha256_file(path)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def config() -> dict[str, Any]:
    return read_json(CONFIG)


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(str(cfg["output_root"]))


def git_state() -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)),
        "dirty_diff_summary": subprocess.check_output(["git", "-C", str(ROOT), "diff", "--stat"], text=True),
    }


def protected_hashes(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        rel: {"sha256": sha256_file(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
        for rel in cfg["protected_files"]
    }


@contextmanager
def writer_lock(root: Path) -> Any:
    lock = root / "WRITER.lock"
    if lock.exists():
        raise RuntimeError(f"single-writer lock exists: {lock}")
    lock.write_text(json.dumps({"pid": os.getpid(), "created_at": utc_now()}) + "\n", encoding="utf-8")
    try:
        yield
    finally:
        if lock.exists():
            lock.unlink()


def require_expected_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    actual = sha256_file(path)
    if actual != expected.upper():
        raise RuntimeError(f"{label} hash mismatch: {actual} != {expected}")


def validate_rows(rows: list[dict[str, Any]], expected_rows: int, label: str, reject_label_fields: bool = True) -> list[str]:
    if len(rows) != expected_rows:
        raise RuntimeError(f"{label}: expected {expected_rows} rows, got {len(rows)}")
    ids = [str(row.get("row_id", "")) for row in rows]
    expected = [f"row_{index:08d}" for index in range(expected_rows)]
    if ids != expected or len(set(ids)) != len(ids):
        raise RuntimeError(f"{label}: row_id sequence is not the frozen canonical order")
    if reject_label_fields and any(set(str(key).lower() for key in row) & FORBIDDEN_SOURCE_FIELDS for row in rows):
        raise RuntimeError(f"{label}: contains forbidden label-derived field")
    return ids


def guard_text(value: Any) -> tuple[str, list[str]]:
    text = CONTROL_TOKEN_RE.sub("", str(value or "")).strip()
    normalized = normalize_text(text)
    reasons: list[str] = []
    if not normalized:
        reasons.append("empty")
    if re.search(r"(.)\1{3,}", normalized) or re.search(r"(..)\1\1", normalized):
        reasons.append("repeated")
    for char in text:
        valid = (
            char.isspace()
            or char.isalnum()
            or "\u3400" <= char <= "\u9fff"
            or unicodedata.category(char)[0] in {"P", "S"}
        )
        if not valid:
            reasons.append("invalid_characters")
            break
    return text, reasons


def guarded_or_v5(value: Any, v5_text: str) -> tuple[str, list[str]]:
    text, reasons = guard_text(value)
    return (text if not reasons else v5_text), reasons


def align_to_v5(base: str, alternative: str) -> tuple[list[str], list[str | None]]:
    """Return alternative insertions and aligned characters for a V5 anchor."""
    n, m = len(base), len(alternative)
    matrix = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        matrix[i][0] = i
    for j in range(1, m + 1):
        matrix[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            matrix[i][j] = min(
                matrix[i - 1][j - 1] + int(base[i - 1] != alternative[j - 1]),
                matrix[i - 1][j] + 1,
                matrix[i][j - 1] + 1,
            )
    pairs: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i or j:
        diagonal = matrix[i - 1][j - 1] + int(base[i - 1] != alternative[j - 1]) if i and j else math.inf
        deletion = matrix[i - 1][j] + 1 if i else math.inf
        insertion = matrix[i][j - 1] + 1 if j else math.inf
        if diagonal <= deletion and diagonal <= insertion:
            pairs.append((base[i - 1], alternative[j - 1]))
            i -= 1
            j -= 1
        elif deletion <= insertion:
            pairs.append((base[i - 1], None))
            i -= 1
        else:
            pairs.append((None, alternative[j - 1]))
            j -= 1
    pairs.reverse()
    insertions = [""] * (n + 1)
    aligned: list[str | None] = [None] * n
    base_index = 0
    for base_char, alt_char in pairs:
        if base_char is None:
            insertions[base_index] += str(alt_char or "")
        else:
            aligned[base_index] = alt_char
            base_index += 1
    return insertions, aligned


def deduplicate(candidates: list[tuple[str, str]]) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for source, text in candidates:
        normalized = normalize_text(text)
        if normalized not in seen:
            result.append((source, text))
            seen.add(normalized)
    return result


def mbr_select(candidates: list[tuple[str, str]]) -> tuple[str, str, float]:
    if not candidates:
        raise ValueError("MBR requires V5 plus at least one candidate slot")
    normalized = [normalize_text(text) for _, text in candidates]
    risks = [sum(edit_distance(hypothesis, other) for other in normalized) / len(normalized) for hypothesis in normalized]
    best_index = min(range(len(candidates)), key=lambda index: (risks[index], index))
    source, text = candidates[best_index]
    return source, text, risks[best_index]


def rover_select(candidates: list[tuple[str, str]]) -> str:
    """Deterministic star-alignment character ROVER with V5 tie priority."""
    if not candidates or candidates[0][0] != "v5":
        raise ValueError("ROVER requires V5 as the first candidate")
    base = normalize_text(candidates[0][1])
    alternatives = [normalize_text(text) for _, text in candidates[1:]]
    alignments = [align_to_v5(base, alternative) for alternative in alternatives]
    pieces: list[str] = []
    for boundary in range(len(base) + 1):
        insertion_votes = Counter([""] + [insertions[boundary] for insertions, _ in alignments])
        nonempty = [(count, insertion) for insertion, count in insertion_votes.items() if insertion]
        if nonempty:
            best_count, best_insertion = max(nonempty, key=lambda item: (item[0], item[1]))
            if best_count > insertion_votes[""]:
                pieces.append(best_insertion)
        if boundary == len(base):
            continue
        votes: Counter[str | None] = Counter([base[boundary]] + [aligned[boundary] for _, aligned in alignments])
        highest = max(votes.values())
        if votes[base[boundary]] == highest:
            selected: str | None = base[boundary]
        else:
            selected = min((token for token, count in votes.items() if count == highest), key=lambda token: "" if token is None else token)
        if selected is not None:
            pieces.append(selected)
    return "".join(pieces)


def source_maps(cfg: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    boundary = cfg["data_boundary"]
    expected_rows = int(boundary["expected_rows"])
    loaded: dict[str, list[dict[str, Any]]] = {}
    for name, spec in boundary.items():
        if name == "expected_rows":
            continue
        path = resolve(str(spec["path"]))
        receipt = resolve(str(spec["receipt"])) if "receipt" in spec else None
        require_expected_hash(path, str(spec["sha256"]), f"{name} prediction")
        if receipt is not None:
            require_expected_hash(receipt, str(spec["receipt_sha256"]), f"{name} receipt")
        loaded[name] = read_jsonl(path)
        validate_rows(loaded[name], expected_rows, name)

    v5_rows = loaded["v5_neutral"]
    if any(set(row) != {"row_id", "v5_rejected", "v5_text"} for row in v5_rows):
        raise RuntimeError("V5 neutral schema differs from frozen contract")
    for name in ("firered_v27_raw", "sensevoice_small", "paraformer_large"):
        if any(set(row) - RAW_FIELDS for row in loaded[name]):
            raise RuntimeError(f"{name} raw schema contains an unexpected field")
    required_v28 = {"row_id", "gate", "guard_reasons", "raw_max", "rescue_guarded", "top2_mean"}
    if any(set(row) != required_v28 for row in loaded["v28s_rescue_guarded"]):
        raise RuntimeError("V28s prediction schema differs from its seal receipt")
    required_v32 = {
        "row_id", "v5", "firered_original", "v32_v1_best__text", "v32_v1_best__presence_probability",
        "v32b_epoch20__text", "v32b_epoch20__presence_probability", "v32c_epoch07__text",
        "v32c_epoch07__presence_probability", "v32c_epoch08__text", "v32c_epoch08__presence_probability",
    }
    if any(set(row) != required_v32 for row in loaded["v32d_all_models"]):
        raise RuntimeError("V32d prediction schema differs from its seal receipt")

    maps = {name: {str(row["row_id"]): row for row in rows} for name, rows in loaded.items()}
    disagreements = sum(
        normalize_text(maps["v5_neutral"][row_id]["v5_text"]) != normalize_text(maps["v32d_all_models"][row_id]["v5"])
        for row_id in maps["v5_neutral"]
    )
    if disagreements:
        raise RuntimeError(f"V32d frozen V5 text mismatches V5 neutral on {disagreements} rows")
    return maps


def row_candidates(maps: dict[str, dict[str, dict[str, Any]]], row_id: str) -> tuple[bool, dict[str, str], Counter[str]]:
    v5_row = maps["v5_neutral"][row_id]
    rejected = bool(v5_row["v5_rejected"])
    v5_text = str(v5_row["v5_text"] or "")
    sources: dict[str, str] = {"v5": v5_text}
    guard_counts: Counter[str] = Counter()
    if rejected:
        return True, sources, guard_counts

    alternatives = {
        "firered_clean": maps["firered_v27_raw"][row_id].get("text", ""),
        "v27_clean_masked": maps["firered_v27_raw"][row_id].get("text", ""),
        "v28s_rescue_guarded": maps["v28s_rescue_guarded"][row_id].get("rescue_guarded", ""),
        "sensevoice_small": maps["sensevoice_small"][row_id].get("text", ""),
        "paraformer_large": maps["paraformer_large"][row_id].get("text", ""),
        "v32_v1_best": maps["v32d_all_models"][row_id].get("v32_v1_best__text", ""),
        "v32b_epoch20": maps["v32d_all_models"][row_id].get("v32b_epoch20__text", ""),
        "v32c_epoch07": maps["v32d_all_models"][row_id].get("v32c_epoch07__text", ""),
        "v32c_epoch08": maps["v32d_all_models"][row_id].get("v32c_epoch08__text", ""),
    }
    for name, value in alternatives.items():
        text, reasons = guarded_or_v5(value, v5_text)
        sources[name] = text
        guard_counts.update(reasons)
    return False, sources, guard_counts


def fuse_row(cfg: dict[str, Any], maps: dict[str, dict[str, dict[str, Any]]], row_id: str) -> tuple[dict[str, Any], Counter[str]]:
    rejected, sources, guard_counts = row_candidates(maps, row_id)
    payload: dict[str, Any] = {"row_id": row_id}
    if rejected:
        payload.update({
            "core_distinct_hypothesis_count": 0,
            "all_frozen_distinct_hypothesis_count": 0,
            "mbr_core_source": "v5_hard_reject",
            "mbr_all_frozen_source": "v5_hard_reject",
            "rover_core_changed_from_v5": False,
            "rover_all_frozen_changed_from_v5": False,
            **{field: "" for field in PREDICTION_TEXT_FIELDS},
        })
        return payload, guard_counts

    for set_name, requested_sources in cfg["candidate_sets"].items():
        candidates = deduplicate([(source, sources[source]) for source in requested_sources])
        mbr_source, mbr_text, _ = mbr_select(candidates)
        rover_text, rover_reasons = guard_text(rover_select(candidates))
        if rover_reasons:
            guard_counts.update(f"rover_{reason}" for reason in rover_reasons)
            rover_text = sources["v5"]
        payload[f"{set_name}_distinct_hypothesis_count"] = len(candidates)
        if set_name == "core":
            payload["mbr_core_source"] = mbr_source
            payload["rover_core_changed_from_v5"] = normalize_text(rover_text) != normalize_text(sources["v5"])
            payload["mbr_core_v5_hard_gate_deduplicated"] = mbr_text
            payload["rover_core_v5_hard_gate_deduplicated"] = rover_text
        elif set_name == "all_frozen":
            payload["mbr_all_frozen_source"] = mbr_source
            payload["rover_all_frozen_changed_from_v5"] = normalize_text(rover_text) != normalize_text(sources["v5"])
            payload["mbr_all_frozen_v5_hard_gate_deduplicated"] = mbr_text
            payload["rover_all_frozen_v5_hard_gate_deduplicated"] = rover_text
        else:
            raise RuntimeError(f"unsupported pre-registered candidate set: {set_name}")
    return payload, guard_counts


def expected_prediction_fields() -> set[str]:
    return {
        "row_id", "core_distinct_hypothesis_count", "all_frozen_distinct_hypothesis_count",
        "mbr_core_source", "mbr_all_frozen_source", "rover_core_changed_from_v5",
        "rover_all_frozen_changed_from_v5", *PREDICTION_TEXT_FIELDS,
    }


def validate_prediction_rows(rows: list[dict[str, Any]], expected_rows: int, forbidden: set[str]) -> None:
    validate_rows(rows, expected_rows, "V33 sealed predictions")
    if any(set(row) != expected_prediction_fields() for row in rows):
        raise RuntimeError("V33 prediction schema mismatch")
    lowered = {field.lower() for field in expected_prediction_fields()}
    if lowered & {field.lower() for field in forbidden}:
        raise RuntimeError("V33 prediction schema contains a forbidden field")


def source_provenance(cfg: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, spec in cfg["data_boundary"].items():
        if name == "expected_rows":
            continue
        path = resolve(str(spec["path"]))
        result[name] = {"path": str(path), "sha256": sha256_file(path), "rows": len(read_jsonl(path))}
        if "receipt" in spec:
            receipt = resolve(str(spec["receipt"]))
            result[name]["receipt"] = {"path": str(receipt), "sha256": sha256_file(receipt)}
    return result


def stage_prepare_audit(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    if root.exists():
        raise FileExistsError(f"V33 output root already exists: {root}")
    root.mkdir(parents=True, exist_ok=False)
    with writer_lock(root):
        maps = source_maps(cfg)
        core_histogram: Counter[int] = Counter()
        all_histogram: Counter[int] = Counter()
        guard_counts: Counter[str] = Counter()
        v5_accept = v5_reject = 0
        for row_id in maps["v5_neutral"]:
            fused, row_guards = fuse_row(cfg, maps, row_id)
            guard_counts.update(row_guards)
            if fused["mbr_core_source"] == "v5_hard_reject":
                v5_reject += 1
            else:
                v5_accept += 1
            core_histogram[int(fused["core_distinct_hypothesis_count"])] += 1
            all_histogram[int(fused["all_frozen_distinct_hypothesis_count"])] += 1
        receipt = {
            "artifact_type": "v33_mbr_rover_prepare_audit",
            "protocol_id": cfg["protocol_id"],
            "status": "FROZEN_LABEL_FREE_TEXTS_AUDITED",
            "created_at": utc_now(),
            "a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "source_provenance": source_provenance(cfg),
            "alignment": {"rows": int(cfg["data_boundary"]["expected_rows"]), "row_id_order": "row_00000000..row_00001837", "v5_accept": v5_accept, "v5_hard_reject": v5_reject},
            "distinct_hypothesis_histograms": {"core": dict(sorted(core_histogram.items())), "all_frozen": dict(sorted(all_histogram.items()))},
            "alternative_guard_reason_counts": dict(sorted(guard_counts.items())),
            "forbidden_prediction_fields": cfg["forbidden_prediction_fields"],
            "a_derived_lexicon_used": False,
            "audio_or_asr_rerun": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        write_json_once(root / "prepare_receipt.json", receipt)


def stage_seal_predictions(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    prepare = root / "prepare_receipt.json"
    prediction = root / "predictions.jsonl"
    if not prepare.is_file() or prediction.exists() or (root / "seal_receipt.json").exists():
        raise RuntimeError("prepare receipt missing or V33 predictions already sealed")
    with writer_lock(root):
        maps = source_maps(cfg)
        rows: list[dict[str, Any]] = []
        guard_counts: Counter[str] = Counter()
        for row_id in maps["v5_neutral"]:
            fused, row_guards = fuse_row(cfg, maps, row_id)
            rows.append(fused)
            guard_counts.update(row_guards)
        validate_prediction_rows(rows, int(cfg["data_boundary"]["expected_rows"]), set(cfg["forbidden_prediction_fields"]))
        prediction_sha = write_jsonl_once(prediction, rows)
        receipt = {
            "artifact_type": "v33_predictions_sealed_before_label_join",
            "protocol_id": cfg["protocol_id"],
            "status": "PREDICTIONS_SEALED",
            "created_at": utc_now(),
            "a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "prediction": {"path": str(prediction), "sha256": prediction_sha, "rows": len(rows), "fields": sorted(expected_prediction_fields())},
            "prepare_receipt_sha256": sha256_file(prepare),
            "source_provenance": source_provenance(cfg),
            "alternative_guard_reason_counts": dict(sorted(guard_counts.items())),
            "text_only_replay_seconds_note": "This CPU text replay is not complete official batch=1 ASR efficiency evidence.",
            "a_derived_lexicon_used": False,
            "audio_or_asr_rerun": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        write_json_once(root / "seal_receipt.json", receipt)


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty bootstrap distribution")
    index = (len(ordered) - 1) * probability
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] if lower == upper else ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def exact_mcnemar_p(base_only: int, candidate_only: int) -> float:
    total = base_only + candidate_only
    if total == 0:
        return 1.0
    small = min(base_only, candidate_only)
    logs = [math.lgamma(total + 1) - math.lgamma(k + 1) - math.lgamma(total - k + 1) - total * math.log(2.0) for k in range(small + 1)]
    maximum = max(logs)
    lower_tail = math.exp(maximum) * sum(math.exp(value - maximum) for value in logs)
    return min(1.0, 2.0 * lower_tail)


def summarize_candidate(base: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]], pos_ids: list[str], neg_ids: list[str]) -> dict[str, Any]:
    ref_chars = sum(int(base[row_id]["chars"]) for row_id in pos_ids)
    base_errors = sum(int(base[row_id]["errors"]) for row_id in pos_ids)
    errors = sum(int(candidate[row_id]["errors"]) for row_id in pos_ids)
    rr = sum(not bool(normalize_text(candidate[row_id]["text"])) for row_id in neg_ids) / len(neg_ids)
    base_rr = sum(not bool(normalize_text(base[row_id]["text"])) for row_id in neg_ids) / len(neg_ids)
    helped_chars = sum(max(0, int(base[row_id]["errors"]) - int(candidate[row_id]["errors"])) for row_id in pos_ids)
    harmed_chars = sum(max(0, int(candidate[row_id]["errors"]) - int(base[row_id]["errors"])) for row_id in pos_ids)
    return {
        "cer": errors / ref_chars,
        "errors": errors,
        "reference_characters": ref_chars,
        "rr": rr,
        "false_accepts": len(neg_ids) - sum(not bool(normalize_text(candidate[row_id]["text"])) for row_id in neg_ids),
        "quality_equal": 0.5 * (1.0 - errors / ref_chars) + 0.5 * rr,
        "quality_weighted_80": 0.4 * (1.0 - errors / ref_chars) + 0.4 * rr,
        "baseline_cer": base_errors / ref_chars,
        "baseline_errors": base_errors,
        "baseline_rr": base_rr,
        "baseline_false_accepts": len(neg_ids) - sum(not bool(normalize_text(base[row_id]["text"])) for row_id in neg_ids),
        "helped_characters": helped_chars,
        "harmed_characters": harmed_chars,
        "net_error_reduction": base_errors - errors,
    }


def load_clusters(path: Path, row_ids: list[str]) -> tuple[dict[str, str], dict[str, Any]]:
    rows = read_jsonl(path)
    mapping = {str(row.get("row_id") or row.get("id")): str(row.get("cluster_id") or row.get("cluster") or row.get("row_id") or row.get("id")) for row in rows}
    resolved = {row_id: mapping.get(row_id, row_id) for row_id in row_ids}
    counts = Counter(resolved.values())
    return resolved, {"clusters": len(counts), "singleton_clusters": sum(count == 1 for count in counts.values()), "singleton_fraction": sum(count == 1 for count in counts.values()) / len(counts)}


def bootstrap_metrics(base: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]], pos_ids: set[str], neg_ids: set[str], clusters: dict[str, str], seed: int, replicates: int) -> dict[str, Any]:
    grouped: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row_id, cluster in clusters.items():
        group = grouped[cluster]
        if row_id in pos_ids:
            group["chars"] += float(base[row_id]["chars"])
            group["base_errors"] += float(base[row_id]["errors"])
            group["candidate_errors"] += float(candidate[row_id]["errors"])
        elif row_id in neg_ids:
            group["neg_rows"] += 1.0
            group["base_empty"] += float(not bool(normalize_text(base[row_id]["text"])))
            group["candidate_empty"] += float(not bool(normalize_text(candidate[row_id]["text"])))
    names = sorted(grouped)
    rng = random.Random(seed)
    cer_delta: list[float] = []
    rr_delta: list[float] = []
    quality_delta: list[float] = []
    for _ in range(replicates):
        selected = Counter(rng.choices(names, k=len(names)))
        totals: Counter[str] = Counter()
        for name, multiplicity in selected.items():
            for key, value in grouped[name].items():
                totals[key] += multiplicity * value
        base_cer = totals["base_errors"] / totals["chars"]
        candidate_cer = totals["candidate_errors"] / totals["chars"]
        base_rr = totals["base_empty"] / totals["neg_rows"]
        candidate_rr = totals["candidate_empty"] / totals["neg_rows"]
        cer_delta.append(candidate_cer - base_cer)
        rr_delta.append(candidate_rr - base_rr)
        quality_delta.append(0.5 * (1.0 - candidate_cer) + 0.5 * candidate_rr - (0.5 * (1.0 - base_cer) + 0.5 * base_rr))

    def summary(values: list[float], positive_is_better: bool) -> dict[str, Any]:
        not_better = sum(value <= 0.0 for value in values) / len(values) if positive_is_better else sum(value >= 0.0 for value in values) / len(values)
        return {"median": quantile(values, 0.5), "ci95": [quantile(values, 0.025), quantile(values, 0.975)], "p_not_better": not_better}

    return {
        "seed": seed,
        "replicates": replicates,
        "cer_delta_candidate_minus_v5": summary(cer_delta, positive_is_better=False),
        "rr_delta_candidate_minus_v5": summary(rr_delta, positive_is_better=True),
        "quality_delta_candidate_minus_v5": summary(quality_delta, positive_is_better=True),
    }


def stage_evaluate_once(args: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    seal_path = root / "seal_receipt.json"
    evaluation_receipt = root / "evaluation_receipt.json"
    if not seal_path.is_file() or evaluation_receipt.exists():
        raise RuntimeError("V33 requires a seal and permits exactly one Dataset A label join")
    with writer_lock(root):
        seal = read_json(seal_path)
        prediction_path = Path(str(seal["prediction"]["path"]))
        if sha256_file(prediction_path) != str(seal["prediction"]["sha256"]).upper():
            raise RuntimeError("sealed prediction hash mismatch")
        predictions = read_jsonl(prediction_path)
        validate_prediction_rows(predictions, int(cfg["data_boundary"]["expected_rows"]), set(cfg["forbidden_prediction_fields"]))

        evaluation = cfg["evaluation"]
        key_path = resolve(str(evaluation["evaluation_key"]))
        cluster_path = resolve(str(evaluation["cluster_assignments"]))
        require_expected_hash(key_path, str(evaluation["evaluation_key_sha256"]), "evaluation key")
        require_expected_hash(cluster_path, str(evaluation["cluster_assignments_sha256"]), "cluster assignment")
        key_rows = read_jsonl(key_path)
        ids = validate_rows(key_rows, len(predictions), "evaluation key", reject_label_fields=False)
        if [str(row["row_id"]) for row in predictions] != ids:
            raise RuntimeError("prediction/key row order mismatch")

        maps = source_maps(cfg)
        v5 = maps["v5_neutral"]
        key_by_id = {str(row["row_id"]): row for row in key_rows}
        pos_ids = [row_id for row_id in ids if key_by_id[row_id].get("split") == "pos"]
        neg_ids = [row_id for row_id in ids if key_by_id[row_id].get("split") == "neg"]
        if len(pos_ids) != 1364 or len(neg_ids) != 474:
            raise RuntimeError("evaluation split sizes violate frozen Dataset A contract")

        prediction_by_id = {str(row["row_id"]): row for row in predictions}
        base: dict[str, dict[str, Any]] = {}
        candidates: dict[str, dict[str, dict[str, Any]]] = {field: {} for field in PREDICTION_TEXT_FIELDS}
        details: list[dict[str, Any]] = []
        for row_id in ids:
            reference = str(key_by_id[row_id].get("reference_text") or "")
            base_text = str(v5[row_id].get("v5_text") or "")
            base_errors, chars = cer_counts(reference, base_text) if row_id in pos_ids else (0, 0)
            base[row_id] = {"text": base_text, "errors": base_errors, "chars": chars}
            detail: dict[str, Any] = {"row_id": row_id, "split": key_by_id[row_id]["split"], "original_id": key_by_id[row_id].get("original_id", ""), "reference_text": reference if row_id in pos_ids else "", "v5_text": base_text, "v5_errors": base_errors if row_id in pos_ids else ""}
            for field in PREDICTION_TEXT_FIELDS:
                text = str(prediction_by_id[row_id].get(field) or "")
                errors = cer_counts(reference, text)[0] if row_id in pos_ids else 0
                candidates[field][row_id] = {"text": text, "errors": errors, "chars": chars}
                prefix = field.removesuffix("_v5_hard_gate_deduplicated")
                detail[f"{prefix}_text"] = text
                detail[f"{prefix}_errors"] = errors if row_id in pos_ids else ""
                detail[f"{prefix}_delta_errors"] = errors - base_errors if row_id in pos_ids else ""
            details.append(detail)

        clusters, cluster_summary = load_clusters(cluster_path, ids)
        metrics: dict[str, Any] = {"v5_neutral_hard_gate": summarize_candidate(base, base, pos_ids, neg_ids)}
        bootstrap: dict[str, Any] = {}
        mcnemar: dict[str, Any] = {}
        gates: dict[str, Any] = {}
        alpha = float(evaluation["familywise_alpha"])
        for index, field in enumerate(PREDICTION_TEXT_FIELDS):
            candidate = candidates[field]
            metrics[field] = summarize_candidate(base, candidate, pos_ids, neg_ids)
            bootstrap[field] = bootstrap_metrics(base, candidate, set(pos_ids), set(neg_ids), clusters, int(args.seed), int(args.replicates))
            base_only = candidate_only = 0
            for row_id in ids:
                target = normalize_text(str(key_by_id[row_id].get("reference_text") or "")) if row_id in pos_ids else ""
                base_correct = normalize_text(base[row_id]["text"]) == target
                candidate_correct = normalize_text(candidate[row_id]["text"]) == target
                base_only += int(base_correct and not candidate_correct)
                candidate_only += int(candidate_correct and not base_correct)
            mcnemar[field] = {"v5_only_correct": base_only, "candidate_only_correct": candidate_only, "two_sided_exact_p": exact_mcnemar_p(base_only, candidate_only)}
            metric = metrics[field]
            quality = bootstrap[field]["quality_delta_candidate_minus_v5"]
            new_false_accepts = metric["false_accepts"] - metric["baseline_false_accepts"]
            trade = math.inf if new_false_accepts <= 0 else metric["net_error_reduction"] / new_false_accepts
            gates[field] = {
                "cer_absolute_improvement_ge_0_03": metric["baseline_cer"] - metric["cer"] >= float(evaluation["minimum_cer_absolute_improvement"]),
                "rr_ge_0_92": metric["rr"] >= float(evaluation["minimum_rr"]),
                "quality_bonferroni_p_lt_alpha": quality["p_not_better"] < alpha,
                "quality_ci_positive": quality["ci95"][0] > 0.0,
                "error_reduction_per_new_false_accept_ge_40_14": new_false_accepts <= 0 or trade >= float(evaluation["minimum_error_reduction_per_new_false_accept"]),
                "new_false_accepts": new_false_accepts,
                "error_reduction_per_new_false_accept": trade,
            }

        passing = [field for field in PREDICTION_TEXT_FIELDS if all(value is True for key, value in gates[field].items() if isinstance(value, bool))]
        ranked = sorted(PREDICTION_TEXT_FIELDS, key=lambda field: (-float(metrics[field]["quality_equal"]), field))
        selected = next((field for field in ranked if field in passing), None)
        decision = "GO_TO_SUPERVISED_REVIEW_ONLY" if selected else "V33_MBR_ROVER_NO_GO_KEEP_V5"
        fields = list(details[0])
        detail_path = root / "a_evaluation_rows.csv"
        detail_sha = write_csv_once(detail_path, details, fields)
        matrix_rows: list[dict[str, Any]] = []
        for field in PREDICTION_TEXT_FIELDS:
            metric = metrics[field]
            quality = bootstrap[field]["quality_delta_candidate_minus_v5"]
            matrix_rows.append({
                "experiment_id": field,
                "protocol_id": cfg["protocol_id"],
                "decision": "GO_TO_SUPERVISED_REVIEW_ONLY" if field == selected else "NOT_SELECTED_OR_NO_GO",
                "project_git_commit": git_state()["commit"],
                "seed": int(args.seed),
                "bootstrap_replicates": int(args.replicates),
                "cer": metric["cer"],
                "errors": metric["errors"],
                "rr": metric["rr"],
                "false_accepts": metric["false_accepts"],
                "quality_equal": metric["quality_equal"],
                "net_error_reduction": metric["net_error_reduction"],
                "quality_delta_ci95": json.dumps(quality["ci95"]),
                "quality_p_not_better": quality["p_not_better"],
                "all_quality_gates": all(value is True for value in gates[field].values() if isinstance(value, bool)),
                "prediction_sha256": seal["prediction"]["sha256"],
            })
        matrix_path = root / "experiment_matrix.csv"
        matrix_sha = write_csv_once(matrix_path, matrix_rows, list(matrix_rows[0]))
        receipt = {
            "artifact_type": "v33_mbr_rover_a_shadow_evaluation",
            "protocol_id": cfg["protocol_id"],
            "status": decision,
            "created_at": utc_now(),
            "a_access_count": 1,
            "labels_joined_only_after_prediction_seal": True,
            "candidate_count": len(PREDICTION_TEXT_FIELDS),
            "metrics": metrics,
            "paired_cluster_assignment_bootstrap": bootstrap,
            "cluster_assignment_summary": cluster_summary,
            "mcnemar_exact": mcnemar,
            "gates": gates,
            "familywise_alpha": alpha,
            "selected_pre_registered_candidate": selected,
            "ranked_by_equal_quality": ranked,
            "selection_rule": "Only a pre-registered candidate passing every quality gate, including Bonferroni-adjusted bootstrap significance, can be selected.",
            "sealed_prediction": seal["prediction"],
            "evaluation_key": {"path": str(key_path), "sha256": sha256_file(key_path)},
            "detail_rows": {"path": str(detail_path), "sha256": detail_sha, "rows": len(details)},
            "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(matrix_rows)},
            "efficiency_note": "Only CPU text replay was timed implicitly; no complete batch=1 ASR/VRAM/RSS efficiency claim is made.",
            "a_derived_lexicon_used": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        receipt_sha = write_json_once(evaluation_receipt, receipt)
        final_name = "V33_MBR_ROVER_GO_REVIEW_ONLY.json" if selected else "V33_MBR_ROVER_NO_GO.json"
        write_json_once(root / final_name, {"decision": decision, "evaluation_receipt": str(evaluation_receipt), "evaluation_receipt_sha256": receipt_sha, "selected_pre_registered_candidate": selected, "created_at": utc_now()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    subparsers.add_parser("prepare-audit")
    subparsers.add_parser("seal-predictions")
    evaluate = subparsers.add_parser("evaluate-once")
    cfg = config()
    evaluate.add_argument("--seed", type=int, default=int(cfg["evaluation"]["bootstrap_seed"]))
    evaluate.add_argument("--replicates", type=int, default=int(cfg["evaluation"]["bootstrap_replicates"]))
    args = parser.parse_args()
    {"prepare-audit": stage_prepare_audit, "seal-predictions": stage_seal_predictions, "evaluate-once": stage_evaluate_once}[args.stage](args)


if __name__ == "__main__":
    main()
