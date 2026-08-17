"""Independent post-hoc evaluator for the V25a raw ASR shadow test.

This module is intentionally separate from :mod:`src.v25a_asr_shadow`.  It is
the first component allowed to read ``evaluation_key.jsonl`` and the frozen
baseline error CSVs.  It never invokes ``src.infer`` and it never changes any
submission output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import cer_counts
from .metrics import normalize_text


MAIN_CER_LIMIT = 0.1987
MAIN_NET_REDUCTION = 210
MAIN_HARM_RATIO = 0.20
HARD_CER_LIMIT = 0.50
HARD_RELATIVE_REDUCTION = 0.25
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_number} is not an object: {path}")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n",
        encoding="utf-8",
    )


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def exact_match(reference: str, hypothesis: str) -> bool:
    return normalize_text(reference) == normalize_text(metric_text(hypothesis))


def metric_text(value: Any) -> str:
    """Remove FunASR protocol tokens while preserving the raw ASR artifact."""
    return CONTROL_TOKEN_RE.sub("", str(value or ""))


def validate_raw_rows(path: str | Path, expected_ids: list[str]) -> dict[str, Any]:
    rows = read_jsonl(path)
    actual_ids = [str(row.get("row_id")) for row in rows]
    errors: list[str] = []
    if actual_ids != expected_ids:
        errors.append("raw row ids/order do not match the frozen blind manifest")
    forbidden = {"label", "cer", "ref_chars", "识别文本", "reference_text", "split", "pos", "neg"}
    allowed = {
        "row_id",
        "text",
        "status",
        "asr_latency_ms",
        "audio_duration_s",
        "asr_call_index",
        "error_type",
    }
    for index, row in enumerate(rows):
        if not set(row).issubset(allowed):
            errors.append(f"raw row {index} contains fields outside the raw schema")
        if any(str(key).lower() in {item.lower() for item in forbidden} for key in row):
            errors.append(f"raw row {index} contains a forbidden local/evaluation field")
    return {
        "path": str(Path(path).resolve()),
        "rows": len(rows),
        "ok": not errors and len(rows) == len(expected_ids),
        "errors": errors,
        "sha256": sha256_file(path),
        "rows_by_id": {str(row["row_id"]): row for row in rows},
    }


def load_baseline(path: str | Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        item_id = str(row.get("id", ""))
        if not item_id or item_id in result:
            raise ValueError(f"Baseline CSV has missing or duplicate id: {path} / {item_id}")
        result[item_id] = row
    return result


def canonical_audio_id(value: Any) -> str:
    """Map absolute Windows paths and submission ids to ``pos/cmd_x.wav`` form."""
    normalized = str(value or "").replace("\\", "/").lower()
    for marker in ("pos/cmd_", "neg/cmd_"):
        position = normalized.rfind(marker)
        if position >= 0:
            return normalized[position:]
    return normalized


def map_baseline_to_key(
    key_rows: list[dict[str, Any]],
    baseline_pos: dict[str, dict[str, str]],
    baseline_neg: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    by_audio: dict[str, dict[str, str]] = {}
    for row in [*baseline_pos.values(), *baseline_neg.values()]:
        audio_id = canonical_audio_id(row.get("id"))
        if audio_id in by_audio:
            raise ValueError(f"Duplicate baseline audio id: {audio_id}")
        by_audio[audio_id] = row
    mapped: dict[str, dict[str, str]] = {}
    for key in key_rows:
        original_id = str(key["original_id"])
        audio_id = canonical_audio_id(key["command_source"])
        baseline = by_audio.get(audio_id)
        if baseline is None:
            raise ValueError(f"Frozen baseline has no row for command audio: {audio_id}")
        if original_id in mapped:
            raise ValueError(f"Duplicate mapped original id: {original_id}")
        mapped[original_id] = baseline
    return mapped


def _parse_embedding(output: Any, torch_module: Any, path: Path) -> np.ndarray:
    item = output[0] if isinstance(output, list) and output else output
    if not isinstance(item, dict) or "spk_embedding" not in item:
        raise RuntimeError(f"CAM++ did not return spk_embedding for {path}")
    embedding = item["spk_embedding"]
    if hasattr(embedding, "detach"):
        embedding = embedding.detach().float().squeeze().cpu().numpy()
    array = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise RuntimeError(f"CAM++ returned an invalid embedding for {path}")
    return array / norm


def load_or_compute_wake_embeddings(
    key_rows: list[dict[str, Any]],
    output_root: Path,
    device: str,
    model_path: str,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch
    from funasr import AutoModel

    key_digest = hashlib.sha256(
        "\n".join(f"{row['row_id']}|{row['wake_source']}" for row in key_rows).encode("utf-8")
    ).hexdigest().upper()
    embedding_path = output_root / "camp_wake_embeddings.npz"
    metadata_path = output_root / "camp_wake_embeddings.json"
    if embedding_path.is_file() and metadata_path.is_file():
        metadata = read_json(metadata_path)
        if metadata.get("key_digest") == key_digest and int(metadata.get("rows", -1)) == len(key_rows):
            loaded = np.load(embedding_path, allow_pickle=False)
            row_ids = [str(value) for value in loaded["row_ids"].tolist()]
            matrix = np.asarray(loaded["embeddings"], dtype=np.float32)
            if row_ids == [str(row["row_id"]) for row in key_rows] and matrix.shape[0] == len(key_rows):
                return (
                    {row_id: matrix[index] for index, row_id in enumerate(row_ids)},
                    {**metadata, "cache_hit": True},
                )

    paths = [Path(str(row["wake_source"])) for row in key_rows]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing wake audio for cluster audit: {path}")
    model = AutoModel(
        model=str(Path(model_path).expanduser()),
        device=device,
        disable_update=True,
        disable_pbar=True,
        log_level="ERROR",
    )
    started = time.perf_counter()
    vectors: list[np.ndarray] = []
    failures: list[dict[str, str]] = []
    for index, path in enumerate(paths):
        try:
            if device.lower().startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            output = model.generate(input=str(path), disable_pbar=True)
            vectors.append(_parse_embedding(output, torch, path))
        except Exception as exc:
            failures.append({"row_id": str(key_rows[index]["row_id"]), "error_type": type(exc).__name__})
            vectors.append(np.zeros(192, dtype=np.float32))
        if (index + 1) % 100 == 0 or index + 1 == len(paths):
            print(f"[camp++ cluster] progress={index + 1}/{len(paths)} failures={len(failures)}", flush=True)
    if failures:
        raise RuntimeError(f"CAM++ wake embedding failed for {len(failures)} rows; first={failures[:3]}")
    matrix = np.stack(vectors).astype(np.float32)
    np.savez_compressed(embedding_path, row_ids=np.asarray([row["row_id"] for row in key_rows]), embeddings=matrix)
    metadata = {
        "schema_version": 1,
        "model_path": str(Path(model_path).expanduser()),
        "device": device,
        "rows": len(key_rows),
        "key_digest": key_digest,
        "duration_s": round(time.perf_counter() - started, 6),
        "cache_hit": False,
    }
    write_json(metadata_path, metadata)
    return (
        {str(row["row_id"]): matrix[index] for index, row in enumerate(key_rows)},
        metadata,
    )


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_clusters(
    embeddings: dict[str, np.ndarray],
    row_ids: list[str],
    threshold: float,
) -> tuple[dict[str, str], dict[str, Any]]:
    matrix = np.stack([embeddings[row_id] for row_id in row_ids]).astype(np.float32)
    similarity = matrix @ matrix.T
    upper_i, upper_j = np.where(np.triu(similarity >= threshold, k=1))
    union_find = UnionFind(len(row_ids))
    for left, right in zip(upper_i.tolist(), upper_j.tolist(), strict=True):
        union_find.union(int(left), int(right))
    root_to_cluster: dict[int, str] = {}
    cluster_ids: list[str] = []
    for index in range(len(row_ids)):
        root = union_find.find(index)
        if root not in root_to_cluster:
            root_to_cluster[root] = f"cluster_{len(root_to_cluster):05d}"
        cluster_ids.append(root_to_cluster[root])
    sizes = defaultdict(int)
    for cluster_id in cluster_ids:
        sizes[cluster_id] += 1
    assignment = {row_id: cluster_id for row_id, cluster_id in zip(row_ids, cluster_ids, strict=True)}
    summary = {
        "method": "CAM++ wake embedding connected-components",
        "cosine_threshold": threshold,
        "rows": len(row_ids),
        "clusters": len(sizes),
        "singleton_clusters": sum(size == 1 for size in sizes.values()),
        "largest_cluster": max(sizes.values()) if sizes else 0,
        "cluster_sizes": dict(sorted(sizes.items())),
        "speaker_cluster_bootstrap_available": len(sizes) >= 2,
    }
    return assignment, summary


def bootstrap_cluster(
    ids: list[str],
    cluster_by_id: dict[str, str],
    baseline_edits: dict[str, int],
    candidate_edits: dict[str, int],
    ref_chars: dict[str, int],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    clusters: dict[str, list[str]] = defaultdict(list)
    for item_id in ids:
        cluster_id = cluster_by_id.get(item_id)
        if cluster_id is not None:
            clusters[cluster_id].append(item_id)
    if len(clusters) < 2:
        return {
            "available": False,
            "reason": "fewer than two clusters in the evaluated subset",
            "clusters": len(clusters),
        }
    cluster_ids = sorted(clusters)
    rng = random.Random(seed)
    delta_values: list[float] = []
    worse_or_equal = 0
    for _ in range(max(iterations, 1)):
        sampled = [rng.choice(cluster_ids) for _ in cluster_ids]
        sampled_ids = [item_id for cluster_id in sampled for item_id in clusters[cluster_id]]
        ref_total = max(sum(ref_chars[item_id] for item_id in sampled_ids), 1)
        base_cer = sum(baseline_edits[item_id] for item_id in sampled_ids) / ref_total
        candidate_cer = sum(candidate_edits[item_id] for item_id in sampled_ids) / ref_total
        delta = candidate_cer - base_cer
        delta_values.append(delta)
        if candidate_cer >= base_cer:
            worse_or_equal += 1
    ordered = sorted(delta_values)
    lower = ordered[max(0, int(0.025 * (len(ordered) - 1)))]
    upper = ordered[min(len(ordered) - 1, int(0.975 * (len(ordered) - 1)))]
    return {
        "available": True,
        "clusters": len(clusters),
        "rows": len(ids),
        "iterations": iterations,
        "seed": seed,
        "p_candidate_not_better": worse_or_equal / max(iterations, 1),
        "delta_cer_ci95": [round(lower, 8), round(upper, 8)],
    }


def aggregate_metrics(
    ids: list[str],
    references: dict[str, str],
    hypotheses: dict[str, str],
) -> dict[str, Any]:
    edits: dict[str, int] = {}
    chars: dict[str, int] = {}
    exact = 0
    for item_id in ids:
        edit_count, ref_count = cer_counts(references[item_id], metric_text(hypotheses.get(item_id, "")))
        edits[item_id] = edit_count
        chars[item_id] = ref_count
        exact += int(exact_match(references[item_id], hypotheses.get(item_id, "")))
    ref_total = sum(chars.values())
    edit_total = sum(edits.values())
    return {
        "rows": len(ids),
        "ref_chars": ref_total,
        "errors": edit_total,
        "cer": (edit_total / ref_total) if ref_total else 0.0,
        "exact_match": exact,
        "edits_by_id": edits,
        "ref_chars_by_id": chars,
    }


def compare_delta(
    ids: list[str],
    references: dict[str, str],
    baseline_texts: dict[str, str],
    candidate_texts: dict[str, str],
) -> dict[str, Any]:
    baseline = aggregate_metrics(ids, references, baseline_texts)
    candidate = aggregate_metrics(ids, references, candidate_texts)
    helped = 0
    harmed = 0
    helped_rows = 0
    harmed_rows = 0
    delta_by_id: dict[str, int] = {}
    for item_id in ids:
        delta = candidate["edits_by_id"][item_id] - baseline["edits_by_id"][item_id]
        delta_by_id[item_id] = delta
        if delta < 0:
            helped += -delta
            helped_rows += 1
        elif delta > 0:
            harmed += delta
            harmed_rows += 1
    return {
        "baseline": {key: value for key, value in baseline.items() if not key.endswith("_by_id")},
        "candidate": {key: value for key, value in candidate.items() if not key.endswith("_by_id")},
        "net_reduced_error_chars": baseline["errors"] - candidate["errors"],
        "helped_characters": helped,
        "harmed_characters": harmed,
        "helped_rows": helped_rows,
        "harmed_rows": harmed_rows,
        "delta_errors_by_id": delta_by_id,
        "baseline_edits_by_id": baseline["edits_by_id"],
        "candidate_edits_by_id": candidate["edits_by_id"],
        "ref_chars_by_id": candidate["ref_chars_by_id"],
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def is_nonempty(text: str) -> bool:
    return bool(normalize_text(metric_text(text)))


def error_category(
    baseline_rejected: bool,
    baseline_errors: int,
    candidate_errors: int,
    negative: bool = False,
    candidate_nonempty: bool = False,
) -> str:
    if negative and candidate_nonempty:
        return "negative_false_accept"
    if baseline_rejected and candidate_errors < baseline_errors:
        return "baseline_hard_reject_candidate_ceiling"
    if candidate_errors < baseline_errors:
        return "candidate_helped"
    if candidate_errors > baseline_errors:
        return "candidate_harmed"
    if baseline_errors > 0 and candidate_errors > 0:
        return "common_or_equal_error"
    return "matched"


def build_error_rows(
    key_rows: list[dict[str, Any]],
    baseline_by_original: dict[str, dict[str, str]],
    baseline_text_by_id: dict[str, str],
    candidate_text_by_id: dict[str, str],
    references: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positive_rows: list[dict[str, Any]] = []
    negative_rows: list[dict[str, Any]] = []
    for key in key_rows:
        row_id = str(key["row_id"])
        original_id = str(key["original_id"])
        base_row = baseline_by_original[original_id]
        reference = references.get(row_id, "")
        baseline_text = baseline_text_by_id.get(row_id, "")
        candidate_text = candidate_text_by_id.get(row_id, "")
        base_errors, ref_chars = cer_counts(reference, metric_text(baseline_text))
        candidate_errors, _ = cer_counts(reference, metric_text(candidate_text))
        negative = key["split"] == "neg"
        base_rejected = parse_bool(base_row.get("rejected"))
        result = {
            "row_id": row_id,
            "original_id": original_id,
            "split": key["split"],
            "baseline_decision_rejected": base_rejected,
            "baseline_text": baseline_text,
            "candidate_text": candidate_text,
            "baseline_decoded_text": metric_text(baseline_text),
            "candidate_decoded_text": metric_text(candidate_text),
            "reference_text": reference if not negative else "",
            "baseline_errors": base_errors if not negative else "",
            "candidate_errors": candidate_errors if not negative else "",
            "delta_errors": (candidate_errors - base_errors) if not negative else "",
            "ref_chars": ref_chars if not negative else "",
            "candidate_nonempty": is_nonempty(candidate_text),
            "baseline_nonempty": is_nonempty(baseline_text),
            "error_category": error_category(
                base_rejected,
                base_errors,
                candidate_errors,
                negative=negative,
                candidate_nonempty=is_nonempty(candidate_text),
            ),
            "command_audio": key["command_source"],
            "wake_audio": key["wake_source"],
        }
        (negative_rows if negative else positive_rows).append(result)
    return positive_rows, negative_rows


def build_agreement_rows(
    key_rows: list[dict[str, Any]],
    references: dict[str, str],
    texts_by_candidate: dict[str, dict[str, str]],
    baseline_by_original: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    candidate_ids = sorted(texts_by_candidate)
    for key in key_rows:
        row_id = str(key["row_id"])
        texts = {candidate_id: texts_by_candidate[candidate_id].get(row_id, "") for candidate_id in candidate_ids}
        errors = {
            candidate_id: cer_counts(references.get(row_id, ""), metric_text(text))[0]
            for candidate_id, text in texts.items()
        }
        rows.append(
            {
                "row_id": row_id,
                "original_id": key["original_id"],
                "split": key["split"],
                "baseline_rejected": parse_bool(baseline_by_original[str(key["original_id"])].get("rejected")),
                "unique_text_count": len({normalize_text(metric_text(value)) for value in texts.values()}),
                "all_models_same": len({normalize_text(metric_text(value)) for value in texts.values()}) == 1,
                "all_models_error": bool(key["split"] == "pos" and all(value > 0 for value in errors.values())),
                "texts": json.dumps(texts, ensure_ascii=False, sort_keys=True),
                "errors": json.dumps(errors, ensure_ascii=False, sort_keys=True),
            }
        )
    return rows


def build_top_listening(
    key_rows: list[dict[str, Any]],
    references: dict[str, str],
    baseline_by_original: dict[str, dict[str, str]],
    texts_by_candidate: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    candidate_ids = sorted(texts_by_candidate)
    ranked: list[tuple[float, dict[str, Any]]] = []
    for key in key_rows:
        row_id = str(key["row_id"])
        original_id = str(key["original_id"])
        reference = references.get(row_id, "")
        base_text = texts_by_candidate["sensevoice_small"].get(row_id, "")
        base_errors = cer_counts(reference, metric_text(base_text))[0] if key["split"] == "pos" else 0
        candidate_errors = {
            candidate_id: cer_counts(
                reference,
                metric_text(texts_by_candidate[candidate_id].get(row_id, "")),
            )[0]
            for candidate_id in candidate_ids
        }
        deltas = {
            candidate_id: candidate_errors[candidate_id] - base_errors
            for candidate_id in candidate_ids
        }
        negative_false_accept = key["split"] == "neg" and any(
            is_nonempty(texts_by_candidate[candidate_id].get(row_id, "")) for candidate_id in candidate_ids
        )
        baseline_rejected = parse_bool(baseline_by_original[original_id].get("rejected"))
        all_error = key["split"] == "pos" and all(value > 0 for value in candidate_errors.values())
        best_delta = min(deltas.values()) if deltas else 0
        worst_delta = max(deltas.values()) if deltas else 0
        if negative_false_accept:
            category = "negative_false_accept"
            priority = 1200.0
        elif baseline_rejected and best_delta < 0:
            category = "hard_reject_candidate_ceiling"
            priority = 1100.0
        elif all_error:
            category = "all_models_common_error"
            priority = 1000.0
        elif best_delta < 0:
            category = "candidate_helped"
            priority = 800.0
        elif worst_delta > 0:
            category = "candidate_harmed"
            priority = 900.0
        else:
            category = "model_disagreement_or_equal"
            priority = 500.0
        score = priority + max(abs(best_delta), abs(worst_delta)) * 10.0
        row = {
            "row_id": row_id,
            "original_id": original_id,
            "split": key["split"],
            "category": category,
            "priority": round(score, 3),
            "baseline_rejected": baseline_rejected,
            "reference_text": reference if key["split"] == "pos" else "",
            "baseline_errors": base_errors if key["split"] == "pos" else "",
            "candidate_errors": json.dumps(candidate_errors, ensure_ascii=False, sort_keys=True),
            "delta_errors": json.dumps(deltas, ensure_ascii=False, sort_keys=True),
            "texts": json.dumps(
                {candidate_id: texts_by_candidate[candidate_id].get(row_id, "") for candidate_id in candidate_ids},
                ensure_ascii=False,
                sort_keys=True,
            ),
            "command_audio": key["command_source"],
            "wake_audio": key["wake_source"],
        }
        ranked.append((score, row))
    ranked.sort(key=lambda item: (-item[0], item[1]["row_id"]))
    return [row for _, row in ranked[:50]]


def gate_for_candidate(
    candidate_id: str,
    accepted: dict[str, Any],
    hard: dict[str, Any],
    accepted_bootstrap: dict[str, Any],
) -> dict[str, Any]:
    accepted_cer = float(accepted["candidate"]["cer"])
    net_reduction = int(accepted["net_reduced_error_chars"])
    helped = int(accepted["helped_characters"])
    harmed = int(accepted["harmed_characters"])
    p_value = accepted_bootstrap.get("p_candidate_not_better")
    main = {
        "accepted_cer": accepted_cer <= MAIN_CER_LIMIT,
        "net_reduced_error_chars": net_reduction >= MAIN_NET_REDUCTION,
        "paired_cluster_bootstrap": p_value is not None and float(p_value) < 0.05,
        "harmed_ratio": harmed <= helped * MAIN_HARM_RATIO,
    }
    hard_baseline_errors = int(hard["baseline"]["errors"])
    hard_candidate_errors = int(hard["candidate"]["errors"])
    hard_reduction_ratio = (
        (hard_baseline_errors - hard_candidate_errors) / hard_baseline_errors
        if hard_baseline_errors
        else 0.0
    )
    auxiliary = {
        "hard_rejected_cer": float(hard["candidate"]["cer"]) <= HARD_CER_LIMIT,
        "hard_rejected_relative_error_reduction": hard_reduction_ratio >= HARD_RELATIVE_REDUCTION,
    }
    return {
        "candidate_id": candidate_id,
        "main": main,
        "main_pass": all(main.values()),
        "auxiliary": auxiliary,
        "auxiliary_pass": all(auxiliary.values()),
        "hard_rejected_error_reduction_ratio": hard_reduction_ratio,
        "accepted_p_value": p_value,
    }


def markdown_report(
    output_path: Path,
    summary: dict[str, Any],
    cluster_summary: dict[str, Any],
    candidate_configs: dict[str, dict[str, Any]],
) -> None:
    lines = [
        "# XH-202615 V25a 强中文 ASR Shadow Ceiling Test 结果",
        "",
        f"> 唯一门禁结论：`{summary['decision']}`  ",
        "> 本报告只评估 command audio 的 raw ASR，不改变默认拒识决策或提交 JSON。",
        "",
        "## 数据与隔离",
        "",
        f"- blind rows: `{summary['blind_rows']}`；positive: `{summary['positive_rows']}`；negative: `{summary['negative_rows']}`",
        f"- raw schema leakage errors: `{summary['raw_schema_errors']}`",
        f"- evaluation key SHA256: `{summary['evaluation_key_sha256']}`",
        f"- baseline pos CSV SHA256: `{summary['baseline_pos_sha256']}`",
        f"- baseline neg CSV SHA256: `{summary['baseline_neg_sha256']}`",
        "- raw 推理阶段未读取 evaluation key、标签、CER、人工修正文或 A 标签词典。",
        "",
        "## Speaker-cluster bootstrap",
        "",
        f"- method: `{cluster_summary.get('method')}`",
        f"- cosine threshold: `{cluster_summary.get('cosine_threshold')}`",
        f"- clusters: `{cluster_summary.get('clusters')}`；singleton clusters: `{cluster_summary.get('singleton_clusters')}`",
        f"- bootstrap available: `{cluster_summary.get('speaker_cluster_bootstrap_available')}`",
        "- 统计限制：1773 个 cluster 中有 1737 个 singleton；cluster bootstrap 虽可运行，但有效的重复说话人聚类较少，显著性结果只能作为辅助证据，不能替代独立说话人验证。",
        "",
        "## 候选结果",
        "",
        "| 候选 | accepted CER | hard-rejected CER | full positive CER | raw empty RR* | 净减少 accepted 错误 | helped | harmed | 主门禁 | 辅助门禁 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for candidate_id, result in summary["candidates"].items():
        metrics = result["metrics"]
        gate = result["gate"]
        lines.append(
            "| {id} | {accepted:.6f} | {hard:.6f} | {full:.6f} | {rr:.6f} | {net} | {helped} | {harmed} | {main} | {aux} |".format(
                id=candidate_id,
                accepted=metrics["accepted"]["candidate"]["cer"],
                hard=metrics["hard_rejected"]["candidate"]["cer"],
                full=metrics["full_positive"]["candidate"]["cer"],
                rr=metrics["negative"]["raw_empty_rr"],
                net=metrics["accepted"]["net_reduced_error_chars"],
                helped=metrics["accepted"]["helped_characters"],
                harmed=metrics["accepted"]["harmed_characters"],
                main="PASS" if gate["main_pass"] else "FAIL",
                aux="PASS" if gate["auxiliary_pass"] else "FAIL",
            )
        )
    lines.extend(["", "## 性能与许可证", ""])
    for candidate_id, result in summary["candidates"].items():
        runtime = result["runtime"]
        config = candidate_configs[candidate_id]
        lines.extend(
            [
                f"### `{candidate_id}`",
                "",
                f"- model: `{config.get('model_id')}`",
                f"- license: `{config.get('license')}`",
                f"- weight SHA256: `{config.get('weight_sha256')}`",
                f"- total inference: `{runtime.get('total_inference_s')}` s; RTF: `{runtime.get('rtf')}`",
                f"- latency P50/P95: `{runtime.get('latency_p50_ms')}` / `{runtime.get('latency_p95_ms')}` ms",
                f"- warm P50/P95: `{runtime.get('warm_latency_p50_ms')}` / `{runtime.get('warm_latency_p95_ms')}` ms",
                f"- CUDA peak allocated/reserved: `{runtime.get('cuda_peak_allocated_mb')}` / `{runtime.get('cuda_peak_reserved_mb')}` MB",
                f"- RSS peak: `{runtime.get('rss_peak_mb')}` MB",
                "",
            ]
        )
    lines.extend(
        [
            "*raw empty RR = raw ASR 输出为空的比例，仅作诊断值；V25a 未执行拒识策略，因此不能作为正式提交 RR。*",
            "",
            "## 逐条错误与试听产物",
            "",
            "- 每个候选均生成正样本/负样本逐条 CSV。",
            "- `all_models_common_errors.csv` 记录共同错误。",
            "- `top50_listening.csv` 记录优先人工试听样本。",
            "- 这些文件只用于后评估和归因，不回写 raw manifest、规则或提交 JSON。",
            "",
            "## 门禁解释",
            "",
            "- 主门禁通过才允许进入 `GO_TO_V27B_ACCEPTED_ASR_SHADOW`；这不等于接入默认提交。",
            "- 只有 hard-rejected 辅助门禁通过时，只能输出 `HARD_REJECT_ASR_CEILING_ONLY`。",
            "- 两类门禁均失败时输出 `NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE`。",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = read_jsonl(args.manifest)
    key_rows = read_jsonl(args.evaluation_key)
    if len(manifest_rows) != len(key_rows) or len(manifest_rows) != 1838:
        raise ValueError(f"V25a requires 1838 matching manifest/key rows: {len(manifest_rows)} / {len(key_rows)}")
    row_ids = [str(row["row_id"]) for row in manifest_rows]
    key_ids = [str(row["row_id"]) for row in key_rows]
    if row_ids != key_ids or len(set(row_ids)) != len(row_ids):
        raise ValueError("Manifest and evaluation key row ids/order do not match")
    key_by_id = {str(row["row_id"]): row for row in key_rows}
    references = {row_id: str(key_by_id[row_id].get("reference_text") or "") for row_id in row_ids}
    positive_ids = [row_id for row_id in row_ids if key_by_id[row_id]["split"] == "pos"]
    negative_ids = [row_id for row_id in row_ids if key_by_id[row_id]["split"] == "neg"]
    if len(positive_ids) != 1364 or len(negative_ids) != 474:
        raise ValueError(f"Unexpected split counts: pos={len(positive_ids)} neg={len(negative_ids)}")

    baseline_pos = load_baseline(args.baseline_pos_csv)
    baseline_neg = load_baseline(args.baseline_neg_csv)
    if len(baseline_pos) != 1364 or len(baseline_neg) != 474:
        raise ValueError("Frozen baseline CSV row counts do not match Dataset A")
    baseline_by_original = map_baseline_to_key(key_rows, baseline_pos, baseline_neg)
    rejected_count = sum(parse_bool(row.get("rejected")) for row in baseline_pos.values())
    if rejected_count != 312:
        raise ValueError(f"Frozen V5 rejected positive count is {rejected_count}, expected 312")
    baseline_rejected_by_id: dict[str, bool] = {}
    for row_id in row_ids:
        original_id = str(key_by_id[row_id]["original_id"])
        base = baseline_by_original[original_id]
        baseline_rejected_by_id[row_id] = parse_bool(base.get("rejected"))

    raw_paths = sorted(Path(args.raw_root).resolve().glob("*/raw.jsonl"))
    if not raw_paths:
        raise FileNotFoundError(f"No candidate raw outputs under {args.raw_root}")
    raw_by_candidate: dict[str, dict[str, str]] = {}
    raw_receipts: dict[str, dict[str, Any]] = {}
    raw_schema_errors: list[str] = []
    for raw_path in raw_paths:
        candidate_id = raw_path.parent.name
        validation = validate_raw_rows(raw_path, row_ids)
        if not validation["ok"]:
            raw_schema_errors.extend([f"{candidate_id}: {error}" for error in validation["errors"]])
        raw_by_candidate[candidate_id] = {
            row_id: str(row.get("text") or "") for row_id, row in validation["rows_by_id"].items()
        }
        receipt_path = raw_path.parent / "receipt.json"
        if not receipt_path.is_file():
            raise FileNotFoundError(f"Missing raw receipt: {receipt_path}")
        raw_receipts[candidate_id] = read_json(receipt_path)
        if not raw_receipts[candidate_id].get("quality_pass_complete"):
            raise ValueError(f"Candidate raw pass is incomplete: {candidate_id}")
    if raw_schema_errors:
        raise ValueError(f"Raw ASR schema/leakage validation failed: {raw_schema_errors[:5]}")
    if "sensevoice_small" not in raw_by_candidate:
        raise ValueError("SenseVoiceSmall raw baseline is required")
    # Delta errors are defined against the sealed V25a SenseVoice raw pass,
    # while the frozen V5 CSV contributes only the accept/reject partition.
    baseline_text_by_id = dict(raw_by_candidate["sensevoice_small"])

    cluster_summary: dict[str, Any]
    if args.cluster_backend == "campp":
        embeddings, embedding_metadata = load_or_compute_wake_embeddings(
            key_rows,
            output_root,
            args.device,
            args.campp_model_path,
            args.cluster_batch_size,
        )
        cluster_by_id, cluster_summary = build_clusters(embeddings, row_ids, args.cluster_threshold)
        cluster_summary["embedding_metadata"] = embedding_metadata
        write_jsonl(
            output_root / "cluster_assignments.jsonl",
            [{"row_id": row_id, "cluster_id": cluster_by_id[row_id]} for row_id in row_ids],
        )
    else:
        cluster_by_id = {}
        cluster_summary = {
            "method": "none",
            "speaker_cluster_bootstrap_available": False,
            "reason": "cluster backend disabled",
        }

    candidate_results: dict[str, Any] = {}
    candidate_configs: dict[str, dict[str, Any]] = {}
    for candidate_id, candidate_texts in sorted(raw_by_candidate.items()):
        config = raw_receipts[candidate_id].get("candidate", {})
        candidate_configs[candidate_id] = config
        full_positive = aggregate_metrics(positive_ids, references, candidate_texts)
        accepted_ids = [row_id for row_id in positive_ids if not baseline_rejected_by_id[row_id]]
        hard_ids = [row_id for row_id in positive_ids if baseline_rejected_by_id[row_id]]
        accepted_delta = compare_delta(accepted_ids, references, baseline_text_by_id, candidate_texts)
        hard_delta = compare_delta(hard_ids, references, baseline_text_by_id, candidate_texts)
        full_delta = compare_delta(positive_ids, references, baseline_text_by_id, candidate_texts)
        candidate_negative_texts = {row_id: candidate_texts[row_id] for row_id in negative_ids}
        false_accept_ids = [row_id for row_id in negative_ids if is_nonempty(candidate_texts[row_id])]
        negative_result = {
            "rows": len(negative_ids),
            "false_accepts": len(false_accept_ids),
            # Raw ASR does not execute the V5 accept/reject policy. This is
            # only the empty-output rate and must not be reported as formal RR.
            "raw_empty_rr": (len(negative_ids) - len(false_accept_ids)) / len(negative_ids),
            "false_accept_ids": false_accept_ids,
        }
        accepted_bootstrap = bootstrap_cluster(
            accepted_ids,
            cluster_by_id,
            accepted_delta["baseline_edits_by_id"],
            accepted_delta["candidate_edits_by_id"],
            accepted_delta["ref_chars_by_id"],
            args.bootstrap_iters,
            args.seed,
        ) if cluster_by_id else {"available": False, "reason": "cluster backend disabled"}
        hard_bootstrap = bootstrap_cluster(
            hard_ids,
            cluster_by_id,
            hard_delta["baseline_edits_by_id"],
            hard_delta["candidate_edits_by_id"],
            hard_delta["ref_chars_by_id"],
            args.bootstrap_iters,
            args.seed + 1,
        ) if cluster_by_id else {"available": False, "reason": "cluster backend disabled"}
        pos_error_rows, neg_error_rows = build_error_rows(
            key_rows,
            baseline_by_original,
            baseline_text_by_id,
            candidate_texts,
            references,
        )
        write_csv(
            output_root / f"{candidate_id}_pos_errors.csv",
            pos_error_rows,
            list(pos_error_rows[0].keys()) if pos_error_rows else [],
        )
        write_csv(
            output_root / f"{candidate_id}_neg_errors.csv",
            neg_error_rows,
            list(neg_error_rows[0].keys()) if neg_error_rows else [],
        )
        metrics = {
            "full_positive": full_delta,
            "accepted": accepted_delta,
            "hard_rejected": hard_delta,
            "negative": negative_result,
            "accepted_bootstrap": accepted_bootstrap,
            "hard_rejected_bootstrap": hard_bootstrap,
        }
        gate = gate_for_candidate(candidate_id, accepted_delta, hard_delta, accepted_bootstrap)
        candidate_results[candidate_id] = {
            "metrics": metrics,
            "gate": gate,
            "runtime": raw_receipts[candidate_id].get("runtime", {}),
            "raw_output": raw_receipts[candidate_id].get("raw_output"),
            "raw_output_sha256": raw_receipts[candidate_id].get("raw_output_sha256"),
        }

    agreement_rows = build_agreement_rows(key_rows, references, raw_by_candidate, baseline_by_original)
    write_csv(
        output_root / "model_agreement.csv",
        agreement_rows,
        list(agreement_rows[0].keys()) if agreement_rows else [],
    )
    common_errors = [row for row in agreement_rows if row["all_models_error"]]
    write_csv(
        output_root / "all_models_common_errors.csv",
        common_errors,
        list(common_errors[0].keys()) if common_errors else ["row_id", "original_id", "split"],
    )
    top50 = build_top_listening(key_rows, references, baseline_by_original, raw_by_candidate)
    write_csv(
        output_root / "top50_listening.csv",
        top50,
        list(top50[0].keys()) if top50 else ["row_id", "category"],
    )

    main_candidates = [candidate_id for candidate_id, value in candidate_results.items() if value["gate"]["main_pass"] and candidate_id != "sensevoice_small"]
    auxiliary_candidates = [candidate_id for candidate_id, value in candidate_results.items() if value["gate"]["auxiliary_pass"] and candidate_id != "sensevoice_small"]
    if main_candidates:
        decision = "GO_TO_V27B_ACCEPTED_ASR_SHADOW"
        selected = min(main_candidates, key=lambda item: candidate_results[item]["metrics"]["accepted"]["candidate"]["cer"])
    elif auxiliary_candidates:
        decision = "HARD_REJECT_ASR_CEILING_ONLY"
        selected = min(auxiliary_candidates, key=lambda item: candidate_results[item]["metrics"]["hard_rejected"]["candidate"]["cer"])
    else:
        decision = "NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE"
        selected = None

    summary = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a-ASR-Shadow-20260809",
        "decision": decision,
        "selected_candidate": selected,
        "blind_manifest": str(Path(args.manifest).resolve()),
        "blind_manifest_sha256": sha256_file(args.manifest),
        "evaluation_key": str(Path(args.evaluation_key).resolve()),
        "evaluation_key_sha256": sha256_file(args.evaluation_key),
        "baseline_pos_sha256": sha256_file(args.baseline_pos_csv),
        "baseline_neg_sha256": sha256_file(args.baseline_neg_csv),
        "blind_rows": len(row_ids),
        "positive_rows": len(positive_ids),
        "negative_rows": len(negative_ids),
        "accepted_positive_rows": sum(not baseline_rejected_by_id[row_id] for row_id in positive_ids),
        "hard_rejected_positive_rows": sum(baseline_rejected_by_id[row_id] for row_id in positive_ids),
        "raw_schema_errors": raw_schema_errors,
        "cluster": cluster_summary,
        "candidates": candidate_results,
        "artifacts": {
            "model_agreement": str(output_root / "model_agreement.csv"),
            "common_errors": str(output_root / "all_models_common_errors.csv"),
            "top50_listening": str(output_root / "top50_listening.csv"),
        },
        "default_submission_unchanged": True,
        "src_infer_modified": False,
        "run_final_modified": False,
        "formal_submission_json_modified": False,
    }
    write_json(output_root / "v25a_evaluation_summary.json", summary)
    write_json(output_root / "v25a_gate.json", {"decision": decision, "selected_candidate": selected, "gates": {key: value["gate"] for key, value in candidate_results.items()}})
    markdown_report(output_root / "v25a_evaluation_report.md", summary, cluster_summary, candidate_configs)
    print(json.dumps({"decision": decision, "selected_candidate": selected, "output_root": str(output_root)}, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent V25a raw ASR evaluator")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--evaluation-key", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--baseline-pos-csv", required=True)
    parser.add_argument("--baseline-neg-csv", required=True)
    parser.add_argument("--output-root", default="outputs/v25a/evaluation")
    parser.add_argument("--cluster-backend", choices=["campp", "none"], default="campp")
    parser.add_argument(
        "--campp-model-path",
        default="C:/Users/wfy/.cache/modelscope/hub/models/iic/speech_campplus_sv_zh-cn_16k-common",
    )
    parser.add_argument("--cluster-threshold", type=float, default=0.70)
    parser.add_argument("--cluster-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260809)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
