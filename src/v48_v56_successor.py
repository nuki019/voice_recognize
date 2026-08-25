"""V48-V56 external-first successor campaign for XH-202615.

The runner has three evidence boundaries:

1. external development roles may be used to freeze models and thresholds;
2. the newly materialized external-test role key is joined exactly once after
   all external models and predictions are frozen;
3. Dataset A labels are joined exactly once after every runnable V43-V56
   candidate has a complete prediction seal or an immutable block receipt.

All long stages are append-only, resumable, and guarded by a single-writer
lock.  The formal V5 entry points are never modified by this module.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import soundfile as sf

from .metrics import cer_counts, normalize_text
from . import v41b_chinese_enrollment_tracker as v41b
from . import v41c_frozen_tracker_a_shadow as v41c
from . import v41e_aishell1_content_selected_tracker as v41e
from .v43_v56_campaign import (
    family_vote as master_family_vote,
    intrinsic_text_guard,
    parse_pragmatic_output,
    protected_hashes as master_protected_hashes,
    seal_candidate,
)
from . import v43r1_v46r1_campaign as r1


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_successor_protocol.json"
MASTER_CONFIG_PATH = ROOT / "configs/v43_v56_campaign_protocol.json"
R1_CONFIG_PATH = ROOT / "configs/v43r1_v46r1_addendum_protocol.json"
R1_RUNNER_PATH = ROOT / "src/v43r1_v46r1_campaign.py"
R1_TEST_PATH = ROOT / "tests/test_v43r1_v46r1_campaign.py"
V56_WORKER_PATH = ROOT / "src/v56_batch1_worker.py"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v48_v56_successor.py"
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
PRAGMATIC_VALUES = {
    "speech_act": {"command", "question", "statement", "fragment", "unknown"},
    "response_obligation": {"execute", "answer", "none", "unknown"},
    "decision": {"keep", "reject"},
}
ACTION_ORDER = [
    "A0_empty",
    "A1_firered_raw",
    "A2_firered_track_top1",
    "A3_v5_or_sensevoice",
    "A4_family_vote",
    "A5_firered_track_top2",
]


class SuccessorFailure(RuntimeError):
    pass


def load_qwen(cfg: dict[str, Any]):
    """Load the R1-fixed pragmatic model through a patchable boundary.

    Keeping this narrow wrapper is intentional: failure-injection tests and the
    global fail-open path must be able to replace the loader without mutating
    the frozen R1 implementation.
    """

    return r1.load_qwen(cfg)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SuccessorFailure(f"JSON object required: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise SuccessorFailure(f"JSON object required: {path}:{line_number}")
            rows.append(value)
    return rows


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def stable_int(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise SuccessorFailure(f"{label} hash mismatch: {actual} != {expected}")
    return actual


def _atomic_text_new(path: Path, text: str) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_json_new(path: Path, payload: dict[str, Any]) -> str:
    return _atomic_text_new(path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def write_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_or_verify_json(path: Path, payload: dict[str, Any], stable_keys: Sequence[str] | None = None) -> str:
    if not path.is_file():
        return write_json_new(path, payload)
    current = read_json(path)
    keys = list(stable_keys) if stable_keys is not None else sorted(payload)
    drift = [key for key in keys if current.get(key) != payload.get(key)]
    if drift:
        raise SuccessorFailure(f"immutable JSON drift at {path}: {drift}")
    return sha256_file(path)


def write_text_or_verify(path: Path, value: str) -> str:
    """Atomically create an immutable text artifact, or verify exact replay."""

    if path.is_file():
        current = path.read_text(encoding="utf-8")
        if current != value:
            raise SuccessorFailure(f"immutable text drift at {path}")
        return sha256_file(path)
    return _atomic_text_new(path, value)


def write_csv_or_verify(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> str:
    """Write deterministic CSV without permitting an existing artifact to drift."""

    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return write_text_or_verify(path, buffer.getvalue())


def append_jsonl_checkpoint(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def writer_lock(root: Path, name: str, stage: str) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / name
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, json.dumps({"pid": os.getpid(), "stage": stage, "created_at": utc_now()}).encode())
        os.close(descriptor)
        descriptor = -1
        yield
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        lock.unlink(missing_ok=True)


def config() -> dict[str, Any]:
    return read_json(CONFIG_PATH)


def master_config() -> dict[str, Any]:
    return r1.augmented_master()


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["output"]["root"])


def external_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["output"]["external_root"])


def a_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["output"]["a_acoustic_root"])


def git_state() -> dict[str, Any]:
    def call(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8"
        ).stdout.strip()

    status = call("status", "--short")
    return {
        "commit": call("rev-parse", "HEAD"),
        "branch": call("branch", "--show-current"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": sha256_text(status),
        "diff_stat": call("diff", "--stat"),
    }


def forbidden_hits(rows: Iterable[dict[str, Any]], forbidden: set[str]) -> list[str]:
    hits: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in forbidden:
                    hits.add(str(key))
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for row in rows:
        walk(row)
    return sorted(hits)


def strict_ids(rows: list[dict[str, Any]], expected: int, label: str) -> list[str]:
    identifiers = [str(row.get("row_id") or "") for row in rows]
    if len(identifiers) != expected or len(set(identifiers)) != expected or any(not item for item in identifiers):
        raise SuccessorFailure(
            f"{label} row-id contract failed: rows={len(identifiers)}, unique={len(set(identifiers))}"
        )
    return identifiers


def row_map(rows: list[dict[str, Any]], expected: int, label: str) -> dict[str, dict[str, Any]]:
    identifiers = strict_ids(rows, expected, label)
    return dict(zip(identifiers, rows, strict=True))


def clean_text(value: Any) -> str:
    text, reasons = intrinsic_text_guard(CONTROL_TOKEN_RE.sub("", str(value or "")))
    return "" if reasons else text


def text_statistics(value: Any) -> dict[str, float]:
    raw = CONTROL_TOKEN_RE.sub("", str(value or "")).strip()
    text = normalize_text(raw)
    if not text:
        return {"length": 0.0, "repeat_fraction": 0.0, "illegal": 0.0, "nonempty": 0.0}
    counts = Counter(text)
    repeated = sum(max(0, count - 1) for count in counts.values()) / len(text)
    _, reasons = intrinsic_text_guard(raw)
    return {
        "length": float(len(text)),
        "repeat_fraction": float(repeated),
        "illegal": float("invalid_characters" in reasons),
        "nonempty": 1.0,
    }


def exact_text_vote(texts: dict[str, str], priority: Sequence[str], weights: dict[str, float] | None = None) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for source in priority:
        text = clean_text(texts.get(source, ""))
        normalized = normalize_text(text)
        if not normalized:
            continue
        item = groups.setdefault(normalized, {"text": text, "score": 0.0, "sources": []})
        item["score"] += float((weights or {}).get(source, 1.0))
        item["sources"].append(source)
    if not groups:
        return {"text": "", "score": 0.0, "second": 0.0, "margin": 0.0, "sources": []}
    order = {source: index for index, source in enumerate(priority)}
    ranked = sorted(
        groups.values(),
        key=lambda item: (-float(item["score"]), min(order[source] for source in item["sources"]), item["text"]),
    )
    second = float(ranked[1]["score"]) if len(ranked) > 1 else 0.0
    return {
        "text": str(ranked[0]["text"]),
        "score": float(ranked[0]["score"]),
        "second": second,
        "margin": float(ranked[0]["score"]) - second,
        "sources": list(ranked[0]["sources"]),
    }


def family_representatives(texts: dict[str, str], cfg: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    family_cfg = cfg["family_vote"]
    for family, sources in family_cfg["families"].items():
        vote = exact_text_vote(texts, sources)
        result[str(family)] = str(vote["text"])
    return result


def family_vote(texts: dict[str, str], cfg: dict[str, Any], weights: dict[str, float] | None = None) -> dict[str, Any]:
    representatives = family_representatives(texts, cfg)
    priority = list(map(str, cfg["family_vote"]["priority"]))
    vote = exact_text_vote(representatives, priority, weights)
    vote["representatives"] = representatives
    vote["supporting_families"] = len(vote["sources"])
    return vote


def _path_transition(previous: int, current: int, cfg: dict[str, Any]) -> float:
    transition = cfg["v51"]["transitions"]
    if previous == 0 and current == 0:
        return float(transition["off_stay"])
    if previous == 0 and current in {1, 2}:
        return float(transition["off_to_target"])
    if previous in {1, 2} and current == 0:
        return float(transition["target_to_off"])
    if previous == current:
        return float(transition["same_target_track"])
    return float(transition["track_swap"])


def three_state_dp(emissions: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Exhaustive three-state DP for the three pre-registered windows.

    ``emissions`` is ``[windows, tracks]`` and state 0 is OFF, state 1/2
    select command track 0/1.  Exhaustive enumeration makes the second-best
    distinct path and permutation test unambiguous.
    """

    values = np.asarray(emissions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise SuccessorFailure(f"invalid DP emissions: {values.shape}")
    ranked: list[tuple[float, tuple[int, ...]]] = []
    for path in itertools.product((0, 1, 2), repeat=values.shape[0]):
        score = 0.0
        for index, state in enumerate(path):
            score += float(cfg["v51"]["off_emission"]) if state == 0 else float(values[index, state - 1])
            if index:
                score += _path_transition(path[index - 1], state, cfg)
        ranked.append((score, path))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    best_score, best = ranked[0]
    second_score, second = next(item for item in ranked[1:] if item[1] != best)
    target_ranked = [item for item in ranked if any(state != 0 for state in item[1])]
    target_score, target_path = target_ranked[0]
    second_target_score, second_target_path = next(
        item for item in target_ranked[1:] if item[1] != target_path
    )
    reconstruction_target_path = [
        0 if state and math.isclose(values[index, 0], values[index, 1], abs_tol=1e-9) else state
        for index, state in enumerate(target_path)
    ]
    reconstruction_second_target_path = [
        0 if state and math.isclose(values[index, 0], values[index, 1], abs_tol=1e-9) else state
        for index, state in enumerate(second_target_path)
    ]
    target_windows = sum(state != 0 for state in best)
    switches = sum(a in {1, 2} and b in {1, 2} and a != b for a, b in zip(best, best[1:]))
    return {
        "path": list(best),
        "second_path": list(second),
        "target_path": list(target_path),
        "second_target_path": list(second_target_path),
        "reconstruction_target_path": reconstruction_target_path,
        "reconstruction_second_target_path": reconstruction_second_target_path,
        "score": float(best_score),
        "second_score": float(second_score),
        "target_path_score": float(target_score),
        "second_target_path_score": float(second_target_score),
        "path_margin": float(best_score - second_score),
        "target_windows": int(target_windows),
        "off_fraction": float((len(best) - target_windows) / len(best)),
        "switch_count": int(switches),
        "accepted": bool(target_windows >= 2 and best_score - second_score >= 0.03),
    }


def permutation_dp_check(emissions: np.ndarray, cfg: dict[str, Any]) -> bool:
    first = three_state_dp(emissions, cfg)
    second = three_state_dp(np.asarray(emissions)[:, ::-1], cfg)
    remapped = [0 if state == 0 else 3 - state for state in second["path"]]
    remapped_target = [
        0 if state == 0 else 3 - state for state in second["reconstruction_target_path"]
    ]
    has_track_tie = bool(np.any(np.isclose(np.asarray(emissions)[:, 0], np.asarray(emissions)[:, 1], atol=1e-9)))
    return (
        (has_track_tie or remapped == first["path"])
        and remapped_target == first["reconstruction_target_path"]
        and math.isclose(first["score"], second["score"], abs_tol=1e-9)
        and bool(first["accepted"]) == bool(second["accepted"])
    )


def _global_transition(previous: int, current: int, cfg: dict[str, Any]) -> float:
    values = cfg["v53"]["global_tracker"]["transitions"]
    if previous not in {0, 1, 2, 3} or current not in {0, 1, 2, 3}:
        raise SuccessorFailure(f"invalid global tracker transition: {previous}->{current}")
    if previous == 0:
        if current == 0:
            return float(values["off_stay"])
        if current == 1:
            return float(values["off_to_unknown"])
        return float(values["off_to_target"])
    if previous == 1:
        if current == 0:
            return float(values["unknown_to_off"])
        if current == 1:
            return float(values["unknown_stay"])
        return float(values["unknown_to_target"])
    if current == 0:
        return float(values["target_to_off"])
    if current == 1:
        return float(values["target_to_unknown"])
    if previous == current:
        return float(values["same_target_track"])
    return float(values["track_swap"])


def four_state_global_tracker(emissions: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Permutation-equivariant OFF/UNKNOWN/two-track exhaustive tracker."""

    values = np.asarray(emissions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise SuccessorFailure(f"invalid global-tracker emissions: {values.shape}")
    spec = cfg["v53"]["global_tracker"]

    def emission(index: int, state: int) -> float:
        if state == 0:
            return float(spec["off_emission"])
        if state == 1:
            best = float(values[index].max())
            gap = float(abs(values[index, 0] - values[index, 1]))
            return best - gap - float(spec["unknown_bias"])
        return float(values[index, state - 2])

    ranked: list[tuple[float, tuple[int, ...]]] = []
    for path in itertools.product((0, 1, 2, 3), repeat=values.shape[0]):
        score = sum(emission(index, state) for index, state in enumerate(path))
        score += sum(_global_transition(left, right, cfg) for left, right in zip(path, path[1:]))
        ranked.append((float(score), path))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    best_score, best = ranked[0]
    second_score, second = ranked[1]
    target_ranked = [item for item in ranked if any(state in {2, 3} for state in item[1])]
    top1_score, top1 = target_ranked[0]
    top2_score, top2 = next(item for item in target_ranked[1:] if item[1] != top1)

    def reconstruction(path: Sequence[int]) -> list[int]:
        result: list[int] = []
        for index, state in enumerate(path):
            if state not in {2, 3} or math.isclose(values[index, 0], values[index, 1], abs_tol=1e-9):
                result.append(0)
            else:
                result.append(state - 1)
        return result

    target_windows = sum(state in {2, 3} for state in best)
    unknown_windows = sum(state == 1 for state in best)
    switches = sum(left in {2, 3} and right in {2, 3} and left != right for left, right in zip(best, best[1:]))
    return {
        "path": list(best),
        "second_path": list(second),
        "reconstruction_target_path": reconstruction(top1),
        "reconstruction_second_target_path": reconstruction(top2),
        "score": float(best_score),
        "second_score": float(second_score),
        "target_path_score": float(top1_score),
        "second_target_path_score": float(top2_score),
        "path_margin": float(best_score - second_score),
        "target_windows": int(target_windows),
        "off_fraction": float(sum(state == 0 for state in best) / len(best)),
        "unknown_fraction": float(unknown_windows / len(best)),
        "coverage": float(target_windows / len(best)),
        "switch_count": int(switches),
        "accepted": bool(target_windows >= 2 and best_score - second_score >= 0.03),
    }


def global_tracker_permutation_check(emissions: np.ndarray, cfg: dict[str, Any]) -> bool:
    first = four_state_global_tracker(emissions, cfg)
    second = four_state_global_tracker(np.asarray(emissions)[:, ::-1], cfg)
    remapped = [0 if state == 0 else 1 if state == 1 else 5 - state for state in second["path"]]
    remapped_track = [0 if state == 0 else 3 - state for state in second["reconstruction_target_path"]]
    has_tie = bool(np.any(np.isclose(np.asarray(emissions)[:, 0], np.asarray(emissions)[:, 1], atol=1e-9)))
    return (
        (has_tie or remapped == first["path"])
        and remapped_track == first["reconstruction_target_path"]
        and math.isclose(first["score"], second["score"], abs_tol=1e-9)
        and bool(first["accepted"]) == bool(second["accepted"])
    )


def overlap_add_path(
    tracks: np.ndarray,
    starts: Sequence[int],
    states: Sequence[int],
    output_samples: int,
    peak_limit: float,
) -> np.ndarray:
    values = np.asarray(tracks, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] != 2 or len(starts) != values.shape[0] or len(states) != values.shape[0]:
        raise SuccessorFailure("invalid overlap-add path inputs")
    length = values.shape[-1]
    output = np.zeros(output_samples, dtype=np.float64)
    weight_sum = np.zeros(output_samples, dtype=np.float64)
    for index, (start, state) in enumerate(zip(starts, states, strict=True)):
        start = int(start)
        stop = min(output_samples, start + length)
        if stop <= start or int(state) == 0:
            continue
        track = int(state) - 1
        segment = values[index, track, : stop - start].astype(np.float64)
        weights = np.ones(segment.size, dtype=np.float64)
        if index > 0:
            overlap = max(0, int(starts[index - 1]) + length - start)
            overlap = min(overlap, segment.size)
            if overlap:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                weights[:overlap] *= np.sin(phase) ** 2
        if index + 1 < len(starts):
            next_start = int(starts[index + 1])
            overlap = max(0, start + length - next_start)
            overlap = min(overlap, segment.size)
            if overlap:
                phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True)
                weights[-overlap:] *= np.cos(phase) ** 2
        output[start:stop] += segment * weights
        weight_sum[start:stop] += weights
    active = weight_sum > 1e-12
    output[active] /= weight_sum[active]
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > float(peak_limit):
        output *= float(peak_limit) / peak
    return output.astype(np.float32)


def _longest_true(values: Sequence[bool]) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def acoustic_feature_row(
    eres: dict[str, np.ndarray], campp: dict[str, np.ndarray], cfg: dict[str, Any]
) -> tuple[dict[str, float], dict[str, Any]]:
    selected_eres = int(np.asarray(eres["wake_content_selected_track"]).item())
    selected_campp = int(np.asarray(campp["wake_content_selected_track"]).item())
    if selected_eres != selected_campp:
        raise SuccessorFailure("wake content-selected track differs across backbones")
    selected = selected_eres
    other = 1 - selected
    eres_wake = np.asarray(eres["tracks_to_wake_tracks"], dtype=np.float64)
    campp_wake = np.asarray(campp["tracks_to_wake_tracks"], dtype=np.float64)
    target = np.minimum(eres_wake[..., selected], campp_wake[..., selected])
    interferer = np.minimum(eres_wake[..., other], campp_wake[..., other])
    wake_margin = float(
        min(
            float(np.asarray(eres["wake_content_margin"]).item()),
            float(np.asarray(campp["wake_content_margin"]).item()),
        )
    )
    wake_track_similarity = min(
        float(np.dot(
            np.asarray(eres["raw_to_wake_tracks"], dtype=np.float64),
            np.asarray(eres["raw_to_wake_tracks"], dtype=np.float64),
        ) ** 0.5),
        float(np.dot(
            np.asarray(campp["raw_to_wake_tracks"], dtype=np.float64),
            np.asarray(campp["raw_to_wake_tracks"], dtype=np.float64),
        ) ** 0.5),
    )
    # Cross-track similarity is unavailable in old score shards.  The content
    # margin is therefore the primary availability gate; the bounded norm
    # proxy prevents a silent zero-vector prototype.
    interferer_available = bool(wake_margin >= 0.12 and wake_track_similarity > 1e-6)
    beta = float(cfg["v50"]["beta"])
    margin = target - beta * interferer if interferer_available else target.copy()
    whole = np.minimum(
        np.asarray(eres["tracks_to_raw"], dtype=np.float64),
        np.asarray(campp["tracks_to_raw"], dtype=np.float64),
    )
    bank = np.minimum(eres_wake.max(axis=-1), campp_wake.max(axis=-1))
    best_by_window = margin.max(axis=1)
    track_gap = np.abs(margin[:, 0] - margin[:, 1])
    flat_target = np.sort(target.reshape(-1))[::-1]
    dp = three_state_dp(margin, cfg)
    if not permutation_dp_check(margin, cfg):
        raise SuccessorFailure("three-state DP permutation invariance failed")
    global_tracker = four_state_global_tracker(margin, cfg)
    if not global_tracker_permutation_check(margin, cfg):
        raise SuccessorFailure("four-state global tracker permutation invariance failed")
    wake_content = np.minimum(
        np.asarray(eres["wake_content_similarity"], dtype=np.float64),
        np.asarray(campp["wake_content_similarity"], dtype=np.float64),
    )
    wake_stability = np.minimum(
        np.asarray(eres["raw_to_wake_tracks"], dtype=np.float64),
        np.asarray(campp["raw_to_wake_tracks"], dtype=np.float64),
    )
    wake_order = sorted(
        range(2),
        key=lambda track: (-float(wake_content[track]), -float(wake_stability[track]), track),
    )
    enrollment_bank_size = 2 if abs(float(wake_content[0] - wake_content[1])) < 0.12 else 1
    activity = np.minimum(
        np.asarray(eres["activity"], dtype=np.float64), np.asarray(campp["activity"], dtype=np.float64)
    )
    features = {
        "raw_to_raw_min": float(min(np.asarray(eres["raw_to_raw"]).item(), np.asarray(campp["raw_to_raw"]).item())),
        "raw_to_wake_selected_min": float(
            min(np.asarray(eres["raw_to_wake_tracks"])[selected], np.asarray(campp["raw_to_wake_tracks"])[selected])
        ),
        "target_max": float(target.max()),
        "target_top2_mean": float(flat_target[:2].mean()),
        "target_mean": float(target.mean()),
        "target_min": float(target.min()),
        "target_consecutive_040": float(_longest_true((best_by_window >= 0.4).tolist())),
        "positive_margin_fraction": float((margin > 0.0).mean()),
        "dual_backbone_min": float(target.max()),
        "track_gap_mean": float(track_gap.mean()),
        "track_gap_min": float(track_gap.min()),
        "interferer_available": float(interferer_available),
        "interferer_max": float(interferer.max()) if interferer_available else -1.0,
        "target_minus_beta_interferer_max": float(margin.max()),
        "target_minus_beta_interferer_top2_mean": float(np.sort(margin.reshape(-1))[::-1][:2].mean()),
        "whole_wake_max": float(whole.max()),
        "top2_bank_max": float(bank.max()),
        "wake_content_margin": wake_margin,
        "wake_track0_content_min": float(wake_content[0]),
        "wake_track1_content_min": float(wake_content[1]),
        "wake_best_content_min": float(wake_content[wake_order[0]]),
        "wake_selected_stability_min": float(wake_stability[selected]),
        "wake_other_stability_min": float(wake_stability[other]),
        "wake_leakage_proxy": float(wake_content[other] - wake_content[selected]),
        "enrollment_bank_size": float(enrollment_bank_size),
        "activity_max": float(activity.max()),
        "activity_mean": float(activity.mean()),
        "dp_score": float(dp["score"]),
        "dp_path_margin": float(dp["path_margin"]),
        "dp_target_windows": float(dp["target_windows"]),
        "dp_off_fraction": float(dp["off_fraction"]),
        "dp_switch_count": float(dp["switch_count"]),
        "dp_accepted": float(dp["accepted"]),
        "v53_score": float(global_tracker["score"]),
        "v53_path_margin": float(global_tracker["path_margin"]),
        "v53_target_windows": float(global_tracker["target_windows"]),
        "v53_off_fraction": float(global_tracker["off_fraction"]),
        "v53_unknown_fraction": float(global_tracker["unknown_fraction"]),
        "v53_switch_count": float(global_tracker["switch_count"]),
        "v53_accepted": float(global_tracker["accepted"]),
    }
    if not np.isfinite(np.asarray(list(features.values()), dtype=np.float64)).all():
        raise SuccessorFailure("non-finite acoustic feature")
    detail = {
        "selected_wake_track": selected,
        "interferer_available": interferer_available,
        "target_matrix": target.tolist(),
        "interferer_matrix": interferer.tolist() if interferer_available else None,
        "margin_matrix": margin.tolist(),
        "dp": dp,
        "global_tracker": global_tracker,
        "wake_hypotheses": {
            "ranking": wake_order,
            "content_similarity_min": wake_content.tolist(),
            "timbre_stability_min": wake_stability.tolist(),
            "selected_target_track": selected,
            "interferer_track": other if interferer_available else None,
            "enrollment_bank_size": enrollment_bank_size,
            "leakage_proxy": float(wake_content[other] - wake_content[selected]),
        },
    }
    return features, detail


def _row_from_score_payload(payload: Any, index: int) -> dict[str, np.ndarray]:
    return {
        key: np.asarray(payload[key][index])
        for key in (
            "raw_to_raw",
            "raw_to_wake_tracks",
            "tracks_to_raw",
            "tracks_to_wake_tracks",
            "wake_content_similarity",
            "wake_content_selected_track",
            "wake_content_margin",
            "activity",
            "continuity",
        )
    }


def audit_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    checks: list[tuple[str, str, str]] = [
        (cfg["master_campaign"]["path"], cfg["master_campaign"]["sha256"], "master campaign protocol"),
        (cfg["r1_addendum"]["protocol"], cfg["r1_addendum"]["protocol_sha256"], "R1 addendum protocol"),
        (cfg["r1_addendum"]["runner"], cfg["r1_addendum"]["runner_sha256"], "R1 addendum runner"),
        (cfg["r1_addendum"]["tests"], cfg["r1_addendum"]["tests_sha256"], "R1 addendum tests"),
        (
            cfg["r1_addendum"]["freeze_receipt"],
            cfg["r1_addendum"]["freeze_receipt_sha256"],
            "R1 addendum freeze receipt",
        ),
        (cfg["master_campaign"]["clean_manifest"], cfg["master_campaign"]["clean_manifest_sha256"], "clean manifest"),
        (cfg["external_dev"]["base_protocol"], cfg["external_dev"]["base_protocol_sha256"], "V41e protocol"),
        (cfg["external_dev"]["source_receipt"], cfg["external_dev"]["source_receipt_sha256"], "V41e source receipt"),
        (cfg["external_dev"]["speaker_split"], cfg["external_dev"]["speaker_split_sha256"], "V41e split"),
        (cfg["external_dev"]["manifest"], cfg["external_dev"]["manifest_sha256"], "external dev manifest"),
        (cfg["external_dev"]["wake_manifest"], cfg["external_dev"]["wake_manifest_sha256"], "external dev wakes"),
        (
            cfg["external_dev"]["command_separation_receipt"],
            cfg["external_dev"]["command_separation_receipt_sha256"],
            "external dev command separation",
        ),
        (cfg["external_dev"]["eres_command_receipt"], cfg["external_dev"]["eres_command_receipt_sha256"], "external dev ERes scores"),
        (cfg["external_dev"]["campp_command_receipt"], cfg["external_dev"]["campp_command_receipt_sha256"], "external dev CAM++ scores"),
        (cfg["external_dev"]["eres_wake_receipt"], cfg["external_dev"]["eres_wake_receipt_sha256"], "external dev ERes wake"),
        (cfg["external_dev"]["campp_wake_receipt"], cfg["external_dev"]["campp_wake_receipt_sha256"], "external dev CAM++ wake"),
        (
            cfg["historical_external_exclusions"]["v41g_protocol"],
            cfg["historical_external_exclusions"]["v41g_protocol_sha256"],
            "V41g protocol",
        ),
        (
            cfg["historical_external_exclusions"]["v41g_speaker_split"],
            cfg["historical_external_exclusions"]["v41g_speaker_split_sha256"],
            "V41g split",
        ),
    ]
    for dependency, item in cfg["implementation_dependencies"].items():
        checks.append((item["path"], item["sha256"], f"implementation dependency {dependency}"))
    for name in (
        "paired_manifest",
        "neutral_input_manifest",
        "v5_neutral",
        "firered_raw",
        "sensevoice_raw",
        "paraformer_raw",
    ):
        checks.append(
            (
                cfg["dataset_a_inputs"][name],
                cfg["dataset_a_inputs"][f"{name}_sha256"],
                f"Dataset A frozen input {name}",
            )
        )
    for model_name, path_key in (("mossformer", "checkpoint"), ("eres2netv2", "checkpoint"), ("campp", "checkpoint")):
        model = cfg["models"][model_name]
        checks.append((model[path_key], model[f"{path_key}_sha256"], f"{model_name} checkpoint"))
    for model_name in ("sensevoice", "paraformer", "qwen"):
        model = cfg["models"][model_name]
        root_key = "model_dir" if model_name == "qwen" else "model_path"
        checks.append(
            (
                str(resolve(model[root_key]) / model["weight_file"]),
                model["weight_sha256"],
                f"{model_name} weight",
            )
        )
    hashes = {label: require_hash(resolve(path), expected, label) for path, expected, label in checks}
    dev = read_jsonl(resolve(cfg["external_dev"]["manifest"]))
    dev_ids = strict_ids(dev, int(cfg["external_dev"]["rows"]), "external dev")
    dev_speakers = {str(row["enrollment_speaker_id"]) for row in dev}
    if len(dev_speakers) != int(cfg["external_dev"]["speakers"]):
        raise SuccessorFailure("external dev speaker count drift")
    present = sum(bool(row["target_present"]) for row in dev)
    if present != int(cfg["external_dev"]["target_present"]):
        raise SuccessorFailure("external dev target-present count drift")
    old_split = read_json(resolve(cfg["external_dev"]["speaker_split"]))
    v41g_split = read_json(resolve(cfg["historical_external_exclusions"]["v41g_speaker_split"]))
    old_used = set(map(str, old_split["dev_speakers"])) | set(map(str, old_split["test_speakers"]))
    g_used = set(map(str, v41g_split["fresh_test_speakers"]))
    if old_used & g_used:
        raise SuccessorFailure("V41e/V41g speaker exclusion overlap receipt is inconsistent")
    r1_receipt = read_json(resolve(cfg["r1_addendum"]["freeze_receipt"]))
    if r1_receipt.get("status") != "R1_PROTOCOL_RUNNER_TESTS_AND_SIX_CANDIDATES_FROZEN_BEFORE_R1_PREDICTIONS":
        raise SuccessorFailure("R1 freeze receipt is not in the required frozen state")
    for receipt_key, config_key in (("addendum_protocol", "protocol"), ("runner", "runner"), ("tests", "tests")):
        expected = str(cfg["r1_addendum"][f"{config_key}_sha256"]).upper()
        observed = str(r1_receipt[receipt_key]["sha256"]).upper()
        if observed != expected:
            raise SuccessorFailure(f"R1 freeze receipt hash mismatch for {receipt_key}")
    master = master_config()
    candidate_count = sum(len(names) for names in master["candidates"].values())
    if candidate_count != int(cfg["r1_addendum"]["expected_augmented_candidate_count"]):
        raise SuccessorFailure(f"augmented candidate count drift: {candidate_count}")
    protected = master_protected_hashes(master)
    return {
        "input_hashes": hashes,
        "external_dev_rows": len(dev_ids),
        "external_dev_speakers": len(dev_speakers),
        "external_dev_target_present": present,
        "external_dev_target_absent": len(dev) - present,
        "historical_excluded_speakers": len(old_used | g_used),
        "v41e_v41g_speaker_intersection": [],
        "r1_addendum": {
            "status": r1_receipt["status"],
            "freeze_receipt_sha256": hashes["R1 addendum freeze receipt"],
            "augmented_candidate_count": candidate_count,
        },
        "protected_files": protected,
        "dataset_a_evaluation_key_parsed": False,
        "dataset_a_labels_read": False,
    }


def _require_frozen_runner(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    root = output_root(cfg)
    freeze_path = root / cfg["output"]["freeze_receipt"]
    runner_path = root / cfg["output"]["runner_freeze_receipt"]
    if not freeze_path.is_file() or not runner_path.is_file():
        raise SuccessorFailure("run the freeze stage before campaign execution")
    freeze = read_json(freeze_path)
    runner = read_json(runner_path)
    require_hash(CONFIG_PATH, freeze["successor_protocol"]["sha256"], "frozen successor protocol")
    require_hash(RUNNER_PATH, runner["runner"]["sha256"], "frozen successor runner")
    require_hash(TEST_PATH, runner["tests"]["sha256"], "frozen successor tests")
    if freeze.get("r1_addendum") != runner.get("r1_addendum"):
        raise SuccessorFailure("successor freeze receipts disagree on the R1 dependency boundary")
    for name, item in freeze["r1_addendum"].items():
        require_hash(resolve(item["path"]), item["sha256"], f"frozen R1 dependency {name}")
    if freeze.get("implementation_dependencies") != runner.get("implementation_dependencies"):
        raise SuccessorFailure("successor freeze receipts disagree on implementation dependencies")
    for name, item in freeze["implementation_dependencies"].items():
        require_hash(resolve(item["path"]), item["sha256"], f"frozen implementation dependency {name}")
    master_protected_hashes(master_config())
    return freeze, runner


def stage_freeze(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    freeze_path = root / cfg["output"]["freeze_receipt"]
    runner_path = root / cfg["output"]["runner_freeze_receipt"]
    if not TEST_PATH.is_file():
        raise SuccessorFailure(f"tests must exist before runner freeze: {TEST_PATH}")
    with writer_lock(root, "V48_V56_FREEZE_ACTIVE_WRITER.lock", "freeze"):
        audit = audit_inputs(cfg)
        r1_dependency = {
            "protocol": {"path": cfg["r1_addendum"]["protocol"], "sha256": cfg["r1_addendum"]["protocol_sha256"]},
            "runner": {"path": cfg["r1_addendum"]["runner"], "sha256": cfg["r1_addendum"]["runner_sha256"]},
            "tests": {"path": cfg["r1_addendum"]["tests"], "sha256": cfg["r1_addendum"]["tests_sha256"]},
            "freeze_receipt": {
                "path": cfg["r1_addendum"]["freeze_receipt"],
                "sha256": cfg["r1_addendum"]["freeze_receipt_sha256"],
            },
        }
        implementation_dependencies = {
            str(name): {"path": str(item["path"]), "sha256": str(item["sha256"])}
            for name, item in cfg["implementation_dependencies"].items()
        }
        freeze = {
            "schema_version": 1,
            "artifact_type": "V48_V56_SUCCESSOR_FREEZE_RECEIPT",
            "status": "V48_V56_PROTOCOL_FROZEN_BEFORE_NEW_EXTERNAL_TEST_OR_A_PREDICTIONS",
            "created_at": utc_now(),
            "successor_protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "master_protocol": {"path": str(MASTER_CONFIG_PATH), "sha256": sha256_file(MASTER_CONFIG_PATH)},
            "r1_addendum": r1_dependency,
            "implementation_dependencies": implementation_dependencies,
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_joins": 0,
            "audit": audit,
            "git": git_state(),
        }
        write_or_verify_json(
            freeze_path,
            freeze,
            stable_keys=(
                "status",
                "successor_protocol",
                "master_protocol",
                "r1_addendum",
                "implementation_dependencies",
                "audit",
            ),
        )
        runner = {
            "schema_version": 1,
            "artifact_type": "V48_V56_RUNNER_FREEZE_RECEIPT",
            "status": "RUNNER_AND_TESTS_FROZEN_BEFORE_NEW_EXTERNAL_TEST_OR_A_PREDICTIONS",
            "created_at": utc_now(),
            "successor_protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
            "tests": {"path": str(TEST_PATH), "sha256": sha256_file(TEST_PATH)},
            "r1_addendum": r1_dependency,
            "implementation_dependencies": implementation_dependencies,
            "protected_files": master_protected_hashes(master_config()),
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_joins": 0,
            "git": git_state(),
        }
        write_or_verify_json(
            runner_path,
            runner,
            stable_keys=(
                "status",
                "successor_protocol",
                "runner",
                "tests",
                "r1_addendum",
                "implementation_dependencies",
                "protected_files",
            ),
        )
    print(json.dumps({"status": freeze["status"], "protocol_sha256": freeze["successor_protocol"]["sha256"]}))


def select_fresh_speakers(cfg: dict[str, Any]) -> dict[str, Any]:
    base = read_json(resolve(cfg["external_dev"]["base_protocol"]))
    old = read_json(resolve(cfg["external_dev"]["speaker_split"]))
    prior = read_json(resolve(cfg["historical_external_exclusions"]["v41g_speaker_split"]))
    excluded = (
        set(map(str, old["dev_speakers"]))
        | set(map(str, old["test_speakers"]))
        | set(map(str, prior["fresh_test_speakers"]))
    )
    source = base["source"]
    train_root = resolve(source["extract_root"]) / source["audio_relative_root"]
    gender = v41e._speaker_gender(base)
    minimum = int(source["minimum_eligible_files_per_speaker"])
    eligible = {
        path.name
        for path in train_root.glob("S[0-9][0-9][0-9][0-9]")
        if path.is_dir() and path.name in gender and sum(1 for _ in path.glob("*.wav")) >= minimum
    }
    remaining = eligible - excluded
    selection = cfg["fresh_external_test"]
    seed = int(selection["selection_seed"])
    selected: list[str] = []
    selected_gender: dict[str, int] = {}
    for sex in ("M", "F"):
        quota = int(selection["gender_balance"][sex])
        ordered = sorted(
            (speaker for speaker in remaining if gender[speaker] == sex),
            key=lambda speaker: stable_int(seed, sex, speaker),
        )
        if len(ordered) < quota:
            raise SuccessorFailure(f"insufficient unused {sex} AISHELL-1 speakers")
        selected.extend(ordered[:quota])
        selected_gender[sex] = quota
    if len(selected) != int(selection["speakers"]) or set(selected) & excluded:
        raise SuccessorFailure("fresh speaker selection contract failed")
    return {
        "schema_version": 1,
        "artifact_type": "V48_V56_FRESH_SPEAKER_SPLIT",
        "protocol_id": cfg["protocol_id"],
        "selection_seed": seed,
        "selection": selection["selection"],
        "eligible_train_speakers": len(eligible),
        "historical_excluded_speakers": sorted(excluded),
        "historical_excluded_speaker_count": len(excluded),
        "remaining_eligible_speakers": len(remaining),
        "fresh_test_speakers": sorted(selected),
        "fresh_test_gender": selected_gender,
        "intersection_with_historical": [],
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
    }


def _external_runtime_config(cfg: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    base = read_json(resolve(cfg["external_dev"]["base_protocol"]))
    runtime = copy.deepcopy(base)
    fresh = cfg["fresh_external_test"]
    runtime["speaker_split"]["seed"] = int(fresh["materialization_seed"]) - 1
    runtime["speaker_split"]["dev_speakers"] = 0
    runtime["speaker_split"]["test_speakers"] = int(fresh["speakers"])
    runtime["speaker_split"]["dev_force_include"] = []
    runtime["splits"]["calibration"] = {"rows": 0, "conditions": {}}
    runtime["splits"]["virgin_test"] = {
        "rows": int(fresh["rows"]),
        "conditions": dict(fresh["conditions"]),
    }
    runtime["output"] = {
        "root": str(external_root(cfg)),
        "calibration_manifest": "unused_calibration_manifest.jsonl",
        "calibration_wakes": "unused_calibration_wakes.jsonl",
        "virgin_neutral_manifest": str(fresh["neutral_manifest"]),
        "virgin_wakes": str(fresh["wake_manifest"]),
        "virgin_role_key": str(fresh["role_key"]),
        "prepare_receipt": "V48_V56_EXTERNAL_PREPARE_RECEIPT.json",
        "writer_lock": "V48_V56_EXTERNAL_WRITER.lock",
        "experiment_matrix": "experiment_matrix.csv",
    }
    runtime["virgin_test"] = {
        "seed": int(fresh["materialization_seed"]),
        "speakers": list(map(str, split["fresh_test_speakers"])),
        "rows": int(fresh["rows"]),
        "conditions": dict(fresh["conditions"]),
        "wake_files_per_speaker": int(runtime["materialization"]["wake_files_per_speaker"]),
        "sir_db_cycle": runtime["materialization"]["sir_db_cycle"],
        "overlap_fraction_cycle": runtime["materialization"]["overlap_fraction_cycle"],
        "source_file_reuse_max": int(runtime["materialization"]["source_file_reuse_max"]),
    }
    return runtime


def stage_prepare_external(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    root = external_root(cfg)
    receipt_path = root / "V48_V56_EXTERNAL_PREPARE_RECEIPT.json"
    runtime_path = root / "external_runtime_v41e.json"
    split_path = root / cfg["fresh_external_test"]["speaker_split_file"]
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(runtime_path, receipt["runtime_protocol"]["sha256"], "external runtime protocol")
        require_hash(split_path, receipt["speaker_split"]["sha256"], "fresh speaker split")
        print(json.dumps({"status": receipt["status"], "rows": receipt["fresh_test"]["rows"]}))
        return
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root, "V48_V56_PREPARE_EXTERNAL_ACTIVE_WRITER.lock", "prepare-external"):
        split = select_fresh_speakers(cfg)
        runtime = _external_runtime_config(cfg, split)
        selected = list(map(str, split["fresh_test_speakers"]))
        pool = v41e._source_pool(runtime, selected)
        neutral, roles, wakes, provenance = v41e._materialize_with_pool(runtime, selected, pool, "virgin_test", root)
        expected = int(cfg["fresh_external_test"]["rows"])
        if len(neutral) != expected or len(roles) != expected:
            raise SuccessorFailure("fresh external materialization row-count drift")
        strict_ids(neutral, expected, "fresh external neutral")
        if [str(row["row_id"]) for row in neutral] != [str(row["row_id"]) for row in roles]:
            raise SuccessorFailure("fresh neutral/role order mismatch")
        forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
        hits = forbidden_hits(neutral, forbidden)
        if hits:
            raise SuccessorFailure(f"fresh neutral manifest contains forbidden fields: {hits}")
        neutral_path = root / cfg["fresh_external_test"]["neutral_manifest"]
        wake_path = root / cfg["fresh_external_test"]["wake_manifest"]
        role_path = root / cfg["fresh_external_test"]["role_key"]
        write_json_new(split_path, split)
        write_jsonl_new(neutral_path, neutral)
        write_jsonl_new(wake_path, wakes)
        write_jsonl_new(role_path, roles)
        compatibility_split = {
            "schema_version": 1,
            "artifact_type": "V41E_SPEAKER_SPLIT_COMPATIBILITY_FOR_V48_V56",
            "protocol_id": runtime["protocol_id"],
            "seed": int(runtime["speaker_split"]["seed"]),
            "dev_speakers": [],
            "test_speakers": selected,
            "speaker_intersection": [],
        }
        compatibility_path = root / "source/V41E_SPEAKER_SPLIT.json"
        write_json_new(compatibility_path, compatibility_split)
        write_json_new(runtime_path, runtime)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_EXTERNAL_PREPARE_RECEIPT",
            "status": "FRESH_EXTERNAL_TEST_MATERIALIZED_SPEAKER_AND_FILE_DISJOINT",
            "created_at": utc_now(),
            "speaker_split": {"path": str(split_path), "sha256": sha256_file(split_path), **split},
            "runtime_protocol": {"path": str(runtime_path), "sha256": sha256_file(runtime_path)},
            "compatibility_split": {"path": str(compatibility_path), "sha256": sha256_file(compatibility_path)},
            "fresh_test": {
                "rows": len(neutral),
                "role_rows": len(roles),
                "wakes": len(wakes),
                "neutral_forbidden_field_hits": hits,
                **provenance,
            },
            "artifacts": {
                "neutral_manifest": {"path": str(neutral_path), "sha256": sha256_file(neutral_path)},
                "wake_manifest": {"path": str(wake_path), "sha256": sha256_file(wake_path)},
                "role_key": {"path": str(role_path), "sha256": sha256_file(role_path)},
            },
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "protected_files": master_protected_hashes(master_config()),
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "rows": len(neutral), "speakers": len(selected)}))


def stage_external_acoustic(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    root = external_root(cfg)
    prepare_path = root / "V48_V56_EXTERNAL_PREPARE_RECEIPT.json"
    if not prepare_path.is_file():
        raise SuccessorFailure("prepare the fresh external test first")
    runtime_path = root / "external_runtime_v41e.json"
    prepare = read_json(prepare_path)
    require_hash(runtime_path, prepare["runtime_protocol"]["sha256"], "external runtime protocol")
    v41e.run_split(runtime_path, "virgin_test")
    receipts = [
        root / "virgin_test/wake/SEPARATION_RECEIPT.json",
        root / "virgin_test/wake/RECONSTRUCTION_RECEIPT.json",
        root / "virgin_test/wake/WAKE_TRACK_ASR_RECEIPT.json",
        root / "virgin_test/wake/ERES_WAKE_EMBEDDING_RECEIPT.json",
        root / "virgin_test/wake/CAMPP_WAKE_EMBEDDING_RECEIPT.json",
        root / "virgin_test/command/SEPARATION_RECEIPT.json",
        root / "virgin_test/command/ERES_COMMAND_SCORE_RECEIPT.json",
        root / "virgin_test/command/CAMPP_COMMAND_SCORE_RECEIPT.json",
    ]
    missing = [str(path) for path in receipts if not path.is_file()]
    if missing:
        raise SuccessorFailure(f"fresh external acoustic stage incomplete: {missing}")
    summary = {
        "status": "FRESH_EXTERNAL_ACOUSTIC_ASSETS_COMPLETE",
        "receipts": {path.name + "@" + path.parent.name: sha256_file(path) for path in receipts},
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "protected_files": master_protected_hashes(master_config()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _build_a_neutral_rows(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inputs = cfg["dataset_a_inputs"]
    paired = read_jsonl(resolve(inputs["paired_manifest"]))
    neutral = read_jsonl(resolve(inputs["neutral_input_manifest"]))
    expected = int(cfg["master_campaign"]["expected_a_rows"])
    if len(paired) != expected or len(neutral) != expected:
        raise SuccessorFailure("Dataset A neutral input row count drift")
    paired_ids = strict_ids(paired, expected, "Dataset A paired manifest")
    paired_root = resolve(inputs["paired_manifest"]).parent
    neutral_root = resolve(inputs["neutral_input_audio_root"])
    rows: list[dict[str, Any]] = []
    wakes: dict[str, dict[str, Any]] = {}
    for row_id, pair, source in zip(paired_ids, paired, neutral, strict=True):
        wake = (paired_root / str(pair["wake_audio_path"])).resolve()
        command = (paired_root / str(pair["command_audio_path"])).resolve()
        source_wake = (neutral_root / str(source["唤醒音频"])).resolve()
        source_command = (neutral_root / str(source["识别音频"])).resolve()
        wake_hash = require_hash(wake, str(pair["wake_sha256"]), f"A wake {row_id}")
        command_hash = require_hash(command, str(pair["command_sha256"]), f"A command {row_id}")
        if sha256_file(source_wake) != wake_hash or sha256_file(source_command) != command_hash:
            raise SuccessorFailure(f"Dataset A neutral audio-pair mismatch: {row_id}")
        wake_text = str(source["唤醒文本"])
        wake_key = "v48_wake_" + hashlib.sha256(
            f"{wake_hash}\0{wake_text}".encode("utf-8")
        ).hexdigest()[:24]
        row = {
            "row_id": row_id,
            "wake_id": wake_key,
            "wake_audio": str(wake),
            "wake_audio_sha256": wake_hash,
            "wake_text": wake_text,
            "command_audio": str(command),
            "command_audio_sha256": command_hash,
        }
        rows.append(row)
        prior = wakes.get(wake_key)
        wake_row = {key: row[key] for key in ("wake_id", "wake_audio", "wake_audio_sha256", "wake_text")}
        if prior is not None and prior != wake_row:
            raise SuccessorFailure(f"wake-key collision: {wake_key}")
        wakes[wake_key] = wake_row
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits([*rows, *wakes.values()], forbidden)
    if hits:
        raise SuccessorFailure(f"Dataset A neutral acoustic manifest contains forbidden fields: {hits}")
    return rows, sorted(wakes.values(), key=lambda row: str(row["wake_id"]))


def _a_runtime_config(cfg: dict[str, Any]) -> dict[str, Any]:
    base = read_json(ROOT / "configs/v41c_frozen_tracker_a_shadow.json")
    runtime = copy.deepcopy(base)
    runtime["protocol_id"] = cfg["protocol_id"] + "-A-acoustic-runtime"
    runtime["inputs"]["expected_rows"] = int(cfg["master_campaign"]["expected_a_rows"])
    runtime["inputs"]["expected_v5_rejected_rows"] = int(cfg["master_campaign"]["expected_a_rows"])
    runtime["inputs"]["v30_command_separation_root"] = str(a_root(cfg) / "command/separation_shards")
    runtime["inputs"]["v30_command_separation_receipt"] = str(a_root(cfg) / "command/SEPARATION_RECEIPT.json")
    runtime["inputs"]["v30_command_separation_receipt_sha256"] = "RUNTIME_RECEIPT_CREATED_AFTER_CONFIG"
    runtime["output"]["root"] = str(a_root(cfg))
    runtime["models"]["clearvoice_runtime"] = cfg["models"]["mossformer"]["runtime"]
    runtime["models"]["mossformer_checkpoint"] = cfg["models"]["mossformer"]["checkpoint"]
    runtime["models"]["mossformer_checkpoint_sha256"] = cfg["models"]["mossformer"]["checkpoint_sha256"]
    runtime["models"]["separation_batch_size"] = int(cfg["models"]["mossformer"]["preferred_batch_size"])
    runtime["models"]["eres_model"] = cfg["models"]["eres2netv2"]["model_id"]
    runtime["models"]["eres_checkpoint"] = cfg["models"]["eres2netv2"]["checkpoint"]
    runtime["models"]["eres_checkpoint_sha256"] = cfg["models"]["eres2netv2"]["checkpoint_sha256"]
    runtime["models"]["eres_batch_size"] = int(cfg["models"]["eres2netv2"]["batch_size"])
    runtime["models"]["campp_model"] = cfg["models"]["campp"]["model_id"]
    runtime["models"]["campp_checkpoint"] = cfg["models"]["campp"]["checkpoint"]
    runtime["models"]["campp_checkpoint_sha256"] = cfg["models"]["campp"]["checkpoint_sha256"]
    runtime["models"]["campp_batch_size"] = int(cfg["models"]["campp"]["batch_size"])
    runtime["models"]["firered_code_root"] = cfg["models"]["firered"]["code_root"]
    runtime["models"]["firered_code_commit"] = cfg["models"]["firered"]["code_commit"]
    runtime["models"]["firered_model_root"] = cfg["models"]["firered"]["model_root"]
    runtime["models"]["firered_model_commit"] = cfg["models"]["firered"]["model_commit"]
    runtime["models"]["firered_smoke_wav"] = cfg["models"]["firered"]["smoke_wav"]
    runtime["models"]["firered_preferred_batch_size"] = int(cfg["models"]["firered"]["preferred_batch_size"])
    runtime["models"]["firered_fallback_batch_sizes"] = list(cfg["models"]["firered"]["fallback_batch_sizes"])
    runtime["models"]["firered_decode"] = dict(cfg["models"]["firered"]["decode"])
    runtime["audio"] = dict(cfg["audio"])
    runtime["protected_files"] = dict(cfg["protected_files"])
    return runtime


def stage_prepare_a_acoustic(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    root = a_root(cfg)
    receipt_path = root / "V48_V56_A_ACOUSTIC_PREPARE_RECEIPT.json"
    runtime_path = root / "a_acoustic_runtime.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(runtime_path, receipt["runtime_protocol"]["sha256"], "A acoustic runtime")
        print(json.dumps({"status": receipt["status"], "rows": receipt["rows"]}))
        return
    with writer_lock(root, "V48_V56_PREPARE_A_ACTIVE_WRITER.lock", "prepare-a-acoustic"):
        rows, wakes = _build_a_neutral_rows(cfg)
        manifest_path = root / "a_rejected_neutral_manifest.jsonl"
        wakes_path = root / "a_rejected_wakes.jsonl"
        write_jsonl_new(manifest_path, rows)
        write_jsonl_new(wakes_path, wakes)
        runtime = _a_runtime_config(cfg)
        write_json_new(runtime_path, runtime)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_A_ACOUSTIC_PREPARE_RECEIPT",
            "status": "FULL_A_NEUTRAL_ACOUSTIC_MANIFEST_PREPARED_WITHOUT_LABELS",
            "created_at": utc_now(),
            "rows": len(rows),
            "unique_wakes": len(wakes),
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "wake_manifest": {"path": str(wakes_path), "sha256": sha256_file(wakes_path)},
            "runtime_protocol": {"path": str(runtime_path), "sha256": sha256_file(runtime_path)},
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            "dataset_a_evaluation_key_parsed": False,
            "forbidden_field_hits": [],
            "protected_files": master_protected_hashes(master_config()),
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "rows": len(rows), "unique_wakes": len(wakes)}))


@contextmanager
def _v41c_runtime_context(runtime: dict[str, Any]) -> Iterator[None]:
    old_loader = v41c.load_protocol
    old_separation = v41c._v30_separation_rows

    def separation_rows(_: dict[str, Any], *, verify_shards: bool) -> tuple[list[str], list[Path]]:
        paths = sorted((Path(runtime["output"]["root"]) / "command/separation_shards").glob("*.npz"))
        identifiers: list[str] = []
        for path in paths:
            with np.load(path, allow_pickle=False) as payload:
                identifiers.extend(payload["row_ids"].astype(str).tolist())
        if verify_shards:
            expected = [str(row["row_id"]) for row in read_jsonl(Path(runtime["output"]["root"]) / "a_rejected_neutral_manifest.jsonl")]
            if identifiers != expected:
                raise SuccessorFailure("A command separation coverage drift")
        return identifiers, paths

    v41c.load_protocol = lambda _path: runtime
    v41c._v30_separation_rows = separation_rows
    try:
        yield
    finally:
        v41c.load_protocol = old_loader
        v41c._v30_separation_rows = old_separation


def _separate_a_commands(cfg: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    root = a_root(cfg)
    stage = root / "command"
    receipt_path = stage / "SEPARATION_RECEIPT.json"
    if receipt_path.is_file():
        return read_json(receipt_path)
    rows = read_jsonl(root / "a_rejected_neutral_manifest.jsonl")
    audio_cfg = cfg["audio"]
    sample_rate = int(audio_cfg["sample_rate_hz"])
    canonical_samples = int(round(float(audio_cfg["canonical_seconds"]) * sample_rate))
    chunk_samples = int(audio_cfg["chunk_samples"])
    starts = list(map(int, audio_cfg["chunk_start_samples"]))
    shard_rows = int(audio_cfg["shard_rows"])
    shard_dir = stage / "separation_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    import psutil
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    if not torch.cuda.is_available():
        raise SuccessorFailure("A command separation requires CUDA")
    usage: Counter[int] = Counter()
    started = time.perf_counter()
    with writer_lock(root, "V48_V56_A_COMMAND_SEPARATION.lock", "a-command-separation"):
        wrapper, model = load_separator_model(resolve(cfg["models"]["mossformer"]["runtime"]))
        torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(rows), shard_rows):
            end = min(offset + shard_rows, len(rows))
            path = shard_dir / f"{offset:05d}_{end - 1:05d}.npz"
            ids = [str(row["row_id"]) for row in rows[offset:end]]
            if path.is_file():
                with np.load(path, allow_pickle=False) as prior:
                    if prior["row_ids"].astype(str).tolist() != ids:
                        raise SuccessorFailure(f"A command separation shard drift: {path}")
                continue
            audio = np.stack(
                [v41b.load_audio(Path(str(row["command_audio"])), sample_rate, canonical_samples) for row in rows[offset:end]]
            ).astype(np.float32)
            chunks = np.stack([wave[start : start + chunk_samples] for wave in audio for start in starts]).astype(np.float32)
            tracks, used = v41b._separator_batches(model, chunks, int(cfg["models"]["mossformer"]["preferred_batch_size"]))
            usage.update(used)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
            with temporary.open("xb") as handle:
                np.savez_compressed(
                    handle,
                    row_ids=np.asarray(ids),
                    starts=np.asarray(starts, dtype=np.int32),
                    tracks=tracks.reshape(len(ids), len(starts), 2, chunk_samples).astype(np.float32),
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            print(f"V48-V56 A command separation {end}/{len(rows)}", flush=True)
        del model, wrapper
        gc.collect()
        torch.cuda.empty_cache()
        paths = sorted(shard_dir.glob("*.npz"))
        covered: list[str] = []
        for path in paths:
            with np.load(path, allow_pickle=False) as payload:
                covered.extend(payload["row_ids"].astype(str).tolist())
        if covered != [str(row["row_id"]) for row in rows]:
            raise SuccessorFailure("A command separation final coverage mismatch")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_A_COMMAND_SEPARATION_RECEIPT",
            "status": "COMPLETE",
            "created_at": utc_now(),
            "rows": len(rows),
            "windows_per_row": len(starts),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
            "microbatches": {str(key): value for key, value in sorted(usage.items())},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        runtime["inputs"]["v30_command_separation_receipt_sha256"] = sha256_file(receipt_path)
        return receipt


def stage_a_acoustic(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    root = a_root(cfg)
    prepare_path = root / "V48_V56_A_ACOUSTIC_PREPARE_RECEIPT.json"
    if not prepare_path.is_file():
        raise SuccessorFailure("prepare the full Dataset A acoustic manifest first")
    runtime_path = root / "a_acoustic_runtime.json"
    runtime = read_json(runtime_path)
    with _v41c_runtime_context(runtime):
        v41c.wake_separate(runtime_path)
        v41c.wake_reconstruct(runtime_path)
        v41c.wake_asr(runtime_path)
        v41c.score_wakes(runtime_path, "eres")
        v41c.score_wakes(runtime_path, "campp")
        separation = _separate_a_commands(cfg, runtime)
        runtime["inputs"]["v30_command_separation_receipt_sha256"] = sha256_file(root / "command/SEPARATION_RECEIPT.json")
        v41c.score_commands(runtime_path, "eres")
        v41c.score_commands(runtime_path, "campp")
    receipts = [
        root / "wake/SEPARATION_RECEIPT.json",
        root / "wake/RECONSTRUCTION_RECEIPT.json",
        root / "wake/WAKE_TRACK_ASR_RECEIPT.json",
        root / "wake/ERES_WAKE_EMBEDDING_RECEIPT.json",
        root / "wake/CAMPP_WAKE_EMBEDDING_RECEIPT.json",
        root / "command/SEPARATION_RECEIPT.json",
        root / "command/ERES_COMMAND_SCORE_RECEIPT.json",
        root / "command/CAMPP_COMMAND_SCORE_RECEIPT.json",
    ]
    missing = [str(path) for path in receipts if not path.is_file()]
    if missing:
        raise SuccessorFailure(f"Dataset A acoustic stage incomplete: {missing}")
    print(
        json.dumps(
            {
                "status": "FULL_A_ACOUSTIC_ASSETS_COMPLETE_WITHOUT_LABELS",
                "rows": separation["rows"],
                "receipts": {path.name + "@" + path.parent.name: sha256_file(path) for path in receipts},
                "dataset_a_audio_access": 1,
                "dataset_a_label_access": 0,
                "protected_files": master_protected_hashes(master_config()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _split_artifacts(cfg: dict[str, Any], split: str) -> dict[str, Path]:
    if split == "dev":
        base = resolve(cfg["external_dev"]["manifest"]).parent
        return {
            "manifest": resolve(cfg["external_dev"]["manifest"]),
            "command": base / "calibration/command",
            "output": external_root(cfg) / "dev",
        }
    if split == "fresh_test":
        base = external_root(cfg)
        return {
            "manifest": base / cfg["fresh_external_test"]["neutral_manifest"],
            "command": base / "virgin_test/command",
            "output": base / "fresh_test",
        }
    if split == "a":
        base = a_root(cfg)
        return {
            "manifest": base / "a_rejected_neutral_manifest.jsonl",
            "command": base / "command",
            "output": base / "derived",
        }
    raise ValueError(split)


def _audio_qa(audio: np.ndarray, sample_rate: int, expected_samples: int) -> dict[str, Any]:
    value = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(value))) if value.size else 0.0
    rms = float(np.sqrt(np.mean(value * value) + 1e-12)) if value.size else 0.0
    return {
        "sample_rate_hz": int(sample_rate),
        "samples": int(value.size),
        "duration_s": float(value.size / max(1, sample_rate)),
        "track_alignment": bool(value.size == int(expected_samples)),
        "peak": peak,
        "rms": rms,
        "clipped_samples": int(np.sum(np.abs(value) >= 0.9999)),
        "empty_track": bool(rms < 1e-5),
        "finite": bool(np.isfinite(value).all()),
    }


def _write_wav_once(path: Path, audio: np.ndarray, sample_rate: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        info = sf.info(path)
        if int(info.samplerate) != int(sample_rate) or int(info.frames) != int(audio.size):
            raise SuccessorFailure(f"existing reconstructed track drift: {path}")
        prior, prior_rate = sf.read(path, dtype="float32", always_2d=False)
        if int(prior_rate) != int(sample_rate) or np.asarray(prior).shape != np.asarray(audio).shape:
            raise SuccessorFailure(f"existing reconstructed track shape drift: {path}")
        if not np.allclose(np.asarray(prior, dtype=np.float32), np.asarray(audio, dtype=np.float32), rtol=0.0, atol=2.0 / 32768.0):
            raise SuccessorFailure(f"existing reconstructed track content drift: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial.wav")
    sf.write(temporary, audio, sample_rate, subtype="PCM_16")
    os.replace(temporary, path)
    return sha256_file(path)


def materialize_features_and_tracks(cfg: dict[str, Any], split: str) -> dict[str, Any]:
    artifacts = _split_artifacts(cfg, split)
    output = artifacts["output"]
    receipt_path = output / "FEATURE_AND_TRACK_RECEIPT.json"
    feature_path = output / "online_features_sealed.jsonl"
    track_path = output / "target_tracks_sealed.jsonl"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(feature_path, receipt["features"]["sha256"], f"{split} features")
        require_hash(track_path, receipt["tracks"]["sha256"], f"{split} tracks")
        return receipt
    rows = read_jsonl(artifacts["manifest"])
    expected = int(cfg["fresh_external_test"]["rows"]) if split != "a" else int(cfg["master_campaign"]["expected_a_rows"])
    identifiers = strict_ids(rows, expected, f"{split} feature manifest")
    row_by_id = dict(zip(identifiers, rows, strict=True))
    command = artifacts["command"]
    eres_paths = sorted((command / "eres_score_shards").glob("*.npz"))
    campp_paths = sorted((command / "campp_score_shards").glob("*.npz"))
    separation_paths = sorted((command / "separation_shards").glob("*.npz"))
    if not eres_paths or [p.name for p in eres_paths] != [p.name for p in campp_paths] or [p.name for p in eres_paths] != [p.name for p in separation_paths]:
        raise SuccessorFailure(f"{split} acoustic shard names/coverage differ")
    feature_rows: list[dict[str, Any]] = []
    track_rows: list[dict[str, Any]] = []
    sample_rate = int(cfg["audio"]["sample_rate_hz"])
    output_samples = int(round(float(cfg["audio"]["canonical_seconds"]) * sample_rate))
    peak_limit = float(cfg["audio"]["peak_limit"])
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output, "FEATURE_TRACK_ACTIVE_WRITER.lock", f"features-tracks-{split}"):
        for eres_path, campp_path, separation_path in zip(eres_paths, campp_paths, separation_paths, strict=True):
            with (
                np.load(eres_path, allow_pickle=False) as eres,
                np.load(campp_path, allow_pickle=False) as campp,
                np.load(separation_path, allow_pickle=False) as separation,
            ):
                ids = eres["ids"].astype(str)
                if ids.tolist() != campp["ids"].astype(str).tolist():
                    raise SuccessorFailure(f"{split} score ID mismatch: {eres_path.name}")
                separation_key = "row_ids" if "row_ids" in separation.files else "ids"
                if ids.tolist() != separation[separation_key].astype(str).tolist():
                    raise SuccessorFailure(f"{split} score/separation ID mismatch: {eres_path.name}")
                starts = separation["starts"].astype(int).tolist()
                tracks = separation["tracks"].astype(np.float32)
                for index, row_id in enumerate(ids.tolist()):
                    if row_id not in row_by_id:
                        raise SuccessorFailure(f"{split} score ID absent from manifest: {row_id}")
                    feature, detail = acoustic_feature_row(
                        _row_from_score_payload(eres, index), _row_from_score_payload(campp, index), cfg
                    )
                    dp = detail["dp"]
                    global_tracker = detail["global_tracker"]
                    top1_states = list(map(int, global_tracker["reconstruction_target_path"]))
                    top2_states = list(map(int, global_tracker["reconstruction_second_target_path"]))
                    top1_audio = overlap_add_path(tracks[index], starts, top1_states, output_samples, peak_limit)
                    top2_audio = overlap_add_path(tracks[index], starts, top2_states, output_samples, peak_limit)
                    top1_file = output / "target_tracks/top1" / f"{row_id}.wav"
                    top2_file = output / "target_tracks/top2" / f"{row_id}.wav"
                    top1_hash = _write_wav_once(top1_file, top1_audio, sample_rate)
                    top2_hash = _write_wav_once(top2_file, top2_audio, sample_rate)
                    feature_rows.append(
                        {
                            "row_id": row_id,
                            "features": {key: float(feature[key]) for key in sorted(feature)},
                            "selected_wake_track": int(detail["selected_wake_track"]),
                            "interferer_available": bool(detail["interferer_available"]),
                            "dp": {
                                "path": list(map(int, dp["path"])),
                                "target_path": top1_states,
                                "second_target_path": top2_states,
                                "target_windows": int(dp["target_windows"]),
                                "off_fraction": float(dp["off_fraction"]),
                                "switch_count": int(dp["switch_count"]),
                                "path_margin": float(dp["path_margin"]),
                                "accepted": bool(dp["accepted"]),
                            },
                            "global_tracker": {
                                "path": list(map(int, global_tracker["path"])),
                                "target_path": top1_states,
                                "second_target_path": top2_states,
                                "target_windows": int(global_tracker["target_windows"]),
                                "off_fraction": float(global_tracker["off_fraction"]),
                                "unknown_fraction": float(global_tracker["unknown_fraction"]),
                                "coverage": float(global_tracker["coverage"]),
                                "switch_count": int(global_tracker["switch_count"]),
                                "path_margin": float(global_tracker["path_margin"]),
                                "accepted": bool(global_tracker["accepted"]),
                            },
                            "wake_hypotheses": detail["wake_hypotheses"],
                        }
                    )
                    track_rows.append(
                        {
                            "row_id": row_id,
                            "top1_path": str(top1_file),
                            "top1_sha256": top1_hash,
                            "top1_qa": _audio_qa(top1_audio, sample_rate, output_samples),
                            "top2_path": str(top2_file),
                            "top2_sha256": top2_hash,
                            "top2_qa": _audio_qa(top2_audio, sample_rate, output_samples),
                        }
                    )
            print(f"V48-V56 {split} features/tracks {len(feature_rows)}/{expected}", flush=True)
        if [str(row["row_id"]) for row in feature_rows] != identifiers or [str(row["row_id"]) for row in track_rows] != identifiers:
            raise SuccessorFailure(f"{split} feature/track final order mismatch")
        forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
        hits = forbidden_hits([*feature_rows, *track_rows], forbidden)
        if hits:
            raise SuccessorFailure(f"{split} feature/track forbidden fields: {hits}")
        write_jsonl_new(feature_path, feature_rows)
        write_jsonl_new(track_path, track_rows)
        qa_counts = {
            "top1_empty": sum(bool(row["top1_qa"]["empty_track"]) for row in track_rows),
            "top2_empty": sum(bool(row["top2_qa"]["empty_track"]) for row in track_rows),
            "top1_clipped": sum(int(row["top1_qa"]["clipped_samples"]) > 0 for row in track_rows),
            "top2_clipped": sum(int(row["top2_qa"]["clipped_samples"]) > 0 for row in track_rows),
        }
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_FEATURE_AND_TRACK_RECEIPT",
            "status": "ONLINE_FEATURES_AND_TOP1_TOP2_TRACKS_SEALED",
            "created_at": utc_now(),
            "split": split,
            "rows": len(feature_rows),
            "feature_count": len(feature_rows[0]["features"]),
            "feature_names": sorted(feature_rows[0]["features"]),
            "features": {"path": str(feature_path), "sha256": sha256_file(feature_path)},
            "tracks": {"path": str(track_path), "sha256": sha256_file(track_path)},
            "audio_qa_counts": qa_counts,
            "forbidden_field_hits": hits,
            "runtime_seconds": time.perf_counter() - started,
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_access": 0,
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "protected_files": master_protected_hashes(master_config()),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        return receipt


def stage_features_tracks(args: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    splits = [args.split] if args.split != "all" else ["dev", "fresh_test", "a"]
    result = {split: materialize_features_and_tracks(cfg, split) for split in splits}
    print(
        json.dumps(
            {split: {"status": value["status"], "rows": value["rows"]} for split, value in result.items()},
            ensure_ascii=False,
            indent=2,
        )
    )


def _text_task_inputs(cfg: dict[str, Any], split: str, source: str) -> tuple[list[tuple[str, Path]], Path]:
    artifacts = _split_artifacts(cfg, split)
    rows = read_jsonl(artifacts["manifest"])
    expected = int(cfg["fresh_external_test"]["rows"]) if split != "a" else int(cfg["master_campaign"]["expected_a_rows"])
    identifiers = strict_ids(rows, expected, f"{split} text inputs")
    if source == "firered_raw" or source in {"sensevoice_raw", "paraformer_raw"}:
        if split == "a":
            raise SuccessorFailure(f"Dataset A {source} must reuse its frozen cache")
        paths = [(row_id, Path(str(row["command_audio"]))) for row_id, row in zip(identifiers, rows, strict=True)]
    elif source in {"firered_track_top1", "firered_track_top2"}:
        receipt = materialize_features_and_tracks(cfg, split)
        track_rows = read_jsonl(Path(receipt["tracks"]["path"]))
        if [str(row["row_id"]) for row in track_rows] != identifiers:
            raise SuccessorFailure(f"{split} track text input order mismatch")
        key = "top1_path" if source.endswith("top1") else "top2_path"
        paths = [(row_id, Path(str(row[key]))) for row_id, row in zip(identifiers, track_rows, strict=True)]
    else:
        raise ValueError(source)
    return paths, artifacts["output"] / "text"


def _existing_text_cache(path: Path, receipt_path: Path, expected_ids: Sequence[str]) -> dict[str, Any] | None:
    if not receipt_path.is_file():
        return None
    receipt = read_json(receipt_path)
    require_hash(path, receipt["output"]["sha256"], "sealed text cache")
    rows = read_jsonl(path)
    if [str(row["row_id"]) for row in rows] != list(expected_ids):
        raise SuccessorFailure(f"sealed text cache ID drift: {path}")
    return receipt


def _resume_partial(path: Path, expected_ids: Sequence[str]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = read_jsonl(path)
    ids = [str(row.get("row_id") or "") for row in rows]
    if ids != list(expected_ids[: len(ids)]) or len(set(ids)) != len(ids):
        raise SuccessorFailure(f"partial text cache is not an exact prefix: {path}")
    return rows


def _seal_text_cache(
    *,
    cfg: dict[str, Any],
    split: str,
    source: str,
    output_dir: Path,
    rows: list[dict[str, Any]],
    runtime: dict[str, Any],
    model: dict[str, Any],
) -> dict[str, Any]:
    final_path = output_dir / f"{source}_sealed.jsonl"
    receipt_path = output_dir / f"{source}_seal_receipt.json"
    expected = int(cfg["fresh_external_test"]["rows"]) if split != "a" else int(cfg["master_campaign"]["expected_a_rows"])
    strict_ids(rows, expected, f"{split} {source} cache")
    if any(set(row) != {"row_id", "text", "status", "latency_ms"} for row in rows):
        raise SuccessorFailure(f"{split} {source} cache schema drift")
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits(rows, forbidden)
    if hits:
        raise SuccessorFailure(f"{split} {source} cache forbidden fields: {hits}")
    write_jsonl_new(final_path, rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_TEXT_CACHE_SEAL_RECEIPT",
        "status": "TEXT_CACHE_SEALED_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": utc_now(),
        "split": split,
        "source": source,
        "rows": len(rows),
        "ok_rows": sum(str(row["status"]) == "ok" for row in rows),
        "error_rows": sum(str(row["status"]) != "ok" for row in rows),
        "output": {"path": str(final_path), "sha256": sha256_file(final_path)},
        "runtime": runtime,
        "model": model,
        "forbidden_field_hits": hits,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master_config()),
        "git": git_state(),
    }
    write_json_new(receipt_path, receipt)
    return receipt


def _seal_global_error_text_tasks(
    cfg: dict[str, Any],
    pending: Sequence[tuple[str, str, list[tuple[str, Path]], Path, list[dict[str, Any]]]],
    error: BaseException,
    model: dict[str, Any],
) -> dict[str, Any]:
    """Fail closed at the text-source boundary while preserving row alignment.

    Downstream action guards replace an unavailable non-empty source with the
    fixed raw/V5 fallback.  The empty cache here is therefore an explicit
    error signal, not an experimental rejection decision.
    """

    completed: dict[str, Any] = {}
    error_text = f"{type(error).__name__}:{error}"
    status = f"global_error:{type(error).__name__}"
    for split, source, inputs, output_dir, rows in pending:
        partial = output_dir / f"{source}.partial.jsonl"
        new_rows = [
            {"row_id": row_id, "text": "", "status": status, "latency_ms": 0.0}
            for row_id, _ in inputs[len(rows) :]
        ]
        if new_rows:
            append_jsonl_checkpoint(partial, new_rows)
            rows.extend(new_rows)
        receipt = _seal_text_cache(
            cfg=cfg,
            split=split,
            source=source,
            output_dir=output_dir,
            rows=rows,
            runtime={
                "global_model_error": error_text,
                "runtime_seconds": 0.0,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
                "fallback_policy": "downstream fixed raw/V5 source fallback",
            },
            model=model,
        )
        completed[f"{split}:{source}"] = receipt
    return completed


def _run_firered_tasks(cfg: dict[str, Any], tasks: list[tuple[str, str]]) -> dict[str, Any]:
    pending: list[tuple[str, str, list[tuple[str, Path]], Path, list[dict[str, Any]]]] = []
    completed: dict[str, Any] = {}
    for split, source in tasks:
        inputs, output_dir = _text_task_inputs(cfg, split, source)
        final_path = output_dir / f"{source}_sealed.jsonl"
        receipt_path = output_dir / f"{source}_seal_receipt.json"
        prior = _existing_text_cache(final_path, receipt_path, [row_id for row_id, _ in inputs])
        key = f"{split}:{source}"
        if prior is not None:
            completed[key] = prior
            continue
        partial = output_dir / f"{source}.partial.jsonl"
        rows = _resume_partial(partial, [row_id for row_id, _ in inputs])
        pending.append((split, source, inputs, output_dir, rows))
    if not pending:
        return completed
    model_cfg = cfg["models"]["firered"]
    code_root = resolve(model_cfg["code_root"])
    model_root = resolve(model_cfg["model_root"])
    try:
        import psutil
        import torch
        from src.v30_waketrack_p0l_separated_asr import prepare_firered, transcribe_batch

        prepare_firered(code_root)
        from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

        torch.manual_seed(20260835)
        torch.cuda.manual_seed_all(20260835)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        load_started = time.perf_counter()
        model = FireRedAsr2.from_pretrained("aed", str(model_root), FireRedAsr2Config(**model_cfg["decode"]))
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_started
        smoke = model.transcribe(["v48_v56_warmup"], [str(resolve(model_cfg["smoke_wav"]))])
        if not smoke or str(smoke[0].get("text", "")) != "你好世界":
            raise SuccessorFailure(f"FireRed smoke mismatch: {smoke}")
    except Exception as error:
        return {
            **completed,
            **_seal_global_error_text_tasks(
                cfg,
                pending,
                error,
                {
                    "id": "FireRedASR2-AED",
                    "model_root": str(model_root),
                    "model_commit": model_cfg["model_commit"],
                    "code_commit": model_cfg["code_commit"],
                    "decode": model_cfg["decode"],
                },
            ),
        }
    batch_sizes = list(
        dict.fromkeys([int(model_cfg["preferred_batch_size"]), *map(int, model_cfg["fallback_batch_sizes"])])
    )
    for split, source, inputs, output_dir, rows in pending:
        output_dir.mkdir(parents=True, exist_ok=True)
        partial = output_dir / f"{source}.partial.jsonl"
        started = time.perf_counter()
        latencies: list[float] = [float(row["latency_ms"]) for row in rows]
        usage: Counter[int] = Counter()
        torch.cuda.reset_peak_memory_stats()
        offset = len(rows)
        block = max(batch_sizes) * 8
        while offset < len(inputs):
            current = inputs[offset : offset + block]
            ids = [row_id for row_id, _ in current]
            paths = [str(path) for _, path in current]
            batch_started = time.perf_counter()
            try:
                values, used = transcribe_batch(model, ids, paths, batch_sizes)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - batch_started) * 1000.0 / len(current)
                new_rows = [
                    {"row_id": row_id, "text": str(value.get("text", "")), "status": "ok", "latency_ms": elapsed_ms}
                    for row_id, value in zip(ids, values, strict=True)
                ]
                usage.update(used)
            except Exception as exc:
                new_rows = []
                for row_id, path in current:
                    row_started = time.perf_counter()
                    try:
                        value = model.transcribe([row_id], [str(path)])[0]
                        status = "ok"
                        text = str(value.get("text", ""))
                    except Exception as row_exc:
                        status = f"error:{type(row_exc).__name__}"
                        text = ""
                    new_rows.append(
                        {
                            "row_id": row_id,
                            "text": text,
                            "status": status,
                            "latency_ms": (time.perf_counter() - row_started) * 1000.0,
                        }
                    )
                del exc
            append_jsonl_checkpoint(partial, new_rows)
            rows.extend(new_rows)
            latencies.extend(float(row["latency_ms"]) for row in new_rows)
            offset += len(current)
            print(f"V48-V56 {split} {source} FireRed {offset}/{len(inputs)}", flush=True)
        runtime = {
            "model_load_seconds": load_seconds,
            "runtime_seconds": time.perf_counter() - started,
            "latency_ms_p50": float(np.quantile(latencies, 0.5)),
            "latency_ms_p95": float(np.quantile(latencies, 0.95)),
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "microbatch_histogram": {str(key): value for key, value in sorted(usage.items())},
        }
        receipt = _seal_text_cache(
            cfg=cfg,
            split=split,
            source=source,
            output_dir=output_dir,
            rows=rows,
            runtime=runtime,
            model={
                "id": "FireRedASR2-AED",
                "model_root": str(model_root),
                "model_commit": model_cfg["model_commit"],
                "code_commit": model_cfg["code_commit"],
                "decode": model_cfg["decode"],
            },
        )
        completed[f"{split}:{source}"] = receipt
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return completed


def _run_funasr_task(cfg: dict[str, Any], split: str, source: str) -> dict[str, Any]:
    from .batched_asr import ASRItem, FunASRBatchASR

    inputs, output_dir = _text_task_inputs(cfg, split, source)
    final_path = output_dir / f"{source}_sealed.jsonl"
    receipt_path = output_dir / f"{source}_seal_receipt.json"
    prior = _existing_text_cache(final_path, receipt_path, [row_id for row_id, _ in inputs])
    if prior is not None:
        return prior
    output_dir.mkdir(parents=True, exist_ok=True)
    partial = output_dir / f"{source}.partial.jsonl"
    rows = _resume_partial(partial, [row_id for row_id, _ in inputs])
    model_name = "sensevoice" if source == "sensevoice_raw" else "paraformer"
    model_cfg = cfg["models"][model_name]
    try:
        import psutil
        import torch

        load_started = time.perf_counter()
        backend = FunASRBatchASR(
            model=str(resolve(model_cfg["model_path"])),
            device="cuda",
            language=model_cfg.get("language"),
            use_itn=model_cfg.get("use_itn"),
            batch_input=True,
        )
        load_seconds = time.perf_counter() - load_started
    except Exception as error:
        return _seal_global_error_text_tasks(
            cfg,
            [(split, source, inputs, output_dir, rows)],
            error,
            {
                "id": model_cfg["model_id"],
                "weight_sha256": model_cfg["weight_sha256"],
                "language": model_cfg.get("language"),
                "use_itn": model_cfg.get("use_itn"),
            },
        )[f"{split}:{source}"]
    started = time.perf_counter()
    latencies = [float(row["latency_ms"]) for row in rows]
    batch_rows = int(model_cfg["batch_rows"])
    torch.cuda.reset_peak_memory_stats()
    for offset in range(len(rows), len(inputs), batch_rows):
        current = inputs[offset : offset + batch_rows]
        batch_started = time.perf_counter()
        try:
            values = backend.transcribe_many([ASRItem(item_id=row_id, audio_path=path) for row_id, path in current])
            elapsed_ms = (time.perf_counter() - batch_started) * 1000.0 / len(current)
            new_rows = [
                {"row_id": row_id, "text": str(values[row_id].text), "status": "ok", "latency_ms": elapsed_ms}
                for row_id, _ in current
            ]
        except Exception as exc:
            new_rows = [
                {"row_id": row_id, "text": "", "status": f"error:{type(exc).__name__}", "latency_ms": 0.0}
                for row_id, _ in current
            ]
        append_jsonl_checkpoint(partial, new_rows)
        rows.extend(new_rows)
        latencies.extend(float(row["latency_ms"]) for row in new_rows)
        print(f"V48-V56 {split} {source} {len(rows)}/{len(inputs)}", flush=True)
    runtime = {
        "model_load_seconds": load_seconds,
        "runtime_seconds": time.perf_counter() - started,
        "latency_ms_p50": float(np.quantile(latencies, 0.5)),
        "latency_ms_p95": float(np.quantile(latencies, 0.95)),
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
        "rss_mb": psutil.Process().memory_info().rss / 1048576,
        "batch_rows": batch_rows,
    }
    receipt = _seal_text_cache(
        cfg=cfg,
        split=split,
        source=source,
        output_dir=output_dir,
        rows=rows,
        runtime=runtime,
        model={
            "id": model_cfg["model_id"],
            "weight_sha256": model_cfg["weight_sha256"],
            "language": model_cfg.get("language"),
            "use_itn": model_cfg.get("use_itn"),
        },
    )
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def stage_text_cache(args: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    splits = [args.split] if args.split != "all" else ["dev", "fresh_test", "a"]
    firered_tasks: list[tuple[str, str]] = []
    for split in splits:
        if split != "a":
            firered_tasks.append((split, "firered_raw"))
        firered_tasks.extend([(split, "firered_track_top1"), (split, "firered_track_top2")])
    result = _run_firered_tasks(cfg, firered_tasks)
    for split in splits:
        if split != "a":
            result[f"{split}:sensevoice_raw"] = _run_funasr_task(cfg, split, "sensevoice_raw")
            result[f"{split}:paraformer_raw"] = _run_funasr_task(cfg, split, "paraformer_raw")
    print(json.dumps({key: value["status"] for key, value in result.items()}, ensure_ascii=False, indent=2))


def _cache_text_map(path: Path, expected_ids: Sequence[str], label: str) -> dict[str, str]:
    rows = read_jsonl(path)
    if [str(row.get("row_id") or "") for row in rows] != list(expected_ids):
        raise SuccessorFailure(f"{label} row order mismatch")
    return {str(row["row_id"]): clean_text(row.get("text", "")) for row in rows}


def load_split_bundle(cfg: dict[str, Any], split: str) -> tuple[list[str], dict[str, dict[str, Any]]]:
    artifacts = _split_artifacts(cfg, split)
    manifest = read_jsonl(artifacts["manifest"])
    expected = int(cfg["fresh_external_test"]["rows"]) if split != "a" else int(cfg["master_campaign"]["expected_a_rows"])
    identifiers = strict_ids(manifest, expected, f"{split} bundle manifest")
    feature_receipt = materialize_features_and_tracks(cfg, split)
    feature_rows = read_jsonl(Path(feature_receipt["features"]["path"]))
    if [str(row["row_id"]) for row in feature_rows] != identifiers:
        raise SuccessorFailure(f"{split} bundle feature order mismatch")
    track_rows = read_jsonl(Path(feature_receipt["tracks"]["path"]))
    if [str(row["row_id"]) for row in track_rows] != identifiers:
        raise SuccessorFailure(f"{split} bundle track QA order mismatch")
    if split == "a":
        clean_rows = read_jsonl(resolve(cfg["master_campaign"]["clean_manifest"]))
        if [str(row["row_id"]) for row in clean_rows] != identifiers:
            raise SuccessorFailure("Dataset A clean text order mismatch")
        raw_maps = {
            "firered_raw": {str(row["row_id"]): clean_text(row["candidates"]["firered_raw"]) for row in clean_rows},
            "sensevoice_raw": {str(row["row_id"]): clean_text(row["candidates"]["sensevoice_small"]) for row in clean_rows},
            "paraformer_raw": {str(row["row_id"]): clean_text(row["candidates"]["paraformer_large"]) for row in clean_rows},
            "v5": {str(row["row_id"]): clean_text(row["candidates"]["v5"]) for row in clean_rows},
        }
    else:
        text_root = artifacts["output"] / "text"
        raw_maps = {
            source: _cache_text_map(text_root / f"{source}_sealed.jsonl", identifiers, f"{split} {source}")
            for source in ("firered_raw", "sensevoice_raw", "paraformer_raw")
        }
        raw_maps["v5"] = raw_maps["sensevoice_raw"]
    text_root = artifacts["output"] / "text"
    raw_maps["firered_track_top1"] = _cache_text_map(
        text_root / "firered_track_top1_sealed.jsonl", identifiers, f"{split} FireRed top1"
    )
    raw_maps["firered_track_top2"] = _cache_text_map(
        text_root / "firered_track_top2_sealed.jsonl", identifiers, f"{split} FireRed top2"
    )
    bundle: dict[str, dict[str, Any]] = {}
    for row_id, feature_row, track_row in zip(identifiers, feature_rows, track_rows, strict=True):
        bundle[row_id] = {
            "row_id": row_id,
            "texts": {source: values[row_id] for source, values in raw_maps.items()},
            "acoustic": {key: float(value) for key, value in feature_row["features"].items()},
            "dp": dict(feature_row["dp"]),
            "global_tracker": dict(feature_row["global_tracker"]),
            "wake_hypotheses": dict(feature_row["wake_hypotheses"]),
            "track_qa": {"top1": dict(track_row["top1_qa"]), "top2": dict(track_row["top2_qa"])},
        }
    return identifiers, bundle


def _text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def _all_online_texts(cfg: dict[str, Any], splits: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for split in splits:
        _, bundle = load_split_bundle(cfg, split)
        for row in bundle.values():
            for text in row["texts"].values():
                cleaned = clean_text(text)
                if cleaned:
                    result[_text_key(cleaned)] = cleaned
            unweighted = family_vote(row["texts"], cfg)
            cleaned = clean_text(unweighted["text"])
            if cleaned:
                result[_text_key(cleaned)] = cleaned
    return result


def run_pragmatic_cache(cfg: dict[str, Any], splits: Sequence[str]) -> dict[str, Any]:
    root = output_root(cfg) / "shared_qwen_pragmatics"
    final_path = root / "pragmatic_decisions_sealed.jsonl"
    receipt_path = root / "prediction_seal_receipt.json"
    texts = _all_online_texts(cfg, splits)
    ordered = sorted(texts.items())
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(final_path, receipt["output"]["sha256"], "pragmatic cache")
        rows = read_jsonl(final_path)
        if [str(row["text_key"]) for row in rows] != [key for key, _ in ordered]:
            raise SuccessorFailure("pragmatic cache text universe changed")
        return receipt
    partial_path = root / "pragmatic_decisions.partial.jsonl"
    existing = read_jsonl(partial_path) if partial_path.is_file() else []
    if [str(row.get("text_key") or "") for row in existing] != [key for key, _ in ordered[: len(existing)]]:
        raise SuccessorFailure("pragmatic partial cache is not an exact prefix")
    master = master_config()
    r1_cfg = r1.config()
    model = tokenizer = torch = None
    global_model_error: str | None = None
    batch_size = int(cfg["models"]["qwen"]["batch_size"])
    started = time.perf_counter()
    latencies: list[float] = []
    try:
        model, tokenizer, torch = load_qwen(r1_cfg)
        torch.cuda.reset_peak_memory_stats()
    except Exception as error:
        global_model_error = f"{type(error).__name__}:{error}"
    if global_model_error is not None:
        rows = [
            {
                "text_key": key,
                "speech_act": "unknown",
                "response_obligation": "unknown",
                "grounded_request": "",
                "decision": "keep",
                "valid": False,
                "latency_ms": 0.0,
            }
            for key, _ in ordered[len(existing) :]
        ]
        append_jsonl_checkpoint(partial_path, rows)
        existing.extend(rows)
    else:
        for offset in range(len(existing), len(ordered), batch_size):
            current = ordered[offset : offset + batch_size]
            batch_started = time.perf_counter()
            try:
                raw = r1.generate_pragmatic_batch(r1_cfg, model, tokenizer, torch, [text for _, text in current])
                torch.cuda.synchronize()
                latency = (time.perf_counter() - batch_started) * 1000.0 / len(current)
                rows = []
                for (key, text), value in zip(current, raw, strict=True):
                    parsed = parse_pragmatic_output(value, text)
                    rows.append(
                        {
                            "text_key": key,
                            "speech_act": parsed["speech_act"],
                            "response_obligation": parsed["response_obligation"],
                            "grounded_request": parsed["grounded_request"],
                            "decision": parsed["decision"],
                            "valid": bool(parsed["valid"]),
                            "latency_ms": latency,
                        }
                    )
                    latencies.append(latency)
            except Exception:
                latency = 0.0
                rows = [
                    {
                        "text_key": key,
                        "speech_act": "unknown",
                        "response_obligation": "unknown",
                        "grounded_request": "",
                        "decision": "keep",
                        "valid": False,
                        "latency_ms": latency,
                    }
                    for key, _ in current
                ]
            append_jsonl_checkpoint(partial_path, rows)
            existing.extend(rows)
            print(f"V48-V56 pragmatics {len(existing)}/{len(ordered)}", flush=True)
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits(existing, forbidden)
    if hits:
        raise SuccessorFailure(f"pragmatic cache forbidden fields: {hits}")
    write_jsonl_new(final_path, existing)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_PRAGMATIC_CACHE_SEAL_RECEIPT",
        "status": "PRAGMATIC_DECISIONS_SEALED_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": utc_now(),
        "texts": len(existing),
        "valid": sum(bool(row["valid"]) for row in existing),
        "output": {"path": str(final_path), "sha256": sha256_file(final_path)},
        "runtime_seconds": time.perf_counter() - started,
        "global_model_error": global_model_error,
        "latency_ms_p50": float(np.quantile(latencies, 0.5)) if latencies else 0.0,
        "latency_ms_p95": float(np.quantile(latencies, 0.95)) if latencies else 0.0,
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576 if torch is not None else 0.0,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576 if torch is not None else 0.0,
        "forbidden_field_hits": hits,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master),
        "git": git_state(),
    }
    write_json_new(receipt_path, receipt)
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    if torch is not None:
        torch.cuda.empty_cache()
    return receipt


def pragmatic_map(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    path = output_root(cfg) / "shared_qwen_pragmatics/pragmatic_decisions_sealed.jsonl"
    if not path.is_file():
        raise SuccessorFailure("pragmatic cache has not been sealed")
    return {str(row["text_key"]): row for row in read_jsonl(path)}


def stage_pragmatics(args: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    if args.split != "all":
        raise SuccessorFailure("pragmatic cache must freeze the complete dev/fresh_test/A text universe at once")
    splits = ["dev", "fresh_test", "a"]
    receipt = run_pragmatic_cache(cfg, splits)
    print(json.dumps({"status": receipt["status"], "texts": receipt["texts"]}, ensure_ascii=False))


def compute_family_weights(
    cfg: dict[str, Any], identifiers: Sequence[str], bundle: dict[str, dict[str, Any]], roles: dict[str, dict[str, Any]]
) -> tuple[dict[str, float], dict[str, Any]]:
    family_names = list(map(str, cfg["family_vote"]["priority"]))
    errors = Counter()
    characters = Counter()
    for row_id in identifiers:
        role = roles[row_id]
        if not bool(role["target_present"]):
            continue
        reference = str(role["command_text"])
        representatives = family_representatives(bundle[row_id]["texts"], cfg)
        for family in family_names:
            error, count = cer_counts(reference, representatives[family])
            errors[family] += error
            characters[family] += count
    reliability = {
        family: max(0.0, 1.0 - errors[family] / max(1, characters[family])) for family in family_names
    }
    mean = float(np.mean(list(reliability.values())))
    weights = {family: float(np.clip(reliability[family] / max(mean, 1e-12), 0.25, 2.0)) for family in family_names}
    detail = {
        family: {
            "errors": int(errors[family]),
            "reference_characters": int(characters[family]),
            "cer": float(errors[family] / max(1, characters[family])),
            "reliability": reliability[family],
            "weight": weights[family],
        }
        for family in family_names
    }
    return weights, detail


def _track_is_reliable(row: dict[str, Any], name: str) -> bool:
    qa = row.get("track_qa", {}).get(name, {})
    return bool(
        qa
        and qa.get("finite")
        and qa.get("track_alignment")
        and not qa.get("empty_track")
    )


def action_texts(row: dict[str, Any], cfg: dict[str, Any], weights: dict[str, float]) -> dict[str, str]:
    texts = row["texts"]
    vote = family_vote(texts, cfg, weights)
    v5 = clean_text(texts["v5"])
    raw = clean_text(texts["firered_raw"])
    top1 = clean_text(texts["firered_track_top1"]) if _track_is_reliable(row, "top1") else ""
    top2 = clean_text(texts["firered_track_top2"]) if _track_is_reliable(row, "top2") else ""
    voted = clean_text(vote["text"])
    return {
        "A0_empty": "",
        "A1_firered_raw": raw or v5,
        "A2_firered_track_top1": top1 or raw or v5,
        "A3_v5_or_sensevoice": v5,
        "A4_family_vote": voted or raw or v5,
        "A5_firered_track_top2": top2 or raw or v5,
    }


def action_utility(reference: str, target_present: bool, text: str, penalty: float) -> float:
    if target_present:
        error, characters = cer_counts(reference, text)
        return float(characters - error)
    return 0.0 if not normalize_text(text) else -float(penalty)


def action_utility_matrix(
    identifiers: Sequence[str],
    bundle: dict[str, dict[str, Any]],
    roles: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    weights: dict[str, float],
    actions: Sequence[str],
    penalty: float,
) -> np.ndarray:
    rows: list[list[float]] = []
    for row_id in identifiers:
        role = roles[row_id]
        texts = action_texts(bundle[row_id], cfg, weights)
        rows.append(
            [
                action_utility(str(role["command_text"]), bool(role["target_present"]), texts[action], penalty)
                for action in actions
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _pragmatic_numeric(text: str, decisions: dict[str, dict[str, Any]]) -> dict[str, float]:
    if not text:
        return {"valid": 0.0, "speech": 4.0, "obligation": 3.0, "keep": 0.0}
    row = decisions.get(_text_key(text))
    if row is None or not bool(row.get("valid")):
        return {"valid": 0.0, "speech": 4.0, "obligation": 3.0, "keep": 1.0}
    speech = {"command": 0, "question": 1, "statement": 2, "fragment": 3, "unknown": 4}
    obligation = {"execute": 0, "answer": 1, "none": 2, "unknown": 3}
    return {
        "valid": 1.0,
        "speech": float(speech.get(str(row["speech_act"]), 4)),
        "obligation": float(obligation.get(str(row["response_obligation"]), 3)),
        "keep": float(str(row["decision"]) == "keep"),
    }


def online_numeric_features(
    row: dict[str, Any], cfg: dict[str, Any], weights: dict[str, float], decisions: dict[str, dict[str, Any]]
) -> dict[str, float]:
    features = {f"acoustic__{key}": float(value) for key, value in row["acoustic"].items()}
    texts = row["texts"]
    weighted = family_vote(texts, cfg, weights)
    unweighted = family_vote(texts, cfg)
    features.update(
        {
            "vote__weighted_score": float(weighted["score"]),
            "vote__weighted_margin": float(weighted["margin"]),
            "vote__weighted_support": float(weighted["supporting_families"]),
            "vote__unweighted_score": float(unweighted["score"]),
            "vote__unweighted_margin": float(unweighted["margin"]),
            "vote__unweighted_support": float(unweighted["supporting_families"]),
        }
    )
    raw = clean_text(texts["firered_raw"])
    top1 = clean_text(texts["firered_track_top1"])
    top2 = clean_text(texts["firered_track_top2"])
    for name, left, right in (("raw_top1", raw, top1), ("raw_top2", raw, top2), ("top1_top2", top1, top2)):
        error, count = cer_counts(left, right)
        features[f"relation__{name}_equal"] = float(normalize_text(left) == normalize_text(right) and bool(normalize_text(left)))
        features[f"relation__{name}_edit_rate"] = float(error / max(1, count))
    for source in ("firered_raw", "firered_track_top1", "firered_track_top2", "sensevoice_raw", "paraformer_raw", "v5"):
        for key, value in text_statistics(texts[source]).items():
            features[f"text__{source}__{key}"] = float(value)
    for source, text in (("raw", raw), ("track", top1), ("vote", clean_text(weighted["text"]))):
        for key, value in _pragmatic_numeric(text, decisions).items():
            features[f"pragmatic__{source}__{key}"] = float(value)
    if not np.isfinite(np.asarray(list(features.values()), dtype=np.float64)).all():
        raise SuccessorFailure("non-finite online feature")
    return features


def feature_subset(all_features: dict[str, float], variant: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, value in all_features.items():
        if variant == "v48":
            keep = (
                name.startswith("acoustic__raw_")
                or name.startswith("acoustic__target_")
                or name.startswith("acoustic__whole_")
                or name.startswith("acoustic__top2_bank")
                or name.startswith("vote__")
                or name.startswith("relation__")
                or name.endswith("__length")
                or name.endswith("__nonempty")
            )
        elif variant == "v49_base":
            keep = (
                (name.startswith("acoustic__") and "target_minus" not in name and not name.startswith("acoustic__dp_") and not name.startswith("acoustic__interferer"))
                or name.startswith("vote__")
                or name.startswith("relation__")
            )
        elif variant == "v49_text":
            keep = (
                (name.startswith("acoustic__") and "target_minus" not in name and not name.startswith("acoustic__dp_") and not name.startswith("acoustic__interferer"))
                or name.startswith("vote__")
                or name.startswith("relation__")
                or name.startswith("text__")
                or name.startswith("pragmatic__")
            )
        elif variant == "v50":
            keep = not name.startswith("acoustic__dp_")
        elif variant == "v51":
            keep = True
        else:
            raise ValueError(variant)
        if keep:
            result[name] = float(value)
    return result


def feature_matrix(
    identifiers: Sequence[str],
    bundle: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    weights: dict[str, float],
    decisions: dict[str, dict[str, Any]],
    variant: str,
    names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    rows = [feature_subset(online_numeric_features(bundle[row_id], cfg, weights, decisions), variant) for row_id in identifiers]
    feature_names = sorted(rows[0]) if names is None else list(names)
    if any(sorted(row) != sorted(feature_names) for row in rows):
        raise SuccessorFailure(f"feature schema drift for {variant}")
    matrix = np.asarray([[row[name] for name in feature_names] for row in rows], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise SuccessorFailure(f"non-finite feature matrix for {variant}")
    return matrix, feature_names


def _atomic_npz_new(path: Path, **arrays: Any) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable model: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def fit_ridge_model(path: Path, features: np.ndarray, targets: np.ndarray, names: Sequence[str], actions: Sequence[str], alpha: float) -> str:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    transformed = scaler.fit_transform(features)
    model = Ridge(alpha=float(alpha), fit_intercept=True)
    model.fit(transformed, targets)
    return _atomic_npz_new(
        path,
        model_type=np.asarray(["ridge_multioutput"]),
        feature_names=np.asarray(list(names)),
        actions=np.asarray(list(actions)),
        scaler_mean=scaler.mean_.astype(np.float64),
        scaler_scale=scaler.scale_.astype(np.float64),
        coefficient=np.asarray(model.coef_, dtype=np.float64),
        intercept=np.asarray(model.intercept_, dtype=np.float64),
        alpha=np.asarray([float(alpha)], dtype=np.float64),
    )


def predict_ridge(path: Path, features: np.ndarray, expected_names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as payload:
        names = payload["feature_names"].astype(str).tolist()
        actions = payload["actions"].astype(str).tolist()
        if names != list(expected_names):
            raise SuccessorFailure(f"ridge feature schema mismatch: {path}")
        transformed = (features - payload["scaler_mean"]) / payload["scaler_scale"]
        coefficient = payload["coefficient"]
        intercept = payload["intercept"]
        prediction = transformed @ coefficient.T + intercept
    return np.asarray(prediction, dtype=np.float64), actions


def fit_hgb_model(
    path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    names: Sequence[str],
    actions: Sequence[str],
    spec: dict[str, Any],
) -> str:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable model: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    model = HistGradientBoostingClassifier(
        learning_rate=float(spec["learning_rate"]),
        max_iter=int(spec["max_iter"]),
        max_leaf_nodes=int(spec["max_leaf_nodes"]),
        max_depth=int(spec["max_depth"]),
        min_samples_leaf=int(spec["min_samples_leaf"]),
        l2_regularization=float(spec["l2_regularization"]),
        random_state=int(spec["random_state"]),
        early_stopping=bool(spec["early_stopping"]),
    )
    model.fit(features, labels)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    joblib.dump({"model": model, "feature_names": list(names), "actions": list(actions)}, temporary)
    os.replace(temporary, path)
    return sha256_file(path)


def predict_hgb(path: Path, features: np.ndarray, expected_names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    import joblib

    payload = joblib.load(path)
    if list(payload["feature_names"]) != list(expected_names):
        raise SuccessorFailure(f"HGB feature schema mismatch: {path}")
    labels = np.asarray(payload["model"].predict(features), dtype=np.int64)
    actions = list(map(str, payload["actions"]))
    return labels, actions


def gate_metrics(values: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    accepted = np.asarray(values >= float(threshold), dtype=bool)
    target = np.asarray(labels, dtype=bool)
    tp = int(np.sum(accepted & target))
    fp = int(np.sum(accepted & ~target))
    present = int(target.sum())
    absent = int((~target).sum())
    return {
        "threshold": float(threshold),
        "target_present": present,
        "target_absent": absent,
        "true_accepts": tp,
        "false_accepts": fp,
        "target_recall": tp / max(1, present),
        "fpr": fp / max(1, absent),
        "fpr_cp_upper_95_one_sided": float(v41b._cp_upper(fp, absent)),
    }


def select_gate_threshold(values: np.ndarray, labels: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    candidates = [gate_metrics(values, labels, float(threshold)) for threshold in cfg["v50"]["threshold_grid"]]
    eligible = [row for row in candidates if row["fpr_cp_upper_95_one_sided"] <= 0.01]
    if eligible:
        selected = max(eligible, key=lambda row: (row["target_recall"], row["threshold"]))
        status = "DEV_GATE_FROZEN_FOR_FRESH_TEST"
    else:
        selected = min(candidates, key=lambda row: (row["fpr_cp_upper_95_one_sided"], -row["threshold"]))
        status = "DEV_GATE_NO_GO_CONSERVATIVE_DIAGNOSTIC_ONLY"
    return {"status": status, "selected": selected, "candidates": candidates}


def stage_train_freeze(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    model_root = output_root(cfg) / "models"
    receipt_path = model_root / "V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        for value in receipt["models"].values():
            require_hash(Path(value["path"]), value["sha256"], "frozen successor model")
        print(json.dumps({"status": receipt["status"], "models": len(receipt["models"])}))
        return
    identifiers, bundle = load_split_bundle(cfg, "dev")
    dev_rows = read_jsonl(resolve(cfg["external_dev"]["manifest"]))
    roles = row_map(dev_rows, int(cfg["external_dev"]["rows"]), "external dev roles")
    decisions = pragmatic_map(cfg)
    weights, family_detail = compute_family_weights(cfg, identifiers, bundle, roles)
    labels = np.asarray([bool(roles[row_id]["target_present"]) for row_id in identifiers], dtype=bool)
    models: dict[str, dict[str, Any]] = {}
    feature_schemas: dict[str, list[str]] = {}
    started = time.perf_counter()
    with writer_lock(model_root, "MODEL_FREEZE_ACTIVE_WRITER.lock", "train-freeze"):
        v48_features, v48_names = feature_matrix(identifiers, bundle, cfg, weights, decisions, "v48")
        feature_schemas["v48"] = v48_names
        for candidate, penalty in cfg["v48"]["penalties"].items():
            actions = list(cfg["v48"]["actions"])
            targets = action_utility_matrix(identifiers, bundle, roles, cfg, weights, actions, float(penalty))
            path = model_root / f"{candidate}.npz"
            digest = fit_ridge_model(path, v48_features, targets, v48_names, actions, float(cfg["v48"]["estimator"]["alpha"]))
            models[candidate] = {"path": str(path), "sha256": digest, "type": "ridge", "features": "v48", "actions": actions}
        hgb_spec = cfg["v49"]["estimator"]
        hgb_variants = {
            "V49a_empty_vs_raw": ("v49_base", list(cfg["v49"]["candidates"]["V49a_empty_vs_raw"])),
            "V49b_empty_vs_raw_vs_track": ("v49_base", list(cfg["v49"]["candidates"]["V49b_empty_vs_raw_vs_track"])),
            "V49c_add_text_features": ("v49_text", list(cfg["v49"]["candidates"]["V49c_add_text_features"])),
            "V50c_margin_plus_V49": ("v50", list(cfg["v49"]["candidates"]["V49c_add_text_features"])),
            "V51c_dp_features_to_V49": ("v51", list(cfg["v49"]["candidates"]["V49c_add_text_features"])),
        }
        for candidate, (variant, actions) in hgb_variants.items():
            matrix, names = feature_matrix(identifiers, bundle, cfg, weights, decisions, variant)
            feature_schemas[variant] = names
            utilities = action_utility_matrix(
                identifiers,
                bundle,
                roles,
                cfg,
                weights,
                actions,
                float(cfg["v49"]["oracle_action_utility_penalty"]),
            )
            target = np.argmax(utilities, axis=1).astype(np.int64)
            path = model_root / f"{candidate}.joblib"
            digest = fit_hgb_model(path, matrix, target, names, actions, hgb_spec)
            models[candidate] = {"path": str(path), "sha256": digest, "type": "hgb", "features": variant, "actions": actions}
        v54_actions = ["A1_firered_raw", "A2_firered_track_top1", "A5_firered_track_top2"]
        v54_targets = action_utility_matrix(
            identifiers, bundle, roles, cfg, weights, v54_actions, float(cfg["v54"]["selector"]["utility_penalty"])
        )
        path = model_root / "V54_selector.npz"
        digest = fit_ridge_model(
            path,
            v48_features,
            v54_targets,
            v48_names,
            v54_actions,
            float(cfg["v54"]["selector"]["alpha"]),
        )
        models["V54_selector"] = {"path": str(path), "sha256": digest, "type": "ridge", "features": "v48", "actions": v54_actions}
        acoustic = {row_id: bundle[row_id]["acoustic"] for row_id in identifiers}
        gate_sources = {
            "V50a_target_only": np.asarray([acoustic[row_id]["target_max"] for row_id in identifiers]),
            "V50b_target_minus_interferer": np.asarray([acoustic[row_id]["target_minus_beta_interferer_max"] for row_id in identifiers]),
            "V51a_window_max": np.asarray([acoustic[row_id]["target_max"] for row_id in identifiers]),
            "V52a_whole_wake": np.asarray([acoustic[row_id]["whole_wake_max"] for row_id in identifiers]),
            "V52b_best_wake_track": np.asarray([acoustic[row_id]["target_max"] for row_id in identifiers]),
            "V52c_top2_target_bank": np.asarray([acoustic[row_id]["top2_bank_max"] for row_id in identifiers]),
            "V52d_target_plus_interferer_bank": np.asarray([acoustic[row_id]["target_minus_beta_interferer_max"] for row_id in identifiers]),
        }
        gates = {name: select_gate_threshold(values, labels, cfg) for name, values in gate_sources.items()}
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT",
            "status": "ALL_LEARNED_MODELS_WEIGHTS_AND_GATES_FROZEN_BEFORE_FRESH_TEST_ROLE_KEY_JOIN",
            "created_at": utc_now(),
            "training": {
                "dataset": "V41e AISHELL-1 external dev only",
                "rows": len(identifiers),
                "speakers": len({str(row["enrollment_speaker_id"]) for row in dev_rows}),
                "target_present": int(labels.sum()),
                "target_absent": int((~labels).sum()),
                "dataset_a_label_access": 0,
                "fresh_external_test_role_key_joins": 0,
            },
            "family_weights": weights,
            "family_reliability": family_detail,
            "models": models,
            "feature_schemas": feature_schemas,
            "gates": gates,
            "runtime_seconds": time.perf_counter() - started,
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "protected_files": master_protected_hashes(master_config()),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "models": len(models), "gates": len(gates)}, ensure_ascii=False))


def _selector_request(texts: dict[str, str]) -> tuple[str, dict[str, str]] | None:
    unique: dict[str, tuple[str, str]] = {}
    for candidate_id in ("A1_firered_raw", "A2_firered_track_top1", "A5_firered_track_top2", "A4_family_vote"):
        text = clean_text(texts.get(candidate_id, ""))
        normalized = normalize_text(text)
        if text and normalized not in unique:
            unique[normalized] = (candidate_id, text)
    candidates = {candidate_id: text for candidate_id, text in unique.values()}
    if len(candidates) < 2:
        return None
    key = hashlib.sha256(
        json.dumps(candidates, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest().upper()
    return key, candidates


def _selector_messages(candidates: dict[str, str]) -> list[dict[str, str]]:
    lines = "\n".join(f"{candidate_id}: {text}" for candidate_id, text in candidates.items())
    return [
        {
            "role": "system",
            "content": "你是离线语音识别候选选择器。你只能从给定的非空候选ID中选择一个，不能改写、纠正、补全或输出空文本。只输出严格JSON。",
        },
        {
            "role": "user",
            "content": (
                "这些候选来自同一段已经通过声学归属门的音频。选择最像可靠转写且与其他候选共识最一致的一项。"
                "只输出 {\"candidate_id\":\"给定ID\",\"reason\":\"不超过二十字\"}。\n" + lines
            ),
        },
    ]


def _generate_selector_batch(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, candidates: list[dict[str, str]]
) -> list[str]:
    model_cfg = cfg["models"]["qwen"]
    rendered = [
        tokenizer.apply_chat_template(
            _selector_messages(value), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for value in candidates
    ]
    encoded = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
        str(model_cfg["device"])
    )
    width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(model_cfg["max_new_tokens_selector"]),
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def _parse_selector_output(raw: str, candidates: dict[str, str]) -> tuple[str | None, bool]:
    match = re.search(r"\{.*?\}", str(raw), flags=re.DOTALL)
    if not match:
        return None, False
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, False
    candidate_id = str(value.get("candidate_id") or "") if isinstance(value, dict) else ""
    return (candidate_id, True) if candidate_id in candidates else (None, False)


def run_selector_cache(cfg: dict[str, Any]) -> dict[str, Any]:
    model_receipt_path = output_root(cfg) / "models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json"
    if not model_receipt_path.is_file():
        raise SuccessorFailure("freeze external models before Qwen conflict selection")
    model_receipt = read_json(model_receipt_path)
    weights = {str(key): float(value) for key, value in model_receipt["family_weights"].items()}
    decisions = pragmatic_map(cfg)
    requests: dict[str, dict[str, str]] = {}
    for split in ("dev", "fresh_test", "a"):
        _, bundle = load_split_bundle(cfg, split)
        for row in bundle.values():
            actions = action_texts(row, cfg, weights)
            if not _v55_gate_state(row, model_receipt, decisions, actions)["qwen_eligible"]:
                continue
            request = _selector_request(actions)
            if request is not None:
                requests[request[0]] = request[1]
    ordered = sorted(requests.items())
    root = output_root(cfg) / "shared_qwen_selector"
    final_path = root / "selector_decisions_sealed.jsonl"
    receipt_path = root / "prediction_seal_receipt.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(final_path, receipt["output"]["sha256"], "Qwen selector cache")
        rows = read_jsonl(final_path)
        if [str(row["request_key"]) for row in rows] != [key for key, _ in ordered]:
            raise SuccessorFailure("Qwen selector request universe changed")
        return receipt
    partial = root / "selector_decisions.partial.jsonl"
    existing = read_jsonl(partial) if partial.is_file() else []
    if [str(row.get("request_key") or "") for row in existing] != [key for key, _ in ordered[: len(existing)]]:
        raise SuccessorFailure("Qwen selector partial cache is not an exact prefix")
    master = master_config()
    model = tokenizer = torch = None
    global_model_error: str | None = None
    batch_size = int(cfg["models"]["qwen"]["batch_size"])
    started = time.perf_counter()
    latencies: list[float] = []
    try:
        model, tokenizer, torch = r1.load_qwen(r1.config())
        torch.cuda.reset_peak_memory_stats()
    except Exception as error:
        global_model_error = f"{type(error).__name__}:{error}"
    if global_model_error is not None:
        new_rows = [
            {
                "request_key": key,
                "candidate_id": None,
                "valid": False,
                "candidate_ids": list(candidates),
                "latency_ms": 0.0,
            }
            for key, candidates in ordered[len(existing) :]
        ]
        append_jsonl_checkpoint(partial, new_rows)
        existing.extend(new_rows)
    else:
        for offset in range(len(existing), len(ordered), batch_size):
            current = ordered[offset : offset + batch_size]
            batch_started = time.perf_counter()
            try:
                raw = _generate_selector_batch(cfg, model, tokenizer, torch, [value for _, value in current])
                torch.cuda.synchronize()
                latency = (time.perf_counter() - batch_started) * 1000.0 / len(current)
                new_rows = []
                for (key, candidates), value in zip(current, raw, strict=True):
                    candidate_id, valid = _parse_selector_output(value, candidates)
                    new_rows.append(
                        {
                            "request_key": key,
                            "candidate_id": candidate_id,
                            "valid": valid,
                            "candidate_ids": list(candidates),
                            "latency_ms": latency,
                        }
                    )
                    latencies.append(latency)
            except Exception:
                new_rows = [
                    {
                        "request_key": key,
                        "candidate_id": None,
                        "valid": False,
                        "candidate_ids": list(candidates),
                        "latency_ms": 0.0,
                    }
                    for key, candidates in current
                ]
            append_jsonl_checkpoint(partial, new_rows)
            existing.extend(new_rows)
            print(f"V48-V56 Qwen selector {len(existing)}/{len(ordered)}", flush=True)
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits(existing, forbidden)
    if hits:
        raise SuccessorFailure(f"Qwen selector forbidden fields: {hits}")
    write_jsonl_new(final_path, existing)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_QWEN_SELECTOR_CACHE_SEAL_RECEIPT",
        "status": "CONFLICT_ONLY_CANDIDATE_ID_DECISIONS_SEALED_BEFORE_ROLE_OR_A_LABEL_JOIN",
        "created_at": utc_now(),
        "requests": len(existing),
        "valid": sum(bool(row["valid"]) for row in existing),
        "output": {"path": str(final_path), "sha256": sha256_file(final_path)},
        "runtime_seconds": time.perf_counter() - started,
        "global_model_error": global_model_error,
        "latency_ms_p50": float(np.quantile(latencies, 0.5)) if latencies else 0.0,
        "latency_ms_p95": float(np.quantile(latencies, 0.95)) if latencies else 0.0,
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576 if torch is not None else 0.0,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576 if torch is not None else 0.0,
        "forbidden_field_hits": hits,
        "fresh_external_test_role_key_joins": 0,
        "dataset_a_label_access": 0,
        "model_freeze_receipt_sha256": sha256_file(model_receipt_path),
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master),
        "git": git_state(),
    }
    write_json_new(receipt_path, receipt)
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    if torch is not None:
        torch.cuda.empty_cache()
    return receipt


def selector_map(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    path = output_root(cfg) / "shared_qwen_selector/selector_decisions_sealed.jsonl"
    if not path.is_file():
        raise SuccessorFailure("Qwen selector cache has not been sealed")
    return {str(row["request_key"]): row for row in read_jsonl(path)}


def stage_selector(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    receipt = run_selector_cache(cfg)
    print(json.dumps({"status": receipt["status"], "requests": receipt["requests"]}, ensure_ascii=False))


def _load_model_freeze(cfg: dict[str, Any]) -> dict[str, Any]:
    path = output_root(cfg) / "models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json"
    if not path.is_file():
        raise SuccessorFailure("external model freeze receipt is missing")
    receipt = read_json(path)
    for value in receipt["models"].values():
        require_hash(Path(value["path"]), value["sha256"], "successor model")
    return receipt


def _model_choices(
    cfg: dict[str, Any],
    identifiers: Sequence[str],
    bundle: dict[str, dict[str, Any]],
    freeze: dict[str, Any],
    decisions: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    weights = {str(key): float(value) for key, value in freeze["family_weights"].items()}
    matrices: dict[str, tuple[np.ndarray, list[str]]] = {}
    result: dict[str, list[str]] = {}
    for model_name, spec in freeze["models"].items():
        variant = str(spec["features"])
        if variant not in matrices:
            expected_names = list(freeze["feature_schemas"][variant])
            matrices[variant] = feature_matrix(
                identifiers, bundle, cfg, weights, decisions, variant, names=expected_names
            )
        matrix, names = matrices[variant]
        path = Path(str(spec["path"]))
        if spec["type"] == "ridge":
            scores, actions = predict_ridge(path, matrix, names)
            indexes = np.argmax(scores, axis=1)
        elif spec["type"] == "hgb":
            indexes, actions = predict_hgb(path, matrix, names)
        else:
            raise SuccessorFailure(f"unknown model type: {spec['type']}")
        result[model_name] = [actions[int(index)] for index in indexes]
    return result


def _pragmatic_keep(text: str, decisions: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    cleaned = clean_text(text)
    if not cleaned:
        return False, {"valid": True, "decision": "reject", "response_obligation": "none", "empty": True}
    row = decisions.get(_text_key(cleaned))
    if row is None or not bool(row.get("valid")):
        return True, {"valid": False, "decision": "keep_fallback", "response_obligation": "unknown", "empty": False}
    keep = not (str(row["decision"]) == "reject" or str(row["response_obligation"]) == "none")
    return keep, {
        "valid": True,
        "decision": str(row["decision"]),
        "response_obligation": str(row["response_obligation"]),
        "speech_act": str(row["speech_act"]),
        "empty": False,
    }


def _gate_accept(row: dict[str, Any], freeze: dict[str, Any], gate: str) -> tuple[bool, float, float, str]:
    feature_name = {
        "V50a_target_only": "target_max",
        "V50b_target_minus_interferer": "target_minus_beta_interferer_max",
        "V51a_window_max": "target_max",
        "V52a_whole_wake": "whole_wake_max",
        "V52b_best_wake_track": "target_max",
        "V52c_top2_target_bank": "top2_bank_max",
        "V52d_target_plus_interferer_bank": "target_minus_beta_interferer_max",
    }[gate]
    score = float(row["acoustic"][feature_name])
    gate_receipt = freeze["gates"][gate]
    threshold = float(gate_receipt["selected"]["threshold"])
    return score >= threshold, score, threshold, str(gate_receipt["status"])


def _v55_gate_state(
    row: dict[str, Any],
    freeze: dict[str, Any],
    decisions: dict[str, dict[str, Any]],
    actions: dict[str, str],
) -> dict[str, Any]:
    v52_accept, score, threshold, status = _gate_accept(row, freeze, "V52d_target_plus_interferer_bank")
    tracker = row["global_tracker"]
    acoustic_accept = bool(v52_accept and tracker["accepted"] and int(tracker["target_windows"]) >= 2)
    pragmatic_keep, pragmatic = _pragmatic_keep(actions["A4_family_vote"], decisions)
    return {
        "acoustic_accept": acoustic_accept,
        "pragmatic_keep": bool(pragmatic_keep),
        "qwen_eligible": bool(acoustic_accept and pragmatic_keep),
        "gate_score": score,
        "gate_threshold": threshold,
        "gate_status": status,
        "pragmatic": pragmatic,
    }


def _v56d_preliminary_conflict(row: dict[str, Any], cfg: dict[str, Any], weights: dict[str, float]) -> bool:
    """Detect conflict before top-2 ASR, so V56d can truly skip it.

    The registered V56d rule cannot use the top-2 text to decide whether the
    top-2 recognizer should run.  This helper therefore masks that text and its
    reliability flag before applying the same deterministic candidate-ID
    request builder used by V55d.
    """

    masked = copy.deepcopy(row)
    masked["texts"]["firered_track_top2"] = ""
    masked.setdefault("track_qa", {}).setdefault("top2", {})["empty_track"] = True
    actions = action_texts(masked, cfg, weights)
    return _selector_request(actions) is not None


def _qwen_select_action(
    actions: dict[str, str], selectors: dict[str, dict[str, Any]]
) -> tuple[str, bool, bool, str | None]:
    request = _selector_request(actions)
    fallback_order = ("A4_family_vote", "A2_firered_track_top1", "A1_firered_raw", "A5_firered_track_top2")
    if request is None:
        chosen = next((action for action in fallback_order if normalize_text(actions.get(action, ""))), "A0_empty")
        return chosen, False, True, None
    key, candidates = request
    row = selectors.get(key)
    if row is not None and bool(row.get("valid")) and str(row.get("candidate_id")) in candidates:
        return str(row["candidate_id"]), True, True, key
    chosen = next((action for action in fallback_order if action in candidates), next(iter(candidates)))
    return chosen, True, False, key


def build_candidate_outputs(
    cfg: dict[str, Any], split: str, baseline_candidate: str | None
) -> tuple[list[str], dict[str, list[dict[str, str]]], dict[str, list[dict[str, Any]]]]:
    identifiers, bundle = load_split_bundle(cfg, split)
    freeze = _load_model_freeze(cfg)
    weights = {str(key): float(value) for key, value in freeze["family_weights"].items()}
    decisions = pragmatic_map(cfg)
    selectors = selector_map(cfg)
    choices = _model_choices(cfg, identifiers, bundle, freeze, decisions)
    candidate_names = [
        "V48_cer_priority",
        "V48_balanced",
        "V48_rr_priority",
        "V49a_empty_vs_raw",
        "V49b_empty_vs_raw_vs_track",
        "V49c_add_text_features",
        "V50a_target_only",
        "V50b_target_minus_interferer",
        "V50c_margin_plus_V49",
        "V51a_window_max",
        "V51b_three_state_dp",
        "V51c_dp_features_to_V49",
        "V52a_whole_wake",
        "V52b_best_wake_track",
        "V52c_top2_target_bank",
        "V52d_target_plus_interferer_bank",
        "V53a_dual_track_global_cluster",
        "V54a_raw_only",
        "V54b_target_top1_only",
        "V54c_raw_vs_top1_selector",
        "V54d_raw_vs_top1_vs_top2_selector",
        "V55a_acoustic_only",
        "V55b_acoustic_plus_family_vote",
        "V55c_acoustic_plus_vote_plus_pragmatics",
        "V55d_conflict_only_qwen_id_selector",
    ]
    if baseline_candidate is not None:
        candidate_names.extend(
            [
                "V56a_skip_equal_qwen",
                "V56b_skip_track_asr_after_reject",
                "V56c_skip_separation_when_stable",
                "V56d_conflict_only_expensive_path",
            ]
        )
    predictions: dict[str, list[dict[str, str]]] = {name: [] for name in candidate_names}
    traces: dict[str, list[dict[str, Any]]] = {name: [] for name in candidate_names}
    choice_by_candidate = {
        "V48_cer_priority": choices["V48_cer_priority"],
        "V48_balanced": choices["V48_balanced"],
        "V48_rr_priority": choices["V48_rr_priority"],
        "V49a_empty_vs_raw": choices["V49a_empty_vs_raw"],
        "V49b_empty_vs_raw_vs_track": choices["V49b_empty_vs_raw_vs_track"],
        "V49c_add_text_features": choices["V49c_add_text_features"],
        "V50c_margin_plus_V49": choices["V50c_margin_plus_V49"],
        "V51c_dp_features_to_V49": choices["V51c_dp_features_to_V49"],
    }
    for index, row_id in enumerate(identifiers):
        row = bundle[row_id]
        actions = action_texts(row, cfg, weights)
        row_outputs: dict[str, str] = {}
        row_traces: dict[str, dict[str, Any]] = {}
        for candidate, values in choice_by_candidate.items():
            action = values[index]
            row_outputs[candidate] = actions[action]
            row_traces[candidate] = {"selected_action": action, "decision_source": "external_frozen_model"}
        for gate, action in (
            ("V50a_target_only", "A1_firered_raw"),
            ("V50b_target_minus_interferer", "A1_firered_raw"),
            ("V51a_window_max", "A1_firered_raw"),
            ("V52a_whole_wake", "A1_firered_raw"),
            ("V52b_best_wake_track", "A2_firered_track_top1"),
            ("V52c_top2_target_bank", "A2_firered_track_top1"),
            ("V52d_target_plus_interferer_bank", "A2_firered_track_top1"),
        ):
            accepted, score, threshold, gate_status = _gate_accept(row, freeze, gate)
            row_outputs[gate] = actions[action] if accepted else ""
            row_traces[gate] = {
                "selected_action": action if accepted else "A0_empty",
                "gate_score": score,
                "gate_threshold": threshold,
                "gate_status": gate_status,
            }
            if gate.startswith("V52"):
                bank = row["wake_hypotheses"]
                row_traces[gate].update(
                    {
                        "enrollment_bank_size": int(bank["enrollment_bank_size"]),
                        "hypothesis_ranking": list(map(int, bank["ranking"])),
                        "content_similarity_min": list(map(float, bank["content_similarity_min"])),
                        "timbre_stability_min": list(map(float, bank["timbre_stability_min"])),
                        "selected_target_track": int(bank["selected_target_track"]),
                        "interferer_track": bank["interferer_track"],
                        "interferer_available": bool(row["acoustic"]["interferer_available"]),
                        "leakage_proxy": float(bank["leakage_proxy"]),
                    }
                )
        dp_accepted = bool(row["dp"]["accepted"])
        row_outputs["V51b_three_state_dp"] = actions["A2_firered_track_top1"] if dp_accepted else ""
        row_traces["V51b_three_state_dp"] = {
            "selected_action": "A2_firered_track_top1" if dp_accepted else "A0_empty",
            "target_windows": int(row["dp"]["target_windows"]),
            "path_margin": float(row["dp"]["path_margin"]),
            "switch_count": int(row["dp"]["switch_count"]),
        }
        tracker = row["global_tracker"]
        tracker_accepted = bool(tracker["accepted"])
        row_outputs["V53a_dual_track_global_cluster"] = actions["A2_firered_track_top1"] if tracker_accepted else ""
        row_traces["V53a_dual_track_global_cluster"] = {
            "selected_action": "A2_firered_track_top1" if tracker_accepted else "A0_empty",
            "trajectory_coverage": float(tracker["coverage"]),
            "switch_count": int(tracker["switch_count"]),
            "unknown_fraction": float(tracker["unknown_fraction"]),
            "track_integrity": float(tracker["path_margin"]),
            "target_windows": int(tracker["target_windows"]),
            "global_path": list(map(int, tracker["path"])),
        }
        row_outputs["V54a_raw_only"] = actions["A1_firered_raw"]
        row_traces["V54a_raw_only"] = {"selected_action": "A1_firered_raw"}
        row_outputs["V54b_target_top1_only"] = actions["A2_firered_track_top1"] if tracker_accepted else ""
        row_traces["V54b_target_top1_only"] = {
            "selected_action": "A2_firered_track_top1" if tracker_accepted else "A0_empty",
            "audio_gate": tracker_accepted,
            "track_qa": row["track_qa"]["top1"],
            "fallback_source": (
                "firered_track_top1"
                if _track_is_reliable(row, "top1") and clean_text(row["texts"]["firered_track_top1"])
                else "firered_raw_or_v5"
            )
            if tracker_accepted
            else "empty_no_reliable_target_activity",
        }
        v54_choice = choices["V54_selector"][index]
        v54c_choice = v54_choice if v54_choice in {"A1_firered_raw", "A2_firered_track_top1"} else "A2_firered_track_top1"
        row_outputs["V54c_raw_vs_top1_selector"] = actions[v54c_choice]
        row_traces["V54c_raw_vs_top1_selector"] = {
            "selected_action": v54c_choice,
            "selector": "external_ridge",
            "top1_track_qa": row["track_qa"]["top1"],
        }
        row_outputs["V54d_raw_vs_top1_vs_top2_selector"] = actions[v54_choice]
        row_traces["V54d_raw_vs_top1_vs_top2_selector"] = {
            "selected_action": v54_choice,
            "selector": "external_ridge",
            "top1_track_qa": row["track_qa"]["top1"],
            "top2_track_qa": row["track_qa"]["top2"],
        }
        v55_state = _v55_gate_state(row, freeze, decisions, actions)
        acoustic_accept = bool(v55_state["acoustic_accept"])
        row_outputs["V55a_acoustic_only"] = actions["A2_firered_track_top1"] if acoustic_accept else ""
        row_traces["V55a_acoustic_only"] = {
            "selected_action": "A2_firered_track_top1" if acoustic_accept else "A0_empty",
            "acoustic_accept": acoustic_accept,
            "gate_score": v55_state["gate_score"],
            "gate_threshold": v55_state["gate_threshold"],
        }
        row_outputs["V55b_acoustic_plus_family_vote"] = actions["A4_family_vote"] if acoustic_accept else ""
        row_traces["V55b_acoustic_plus_family_vote"] = {
            "selected_action": "A4_family_vote" if acoustic_accept else "A0_empty",
            "acoustic_accept": acoustic_accept,
        }
        pragmatic_keep = bool(v55_state["pragmatic_keep"])
        pragmatic = v55_state["pragmatic"]
        v55c_accept = acoustic_accept and pragmatic_keep
        row_outputs["V55c_acoustic_plus_vote_plus_pragmatics"] = actions["A4_family_vote"] if v55c_accept else ""
        row_traces["V55c_acoustic_plus_vote_plus_pragmatics"] = {
            "selected_action": "A4_family_vote" if v55c_accept else "A0_empty",
            "acoustic_accept": acoustic_accept,
            "pragmatics": pragmatic,
        }
        if v55c_accept:
            qwen_action, qwen_called, qwen_valid, request_key = _qwen_select_action(actions, selectors)
        else:
            qwen_action, qwen_called, qwen_valid, request_key = "A0_empty", False, True, None
        row_outputs["V55d_conflict_only_qwen_id_selector"] = actions[qwen_action] if v55c_accept else ""
        row_traces["V55d_conflict_only_qwen_id_selector"] = {
            "selected_action": qwen_action if v55c_accept else "A0_empty",
            "acoustic_accept": acoustic_accept,
            "pragmatic_keep": pragmatic_keep,
            "qwen_called": bool(v55c_accept and qwen_called),
            "qwen_valid": qwen_valid,
            "request_key": request_key,
        }
        if baseline_candidate is not None:
            if baseline_candidate not in row_outputs:
                raise SuccessorFailure(f"unknown frozen V56 baseline: {baseline_candidate}")
            baseline = row_outputs[baseline_candidate]
            nonempty_norm = {normalize_text(value) for value in actions.values() if normalize_text(value)}
            all_equal = len(nonempty_norm) <= 1
            row_outputs["V56a_skip_equal_qwen"] = baseline
            row_traces["V56a_skip_equal_qwen"] = {
                "baseline_candidate": baseline_candidate,
                "all_nonempty_text_equal": all_equal,
                "separator_calls": 1,
                "track_asr_calls": 1,
                "qwen_calls": 0 if all_equal else int(qwen_called),
            }
            raw_keep, raw_pragmatic = _pragmatic_keep(actions["A1_firered_raw"], decisions)
            row_outputs["V56b_skip_track_asr_after_reject"] = baseline if raw_keep else ""
            row_traces["V56b_skip_track_asr_after_reject"] = {
                "baseline_candidate": baseline_candidate,
                "raw_pragmatics": raw_pragmatic,
                "separator_calls": 1,
                "track_asr_calls": int(raw_keep),
                "qwen_calls": int(raw_keep and qwen_called),
            }
            weighted_vote = family_vote(row["texts"], cfg, weights)
            raw_presence = float(row["acoustic"]["raw_to_raw_min"])
            stable = bool(
                int(weighted_vote["supporting_families"]) >= 3
                and float(weighted_vote["margin"]) >= 2.0
                and (raw_presence <= float(cfg["v56"]["raw_presence_gray_zone"][0]) or raw_presence >= float(cfg["v56"]["raw_presence_gray_zone"][1]))
            )
            stable_output = "" if raw_presence <= float(cfg["v56"]["raw_presence_gray_zone"][0]) else actions["A4_family_vote"]
            row_outputs["V56c_skip_separation_when_stable"] = stable_output if stable else baseline
            row_traces["V56c_skip_separation_when_stable"] = {
                "baseline_candidate": baseline_candidate,
                "stable_fastpath": stable,
                "raw_presence": raw_presence,
                "family_support": int(weighted_vote["supporting_families"]),
                "family_margin": float(weighted_vote["margin"]),
                "separator_calls": 0 if stable else 1,
                "track_asr_calls": 0 if stable else 1,
                "qwen_calls": 0 if stable else int(qwen_called),
            }
            conflict = _v56d_preliminary_conflict(row, cfg, weights)
            row_outputs["V56d_conflict_only_expensive_path"] = baseline if conflict else (
                actions["A4_family_vote"] if acoustic_accept else ""
            )
            row_traces["V56d_conflict_only_expensive_path"] = {
                "baseline_candidate": baseline_candidate,
                "conflict": conflict,
                "separator_calls": 1,
                "track_asr_calls": 2 if conflict else 1,
                "qwen_calls": int(conflict and qwen_called),
            }
        for candidate in candidate_names:
            content = clean_text(row_outputs[candidate])
            predictions[candidate].append({"row_id": row_id, "content": content})
            traces[candidate].append({"row_id": row_id, **row_traces[candidate]})
    return identifiers, predictions, traces


def external_metrics(
    identifiers: Sequence[str], predictions: Sequence[dict[str, str]], roles: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if [str(row["row_id"]) for row in predictions] != list(identifiers):
        raise SuccessorFailure("external metric prediction order mismatch")
    errors = characters = false_accepts = true_nonempty = present = absent = 0
    for row in predictions:
        role = roles[str(row["row_id"])]
        content = str(row["content"])
        if bool(role["target_present"]):
            error, count = cer_counts(str(role["command_text"]), content)
            errors += error
            characters += count
            present += 1
            true_nonempty += int(bool(normalize_text(content)))
        else:
            absent += 1
            false_accepts += int(bool(normalize_text(content)))
    cer = errors / max(1, characters)
    rr = 1.0 - false_accepts / max(1, absent)
    return {
        "rows": len(predictions),
        "error_characters": errors,
        "reference_characters": characters,
        "cer": cer,
        "target_present": present,
        "target_nonempty": true_nonempty,
        "target_recall": true_nonempty / max(1, present),
        "target_absent": absent,
        "false_accepts": false_accepts,
        "rr": rr,
        "fpr": false_accepts / max(1, absent),
        "fpr_cp_upper_95_one_sided": float(v41b._cp_upper(false_accepts, absent)),
        "equal_weight_quality": 0.5 * (1.0 - cer) + 0.5 * rr,
    }


def _seal_external_bundle(
    cfg: dict[str, Any],
    split: str,
    identifiers: Sequence[str],
    predictions: dict[str, list[dict[str, str]]],
    traces: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    root = external_root(cfg) / split / "candidate_bundle"
    receipt_path = root / "prediction_seal_receipt.json"
    prediction_path = root / "predictions_sealed.jsonl"
    trace_path = root / "decision_trace_sealed.jsonl"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(prediction_path, receipt["prediction"]["sha256"], f"{split} external predictions")
        require_hash(trace_path, receipt["decision_trace"]["sha256"], f"{split} external traces")
        return receipt
    candidate_names = list(predictions)
    prediction_rows = [
        {"row_id": row_id, "candidates": {candidate: predictions[candidate][index]["content"] for candidate in candidate_names}}
        for index, row_id in enumerate(identifiers)
    ]
    trace_rows = [
        {"row_id": row_id, "candidates": {candidate: {k: v for k, v in traces[candidate][index].items() if k != "row_id"} for candidate in candidate_names}}
        for index, row_id in enumerate(identifiers)
    ]
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits([*prediction_rows, *trace_rows], forbidden)
    if hits:
        raise SuccessorFailure(f"{split} external candidate bundle forbidden fields: {hits}")
    with writer_lock(root, "EXTERNAL_BUNDLE_ACTIVE_WRITER.lock", f"seal-{split}"):
        write_jsonl_new(prediction_path, prediction_rows)
        write_jsonl_new(trace_path, trace_rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_EXTERNAL_CANDIDATE_BUNDLE_SEAL_RECEIPT",
            "status": "ALL_EXTERNAL_CANDIDATE_PREDICTIONS_SEALED_BEFORE_ROLE_KEY_JOIN",
            "created_at": utc_now(),
            "split": split,
            "rows": len(identifiers),
            "candidates": candidate_names,
            "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
            "decision_trace": {"path": str(trace_path), "sha256": sha256_file(trace_path)},
            "forbidden_field_hits": hits,
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_access": 0,
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "protected_files": master_protected_hashes(master_config()),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        return receipt


def stage_freeze_dev_baseline(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    root = external_root(cfg) / "dev"
    selection_path = root / "V56_QUALITY_BASELINE_FREEZE_RECEIPT.json"
    evaluation_path = root / "DEV_CANDIDATE_EVALUATION_RECEIPT.json"
    if selection_path.is_file() and evaluation_path.is_file():
        selection = read_json(selection_path)
        print(json.dumps({"status": selection["status"], "baseline": selection["selected_candidate"]}))
        return
    identifiers, predictions, _ = build_candidate_outputs(cfg, "dev", baseline_candidate=None)
    roles = row_map(
        read_jsonl(resolve(cfg["external_dev"]["manifest"])), int(cfg["external_dev"]["rows"]), "external dev roles"
    )
    metrics = {candidate: external_metrics(identifiers, rows, roles) for candidate, rows in predictions.items()}
    candidates = [
        "V55a_acoustic_only",
        "V55b_acoustic_plus_family_vote",
        "V55c_acoustic_plus_vote_plus_pragmatics",
        "V55d_conflict_only_qwen_id_selector",
    ]
    cost_rank = {candidate: index for index, candidate in enumerate(candidates)}
    eligible = [
        candidate
        for candidate in candidates
        if metrics[candidate]["fpr_cp_upper_95_one_sided"] <= 0.01
        and metrics[candidate]["target_recall"] >= 0.90
    ]
    pool = eligible or candidates
    selected = max(
        pool,
        key=lambda candidate: (
            metrics[candidate]["equal_weight_quality"],
            -cost_rank[candidate],
        ),
    )
    status = (
        "V56_EXTERNAL_DEV_QUALITY_BASELINE_FROZEN_BEFORE_FRESH_TEST"
        if eligible
        else "V56_DEV_GATE_NO_GO_BEST_DIAGNOSTIC_BASELINE_FROZEN"
    )
    with writer_lock(root, "DEV_BASELINE_ACTIVE_WRITER.lock", "freeze-dev-baseline"):
        selection = {
            "schema_version": 1,
            "artifact_type": "V56_QUALITY_BASELINE_FREEZE_RECEIPT",
            "status": status,
            "created_at": utc_now(),
            "selection_source": "external AISHELL-1 dev only",
            "selection_rule": cfg["v56"]["quality_baseline_selection"],
            "candidate_metrics": {candidate: metrics[candidate] for candidate in candidates},
            "eligible_candidates": eligible,
            "selected_candidate": selected,
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_access": 0,
            "model_freeze_receipt_sha256": sha256_file(
                output_root(cfg) / "models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json"
            ),
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "protected_files": master_protected_hashes(master_config()),
            "git": git_state(),
        }
        write_json_new(selection_path, selection)
        identifiers, predictions, traces = build_candidate_outputs(cfg, "dev", baseline_candidate=selected)
        seal = _seal_external_bundle(cfg, "dev", identifiers, predictions, traces)
        evaluation = {
            "schema_version": 1,
            "artifact_type": "V48_V56_EXTERNAL_DEV_CANDIDATE_EVALUATION_RECEIPT",
            "status": "EXTERNAL_DEV_DIAGNOSTICS_COMPLETE_AND_NOT_FRESH_TEST_EVIDENCE",
            "created_at": utc_now(),
            "rows": len(identifiers),
            "candidates": {
                candidate: external_metrics(identifiers, rows, roles) for candidate, rows in predictions.items()
            },
            "selected_v56_baseline": selected,
            "prediction_seal_receipt_sha256": sha256_file(root / "candidate_bundle/prediction_seal_receipt.json"),
            "fresh_external_test_role_key_joins": 0,
            "dataset_a_label_access": 0,
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        }
        write_json_new(evaluation_path, evaluation)
    print(json.dumps({"status": selection["status"], "baseline": selected, "candidates": len(predictions)}))


def _v56_baseline(cfg: dict[str, Any]) -> str:
    path = external_root(cfg) / "dev/V56_QUALITY_BASELINE_FREEZE_RECEIPT.json"
    if not path.is_file():
        raise SuccessorFailure("freeze the V56 external-dev quality baseline first")
    return str(read_json(path)["selected_candidate"])


def _efficiency_root(cfg: dict[str, Any], split: str) -> Path:
    return output_root(cfg) / "efficiency" / split


def _efficiency_receipts(cfg: dict[str, Any], split: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for candidate in (
        "V56a_skip_equal_qwen",
        "V56b_skip_track_asr_after_reject",
        "V56c_skip_separation_when_stable",
        "V56d_conflict_only_expensive_path",
    ):
        path = _efficiency_root(cfg, split) / candidate / "efficiency_receipt.json"
        if not path.is_file():
            raise SuccessorFailure(f"true batch=1 receipt missing: {split}/{candidate}")
        receipt = read_json(path)
        if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
            raise SuccessorFailure(f"true batch=1 candidate is not sealable: {split}/{candidate}: {receipt.get('status')}")
        require_hash(Path(receipt["prediction"]["path"]), receipt["prediction"]["sha256"], f"{split} {candidate} actual prediction")
        require_hash(Path(receipt["decision_trace"]["path"]), receipt["decision_trace"]["sha256"], f"{split} {candidate} actual trace")
        require_hash(V56_WORKER_PATH, receipt["worker_sha256"], "frozen V56 batch1 worker")
        result[candidate] = receipt
    return result


def _consume_actual_v56(
    cfg: dict[str, Any],
    split: str,
    identifiers: Sequence[str],
    predictions: dict[str, list[dict[str, str]]],
    traces: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    receipts = _efficiency_receipts(cfg, split)
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    for candidate, receipt in receipts.items():
        actual = read_jsonl(Path(receipt["prediction"]["path"]))
        actual_trace = read_jsonl(Path(receipt["decision_trace"]["path"]))
        if strict_ids(actual, len(identifiers), f"{split} {candidate} actual prediction") != list(identifiers):
            raise SuccessorFailure(f"{split} {candidate} actual prediction order mismatch")
        if strict_ids(actual_trace, len(identifiers), f"{split} {candidate} actual trace") != list(identifiers):
            raise SuccessorFailure(f"{split} {candidate} actual trace order mismatch")
        if any(set(row) != {"row_id", "content"} for row in actual):
            raise SuccessorFailure(f"{split} {candidate} actual strict-final schema mismatch")
        hits = forbidden_hits([*actual, *actual_trace], forbidden)
        if hits:
            raise SuccessorFailure(f"{split} {candidate} actual forbidden fields: {hits}")
        if actual != predictions[candidate]:
            raise SuccessorFailure(f"{split} {candidate} actual output differs from frozen rule simulation")
        predictions[candidate] = actual
        traces[candidate] = actual_trace
    return receipts


def stage_benchmark_efficiency(args: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    split = str(args.split)
    _v56_baseline(cfg)
    if not V56_WORKER_PATH.is_file():
        raise SuccessorFailure(f"V56 batch1 worker missing: {V56_WORKER_PATH}")
    root = _efficiency_root(cfg, split)
    root.mkdir(parents=True, exist_ok=True)
    candidates = (
        "V56a_skip_equal_qwen",
        "V56b_skip_track_asr_after_reject",
        "V56c_skip_separation_when_stable",
        "V56d_conflict_only_expensive_path",
    )
    completed: dict[str, dict[str, Any]] = {}
    with writer_lock(root, "BENCHMARK_EFFICIENCY_ACTIVE_WRITER.lock", f"benchmark-efficiency-{split}"):
        for candidate in candidates:
            destination = root / candidate
            receipt_path = destination / "efficiency_receipt.json"
            if not receipt_path.is_file():
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(ROOT) + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
                command = [
                    sys.executable,
                    "-m",
                    "src.v56_batch1_worker",
                    "--split",
                    split,
                    "--candidate",
                    candidate,
                    "--output",
                    str(destination),
                ]
                print(f"V56 true batch1 start {split} {candidate}", flush=True)
                result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
                if result.returncode != 0:
                    raise SuccessorFailure(f"V56 batch1 worker failed: {split}/{candidate}, exit={result.returncode}")
            receipt = read_json(receipt_path)
            if receipt.get("status") != "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE":
                raise SuccessorFailure(f"V56 batch1 candidate failed its output-equivalence gate: {split}/{candidate}")
            completed[candidate] = receipt
        aggregate = {
            "schema_version": 1,
            "artifact_type": "V56_TRUE_BATCH1_BENCHMARK_STAGE_RECEIPT",
            "status": "ALL_FOUR_V56_TRUE_BATCH1_CANDIDATES_COMPLETE",
            "created_at": utc_now(),
            "split": split,
            "batch_size": 1,
            "independent_process_per_candidate": True,
            "candidates": {
                candidate: {
                    "receipt_path": str(root / candidate / "efficiency_receipt.json"),
                    "receipt_sha256": sha256_file(root / candidate / "efficiency_receipt.json"),
                    "prediction_sha256": receipt["prediction"]["sha256"],
                    "runtime": receipt["runtime"],
                }
                for candidate, receipt in completed.items()
            },
            "dataset_a_label_access": 0,
            "fresh_external_test_role_key_joins": 0,
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "worker_sha256": sha256_file(V56_WORKER_PATH),
            "protected_files": master_protected_hashes(master_config()),
            "git": git_state(),
        }
        aggregate_path = root / "BENCHMARK_EFFICIENCY_RECEIPT.json"
        write_or_verify_json(
            aggregate_path,
            aggregate,
            stable_keys=(
                "status",
                "split",
                "batch_size",
                "independent_process_per_candidate",
                "candidates",
                "dataset_a_label_access",
                "fresh_external_test_role_key_joins",
                "successor_protocol_sha256",
                "runner_sha256",
                "worker_sha256",
                "protected_files",
            ),
        )
    print(json.dumps({"status": aggregate["status"], "split": split, "candidates": len(completed)}, ensure_ascii=False))


def stage_seal_external(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    baseline = _v56_baseline(cfg)
    identifiers, predictions, traces = build_candidate_outputs(cfg, "fresh_test", baseline)
    _consume_actual_v56(cfg, "fresh_test", identifiers, predictions, traces)
    receipt = _seal_external_bundle(cfg, "fresh_test", identifiers, predictions, traces)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "rows": receipt["rows"],
                "candidates": len(receipt["candidates"]),
                "fresh_external_test_role_key_joins": 0,
            },
            ensure_ascii=False,
        )
    )


def _external_cluster_bootstrap(
    identifiers: Sequence[str],
    predictions: Sequence[dict[str, str]],
    roles: dict[str, dict[str, Any]],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    groups = sorted({str(roles[row_id]["enrollment_speaker_id"]) for row_id in identifiers})
    index = {group: position for position, group in enumerate(groups)}
    stats = np.zeros((len(groups), 6), dtype=np.float64)
    by_id = {str(row["row_id"]): str(row["content"]) for row in predictions}
    for row_id in identifiers:
        role = roles[row_id]
        target = index[str(role["enrollment_speaker_id"])]
        content = by_id[row_id]
        if bool(role["target_present"]):
            error, count = cer_counts(str(role["command_text"]), content)
            stats[target, 0] += error
            stats[target, 1] += count
            stats[target, 4] += int(bool(normalize_text(content)))
            stats[target, 5] += 1
        else:
            stats[target, 2] += int(bool(normalize_text(content)))
            stats[target, 3] += 1
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, len(groups), size=(int(iterations), len(groups)))
    totals = stats[sampled].sum(axis=1)
    cer = totals[:, 0] / np.maximum(1.0, totals[:, 1])
    rr = 1.0 - totals[:, 2] / np.maximum(1.0, totals[:, 3])
    quality = 0.5 * (1.0 - cer) + 0.5 * rr
    recall = totals[:, 4] / np.maximum(1.0, totals[:, 5])
    return {
        "clusters": len(groups),
        "replicates": int(iterations),
        "seed": int(seed),
        "cer_ci95": [float(np.quantile(cer, 0.025)), float(np.quantile(cer, 0.975))],
        "rr_ci95": [float(np.quantile(rr, 0.025)), float(np.quantile(rr, 0.975))],
        "equal_weight_quality_ci95": [
            float(np.quantile(quality, 0.025)),
            float(np.quantile(quality, 0.975)),
        ],
        "target_recall_ci95": [float(np.quantile(recall, 0.025)), float(np.quantile(recall, 0.975))],
    }


def _condition_metrics(
    identifiers: Sequence[str], predictions: Sequence[dict[str, str]], roles: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    by_id = {str(row["row_id"]): str(row["content"]) for row in predictions}
    result: dict[str, Any] = {}
    conditions = sorted({str(roles[row_id]["condition"]) for row_id in identifiers})
    for condition in conditions:
        subset = [row_id for row_id in identifiers if str(roles[row_id]["condition"]) == condition]
        present = sum(bool(roles[row_id]["target_present"]) for row_id in subset)
        nonempty = sum(bool(normalize_text(by_id[row_id])) for row_id in subset)
        result[condition] = {
            "rows": len(subset),
            "target_present": present,
            "nonempty": nonempty,
            "accept_rate": nonempty / max(1, len(subset)),
        }
    return result


def stage_evaluate_external(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    root = external_root(cfg) / "fresh_test"
    seal_path = root / "candidate_bundle/prediction_seal_receipt.json"
    evaluation_path = root / "V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    join_path = root / "EXTERNAL_ROLE_KEY_JOIN_RECEIPT.json"
    if evaluation_path.is_file():
        evaluation = read_json(evaluation_path)
        print(json.dumps({"status": evaluation["status"], "candidates": len(evaluation["candidates"])}))
        return
    if join_path.is_file():
        raise SuccessorFailure(
            "external role key was already joined but evaluation receipt is absent; protocol forbids a second read"
        )
    if not seal_path.is_file():
        raise SuccessorFailure("seal all fresh external candidates before role-key evaluation")
    seal = read_json(seal_path)
    prediction_path = Path(seal["prediction"]["path"])
    require_hash(prediction_path, seal["prediction"]["sha256"], "fresh external candidate bundle")
    prediction_rows = read_jsonl(prediction_path)
    identifiers = strict_ids(prediction_rows, int(cfg["fresh_external_test"]["rows"]), "fresh external bundle")
    prepare = read_json(external_root(cfg) / "V48_V56_EXTERNAL_PREPARE_RECEIPT.json")
    role_path = Path(prepare["artifacts"]["role_key"]["path"])
    require_hash(role_path, prepare["artifacts"]["role_key"]["sha256"], "fresh external role key bytes")
    join_receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_EXTERNAL_ROLE_KEY_JOIN_RECEIPT",
        "status": "ROLE_KEY_JOIN_STARTED_AND_MAY_NOT_BE_REPEATED",
        "created_at": utc_now(),
        "role_key": {"path": str(role_path), "sha256": sha256_file(role_path)},
        "prediction_seal_receipt_sha256": sha256_file(seal_path),
        "fresh_external_test_role_key_joins": 1,
        "dataset_a_label_access": 0,
    }
    write_json_new(join_path, join_receipt)
    roles = row_map(read_jsonl(role_path), int(cfg["fresh_external_test"]["rows"]), "fresh external roles")
    if list(roles) != identifiers:
        raise SuccessorFailure("fresh external role/prediction order mismatch after single join")
    candidate_names = list(seal["candidates"])
    results: dict[str, Any] = {}
    for candidate in candidate_names:
        rows = [{"row_id": row_id, "content": str(prediction_rows[index]["candidates"][candidate])} for index, row_id in enumerate(identifiers)]
        results[candidate] = {
            "metrics": external_metrics(identifiers, rows, roles),
            "by_condition": _condition_metrics(identifiers, rows, roles),
            "speaker_cluster_bootstrap": _external_cluster_bootstrap(
                identifiers,
                rows,
                roles,
                int(cfg["external_reporting"]["bootstrap_replicates"]),
                int(cfg["external_reporting"]["bootstrap_seed"]),
            ),
        }
    baseline = _v56_baseline(cfg)
    baseline_quality = float(results[baseline]["metrics"]["equal_weight_quality"])
    efficiency_receipts = _efficiency_receipts(cfg, "fresh_test")
    efficiency_eligible = [
        candidate
        for candidate in efficiency_receipts
        if float(results[candidate]["metrics"]["equal_weight_quality"])
        >= baseline_quality - float(cfg["v56"]["quality_loss_allowed"])
    ]
    efficiency_selected = (
        min(
            efficiency_eligible,
            key=lambda candidate: (
                float(efficiency_receipts[candidate]["runtime"]["end_to_end_seconds"]),
                float(efficiency_receipts[candidate]["runtime"]["row_latency_ms_p95"]),
                float(efficiency_receipts[candidate]["runtime"]["peak_vram_reserved_mb"]),
                float(efficiency_receipts[candidate]["runtime"]["peak_rss_mb"]),
                candidate,
            ),
        )
        if efficiency_eligible
        else None
    )
    evaluation = {
        "schema_version": 1,
        "artifact_type": "V48_V56_FRESH_TEST_EVALUATION_RECEIPT",
        "status": "FRESH_EXTERNAL_TEST_EVALUATED_ONCE_WITH_FROZEN_MODELS_AND_PREDICTIONS",
        "created_at": utc_now(),
        "rows": len(identifiers),
        "speakers": len({str(row["enrollment_speaker_id"]) for row in roles.values()}),
        "candidates": results,
        "selected_v56_baseline": baseline,
        "v56_efficiency_selection": {
            "quality_floor_candidate": baseline,
            "quality_floor": baseline_quality,
            "quality_loss_allowed": float(cfg["v56"]["quality_loss_allowed"]),
            "eligible_candidates": efficiency_eligible,
            "selected_candidate": efficiency_selected,
            "status": "EFFICIENCY_CANDIDATE_SELECTED" if efficiency_selected else "NO_V56_CANDIDATE_WITHOUT_QUALITY_LOSS",
            "ranking": "minimum_true_batch1_end_to_end_seconds_then_p95_vram_rss",
            "efficiency_receipts": {
                candidate: {
                    "sha256": sha256_file(_efficiency_root(cfg, "fresh_test") / candidate / "efficiency_receipt.json"),
                    "runtime": receipt["runtime"],
                }
                for candidate, receipt in efficiency_receipts.items()
            },
        },
        "prediction_seal_receipt_sha256": sha256_file(seal_path),
        "role_key_join_receipt_sha256": sha256_file(join_path),
        "fresh_external_test_role_key_joins": 1,
        "dataset_a_label_access": 0,
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master_config()),
        "git": git_state(),
    }
    write_json_new(evaluation_path, evaluation)
    print(json.dumps({"status": evaluation["status"], "candidates": len(results)}, ensure_ascii=False))


def _write_block_receipt(cfg: dict[str, Any], candidate: str, status: str, reason: str) -> dict[str, Any]:
    master = master_config()
    version = next(version for version, names in master["candidates"].items() if candidate in names)
    directory = resolve(master["output_root"]) / version / candidate
    path = directory / f"{status}_RECEIPT.json"
    payload = {
        "schema_version": 1,
        "artifact_type": "V43_V56_CANDIDATE_BLOCK_RECEIPT",
        "status": status,
        "created_at": utc_now(),
        "candidate": candidate,
        "reason": reason,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 1,
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master),
        "git": git_state(),
    }
    write_or_verify_json(path, payload, stable_keys=("status", "candidate", "reason", "successor_protocol_sha256", "runner_sha256", "protected_files"))
    return payload


def _seal_v45b(cfg: dict[str, Any], identifiers: Sequence[str]) -> dict[str, Any]:
    master = master_config()
    freeze_path = output_root(cfg) / "models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json"
    freeze = read_json(freeze_path)
    weights = {str(key): float(value) for key, value in freeze["family_weights"].items()}
    clean_rows = read_jsonl(resolve(cfg["master_campaign"]["clean_manifest"]))
    if strict_ids(clean_rows, len(identifiers), "V45b master clean manifest") != list(identifiers):
        raise SuccessorFailure("V45b master clean manifest order mismatch")
    if set(weights) != set(map(str, master["family_priority"])):
        raise SuccessorFailure("external family weights do not match the frozen V45 family lineage")
    predictions: list[dict[str, str]] = []
    traces: list[dict[str, Any]] = []
    for row_id, source_row in zip(identifiers, clean_rows, strict=True):
        candidates = {str(key): str(value or "") for key, value in source_row["candidates"].items()}
        vote = master_family_vote(candidates, master, weights)
        predictions.append({"row_id": row_id, "content": clean_text(vote["winner_text"])})
        traces.append(
            {
                "row_id": row_id,
                "output_source": "external_weighted_family_vote",
                "supporting_families": int(vote["supporting_family_count"]),
                "winner_score": float(vote["weighted_support"]),
                "second_score": float(vote["weighted_second"]),
                "margin": float(vote["weighted_margin"]),
                "family_representatives": vote["family_representatives"],
            }
        )
    directory = resolve(master["output_root"]) / "v45/V45b_family_external_weight"
    unblock_path = directory / "EXTERNAL_WEIGHTS_UNBLOCK_RECEIPT.json"
    external_evaluation_path = external_root(cfg) / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    unblock = {
        "schema_version": 1,
        "artifact_type": "V45B_EXTERNAL_WEIGHTS_UNBLOCK_RECEIPT",
        "status": "EXTERNAL_FAMILY_WEIGHTS_FROZEN_AND_V45B_UNBLOCKED",
        "created_at": utc_now(),
        "weights": weights,
        "family_reliability": freeze["family_reliability"],
        "model_freeze_receipt_sha256": sha256_file(freeze_path),
        "fresh_external_evaluation_receipt_sha256": sha256_file(external_evaluation_path),
        "dataset_a_label_access": 0,
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master),
    }
    write_or_verify_json(
        unblock_path,
        unblock,
        stable_keys=("status", "weights", "family_reliability", "model_freeze_receipt_sha256", "fresh_external_evaluation_receipt_sha256", "protected_files"),
    )
    runtime = {
        "method": "external_weighted_family_vote",
        "family_weights": weights,
        "model_freeze_receipt_sha256": sha256_file(freeze_path),
        "external_evaluation_receipt_sha256": sha256_file(external_evaluation_path),
    }
    return seal_candidate(master, "V45b_family_external_weight", resolve(cfg["master_campaign"]["clean_manifest"]), predictions, traces, runtime)


def stage_seal_a(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    external_eval = external_root(cfg) / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    if not external_eval.is_file():
        raise SuccessorFailure("complete the single fresh external evaluation before Dataset A prediction generation")
    baseline = _v56_baseline(cfg)
    identifiers, predictions, traces = build_candidate_outputs(cfg, "a", baseline)
    efficiency = _consume_actual_v56(cfg, "a", identifiers, predictions, traces)
    master = master_config()
    manifest_path = resolve(cfg["master_campaign"]["clean_manifest"])
    seals: dict[str, Any] = {}
    with writer_lock(output_root(cfg), "A_CANDIDATE_SEAL_ACTIVE_WRITER.lock", "seal-a-candidates"):
        seals["V45b_family_external_weight"] = _seal_v45b(cfg, identifiers)
        shared_runtime = {
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "external_model_freeze_receipt_sha256": sha256_file(
                output_root(cfg) / "models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json"
            ),
            "external_evaluation_receipt_sha256": sha256_file(external_eval),
            "a_feature_track_receipt_sha256": sha256_file(a_root(cfg) / "derived/FEATURE_AND_TRACK_RECEIPT.json"),
            "v56_baseline": baseline,
            "dataset_a_labels_read": False,
        }
        for candidate in predictions:
            runtime = dict(shared_runtime)
            runtime["candidate"] = candidate
            if candidate.startswith("V56"):
                actual = efficiency[candidate]
                runtime["batch1_efficiency_status"] = actual["status"]
                runtime["batch1_efficiency_receipt_sha256"] = sha256_file(
                    _efficiency_root(cfg, "a") / candidate / "efficiency_receipt.json"
                )
                runtime["actual_batch1"] = actual["runtime"]
            seals[candidate] = seal_candidate(
                master,
                candidate,
                manifest_path,
                predictions[candidate],
                traces[candidate],
                runtime,
            )
        blocks = {
            "V53b_variable_K_tracker": (
                "BLOCKED_NO_K3_BACKEND",
                "Frozen MossFormer2 backend exposes exactly two tracks; K=3 is required by the pre-registered variable-K contract.",
            ),
            "V53c_recursive_third_track": (
                "BLOCKED_NO_FROZEN_RECURSIVE_RESIDUAL_BACKEND",
                "No externally frozen recursive residual separator with independent third-track validation exists.",
            ),
            "V53d_true_three_speaker_backend": (
                "UNRUN_NO_NATIVE_THREE_SPEAKER_BACKEND",
                "No native three-speaker backend, model receipt, or external identity gate is available.",
            ),
        }
        block_receipts = {
            candidate: _write_block_receipt(cfg, candidate, status, reason)
            for candidate, (status, reason) in blocks.items()
        }
        campaign_receipt = {
            "schema_version": 1,
            "artifact_type": "V48_V56_DATASET_A_PREDICTION_SEAL_RECEIPT",
            "status": "ALL_RUNNABLE_V48_V56_A_PREDICTIONS_SEALED_AND_REMAINDER_BLOCKED_BEFORE_A_LABEL_JOIN",
            "created_at": utc_now(),
            "rows": len(identifiers),
            "sealed_candidates": {
                candidate: {
                    "status": receipt["status"],
                    "prediction_sha256": receipt["prediction"]["sha256"],
                    "trace_sha256": receipt["decision_trace"]["sha256"],
                }
                for candidate, receipt in seals.items()
            },
            "blocked_candidates": {candidate: receipt["status"] for candidate, receipt in block_receipts.items()},
            "dataset_a_label_joins": 0,
            "external_role_key_joins": 1,
            "protected_files": master_protected_hashes(master),
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "git": git_state(),
        }
        path = output_root(cfg) / "V48_V56_A_PREDICTION_SEAL_RECEIPT.json"
        write_or_verify_json(
            path,
            campaign_receipt,
            stable_keys=("status", "rows", "sealed_candidates", "blocked_candidates", "protected_files", "successor_protocol_sha256", "runner_sha256"),
        )
    print(
        json.dumps(
            {
                "status": campaign_receipt["status"],
                "sealed": len(seals),
                "blocked": len(block_receipts),
                "dataset_a_label_joins": 0,
            },
            ensure_ascii=False,
        )
    )


def _all_candidate_states(cfg: dict[str, Any]) -> dict[str, Any]:
    master = master_config()
    registered = [candidate for names in master["candidates"].values() for candidate in names]
    if len(registered) != int(cfg["r1_addendum"]["expected_augmented_candidate_count"]) or len(set(registered)) != len(registered):
        raise SuccessorFailure("augmented candidate registry is not exactly 50 unique candidates")
    root = resolve(master["output_root"])
    sealed: dict[str, str] = {}
    blocked: dict[str, str] = {}
    missing: list[str] = []
    for version, names in master["candidates"].items():
        for candidate in names:
            directory = root / version / candidate
            seal_path = directory / "prediction_seal_receipt.json"
            if seal_path.is_file():
                receipt = read_json(seal_path)
                prediction_path = Path(receipt["prediction"]["path"])
                trace_path = Path(receipt["decision_trace"]["path"])
                require_hash(prediction_path, receipt["prediction"]["sha256"], f"{candidate} prediction")
                require_hash(trace_path, receipt["decision_trace"]["sha256"], f"{candidate} trace")
                rows = read_jsonl(prediction_path)
                traces = read_jsonl(trace_path)
                ids = strict_ids(rows, int(master["expected_rows"]), f"{candidate} predictions")
                if ids != strict_ids(traces, int(master["expected_rows"]), f"{candidate} traces"):
                    raise SuccessorFailure(f"{candidate} prediction/trace order mismatch")
                if any(set(row) != {"row_id", "content"} for row in rows):
                    raise SuccessorFailure(f"{candidate} strict final schema mismatch")
                forbidden = {str(item).lower() for item in master["forbidden_prediction_fields"]}
                hits = forbidden_hits([*rows, *traces], forbidden)
                if hits:
                    raise SuccessorFailure(f"{candidate} forbidden fields: {hits}")
                sealed[candidate] = str(receipt["status"])
                continue
            block_files = sorted(directory.glob("BLOCKED*_RECEIPT.json")) + sorted(directory.glob("UNRUN*_RECEIPT.json"))
            if candidate == "V45b_family_external_weight":
                block_files = [path for path in block_files if path.name != "BLOCKED_EXTERNAL_WEIGHTS_RECEIPT.json"]
            if block_files:
                blocked[candidate] = str(read_json(block_files[-1])["status"])
            else:
                missing.append(candidate)
    return {"sealed": sealed, "blocked": blocked, "missing": missing}


def stage_verify_all(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    states = _all_candidate_states(cfg)
    expected_blocked = {
        "V53b_variable_K_tracker",
        "V53c_recursive_third_track",
        "V53d_true_three_speaker_backend",
    }
    if not states["missing"] and (
        len(states["sealed"]) != 47
        or set(states["blocked"]) != expected_blocked
    ):
        raise SuccessorFailure(
            f"final candidate accounting drift: sealed={len(states['sealed'])}, blocked={sorted(states['blocked'])}"
        )
    status = "ALL_CANDIDATES_ACCOUNTED_FOR_BEFORE_A_LABEL_JOIN" if not states["missing"] else "INCOMPLETE"
    print(
        json.dumps(
            {
                "status": status,
                "sealed_count": len(states["sealed"]),
                "blocked_count": len(states["blocked"]),
                "missing": states["missing"],
                "protected_files": master_protected_hashes(master_config()),
                "dataset_a_label_joins": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if states["missing"]:
        raise SuccessorFailure(f"candidates not sealed or blocked: {states['missing']}")


def quantile(values: Sequence[float], probability: float) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if not array.size or not np.isfinite(array).all():
        raise SuccessorFailure("quantile requires finite non-empty values")
    return float(np.quantile(array, float(probability)))


def exact_mcnemar_p(v5_only_correct: int, candidate_only_correct: int) -> float:
    total = int(v5_only_correct) + int(candidate_only_correct)
    if total <= 0:
        return 1.0
    tail = min(int(v5_only_correct), int(candidate_only_correct))
    logs = [
        math.lgamma(total + 1)
        - math.lgamma(index + 1)
        - math.lgamma(total - index + 1)
        - total * math.log(2.0)
        for index in range(tail + 1)
    ]
    maximum = max(logs)
    return min(1.0, 2.0 * math.exp(maximum) * sum(math.exp(value - maximum) for value in logs))


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Return monotone Holm-adjusted p-values for one finite hypothesis family."""

    if not p_values:
        return {}
    ordered = sorted((float(value), str(name)) for name, value in p_values.items())
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value, _ in ordered):
        raise SuccessorFailure("Holm-Bonferroni received an invalid p-value")
    count = len(ordered)
    running = 0.0
    result: dict[str, dict[str, Any]] = {}
    for rank, (value, name) in enumerate(ordered, start=1):
        adjusted = min(1.0, max(running, (count - rank + 1) * value))
        running = adjusted
        result[name] = {
            "raw_p": value,
            "adjusted_p": adjusted,
            "rank": rank,
            "hypotheses": count,
            "alpha": float(alpha),
            "reject_null": bool(adjusted < float(alpha)),
        }
    return result


def metric_rows(
    key_rows: Sequence[dict[str, Any]], texts: dict[str, str]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for key in key_rows:
        row_id = str(key["row_id"])
        split = str(key.get("split") or "")
        if split not in {"pos", "neg"}:
            raise SuccessorFailure(f"unexpected Dataset A split for {row_id}: {split}")
        text = clean_text(texts.get(row_id, ""))
        reference = str(key.get("reference_text") or "") if split == "pos" else ""
        errors, characters = cer_counts(reference, text) if split == "pos" else (0, 0)
        target = normalize_text(reference) if split == "pos" else ""
        result[row_id] = {
            "text": text,
            "errors": int(errors),
            "chars": int(characters),
            "nonempty": bool(normalize_text(text)),
            "exact_correct": normalize_text(text) == target,
        }
    return result


def summarize_a_candidate(
    baseline: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    positive_ids: Sequence[str],
    negative_ids: Sequence[str],
) -> dict[str, Any]:
    reference_characters = sum(int(baseline[row_id]["chars"]) for row_id in positive_ids)
    baseline_errors = sum(int(baseline[row_id]["errors"]) for row_id in positive_ids)
    errors = sum(int(candidate[row_id]["errors"]) for row_id in positive_ids)
    baseline_false_accepts = sum(bool(baseline[row_id]["nonempty"]) for row_id in negative_ids)
    false_accepts = sum(bool(candidate[row_id]["nonempty"]) for row_id in negative_ids)
    helped_characters = sum(
        max(0, int(baseline[row_id]["errors"]) - int(candidate[row_id]["errors"]))
        for row_id in positive_ids
    )
    harmed_characters = sum(
        max(0, int(candidate[row_id]["errors"]) - int(baseline[row_id]["errors"]))
        for row_id in positive_ids
    )
    cer = errors / max(1, reference_characters)
    rr = 1.0 - false_accepts / max(1, len(negative_ids))
    baseline_cer = baseline_errors / max(1, reference_characters)
    baseline_rr = 1.0 - baseline_false_accepts / max(1, len(negative_ids))
    new_false_accepts = false_accepts - baseline_false_accepts
    net_error_reduction = baseline_errors - errors
    trade = None if new_false_accepts <= 0 else net_error_reduction / new_false_accepts
    return {
        "cer": cer,
        "error_characters": errors,
        "reference_characters": reference_characters,
        "rr": rr,
        "negative_false_accepts": false_accepts,
        "equal_weight_quality": 0.5 * (1.0 - cer) + 0.5 * rr,
        "quality_contribution_80_percent": 0.4 * (1.0 - cer) + 0.4 * rr,
        "positive_nonempty": sum(bool(candidate[row_id]["nonempty"]) for row_id in positive_ids),
        "positive_rejected": sum(not bool(candidate[row_id]["nonempty"]) for row_id in positive_ids),
        "baseline_cer": baseline_cer,
        "baseline_error_characters": baseline_errors,
        "baseline_rr": baseline_rr,
        "baseline_false_accepts": baseline_false_accepts,
        "cer_absolute_improvement": baseline_cer - cer,
        "rr_delta": rr - baseline_rr,
        "equal_weight_quality_delta": (
            0.5 * (1.0 - cer) + 0.5 * rr
            - (0.5 * (1.0 - baseline_cer) + 0.5 * baseline_rr)
        ),
        "helped_characters": helped_characters,
        "harmed_characters": harmed_characters,
        "net_error_reduction": net_error_reduction,
        "new_false_accepts": new_false_accepts,
        "error_reduction_per_new_false_accept": trade,
        "positive_rows_improved": sum(
            int(candidate[row_id]["errors"]) < int(baseline[row_id]["errors"])
            for row_id in positive_ids
        ),
        "positive_rows_harmed": sum(
            int(candidate[row_id]["errors"]) > int(baseline[row_id]["errors"])
            for row_id in positive_ids
        ),
        "negative_false_accepts_fixed": sum(
            bool(baseline[row_id]["nonempty"]) and not bool(candidate[row_id]["nonempty"])
            for row_id in negative_ids
        ),
        "negative_false_accepts_added": sum(
            not bool(baseline[row_id]["nonempty"]) and bool(candidate[row_id]["nonempty"])
            for row_id in negative_ids
        ),
    }


def load_cluster_assignments(path: Path, row_ids: Sequence[str]) -> tuple[dict[str, str], dict[str, Any]]:
    rows = read_jsonl(path)
    mapping = {
        str(row.get("row_id") or row.get("id") or ""): str(
            row.get("cluster_id") or row.get("cluster") or row.get("row_id") or row.get("id") or ""
        )
        for row in rows
    }
    resolved = {row_id: mapping.get(row_id) or row_id for row_id in row_ids}
    counts = Counter(resolved.values())
    singleton_count = sum(count == 1 for count in counts.values())
    singleton_fraction = singleton_count / max(1, len(counts))
    warning = (
        "Singleton-heavy cluster assignments: this is a paired cluster-assignment bootstrap, "
        "not verified speaker-cluster bootstrap evidence."
        if singleton_fraction >= 0.50
        else "Cluster assignments are reused as supplied; speaker identity semantics were not independently re-derived."
    )
    return resolved, {
        "rows": len(row_ids),
        "clusters": len(counts),
        "singleton_clusters": singleton_count,
        "singleton_fraction": singleton_fraction,
        "speaker_bootstrap_claim_allowed": False,
        "warning": warning,
    }


def paired_cluster_assignment_bootstrap(
    baseline: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    positive_ids: set[str],
    negative_ids: set[str],
    clusters: dict[str, str],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    names = sorted(set(clusters.values()))
    position = {name: index for index, name in enumerate(names)}
    # chars, baseline errors, candidate errors, negative rows, baseline empty, candidate empty
    stats = np.zeros((len(names), 6), dtype=np.float64)
    for row_id, cluster in clusters.items():
        index = position[cluster]
        if row_id in positive_ids:
            stats[index, 0] += float(baseline[row_id]["chars"])
            stats[index, 1] += float(baseline[row_id]["errors"])
            stats[index, 2] += float(candidate[row_id]["errors"])
        elif row_id in negative_ids:
            stats[index, 3] += 1.0
            stats[index, 4] += float(not bool(baseline[row_id]["nonempty"]))
            stats[index, 5] += float(not bool(candidate[row_id]["nonempty"]))
    rng = np.random.default_rng(int(seed))
    cer_delta: list[float] = []
    rr_delta: list[float] = []
    quality_delta: list[float] = []
    for _ in range(int(replicates)):
        sampled = rng.integers(0, len(names), size=len(names))
        total = stats[sampled].sum(axis=0)
        if total[0] <= 0.0 or total[3] <= 0.0:
            continue
        baseline_cer = total[1] / total[0]
        candidate_cer = total[2] / total[0]
        baseline_rr = total[4] / total[3]
        candidate_rr = total[5] / total[3]
        cer_delta.append(float(candidate_cer - baseline_cer))
        rr_delta.append(float(candidate_rr - baseline_rr))
        quality_delta.append(
            float(0.5 * (1.0 - candidate_cer) + 0.5 * candidate_rr - (0.5 * (1.0 - baseline_cer) + 0.5 * baseline_rr))
        )
    if len(cer_delta) != int(replicates):
        raise SuccessorFailure("cluster bootstrap produced a replicate without both A classes")

    def summary(values: Sequence[float], not_better: Any) -> dict[str, Any]:
        count = sum(bool(not_better(value)) for value in values)
        return {
            "median": quantile(values, 0.5),
            "ci95": [quantile(values, 0.025), quantile(values, 0.975)],
            "p_not_better": (count + 1.0) / (len(values) + 1.0),
        }

    return {
        "method": "paired_cluster_assignment_bootstrap",
        "replicates": int(replicates),
        "seed": int(seed),
        "clusters": len(names),
        "cer_delta_candidate_minus_v5": summary(cer_delta, lambda value: value >= 0.0),
        "rr_delta_candidate_minus_v5": summary(rr_delta, lambda value: value <= 0.0),
        "quality_delta_candidate_minus_v5": summary(quality_delta, lambda value: value <= 0.0),
    }


def _candidate_version(master: dict[str, Any], candidate: str) -> str:
    return next(version for version, names in master["candidates"].items() if candidate in names)


def _lineage_class(candidate: str) -> str:
    if candidate.startswith(("V43r1", "V46r1")):
        return "r1_fixed_historical_diagnostic_text_cache_lineage"
    if candidate.startswith(("V43", "V46")):
        return "technical_fallback_diagnostic_prompt_render_failure"
    if candidate == "V47_history" or candidate.startswith("V44") or candidate == "V45a_family_equal":
        return "historical_diagnostic_text_cache_lineage"
    if candidate == "V47_clean":
        return "competition_clean_branch_candidate"
    if candidate == "V45b_family_external_weight" or candidate.startswith(tuple(f"V{version}" for version in range(48, 57))):
        return "external_frozen_competition_clean_candidate"
    return "diagnostic_lineage"


def _external_gate_for_candidate(cfg: dict[str, Any], candidate: str) -> dict[str, Any]:
    path = external_root(cfg) / "fresh_test/V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
    if not path.is_file():
        return {"status": "NOT_AVAILABLE", "passed": False}
    evaluation = read_json(path)
    row = evaluation.get("candidates", {}).get(candidate)
    if not isinstance(row, dict):
        return {"status": "NOT_APPLICABLE_OR_NOT_EVALUATED", "passed": False}
    metrics = row["metrics"]
    conditions = row["by_condition"]
    clean_recall = float(conditions.get("clean_target_present", {}).get("accept_rate", 0.0))
    complex_names = [
        "wake_contaminated_command_clean",
        "command_overlap",
        "wake_contaminated_command_overlap",
    ]
    complex_recall = min(float(conditions.get(name, {}).get("accept_rate", 0.0)) for name in complex_names)
    gates = {
        "target_absent_fpr_cp95_le_0_01": float(metrics["fpr_cp_upper_95_one_sided"]) <= float(cfg["external_reporting"]["full_gate_fpr_cp_upper_max"]),
        "clean_target_recall_ge_0_97": clean_recall >= float(cfg["external_reporting"]["clean_target_recall_min"]),
        "complex_target_recall_ge_0_90": complex_recall >= float(cfg["external_reporting"]["complex_target_recall_min"]),
    }
    return {
        "status": "PASS" if all(gates.values()) else "NO_GO",
        "passed": all(gates.values()),
        "gates": gates,
        "clean_target_recall": clean_recall,
        "complex_target_recall_min": complex_recall,
        "metrics": metrics,
        "evaluation_receipt_sha256": sha256_file(path),
    }


def _change_category(
    split: str, baseline: dict[str, Any], candidate: dict[str, Any]
) -> str:
    if split == "pos":
        delta = int(candidate["errors"]) - int(baseline["errors"])
        return "improved" if delta < 0 else "harmed" if delta > 0 else "unchanged"
    if bool(baseline["nonempty"]) and not bool(candidate["nonempty"]):
        return "fixed_false_accept"
    if not bool(baseline["nonempty"]) and bool(candidate["nonempty"]):
        return "new_false_accept"
    return "unchanged"


def _pareto_front(metrics: dict[str, dict[str, Any]]) -> list[str]:
    names = sorted(metrics)
    result: list[str] = []
    for name in names:
        current = metrics[name]
        dominated = any(
            other != name
            and float(metrics[other]["cer"]) <= float(current["cer"])
            and float(metrics[other]["rr"]) >= float(current["rr"])
            and (
                float(metrics[other]["cer"]) < float(current["cer"])
                or float(metrics[other]["rr"]) > float(current["rr"])
            )
            for other in names
        )
        if not dominated:
            result.append(name)
    return result


def _label_snapshot(cfg: dict[str, Any], identifiers: Sequence[str], states: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = output_root(cfg) / "dataset_a_evaluation"
    start_path = root / "DATASET_A_LABEL_JOIN_STARTED_RECEIPT.json"
    snapshot_path = root / "dataset_a_join_snapshot.jsonl"
    snapshot_receipt_path = root / "DATASET_A_JOIN_SNAPSHOT_RECEIPT.json"
    key_path = resolve(cfg["dataset_a_inputs"]["evaluation_key"])
    cluster_path = resolve(cfg["dataset_a_inputs"]["cluster_assignments"])
    if start_path.is_file():
        if not snapshot_receipt_path.is_file() or not snapshot_path.is_file():
            raise SuccessorFailure("Dataset A label join started but no atomic snapshot exists; fail closed")
        receipt = read_json(snapshot_receipt_path)
        require_hash(snapshot_path, receipt["snapshot"]["sha256"], "Dataset A joined snapshot")
        rows = read_jsonl(snapshot_path)
        if strict_ids(rows, len(identifiers), "Dataset A joined snapshot") != list(identifiers):
            raise SuccessorFailure("Dataset A joined snapshot order drift")
        return rows, receipt
    state_digest = sha256_text(json.dumps(states, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    start = {
        "schema_version": 1,
        "artifact_type": "V43_V56_DATASET_A_LABEL_JOIN_STARTED_RECEIPT",
        "status": "SINGLE_DATASET_A_LABEL_JOIN_TRANSACTION_STARTED_AFTER_ALL_CANDIDATES_ACCOUNTED",
        "created_at": utc_now(),
        "candidate_states_sha256": state_digest,
        "evaluation_key": {
            "path": str(key_path),
            "expected_sha256_without_prejoin_read": cfg["dataset_a_inputs"]["evaluation_key_sha256"],
        },
        "cluster_assignments": {
            "path": str(cluster_path),
            "expected_sha256_without_prejoin_read": cfg["dataset_a_inputs"]["cluster_assignments_sha256"],
        },
        "dataset_a_label_join_count": 1,
        "protected_files": master_protected_hashes(master_config()),
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "git": git_state(),
    }
    write_json_new(start_path, start)
    require_hash(
        key_path,
        str(cfg["dataset_a_inputs"]["evaluation_key_sha256"]),
        "Dataset A evaluation key at the single label join",
    )
    require_hash(
        cluster_path,
        str(cfg["dataset_a_inputs"]["cluster_assignments_sha256"]),
        "Dataset A cluster assignments at the single label join",
    )
    key_rows = read_jsonl(key_path)
    key_ids = strict_ids(key_rows, len(identifiers), "Dataset A evaluation key")
    if key_ids != list(identifiers):
        raise SuccessorFailure("Dataset A prediction/evaluation-key order mismatch")
    clusters, cluster_summary = load_cluster_assignments(cluster_path, identifiers)
    snapshot_rows = [
        {
            "row_id": row_id,
            "split": str(key["split"]),
            "reference_text": str(key.get("reference_text") or "") if str(key["split"]) == "pos" else "",
            "original_id": str(key.get("original_id") or ""),
            "cluster_id": clusters[row_id],
        }
        for row_id, key in zip(identifiers, key_rows, strict=True)
    ]
    positive = sum(row["split"] == "pos" for row in snapshot_rows)
    negative = sum(row["split"] == "neg" for row in snapshot_rows)
    reference_characters = sum(len(normalize_text(row["reference_text"])) for row in snapshot_rows if row["split"] == "pos")
    reporting = cfg["dataset_a_reporting"]
    expected_contract = (
        int(reporting["positive_rows"]),
        int(reporting["negative_rows"]),
        int(reporting["reference_characters"]),
    )
    if (positive, negative, reference_characters) != expected_contract:
        raise SuccessorFailure(
            f"Dataset A key contract drift: pos={positive}, neg={negative}, chars={reference_characters}"
        )
    snapshot_sha = write_jsonl_new(snapshot_path, snapshot_rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43_V56_DATASET_A_JOIN_SNAPSHOT_RECEIPT",
        "status": "DATASET_A_LABELS_PARSED_ONCE_INTO_ATOMIC_EVALUATION_ONLY_SNAPSHOT",
        "created_at": utc_now(),
        "rows": len(snapshot_rows),
        "positive_rows": positive,
        "negative_rows": negative,
        "reference_characters": reference_characters,
        "snapshot": {"path": str(snapshot_path), "sha256": snapshot_sha},
        "cluster_summary": cluster_summary,
        "label_join_started_receipt_sha256": sha256_file(start_path),
        "dataset_a_label_join_count": 1,
    }
    write_json_new(snapshot_receipt_path, receipt)
    return snapshot_rows, receipt


def _candidate_result_markdown(
    candidate: str,
    lineage: str,
    metrics: dict[str, Any],
    bootstrap: dict[str, Any],
    holm: dict[str, Any],
    gates: dict[str, Any],
    external: dict[str, Any],
) -> str:
    quality = bootstrap["quality_delta_candidate_minus_v5"]
    return (
        f"# {candidate} Dataset A 最终诊断\n\n"
        f"- 证据血缘：`{lineage}`\n"
        f"- CER：`{metrics['error_characters']}/{metrics['reference_characters']} = {metrics['cer']:.10f}`\n"
        f"- RR：`{1.0 - metrics['rr']:.10f}` FPR，`RR = {metrics['rr']:.10f}`；误接受 `{metrics['negative_false_accepts']}` 条\n"
        f"- 等权质量：`{metrics['equal_weight_quality']:.10f}`；相对 V5：`{metrics['equal_weight_quality_delta']:+.10f}`\n"
        f"- paired cluster-assignment bootstrap 质量差 CI95：`[{quality['ci95'][0]:+.10f}, {quality['ci95'][1]:+.10f}]`\n"
        f"- Holm-Bonferroni：原始 `p={holm['raw_p']:.6g}`，校正后 `p={holm['adjusted_p']:.6g}`\n"
        f"- A 诊断门：`{'PASS' if all(gates.values()) else 'NO_GO'}`；外部门：`{external['status']}`\n\n"
        "Dataset A 仅用于所有预注册预测封存后的单次最终诊断；本结果不得反馈修改本轮参数，也不单独证明测试集 B 泛化。\n"
    )


def _blocked_evaluation_artifacts(master: dict[str, Any], candidate: str, status: str) -> dict[str, Any]:
    directory = resolve(master["output_root"]) / _candidate_version(master, candidate) / candidate
    empty_fields = ["row_id", "split", "reference_text", "v5_text", "candidate_text"]
    rows_sha = write_csv_or_verify(directory / "evaluation_rows.csv", [], empty_fields)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43_V56_BLOCKED_CANDIDATE_EVALUATION_RECEIPT",
        "status": "NOT_EVALUATED_PRE_REGISTERED_BLOCK",
        "created_at": utc_now(),
        "candidate": candidate,
        "block_status": status,
        "rows": 0,
        "metrics": None,
        "dataset_a_label_join_count": 1,
        "note": "No CER/RR is fabricated for an unrun or scientifically blocked candidate.",
        "evaluation_rows": {"path": str(directory / "evaluation_rows.csv"), "sha256": rows_sha},
    }
    receipt_sha = write_or_verify_json(
        directory / "evaluation_receipt.json",
        receipt,
        stable_keys=("status", "candidate", "block_status", "rows", "metrics", "note"),
    )
    matrix = [{
        "created_at": receipt["created_at"],
        "candidate": candidate,
        "version": _candidate_version(master, candidate),
        "evaluation_status": receipt["status"],
        "cer": "",
        "rr": "",
        "decision": status,
        "evaluation_receipt_sha256": receipt_sha,
    }]
    matrix_sha = write_csv_or_verify(directory / "experiment_matrix.csv", matrix, list(matrix[0]))
    result = (
        f"# {candidate}\n\n状态：`{status}`。该预注册候选未运行，因此不生成或伪造 CER/RR。\n"
    )
    result_sha = write_text_or_verify(directory / "result.md", result)
    return {"status": receipt["status"], "receipt_sha256": receipt_sha, "matrix_sha256": matrix_sha, "result_sha256": result_sha}


def stage_evaluate_a(_: argparse.Namespace) -> None:
    cfg = config()
    _require_frozen_runner(cfg)
    master = master_config()
    campaign_root = resolve(master["output_root"])
    total_path = campaign_root / "V43_V56_TOTAL_EVALUATION_RECEIPT.json"
    if total_path.is_file():
        total = read_json(total_path)
        print(json.dumps({"status": total["status"], "sealed": len(total["candidates"]), "blocked": len(total["blocked_candidates"])}))
        return
    states = _all_candidate_states(cfg)
    if states["missing"]:
        raise SuccessorFailure(f"all candidates must be sealed or blocked before Dataset A unseal: {states['missing']}")
    expected_blocked = {
        "V53b_variable_K_tracker",
        "V53c_recursive_third_track",
        "V53d_true_three_speaker_backend",
    }
    if len(states["sealed"]) != 47 or set(states["blocked"]) != expected_blocked:
        raise SuccessorFailure(
            f"Dataset A join requires exactly 47 seals and the three registered V53 blocks; "
            f"observed seals={len(states['sealed'])}, blocks={sorted(states['blocked'])}"
        )
    clean_rows = read_jsonl(resolve(cfg["master_campaign"]["clean_manifest"]))
    identifiers = strict_ids(clean_rows, int(master["expected_rows"]), "master clean manifest")
    snapshot_rows, snapshot_receipt = _label_snapshot(cfg, identifiers, states)
    positive_ids = [str(row["row_id"]) for row in snapshot_rows if row["split"] == "pos"]
    negative_ids = [str(row["row_id"]) for row in snapshot_rows if row["split"] == "neg"]
    positive_set, negative_set = set(positive_ids), set(negative_ids)
    clusters = {str(row["row_id"]): str(row["cluster_id"]) for row in snapshot_rows}
    baseline_texts = {str(row["row_id"]): clean_text(row["candidates"]["v5"]) for row in clean_rows}
    baseline = metric_rows(snapshot_rows, baseline_texts)
    baseline_metrics = summarize_a_candidate(baseline, baseline, positive_ids, negative_ids)
    predictions_by_candidate: dict[str, dict[str, str]] = {}
    candidate_maps: dict[str, dict[str, dict[str, Any]]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    bootstraps: dict[str, dict[str, Any]] = {}
    mcnemar: dict[str, dict[str, Any]] = {}
    reporting = cfg["dataset_a_reporting"]
    for candidate in sorted(states["sealed"]):
        directory = campaign_root / _candidate_version(master, candidate) / candidate
        seal = read_json(directory / "prediction_seal_receipt.json")
        prediction_path = Path(seal["prediction"]["path"])
        require_hash(prediction_path, seal["prediction"]["sha256"], f"{candidate} sealed prediction")
        rows = read_jsonl(prediction_path)
        if strict_ids(rows, len(identifiers), f"{candidate} prediction") != identifiers:
            raise SuccessorFailure(f"{candidate} prediction/key order mismatch")
        texts = {str(row["row_id"]): clean_text(row["content"]) for row in rows}
        predictions_by_candidate[candidate] = texts
        candidate_map = metric_rows(snapshot_rows, texts)
        candidate_maps[candidate] = candidate_map
        metrics[candidate] = summarize_a_candidate(baseline, candidate_map, positive_ids, negative_ids)
        bootstraps[candidate] = paired_cluster_assignment_bootstrap(
            baseline,
            candidate_map,
            positive_set,
            negative_set,
            clusters,
            int(reporting["bootstrap_replicates"]),
            int(reporting["bootstrap_seed"]),
        )
        v5_only = candidate_only = 0
        for row_id in identifiers:
            v5_correct = bool(baseline[row_id]["exact_correct"])
            current_correct = bool(candidate_map[row_id]["exact_correct"])
            v5_only += int(v5_correct and not current_correct)
            candidate_only += int(current_correct and not v5_correct)
        mcnemar[candidate] = {
            "v5_only_correct": v5_only,
            "candidate_only_correct": candidate_only,
            "two_sided_exact_p": exact_mcnemar_p(v5_only, candidate_only),
        }
    holm_quality = holm_bonferroni(
        {candidate: values["quality_delta_candidate_minus_v5"]["p_not_better"] for candidate, values in bootstraps.items()}
    )
    holm_cer = holm_bonferroni(
        {candidate: values["cer_delta_candidate_minus_v5"]["p_not_better"] for candidate, values in bootstraps.items()}
    )
    holm_rr = holm_bonferroni(
        {candidate: values["rr_delta_candidate_minus_v5"]["p_not_better"] for candidate, values in bootstraps.items()}
    )
    candidate_results: dict[str, Any] = {}
    total_matrix: list[dict[str, Any]] = []
    git = git_state()
    for candidate in sorted(states["sealed"]):
        directory = campaign_root / _candidate_version(master, candidate) / candidate
        current = candidate_maps[candidate]
        detail_rows: list[dict[str, Any]] = []
        for key in snapshot_rows:
            row_id = str(key["row_id"])
            split = str(key["split"])
            detail_rows.append(
                {
                    "row_id": row_id,
                    "split": split,
                    "original_id": key["original_id"],
                    "cluster_id": key["cluster_id"],
                    "reference_text": key["reference_text"],
                    "v5_text": baseline[row_id]["text"],
                    "candidate_text": current[row_id]["text"],
                    "v5_errors": baseline[row_id]["errors"] if split == "pos" else "",
                    "candidate_errors": current[row_id]["errors"] if split == "pos" else "",
                    "error_delta_candidate_minus_v5": current[row_id]["errors"] - baseline[row_id]["errors"] if split == "pos" else "",
                    "v5_nonempty": int(bool(baseline[row_id]["nonempty"])),
                    "candidate_nonempty": int(bool(current[row_id]["nonempty"])),
                    "v5_exact_correct": int(bool(baseline[row_id]["exact_correct"])),
                    "candidate_exact_correct": int(bool(current[row_id]["exact_correct"])),
                    "change_category": _change_category(split, baseline[row_id], current[row_id]),
                }
            )
        rows_path = directory / "evaluation_rows.csv"
        rows_sha = write_csv_or_verify(rows_path, detail_rows, list(detail_rows[0]))
        metric = metrics[candidate]
        bootstrap = bootstraps[candidate]
        trade = metric["error_reduction_per_new_false_accept"]
        gates = {
            "cer_absolute_improvement_ge_0_03": float(metric["cer_absolute_improvement"]) >= float(reporting["minimum_cer_absolute_improvement"]),
            "rr_ge_0_92": float(metric["rr"]) >= float(reporting["minimum_rr"]),
            "quality_ci_direction_positive": float(bootstrap["quality_delta_candidate_minus_v5"]["ci95"][0]) > 0.0,
            "quality_holm_adjusted_p_lt_0_05": float(holm_quality[candidate]["adjusted_p"]) < 0.05,
            "error_reduction_per_new_false_accept_ge_40_14": metric["new_false_accepts"] <= 0 or (trade is not None and float(trade) >= float(reporting["minimum_error_reduction_per_new_false_accept"])),
        }
        external = _external_gate_for_candidate(cfg, candidate)
        lineage = _lineage_class(candidate)
        a_diagnostic = "PASS" if all(gates.values()) else "NO_GO"
        decision = "A_DIAGNOSTIC_PASS_NO_AUTOMATIC_PROMOTION" if all(gates.values()) else "A_DIAGNOSTIC_NO_GO"
        receipt = {
            "schema_version": 1,
            "artifact_type": "V43_V56_CANDIDATE_DATASET_A_EVALUATION_RECEIPT",
            "status": "A_SHADOW_EVALUATED_ONCE_AFTER_ALL_PRE_REGISTERED_PREDICTION_SEALS",
            "created_at": utc_now(),
            "candidate": candidate,
            "version": _candidate_version(master, candidate),
            "lineage_class": lineage,
            "metrics": metric,
            "paired_cluster_assignment_bootstrap": bootstrap,
            "holm_bonferroni": {
                "quality": holm_quality[candidate],
                "cer": holm_cer[candidate],
                "rr": holm_rr[candidate],
            },
            "mcnemar_exact": mcnemar[candidate],
            "a_diagnostic_gates": gates,
            "a_diagnostic_decision": a_diagnostic,
            "external_gate": external,
            "decision": decision,
            "labels_joined_only_after_every_candidate_was_sealed_or_blocked": True,
            "dataset_a_label_join_count": 1,
            "evaluation_key_sha256": cfg["dataset_a_inputs"]["evaluation_key_sha256"],
            "cluster_assignments_sha256": cfg["dataset_a_inputs"]["cluster_assignments_sha256"],
            "cluster_assignment_summary": snapshot_receipt["cluster_summary"],
            "evaluation_rows": {"path": str(rows_path), "sha256": rows_sha, "rows": len(detail_rows)},
            "prediction_seal_receipt_sha256": sha256_file(directory / "prediction_seal_receipt.json"),
            "successor_protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "protected_files": master_protected_hashes(master),
            "git": git,
        }
        receipt_path = directory / "evaluation_receipt.json"
        receipt_sha = write_or_verify_json(
            receipt_path,
            receipt,
            stable_keys=(
                "status", "candidate", "version", "lineage_class", "metrics",
                "paired_cluster_assignment_bootstrap", "holm_bonferroni", "mcnemar_exact",
                "a_diagnostic_gates", "a_diagnostic_decision", "external_gate", "decision",
                "dataset_a_label_join_count", "evaluation_key_sha256", "cluster_assignments_sha256",
                "cluster_assignment_summary", "evaluation_rows", "prediction_seal_receipt_sha256",
                "successor_protocol_sha256", "runner_sha256", "protected_files",
            ),
        )
        seal = read_json(directory / "prediction_seal_receipt.json")
        runtime = seal.get("runtime", {})
        efficiency_path = directory / "efficiency_receipt.json"
        efficiency = read_json(efficiency_path) if efficiency_path.is_file() else None
        matrix_row = {
            "created_at": receipt["created_at"],
            "git_commit": git["commit"],
            "git_dirty_status_sha256": git["status_sha256"],
            "candidate": candidate,
            "version": receipt["version"],
            "lineage_class": lineage,
            "random_seed": int(reporting["bootstrap_seed"]),
            "data_split": "Dataset_A_single_final_unseal_diagnostic",
            "protocol_sha256": sha256_file(directory / "protocol.json"),
            "model_freeze_sha256": sha256_file(output_root(cfg) / "models/V48_V56_EXTERNAL_MODEL_FREEZE_RECEIPT.json") if candidate.startswith(tuple(f"V{version}" for version in range(48, 57))) or candidate == "V45b_family_external_weight" else "not_applicable_historical_cache",
            "cer": metric["cer"],
            "error_characters": metric["error_characters"],
            "rr": metric["rr"],
            "negative_false_accepts": metric["negative_false_accepts"],
            "equal_weight_quality": metric["equal_weight_quality"],
            "quality_delta_ci95": json.dumps(bootstrap["quality_delta_candidate_minus_v5"]["ci95"]),
            "quality_holm_adjusted_p": holm_quality[candidate]["adjusted_p"],
            "prediction_runtime_seconds": runtime.get("seconds_this_invocation", runtime.get("runtime_seconds", "")),
            "peak_vram": runtime.get("peak_allocated_vram_bytes", runtime.get("peak_vram_allocated_mb", "")),
            "peak_rss": runtime.get("peak_rss_bytes", runtime.get("rss_mb", "")),
            "batch1_efficiency_status": efficiency.get("status") if efficiency else "NOT_MEASURED_OR_NOT_APPLICABLE",
            "external_gate_status": external["status"],
            "a_diagnostic_decision": a_diagnostic,
            "decision": decision,
            "evaluation_receipt_sha256": receipt_sha,
        }
        matrix_sha = write_csv_or_verify(directory / "experiment_matrix.csv", [matrix_row], list(matrix_row))
        result_sha = write_text_or_verify(
            directory / "result.md",
            _candidate_result_markdown(candidate, lineage, metric, bootstrap, holm_quality[candidate], gates, external),
        )
        candidate_results[candidate] = {
            "status": receipt["status"],
            "metrics": metric,
            "a_diagnostic_decision": a_diagnostic,
            "external_gate_status": external["status"],
            "evaluation_receipt": {"path": str(receipt_path), "sha256": receipt_sha},
            "experiment_matrix_sha256": matrix_sha,
            "result_sha256": result_sha,
        }
        total_matrix.append(matrix_row)
    blocked_results = {
        candidate: _blocked_evaluation_artifacts(master, candidate, status)
        for candidate, status in sorted(states["blocked"].items())
    }
    metrics_with_v5 = {"V5": baseline_metrics, **metrics}
    pareto = _pareto_front(metrics_with_v5)
    total_matrix_path = output_root(cfg) / cfg["output"]["experiment_matrix"]
    total_matrix_sha = write_csv_or_verify(total_matrix_path, total_matrix, list(total_matrix[0]))
    total = {
        "schema_version": 1,
        "artifact_type": "V43_V56_TOTAL_DATASET_A_EVALUATION_RECEIPT",
        "status": "ALL_PRE_REGISTERED_RUNNABLE_CANDIDATES_EVALUATED_ONCE_AND_BLOCKS_ACCOUNTED",
        "created_at": utc_now(),
        "dataset_a_label_join_count": 1,
        "labels_joined_only_after_every_candidate_was_sealed_or_blocked": True,
        "v5": baseline_metrics,
        "candidates": candidate_results,
        "blocked_candidates": blocked_results,
        "pareto_front_including_v5": pareto,
        "multiple_testing": {
            "method": "Holm-Bonferroni",
            "hypothesis_families": ["quality_delta", "cer_delta", "rr_delta"],
            "alpha": 0.05,
            "candidate_count": len(candidate_results),
        },
        "cluster_assignment_summary": snapshot_receipt["cluster_summary"],
        "interpretation_boundary": "Dataset A is a one-time final diagnostic across a finite pre-registered family; no A result may change this campaign's parameters or predictions, and A does not prove Dataset B generalization.",
        "evaluation_snapshot_receipt_sha256": sha256_file(output_root(cfg) / "dataset_a_evaluation/DATASET_A_JOIN_SNAPSHOT_RECEIPT.json"),
        "experiment_matrix": {"path": str(total_matrix_path), "sha256": total_matrix_sha, "rows": len(total_matrix)},
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "protected_files": master_protected_hashes(master),
        "git": git,
    }
    write_json_new(total_path, total)
    print(
        json.dumps(
            {
                "status": total["status"],
                "sealed": len(candidate_results),
                "blocked": len(blocked_results),
                "pareto": pareto,
                "dataset_a_label_join_count": 1,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def stage_audit(_: argparse.Namespace) -> None:
    cfg = config()
    value = audit_inputs(cfg)
    print(json.dumps({"status": "AUDIT_PASS", **value}, ensure_ascii=False, indent=2))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in (
        "audit",
        "freeze",
        "prepare-external",
        "external-acoustic",
        "prepare-a-acoustic",
        "a-acoustic",
        "train-freeze",
        "selector",
        "freeze-dev-baseline",
        "seal-external",
        "evaluate-external",
        "seal-a",
        "verify-all",
        "evaluate-a",
    ):
        stages.add_parser(name)
    for name in ("features-tracks", "text-cache"):
        current = stages.add_parser(name)
        current.add_argument("--split", choices=("dev", "fresh_test", "a", "all"), default="all")
    pragmatics = stages.add_parser("pragmatics")
    pragmatics.add_argument("--split", choices=("all",), default="all")
    efficiency = stages.add_parser("benchmark-efficiency")
    efficiency.add_argument("--split", required=True, choices=("fresh_test", "a"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "freeze": stage_freeze,
        "prepare-external": stage_prepare_external,
        "external-acoustic": stage_external_acoustic,
        "prepare-a-acoustic": stage_prepare_a_acoustic,
        "a-acoustic": stage_a_acoustic,
        "features-tracks": stage_features_tracks,
        "text-cache": stage_text_cache,
        "pragmatics": stage_pragmatics,
        "train-freeze": stage_train_freeze,
        "selector": stage_selector,
        "freeze-dev-baseline": stage_freeze_dev_baseline,
        "benchmark-efficiency": stage_benchmark_efficiency,
        "seal-external": stage_seal_external,
        "evaluate-external": stage_evaluate_external,
        "seal-a": stage_seal_a,
        "verify-all": stage_verify_all,
        "evaluate-a": stage_evaluate_a,
    }
    handlers[str(args.stage)](args)


if __name__ == "__main__":
    main()
