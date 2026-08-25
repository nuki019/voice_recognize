"""Role-blind Stage-C wake-bank and command-identity feature construction.

This stage is deliberately label-free.  It consumes the sealed G0 track trace,
the sealed wake FireRed output, and the two speaker-embedding backbones.  It
records the legacy W0/C0 controls plus sufficient raw features for the later
external-dev counterfactual comparison.  It never opens the external role key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from src.metrics import edit_distance, normalize_text


DEFAULT_SPEC = Path("configs/multitrack_semantic_r3_stage_c_acoustic_decisions.json")
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = Path("tests/test_multitrack_semantic_r3_stage_c_acoustic_decisions.py")


class R3Failure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else Path.cwd() / value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with resolve(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(resolve(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with resolve(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def write_bytes_new_or_verify(path: str | Path, payload: bytes) -> str:
    target = resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256_bytes(payload)
    if target.is_file():
        if sha256_file(target) != expected:
            raise R3Failure(f"existing immutable artifact has different bytes: {target}")
        return expected
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, target)
    return expected


def write_json_new(path: str | Path, value: Mapping[str, Any]) -> str:
    payload = (json.dumps(dict(value), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return write_bytes_new_or_verify(path, payload)


def write_jsonl_new(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> str:
    payload = b"".join(canonical_json(row) for row in rows)
    return write_bytes_new_or_verify(path, payload)


def write_npz_new(path: str | Path, **arrays: np.ndarray) -> str:
    target = resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise R3Failure(f"immutable NPZ already exists without a final receipt: {target}")
    temporary = target.with_name(f".{target.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, target)
    return sha256_file(target)


@contextmanager
def writer_lock(root: Path, name: str) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / name
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise R3Failure(f"writer lock exists: {lock}") from error
    try:
        os.write(descriptor, f"pid={os.getpid()} created_at={utc_now()}\n".encode("utf-8"))
        os.close(descriptor)
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=Path.cwd(), check=True, capture_output=True, text=True, encoding="utf-8"
        ).stdout.strip()

    status = run("status", "--short")
    return {
        "branch": run("branch", "--show-current"),
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_lines": len(status.splitlines()) if status else 0,
        "status_sha256": sha256_bytes(status.encode("utf-8")),
    }


def _verify_hash(path: str | Path, expected: str, description: str) -> Path:
    target = resolve(path)
    if not target.is_file():
        raise R3Failure(f"missing {description}: {target}")
    observed = sha256_file(target)
    if observed != str(expected).upper():
        raise R3Failure(f"{description} hash mismatch: {observed} != {expected}")
    return target


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    resolved = resolve(path)
    spec = read_json(resolved)
    if spec.get("artifact_type") != "R3_STAGE_C_ROLE_BLIND_ACOUSTIC_DECISION_SPEC":
        raise R3Failure("unexpected acoustic-decision spec type")
    scope = spec.get("scope", {})
    protected = ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access")
    if any(int(scope.get(key, -1)) != 0 for key in protected):
        raise R3Failure("role/test/A access must remain zero in the role-blind acoustic-decision stage")
    if scope.get("new_CER_RR") is not False or scope.get("formal_default_modified") is not False:
        raise R3Failure("role-blind acoustic decisions cannot claim CER/RR or modify the formal default")
    terminal = spec["inputs"]["nondestructive_text_terminal_receipt"]
    if terminal.get("terminal_id") != "D1_acoustic_admitted_nondestructive_selector":
        raise R3Failure("the destructive D0 text terminal must not be restored")
    return spec, resolved, sha256_file(resolved)


def _verify_static_inputs(spec: Mapping[str, Any]) -> dict[str, Any]:
    observed: dict[str, Any] = {}
    for key in (
        "neutral_manifest",
        "item_index",
        "global_track_manifest",
        "global_track_prototypes",
        "gate_event_trace",
        "gate_trace_receipt",
        "local_track_manifest",
        "wake_asr_freeze_receipt",
        "r2_frozen_config",
        "nondestructive_text_terminal_receipt",
    ):
        entry = spec["inputs"][key]
        path = _verify_hash(entry["path"], entry["sha256"], key)
        observed[key] = {"path": str(path), "sha256": sha256_file(path)}
    for key in ("campp_receipt", "eres2netv2_receipt"):
        entry = spec["inputs"]["local_embeddings"][key]
        path = _verify_hash(entry["path"], entry["sha256"], key)
        receipt = read_json(path)
        if receipt.get("status") != entry["required_status"]:
            raise R3Failure(f"{key} status mismatch: {receipt.get('status')}")
        if int(receipt.get("rows", -1)) != int(spec["inputs"]["local_embeddings"]["rows"]):
            raise R3Failure(f"{key} row-count mismatch")
        observed[key] = {"path": str(path), "sha256": sha256_file(path)}
    gate_receipt = read_json(spec["inputs"]["gate_trace_receipt"]["path"])
    if gate_receipt.get("status") != spec["inputs"]["gate_trace_receipt"]["required_status"]:
        raise R3Failure("gate trace is not a complete role-blind seal")
    if int(gate_receipt.get("role_key_access", -1)) != 0:
        raise R3Failure("gate trace reports role-key access")
    terminal = read_json(spec["inputs"]["nondestructive_text_terminal_receipt"]["path"])
    if terminal.get("terminal_id") != spec["inputs"]["nondestructive_text_terminal_receipt"]["terminal_id"]:
        raise R3Failure("nondestructive text terminal binding drift")
    for path, expected in spec["protected_files"].items():
        _verify_hash(path, expected, f"protected file {path}")
    return observed


def _verify_wake_asr(spec: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    entry = spec["inputs"]["wake_asr_receipt"]
    path = resolve(entry["path"])
    if not path.is_file():
        raise R3Failure("full wake ASR receipt does not exist yet")
    receipt = read_json(path)
    if receipt.get("status") != entry["required_status"]:
        raise R3Failure(f"wake ASR is not complete: {receipt.get('status')}")
    if int(receipt.get("rows", -1)) != int(entry["rows"]):
        raise R3Failure("wake ASR row-count mismatch")
    if int(receipt.get("error_rows", -1)) != int(entry["error_rows"]):
        raise R3Failure("wake ASR contains technical error rows")
    raw = receipt.get("raw_output", {})
    raw_path = _verify_hash(raw["path"], raw["sha256"], "wake ASR raw output")
    rows = read_jsonl(raw_path)
    if len(rows) != int(entry["rows"]):
        raise R3Failure("wake ASR raw row-count mismatch")
    return receipt, rows


def forbidden_key_hits(value: Any, forbidden: set[str]) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if str(key).casefold() in forbidden:
                hits.add(str(key))
            hits.update(forbidden_key_hits(nested, forbidden))
    elif isinstance(value, list):
        for nested in value:
            hits.update(forbidden_key_hits(nested, forbidden))
    return hits


def normalized_similarity(reference: str, hypothesis: str) -> float:
    left = normalize_text(reference)
    right = normalize_text(hypothesis)
    if not left or not right:
        return 0.0
    return max(0.0, 1.0 - edit_distance(left, right) / max(len(left), len(right), 1))


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else -1.0


def _bank_backbone_similarity(vector: np.ndarray, bank: np.ndarray) -> float:
    values = np.asarray(bank, dtype=np.float32)
    if values.size == 0 or values.shape[0] == 0:
        return -1.0
    vector = np.asarray(vector, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1) * max(float(np.linalg.norm(vector)), 1e-12)
    scores = np.divide(values @ vector, norms, out=np.full(values.shape[0], -1.0), where=norms > 1e-12)
    return float(np.max(scores))


def bank_similarity_details(
    campp: np.ndarray, eres2netv2: np.ndarray, bank_campp: np.ndarray, bank_eres2netv2: np.ndarray
) -> dict[str, float]:
    cam = _bank_backbone_similarity(campp, bank_campp)
    eres = _bank_backbone_similarity(eres2netv2, bank_eres2netv2)
    return {"campp": cam, "eres2netv2": eres, "dual_min": min(cam, eres)}


def select_wake_candidates(
    candidates: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scored: list[dict[str, Any]] = []
    for source in candidates:
        row = dict(source)
        coverage = float(row["wake_phrase_coverage"])
        stability = float(row["speaker_stability"])
        row["wake_score"] = float(cfg["coverage_weight"]) * coverage + float(cfg["stability_weight"]) * stability
        row["W0_char_pass"] = coverage >= float(cfg["normalized_edit_similarity_minimum"])
        row["W_stability_pass"] = stability >= float(cfg["speaker_stability_minimum"])
        row["W0_control_eligible"] = bool(
            row["W0_char_pass"] and row["W_stability_pass"] and str(row.get("asr_status")) == "ok"
        )
        scored.append(row)
    carriers = [row for row in scored if row["W0_control_eligible"]]
    carriers.sort(key=lambda row: (-float(row["wake_score"]), str(row["global_track_id"])))
    selected = carriers[:1]
    maximum = int(cfg["maximum_target_tracks"])
    if len(carriers) >= 2:
        margin = float(carriers[0]["wake_score"]) - float(carriers[1]["wake_score"])
        if margin < float(cfg["retain_top2_score_margin_below"]):
            selected = carriers[:maximum]
    selected_ids = {str(row["global_track_id"]) for row in selected}
    interferers = [
        row
        for row in scored
        if str(row["global_track_id"]) not in selected_ids
        and float(row["speaker_stability"]) >= float(cfg["speaker_stability_minimum"])
    ]
    interferers.sort(key=lambda row: (-float(row["speaker_stability"]), str(row["global_track_id"])))
    return selected, interferers[: int(cfg["maximum_interferer_tracks"])]


def longest_consecutive(indices: Sequence[int]) -> int:
    longest = current = 0
    previous: int | None = None
    for value in sorted(set(map(int, indices))):
        current = current + 1 if previous is not None and value == previous + 1 else 1
        longest = max(longest, current)
        previous = value
    return longest


def command_candidate_features(
    *,
    global_row: Mapping[str, Any],
    campp: np.ndarray,
    eres2netv2: np.ndarray,
    target_campp: np.ndarray,
    target_eres2netv2: np.ndarray,
    interferer_campp: np.ndarray,
    interferer_eres2netv2: np.ndarray,
    total_windows: int,
    node_features: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    target = bank_similarity_details(campp, eres2netv2, target_campp, target_eres2netv2)
    interferer = bank_similarity_details(campp, eres2netv2, interferer_campp, interferer_eres2netv2)
    target_value = float(target["dual_min"])
    interferer_value = float(interferer["dual_min"])
    identity_pass = target_value >= float(cfg["target_similarity_minimum"])
    margin_pass = interferer_value < target_value + float(cfg["interferer_over_target_margin"])
    score = target_value
    if interferer_value >= -0.5:
        score -= float(cfg["interferer_beta"]) * interferer_value
    consecutive = longest_consecutive(global_row["window_indices"])
    persistence_pass = total_windows == 1 or consecutive >= int(cfg["minimum_adjacent_support_windows"])
    values = sorted((float(row["target_dual_min"]) for row in node_features), reverse=True)
    topk: dict[str, float] = {}
    for k in map(int, cfg["topk_values"]):
        chosen = values[: min(k, len(values))]
        topk[str(k)] = float(sum(chosen) / len(chosen)) if chosen else -1.0
    return {
        "global_track_id": str(global_row["global_track_id"]),
        "node_count": int(global_row["node_count"]),
        "window_indices": list(map(int, global_row["window_indices"])),
        "longest_consecutive_windows": consecutive,
        "prototype_target_campp": float(target["campp"]),
        "prototype_target_eres2netv2": float(target["eres2netv2"]),
        "prototype_target_dual_min": target_value,
        "prototype_interferer_campp": float(interferer["campp"]),
        "prototype_interferer_eres2netv2": float(interferer["eres2netv2"]),
        "prototype_interferer_dual_min": interferer_value,
        "control_score": score,
        "C0_identity_pass": identity_pass,
        "C1_interferer_pass": margin_pass,
        "C2_persistence_pass": persistence_pass,
        "C2_global_control_accepted": bool(identity_pass and margin_pass and persistence_pass),
        "node_target_topk_mean": topk,
        "node_target_mean": float(sum(values) / len(values)) if values else -1.0,
        "node_target_min": float(min(values)) if values else -1.0,
    }


def _edge_lookup_value(edges: Mapping[tuple[str, str], float], left: str, right: str) -> float:
    value = edges.get((left, right))
    return float(value) if value is not None else -math.inf


def c0_legacy_dp(
    nodes: Sequence[Mapping[str, Any]],
    total_windows: int,
    edges: Mapping[tuple[str, str], float],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    by_window: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_window[int(node["window_index"])].append(node)
    beam: list[tuple[float, tuple[Mapping[str, Any] | None, ...]]] = [(0.0, tuple())]
    for window_index in range(total_windows):
        options: list[Mapping[str, Any] | None] = [None]
        options.extend(
            sorted(
                (row for row in by_window.get(window_index, []) if bool(row["C0_node_valid"])),
                key=lambda row: str(row["track_id"]),
            )
        )
        expanded: list[tuple[float, tuple[Mapping[str, Any] | None, ...]]] = []
        for score, path in beam:
            previous = path[-1] if path else None
            for option in options:
                value = score
                if option is None:
                    if previous is not None:
                        value -= float(cfg["death_penalty"])
                else:
                    value += float(option["control_score"]) - float(cfg["target_similarity_minimum"])
                    if previous is None:
                        value -= float(cfg["birth_penalty"])
                    else:
                        link = _edge_lookup_value(edges, str(previous["track_id"]), str(option["track_id"]))
                        if not math.isfinite(link):
                            continue
                        value += link
                expanded.append((value, (*path, option)))
        expanded.sort(
            key=lambda item: (
                -item[0],
                tuple("" if row is None else str(row["track_id"]) for row in item[1]),
            )
        )
        beam = expanded[: int(cfg["beam_width"])]
    ranked: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for score, path in beam:
        states = tuple("OFF" if row is None else str(row["track_id"]) for row in path)
        if states in seen:
            continue
        seen.add(states)
        longest = current = 0
        previous: Mapping[str, Any] | None = None
        for row in path:
            if row is not None and previous is not None:
                link = _edge_lookup_value(edges, str(previous["track_id"]), str(row["track_id"]))
                current = current + 1 if link >= 0.0 else 1
            elif row is not None:
                current = 1
            else:
                current = 0
            longest = max(longest, current)
            previous = row
        accepted = any(row is not None for row in path) and (
            total_windows == 1 or longest >= int(cfg["minimum_adjacent_support_windows"])
        )
        ranked.append(
            {
                "score": float(score),
                "accepted": bool(accepted),
                "states": [None if row is None else str(row["track_id"]) for row in path],
                "persistent_support_windows": longest,
            }
        )
        if len(ranked) == 2:
            break
    while len(ranked) < 2:
        ranked.append(
            {
                "score": None,
                "accepted": False,
                "states": [None] * total_windows,
                "persistent_support_windows": 0,
            }
        )
    second_score = ranked[1]["score"]
    margin = float(ranked[0]["score"] - second_score) if second_score is not None else None
    return {
        "accepted": bool(ranked[0]["accepted"]),
        "ambiguous": bool(
            ranked[0]["accepted"] and margin is not None and margin < float(cfg["top1_top2_path_margin"])
        ),
        "path_margin": margin,
        "paths": ranked,
    }


def _load_prototypes(spec: Mapping[str, Any], global_rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    entry = spec["inputs"]["global_track_prototypes"]
    with np.load(resolve(entry["path"]), allow_pickle=False) as payload:
        ids = payload["global_track_ids"].astype(str)
        campp = payload["campp"].astype(np.float32)
        eres = payload["eres2netv2"].astype(np.float32)
    expected_ids = np.asarray([str(row["global_track_id"]) for row in global_rows])
    if not np.array_equal(ids, expected_ids):
        raise R3Failure("global prototype ID order drift")
    expected_shape = (int(entry["rows"]), int(entry["dimension"]))
    if campp.shape != expected_shape or eres.shape != expected_shape:
        raise R3Failure("global prototype shape drift")
    if not np.isfinite(campp).all() or not np.isfinite(eres).all():
        raise R3Failure("nonfinite global prototype")
    return campp, eres


def _load_embedding_receipt(entry: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    receipt = read_json(entry["path"])
    ids: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for shard in receipt["shards"]:
        path = _verify_hash(shard["path"], shard["sha256"], "embedding shard")
        with np.load(path, allow_pickle=False) as payload:
            ids.append(payload["ids"].astype(str))
            values.append(payload["embeddings"].astype(np.float32))
    return np.concatenate(ids), np.concatenate(values)


def _load_local_embeddings(
    spec: Mapping[str, Any], local_rows: Sequence[Mapping[str, Any]]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    local = spec["inputs"]["local_embeddings"]
    cam_ids, campp = _load_embedding_receipt(local["campp_receipt"])
    eres_ids, eres = _load_embedding_receipt(local["eres2netv2_receipt"])
    expected = np.asarray([str(row["track_id"]) for row in local_rows])
    if not np.array_equal(cam_ids, expected) or not np.array_equal(eres_ids, expected):
        raise R3Failure("local embedding ID order drift")
    shape = (int(local["rows"]), int(local["dimension"]))
    if campp.shape != shape or eres.shape != shape:
        raise R3Failure("local embedding shape drift")
    if not np.isfinite(campp).all() or not np.isfinite(eres).all():
        raise R3Failure("nonfinite local embedding")
    return campp, eres, {str(value): index for index, value in enumerate(expected.tolist())}


def _load_command_edges(path: str | Path, command_items: set[str]) -> dict[tuple[str, str], float]:
    result: dict[tuple[str, str], float] = {}
    with resolve(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event_type") != "cross_window_edge" or str(row.get("item_id")) not in command_items:
                continue
            key = (str(row["left_track_id"]), str(row["right_track_id"]))
            if key in result:
                raise R3Failure(f"duplicate cross-window edge: {key}")
            result[key] = float(row["G0_legacy_link_score"])
    return result


def _build_wake_bank(
    *,
    spec: Mapping[str, Any],
    item_rows: Sequence[Mapping[str, Any]],
    global_rows: Sequence[Mapping[str, Any]],
    global_campp: np.ndarray,
    global_eres: np.ndarray,
    asr_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    wake_items = [row for row in item_rows if row["stream"] == "wake"]
    if len(wake_items) != int(spec["inputs"]["item_index"]["wake_rows"]):
        raise R3Failure("wake item-count mismatch")
    index_by_global = {str(row["global_track_id"]): index for index, row in enumerate(global_rows)}
    globals_by_item: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in global_rows:
        if row["stream"] == "wake":
            globals_by_item[str(row["item_id"])].append(row)
    asr = {str(row["global_track_id"]): row for row in asr_rows}
    expected_asr = {str(row["global_track_id"]) for row in global_rows if row["stream"] == "wake"}
    if set(asr) != expected_asr:
        raise R3Failure("wake ASR/global-track ID coverage mismatch")
    maximum_target = int(spec["wake_control"]["maximum_target_tracks"])
    maximum_interferer = int(spec["wake_control"]["maximum_interferer_tracks"])
    dimension = int(spec["inputs"]["global_track_prototypes"]["dimension"])
    count = len(wake_items)
    target_count = np.zeros(count, dtype=np.int8)
    interferer_count = np.zeros(count, dtype=np.int8)
    target_campp = np.zeros((count, maximum_target, dimension), dtype=np.float32)
    target_eres = np.zeros((count, maximum_target, dimension), dtype=np.float32)
    interferer_campp = np.zeros((count, maximum_interferer, dimension), dtype=np.float32)
    interferer_eres = np.zeros((count, maximum_interferer, dimension), dtype=np.float32)
    selected_ids = np.full((count, maximum_target), "", dtype="<U37")
    interferer_ids = np.full((count, maximum_interferer), "", dtype="<U37")
    traces: list[dict[str, Any]] = []
    banks: dict[str, dict[str, Any]] = {}
    for item_index, item in enumerate(wake_items):
        item_id = str(item["item_id"])
        case_id = str(item["case_id"])
        candidates: list[dict[str, Any]] = []
        for global_row in globals_by_item.get(item_id, []):
            global_id = str(global_row["global_track_id"])
            asr_row = asr[global_id]
            if set(asr_row) != {
                "global_track_id",
                "item_id",
                "text",
                "status",
                "batch_size",
                "latency_ms_amortized",
            }:
                raise R3Failure("wake ASR schema drift")
            if str(asr_row["item_id"]) != item_id:
                raise R3Failure("wake ASR item mapping drift")
            stability = float(global_row["dual_embedding_min_stability"])
            candidates.append(
                {
                    "global_track_id": global_id,
                    "node_count": int(global_row["node_count"]),
                    "window_indices": list(map(int, global_row["window_indices"])),
                    "wake_phrase_coverage": normalized_similarity(str(item["wake_text"]), str(asr_row["text"])),
                    "speaker_stability": stability,
                    "asr_text": str(asr_row["text"]),
                    "asr_status": str(asr_row["status"]),
                    "prototype_index": index_by_global[global_id],
                }
            )
        selected, interferers = select_wake_candidates(candidates, spec["wake_control"])
        for slot, row in enumerate(selected):
            prototype_index = int(row["prototype_index"])
            target_campp[item_index, slot] = global_campp[prototype_index]
            target_eres[item_index, slot] = global_eres[prototype_index]
            selected_ids[item_index, slot] = str(row["global_track_id"])
        for slot, row in enumerate(interferers):
            prototype_index = int(row["prototype_index"])
            interferer_campp[item_index, slot] = global_campp[prototype_index]
            interferer_eres[item_index, slot] = global_eres[prototype_index]
            interferer_ids[item_index, slot] = str(row["global_track_id"])
        target_count[item_index] = len(selected)
        interferer_count[item_index] = len(interferers)
        cleaned = []
        selected_set = {str(row["global_track_id"]) for row in selected}
        interferer_set = {str(row["global_track_id"]) for row in interferers}
        for row in candidates:
            value = {key: nested for key, nested in row.items() if key != "prototype_index"}
            value["wake_score"] = float(spec["wake_control"]["coverage_weight"]) * float(
                value["wake_phrase_coverage"]
            ) + float(spec["wake_control"]["stability_weight"]) * float(value["speaker_stability"])
            value["W0_char_pass"] = value["wake_phrase_coverage"] >= float(
                spec["wake_control"]["normalized_edit_similarity_minimum"]
            )
            value["W_stability_pass"] = value["speaker_stability"] >= float(
                spec["wake_control"]["speaker_stability_minimum"]
            )
            value["W0_control_eligible"] = bool(
                value["W0_char_pass"] and value["W_stability_pass"] and value["asr_status"] == "ok"
            )
            value["W0_selected_target"] = str(value["global_track_id"]) in selected_set
            value["W0_selected_interferer"] = str(value["global_track_id"]) in interferer_set
            cleaned.append(value)
        cleaned.sort(key=lambda row: str(row["global_track_id"]))
        trace = {
            "case_id": case_id,
            "wake_item_id": item_id,
            "wake_text": str(item["wake_text"]),
            "global_track_count": len(candidates),
            "W0_target_bank_size": len(selected),
            "W0_interferer_bank_size": len(interferers),
            "W0_selected_target_track_ids": sorted(selected_set),
            "W0_selected_interferer_track_ids": sorted(interferer_set),
            "tracks": cleaned,
        }
        traces.append(trace)
        banks[case_id] = {
            "case_index": item_index,
            "target_count": len(selected),
            "interferer_count": len(interferers),
            "target_campp": target_campp[item_index, : len(selected)],
            "target_eres2netv2": target_eres[item_index, : len(selected)],
            "interferer_campp": interferer_campp[item_index, : len(interferers)],
            "interferer_eres2netv2": interferer_eres[item_index, : len(interferers)],
        }
    arrays = {
        "case_ids": np.asarray([str(row["case_id"]) for row in wake_items]),
        "wake_item_ids": np.asarray([str(row["item_id"]) for row in wake_items]),
        "target_count": target_count,
        "target_campp": target_campp,
        "target_eres2netv2": target_eres,
        "target_global_track_ids": selected_ids,
        "interferer_count": interferer_count,
        "interferer_campp": interferer_campp,
        "interferer_eres2netv2": interferer_eres,
        "interferer_global_track_ids": interferer_ids,
    }
    return traces, banks, arrays


def _build_command_trace(
    *,
    spec: Mapping[str, Any],
    item_rows: Sequence[Mapping[str, Any]],
    global_rows: Sequence[Mapping[str, Any]],
    global_campp: np.ndarray,
    global_eres: np.ndarray,
    local_rows: Sequence[Mapping[str, Any]],
    local_campp: np.ndarray,
    local_eres: np.ndarray,
    local_index: Mapping[str, int],
    banks: Mapping[str, Mapping[str, Any]],
    edges: Mapping[tuple[str, str], float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    command_items = [row for row in item_rows if row["stream"] == "command"]
    if len(command_items) != int(spec["inputs"]["item_index"]["command_rows"]):
        raise R3Failure("command item-count mismatch")
    item_by_id = {str(row["item_id"]): row for row in command_items}
    globals_by_item: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(global_rows):
        if row["stream"] == "command":
            globals_by_item[str(row["item_id"])].append((index, row))
    locals_by_item: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in local_rows:
        item_id = str(row["item_id"])
        if item_id in item_by_id:
            locals_by_item[item_id].append(row)
    node_rows: list[dict[str, Any]] = []
    command_rows: list[dict[str, Any]] = []
    for item in command_items:
        item_id = str(item["item_id"])
        case_id = str(item["case_id"])
        bank = banks[case_id]
        target_count = int(bank["target_count"])
        interferer_count = int(bank["interferer_count"])
        target_cam = np.asarray(bank["target_campp"], dtype=np.float32)
        target_eres = np.asarray(bank["target_eres2netv2"], dtype=np.float32)
        interferer_cam = np.asarray(bank["interferer_campp"], dtype=np.float32)
        interferer_eres = np.asarray(bank["interferer_eres2netv2"], dtype=np.float32)
        local_values = sorted(
            locals_by_item.get(item_id, []), key=lambda row: (int(row["window_index"]), int(row["local_track_id"]))
        )
        total_windows = max((int(row["window_index"]) for row in local_values), default=-1) + 1
        if total_windows <= 0:
            raise R3Failure(f"command item has no local windows: {item_id}")
        item_nodes: list[dict[str, Any]] = []
        for local in local_values:
            track_id = str(local["track_id"])
            index = int(local_index[track_id])
            target = bank_similarity_details(local_campp[index], local_eres[index], target_cam, target_eres)
            interferer = bank_similarity_details(
                local_campp[index], local_eres[index], interferer_cam, interferer_eres
            )
            target_value = float(target["dual_min"])
            interferer_value = float(interferer["dual_min"])
            identity_pass = target_value >= float(spec["command_control"]["target_similarity_minimum"])
            margin_pass = interferer_value < target_value + float(
                spec["command_control"]["interferer_over_target_margin"]
            )
            score = target_value
            if interferer_value >= -0.5:
                score -= float(spec["command_control"]["interferer_beta"]) * interferer_value
            value = {
                "case_id": case_id,
                "command_item_id": item_id,
                "track_id": track_id,
                "window_index": int(local["window_index"]),
                "local_track_id": int(local["local_track_id"]),
                "activity_seconds": float(local["activity_seconds"]),
                "target_campp": float(target["campp"]),
                "target_eres2netv2": float(target["eres2netv2"]),
                "target_dual_min": target_value,
                "interferer_campp": float(interferer["campp"]),
                "interferer_eres2netv2": float(interferer["eres2netv2"]),
                "interferer_dual_min": interferer_value,
                "C0_identity_pass": identity_pass,
                "C1_interferer_pass": margin_pass,
                "C0_node_valid": bool(identity_pass and margin_pass),
                "control_score": score,
            }
            item_nodes.append(value)
            node_rows.append(value)
        c0 = c0_legacy_dp(item_nodes, total_windows, edges, spec["command_control"])
        nodes_by_track = {str(row["track_id"]): row for row in item_nodes}
        candidates: list[dict[str, Any]] = []
        for prototype_index, global_row in globals_by_item.get(item_id, []):
            member_features = [nodes_by_track[node_id] for node_id in global_row["node_ids"]]
            candidates.append(
                command_candidate_features(
                    global_row=global_row,
                    campp=global_campp[prototype_index],
                    eres2netv2=global_eres[prototype_index],
                    target_campp=target_cam,
                    target_eres2netv2=target_eres,
                    interferer_campp=interferer_cam,
                    interferer_eres2netv2=interferer_eres,
                    total_windows=total_windows,
                    node_features=member_features,
                    cfg=spec["command_control"],
                )
            )
        candidates.sort(key=lambda row: (-float(row["control_score"]), str(row["global_track_id"])))
        accepted = [row for row in candidates if row["C2_global_control_accepted"]]
        second_score = float(candidates[1]["control_score"]) if len(candidates) >= 2 else None
        global_margin = float(candidates[0]["control_score"] - second_score) if second_score is not None else None
        command_rows.append(
            {
                "case_id": case_id,
                "command_item_id": item_id,
                "duration_seconds": float(item["duration_seconds"]),
                "window_count": total_windows,
                "W0_target_bank_size": target_count,
                "W0_interferer_bank_size": interferer_count,
                "C0_legacy_local_dp": c0,
                "C2_global_control_accepted": bool(accepted),
                "C2_global_selected_track_id": str(accepted[0]["global_track_id"]) if accepted else None,
                "C2_global_path_margin": global_margin,
                "C_top2_ambiguous": bool(
                    accepted
                    and global_margin is not None
                    and global_margin < float(spec["command_control"]["top1_top2_path_margin"])
                ),
                "global_track_count": len(candidates),
                "global_tracks": candidates,
            }
        )
    return node_rows, command_rows


def synthetic_smoke(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    """Exercise the complete static-data join without consuming partial ASR output."""
    spec, resolved, spec_sha = load_spec(spec_path)
    root = resolve(spec["execution"]["output_root"])
    receipt_path = root / spec["execution"]["smoke_receipt"]
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing synthetic smoke binds a different spec")
        if receipt.get("runner_sha256") != sha256_file(RUNNER_PATH):
            raise R3Failure("runner changed after synthetic smoke")
        if receipt.get("tests_sha256") != sha256_file(TEST_PATH):
            raise R3Failure("tests changed after synthetic smoke")
        return receipt
    started = time.perf_counter()
    with writer_lock(root, f"SMOKE_{spec['execution']['writer_lock']}"):
        observed = _verify_static_inputs(spec)
        neutral_rows = read_jsonl(spec["inputs"]["neutral_manifest"]["path"])
        item_rows = read_jsonl(spec["inputs"]["item_index"]["path"])
        global_rows = read_jsonl(spec["inputs"]["global_track_manifest"]["path"])
        local_rows = read_jsonl(spec["inputs"]["local_track_manifest"]["path"])
        if len(neutral_rows) != int(spec["inputs"]["neutral_manifest"]["rows"]):
            raise R3Failure("synthetic smoke neutral row-count mismatch")
        wake_text = {str(row["item_id"]): str(row["wake_text"]) for row in item_rows if row["stream"] == "wake"}
        seen_wake_items: set[str] = set()
        synthetic_asr: list[dict[str, Any]] = []
        for row in global_rows:
            if row["stream"] != "wake":
                continue
            item_id = str(row["item_id"])
            first = item_id not in seen_wake_items
            seen_wake_items.add(item_id)
            synthetic_asr.append(
                {
                    "global_track_id": str(row["global_track_id"]),
                    "item_id": item_id,
                    "text": wake_text[item_id] if first else "",
                    "status": "ok",
                    "batch_size": 1,
                    "latency_ms_amortized": 0.0,
                }
            )
        global_campp, global_eres = _load_prototypes(spec, global_rows)
        wake_rows, banks, _ = _build_wake_bank(
            spec=spec,
            item_rows=item_rows,
            global_rows=global_rows,
            global_campp=global_campp,
            global_eres=global_eres,
            asr_rows=synthetic_asr,
        )
        local_campp, local_eres, local_index = _load_local_embeddings(spec, local_rows)
        command_items = {str(row["item_id"]) for row in item_rows if row["stream"] == "command"}
        edges = _load_command_edges(spec["inputs"]["gate_event_trace"]["path"], command_items)
        node_rows, command_rows = _build_command_trace(
            spec=spec,
            item_rows=item_rows,
            global_rows=global_rows,
            global_campp=global_campp,
            global_eres=global_eres,
            local_rows=local_rows,
            local_campp=local_campp,
            local_eres=local_eres,
            local_index=local_index,
            banks=banks,
            edges=edges,
        )
        forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
        hits = forbidden_key_hits([*wake_rows, *node_rows, *command_rows], forbidden)
        if hits:
            raise R3Failure(f"forbidden keys in synthetic smoke: {sorted(hits)}")
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_ACOUSTIC_DECISION_SYNTHETIC_SMOKE_RECEIPT",
            "status": "FULL_STATIC_JOIN_SYNTHETIC_SMOKE_PASS",
            "created_at": utc_now(),
            "execution_spec": {"path": str(resolved), "sha256": spec_sha},
            "execution_spec_sha256": spec_sha,
            "runner_sha256": sha256_file(RUNNER_PATH),
            "tests_sha256": sha256_file(TEST_PATH),
            "input_evidence": observed,
            "wake_cases": len(wake_rows),
            "command_cases": len(command_rows),
            "command_local_nodes": len(node_rows),
            "command_edges": len(edges),
            "synthetic_asr_only": True,
            "partial_wake_asr_read": False,
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(receipt_path, receipt)
        return receipt


def freeze(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, resolved, spec_sha = load_spec(spec_path)
    root = resolve(spec["execution"]["output_root"])
    receipt_path = root / spec["execution"]["freeze_receipt"]
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing acoustic-decision freeze binds a different spec")
        return receipt
    smoke_path = root / spec["execution"]["smoke_receipt"]
    if not smoke_path.is_file():
        raise R3Failure("synthetic full-static-join smoke must pass before freeze")
    smoke = read_json(smoke_path)
    if smoke.get("status") != "FULL_STATIC_JOIN_SYNTHETIC_SMOKE_PASS":
        raise R3Failure("synthetic acoustic-decision smoke did not pass")
    if smoke.get("execution_spec_sha256") != spec_sha:
        raise R3Failure("synthetic smoke/spec mismatch")
    if smoke.get("runner_sha256") != sha256_file(RUNNER_PATH) or smoke.get("tests_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("code or tests changed after synthetic smoke")
    observed = _verify_static_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_ACOUSTIC_DECISION_FREEZE_RECEIPT",
        "status": "FROZEN_BEFORE_FULL_ROLE_BLIND_ACOUSTIC_DECISIONS",
        "created_at": utc_now(),
        "execution_spec": {"path": str(resolved), "sha256": spec_sha},
        "execution_spec_sha256": spec_sha,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "tests_sha256": sha256_file(TEST_PATH),
        "smoke_receipt": {"path": str(smoke_path), "sha256": sha256_file(smoke_path)},
        "static_inputs": observed,
        "protected_files": {key: sha256_file(key) for key in spec["protected_files"]},
        "git": _git_state(),
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    write_json_new(receipt_path, receipt)
    return receipt


def run(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, resolved, spec_sha = load_spec(spec_path)
    root = resolve(spec["execution"]["output_root"])
    final_path = root / spec["execution"]["receipt"]
    if final_path.is_file():
        receipt = read_json(final_path)
        if receipt.get("execution_spec_sha256") != spec_sha:
            raise R3Failure("existing acoustic-decision receipt binds a different spec")
        return receipt
    freeze_path = root / spec["execution"]["freeze_receipt"]
    if not freeze_path.is_file():
        raise R3Failure("freeze the acoustic-decision stage before running it")
    freeze_receipt = read_json(freeze_path)
    if freeze_receipt.get("execution_spec_sha256") != spec_sha:
        raise R3Failure("acoustic-decision freeze/spec mismatch")
    if freeze_receipt.get("runner_sha256") != sha256_file(RUNNER_PATH):
        raise R3Failure("runner changed after acoustic-decision freeze")
    if freeze_receipt.get("tests_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("tests changed after acoustic-decision freeze")
    started = time.perf_counter()
    with writer_lock(root, str(spec["execution"]["writer_lock"])):
        observed = _verify_static_inputs(spec)
        wake_receipt, asr_rows = _verify_wake_asr(spec)
        neutral_rows = read_jsonl(spec["inputs"]["neutral_manifest"]["path"])
        item_rows = read_jsonl(spec["inputs"]["item_index"]["path"])
        global_rows = read_jsonl(spec["inputs"]["global_track_manifest"]["path"])
        local_rows = read_jsonl(spec["inputs"]["local_track_manifest"]["path"])
        if len(neutral_rows) != int(spec["inputs"]["neutral_manifest"]["rows"]):
            raise R3Failure("neutral manifest row-count mismatch")
        if len(item_rows) != int(spec["inputs"]["item_index"]["rows"]):
            raise R3Failure("item index row-count mismatch")
        if len(global_rows) != int(spec["inputs"]["global_track_manifest"]["rows"]):
            raise R3Failure("global track row-count mismatch")
        if len(local_rows) != int(spec["inputs"]["local_track_manifest"]["rows"]):
            raise R3Failure("local track row-count mismatch")
        neutral_ids = {str(row["neutral_id"]) for row in neutral_rows}
        if neutral_ids != {str(row["case_id"]) for row in item_rows}:
            raise R3Failure("neutral/item case-ID coverage mismatch")
        global_campp, global_eres = _load_prototypes(spec, global_rows)
        wake_rows, banks, bank_arrays = _build_wake_bank(
            spec=spec,
            item_rows=item_rows,
            global_rows=global_rows,
            global_campp=global_campp,
            global_eres=global_eres,
            asr_rows=asr_rows,
        )
        local_campp, local_eres, local_index = _load_local_embeddings(spec, local_rows)
        command_items = {str(row["item_id"]) for row in item_rows if row["stream"] == "command"}
        edges = _load_command_edges(spec["inputs"]["gate_event_trace"]["path"], command_items)
        node_rows, command_rows = _build_command_trace(
            spec=spec,
            item_rows=item_rows,
            global_rows=global_rows,
            global_campp=global_campp,
            global_eres=global_eres,
            local_rows=local_rows,
            local_campp=local_campp,
            local_eres=local_eres,
            local_index=local_index,
            banks=banks,
            edges=edges,
        )
        forbidden = {str(value).casefold() for value in spec["execution"]["forbidden_output_keys"]}
        hits = forbidden_key_hits([*wake_rows, *node_rows, *command_rows], forbidden)
        if hits:
            raise R3Failure(f"forbidden label/role keys in role-blind output: {sorted(hits)}")
        wake_path = root / spec["execution"]["wake_trace"]
        bank_path = root / spec["execution"]["wake_bank"]
        node_path = root / spec["execution"]["local_node_trace"]
        command_path = root / spec["execution"]["command_trace"]
        wake_sha = write_jsonl_new(wake_path, wake_rows)
        bank_sha = write_npz_new(bank_path, **bank_arrays)
        node_sha = write_jsonl_new(node_path, node_rows)
        command_sha = write_jsonl_new(command_path, command_rows)
        target_histogram = Counter(str(row["W0_target_bank_size"]) for row in wake_rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_ROLE_BLIND_ACOUSTIC_DECISION_RECEIPT",
            "status": "FULL_ROLE_BLIND_WAKE_BANK_AND_COMMAND_IDENTITY_TRACE_COMPLETE",
            "created_at": utc_now(),
            "execution_spec": {"path": str(resolved), "sha256": spec_sha},
            "execution_spec_sha256": spec_sha,
            "runner_sha256": sha256_file(RUNNER_PATH),
            "tests_sha256": sha256_file(TEST_PATH),
            "freeze_receipt": {"path": str(freeze_path), "sha256": sha256_file(freeze_path)},
            "input_evidence": observed,
            "wake_asr_receipt": {"path": str(resolve(spec["inputs"]["wake_asr_receipt"]["path"])), "sha256": sha256_file(spec["inputs"]["wake_asr_receipt"]["path"])},
            "wake_cases": len(wake_rows),
            "command_cases": len(command_rows),
            "command_local_nodes": len(node_rows),
            "command_edges": len(edges),
            "W0_target_bank_size_histogram": dict(sorted(target_histogram.items())),
            "W0_zero_bank_cases": sum(int(row["W0_target_bank_size"]) == 0 for row in wake_rows),
            "W0_char060_pass_tracks": sum(
                bool(track["W0_char_pass"]) for row in wake_rows for track in row["tracks"]
            ),
            "W_stability040_fail_tracks": sum(
                not bool(track["W_stability_pass"]) for row in wake_rows for track in row["tracks"]
            ),
            "wake_asr_empty_ok_tracks": int(wake_receipt.get("empty_ok_rows", -1)),
            "C0_legacy_local_dp_accepted_cases": sum(
                bool(row["C0_legacy_local_dp"]["accepted"]) for row in command_rows
            ),
            "C2_global_control_accepted_cases": sum(
                bool(row["C2_global_control_accepted"]) for row in command_rows
            ),
            "artifacts": {
                "wake_trace": {"path": str(wake_path), "sha256": wake_sha, "rows": len(wake_rows)},
                "wake_bank": {"path": str(bank_path), "sha256": bank_sha, "rows": len(wake_rows)},
                "command_node_trace": {"path": str(node_path), "sha256": node_sha, "rows": len(node_rows)},
                "command_trace": {"path": str(command_path), "sha256": command_sha, "rows": len(command_rows)},
            },
            "runtime_seconds": time.perf_counter() - started,
            "git": _git_state(),
            "protected_files": {key: sha256_file(key) for key in spec["protected_files"]},
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(final_path, receipt)
        return receipt


def status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, resolved, spec_sha = load_spec(spec_path)
    root = resolve(spec["execution"]["output_root"])
    result: dict[str, Any] = {"spec": {"path": str(resolved), "sha256": spec_sha}}
    for key, name in (
        ("smoke", spec["execution"]["smoke_receipt"]),
        ("freeze", spec["execution"]["freeze_receipt"]),
        ("run", spec["execution"]["receipt"]),
    ):
        path = root / name
        result[key] = {"path": str(path), "sha256": sha256_file(path), "receipt": read_json(path)} if path.is_file() else None
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="XH-202615 R3 Stage-C role-blind acoustic decisions")
    parser.add_argument("command", choices=["validate", "smoke", "freeze", "run", "status"])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "validate":
        spec, path, spec_sha = load_spec(args.spec)
        result = {"status": "VALID", "path": str(path), "sha256": spec_sha, "inputs": _verify_static_inputs(spec)}
    elif args.command == "smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run":
        result = run(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
