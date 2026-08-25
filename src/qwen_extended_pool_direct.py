"""Direct Qwen experiment over a frozen seven-source ASR text pool.

This is an isolated Dataset A post-hoc diagnostic.  It never reruns acoustic
models, never edits the formal V5 entry points, and never exposes Dataset A
labels before both candidate predictions have been sealed and verified.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import qwen_track_text_pipeline as base
from .metrics import normalize_text
from .v43_v56_campaign import intrinsic_text_guard


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/qwen_extended_pool_direct_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_qwen_extended_pool_direct.py"
CANDIDATES = (
    "E1_extended_pool_single_selector",
    "E2_extended_pool_dual_self_review",
)
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
COUNTEREVIDENCE = {
    "explicit_task", "question", "elliptical_command", "mere_statement",
    "fragment", "needs_rewrite", "none",
}
WINNER_RISKS = {
    "none", "truncation", "number", "negation", "direction", "device",
    "action", "object", "title", "grammar",
}


class DirectPoolFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config() -> dict[str, Any]:
    return base.read_json(CONFIG_PATH)


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def clean_candidate_text(value: Any) -> str:
    """Apply only input-intrinsic cleanup; never use references or dictionaries."""
    text = CONTROL_TOKEN_RE.sub("", str(value or ""))
    guarded, reasons = intrinsic_text_guard(text)
    return "" if reasons else guarded


def clean_source_text(source: str, value: Any) -> str:
    """Preserve already sealed V5/V45 outputs; guard only raw ASR hypotheses."""
    text = CONTROL_TOKEN_RE.sub("", str(value or "")).strip()
    if source in {"v5", "v45_family_vote"}:
        return text
    return clean_candidate_text(text)


def _source_rows(spec: dict[str, Any], expected: int, name: str) -> list[dict[str, Any]]:
    path = resolve(str(spec["path"]))
    receipt = resolve(str(spec["receipt"]))
    base.require_hash(path, str(spec["sha256"]), f"{name} source")
    base.require_hash(receipt, str(spec["receipt_sha256"]), f"{name} receipt")
    rows = base.read_jsonl(path)
    base.validate_order(rows, expected, name)
    hits = base.forbidden_hits(rows)
    if hits:
        raise DirectPoolFailure(f"{name} contains forbidden fields: {hits}")
    if name == "v45_family_vote":
        unblock = resolve(str(spec["unblock_receipt"]))
        base.require_hash(unblock, str(spec["unblock_receipt_sha256"]), "V45b unblock receipt")
        payload = base.read_json(unblock)
        if payload.get("status") != "EXTERNAL_FAMILY_WEIGHTS_FROZEN_AND_V45B_UNBLOCKED":
            raise DirectPoolFailure("V45b latest immutable unblock receipt is not valid")
    return rows


def load_inputs(cfg: dict[str, Any]) -> list[dict[str, str]]:
    expected = int(cfg["expected_rows"])
    priority = list(cfg["source_priority"])
    if priority != list(cfg["inputs"]):
        raise DirectPoolFailure("source priority and frozen input registry differ")
    loaded = {
        name: _source_rows(dict(cfg["inputs"][name]), expected, name)
        for name in priority
    }
    output: list[dict[str, str]] = []
    for index in range(expected):
        row_id = f"row_{index:08d}"
        row: dict[str, str] = {"row_id": row_id}
        for name in priority:
            source = loaded[name][index]
            if str(source.get("row_id") or "") != row_id:
                raise DirectPoolFailure(f"source alignment drift at {row_id}: {name}")
            field = str(cfg["inputs"][name]["field"])
            row[name] = clean_source_text(name, source.get(field))
        output.append(row)
    if base.forbidden_hits(output):
        raise DirectPoolFailure("neutral text manifest unexpectedly contains a forbidden field")
    return output


def merge_candidates(row: dict[str, str], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Exact-normalized merge; V45 stays a source member, never an extra vote."""
    priority = list(cfg["source_priority"])
    order = {name: index for index, name in enumerate(priority)}
    groups: dict[str, dict[str, Any]] = {}
    for source in priority:
        text = str(row.get(source, "") or "").strip()
        normalized = normalize_text(text)
        if not normalized:
            continue
        if normalized not in groups:
            groups[normalized] = {
                "text": text,
                "normalized": normalized,
                "sources": [source],
                "fallback_rank": order[source],
            }
        else:
            groups[normalized]["sources"].append(source)
            groups[normalized]["fallback_rank"] = min(
                int(groups[normalized]["fallback_rank"]), order[source]
            )
    seed = int(cfg["runtime"]["seed"])
    ranked = sorted(
        groups.values(),
        key=lambda item: sha256_text(f"{seed}|{row['row_id']}|{item['normalized']}"),
    )
    if len(ranked) > 26:
        raise DirectPoolFailure("anonymous candidate alphabet exhausted")
    output: list[dict[str, Any]] = []
    for index, item in enumerate(ranked):
        output.append({
            "candidate_id": f"hyp_{chr(ord('a') + index)}",
            "text": str(item["text"]),
            "text_sha256": sha256_text(str(item["text"])),
            "normalized_sha256": sha256_text(str(item["normalized"])),
            "sources": list(item["sources"]),
            "fallback_rank": int(item["fallback_rank"]),
        })
    return output


def binary_messages(cfg: dict[str, Any], text: str) -> list[dict[str, str]]:
    candidate_json = json.dumps({"candidate_text": text}, ensure_ascii=False, separators=(",", ":"))
    template = str(cfg["prompts"]["binary_user_template"])
    if template.count("<<CANDIDATE_JSON>>") != 1:
        raise DirectPoolFailure("binary prompt placeholder contract drift")
    return [
        {"role": "system", "content": str(cfg["prompts"]["binary_system"])},
        {"role": "user", "content": template.replace("<<CANDIDATE_JSON>>", candidate_json)},
    ]


def binary_review_messages(
    cfg: dict[str, Any], text: str, initial_decision: str
) -> list[dict[str, str]]:
    if initial_decision not in {"keep", "reject"}:
        raise ValueError(initial_decision)
    key = f"binary_review_{initial_decision}_template"
    template = str(cfg["prompts"][key])
    if template.count("<<REVIEW_JSON>>") != 1:
        raise DirectPoolFailure("binary review prompt placeholder contract drift")
    payload = json.dumps(
        {"candidate_text": text, "initial_decision": initial_decision},
        ensure_ascii=False, separators=(",", ":"),
    )
    return [
        {"role": "system", "content": str(cfg["prompts"]["binary_review_system"])},
        {"role": "user", "content": template.replace("<<REVIEW_JSON>>", payload)},
    ]


def selector_messages(cfg: dict[str, Any], values: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    visible = [{"candidate_id": str(row["candidate_id"]), "text": str(row["text"])} for row in values]
    payload = json.dumps(
        {"allowed_ids": [row["candidate_id"] for row in visible], "candidates": visible},
        ensure_ascii=False, separators=(",", ":"),
    )
    template = str(cfg["prompts"]["selector_user_template"])
    if template.count("<<SELECTOR_JSON>>") != 1:
        raise DirectPoolFailure("selector prompt placeholder contract drift")
    return [
        {"role": "system", "content": str(cfg["prompts"]["selector_system"])},
        {"role": "user", "content": template.replace("<<SELECTOR_JSON>>", payload)},
    ]


def winner_review_messages(
    cfg: dict[str, Any], values: Sequence[dict[str, Any]], initial_winner: str
) -> list[dict[str, str]]:
    visible = [{"candidate_id": str(row["candidate_id"]), "text": str(row["text"])} for row in values]
    allowed = [row["candidate_id"] for row in visible]
    if initial_winner not in allowed:
        raise DirectPoolFailure("winner review initial ID is not in candidate set")
    payload = json.dumps(
        {"initial_winner": initial_winner, "allowed_ids": allowed, "candidates": visible},
        ensure_ascii=False, separators=(",", ":"),
    )
    template = str(cfg["prompts"]["winner_review_user_template"])
    if template.count("<<WINNER_REVIEW_JSON>>") != 1:
        raise DirectPoolFailure("winner review prompt placeholder contract drift")
    return [
        {"role": "system", "content": str(cfg["prompts"]["winner_review_system"])},
        {"role": "user", "content": template.replace("<<WINNER_REVIEW_JSON>>", payload)},
    ]


def parse_binary_review_output(raw: str, initial_decision: str) -> dict[str, Any]:
    payload, status = base._last_final_payload(raw)
    if payload is None:
        return {
            "final_decision": initial_decision, "changed": False,
            "counterevidence": "none", "parse_status": status,
        }
    expected = {"final_decision", "changed", "counterevidence"}
    final = payload.get("final_decision")
    changed = payload.get("changed")
    counter = payload.get("counterevidence")
    valid = (
        set(payload) == expected
        and final in {"keep", "reject"}
        and type(changed) is bool
        and counter in COUNTEREVIDENCE
        and bool(changed) == (str(final) != initial_decision)
    )
    if not valid:
        return {
            "final_decision": initial_decision, "changed": False,
            "counterevidence": "none", "parse_status": "binary_review_schema_violation",
        }
    return {
        "final_decision": str(final), "changed": bool(changed),
        "counterevidence": str(counter), "parse_status": "ok",
    }


def parse_winner_review_output(
    raw: str, allowed_ids: Sequence[str], initial_winner: str
) -> dict[str, Any]:
    payload, status = base._last_final_payload(raw)
    if payload is None:
        return {
            "winner_id": initial_winner, "changed": False, "risk": "none",
            "parse_status": status,
        }
    expected = {"winner_id", "changed", "risk"}
    winner = payload.get("winner_id")
    changed = payload.get("changed")
    risk = payload.get("risk")
    valid = (
        set(payload) == expected
        and winner in set(allowed_ids)
        and type(changed) is bool
        and risk in WINNER_RISKS
        and bool(changed) == (str(winner) != initial_winner)
    )
    if not valid:
        return {
            "winner_id": initial_winner, "changed": False, "risk": "none",
            "parse_status": "winner_review_schema_or_id_violation",
        }
    return {
        "winner_id": str(winner), "changed": bool(changed), "risk": str(risk),
        "parse_status": "ok",
    }


def _request_hash(messages: Sequence[dict[str, str]]) -> str:
    return sha256_text(json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def initial_binary_requests(
    cfg: dict[str, Any], groups_by_row: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for groups in groups_by_row.values():
        for group in groups:
            key = f"binary:{group['text_sha256']}"
            unique.setdefault(key, {
                "request_key": key,
                "messages": binary_messages(cfg, str(group["text"])),
                "allowed_ids": [],
                "text_sha256": group["text_sha256"],
            })
    return [unique[key] for key in sorted(unique)]


def _initial_record(group: dict[str, Any], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return records.get(f"binary:{group['text_sha256']}", {})


def initial_state(
    groups: Sequence[dict[str, Any]], records: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    unknown = False
    trace: list[dict[str, Any]] = []
    for group in groups:
        record = _initial_record(group, records)
        decision = str(record.get("decision") or "unknown")
        status = str(record.get("parse_status") or "missing")
        if decision == "keep" and status == "ok":
            kept.append(group)
        elif decision != "reject" or status != "ok":
            unknown = True
        trace.append({
            "candidate_id": group["candidate_id"],
            "decision": decision,
            "parse_status": status,
        })
    return kept, unknown, trace


def _review_request(cfg: dict[str, Any], group: dict[str, Any], initial_decision: str) -> dict[str, Any]:
    messages = binary_review_messages(cfg, str(group["text"]), initial_decision)
    key = f"binary_review:{_request_hash(messages)}"
    return {
        "request_key": key,
        "messages": messages,
        "allowed_ids": [],
        "initial_decision": initial_decision,
        "text_sha256": group["text_sha256"],
    }


def binary_review_requests(
    cfg: dict[str, Any], groups_by_row: dict[str, list[dict[str, Any]]],
    initial_records: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for groups in groups_by_row.values():
        for group in groups:
            record = _initial_record(group, initial_records)
            decision = str(record.get("decision") or "unknown")
            if record.get("parse_status") != "ok" or decision not in {"keep", "reject"}:
                continue
            request = _review_request(cfg, group, decision)
            unique.setdefault(str(request["request_key"]), request)
    return [unique[key] for key in sorted(unique)]


def reviewed_state(
    cfg: dict[str, Any], groups: Sequence[dict[str, Any]],
    initial_records: dict[str, dict[str, Any]], review_records: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    unknown = False
    trace: list[dict[str, Any]] = []
    for group in groups:
        initial = _initial_record(group, initial_records)
        initial_decision = str(initial.get("decision") or "unknown")
        initial_status = str(initial.get("parse_status") or "missing")
        effective = initial_decision
        review_status = "not_called"
        changed = False
        counter = "none"
        if initial_status == "ok" and initial_decision in {"keep", "reject"}:
            request = _review_request(cfg, group, initial_decision)
            review = review_records.get(str(request["request_key"]), {})
            review_status = str(review.get("parse_status") or "missing")
            if review_status == "ok":
                effective = str(review.get("final_decision") or initial_decision)
                changed = bool(review.get("changed"))
                counter = str(review.get("counterevidence") or "none")
        if effective == "keep" and (initial_status == "ok"):
            kept.append(group)
        elif effective != "reject" or initial_status != "ok":
            unknown = True
        trace.append({
            "candidate_id": group["candidate_id"],
            "initial_decision": initial_decision,
            "initial_parse_status": initial_status,
            "final_decision": effective,
            "review_parse_status": review_status,
            "changed": changed,
            "counterevidence": counter,
        })
    return kept, unknown, trace


def _selector_request(cfg: dict[str, Any], kept: Sequence[dict[str, Any]]) -> dict[str, Any]:
    messages = selector_messages(cfg, kept)
    return {
        "request_key": f"selector:{_request_hash(messages)}",
        "messages": messages,
        "allowed_ids": [str(row["candidate_id"]) for row in kept],
    }


def _fallback_choice(values: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return min(values, key=lambda row: (int(row["fallback_rank"]), str(row["candidate_id"])))


def choose_with_selector(
    cfg: dict[str, Any], kept: Sequence[dict[str, Any]], records: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not kept:
        return None, {"parse_status": "not_called", "winner_id": "", "fallback": False}
    if len(kept) == 1:
        return kept[0], {"parse_status": "not_called", "winner_id": str(kept[0]["candidate_id"]), "fallback": False}
    request = _selector_request(cfg, kept)
    record = records.get(str(request["request_key"]), {})
    winner = str(record.get("winner_id") or "") if record.get("parse_status") == "ok" else ""
    chosen = next((row for row in kept if row["candidate_id"] == winner), None)
    fallback = chosen is None
    if chosen is None:
        chosen = _fallback_choice(kept)
    return chosen, {
        "request_key": str(request["request_key"]),
        "parse_status": str(record.get("parse_status") or "missing"),
        "winner_id": winner,
        "fallback": fallback,
    }


def _winner_review_request(
    cfg: dict[str, Any], kept: Sequence[dict[str, Any]], initial_winner: str
) -> dict[str, Any]:
    messages = winner_review_messages(cfg, kept, initial_winner)
    return {
        "request_key": f"winner_review:{_request_hash(messages)}",
        "messages": messages,
        "allowed_ids": [str(row["candidate_id"]) for row in kept],
        "initial_winner": initial_winner,
    }


def _gpu_snapshot() -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        values = [item.strip() for item in result.stdout.strip().splitlines()[0].split(",")]
        return {
            "gpu_utilization_percent": int(values[0]),
            "gpu_memory_used_mb": int(values[1]),
            "gpu_memory_total_mb": int(values[2]),
        }
    except Exception:
        return {}


def _load_partial(path: Path, requests: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    expected = {str(row["request_key"]): row for row in requests}
    completed: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return completed
    for row in base.read_jsonl(path):
        key = str(row.get("request_key") or "")
        if key not in expected or key in completed:
            raise DirectPoolFailure(f"invalid or duplicate checkpoint request key: {key}")
        if str(row.get("prompt_sha256") or "") != _request_hash(expected[key]["messages"]):
            raise DirectPoolFailure(f"checkpoint prompt hash drift: {key}")
        completed[key] = row
    return completed


def seed_reusable_binary_cache(
    cfg: dict[str, Any], requests: Sequence[dict[str, Any]], partial_path: Path
) -> int:
    spec = cfg["reusable_binary_cache"]
    path = resolve(str(spec["path"]))
    receipt = resolve(str(spec["receipt"]))
    protocol = resolve(str(spec["source_protocol"]))
    base.require_hash(path, str(spec["sha256"]), "reusable binary cache")
    base.require_hash(receipt, str(spec["receipt_sha256"]), "reusable binary cache receipt")
    base.require_hash(protocol, str(spec["source_protocol_sha256"]), "reusable binary source protocol")
    expected = {str(row["request_key"]): row for row in requests}
    existing = _load_partial(partial_path, requests)
    additions: list[dict[str, Any]] = []
    for old in base.read_jsonl(path):
        if old.get("stage") != "binary":
            continue
        key = str(old.get("request_key") or "")
        if key not in expected or key in existing:
            continue
        prompt_sha = _request_hash(expected[key]["messages"])
        if str(old.get("prompt_sha256") or "") != prompt_sha:
            continue
        additions.append({
            **old,
            "stage": "binary_initial",
            "cache_source": "QWEN_TRACK_TEXT_PIPELINE_R1_EXACT_PROMPT_MATCH",
        })
    if additions:
        base.append_jsonl(partial_path, additions)
    return len(additions)


def _parse_stage(stage: str, raw: str, request: dict[str, Any]) -> dict[str, Any]:
    if stage == "binary_initial":
        return base.parse_binary_output(raw)
    if stage == "binary_review":
        return parse_binary_review_output(raw, str(request["initial_decision"]))
    if stage == "selector":
        return base.parse_selector_output(raw, list(request["allowed_ids"]))
    if stage == "winner_review":
        return parse_winner_review_output(
            raw, list(request["allowed_ids"]), str(request["initial_winner"])
        )
    raise ValueError(stage)


def run_request_stage(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, stage: str,
    requests: Sequence[dict[str, Any]], partial_path: Path, max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    completed = _load_partial(partial_path, requests)
    pending = [row for row in requests if str(row["request_key"]) not in completed]
    configured = int(cfg["runtime"]["initial_batch_size"])
    batch_size = configured
    batch_history: list[int] = []
    new_count = 0
    peak_rss = 0
    try:
        import psutil
        process = psutil.Process()
    except Exception:
        process = None
    offset = 0
    while offset < len(pending):
        current = pending[offset:offset + batch_size]
        started = time.perf_counter()
        try:
            raw_values = base.generate_messages(
                cfg, model, tokenizer, torch,
                [row["messages"] for row in current], max_new_tokens,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except RuntimeError as error:
            if not base._is_oom(error) or batch_size <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            print(json.dumps({
                "stage": stage, "event": "OOM_BATCH_DOWNSHIFT", "pid": os.getpid(),
                "next_batch_size": batch_size, "done": len(completed), "total": len(requests),
                **_gpu_snapshot(),
            }, ensure_ascii=False), flush=True)
            continue
        if len(raw_values) != len(current):
            raise DirectPoolFailure(f"{stage}: model output count mismatch")
        elapsed_ms = 1000.0 * (time.perf_counter() - started) / max(1, len(current))
        additions: list[dict[str, Any]] = []
        for request, raw in zip(current, raw_values, strict=True):
            additions.append({
                "request_key": str(request["request_key"]),
                "stage": stage,
                "raw_output": str(raw),
                "prompt_sha256": _request_hash(request["messages"]),
                "elapsed_ms_per_item": elapsed_ms,
                **_parse_stage(stage, str(raw), request),
            })
        base.append_jsonl(partial_path, additions)
        for row in additions:
            completed[str(row["request_key"])] = row
        new_count += len(additions)
        offset += len(current)
        batch_history.append(len(current))
        if process is not None:
            peak_rss = max(peak_rss, int(process.memory_info().rss))
        print(json.dumps({
            "stage": stage, "done": len(completed), "total": len(requests),
            "pid": os.getpid(), "batch_size": len(current),
            "parse_status": dict(Counter(str(row.get("parse_status")) for row in completed.values())),
            "rss_bytes": int(process.memory_info().rss) if process is not None else 0,
            **_gpu_snapshot(),
        }, ensure_ascii=False), flush=True)
    ordered = [completed[str(row["request_key"])] for row in requests]
    return ordered, {
        "stage": stage,
        "requests": len(requests),
        "resumed_or_reused": len(requests) - len(pending),
        "new": new_count,
        "configured_batch_size": configured,
        "minimum_actual_batch_size": min(batch_history) if batch_history else 0,
        "maximum_actual_batch_size": max(batch_history) if batch_history else 0,
        "peak_rss_bytes": peak_rss,
    }


def _request_dict(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["request_key"]): row for row in rows}


def selector_requests_for_states(
    cfg: dict[str, Any], states: Iterable[Sequence[dict[str, Any]]]
) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for kept in states:
        if len(kept) < 2:
            continue
        request = _selector_request(cfg, kept)
        unique.setdefault(str(request["request_key"]), request)
    return [unique[key] for key in sorted(unique)]


def winner_review_requests_for_rows(
    cfg: dict[str, Any], kept_by_row: dict[str, list[dict[str, Any]]],
    selector_records: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for kept in kept_by_row.values():
        if len(kept) < 2:
            continue
        chosen, _ = choose_with_selector(cfg, kept, selector_records)
        if chosen is None:
            continue
        request = _winner_review_request(cfg, kept, str(chosen["candidate_id"]))
        unique.setdefault(str(request["request_key"]), request)
    return [unique[key] for key in sorted(unique)]


def _v5_fallback_group(groups: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    return next((row for row in groups if "v5" in row["sources"]), None)


def derive_outputs(
    cfg: dict[str, Any], rows: Sequence[dict[str, str]],
    initial_values: Sequence[dict[str, Any]], review_values: Sequence[dict[str, Any]],
    selector_values: Sequence[dict[str, Any]], winner_review_values: Sequence[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[dict[str, Any]]]]:
    initial_records = _request_dict(initial_values)
    review_records = _request_dict(review_values)
    selector_records = _request_dict(selector_values)
    winner_records = _request_dict(winner_review_values)
    predictions = {name: [] for name in CANDIDATES}
    traces = {name: [] for name in CANDIDATES}
    for row in rows:
        row_id = str(row["row_id"])
        groups = merge_candidates(row, cfg)
        group_trace = [{
            "candidate_id": group["candidate_id"],
            "text_sha256": group["text_sha256"],
            "normalized_sha256": group["normalized_sha256"],
            "source_members": group["sources"],
        } for group in groups]
        fallback = _v5_fallback_group(groups)

        kept1, unknown1, decisions1 = initial_state(groups, initial_records)
        choice1, selector1 = choose_with_selector(cfg, kept1, selector_records)
        fallback_reason1 = ""
        if choice1 is None and unknown1 and fallback is not None:
            choice1 = fallback
            fallback_reason1 = "no_keep_with_unknown_initial_use_v5"
        elif choice1 is None:
            fallback_reason1 = "all_initial_rejected"
        content1 = str(choice1["text"]) if choice1 is not None else ""
        predictions[CANDIDATES[0]].append({"row_id": row_id, "content": content1})
        traces[CANDIDATES[0]].append({
            "row_id": row_id, "candidate": CANDIDATES[0],
            "merged_candidate_count": len(groups), "merged_candidates": group_trace,
            "initial_binary_decisions": decisions1,
            "keep_ids": [row["candidate_id"] for row in kept1],
            "selector": selector1,
            "output_candidate_id": str(choice1["candidate_id"]) if choice1 else "empty",
            "output_source_members": list(choice1["sources"]) if choice1 else [],
            "fallback_reason": fallback_reason1,
        })

        kept2, unknown2, decisions2 = reviewed_state(
            cfg, groups, initial_records, review_records
        )
        initial_choice2, selector2 = choose_with_selector(cfg, kept2, selector_records)
        final_choice2 = initial_choice2
        winner_trace: dict[str, Any] = {
            "parse_status": "not_called", "initial_winner": "", "winner_id": "",
            "changed": False, "risk": "none", "fallback": False,
        }
        if len(kept2) >= 2 and initial_choice2 is not None:
            request = _winner_review_request(cfg, kept2, str(initial_choice2["candidate_id"]))
            review = winner_records.get(str(request["request_key"]), {})
            status = str(review.get("parse_status") or "missing")
            winner_id = str(review.get("winner_id") or initial_choice2["candidate_id"])
            selected = next((value for value in kept2 if value["candidate_id"] == winner_id), None)
            if status == "ok" and selected is not None:
                final_choice2 = selected
            else:
                final_choice2 = initial_choice2
            winner_trace = {
                "request_key": str(request["request_key"]),
                "parse_status": status,
                "initial_winner": str(initial_choice2["candidate_id"]),
                "winner_id": winner_id if status == "ok" else str(initial_choice2["candidate_id"]),
                "changed": bool(review.get("changed")) if status == "ok" else False,
                "risk": str(review.get("risk") or "none") if status == "ok" else "none",
                "fallback": status != "ok",
            }
        fallback_reason2 = ""
        if final_choice2 is None and unknown2 and fallback is not None:
            final_choice2 = fallback
            fallback_reason2 = "no_keep_with_unknown_review_use_v5"
        elif final_choice2 is None:
            fallback_reason2 = "all_reviewed_rejected"
        content2 = str(final_choice2["text"]) if final_choice2 is not None else ""
        predictions[CANDIDATES[1]].append({"row_id": row_id, "content": content2})
        traces[CANDIDATES[1]].append({
            "row_id": row_id, "candidate": CANDIDATES[1],
            "merged_candidate_count": len(groups), "merged_candidates": group_trace,
            "reviewed_binary_decisions": decisions2,
            "keep_ids": [row["candidate_id"] for row in kept2],
            "initial_selector": selector2,
            "winner_review": winner_trace,
            "output_candidate_id": str(final_choice2["candidate_id"]) if final_choice2 else "empty",
            "output_source_members": list(final_choice2["sources"]) if final_choice2 else [],
            "fallback_reason": fallback_reason2,
        })
    return predictions, traces


def _freeze_hashes() -> dict[str, str]:
    return {
        "protocol_sha256": base.sha256_file(CONFIG_PATH),
        "runner_sha256": base.sha256_file(RUNNER_PATH),
        "tests_sha256": base.sha256_file(TEST_PATH),
    }


def audit_inputs(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or config()
    model = cfg["model"]
    base.require_hash(
        resolve(str(model["verification_receipt"])), str(model["verification_receipt_sha256"]),
        "Qwen verification receipt",
    )
    base.require_hash(
        resolve(str(model["local_dir"])) / str(model["weight_file"]),
        str(model["weight_sha256"]), "Qwen weight",
    )
    rows = load_inputs(cfg)
    groups = [merge_candidates(row, cfg) for row in rows]
    cache = cfg["reusable_binary_cache"]
    base.require_hash(resolve(str(cache["path"])), str(cache["sha256"]), "reusable binary cache")
    base.require_hash(resolve(str(cache["receipt"])), str(cache["receipt_sha256"]), "reusable binary receipt")
    return {
        "status": "AUDIT_PASS_NO_DATASET_A_SNAPSHOT_ACCESS",
        "rows": len(rows),
        "source_nonempty": {
            name: sum(bool(normalize_text(row[name])) for row in rows)
            for name in cfg["source_priority"]
        },
        "merged_candidate_histogram": dict(Counter(str(len(value)) for value in groups)),
        "unique_candidate_texts": len({group["text_sha256"] for values in groups for group in values}),
        "v45_role": "DERIVED_TEXT_CANDIDATE_NOT_INDEPENDENT_VOTE",
        "dataset_a_snapshot_read": False,
        "protected_files": base.protected_hashes(cfg),
        "git": base.git_state(),
    }


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit_inputs(), ensure_ascii=False, indent=2))


def _batched_generate(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any,
    messages: Sequence[list[dict[str, str]]], batch_size: int, max_new_tokens: int,
) -> list[str]:
    output: list[str] = []
    for offset in range(0, len(messages), batch_size):
        output.extend(base.generate_messages(
            cfg, model, tokenizer, torch, messages[offset:offset + batch_size], max_new_tokens
        ))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return output


def stage_synthetic_smoke(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    root.mkdir(parents=True, exist_ok=True)
    pass_path = root / "SYNTHETIC_SMOKE_PASS_RECEIPT.json"
    hashes = _freeze_hashes()
    if pass_path.is_file():
        receipt = base.read_json(pass_path)
        if receipt.get("status") == "PASS" and all(receipt.get(key) == value for key, value in hashes.items()):
            print(json.dumps({"status": "PASS", "reused": True}, ensure_ascii=False))
            return
    model = tokenizer = torch = None
    try:
        model, tokenizer, torch = base.load_qwen(cfg)
        torch.manual_seed(int(cfg["runtime"]["seed"]))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg["runtime"]["seed"]))
            torch.cuda.reset_peak_memory_stats()
        cases = [
            ("把卧室灯调暗", "keep"),
            ("后天北京天气怎么样", "keep"),
            ("空调十七度", "keep"),
            ("有关部门听取事故处理情况汇报", "reject"),
            ("本台记者报道机器人产业的新进展", "reject"),
            ("在那个里面然后", "reject"),
        ]
        messages = [binary_messages(cfg, text) for text, _ in cases]
        raw_batch = _batched_generate(
            cfg, model, tokenizer, torch, messages,
            min(int(cfg["runtime"]["smoke_batch_size"]), len(messages)),
            int(cfg["runtime"]["binary_max_new_tokens"]),
        )
        raw_replay = _batched_generate(
            cfg, model, tokenizer, torch, messages,
            min(int(cfg["runtime"]["smoke_batch_size"]), len(messages)),
            int(cfg["runtime"]["binary_max_new_tokens"]),
        )
        raw_one = _batched_generate(
            cfg, model, tokenizer, torch, messages, 1,
            int(cfg["runtime"]["binary_max_new_tokens"]),
        )
        parsed = [base.parse_binary_output(value) for value in raw_batch]
        expected_ok = [value["decision"] for value in parsed] == [decision for _, decision in cases]
        deterministic = raw_batch == raw_replay
        batch_equivalent = [base.parse_binary_output(value) for value in raw_one] == parsed

        review_specs = [("打开客厅灯", "keep"), ("今天的天空很漂亮", "reject")]
        review_raw = _batched_generate(
            cfg, model, tokenizer, torch,
            [binary_review_messages(cfg, text, decision) for text, decision in review_specs],
            2, int(cfg["runtime"]["binary_review_max_new_tokens"]),
        )
        review_parsed = [
            parse_binary_review_output(raw, decision)
            for raw, (_, decision) in zip(review_raw, review_specs, strict=True)
        ]
        reviews_legal = all(value["parse_status"] == "ok" for value in review_parsed)

        selector_values = [
            {"candidate_id": "hyp_a", "text": "打开灯"},
            {"candidate_id": "hyp_b", "text": "打开客厅灯"},
        ]
        selector_raw = _batched_generate(
            cfg, model, tokenizer, torch, [selector_messages(cfg, selector_values)], 1,
            int(cfg["runtime"]["selector_max_new_tokens"]),
        )[0]
        selector_parsed = base.parse_selector_output(selector_raw, ["hyp_a", "hyp_b"])
        initial_winner = selector_parsed.get("winner_id") or "hyp_a"
        winner_raw = _batched_generate(
            cfg, model, tokenizer, torch,
            [winner_review_messages(cfg, selector_values, str(initial_winner))], 1,
            int(cfg["runtime"]["winner_review_max_new_tokens"]),
        )[0]
        winner_parsed = parse_winner_review_output(
            winner_raw, ["hyp_a", "hyp_b"], str(initial_winner)
        )
        selectors_legal = (
            selector_parsed.get("parse_status") == "ok"
            and winner_parsed.get("parse_status") == "ok"
        )
        passed = expected_ok and deterministic and batch_equivalent and reviews_legal and selectors_legal
        payload = {
            "schema_version": 1,
            "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_SYNTHETIC_SMOKE_RECEIPT",
            "status": "PASS" if passed else "NO_GO",
            "created_at": utc_now(),
            **hashes,
            "binary_results": [
                {"text": text, "expected": expected, **result}
                for (text, expected), result in zip(cases, parsed, strict=True)
            ],
            "binary_expected_ok": expected_ok,
            "deterministic_replay": deterministic,
            "batch1_equivalent": batch_equivalent,
            "binary_review_results": review_parsed,
            "reviews_legal": reviews_legal,
            "selector_result": selector_parsed,
            "winner_review_result": winner_parsed,
            "selectors_legal": selectors_legal,
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
            "dataset_a_snapshot_read": False,
            "protected_files": base.protected_hashes(cfg),
        }
        if passed:
            if pass_path.is_file():
                raise DirectPoolFailure("existing smoke pass does not match current sources")
            base.write_json_new(pass_path, payload)
            print(json.dumps({"status": "PASS", "binary": parsed, "review": review_parsed,
                              "selector": selector_parsed, "winner_review": winner_parsed}, ensure_ascii=False))
        else:
            no_go = root / f"SYNTHETIC_SMOKE_NO_GO_{hashes['protocol_sha256'][:12]}.json"
            if not no_go.exists():
                base.write_json_new(no_go, payload)
            raise DirectPoolFailure("synthetic smoke failed a classification/schema/equivalence gate")
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def stage_freeze(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze_path = root / "CAMPAIGN_FREEZE_RECEIPT.json"
    hashes = _freeze_hashes()
    if freeze_path.is_file():
        receipt = base.read_json(freeze_path)
        if any(str(receipt.get(key)) != value for key, value in hashes.items()):
            raise DirectPoolFailure("existing freeze receipt source hash drift")
        print(json.dumps({"status": receipt["status"], "candidates": CANDIDATES}, ensure_ascii=False))
        return
    with base.writer_lock(root, "freeze"):
        audit = audit_inputs(cfg)
        smoke_path = root / "SYNTHETIC_SMOKE_PASS_RECEIPT.json"
        smoke = base.read_json(smoke_path)
        if smoke.get("status") != "PASS" or any(str(smoke.get(key)) != value for key, value in hashes.items()):
            raise DirectPoolFailure("current sources do not have a passing synthetic smoke")
        rows = load_inputs(cfg)
        manifest_path = root / "neutral_extended_text_manifest.jsonl"
        manifest_sha = base.write_jsonl_new(manifest_path, rows)
        prepare = {
            "schema_version": 1,
            "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_PREPARE_RECEIPT",
            "status": "NEUTRAL_EXTENDED_TEXT_POOL_FROZEN_WITHOUT_SNAPSHOT_ACCESS",
            "created_at": utc_now(),
            "rows": len(rows),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "input_hashes": {name: cfg["inputs"][name]["sha256"] for name in cfg["source_priority"]},
            "input_receipt_hashes": {
                name: cfg["inputs"][name]["receipt_sha256"] for name in cfg["source_priority"]
            },
            "v45_unblock_receipt_sha256": cfg["inputs"]["v45_family_vote"]["unblock_receipt_sha256"],
            "dataset_a_snapshot_read": False,
            "protected_files": base.protected_hashes(cfg),
            **hashes,
        }
        prepare_path = root / "prepare_receipt.json"
        prepare_sha = base.write_json_new(prepare_path, prepare)
        protocol_hashes: dict[str, str] = {}
        prepare_hashes: dict[str, str] = {}
        for candidate in CANDIDATES:
            directory = root / candidate
            protocol_payload = {
                "schema_version": 1,
                "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_CANDIDATE_PROTOCOL",
                "protocol_id": cfg["protocol_id"],
                "status": cfg["status"],
                "evidence_class": cfg["evidence_class"],
                "candidate": candidate,
                "definition": cfg["candidates"][candidate],
                "source_priority": cfg["source_priority"],
                "v45_semantics": "DERIVED_TEXT_ONLY_NOT_AN_INDEPENDENT_VOTE",
                "prompts_sha256": sha256_text(json.dumps(cfg["prompts"], ensure_ascii=False, sort_keys=True)),
                "model_weight_sha256": cfg["model"]["weight_sha256"],
                "master_protocol": {"path": str(CONFIG_PATH), "sha256": hashes["protocol_sha256"]},
                "dataset_a_labels_available_to_prediction": False,
            }
            protocol_hashes[candidate] = base.write_json_new(directory / "protocol.json", protocol_payload)
            prepare_hashes[candidate] = base.write_json_new(directory / "prepare_receipt.json", {
                **prepare, "candidate": candidate,
                "shared_prepare_receipt": {"path": str(prepare_path), "sha256": prepare_sha},
            })
        freeze = {
            "schema_version": 1,
            "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_CAMPAIGN_FREEZE_RECEIPT",
            "status": "FROZEN_BEFORE_BOTH_QWEN_PREDICTION_SEALS_AND_SNAPSHOT_ACCESS",
            "created_at": utc_now(),
            **hashes,
            "protocol_id": cfg["protocol_id"],
            "evidence_class": cfg["evidence_class"],
            "rows": len(rows),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "shared_prepare_receipt_sha256": prepare_sha,
            "candidates": list(CANDIDATES),
            "candidate_protocol_sha256": protocol_hashes,
            "candidate_prepare_sha256": prepare_hashes,
            "holm_family": list(CANDIDATES),
            "audit_summary": audit,
            "dataset_a_snapshot_read": False,
            "protected_files": base.protected_hashes(cfg),
            "git": base.git_state(),
        }
        base.write_json_new(freeze_path, freeze)
        print(json.dumps({"status": freeze["status"], "rows": len(rows),
                          "candidates": list(CANDIDATES)}, ensure_ascii=False))


def require_frozen(cfg: dict[str, Any]) -> dict[str, Any]:
    root = resolve(str(cfg["output_root"]))
    freeze = base.read_json(root / "CAMPAIGN_FREEZE_RECEIPT.json")
    for key, value in _freeze_hashes().items():
        if str(freeze.get(key)) != value:
            raise DirectPoolFailure(f"frozen {key} drift")
    manifest = Path(str(freeze["manifest"]["path"]))
    base.require_hash(manifest, str(freeze["manifest"]["sha256"]), "frozen neutral manifest")
    base.protected_hashes(cfg)
    return freeze


def _write_no_go(root: Path, stage: str, error: BaseException) -> Path:
    path = root / f"QWEN_TECHNICAL_NO_GO_{utc_now().replace(':', '').replace('+', '_')}.json"
    payload = {
        "schema_version": 1,
        "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_TECHNICAL_NO_GO_RECEIPT",
        "status": "STOPPED_WITH_PARTIAL_CHECKPOINTS_PRESERVED_FOR_EXACT_RESUME",
        "created_at": utc_now(),
        "failed_stage": stage,
        "error": f"{type(error).__name__}:{error}",
        "dataset_a_snapshot_read": False,
    }
    base.write_json_new(path, payload)
    return path


def _seal_candidate(
    cfg: dict[str, Any], freeze: dict[str, Any], candidate: str,
    predictions: list[dict[str, str]], traces: list[dict[str, Any]], runtime: dict[str, Any],
) -> dict[str, Any]:
    root = resolve(str(cfg["output_root"]))
    directory = root / candidate
    receipt_path = directory / "prediction_seal_receipt.json"
    if receipt_path.is_file():
        receipt = base.read_json(receipt_path)
        base.require_hash(Path(str(receipt["prediction"]["path"])), str(receipt["prediction"]["sha256"]), f"{candidate} prediction")
        base.require_hash(Path(str(receipt["trace"]["path"])), str(receipt["trace"]["sha256"]), f"{candidate} trace")
        return receipt
    base.validate_order(predictions, int(cfg["expected_rows"]), candidate)
    base.validate_order(traces, int(cfg["expected_rows"]), f"{candidate} trace")
    if any(set(row) != {"row_id", "content"} for row in predictions):
        raise DirectPoolFailure("prediction schema must be exactly row_id/content")
    forbidden = {str(value).lower() for value in cfg["forbidden_prediction_or_trace_fields"]}
    hits = base.forbidden_hits([*predictions, *traces], forbidden)
    if hits:
        raise DirectPoolFailure(f"forbidden fields before seal: {hits}")
    prediction_path = directory / "predictions_sealed.jsonl"
    trace_path = directory / "decision_trace_sealed.jsonl"
    prediction_sha = base.write_jsonl_new(prediction_path, predictions)
    trace_sha = base.write_jsonl_new(trace_path, traces)
    receipt = {
        "schema_version": 1,
        "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_PREDICTION_SEAL_RECEIPT",
        "status": "PREDICTIONS_SEALED_BEFORE_THIS_RUNNER_OPENED_DATASET_A_SNAPSHOT",
        "created_at": utc_now(),
        "candidate": candidate,
        "rows": len(predictions),
        "prediction": {"path": str(prediction_path), "sha256": prediction_sha},
        "trace": {"path": str(trace_path), "sha256": trace_sha},
        "protocol_sha256": base.sha256_file(directory / "protocol.json"),
        "prepare_receipt_sha256": base.sha256_file(directory / "prepare_receipt.json"),
        "campaign_freeze_receipt_sha256": base.sha256_file(root / "CAMPAIGN_FREEZE_RECEIPT.json"),
        "output_nonempty": sum(bool(normalize_text(row["content"])) for row in predictions),
        "output_source_membership_counts": dict(Counter(
            source for row in traces for source in row.get("output_source_members", [])
        )),
        "output_primary_source_counts": dict(Counter(
            (row.get("output_source_members") or ["empty"])[0] for row in traces
        )),
        "fallback_reason_counts": dict(Counter(str(row.get("fallback_reason") or "") for row in traces)),
        "runtime": runtime,
        "forbidden_field_hits": hits,
        "dataset_a_snapshot_read": False,
        "protected_files": base.protected_hashes(cfg),
        "frozen_source_hashes": {key: freeze[key] for key in ("protocol_sha256", "runner_sha256", "tests_sha256")},
        "git": freeze["git"],
    }
    base.write_json_new(receipt_path, receipt)
    return receipt


def stage_run(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze = require_frozen(cfg)
    if all((root / candidate / "prediction_seal_receipt.json").is_file() for candidate in CANDIDATES):
        print(json.dumps({"status": "ALREADY_SEALED", "candidates": list(CANDIDATES)}, ensure_ascii=False))
        return
    with base.writer_lock(root, "run"):
        rows = base.read_jsonl(Path(str(freeze["manifest"]["path"])))
        base.validate_order(rows, int(cfg["expected_rows"]), "neutral manifest")
        groups_by_row = {str(row["row_id"]): merge_candidates(row, cfg) for row in rows}
        shared_dir = root / "shared_qwen"
        shared_path = shared_dir / "qwen_decisions_sealed.jsonl"
        shared_receipt_path = shared_dir / "prediction_seal_receipt.json"
        runtime: dict[str, Any] = {
            "runtime_seconds_this_invocation": 0.0,
            "peak_allocated_vram_bytes": 0,
            "peak_reserved_vram_bytes": 0,
            "peak_rss_bytes": 0,
            "request_stages": [],
        }
        all_records: list[dict[str, Any]]
        if shared_path.is_file():
            shared_receipt = base.read_json(shared_receipt_path)
            base.require_hash(shared_path, str(shared_receipt["decisions"]["sha256"]), "shared decisions")
            all_records = base.read_jsonl(shared_path)
            runtime = dict(shared_receipt["runtime"])
        else:
            model = tokenizer = torch = None
            stage = "model_load"
            started = time.perf_counter()
            try:
                model, tokenizer, torch = base.load_qwen(cfg)
                torch.manual_seed(int(cfg["runtime"]["seed"]))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(cfg["runtime"]["seed"]))
                    torch.cuda.reset_peak_memory_stats()

                stage = "binary_initial"
                initial_requests = initial_binary_requests(cfg, groups_by_row)
                seeded = seed_reusable_binary_cache(
                    cfg, initial_requests, shared_dir / "binary_initial.partial.jsonl"
                )
                initial_values, meta = run_request_stage(
                    cfg, model, tokenizer, torch, stage, initial_requests,
                    shared_dir / "binary_initial.partial.jsonl",
                    int(cfg["runtime"]["binary_max_new_tokens"]),
                )
                meta["seeded_from_exact_old_prompt_cache_this_invocation"] = seeded
                runtime["request_stages"].append(meta)
                initial_records = _request_dict(initial_values)

                stage = "binary_review"
                review_requests = binary_review_requests(cfg, groups_by_row, initial_records)
                review_values, meta = run_request_stage(
                    cfg, model, tokenizer, torch, stage, review_requests,
                    shared_dir / "binary_review.partial.jsonl",
                    int(cfg["runtime"]["binary_review_max_new_tokens"]),
                )
                runtime["request_stages"].append(meta)
                review_records = _request_dict(review_values)

                initial_states = {
                    row_id: initial_state(groups, initial_records)[0]
                    for row_id, groups in groups_by_row.items()
                }
                reviewed_states = {
                    row_id: reviewed_state(cfg, groups, initial_records, review_records)[0]
                    for row_id, groups in groups_by_row.items()
                }
                stage = "selector"
                selector_requests = selector_requests_for_states(
                    cfg, [*initial_states.values(), *reviewed_states.values()]
                )
                selector_values, meta = run_request_stage(
                    cfg, model, tokenizer, torch, stage, selector_requests,
                    shared_dir / "selector.partial.jsonl",
                    int(cfg["runtime"]["selector_max_new_tokens"]),
                )
                runtime["request_stages"].append(meta)
                selector_records = _request_dict(selector_values)

                stage = "winner_review"
                winner_requests = winner_review_requests_for_rows(
                    cfg, reviewed_states, selector_records
                )
                winner_values, meta = run_request_stage(
                    cfg, model, tokenizer, torch, stage, winner_requests,
                    shared_dir / "winner_review.partial.jsonl",
                    int(cfg["runtime"]["winner_review_max_new_tokens"]),
                )
                runtime["request_stages"].append(meta)
                all_records = [*initial_values, *review_values, *selector_values, *winner_values]
                runtime["runtime_seconds_this_invocation"] = time.perf_counter() - started
                runtime["peak_allocated_vram_bytes"] = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
                runtime["peak_reserved_vram_bytes"] = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
                runtime["peak_rss_bytes"] = max(
                    [int(item.get("peak_rss_bytes") or 0) for item in runtime["request_stages"]] or [0]
                )
                shared_sha = base.write_jsonl_new(shared_path, all_records)
                elapsed_values = [float(row.get("elapsed_ms_per_item") or 0.0) for row in all_records]
                elapsed_values.sort()
                def percentile(probability: float) -> float:
                    if not elapsed_values:
                        return 0.0
                    index = min(len(elapsed_values) - 1, max(0, round((len(elapsed_values) - 1) * probability)))
                    return elapsed_values[index]
                shared_receipt = {
                    "schema_version": 1,
                    "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_SHARED_DECISION_SEAL_RECEIPT",
                    "status": "ALL_SHARED_QWEN_REQUESTS_SEALED_BEFORE_THIS_RUNNER_OPENED_DATASET_A_SNAPSHOT",
                    "created_at": utc_now(),
                    "decisions": {"path": str(shared_path), "sha256": shared_sha, "rows": len(all_records)},
                    "request_counts": dict(Counter(str(row["stage"]) for row in all_records)),
                    "parse_status_counts": {
                        stage_name: dict(Counter(
                            str(row.get("parse_status")) for row in all_records if row["stage"] == stage_name
                        ))
                        for stage_name in sorted({str(row["stage"]) for row in all_records})
                    },
                    "exact_old_binary_cache_hits": sum(
                        row.get("cache_source") == "QWEN_TRACK_TEXT_PIPELINE_R1_EXACT_PROMPT_MATCH"
                        for row in all_records
                    ),
                    "latency_ms_per_item_p50": percentile(0.5),
                    "latency_ms_per_item_p95": percentile(0.95),
                    "model_weight_sha256": cfg["model"]["weight_sha256"],
                    "runtime": runtime,
                    "dataset_a_snapshot_read": False,
                    "protected_files": base.protected_hashes(cfg),
                }
                base.write_json_new(shared_receipt_path, shared_receipt)
            except BaseException as error:
                no_go = _write_no_go(root, stage, error)
                print(json.dumps({"status": "NO_GO_CHECKPOINT_PRESERVED", "stage": stage,
                                  "receipt": str(no_go), "error": f"{type(error).__name__}:{error}"},
                                 ensure_ascii=False), flush=True)
                raise
            finally:
                if model is not None:
                    del model
                if tokenizer is not None:
                    del tokenizer
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        initial_values = [row for row in all_records if row.get("stage") == "binary_initial"]
        review_values = [row for row in all_records if row.get("stage") == "binary_review"]
        selector_values = [row for row in all_records if row.get("stage") == "selector"]
        winner_values = [row for row in all_records if row.get("stage") == "winner_review"]
        predictions, traces = derive_outputs(
            cfg, rows, initial_values, review_values, selector_values, winner_values
        )
        seals = {
            candidate: _seal_candidate(cfg, freeze, candidate, predictions[candidate], traces[candidate], runtime)
            for candidate in CANDIDATES
        }
        completion = {
            "schema_version": 1,
            "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_RUN_COMPLETION_RECEIPT",
            "status": "TWO_REAL_PREDICTION_SEALS_COMPLETE_BEFORE_SNAPSHOT_ACCESS",
            "created_at": utc_now(),
            "candidate_prediction_sha256": {
                name: value["prediction"]["sha256"] for name, value in seals.items()
            },
            "shared_qwen_receipt_sha256": base.sha256_file(shared_receipt_path),
            "dataset_a_snapshot_read": False,
            "protected_files": base.protected_hashes(cfg),
        }
        completion_path = root / "RUN_COMPLETION_RECEIPT.json"
        if not completion_path.is_file():
            base.write_json_new(completion_path, completion)
        print(json.dumps({"status": completion["status"], "seals": {
            name: value["prediction"]["sha256"] for name, value in seals.items()
        }}, ensure_ascii=False, indent=2))


def _verify_candidate(cfg: dict[str, Any], candidate: str) -> dict[str, Any]:
    root = resolve(str(cfg["output_root"]))
    directory = root / candidate
    receipt = base.read_json(directory / "prediction_seal_receipt.json")
    prediction_path = Path(str(receipt["prediction"]["path"]))
    trace_path = Path(str(receipt["trace"]["path"]))
    base.require_hash(prediction_path, str(receipt["prediction"]["sha256"]), f"{candidate} prediction")
    base.require_hash(trace_path, str(receipt["trace"]["sha256"]), f"{candidate} trace")
    predictions = base.read_jsonl(prediction_path)
    traces = base.read_jsonl(trace_path)
    base.validate_order(predictions, int(cfg["expected_rows"]), candidate)
    base.validate_order(traces, int(cfg["expected_rows"]), f"{candidate} trace")
    if any(set(row) != {"row_id", "content"} for row in predictions):
        raise DirectPoolFailure(f"{candidate}: strict prediction schema drift")
    forbidden = {str(value).lower() for value in cfg["forbidden_prediction_or_trace_fields"]}
    hits = base.forbidden_hits([*predictions, *traces], forbidden)
    if hits:
        raise DirectPoolFailure(f"{candidate}: forbidden sealed fields: {hits}")
    return {
        "candidate": candidate,
        "prediction_sha256": receipt["prediction"]["sha256"],
        "trace_sha256": receipt["trace"]["sha256"],
        "rows": len(predictions),
        "forbidden_hits": hits,
    }


def stage_verify(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze = require_frozen(cfg)
    shared_receipt = base.read_json(root / "shared_qwen/prediction_seal_receipt.json")
    base.require_hash(
        Path(str(shared_receipt["decisions"]["path"])),
        str(shared_receipt["decisions"]["sha256"]), "shared Qwen decisions",
    )
    verified = [_verify_candidate(cfg, candidate) for candidate in CANDIDATES]
    receipt = {
        "schema_version": 1,
        "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_VERIFY_RECEIPT",
        "status": "BOTH_PREDICTION_SEALS_VERIFIED_DATASET_A_SNAPSHOT_EVALUATION_MAY_START",
        "created_at": utc_now(),
        "candidates": verified,
        "freeze_receipt_sha256": base.sha256_file(root / "CAMPAIGN_FREEZE_RECEIPT.json"),
        "shared_qwen_receipt_sha256": base.sha256_file(root / "shared_qwen/prediction_seal_receipt.json"),
        "frozen_source_hashes": {key: freeze[key] for key in ("protocol_sha256", "runner_sha256", "tests_sha256")},
        "dataset_a_snapshot_read": False,
        "protected_files": base.protected_hashes(cfg),
    }
    path = root / "VERIFY_RECEIPT.json"
    if path.is_file():
        old = base.read_json(path)
        if old.get("candidates") != receipt["candidates"]:
            raise DirectPoolFailure("existing verify receipt candidate state drift")
    else:
        base.write_json_new(path, receipt)
    print(json.dumps({"status": receipt["status"], "candidates": verified}, ensure_ascii=False, indent=2))


def _mcnemar(baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline_only = sum(
        bool(baseline[row_id]["exact_correct"]) and not bool(candidate[row_id]["exact_correct"])
        for row_id in baseline
    )
    candidate_only = sum(
        not bool(baseline[row_id]["exact_correct"]) and bool(candidate[row_id]["exact_correct"])
        for row_id in baseline
    )
    return {
        "baseline_only_correct": baseline_only,
        "candidate_only_correct": candidate_only,
        "p": base.exact_mcnemar_p(baseline_only, candidate_only),
    }


def _comparison(source: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_cer": source["cer"], "target_cer": target["cer"],
        "cer_delta_target_minus_source": target["cer"] - source["cer"],
        "source_rr": source["rr"], "target_rr": target["rr"],
        "rr_delta_target_minus_source": target["rr"] - source["rr"],
        "source_quality": source["equal_weight_quality"],
        "target_quality": target["equal_weight_quality"],
        "quality_delta_target_minus_source": target["equal_weight_quality"] - source["equal_weight_quality"],
        "error_characters_delta_target_minus_source": target["error_characters"] - source["error_characters"],
        "false_accepts_delta_target_minus_source": target["negative_false_accepts"] - source["negative_false_accepts"],
    }


def _result_markdown(
    candidate: str, metrics: dict[str, Any], q3_metrics: dict[str, Any],
    bootstrap: dict[str, Any], holm: dict[str, Any], specialty: dict[str, Any],
) -> str:
    quality_ci = bootstrap["quality_delta_candidate_minus_baseline"]["ci95"]
    return (
        f"# {candidate}：固定扩展文本池直接诊断\n\n"
        f"- 证据类别：`DATASET_A_POSTHOC_TEXT_PIPELINE_DIAGNOSTIC_NOT_B_CLEAN`\n"
        f"- CER：`{metrics['error_characters']}/{metrics['reference_characters']} = {metrics['cer']:.10f}`\n"
        f"- RR：`{metrics['rr']:.10f}`，负样本误接受 `{metrics['negative_false_accepts']}` 条\n"
        f"- 等权质量：`{metrics['equal_weight_quality']:.10f}`\n"
        f"- 相对 V5：CER 改善 `{metrics['cer_absolute_improvement']:+.10f}`，RR `{metrics['rr_delta']:+.10f}`，质量 `{metrics['equal_weight_quality_delta']:+.10f}`\n"
        f"- 相对旧 Q3：CER `{metrics['cer'] - q3_metrics['cer']:+.10f}`，RR `{metrics['rr'] - q3_metrics['rr']:+.10f}`\n"
        f"- paired cluster-assignment bootstrap 质量差 CI95：`[{quality_ci[0]:+.10f}, {quality_ci[1]:+.10f}]`\n"
        f"- Holm-Bonferroni：`p_adj={holm['adjusted_p']:.6g}`\n"
        f"- 260 类队列（V5 完全正确、Q3 错）实际救回：`{specialty['v5_correct_q3_wrong_rescued']}/{specialty['v5_correct_q3_wrong_total']}`\n\n"
        "本实验没有声学身份门，因此文本完整的负样本仍可能被放行；结果只能判断扩展 ASR 候选池和受限自我复核是否有效。\n"
    )


def stage_evaluate_a(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    total_path = root / "QWEN_EXTENDED_POOL_DIRECT_TOTAL_EVALUATION_RECEIPT.json"
    if total_path.is_file():
        total = base.read_json(total_path)
        print(json.dumps({"status": total["status"], "candidates": total["candidates"]}, ensure_ascii=False, indent=2))
        return
    verify_path = root / "VERIFY_RECEIPT.json"
    verify = base.read_json(verify_path)
    if verify.get("status") != "BOTH_PREDICTION_SEALS_VERIFIED_DATASET_A_SNAPSHOT_EVALUATION_MAY_START":
        raise DirectPoolFailure("Dataset A snapshot may not be opened before successful verify")
    for candidate in CANDIDATES:
        _verify_candidate(cfg, candidate)
    with base.writer_lock(root, "evaluate-a"):
        sealed_state = {
            candidate: base.read_json(root / candidate / "prediction_seal_receipt.json")["prediction"]["sha256"]
            for candidate in CANDIDATES
        }
        start_path = root / "DATASET_A_SNAPSHOT_EVALUATION_STARTED_RECEIPT.json"
        if start_path.is_file():
            start = base.read_json(start_path)
            if start.get("candidate_prediction_sha256") != sealed_state:
                raise DirectPoolFailure("evaluation resume candidate state drift")
        else:
            start = {
                "schema_version": 1,
                "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_DATASET_A_SNAPSHOT_EVALUATION_STARTED",
                "status": "STARTED_ONLY_AFTER_BOTH_SEALS_AND_VERIFY",
                "created_at": utc_now(),
                "candidate_prediction_sha256": sealed_state,
                "verify_receipt_sha256": base.sha256_file(verify_path),
                "snapshot_expected_sha256": cfg["evaluation"]["dataset_a_snapshot_sha256"],
                "original_dataset_a_key_read_by_this_runner": False,
                "immutable_snapshot_access_count_for_this_experiment": 1,
            }
            base.write_json_new(start_path, start)

        snapshot_path = resolve(str(cfg["evaluation"]["dataset_a_snapshot"]))
        snapshot_receipt_path = resolve(str(cfg["evaluation"]["dataset_a_snapshot_receipt"]))
        base.require_hash(snapshot_path, str(cfg["evaluation"]["dataset_a_snapshot_sha256"]), "Dataset A snapshot")
        base.require_hash(snapshot_receipt_path, str(cfg["evaluation"]["dataset_a_snapshot_receipt_sha256"]), "Dataset A snapshot receipt")
        snapshot_receipt = base.read_json(snapshot_receipt_path)
        keys = base.read_jsonl(snapshot_path)
        identifiers = base.validate_order(keys, int(cfg["expected_rows"]), "Dataset A snapshot")
        positive_ids = [str(row["row_id"]) for row in keys if row.get("split") == "pos"]
        negative_ids = [str(row["row_id"]) for row in keys if row.get("split") == "neg"]
        reference_characters = sum(
            len(normalize_text(str(row.get("reference_text") or "")))
            for row in keys if row.get("split") == "pos"
        )
        if (len(positive_ids), len(negative_ids), reference_characters) != (
            int(cfg["evaluation"]["positive_rows"]), int(cfg["evaluation"]["negative_rows"]),
            int(cfg["evaluation"]["reference_characters"]),
        ):
            raise DirectPoolFailure("Dataset A snapshot contract drift")
        clusters = {str(row["row_id"]): str(row.get("cluster_id") or row["row_id"]) for row in keys}

        manifest = base.read_jsonl(Path(str(base.read_json(root / "CAMPAIGN_FREEZE_RECEIPT.json")["manifest"]["path"])))
        manifest_map = {str(row["row_id"]): row for row in manifest}
        baseline_texts = {row_id: str(row["v5"]) for row_id, row in manifest_map.items()}
        baseline_rows = base.metric_rows(keys, baseline_texts)
        baseline_metric = base.summarize_candidate(baseline_rows, baseline_rows, positive_ids, negative_ids)

        q3_spec = cfg["diagnostic_comparators"]
        q3_path = resolve(str(q3_spec["q3_prediction"]))
        base.require_hash(q3_path, str(q3_spec["q3_prediction_sha256"]), "Q3 comparator prediction")
        base.require_hash(resolve(str(q3_spec["q3_receipt"])), str(q3_spec["q3_receipt_sha256"]), "Q3 comparator receipt")
        q3_predictions = base.read_jsonl(q3_path)
        base.validate_order(q3_predictions, len(identifiers), "Q3 comparator")
        q3_rows = base.metric_rows(keys, {str(row["row_id"]): str(row["content"]) for row in q3_predictions})
        q3_metric = base.summarize_candidate(baseline_rows, q3_rows, positive_ids, negative_ids)

        evaluated_rows: dict[str, dict[str, dict[str, Any]]] = {}
        metrics: dict[str, dict[str, Any]] = {}
        boot: dict[str, dict[str, Any]] = {}
        mcnemar: dict[str, dict[str, Any]] = {}
        for candidate in CANDIDATES:
            predictions = base.read_jsonl(root / candidate / "predictions_sealed.jsonl")
            base.validate_order(predictions, len(identifiers), candidate)
            current = base.metric_rows(keys, {str(row["row_id"]): str(row["content"]) for row in predictions})
            evaluated_rows[candidate] = current
            metrics[candidate] = base.summarize_candidate(baseline_rows, current, positive_ids, negative_ids)
            boot[candidate] = base.paired_cluster_bootstrap(
                baseline_rows, current, set(positive_ids), set(negative_ids), clusters,
                int(cfg["evaluation"]["bootstrap_replicates"]), int(cfg["evaluation"]["bootstrap_seed"]),
            )
            mcnemar[candidate] = _mcnemar(baseline_rows, current)
        e1_rows = evaluated_rows[CANDIDATES[0]]
        e2_rows = evaluated_rows[CANDIDATES[1]]
        e2_vs_e1_boot = base.paired_cluster_bootstrap(
            e1_rows, e2_rows, set(positive_ids), set(negative_ids), clusters,
            int(cfg["evaluation"]["bootstrap_replicates"]), int(cfg["evaluation"]["bootstrap_seed"]) + 1,
        )
        holm = {
            "quality_vs_v5": base.holm_bonferroni({
                name: value["quality_delta_candidate_minus_baseline"]["p_not_better"]
                for name, value in boot.items()
            }, float(cfg["evaluation"]["holm_alpha"])),
            "cer_vs_v5": base.holm_bonferroni({
                name: value["cer_delta_candidate_minus_baseline"]["p_not_better"]
                for name, value in boot.items()
            }, float(cfg["evaluation"]["holm_alpha"])),
            "rr_vs_v5": base.holm_bonferroni({
                name: value["rr_delta_candidate_minus_baseline"]["p_not_better"]
                for name, value in boot.items()
            }, float(cfg["evaluation"]["holm_alpha"])),
            "mcnemar_vs_v5": base.holm_bonferroni({name: value["p"] for name, value in mcnemar.items()}, float(cfg["evaluation"]["holm_alpha"])),
        }

        queue_ids = [
            row_id for row_id in positive_ids
            if int(baseline_rows[row_id]["errors"]) == 0 and int(q3_rows[row_id]["errors"]) > 0
        ]
        track_oracle_errors: dict[str, int] = {}
        for row_id in positive_ids:
            key = next(row for row in keys if row["row_id"] == row_id)
            texts = {
                source: str(manifest_map[row_id][source])
                for source in ("firered_track_top1", "firered_track_top2")
            }
            values = [
                base.metric_rows([key], {row_id: text})[row_id]["errors"] for text in texts.values()
            ]
            values.append(len(normalize_text(str(key.get("reference_text") or ""))))
            track_oracle_errors[row_id] = int(min(values))
        track_limited_ids = [row_id for row_id in positive_ids if track_oracle_errors[row_id] > 0]

        shared_records = base.read_jsonl(root / "shared_qwen/qwen_decisions_sealed.jsonl")
        binary_review_transitions = Counter(
            f"{row.get('initial_decision')}->{row.get('final_decision')}"
            for row in shared_records if row.get("stage") == "binary_review"
        )
        winner_review_changes = Counter(
            "changed" if row.get("changed") else "confirmed"
            for row in shared_records if row.get("stage") == "winner_review"
        )
        winner_risks = Counter(
            str(row.get("risk") or "none")
            for row in shared_records if row.get("stage") == "winner_review"
        )
        specialty: dict[str, dict[str, Any]] = {}
        for candidate in CANDIDATES:
            current = evaluated_rows[candidate]
            specialty[candidate] = {
                "v5_correct_q3_wrong_total": len(queue_ids),
                "v5_correct_q3_wrong_rescued": sum(int(current[row_id]["errors"]) == 0 for row_id in queue_ids),
                "track_pool_oracle_still_wrong_total": len(track_limited_ids),
                "track_pool_oracle_still_wrong_improved": sum(
                    int(current[row_id]["errors"]) < track_oracle_errors[row_id] for row_id in track_limited_ids
                ),
                "track_pool_oracle_still_wrong_exact": sum(
                    int(current[row_id]["errors"]) == 0 for row_id in track_limited_ids
                ),
            }
        e1_to_e2 = {
            "changed_rows": sum(e1_rows[row_id]["text"] != e2_rows[row_id]["text"] for row_id in identifiers),
            "positive_improved_rows": sum(
                int(e2_rows[row_id]["errors"]) < int(e1_rows[row_id]["errors"]) for row_id in positive_ids
            ),
            "positive_harmed_rows": sum(
                int(e2_rows[row_id]["errors"]) > int(e1_rows[row_id]["errors"]) for row_id in positive_ids
            ),
            "fixed_negative_false_accepts": sum(
                bool(e1_rows[row_id]["nonempty"]) and not bool(e2_rows[row_id]["nonempty"]) for row_id in negative_ids
            ),
            "new_negative_false_accepts": sum(
                not bool(e1_rows[row_id]["nonempty"]) and bool(e2_rows[row_id]["nonempty"]) for row_id in negative_ids
            ),
        }

        created_at = str(start["created_at"])
        candidate_results: dict[str, Any] = {}
        fields = [
            "row_id", "split", "cluster_id", "reference_text", "v5_content", "q3_content",
            "candidate_content", "v5_errors", "q3_errors", "candidate_errors",
            "error_delta_candidate_minus_v5", "v5_exact_correct", "q3_exact_correct",
            "candidate_exact_correct", "change_category",
        ]
        key_map = {str(row["row_id"]): row for row in keys}
        q3_texts = {str(row["row_id"]): str(row["content"]) for row in q3_predictions}
        for candidate in CANDIDATES:
            current = evaluated_rows[candidate]
            prediction_texts = {
                str(row["row_id"]): str(row["content"])
                for row in base.read_jsonl(root / candidate / "predictions_sealed.jsonl")
            }
            details = []
            for row_id in identifiers:
                split = str(key_map[row_id]["split"])
                if split == "pos":
                    delta = int(current[row_id]["errors"]) - int(baseline_rows[row_id]["errors"])
                    category = "improved" if delta < 0 else "harmed" if delta > 0 else "unchanged"
                elif baseline_rows[row_id]["nonempty"] and not current[row_id]["nonempty"]:
                    category = "fixed_false_accept"
                elif not baseline_rows[row_id]["nonempty"] and current[row_id]["nonempty"]:
                    category = "new_false_accept"
                else:
                    category = "unchanged"
                details.append({
                    "row_id": row_id,
                    "split": split,
                    "cluster_id": clusters[row_id],
                    "reference_text": str(key_map[row_id].get("reference_text") or "") if split == "pos" else "",
                    "v5_content": baseline_rows[row_id]["text"],
                    "q3_content": q3_texts[row_id],
                    "candidate_content": prediction_texts[row_id],
                    "v5_errors": baseline_rows[row_id]["errors"],
                    "q3_errors": q3_rows[row_id]["errors"],
                    "candidate_errors": current[row_id]["errors"],
                    "error_delta_candidate_minus_v5": int(current[row_id]["errors"]) - int(baseline_rows[row_id]["errors"]),
                    "v5_exact_correct": baseline_rows[row_id]["exact_correct"],
                    "q3_exact_correct": q3_rows[row_id]["exact_correct"],
                    "candidate_exact_correct": current[row_id]["exact_correct"],
                    "change_category": category,
                })
            directory = root / candidate
            detail_path = directory / "evaluation_rows.csv"
            detail_sha = base.write_csv_or_verify(detail_path, details, fields)
            seal = base.read_json(directory / "prediction_seal_receipt.json")
            matrix = [{
                "created_at": created_at,
                "git_commit": base.read_json(root / "CAMPAIGN_FREEZE_RECEIPT.json")["git"]["commit"],
                "protocol_id": cfg["protocol_id"],
                "candidate": candidate,
                "evidence_class": cfg["evidence_class"],
                "random_seed": cfg["evaluation"]["bootstrap_seed"],
                "data_split": "Dataset_A_immutable_snapshot_posthoc_diagnostic",
                "cer": metrics[candidate]["cer"],
                "error_characters": metrics[candidate]["error_characters"],
                "rr": metrics[candidate]["rr"],
                "false_accepts": metrics[candidate]["negative_false_accepts"],
                "equal_weight_quality": metrics[candidate]["equal_weight_quality"],
                "runtime_seconds": seal["runtime"].get("runtime_seconds_this_invocation", 0.0),
                "peak_vram_bytes": seal["runtime"].get("peak_allocated_vram_bytes", 0),
                "peak_rss_bytes": seal["runtime"].get("peak_rss_bytes", 0),
                "decision": "A_POSTHOC_DIAGNOSTIC_ONLY",
            }]
            matrix_path = directory / "experiment_matrix.csv"
            matrix_sha = base.write_csv_or_verify(matrix_path, matrix, list(matrix[0]))
            result_text = _result_markdown(
                candidate, metrics[candidate], q3_metric, boot[candidate],
                holm["quality_vs_v5"][candidate], specialty[candidate],
            )
            result_path = directory / "result.md"
            result_sha = base.write_or_verify_text(result_path, result_text)
            receipt = {
                "schema_version": 1,
                "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_CANDIDATE_EVALUATION_RECEIPT",
                "status": "A_POSTHOC_DIAGNOSTIC_EVALUATED_FROM_IMMUTABLE_SNAPSHOT",
                "created_at": created_at,
                "candidate": candidate,
                "evidence_class": cfg["evidence_class"],
                "metrics_vs_v5": metrics[candidate],
                "metrics_q3_comparator": q3_metric,
                "paired_cluster_assignment_bootstrap_vs_v5": boot[candidate],
                "mcnemar_exact_vs_v5": mcnemar[candidate],
                "holm_bonferroni": {family: values[candidate] for family, values in holm.items()},
                "specialty_diagnostics": specialty[candidate],
                "cluster_summary": snapshot_receipt["cluster_summary"],
                "evaluation_rows": {"path": str(detail_path), "sha256": detail_sha, "rows": len(details)},
                "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha},
                "result_markdown": {"path": str(result_path), "sha256": result_sha},
                "prediction_seal_receipt_sha256": base.sha256_file(directory / "prediction_seal_receipt.json"),
                "dataset_a_snapshot": {"path": str(snapshot_path), "sha256": base.sha256_file(snapshot_path)},
                "original_dataset_a_key_read_by_this_runner": False,
                "formal_default_changed": False,
            }
            receipt_path = directory / "evaluation_receipt.json"
            receipt_sha = base.write_or_verify_json(receipt_path, receipt)
            candidate_results[candidate] = {
                **metrics[candidate],
                "evaluation_receipt_sha256": receipt_sha,
                "prediction_status": seal["status"],
                "specialty_diagnostics": specialty[candidate],
            }

        shared_receipt = base.read_json(root / "shared_qwen/prediction_seal_receipt.json")
        all_metrics = {"V5": baseline_metric, "Q3": q3_metric, **metrics}
        total = {
            "schema_version": 1,
            "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_TOTAL_EVALUATION_RECEIPT",
            "status": "COMPLETE_TWO_REAL_CER_RR_RESULTS_FOR_FIXED_EXTENDED_POOL",
            "created_at": created_at,
            "evidence_class": cfg["evidence_class"],
            "baseline_v5": baseline_metric,
            "q3_comparator": q3_metric,
            "candidates": candidate_results,
            "ablations": {
                "E1_minus_Q3": _comparison(q3_metric, metrics[CANDIDATES[0]]),
                "E2_minus_E1": _comparison(metrics[CANDIDATES[0]], metrics[CANDIDATES[1]]),
                "E2_minus_Q3": _comparison(q3_metric, metrics[CANDIDATES[1]]),
            },
            "paired_cluster_assignment_bootstrap_E2_vs_E1": e2_vs_e1_boot,
            "binary_review_transition_counts": dict(binary_review_transitions),
            "winner_review_change_counts": dict(winner_review_changes),
            "winner_review_risk_counts": dict(winner_risks),
            "E1_to_E2_row_effects": e1_to_e2,
            "qwen_request_summary": {
                "request_counts": shared_receipt["request_counts"],
                "parse_status_counts": shared_receipt["parse_status_counts"],
                "exact_old_binary_cache_hits": shared_receipt["exact_old_binary_cache_hits"],
                "runtime": shared_receipt["runtime"],
            },
            "holm_bonferroni": holm,
            "pareto_front_v5_q3_e1_e2": base._pareto_front(all_metrics),
            "cluster_summary": snapshot_receipt["cluster_summary"],
            "dataset_a_snapshot": {
                "path": str(snapshot_path), "sha256": base.sha256_file(snapshot_path),
                "receipt_sha256": base.sha256_file(snapshot_receipt_path),
            },
            "evaluation_started_receipt_sha256": base.sha256_file(start_path),
            "original_dataset_a_key_read_by_this_runner": False,
            "immutable_snapshot_access_count_for_this_experiment": 1,
            "formal_default": "run_final.ps1 -Profile v5_post_block",
            "formal_default_changed": False,
            "protected_files": base.protected_hashes(cfg),
        }
        total_sha = base.write_json_new(total_path, total)
        table = [
            "# 固定扩展文本池：Dataset A 后验直接诊断\n",
            "| 候选 | CER | RR | 误接受 | 等权质量 | V5正确/Q3错队列救回 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| V5 | {baseline_metric['cer']:.10f} | {baseline_metric['rr']:.10f} | {baseline_metric['negative_false_accepts']} | {baseline_metric['equal_weight_quality']:.10f} | - |",
            f"| Q3 | {q3_metric['cer']:.10f} | {q3_metric['rr']:.10f} | {q3_metric['negative_false_accepts']} | {q3_metric['equal_weight_quality']:.10f} | - |",
        ]
        for candidate in CANDIDATES:
            value = metrics[candidate]
            diag = specialty[candidate]
            table.append(
                f"| {candidate} | {value['cer']:.10f} | {value['rr']:.10f} | "
                f"{value['negative_false_accepts']} | {value['equal_weight_quality']:.10f} | "
                f"{diag['v5_correct_q3_wrong_rescued']}/{diag['v5_correct_q3_wrong_total']} |"
            )
        table.extend([
            "",
            f"E1→E2：改变 {e1_to_e2['changed_rows']} 行，正样本改善 {e1_to_e2['positive_improved_rows']} 行、恶化 {e1_to_e2['positive_harmed_rows']} 行；修复负样本误接受 {e1_to_e2['fixed_negative_false_accepts']} 条、新增 {e1_to_e2['new_negative_false_accepts']} 条。",
            "",
            f"总 receipt：`{total_path}`（SHA256 `{total_sha}`）",
            "",
            "本结果没有声学身份门，是 Dataset A 后验文本层诊断，不能改称 B-clean。正式默认未替换。",
        ])
        base.write_or_verify_text(root / "TOTAL_RESULT.md", "\n".join(table) + "\n")
        print(json.dumps({
            "status": total["status"],
            "baseline_v5": {"cer": baseline_metric["cer"], "rr": baseline_metric["rr"], "quality": baseline_metric["equal_weight_quality"]},
            "q3": {"cer": q3_metric["cer"], "rr": q3_metric["rr"], "quality": q3_metric["equal_weight_quality"]},
            "candidates": {
                name: {"cer": value["cer"], "rr": value["rr"], "quality": value["equal_weight_quality"]}
                for name, value in candidate_results.items()
            },
            "E1_to_E2": e1_to_e2,
            "pareto": total["pareto_front_v5_q3_e1_e2"],
        }, ensure_ascii=False, indent=2))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "synthetic-smoke", "freeze", "run", "verify", "evaluate-a"):
        subparsers.add_parser(command)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    actions = {
        "audit": stage_audit,
        "synthetic-smoke": stage_synthetic_smoke,
        "freeze": stage_freeze,
        "run": stage_run,
        "verify": stage_verify,
        "evaluate-a": stage_evaluate_a,
    }
    actions[args.command](args)


if __name__ == "__main__":
    main()
