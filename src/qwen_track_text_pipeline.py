"""Fast Qwen diagnostic over already-sealed target-track ASR texts.

The prediction path never reads Dataset A labels.  ``evaluate-a`` is gated on
five immutable prediction seals plus ``verify`` and then consumes the already
existing, immutable Dataset A evaluation snapshot exactly as an evaluation
artifact.  This experiment deliberately omits new separation and identity
gating, so its evidence class is diagnostic rather than B-clean.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
import unicodedata
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .metrics import cer_counts, edit_distance, normalize_text


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/qwen_track_text_pipeline_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_qwen_track_text_pipeline.py"
CANDIDATES = (
    "Q0_fixed_top1",
    "Q1_overlap_selector_only",
    "Q2_binary_or_fixed_final",
    "Q3_full_qwen_pipeline",
    "Q4_single_hypothesis_binary",
)
FORBIDDEN_DEFAULT = {
    "split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id"
}
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
REPEATED_RE = re.compile(r"(.)\1{3,}|(..)\2{2,}")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿点]+")
FINAL_PREFIX = "FINAL_JSON:"


class PipelineFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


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


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise PipelineFailure(f"{label} hash mismatch: expected {expected}, got {actual}")
    return actual


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PipelineFailure(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise PipelineFailure(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(value)
    return rows


def _atomic_text_new(path: Path, value: str) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_json_new(path: Path, payload: dict[str, Any]) -> str:
    return _atomic_text_new(
        path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def write_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable JSONL: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv_new(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv_or_verify(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fields), extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    rendered = buffer.getvalue().encode("utf-8-sig")
    if path.is_file():
        if path.read_bytes() != rendered:
            raise PipelineFailure(f"immutable CSV differs on resume: {path}")
        return sha256_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("wb") as handle:
        handle.write(rendered)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_or_verify_json(path: Path, payload: dict[str, Any]) -> str:
    rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") != rendered:
            raise PipelineFailure(f"immutable JSON differs on resume: {path}")
        return sha256_file(path)
    return _atomic_text_new(path, rendered)


def write_or_verify_text(path: Path, value: str) -> str:
    if path.is_file():
        if path.read_text(encoding="utf-8") != value:
            raise PipelineFailure(f"immutable text differs on resume: {path}")
        return sha256_file(path)
    return _atomic_text_new(path, value)


def append_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def writer_lock(root: Path, stage: str) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "ACTIVE_WRITER.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        payload = json.dumps({"pid": os.getpid(), "stage": stage, "created_at": utc_now()})
        os.write(descriptor, payload.encode("utf-8"))
        os.close(descriptor)
        descriptor = -1
        yield
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        lock.unlink(missing_ok=True)


def git_state() -> dict[str, Any]:
    def call(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True,
            text=True, encoding="utf-8"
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


def protected_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    return {
        name: require_hash(resolve(name), str(expected), f"protected file {name}")
        for name, expected in cfg["protected_files"].items()
    }


def forbidden_hits(rows: Iterable[Any], forbidden: set[str] | None = None) -> list[str]:
    blocked = {value.lower() for value in (forbidden or FORBIDDEN_DEFAULT)}
    hits: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in blocked:
                    hits.add(str(key))
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    for row in rows:
        walk(row)
    return sorted(hits)


def canonical_ids(expected: int) -> list[str]:
    return [f"row_{index:08d}" for index in range(expected)]


def validate_order(rows: Sequence[dict[str, Any]], expected: int, label: str) -> list[str]:
    if len(rows) != expected:
        raise PipelineFailure(f"{label}: expected {expected} rows, got {len(rows)}")
    identifiers = [str(row.get("row_id") or "") for row in rows]
    if identifiers != canonical_ids(expected) or len(set(identifiers)) != expected:
        raise PipelineFailure(f"{label}: row_id order or uniqueness differs from canonical contract")
    return identifiers


def text_guard_flags(text: str) -> list[str]:
    flags: list[str] = []
    normalized = normalize_text(text)
    if not normalized:
        flags.append("empty")
    if CONTROL_TOKEN_RE.search(text):
        flags.append("control_token")
    if normalized and REPEATED_RE.search(normalized):
        flags.append("obvious_repetition")
    if any(unicodedata.category(char).startswith("C") and not char.isspace() for char in text):
        flags.append("illegal_control_character")
    return flags


def eligible_text(text: str) -> bool:
    return not text_guard_flags(text)


def edit_similarity(left: str, right: str) -> float:
    left_n, right_n = normalize_text(left), normalize_text(right)
    if not left_n or not right_n:
        return 0.0
    return max(0.0, 1.0 - edit_distance(left_n, right_n) / max(len(left_n), len(right_n), 1))


def _number_tokens(text: str) -> tuple[str, ...]:
    return tuple(NUMBER_RE.findall(normalize_text(text)))


def _has_any(text: str, values: Sequence[str]) -> bool:
    return any(value in text for value in values)


def pair_conflicts(left: str, right: str) -> list[str]:
    left_n, right_n = normalize_text(left), normalize_text(right)
    conflicts: list[str] = []
    if _number_tokens(left_n) != _number_tokens(right_n):
        conflicts.append("number")
    negations = ("不", "没", "别", "禁止", "不要", "无需", "不能", "停止")
    if _has_any(left_n, negations) != _has_any(right_n, negations):
        conflicts.append("negation")

    def action_set(value: str) -> set[str]:
        cleaned = value.replace("开关", "")
        result: set[str] = set()
        groups = {
            "open": ("打开", "开启", "开灯", "开窗", "开机"),
            "close": ("关闭", "关掉", "关灯", "关窗", "关机"),
            "increase": ("增大", "调高", "升高", "加大", "大一点", "高一点"),
            "decrease": ("减小", "调低", "降低", "小一点", "低一点"),
            "left": ("往左", "向左", "左转", "左边"),
            "right": ("往右", "向右", "右转", "右边"),
            "up": ("往上", "向上", "上调"),
            "down": ("往下", "向下", "下调"),
            "play": ("播放", "继续播放"),
            "pause": ("暂停", "停止播放"),
        }
        for name, terms in groups.items():
            if _has_any(cleaned, terms):
                result.add(name)
        return result

    left_actions, right_actions = action_set(left_n), action_set(right_n)
    opposites = (("open", "close"), ("increase", "decrease"), ("left", "right"),
                 ("up", "down"), ("play", "pause"))
    if any((a in left_actions and b in right_actions) or (b in left_actions and a in right_actions)
           for a, b in opposites):
        conflicts.append("opposite_action_or_direction")
    return conflicts


def pair_route(left: str, right: str, cfg: dict[str, Any]) -> dict[str, Any]:
    left_n, right_n = normalize_text(left), normalize_text(right)
    exact = bool(left_n and left_n == right_n)
    similarity = edit_similarity(left, right)
    conflicts = pair_conflicts(left, right)
    short = min(len(left_n), len(right_n)) < int(cfg["routing"]["short_normalized_text_characters"])
    high_overlap = (
        not exact
        and not short
        and similarity >= float(cfg["routing"]["edit_similarity_threshold"])
        and not conflicts
    )
    return {
        "exact_merge": exact,
        "similarity": similarity,
        "short_text_forces_distinct": bool(short and not exact),
        "conflicts": conflicts,
        "high_overlap": high_overlap,
    }


def _load_source(spec: dict[str, Any], expected: int, label: str) -> list[dict[str, Any]]:
    path = resolve(str(spec["path"]))
    require_hash(path, str(spec["sha256"]), label)
    rows = read_jsonl(path)
    validate_order(rows, expected, label)
    forbidden = forbidden_hits(rows)
    if forbidden:
        raise PipelineFailure(f"{label} contains forbidden fields: {forbidden}")
    return rows


def load_inputs(cfg: dict[str, Any]) -> list[dict[str, str]]:
    expected = int(cfg["expected_rows"])
    specs = cfg["inputs"]
    top1 = _load_source(specs["track_top1"], expected, "track top1")
    top2 = _load_source(specs["track_top2"], expected, "track top2")
    v5 = _load_source(specs["v5_fallback"], expected, "V5 fallback")
    rows: list[dict[str, str]] = []
    for left, right, baseline in zip(top1, top2, v5, strict=True):
        identifiers = {str(left["row_id"]), str(right["row_id"]), str(baseline["row_id"])}
        if len(identifiers) != 1:
            raise PipelineFailure("source row alignment drift")
        rows.append({
            "row_id": str(left["row_id"]),
            "track_top1": str(left.get(str(specs["track_top1"]["field"])) or ""),
            "track_top2": str(right.get(str(specs["track_top2"]["field"])) or ""),
            "v5_fallback": str(baseline.get(str(specs["v5_fallback"]["field"])) or ""),
        })
    if forbidden_hits(rows):
        raise PipelineFailure("neutral manifest unexpectedly contains a forbidden field")
    return rows


def audit_inputs(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or config()
    model = cfg["model"]
    require_hash(resolve(str(model["verification_receipt"])), str(model["verification_receipt_sha256"]), "Qwen verification receipt")
    weight = resolve(str(model["local_dir"])) / str(model["weight_file"])
    require_hash(weight, str(model["weight_sha256"]), "Qwen weight")
    rows = load_inputs(cfg)
    routes = []
    for row in rows:
        if eligible_text(row["track_top1"]) and eligible_text(row["track_top2"]):
            routes.append(pair_route(row["track_top1"], row["track_top2"], cfg))
    return {
        "status": "AUDIT_PASS_NO_LABEL_ACCESS",
        "protocol_id": cfg["protocol_id"],
        "protocol_sha256": sha256_file(CONFIG_PATH),
        "rows": len(rows),
        "top1_nonempty_eligible": sum(eligible_text(row["track_top1"]) for row in rows),
        "top2_nonempty_eligible": sum(eligible_text(row["track_top2"]) for row in rows),
        "both_empty_or_guarded": sum(not eligible_text(row["track_top1"]) and not eligible_text(row["track_top2"]) for row in rows),
        "exact_merged_pairs": sum(bool(value["exact_merge"]) for value in routes),
        "high_overlap_pairs": sum(bool(value["high_overlap"]) for value in routes),
        "low_overlap_or_conflict_pairs": sum(not value["exact_merge"] and not value["high_overlap"] for value in routes),
        "model_weight_sha256": str(model["weight_sha256"]),
        "protected_files": protected_hashes(cfg),
        "dataset_a_snapshot_read": False,
        "git": git_state(),
    }


def binary_messages(cfg: dict[str, Any], text: str) -> list[dict[str, str]]:
    candidate_json = json.dumps({"candidate_text": text}, ensure_ascii=False, separators=(",", ":"))
    template = str(cfg["prompts"]["binary_user_template"])
    if template.count("<<CANDIDATE_JSON>>") != 1:
        raise PipelineFailure("binary prompt placeholder contract drift")
    return [
        {"role": "system", "content": str(cfg["prompts"]["binary_system"])},
        {"role": "user", "content": template.replace("<<CANDIDATE_JSON>>", candidate_json)},
    ]


def selector_messages(
    cfg: dict[str, Any], candidates: Sequence[dict[str, str]], kind: str
) -> list[dict[str, str]]:
    if kind not in {"overlap", "final"}:
        raise ValueError(kind)
    payload = json.dumps(list(candidates), ensure_ascii=False, separators=(",", ":"))
    system = str(cfg["prompts"][f"{kind}_selector_system"])
    template = str(cfg["prompts"][f"{kind}_selector_user_template"])
    if template.count("<<CANDIDATES_JSON>>") != 1:
        raise PipelineFailure(f"{kind} selector placeholder contract drift")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": template.replace("<<CANDIDATES_JSON>>", payload)},
    ]


def _last_final_payload(raw: str) -> tuple[dict[str, Any] | None, str]:
    lines = [line.strip() for line in str(raw).splitlines() if line.strip()]
    if not lines:
        return None, "empty_output"
    last = lines[-1]
    # The user's operational contract is "only parse the last line as JSON".
    # Accept the legacy explicit prefix and the model's native bare-JSON form;
    # both remain strict, fixed-schema, last-line-only outputs.
    value = last[len(FINAL_PREFIX):].strip() if last.startswith(FINAL_PREFIX) else last
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return None, "invalid_final_json"
    if not isinstance(payload, dict):
        return None, "final_json_not_object"
    return payload, "ok"


def parse_binary_output(raw: str) -> dict[str, str]:
    payload, status = _last_final_payload(raw)
    if payload is None:
        return {"decision": "unknown", "parse_status": status}
    if set(payload) != {"decision"} or payload.get("decision") not in {"keep", "reject"}:
        return {"decision": "unknown", "parse_status": "binary_schema_violation"}
    return {"decision": str(payload["decision"]), "parse_status": "ok"}


def parse_selector_output(raw: str, allowed_ids: Sequence[str]) -> dict[str, str]:
    payload, status = _last_final_payload(raw)
    if payload is None:
        return {"winner_id": "", "parse_status": status}
    winner = payload.get("winner_id")
    if set(payload) != {"winner_id"} or winner not in set(allowed_ids):
        return {"winner_id": "", "parse_status": "selector_schema_or_id_violation"}
    return {"winner_id": str(winner), "parse_status": "ok"}


def load_qwen(cfg: dict[str, Any]):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    model_dir = resolve(str(cfg["model"]["local_dir"]))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(str(cfg["model"]["device"])).eval()
    return model, tokenizer, torch


def generate_messages(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any,
    messages: Sequence[list[dict[str, str]]], max_new_tokens: int,
) -> list[str]:
    rendered = [
        tokenizer.apply_chat_template(
            value, tokenize=False, add_generation_prompt=True,
            enable_thinking=bool(cfg["runtime"]["enable_thinking"]),
        )
        for value in messages
    ]
    encoded = tokenizer(
        rendered, return_tensors="pt", padding=True, truncation=True,
        max_length=int(cfg["runtime"]["max_input_tokens"]),
    ).to(str(cfg["model"]["device"]))
    width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(cfg["runtime"]["do_sample"]),
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def _request_prompt_hash(request: dict[str, Any]) -> str:
    return sha256_text(json.dumps(request["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _load_partial(path: Path, requests: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    expected = {str(row["request_key"]): row for row in requests}
    completed: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return completed
    for row in read_jsonl(path):
        key = str(row.get("request_key") or "")
        if key not in expected or key in completed:
            raise PipelineFailure(f"invalid or duplicate checkpoint request key in {path}: {key}")
        if str(row.get("prompt_sha256") or "") != _request_prompt_hash(expected[key]):
            raise PipelineFailure(f"checkpoint prompt hash drift for {key}")
        completed[key] = row
    return completed


def _is_oom(error: BaseException) -> bool:
    value = f"{type(error).__name__}:{error}".lower()
    return "out of memory" in value or "cuda error: out of memory" in value


def run_request_stage(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any,
    stage: str, requests: Sequence[dict[str, Any]], partial_path: Path,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    completed = _load_partial(partial_path, requests)
    pending = [request for request in requests if str(request["request_key"]) not in completed]
    configured = int(cfg["runtime"]["initial_batch_size"])
    batch_size = configured
    batch_history: list[int] = []
    new_count = 0
    try:
        import psutil
        process = psutil.Process()
    except Exception:
        process = None
    peak_rss = 0
    offset = 0
    while offset < len(pending):
        current = pending[offset:offset + batch_size]
        started = time.perf_counter()
        try:
            raw_values = generate_messages(
                cfg, model, tokenizer, torch,
                [request["messages"] for request in current], max_new_tokens,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except RuntimeError as error:
            if not _is_oom(error) or batch_size <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            print(json.dumps({
                "stage": stage, "event": "OOM_BATCH_DOWNSHIFT", "next_batch_size": batch_size,
                "done": len(completed), "total": len(requests),
            }, ensure_ascii=False), flush=True)
            continue
        if len(raw_values) != len(current):
            raise PipelineFailure(f"{stage}: model output count mismatch")
        elapsed_ms = 1000.0 * (time.perf_counter() - started) / max(1, len(current))
        records: list[dict[str, Any]] = []
        for request, raw in zip(current, raw_values, strict=True):
            if stage == "binary":
                parsed = parse_binary_output(raw)
            else:
                parsed = parse_selector_output(raw, list(request["allowed_ids"]))
            records.append({
                "request_key": str(request["request_key"]),
                "stage": stage,
                "raw_output": str(raw),
                "prompt_sha256": _request_prompt_hash(request),
                "elapsed_ms_per_item": elapsed_ms,
                **parsed,
            })
        append_jsonl(partial_path, records)
        for record in records:
            completed[str(record["request_key"])] = record
        new_count += len(records)
        offset += len(current)
        batch_history.append(len(current))
        if process is not None:
            peak_rss = max(peak_rss, int(process.memory_info().rss))
        print(json.dumps({
            "stage": stage, "done": len(completed), "total": len(requests),
            "batch_size": len(current),
            "parse_status": dict(Counter(str(row.get("parse_status")) for row in completed.values())),
        }, ensure_ascii=False), flush=True)
    ordered = [completed[str(request["request_key"])] for request in requests]
    return ordered, {
        "stage": stage,
        "requests": len(requests),
        "resumed": len(requests) - len(pending),
        "new": new_count,
        "configured_batch_size": configured,
        "minimum_actual_batch_size": min(batch_history) if batch_history else 0,
        "maximum_actual_batch_size": max(batch_history) if batch_history else 0,
        "peak_rss_bytes": peak_rss,
    }


def available_candidates(row: dict[str, str]) -> list[dict[str, str]]:
    result = []
    for candidate_id in ("track_top1", "track_top2"):
        text = str(row[candidate_id])
        if eligible_text(text):
            result.append({"candidate_id": candidate_id, "text": text})
    return result


def overlap_requests(cfg: dict[str, Any], rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for row in rows:
        candidates = available_candidates(row)
        if len(candidates) != 2:
            continue
        route = pair_route(candidates[0]["text"], candidates[1]["text"], cfg)
        if not route["high_overlap"]:
            continue
        requests.append({
            "request_key": f"overlap:{row['row_id']}",
            "messages": selector_messages(cfg, candidates, "overlap"),
            "allowed_ids": [value["candidate_id"] for value in candidates],
        })
    return requests


def representative_rows(
    cfg: dict[str, Any], rows: Sequence[dict[str, str]],
    overlap_by_key: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        candidates = available_candidates(row)
        if len(candidates) < 2:
            result[row["row_id"]] = candidates
            continue
        route = pair_route(candidates[0]["text"], candidates[1]["text"], cfg)
        if route["exact_merge"]:
            result[row["row_id"]] = [candidates[0]]
        elif route["high_overlap"]:
            decision = overlap_by_key.get(f"overlap:{row['row_id']}", {})
            winner = str(decision.get("winner_id") or "") if decision.get("parse_status") == "ok" else ""
            chosen = next((value for value in candidates if value["candidate_id"] == winner), candidates[0])
            result[row["row_id"]] = [chosen]
        else:
            result[row["row_id"]] = candidates
    return result


def binary_requests(
    cfg: dict[str, Any], representatives: dict[str, list[dict[str, str]]]
) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for values in representatives.values():
        for value in values:
            key = f"binary:{sha256_text(value['text'])}"
            unique.setdefault(key, {
                "request_key": key,
                "messages": binary_messages(cfg, value["text"]),
                "allowed_ids": [],
                "text_sha256": sha256_text(value["text"]),
            })
    return [unique[key] for key in sorted(unique)]


def _binary_state(
    values: Sequence[dict[str, str]], binary_by_key: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, str]], bool, list[dict[str, str]]]:
    kept: list[dict[str, str]] = []
    unknown = False
    decisions: list[dict[str, str]] = []
    for value in values:
        key = f"binary:{sha256_text(value['text'])}"
        record = binary_by_key.get(key, {})
        decision = str(record.get("decision") or "unknown")
        status = str(record.get("parse_status") or "missing")
        decisions.append({
            "candidate_id": value["candidate_id"], "decision": decision, "parse_status": status,
        })
        if decision == "keep" and status == "ok":
            kept.append(value)
        elif decision != "reject" or status != "ok":
            unknown = True
    return kept, unknown, decisions


def final_requests(
    cfg: dict[str, Any], rows: Sequence[dict[str, str]],
    representatives: dict[str, list[dict[str, str]]],
    binary_by_key: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for row in rows:
        kept, _, _ = _binary_state(representatives[row["row_id"]], binary_by_key)
        if len(kept) < 2:
            continue
        requests.append({
            "request_key": f"final:{row['row_id']}",
            "messages": selector_messages(cfg, kept, "final"),
            "allowed_ids": [value["candidate_id"] for value in kept],
        })
    return requests


def _base_trace(cfg: dict[str, Any], row: dict[str, str]) -> dict[str, Any]:
    candidates = available_candidates(row)
    route = (
        pair_route(candidates[0]["text"], candidates[1]["text"], cfg)
        if len(candidates) == 2
        else {"exact_merge": False, "similarity": 0.0, "short_text_forces_distinct": False,
              "conflicts": [], "high_overlap": False}
    )
    return {
        "row_id": row["row_id"],
        "track_top1_text_sha256": sha256_text(row["track_top1"]),
        "track_top2_text_sha256": sha256_text(row["track_top2"]),
        "track_top1_guard_flags": text_guard_flags(row["track_top1"]),
        "track_top2_guard_flags": text_guard_flags(row["track_top2"]),
        "eligible_candidate_ids": [value["candidate_id"] for value in candidates],
        "exact_merge": bool(route["exact_merge"]),
        "edit_similarity": float(route["similarity"]),
        "short_text_forces_distinct": bool(route["short_text_forces_distinct"]),
        "conflict_types": list(route["conflicts"]),
        "high_overlap": bool(route["high_overlap"]),
    }


def derive_candidate_outputs(
    cfg: dict[str, Any], rows: Sequence[dict[str, str]],
    overlap_records: Sequence[dict[str, Any]],
    binary_records: Sequence[dict[str, Any]],
    final_records: Sequence[dict[str, Any]],
    global_qwen_failure: bool = False,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[dict[str, Any]]]]:
    overlap_by_key = {str(value["request_key"]): value for value in overlap_records}
    binary_by_key = {str(value["request_key"]): value for value in binary_records}
    final_by_key = {str(value["request_key"]): value for value in final_records}
    representatives = representative_rows(cfg, rows, overlap_by_key)
    predictions = {name: [] for name in CANDIDATES}
    traces = {name: [] for name in CANDIDATES}

    for row in rows:
        row_id = row["row_id"]
        available = available_candidates(row)
        reps = representatives[row_id]
        q0 = available[0] if available else None
        q1 = reps[0] if reps else None
        base = _base_trace(cfg, row)

        q0_content = q0["text"] if q0 else ""
        predictions["Q0_fixed_top1"].append({"row_id": row_id, "content": q0_content})
        traces["Q0_fixed_top1"].append({
            **base, "candidate": "Q0_fixed_top1", "output_source": q0["candidate_id"] if q0 else "empty",
            "fallback_reason": "", "global_qwen_failure": False,
        })

        if global_qwen_failure:
            for name in CANDIDATES[1:]:
                predictions[name].append({"row_id": row_id, "content": row["v5_fallback"]})
                traces[name].append({
                    **base, "candidate": name, "representative_ids": [value["candidate_id"] for value in reps],
                    "binary_decisions": [], "output_source": "v5_fallback",
                    "fallback_reason": "global_qwen_failure", "global_qwen_failure": True,
                })
            continue

        q1_content = q1["text"] if q1 else ""
        overlap_record = overlap_by_key.get(f"overlap:{row_id}", {})
        predictions["Q1_overlap_selector_only"].append({"row_id": row_id, "content": q1_content})
        traces["Q1_overlap_selector_only"].append({
            **base, "candidate": "Q1_overlap_selector_only",
            "representative_ids": [value["candidate_id"] for value in reps],
            "overlap_selector_status": str(overlap_record.get("parse_status") or "not_called"),
            "overlap_selector_winner": str(overlap_record.get("winner_id") or ""),
            "output_source": q1["candidate_id"] if q1 else "empty", "fallback_reason": "",
            "global_qwen_failure": False,
        })

        kept, unknown, binary_decisions = _binary_state(reps, binary_by_key)
        if kept:
            q2_choice = kept[0]
            q2_reason = ""
        elif unknown:
            q2_choice = {"candidate_id": "v5_fallback", "text": row["v5_fallback"]}
            q2_reason = "no_keep_with_unknown_binary"
        else:
            q2_choice = {"candidate_id": "empty", "text": ""}
            q2_reason = "all_rejected"
        predictions["Q2_binary_or_fixed_final"].append({"row_id": row_id, "content": q2_choice["text"]})
        traces["Q2_binary_or_fixed_final"].append({
            **base, "candidate": "Q2_binary_or_fixed_final",
            "representative_ids": [value["candidate_id"] for value in reps],
            "binary_decisions": binary_decisions, "keep_ids": [value["candidate_id"] for value in kept],
            "output_source": q2_choice["candidate_id"], "fallback_reason": q2_reason,
            "global_qwen_failure": False,
        })

        final_record = final_by_key.get(f"final:{row_id}", {})
        if len(kept) >= 2:
            winner = str(final_record.get("winner_id") or "") if final_record.get("parse_status") == "ok" else ""
            q3_choice = next((value for value in kept if value["candidate_id"] == winner), kept[0])
            q3_reason = "" if winner else "final_selector_failed_fixed_priority"
        else:
            q3_choice = q2_choice
            q3_reason = q2_reason
        predictions["Q3_full_qwen_pipeline"].append({"row_id": row_id, "content": q3_choice["text"]})
        traces["Q3_full_qwen_pipeline"].append({
            **base, "candidate": "Q3_full_qwen_pipeline",
            "representative_ids": [value["candidate_id"] for value in reps],
            "binary_decisions": binary_decisions, "keep_ids": [value["candidate_id"] for value in kept],
            "final_selector_status": str(final_record.get("parse_status") or "not_called"),
            "final_selector_winner": str(final_record.get("winner_id") or ""),
            "output_source": q3_choice["candidate_id"], "fallback_reason": q3_reason,
            "global_qwen_failure": False,
        })

        single = reps[:1]
        single_kept, single_unknown, single_decisions = _binary_state(single, binary_by_key)
        if single_kept:
            q4_choice = single_kept[0]
            q4_reason = ""
        elif single_unknown:
            q4_choice = {"candidate_id": "v5_fallback", "text": row["v5_fallback"]}
            q4_reason = "single_binary_unknown"
        else:
            q4_choice = {"candidate_id": "empty", "text": ""}
            q4_reason = "single_binary_rejected_or_no_candidate"
        predictions["Q4_single_hypothesis_binary"].append({"row_id": row_id, "content": q4_choice["text"]})
        traces["Q4_single_hypothesis_binary"].append({
            **base, "candidate": "Q4_single_hypothesis_binary",
            "representative_ids": [value["candidate_id"] for value in single],
            "binary_decisions": single_decisions, "keep_ids": [value["candidate_id"] for value in single_kept],
            "output_source": q4_choice["candidate_id"], "fallback_reason": q4_reason,
            "global_qwen_failure": False,
        })
    return predictions, traces


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit_inputs(), ensure_ascii=False, indent=2))


def _batched_generate_for_smoke(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any,
    messages: Sequence[list[dict[str, str]]], batch_size: int, max_new_tokens: int,
) -> list[str]:
    values: list[str] = []
    for offset in range(0, len(messages), batch_size):
        values.extend(generate_messages(
            cfg, model, tokenizer, torch, messages[offset:offset + batch_size], max_new_tokens
        ))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return values


def stage_synthetic_smoke(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    pass_path = root / "SYNTHETIC_SMOKE_PASS_RECEIPT.json"
    current_hashes = {
        "protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "tests_sha256": sha256_file(TEST_PATH),
    }
    if pass_path.is_file():
        receipt = read_json(pass_path)
        if any(str(receipt.get(key)) != value for key, value in current_hashes.items()):
            raise PipelineFailure("existing smoke receipt belongs to different frozen sources")
        print(json.dumps({"status": receipt["status"], "cases": receipt["cases"]}, ensure_ascii=False))
        return
    audit_inputs(cfg)
    cases = [
        ("打开客厅灯", "keep"),
        ("明天哈尔滨天气怎么样", "keep"),
        ("播放苦命人", "keep"),
        ("国务院听取蓬莱溢油处理汇报", "reject"),
        ("今天的节目到这里", "reject"),
        ("在那个里面然后", "reject"),
    ]
    binary = [binary_messages(cfg, text) for text, _ in cases]
    selector_cases = [
        [
            {"candidate_id": "track_top1", "text": "打开卧室灯"},
            {"candidate_id": "track_top2", "text": "打开卧室的灯"},
        ],
        [
            {"candidate_id": "track_top1", "text": "播放苦命人"},
            {"candidate_id": "track_top2", "text": "播放苦命人的歌"},
        ],
    ]
    model = tokenizer = torch = None
    started = time.perf_counter()
    try:
        model, tokenizer, torch = load_qwen(cfg)
        torch.manual_seed(int(cfg["runtime"]["seed"]))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg["runtime"]["seed"]))
            torch.cuda.reset_peak_memory_stats()
        batch_size = min(int(cfg["runtime"]["initial_batch_size"]), len(binary))
        raw_batch = _batched_generate_for_smoke(
            cfg, model, tokenizer, torch, binary, batch_size,
            int(cfg["runtime"]["binary_max_new_tokens"]),
        )
        raw_replay = _batched_generate_for_smoke(
            cfg, model, tokenizer, torch, binary, batch_size,
            int(cfg["runtime"]["binary_max_new_tokens"]),
        )
        raw_one = _batched_generate_for_smoke(
            cfg, model, tokenizer, torch, binary, 1,
            int(cfg["runtime"]["binary_max_new_tokens"]),
        )
        parsed_batch = [parse_binary_output(value) for value in raw_batch]
        parsed_replay = [parse_binary_output(value) for value in raw_replay]
        parsed_one = [parse_binary_output(value) for value in raw_one]

        overlap_messages = [selector_messages(cfg, values, "overlap") for values in selector_cases]
        final_messages_values = [selector_messages(cfg, values, "final") for values in selector_cases]
        overlap_raw = _batched_generate_for_smoke(
            cfg, model, tokenizer, torch, overlap_messages, len(overlap_messages),
            int(cfg["runtime"]["selector_max_new_tokens"]),
        )
        final_raw = _batched_generate_for_smoke(
            cfg, model, tokenizer, torch, final_messages_values, len(final_messages_values),
            int(cfg["runtime"]["selector_max_new_tokens"]),
        )
        selector_parsed = [
            parse_selector_output(raw, [value["candidate_id"] for value in candidates])
            for raw, candidates in zip(overlap_raw + final_raw, selector_cases + selector_cases, strict=True)
        ]
        expected_ok = all(
            parsed["parse_status"] == "ok" and parsed["decision"] == expected
            for parsed, (_, expected) in zip(parsed_batch, cases, strict=True)
        )
        deterministic = parsed_batch == parsed_replay
        batch_equivalent = parsed_batch == parsed_one
        selectors_legal = all(value["parse_status"] == "ok" and value["winner_id"] for value in selector_parsed)
        passed = expected_ok and deterministic and batch_equivalent and selectors_legal
        payload = {
            "schema_version": 1,
            "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_SYNTHETIC_SMOKE_RECEIPT",
            "status": "PASS" if passed else "NO_GO",
            "created_at": utc_now(),
            **current_hashes,
            "cases": len(cases),
            "binary_results": [
                {"utterance": text, "expected": expected, "batch": parsed, "batch1": one,
                 "raw_batch": raw, "raw_batch1": raw1}
                for (text, expected), parsed, one, raw, raw1 in zip(
                    cases, parsed_batch, parsed_one, raw_batch, raw_one, strict=True
                )
            ],
            "deterministic_replay": deterministic,
            "batch1_parse_equivalent": batch_equivalent,
            "selector_results": selector_parsed,
            "all_expected": expected_ok,
            "selectors_legal": selectors_legal,
            "runtime_seconds": time.perf_counter() - started,
            "peak_allocated_vram_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "dataset_a_snapshot_read": False,
            "protected_files": protected_hashes(cfg),
        }
        if passed:
            write_json_new(pass_path, payload)
            print(json.dumps({"status": payload["status"], "cases": payload["cases"],
                              "runtime_seconds": payload["runtime_seconds"]}, ensure_ascii=False))
        else:
            no_go = root / f"SYNTHETIC_SMOKE_NO_GO_{current_hashes['protocol_sha256'][:12]}.json"
            if not no_go.exists():
                write_json_new(no_go, payload)
            raise PipelineFailure("synthetic smoke did not meet classification/schema/equivalence gates")
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _freeze_hashes() -> dict[str, str]:
    return {
        "protocol_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "tests_sha256": sha256_file(TEST_PATH),
    }


def stage_freeze(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze_path = root / "CAMPAIGN_FREEZE_RECEIPT.json"
    hashes = _freeze_hashes()
    if freeze_path.is_file():
        receipt = read_json(freeze_path)
        if any(str(receipt.get(key)) != value for key, value in hashes.items()):
            raise PipelineFailure("existing freeze receipt source hash drift")
        print(json.dumps({"status": receipt["status"], "candidates": len(receipt["candidates"])}, ensure_ascii=False))
        return
    with writer_lock(root, "freeze"):
        audit = audit_inputs(cfg)
        smoke_path = root / "SYNTHETIC_SMOKE_PASS_RECEIPT.json"
        smoke = read_json(smoke_path)
        require_hash(smoke_path, sha256_file(smoke_path), "synthetic smoke receipt")
        if smoke.get("status") != "PASS" or any(str(smoke.get(key)) != value for key, value in hashes.items()):
            raise PipelineFailure("current runner/config/tests do not have a passing synthetic smoke")
        rows = load_inputs(cfg)
        manifest_path = root / "neutral_track_text_manifest.jsonl"
        manifest_sha = write_jsonl_new(manifest_path, rows)
        created_at = utc_now()
        prepare = {
            "schema_version": 1,
            "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_PREPARE_RECEIPT",
            "status": "NEUTRAL_1838_ROW_TRACK_TEXT_MANIFEST_FROZEN_WITHOUT_LABEL_ACCESS",
            "created_at": created_at,
            "rows": len(rows),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "input_hashes": {name: spec["sha256"] for name, spec in cfg["inputs"].items()},
            "dataset_a_snapshot_read": False,
            "protected_files": protected_hashes(cfg),
            **hashes,
        }
        shared_prepare_path = root / "prepare_receipt.json"
        shared_prepare_sha = write_json_new(shared_prepare_path, prepare)
        protocol_hashes: dict[str, str] = {}
        prepare_hashes: dict[str, str] = {}
        for candidate in CANDIDATES:
            directory = root / candidate
            candidate_protocol = {
                "schema_version": 1,
                "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_CANDIDATE_PROTOCOL",
                "protocol_id": cfg["protocol_id"],
                "status": cfg["status"],
                "evidence_class": cfg["evidence_class"],
                "candidate": candidate,
                "definition": cfg["candidates"][candidate],
                "routing": cfg["routing"],
                "prompts_sha256": sha256_text(json.dumps(cfg["prompts"], ensure_ascii=False, sort_keys=True)),
                "model_weight_sha256": cfg["model"]["weight_sha256"],
                "master_protocol": {"path": str(CONFIG_PATH), "sha256": hashes["protocol_sha256"]},
                "dataset_a_labels_available_to_prediction": False,
            }
            protocol_hashes[candidate] = write_json_new(directory / "protocol.json", candidate_protocol)
            candidate_prepare = {
                **prepare,
                "candidate": candidate,
                "shared_prepare_receipt": {"path": str(shared_prepare_path), "sha256": shared_prepare_sha},
            }
            prepare_hashes[candidate] = write_json_new(directory / "prepare_receipt.json", candidate_prepare)
        receipt = {
            "schema_version": 1,
            "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_CAMPAIGN_FREEZE_RECEIPT",
            "status": "FROZEN_BEFORE_QWEN_PREDICTIONS_AND_BEFORE_DATASET_A_SNAPSHOT_READ",
            "created_at": created_at,
            **hashes,
            "protocol_id": cfg["protocol_id"],
            "evidence_class": cfg["evidence_class"],
            "rows": len(rows),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "shared_prepare_receipt_sha256": shared_prepare_sha,
            "candidates": list(CANDIDATES),
            "candidate_protocol_sha256": protocol_hashes,
            "candidate_prepare_sha256": prepare_hashes,
            "holm_family": list(CANDIDATES),
            "audit_summary": {key: audit[key] for key in (
                "top1_nonempty_eligible", "top2_nonempty_eligible", "both_empty_or_guarded",
                "exact_merged_pairs", "high_overlap_pairs", "low_overlap_or_conflict_pairs"
            )},
            "dataset_a_snapshot_read": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        write_json_new(freeze_path, receipt)
        print(json.dumps({"status": receipt["status"], "candidates": len(CANDIDATES),
                          "rows": len(rows)}, ensure_ascii=False))


def require_frozen(cfg: dict[str, Any]) -> dict[str, Any]:
    root = resolve(str(cfg["output_root"]))
    path = root / "CAMPAIGN_FREEZE_RECEIPT.json"
    receipt = read_json(path)
    for key, value in _freeze_hashes().items():
        if str(receipt.get(key)) != value:
            raise PipelineFailure(f"frozen {key} drift")
    manifest = Path(str(receipt["manifest"]["path"]))
    require_hash(manifest, str(receipt["manifest"]["sha256"]), "neutral frozen manifest")
    protected_hashes(cfg)
    return receipt


def _write_technical_no_go(root: Path, error: BaseException | str, stage: str) -> dict[str, Any]:
    path = root / "QWEN_TECHNICAL_NO_GO_RECEIPT.json"
    if path.is_file():
        return read_json(path)
    payload = {
        "schema_version": 1,
        "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_TECHNICAL_NO_GO_RECEIPT",
        "status": "GLOBAL_QWEN_FAILURE_ATOMIC_V5_FALLBACK_FOR_Q1_Q4",
        "created_at": utc_now(),
        "failed_stage": stage,
        "error": str(error) if isinstance(error, str) else f"{type(error).__name__}:{error}",
        "dataset_a_snapshot_read": False,
    }
    write_json_new(path, payload)
    return payload


def _seal_candidate(
    cfg: dict[str, Any], freeze: dict[str, Any], candidate: str,
    predictions: list[dict[str, str]], traces: list[dict[str, Any]],
    runtime: dict[str, Any], global_failure: bool,
) -> dict[str, Any]:
    root = resolve(str(cfg["output_root"]))
    directory = root / candidate
    receipt_path = directory / "prediction_seal_receipt.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        require_hash(Path(str(receipt["prediction"]["path"])), str(receipt["prediction"]["sha256"]), f"{candidate} prediction")
        require_hash(Path(str(receipt["trace"]["path"])), str(receipt["trace"]["sha256"]), f"{candidate} trace")
        return receipt
    validate_order(predictions, int(cfg["expected_rows"]), f"{candidate} prediction")
    validate_order(traces, int(cfg["expected_rows"]), f"{candidate} trace")
    if any(set(row) != {"row_id", "content"} for row in predictions):
        raise PipelineFailure(f"{candidate}: prediction schema must be exactly row_id/content")
    forbidden = set(str(value).lower() for value in cfg["forbidden_prediction_or_trace_fields"])
    hits = forbidden_hits([*predictions, *traces], forbidden)
    if hits:
        raise PipelineFailure(f"{candidate}: forbidden fields before seal: {hits}")
    prediction_path = directory / "predictions_sealed.jsonl"
    trace_path = directory / "decision_trace_sealed.jsonl"
    prediction_sha = write_jsonl_new(prediction_path, predictions)
    trace_sha = write_jsonl_new(trace_path, traces)
    protocol_path = directory / "protocol.json"
    prepare_path = directory / "prepare_receipt.json"
    receipt = {
        "schema_version": 1,
        "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_PREDICTION_SEAL_RECEIPT",
        "status": (
            "TECHNICAL_NO_GO_ATOMIC_V5_FALLBACK_SEALED"
            if global_failure and candidate != "Q0_fixed_top1"
            else "PREDICTIONS_SEALED_BEFORE_DATASET_A_SNAPSHOT_READ"
        ),
        "created_at": utc_now(),
        "candidate": candidate,
        "rows": len(predictions),
        "prediction": {"path": str(prediction_path), "sha256": prediction_sha},
        "trace": {"path": str(trace_path), "sha256": trace_sha},
        "protocol_sha256": sha256_file(protocol_path),
        "prepare_receipt_sha256": sha256_file(prepare_path),
        "campaign_freeze_receipt_sha256": sha256_file(root / "CAMPAIGN_FREEZE_RECEIPT.json"),
        "output_nonempty": sum(bool(normalize_text(row["content"])) for row in predictions),
        "output_source_counts": dict(Counter(str(row.get("output_source") or "") for row in traces)),
        "fallback_reason_counts": dict(Counter(str(row.get("fallback_reason") or "") for row in traces)),
        "runtime": runtime,
        "global_qwen_failure": bool(global_failure and candidate != "Q0_fixed_top1"),
        "forbidden_field_hits": hits,
        "dataset_a_snapshot_read": False,
        "protected_files": protected_hashes(cfg),
        "frozen_source_hashes": {key: freeze[key] for key in ("protocol_sha256", "runner_sha256", "tests_sha256")},
        "git": freeze["git"],
    }
    write_json_new(receipt_path, receipt)
    return receipt


def stage_run(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze = require_frozen(cfg)
    if all((root / candidate / "prediction_seal_receipt.json").is_file() for candidate in CANDIDATES):
        print(json.dumps({"status": "ALREADY_SEALED", "candidates": len(CANDIDATES)}, ensure_ascii=False))
        return
    with writer_lock(root, "run"):
        manifest_path = Path(str(freeze["manifest"]["path"]))
        rows = read_jsonl(manifest_path)
        validate_order(rows, int(cfg["expected_rows"]), "neutral manifest")
        shared_dir = root / "shared_qwen"
        shared_path = shared_dir / "qwen_decisions_sealed.jsonl"
        shared_receipt_path = shared_dir / "prediction_seal_receipt.json"
        no_go_path = root / "QWEN_TECHNICAL_NO_GO_RECEIPT.json"
        overlap_records: list[dict[str, Any]] = []
        binary_records_values: list[dict[str, Any]] = []
        final_records_values: list[dict[str, Any]] = []
        runtime: dict[str, Any] = {
            "runtime_seconds_this_invocation": 0.0,
            "peak_allocated_vram_bytes": 0,
            "peak_reserved_vram_bytes": 0,
            "peak_rss_bytes": 0,
            "request_stages": [],
        }
        global_failure = no_go_path.is_file()
        started = time.perf_counter()

        if shared_path.is_file():
            receipt = read_json(shared_receipt_path)
            require_hash(shared_path, str(receipt["decisions"]["sha256"]), "shared Qwen decisions")
            shared = read_jsonl(shared_path)
            overlap_records = [row for row in shared if row.get("stage") == "overlap"]
            binary_records_values = [row for row in shared if row.get("stage") == "binary"]
            final_records_values = [row for row in shared if row.get("stage") == "final"]
            runtime = dict(receipt.get("runtime") or runtime)
            global_failure = False
        elif not global_failure:
            model = tokenizer = torch = None
            failure_stage = "model_load"
            try:
                model, tokenizer, torch = load_qwen(cfg)
                torch.manual_seed(int(cfg["runtime"]["seed"]))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(cfg["runtime"]["seed"]))
                    torch.cuda.reset_peak_memory_stats()
                failure_stage = "overlap_selector"
                overlap_request_values = overlap_requests(cfg, rows)
                overlap_records, meta = run_request_stage(
                    cfg, model, tokenizer, torch, "overlap", overlap_request_values,
                    shared_dir / "overlap.partial.jsonl", int(cfg["runtime"]["selector_max_new_tokens"]),
                )
                runtime["request_stages"].append(meta)
                overlap_by_key = {str(value["request_key"]): value for value in overlap_records}
                representatives = representative_rows(cfg, rows, overlap_by_key)

                failure_stage = "independent_binary"
                binary_request_values = binary_requests(cfg, representatives)
                binary_records_values, meta = run_request_stage(
                    cfg, model, tokenizer, torch, "binary", binary_request_values,
                    shared_dir / "binary.partial.jsonl", int(cfg["runtime"]["binary_max_new_tokens"]),
                )
                runtime["request_stages"].append(meta)
                binary_by_key = {str(value["request_key"]): value for value in binary_records_values}

                failure_stage = "final_selector"
                final_request_values = final_requests(cfg, rows, representatives, binary_by_key)
                final_records_values, meta = run_request_stage(
                    cfg, model, tokenizer, torch, "final", final_request_values,
                    shared_dir / "final.partial.jsonl", int(cfg["runtime"]["selector_max_new_tokens"]),
                )
                runtime["request_stages"].append(meta)
                all_records = [*overlap_records, *binary_records_values, *final_records_values]
                if all_records and all(str(value.get("parse_status")) != "ok" for value in all_records):
                    global_failure = True
                    _write_technical_no_go(root, "all Qwen requests had invalid final schemas", "systematic_parse")
                else:
                    shared_sha = write_jsonl_new(shared_path, all_records)
                    runtime["runtime_seconds_this_invocation"] = time.perf_counter() - started
                    runtime["peak_allocated_vram_bytes"] = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
                    runtime["peak_reserved_vram_bytes"] = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
                    runtime["peak_rss_bytes"] = max(
                        [int(value.get("peak_rss_bytes") or 0) for value in runtime["request_stages"]] or [0]
                    )
                    shared_receipt = {
                        "schema_version": 1,
                        "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_SHARED_DECISION_SEAL_RECEIPT",
                        "status": "ALL_SHARED_QWEN_REQUESTS_SEALED_BEFORE_DATASET_A_SNAPSHOT_READ",
                        "created_at": utc_now(),
                        "decisions": {"path": str(shared_path), "sha256": shared_sha, "rows": len(all_records)},
                        "request_counts": dict(Counter(str(value["stage"]) for value in all_records)),
                        "parse_status_counts": dict(Counter(str(value["parse_status"]) for value in all_records)),
                        "prompt_hashes": {
                            name: sha256_text(str(value)) for name, value in cfg["prompts"].items()
                        },
                        "model_weight_sha256": cfg["model"]["weight_sha256"],
                        "runtime": runtime,
                        "dataset_a_snapshot_read": False,
                        "protected_files": protected_hashes(cfg),
                    }
                    write_json_new(shared_receipt_path, shared_receipt)
            except Exception as error:
                global_failure = True
                _write_technical_no_go(root, error, failure_stage)
            finally:
                if model is not None:
                    del model
                if tokenizer is not None:
                    del tokenizer
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    runtime["peak_allocated_vram_bytes"] = max(
                        int(runtime.get("peak_allocated_vram_bytes") or 0), int(torch.cuda.max_memory_allocated())
                    )
                    runtime["peak_reserved_vram_bytes"] = max(
                        int(runtime.get("peak_reserved_vram_bytes") or 0), int(torch.cuda.max_memory_reserved())
                    )
                    torch.cuda.empty_cache()
        runtime["runtime_seconds_this_invocation"] = max(
            float(runtime.get("runtime_seconds_this_invocation") or 0.0), time.perf_counter() - started
        )
        predictions, traces = derive_candidate_outputs(
            cfg, rows, overlap_records, binary_records_values, final_records_values,
            global_qwen_failure=global_failure,
        )
        seals = {
            candidate: _seal_candidate(
                cfg, freeze, candidate, predictions[candidate], traces[candidate], runtime, global_failure
            )
            for candidate in CANDIDATES
        }
        summary = {
            "schema_version": 1,
            "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_RUN_COMPLETION_RECEIPT",
            "status": "TECHNICAL_NO_GO_FALLBACKS_SEALED" if global_failure else "FIVE_CANDIDATES_SEALED",
            "created_at": utc_now(),
            "rows": len(rows),
            "candidate_prediction_sha256": {
                name: seal["prediction"]["sha256"] for name, seal in seals.items()
            },
            "global_qwen_failure": global_failure,
            "dataset_a_snapshot_read": False,
        }
        completion_path = root / "RUN_COMPLETION_RECEIPT.json"
        if completion_path.exists():
            existing = read_json(completion_path)
            if existing["candidate_prediction_sha256"] != summary["candidate_prediction_sha256"]:
                raise PipelineFailure("run completion receipt candidate hash drift")
        else:
            write_json_new(completion_path, summary)
        print(json.dumps({"status": summary["status"], "sealed": len(seals),
                          "global_qwen_failure": global_failure}, ensure_ascii=False))


def _verify_candidate(cfg: dict[str, Any], candidate: str) -> dict[str, Any]:
    root = resolve(str(cfg["output_root"]))
    directory = root / candidate
    receipt_path = directory / "prediction_seal_receipt.json"
    receipt = read_json(receipt_path)
    prediction_path = Path(str(receipt["prediction"]["path"]))
    trace_path = Path(str(receipt["trace"]["path"]))
    require_hash(prediction_path, str(receipt["prediction"]["sha256"]), f"{candidate} prediction")
    require_hash(trace_path, str(receipt["trace"]["sha256"]), f"{candidate} trace")
    predictions = read_jsonl(prediction_path)
    traces = read_jsonl(trace_path)
    validate_order(predictions, int(cfg["expected_rows"]), f"{candidate} prediction")
    validate_order(traces, int(cfg["expected_rows"]), f"{candidate} trace")
    if any(set(row) != {"row_id", "content"} for row in predictions):
        raise PipelineFailure(f"{candidate}: sealed prediction schema drift")
    forbidden = set(str(value).lower() for value in cfg["forbidden_prediction_or_trace_fields"])
    hits = forbidden_hits([*predictions, *traces], forbidden)
    if hits:
        raise PipelineFailure(f"{candidate}: forbidden fields in seal: {hits}")
    protocol_path = directory / "protocol.json"
    prepare_path = directory / "prepare_receipt.json"
    if sha256_file(protocol_path) != str(receipt["protocol_sha256"]):
        raise PipelineFailure(f"{candidate}: candidate protocol hash drift")
    if sha256_file(prepare_path) != str(receipt["prepare_receipt_sha256"]):
        raise PipelineFailure(f"{candidate}: prepare receipt hash drift")
    return {
        "status": receipt["status"],
        "prediction_sha256": receipt["prediction"]["sha256"],
        "trace_sha256": receipt["trace"]["sha256"],
        "rows": len(predictions),
        "forbidden_field_hits": hits,
    }


def stage_verify(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze = require_frozen(cfg)
    values = {candidate: _verify_candidate(cfg, candidate) for candidate in CANDIDATES}
    payload = {
        "schema_version": 1,
        "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_VERIFY_RECEIPT",
        "status": "ALL_FIVE_PREDICTION_SEALS_VERIFIED_DATASET_A_EVALUATION_MAY_START",
        "created_at": utc_now(),
        "rows": int(cfg["expected_rows"]),
        "candidates": values,
        "campaign_freeze_receipt_sha256": sha256_file(root / "CAMPAIGN_FREEZE_RECEIPT.json"),
        "frozen_source_hashes": {key: freeze[key] for key in ("protocol_sha256", "runner_sha256", "tests_sha256")},
        "protected_files": protected_hashes(cfg),
        "dataset_a_snapshot_read": False,
    }
    path = root / "VERIFY_RECEIPT.json"
    if path.is_file():
        prior = read_json(path)
        if prior["candidates"] != values or prior["protected_files"] != payload["protected_files"]:
            raise PipelineFailure("verification receipt no longer matches sealed candidates")
        print(json.dumps({"status": prior["status"], "verified": len(values)}, ensure_ascii=False))
        return
    write_json_new(path, payload)
    print(json.dumps({"status": payload["status"], "verified": len(values)}, ensure_ascii=False))


def metric_rows(
    key_rows: Sequence[dict[str, Any]], texts: dict[str, str]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for key in key_rows:
        row_id = str(key["row_id"])
        split = str(key.get("split") or "")
        if split not in {"pos", "neg"}:
            raise PipelineFailure(f"unexpected Dataset A split for {row_id}: {split}")
        text = str(texts.get(row_id, ""))
        reference = str(key.get("reference_text") or "") if split == "pos" else ""
        errors, characters = cer_counts(reference, text) if split == "pos" else (0, 0)
        result[row_id] = {
            "text": text,
            "errors": int(errors),
            "chars": int(characters),
            "nonempty": bool(normalize_text(text)),
            "exact_correct": (
                normalize_text(text) == normalize_text(reference)
                if split == "pos" else not bool(normalize_text(text))
            ),
        }
    return result


def summarize_candidate(
    baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]],
    positive_ids: Sequence[str], negative_ids: Sequence[str],
) -> dict[str, Any]:
    reference_characters = sum(int(baseline[row_id]["chars"]) for row_id in positive_ids)
    baseline_errors = sum(int(baseline[row_id]["errors"]) for row_id in positive_ids)
    errors = sum(int(candidate[row_id]["errors"]) for row_id in positive_ids)
    baseline_false_accepts = sum(bool(baseline[row_id]["nonempty"]) for row_id in negative_ids)
    false_accepts = sum(bool(candidate[row_id]["nonempty"]) for row_id in negative_ids)
    cer = errors / max(1, reference_characters)
    rr = 1.0 - false_accepts / max(1, len(negative_ids))
    baseline_cer = baseline_errors / max(1, reference_characters)
    baseline_rr = 1.0 - baseline_false_accepts / max(1, len(negative_ids))
    return {
        "cer": cer,
        "error_characters": errors,
        "reference_characters": reference_characters,
        "rr": rr,
        "negative_false_accepts": false_accepts,
        "equal_weight_quality": 0.5 * (1.0 - cer) + 0.5 * rr,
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
        "helped_characters": sum(max(0, int(baseline[row_id]["errors"]) - int(candidate[row_id]["errors"])) for row_id in positive_ids),
        "harmed_characters": sum(max(0, int(candidate[row_id]["errors"]) - int(baseline[row_id]["errors"])) for row_id in positive_ids),
        "net_error_reduction": baseline_errors - errors,
        "new_false_accepts": false_accepts - baseline_false_accepts,
        "positive_rows_improved": sum(int(candidate[row_id]["errors"]) < int(baseline[row_id]["errors"]) for row_id in positive_ids),
        "positive_rows_harmed": sum(int(candidate[row_id]["errors"]) > int(baseline[row_id]["errors"]) for row_id in positive_ids),
        "negative_false_accepts_fixed": sum(
            bool(baseline[row_id]["nonempty"]) and not bool(candidate[row_id]["nonempty"])
            for row_id in negative_ids
        ),
        "negative_false_accepts_added": sum(
            not bool(baseline[row_id]["nonempty"]) and bool(candidate[row_id]["nonempty"])
            for row_id in negative_ids
        ),
    }


def quantile(values: Sequence[float], probability: float) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if not array.size or not np.isfinite(array).all():
        raise PipelineFailure("quantile requires finite values")
    return float(np.quantile(array, probability))


def paired_cluster_bootstrap(
    baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]],
    positive_ids: set[str], negative_ids: set[str], clusters: dict[str, str],
    replicates: int, seed: int,
) -> dict[str, Any]:
    names = sorted(set(clusters.values()))
    positions = {name: index for index, name in enumerate(names)}
    # positive chars, baseline errors, candidate errors, negative rows, baseline reject, candidate reject
    stats = np.zeros((len(names), 6), dtype=np.float64)
    for row_id, cluster in clusters.items():
        index = positions[cluster]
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
        baseline_cer, candidate_cer = total[1] / total[0], total[2] / total[0]
        baseline_rr, candidate_rr = total[4] / total[3], total[5] / total[3]
        cer_delta.append(float(candidate_cer - baseline_cer))
        rr_delta.append(float(candidate_rr - baseline_rr))
        quality_delta.append(float(
            0.5 * (1.0 - candidate_cer) + 0.5 * candidate_rr
            - (0.5 * (1.0 - baseline_cer) + 0.5 * baseline_rr)
        ))
    if len(cer_delta) != int(replicates):
        raise PipelineFailure("bootstrap replicate lost one Dataset A class")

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
        "cer_delta_candidate_minus_baseline": summary(cer_delta, lambda value: value >= 0.0),
        "rr_delta_candidate_minus_baseline": summary(rr_delta, lambda value: value <= 0.0),
        "quality_delta_candidate_minus_baseline": summary(quality_delta, lambda value: value <= 0.0),
    }


def exact_mcnemar_p(baseline_only_correct: int, candidate_only_correct: int) -> float:
    total = int(baseline_only_correct) + int(candidate_only_correct)
    if total <= 0:
        return 1.0
    tail = min(int(baseline_only_correct), int(candidate_only_correct))
    logs = [
        math.lgamma(total + 1) - math.lgamma(index + 1)
        - math.lgamma(total - index + 1) - total * math.log(2.0)
        for index in range(tail + 1)
    ]
    maximum = max(logs)
    return min(1.0, 2.0 * math.exp(maximum) * sum(math.exp(value - maximum) for value in logs))


def holm_bonferroni(p_values: dict[str, float], alpha: float) -> dict[str, dict[str, Any]]:
    ordered = sorted((float(value), str(name)) for name, value in p_values.items())
    count = len(ordered)
    running = 0.0
    result: dict[str, dict[str, Any]] = {}
    for rank, (value, name) in enumerate(ordered, start=1):
        adjusted = min(1.0, max(running, (count - rank + 1) * value))
        running = adjusted
        result[name] = {
            "raw_p": value, "adjusted_p": adjusted, "rank": rank,
            "hypotheses": count, "alpha": alpha, "reject_null": adjusted < alpha,
        }
    return result


def _pareto_front(metrics: dict[str, dict[str, Any]]) -> list[str]:
    result = []
    for name, current in metrics.items():
        dominated = any(
            other != name
            and float(value["cer"]) <= float(current["cer"])
            and float(value["rr"]) >= float(current["rr"])
            and (float(value["cer"]) < float(current["cer"]) or float(value["rr"]) > float(current["rr"]))
            for other, value in metrics.items()
        )
        if not dominated:
            result.append(name)
    return sorted(result)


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
    candidate: str, metric: dict[str, Any], q0_metric: dict[str, Any],
    bootstrap: dict[str, Any], holm: dict[str, Any], mcnemar: dict[str, Any],
) -> str:
    quality = bootstrap["quality_delta_candidate_minus_baseline"]
    return (
        f"# {candidate}：已有轨道文本 Qwen 诊断\n\n"
        f"- 证据类别：`NO_ACOUSTIC_GATE_TEXT_PIPELINE_A_POSTHOC_DIAGNOSTIC`\n"
        f"- CER：`{metric['error_characters']}/{metric['reference_characters']} = {metric['cer']:.10f}`\n"
        f"- RR：`{metric['rr']:.10f}`，负样本误接受 `{metric['negative_false_accepts']}` 条\n"
        f"- 等权质量：`{metric['equal_weight_quality']:.10f}`\n"
        f"- 相对 V5：CER `{metric['cer_absolute_improvement']:+.10f}` 的绝对改善，RR `{metric['rr_delta']:+.10f}`，质量 `{metric['equal_weight_quality_delta']:+.10f}`\n"
        f"- 相对 Q0：质量 `{metric['equal_weight_quality'] - q0_metric['equal_weight_quality']:+.10f}`\n"
        f"- paired cluster-assignment bootstrap 质量差 CI95：`[{quality['ci95'][0]:+.10f}, {quality['ci95'][1]:+.10f}]`\n"
        f"- Holm-Bonferroni 质量检验：`p_adj={holm['adjusted_p']:.6g}`\n"
        f"- McNemar：V5 独对 `{mcnemar['baseline_only_correct']}`，候选独对 `{mcnemar['candidate_only_correct']}`，`p={mcnemar['p']:.6g}`\n\n"
        "本结果只验证现有轨道文本上的语义路由，不包含新的滑窗分离或身份门，不能解释为测试集 B 泛化证据。\n"
    )


def stage_evaluate_a(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    total_path = root / "QWEN_TRACK_TEXT_PIPELINE_TOTAL_EVALUATION_RECEIPT.json"
    if total_path.is_file():
        total = read_json(total_path)
        print(json.dumps({"status": total["status"], "candidates": len(total["candidates"])}, ensure_ascii=False))
        return
    verify_path = root / "VERIFY_RECEIPT.json"
    verify = read_json(verify_path)
    if verify.get("status") != "ALL_FIVE_PREDICTION_SEALS_VERIFIED_DATASET_A_EVALUATION_MAY_START":
        raise PipelineFailure("Dataset A snapshot cannot be read before successful verify")
    for candidate in CANDIDATES:
        _verify_candidate(cfg, candidate)
    with writer_lock(root, "evaluate-a"):
        start_path = root / "DATASET_A_SNAPSHOT_EVALUATION_STARTED_RECEIPT.json"
        sealed_state = {
            candidate: read_json(root / candidate / "prediction_seal_receipt.json")["prediction"]["sha256"]
            for candidate in CANDIDATES
        }
        if start_path.is_file():
            start = read_json(start_path)
            if start["candidate_prediction_sha256"] != sealed_state:
                raise PipelineFailure("evaluation resume candidate state drift")
        else:
            start = {
                "schema_version": 1,
                "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_DATASET_A_SNAPSHOT_EVALUATION_STARTED",
                "status": "STARTED_ONLY_AFTER_ALL_FIVE_SEALS_AND_VERIFY",
                "created_at": utc_now(),
                "candidate_prediction_sha256": sealed_state,
                "verify_receipt_sha256": sha256_file(verify_path),
                "snapshot_expected_sha256": cfg["evaluation"]["dataset_a_snapshot_sha256"],
                "original_dataset_a_key_read_by_this_runner": False,
                "immutable_snapshot_access_count_for_this_experiment": 1,
            }
            write_json_new(start_path, start)

        snapshot_receipt_path = resolve(str(cfg["evaluation"]["dataset_a_snapshot_receipt"]))
        snapshot_path = resolve(str(cfg["evaluation"]["dataset_a_snapshot"]))
        require_hash(snapshot_receipt_path, str(cfg["evaluation"]["dataset_a_snapshot_receipt_sha256"]), "Dataset A snapshot receipt")
        require_hash(snapshot_path, str(cfg["evaluation"]["dataset_a_snapshot_sha256"]), "Dataset A immutable snapshot")
        snapshot_receipt = read_json(snapshot_receipt_path)
        key_rows = read_jsonl(snapshot_path)
        identifiers = validate_order(key_rows, int(cfg["expected_rows"]), "Dataset A snapshot")
        positive_ids = [str(row["row_id"]) for row in key_rows if row.get("split") == "pos"]
        negative_ids = [str(row["row_id"]) for row in key_rows if row.get("split") == "neg"]
        reference_characters = sum(
            len(normalize_text(str(row.get("reference_text") or "")))
            for row in key_rows if row.get("split") == "pos"
        )
        expected_contract = (
            int(cfg["evaluation"]["positive_rows"]),
            int(cfg["evaluation"]["negative_rows"]),
            int(cfg["evaluation"]["reference_characters"]),
        )
        if (len(positive_ids), len(negative_ids), reference_characters) != expected_contract:
            raise PipelineFailure("Dataset A immutable snapshot contract drift")
        clusters = {str(row["row_id"]): str(row.get("cluster_id") or row["row_id"]) for row in key_rows}

        manifest = read_jsonl(Path(str(read_json(root / "CAMPAIGN_FREEZE_RECEIPT.json")["manifest"]["path"])))
        baseline_texts = {str(row["row_id"]): str(row["v5_fallback"]) for row in manifest}
        baseline_rows = metric_rows(key_rows, baseline_texts)
        baseline_metric = summarize_candidate(baseline_rows, baseline_rows, positive_ids, negative_ids)
        prediction_texts: dict[str, dict[str, str]] = {}
        evaluated_rows: dict[str, dict[str, dict[str, Any]]] = {}
        metrics: dict[str, dict[str, Any]] = {}
        boot_v5: dict[str, dict[str, Any]] = {}
        mcnemar: dict[str, dict[str, Any]] = {}
        for candidate in CANDIDATES:
            predictions = read_jsonl(root / candidate / "predictions_sealed.jsonl")
            if validate_order(predictions, len(identifiers), candidate) != identifiers:
                raise PipelineFailure(f"{candidate}: evaluation row order drift")
            texts = {str(row["row_id"]): str(row["content"]) for row in predictions}
            prediction_texts[candidate] = texts
            evaluated = metric_rows(key_rows, texts)
            evaluated_rows[candidate] = evaluated
            metrics[candidate] = summarize_candidate(baseline_rows, evaluated, positive_ids, negative_ids)
            boot_v5[candidate] = paired_cluster_bootstrap(
                baseline_rows, evaluated, set(positive_ids), set(negative_ids), clusters,
                int(cfg["evaluation"]["bootstrap_replicates"]), int(cfg["evaluation"]["bootstrap_seed"]),
            )
            baseline_only = sum(
                bool(baseline_rows[row_id]["exact_correct"]) and not bool(evaluated[row_id]["exact_correct"])
                for row_id in identifiers
            )
            candidate_only = sum(
                not bool(baseline_rows[row_id]["exact_correct"]) and bool(evaluated[row_id]["exact_correct"])
                for row_id in identifiers
            )
            mcnemar[candidate] = {
                "baseline_only_correct": baseline_only,
                "candidate_only_correct": candidate_only,
                "p": exact_mcnemar_p(baseline_only, candidate_only),
            }

        q0_rows = evaluated_rows["Q0_fixed_top1"]
        q0_metric = metrics["Q0_fixed_top1"]
        boot_q0 = {
            candidate: paired_cluster_bootstrap(
                q0_rows, evaluated_rows[candidate], set(positive_ids), set(negative_ids), clusters,
                int(cfg["evaluation"]["bootstrap_replicates"]), int(cfg["evaluation"]["bootstrap_seed"]) + 1,
            )
            for candidate in CANDIDATES
        }
        alpha = float(cfg["evaluation"]["holm_alpha"])
        holm = {
            "quality_vs_v5": holm_bonferroni({
                name: value["quality_delta_candidate_minus_baseline"]["p_not_better"]
                for name, value in boot_v5.items()
            }, alpha),
            "cer_vs_v5": holm_bonferroni({
                name: value["cer_delta_candidate_minus_baseline"]["p_not_better"]
                for name, value in boot_v5.items()
            }, alpha),
            "rr_vs_v5": holm_bonferroni({
                name: value["rr_delta_candidate_minus_baseline"]["p_not_better"]
                for name, value in boot_v5.items()
            }, alpha),
            "mcnemar_vs_v5": holm_bonferroni({name: value["p"] for name, value in mcnemar.items()}, alpha),
        }

        created_at = str(start["created_at"])
        candidate_results: dict[str, Any] = {}
        evaluation_fields = [
            "row_id", "split", "cluster_id", "reference_text", "v5_content", "candidate_content",
            "v5_errors", "candidate_errors", "error_delta_candidate_minus_v5",
            "v5_exact_correct", "candidate_exact_correct", "change_category",
        ]
        for candidate in CANDIDATES:
            directory = root / candidate
            current = evaluated_rows[candidate]
            details = []
            for key in key_rows:
                row_id = str(key["row_id"])
                split = str(key["split"])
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
                    "reference_text": str(key.get("reference_text") or "") if split == "pos" else "",
                    "v5_content": baseline_rows[row_id]["text"],
                    "candidate_content": current[row_id]["text"],
                    "v5_errors": baseline_rows[row_id]["errors"],
                    "candidate_errors": current[row_id]["errors"],
                    "error_delta_candidate_minus_v5": int(current[row_id]["errors"]) - int(baseline_rows[row_id]["errors"]),
                    "v5_exact_correct": baseline_rows[row_id]["exact_correct"],
                    "candidate_exact_correct": current[row_id]["exact_correct"],
                    "change_category": category,
                })
            detail_path = directory / "evaluation_rows.csv"
            detail_sha = write_csv_or_verify(detail_path, details, evaluation_fields)
            seal = read_json(directory / "prediction_seal_receipt.json")
            matrix = [{
                "created_at": created_at,
                "git_commit": read_json(root / "CAMPAIGN_FREEZE_RECEIPT.json")["git"]["commit"],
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
            matrix_fields = list(matrix[0])
            matrix_path = directory / "experiment_matrix.csv"
            matrix_sha = write_csv_or_verify(matrix_path, matrix, matrix_fields)
            result_text = _result_markdown(
                candidate, metrics[candidate], q0_metric, boot_v5[candidate],
                holm["quality_vs_v5"][candidate], mcnemar[candidate],
            )
            result_path = directory / "result.md"
            result_sha = write_or_verify_text(result_path, result_text)
            receipt = {
                "schema_version": 1,
                "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_CANDIDATE_EVALUATION_RECEIPT",
                "status": "A_POSTHOC_DIAGNOSTIC_EVALUATED_FROM_IMMUTABLE_SNAPSHOT",
                "created_at": created_at,
                "candidate": candidate,
                "evidence_class": cfg["evidence_class"],
                "metrics_vs_v5": metrics[candidate],
                "metrics_vs_q0": summarize_candidate(q0_rows, current, positive_ids, negative_ids),
                "paired_cluster_assignment_bootstrap_vs_v5": boot_v5[candidate],
                "paired_cluster_assignment_bootstrap_vs_q0": boot_q0[candidate],
                "mcnemar_exact_vs_v5": mcnemar[candidate],
                "holm_bonferroni": {family: values[candidate] for family, values in holm.items()},
                "cluster_summary": snapshot_receipt["cluster_summary"],
                "evaluation_rows": {"path": str(detail_path), "sha256": detail_sha, "rows": len(details)},
                "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha},
                "result_markdown": {"path": str(result_path), "sha256": result_sha},
                "prediction_seal_receipt_sha256": sha256_file(directory / "prediction_seal_receipt.json"),
                "dataset_a_snapshot": {"path": str(snapshot_path), "sha256": sha256_file(snapshot_path)},
                "original_dataset_a_key_read_by_this_runner": False,
                "formal_default_changed": False,
            }
            receipt_path = directory / "evaluation_receipt.json"
            receipt_sha = write_or_verify_json(receipt_path, receipt)
            candidate_results[candidate] = {
                **metrics[candidate],
                "metrics_vs_q0": receipt["metrics_vs_q0"],
                "evaluation_receipt_sha256": receipt_sha,
                "prediction_status": seal["status"],
            }

        all_pareto_metrics = {"V5": baseline_metric, **metrics}
        ablations = {
            "high_overlap_qwen_selector_Q1_minus_Q0": _comparison(metrics["Q0_fixed_top1"], metrics["Q1_overlap_selector_only"]),
            "binary_semantic_or_Q2_minus_Q1": _comparison(metrics["Q1_overlap_selector_only"], metrics["Q2_binary_or_fixed_final"]),
            "multi_hypothesis_or_Q2_minus_Q4": _comparison(metrics["Q4_single_hypothesis_binary"], metrics["Q2_binary_or_fixed_final"]),
            "final_qwen_id_selector_Q3_minus_Q2": _comparison(metrics["Q2_binary_or_fixed_final"], metrics["Q3_full_qwen_pipeline"]),
            "full_pipeline_Q3_minus_single_Q4": _comparison(metrics["Q4_single_hypothesis_binary"], metrics["Q3_full_qwen_pipeline"]),
        }
        total = {
            "schema_version": 1,
            "artifact_type": "QWEN_TRACK_TEXT_PIPELINE_TOTAL_EVALUATION_RECEIPT",
            "status": "COMPLETE_A_POSTHOC_DIAGNOSTIC_FIVE_REAL_CER_RR_RESULTS",
            "created_at": created_at,
            "evidence_class": cfg["evidence_class"],
            "baseline_v5": baseline_metric,
            "candidates": candidate_results,
            "ablations": ablations,
            "holm_bonferroni": holm,
            "pareto_front_v5_and_q0_q4": _pareto_front(all_pareto_metrics),
            "cluster_summary": snapshot_receipt["cluster_summary"],
            "dataset_a_snapshot": {
                "path": str(snapshot_path), "sha256": sha256_file(snapshot_path),
                "receipt_sha256": sha256_file(snapshot_receipt_path),
            },
            "evaluation_started_receipt_sha256": sha256_file(start_path),
            "original_dataset_a_key_read_by_this_runner": False,
            "immutable_snapshot_access_count_for_this_experiment": 1,
            "formal_default": "run_final.ps1 -Profile v5_post_block",
            "formal_default_changed": False,
            "protected_files": protected_hashes(cfg),
        }
        total_sha = write_json_new(total_path, total)
        table = [
            "# 已有说话人轨道文本 Qwen Pipeline：Dataset A 后验诊断\n",
            "| 候选 | CER | RR | 误接受 | 等权质量 |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| V5 | {baseline_metric['cer']:.10f} | {baseline_metric['rr']:.10f} | {baseline_metric['negative_false_accepts']} | {baseline_metric['equal_weight_quality']:.10f} |",
        ]
        for candidate in CANDIDATES:
            value = metrics[candidate]
            table.append(f"| {candidate} | {value['cer']:.10f} | {value['rr']:.10f} | {value['negative_false_accepts']} | {value['equal_weight_quality']:.10f} |")
        table.extend([
            "",
            f"总 receipt：`{total_path}`（SHA256 `{total_sha}`）",
            "",
            "该表不含新的滑窗分离或身份门，只用于判断现有 Qwen 文本 pipeline 的语义消融是否值得接回完整声学前端。",
        ])
        write_or_verify_text(root / "TOTAL_RESULT.md", "\n".join(table) + "\n")
        print(json.dumps({
            "status": total["status"],
            "candidates": {name: {"cer": value["cer"], "rr": value["rr"],
                                      "quality": value["equal_weight_quality"]}
                           for name, value in candidate_results.items()},
            "pareto": total["pareto_front_v5_and_q0_q4"],
        }, ensure_ascii=False, indent=2))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "synthetic-smoke", "freeze", "run", "verify", "evaluate-a"):
        subparsers.add_parser(command)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    stages = {
        "audit": stage_audit,
        "synthetic-smoke": stage_synthetic_smoke,
        "freeze": stage_freeze,
        "run": stage_run,
        "verify": stage_verify,
        "evaluate-a": stage_evaluate_a,
    }
    stages[args.command](args)


if __name__ == "__main__":
    main()
