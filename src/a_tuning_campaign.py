"""受控 Dataset-A 调参与 R2G1 短窗全链路选参。

阶段固定为 audit -> freeze -> compose -> seal -> select-dev ->
confirm-holdout -> verify -> promote。预测和 trace 阶段不读取 A 标签；标签只在
32 组预测均封存后做一次 join。正式 v5_post_block 从不由本模块改写。
"""

from __future__ import annotations

import argparse
import ast
import base64
import ctypes
from ctypes import wintypes
import csv
import hashlib
import json
import math
import multiprocessing
import os
import queue
import random
import statistics
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from src.multitrack_a_domain_r1_text_pool import (
    ENGINES,
    RAW_FIELDS,
    _candidate as make_text_candidate,
    build_candidates,
    cluster_candidates,
)
from src.multitrack_a_domain_r2_text_pool import _load_inputs as load_text_inputs
from src.multitrack_a_domain_r2_text_pool import _load_spec as load_text_spec
from src.multitrack_a_domain_r2_text_pool import gate_mode
from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    git_state,
    read_jsonl,
    resolve,
    sha256_bytes,
    sha256_file,
    utc_now,
    verify_hash,
    WriterLock,
    write_json_new,
    write_jsonl_new,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "a_tuning_r2g1_full_chain_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = REPO_ROOT / "tests" / "test_a_tuning_campaign.py"
BATCH1_MEASUREMENT_RUNNER_PATH = REPO_ROOT / "src" / "a_tuning_batch1_measure.py"
RUNTIME_ROOT_MODULES = (
    "src.a_tuning_batch1_measure",
    "src.multitrack_a_domain_r1_text_pool",
    "src.multitrack_a_domain_r2_text_pool",
    "src.multitrack_semantic_r3_gate_audit",
)
EXPECTED_ROWS = 1838
FORBIDDEN = {
    "split", "partition", "reference", "reference_text", "label", "cer", "pos", "neg",
    "class", "original_id", "condition", "speaker", "target", "interferer", "source", "expected",
}
VOLATILE_RECEIPT_FIELDS = {"created_at", "runtime_seconds", "duration_seconds", "git"}
SMOKE_METRIC_FIELDS = ("rtf", "p50_seconds", "p95_seconds", "peak_vram_mb", "peak_rss_mb")


class ATuningFailure(R3Failure):
    """受控调参协议违反或冻结产物漂移。"""


def _fail(message: str) -> None:
    raise ATuningFailure(message)


def _json(path: str | Path) -> Any:
    target = resolve(path)
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ATuningFailure(f"无法读取 JSON: {target}") from exc


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _ref_path(ref: Any) -> Path:
    value = ref.get("path") if isinstance(ref, Mapping) else ref
    if not value:
        _fail("缺少输入路径")
    return resolve(str(value))


def _verify_ref(ref: Any, label: str, *, require_sha256: bool = False) -> Path:
    path = _ref_path(ref)
    expected = ref.get("sha256") if isinstance(ref, Mapping) else None
    if require_sha256 and (not isinstance(expected, str) or len(expected) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected)):
        _fail(f"{label} 缺少有效 SHA256")
    if expected:
        try:
            verify_hash(path, str(expected), label)
        except R3Failure as exc:
            raise ATuningFailure(str(exc)) from exc
    elif not path.is_file():
        _fail(f"缺少 {label}: {path}")
    return path


def _forbidden_hits(value: Any, forbidden: set[str] | Sequence[str] | None = None) -> set[str]:
    blocked = {str(item).casefold() for item in (forbidden or FORBIDDEN)}
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in blocked:
                hits.add(str(key))
            hits.update(_forbidden_hits(child, blocked))
    elif isinstance(value, (list, tuple)):
        for child in value:
            hits.update(_forbidden_hits(child, blocked))
    return hits


def _load_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], Path, str]:
    config_path = resolve(path)
    config = _json(config_path)
    if not isinstance(config, dict):
        _fail("协议必须是 JSON 对象")
    if config.get("artifact_type") not in (None, "XH202615_A_TUNING_R2G1_FULL_CHAIN_PROTOCOL"):
        _fail("artifact_type 漂移")
    if config.get("policy_version") not in (None, "A_TUNING_POLICY_V2"):
        _fail("policy_version 漂移")
    axes = config.get("candidate_axes", {})
    for name in ("wake", "gate", "pool"):
        if name in axes and (not isinstance(axes[name], list) or not axes[name]):
            _fail(f"候选轴 {name} 非法")
    if axes.get("expected_count") is not None:
        count = len(axes.get("wake", [])) * len(axes.get("gate", [])) * len(axes.get("pool", []))
        if count != int(axes["expected_count"]):
            _fail("候选数量漂移")
    if config_path.name == DEFAULT_CONFIG.name:
        if config.get("policy_version") != "A_TUNING_POLICY_V2" or int(axes.get("expected_count", -1)) != 32:
            _fail("正式协议必须固定为 A_TUNING_POLICY_V2 / 32 组候选")
        if config.get("split", {}).get("speaker_disjoint") is not False:
            _fail("本轮必须明确写明未证明 speaker-disjoint")
        if float(config.get("selection", {}).get("rr_floor", -1)) != 0.90:
            _fail("RR 底线漂移")
        if int(config.get("bootstrap", {}).get("replicates", 0)) < 2000:
            _fail("bootstrap 次数不足")
    return config, config_path, sha256_file(config_path)


def _root(config: Mapping[str, Any]) -> Path:
    return resolve(config.get("outputs", {}).get("output_root", "work/a_tuning_r2g1_v2"))


def _out(config: Mapping[str, Any], key: str) -> Path:
    outputs = config.get("outputs", {})
    if key not in outputs:
        _fail(f"协议缺少输出项 {key}")
    return _root(config) / str(outputs[key])


def _protected(config: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, expected in config.get("protected_files", {}).items():
        path = resolve(str(name))
        if not path.is_file() or sha256_file(path) != str(expected).upper():
            _fail(f"受保护文件哈希漂移: {name}")
        result[str(name)] = sha256_file(path)
    return result


def _module_path(module: str) -> Path | None:
    if not module.startswith("src."):
        return None
    relative = Path(*module.split(".")).with_suffix(".py")
    path = REPO_ROOT / relative
    return path if path.is_file() else None


def _runtime_dependency_paths() -> dict[str, Path]:
    """Return the static local-import closure used by the candidate composer."""

    pending = list(RUNTIME_ROOT_MODULES)
    discovered: dict[str, Path] = {}
    while pending:
        module = pending.pop()
        if module in discovered:
            continue
        path = _module_path(module)
        if path is None:
            _fail(f"runtime dependency missing: {module}")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            raise ATuningFailure(f"runtime dependency cannot be parsed: {path}") from exc
        discovered[module] = path
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names if alias.name.startswith("src."))
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                pending.append(node.module)
    return {module: discovered[module] for module in sorted(discovered)}


def _runtime_hashes() -> dict[str, Any]:
    dependencies: dict[str, str] = {}
    for module, dependency in _runtime_dependency_paths().items():
        dependencies[module] = sha256_file(dependency)
    return {
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH) if TEST_PATH.is_file() else "",
        "runtime_dependency_sha256": dependencies,
    }


def _stamp_receipt(config: Mapping[str, Any], digest: str, receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Attach immutable protocol and executable identities to a stage receipt."""

    result = dict(receipt)
    expected = {
        "protocol_id": str(config.get("protocol_id", "A-TUNING")),
        "protocol_sha256": str(digest).upper(),
        **_runtime_hashes(),
    }
    for key, value in expected.items():
        if key in result and _canonical(result[key]) != _canonical(value):
            _fail(f"receipt {key} drift")
        result[key] = value
    return result


def _assert_receipt_context(
    receipt: Mapping[str, Any],
    config: Mapping[str, Any],
    digest: str,
    label: str,
) -> None:
    expected = _stamp_receipt(config, digest, {})
    for key, value in expected.items():
        if key not in receipt or _canonical(receipt[key]) != _canonical(value):
            _fail(f"{label} context drift: {key}")


@contextmanager
def _writer_lock(config: Mapping[str, Any]) -> Iterator[None]:
    name = str(config.get("outputs", {}).get("writer_lock", "")).strip()
    if not name:
        _fail("protocol is missing writer_lock")
    try:
        with WriterLock(_root(config), name):
            yield
    except R3Failure as exc:
        raise ATuningFailure(str(exc)) from exc


def _locked_stage(function: Any) -> Any:
    """Acquire the configured single-writer lock around one public stage."""

    @wraps(function)
    def wrapped(path: str | Path = DEFAULT_CONFIG, *args: Any, **kwargs: Any) -> Any:
        config, _, _ = _load_config(path)
        with _writer_lock(config):
            return function(path, *args, **kwargs)

    return wrapped


def _stable_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, child in value.items():
        if str(key) in VOLATILE_RECEIPT_FIELDS:
            continue
        if isinstance(child, Mapping):
            result[str(key)] = _stable_receipt(child)
        elif isinstance(child, list):
            result[str(key)] = [_stable_receipt(item) if isinstance(item, Mapping) else item for item in child]
        else:
            result[str(key)] = child
    return result


def _write_receipt_once(path: str | Path, receipt: Mapping[str, Any]) -> dict[str, Any]:
    target = resolve(path)
    value = dict(receipt)
    if target.exists():
        prior = _json(target)
        for key in ("schema_version", "artifact_type", "protocol_id", "protocol_sha256"):
            if key in value and prior.get(key) != value.get(key):
                _fail(f"receipt {key} 漂移: {target}")
        if _stable_receipt(prior) != _stable_receipt(value):
            _fail(f"禁止覆盖已有 receipt: {target}")
        return prior
    write_json_new(target, value)
    return value


def _write_jsonl_once(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> str:
    return write_jsonl_new(resolve(path), [dict(row) for row in rows])


def _write_csv_once(path: str | Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    from io import StringIO

    target = resolve(path)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    payload = stream.getvalue().encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            _fail(f"禁止覆盖已有 CSV: {target}")
        return sha256_file(target)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.partial")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return sha256_file(target)


def candidate_ids(config: Mapping[str, Any]) -> list[str]:
    axes = config.get("candidate_axes", {})
    values = [
        f"{wake}__{gate}__{pool}"
        for wake in map(str, axes.get("wake", []))
        for gate in map(str, axes.get("gate", []))
        for pool in map(str, axes.get("pool", []))
    ]
    if axes.get("expected_count") is not None and len(values) != int(axes["expected_count"]):
        _fail("候选枚举数量不匹配")
    return values


def parse_candidate_id(candidate: str) -> tuple[str, str, str]:
    parts = str(candidate).split("__")
    if len(parts) != 3 or any(not item for item in parts):
        _fail(f"非法候选 ID: {candidate}")
    return parts[0], parts[1], parts[2]


def _validate_prediction_rows(rows: Sequence[Mapping[str, Any]], candidate: str, expected_row_ids: Sequence[str]) -> None:
    actual: list[str] = []
    for row in rows:
        if set(row) != {"row_id", "content"} or not isinstance(row.get("content"), str):
            _fail(f"{candidate} prediction schema 漂移")
        actual.append(str(row.get("row_id", "")))
    expected = list(map(str, expected_row_ids))
    if actual != expected or len(set(actual)) != len(expected):
        _fail(f"{candidate} prediction 行序/覆盖漂移")
    hits = _forbidden_hits(rows)
    if hits:
        _fail(f"{candidate} prediction 出现禁止字段: {sorted(hits)}")


def _validate_trace_rows(rows: Sequence[Mapping[str, Any]], candidate: str, expected_row_ids: Sequence[str], forbidden: set[str]) -> None:
    actual = [str(row.get("row_id", "")) for row in rows]
    if actual != list(map(str, expected_row_ids)) or len(set(actual)) != len(actual):
        _fail(f"{candidate} trace 行序/覆盖漂移")
    hits = _forbidden_hits(rows, forbidden)
    if hits:
        _fail(f"{candidate} trace 出现标签字段: {sorted(hits)}")


def _load_label_free_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    inputs = config.get("inputs", {})
    replay_path = _verify_ref(inputs.get("r2g1_replay_total_receipt"), "R2G1 replay receipt")
    replay = _json(replay_path)
    if replay.get("status") != "A_ADAPTED_POSTHOC_DIAGNOSTIC" or int(replay.get("dataset_a_label_access", -1)) != 0:
        _fail("R2G1 replay 状态/标签隔离漂移")

    text_spec_path = _verify_ref(inputs.get("r2_text_pool_spec"), "R2 text spec")
    text_spec, _, text_spec_sha = load_text_spec(text_spec_path)
    gate_path = _verify_ref(inputs.get("r2_gate_spec"), "R2 gate spec")
    replay_gate_sha = str(replay.get("r2_gate_protocol_sha256", "")).upper()
    if not replay_gate_sha or replay_gate_sha != sha256_file(gate_path):
        _fail("R2 gate spec is not bound to the replay receipt")
    text_values = load_text_inputs(text_spec)
    paired = list(text_values["paired"])
    row_ids = [str(row["row_id"]) for row in paired]
    if row_ids != [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]:
        _fail("A row_id 行序或数量漂移")

    forbidden = {str(item).casefold() for item in config.get("forbidden_trace_keys", FORBIDDEN)}
    traces: dict[str, list[dict[str, Any]]] = {}
    trace_refs = replay.get("candidates", {})
    wakes = list(map(str, config.get("candidate_axes", {}).get("wake", [])))
    # W3/W4 are only output-level alias diagnostics and do not add candidates.
    wakes.extend(("W3_dualscale_ctc_top2", "W4_dualscale_ctc_k4_i3"))
    for wake in wakes:
        info = trace_refs.get(wake)
        if not isinstance(info, Mapping):
            _fail(f"缺少 {wake} trace")
        trace_path = _verify_ref(info.get("trace"), f"{wake} trace")
        rows = read_jsonl(trace_path)
        if len(rows) != EXPECTED_ROWS:
            _fail(f"{wake} trace 行数漂移")
        _validate_trace_rows(rows, wake, row_ids, forbidden)
        traces[wake] = rows

    v5_path = _verify_ref(inputs.get("v5_prediction"), "V5 prediction")
    v5_rows = read_jsonl(v5_path)
    _validate_prediction_rows(v5_rows, "V5", row_ids)
    v5_seal_path = _verify_ref(inputs.get("v5_seal"), "V5 seal")
    v5_seal = _json(v5_seal_path)
    if isinstance(v5_seal.get("prediction"), Mapping) and str(v5_seal["prediction"].get("sha256", "")).upper() != sha256_file(v5_path):
        _fail("V5 seal 哈希不一致")

    wake_hashes = Counter(str(row.get("wake_sha256", "")) for row in paired)
    command_hashes = Counter(str(row.get("command_sha256", "")) for row in paired)
    return {
        "row_ids": row_ids,
        "clean_by_row": {str(row["row_id"]): row for row in text_values["clean"]},
        "gates_by_wake": {wake: {str(row["row_id"]): row for row in rows} for wake, rows in traces.items()},
        "asr_by_uid": text_values["asr_by_uid"],
        "v5_map": {str(row["row_id"]): str(row["content"]) for row in v5_rows},
        "text_spec": text_spec,
        "hashes": {
            "replay_receipt": sha256_file(replay_path),
            "text_spec": text_spec_sha,
            "gate_spec": sha256_file(gate_path),
            "v5_prediction": sha256_file(v5_path),
            "v5_seal": sha256_file(v5_seal_path),
        },
        "duplicate_audio": {
            "wake_duplicate_groups": sum(count > 1 for key, count in wake_hashes.items() if key),
            "command_duplicate_groups": sum(count > 1 for key, count in command_hashes.items() if key),
            "max_wake_group": max(wake_hashes.values(), default=0),
            "max_command_group": max(command_hashes.values(), default=0),
            "speaker_disjoint_proven": False,
        },
    }


def _guard_content(content: Any, fallback: str = "", allow_empty: bool = False) -> tuple[str, str | None]:
    if not isinstance(content, str):
        return fallback, "non_string"
    text = content.replace("\x00", "").strip()
    if any(ord(char) < 32 and char not in "\t\n\r" for char in text):
        return fallback, "control_character"
    compact = "".join(text.split())
    if not compact and not allow_empty:
        return fallback, "empty"
    if compact and len(compact) >= 6:
        for width in range(1, min(8, len(compact) // 3 + 1)):
            if len(compact) % width == 0 and compact == compact[:width] * (len(compact) // width):
                return fallback, "repetition"
    return text, None


def _available_candidates(spec: Mapping[str, Any], mode: Mapping[str, Any], raw: Mapping[str, Any], asr: Mapping[str, Mapping[str, Any]], pool: str) -> tuple[list[dict[str, Any]], list[str]]:
    if not bool(mode.get("accepted")):
        return [], []
    if mode.get("top1") is None:
        _fail("accepted gate 缺少 top1")
    candidates: list[dict[str, Any]] = []
    missing: list[str] = []
    for rank_name, rank in (("top1", 1), ("top2", 2)):
        path = mode.get(rank_name)
        if path is None:
            continue
        uid = str(path.get("global_track_uid") or path.get("command_track_uid") or "")
        cached = asr.get(uid)
        if cached is None:
            missing.append(uid)
            continue
        for engine in ENGINES:
            candidates.append(make_text_candidate(
                spec,
                f"track_{engine}_{rank_name}",
                cached.get("texts", {}).get(engine, ""),
                str(cached.get("statuses", {}).get(engine, "error:missing_status")),
                path_rank=rank,
                track_uid=uid,
            ))
    if pool == "full":
        for origin, field in RAW_FIELDS.items():
            candidates.append(make_text_candidate(spec, origin, raw.get(field, ""), "ok", path_rank=0))
    return candidates, missing


def _compose_one(values: Mapping[str, Any], wake: str, gate: str, pool: str, row_id: str) -> tuple[str, dict[str, Any]]:
    fallback = str(values["v5_map"].get(row_id, ""))
    trace = values["gates_by_wake"][wake][row_id]
    clean = values["clean_by_row"][row_id]
    mode = gate_mode(trace.get("candidates", {}).get(gate, {"accepted": False, "top1": None, "top2": None}))
    pool_kind = "track" if str(pool).startswith("track") else "full"
    meta: dict[str, Any] = {
        "accepted": bool(mode.get("accepted")),
        "missing_track_uids": [],
        "degraded": False,
        "row_fallback": False,
    }
    try:
        try:
            candidates = build_candidates(values["text_spec"], mode, clean.get("candidates", {}), values["asr_by_uid"], pool_kind)
            missing: list[str] = []
        except Exception:
            candidates, missing = _available_candidates(values["text_spec"], mode, clean.get("candidates", {}), values["asr_by_uid"], pool_kind)
            meta["missing_track_uids"] = missing
            meta["degraded"] = bool(missing)
            if pool_kind == "track" and missing:
                raise ATuningFailure("track ASR cache missing")
        clustered = cluster_candidates(values["text_spec"], row_id, gate, pool_kind, candidates)
        # 门控拒绝的空输出是合法拒识；只有门控已经接受时，空 ASR 文本才回退 V5。
        content, guard_reason = _guard_content(
            str(clustered.get("fixed", {}).get("content", "")),
            fallback,
            allow_empty=not bool(mode.get("accepted")),
        )
        if guard_reason:
            meta["degraded"] = True
            meta["guard_reason"] = guard_reason
        return content, meta
    except Exception as exc:  # A per-row OOM/timeout/schema error falls back to frozen V5.
        meta["row_fallback"] = True
        meta["fallback_reason"] = type(exc).__name__
        return fallback, meta


def _compose_candidate(
    values: Mapping[str, Any], candidate: str, row_timeout_seconds: float | None = None
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    wake, gate, pool = parse_candidate_id(candidate)
    rows: list[dict[str, str]] = []
    counters: Counter[str] = Counter()
    started = time.perf_counter()
    for row_id in values["row_ids"]:
        row_started = time.perf_counter()
        content, meta = _compose_one(values, wake, gate, pool, row_id)
        if row_timeout_seconds is not None and time.perf_counter() - row_started > row_timeout_seconds:
            content = str(values["v5_map"].get(row_id, ""))
            meta = {**meta, "row_fallback": True, "degraded": True, "fallback_reason": "row_timeout"}
            counters["row_timeout"] += 1
        rows.append({"row_id": row_id, "content": content})
        counters["accepted"] += int(meta["accepted"])
        counters["nonempty"] += int(bool(content))
        counters["degraded"] += int(meta["degraded"])
        counters["row_fallback"] += int(meta["row_fallback"])
        counters["missing_track_uids"] += len(meta["missing_track_uids"])
    _validate_prediction_rows(rows, candidate, values["row_ids"])
    return rows, {**dict(counters), "runtime_seconds": time.perf_counter() - started}


def _compose_timeouts(config: Mapping[str, Any]) -> tuple[float, float]:
    settings = config.get("fault_tolerance", {})
    try:
        row_timeout = float(settings.get("row_timeout_seconds", 30.0))
        candidate_timeout = float(settings.get("candidate_timeout_seconds", 1800.0))
    except (TypeError, ValueError) as exc:
        raise ATuningFailure("compose timeout 配置非法") from exc
    if not math.isfinite(row_timeout) or not math.isfinite(candidate_timeout) or row_timeout <= 0 or candidate_timeout <= 0:
        _fail("compose timeout 配置必须为正有限数")
    return row_timeout, candidate_timeout


def _compose_row_worker(
    values: Mapping[str, Any], candidate: str, requests: Any, responses: Any
) -> None:
    """Run row composition in a killable process; never receives labels."""

    wake, gate, pool = parse_candidate_id(candidate)
    while True:
        row_id = requests.get()
        if row_id is None:
            return
        try:
            content, metadata = _compose_one(values, wake, gate, pool, str(row_id))
            responses.put(("ok", str(row_id), content, metadata))
        except BaseException as exc:  # A child crash is converted to an auditable V5 row fallback.
            responses.put(("error", str(row_id), type(exc).__name__, str(exc)))


def _stop_compose_worker(process: Any, requests: Any, responses: Any, *, graceful: bool = False) -> None:
    try:
        if graceful and process.is_alive():
            try:
                requests.put_nowait(None)
            except (queue.Full, OSError):
                pass
            process.join(timeout=0.5)
        if process.is_alive():
            try:
                process.terminate()
            except OSError:
                pass
            process.join(timeout=1.0)
        if process.is_alive():
            killer = getattr(process, "kill", None)
            if callable(killer):
                try:
                    killer()
                except OSError:
                    pass
            process.join(timeout=1.0)
        if process.is_alive():
            _fail("compose worker could not be terminated")
    finally:
        for channel in (requests, responses):
            try:
                channel.close()
                channel.join_thread()
            except (AttributeError, OSError):
                pass


def _compose_candidate_with_watchdog(
    values: Mapping[str, Any], candidate: str, row_timeout_seconds: float, candidate_timeout_seconds: float
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Compose with process-isolated row and candidate time limits.

    Python cannot safely kill a hung thread.  A dedicated child process is retained
    across normal rows, killed on a row deadline, and restarted for the next row.
    A candidate-wide deadline kills the child and lets the caller atomically fall
    back to V5 for the complete candidate.
    """

    parse_candidate_id(candidate)
    context = multiprocessing.get_context("spawn")
    try:
        process: Any = None
        requests: Any = None
        responses: Any = None

        def start_worker() -> tuple[Any, Any, Any]:
            request_queue = context.Queue(maxsize=1)
            response_queue = context.Queue(maxsize=1)
            worker = context.Process(
                target=_compose_row_worker,
                args=(dict(values), candidate, request_queue, response_queue),
                daemon=False,
            )
            worker.start()
            return worker, request_queue, response_queue

        started = time.perf_counter()
        process, requests, responses = start_worker()
        rows: list[dict[str, str]] = []
        counters: Counter[str] = Counter()
        for row_id in values["row_ids"]:
            elapsed = time.perf_counter() - started
            remaining = candidate_timeout_seconds - elapsed
            if remaining <= 0:
                raise TimeoutError(f"candidate compose timeout after {candidate_timeout_seconds:.3f}s")
            try:
                requests.put(str(row_id), timeout=min(remaining, 1.0))
            except (queue.Full, OSError) as exc:
                raise TimeoutError(f"candidate compose worker unavailable after {candidate_timeout_seconds:.3f}s") from exc
            try:
                response = responses.get(timeout=min(row_timeout_seconds, remaining))
            except queue.Empty:
                _stop_compose_worker(process, requests, responses)
                process = requests = responses = None
                fallback = str(values["v5_map"].get(row_id, ""))
                rows.append({"row_id": str(row_id), "content": fallback})
                counters["row_timeout"] += 1
                counters["row_fallback"] += 1
                counters["degraded"] += 1
                if time.perf_counter() - started >= candidate_timeout_seconds:
                    raise TimeoutError(f"candidate compose timeout after {candidate_timeout_seconds:.3f}s")
                process, requests, responses = start_worker()
                continue

            if not isinstance(response, tuple) or len(response) < 3 or str(response[1]) != str(row_id):
                raise ATuningFailure("compose worker response drift")
            if response[0] != "ok":
                fallback = str(values["v5_map"].get(row_id, ""))
                rows.append({"row_id": str(row_id), "content": fallback})
                counters["row_worker_error"] += 1
                counters["row_fallback"] += 1
                counters["degraded"] += 1
                continue
            content, metadata = response[2], response[3] if len(response) > 3 else None
            if not isinstance(metadata, Mapping):
                raise ATuningFailure("compose worker metadata drift")
            rows.append({"row_id": str(row_id), "content": str(content)})
            counters["accepted"] += int(bool(metadata.get("accepted")))
            counters["nonempty"] += int(bool(content))
            counters["degraded"] += int(bool(metadata.get("degraded")))
            counters["row_fallback"] += int(bool(metadata.get("row_fallback")))
            missing = metadata.get("missing_track_uids", [])
            counters["missing_track_uids"] += len(missing) if isinstance(missing, list) else 0
        _validate_prediction_rows(rows, candidate, values["row_ids"])
        return rows, {**dict(counters), "runtime_seconds": time.perf_counter() - started, "watchdog_mode": "killable_process"}
    finally:
        if process is not None:
            _stop_compose_worker(process, requests, responses, graceful=True)


def _prediction_path(config: Mapping[str, Any], candidate: str) -> Path:
    root = _root(config) / str(config["outputs"].get("prediction_root", "predictions"))
    return root / str(config["outputs"].get("prediction_pattern", "{candidate}.jsonl")).format(candidate=candidate)


def _seal_path(config: Mapping[str, Any], candidate: str) -> Path:
    root = _root(config) / str(config["outputs"].get("prediction_root", "predictions"))
    return root / str(config["outputs"].get("candidate_seal_pattern", "{candidate}.seal.json")).format(candidate=candidate)


def _stage(config: Mapping[str, Any], key: str) -> Path:
    return _out(config, key)


def _batch1_measurement_receipt_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(
        config.get("outputs", {}).get("batch1_measurement_receipt", "A_TUNING_BATCH1_MEASUREMENT_EXECUTION_RECEIPT.json")
    )


def _batch1_measurement_request_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(
        config.get("outputs", {}).get("batch1_measurement_request", "A_TUNING_BATCH1_MEASUREMENT_REQUEST.json")
    )


def _batch1_request_authorization_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(
        config.get("outputs", {}).get("batch1_request_authorization", "A_TUNING_BATCH1_REQUEST_AUTHORIZATION.json")
    )


def _require(config: Mapping[str, Any], key: str, status: str, digest: str) -> dict[str, Any]:
    path = _stage(config, key)
    if not path.is_file():
        _fail(f"缺少阶段 receipt: {key}")
    value = _json(path)
    if value.get("status") != status:
        _fail(f"阶段状态错误: {key}")
    _assert_receipt_context(value, config, digest, key)
    return value


@_locked_stage
def audit(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    values = _load_label_free_inputs(config)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_AUDIT_RECEIPT",
        "status": "A_TUNING_LABEL_FREE_INPUTS_AUDITED",
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "rows": len(values["row_ids"]),
        "candidate_count": len(candidate_ids(config)),
        "duplicate_audio_audit": values["duplicate_audio"],
        "speaker_disjoint": False,
        "speaker_disjoint_statement": "未证明 speaker-disjoint；沿用行级 pair-hash 切分",
        "input_hashes": values["hashes"],
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH) if TEST_PATH.is_file() else "",
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(_stage(config, "audit_receipt"), _stamp_receipt(config, digest, receipt))


@_locked_stage
def freeze(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    audit_path = _stage(config, "audit_receipt")
    _require(config, "audit_receipt", "A_TUNING_LABEL_FREE_INPUTS_AUDITED", digest)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_FREEZE_RECEIPT",
        "status": "A_TUNING_CANDIDATES_FROZEN_BEFORE_LABEL_JOIN",
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "audit_receipt_sha256": sha256_file(audit_path),
        "candidate_ids": candidate_ids(config),
        "candidate_count": len(candidate_ids(config)),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH) if TEST_PATH.is_file() else "",
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(_stage(config, "freeze_receipt"), _stamp_receipt(config, digest, receipt))


@_locked_stage
def compose(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    _require(config, "freeze_receipt", "A_TUNING_CANDIDATES_FROZEN_BEFORE_LABEL_JOIN", digest)
    values = _load_label_free_inputs(config)
    row_timeout_seconds, candidate_timeout_seconds = _compose_timeouts(config)
    outputs: dict[str, Any] = {}
    for candidate in candidate_ids(config):
        prediction = _prediction_path(config, candidate)
        started = time.perf_counter()
        try:
            rows, stats = _compose_candidate_with_watchdog(values, candidate, row_timeout_seconds, candidate_timeout_seconds)
            _validate_prediction_rows(rows, candidate, values["row_ids"])
            prediction_ref = {
                "path": str(prediction),
                "sha256": _write_jsonl_once(prediction, rows),
                "rows": len(rows),
            }
        except Exception as exc:
            # A candidate-level compose failure must leave an auditable V5-shaped file,
            # never a missing or partially written prediction.
            fallback = atomic_global_fallback(
                prediction,
                _verify_ref(config.get("inputs", {}).get("v5_prediction"), "V5 prediction"),
            )
            rows = read_jsonl(prediction)
            _validate_prediction_rows(rows, candidate, values["row_ids"])
            prediction_ref = {"path": str(prediction), "sha256": fallback["sha256"], "rows": len(rows)}
            stats = {
                "runtime_seconds": time.perf_counter() - started,
                "technical_failure": True,
                "failure_type": type(exc).__name__,
                "row_fallbacks": len(rows),
                "global_fallback": True,
            }
        outputs[candidate] = {
            "prediction": prediction_ref,
            "unlabeled_statistics": stats,
        }

    aliases: dict[str, Any] = {}
    for alias in ("W3_dualscale_ctc_top2", "W4_dualscale_ctc_k4_i3"):
        aliases[alias] = {}
        for gate in config["candidate_axes"]["gate"]:
            for pool in config["candidate_axes"]["pool"]:
                try:
                    alias_rows, _ = _compose_candidate_with_watchdog(
                        values, f"{alias}__{gate}__{pool}", row_timeout_seconds, candidate_timeout_seconds
                    )
                    canonical_rows, _ = _compose_candidate_with_watchdog(
                        values, f"W2_dualscale_2s_1s__{gate}__{pool}", row_timeout_seconds, candidate_timeout_seconds
                    )
                    alias_bytes = b"".join(_canonical(row) + b"\n" for row in alias_rows)
                    canonical_bytes = b"".join(_canonical(row) + b"\n" for row in canonical_rows)
                    aliases[alias][f"{gate}__{pool}"] = {
                        "byte_identical": alias_bytes == canonical_bytes,
                        "alias_sha256": sha256_bytes(alias_bytes),
                        "canonical_sha256": sha256_bytes(canonical_bytes),
                        "status": "diagnostic_only",
                    }
                except Exception as exc:
                    aliases[alias][f"{gate}__{pool}"] = {
                        "byte_identical": None,
                        "status": "diagnostic_failed",
                        "failure_type": type(exc).__name__,
                    }

    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_COMPOSE_RECEIPT",
        "status": "A_TUNING_ALL_CANDIDATES_COMPOSED_UNLABELED",
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "rows": len(values["row_ids"]),
        "candidate_count": len(outputs),
        "candidates": outputs,
        "wake_alias_audit": aliases,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "forbidden_field_hits": [],
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(_stage(config, "compose_receipt"), _stamp_receipt(config, digest, receipt))


@_locked_stage
def seal(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    composed = _require(config, "compose_receipt", "A_TUNING_ALL_CANDIDATES_COMPOSED_UNLABELED", digest)
    values = _load_label_free_inputs(config)
    sealed: dict[str, Any] = {}
    for candidate in candidate_ids(config):
        info = composed.get("candidates", {}).get(candidate)
        if not isinstance(info, Mapping):
            _fail(f"compose 缺少 {candidate}")
        prediction = _verify_ref(info.get("prediction"), f"{candidate} prediction")
        rows = read_jsonl(prediction)
        _validate_prediction_rows(rows, candidate, values["row_ids"])
        item = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_TUNING_CANDIDATE_PREDICTION_SEAL",
            "status": "A_TUNING_CANDIDATE_PREDICTION_SEALED",
            "protocol_id": str(config.get("protocol_id", config_path.stem)),
            "protocol_sha256": digest,
            "candidate_id": candidate,
            "created_at": utc_now(),
            "prediction": {"path": str(prediction), "sha256": sha256_file(prediction), "rows": len(rows)},
            "nonempty_predictions": sum(bool(row["content"]) for row in rows),
            "dataset_a_label_access": 0,
            "formal_default_modified": False,
            "forbidden_field_hits": [],
            "protected_files": _protected(config),
            "git": git_state(),
        }
        seal_path = _seal_path(config, candidate)
        item = _write_receipt_once(seal_path, _stamp_receipt(config, digest, item))
        sealed[candidate] = {"prediction": item["prediction"], "seal": {"path": str(seal_path), "sha256": sha256_file(seal_path)}}
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_SEAL_RECEIPT",
        "status": "A_TUNING_ALL_CANDIDATES_SEALED_BEFORE_LABEL_JOIN",
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "rows": len(values["row_ids"]),
        "candidate_count": len(sealed),
        "candidates": sealed,
        "compose_receipt_sha256": sha256_file(_stage(config, "compose_receipt")),
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(_stage(config, "seal_receipt"), _stamp_receipt(config, digest, receipt))


def _normalise(value: Any) -> str:
    return "" if value is None else "".join(str(value).strip().split()).lower()


def _distance(reference: str, hypothesis: str) -> int:
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for index, ref_char in enumerate(reference, 1):
        current = [index]
        for hyp_index, hyp_char in enumerate(hypothesis, 1):
            current.append(min(previous[hyp_index] + 1, current[hyp_index - 1] + 1, previous[hyp_index - 1] + int(ref_char != hyp_char)))
        previous = current
    return previous[-1]


def _evaluate(rows: Sequence[Mapping[str, Any]], predictions: Mapping[str, str], candidate_id: str = "") -> dict[str, Any]:
    errors = refs = positives = negatives = false_accepts = 0
    details: list[dict[str, Any]] = []
    for row in rows:
        row_id = str(row.get("row_id", ""))
        content = str(predictions.get(row_id, ""))
        positive = str(row.get("class", "")) == "positive"
        if positive:
            reference = _normalise(row.get("reference_text", ""))
            edit, ref_chars, false_accept = _distance(reference, _normalise(content)), len(reference), False
            positives += 1
        else:
            edit = ref_chars = 0
            false_accept = bool(_normalise(content))
            negatives += 1
        errors += edit
        refs += ref_chars
        false_accepts += int(false_accept)
        details.append({"row_id": row_id, "cluster_id": str(row.get("cluster_id", row_id)), "positive": positive, "error_characters": edit, "reference_characters": ref_chars, "false_accept": false_accept})
    cer = errors / refs if refs else 0.0
    rr = (negatives - false_accepts) / negatives if negatives else 1.0
    quality = .5 * (1.0 - cer) + .5 * rr
    return {"candidate_id": candidate_id, "positive_rows": positives, "negative_rows": negatives, "error_characters": errors, "reference_characters": refs, "cer": cer, "negative_false_accepts": false_accepts, "negative_rejects": negatives - false_accepts, "rr": rr, "equal_weight_quality": quality, "quality_80": .8 * quality, "details": details}


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return float(ordered[low])
    fraction = position - low
    return float(ordered[low] * (1.0 - fraction) + ordered[high] * fraction)


def paired_cluster_bootstrap(rows: Sequence[Mapping[str, Any]], candidate: Mapping[str, str], baseline: Mapping[str, str], iterations: int = 2000, seed: int = 20260826, cluster_key: str = "cluster_id") -> dict[str, Any]:
    if int(iterations) <= 0:
        _fail("bootstrap iterations 必须为正")
    groups: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for row in rows:
        row_id = str(row.get("row_id", ""))
        positive = str(row.get("class", "")) == "positive"
        if positive:
            reference = _normalise(row.get("reference_text", ""))
            candidate_error = _distance(reference, _normalise(candidate.get(row_id, "")))
            baseline_error = _distance(reference, _normalise(baseline.get(row_id, "")))
            groups[str(row.get(cluster_key, row_id))].append((candidate_error, baseline_error, len(reference), 0, 0))
        else:
            candidate_fa = int(bool(_normalise(candidate.get(row_id, ""))))
            baseline_fa = int(bool(_normalise(baseline.get(row_id, ""))))
            groups[str(row.get(cluster_key, row_id))].append((0, 0, 0, 1, candidate_fa - baseline_fa))
    if not groups:
        _fail("bootstrap 没有 cluster")
    cluster_stats: list[tuple[int, int, int, int, int, int]] = []
    for key in sorted(groups):
        candidate_error = baseline_error = ref_chars = negatives = candidate_fa = baseline_fa = 0
        for ce, be, refs, negs, fa_delta in groups[key]:
            candidate_error += ce
            baseline_error += be
            ref_chars += refs
            negatives += negs
            if fa_delta >= 0:
                candidate_fa += fa_delta
            else:
                baseline_fa -= fa_delta
        cluster_stats.append((candidate_error, baseline_error, ref_chars, negatives, candidate_fa, baseline_fa))
    randomizer = random.Random(int(seed))
    cer_delta: list[float] = []
    rr_delta: list[float] = []
    quality_delta: list[float] = []
    for _ in range(int(iterations)):
        candidate_error = baseline_error = ref_chars = negatives = candidate_fa = baseline_fa = 0
        for _ in cluster_stats:
            ce, be, refs, negs, cfa, bfa = cluster_stats[randomizer.randrange(len(cluster_stats))]
            candidate_error += ce
            baseline_error += be
            ref_chars += refs
            negatives += negs
            candidate_fa += cfa
            baseline_fa += bfa
        candidate_cer = candidate_error / ref_chars if ref_chars else 0.0
        baseline_cer = baseline_error / ref_chars if ref_chars else 0.0
        candidate_rr = (negatives - candidate_fa) / negatives if negatives else 1.0
        baseline_rr = (negatives - baseline_fa) / negatives if negatives else 1.0
        candidate_quality = .5 * (1.0 - candidate_cer) + .5 * candidate_rr
        baseline_quality = .5 * (1.0 - baseline_cer) + .5 * baseline_rr
        cer_delta.append(candidate_cer - baseline_cer)
        rr_delta.append(candidate_rr - baseline_rr)
        quality_delta.append(candidate_quality - baseline_quality)

    def summary(values: Sequence[float], favorable_when_lower: bool = False) -> dict[str, Any]:
        bad_probability = sum(value >= 0 if favorable_when_lower else value <= 0 for value in values) / len(values)
        return {"estimate": float(statistics.mean(values)), "ci95": [_quantile(values, .025), _quantile(values, .975)], "bad_probability": bad_probability, "p_one_sided": bad_probability}

    return {"iterations": int(iterations), "valid_replicates": int(iterations), "seed": int(seed), "unit": cluster_key, "clusters": len(cluster_stats), "cer_delta_candidate_minus_v5": summary(cer_delta, favorable_when_lower=True), "rr_delta_candidate_minus_v5": summary(rr_delta), "quality_delta_candidate_minus_v5": summary(quality_delta)}


def _require_seals(
    config: Mapping[str, Any],
    digest: str,
    expected_row_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    receipt = _require(config, "seal_receipt", "A_TUNING_ALL_CANDIDATES_SEALED_BEFORE_LABEL_JOIN", digest)
    candidates = candidate_ids(config)
    if set(receipt.get("candidates", {})) != set(candidates):
        _fail("sealed candidate set is incomplete")
    if int(receipt.get("candidate_count", -1)) != len(candidates):
        _fail("sealed candidate count drift")
    for candidate in candidates:
        info = receipt["candidates"].get(candidate)
        if not isinstance(info, Mapping):
            _fail(f"missing sealed candidate: {candidate}")
        prediction = _verify_ref(info.get("prediction"), f"sealed {candidate} prediction")
        seal_path = _verify_ref(info.get("seal"), f"sealed {candidate} receipt")
        seal = _json(seal_path)
        _assert_receipt_context(seal, config, digest, f"sealed {candidate} receipt")
        if seal.get("status") != "A_TUNING_CANDIDATE_PREDICTION_SEALED" or seal.get("candidate_id") != candidate:
            _fail(f"sealed candidate identity drift: {candidate}")
        sealed_prediction = seal.get("prediction")
        if not isinstance(sealed_prediction, Mapping):
            _fail(f"sealed prediction reference missing: {candidate}")
        if resolve(str(sealed_prediction.get("path", ""))) != prediction:
            _fail(f"sealed prediction path drift: {candidate}")
        if str(sealed_prediction.get("sha256", "")).upper() != sha256_file(prediction):
            _fail(f"sealed prediction hash drift: {candidate}")
        rows = read_jsonl(prediction)
        if int(sealed_prediction.get("rows", -1)) != len(rows):
            _fail(f"sealed prediction row count drift: {candidate}")
        if expected_row_ids is not None:
            _validate_prediction_rows(rows, candidate, expected_row_ids)
    return receipt


def _sealed_prediction_maps(
    config: Mapping[str, Any], digest: str, expected_row_ids: Sequence[str]
) -> dict[str, dict[str, str]]:
    sealed = _require_seals(config, digest, expected_row_ids)
    result: dict[str, dict[str, str]] = {}
    for candidate in candidate_ids(config):
        prediction = _verify_ref(sealed["candidates"][candidate]["prediction"], f"sealed {candidate} prediction")
        result[candidate] = {str(row["row_id"]): str(row["content"]) for row in read_jsonl(prediction)}
    return result


def _verified_v5_map(config: Mapping[str, Any], expected_row_ids: Sequence[str] | None = None) -> dict[str, str]:
    prediction = _verify_ref(config.get("inputs", {}).get("v5_prediction"), "V5 prediction")
    rows = read_jsonl(prediction)
    if expected_row_ids is None:
        row_ids: list[str] = []
        for row in rows:
            if set(row) != {"row_id", "content"} or not isinstance(row.get("content"), str):
                _fail("V5 prediction schema drift")
            row_ids.append(str(row.get("row_id", "")))
        if len(set(row_ids)) != len(row_ids):
            _fail("V5 prediction row_id drift")
    else:
        _validate_prediction_rows(rows, "V5", expected_row_ids)
    seal_path = _verify_ref(config.get("inputs", {}).get("v5_seal"), "V5 seal")
    seal = _json(seal_path)
    sealed_prediction = seal.get("prediction")
    if not isinstance(sealed_prediction, Mapping):
        _fail("V5 seal is missing prediction reference")
    if str(sealed_prediction.get("sha256", "")).upper() != sha256_file(prediction):
        _fail("V5 sealed prediction hash drift")
    return {str(row["row_id"]): str(row["content"]) for row in rows}


def _validate_labelled_snapshot(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    expected_rows = int(config.get("inputs", {}).get("evaluation_snapshot", {}).get("rows", len(rows)))
    if len(rows) != expected_rows:
        _fail("A snapshot row count drift")
    row_ids = [str(row.get("row_id", "")) for row in rows]
    if row_ids != [f"row_{index:08d}" for index in range(len(row_ids))] or len(set(row_ids)) != len(row_ids):
        _fail("A snapshot row_id drift")
    split = config.get("split", {})
    partitions: dict[str, list[Mapping[str, Any]]] = {"dev": [], "holdout": []}
    for row in rows:
        partition = str(row.get("partition", ""))
        label = str(row.get("class", ""))
        if partition not in partitions or label not in {"positive", "negative"}:
            _fail("A snapshot partition or class drift")
        partitions[partition].append(row)
    counts: dict[str, dict[str, int]] = {}
    for name, part_rows in partitions.items():
        actual = Counter(str(row.get("class", "")) for row in part_rows)
        expected = split.get(f"{name}_counts", {})
        counts[name] = {"positive": int(actual["positive"]), "negative": int(actual["negative"]), "total": len(part_rows)}
        for key in ("positive", "negative", "total"):
            if expected and counts[name][key] != int(expected.get(key, -1)):
                _fail(f"{name} {key} count drift")
    cluster_partitions: dict[str, set[str]] = defaultdict(set)
    cluster_sizes: Counter[str] = Counter()
    for row in rows:
        cluster = str(row.get("cluster_id", row.get("row_id", "")))
        cluster_partitions[cluster].add(str(row["partition"]))
        cluster_sizes[cluster] += 1
    cross_split = sorted(cluster for cluster, values in cluster_partitions.items() if len(values) > 1)
    return {
        "partition_counts": counts,
        "cluster_audit": {
            "clusters": len(cluster_partitions),
            "cross_split_clusters": len(cross_split),
            "max_cluster_size": max(cluster_sizes.values(), default=0),
            "speaker_disjoint_proven": False,
            "speaker_disjoint_statement": "not proven speaker-disjoint; split is row-level pair-hash only",
        },
    }


def _holdout_escrow_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(config.get("outputs", {}).get("holdout_escrow", "A_TUNING_HOLDOUT_ESCROW.json"))


def _label_join_checkpoint_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(
        config.get("outputs", {}).get("label_join_checkpoint", "A_TUNING_LABEL_JOIN_CHECKPOINT.json")
    )


def _label_join_intent_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(
        config.get("outputs", {}).get("label_join_intent", "A_TUNING_LABEL_JOIN_READ_INTENT.json")
    )


def _holdout_escrow_release_path(config: Mapping[str, Any]) -> Path:
    return _root(config) / str(
        config.get("outputs", {}).get("holdout_escrow_release", "A_TUNING_HOLDOUT_ESCROW_RELEASE_RECEIPT.json")
    )


def _xor_stream(payload: bytes, key: bytes) -> bytes:
    result = bytearray()
    for offset in range(0, len(payload), 32):
        block = hashlib.sha256(key + (offset // 32).to_bytes(8, "big")).digest()
        result.extend(value ^ block[index] for index, value in enumerate(payload[offset:offset + 32]))
    return bytes(result)


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


def _dpapi_protect(payload: bytes) -> bytes:
    if os.name != "nt":
        _fail("holdout escrow requires Windows DPAPI")
    source = ctypes.create_string_buffer(payload)
    incoming = _DataBlob(len(payload), ctypes.cast(source, ctypes.POINTER(ctypes.c_byte)))
    outgoing = _DataBlob()
    try:
        success = ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(incoming), "XH202615 A tuning holdout escrow", None, None, None, 0, ctypes.byref(outgoing)
        )
        if not success:
            _fail("Windows DPAPI failed to protect holdout escrow key")
        return ctypes.string_at(outgoing.pbData, outgoing.cbData)
    finally:
        if outgoing.pbData:
            ctypes.windll.kernel32.LocalFree(outgoing.pbData)


def _dpapi_unprotect(payload: bytes) -> bytes:
    if os.name != "nt":
        _fail("holdout escrow requires Windows DPAPI")
    source = ctypes.create_string_buffer(payload)
    incoming = _DataBlob(len(payload), ctypes.cast(source, ctypes.POINTER(ctypes.c_byte)))
    outgoing = _DataBlob()
    try:
        success = ctypes.windll.crypt32.CryptUnprotectData(
            ctypes.byref(incoming), None, None, None, None, 0, ctypes.byref(outgoing)
        )
        if not success:
            _fail("Windows DPAPI failed to unprotect holdout escrow key")
        return ctypes.string_at(outgoing.pbData, outgoing.cbData)
    finally:
        if outgoing.pbData:
            ctypes.windll.kernel32.LocalFree(outgoing.pbData)


def _declared_label_snapshot(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a label-snapshot reference without consuming its contents."""

    source = config.get("inputs", {}).get("evaluation_snapshot")
    expected_sha256 = "" if not isinstance(source, Mapping) else str(source.get("sha256", ""))
    if (
        not isinstance(source, Mapping)
        or not source.get("path")
        or len(expected_sha256) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in expected_sha256)
    ):
        _fail("A evaluation snapshot requires a path and SHA256")
    path = resolve(str(source["path"]))
    if not path.is_file():
        _fail(f"missing A evaluation snapshot: {path}")
    return {"path": str(path), "sha256": str(source["sha256"]).upper()}


def _seal_label_join_intent(
    config: Mapping[str, Any], digest: str, snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    """Durably reserve the sole Dataset-A label read before opening the source."""

    path = _label_join_intent_path(config)
    if path.is_file():
        existing = _json(path)
        _assert_receipt_context(existing, config, digest, "label join read intent")
        if existing.get("status") != "A_TUNING_LABEL_READ_INTENT_SEALED":
            _fail("label join read intent status drift")
        if _canonical(existing.get("evaluation_snapshot")) != _canonical(snapshot):
            _fail("label join read intent snapshot drift")
        return existing
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_LABEL_READ_INTENT",
        "status": "A_TUNING_LABEL_READ_INTENT_SEALED",
        "created_at": utc_now(),
        "evaluation_snapshot": dict(snapshot),
        "label_content_reads": 0,
        "dataset_a_label_access": 0,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(path, _stamp_receipt(config, digest, receipt))


def _require_label_join_intent(config: Mapping[str, Any], digest: str) -> dict[str, Any]:
    path = _label_join_intent_path(config)
    if not path.is_file():
        _fail("missing label join read intent")
    receipt = _json(path)
    _assert_receipt_context(receipt, config, digest, "label join read intent")
    if receipt.get("status") != "A_TUNING_LABEL_READ_INTENT_SEALED":
        _fail("label join read intent status drift")
    if _canonical(receipt.get("evaluation_snapshot")) != _canonical(_declared_label_snapshot(config)):
        _fail("label join read intent snapshot drift")
    return receipt


def _read_labelled_snapshot_once(snapshot: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hash and parse Dataset-A labels in the same single file stream."""

    path = resolve(str(snapshot["path"]))
    digest = hashlib.sha256()
    rows: list[dict[str, Any]] = []
    try:
        with path.open("rb") as stream:
            for line_number, payload in enumerate(stream, 1):
                digest.update(payload)
                if not payload.strip():
                    continue
                value = json.loads(payload.decode("utf-8"))
                if not isinstance(value, Mapping):
                    _fail(f"A evaluation snapshot row {line_number} is not an object")
                rows.append(dict(value))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ATuningFailure("cannot read A evaluation snapshot") from exc
    actual_sha256 = digest.hexdigest().upper()
    if actual_sha256 != str(snapshot["sha256"]).upper():
        _fail("A evaluation snapshot hash drift")
    return rows, {"path": str(path), "sha256": actual_sha256, "rows": len(rows)}


def _seal_label_join_checkpoint(
    config: Mapping[str, Any],
    digest: str,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_ref: Mapping[str, Any],
    holdout_escrow: Mapping[str, Any],
    label_read_intent: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist only dev labels; holdout plaintext is exclusive to the escrow."""

    path = _label_join_checkpoint_path(config)
    if path.is_file():
        existing = _json(path)
        _assert_receipt_context(existing, config, digest, "label join checkpoint")
        if existing.get("status") != "A_TUNING_LABEL_JOIN_CHECKPOINT_SEALED":
            _fail("label join checkpoint status drift")
        if _canonical(existing.get("label_read_intent")) != _canonical(label_read_intent):
            _fail("label join checkpoint read intent drift")
        return existing
    dev_path = _verify_ref(dev_ref, "label join checkpoint dev join", require_sha256=True)
    escrow_path = _verify_ref(holdout_escrow, "label join checkpoint holdout escrow", require_sha256=True)
    plaintext = _canonical({"dev_rows": [dict(row) for row in dev_rows]})
    key = os.urandom(32)
    ciphertext = _xor_stream(plaintext, key)
    protected_key = _dpapi_protect(key)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_LABEL_JOIN_CHECKPOINT",
        "status": "A_TUNING_LABEL_JOIN_CHECKPOINT_SEALED",
        "created_at": utc_now(),
        "dev_rows": len(dev_rows),
        "dev_join": {"path": str(dev_path), "sha256": sha256_file(dev_path), "rows": len(dev_rows)},
        "holdout_escrow": {"path": str(escrow_path), "sha256": sha256_file(escrow_path)},
        "payload_sha256": sha256_bytes(plaintext),
        "ciphertext_sha256": sha256_bytes(ciphertext),
        "encryption": "random-key-xor-sha256-stream-v3",
        "key_protection": "windows-dpapi-current-user-v1",
        "protected_key_sha256": sha256_bytes(protected_key),
        "protected_key_b64": base64.b64encode(protected_key).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        "label_read_intent": dict(label_read_intent),
        "dataset_a_label_access": 1,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(path, _stamp_receipt(config, digest, receipt))


def _open_label_join_checkpoint(
    config: Mapping[str, Any], digest: str, label_read_intent: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    path = _label_join_checkpoint_path(config)
    if not path.is_file():
        _fail("missing label join checkpoint")
    receipt = _json(path)
    _assert_receipt_context(receipt, config, digest, "label join checkpoint")
    if receipt.get("status") != "A_TUNING_LABEL_JOIN_CHECKPOINT_SEALED":
        _fail("label join checkpoint status drift")
    if _canonical(receipt.get("label_read_intent")) != _canonical(label_read_intent):
        _fail("label join checkpoint read intent drift")
    try:
        protected_key = base64.b64decode(str(receipt.get("protected_key_b64", "")), validate=True)
        if str(receipt.get("key_protection", "")) != "windows-dpapi-current-user-v1" or sha256_bytes(protected_key) != str(receipt.get("protected_key_sha256", "")).upper():
            _fail("label join checkpoint key binding drift")
        key = _dpapi_unprotect(protected_key)
        if len(key) != 32:
            _fail("label join checkpoint key length drift")
        ciphertext = base64.b64decode(str(receipt.get("ciphertext_b64", "")), validate=True)
        if sha256_bytes(ciphertext) != str(receipt.get("ciphertext_sha256", "")).upper():
            _fail("label join checkpoint ciphertext integrity drift")
        plaintext = _xor_stream(ciphertext, key)
        payload = json.loads(plaintext.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ATuningFailure("label join checkpoint cannot be opened") from exc
    if not isinstance(payload, Mapping) or sha256_bytes(plaintext) != str(receipt.get("payload_sha256", "")).upper():
        _fail("label join checkpoint integrity drift")
    dev_rows = payload.get("dev_rows")
    dev_ref = receipt.get("dev_join")
    holdout_escrow = receipt.get("holdout_escrow")
    if not isinstance(dev_rows, list) or not isinstance(dev_ref, Mapping) or not isinstance(holdout_escrow, Mapping):
        _fail("label join checkpoint payload schema drift")
    dev_path = _verify_ref(dev_ref, "label join checkpoint dev join", require_sha256=True)
    escrow_path = _verify_ref(holdout_escrow, "label join checkpoint holdout escrow", require_sha256=True)
    if int(receipt.get("dev_rows", -1)) != len(dev_rows) or int(dev_ref.get("rows", -1)) != len(dev_rows):
        _fail("label join checkpoint row count drift")
    if any(str(row.get("partition", "")) != "dev" for row in dev_rows):
        _fail("label join checkpoint partition drift")
    return (
        [dict(row) for row in dev_rows],
        {"path": str(dev_path), "sha256": sha256_file(dev_path), "rows": len(dev_rows)},
        {"path": str(escrow_path), "sha256": sha256_file(escrow_path)},
    )


def _write_label_join_started(
    config: Mapping[str, Any],
    digest: str,
    checkpoint_path: Path,
    holdout_escrow: Mapping[str, Any],
    label_read_intent: Mapping[str, Any],
) -> dict[str, Any]:
    marker_path = _stage(config, "label_join_started")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_LABEL_JOIN_STARTED_RECEIPT",
        "status": "A_TUNING_LABEL_JOIN_CHECKPOINTED",
        "created_at": utc_now(),
        "checkpoint": {"path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path)},
        "holdout_escrow": dict(holdout_escrow),
        "label_read_intent": dict(label_read_intent),
        "label_content_reads": 1,
        "dataset_a_label_access": 1,
        "git": git_state(),
    }
    return _write_receipt_once(marker_path, _stamp_receipt(config, digest, receipt))


def _seal_holdout_escrow(
    config: Mapping[str, Any],
    digest: str,
    dev_ref: Mapping[str, Any],
    holdout_rows: Sequence[Mapping[str, Any]],
    source: Mapping[str, Any],
    split_audit: Mapping[str, Any],
) -> dict[str, Any]:
    # The random data key is persisted only through the current Windows user's
    # DPAPI. The release function refuses to unprotect it before dev is frozen.
    escrow_path = _holdout_escrow_path(config)
    if escrow_path.is_file():
        existing = _json(escrow_path)
        _assert_receipt_context(existing, config, digest, "holdout escrow")
        stored_dev = existing.get("dev_join")
        if existing.get("status") != "A_TUNING_HOLDOUT_ESCROW_SEALED_PENDING_DEV_FREEZE" or not isinstance(stored_dev, Mapping):
            _fail("existing holdout escrow status/binding drift")
        if str(stored_dev.get("sha256", "")).upper() != str(dev_ref.get("sha256", "")).upper():
            _fail("existing holdout escrow dev binding drift")
        return existing
    plaintext = _canonical({
        "holdout_rows": [dict(row) for row in holdout_rows],
        "source": dict(source),
        "split_audit": dict(split_audit),
    })
    key = os.urandom(32)
    ciphertext = _xor_stream(plaintext, key)
    protected_key = _dpapi_protect(key)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_HOLDOUT_ESCROW",
        "status": "A_TUNING_HOLDOUT_ESCROW_SEALED_PENDING_DEV_FREEZE",
        "created_at": utc_now(),
        "dev_join": dict(dev_ref),
        "rows": len(holdout_rows),
        "payload_sha256": sha256_bytes(plaintext),
        "ciphertext_sha256": sha256_bytes(ciphertext),
        "encryption": "random-key-xor-sha256-stream-v3",
        "key_protection": "windows-dpapi-current-user-v1",
        "protected_key_sha256": sha256_bytes(protected_key),
        "key_release": "pending_dev_selection_receipt",
        "protected_key_b64": base64.b64encode(protected_key).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        "dataset_a_label_access": 1,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(escrow_path, _stamp_receipt(config, digest, receipt))


def _release_holdout_escrow(
    config: Mapping[str, Any], digest: str, dev_receipt: Mapping[str, Any]
) -> dict[str, Any]:
    frozen_dev = _require(config, "dev_selection_receipt", "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", digest)
    dev_path = _stage(config, "dev_selection_receipt")
    dev_sha = sha256_file(dev_path)
    if _stable_receipt(frozen_dev) != _stable_receipt(dev_receipt):
        _fail("holdout key release dev receipt drift")
    escrow_path = _holdout_escrow_path(config)
    escrow = _json(escrow_path)
    _assert_receipt_context(escrow, config, digest, "holdout escrow")
    if escrow.get("status") != "A_TUNING_HOLDOUT_ESCROW_SEALED_PENDING_DEV_FREEZE":
        _fail("holdout escrow status drift")
    stored_dev = escrow.get("dev_join")
    frozen_dev_join = frozen_dev.get("joined_dev")
    if not isinstance(stored_dev, Mapping) or not isinstance(frozen_dev_join, Mapping):
        _fail("holdout escrow dev join binding missing")
    if str(stored_dev.get("sha256", "")).upper() != str(frozen_dev_join.get("sha256", "")).upper():
        _fail("holdout escrow dev join binding drift")
    try:
        protected_key = base64.b64decode(str(escrow.get("protected_key_b64", "")), validate=True)
    except ValueError as exc:
        raise ATuningFailure("holdout escrow protected key is invalid") from exc
    if str(escrow.get("key_protection", "")) != "windows-dpapi-current-user-v1" or sha256_bytes(protected_key) != str(escrow.get("protected_key_sha256", "")).upper():
        _fail("holdout escrow protected key binding drift")
    if len(_dpapi_unprotect(protected_key)) != 32:
        _fail("holdout escrow protected key length drift")
    release_path = _holdout_escrow_release_path(config)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_HOLDOUT_ESCROW_RELEASE_RECEIPT",
        "status": "A_TUNING_HOLDOUT_ESCROW_KEY_RELEASED_AFTER_DEV_FREEZE",
        "created_at": utc_now(),
        "escrow": {"path": str(escrow_path), "sha256": sha256_file(escrow_path)},
        "dev_selection_receipt": {"path": str(dev_path), "sha256": dev_sha},
        "key_protection": "windows-dpapi-current-user-v1",
        "protected_key_sha256": sha256_bytes(protected_key),
        "dataset_a_label_access": 1,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(release_path, _stamp_receipt(config, digest, receipt))


def _open_holdout_escrow(config: Mapping[str, Any], digest: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frozen_dev = _require(config, "dev_selection_receipt", "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", digest)
    dev_path = _stage(config, "dev_selection_receipt")
    dev_sha = sha256_file(dev_path)
    path = _holdout_escrow_path(config)
    if not path.is_file():
        _fail("missing holdout escrow")
    receipt = _json(path)
    _assert_receipt_context(receipt, config, digest, "holdout escrow")
    if receipt.get("status") != "A_TUNING_HOLDOUT_ESCROW_SEALED_PENDING_DEV_FREEZE":
        _fail("holdout escrow status drift")
    stored_dev = receipt.get("dev_join")
    frozen_dev_join = frozen_dev.get("joined_dev")
    if not isinstance(stored_dev, Mapping) or not isinstance(frozen_dev_join, Mapping):
        _fail("holdout escrow dev binding missing")
    if str(stored_dev.get("sha256", "")).upper() != str(frozen_dev_join.get("sha256", "")).upper():
        _fail("holdout escrow dev binding drift")

    release_path = _holdout_escrow_release_path(config)
    if not release_path.is_file():
        _fail("holdout escrow key has not been released after dev freeze")
    release = _json(release_path)
    _assert_receipt_context(release, config, digest, "holdout escrow release")
    if release.get("status") != "A_TUNING_HOLDOUT_ESCROW_KEY_RELEASED_AFTER_DEV_FREEZE":
        _fail("holdout escrow release status drift")
    released_escrow = _verify_ref(release.get("escrow"), "holdout escrow release escrow")
    released_dev = _verify_ref(release.get("dev_selection_receipt"), "holdout escrow release dev receipt")
    if released_escrow != path or released_dev != dev_path or sha256_file(released_dev) != dev_sha:
        _fail("holdout escrow release binding drift")
    try:
        protected_key = base64.b64decode(str(receipt.get("protected_key_b64", "")), validate=True)
        if str(release.get("key_protection", "")) != "windows-dpapi-current-user-v1" or sha256_bytes(protected_key) != str(release.get("protected_key_sha256", "")).upper():
            _fail("holdout escrow release protected key binding drift")
        key = _dpapi_unprotect(protected_key)
        if len(key) != 32:
            _fail("holdout escrow protected key length drift")
        ciphertext = base64.b64decode(str(receipt.get("ciphertext_b64", "")), validate=True)
        if sha256_bytes(ciphertext) != str(receipt.get("ciphertext_sha256", "")).upper():
            _fail("holdout escrow ciphertext integrity drift")
        plaintext = _xor_stream(ciphertext, key)
        payload = json.loads(plaintext.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ATuningFailure("holdout escrow cannot be opened") from exc
    if not isinstance(payload, Mapping) or sha256_bytes(plaintext) != str(receipt.get("payload_sha256", "")).upper():
        _fail("holdout escrow integrity drift")
    rows = payload.get("holdout_rows")
    source = payload.get("source")
    split_audit = payload.get("split_audit")
    if not isinstance(rows, list) or not isinstance(source, Mapping) or not isinstance(split_audit, Mapping):
        _fail("holdout escrow payload schema drift")
    if int(receipt.get("rows", -1)) != len(rows):
        _fail("holdout escrow row count drift")
    return [dict(row) for row in rows], {"source": dict(source), "split_audit": dict(split_audit), "escrow": dict(receipt)}


def _prepare_dev_join(
    config: Mapping[str, Any], digest: str
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]] | None, dict[str, Any] | None, dict[str, Any] | None]:
    receipt_path = _stage(config, "label_join_receipt")
    dev_path = _out(config, "joined_dev")
    escrow_path = _holdout_escrow_path(config)
    marker_path = _stage(config, "label_join_started")
    checkpoint_path = _label_join_checkpoint_path(config)
    intent_path = _label_join_intent_path(config)
    stale_without_checkpoint = (
        receipt_path,
        dev_path,
        escrow_path,
        _holdout_escrow_release_path(config),
        marker_path,
        intent_path,
    )

    # Once the encrypted checkpoint exists, every following interruption resumes
    # from it and therefore never reopens the Dataset-A snapshot.
    if checkpoint_path.is_file():
        label_read_intent = _require_label_join_intent(config, digest)
        dev_rows, checkpoint_dev_ref, checkpoint_escrow_ref = _open_label_join_checkpoint(
            config, digest, label_read_intent
        )
        if dev_path.is_file():
            stored_dev_rows = read_jsonl(dev_path)
            if stored_dev_rows != dev_rows:
                _fail("resumed dev join checkpoint drift")
            dev_ref = {"path": str(dev_path), "sha256": sha256_file(dev_path), "rows": len(stored_dev_rows)}
        else:
            dev_ref = {"path": str(dev_path), "sha256": _write_jsonl_once(dev_path, dev_rows), "rows": len(dev_rows)}
        if _canonical(dev_ref) != _canonical(checkpoint_dev_ref):
            _fail("resumed dev join checkpoint reference drift")
        escrow_path = _holdout_escrow_path(config)
        if escrow_path != _verify_ref(checkpoint_escrow_ref, "resumed holdout escrow", require_sha256=True):
            _fail("resumed holdout escrow path drift")
        marker = _write_label_join_started(
            config, digest, checkpoint_path, checkpoint_escrow_ref, label_read_intent
        )
        checkpoint_ref = marker.get("checkpoint")
        if not isinstance(checkpoint_ref, Mapping) or _verify_ref(checkpoint_ref, "label join marker checkpoint") != checkpoint_path:
            _fail("label join marker checkpoint drift")
        return dev_rows, dev_ref, None, None, None
    if any(item.is_file() for item in stale_without_checkpoint):
        if intent_path.is_file():
            try:
                _write_no_go(
                    config,
                    digest,
                    "LABEL_READ_INTENT_WITHOUT_CHECKPOINT",
                    {"pass": False, "reason": "label_read_intent_without_checkpoint"},
                )
            except ATuningFailure:
                pass
        _fail("incomplete label transaction lacks a sealed checkpoint; refusing to reread Dataset-A labels")

    _require_seals(config, digest)
    snapshot = _declared_label_snapshot(config)
    # The durable intent closes the crash window before the sole source stream
    # begins. An intent without a checkpoint is deliberately non-retryable.
    label_read_intent = _seal_label_join_intent(config, digest, snapshot)
    try:
        source_rows, source_ref = _read_labelled_snapshot_once(snapshot)
        split_audit = _validate_labelled_snapshot(source_rows, config)
        row_ids = [str(row["row_id"]) for row in source_rows]
        predictions = _sealed_prediction_maps(config, digest, row_ids)
        joined_rows = [
            {
                "row_id": str(row["row_id"]),
                "sample_id": str(row.get("sample_id", "")),
                "class": str(row["class"]),
                "cluster_id": str(row.get("cluster_id", row["row_id"])),
                "partition": str(row["partition"]),
                "reference_text": str(row.get("reference_text", "")),
                "predictions": {
                    candidate: predictions[candidate][str(row["row_id"])]
                    for candidate in candidate_ids(config)
                },
            }
            for row in source_rows
        ]
        dev_rows = [row for row in joined_rows if row["partition"] == "dev"]
        holdout_rows = [row for row in joined_rows if row["partition"] == "holdout"]
    except Exception as exc:
        if not checkpoint_path.is_file():
            try:
                _write_no_go(
                    config,
                    digest,
                    "LABEL_READ_TRANSACTION_FAILED",
                    {"pass": False, "reason": type(exc).__name__},
                )
            except ATuningFailure:
                pass
        raise
    dev_ref = {"path": str(dev_path), "sha256": _write_jsonl_once(dev_path, dev_rows), "rows": len(dev_rows)}
    escrow = _seal_holdout_escrow(config, digest, dev_ref, holdout_rows, source_ref, split_audit)
    escrow_ref = {"path": str(_holdout_escrow_path(config)), "sha256": sha256_file(_holdout_escrow_path(config))}
    if _canonical(escrow_ref) != _canonical({"path": str(_holdout_escrow_path(config)), "sha256": sha256_file(_holdout_escrow_path(config))}):
        _fail("holdout escrow reference drift")
    _seal_label_join_checkpoint(config, digest, dev_rows, dev_ref, escrow_ref, label_read_intent)
    _write_label_join_started(config, digest, checkpoint_path, escrow_ref, label_read_intent)
    return dev_rows, dev_ref, None, None, None


def _finalize_label_join_after_dev(
    config: Mapping[str, Any], digest: str, dev_receipt: Mapping[str, Any], dev_ref: Mapping[str, Any]
) -> dict[str, Any]:
    receipt_path = _stage(config, "label_join_receipt")
    if receipt_path.is_file():
        receipt = _json(receipt_path)
        _assert_receipt_context(receipt, config, digest, "label join")
        return receipt
    frozen_dev = _require(config, "dev_selection_receipt", "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", digest)
    if _stable_receipt(frozen_dev) != _stable_receipt(dev_receipt):
        _fail("label join dev receipt drift")
    label_read_intent = _require_label_join_intent(config, digest)
    intent_path = _label_join_intent_path(config)
    checkpoint = _json(_label_join_checkpoint_path(config))
    _assert_receipt_context(checkpoint, config, digest, "label join checkpoint")
    if _canonical(checkpoint.get("label_read_intent")) != _canonical(label_read_intent):
        _fail("label join checkpoint read intent drift")
    holdout_rows, escrow = _open_holdout_escrow(config, digest)
    holdout_path = _out(config, "joined_holdout")
    holdout_ref = {"path": str(holdout_path), "sha256": _write_jsonl_once(holdout_path, holdout_rows), "rows": len(holdout_rows)}
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_LABEL_JOIN_RECEIPT",
        "status": "A_TUNING_LABEL_JOIN_COMPLETE_ONCE",
        "created_at": utc_now(),
        "source": escrow["source"],
        "joined_dev": dict(dev_ref),
        "joined_holdout": holdout_ref,
        "label_read_intent": {"path": str(intent_path), "sha256": sha256_file(intent_path)},
        "label_join_checkpoint": {"path": str(_label_join_checkpoint_path(config)), "sha256": sha256_file(_label_join_checkpoint_path(config))},
        "holdout_escrow": {"path": str(_holdout_escrow_path(config)), "sha256": sha256_file(_holdout_escrow_path(config))},
        "holdout_escrow_release": {"path": str(_holdout_escrow_release_path(config)), "sha256": sha256_file(_holdout_escrow_release_path(config))},
        "dev_selection_receipt_sha256": sha256_file(_stage(config, "dev_selection_receipt")),
        "label_content_reads": 1,
        "dev_content_reads": 1,
        "holdout_content_reads": 0,
        "holdout_materialized_after_dev_freeze": True,
        "split_audit": escrow["split_audit"],
        "dataset_a_label_access": 1,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(receipt_path, _stamp_receipt(config, digest, receipt))


def _read_joined(config: Mapping[str, Any], digest: str, split: str) -> list[dict[str, Any]]:
    joined_path = _stage(config, "label_join_receipt")
    if not joined_path.is_file():
        _fail("label join must be finalized after dev freeze")
    joined = _json(joined_path)
    _assert_receipt_context(joined, config, digest, "label join")
    if split not in {"dev", "holdout"}:
        _fail("unknown joined split")
    ref = joined["joined_dev"] if split == "dev" else joined["joined_holdout"]
    rows = read_jsonl(_verify_ref(ref, f"joined {split}"))
    if any(str(row.get("partition", "")) != split for row in rows):
        _fail(f"joined {split} partition drift")
    return rows


def select_dev_candidate(results: Mapping[str, Mapping[str, Any]], rr_floor: float = .90) -> str | None:
    eligible: list[tuple[str, Mapping[str, Any]]] = []
    for candidate, result in results.items():
        if bool(result.get("technical_failure")):
            continue
        metric = result.get("metric", {})
        try:
            cer, rr = float(metric.get("cer", math.inf)), float(metric.get("rr", 0.0))
        except (TypeError, ValueError):
            continue
        if rr >= float(rr_floor) and math.isfinite(cer):
            eligible.append((str(candidate), result))
    if not eligible:
        return None
    return min(eligible, key=lambda item: (
        float(item[1]["metric"].get("cer", math.inf)),
        -float(item[1]["metric"].get("equal_weight_quality", -math.inf)),
        -float(item[1]["metric"].get("rr", -math.inf)),
        int(item[1]["metric"].get("negative_false_accepts", math.inf)),
        float(item[1].get("runtime_seconds", math.inf)),
        item[0],
    ))[0]


@_locked_stage
def select_dev(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    dev_receipt_path = _stage(config, "dev_selection_receipt")
    if dev_receipt_path.is_file():
        existing = _require(config, "dev_selection_receipt", "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", digest)
        joined_path = _stage(config, "label_join_receipt")
        if joined_path.is_file():
            joined = _require(config, "label_join_receipt", "A_TUNING_LABEL_JOIN_COMPLETE_ONCE", digest)
            if str(joined.get("dev_selection_receipt_sha256", "")).upper() != sha256_file(dev_receipt_path):
                _fail("existing dev selection is not bound to finalized label join")
        else:
            dev_ref = existing.get("joined_dev")
            if not isinstance(dev_ref, Mapping):
                _fail("existing dev selection 缺少 joined_dev")
            _release_holdout_escrow(config, digest, existing)
            _finalize_label_join_after_dev(config, digest, existing, dev_ref)
        return existing
    _require_seals(config, digest)
    dev_rows, dev_ref, holdout_rows, source_ref, split_audit = _prepare_dev_join(config, digest)
    if holdout_rows is not None and source_ref is not None and split_audit is not None:
        _seal_holdout_escrow(config, digest, dev_ref, holdout_rows, source_ref, split_audit)
    v5_map = _verified_v5_map(config)
    composed = _require(config, "compose_receipt", "A_TUNING_ALL_CANDIDATES_COMPOSED_UNLABELED", digest)
    results: dict[str, Any] = {"V5": {"metric": _evaluate(dev_rows, v5_map, "V5"), "runtime_seconds": 0.0, "technical_failure": False}}
    for candidate in candidate_ids(config):
        prediction = {str(row["row_id"]): str(row.get("predictions", {}).get(candidate, "")) for row in dev_rows}
        stats = composed["candidates"][candidate].get("unlabeled_statistics", {})
        results[candidate] = {
            "metric": _evaluate(dev_rows, prediction, candidate),
            "runtime_seconds": float(stats.get("runtime_seconds", 0.0)),
            "technical_failure": bool(stats.get("technical_failure", False)),
        }
    # V5 是固定基线，只报告、不参加本轮 32 个候选的开发集择优。
    candidate_results = {candidate: results[candidate] for candidate in candidate_ids(config)}
    winner = select_dev_candidate(candidate_results, float(config.get("selection", {}).get("rr_floor", .90)))
    bootstrap = None
    if winner:
        prediction = {str(row["row_id"]): str(row.get("predictions", {}).get(winner, "")) for row in dev_rows}
        bootstrap = paired_cluster_bootstrap(dev_rows, prediction, v5_map, int(config.get("bootstrap", {}).get("replicates", 2000)), int(config.get("bootstrap", {}).get("seed", 20260826)), str(config.get("bootstrap", {}).get("unit", "cluster_id")))
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_DEV_SELECTION_RECEIPT",
        "status": "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION",
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "candidate_count": len(candidate_ids(config)),
        "results": results,
        "winner": winner,
        "winner_bootstrap": bootstrap,
        "label_read_intent": {
            "path": str(_label_join_intent_path(config)),
            "sha256": sha256_file(_label_join_intent_path(config)),
        },
        "label_join_started_receipt_sha256": sha256_file(_stage(config, "label_join_started")),
        "label_join_checkpoint": {"path": str(_label_join_checkpoint_path(config)), "sha256": sha256_file(_label_join_checkpoint_path(config))},
        "joined_dev": dev_ref,
        "holdout_escrow": {"path": str(_holdout_escrow_path(config)), "sha256": sha256_file(_holdout_escrow_path(config)), "key_release": "pending_dev_selection_receipt"},
        "holdout_read": False,
        "dataset_a_label_access": 1,
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    result = _write_receipt_once(_stage(config, "dev_selection_receipt"), _stamp_receipt(config, digest, receipt))
    _release_holdout_escrow(config, digest, result)
    _finalize_label_join_after_dev(config, digest, result, dev_ref)
    return result


def promotion_gate(baseline: Mapping[str, Any], candidate: Mapping[str, Any], bootstrap: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    holdout = config.get("holdout", {})
    cer_improvement = float(baseline.get("cer", 1.0)) - float(candidate.get("cer", 1.0))
    added_fa = int(candidate.get("negative_false_accepts", 0)) - int(baseline.get("negative_false_accepts", 0))
    recovered = int(baseline.get("error_characters", 0)) - int(candidate.get("error_characters", 0))
    # The economics requirement only constrains *new* false accepts.  It is
    # vacuously satisfied when none were added; CER and quality gates still apply.
    ratio = float("inf") if added_fa <= 0 else recovered / added_fa
    cer = bootstrap.get("cer_delta_candidate_minus_v5", {})
    cer_ci = list(cer.get("ci95", [float("-inf"), float("inf")]))
    cer_bad_probability = float(cer.get("bad_probability", 1.0))
    quality = bootstrap.get("quality_delta_candidate_minus_v5", {})
    ci = list(quality.get("ci95", [float("-inf"), float("inf")]))
    bad_probability = float(quality.get("bad_probability", 1.0))
    economics_estimable = "reference_characters" in baseline and "reference_characters" in candidate
    economics_pass = ratio >= float(holdout.get("chars_recovered_per_added_false_accept_min", 40.14)) if economics_estimable else True
    checks = {
        "cer_improvement": cer_improvement >= float(holdout.get("cer_absolute_improvement_min", .03)),
        "cer_ci_upper": bool(cer_ci) and float(cer_ci[-1]) <= 0.0,
        "cer_bad_probability": cer_bad_probability <= float(holdout.get("quality_bad_probability_max", .05)),
        "rr_floor": float(candidate.get("rr", 0.0)) >= float(holdout.get("rr_floor", .90)),
        "quality_ci_lower": bool(ci) and float(ci[0]) >= float(holdout.get("quality_ci_lower_min", 0.0)),
        "quality_bad_probability": bad_probability <= float(holdout.get("quality_bad_probability_max", .05)),
        "false_accept_economics": economics_pass,
        "technical_failure": not bool(candidate.get("technical_failure")),
    }
    return {"pass": all(checks.values()), "checks": checks, "cer_absolute_improvement": cer_improvement, "cer_ci95": cer_ci, "cer_bad_probability": cer_bad_probability, "rr": float(candidate.get("rr", 0.0)), "quality_ci95": ci, "quality_bad_probability": bad_probability, "added_false_accepts": added_fa, "recovered_error_characters": recovered, "chars_recovered_per_added_false_accept": ratio, "economics_estimable": economics_estimable}


def _write_no_go(config: Mapping[str, Any], digest: str, reason: str, gate: Mapping[str, Any], holdout: Mapping[str, Any] | None = None) -> dict[str, Any]:
    receipt = {"schema_version": 1, "artifact_type": "XH202615_A_TUNING_NO_GO_RECEIPT", "status": "A_TUNING_NO_GO_V5_RETAINED", "protocol_id": str(config.get("protocol_id", "A-TUNING")), "protocol_sha256": digest, "created_at": utc_now(), "reason": reason, "promotion_gate": dict(gate), "holdout_receipt_sha256": sha256_file(_stage(config, "holdout_receipt")) if holdout is not None else None, "formal_default_modified": False, "default_profile": "v5_post_block", "next_route": "保持 V5，另行注册外部 B-clean 验证协议", "protected_files": _protected(config), "git": git_state()}
    return _write_receipt_once(_stage(config, "no_go_receipt"), _stamp_receipt(config, digest, receipt))


@_locked_stage
def confirm_holdout(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    dev = _require(config, "dev_selection_receipt", "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", digest)
    _require_seals(config, digest)
    joined = _require(config, "label_join_receipt", "A_TUNING_LABEL_JOIN_COMPLETE_ONCE", digest)
    dev_sha = sha256_file(_stage(config, "dev_selection_receipt"))
    if str(joined.get("dev_selection_receipt_sha256", "")).upper() != dev_sha:
        _fail("holdout label join is not bound to the frozen dev receipt")
    if not bool(joined.get("holdout_materialized_after_dev_freeze")) or int(joined.get("holdout_content_reads", -1)) != 0:
        _fail("holdout was not delayed until after dev freeze")
    if _verify_ref(joined.get("holdout_escrow_release"), "holdout escrow release") != _holdout_escrow_release_path(config):
        _fail("holdout escrow release path drift")
    winner = dev.get("winner")
    if not winner:
        return _write_no_go(config, digest, "NO_DEV_WINNER", {"pass": False, "reason": "no dev winner"})
    holdout_rows = _read_joined(config, digest, "holdout")
    v5_map = _verified_v5_map(config, [str(row["row_id"]) for row in holdout_rows])
    candidate_map = {str(row["row_id"]): str(row.get("predictions", {}).get(winner, "")) for row in holdout_rows}
    baseline_metric = _evaluate(holdout_rows, v5_map, "V5")
    candidate_metric = _evaluate(holdout_rows, candidate_map, str(winner))
    bootstrap = paired_cluster_bootstrap(holdout_rows, candidate_map, v5_map, int(config.get("bootstrap", {}).get("replicates", 2000)), int(config.get("bootstrap", {}).get("seed", 20260826)), str(config.get("bootstrap", {}).get("unit", "cluster_id")))
    candidate_metric["technical_failure"] = bool(dev.get("results", {}).get(winner, {}).get("technical_failure", False))
    gate = promotion_gate(baseline_metric, candidate_metric, bootstrap, config)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_A_TUNING_HOLDOUT_CONFIRMATION_RECEIPT", "status": "A_TUNING_HOLDOUT_CONFIRMED", "protocol_id": str(config.get("protocol_id", config_path.stem)), "protocol_sha256": digest, "created_at": utc_now(), "winner": winner, "baseline_v5": baseline_metric, "candidate": candidate_metric, "paired_cluster_bootstrap": bootstrap, "promotion_gate": gate, "dev_selection_receipt_sha256": sha256_file(_stage(config, "dev_selection_receipt")), "holdout_read": True, "dataset_a_label_access": 1, "formal_default_modified": False, "protected_files": _protected(config), "git": git_state()}
    result = _write_receipt_once(_stage(config, "holdout_receipt"), _stamp_receipt(config, digest, receipt))
    if not gate.get("pass"):
        _write_no_go(config, digest, "HOLDOUT_GATE_FAILED", gate, result)
    return result


@_locked_stage
def verify(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    values = _load_label_free_inputs(config)
    sealed = _require_seals(config, digest, values["row_ids"])
    dev = _require(config, "dev_selection_receipt", "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", digest)
    joined = _require(config, "label_join_receipt", "A_TUNING_LABEL_JOIN_COMPLETE_ONCE", digest)
    join_path = _stage(config, "label_join_receipt")
    dev_sha = sha256_file(_stage(config, "dev_selection_receipt"))
    if int(joined.get("label_content_reads", -1)) != 1 or str(joined.get("dev_selection_receipt_sha256", "")).upper() != dev_sha:
        _fail("verify 发现 label join 或 dev freeze 证据漂移")
    label_read_intent = _require_label_join_intent(config, digest)
    intent_path = _label_join_intent_path(config)
    intent_sha256 = sha256_file(intent_path)
    intent_ref = {"path": str(intent_path), "sha256": intent_sha256}
    if _canonical(joined.get("label_read_intent")) != _canonical(intent_ref):
        _fail("verify label join/intention binding drift")
    if _canonical(dev.get("label_read_intent")) != _canonical(intent_ref):
        _fail("verify dev/intention binding drift")
    checkpoint_path = _verify_ref(joined.get("label_join_checkpoint"), "label join checkpoint", require_sha256=True)
    if checkpoint_path != _label_join_checkpoint_path(config):
        _fail("verify label join checkpoint path drift")
    checkpoint = _json(checkpoint_path)
    _assert_receipt_context(checkpoint, config, digest, "label join checkpoint")
    if checkpoint.get("status") != "A_TUNING_LABEL_JOIN_CHECKPOINT_SEALED":
        _fail("verify label join checkpoint status drift")
    if _canonical(checkpoint.get("label_read_intent")) != _canonical(label_read_intent):
        _fail("verify checkpoint/intention binding drift")
    if _verify_ref(dev.get("label_join_checkpoint"), "dev label join checkpoint", require_sha256=True) != checkpoint_path:
        _fail("verify dev/checkpoint binding drift")
    marker = _json(_stage(config, "label_join_started"))
    _assert_receipt_context(marker, config, digest, "label join marker")
    if marker.get("status") != "A_TUNING_LABEL_JOIN_CHECKPOINTED" or _verify_ref(marker.get("checkpoint"), "label join marker checkpoint", require_sha256=True) != checkpoint_path:
        _fail("verify label join marker/checkpoint drift")
    if _canonical(marker.get("label_read_intent")) != _canonical(label_read_intent):
        _fail("verify marker/intention binding drift")

    holdout_path = _stage(config, "holdout_receipt")
    no_go_path = _stage(config, "no_go_receipt")
    holdout: dict[str, Any] | None = None
    no_go: dict[str, Any] | None = None
    if holdout_path.is_file():
        holdout = _require(config, "holdout_receipt", "A_TUNING_HOLDOUT_CONFIRMED", digest)
    elif no_go_path.is_file():
        no_go = _require(config, "no_go_receipt", "A_TUNING_NO_GO_V5_RETAINED", digest)
    else:
        _fail("verify 前必须完成 holdout confirmation 或 NO_GO receipt")

    checked: dict[str, Any] = {}
    for candidate in candidate_ids(config):
        info = sealed["candidates"][candidate]
        prediction = _verify_ref(info["prediction"], f"verify {candidate} prediction")
        rows = read_jsonl(prediction)
        _validate_prediction_rows(rows, candidate, values["row_ids"])
        seal_path = _verify_ref(info["seal"], f"verify {candidate} seal")
        checked[candidate] = {"prediction_sha256": sha256_file(prediction), "seal_sha256": sha256_file(seal_path), "rows": len(rows), "nonempty_predictions": sum(bool(row["content"]) for row in rows)}
    matrix_rows: list[dict[str, Any]] = []

    def add_metric(
        split: str,
        candidate: str,
        metric: Mapping[str, Any],
        decision: str,
        runtime_seconds: Any = "",
        technical_failure: Any = "",
        timestamp: Any = "",
        commit: Any = "",
    ) -> None:
        matrix_rows.append({
            "timestamp": timestamp,
            "commit": commit,
            "seed": config.get("bootstrap", {}).get("seed", ""),
            "split": split,
            "candidate": candidate,
            "feature": "R2G1_short_window_text_pool",
            "threshold": "frozen_trace",
            "model_hash": "existing_caches",
            "cer": metric.get("cer", ""),
            "rr": metric.get("rr", ""),
            "equal_weight_quality": metric.get("equal_weight_quality", ""),
            "error_characters": metric.get("error_characters", ""),
            "negative_false_accepts": metric.get("negative_false_accepts", ""),
            "bootstrap": config.get("bootstrap", {}).get("replicates", ""),
            "runtime_seconds": runtime_seconds,
            "vram_mb": "",
            "rss_mb": "",
            "technical_failure": technical_failure,
            "decision": decision,
        })

    dev_commit = dev.get("git", {}).get("commit", "") if isinstance(dev.get("git"), Mapping) else ""
    for candidate, result in dev.get("results", {}).items():
        metric = result.get("metric", {})
        add_metric(
            "dev",
            str(candidate),
            metric if isinstance(metric, Mapping) else {},
            "winner" if candidate == dev.get("winner") else "baseline" if candidate == "V5" else "diagnostic",
            result.get("runtime_seconds", "") if isinstance(result, Mapping) else "",
            result.get("technical_failure", "") if isinstance(result, Mapping) else "",
            dev.get("created_at", ""),
            dev_commit,
        )
    if holdout is not None:
        holdout_commit = holdout.get("git", {}).get("commit", "") if isinstance(holdout.get("git"), Mapping) else ""
        add_metric("holdout", "V5", holdout.get("baseline_v5", {}), "baseline", timestamp=holdout.get("created_at", ""), commit=holdout_commit)
        add_metric(
            "holdout",
            str(holdout.get("winner", "")),
            holdout.get("candidate", {}),
            "confirmed_winner" if bool(holdout.get("promotion_gate", {}).get("pass")) else "no_go_winner",
            technical_failure=holdout.get("candidate", {}).get("technical_failure", "") if isinstance(holdout.get("candidate"), Mapping) else "",
            timestamp=holdout.get("created_at", ""),
            commit=holdout_commit,
        )
    fields = ["timestamp", "commit", "seed", "split", "candidate", "feature", "threshold", "model_hash", "cer", "rr", "equal_weight_quality", "error_characters", "negative_false_accepts", "bootstrap", "runtime_seconds", "vram_mb", "rss_mb", "technical_failure", "decision"]
    matrix_path = _out(config, "experiment_matrix")
    matrix_sha = _write_csv_once(matrix_path, matrix_rows, fields)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_A_TUNING_VERIFY_RECEIPT", "status": "A_TUNING_CHAIN_VERIFIED", "protocol_id": str(config.get("protocol_id", config_path.stem)), "protocol_sha256": digest, "created_at": utc_now(), "candidate_count": len(checked), "candidates": checked, "label_join_receipt_sha256": sha256_file(join_path), "holdout_status": holdout.get("status") if holdout is not None else no_go.get("status") if no_go is not None else "MISSING", "holdout_receipt_sha256": sha256_file(holdout_path) if holdout is not None else None, "no_go_receipt_sha256": sha256_file(no_go_path) if no_go is not None else None, "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(matrix_rows)}, "protected_files": _protected(config), "dataset_a_label_access": 1, "formal_default_modified": False, "git": git_state()}
    return _write_receipt_once(_stage(config, "verify_receipt"), _stamp_receipt(config, digest, receipt))


def _same_reference(actual: Any, expected: Any, label: str) -> Path:
    if not isinstance(actual, Mapping) or not isinstance(expected, Mapping):
        _fail(f"{label} reference 缺失")
    actual_path = _verify_ref(actual, label, require_sha256=True)
    expected_path = _verify_ref(expected, f"expected {label}", require_sha256=True)
    if actual_path != expected_path:
        _fail(f"{label} path drift")
    if str(actual.get("sha256", "")).upper() != str(expected.get("sha256", "")).upper():
        _fail(f"{label} hash declaration drift")
    return actual_path


def _finite_measurement(value: Any, label: str, *, positive: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ATuningFailure(f"batch=1 raw measurement 非法: {label}") from exc
    if not math.isfinite(number) or (positive and number <= 0) or (not positive and number < 0):
        _fail(f"batch=1 raw measurement 数值范围错误: {label}")
    return number


def _assert_measurement_close(actual: Any, expected: float, label: str) -> None:
    number = _finite_measurement(actual, label)
    if not math.isclose(number, expected, rel_tol=1e-8, abs_tol=1e-8):
        _fail(f"batch=1 raw measurement 汇总漂移: {label}")


def _batch1_resource_gate(config: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """Require preregistered batch=1 limits before a smoke can unlock promotion."""

    limits = config.get("batch1_resource_limits")
    required = {
        "rtf": "rtf_max",
        "p50_seconds": "p50_seconds_max",
        "p95_seconds": "p95_seconds_max",
        "peak_vram_mb": "peak_vram_mb_max",
        "peak_rss_mb": "peak_rss_mb_max",
    }
    if not isinstance(limits, Mapping):
        return {
            "pass": False,
            "reason": "batch1_resource_limits_not_preregistered",
            "checks": {field: False for field in required},
            "limits": {},
        }
    checks: dict[str, bool] = {}
    normalized_limits: dict[str, float] = {}
    for field, limit_key in required.items():
        try:
            limit = float(limits[limit_key])
        except (KeyError, TypeError, ValueError):
            checks[field] = False
            continue
        if not math.isfinite(limit) or limit <= 0:
            checks[field] = False
            continue
        normalized_limits[limit_key] = limit
        checks[field] = _finite_measurement(summary.get(field), field) <= limit
    return {
        "pass": len(checks) == len(required) and all(checks.values()),
        "reason": "passed" if len(checks) == len(required) and all(checks.values()) else "batch1_resource_limit_failed_or_missing",
        "checks": checks,
        "limits": normalized_limits,
    }


def _runtime_adapter_manifest(config: Mapping[str, Any], winner: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Open the protocol-pinned authority for an isolated batch=1 runtime."""

    registration = config.get("promotion_runtime_adapter")
    if not isinstance(registration, Mapping):
        _fail("未注册可运行的隔离 runtime adapter，拒绝 batch=1 实测")
    manifest_path = _verify_ref(
        registration.get("manifest"), "runtime adapter manifest", require_sha256=True
    )
    manifest_ref = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    manifest = _json(manifest_path)
    if not isinstance(manifest, Mapping) or _forbidden_hits(manifest, config.get("forbidden_trace_keys", FORBIDDEN)):
        _fail("runtime adapter manifest schema/label isolation drift")
    if (
        manifest.get("artifact_type") != "XH202615_A_TUNING_RUNTIME_ADAPTER"
        or manifest.get("status") != "A_TUNING_RUNTIME_ADAPTER_FROZEN"
        or not str(manifest.get("adapter_id", ""))
    ):
        _fail("runtime adapter manifest artifact/status drift")
    supported = manifest.get("supported_candidates")
    if not isinstance(supported, list) or winner not in {str(value) for value in supported}:
        _fail("runtime adapter 不支持 holdout winner")
    if manifest.get("fallback_profile") != "v5_post_block" or manifest.get("offline") is not True:
        _fail("runtime adapter fallback/offline contract drift")
    expected_io_contract = {
        "input_fields": ["id", "wake_audio", "wake_text", "command_audio"],
        "row_input_placeholder": "{row_input}",
        "row_output_placeholder": "{row_output}",
        "row_output_fields": ["row_id", "content"],
    }
    if _canonical(manifest.get("io_contract")) != _canonical(expected_io_contract):
        _fail("runtime adapter I/O contract drift")
    launcher = manifest.get("launcher")
    runtime = manifest.get("runtime_module")
    runtime_config = manifest.get("runtime_config")
    python_info = manifest.get("python")
    for value, label in (
        (launcher, "runtime adapter launcher"),
        (runtime, "runtime adapter module"),
        (runtime_config, "runtime adapter config"),
        (python_info, "runtime adapter python"),
    ):
        _verify_ref(value, label, require_sha256=True)
    if not isinstance(python_info, Mapping) or not str(python_info.get("version", "")):
        _fail("runtime adapter Python version missing")

    from src.a_tuning_batch1_measure import _expected_argv_binding, _normalized_model_artifacts

    models = _normalized_model_artifacts(manifest.get("model_artifacts"), "runtime adapter model artifacts")
    template = manifest.get("authorized_argv_template")
    if not isinstance(template, list) or not template or any(not isinstance(value, str) or not value for value in template):
        _fail("runtime adapter authorized argv template missing")
    measurement = manifest.get("measurement")
    if not isinstance(measurement, Mapping) or int(measurement.get("batch_size", 0)) != 1:
        _fail("runtime adapter must register batch_size=1")
    device = measurement.get("device")
    if (
        not isinstance(device, Mapping)
        or str(device.get("kind", "")) != "cuda"
        or not all(str(device.get(key, "")) for key in ("name", "driver", "cuda_visible_devices", "device_order"))
        or str(device.get("device_order")) != "PCI_BUS_ID"
    ):
        _fail("runtime adapter CUDA device contract drift")
    try:
        gpu_index = int(device.get("gpu_index"))
        row_timeout_seconds = float(measurement.get("row_timeout_seconds"))
        model_load_seconds = float(measurement.get("model_load_seconds", 0.0))
        if gpu_index < 0 or str(device.get("cuda_visible_devices")) != str(gpu_index):
            raise ValueError
        if not math.isfinite(row_timeout_seconds) or row_timeout_seconds <= 0:
            raise ValueError
        if not math.isfinite(model_load_seconds) or model_load_seconds < 0:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ATuningFailure("runtime adapter measurement settings drift") from exc

    authority_execution = {
        "adapter": dict(launcher),
        "entrypoint": dict(runtime),
        "runtime_config": dict(runtime_config),
        "python": dict(python_info),
        "model_artifacts": models,
        "command_argv_template": list(template),
        "io_contract": expected_io_contract,
    }
    expected_binding = _expected_argv_binding(authority_execution)
    if _canonical(manifest.get("authorized_argv_binding")) != _canonical(expected_binding):
        _fail("runtime adapter authorized argv binding drift")
    return {
        "adapter_id": str(manifest["adapter_id"]),
        "manifest": manifest_ref,
        "supported_candidates": sorted(map(str, supported)),
        "fallback_profile": "v5_post_block",
        "offline": True,
        "launcher": dict(launcher),
        "runtime_module": dict(runtime),
        "runtime_config": dict(runtime_config),
        "python": dict(python_info),
        "model_artifacts": models,
        "command_argv_template": list(template),
        "argv_binding": expected_binding,
        "io_contract": expected_io_contract,
        "device": dict(device),
        "gpu_index": gpu_index,
        "row_timeout_seconds": row_timeout_seconds,
        "model_load_seconds": model_load_seconds,
    }, manifest_ref


def _registered_batch1_input_manifest(
    config: Mapping[str, Any], expected_row_ids: Sequence[str]
) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    registered = config.get("inputs", {}).get("batch1_input_manifest")
    if not isinstance(registered, Mapping):
        _fail("batch=1 input manifest 必须在协议 inputs 中预注册")
    manifest_path = _verify_ref(registered, "registered batch=1 input manifest", require_sha256=True)
    rows = read_jsonl(manifest_path)
    if not rows or _forbidden_hits(rows, config.get("forbidden_trace_keys", FORBIDDEN)):
        _fail("batch=1 input manifest is empty or contains label fields")
    row_ids = [str(row.get("row_id", "")) for row in rows]
    if row_ids != list(map(str, expected_row_ids)) or len(set(row_ids)) != len(row_ids):
        _fail("batch=1 input manifest 行序/覆盖漂移")
    if "rows" in registered and int(registered["rows"]) != len(rows):
        _fail("registered batch=1 input manifest row count drift")
    from src.a_tuning_batch1_measure import OFFICIAL_ROW_INPUT_FIELDS, _manifest_runtime_input, _verified_command_audio_seconds

    required = {
        "row_id",
        "id",
        "wake_audio",
        "wake_text",
        "command_audio",
        "wake_audio_sha256",
        "wake_text_sha256",
        "command_audio_sha256",
        "audio_seconds",
    }
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping) or not required.issubset(row):
            _fail("batch=1 input manifest 缺少四类输入身份字段")
        runtime_input = _manifest_runtime_input(row, manifest_path)
        if tuple(runtime_input) != OFFICIAL_ROW_INPUT_FIELDS:
            _fail("batch=1 runtime input contract drift")
        normalized = dict(row)
        normalized["audio_seconds"] = _verified_command_audio_seconds(row, manifest_path)
        normalized_rows.append(normalized)
    return (
        {"path": str(manifest_path), "sha256": sha256_file(manifest_path), "rows": len(rows)},
        manifest_path,
        normalized_rows,
    )


def _request_matches_runtime_adapter(
    request: Mapping[str, Any], adapter: Mapping[str, Any], manifest_ref: Mapping[str, str]
) -> None:
    candidate = request.get("candidate")
    if not isinstance(candidate, Mapping) or str(candidate.get("candidate_id", "")) not in set(adapter["supported_candidates"]):
        _fail("batch=1 request candidate is not authorized by runtime adapter")
    if _canonical(request.get("runtime_adapter_manifest")) != _canonical(dict(manifest_ref)):
        _fail("batch=1 request runtime adapter manifest drift")
    execution = request.get("execution")
    if not isinstance(execution, Mapping) or int(execution.get("batch_size", 0)) != 1:
        _fail("batch=1 request batch_size drift")
    _same_reference(execution.get("adapter"), adapter.get("launcher"), "batch=1 request adapter authority")
    _same_reference(execution.get("entrypoint"), adapter.get("runtime_module"), "batch=1 request entrypoint authority")
    _same_reference(execution.get("runtime_config"), adapter.get("runtime_config"), "batch=1 request config authority")
    _same_reference(execution.get("python"), adapter.get("python"), "batch=1 request Python authority")
    if str(execution.get("python", {}).get("version", "")) != str(adapter.get("python", {}).get("version", "")):
        _fail("batch=1 request Python version authority drift")
    if (
        _canonical(execution.get("model_artifacts")) != _canonical(adapter.get("model_artifacts"))
        or _canonical(execution.get("command_argv_template")) != _canonical(adapter.get("command_argv_template"))
        or _canonical(execution.get("argv_binding")) != _canonical(adapter.get("argv_binding"))
        or _canonical(execution.get("io_contract")) != _canonical(adapter.get("io_contract"))
        or _canonical(execution.get("device")) != _canonical(adapter.get("device"))
    ):
        _fail("batch=1 request adapter authority drift")
    try:
        if int(execution.get("gpu_index")) != int(adapter.get("gpu_index")):
            raise ValueError
        if not math.isclose(float(execution.get("row_timeout_seconds")), float(adapter.get("row_timeout_seconds")), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError
        if not math.isclose(float(execution.get("model_load_seconds", 0.0)), float(adapter.get("model_load_seconds", 0.0)), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ATuningFailure("batch=1 request execution settings authority drift") from exc
    git = execution.get("git")
    if not isinstance(git, Mapping) or not str(git.get("commit", "")) or not isinstance(git.get("dirty"), bool) or len(str(git.get("diff_sha256", ""))) != 64:
        _fail("batch=1 request git identity missing")


def _authorized_batch1_request(
    config: Mapping[str, Any], digest: str
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], dict[str, Any]]:
    from src.a_tuning_batch1_measure import REQUEST_AUTHORIZATION_STATUS

    authorization = _require(config, "batch1_request_authorization", REQUEST_AUTHORIZATION_STATUS, digest)
    authorization_path = _batch1_request_authorization_path(config)
    authorization_ref = {"path": str(authorization_path), "sha256": sha256_file(authorization_path)}
    request_ref = authorization.get("measurement_request")
    request_path = _verify_ref(request_ref, "batch=1 frozen measurement request", require_sha256=True)
    if request_path != _batch1_measurement_request_path(config):
        _fail("batch=1 frozen measurement request is outside the protocol output root")
    normalized_ref = {"path": str(request_path), "sha256": sha256_file(request_path)}
    if _canonical(request_ref) != _canonical(normalized_ref):
        _fail("batch=1 frozen measurement request reference drift")
    request = _json(request_path)
    if not isinstance(request, Mapping):
        _fail("batch=1 frozen measurement request must be a JSON object")
    if _forbidden_hits(request, config.get("forbidden_trace_keys", FORBIDDEN)):
        _fail("batch=1 frozen measurement request contains label fields")
    if (
        request.get("artifact_type") != "XH202615_A_TUNING_BATCH1_MEASUREMENT_REQUEST"
        or request.get("status") != "BATCH1_MEASUREMENT_REQUEST_FROZEN"
        or str(request.get("protocol_id", "")) != str(config.get("protocol_id", ""))
        or str(request.get("protocol_sha256", "")).upper() != str(digest).upper()
    ):
        _fail("batch=1 frozen measurement request protocol/status drift")
    candidate = request.get("candidate")
    candidate_id = "" if not isinstance(candidate, Mapping) else str(candidate.get("candidate_id", ""))
    if not candidate_id:
        _fail("batch=1 frozen measurement request candidate missing")
    adapter, adapter_manifest_ref = _runtime_adapter_manifest(config, candidate_id)
    _request_matches_runtime_adapter(request, adapter, adapter_manifest_ref)
    if (
        str(authorization.get("candidate_id", "")) != candidate_id
        or _canonical(authorization.get("runtime_adapter_manifest")) != _canonical(adapter_manifest_ref)
        or _canonical(authorization.get("runtime_adapter_binding")) != _canonical(adapter.get("argv_binding"))
    ):
        _fail("batch=1 request authorization receipt drift")
    return dict(request), normalized_ref, authorization_ref, adapter


def _open_batch1_measurement_request(
    raw: Mapping[str, Any], config: Mapping[str, Any], digest: str
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], dict[str, Any]]:
    request, request_ref, authorization_ref, adapter = _authorized_batch1_request(config, digest)
    if _canonical(raw.get("measurement_request")) != _canonical(request_ref):
        _fail("batch=1 raw measurement request reference drift")
    if _canonical(raw.get("request_authorization")) != _canonical(authorization_ref):
        _fail("batch=1 raw measurement request authorization reference drift")
    return request, request_ref, authorization_ref, adapter


@_locked_stage
def freeze_batch1_request(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Materialize the only batch=1 request accepted by the measurement runner."""

    from src.a_tuning_batch1_measure import REQUEST_AUTHORIZATION_ARTIFACT_TYPE, REQUEST_AUTHORIZATION_STATUS

    config, config_path, digest = _load_config(path)
    holdout = _require(config, "holdout_receipt", "A_TUNING_HOLDOUT_CONFIRMED", digest)
    if not bool(holdout.get("promotion_gate", {}).get("pass")):
        _fail("holdout 安全门未通过，禁止冻结 batch=1 request")
    _require(config, "verify_receipt", "A_TUNING_CHAIN_VERIFIED", digest)
    winner = str(holdout.get("winner", ""))
    sealed = _require_seals(config, digest)
    sealed_winner = sealed.get("candidates", {}).get(winner)
    if not winner or not isinstance(sealed_winner, Mapping):
        _fail("batch=1 request 缺少已封存 holdout winner")
    prediction_path = _verify_ref(sealed_winner.get("prediction"), "batch=1 winner prediction", require_sha256=True)
    prediction_rows = read_jsonl(prediction_path)
    row_ids = [str(row.get("row_id", "")) for row in prediction_rows]
    _validate_prediction_rows(prediction_rows, winner, row_ids)
    manifest_ref, _, _ = _registered_batch1_input_manifest(config, row_ids)
    adapter, adapter_manifest_ref = _runtime_adapter_manifest(config, winner)
    execution = {
        "batch_size": 1,
        "adapter": dict(adapter["launcher"]),
        "entrypoint": dict(adapter["runtime_module"]),
        "runtime_config": dict(adapter["runtime_config"]),
        "python": dict(adapter["python"]),
        "model_artifacts": [dict(model) for model in adapter["model_artifacts"]],
        "device": dict(adapter["device"]),
        "gpu_index": int(adapter["gpu_index"]),
        "row_timeout_seconds": float(adapter["row_timeout_seconds"]),
        "model_load_seconds": float(adapter["model_load_seconds"]),
        "git": git_state(),
        "command_argv_template": list(adapter["command_argv_template"]),
        "argv_binding": dict(adapter["argv_binding"]),
        "io_contract": dict(adapter["io_contract"]),
    }
    request = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_BATCH1_MEASUREMENT_REQUEST",
        "status": "BATCH1_MEASUREMENT_REQUEST_FROZEN",
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "candidate": {
            "candidate_id": winner,
            "prediction_seal": dict(sealed_winner["seal"]),
            "sealed_prediction": dict(sealed_winner["prediction"]),
        },
        "input_manifest": manifest_ref,
        "runtime_adapter_manifest": adapter_manifest_ref,
        "execution": execution,
    }
    _request_matches_runtime_adapter(request, adapter, adapter_manifest_ref)
    request_path = _batch1_measurement_request_path(config)
    request_sha = write_json_new(request_path, request)
    request_ref = {"path": str(request_path), "sha256": request_sha}
    authorization = {
        "schema_version": 1,
        "artifact_type": REQUEST_AUTHORIZATION_ARTIFACT_TYPE,
        "status": REQUEST_AUTHORIZATION_STATUS,
        "protocol_id": str(config.get("protocol_id", config_path.stem)),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "measurement_request": request_ref,
        "candidate_id": winner,
        "runtime_adapter_manifest": adapter_manifest_ref,
        "runtime_adapter_binding": dict(adapter["argv_binding"]),
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(
        _batch1_request_authorization_path(config), _stamp_receipt(config, digest, authorization)
    )


def _verify_batch1_transaction(
    raw: Mapping[str, Any],
    raw_path: Path,
    request_ref: Mapping[str, str],
    authorization_ref: Mapping[str, str],
    candidate_id: str,
    manifest_path: Path,
    manifest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind the public raw JSON to the committed atomic measurement bundle."""

    from src.a_tuning_batch1_measure import TRANSACTION_ARTIFACT_TYPE, TRANSACTION_STATUS

    transaction = raw.get("transaction")
    if not isinstance(transaction, Mapping) or transaction.get("status") != TRANSACTION_STATUS:
        _fail("batch=1 raw measurement transaction status drift")
    directory = resolve(str(transaction.get("directory", "")))
    commit_path = resolve(str(transaction.get("commit_path", "")))
    if not directory.is_dir() or commit_path != directory / "transaction_commit.json" or not commit_path.is_file():
        _fail("batch=1 raw measurement transaction path drift")
    committed_raw = directory / "raw_measurement.json"
    if not committed_raw.is_file() or raw_path.read_bytes() != committed_raw.read_bytes():
        _fail("batch=1 raw measurement is not byte-identical to committed transaction")
    commit = _json(commit_path)
    if (
        not isinstance(commit, Mapping)
        or commit.get("artifact_type") != TRANSACTION_ARTIFACT_TYPE
        or commit.get("status") != TRANSACTION_STATUS
    ):
        _fail("batch=1 measurement transaction is not committed")
    if _canonical(commit.get("measurement_request")) != _canonical(dict(request_ref)):
        _fail("batch=1 transaction/request binding drift")
    if _canonical(commit.get("request_authorization")) != _canonical(dict(authorization_ref)):
        _fail("batch=1 transaction/request authorization binding drift")
    if str(commit.get("candidate_id", "")) != candidate_id:
        _fail("batch=1 transaction candidate drift")
    expected_manifest = {"path": str(manifest_path), "sha256": sha256_file(manifest_path), "rows": len(manifest_rows)}
    if _canonical(commit.get("input_manifest")) != _canonical(expected_manifest):
        _fail("batch=1 transaction input manifest drift")
    expected_paths = {
        "runtime_output": directory / "runtime_output.jsonl",
        "process_log": directory / "process_log.jsonl",
        "raw_measurement": committed_raw,
    }
    for key, expected_path in expected_paths.items():
        actual_path = _verify_ref(commit.get(key), f"batch=1 transaction {key}", require_sha256=True)
        if actual_path != expected_path:
            _fail(f"batch=1 transaction {key} path drift")
    candidate = raw.get("candidate")
    execution = raw.get("execution")
    if not isinstance(candidate, Mapping) or not isinstance(execution, Mapping):
        _fail("batch=1 transaction raw payload schema drift")
    if _canonical(raw.get("request_authorization")) != _canonical(dict(authorization_ref)):
        _fail("batch=1 transaction raw request authorization drift")
    if _canonical(candidate.get("runtime_output")) != _canonical(commit.get("runtime_output")):
        _fail("batch=1 transaction runtime output drift")
    if _canonical(execution.get("process_log")) != _canonical(commit.get("process_log")):
        _fail("batch=1 transaction process log drift")
    return {
        "directory": str(directory),
        "commit": {"path": str(commit_path), "sha256": sha256_file(commit_path)},
        "status": TRANSACTION_STATUS,
    }


def _validate_batch1_raw_measurement(
    config: Mapping[str, Any],
    digest: str,
    raw_measurement: str | Path,
    expected_measurement_request: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    raw_path = resolve(raw_measurement)
    if not raw_path.is_file():
        _fail("batch=1 raw measurement 不存在")
    raw = _json(raw_path)
    if not isinstance(raw, Mapping):
        _fail("batch=1 raw measurement 必须是 JSON 对象")
    if _forbidden_hits(raw, config.get("forbidden_trace_keys", FORBIDDEN)):
        _fail("batch=1 raw measurement 出现标签字段")
    if raw.get("artifact_type") != "XH202615_A_TUNING_BATCH1_RAW_MEASUREMENT":
        _fail("batch=1 raw measurement artifact_type 漂移")
    if raw.get("status") != "BATCH1_RAW_MEASUREMENT_COMPLETE":
        _fail("batch=1 raw measurement 状态错误")
    if str(raw.get("protocol_id", "")) != str(config.get("protocol_id", "")) or str(raw.get("protocol_sha256", "")).upper() != str(digest).upper():
        _fail("batch=1 raw measurement 协议绑定漂移")
    request, request_ref, authorization_ref, runtime_adapter = _open_batch1_measurement_request(raw, config, digest)
    if expected_measurement_request is not None and _canonical(request_ref) != _canonical(dict(expected_measurement_request)):
        _fail("batch=1 raw measurement/request binding drift")

    holdout = _require(config, "holdout_receipt", "A_TUNING_HOLDOUT_CONFIRMED", digest)
    winner = str(holdout.get("winner", ""))
    if not winner or not bool(holdout.get("promotion_gate", {}).get("pass")):
        _fail("batch=1 raw measurement 没有可 smoke 的 holdout 胜者")
    sealed = _require_seals(config, digest)
    sealed_winner = sealed.get("candidates", {}).get(winner)
    if not isinstance(sealed_winner, Mapping):
        _fail("batch=1 raw measurement 胜者 seal 缺失")

    candidate = raw.get("candidate")
    if not isinstance(candidate, Mapping) or str(candidate.get("candidate_id", "")) != winner:
        _fail("batch=1 raw measurement 候选 ID 漂移")
    request_candidate = request.get("candidate")
    if not isinstance(request_candidate, Mapping) or str(request_candidate.get("candidate_id", "")) != winner:
        _fail("batch=1 frozen request 候选 ID 漂移")
    _same_reference(candidate.get("prediction_seal"), sealed_winner.get("seal"), "batch=1 prediction seal")
    sealed_prediction_path = _same_reference(candidate.get("sealed_prediction"), sealed_winner.get("prediction"), "batch=1 sealed prediction")
    _same_reference(candidate.get("prediction_seal"), request_candidate.get("prediction_seal"), "batch=1 request prediction seal")
    _same_reference(candidate.get("sealed_prediction"), request_candidate.get("sealed_prediction"), "batch=1 request sealed prediction")
    sealed_rows = read_jsonl(sealed_prediction_path)
    sealed_row_ids = [str(row.get("row_id", "")) for row in sealed_rows]
    _validate_prediction_rows(sealed_rows, winner, sealed_row_ids)
    runtime_output = _verify_ref(candidate.get("runtime_output"), "batch=1 runtime output", require_sha256=True)
    if runtime_output.read_bytes() != sealed_prediction_path.read_bytes():
        _fail("batch=1 runtime output 与 sealed prediction 不一致")
    runtime_rows = read_jsonl(runtime_output)
    _validate_prediction_rows(runtime_rows, winner, sealed_row_ids)

    manifest = raw.get("input_manifest")
    if not isinstance(manifest, Mapping):
        _fail("batch=1 raw measurement 缺少 input_manifest")
    manifest_path = _verify_ref(manifest, "batch=1 input manifest", require_sha256=True)
    registered_manifest_ref, registered_manifest_path, registered_manifest_rows = _registered_batch1_input_manifest(
        config, sealed_row_ids
    )
    if (
        manifest_path != registered_manifest_path
        or str(manifest.get("sha256", "")).upper() != str(registered_manifest_ref["sha256"]).upper()
        or int(manifest.get("rows", -1)) != int(registered_manifest_ref["rows"])
    ):
        _fail("batch=1 input manifest 未绑定预注册输入")
    _same_reference(manifest, request.get("input_manifest"), "batch=1 request input manifest")
    manifest_rows = read_jsonl(manifest_path)
    if _forbidden_hits(manifest_rows, config.get("forbidden_trace_keys", FORBIDDEN)):
        _fail("batch=1 input manifest 出现标签字段")
    manifest_row_ids = [str(row.get("row_id", "")) for row in manifest_rows]
    if manifest_row_ids != sealed_row_ids or len(set(manifest_row_ids)) != len(manifest_row_ids):
        _fail("batch=1 input manifest 行序/覆盖漂移")
    if int(manifest.get("rows", -1)) != len(manifest_rows):
        _fail("batch=1 input manifest 行数漂移")
    if str(manifest.get("row_ids_sha256", "")).upper() != sha256_bytes(_canonical(manifest_row_ids)):
        _fail("batch=1 input manifest row_ids hash 漂移")
    from src.a_tuning_batch1_measure import OFFICIAL_ROW_INPUT_FIELDS, _manifest_runtime_input, _verified_command_audio_seconds

    manifest_required = {
        "row_id",
        "id",
        "wake_audio",
        "wake_text",
        "command_audio",
        "wake_audio_sha256",
        "wake_text_sha256",
        "command_audio_sha256",
        "audio_seconds",
    }
    for row in manifest_rows:
        if not isinstance(row, Mapping) or not manifest_required.issubset(row):
            _fail("batch=1 input manifest 缺少四类输入身份字段")
        for field in ("wake_audio_sha256", "wake_text_sha256", "command_audio_sha256"):
            value = str(row.get(field, ""))
            if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
                _fail(f"batch=1 input manifest {field} 非法")
        _finite_measurement(row.get("audio_seconds"), "input_manifest.audio_seconds", positive=True)
        runtime_input = _manifest_runtime_input(row, manifest_path)
        if tuple(runtime_input) != OFFICIAL_ROW_INPUT_FIELDS:
            _fail("batch=1 runtime input contract drift")
        _verified_command_audio_seconds(row, manifest_path)

    execution = raw.get("execution")
    if not isinstance(execution, Mapping):
        _fail("batch=1 raw measurement 缺少 execution")
    if int(execution.get("batch_size", 0)) != 1:
        _fail("batch=1 raw measurement batch_size 必须为 1")
    if str(execution.get("timing_scope", "")) not in {
        "post_model_load_end_to_end_per_row_cuda_synchronized",
        "end_to_end_process_per_row_including_model_load",
    }:
        _fail("batch=1 raw measurement timing_scope 漂移")
    if str(execution.get("measurement_mode", "")) != "subprocess_per_row_observed":
        _fail("batch=1 raw measurement measurement_mode 漂移")
    request_execution = request.get("execution")
    if not isinstance(request_execution, Mapping):
        _fail("batch=1 frozen measurement request execution 缺失")
    measurement_runner = _verify_ref(execution.get("measurement_runner"), "batch=1 measurement runner", require_sha256=True)
    if measurement_runner != BATCH1_MEASUREMENT_RUNNER_PATH or sha256_file(measurement_runner) != sha256_file(BATCH1_MEASUREMENT_RUNNER_PATH):
        _fail("batch=1 measurement runner is not the frozen executor")
    _same_reference(execution.get("adapter"), request_execution.get("adapter"), "batch=1 adapter")
    _same_reference(execution.get("entrypoint"), request_execution.get("entrypoint"), "batch=1 entrypoint")
    _same_reference(execution.get("runtime_config"), request_execution.get("runtime_config"), "batch=1 runtime config")
    python_info = execution.get("python")
    if not isinstance(python_info, Mapping) or not str(python_info.get("version", "")):
        _fail("batch=1 raw measurement Python 身份缺失")
    request_python = request_execution.get("python")
    _same_reference(python_info, request_python, "batch=1 python")
    if not isinstance(request_python, Mapping) or str(python_info.get("version", "")) != str(request_python.get("version", "")):
        _fail("batch=1 Python version drift")
    argv = execution.get("command_argv")
    if not isinstance(argv, list) or not argv or any(not isinstance(value, str) or not value for value in argv):
        _fail("batch=1 raw measurement command argv 非法")
    if _canonical(argv) != _canonical(request_execution.get("command_argv_template")):
        _fail("batch=1 raw measurement command argv/request drift")
    from src.a_tuning_batch1_measure import _expected_argv_binding

    expected_argv_binding = _expected_argv_binding(request_execution)
    if (
        _canonical(request_execution.get("argv_binding")) != _canonical(expected_argv_binding)
        or _canonical(execution.get("argv_binding")) != _canonical(expected_argv_binding)
        or _canonical(execution.get("io_contract")) != _canonical(request_execution.get("io_contract"))
    ):
        _fail("batch=1 raw measurement adapter/argv binding drift")
    device = execution.get("device")
    if (
        not isinstance(device, Mapping)
        or str(device.get("kind", "")) != "cuda"
        or not all(str(device.get(key, "")) for key in ("name", "driver", "cuda_visible_devices", "device_order"))
        or str(device.get("device_order")) != "PCI_BUS_ID"
    ):
        _fail("batch=1 raw measurement CUDA 设备身份缺失")
    model_load_seconds = _finite_measurement(execution.get("model_load_seconds"), "model_load_seconds")
    if not math.isclose(
        model_load_seconds,
        _finite_measurement(request_execution.get("model_load_seconds"), "request.model_load_seconds"),
        rel_tol=1e-8,
        abs_tol=1e-8,
    ):
        _fail("batch=1 raw measurement model_load/request drift")
    execution_git = execution.get("git")
    if not isinstance(execution_git, Mapping) or not str(execution_git.get("commit", "")) or not isinstance(execution_git.get("dirty"), bool) or len(str(execution_git.get("diff_sha256", ""))) != 64:
        _fail("batch=1 raw measurement git 身份缺失")
    if _canonical(execution_git) != _canonical(request_execution.get("git")):
        _fail("batch=1 raw measurement git/request drift")
    models = execution.get("model_artifacts")
    if not isinstance(models, list) or not models:
        _fail("batch=1 raw measurement model_artifacts 缺失")
    roles: set[str] = set()
    for model in models:
        if not isinstance(model, Mapping) or not str(model.get("role", "")):
            _fail("batch=1 raw measurement model role 缺失")
        role = str(model["role"])
        if role in roles:
            _fail("batch=1 raw measurement model role 重复")
        roles.add(role)
        _verify_ref(model, f"batch=1 model {role}", require_sha256=True)
    if _canonical(models) != _canonical(request_execution.get("model_artifacts")):
        _fail("batch=1 raw measurement model/request drift")
    if _canonical(device) != _canonical(request_execution.get("device")):
        _fail("batch=1 raw measurement device/request drift")
    if _canonical(device) != _canonical(runtime_adapter.get("device")):
        _fail("batch=1 raw measurement device/runtime adapter drift")
    observed_device = execution.get("observed_device")
    if not isinstance(observed_device, Mapping) or execution.get("device_probe_failure") is not None:
        _fail("batch=1 raw measurement CUDA device probe failed")
    if _canonical(observed_device) != _canonical(device):
        _fail("batch=1 raw measurement CUDA observed device drift")

    process_log = execution.get("process_log")
    if not isinstance(process_log, Mapping):
        _fail("batch=1 raw measurement 缺少 process_log")
    process_log_path = _verify_ref(process_log, "batch=1 process log", require_sha256=True)
    transaction_ref = _verify_batch1_transaction(
        raw, raw_path, request_ref, authorization_ref, winner, manifest_path, manifest_rows
    )

    records = raw.get("records")
    if not isinstance(records, list) or len(records) != len(sealed_row_ids):
        _fail("batch=1 raw measurement 逐条记录数量漂移")
    wall_seconds: list[float] = []
    audio_total = wall_total = 0.0
    peak_vram = peak_rss = 0.0
    fallback_rows = 0
    verified_audio_by_id = {
        str(row["row_id"]): float(row["audio_seconds"]) for row in registered_manifest_rows
    }
    for row_id, record in zip(sealed_row_ids, records):
        if not isinstance(record, Mapping) or str(record.get("row_id", "")) != row_id:
            _fail("batch=1 raw measurement 逐条 row_id 漂移")
        if str(record.get("status", "")) != "ok" or bool(record.get("technical_failure", True)):
            _fail("batch=1 raw measurement 存在技术失败")
        audio = _finite_measurement(record.get("audio_seconds"), "audio_seconds", positive=True)
        if not math.isclose(audio, verified_audio_by_id[row_id], rel_tol=1e-8, abs_tol=1e-8):
            _fail("batch=1 raw measurement audio_seconds is not verified WAV duration")
        wall = _finite_measurement(record.get("wall_seconds"), "wall_seconds")
        rtf = _finite_measurement(record.get("rtf"), "rtf")
        if not math.isclose(rtf, wall / audio, rel_tol=1e-8, abs_tol=1e-8):
            _fail("batch=1 raw measurement 逐条 RTF 漂移")
        vram = _finite_measurement(record.get("peak_vram_mb"), "peak_vram_mb", positive=True)
        rss = _finite_measurement(record.get("peak_rss_mb"), "peak_rss_mb", positive=True)
        if str(record.get("gpu_attribution", "")) != "pid_tree":
            _fail("batch=1 raw measurement GPU 显存未按 PID 树归因")
        observed_pids = record.get("gpu_observed_pids")
        attributed_pids = record.get("gpu_attributed_pids")
        if (
            not isinstance(observed_pids, list)
            or not isinstance(attributed_pids, list)
            or not observed_pids
            or not attributed_pids
            or any(not isinstance(value, int) or value <= 0 for value in observed_pids + attributed_pids)
        ):
            _fail("batch=1 raw measurement GPU PID 归因证据缺失")
        orphaned_children = record.get("orphaned_child_pids")
        if (
            not isinstance(orphaned_children, list)
            or any(not isinstance(value, int) or value <= 0 for value in orphaned_children)
            or orphaned_children
        ):
            _fail("batch=1 raw measurement launcher 遗留子进程")
        if record.get("fallback_reason") is not None and not isinstance(record.get("fallback_reason"), str):
            _fail("batch=1 raw measurement fallback_reason 非法")
        fallback_rows += int(bool(record.get("fallback_reason")))
        audio_total += audio
        wall_total += wall
        wall_seconds.append(wall)
        peak_vram = max(peak_vram, vram)
        peak_rss = max(peak_rss, rss)

    process_rows = read_jsonl(process_log_path)
    if len(process_rows) != len(sealed_row_ids):
        _fail("batch=1 process log 行数漂移")
    for row_id, measurement, process_row in zip(sealed_row_ids, records, process_rows):
        if not isinstance(process_row, Mapping) or set(process_row) != {"row_id", "exit_code", "wall_seconds", "output_sha256"}:
            _fail("batch=1 process log schema 漂移")
        if str(process_row.get("row_id", "")) != row_id or int(process_row.get("exit_code", -1)) != 0:
            _fail("batch=1 process log row/exit drift")
        _assert_measurement_close(process_row.get("wall_seconds"), _finite_measurement(measurement.get("wall_seconds"), "wall_seconds"), "process_log.wall_seconds")
        output_sha = str(process_row.get("output_sha256", ""))
        if len(output_sha) != 64 or any(char not in "0123456789abcdefABCDEF" for char in output_sha):
            _fail("batch=1 process log output hash 非法")

    summary = raw.get("summary")
    if not isinstance(summary, Mapping):
        _fail("batch=1 raw measurement 缺少 summary")
    expected_summary = {
        "timed_rows": len(records),
        "technical_failures": 0,
        "fallback_rows": fallback_rows,
        "total_audio_seconds": audio_total,
        "total_wall_seconds": wall_total,
        "rtf": wall_total / audio_total,
        "p50_seconds": _quantile(wall_seconds, .50),
        "p95_seconds": _quantile(wall_seconds, .95),
        "peak_vram_mb": peak_vram,
        "peak_rss_mb": peak_rss,
    }
    for field in ("timed_rows", "technical_failures", "fallback_rows"):
        if int(summary.get(field, -1)) != int(expected_summary[field]):
            _fail(f"batch=1 raw measurement 汇总漂移: {field}")
    for field in SMOKE_METRIC_FIELDS + ("total_audio_seconds", "total_wall_seconds"):
        _assert_measurement_close(summary.get(field), float(expected_summary[field]), field)
    if float(summary.get("p95_seconds", 0.0)) < float(summary.get("p50_seconds", 0.0)):
        _fail("batch=1 raw measurement P95 小于 P50")

    return {
        "raw_measurement": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
        "measurement_request": dict(request_ref),
        "request_authorization": dict(authorization_ref),
        "runtime_adapter": {
            "adapter_id": str(runtime_adapter["adapter_id"]),
            "manifest": dict(runtime_adapter["manifest"]),
            "argv_binding": dict(runtime_adapter["argv_binding"]),
        },
        "transaction": transaction_ref,
        "candidate": {
            "candidate_id": winner,
            "prediction_seal": dict(sealed_winner["seal"]),
            "sealed_prediction": dict(sealed_winner["prediction"]),
            "runtime_output": {"path": str(runtime_output), "sha256": sha256_file(runtime_output), "rows": len(runtime_rows)},
        },
        "summary": expected_summary,
        "execution": {
            "adapter": dict(execution["adapter"]),
            "entrypoint": dict(execution["entrypoint"]),
            "measurement_runner": dict(execution["measurement_runner"]),
            "runtime_config": dict(execution["runtime_config"]),
            "python": dict(python_info),
            "command_argv": list(argv),
            "argv_binding": dict(expected_argv_binding),
            "io_contract": dict(execution["io_contract"]),
            "model_artifacts": [dict(model) for model in models],
            "device": dict(device),
            "model_load_seconds": float(execution["model_load_seconds"]),
            "git": dict(execution_git),
            "process_log": {"path": str(process_log_path), "sha256": sha256_file(process_log_path), "rows": len(process_rows)},
        },
    }


@_locked_stage
def measure_batch1(
    path: str | Path = DEFAULT_CONFIG,
    raw_output: str | Path | None = None,
) -> dict[str, Any]:
    """Run the frozen subprocess measurement driver before accepting a raw artifact."""

    config, _, digest = _load_config(path)
    holdout = _require(config, "holdout_receipt", "A_TUNING_HOLDOUT_CONFIRMED", digest)
    if not bool(holdout.get("promotion_gate", {}).get("pass")):
        _fail("holdout 安全门未通过，禁止 batch=1 实测")
    _require(config, "verify_receipt", "A_TUNING_CHAIN_VERIFIED", digest)
    if raw_output is None:
        _fail("batch=1 实测需要 raw output")
    _, request_ref, authorization_ref, _ = _authorized_batch1_request(config, digest)
    from src.a_tuning_batch1_measure import measure

    raw = measure(request_ref["path"], raw_output, authorization_ref["path"])
    validated = _validate_batch1_raw_measurement(
        config, digest, raw_output, expected_measurement_request=request_ref
    )
    if (
        _canonical(raw.get("measurement_request")) != _canonical(request_ref)
        or _canonical(raw.get("request_authorization")) != _canonical(authorization_ref)
    ):
        _fail("batch=1 measurement runner/request binding drift")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_TUNING_BATCH1_MEASUREMENT_EXECUTED",
        "status": "BATCH1_MEASUREMENT_EXECUTED",
        "protocol_id": str(config.get("protocol_id", "A-TUNING")),
        "protocol_sha256": digest,
        "created_at": utc_now(),
        "raw_measurement": validated["raw_measurement"],
        "measurement_request": validated["measurement_request"],
        "request_authorization": validated["request_authorization"],
        "runtime_adapter": validated["runtime_adapter"],
        "transaction": validated["transaction"],
        "candidate": validated["candidate"],
        "summary": validated["summary"],
        "execution": validated["execution"],
        "raw_status": raw.get("status"),
        "formal_default_modified": False,
        "protected_files": _protected(config),
        "git": git_state(),
    }
    return _write_receipt_once(
        _batch1_measurement_receipt_path(config), _stamp_receipt(config, digest, receipt)
    )


@_locked_stage
def record_batch1_smoke(path: str | Path = DEFAULT_CONFIG, raw_measurement: str | Path | None = None) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    holdout = _require(config, "holdout_receipt", "A_TUNING_HOLDOUT_CONFIRMED", digest)
    if not bool(holdout.get("promotion_gate", {}).get("pass")):
        _fail("holdout 安全门未通过，禁止记录 promotion batch=1 smoke")
    _require(config, "verify_receipt", "A_TUNING_CHAIN_VERIFIED", digest)
    if raw_measurement is None:
        _fail("batch=1 smoke 必须提供原始测量 JSON")
    validated = _validate_batch1_raw_measurement(config, digest, raw_measurement)
    measurement_path = _batch1_measurement_receipt_path(config)
    if not measurement_path.is_file():
        _fail("batch=1 smoke 需要已封存的实际执行 receipt")
    measurement = _json(measurement_path)
    _assert_receipt_context(measurement, config, digest, "batch=1 measurement receipt")
    if measurement.get("status") != "BATCH1_MEASUREMENT_EXECUTED":
        _fail("batch=1 measurement receipt status drift")
    if (
        _canonical(measurement.get("raw_measurement")) != _canonical(validated["raw_measurement"])
        or _canonical(measurement.get("measurement_request")) != _canonical(validated["measurement_request"])
        or _canonical(measurement.get("request_authorization")) != _canonical(validated["request_authorization"])
        or _canonical(measurement.get("runtime_adapter")) != _canonical(validated["runtime_adapter"])
        or _canonical(measurement.get("transaction")) != _canonical(validated["transaction"])
        or _canonical(measurement.get("candidate")) != _canonical(validated["candidate"])
    ):
        _fail("batch=1 measurement receipt/raw binding drift")
    summary = validated["summary"]
    resource_gate = _batch1_resource_gate(config, summary)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_A_TUNING_BATCH1_SMOKE_RECEIPT", "status": "BATCH1_RESOURCE_SMOKE_PASSED" if resource_gate["pass"] else "BATCH1_RESOURCE_SMOKE_RECORDED_NOT_PROMOTABLE", "protocol_id": str(config.get("protocol_id", config_path.stem)), "protocol_sha256": digest, "created_at": utc_now(), "batch_size": 1, "rtf": summary["rtf"], "p50_seconds": summary["p50_seconds"], "p95_seconds": summary["p95_seconds"], "peak_vram_mb": summary["peak_vram_mb"], "peak_rss_mb": summary["peak_rss_mb"], "technical_failures": summary["technical_failures"], "measurement_receipt": {"path": str(measurement_path), "sha256": sha256_file(measurement_path)}, "resource_gate": resource_gate, **validated, "formal_default_modified": False, "protected_files": _protected(config), "git": git_state()}
    return _write_receipt_once(_stage(config, "batch1_smoke_receipt"), _stamp_receipt(config, digest, receipt))


def _require_runtime_adapter(
    config: Mapping[str, Any], winner: str, execution: Mapping[str, Any]
) -> dict[str, Any]:
    """Promotion may only cite the manifest that authorized the measurement request."""

    adapter, manifest_ref = _runtime_adapter_manifest(config, winner)
    _same_reference(execution.get("adapter"), adapter["launcher"], "batch=1 adapter/runtime adapter launcher")
    _same_reference(execution.get("entrypoint"), adapter["runtime_module"], "batch=1 entrypoint/runtime adapter")
    _same_reference(execution.get("runtime_config"), adapter["runtime_config"], "batch=1 runtime config/runtime adapter")
    _same_reference(execution.get("python"), adapter["python"], "batch=1 python/runtime adapter")
    if (
        _canonical(execution.get("model_artifacts")) != _canonical(adapter["model_artifacts"])
        or _canonical(execution.get("command_argv")) != _canonical(adapter["command_argv_template"])
        or _canonical(execution.get("argv_binding")) != _canonical(adapter["argv_binding"])
        or _canonical(execution.get("io_contract")) != _canonical(adapter["io_contract"])
        or _canonical(execution.get("device")) != _canonical(adapter["device"])
    ):
        _fail("batch=1 runtime adapter authorization drift")
    return {
        "artifact_type": "XH202615_A_TUNING_RUNTIME_ADAPTER",
        "status": "A_TUNING_RUNTIME_ADAPTER_FROZEN",
        "adapter_id": str(adapter["adapter_id"]),
        "manifest": manifest_ref,
        "launcher": dict(adapter["launcher"]),
        "runtime_module": dict(adapter["runtime_module"]),
        "runtime_config": dict(adapter["runtime_config"]),
        "python": dict(adapter["python"]),
        "model_artifacts": [dict(model) for model in adapter["model_artifacts"]],
        "authorized_argv_template": list(adapter["command_argv_template"]),
        "argv_binding": dict(adapter["argv_binding"]),
        "device": dict(adapter["device"]),
        "supported_candidates": list(adapter["supported_candidates"]),
        "fallback_profile": "v5_post_block",
        "offline": True,
        "input_fields": ["id", "wake_audio", "wake_text", "command_audio"],
    }


@_locked_stage
def promote(path: str | Path = DEFAULT_CONFIG, smoke_receipt: str | Path | Mapping[str, Any] | None = None) -> dict[str, Any]:
    config, config_path, digest = _load_config(path)
    holdout = _require(config, "holdout_receipt", "A_TUNING_HOLDOUT_CONFIRMED", digest)
    if not holdout.get("promotion_gate", {}).get("pass"):
        _fail("holdout 安全门未通过，保持 V5")
    _require(config, "verify_receipt", "A_TUNING_CHAIN_VERIFIED", digest)
    smoke_path = _stage(config, "batch1_smoke_receipt")
    if smoke_receipt is not None:
        if isinstance(smoke_receipt, Mapping) or resolve(smoke_receipt) != smoke_path:
            _fail("promote 只接受已封存的 batch1 smoke receipt")
    smoke = _require(config, "batch1_smoke_receipt", "BATCH1_RESOURCE_SMOKE_PASSED", digest)
    _verify_ref(smoke.get("raw_measurement"), "batch=1 smoke raw measurement", require_sha256=True)
    validated = _validate_batch1_raw_measurement(config, digest, _ref_path(smoke["raw_measurement"]))
    if (
        _canonical(smoke.get("measurement_request")) != _canonical(validated["measurement_request"])
        or _canonical(smoke.get("request_authorization")) != _canonical(validated["request_authorization"])
        or _canonical(smoke.get("runtime_adapter")) != _canonical(validated["runtime_adapter"])
        or _canonical(smoke.get("transaction")) != _canonical(validated["transaction"])
        or _canonical(smoke.get("candidate")) != _canonical(validated["candidate"])
        or _canonical(smoke.get("summary")) != _canonical(validated["summary"])
    ):
        _fail("batch=1 smoke receipt 与原始测量不一致")
    if int(smoke.get("batch_size", 0)) != 1 or int(smoke.get("technical_failures", -1)) != 0:
        _fail("batch=1 smoke receipt 技术门不满足")
    if not isinstance(smoke.get("resource_gate"), Mapping) or not bool(smoke["resource_gate"].get("pass")):
        _fail("batch=1 资源门未通过，拒绝 promotion")
    if _stage(config, "no_go_receipt").is_file():
        _fail("存在 NO_GO receipt，禁止 promotion")
    winner = str(holdout["winner"])
    runtime_adapter = _require_runtime_adapter(config, winner, validated["execution"])
    profile_path = _root(config) / str(config.get("outputs", {}).get("promotion_profile", "configs/a_tuned_r2g1_v2_profile.json"))
    profile = {"schema_version": 1, "profile_id": "a_tuned_r2g1_v2", "candidate_id": winner, "evidence_class": "A_TUNED_DEVELOPMENT_NOT_B_CLEAN", "route": {"wake": parse_candidate_id(winner)[0], "gate": parse_candidate_id(winner)[1], "pool": parse_candidate_id(winner)[2]}, "runtime_adapter": runtime_adapter, "fallback_profile": "v5_post_block", "formal_default_modified": False, "rollback_pointer": "run_final.ps1 -Profile v5_post_block", "protocol_id": str(config.get("protocol_id", config_path.stem)), "protocol_sha256": digest}
    _protected(config)
    write_json_new(profile_path, profile)
    receipt = {"schema_version": 1, "artifact_type": "XH202615_A_TUNING_PROMOTION_RECEIPT", "status": "A_TUNING_PROFILE_PROMOTED_ISOLATED_V5_ROLLBACK_AVAILABLE", "protocol_id": str(config.get("protocol_id", config_path.stem)), "protocol_sha256": digest, "created_at": utc_now(), "winner": winner, "profile": {"path": str(profile_path), "sha256": sha256_file(profile_path)}, "runtime_adapter": runtime_adapter, "holdout_receipt_sha256": sha256_file(_stage(config, "holdout_receipt")), "batch1_smoke": smoke, "formal_default_modified": False, "default_profile": "v5_post_block", "rollback_pointer": "run_final.ps1 -Profile v5_post_block", "protected_files": _protected(config), "git": git_state()}
    return _write_receipt_once(_stage(config, "promotion_receipt"), _stamp_receipt(config, digest, receipt))


def route_with_v5_fallback(route: Any, v5_content: str) -> tuple[str, dict[str, Any]]:
    try:
        content, reason = _guard_content(route(), v5_content)
        return content, {"fallback": bool(reason), "reason": reason}
    except Exception as exc:
        return str(v5_content), {"fallback": True, "reason": type(exc).__name__}


def atomic_global_fallback(candidate_path: str | Path, v5_path: str | Path) -> dict[str, Any]:
    candidate, baseline = resolve(candidate_path), resolve(v5_path)
    if not baseline.is_file():
        _fail("全局回退缺少 V5 prediction")
    payload = baseline.read_bytes()
    if candidate.exists() and candidate.read_bytes() != payload:
        _fail("候选文件已存在且不能安全覆盖")
    if not candidate.exists():
        candidate.parent.mkdir(parents=True, exist_ok=True)
        temporary = candidate.with_name(f".{candidate.name}.{os.getpid()}.partial")
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, candidate)
    return {"path": str(candidate), "sha256": sha256_file(candidate), "fallback": True, "source": "v5"}


@_locked_stage
def run_all(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, function in (("audit", audit), ("freeze", freeze), ("compose", compose), ("seal", seal), ("select_dev", select_dev), ("confirm_holdout", confirm_holdout), ("verify", verify)):
        # run_all owns one writer lock for the complete transaction; stage wrappers
        # are intentionally bypassed to avoid attempting a nested file lock.
        unwrapped = getattr(function, "__wrapped__", function)
        result[name] = unwrapped(path)
        if name == "confirm_holdout" and not bool(result[name].get("promotion_gate", {}).get("pass")):
            result["verify"] = getattr(verify, "__wrapped__", verify)(path)
            break
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "freeze", "compose", "seal", "select-dev", "confirm-holdout", "verify", "freeze-batch1-request", "batch1-measure", "batch1-smoke", "promote", "run-all"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--smoke-receipt", default=None)
    parser.add_argument("--raw-measurement", default=None)
    parser.add_argument("--raw-output", default=None)
    args = parser.parse_args(argv)
    if args.stage == "batch1-smoke" and not args.raw_measurement:
        parser.error("batch1-smoke 需要 --raw-measurement")
    if args.stage == "batch1-measure" and not args.raw_output:
        parser.error("batch1-measure 需要 --raw-output；request 只能由 freeze-batch1-request 生成")
    if args.stage != "batch1-smoke" and args.raw_measurement:
        parser.error("--raw-measurement 只能用于 batch1-smoke")
    if args.stage != "batch1-measure" and args.raw_output:
        parser.error("--raw-output 只能用于 batch1-measure")
    if args.stage != "promote" and args.smoke_receipt:
        parser.error("--smoke-receipt 只能用于 promote")
    commands = {"audit": audit, "freeze": freeze, "compose": compose, "seal": seal, "select-dev": select_dev, "confirm-holdout": confirm_holdout, "verify": verify, "freeze-batch1-request": freeze_batch1_request, "batch1-measure": lambda value: measure_batch1(value, args.raw_output), "batch1-smoke": lambda value: record_batch1_smoke(value, args.raw_measurement), "promote": lambda value: promote(value, args.smoke_receipt), "run-all": run_all}
    print(json.dumps(commands[args.stage](args.config), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

