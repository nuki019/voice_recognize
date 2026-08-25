"""Frozen V43-V56 campaign runner for XH-202615.

The module deliberately separates label-free prediction production from the
single campaign-wide Dataset A evaluation.  The currently implemented stages
prepare the clean source manifest and seal the V43-V46 text candidates.  Later
version stages append to the same immutable campaign registry.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .metrics import normalize_text


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v43_v56_campaign_protocol.json"
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
REPEATED_RE = re.compile(r"(.)\1{3,}|(..)\2\2")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    actual = sha256_file(path)
    if actual != expected.upper():
        raise RuntimeError(f"{label} hash mismatch: expected {expected}, got {actual}")
    return actual


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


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


def write_or_verify_json(path: Path, payload: dict[str, Any]) -> str:
    if path.is_file():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current != payload:
            raise RuntimeError(f"immutable JSON content drift: {path}")
        return sha256_file(path)
    return write_json_new(path, payload)


@contextmanager
def writer_lock(root: Path, name: str = "CAMPAIGN_ACTIVE_WRITER.lock"):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / name
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, json.dumps({"pid": os.getpid(), "created_at": utc_now()}).encode("utf-8"))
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


def protected_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    return {
        name: require_hash(resolve(name), str(expected), f"protected file {name}")
        for name, expected in cfg["protected_files"].items()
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


def clean_text(value: Any) -> str:
    return CONTROL_TOKEN_RE.sub("", str(value or "")).strip()


def intrinsic_text_guard(value: Any) -> tuple[str, list[str]]:
    text = clean_text(value)
    normalized = normalize_text(text)
    reasons: list[str] = []
    if not normalized:
        reasons.append("empty")
    if normalized and REPEATED_RE.search(normalized):
        reasons.append("repeated")
    for char in text:
        valid = char.isspace() or char.isalnum() or "\u3400" <= char <= "\u9fff" or char in "，。！？、；：,.!?;:-_()（）[]【】《》<>+%℃°/"
        if not valid:
            reasons.append("invalid_characters")
            break
    return text, reasons


def rows_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = str(row.get("row_id") or "")
        if not row_id or row_id in result:
            raise RuntimeError(f"missing or duplicate row_id in {label}: {row_id!r}")
        result[row_id] = row
    return result


def _ordered_ids(rows: list[dict[str, Any]], expected: int) -> list[str]:
    ids = [str(row.get("row_id") or "") for row in rows]
    if len(ids) != expected or len(set(ids)) != expected or any(not value for value in ids):
        raise RuntimeError(f"invalid campaign row IDs: rows={len(ids)}, unique={len(set(ids))}")
    return ids


def build_clean_manifest(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    loaded: dict[str, list[dict[str, Any]]] = {}
    input_hashes: dict[str, str] = {}
    for name, spec in cfg["inputs"].items():
        path = resolve(str(spec["path"]))
        input_hashes[name] = require_hash(path, str(spec["sha256"]), f"campaign input {name}")
        loaded[name] = read_jsonl(path)
    expected = int(cfg["expected_rows"])
    historical = loaded["historical_all_expert_manifest"]
    ordered = _ordered_ids(historical, expected)
    maps = {name: rows_by_id(rows, name) for name, rows in loaded.items()}
    for name, current in maps.items():
        if set(current) != set(ordered):
            raise RuntimeError(f"row ID set mismatch for {name}: {len(current)}")
    source_names = list(cfg["clean_manifest"]["candidate_sources"])
    output: list[dict[str, Any]] = []
    rebuild_counts: Counter[str] = Counter()
    for row_id in ordered:
        historical_candidates = dict(maps["historical_all_expert_manifest"][row_id].get("candidates") or {})
        if set(historical_candidates) != set(source_names):
            raise RuntimeError(f"historical candidate schema drift at {row_id}")
        v5_row = maps["v5_neutral"][row_id]
        sense_row = maps["sensevoice_raw"][row_id]
        fire_row = maps["firered_raw"][row_id]
        trace_row = maps["v41g_trace"][row_id]
        if bool(v5_row.get("v5_rejected")) != bool(trace_row.get("v5_rejected")):
            raise RuntimeError(f"V5 decision mismatch in V41g trace: {row_id}")
        sense_text, sense_reasons = intrinsic_text_guard(sense_row.get("text"))
        v5_clean = "" if bool(v5_row.get("v5_rejected")) or sense_reasons else sense_text
        fire_text, fire_reasons = intrinsic_text_guard(fire_row.get("text"))
        if not bool(v5_row.get("v5_rejected")):
            v41g_clean = fire_text if not fire_reasons else v5_clean
            rebuild_counts["v41g_accepted_firered" if not fire_reasons else "v41g_accepted_v5_clean_fallback"] += 1
        elif bool(trace_row.get("presence_accepted")) and not fire_reasons:
            v41g_clean = fire_text
            rebuild_counts["v41g_rejected_rescue"] += 1
        else:
            v41g_clean = ""
            rebuild_counts["v41g_rejected_empty"] += 1
        candidates = {name: clean_text(historical_candidates[name]) for name in source_names}
        candidates["v5"] = v5_clean
        candidates["sensevoice_small"] = sense_text if not sense_reasons else ""
        candidates["firered_raw"] = fire_text if not fire_reasons else ""
        candidates["v41g"] = v41g_clean
        output.append({"row_id": row_id, "candidates": candidates})
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits(output, forbidden)
    if hits:
        raise RuntimeError(f"clean manifest contains forbidden fields: {hits}")
    summary = {
        "rows": len(output),
        "unique_row_ids": len({str(row["row_id"]) for row in output}),
        "input_hashes": input_hashes,
        "nonempty_by_source": {
            source: sum(bool(normalize_text(str(row["candidates"][source]))) for row in output)
            for source in source_names
        },
        "rebuild_counts": dict(sorted(rebuild_counts.items())),
        "forbidden_field_hits": hits,
        "commands_from_dev_used": False,
        "dataset_a_labels_read": False,
        "evaluation_key_read": False,
    }
    return output, summary


def candidate_dir(cfg: dict[str, Any], candidate: str) -> Path:
    for version, names in cfg["candidates"].items():
        if candidate in names:
            return resolve(str(cfg["output_root"])) / version / candidate
    raise KeyError(candidate)


def candidate_protocol(cfg: dict[str, Any], version: str, candidate: str) -> dict[str, Any]:
    blocked = candidate == "V45b_family_external_weight" and cfg["external_family_weights"]["weights"] is None
    return {
        "schema_version": 1,
        "artifact_type": "V43_V56_CANDIDATE_PROTOCOL",
        "master_protocol_id": cfg["protocol_id"],
        "master_protocol_sha256": sha256_file(CONFIG_PATH),
        "version": version,
        "candidate": candidate,
        "status": "BLOCKED_PENDING_EXTERNAL_EVIDENCE" if blocked else "PRE_REGISTERED_BEFORE_A_LABEL_JOIN",
        "expected_rows": int(cfg["expected_rows"]),
        "forbidden_prediction_fields": list(cfg["forbidden_prediction_fields"]),
        "dataset_a_labels_available_to_prediction": False,
        "commands_from_dev_used": False,
        "formal_default_modified": False,
    }


def stage_prepare(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    freeze = root / "CAMPAIGN_FREEZE_RECEIPT.json"
    manifest_path = resolve(str(cfg["clean_manifest"]["path"]))
    manifest_receipt = manifest_path.parent / "clean_manifest_receipt.json"
    with writer_lock(root):
        protected = protected_hashes(cfg)
        require_hash(resolve(str(cfg["qwen"]["verification_receipt"])), str(cfg["qwen"]["verification_receipt_sha256"]), "Qwen verification receipt")
        require_hash(resolve(str(cfg["qwen"]["local_dir"])) / str(cfg["qwen"]["weight_file"]), str(cfg["qwen"]["weight_sha256"]), "Qwen weight")
        if manifest_path.exists() and manifest_receipt.exists():
            receipt = json.loads(manifest_receipt.read_text(encoding="utf-8"))
            require_hash(manifest_path, str(receipt["manifest"]["sha256"]), "clean campaign manifest")
            summary = dict(receipt["summary"])
            manifest_sha = sha256_file(manifest_path)
        elif manifest_path.exists() or manifest_receipt.exists():
            raise RuntimeError("partial clean manifest state; refusing to overwrite")
        else:
            rows, summary = build_clean_manifest(cfg)
            manifest_sha = write_jsonl_new(manifest_path, rows)
            write_json_new(manifest_receipt, {
                "schema_version": 1,
                "artifact_type": "V43_V56_CLEAN_MANIFEST_RECEIPT",
                "status": "CLEAN_LABEL_FREE_TEXT_MANIFEST_FROZEN",
                "created_at": utc_now(),
                "protocol_id": cfg["protocol_id"],
                "protocol_sha256": sha256_file(CONFIG_PATH),
                "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
                "summary": summary,
                "protected_files": protected,
                "git": git_state(),
            })
        protocols: dict[str, dict[str, str]] = {}
        for version, names in cfg["candidates"].items():
            for candidate in names:
                path = candidate_dir(cfg, candidate) / "protocol.json"
                payload = candidate_protocol(cfg, version, candidate)
                protocols[candidate] = {"path": str(path), "sha256": write_or_verify_json(path, payload)}
        freeze_payload = {
            "schema_version": 1,
            "artifact_type": "V43_V56_CAMPAIGN_FREEZE_RECEIPT",
            "status": "FINITE_CANDIDATE_FAMILY_FROZEN_BEFORE_A_LABEL_JOIN",
            "created_at": utc_now(),
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": sha256_file(CONFIG_PATH),
            "candidate_count": sum(len(names) for names in cfg["candidates"].values()),
            "candidate_protocols": protocols,
            "clean_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "dataset_a_label_join_count": 0,
            "evaluation_key_read": False,
            "protected_files": protected,
            "git": git_state(),
        }
        if freeze.is_file():
            current = json.loads(freeze.read_text(encoding="utf-8"))
            immutable_keys = ("protocol_id", "protocol_sha256", "candidate_count", "candidate_protocols", "clean_manifest", "dataset_a_label_join_count", "evaluation_key_read", "protected_files")
            if any(current.get(key) != freeze_payload.get(key) for key in immutable_keys):
                raise RuntimeError("campaign freeze receipt drift")
        else:
            write_json_new(freeze, freeze_payload)
    print(json.dumps({"status": "prepared", "manifest": str(manifest_path), "rows": summary["rows"], "candidates": sum(len(v) for v in cfg["candidates"].values())}, ensure_ascii=False))


def _priority_index(priority: list[str], source: str) -> int:
    try:
        return priority.index(source)
    except ValueError:
        return len(priority) + 1000


def exact_vote(candidates: dict[str, str], priority: list[str], include_empty: bool) -> dict[str, Any]:
    clusters: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for source, value in candidates.items():
        text = clean_text(value)
        key = normalize_text(text)
        if not include_empty and not key:
            continue
        clusters[key].append((source, text))
    if not clusters:
        return {"winner_text": "", "winner_normalized": "", "winner_votes": 0, "second_votes": 0, "vote_margin": 0, "empty_votes": sum(not normalize_text(clean_text(v)) for v in candidates.values()), "supporting_sources": []}
    ranked: list[tuple[int, int, str, list[tuple[str, str]]]] = []
    for key, values in clusters.items():
        tie = min(_priority_index(priority, source) for source, _ in values)
        ranked.append((-len(values), tie, key, values))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, winner_key, support = ranked[0]
    support_sorted = sorted(support, key=lambda item: _priority_index(priority, item[0]))
    winner_text = "" if not winner_key else support_sorted[0][1]
    first_votes = len(support)
    second_votes = len(ranked[1][3]) if len(ranked) > 1 else 0
    return {
        "winner_text": winner_text,
        "winner_normalized": winner_key,
        "winner_votes": first_votes,
        "second_votes": second_votes,
        "vote_margin": first_votes - second_votes,
        "empty_votes": sum(not normalize_text(clean_text(v)) for v in candidates.values()),
        "supporting_sources": [source for source, _ in support_sorted],
    }


def family_vote(candidates: dict[str, str], cfg: dict[str, Any], weights: dict[str, float] | None = None) -> dict[str, Any]:
    source_priority = list(cfg["source_priority"])
    family_priority = list(cfg["family_priority"])
    representatives: dict[str, str] = {}
    within: dict[str, dict[str, Any]] = {}
    for family, sources in cfg["families"].items():
        current = {source: str(candidates[source]) for source in sources}
        detail = exact_vote(current, source_priority, include_empty=True)
        representatives[family] = str(detail["winner_text"])
        within[family] = detail
    if weights is None:
        detail = exact_vote(representatives, family_priority, include_empty=True)
        weighted_support = float(detail["winner_votes"])
        weighted_second = float(detail["second_votes"])
    else:
        clusters: dict[str, list[str]] = defaultdict(list)
        for family, text in representatives.items():
            clusters[normalize_text(text)].append(family)
        ranked = sorted(
            clusters.items(),
            key=lambda item: (
                -sum(float(weights[family]) for family in item[1]),
                min(_priority_index(family_priority, family) for family in item[1]),
                item[0],
            ),
        )
        winner_key, families = ranked[0]
        supporting = sorted(families, key=lambda family: _priority_index(family_priority, family))
        detail = {
            "winner_text": "" if not winner_key else representatives[supporting[0]],
            "winner_normalized": winner_key,
            "winner_votes": len(families),
            "second_votes": len(ranked[1][1]) if len(ranked) > 1 else 0,
            "vote_margin": len(families) - (len(ranked[1][1]) if len(ranked) > 1 else 0),
            "empty_votes": sum(not normalize_text(value) for value in representatives.values()),
            "supporting_sources": supporting,
        }
        weighted_support = sum(float(weights[family]) for family in families)
        weighted_second = sum(float(weights[family]) for family in ranked[1][1]) if len(ranked) > 1 else 0.0
    return {
        **detail,
        "family_representatives": representatives,
        "within_family": within,
        "supporting_family_count": int(detail["winner_votes"]),
        "weighted_support": weighted_support,
        "weighted_second": weighted_second,
        "weighted_margin": weighted_support - weighted_second,
    }


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_pragmatic_output(raw: str, utterance: str) -> dict[str, Any]:
    payload = _extract_json_object(raw)
    fail_open = {
        "speech_act": "unknown",
        "response_obligation": "unknown",
        "grounded_request": "",
        "decision": "keep",
        "effective_action": "keep",
        "parse_status": "invalid_fail_open",
    }
    if payload is None or set(payload) != {"speech_act", "response_obligation", "grounded_request", "decision"}:
        return fail_open
    speech_act = payload.get("speech_act")
    obligation = payload.get("response_obligation")
    grounded = payload.get("grounded_request")
    decision = payload.get("decision")
    if speech_act not in {"command", "question", "statement", "fragment", "unknown"}:
        return fail_open
    if obligation not in {"execute", "answer", "none", "unknown"} or decision not in {"keep", "reject"} or not isinstance(grounded, str):
        return fail_open
    if obligation == "execute" and not (speech_act == "command" and decision == "keep"):
        return fail_open
    if obligation == "answer" and not (speech_act == "question" and decision == "keep"):
        return fail_open
    if obligation == "none" and decision != "reject":
        return fail_open
    if obligation == "unknown" or speech_act == "unknown":
        return fail_open
    if decision == "keep":
        grounded_norm, utterance_norm = normalize_text(grounded), normalize_text(utterance)
        if not grounded_norm or grounded_norm not in utterance_norm:
            return fail_open
    elif grounded:
        return fail_open
    return {
        "speech_act": speech_act,
        "response_obligation": obligation,
        "grounded_request": grounded,
        "decision": decision,
        "effective_action": decision,
        "parse_status": "valid",
    }


def pragmatic_messages(cfg: dict[str, Any], utterance: str) -> list[dict[str, str]]:
    prompt = cfg["v43_prompt"]
    return [
        {"role": "system", "content": str(prompt["system"])},
        {"role": "user", "content": str(prompt["user_template"]).format(utterance=utterance)},
    ]


def load_qwen(cfg: dict[str, Any]):
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MODELSCOPE_OFFLINE": "1"})
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    model_dir = resolve(str(cfg["qwen"]["local_dir"]))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True
    ).to(str(cfg["qwen"]["device"])).eval()
    return model, tokenizer, torch


def generate_pragmatic_batch(cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, utterances: list[str]) -> list[str]:
    rendered = [tokenizer.apply_chat_template(
        pragmatic_messages(cfg, utterance), tokenize=False, add_generation_prompt=True,
        enable_thinking=bool(cfg["runtime"]["enable_thinking"]),
    ) for utterance in utterances]
    encoded = tokenizer(
        rendered, return_tensors="pt", padding=True, truncation=True,
        max_length=int(cfg["runtime"]["max_input_tokens"]),
    ).to(str(cfg["qwen"]["device"]))
    width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(cfg["runtime"]["max_new_tokens"]),
            do_sample=bool(cfg["runtime"]["do_sample"]),
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def append_partial(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_pragmatic_cache(cfg: dict[str, Any], texts: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    root = resolve(str(cfg["output_root"])) / "v43" / "shared_qwen_cache"
    partial = root / "qwen_unique_decisions.partial.jsonl"
    sealed = root / "qwen_unique_decisions_sealed.jsonl"
    receipt_path = root / "prediction_seal_receipt.json"
    unique = sorted({clean_text(text) for text in texts if normalize_text(clean_text(text))})
    if sealed.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require_hash(sealed, str(receipt["prediction"]["sha256"]), "shared V43 Qwen cache")
        rows = read_jsonl(sealed)
        mapping = {str(row["utterance"]): row for row in rows}
        if set(mapping) != set(unique):
            raise RuntimeError("sealed pragmatic cache does not cover current frozen text family")
        return mapping, dict(receipt["runtime"])
    if sealed.exists() or receipt_path.exists():
        raise RuntimeError("partial sealed pragmatic cache state")
    completed: dict[str, dict[str, Any]] = {}
    if partial.is_file():
        for row in read_jsonl(partial):
            utterance = str(row["utterance"])
            if sha256_text(utterance) != str(row["text_sha256"]) or utterance in completed:
                raise RuntimeError("invalid pragmatic partial cache")
            completed[utterance] = row
    pending = [text for text in unique if text not in completed]
    started = time.perf_counter()
    peak_rss = 0
    peak_vram = 0
    global_error = ""
    model = tokenizer = torch = None
    with writer_lock(root, "QWEN_ACTIVE_WRITER.lock"):
        try:
            try:
                model, tokenizer, torch = load_qwen(cfg)
                torch.manual_seed(int(cfg["runtime"]["seed"]))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(cfg["runtime"]["seed"]))
                    torch.cuda.reset_peak_memory_stats()
            except Exception as exc:
                global_error = f"{type(exc).__name__}:{exc}"
            try:
                import psutil
                process = psutil.Process()
            except Exception:
                process = None
            batch_size = int(cfg["runtime"]["batch_size"])
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                batch_started = time.perf_counter()
                if model is None:
                    raw_outputs = ["" for _ in batch]
                    errors = [global_error or "model_unavailable" for _ in batch]
                else:
                    try:
                        raw_outputs = generate_pragmatic_batch(cfg, model, tokenizer, torch, batch)
                        errors = ["" for _ in batch]
                    except Exception as exc:
                        raw_outputs = ["" for _ in batch]
                        errors = [f"{type(exc).__name__}:{exc}" for _ in batch]
                elapsed = 1000.0 * (time.perf_counter() - batch_started) / max(1, len(batch))
                records: list[dict[str, Any]] = []
                for utterance, raw, error in zip(batch, raw_outputs, errors, strict=True):
                    parsed = parse_pragmatic_output(raw, utterance)
                    if error:
                        parsed = {**parsed, "parse_status": "runtime_error_fail_open"}
                    records.append({
                        "text_sha256": sha256_text(utterance),
                        "utterance": utterance,
                        "raw_output": raw,
                        "error": error,
                        **parsed,
                        "elapsed_ms_per_item": elapsed,
                    })
                append_partial(partial, records)
                for record in records:
                    completed[str(record["utterance"])] = record
                if process is not None:
                    peak_rss = max(peak_rss, int(process.memory_info().rss))
                print(json.dumps({"stage": "v43_qwen", "done": len(completed), "total": len(unique)}, ensure_ascii=False), flush=True)
            ordered = [completed[text] for text in unique]
            prediction_sha = write_jsonl_new(sealed, ordered)
            if torch is not None and torch.cuda.is_available():
                peak_vram = int(torch.cuda.max_memory_allocated())
            runtime = {
                "seconds_this_invocation": time.perf_counter() - started,
                "resumed_rows": len(unique) - len(pending),
                "new_rows": len(pending),
                "peak_allocated_vram_bytes": peak_vram,
                "peak_rss_bytes": peak_rss,
                "global_model_error": global_error or None,
            }
            write_json_new(receipt_path, {
                "schema_version": 1,
                "artifact_type": "V43_SHARED_QWEN_PRAGMATIC_CACHE_SEAL",
                "status": "QWEN_PRAGMATIC_DECISIONS_SEALED_BEFORE_A_LABEL_JOIN" if not global_error else "GLOBAL_MODEL_FAILURE_FAIL_OPEN_CACHE_SEALED",
                "created_at": utc_now(),
                "protocol_id": cfg["protocol_id"],
                "prompt_sha256": sha256_text(json.dumps(cfg["v43_prompt"], ensure_ascii=False, sort_keys=True)),
                "rows": len(ordered),
                "actions": dict(Counter(str(row["effective_action"]) for row in ordered)),
                "parse_status": dict(Counter(str(row["parse_status"]) for row in ordered)),
                "prediction": {"path": str(sealed), "sha256": prediction_sha},
                "runtime": runtime,
                "dataset_a_labels_read": False,
                "evaluation_key_read": False,
                "protected_files": protected_hashes(cfg),
                "git": git_state(),
            })
            return {str(row["utterance"]): row for row in ordered}, runtime
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()


def seal_candidate(
    cfg: dict[str, Any],
    candidate: str,
    manifest_path: Path,
    predictions: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = candidate_dir(cfg, candidate)
    paths = {
        "protocol": root / "protocol.json",
        "prepare": root / "prepare_receipt.json",
        "predictions": root / "predictions_sealed.jsonl",
        "trace": root / "decision_trace_sealed.jsonl",
        "seal": root / "prediction_seal_receipt.json",
    }
    if paths["seal"].is_file():
        receipt = json.loads(paths["seal"].read_text(encoding="utf-8"))
        require_hash(paths["predictions"], str(receipt["prediction"]["sha256"]), f"{candidate} prediction")
        require_hash(paths["trace"], str(receipt["decision_trace"]["sha256"]), f"{candidate} trace")
        return receipt
    if any(paths[key].exists() for key in ("prepare", "predictions", "trace")):
        raise RuntimeError(f"partial immutable candidate state: {candidate}")
    expected = int(cfg["expected_rows"])
    if len(predictions) != expected or len(traces) != expected:
        raise RuntimeError(f"{candidate} row count mismatch")
    ids = [str(row.get("row_id") or "") for row in predictions]
    trace_ids = [str(row.get("row_id") or "") for row in traces]
    if len(set(ids)) != expected or ids != trace_ids:
        raise RuntimeError(f"{candidate} row order or uniqueness failure")
    if any(set(row) != {"row_id", "content"} for row in predictions):
        raise RuntimeError(f"{candidate} strict prediction schema failure")
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = forbidden_hits([*predictions, *traces], forbidden)
    if hits:
        raise RuntimeError(f"{candidate} forbidden fields: {hits}")
    with writer_lock(root, "CANDIDATE_ACTIVE_WRITER.lock"):
        prepare_payload = {
            "schema_version": 1,
            "artifact_type": "V43_V56_CANDIDATE_PREPARE_RECEIPT",
            "status": "LABEL_FREE_INPUT_AND_CANDIDATE_FROZEN",
            "created_at": utc_now(),
            "candidate": candidate,
            "protocol": {"path": str(paths["protocol"]), "sha256": sha256_file(paths["protocol"])},
            "input_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "rows": expected,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        prepare_sha = write_json_new(paths["prepare"], prepare_payload)
        prediction_sha = write_jsonl_new(paths["predictions"], predictions)
        trace_sha = write_jsonl_new(paths["trace"], traces)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V43_V56_CANDIDATE_PREDICTION_SEAL_RECEIPT",
            "status": "COMPLETE_PREDICTIONS_SEALED_BEFORE_A_LABEL_JOIN",
            "created_at": utc_now(),
            "candidate": candidate,
            "rows": expected,
            "unique_row_ids": len(set(ids)),
            "prepare_receipt": {"path": str(paths["prepare"]), "sha256": prepare_sha},
            "prediction": {"path": str(paths["predictions"]), "sha256": prediction_sha},
            "decision_trace": {"path": str(paths["trace"]), "sha256": trace_sha},
            "nonempty_outputs": sum(bool(normalize_text(str(row["content"]))) for row in predictions),
            "forbidden_field_hits": hits,
            "runtime": runtime or {},
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        write_json_new(paths["seal"], receipt)
        return receipt


def stage_run_text(_: argparse.Namespace) -> None:
    cfg = config()
    campaign_root = resolve(str(cfg["output_root"]))
    freeze_path = campaign_root / "CAMPAIGN_FREEZE_RECEIPT.json"
    if not freeze_path.is_file():
        raise RuntimeError("run prepare before run-text")
    manifest_path = resolve(str(cfg["clean_manifest"]["path"]))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    require_hash(manifest_path, str(freeze["clean_manifest"]["sha256"]), "frozen clean manifest")
    rows = read_jsonl(manifest_path)
    if len(rows) != int(cfg["expected_rows"]):
        raise RuntimeError("clean manifest row count drift")
    priority = list(cfg["source_priority"])
    derived: list[dict[str, Any]] = []
    for row in rows:
        candidates = {str(key): str(value or "") for key, value in dict(row["candidates"]).items()}
        v44a = exact_vote(candidates, priority, include_empty=False)
        v44b = exact_vote(candidates, priority, include_empty=True)
        v45a = family_vote(candidates, cfg)
        derived.append({"row_id": str(row["row_id"]), "candidates": candidates, "v44a": v44a, "v44b": v44b, "v45a": v45a})
    deterministic_specs = {
        "V44a_nonempty_winner": "v44a",
        "V44b_empty_competes": "v44b",
        "V45a_family_equal": "v45a",
    }
    for candidate, key in deterministic_specs.items():
        predictions = [{"row_id": row["row_id"], "content": str(row[key]["winner_text"])} for row in derived]
        traces = [{"row_id": row["row_id"], "decision": key, **{name: value for name, value in row[key].items() if name != "winner_text"}} for row in derived]
        seal_candidate(cfg, candidate, manifest_path, predictions, traces)
    weights_cfg = cfg["external_family_weights"]
    if weights_cfg.get("weights") is None:
        blocked_root = candidate_dir(cfg, "V45b_family_external_weight")
        blocked = blocked_root / "BLOCKED_EXTERNAL_WEIGHTS_RECEIPT.json"
        payload = {
            "schema_version": 1,
            "artifact_type": "V45B_EXTERNAL_WEIGHT_BLOCKED_RECEIPT",
            "status": "BLOCKED_UNTIL_EXTERNAL_ASR_RELIABILITY_RECEIPT",
            "created_at": utc_now(),
            "candidate": "V45b_family_external_weight",
            "reason": "No external speaker/file-disjoint ASR reliability receipt or frozen family weights are available; Dataset A must not supply them.",
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        if blocked.is_file():
            current = json.loads(blocked.read_text(encoding="utf-8"))
            if current.get("status") != payload["status"] or current.get("candidate") != payload["candidate"]:
                raise RuntimeError("V45b blocked receipt drift")
        else:
            write_json_new(blocked, payload)
    required_texts: list[str] = []
    for row in derived:
        required_texts.extend([
            row["candidates"]["v5"], row["candidates"]["firered_raw"],
            str(row["v44a"]["winner_text"]), str(row["v45a"]["winner_text"]),
        ])
    decisions, qwen_runtime = run_pragmatic_cache(cfg, required_texts)

    def pragmatic(text: str) -> dict[str, Any]:
        value = clean_text(text)
        if not normalize_text(value):
            return {
                "speech_act": "fragment", "response_obligation": "none", "grounded_request": "",
                "decision": "reject", "effective_action": "reject", "parse_status": "empty_without_model",
                "raw_output": "", "error": "", "elapsed_ms_per_item": 0.0,
            }
        return decisions[value]

    v43_sources = {
        "V43a_v5_text": lambda row: row["candidates"]["v5"],
        "V43b_firered_raw": lambda row: row["candidates"]["firered_raw"],
        "V43c_vote_text": lambda row: str(row["v44a"]["winner_text"]),
    }
    for candidate, getter in v43_sources.items():
        predictions: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []
        for row in derived:
            text = clean_text(getter(row))
            decision = pragmatic(text)
            content = text if decision["effective_action"] == "keep" else ""
            predictions.append({"row_id": row["row_id"], "content": content})
            traces.append({
                "row_id": row["row_id"], "input_text": text,
                "speech_act": decision["speech_act"], "response_obligation": decision["response_obligation"],
                "grounded_request": decision["grounded_request"], "decision": decision["decision"],
                "effective_action": decision["effective_action"], "parse_status": decision["parse_status"],
                "runtime_error": decision.get("error") or "",
            })
        seal_candidate(cfg, candidate, manifest_path, predictions, traces, qwen_runtime)

    v46_specs = {
        "V46a_raw_vote_plus_v43": "v44a",
        "V46b_family_vote_plus_v43": "v45a",
        "V46c_concentrated_vote_fastpath": "v45a",
    }
    for candidate, key in v46_specs.items():
        predictions = []
        traces = []
        for row in derived:
            text = clean_text(str(row[key]["winner_text"]))
            concentrated = bool(
                candidate == "V46c_concentrated_vote_fastpath"
                and normalize_text(text)
                and int(row["v45a"]["supporting_family_count"]) >= 3
                and int(row["v45a"]["vote_margin"]) >= 2
            )
            if concentrated:
                content = text
                pragmatic_detail = {"speech_act": "unknown", "response_obligation": "unknown", "parse_status": "concentrated_fastpath", "effective_action": "keep"}
            else:
                pragmatic_detail = pragmatic(text)
                content = text if pragmatic_detail["effective_action"] == "keep" else ""
            predictions.append({"row_id": row["row_id"], "content": content})
            traces.append({
                "row_id": row["row_id"], "vote_source": key, "winner_votes": row[key]["winner_votes"],
                "second_votes": row[key]["second_votes"], "vote_margin": row[key]["vote_margin"],
                "supporting_family_count": row["v45a"]["supporting_family_count"],
                "input_text": text, "concentrated_fastpath": concentrated,
                "speech_act": pragmatic_detail["speech_act"], "response_obligation": pragmatic_detail["response_obligation"],
                "effective_action": pragmatic_detail["effective_action"], "parse_status": pragmatic_detail["parse_status"],
            })
        seal_candidate(cfg, candidate, manifest_path, predictions, traces, qwen_runtime)
    print(json.dumps({
        "status": "V43_V46_TEXT_CANDIDATES_SEALED",
        "sealed": [*deterministic_specs, *v43_sources, *v46_specs],
        "blocked": ["V45b_family_external_weight"],
        "dataset_a_labels_read": False,
    }, ensure_ascii=False))


def stage_verify(_: argparse.Namespace) -> None:
    cfg = config()
    root = resolve(str(cfg["output_root"]))
    protected = protected_hashes(cfg)
    seals: dict[str, Any] = {}
    blocked: dict[str, Any] = {}
    for version, candidates in cfg["candidates"].items():
        for candidate in candidates:
            directory = root / version / candidate
            seal = directory / "prediction_seal_receipt.json"
            if seal.is_file():
                value = json.loads(seal.read_text(encoding="utf-8"))
                require_hash(Path(str(value["prediction"]["path"])), str(value["prediction"]["sha256"]), f"{candidate} prediction")
                require_hash(Path(str(value["decision_trace"]["path"])), str(value["decision_trace"]["sha256"]), f"{candidate} trace")
                seals[candidate] = value["status"]
            else:
                receipts = list(directory.glob("*BLOCKED*RECEIPT.json"))
                if receipts:
                    blocked[candidate] = json.loads(receipts[0].read_text(encoding="utf-8")).get("status")
    print(json.dumps({
        "protocol_id": cfg["protocol_id"], "sealed_count": len(seals), "sealed": seals,
        "blocked_count": len(blocked), "blocked": blocked, "protected_files": protected,
        "evaluation_key_read": False,
    }, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run-text", "verify"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"prepare": stage_prepare, "run-text": stage_run_text, "verify": stage_verify}[args.stage](args)


if __name__ == "__main__":
    main()
