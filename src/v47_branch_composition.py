"""V47 historical/clean branch composition under the frozen V43-V56 campaign.

This runner never opens the Dataset A evaluation key.  It seals two finite
predictions: an explicitly historical diagnostic composition and a clean
composition whose accepted branch is regenerated from clean ASR text while
its rejected branch reuses only the externally frozen V41e/V41f online gate.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .metrics import normalize_text
from .v36_qwen_smart_home_selector import parse_choice, smart_home_messages
from .v43_v56_campaign import (
    ROOT,
    append_partial,
    candidate_dir,
    clean_text,
    config as master_config,
    forbidden_hits,
    git_state,
    intrinsic_text_guard,
    load_qwen,
    protected_hashes,
    read_jsonl,
    require_hash,
    seal_candidate,
    sha256_file,
    sha256_text,
    utc_now,
    write_json_new,
    write_jsonl_new,
    writer_lock,
)


CONFIG_PATH = ROOT / "configs/v47_successor_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v47_branch_composition.py"


def successor_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _strict_ids(rows: list[dict[str, Any]], expected: int, label: str) -> list[str]:
    ids = [str(row.get("row_id") or "") for row in rows]
    if len(ids) != expected or len(set(ids)) != expected or any(not row_id for row_id in ids):
        raise RuntimeError(f"{label}: invalid row IDs rows={len(ids)} unique={len(set(ids))}")
    return ids


def _map_rows(rows: list[dict[str, Any]], expected: int, label: str) -> dict[str, dict[str, Any]]:
    ids = _strict_ids(rows, expected, label)
    return {row_id: row for row_id, row in zip(ids, rows, strict=True)}


def majority_action(votes: Iterable[str], priority: list[str]) -> tuple[str, dict[str, int]]:
    counts = Counter(str(value) for value in votes)
    if not counts:
        raise ValueError("at least one action vote is required")
    unknown = set(counts) - set(priority)
    if unknown:
        raise ValueError(f"unknown actions: {sorted(unknown)}")
    action = min(counts, key=lambda value: (-counts[value], priority.index(value)))
    return action, dict(sorted(counts.items()))


def select_clean_accepted(v5_text: str, fire_text: str, choice: int | None) -> tuple[str, str]:
    """Apply frozen deterministic guards and the constrained selector choice."""
    v5 = clean_text(v5_text)
    fire, fire_reasons = intrinsic_text_guard(fire_text)
    if fire_reasons:
        return v5, "firered_guard_fallback_clean_v5"
    if not normalize_text(v5):
        return fire, "empty_clean_v5_choose_firered"
    if normalize_text(v5) == normalize_text(fire):
        return fire, "normalized_equal_choose_firered"
    if choice == 0:
        return v5, "qwen_choice_clean_v5"
    if choice == 1:
        return fire, "qwen_choice_firered"
    return v5, "selector_failure_fallback_clean_v5"


def _input_paths(cfg: dict[str, Any]) -> dict[str, tuple[Path, str]]:
    history = cfg["V47_history"]
    clean = cfg["V47_clean"]
    accepted = history["accepted_branch"]
    rejected = history["rejected_branch"]
    clean_accepted = clean["accepted_branch"]
    clean_rejected = clean["rejected_branch"]
    master = cfg["master_protocol"]
    return {
        "master_protocol": (resolve_path(master["path"]), str(master["sha256"])),
        "clean_manifest": (resolve_path(cfg["clean_manifest"]["path"]), str(cfg["clean_manifest"]["sha256"])),
        "v5_decisions": (resolve_path(cfg["v5_decisions"]["path"]), str(cfg["v5_decisions"]["sha256"])),
        "historical_v36_selection": (resolve_path(accepted["path"]), str(accepted["sha256"])),
        "historical_v36_receipt": (resolve_path(accepted["receipt"]), str(accepted["receipt_sha256"])),
        "historical_p0n_oof": (resolve_path(rejected["path"]), str(rejected["sha256"])),
        "historical_p0n_receipt": (resolve_path(rejected["receipt"]), str(rejected["receipt_sha256"])),
        "historical_p0n_policy": (resolve_path(rejected["policy"]), str(rejected["policy_sha256"])),
        "v36_selector_source": (resolve_path(clean_accepted["selector_source"]), str(clean_accepted["selector_source_sha256"])),
        "v36_selector_protocol": (resolve_path(clean_accepted["selector_protocol"]), str(clean_accepted["selector_protocol_sha256"])),
        "qwen_weight": (
            resolve_path(clean_accepted["model_dir"]) / str(clean_accepted["model_weight"]),
            str(clean_accepted["model_weight_sha256"]),
        ),
        "v41f_trace": (resolve_path(clean_rejected["trace"]), str(clean_rejected["trace_sha256"])),
        "v41f_seal_receipt": (resolve_path(clean_rejected["seal_receipt"]), str(clean_rejected["seal_receipt_sha256"])),
    }


def _audit_inputs(cfg: dict[str, Any], master: dict[str, Any]) -> dict[str, Any]:
    if str(master["protocol_id"]) != str(cfg["master_protocol"]["protocol_id"]):
        raise RuntimeError("master protocol ID drift")
    hashes = {name: require_hash(path, expected, name) for name, (path, expected) in _input_paths(cfg).items()}
    expected = int(cfg["expected_rows"])
    manifest_rows = read_jsonl(resolve_path(cfg["clean_manifest"]["path"]))
    ordered_ids = _strict_ids(manifest_rows, expected, "clean manifest")
    v5_rows = read_jsonl(resolve_path(cfg["v5_decisions"]["path"]))
    v5_map = _map_rows(v5_rows, expected, "V5 decisions")
    if set(v5_map) != set(ordered_ids):
        raise RuntimeError("V5 decision IDs do not match the clean manifest")
    historical_rows = read_jsonl(resolve_path(cfg["V47_history"]["accepted_branch"]["path"]))
    if set(_strict_ids(historical_rows, expected, "historical V36 selection")) != set(ordered_ids):
        raise RuntimeError("historical V36 IDs do not match")
    v41f_rows = read_jsonl(resolve_path(cfg["V47_clean"]["rejected_branch"]["trace"]))
    v41f_map = _map_rows(v41f_rows, expected, "V41f trace")
    if set(v41f_map) != set(ordered_ids):
        raise RuntimeError("V41f trace IDs do not match")
    mismatch = [
        row_id for row_id in ordered_ids
        if bool(v41f_map[row_id].get("v5_rejected")) != bool(v5_map[row_id].get("v5_rejected"))
    ]
    if mismatch:
        raise RuntimeError(f"V41f/V5 decision mismatch: {mismatch[:3]}")
    v41f_receipt = json.loads(resolve_path(cfg["V47_clean"]["rejected_branch"]["seal_receipt"]).read_text(encoding="utf-8"))
    required_status = str(cfg["V47_clean"]["rejected_branch"]["required_external_status"])
    if str(v41f_receipt.get("verified_external_status")) != required_status:
        raise RuntimeError("V41f external gate status mismatch")
    p0n = load_p0n_consensus(cfg, set(row_id for row_id in ordered_ids if bool(v5_map[row_id].get("v5_rejected"))))
    forbidden = {str(value).lower() for value in master["forbidden_prediction_fields"]}
    source_hits = forbidden_hits(manifest_rows, forbidden)
    if source_hits:
        raise RuntimeError(f"clean manifest forbidden fields: {source_hits}")
    return {
        "source_hashes": hashes,
        "rows": expected,
        "v5_accepted": sum(not bool(v5_map[row_id].get("v5_rejected")) for row_id in ordered_ids),
        "v5_rejected": sum(bool(v5_map[row_id].get("v5_rejected")) for row_id in ordered_ids),
        "p0n_consensus_actions": dict(sorted(Counter(value[0] for value in p0n.values()).items())),
        "v41f_presence_accepted_on_v5_rejected": sum(
            bool(v41f_map[row_id].get("presence_accepted")) and bool(v5_map[row_id].get("v5_rejected"))
            for row_id in ordered_ids
        ),
        "forbidden_field_hits": source_hits,
        "dataset_a_labels_read": False,
        "evaluation_key_read": False,
    }


def load_p0n_consensus(cfg: dict[str, Any], rejected_ids: set[str]) -> dict[str, tuple[str, dict[str, int]]]:
    spec = cfg["V47_history"]["rejected_branch"]
    wanted_candidate = str(spec["candidate"])
    wanted_seeds = {str(value) for value in spec["seeds"]}
    votes: dict[str, dict[str, str]] = defaultdict(dict)
    with resolve_path(spec["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"candidate", "seed", "row_id", "selected_action"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise RuntimeError("P0n OOF schema is missing required fields")
        for row in reader:
            if str(row["candidate"]) != wanted_candidate:
                continue
            seed = str(row["seed"])
            row_id = str(row["row_id"])
            if seed not in wanted_seeds or row_id not in rejected_ids:
                raise RuntimeError(f"unexpected P0n candidate row: {row_id}/{seed}")
            if seed in votes[row_id]:
                raise RuntimeError(f"duplicate P0n vote: {row_id}/{seed}")
            votes[row_id][seed] = str(row["selected_action"])
    if set(votes) != rejected_ids:
        raise RuntimeError(f"P0n rejected row coverage mismatch: {len(votes)} vs {len(rejected_ids)}")
    priority = [str(value) for value in spec["tie_priority"]]
    output: dict[str, tuple[str, dict[str, int]]] = {}
    for row_id, by_seed in votes.items():
        if set(by_seed) != wanted_seeds:
            raise RuntimeError(f"P0n seed coverage mismatch: {row_id}")
        output[row_id] = majority_action(by_seed.values(), priority)
    return output


def _pair_key(v5_text: str, fire_text: str) -> str:
    return sha256_text(json.dumps([v5_text, fire_text], ensure_ascii=False, separators=(",", ":")))


def _clean_selector_requests(
    manifest_rows: list[dict[str, Any]], v5_map: dict[str, dict[str, Any]]
) -> dict[str, dict[str, str]]:
    requests: dict[str, dict[str, str]] = {}
    for row in manifest_rows:
        row_id = str(row["row_id"])
        if bool(v5_map[row_id].get("v5_rejected")):
            continue
        candidates = dict(row["candidates"])
        v5_text = clean_text(candidates.get("v5"))
        fire_text, reasons = intrinsic_text_guard(candidates.get("firered_raw"))
        if reasons or not normalize_text(v5_text) or normalize_text(v5_text) == normalize_text(fire_text):
            continue
        key = _pair_key(v5_text, fire_text)
        current = {"pair_key": key, "v5_text": v5_text, "firered_text": fire_text}
        if key in requests and requests[key] != current:
            raise RuntimeError("clean selector pair hash collision")
        requests[key] = current
    return requests


def _generate_choice_batch(
    model: Any, tokenizer: Any, torch: Any, cfg: dict[str, Any], pairs: list[dict[str, str]]
) -> list[str]:
    spec = cfg["V47_clean"]["accepted_branch"]
    rendered = [
        tokenizer.apply_chat_template(
            smart_home_messages(pair["v5_text"], pair["firered_text"]),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(spec["enable_thinking"]),
        )
        for pair in pairs
    ]
    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(spec["max_input_tokens"]),
    ).to(str(master_config()["qwen"]["device"]))
    width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(spec["max_new_tokens"]),
            do_sample=bool(spec["do_sample"]),
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def run_clean_selector_cache(
    cfg: dict[str, Any], requests: dict[str, dict[str, str]]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    master = master_config()
    root = resolve_path(master["output_root"]) / "v47" / "shared_clean_v36_qwen_cache"
    partial = root / "clean_v36_choices.partial.jsonl"
    sealed = root / "clean_v36_choices_sealed.jsonl"
    receipt_path = root / "prediction_seal_receipt.json"
    expected_keys = set(requests)
    if sealed.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require_hash(sealed, str(receipt["prediction"]["sha256"]), "V47 clean selector cache")
        rows = read_jsonl(sealed)
        mapping = {str(row["pair_key"]): row for row in rows}
        if set(mapping) != expected_keys or len(mapping) != len(rows):
            raise RuntimeError("sealed V47 clean selector cache coverage drift")
        for key, request in requests.items():
            if str(mapping[key].get("v5_text_sha256")) != sha256_text(request["v5_text"]):
                raise RuntimeError("sealed V47 clean selector V5 input drift")
            if str(mapping[key].get("firered_text_sha256")) != sha256_text(request["firered_text"]):
                raise RuntimeError("sealed V47 clean selector FireRed input drift")
        return mapping, dict(receipt["runtime"])
    if sealed.exists() or receipt_path.exists():
        raise RuntimeError("partial sealed V47 clean selector cache state")
    completed: dict[str, dict[str, Any]] = {}
    if partial.is_file():
        for row in read_jsonl(partial):
            key = str(row.get("pair_key") or "")
            if key not in requests or key in completed:
                raise RuntimeError("invalid V47 clean selector partial key")
            request = requests[key]
            if str(row.get("v5_text_sha256")) != sha256_text(request["v5_text"]):
                raise RuntimeError("V47 clean selector partial V5 drift")
            if str(row.get("firered_text_sha256")) != sha256_text(request["firered_text"]):
                raise RuntimeError("V47 clean selector partial FireRed drift")
            completed[key] = row
    pending = [requests[key] for key in sorted(expected_keys - set(completed))]
    started = time.perf_counter()
    peak_rss = 0
    peak_vram = 0
    global_error = ""
    model = tokenizer = torch = None
    with writer_lock(root, "V47_CLEAN_QWEN_ACTIVE_WRITER.lock"):
        try:
            if pending:
                try:
                    model, tokenizer, torch = load_qwen(master)
                    torch.manual_seed(int(master["runtime"]["seed"]))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(master["runtime"]["seed"]))
                        torch.cuda.reset_peak_memory_stats()
                except Exception as exc:
                    global_error = f"{type(exc).__name__}:{exc}"
            try:
                import psutil
                process = psutil.Process()
            except Exception:
                process = None
            batch_size = int(cfg["V47_clean"]["accepted_branch"]["batch_size"])
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                batch_started = time.perf_counter()
                if model is None:
                    raw_outputs = ["" for _ in batch]
                    errors = [global_error or "model_unavailable" for _ in batch]
                else:
                    try:
                        raw_outputs = _generate_choice_batch(model, tokenizer, torch, cfg, batch)
                        errors = ["" for _ in batch]
                    except Exception as exc:
                        raw_outputs = ["" for _ in batch]
                        errors = [f"{type(exc).__name__}:{exc}" for _ in batch]
                elapsed_ms = 1000.0 * (time.perf_counter() - batch_started) / max(1, len(batch))
                records: list[dict[str, Any]] = []
                for request, raw, error in zip(batch, raw_outputs, errors, strict=True):
                    choice, parse_error = parse_choice(raw) if not error else (None, "runtime_error")
                    record = {
                        "pair_key": request["pair_key"],
                        "v5_text_sha256": sha256_text(request["v5_text"]),
                        "firered_text_sha256": sha256_text(request["firered_text"]),
                        "choice": choice,
                        "parse_status": "valid" if choice is not None else str(parse_error or "invalid"),
                        "runtime_error": error,
                        "elapsed_ms_per_item": elapsed_ms,
                    }
                    records.append(record)
                    completed[str(request["pair_key"])] = record
                append_partial(partial, records)
                if process is not None:
                    peak_rss = max(peak_rss, int(process.memory_info().rss))
                print(json.dumps({"stage": "v47_clean_qwen", "done": len(completed), "total": len(requests)}, ensure_ascii=False), flush=True)
            ordered = [completed[key] for key in sorted(expected_keys)]
            if len(ordered) != len(requests):
                raise RuntimeError("V47 clean selector cache incomplete")
            prediction_sha = write_jsonl_new(sealed, ordered)
            if torch is not None and torch.cuda.is_available():
                peak_vram = int(torch.cuda.max_memory_allocated())
            all_runtime_failed = bool(ordered) and all(bool(row["runtime_error"]) for row in ordered)
            effective_global_error = global_error
            if all_runtime_failed and not effective_global_error:
                distinct_errors = sorted({str(row["runtime_error"]) for row in ordered})
                effective_global_error = "all_selector_batches_failed:" + "|".join(distinct_errors[:3])
            runtime = {
                "seconds_this_invocation": time.perf_counter() - started,
                "unique_pair_count": len(requests),
                "resumed_pairs": len(requests) - len(pending),
                "new_pairs": len(pending),
                "valid_choices": sum(row["choice"] in {0, 1} for row in ordered),
                "invalid_or_runtime_fallbacks": sum(row["choice"] not in {0, 1} for row in ordered),
                "peak_allocated_vram_bytes": peak_vram,
                "peak_rss_bytes": peak_rss,
                "global_model_error": effective_global_error or None,
            }
            write_json_new(receipt_path, {
                "schema_version": 1,
                "artifact_type": "V47_CLEAN_V36_QWEN_CACHE_SEAL",
                "status": "CLEAN_V36_CHOICES_SEALED_BEFORE_A_LABEL_JOIN" if not effective_global_error else "GLOBAL_MODEL_FAILURE_ATOMIC_V5_FALLBACK_CACHE_SEALED",
                "created_at": utc_now(),
                "successor_protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
                "model_weight_sha256": cfg["V47_clean"]["accepted_branch"]["model_weight_sha256"],
                "prediction": {"path": str(sealed), "sha256": prediction_sha, "rows": len(ordered)},
                "runtime": runtime,
                "dataset_a_labels_read": False,
                "evaluation_key_read": False,
                "protected_files": protected_hashes(master),
                "git": git_state(),
            })
            return {str(row["pair_key"]): row for row in ordered}, runtime
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()


def _load_campaign_inputs(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    expected = int(cfg["expected_rows"])
    manifest = read_jsonl(resolve_path(cfg["clean_manifest"]["path"]))
    ids = _strict_ids(manifest, expected, "clean manifest")
    v5_map = _map_rows(read_jsonl(resolve_path(cfg["v5_decisions"]["path"])), expected, "V5 decisions")
    v41f_map = _map_rows(read_jsonl(resolve_path(cfg["V47_clean"]["rejected_branch"]["trace"])), expected, "V41f trace")
    if set(ids) != set(v5_map) or set(ids) != set(v41f_map):
        raise RuntimeError("V47 input row set mismatch")
    return manifest, v5_map, v41f_map


def _history_candidate(
    cfg: dict[str, Any], manifest: list[dict[str, Any]], v5_map: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    expected = int(cfg["expected_rows"])
    selection = _map_rows(
        read_jsonl(resolve_path(cfg["V47_history"]["accepted_branch"]["path"])), expected, "historical V36 selection"
    )
    rejected_ids = {row_id for row_id, row in v5_map.items() if bool(row.get("v5_rejected"))}
    p0n = load_p0n_consensus(cfg, rejected_ids)
    predictions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    branch_counts: Counter[str] = Counter()
    for row in manifest:
        row_id = str(row["row_id"])
        candidates = dict(row["candidates"])
        if not bool(v5_map[row_id].get("v5_rejected")):
            source = selection[row_id]
            content = clean_text(source.get("selected_text"))
            action = "historical_v36_accepted"
            detail = {
                "historical_selected_source": str(source.get("selected_source") or ""),
                "historical_selection_status": str(source.get("selection_status") or ""),
                "p0n_action": "not_applicable",
                "p0n_vote_counts": {},
                "guard_reasons": [],
            }
        else:
            p0n_action, vote_counts = p0n[row_id]
            reasons: list[str] = []
            if p0n_action == "reject":
                content = ""
            elif p0n_action == "firered_raw":
                content, reasons = intrinsic_text_guard(candidates.get("firered_raw"))
                if reasons:
                    content = ""
            elif p0n_action == "separated_track":
                content, reasons = intrinsic_text_guard(candidates.get("separated_firered"))
                if reasons:
                    content = ""
            else:
                raise RuntimeError(f"unknown P0n action: {p0n_action}")
            action = f"historical_p0n_{p0n_action}"
            detail = {
                "historical_selected_source": "not_applicable",
                "historical_selection_status": "not_applicable",
                "p0n_action": p0n_action,
                "p0n_vote_counts": vote_counts,
                "guard_reasons": reasons,
            }
        branch_counts[action] += 1
        predictions.append({"row_id": row_id, "content": content})
        traces.append({
            "row_id": row_id,
            "v5_rejected": bool(v5_map[row_id].get("v5_rejected")),
            "branch": action,
            "evidence_scope": "historical_diagnostic_only_not_B_clean",
            **detail,
        })
    runtime = {
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "branch_counts": dict(sorted(branch_counts.items())),
        "historical_a_derived_action_model": True,
        "dataset_a_labels_read_during_this_run": False,
        "evaluation_key_read": False,
    }
    return predictions, traces, runtime


def _clean_candidate(
    cfg: dict[str, Any], manifest: list[dict[str, Any]], v5_map: dict[str, dict[str, Any]], v41f_map: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    requests = _clean_selector_requests(manifest, v5_map)
    choices, selector_runtime = run_clean_selector_cache(cfg, requests)
    global_fallback = bool(selector_runtime.get("global_model_error"))
    predictions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    branch_counts: Counter[str] = Counter()
    for row in manifest:
        row_id = str(row["row_id"])
        candidates = dict(row["candidates"])
        v5_text = clean_text(candidates.get("v5"))
        fire_text, fire_reasons = intrinsic_text_guard(candidates.get("firered_raw"))
        rejected = bool(v5_map[row_id].get("v5_rejected"))
        if global_fallback:
            content = v5_text
            branch = "global_model_failure_atomic_clean_v5"
            selector_status = "global_failure"
            selector_choice = None
            presence_accepted = False
        elif not rejected:
            if fire_reasons or not normalize_text(v5_text) or normalize_text(v5_text) == normalize_text(fire_text):
                selector_choice = None
                selector_status = "deterministic_guard"
            else:
                record = choices[_pair_key(v5_text, fire_text)]
                selector_choice = record.get("choice")
                selector_status = str(record.get("parse_status") or "")
            content, branch = select_clean_accepted(v5_text, fire_text, selector_choice)
            presence_accepted = False
        else:
            presence_accepted = bool(v41f_map[row_id].get("presence_accepted"))
            if presence_accepted and not fire_reasons:
                content = fire_text
                branch = "v41f_external_gate_guarded_firered_rescue"
            else:
                content = ""
                branch = "v41f_external_gate_preserve_reject" if not presence_accepted else "v41f_gate_guard_failure_preserve_reject"
            selector_choice = None
            selector_status = "not_applicable_rejected_branch"
        branch_counts[branch] += 1
        predictions.append({"row_id": row_id, "content": content})
        traces.append({
            "row_id": row_id,
            "v5_rejected": rejected,
            "branch": branch,
            "selector_choice": selector_choice,
            "selector_status": selector_status,
            "presence_accepted": presence_accepted,
            "guard_reasons": fire_reasons,
            "global_fallback_to_clean_v5": global_fallback,
            "evidence_scope": "competition_clean_candidate_external_gate_frozen",
        })
    runtime = {
        "successor_protocol_sha256": sha256_file(CONFIG_PATH),
        "branch_counts": dict(sorted(branch_counts.items())),
        "selector_runtime": selector_runtime,
        "global_fallback_to_clean_v5": global_fallback,
        "commands_from_dev_used": False,
        "dataset_a_labels_read_during_this_run": False,
        "evaluation_key_read": False,
    }
    return predictions, traces, runtime


def stage_prepare(_: argparse.Namespace) -> None:
    cfg = successor_config()
    master = master_config()
    root = resolve_path(master["output_root"]) / "v47"
    receipt_path = root / "V47_SUCCESSOR_FREEZE_RECEIPT.json"
    runner_receipt_path = root / "V47_RUNNER_FREEZE_RECEIPT.json"
    with writer_lock(root, "V47_SUCCESSOR_PREPARE_ACTIVE_WRITER.lock"):
        audit = _audit_inputs(cfg, master)
        payload = {
            "schema_version": 1,
            "artifact_type": "V47_SUCCESSOR_FREEZE_RECEIPT",
            "status": "V47_HISTORY_AND_CLEAN_RULES_FROZEN_BEFORE_PREDICTIONS_AND_A_LABEL_JOIN",
            "created_at": utc_now(),
            "successor_protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "master_protocol": {"path": str(resolve_path(cfg["master_protocol"]["path"])), "sha256": cfg["master_protocol"]["sha256"]},
            "candidates": ["V47_history", "V47_clean"],
            "audit": audit,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "protected_files": protected_hashes(master),
            "git": git_state(),
        }
        if receipt_path.is_file():
            current = json.loads(receipt_path.read_text(encoding="utf-8"))
            for key in ("status", "successor_protocol", "master_protocol", "candidates", "audit", "protected_files"):
                if current.get(key) != payload.get(key):
                    raise RuntimeError(f"V47 successor freeze receipt drift: {key}")
        else:
            write_json_new(receipt_path, payload)
        runner_payload = {
            "schema_version": 1,
            "artifact_type": "V47_RUNNER_FREEZE_RECEIPT",
            "status": "V47_RUNNER_AND_TESTS_FROZEN_BEFORE_PREDICTION_GENERATION",
            "created_at": utc_now(),
            "successor_protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
            "tests": {"path": str(TEST_PATH), "sha256": sha256_file(TEST_PATH)},
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "protected_files": protected_hashes(master),
            "git": git_state(),
        }
        if runner_receipt_path.is_file():
            current = json.loads(runner_receipt_path.read_text(encoding="utf-8"))
            for key in ("status", "successor_protocol", "runner", "tests", "protected_files"):
                if current.get(key) != runner_payload.get(key):
                    raise RuntimeError(f"V47 runner freeze receipt drift: {key}")
        else:
            write_json_new(runner_receipt_path, runner_payload)
    print(json.dumps({"status": payload["status"], **audit}, ensure_ascii=False))


def stage_run(_: argparse.Namespace) -> None:
    cfg = successor_config()
    master = master_config()
    root = resolve_path(master["output_root"]) / "v47"
    freeze_path = root / "V47_SUCCESSOR_FREEZE_RECEIPT.json"
    runner_freeze_path = root / "V47_RUNNER_FREEZE_RECEIPT.json"
    if not freeze_path.is_file():
        raise RuntimeError("run V47 prepare before V47 run")
    if not runner_freeze_path.is_file():
        raise RuntimeError("missing V47 runner freeze receipt")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    runner_freeze = json.loads(runner_freeze_path.read_text(encoding="utf-8"))
    require_hash(CONFIG_PATH, str(freeze["successor_protocol"]["sha256"]), "frozen V47 successor protocol")
    require_hash(RUNNER_PATH, str(runner_freeze["runner"]["sha256"]), "frozen V47 runner")
    require_hash(TEST_PATH, str(runner_freeze["tests"]["sha256"]), "frozen V47 tests")
    _audit_inputs(cfg, master)
    manifest, v5_map, v41f_map = _load_campaign_inputs(cfg)
    manifest_path = resolve_path(cfg["clean_manifest"]["path"])
    history_predictions, history_traces, history_runtime = _history_candidate(cfg, manifest, v5_map)
    history_receipt = seal_candidate(master, "V47_history", manifest_path, history_predictions, history_traces, history_runtime)
    clean_predictions, clean_traces, clean_runtime = _clean_candidate(cfg, manifest, v5_map, v41f_map)
    clean_receipt = seal_candidate(master, "V47_clean", manifest_path, clean_predictions, clean_traces, clean_runtime)
    print(json.dumps({
        "status": "V47_HISTORY_AND_CLEAN_PREDICTIONS_SEALED",
        "history": history_receipt["status"],
        "clean": clean_receipt["status"],
        "dataset_a_labels_read": False,
        "evaluation_key_read": False,
    }, ensure_ascii=False))


def stage_verify(_: argparse.Namespace) -> None:
    cfg = successor_config()
    master = master_config()
    root = resolve_path(master["output_root"]) / "v47"
    freeze_path = root / "V47_SUCCESSOR_FREEZE_RECEIPT.json"
    runner_freeze_path = root / "V47_RUNNER_FREEZE_RECEIPT.json"
    if not freeze_path.is_file():
        raise RuntimeError("missing V47 successor freeze receipt")
    if not runner_freeze_path.is_file():
        raise RuntimeError("missing V47 runner freeze receipt")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    runner_freeze = json.loads(runner_freeze_path.read_text(encoding="utf-8"))
    require_hash(CONFIG_PATH, str(freeze["successor_protocol"]["sha256"]), "V47 successor protocol")
    require_hash(RUNNER_PATH, str(runner_freeze["runner"]["sha256"]), "V47 runner")
    require_hash(TEST_PATH, str(runner_freeze["tests"]["sha256"]), "V47 tests")
    expected = int(cfg["expected_rows"])
    forbidden = {str(value).lower() for value in master["forbidden_prediction_fields"]}
    result: dict[str, Any] = {}
    for candidate in ("V47_history", "V47_clean"):
        directory = candidate_dir(master, candidate)
        receipt_path = directory / "prediction_seal_receipt.json"
        if not receipt_path.is_file():
            raise RuntimeError(f"missing V47 candidate seal: {candidate}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        predictions_path = Path(str(receipt["prediction"]["path"]))
        trace_path = Path(str(receipt["decision_trace"]["path"]))
        require_hash(predictions_path, str(receipt["prediction"]["sha256"]), f"{candidate} predictions")
        require_hash(trace_path, str(receipt["decision_trace"]["sha256"]), f"{candidate} trace")
        predictions = read_jsonl(predictions_path)
        traces = read_jsonl(trace_path)
        ids = _strict_ids(predictions, expected, f"{candidate} predictions")
        trace_ids = _strict_ids(traces, expected, f"{candidate} traces")
        if ids != trace_ids or any(set(row) != {"row_id", "content"} for row in predictions):
            raise RuntimeError(f"{candidate} strict final mismatch")
        hits = forbidden_hits([*predictions, *traces], forbidden)
        if hits:
            raise RuntimeError(f"{candidate} forbidden fields: {hits}")
        result[candidate] = {
            "rows": len(predictions),
            "unique_row_ids": len(set(ids)),
            "nonempty_outputs": sum(bool(normalize_text(str(row["content"]))) for row in predictions),
            "prediction_sha256": sha256_file(predictions_path),
            "trace_sha256": sha256_file(trace_path),
            "forbidden_field_hits": hits,
        }
    print(json.dumps({
        "status": "V47_SEALS_VERIFIED",
        "candidates": result,
        "protected_files": protected_hashes(master),
        "dataset_a_labels_read": False,
        "evaluation_key_read": False,
    }, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run", "verify"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"prepare": stage_prepare, "run": stage_run, "verify": stage_verify}[args.stage](args)


if __name__ == "__main__":
    main()
