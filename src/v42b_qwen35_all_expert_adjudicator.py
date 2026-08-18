"""V42b: one frozen Qwen prompt adjudicates all sealed text experts at once."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .metrics import cer_counts, normalize_text
from .v35_qwen_constrained_selector import bootstrap_metrics, load_clusters, summarize_candidate
from .v42a_qwen35_intent_gate import (
    forbidden_hits,
    git_state,
    load_model,
    protected_hashes,
    read_jsonl,
    require_hash,
    resolve,
    sha256_file,
    sha256_text,
    utc_now,
    write_csv_once,
    write_json_once,
    write_jsonl_once,
    writer_lock,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v42b_qwen35_all_expert_adjudicator.json"
LABELS = tuple("ABCDEFGHIJ")
CONTROL_RE = re.compile(r"<\|[^|]+\|>")
NUMBER_CHARS = set("0123456789零〇一二两三四五六七八九十百千万亿")


def config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def clean_text(value: Any) -> str:
    text = CONTROL_RE.sub("", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def rows_to_map(path: Path, expected_rows: int | None = None) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    if expected_rows is not None and len(rows) != expected_rows:
        raise RuntimeError(f"unexpected row count for {path}: {len(rows)}")
    mapping: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = str(row["row_id"])
        if row_id in mapping:
            raise RuntimeError(f"duplicate row {row_id} in {path}")
        mapping[row_id] = row
    return mapping


def load_all_sources(cfg: dict[str, Any]) -> tuple[list[str], dict[str, dict[str, str]]]:
    expected = int(cfg["data_boundary"]["expected_rows"])
    specs = cfg["inputs"]
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    for name, spec in specs.items():
        path = resolve(str(spec["path"]))
        require_hash(path, str(spec["sha256"]), f"input {name}")
        if "receipt" in spec:
            require_hash(resolve(str(spec["receipt"])), str(spec["receipt_sha256"]), f"input receipt {name}")
        loaded[name] = rows_to_map(path, int(spec["rows"]))
    row_ids = sorted(loaded["v5"], key=lambda value: int(value.rsplit("_", 1)[-1]))
    full_set = set(row_ids)
    for name in ("firered_raw", "sensevoice_small", "paraformer_large", "v32_all", "v41g"):
        if set(loaded[name]) != full_set:
            raise RuntimeError(f"row ID set mismatch for {name}")
    if not set(loaded["separated_firered"]).issubset(full_set):
        raise RuntimeError("separated FireRed contains unknown rows")
    output: dict[str, dict[str, str]] = {source: {} for source in cfg["candidate_sources"]}
    direct = ("v5", "firered_raw", "sensevoice_small", "paraformer_large", "v41g")
    for row_id in row_ids:
        for source in direct:
            spec = specs[source]
            output[source][row_id] = clean_text(loaded[source][row_id].get(str(spec["field"]), ""))
        for source, field in cfg["v32_fields"].items():
            output[source][row_id] = clean_text(loaded["v32_all"][row_id].get(str(field), ""))
        separated = loaded["separated_firered"].get(row_id, {})
        output["separated_firered"][row_id] = clean_text(separated.get(str(specs["separated_firered"]["field"]), ""))
    if any(normalize_text(output["v5"][row_id]) != normalize_text(clean_text(loaded["v32_all"][row_id].get("v5", ""))) for row_id in row_ids):
        raise RuntimeError("V5 text mismatch against V32 seal")
    if any(normalize_text(output["firered_raw"][row_id]) != normalize_text(clean_text(loaded["v32_all"][row_id].get("firered_original", ""))) for row_id in row_ids):
        raise RuntimeError("FireRed text mismatch against V32 seal")
    return row_ids, output


def shuffled_sources(cfg: dict[str, Any], row_id: str) -> list[str]:
    seed = str(cfg["runtime"]["seed"])
    return sorted(cfg["candidate_sources"], key=lambda source: hashlib.sha256(f"{seed}|{row_id}|{source}".encode("utf-8")).hexdigest())


def prompt_messages(cfg: dict[str, Any], row_id: str, candidates: dict[str, str]) -> tuple[list[dict[str, str]], dict[str, str]]:
    ordered = shuffled_sources(cfg, row_id)
    label_to_source = {LABELS[index]: source for index, source in enumerate(ordered)}
    empty = str(cfg["prompt"]["empty_marker"])
    lines = [f"候选{label}：{candidates[source] if candidates[source] else empty}" for label, source in label_to_source.items()]
    user = str(cfg["prompt"]["user_prefix"]) + "\n".join(lines)
    return [
        {"role": "system", "content": str(cfg["prompt"]["system"])},
        {"role": "user", "content": user},
    ], label_to_source


def extract_json(raw: str) -> dict[str, Any] | None:
    value = raw.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    start, end = value.find("{"), value.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        payload = json.loads(value[start:end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def text_similarity(left: str, right: str) -> float:
    left_n, right_n = normalize_text(left), normalize_text(right)
    if not left_n or not right_n:
        return 0.0
    errors = cer_counts(left_n, right_n)[0]
    return max(0.0, 1.0 - errors / max(len(left_n), len(right_n), 1))


def correction_allowed(cfg: dict[str, Any], corrected: str, candidates: dict[str, str]) -> tuple[bool, str]:
    text = clean_text(corrected)
    normalized = normalize_text(text)
    if not normalized:
        return False, "empty_correction"
    if len(normalized) > int(cfg["correction_guard"]["maximum_normalized_characters"]):
        return False, "correction_too_long"
    available = [value for value in candidates.values() if normalize_text(value)]
    if not available:
        return False, "no_nonempty_candidate"
    best_similarity = max(text_similarity(text, value) for value in available)
    if best_similarity < float(cfg["correction_guard"]["minimum_similarity_to_one_candidate"]):
        return False, "correction_not_locally_supported"
    if bool(cfg["correction_guard"]["forbid_new_number_characters"]):
        supported_numbers = set("".join(available)) & NUMBER_CHARS
        if (set(text) & NUMBER_CHARS) - supported_numbers:
            return False, "correction_introduces_number"
    return True, ""


def resolve_decision(cfg: dict[str, Any], raw: str, label_to_source: dict[str, str], candidates: dict[str, str]) -> dict[str, Any]:
    payload = extract_json(raw)
    if payload is None:
        return {"action": "reject", "content": "", "selected_source": "", "parse_status": "invalid_json"}
    action = str(payload.get("action") or "").strip().lower()
    if action == "reject":
        return {"action": "reject", "content": "", "selected_source": "", "parse_status": "ok"}
    if action == "select":
        choice = str(payload.get("choice") or "").strip().upper()
        source = label_to_source.get(choice)
        if not source or not candidates.get(source):
            return {"action": "reject", "content": "", "selected_source": "", "parse_status": "invalid_or_empty_choice"}
        return {"action": "select", "content": candidates[source], "selected_source": source, "parse_status": "ok"}
    if action == "correct":
        corrected = clean_text(payload.get("text", ""))
        allowed, reason = correction_allowed(cfg, corrected, candidates)
        if not allowed:
            return {"action": "reject", "content": "", "selected_source": "", "parse_status": reason}
        return {"action": "correct", "content": corrected, "selected_source": "qwen_correction", "parse_status": "ok"}
    return {"action": "reject", "content": "", "selected_source": "", "parse_status": "invalid_action"}


def stage_prepare(_: argparse.Namespace) -> None:
    cfg = config()
    out = resolve(str(cfg["output_root"]))
    manifest = out / "neutral_all_expert_manifest.jsonl"
    receipt = out / "V42B_PREPARE_RECEIPT.json"
    if manifest.exists() or receipt.exists():
        raise FileExistsError("V42b prepare artifacts already exist")
    with writer_lock(out):
        model = cfg["model"]
        require_hash(resolve(str(model["verification_receipt"])), str(model["verification_receipt_sha256"]), "Qwen verification receipt")
        require_hash(resolve(str(model["local_dir"])) / str(model["weight_file"]), str(model["weight_sha256"]), "Qwen weight")
        row_ids, sources = load_all_sources(cfg)
        rows = [{"row_id": row_id, "candidates": {source: sources[source][row_id] for source in cfg["candidate_sources"]}} for row_id in row_ids]
        forbidden = {str(value).lower() for value in cfg["data_boundary"]["forbidden_prediction_fields"]}
        hits = forbidden_hits(rows, forbidden)
        if hits:
            raise RuntimeError(f"neutral manifest contains forbidden fields: {hits}")
        manifest_sha = write_jsonl_once(manifest, rows)
        write_json_once(receipt, {
            "artifact_type": "V42B_ALL_EXPERT_NEUTRAL_PREPARE_RECEIPT",
            "status": "TEN_ANONYMOUS_EXPERT_OUTPUTS_FROZEN_WITH_EMPTY_VALUES_PRESERVED",
            "created_at": utc_now(), "protocol_id": cfg["protocol_id"], "protocol_sha256": sha256_file(CONFIG_PATH),
            "rows": len(rows), "candidate_sources": cfg["candidate_sources"],
            "nonempty_by_source": {source: sum(bool(sources[source][row_id]) for row_id in row_ids) for source in cfg["candidate_sources"]},
            "manifest": {"path": str(manifest), "sha256": manifest_sha}, "forbidden_field_hits": hits,
            "dataset_a_labels_read": False, "dataset_a_audio_rerun": False,
            "prompt_hash": sha256_text(json.dumps(cfg["prompt"], ensure_ascii=False, sort_keys=True)),
            "protected_files": protected_hashes(cfg), "git": git_state(),
        })


def generate_batch(cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, messages: list[list[dict[str, str]]]) -> list[str]:
    rendered = [tokenizer.apply_chat_template(item, tokenize=False, add_generation_prompt=True, enable_thinking=bool(cfg["runtime"]["enable_thinking"])) for item in messages]
    encoded = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=int(cfg["runtime"]["max_input_tokens"])).to(str(cfg["model"]["device"]))
    width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(**encoded, max_new_tokens=int(cfg["runtime"]["max_new_tokens"]), do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def stage_smoke(_: argparse.Namespace) -> None:
    cfg = config()
    cases = [
        {source: ("打开卧室灯" if index % 3 else "打开卧室的灯") for index, source in enumerate(cfg["candidate_sources"])},
        {source: ("欢迎收看今天的新闻" if index % 2 else "今天的新闻节目") for index, source in enumerate(cfg["candidate_sources"])},
        {source: ("音量小一点" if index < 6 else "") for index, source in enumerate(cfg["candidate_sources"])},
        {source: value for source, value in zip(cfg["candidate_sources"], ["灯", "那个", "", "天气", "开", "新闻", "", "温度", "节目", "不知道"])},
    ]
    expected_nonempty = [True, False, True, False]
    model, tokenizer, torch = load_model(cfg)
    prepared = [prompt_messages(cfg, f"smoke_{index:08d}", case) for index, case in enumerate(cases)]
    raw = generate_batch(cfg, model, tokenizer, torch, [item[0] for item in prepared])
    rows = []
    for index, (case, output, (_, mapping), expected) in enumerate(zip(cases, raw, prepared, expected_nonempty)):
        decision = resolve_decision(cfg, output, mapping, case)
        rows.append({"case": index, "raw": output, **decision, "expected_nonempty": expected, "matched": bool(decision["content"]) == expected})
    print(json.dumps({"rows": rows, "all_expected": all(row["matched"] for row in rows)}, ensure_ascii=False, indent=2))


def append_partial(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush(); os.fsync(handle.fileno())


def stage_run(_: argparse.Namespace) -> None:
    cfg = config(); out = resolve(str(cfg["output_root"]))
    prepare_path = out / "V42B_PREPARE_RECEIPT.json"; manifest_path = out / "neutral_all_expert_manifest.jsonl"
    partial = out / "qwen35_adjudications.partial.jsonl"; sealed = out / "qwen35_adjudications_sealed.jsonl"
    predictions = out / "v42b_predictions_sealed.jsonl"; receipt_path = out / "V42B_PREDICTION_SEAL_RECEIPT.json"
    if not prepare_path.is_file() or sealed.exists() or predictions.exists() or receipt_path.exists():
        raise RuntimeError("V42b run needs prepare and refuses to overwrite sealed artifacts")
    prepare = json.loads(prepare_path.read_text(encoding="utf-8")); require_hash(manifest_path, str(prepare["manifest"]["sha256"]), "neutral manifest")
    rows = read_jsonl(manifest_path); completed: dict[str, dict[str, Any]] = {}
    if partial.exists():
        for row in read_jsonl(partial):
            row_id = str(row["row_id"])
            if row_id in completed: raise RuntimeError("duplicate partial row")
            completed[row_id] = row
    pending = [row for row in rows if str(row["row_id"]) not in completed]
    model = tokenizer = torch = None; started = time.perf_counter(); peak_rss = 0
    with writer_lock(out):
        try:
            model, tokenizer, torch = load_model(cfg); torch.manual_seed(int(cfg["runtime"]["seed"])); torch.cuda.reset_peak_memory_stats()
            try:
                import psutil
                process = psutil.Process()
            except Exception:
                process = None
            batch_size = int(cfg["runtime"]["batch_size"])
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]; prepared = [prompt_messages(cfg, str(row["row_id"]), row["candidates"]) for row in batch]
                batch_started = time.perf_counter(); raw_outputs = generate_batch(cfg, model, tokenizer, torch, [item[0] for item in prepared]); elapsed_ms = 1000.0 * (time.perf_counter() - batch_started)
                records = []
                for row, raw, (_, mapping) in zip(batch, raw_outputs, prepared):
                    decision = resolve_decision(cfg, raw, mapping, row["candidates"])
                    records.append({"row_id": row["row_id"], "raw_output": raw, "batch_elapsed_ms_per_item": elapsed_ms / len(batch), **decision})
                append_partial(partial, records); completed.update({str(row["row_id"]): row for row in records})
                if process is not None: peak_rss = max(peak_rss, int(process.memory_info().rss))
                counts = Counter(row["action"] for row in completed.values()); print(json.dumps({"done": len(completed), "total": len(rows), "actions": counts}, ensure_ascii=False), flush=True)
            ordered = [completed[str(row["row_id"])] for row in rows]; decision_sha = write_jsonl_once(sealed, ordered)
            prediction_rows = [{"row_id": row["row_id"], "content": completed[str(row["row_id"])]["content"], "action": completed[str(row["row_id"])]["action"], "selected_source": completed[str(row["row_id"])]["selected_source"], "parse_status": completed[str(row["row_id"])]["parse_status"]} for row in rows]
            forbidden = {str(value).lower() for value in cfg["data_boundary"]["forbidden_prediction_fields"]}; hits = forbidden_hits(prediction_rows, forbidden)
            if hits: raise RuntimeError(f"sealed predictions contain forbidden fields: {hits}")
            prediction_sha = write_jsonl_once(predictions, prediction_rows); runtime_s = time.perf_counter() - started
            write_json_once(receipt_path, {
                "artifact_type": "V42B_ALL_EXPERT_QWEN35_PREDICTION_SEAL_RECEIPT", "status": "SELECT_CORRECT_REJECT_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
                "created_at": utc_now(), "protocol_id": cfg["protocol_id"], "protocol_sha256": sha256_file(CONFIG_PATH), "rows": len(rows),
                "action_counts": dict(Counter(row["action"] for row in ordered)), "parse_status_counts": dict(Counter(row["parse_status"] for row in ordered)),
                "selected_source_counts": dict(Counter(row["selected_source"] for row in ordered if row["selected_source"])),
                "adjudications": {"path": str(sealed), "sha256": decision_sha}, "prediction": {"path": str(predictions), "sha256": prediction_sha},
                "runtime": {"seconds_this_invocation": runtime_s, "resumed_rows": len(rows) - len(pending), "new_rows": len(pending), "peak_allocated_vram_bytes": int(torch.cuda.max_memory_allocated()), "peak_rss_bytes": peak_rss},
                "prompt_hash": sha256_text(json.dumps(cfg["prompt"], ensure_ascii=False, sort_keys=True)), "forbidden_field_hits": hits,
                "dataset_a_labels_read": False, "evaluation_key_read": False, "protected_files": protected_hashes(cfg), "git": git_state(),
            })
        finally:
            if model is not None: del model
            if tokenizer is not None: del tokenizer
            gc.collect()
            if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()


def metrics_map(keys: list[dict[str, Any]], texts: dict[str, str]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in keys:
        row_id = str(row["row_id"]); text = str(texts[row_id])
        errors, chars = cer_counts(str(row.get("reference_text") or ""), text) if row["split"] == "pos" else (0, 0)
        result[row_id] = {"text": text, "errors": errors, "chars": chars}
    return result


def stage_evaluate_once(_: argparse.Namespace) -> None:
    cfg = config(); out = resolve(str(cfg["output_root"])); seal_path = out / "V42B_PREDICTION_SEAL_RECEIPT.json"; receipt_path = out / "V42B_EVALUATION_RECEIPT.json"
    if not seal_path.is_file() or receipt_path.exists(): raise RuntimeError("V42b permits one evaluation after seal")
    with writer_lock(out):
        seal = json.loads(seal_path.read_text(encoding="utf-8")); prediction_path = Path(str(seal["prediction"]["path"])); require_hash(prediction_path, str(seal["prediction"]["sha256"]), "sealed prediction")
        predictions = read_jsonl(prediction_path); pred = {str(row["row_id"]): row for row in predictions}
        key_path = resolve(str(cfg["evaluation"]["evaluation_key"])); cluster_path = resolve(str(cfg["evaluation"]["cluster_assignments"])); require_hash(key_path, str(cfg["evaluation"]["evaluation_key_sha256"]), "evaluation key"); require_hash(cluster_path, str(cfg["evaluation"]["cluster_assignments_sha256"]), "clusters")
        keys = read_jsonl(key_path); row_ids = [str(row["row_id"]) for row in keys]
        if set(row_ids) != set(pred): raise RuntimeError("prediction/evaluation row mismatch")
        source_row_ids, sources = load_all_sources(cfg)
        if row_ids != source_row_ids: raise RuntimeError("source/evaluation row order mismatch")
        pos_ids = [str(row["row_id"]) for row in keys if row["split"] == "pos"]; neg_ids = [str(row["row_id"]) for row in keys if row["split"] == "neg"]
        v5 = metrics_map(keys, sources["v5"]); qwen = metrics_map(keys, {row_id: str(pred[row_id]["content"]) for row_id in row_ids})
        baseline = summarize_candidate(v5, v5, pos_ids, neg_ids); expected = cfg["evaluation"]["expected_v5"]
        if int(baseline["errors"]) != int(expected["errors"]) or int(baseline["false_accepts"]) != int(expected["false_accepts"]): raise RuntimeError("V5 reproduction failed")
        result = summarize_candidate(v5, qwen, pos_ids, neg_ids); clusters, cluster_summary = load_clusters(cluster_path, row_ids)
        bootstrap = bootstrap_metrics(v5, qwen, set(pos_ids), set(neg_ids), clusters, int(cfg["evaluation"]["bootstrap_seed"]), int(cfg["evaluation"]["bootstrap_replicates"]))
        oracle_texts: dict[str, str] = {}
        oracle_source: dict[str, str] = {}
        for key in keys:
            row_id = str(key["row_id"])
            if key["split"] == "neg": oracle_texts[row_id] = ""; oracle_source[row_id] = "reject"; continue
            candidates = [(source, sources[source][row_id]) for source in cfg["candidate_sources"] if normalize_text(sources[source][row_id])]
            if not candidates: oracle_texts[row_id] = ""; oracle_source[row_id] = "reject"; continue
            chosen = min(candidates, key=lambda item: cer_counts(str(key["reference_text"] or ""), item[1])[0])
            oracle_source[row_id], oracle_texts[row_id] = chosen
        oracle = metrics_map(keys, oracle_texts); oracle_metric = summarize_candidate(v5, oracle, pos_ids, neg_ids)
        details = []
        for key in keys:
            row_id = str(key["row_id"]); details.append({"row_id": row_id, "split": key["split"], "reference_text": str(key.get("reference_text") or ""), "v5_text": v5[row_id]["text"], "qwen_text": qwen[row_id]["text"], "qwen_action": pred[row_id]["action"], "qwen_selected_source": pred[row_id]["selected_source"], "qwen_errors": qwen[row_id]["errors"], "oracle_text": oracle[row_id]["text"], "oracle_source": oracle_source[row_id], "oracle_errors": oracle[row_id]["errors"]})
        detail_path = out / "v42b_a_evaluation_rows.csv"; detail_sha = write_csv_once(detail_path, details)
        v5_quality = float(baseline["quality_equal"]); eligible = float(result["rr"]) >= float(cfg["evaluation"]["minimum_rr"]) and float(baseline["cer"]) - float(result["cer"]) >= float(cfg["evaluation"]["minimum_cer_absolute_improvement_over_v5"]) and float(result["quality_equal"]) > v5_quality
        matrix_path = out / "experiment_matrix.csv"; matrix_sha = write_csv_once(matrix_path, [{"created_at": utc_now(), "git_commit": seal["git"]["commit"], "protocol_id": cfg["protocol_id"], "cer": result["cer"], "errors": result["errors"], "rr": result["rr"], "false_accepts": result["false_accepts"], "quality_equal": result["quality_equal"], "oracle_cer": oracle_metric["cer"], "oracle_rr": oracle_metric["rr"], "runtime_seconds": seal["runtime"]["seconds_this_invocation"], "peak_vram_bytes": seal["runtime"]["peak_allocated_vram_bytes"], "peak_rss_bytes": seal["runtime"]["peak_rss_bytes"], "decision": "A_SHADOW_DIAGNOSTIC_PASS" if eligible else "A_SHADOW_NO_GO"}])
        payload = {
            "artifact_type": "V42B_ALL_EXPERT_QWEN35_A_SHADOW_EVALUATION", "status": "A_SHADOW_DIAGNOSTIC_PASS" if eligible else "A_SHADOW_NO_GO", "created_at": utc_now(), "protocol_id": cfg["protocol_id"],
            "labels_joined_only_after_prediction_seal": True, "dataset_a_label_join_count": 1, "post_hoc_prompt_or_threshold_change": False,
            "v5": baseline, "qwen_all_expert": result, "all_candidate_label_oracle": oracle_metric, "distance_to_oracle_errors": int(result["errors"]) - int(oracle_metric["errors"]),
            "paired_cluster_bootstrap": bootstrap, "cluster_summary": cluster_summary, "action_counts": seal["action_counts"], "parse_status_counts": seal["parse_status_counts"], "selected_source_counts": seal["selected_source_counts"],
            "prediction_seal": {"path": str(seal_path), "sha256": sha256_file(seal_path)}, "details": {"path": str(detail_path), "sha256": detail_sha, "rows": len(details)}, "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha},
            "protected_files": protected_hashes(cfg), "git": git_state(), "interpretation_boundary": "All decisions are text-only. Empty expert outputs are visible, but target-speaker identity is not.",
        }
        write_json_once(receipt_path, payload); print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "smoke", "run", "evaluate-once"): sub.add_parser(command)
    args = parser.parse_args()
    if args.command == "prepare": stage_prepare(args)
    elif args.command == "smoke": stage_smoke(args)
    elif args.command == "run": stage_run(args)
    else: stage_evaluate_once(args)


if __name__ == "__main__": main()
