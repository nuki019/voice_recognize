"""V42a: rejection-only semantic intent gate over already sealed ASR texts.

``prepare`` and ``run`` never read Dataset A labels.  ``evaluate-once`` is the
only label-reading stage and is unavailable until the Qwen decisions and all
three candidate predictions have been sealed.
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
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .metrics import cer_counts, normalize_text
from .v35_qwen_constrained_selector import bootstrap_metrics, load_clusters, summarize_candidate


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v42a_qwen35_intent_gate.json"
SOURCE_KEYS = ("v5", "firered_raw", "v41g")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve(value: str) -> Path:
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
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_once(path: Path, payload: dict[str, Any]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return sha256_file(path)


def write_jsonl_once(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite sealed artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv_once(path: Path, rows: list[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    fields = list(rows[0]) if rows else []
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


@contextmanager
def writer_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "V42A_ACTIVE_WRITER.lock"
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
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()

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
    values = {}
    for name, expected in cfg["protected_files"].items():
        values[name] = require_hash(resolve(name), str(expected), f"protected file {name}")
    return values


def forbidden_hits(rows: list[dict[str, Any]], forbidden: set[str]) -> list[str]:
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


def validate_row_set(maps: dict[str, dict[str, str]], expected_rows: int) -> list[str]:
    sets = {key: set(values) for key, values in maps.items()}
    if any(len(values) != expected_rows for values in sets.values()):
        raise RuntimeError(f"unexpected source row counts: { {key: len(value) for key, value in sets.items()} }")
    first = sets[SOURCE_KEYS[0]]
    if any(values != first for values in sets.values()):
        raise RuntimeError("source row ID sets differ")
    return sorted(first, key=lambda value: int(value.rsplit("_", 1)[-1]))


def load_sources(cfg: dict[str, Any]) -> tuple[list[str], dict[str, dict[str, str]]]:
    maps: dict[str, dict[str, str]] = {}
    for source in SOURCE_KEYS:
        spec = cfg["sources"][source]
        path = resolve(str(spec["path"]))
        require_hash(path, str(spec["sha256"]), f"source {source}")
        field = str(spec["field"])
        rows = read_jsonl(path)
        current: dict[str, str] = {}
        for row in rows:
            row_id = str(row["row_id"])
            if row_id in current:
                raise RuntimeError(f"duplicate {source} row: {row_id}")
            current[row_id] = str(row.get(field) or "").strip()
        maps[source] = current
    return validate_row_set(maps, int(cfg["data_boundary"]["expected_rows"])), maps


def stage_prepare(_: argparse.Namespace) -> None:
    cfg = config()
    out = resolve(str(cfg["output_root"]))
    manifest = out / "neutral_three_source_manifest.jsonl"
    receipt = out / "V42A_PREPARE_RECEIPT.json"
    if manifest.exists() or receipt.exists():
        raise FileExistsError("V42a prepare artifacts already exist")
    with writer_lock(out):
        for name, spec in cfg["source_receipts"].items():
            require_hash(resolve(str(spec["path"])), str(spec["sha256"]), f"source receipt {name}")
        model = cfg["model"]
        require_hash(resolve(str(model["verification_receipt"])), str(model["verification_receipt_sha256"]), "Qwen verification receipt")
        require_hash(resolve(str(model["local_dir"])) / str(model["weight_file"]), str(model["weight_sha256"]), "Qwen weight")
        row_ids, maps = load_sources(cfg)
        rows = [{"row_id": row_id, "source_outputs": {key: maps[key][row_id] for key in SOURCE_KEYS}} for row_id in row_ids]
        forbidden = {str(value).lower() for value in cfg["data_boundary"]["neutral_manifest_forbidden_fields"]}
        hits = forbidden_hits(rows, forbidden)
        if hits:
            raise RuntimeError(f"neutral manifest contains forbidden fields: {hits}")
        manifest_sha = write_jsonl_once(manifest, rows)
        write_json_once(receipt, {
            "artifact_type": "V42A_NEUTRAL_PREPARE_RECEIPT",
            "status": "NEUTRAL_THREE_SOURCE_MANIFEST_FROZEN",
            "created_at": utc_now(),
            "protocol_id": cfg["protocol_id"],
            "protocol_sha256": sha256_file(CONFIG_PATH),
            "rows": len(rows),
            "nonempty_by_source": {key: sum(bool(maps[key][row_id]) for row_id in row_ids) for key in SOURCE_KEYS},
            "unique_nonempty_strings": len({maps[key][row_id] for key in SOURCE_KEYS for row_id in row_ids if maps[key][row_id]}),
            "manifest": {"path": str(manifest), "sha256": manifest_sha},
            "forbidden_field_hits": hits,
            "dataset_a_labels_read": False,
            "dataset_a_audio_rerun": False,
            "prompt_hash": sha256_text(json.dumps(cfg["prompt"], ensure_ascii=False, sort_keys=True)),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def prompt_messages(cfg: dict[str, Any], utterance: str) -> list[dict[str, str]]:
    policy = cfg["prompt"]
    return [
        {"role": "system", "content": str(policy["system"])},
        {"role": "user", "content": str(policy["user_template"]).format(utterance=utterance)},
    ]


def parse_action(raw: str) -> str:
    value = re.sub(r"\s+", "", raw).upper()
    if value in {"K", "K。", "K."}:
        return "K"
    return "R"


def load_model(cfg: dict[str, Any]):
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


def generate_batch(cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, utterances: list[str]) -> list[str]:
    rendered = [tokenizer.apply_chat_template(
        prompt_messages(cfg, utterance), tokenize=False, add_generation_prompt=True,
        enable_thinking=bool(cfg["runtime"]["enable_thinking"]),
    ) for utterance in utterances]
    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(cfg["runtime"]["max_input_tokens"]),
    ).to(str(cfg["model"]["device"]))
    input_width = int(encoded.input_ids.shape[1])
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(cfg["runtime"]["max_new_tokens"]),
            do_sample=bool(cfg["runtime"]["do_sample"]),
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(generated[:, input_width:], skip_special_tokens=True)


def stage_smoke(_: argparse.Namespace) -> None:
    cfg = config()
    cases = [
        ("打开客厅灯", "K"), ("播放一首轻音乐", "K"), ("今天会下雨吗", "K"),
        ("我想听周杰伦的歌", "K"), ("国务院听取工作汇报", "R"),
        ("今天的节目到这里", "R"), ("空调那个", "R"), ("天气天气天气", "R"),
    ]
    model, tokenizer, torch = load_model(cfg)
    raw = generate_batch(cfg, model, tokenizer, torch, [text for text, _ in cases])
    rows = [{"utterance": text, "expected": expected, "raw": output, "parsed": parse_action(output)} for (text, expected), output in zip(cases, raw)]
    print(json.dumps({"rows": rows, "all_expected": all(row["expected"] == row["parsed"] for row in rows)}, ensure_ascii=False, indent=2))


def append_partial(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def stage_run(_: argparse.Namespace) -> None:
    cfg = config()
    out = resolve(str(cfg["output_root"]))
    prepare_receipt = out / "V42A_PREPARE_RECEIPT.json"
    manifest = out / "neutral_three_source_manifest.jsonl"
    partial = out / "qwen35_unique_decisions.partial.jsonl"
    unique_seal = out / "qwen35_unique_decisions_sealed.jsonl"
    predictions = out / "v42a_all_sources_predictions_sealed.jsonl"
    receipt = out / "V42A_PREDICTION_SEAL_RECEIPT.json"
    if not prepare_receipt.is_file() or receipt.exists() or unique_seal.exists() or predictions.exists():
        raise RuntimeError("V42a run requires prepare receipt and refuses to overwrite sealed artifacts")
    prepare = json.loads(prepare_receipt.read_text(encoding="utf-8"))
    require_hash(manifest, str(prepare["manifest"]["sha256"]), "neutral manifest")
    rows = read_jsonl(manifest)
    unique_texts = sorted({str(text) for row in rows for text in row["source_outputs"].values() if str(text)})
    completed: dict[str, dict[str, Any]] = {}
    if partial.exists():
        for row in read_jsonl(partial):
            key = str(row["text_sha256"])
            if key in completed or sha256_text(str(row["utterance"])) != key:
                raise RuntimeError("invalid or duplicate partial Qwen decision")
            completed[key] = row
    pending = [text for text in unique_texts if sha256_text(text) not in completed]
    batch_size = int(cfg["runtime"]["batch_size"])
    started = time.perf_counter()
    peak_rss = 0
    model = tokenizer = torch = None
    with writer_lock(out):
        try:
            model, tokenizer, torch = load_model(cfg)
            torch.manual_seed(int(cfg["runtime"]["seed"]))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                import psutil
                process = psutil.Process()
            except Exception:
                process = None
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                batch_started = time.perf_counter()
                raw_outputs = generate_batch(cfg, model, tokenizer, torch, batch)
                elapsed_ms = 1000.0 * (time.perf_counter() - batch_started)
                records = []
                for utterance, raw in zip(batch, raw_outputs):
                    records.append({
                        "text_sha256": sha256_text(utterance),
                        "utterance": utterance,
                        "action": parse_action(raw),
                        "raw_output": raw,
                        "batch_elapsed_ms_per_item": elapsed_ms / len(batch),
                    })
                append_partial(partial, records)
                for record in records:
                    completed[str(record["text_sha256"])] = record
                if process is not None:
                    peak_rss = max(peak_rss, int(process.memory_info().rss))
                done = len(completed)
                print(json.dumps({"done": done, "total": len(unique_texts), "keep": sum(item["action"] == "K" for item in completed.values())}, ensure_ascii=False), flush=True)
            ordered_decisions = [completed[sha256_text(text)] for text in unique_texts]
            unique_sha = write_jsonl_once(unique_seal, ordered_decisions)
            decision_map = {row["utterance"]: row["action"] for row in ordered_decisions}
            prediction_rows = []
            for row in rows:
                source_outputs = {key: (value if value and decision_map[str(value)] == "K" else "") for key, value in row["source_outputs"].items()}
                actions = {key: (decision_map[str(value)] if value else "R") for key, value in row["source_outputs"].items()}
                prediction_rows.append({"row_id": row["row_id"], "source_outputs": source_outputs, "gate_actions": actions})
            forbidden = {str(value).lower() for value in cfg["data_boundary"]["neutral_manifest_forbidden_fields"]}
            hits = forbidden_hits(prediction_rows, forbidden)
            if hits:
                raise RuntimeError(f"sealed prediction contains forbidden fields: {hits}")
            prediction_sha = write_jsonl_once(predictions, prediction_rows)
            runtime_s = time.perf_counter() - started
            peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
            write_json_once(receipt, {
                "artifact_type": "V42A_QWEN35_PREDICTION_SEAL_RECEIPT",
                "status": "THREE_REJECTION_ONLY_CANDIDATES_SEALED_BEFORE_LABEL_JOIN",
                "created_at": utc_now(),
                "protocol_id": cfg["protocol_id"],
                "protocol_sha256": sha256_file(CONFIG_PATH),
                "prompt_hash": sha256_text(json.dumps(cfg["prompt"], ensure_ascii=False, sort_keys=True)),
                "rows": len(prediction_rows),
                "unique_nonempty_strings": len(unique_texts),
                "unique_actions": {"K": sum(row["action"] == "K" for row in ordered_decisions), "R": sum(row["action"] == "R" for row in ordered_decisions)},
                "unique_decisions": {"path": str(unique_seal), "sha256": unique_sha},
                "prediction": {"path": str(predictions), "sha256": prediction_sha},
                "runtime": {"seconds_this_invocation": runtime_s, "resumed_unique_rows": len(unique_texts) - len(pending), "new_unique_rows": len(pending), "peak_allocated_vram_bytes": peak_vram, "peak_rss_bytes": peak_rss},
                "forbidden_field_hits": hits,
                "dataset_a_labels_read": False,
                "evaluation_key_read": False,
                "protected_files": protected_hashes(cfg),
                "git": git_state(),
            })
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()


def metrics_map(keys: list[dict[str, Any]], texts: dict[str, str]) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    for row in keys:
        row_id = str(row["row_id"])
        text = str(texts[row_id])
        if row["split"] == "pos":
            errors, chars = cer_counts(str(row["reference_text"] or ""), text)
        else:
            errors, chars = 0, 0
        values[row_id] = {"text": text, "errors": errors, "chars": chars}
    return values


def stage_evaluate_once(_: argparse.Namespace) -> None:
    cfg = config()
    out = resolve(str(cfg["output_root"]))
    seal_path = out / "V42A_PREDICTION_SEAL_RECEIPT.json"
    evaluation_receipt = out / "V42A_EVALUATION_RECEIPT.json"
    if not seal_path.is_file() or evaluation_receipt.exists():
        raise RuntimeError("V42a permits one evaluation only after a complete prediction seal")
    with writer_lock(out):
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        prediction_path = Path(str(seal["prediction"]["path"]))
        require_hash(prediction_path, str(seal["prediction"]["sha256"]), "sealed prediction")
        predictions = read_jsonl(prediction_path)
        if len(predictions) != int(cfg["data_boundary"]["expected_rows"]):
            raise RuntimeError("sealed prediction row count mismatch")
        prediction_by_id = {str(row["row_id"]): row for row in predictions}
        key_path = resolve(str(cfg["evaluation"]["evaluation_key"]))
        cluster_path = resolve(str(cfg["evaluation"]["cluster_assignments"]))
        require_hash(key_path, str(cfg["evaluation"]["evaluation_key_sha256"]), "evaluation key")
        require_hash(cluster_path, str(cfg["evaluation"]["cluster_assignments_sha256"]), "cluster assignments")
        keys = read_jsonl(key_path)
        key_ids = [str(row["row_id"]) for row in keys]
        if set(key_ids) != set(prediction_by_id):
            raise RuntimeError("evaluation and prediction row IDs differ")
        _, source_maps = load_sources(cfg)
        pos_ids = [str(row["row_id"]) for row in keys if row["split"] == "pos"]
        neg_ids = [str(row["row_id"]) for row in keys if row["split"] == "neg"]
        clusters, cluster_summary = load_clusters(cluster_path, key_ids)
        baselines = {source: metrics_map(keys, source_maps[source]) for source in SOURCE_KEYS}
        gated_texts = {source: {row_id: str(prediction_by_id[row_id]["source_outputs"][source]) for row_id in key_ids} for source in SOURCE_KEYS}
        gated = {source: metrics_map(keys, gated_texts[source]) for source in SOURCE_KEYS}
        absolute_baselines = {source: summarize_candidate(baselines[source], baselines[source], pos_ids, neg_ids) for source in SOURCE_KEYS}
        for source, expected in cfg["evaluation"]["expected_baselines"].items():
            actual = absolute_baselines[source]
            if int(actual["errors"]) != int(expected["errors"]) or int(actual["false_accepts"]) != int(expected["false_accepts"]):
                raise RuntimeError(f"baseline reproduction failed for {source}: {actual}")
        v5 = baselines["v5"]
        results: dict[str, Any] = {}
        bootstraps: dict[str, Any] = {}
        evaluation_rows: list[dict[str, Any]] = []
        for source in SOURCE_KEYS:
            source_delta = summarize_candidate(baselines[source], gated[source], pos_ids, neg_ids)
            versus_v5 = summarize_candidate(v5, gated[source], pos_ids, neg_ids)
            bootstrap_source = bootstrap_metrics(baselines[source], gated[source], set(pos_ids), set(neg_ids), clusters, int(cfg["evaluation"]["bootstrap_seed"]), int(cfg["evaluation"]["bootstrap_replicates"]))
            bootstrap_v5 = bootstrap_metrics(v5, gated[source], set(pos_ids), set(neg_ids), clusters, int(cfg["evaluation"]["bootstrap_seed"]), int(cfg["evaluation"]["bootstrap_replicates"]))
            results[source] = {"baseline": absolute_baselines[source], "gated": source_delta, "gated_versus_v5": versus_v5}
            bootstraps[source] = {"gated_minus_source_baseline": bootstrap_source, "gated_minus_v5": bootstrap_v5}
            for key in keys:
                row_id = str(key["row_id"])
                evaluation_rows.append({
                    "source": source,
                    "row_id": row_id,
                    "split": key["split"],
                    "reference_text": str(key.get("reference_text") or ""),
                    "baseline_text": baselines[source][row_id]["text"],
                    "gated_text": gated[source][row_id]["text"],
                    "gate_action": prediction_by_id[row_id]["gate_actions"][source],
                    "baseline_errors": baselines[source][row_id]["errors"],
                    "gated_errors": gated[source][row_id]["errors"],
                })
        detail_path = out / "v42a_a_evaluation_rows.csv"
        detail_sha = write_csv_once(detail_path, evaluation_rows)
        matrix_rows: list[dict[str, Any]] = []
        for source in SOURCE_KEYS:
            metric = results[source]["gated_versus_v5"]
            eligible = float(metric["rr"]) >= float(cfg["evaluation"]["minimum_rr"]) and float(metric["baseline_cer"]) - float(metric["cer"]) >= float(cfg["evaluation"]["minimum_cer_absolute_improvement_over_v5"]) and float(metric["quality_equal"]) > (0.5 * (1.0 - float(metric["baseline_cer"])) + 0.5 * float(metric["baseline_rr"]))
            matrix_rows.append({
                "created_at": utc_now(), "git_commit": seal["git"]["commit"], "protocol_id": cfg["protocol_id"],
                "source": source, "prompt_hash": seal["prompt_hash"], "model_weight_sha256": cfg["model"]["weight_sha256"],
                "cer": metric["cer"], "errors": metric["errors"], "rr": metric["rr"], "false_accepts": metric["false_accepts"],
                "quality_equal": metric["quality_equal"], "runtime_seconds": seal["runtime"]["seconds_this_invocation"],
                "peak_vram_bytes": seal["runtime"]["peak_allocated_vram_bytes"], "peak_rss_bytes": seal["runtime"]["peak_rss_bytes"],
                "decision": "A_SHADOW_DIAGNOSTIC_PASS" if eligible else "A_SHADOW_NO_GO",
            })
        matrix_path = out / "experiment_matrix.csv"
        matrix_sha = write_csv_once(matrix_path, matrix_rows)
        best = max(SOURCE_KEYS, key=lambda source: float(results[source]["gated_versus_v5"]["quality_equal"]))
        receipt_payload = {
            "artifact_type": "V42A_QWEN35_INTENT_GATE_A_SHADOW_EVALUATION",
            "status": "A_SHADOW_EVALUATED_SINGLE_FROZEN_PROMPT",
            "created_at": utc_now(),
            "protocol_id": cfg["protocol_id"],
            "labels_joined_only_after_prediction_seal": True,
            "dataset_a_label_join_count": 1,
            "baseline_reproduction": absolute_baselines,
            "results": results,
            "paired_cluster_bootstrap": bootstraps,
            "cluster_summary": cluster_summary,
            "best_equal_quality_diagnostic": best,
            "post_hoc_prompt_or_threshold_change": False,
            "detail_rows": {"path": str(detail_path), "sha256": detail_sha, "rows": len(evaluation_rows)},
            "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(matrix_rows)},
            "prediction_seal": {"path": str(seal_path), "sha256": sha256_file(seal_path)},
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
            "interpretation_boundary": "Text-only Qwen cannot determine target-speaker identity when an interfering speaker also utters a complete command or question.",
        }
        write_json_once(evaluation_receipt, receipt_payload)
        print(json.dumps(receipt_payload, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("smoke")
    sub.add_parser("run")
    sub.add_parser("evaluate-once")
    args = parser.parse_args()
    if args.command == "prepare":
        stage_prepare(args)
    elif args.command == "smoke":
        stage_smoke(args)
    elif args.command == "run":
        stage_run(args)
    else:
        stage_evaluate_once(args)


if __name__ == "__main__":
    main()
