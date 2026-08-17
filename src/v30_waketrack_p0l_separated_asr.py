#!/usr/bin/env python3
"""P0l: reconstruct the selected target track and actually run FireRed on it.

The raw stages consume only frozen, input-derived P0k2 track/score caches and
write a label-free prediction seal.  Dataset-A labels are opened only by the
explicit ``evaluate`` stage after that seal exists.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import cer_counts, normalize_text
from src.postprocess import postprocess_text


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0l_separated_asr.json"
CONTROL_RE = re.compile(r"<\|[^|>]+\|>")
INVALID_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9%℃°。，！？、：；,.!?\- ]")
FORBIDDEN_RAW_FIELDS = {"split", "reference", "reference_text", "label", "cer", "pos", "neg"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: Any, refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise RuntimeError(f"refusing to overwrite frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]], refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise RuntimeError(f"refusing to overwrite frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def git_provenance() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(args, cwd=REPO_ROOT, text=True, encoding="utf-8", errors="replace").strip()
    status = run("git", "status", "--porcelain=v1")
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
    }


def verify(protocol_path: Path, labels: bool = False) -> dict[str, Any]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0l-separated-track-FireRed-v1":
        raise RuntimeError("unexpected P0l protocol")
    checks = {
        Path(protocol["parents"]["separation_receipt"]): protocol["parents"]["separation_receipt_sha256"],
        Path(protocol["parents"]["eres_receipt"]): protocol["parents"]["eres_receipt_sha256"],
        Path(protocol["parents"]["campp_receipt"]): protocol["parents"]["campp_receipt_sha256"],
        (REPO_ROOT / protocol["a_inputs"]["v5_neutral"]).resolve(): protocol["a_inputs"]["v5_neutral_sha256"],
    }
    if labels:
        checks.update({
            (REPO_ROOT / protocol["a_inputs"]["evaluation_key"]).resolve(): protocol["a_inputs"]["evaluation_key_sha256"],
            (REPO_ROOT / protocol["a_inputs"]["cluster_assignments"]).resolve(): protocol["a_inputs"]["cluster_assignments_sha256"],
        })
    for path, expected in checks.items():
        if not path.is_file() or sha256_file(path) != str(expected).upper():
            raise RuntimeError(f"P0l parent/input mismatch: {path}")
    return protocol


def crossfade_window(index: int, count: int, chunk_samples: int, hop: int) -> np.ndarray:
    overlap = chunk_samples - hop
    if overlap <= 0:
        return np.ones(chunk_samples, dtype=np.float32)
    phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True, dtype=np.float32)
    fade_in = np.sin(phase) ** 2
    fade_out = np.cos(phase) ** 2
    window = np.ones(chunk_samples, dtype=np.float32)
    if index > 0:
        window[:overlap] = fade_in
    if index + 1 < count:
        window[-overlap:] = fade_out
    return window


def reconstruct_track(tracks: np.ndarray, selected: np.ndarray, starts: list[int], canonical: int, peak_limit: float) -> np.ndarray:
    chunk_samples = int(tracks.shape[-1])
    hop = int(starts[1] - starts[0]) if len(starts) > 1 else chunk_samples
    output = np.zeros(canonical, dtype=np.float32)
    weight = np.zeros(canonical, dtype=np.float32)
    for chunk, start in enumerate(starts):
        end = min(canonical, start + chunk_samples)
        current = tracks[chunk, int(selected[chunk]), : end - start].astype(np.float32)
        window = crossfade_window(chunk, len(starts), chunk_samples, hop)[: end - start]
        output[start:end] += current * window
        weight[start:end] += window
    valid = weight > 1e-6
    output[valid] /= weight[valid]
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 1e-8:
        output *= min(1.0, float(peak_limit) / peak)
    return np.nan_to_num(output, copy=False).astype(np.float32)


def reconstruct(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path, labels=False)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["reconstruction_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    parent = Path(protocol["parents"]["p0k2_a_root"])
    wav_root = root / "reconstructed_wav"
    wav_root.mkdir(parents=True, exist_ok=True)
    cfg = protocol["reconstruction"]
    starts = [int(value) for value in cfg["chunk_start_samples"]]
    canonical = int(cfg["canonical_samples"])
    manifest: list[dict[str, Any]] = []
    started = time.perf_counter()
    for separation_path in sorted((parent / "separation_shards").glob("*.npz")):
        eres_path = parent / "eres_score_shards" / separation_path.name
        campp_path = parent / "campp_score_shards" / separation_path.name
        with np.load(separation_path, allow_pickle=False) as sep, np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            row_ids = sep["row_ids"].astype(str)
            tracks = sep["tracks"].astype(np.float32)
            eres_scores = eres["scores"].astype(np.float32)
            campp_scores = campp["scores"].astype(np.float32)
        if tracks.shape[0] != len(row_ids) or eres_scores.shape[:2] != tracks.shape[:2] or campp_scores.shape != eres_scores.shape:
            raise RuntimeError(f"P0l shard shape mismatch: {separation_path}")
        for local, row_id in enumerate(row_ids):
            selected = eres_scores[local].argmax(1)
            audio = reconstruct_track(tracks[local], selected, starts, canonical, float(cfg["peak_limit"]))
            rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
            destination = wav_root / f"{row_id}.wav"
            sf.write(destination, audio, int(cfg["sample_rate_hz"]), subtype=str(cfg["pcm_subtype"]))
            e_arg = eres_scores[local].argmax(1)
            c_arg = campp_scores[local].argmax(1)
            e_sorted = np.sort(eres_scores[local], axis=1)
            c_sorted = np.sort(campp_scores[local], axis=1)
            manifest.append({
                "row_id": str(row_id),
                "audio_path": str(destination),
                "audio_sha256": sha256_file(destination),
                "audio_samples": canonical,
                "rms": rms,
                "silent": rms < float(cfg["silence_rms_below"]),
                "agreement_chunks": int(np.sum(e_arg == c_arg)),
                "eres_max_median": float(np.median(np.max(eres_scores[local], axis=1))),
                "campp_max_median": float(np.median(np.max(campp_scores[local], axis=1))),
                "eres_margin_median": float(np.median(e_sorted[:, 1] - e_sorted[:, 0])),
                "campp_margin_median": float(np.median(c_sorted[:, 1] - c_sorted[:, 0])),
                "selected_tracks": [int(value) for value in selected],
            })
        print(f"P0l reconstruction {len(manifest)}/753", flush=True)
    if len(manifest) != 753 or len({row["row_id"] for row in manifest}) != 753:
        raise RuntimeError(f"expected 753 reconstructed rows, found {len(manifest)}")
    manifest_path = root / protocol["output"]["reconstruction_manifest"]
    atomic_jsonl(manifest_path, manifest, refuse_existing=True)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0L_RECONSTRUCTION_RECEIPT",
        "created_at": utc_now(),
        "status": "P0L_RECONSTRUCTION_COMPLETE",
        "rows": len(manifest),
        "selector": cfg["selector"],
        "crossfade": cfg["crossfade"],
        "silent_rows": sum(bool(row["silent"]) for row in manifest),
        "agreement_histogram": dict(Counter(str(row["agreement_chunks"]) for row in manifest)),
        "runtime_seconds": time.perf_counter() - started,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_labels_read": 0,
        "incremental_dataset_a_audio_decode": 0,
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    return receipt


def prepare_firered(code_root: Path) -> None:
    package_root = code_root / "fireredasr2s"
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def transcribe_batch(model: Any, ids: list[str], paths: list[str], candidates: list[int]) -> tuple[list[dict[str, Any]], list[int]]:
    output: list[dict[str, Any]] = []
    used: list[int] = []
    offset = 0
    while offset < len(ids):
        progressed = False
        for batch in candidates:
            size = min(int(batch), len(ids) - offset)
            try:
                values = model.transcribe(ids[offset: offset + size], paths[offset: offset + size])
                if len(values) != size:
                    raise RuntimeError(f"FireRed returned {len(values)} rows for batch {size}")
                output.extend(values)
                used.append(size)
                offset += size
                progressed = True
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if not progressed:
            raise RuntimeError("FireRed failed even at batch=1")
    return output, used


def transcribe(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path, labels=False)
    root = Path(protocol["output"]["root"])
    reconstruction_receipt = root / protocol["output"]["reconstruction_receipt"]
    if not reconstruction_receipt.is_file():
        raise RuntimeError("P0l reconstruction receipt missing")
    receipt_path = root / protocol["output"]["raw_asr_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    if not torch.cuda.is_available():
        raise RuntimeError("P0l FireRed ASR requires CUDA")
    manifest_path = root / protocol["output"]["reconstruction_manifest"]
    manifest = read_jsonl(manifest_path)
    model_cfg = protocol["models"]
    code_root = Path(model_cfg["firered_code_root"])
    model_root = Path(model_cfg["firered_model_root"])
    if git_commit(code_root) not in (None, model_cfg["firered_code_commit"]):
        raise RuntimeError("FireRed code commit mismatch")
    if git_commit(model_root) not in (None, model_cfg["firered_model_commit"]):
        raise RuntimeError("FireRed model commit mismatch")
    prepare_firered(code_root)
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    torch.manual_seed(20260816)
    torch.cuda.manual_seed_all(20260816)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    load_started = time.perf_counter()
    model = FireRedAsr2.from_pretrained("aed", str(model_root), FireRedAsr2Config(**model_cfg["decode"]))
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    smoke = model.transcribe(["non_a_warmup"], [str(Path(model_cfg["smoke_wav"]))])
    if not smoke or str(smoke[0].get("text", "")) != "你好世界":
        raise RuntimeError(f"FireRed smoke mismatch: {smoke}")
    torch.cuda.reset_peak_memory_stats()
    ids = [str(row["row_id"]) for row in manifest]
    paths = [str(row["audio_path"]) for row in manifest]
    batch_sizes = [int(model_cfg["preferred_batch_size"])] + [int(value) for value in model_cfg["fallback_batch_sizes"]]
    batch_sizes = list(dict.fromkeys(batch_sizes))
    raw_rows: list[dict[str, Any]] = []
    usage: Counter[int] = Counter()
    errors: list[str] = []
    latencies: list[float] = []
    started = time.perf_counter()
    block = max(batch_sizes) * 8
    for offset in range(0, len(ids), block):
        current_ids = ids[offset: offset + block]
        current_paths = paths[offset: offset + block]
        batch_started = time.perf_counter()
        try:
            values, used = transcribe_batch(model, current_ids, current_paths, batch_sizes)
        except Exception as exc:
            values = [{"text": "", "error_type": type(exc).__name__} for _ in current_ids]
            used = [1] * len(current_ids)
            errors.extend(current_ids)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - batch_started
        for size in used:
            usage[int(size)] += 1
        per_row_ms = elapsed * 1000.0 / max(1, len(current_ids))
        for index, (row_id, value) in enumerate(zip(current_ids, values, strict=True)):
            row = {
                "row_id": row_id,
                "text": str(value.get("text", "")),
                "status": "error" if "error_type" in value else "ok",
                "asr_latency_ms_amortized": per_row_ms,
                "asr_call_index": offset + index,
            }
            if "error_type" in value:
                row["error_type"] = str(value["error_type"])
            if set(row) & FORBIDDEN_RAW_FIELDS:
                raise RuntimeError("forbidden field in P0l raw ASR")
            raw_rows.append(row)
            latencies.append(per_row_ms / 1000.0)
        print(f"P0l FireRed {len(raw_rows)}/{len(ids)} errors={len(errors)} batches={dict(usage)}", flush=True)
    raw_path = root / protocol["output"]["raw_asr"]
    atomic_jsonl(raw_path, raw_rows, refuse_existing=True)
    total_seconds = time.perf_counter() - started
    process = psutil.Process(os.getpid())
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0L_FIRERED_RAW_SEAL_RECEIPT",
        "created_at": utc_now(),
        "status": "P0L_FIRERED_RAW_SEALED",
        "rows": len(raw_rows),
        "error_rows": len(errors),
        "load_seconds": load_seconds,
        "inference_seconds": total_seconds,
        "preferred_batch_size": int(model_cfg["preferred_batch_size"]),
        "microbatch_histogram": {str(key): value for key, value in sorted(usage.items())},
        "amortized_latency_seconds": {
            "mean": float(np.mean(latencies)),
            "p50": float(np.quantile(latencies, 0.50)),
            "p95": float(np.quantile(latencies, 0.95)),
        },
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
        "rss_mb": process.memory_info().rss / 1048576,
        "raw_path": str(raw_path),
        "raw_sha256": sha256_file(raw_path),
        "reconstruction_manifest_sha256": sha256_file(manifest_path),
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_labels_read": 0,
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def guarded_text(value: str) -> tuple[str, bool, str]:
    text = CONTROL_RE.sub("", str(value or ""))
    text = postprocess_text(text)
    text = re.sub(r"\s+", "", text).strip()
    normalized = normalize_text(text)
    if not normalized:
        return "", False, "empty"
    if INVALID_RE.search(text):
        return "", False, "invalid_character"
    for size in range(1, min(12, len(normalized) // 2 + 1)):
        suffix = normalized[-size:]
        if len(suffix) * 3 <= len(normalized) and normalized.endswith(suffix * 3):
            return "", False, "repetition"
    corrected = correct_domain_text(text, entity_file=REPO_ROOT / "configs" / "domain_entities.yaml").text
    return corrected, True, "pass"


def metric(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    errors = ref_chars = exact = false_accepts = accepted_pos = 0
    for row in rows:
        hypothesis = str(row[field] or "")
        if row["split"] == "pos":
            err, chars = cer_counts(str(row["reference_text"]), hypothesis)
            errors += err
            ref_chars += chars
            exact += int(normalize_text(str(row["reference_text"])) == normalize_text(hypothesis))
            accepted_pos += int(bool(normalize_text(hypothesis)))
        else:
            false_accepts += int(bool(normalize_text(hypothesis)))
    return {
        "errors": errors,
        "ref_chars": ref_chars,
        "cer": errors / max(1, ref_chars),
        "exact_match": exact,
        "accepted_positive": accepted_pos,
        "false_accepts": false_accepts,
        "rr": 1.0 - false_accepts / 474.0,
        "quality_equal": 0.5 * (1.0 - errors / max(1, ref_chars)) + 0.5 * (1.0 - false_accepts / 474.0),
    }


def bootstrap(rows: list[dict[str, Any]], candidate: str, iterations: int = 2000, seed: int = 20260816) -> dict[str, Any]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["cluster_id"])].append(row)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        base_errors = cand_errors = ref_chars = base_fa = cand_fa = neg = 0
        for key in sampled:
            for row in groups[str(key)]:
                if row["split"] == "pos":
                    b, chars = cer_counts(str(row["reference_text"]), str(row["v5_text"]))
                    c, _ = cer_counts(str(row["reference_text"]), str(row[candidate]))
                    base_errors += b; cand_errors += c; ref_chars += chars
                else:
                    neg += 1
                    base_fa += int(bool(normalize_text(str(row["v5_text"]))))
                    cand_fa += int(bool(normalize_text(str(row[candidate]))))
        base_q = 0.5 * (1 - base_errors / max(1, ref_chars)) + 0.5 * (1 - base_fa / max(1, neg))
        cand_q = 0.5 * (1 - cand_errors / max(1, ref_chars)) + 0.5 * (1 - cand_fa / max(1, neg))
        deltas.append(cand_q - base_q)
    values = np.asarray(deltas)
    return {
        "iterations": iterations,
        "seed": seed,
        "delta_quality_mean": float(values.mean()),
        "delta_quality_ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "p_delta_le_zero": float(np.mean(values <= 0)),
    }


def evaluate(protocol_path: Path) -> dict[str, Any]:
    protocol = verify(protocol_path, labels=True)
    root = Path(protocol["output"]["root"])
    raw_receipt_path = root / protocol["output"]["raw_asr_receipt"]
    if not raw_receipt_path.is_file():
        raise RuntimeError("P0l raw seal missing")
    receipt_path = root / protocol["output"]["evaluation_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    v5 = {row["row_id"]: row for row in read_jsonl((REPO_ROOT / protocol["a_inputs"]["v5_neutral"]).resolve())}
    key_rows = read_jsonl((REPO_ROOT / protocol["a_inputs"]["evaluation_key"]).resolve())
    clusters = {row["row_id"]: row["cluster_id"] for row in read_jsonl((REPO_ROOT / protocol["a_inputs"]["cluster_assignments"]).resolve())}
    raw = {row["row_id"]: row for row in read_jsonl(root / protocol["output"]["raw_asr"])}
    reconstruction = {row["row_id"]: row for row in read_jsonl(root / protocol["output"]["reconstruction_manifest"])}
    candidates = protocol["frozen_candidates"]
    rows: list[dict[str, Any]] = []
    for key in key_rows:
        row_id = str(key["row_id"])
        base = str(v5[row_id]["v5_text"] or "")
        separated = ""; guard_ok = False; guard_reason = "not_reconstructed"; domain_score = 0.0; agreement = 0
        if row_id in raw:
            separated, guard_ok, guard_reason = guarded_text(str(raw[row_id].get("text", "")))
            domain_score = float(score_domain_command(separated).score) if guard_ok else 0.0
            agreement = int(reconstruction[row_id]["agreement_chunks"])
        item: dict[str, Any] = {
            "row_id": row_id,
            "split": str(key["split"]),
            "reference_text": str(key.get("reference_text") or ""),
            "cluster_id": str(clusters[row_id]),
            "v5_text": base,
            "separated_text": separated,
            "guard_ok": guard_ok,
            "guard_reason": guard_reason,
            "domain_score": domain_score,
            "agreement_chunks": agreement,
        }
        for name, rule in candidates.items():
            accept = (
                bool(v5[row_id]["v5_rejected"])
                and guard_ok
                and domain_score >= float(rule["minimum_domain_score"])
                and agreement >= int(rule["minimum_agreement_chunks"])
            )
            item[name] = separated if accept else base
            item[name + "_rescued"] = accept
        rows.append(item)
    metrics = {"v5": metric(rows, "v5_text")}
    bootstraps: dict[str, Any] = {}
    for name in candidates:
        metrics[name] = metric(rows, name)
        bootstraps[name] = bootstrap(rows, name)
    detail_path = root / protocol["output"]["evaluation_rows"]
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    with detail_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    baseline = metrics["v5"]
    best = max(candidates, key=lambda name: metrics[name]["quality_equal"])
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0L_A_EVALUATION_RECEIPT",
        "created_at": utc_now(),
        "status": "V30_P0L_A_EVALUATED",
        "evidence_label": protocol["evidence_label"],
        "metrics": metrics,
        "bootstrap": bootstraps,
        "deltas_vs_v5": {
            name: {
                "error_characters_reduced": baseline["errors"] - metrics[name]["errors"],
                "cer": metrics[name]["cer"] - baseline["cer"],
                "rr": metrics[name]["rr"] - baseline["rr"],
                "quality_equal": metrics[name]["quality_equal"] - baseline["quality_equal"],
                "rescued_rows": sum(bool(row[name + "_rescued"]) for row in rows),
            }
            for name in candidates
        },
        "best_equal_quality_candidate": best,
        "decision": "P0L_HAS_SIGNIFICANT_CER_CANDIDATE" if any(
            baseline["cer"] - metrics[name]["cer"] >= 0.03 for name in candidates
        ) else "P0L_NO_SIGNIFICANT_CER_DROP",
        "detail_rows": {"path": str(detail_path), "sha256": sha256_file(detail_path), "rows": len(rows)},
        "raw_seal_sha256": sha256_file(raw_receipt_path),
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_label_joins": 1,
        "formal_v5_modified": False,
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "reconstruct", "transcribe", "evaluate", "all"])
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    if args.stage == "verify":
        result = verify(protocol_path, labels=False)
    elif args.stage == "reconstruct":
        result = reconstruct(protocol_path)
    elif args.stage == "transcribe":
        result = transcribe(protocol_path)
    elif args.stage == "evaluate":
        result = evaluate(protocol_path)
    else:
        reconstruct(protocol_path)
        transcribe(protocol_path)
        result = evaluate(protocol_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
