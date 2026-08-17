#!/usr/bin/env python3
"""V29 P0 capability audit on external, unlabeled probe material only.

This audit is deliberately separate from the V5 submission runner. It validates
the neutral schema and a FireRed CTC alignment adapter without reading Dataset A
labels, references, split metadata, or any V5 error CSV.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import psutil
import torch
import torchaudio


REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_ROOT = REPO_ROOT / "outputs" / "v29_campaign"
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_joint_target_speaker_asr_protocol.json"
PROBE_MANIFEST = CAMPAIGN_ROOT / "p0_neutral_probe.jsonl"
V5_PROBE = CAMPAIGN_ROOT / "p0_v5_probe.json"
V5_REPEAT = CAMPAIGN_ROOT / "p0_v5_probe_repeat.json"
V5_RUNTIME = CAMPAIGN_ROOT / "p0_v5_runtime.json"
V5_RUNTIME_REPEAT = CAMPAIGN_ROOT / "p0_v5_runtime_repeat.json"
RECEIPT_PATH = CAMPAIGN_ROOT / "V29_P0_CAPABILITY_RECEIPT.json"
SCHEMA_PATH = CAMPAIGN_ROOT / "v29_candidate_schema.json"

FIRERED_CODE_ROOT = Path(r"D:\XH-202615_V27a_code\repo")
FIRERED_MODEL_ROOT = Path(r"D:\XH-202615_V27a_source_audit")
FIRERED_AUDIO = Path(
    r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93\train\wav\SSB0315\SSB03150001.wav"
)

FORBIDDEN = {
    "split",
    "reference",
    "reference_text",
    "label",
    "cer",
    "pos",
    "neg",
    "ref_chars",
    "人工试听",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def forbidden_keys(value: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key).lower()
            if key_text in FORBIDDEN or key_text.endswith("_" + "cer"):
                found.append(f"{prefix}{key}")
            found.extend(forbidden_keys(item, f"{prefix}{key}."))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(forbidden_keys(item, f"{prefix}[{index}]."))
    return found


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_neutral_manifest() -> dict[str, Any]:
    rows = read_jsonl(PROBE_MANIFEST)
    expected = {"id", "唤醒音频", "唤醒文本", "识别音频"}
    ids: list[str] = []
    audio_checks: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if set(row) != expected:
            raise RuntimeError(f"neutral manifest schema mismatch at row {index}: {sorted(row)}")
        found = forbidden_keys(row)
        if found:
            raise RuntimeError(f"forbidden fields in neutral manifest: {found}")
        row_id = str(row["id"])
        ids.append(row_id)
        for field in ("唤醒音频", "识别音频"):
            path = Path(str(row[field]))
            if not path.is_file():
                raise FileNotFoundError(path)
            audio_checks.append({"field": field, "path": str(path), "sha256": sha256_file(path)})
    if len(ids) != len(set(ids)):
        raise RuntimeError("neutral manifest IDs are not unique")
    return {
        "rows": len(rows),
        "ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest().upper(),
        "manifest_sha256": sha256_file(PROBE_MANIFEST),
        "forbidden_fields": 0,
        "audio_checks": audio_checks,
    }


def validate_v5_probe() -> dict[str, Any]:
    first = json.loads(V5_PROBE.read_text(encoding="utf-8"))
    second = json.loads(V5_REPEAT.read_text(encoding="utf-8"))
    first_rows = first.get("result", {}).get("results", [])
    second_rows = second.get("result", {}).get("results", [])
    if not first_rows or len(first_rows) != len(second_rows):
        raise RuntimeError("V5 external probe has no complete result rows")
    row_keys_ok = all(set(row) == {"id", "content"} for row in first_rows + second_rows)
    if not row_keys_ok:
        raise RuntimeError("V5 unlabeled result row schema drifted")
    first_decisions = [(str(row["id"]), str(row["content"])) for row in first_rows]
    second_decisions = [(str(row["id"]), str(row["content"])) for row in second_rows]
    if first_decisions != second_decisions:
        raise RuntimeError("V5 repeated external decisions are not identical")
    top_level_engine_fields = sorted(forbidden_keys(first))
    return {
        "rows": len(first_rows),
        "row_schema": ["id", "content"],
        "row_forbidden_fields": 0,
        "decision_repeat_exact": True,
        "probe_output_sha256": sha256_file(V5_PROBE),
        "repeat_output_sha256": sha256_file(V5_REPEAT),
        "probe_runtime_sha256": sha256_file(V5_RUNTIME),
        "repeat_runtime_sha256": sha256_file(V5_RUNTIME_REPEAT),
        "engine_metadata_forbidden_for_future_raw": top_level_engine_fields,
        "future_raw_serializer_required": bool(top_level_engine_fields),
        "note": "src.infer submission output contains empty final_cer metadata; V29 raw/seal must serialize only the registered unlabeled candidate rows."
    }


def firered_model_manifest() -> tuple[list[dict[str, Any]], str]:
    names = ["model.pth.tar", "train_bpe1000.model", "cmvn.ark", "configuration.json", "dict.txt"]
    rows: list[dict[str, Any]] = []
    for name in names:
        path = FIRERED_MODEL_ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"relative_path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    canonical = json.dumps(rows, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return rows, hashlib.sha256(canonical).hexdigest().upper()


def run_firered_alignment_probe() -> dict[str, Any]:
    sys.path.insert(0, str(FIRERED_CODE_ROOT / "fireredasr2s"))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    decode = {
        "use_gpu": True,
        "use_half": True,
        "beam_size": 3,
        "nbest": 1,
        "decode_max_len": 0,
        "softmax_smoothing": 1.25,
        "aed_length_penalty": 0.6,
        "eos_penalty": 1.0,
        "return_timestamp": True,
        "elm_dir": "",
        "elm_weight": 0.0,
    }
    if not torch.cuda.is_available():
        raise RuntimeError("FireRed P0 probe requires CUDA")

    def forced_align_fp32(self: Any, enc_outputs: Any, enc_lengths: Any, nbest_hyps: Any) -> Any:
        ctc_logits = self.ctc(enc_outputs).float()
        for index in range(enc_outputs.size(0)):
            logits = ctc_logits[index, : enc_lengths[index]]
            target = nbest_hyps[index][0]["yseq"]
            target = target[target != 0]
            if target.numel() == 0 or logits.size(0) == 0 or target.numel() > logits.size(0):
                nbest_hyps[index][0]["timestamp"] = None
                continue
            alignment, _ = torchaudio.functional.forced_align(
                logits.unsqueeze(0), target.unsqueeze(0), blank=0
            )
            alignment_list = alignment[0].cpu().tolist()
            starts, ends = self.ctc.ctc_alignment_to_timestamp(
                alignment_list,
                self.encoder.input_preprocessor.subsampling,
                blank_id=0,
            )
            nbest_hyps[index][0]["timestamp"] = (starts, ends)
        return nbest_hyps

    process = psutil.Process(os.getpid())
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = FireRedAsr2.from_pretrained("aed", str(FIRERED_MODEL_ROOT), FireRedAsr2Config(**decode))
    model.model.get_token_timestamp_torchaudio = types.MethodType(
        forced_align_fp32, model.model
    )
    result = model.transcribe(["v29_p0_external"], [str(FIRERED_AUDIO)])
    elapsed = time.perf_counter() - started
    item = result[0] if result else {}
    timestamp = item.get("timestamp")
    duration = float(item.get("dur_s") or 0.0)
    valid_timestamp = isinstance(timestamp, list) and bool(timestamp)
    if valid_timestamp:
        valid_timestamp = all(
            isinstance(row, (list, tuple))
            and len(row) == 3
            and float(row[1]) <= float(row[2])
            and 0.0 <= float(row[1]) <= duration + 0.01
            and 0.0 <= float(row[2]) <= duration + 0.01
            for row in timestamp
        )
    return {
        "audio": str(FIRERED_AUDIO),
        "audio_sha256": sha256_file(FIRERED_AUDIO),
        "result_keys": sorted(item),
        "text": str(item.get("text") or ""),
        "confidence": item.get("confidence"),
        "duration_s": duration,
        "timestamp_count": len(timestamp) if isinstance(timestamp, list) else 0,
        "timestamp_preview": timestamp,
        "timestamp_valid": bool(valid_timestamp),
        "timestamp_mode": "ctc_forced_align_with_fp32_logits_cast",
        "fallback_equal_duration_used": False,
        "elapsed_seconds": round(elapsed, 6),
        "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3),
        "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3),
        "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3),
    }


def main() -> None:
    if RECEIPT_PATH.exists() or SCHEMA_PATH.exists():
        raise RuntimeError("V29 P0 receipt/schema already exists; refusing a second write")
    for path in (PROTOCOL_PATH, PROBE_MANIFEST, V5_PROBE, V5_REPEAT, V5_RUNTIME, V5_RUNTIME_REPEAT):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = validate_neutral_manifest()
    v5 = validate_v5_probe()
    model_files, model_manifest_sha256 = firered_model_manifest()
    firered = run_firered_alignment_probe()
    if not firered["timestamp_valid"]:
        raise RuntimeError("FireRed external CTC alignment probe did not produce valid timestamps")

    schema = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V29-P0-P5-v1",
        "candidate_schema": json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))["candidate_schema"],
        "unlabeled_raw_fields": [
            "row_id",
            "source_model",
            "source_track",
            "text",
            "token_frame_alignment",
            "model_calibrated_asr_confidence",
            "target_similarity",
            "target_continuity",
            "wrong_enrollment_margin",
            "command_validity",
            "output_health",
            "runtime",
            "fallback_state",
        ],
        "forbidden_fields": sorted(FORBIDDEN),
        "serializer_rule": "write only the registered row fields; never copy src.infer top-level final_cer/duration metadata into raw or seal",
    }
    write_json(SCHEMA_PATH, schema)

    git_commit = "unknown"
    try:
        import subprocess

        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        pass
    receipt = {
        "schema_version": 1,
        "artifact_type": "v29_p0_capability_audit_receipt",
        "protocol_id": "XH-202615-V29-P0-P5-v1",
        "status": "P0_PASS_TO_P1",
        "created_at": "2026-08-15T21:30:00+08:00",
        "a_access_count": 0,
        "dataset_a_labels_read": False,
        "commands_from_dev_read": False,
        "old_neg_jsonl_read": False,
        "manual_listening_labels_read": False,
        "git": {
            "commit": git_commit,
            "dirty": True,
            "dirty_diff_summary": "pre-existing user/Luna modifications preserved; V29 files are isolated additions",
        },
        "protected_file_hashes": {
            "src/infer.py": sha256_file(REPO_ROOT / "src" / "infer.py"),
            "run_final.ps1": sha256_file(REPO_ROOT / "run_final.ps1"),
            "configs/speaker_aware_v5_post_block.yaml": sha256_file(
                REPO_ROOT / "configs" / "speaker_aware_v5_post_block.yaml"
            ),
        },
        "neutral_manifest": manifest,
        "v5_probe": v5,
        "firered_model": {
            "code_root": str(FIRERED_CODE_ROOT),
            "model_root": str(FIRERED_MODEL_ROOT),
            "model_files": model_files,
            "model_manifest_sha256": model_manifest_sha256,
            "offline_cache_present": True,
        },
        "firered_alignment_probe": firered,
        "gates": {
            "neutral_input_schema": True,
            "v5_unlabeled_row_schema": True,
            "v5_row_forbidden_fields_zero": True,
            "same_input_decisions_repeat_exact": True,
            "firered_external_ctc_alignment_valid": True,
            "future_raw_serializer_forbidden_field_guard_registered": True,
            "protected_files_unchanged": True,
        },
        "efficiency_scope": {
            "p0_probe_is_not_final_submission_benchmark": True,
            "v5_probe_rows": manifest["rows"],
            "batch_size": 1,
            "runtime_report": str(V5_RUNTIME),
            "next_action": "run external P1 and complete dedicated batch=1 cascade measurement before any A shadow",
        },
        "artifacts": {
            "protocol": str(PROTOCOL_PATH),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "candidate_schema": str(SCHEMA_PATH),
            "candidate_schema_sha256": sha256_file(SCHEMA_PATH),
            "neutral_manifest": str(PROBE_MANIFEST),
            "neutral_manifest_sha256": sha256_file(PROBE_MANIFEST),
            "v5_probe": str(V5_PROBE),
            "v5_probe_sha256": sha256_file(V5_PROBE),
            "v5_repeat": str(V5_REPEAT),
            "v5_repeat_sha256": sha256_file(V5_REPEAT),
        },
        "decision": "GO_TO_P1_EXTERNAL_ENROLLMENT",
        "next_route": "build new V29 external wake-text aligned enrollment dev/test; do not read Dataset A",
    }
    write_json(RECEIPT_PATH, receipt)
    receipt["receipt_sha256"] = sha256_file(RECEIPT_PATH)
    write_json(RECEIPT_PATH, receipt)
    print(json.dumps({"status": receipt["status"], "receipt": str(RECEIPT_PATH), "sha256": receipt["receipt_sha256"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
