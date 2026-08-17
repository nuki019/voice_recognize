"""Replay sealed external SenseVoice raw text with the current postprocess only.

No ASR or separator inference is performed here. This is an offline correction
of the external ASR/SIR smoke metric to match the project's exact text
postprocessing contract, especially SenseVoice control-tag removal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RAW = Path(r"D:\XH-202615_V27b_external_asr_sir_smoke\sensevoice_external_raw.jsonl")
DEFAULT_IDENTITY = Path(
    r"D:\XH-202615_V27b_external_identity_smoke\v27b_external_identity_smoke_receipt.json"
)
DEFAULT_DATA_ROOT = Path(
    r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93"
)
DEFAULT_OUTPUT = Path(r"D:\XH-202615_V27b_external_asr_sir_postprocess_replay")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(content, encoding="utf-8", newline="\n")
    os.replace(partial, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def parse_refs(path: Path) -> dict[str, str]:
    refs: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if len(fields) >= 3 and fields[0].lower().endswith(".wav"):
                refs[fields[0]] = "".join(fields[1::2])
    return refs


def norm(text: str | None) -> str:
    return "".join(str(text or "").strip().split()).lower()


def edit_distance(ref: str, hyp: str) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        current = [i]
        for j, hc in enumerate(hyp, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (rc != hc))
            )
        previous = current
    return previous[-1]


def counts(ref: str, hyp: str) -> tuple[int, int]:
    ref_norm = norm(ref)
    hyp_norm = norm(hyp)
    return edit_distance(ref_norm, hyp_norm), len(ref_norm)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--identity-receipt", type=Path, default=DEFAULT_IDENTITY)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    raw_path = args.raw.resolve()
    identity_path = args.identity_receipt.resolve()
    output_dir = args.output_dir.resolve()
    receipt_path = output_dir / "v27b_external_asr_sir_postprocess_replay_receipt.json"
    if receipt_path.exists():
        raise RuntimeError(f"refusing to overwrite replay receipt: {receipt_path}")
    if not raw_path.is_file() or not identity_path.is_file():
        raise FileNotFoundError("sealed raw or identity receipt is missing")

    from src.postprocess import postprocess_text

    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    references = parse_refs(args.data_root / "test" / "content.txt")
    raw_rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not raw_rows:
        raise RuntimeError("raw JSONL is empty")

    evaluated: list[dict[str, Any]] = []
    for row in raw_rows:
        case_id = str(row["case_id"])
        target_speaker = next(
            item["target_speaker"]
            for item in identity["rows"]
            if item["case_id"] == case_id
        )
        source_candidates = [
            item["path"]
            for item in identity["data"]["source_manifest"]
            if Path(item["path"]).parent.name == target_speaker
        ]
        if not source_candidates:
            raise RuntimeError(f"target source missing for {case_id}")
        reference = references.get(Path(source_candidates[0]).name)
        if not reference:
            raise RuntimeError(f"reference missing for {source_candidates[0]}")
        postprocessed = postprocess_text(str(row.get("text") or ""))
        errors, ref_chars = counts(reference, postprocessed)
        evaluated.append(
            {
                **row,
                "raw_text": row.get("text") or "",
                "postprocessed_text": postprocessed,
                "reference": reference,
                "errors": errors,
                "ref_chars": ref_chars,
                "cer": errors / ref_chars if ref_chars else None,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluated_path = output_dir / "postprocessed_evaluated.jsonl"
    atomic_write(
        evaluated_path,
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in evaluated),
    )
    grouped: list[dict[str, Any]] = []
    for case_id in sorted({row["case_id"] for row in evaluated}):
        rows = {row["view"]: row for row in evaluated if row["case_id"] == case_id}
        clean = rows["target_only"]
        mixture = rows["mixture_0db"]
        selected = rows["selected_track"]
        other = rows["other_track"]
        reduction = None
        if mixture["cer"] and mixture["cer"] > 0:
            reduction = (mixture["cer"] - selected["cer"]) / mixture["cer"]
        grouped.append(
            {
                "case_id": case_id,
                "target_only_cer": clean["cer"],
                "mixture_0db_cer": mixture["cer"],
                "selected_track_cer": selected["cer"],
                "other_track_cer": other["cer"],
                "selected_minus_target_only_cer": selected["cer"] - clean["cer"],
                "relative_cer_reduction_vs_mixture": reduction,
            }
        )
    clean_mean = float(np.mean([row["target_only_cer"] for row in grouped]))
    mix_mean = float(np.mean([row["mixture_0db_cer"] for row in grouped]))
    selected_mean = float(np.mean([row["selected_track_cer"] for row in grouped]))
    reductions = [
        row["relative_cer_reduction_vs_mixture"]
        for row in grouped
        if row["relative_cer_reduction_vs_mixture"] is not None
    ]
    raw_postprocess_delta_count = sum(
        norm(row["raw_text"]) != norm(row["postprocessed_text"]) for row in evaluated
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27b-external-asr-sir-postprocess-replay",
        "created_at": utc_now(),
        "status": "ASR_SIR_POSTPROCESS_REPLAY_COMPLETE",
        "inference_rerun": False,
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "raw_input": str(raw_path),
        "raw_input_sha256": sha256_file(raw_path),
        "identity_receipt": str(identity_path),
        "identity_receipt_sha256": sha256_file(identity_path),
        "evaluated_output": str(evaluated_path),
        "postprocess": {
            "implementation": "src.postprocess.postprocess_text",
            "raw_rows_changed": raw_postprocess_delta_count,
            "sensevoice_control_tags_removed": True,
        },
        "metrics": {
            "target_only_mean_cer": clean_mean,
            "mixture_0db_mean_cer": mix_mean,
            "selected_track_mean_cer": selected_mean,
            "selected_minus_target_only_mean_cer": selected_mean - clean_mean,
            "relative_cer_reduction_mean_vs_mixture": float(np.mean(reductions)) if reductions else None,
            "per_case": grouped,
        },
        "gates": {
            "target_only_degradation_lt_0_005": bool(selected_mean - clean_mean < 0.005),
            "sir_0db_relative_reduction_ge_0_15": bool(
                reductions and float(np.mean(reductions)) >= 0.15
            ),
            "corrected_external_smoke_pass": bool(
                selected_mean - clean_mean < 0.005
                and reductions
                and float(np.mean(reductions)) >= 0.15
            ),
            "full_external_gate": "PENDING_LARGER_EXTERNAL_STRESS",
        },
        "notes": [
            "The preceding raw smoke receipt is preserved; its CER included SenseVoice control tags and is not used for the corrected metric.",
            "This replay applies only the existing postprocess; it does not search or alter any rule or threshold.",
            "This is still an external four-mixture smoke, not a full external gate and not Dataset A evidence.",
        ],
    }
    atomic_json(receipt_path, receipt)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "corrected_external_smoke_pass": receipt["gates"]["corrected_external_smoke_pass"],
                "target_only_mean_cer": clean_mean,
                "mixture_0db_mean_cer": mix_mean,
                "selected_track_mean_cer": selected_mean,
                "relative_reduction": receipt["metrics"]["relative_cer_reduction_mean_vs_mixture"],
                "receipt": str(receipt_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
