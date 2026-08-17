"""Audit the single V26b enrollment-conditioned TSE/PSE primary.

This audit is provenance-only.  It never imports the inference stack, loads a
checkpoint, accesses Dataset A, or invokes an ASR/TSE model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def audit(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    config = read_json(config_path)
    candidate = config["candidate_id"]
    checkpoint = config["official_checkpoint"]
    modelscope = config["official_modelscope_package"]
    conditioning = config["conditioning"]
    errors: list[str] = []

    if config.get("role") != "primary_candidate_only":
        errors.append("candidate is not explicitly registered as the single primary")
    if not config["official_code"].get("commit"):
        errors.append("official code commit is missing")
    if config["official_code"].get("license") != "Apache-2.0":
        errors.append("official code license is not the recorded permissive license")
    if not conditioning.get("code_support"):
        errors.append("official code does not document audio enrollment conditioning")
    if not conditioning.get("checkpoint_support_verified"):
        errors.append("audio-enrollment checkpoint support is not verified")
    if not checkpoint.get("revision"):
        errors.append("official audio-enrollment checkpoint revision is missing")
    if not checkpoint.get("license"):
        errors.append("official audio-enrollment checkpoint license is missing")
    if not checkpoint.get("files_sha256"):
        errors.append("official audio-enrollment checkpoint file SHA256 is missing")
    if not checkpoint.get("local_path"):
        errors.append("official audio-enrollment checkpoint local path is missing")
    if modelscope.get("audio_only_spex_plus_checkpoint_present") is not True:
        errors.append("official ModelScope package has no verified audio-only SpEx+ checkpoint")
    if str(checkpoint.get("repository", "")).startswith("https://huggingface.co/"):
        errors.append("Hugging Face checkpoint provenance is unavailable in the current offline audit")

    result = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V26b-primary-source-audit-20260810",
        "candidate_id": candidate,
        "decision": "SOURCE_PASS" if not errors else "STOP_TSE_AND_FREEZE_V5",
        "single_primary": True,
        "official_code": config["official_code"],
        "official_checkpoint": checkpoint,
        "official_modelscope_package": modelscope,
        "conditioning": conditioning,
        "exclusions": config.get("exclusions", {}),
        "errors": errors,
        "offline_only": True,
        "model_loaded": False,
        "asr_loaded": False,
        "dataset_a_accessed": False,
        "runtime_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "config_sha256": sha256_file(config_path),
        },
        "evidence_urls": [
            "https://github.com/modelscope/ClearerVoice-Studio",
            "https://github.com/modelscope/ClearerVoice-Studio/blob/6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61/train/target_speaker_extraction/README.md",
            "https://huggingface.co/alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk",
            "https://modelscope.cn/models/iic/ClearerVoice-Studio",
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the V26b primary TSE source only")
    parser.add_argument("--config", default="configs/v26b_phase0_primary.json")
    parser.add_argument("--output", default="outputs/v26b_phase0/primary_source_audit.json")
    args = parser.parse_args()
    result = audit(args.config)
    write_json(args.output, result)
    print(json.dumps({"decision": result["decision"], "errors": result["errors"]}, ensure_ascii=False))
    if result["decision"] != "SOURCE_PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
