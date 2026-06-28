from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="No-model final package manifest consistency smoke test."
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temporary smoke directory for debugging.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_packager(
    data_root: Path,
    input_jsonl: Path,
    submission: Path,
    runtime: Path,
    validation: Path,
    manifest: Path,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "src.package_submission",
        "--submission",
        str(submission),
        "--runtime-report",
        str(runtime),
        "--validation-report",
        str(validation),
        "--output",
        str(manifest),
        "--profile",
        "v5_post_block",
        "--data-root",
        str(data_root),
        "--input-jsonl",
        str(input_jsonl),
    ]
    return subprocess.run(command, text=True, capture_output=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def write_base_files(temp_dir: Path) -> tuple[Path, Path, Path, Path, Path]:
    data_root = temp_dir / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    input_jsonl = temp_dir / "input.jsonl"
    submission = temp_dir / "submission.json"
    runtime = temp_dir / "runtime.json"
    validation = temp_dir / "validation.json"

    sample = {
        "id": "smoke-1",
        "唤醒音频": "wake.wav",
        "唤醒文本": "你好小智",
        "识别音频": "cmd.wav",
    }
    input_jsonl.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    write_json(
        submission,
        {
            "result": {
                "results": [{"id": "cmd.wav", "content": ""}],
                "final_cer": "",
                "duration": "0.000000",
            }
        },
    )
    write_json(
        runtime,
        {
            "schema_version": 1,
            "data_root": str(data_root),
            "input_jsonl": str(input_jsonl),
            "output": str(submission),
            "rows": 1,
            "positive_rows": 0,
            "negative_rows": 0,
            "duration_s": 0.0,
            "rtf": None,
            "average_latency_s": 0.0,
            "asr_calls": 0,
            "asr_skipped": 1,
            "segment_evidence_calls": 0,
            "post_asr_blocked": 0,
            "decision_policy": "smoke",
            "speaker_backend": "smoke",
        },
    )
    write_json(
        validation,
        {
            "ok": True,
            "strict_final": True,
            "data_root": str(data_root),
            "input_jsonl": str(input_jsonl),
            "submission": str(submission),
            "submission_sha256": sha256_file(submission),
            "input_rows": 1,
            "submission_rows": 1,
            "missing_count": 0,
            "extra_count": 0,
            "submission_duplicate_id_count": 0,
            "strict_extra_field_rows": 0,
            "forbidden_final_field_count": 0,
            "result_final_cer_empty": True,
            "result_duration_present": True,
            "row_schema_error_count": 0,
        },
    )
    return data_root, input_jsonl, submission, runtime, validation


def main() -> None:
    args = parse_args()
    temp_manager: tempfile.TemporaryDirectory[str] | None = None
    if args.keep_temp:
        temp_dir = Path(tempfile.mkdtemp(prefix="xh202615_package_smoke_"))
    else:
        temp_manager = tempfile.TemporaryDirectory(prefix="xh202615_package_smoke_")
        temp_dir = Path(temp_manager.name)

    try:
        data_root, input_jsonl, submission, runtime, validation = write_base_files(temp_dir)
        manifest = temp_dir / "manifest.json"
        clean = run_packager(data_root, input_jsonl, submission, runtime, validation, manifest)
        require(clean.returncode == 0, f"clean manifest packaging failed:\n{clean.stdout}\n{clean.stderr}")
        manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
        require(manifest_payload["validation_ok"] is True, "manifest validation_ok must be true")
        require(manifest_payload["profile"] == "v5_post_block", "manifest profile must be v5_post_block")
        consistency = manifest_payload["consistency"]
        required_consistency = [
            "runtime_rows_match_validation",
            "runtime_output_matches_submission",
            "validation_submission_matches_submission",
            "runtime_input_matches_expected",
            "validation_input_matches_expected",
            "runtime_data_root_matches_expected",
            "validation_data_root_matches_expected",
        ]
        for key in required_consistency:
            require(consistency.get(key) is True, f"manifest consistency {key} must be true")

        bad_sha_validation = temp_dir / "bad_sha_validation.json"
        bad_sha_payload = json.loads(validation.read_text(encoding="utf-8"))
        bad_sha_payload["submission_sha256"] = "0" * 64
        write_json(bad_sha_validation, bad_sha_payload)
        bad_sha = run_packager(
            data_root,
            input_jsonl,
            submission,
            runtime,
            bad_sha_validation,
            temp_dir / "bad_sha_manifest.json",
        )
        require(bad_sha.returncode != 0, "packager must reject validation/submission SHA mismatch")

        bad_runtime = temp_dir / "bad_runtime.json"
        bad_runtime_payload = json.loads(runtime.read_text(encoding="utf-8"))
        bad_runtime_payload["output"] = str(temp_dir / "different_submission.json")
        write_json(bad_runtime, bad_runtime_payload)
        bad_output = run_packager(
            data_root,
            input_jsonl,
            submission,
            bad_runtime,
            validation,
            temp_dir / "bad_runtime_manifest.json",
        )
        require(bad_output.returncode != 0, "packager must reject runtime output mismatch")

        non_strict_validation = temp_dir / "non_strict_validation.json"
        non_strict_payload = json.loads(validation.read_text(encoding="utf-8"))
        non_strict_payload["strict_final"] = False
        write_json(non_strict_validation, non_strict_payload)
        non_strict = run_packager(
            data_root,
            input_jsonl,
            submission,
            runtime,
            non_strict_validation,
            temp_dir / "non_strict_manifest.json",
        )
        require(non_strict.returncode != 0, "packager must reject non-strict validation report")

        print(json.dumps({"ok": True, "cases": 4}, ensure_ascii=False))
    finally:
        if args.keep_temp:
            print(f"kept_temp: {temp_dir}")
        elif temp_manager is not None:
            temp_manager.cleanup()


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
