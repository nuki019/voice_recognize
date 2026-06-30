from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="No-model strict-final submission schema smoke test."
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temporary smoke directory for debugging.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_validator(data_root: Path, input_jsonl: Path, submission: Path, summary: Path) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "src.validate_submission",
        "--data-root",
        str(data_root),
        "--input-jsonl",
        str(input_jsonl),
        "--submission",
        str(submission),
        "--strict-final",
        "--summary-output",
        str(summary),
    ]
    return subprocess.run(command, text=True, capture_output=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    args = parse_args()
    temp_manager: tempfile.TemporaryDirectory[str] | None = None
    if args.keep_temp:
        temp_dir = Path(tempfile.mkdtemp(prefix="xh202615_schema_smoke_"))
    else:
        temp_manager = tempfile.TemporaryDirectory(prefix="xh202615_schema_smoke_")
        temp_dir = Path(temp_manager.name)
    try:
        data_root = temp_dir / "data"
        data_root.mkdir(parents=True, exist_ok=True)
        input_jsonl = temp_dir / "input.jsonl"
        sample = {
            "id": "smoke-1",
            "唤醒音频": "wake.wav",
            "唤醒文本": "你好小智",
            "识别音频": "cmd.wav",
        }
        input_jsonl.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
        submit_id = "smoke-1"

        clean_submission = temp_dir / "clean_submission.json"
        clean_summary = temp_dir / "clean_summary.json"
        write_json(
            clean_submission,
            {
                "result": {
                    "results": [{"id": submit_id, "content": ""}],
                    "final_cer": "",
                    "duration": "0.000000",
                }
            },
        )
        clean = run_validator(data_root, input_jsonl, clean_submission, clean_summary)
        require(clean.returncode == 0, f"clean strict-final submission failed:\n{clean.stdout}\n{clean.stderr}")
        clean_payload = json.loads(clean_summary.read_text(encoding="utf-8"))
        require(clean_payload["ok"] is True, "clean summary ok must be true")
        require(clean_payload["strict_final"] is True, "clean summary must be strict-final")
        require(clean_payload["forbidden_final_field_count"] == 0, "clean submission must not have forbidden fields")
        require(clean_payload["result_final_cer_empty"] is True, "clean final_cer must be empty")

        forbidden_submission = temp_dir / "forbidden_submission.json"
        forbidden_summary = temp_dir / "forbidden_summary.json"
        write_json(
            forbidden_submission,
            {
                "result": {
                    "results": [{"id": submit_id, "content": "", "label": "打开空调"}],
                    "final_cer": "",
                    "duration": "0.000000",
                }
            },
        )
        forbidden = run_validator(data_root, input_jsonl, forbidden_submission, forbidden_summary)
        require(forbidden.returncode != 0, "strict-final submission with label field must fail")
        forbidden_payload = json.loads(forbidden_summary.read_text(encoding="utf-8"))
        require(forbidden_payload["forbidden_final_field_count"] > 0, "forbidden field count must be positive")

        cer_submission = temp_dir / "non_empty_cer_submission.json"
        cer_summary = temp_dir / "non_empty_cer_summary.json"
        write_json(
            cer_submission,
            {
                "result": {
                    "results": [{"id": submit_id, "content": ""}],
                    "final_cer": "0.123456",
                    "duration": "0.000000",
                }
            },
        )
        cer = run_validator(data_root, input_jsonl, cer_submission, cer_summary)
        require(cer.returncode != 0, "strict-final submission with non-empty final_cer must fail")
        cer_payload = json.loads(cer_summary.read_text(encoding="utf-8"))
        require(cer_payload["result_final_cer_empty"] is False, "non-empty final_cer must be reported")

        duplicate_input_jsonl = temp_dir / "duplicate_input.jsonl"
        duplicate_samples = [
            {
                "id": "dup",
                "唤醒音频": "wake.wav",
                "唤醒文本": "你好小智",
                "识别音频": "cmd_a.wav",
            },
            {
                "id": "dup",
                "唤醒音频": "wake.wav",
                "唤醒文本": "你好小智",
                "识别音频": "cmd_b.wav",
            },
        ]
        duplicate_input_jsonl.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in duplicate_samples) + "\n",
            encoding="utf-8",
        )
        duplicate_submission = temp_dir / "duplicate_submission.json"
        duplicate_summary = temp_dir / "duplicate_summary.json"
        write_json(
            duplicate_submission,
            {
                "result": {
                    "results": [
                        {"id": "cmd_a.wav", "content": ""},
                        {"id": "cmd_b.wav", "content": ""},
                    ],
                    "final_cer": "",
                    "duration": "0.000000",
                }
            },
        )
        duplicate = run_validator(data_root, duplicate_input_jsonl, duplicate_submission, duplicate_summary)
        require(
            duplicate.returncode == 0,
            f"duplicate-id fallback strict-final submission failed:\n{duplicate.stdout}\n{duplicate.stderr}",
        )
        duplicate_payload = json.loads(duplicate_summary.read_text(encoding="utf-8"))
        require(duplicate_payload["ok"] is True, "duplicate fallback summary ok must be true")
        require(duplicate_payload["input_duplicate_id_count"] == 0, "fallback submit ids must be unique")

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
