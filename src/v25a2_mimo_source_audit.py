"""Audit the single pre-registered MiMo-V2.5-ASR source before inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


EXPECTED_REPO = "XiaomiMiMo/MiMo-V2.5-ASR"
EXPECTED_TOKENIZER = "XiaomiMiMo/MiMo-Audio-Tokenizer"
EXPECTED_LICENSE = "Apache-2.0"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def request_json(url: str, timeout: int = 20) -> tuple[dict[str, Any] | None, str | None]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "voice-recognize-v25a2-audit", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
        if not isinstance(value, dict):
            return None, "response is not an object"
        return value, None
    except Exception as exc:  # network availability is itself a gate
        if url.startswith("https://api.github.com/"):
            endpoint = url.removeprefix("https://api.github.com/")
            try:
                completed = subprocess.run(
                    ["gh", "api", endpoint],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                value = json.loads(completed.stdout)
                if isinstance(value, dict):
                    return value, None
            except Exception as fallback_exc:
                return None, f"{type(exc).__name__}: {exc}; gh fallback: {type(fallback_exc).__name__}: {fallback_exc}"
        return None, f"{type(exc).__name__}: {exc}"


def local_file_hashes(root: str | Path) -> dict[str, str]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    result: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        result[str(path.relative_to(root)).replace("\\", "/")] = sha256_file(path)
    return result


def audit(args: argparse.Namespace) -> dict[str, Any]:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    errors: list[str] = []
    if sys.version_info < (3, 12):
        errors.append(f"official MiMo prerequisite requires Python 3.12+, current runtime is {sys.version.split()[0]}")
    if config.get("candidate_limit") != 1:
        errors.append("candidate_limit is not 1")
    if config.get("candidate_id") != "mimo_v2_5_asr":
        errors.append("unexpected candidate id")
    if config.get("official_model_repository", "").rstrip("/").split("huggingface.co/")[-1] != EXPECTED_REPO:
        errors.append("official model repository is not MiMo-V2.5-ASR")
    if config.get("official_tokenizer_repository", "").rstrip("/").split("huggingface.co/")[-1] != EXPECTED_TOKENIZER:
        errors.append("official tokenizer repository is not MiMo-Audio-Tokenizer")

    github_meta, github_error = request_json(f"https://api.github.com/repos/{EXPECTED_REPO}")
    github_ref, ref_error = request_json(f"https://api.github.com/repos/{EXPECTED_REPO}/git/ref/heads/main")
    model_meta, model_error = request_json(f"https://huggingface.co/api/models/{EXPECTED_REPO}")
    tokenizer_meta, tokenizer_error = request_json(f"https://huggingface.co/api/models/{EXPECTED_TOKENIZER}")

    if github_error:
        errors.append(f"official GitHub metadata unavailable: {github_error}")
    if ref_error:
        errors.append(f"official GitHub revision unavailable: {ref_error}")
    if model_error:
        errors.append(f"official model card unavailable: {model_error}")
    if tokenizer_error:
        errors.append(f"official tokenizer card unavailable: {tokenizer_error}")

    github_license = (github_meta or {}).get("license") or {}
    if github_license.get("spdx_id") != EXPECTED_LICENSE:
        errors.append(f"GitHub code license is not {EXPECTED_LICENSE}")
    model_license = (model_meta or {}).get("license")
    tokenizer_license = (tokenizer_meta or {}).get("license")
    if model_license != EXPECTED_LICENSE:
        errors.append(f"model card license is not {EXPECTED_LICENSE}: {model_license!r}")
    if tokenizer_license != EXPECTED_LICENSE:
        errors.append(f"tokenizer card license is not {EXPECTED_LICENSE}: {tokenizer_license!r}")

    source_revision = (((github_ref or {}).get("object") or {}).get("sha"))
    model_revision = (model_meta or {}).get("sha")
    tokenizer_revision = (tokenizer_meta or {}).get("sha")
    if not source_revision:
        errors.append("official source revision is missing")
    if not model_revision:
        errors.append("official model revision is missing")
    if not tokenizer_revision:
        errors.append("official tokenizer revision is missing")

    model_hashes: dict[str, str] = {}
    tokenizer_hashes: dict[str, str] = {}
    if args.model_path:
        try:
            model_hashes = local_file_hashes(args.model_path)
        except Exception as exc:
            errors.append(f"model path audit failed: {type(exc).__name__}: {exc}")
    if args.tokenizer_path:
        try:
            tokenizer_hashes = local_file_hashes(args.tokenizer_path)
        except Exception as exc:
            errors.append(f"tokenizer path audit failed: {type(exc).__name__}: {exc}")

    if not args.model_path or not args.tokenizer_path:
        errors.append("official model and tokenizer local paths are not both supplied")

    result = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-source-audit-20260809",
        "candidate_id": "mimo_v2_5_asr",
        "official_repository": f"https://github.com/{EXPECTED_REPO}",
        "official_model_repository": f"https://huggingface.co/{EXPECTED_REPO}",
        "official_tokenizer_repository": f"https://huggingface.co/{EXPECTED_TOKENIZER}",
        "code_license": github_license,
        "model_license": model_license,
        "tokenizer_license": tokenizer_license,
        "source_revision": source_revision,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "model_path": str(Path(args.model_path).resolve()) if args.model_path else None,
        "tokenizer_path": str(Path(args.tokenizer_path).resolve()) if args.tokenizer_path else None,
        "model_files_sha256": model_hashes,
        "tokenizer_files_sha256": tokenizer_hashes,
        "errors": errors,
        "offline_only": True,
        "runtime_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "python_312_or_newer": sys.version_info >= (3, 12),
        },
        "decision": "SOURCE_PASS" if not errors else "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit official MiMo source/license/checkpoint provenance")
    parser.add_argument("--config", default="configs/v25a2_mimo_candidate.json")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--output", default="outputs/v25a2/source_audit.json")
    return parser.parse_args()


def main() -> None:
    result = audit(parse_args())
    print(json.dumps({"decision": result["decision"], "errors": result["errors"]}, ensure_ascii=False))
    if result["decision"] != "SOURCE_PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
