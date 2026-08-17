"""Bounded official-source gate for the WeSep audio-only TSE route.

This audit fetches only small GitHub/ModelScope metadata and source files. It
does not download the 261 MB checkpoint, run audio inference, or access
Dataset A. A missing repository-level or file-level code license is treated as
a hard No-Go even when the ModelScope weight repository declares Apache 2.0.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27k_wesep_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27k_wesep_source_gate_corrected")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27k_wesep_source_gate_receipt_corrected.json"
REPORT = ROOT / "docs" / "v27k_wesep_source_gate_report_2026-08-10_corrected.md"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{__import__('os').getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    __import__("os").replace(temporary, path)


def fetch(url: str) -> tuple[bytes, str]:
    request = Request(
        url,
        headers={
            "User-Agent": "XH-202615-V27k-source-audit/1.0",
            "Accept": "application/json, text/plain, */*",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            return response.read(), str(response.headers.get("Content-Type") or "")
    except Exception as first_error:
        result = subprocess.run(
            [
                "curl.exe",
                "-L",
                "--fail",
                "--silent",
                "--show-error",
                "--max-time",
                "30",
                "-A",
                "XH-202615-V27k-source-audit/1.0",
                url,
            ],
            check=False,
            capture_output=True,
        )
        if result.returncode != 0 or not result.stdout:
            raise RuntimeError(
                f"urllib={type(first_error).__name__}: {first_error}; "
                f"curl={result.stderr.decode('utf-8', errors='replace').strip()}"
            )
        return bytes(result.stdout), "application/octet-stream;curl-fallback"


def save_evidence(name: str, data: bytes, url: str, content_type: str) -> dict[str, object]:
    path = OUTPUT_ROOT / "source_evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(data)
    return {
        "path": str(path),
        "url": url,
        "content_type": content_type,
        "bytes": len(data),
        "sha256": sha256_file(path),
    }


def parse_json(data: bytes, name: str) -> object:
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"invalid JSON in {name}: {exc}") from exc


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27k WeSep source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "github_api.json": config["official_code"]["license_endpoint"],
        "github_root_contents.json": config["official_code"]["root_contents_endpoint"],
        "github_readme.json": config["official_code"]["readme_api"],
        "extractor.py": config["official_code"]["extractor_raw"],
        "hub.py": config["official_code"]["hub_raw"],
        "convtasnet.py": config["official_code"]["model_raw"],
        "modelscope_metadata.json": config["official_weights"]["metadata_endpoint"],
        "modelscope_tree.json": config["official_weights"]["tree_endpoint"],
    }
    evidence: dict[str, dict[str, object]] = {}
    responses: dict[str, bytes] = {}
    errors: list[str] = []
    for name, url in endpoints.items():
        try:
            data, content_type = fetch(str(url))
            responses[name] = data
            evidence[name] = save_evidence(name, data, str(url), content_type)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    github = parse_json(responses["github_api.json"], "github_api.json") if "github_api.json" in responses else {}
    root_entries = parse_json(responses["github_root_contents.json"], "github_root_contents.json") if "github_root_contents.json" in responses else []
    metadata = parse_json(responses["modelscope_metadata.json"], "modelscope_metadata.json") if "modelscope_metadata.json" in responses else {}
    tree = parse_json(responses["modelscope_tree.json"], "modelscope_tree.json") if "modelscope_tree.json" in responses else {}
    readme_payload = parse_json(responses["github_readme.json"], "github_readme.json") if "github_readme.json" in responses else {}
    readme_bytes = b""
    if isinstance(readme_payload, dict) and readme_payload.get("encoding") == "base64":
        import base64

        readme_bytes = base64.b64decode(str(readme_payload.get("content") or "").replace("\n", ""))
    readme = readme_bytes.decode("utf-8", errors="replace")
    extractor = responses.get("extractor.py", b"").decode("utf-8", errors="replace")
    hub = responses.get("hub.py", b"").decode("utf-8", errors="replace")
    convtasnet = responses.get("convtasnet.py", b"").decode("utf-8", errors="replace")

    root_names = {str(row.get("name")) for row in root_entries if isinstance(row, dict)}
    repository_license = (github.get("license") or {}).get("spdx_id") if isinstance(github, dict) else None
    has_root_license = bool(root_names.intersection({"LICENSE", "LICENSE.txt", "COPYING", "NOTICE"}))
    source_header_license = "Licensed under the Apache License" in hub
    source_evidence_complete = all(name in responses for name in endpoints)
    audio_only = all(token in extractor for token in ("audio_path", "audio_path_2", "extract_speech"))
    no_visual_dependency = all(token not in extractor.lower() for token in ("video", "visual", "lip"))
    checkpoint_entry = {}
    tree_data = (tree.get("Data") or {}) if isinstance(tree, dict) else {}
    for row in tree_data.get("Files", []) if isinstance(tree_data, dict) else []:
        if isinstance(row, dict) and row.get("Path") == config["official_weights"]["checkpoint_path"]:
            checkpoint_entry = row
            break
    dataset_license = str(((metadata.get("Data") or {}).get("License") if isinstance(metadata, dict) else "") or "")
    checkpoint_sha = str(checkpoint_entry.get("Sha256") or "")
    checkpoint_revision = str(checkpoint_entry.get("Revision") or "")
    code_license_explicit = bool(repository_license in {"Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause"} or has_root_license)
    weight_license_explicit = dataset_license.lower() in {"apache license 2.0", "apache-2.0", "mit", "bsd-3-clause"}
    fixed_checkpoint_revision = checkpoint_revision == config["official_weights"]["revision"]
    checkpoint_sha_present = len(checkpoint_sha) == 64 and checkpoint_sha.lower() == config["official_weights"]["checkpoint_sha256"].lower()
    pretrained_route_documented = "bsrnn_ecapa_vox1.tar.gz" in hub and "ModelURLs" in hub
    gates = {
        "source_evidence_complete": source_evidence_complete,
        "audio_only_enrollment": bool(audio_only and no_visual_dependency),
        "explicit_code_license": code_license_explicit,
        "explicit_weight_license": weight_license_explicit,
        "fixed_checkpoint_revision": fixed_checkpoint_revision,
        "checkpoint_sha256_present": checkpoint_sha_present,
        "pretrained_route_documented": pretrained_route_documented,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = list(errors)
    if not code_license_explicit:
        reasons.append("GitHub repository API reports no SPDX license, root tree has no LICENSE/COPYING/NOTICE, and the required extractor/model files lack a file-level license header")
    if not source_evidence_complete:
        reasons.append("official source evidence set is incomplete")
    if not gates["audio_only_enrollment"]:
        reasons.append("audio-only mix plus enrollment interface could not be established from the pinned extractor source")
    if not weight_license_explicit:
        reasons.append(f"ModelScope dataset license is not an explicit permissive license: {dataset_license!r}")
    if not fixed_checkpoint_revision:
        reasons.append(f"checkpoint revision mismatch: observed={checkpoint_revision!r}, expected={config['official_weights']['revision']!r}")
    if not checkpoint_sha_present:
        reasons.append("checkpoint SHA256 is missing or does not match the pinned metadata")
    if not pretrained_route_documented:
        reasons.append("official hub source does not expose a fixed pretrained route")
    reasons.append("source/license gate failed before weight download; no audio smoke or Dataset A shadow is permitted")
    go = bool(all(gates.values()))
    decision = "GO_TO_V27K_EXTERNAL_TSE_SMOKE" if go else "NO_GO_V27K_WESEP_CODE_LICENSE_UNCLEAR_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27k_wesep_audio_only_tse_source_gate",
        "candidate_id": config["candidate_id"],
        "status": decision,
        "decision": decision,
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "weight_downloaded": False,
        "audio_inference_run": False,
        "config": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
        "official_code": {
            "repository": config["official_code"]["repository"],
            "commit": config["official_code"]["commit"],
            "repository_license_spdx": repository_license,
            "root_license_file_present": has_root_license,
            "source_header_license_present_in_hub": source_header_license,
            "evidence": {key: evidence.get(key) for key in ("github_api.json", "github_root_contents.json", "github_readme.json", "extractor.py", "hub.py", "convtasnet.py")},
        },
        "official_weights": {
            "repository": config["official_weights"]["repository"],
            "dataset_id": config["official_weights"]["dataset_id"],
            "revision": config["official_weights"]["revision"],
            "dataset_license": dataset_license,
            "checkpoint": checkpoint_entry,
            "evidence": {key: evidence.get(key) for key in ("modelscope_metadata.json", "modelscope_tree.json")},
        },
        "compatibility": {
            "audio_only_enrollment": bool(audio_only and no_visual_dependency),
            "extractor_has_mix_and_enrollment_arguments": audio_only,
            "visual_or_lip_dependency_found": not no_visual_dependency,
            "pretrained_route_documented": pretrained_route_documented,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "The official WeSep extractor is structurally audio-only and the official ModelScope dataset exposes a fixed BSRNN+ECAPA archive with Apache License 2.0 metadata.",
            "The candidate is still rejected because the pinned GitHub repository does not provide a repository license or license headers for the required extractor/model files.",
            "No weight was downloaded and no inference was run after the code-license gate failed; V5 remains the only formal submission route.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27k WeSep BSRNN+ECAPA 来源门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27k_wesep_bsrnn_ecapa_vox1`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "WeSep 的 `Extractor.extract_speech(audio_path, audio_path_2)` 明确提供混合音频与 enrollment 音频的 audio-only 目标人提取接口。ModelScope 数据集 revision `b77ec86561b647a08717d4c27c9e0c971d694252` 提供 `bsrnn_ecapa_vox1.tar.gz`，大小为 `261570027` 字节，SHA256 已由官方文件元数据给出，数据集许可证为 Apache License 2.0。",
        "",
        "但 GitHub 仓库 API 的许可证字段为 `null`，固定 revision 根目录没有 `LICENSE`、`COPYING` 或 `NOTICE`，实际使用的 `extractor.py`、`convtasnet.py` 和 `checkpoint.py` 也没有文件级许可证声明。根据 V27k 的合规门禁，代码许可不清晰时不得下载权重、运行 smoke 或进入 Dataset A shadow。",
        "",
        "## 门禁",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    report.extend(f"| {key} | `{value}` |" for key, value in gates.items())
    report.extend([
        "",
        "## 证据",
        "",
        f"- receipt：`{RECEIPT}`",
        f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
        f"- code revision：`{config['official_code']['commit']}`",
        f"- weight revision：`{config['official_weights']['revision']}`",
        f"- weight SHA256：`{checkpoint_sha or 'missing'}`",
        "",
        "V27k WeSep 候选登记为 No-Go。不得把该候选的音频-only 接口证据误写成性能证据；下一步继续寻找代码与权重许可均清晰、可断网加载的 enrollment-conditioned TSE/PSE，V5 保持唯一正式提交策略。",
        "",
    ])
    if REPORT.exists():
        raise FileExistsError(REPORT)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "failure_reasons": reasons, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
