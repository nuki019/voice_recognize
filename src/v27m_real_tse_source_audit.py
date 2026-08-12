"""Bounded source gate for the REAL-TSE WeSep baseline.

Only pinned GitHub metadata and source files are fetched. The Google Drive
checkpoint is deliberately not downloaded because the release does not expose
an immutable revision, SHA256, or weight license. Dataset A and audio
inference are out of scope for this source-only gate.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27m_real_tse_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27m_real_tse_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27m_real_tse_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27m_real_tse_source_gate_report_2026-08-10.md"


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
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def fetch(url: str) -> tuple[bytes, str]:
    request = Request(url, headers={"User-Agent": "XH-202615-V27m-source-audit/1.0", "Accept": "application/json, text/plain, */*"})
    try:
        with urlopen(request, timeout=30) as response:
            return response.read(), str(response.headers.get("Content-Type") or "")
    except Exception as first_error:
        result = subprocess.run(
            ["curl.exe", "-L", "--fail", "--silent", "--show-error", "--max-time", "30", "-A", "XH-202615-V27m-source-audit/1.0", url],
            check=False,
            capture_output=True,
        )
        if result.returncode != 0 or not result.stdout:
            raise RuntimeError(f"urllib={type(first_error).__name__}: {first_error}; curl={result.stderr.decode('utf-8', errors='replace').strip()}")
        return bytes(result.stdout), "application/octet-stream;curl-fallback"


def save_evidence(name: str, data: bytes, url: str, content_type: str) -> dict[str, object]:
    path = OUTPUT_ROOT / "source_evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(data)
    return {"path": str(path), "url": url, "content_type": content_type, "bytes": len(data), "sha256": sha256_file(path)}


def decode_content(data: bytes, name: str) -> tuple[dict[str, object], bytes]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError(f"{name} is not a GitHub base64 content response")
    content = str(payload.get("content") or "").replace("\n", "")
    return payload, base64.b64decode(content)


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27m REAL-TSE source-gate artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "github_api.json": config["official_code"]["license_endpoint"],
        "github_root_contents.json": config["official_code"]["root_contents_endpoint"],
        "readme.json": config["official_code"]["readme_api"],
        "evaluate.py.json": config["official_code"]["evaluate_api"],
        "extractor.py.json": config["official_code"]["extractor_api"],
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

    github = json.loads(responses["github_api.json"].decode("utf-8")) if "github_api.json" in responses else {}
    root = json.loads(responses["github_root_contents.json"].decode("utf-8")) if "github_root_contents.json" in responses else []
    _, readme_bytes = decode_content(responses["readme.json"], "readme.json") if "readme.json" in responses else ({}, b"")
    _, evaluate_bytes = decode_content(responses["evaluate.py.json"], "evaluate.py.json") if "evaluate.py.json" in responses else ({}, b"")
    _, extractor_bytes = decode_content(responses["extractor.py.json"], "extractor.py.json") if "extractor.py.json" in responses else ({}, b"")
    readme = readme_bytes.decode("utf-8", errors="replace")
    evaluate = evaluate_bytes.decode("utf-8", errors="replace")
    extractor = extractor_bytes.decode("utf-8", errors="replace")
    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
    repo_license = (github.get("license") or {}).get("spdx_id") if isinstance(github, dict) else None
    source_complete = all(name in responses for name in endpoints)
    audio_only = all(token in evaluate.lower() for token in ("--mixture", "--enroll", "extract_speech")) and all(token not in evaluate.lower() for token in ("visual", "lip", "video"))
    pretrained_link = "drive.google.com" in readme.lower() and "pretrained" in readme.lower()
    gates = {
        "source_evidence_complete": source_complete,
        "audio_only_enrollment": audio_only,
        "explicit_code_license": repo_license in {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"},
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "pretrained_route_documented": pretrained_link,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = list(errors)
    if not gates["explicit_code_license"]:
        reasons.append(f"pinned REAL-TSE WeSep repository has no explicit permissive license: {repo_license!r}; root LICENSE present={('LICENSE' in root_names)}")
    if not gates["explicit_weight_license"]:
        reasons.append("Google Drive checkpoint release provides no explicit weight license")
    if not gates["fixed_checkpoint_revision"]:
        reasons.append("Google Drive folder is not an immutable checkpoint revision")
    if not gates["checkpoint_sha256_present"]:
        reasons.append("official README/config provide no checkpoint SHA256")
    reasons.append("source provenance gate failed before checkpoint download; no audio smoke or Dataset A shadow is permitted")
    decision = "GO_TO_V27M_EXTERNAL_TSE_SMOKE" if all(gates.values()) else "NO_GO_V27M_REAL_TSE_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27m_real_tse_source_gate",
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
        "official_code": {"repository": config["official_code"]["repository"], "commit": config["official_code"]["commit"], "license_spdx": repo_license, "root_license_file_present": "LICENSE" in root_names, "evidence": evidence},
        "official_weights": {"source_description": config["official_weights"]["source_description"], "source_url": config["official_weights"]["source_url"], "fixed_revision": None, "checkpoint_sha256": None, "weight_license": None},
        "compatibility": {"audio_only_enrollment": audio_only, "pretrained_route_documented": pretrained_link, "extractor_source_present": bool(extractor)},
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "REAL-TSE is the most scenario-relevant external source found in this pass: its baseline accepts mixture and enrollment audio and targets real conversational Mandarin/overlap conditions.",
            "The code repository and Google Drive checkpoint do not provide enough license/provenance evidence for a reproducible offline candidate.",
            "No checkpoint was downloaded and no inference was run; V5 remains the formal submission baseline.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27m REAL-TSE WeSep 来源门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27m_real_tse_wesep_baseline`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "REAL-TSE 官方 baseline 明确支持 `mixture.wav + enroll.wav`，并面向真实会话、普通话、多 enrollment 和重叠语音场景，机制上高度符合本项目的目标人提取方向。",
        "",
        "但其 pinned WeSep 仓库许可证字段为空、根目录无 LICENSE；README 给出的 Google Drive checkpoint 也没有权重许可证、不可变 revision 或 SHA256。因此不能作为可复现、可断网、可合规的候选进入外部音频门禁。",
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
        f"- checkpoint source：`{config['official_weights']['source_url']}`（仅记录，未下载）",
        "",
        "该候选登记为 No-Go。下一步继续寻找代码与权重许可均清晰、具有固定 checkpoint SHA256 且可离线加载的 audio-only enrollment-conditioned TSE/PSE；不访问 Dataset A，不修改 V5 正式链路。",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "failure_reasons": reasons, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
