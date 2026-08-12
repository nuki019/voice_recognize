"""Bounded source gate for Target-Conversation-Extraction.

The repository is relevant to Mandarin target-conversation extraction and
accepts clean enrollment/embedding audio. This gate fetches only pinned
GitHub metadata and source. Google Drive checkpoints are not downloaded when
their license/revision/SHA provenance is absent.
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
CONFIG = ROOT / "configs" / "v27n_target_conversation_extraction_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27n_target_conversation_extraction_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27n_target_conversation_extraction_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27n_target_conversation_extraction_source_gate_report_2026-08-10.md"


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
    request = Request(url, headers={"User-Agent": "XH-202615-V27n-source-audit/1.0", "Accept": "application/json, text/plain, */*"})
    try:
        with urlopen(request, timeout=30) as response:
            return response.read(), str(response.headers.get("Content-Type") or "")
    except Exception as first_error:
        result = subprocess.run(
            ["curl.exe", "-L", "--fail", "--silent", "--show-error", "--max-time", "30", "-A", "XH-202615-V27n-source-audit/1.0", url],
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
    return payload, base64.b64decode(str(payload.get("content") or "").replace("\n", ""))


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27n target-conversation source-gate artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "github_api.json": config["official_code"]["license_endpoint"],
        "github_root_contents.json": config["official_code"]["root_contents_endpoint"],
        "readme.json": config["official_code"]["readme_api"],
        "eval_conversation.py.json": config["official_code"]["eval_api"],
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
    _, eval_bytes = decode_content(responses["eval_conversation.py.json"], "eval_conversation.py.json") if "eval_conversation.py.json" in responses else ({}, b"")
    readme = readme_bytes.decode("utf-8", errors="replace")
    eval_text = eval_bytes.decode("utf-8", errors="replace")
    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
    repo_license = (github.get("license") or {}).get("spdx_id") if isinstance(github, dict) else None
    source_complete = all(name in responses for name in endpoints)
    audio_only = "enrollment" in readme.lower() and "embed" in readme.lower() and "target conversation" in readme.lower() and "torch.load" in eval_text.lower()
    mandarin_relevant = "aishell" in readme.lower() or "mandrain" in readme.lower() or "asr-ramc" in readme.lower()
    checkpoint_links = "drive.google.com" in readme.lower() and "checkpoint" in readme.lower()
    gates = {
        "source_evidence_complete": source_complete,
        "audio_only_enrollment": audio_only,
        "mandarin_or_domain_relevance": mandarin_relevant,
        "explicit_code_license": repo_license in {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"},
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "pretrained_route_documented": checkpoint_links,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = list(errors)
    if not gates["explicit_weight_license"]:
        reasons.append("Google Drive pretrain/Mandarin checkpoint folders provide no explicit weight license")
    if not gates["fixed_checkpoint_revision"]:
        reasons.append("Google Drive folder links are not immutable checkpoint revisions")
    if not gates["checkpoint_sha256_present"]:
        reasons.append("official README/config provide no checkpoint SHA256")
    reasons.append("source provenance gate failed before checkpoint download; no audio smoke or Dataset A shadow is permitted")
    decision = "GO_TO_V27N_EXTERNAL_TSE_SMOKE" if all(gates.values()) else "NO_GO_V27N_TARGET_CONVERSATION_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27n_target_conversation_extraction_source_gate",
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
        "official_weights": {"source_description": config["official_weights"]["source_description"], "pretrain_url": config["official_weights"]["pretrain_url"], "mandarin_finetune_url": config["official_weights"]["mandarin_finetune_url"], "fixed_revision": None, "checkpoint_sha256": None, "weight_license": None},
        "compatibility": {"audio_only_enrollment": audio_only, "mandarin_or_domain_relevance": mandarin_relevant, "pretrained_route_documented": checkpoint_links},
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "The repository is directly relevant to Chinese target-conversation extraction and documents clean enrollment/embedding input plus Mandarin ASR-RAMC data.",
            "The released checkpoint folders do not expose weight license, immutable revision, or SHA256 evidence; the candidate is not reproducible/compliant for this campaign.",
            "No checkpoint was downloaded and no inference was run; V5 remains the formal submission baseline.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27n Target-Conversation-Extraction 来源门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27n_target_conversation_extraction`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "该项目明确研究‘给定目标说话人 enrollment，提取其目标对话’，并包含 Aishell/ASR-RAMC 中文路线，场景和机制均高度相关。",
        "",
        "但模型 checkpoint 仅通过 Google Drive 文件夹发布，没有权重许可证、固定 revision 或 SHA256，无法形成断网可复核的候选。",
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
        "- checkpoints：仅记录 README 中的 pretrain/Mandarin Google Drive 入口，未下载",
        "",
        "该候选登记为 No-Go。下一步继续寻找代码和权重许可均清晰、固定 SHA256 且可离线加载的 audio-only enrollment-conditioned TSE/PSE；不访问 Dataset A，不修改 V5 正式链路。",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "failure_reasons": reasons, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
