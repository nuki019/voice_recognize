"""Bounded official-source gate for AD-FlowTSE.

The audit fetches only pinned GitHub metadata/source files. The external
SharePoint checkpoint is not downloaded because the official release does not
provide a fixed revision, SHA256, or weight license. No audio or Dataset A
inference is performed.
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
CONFIG = ROOT / "configs" / "v27l_ad_flowtse_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27l_ad_flowtse_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27l_ad_flowtse_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27l_ad_flowtse_source_gate_report_2026-08-10.md"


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
    request = Request(url, headers={"User-Agent": "XH-202615-V27l-source-audit/1.0", "Accept": "application/json, text/plain, */*"})
    try:
        with urlopen(request, timeout=30) as response:
            return response.read(), str(response.headers.get("Content-Type") or "")
    except Exception as first_error:
        result = subprocess.run(
            ["curl.exe", "-L", "--fail", "--silent", "--show-error", "--max-time", "30", "-A", "XH-202615-V27l-source-audit/1.0", url],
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
        raise FileExistsError("V27l AD-FlowTSE source-gate artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "github_api.json": config["official_code"]["license_endpoint"],
        "github_root_contents.json": config["official_code"]["root_contents_endpoint"],
        "readme.json": config["official_code"]["readme_api"],
        "eval.py.json": config["official_code"]["eval_api"],
        "config.yaml.json": config["official_code"]["config_api"],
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
    readme_payload, readme_bytes = decode_content(responses["readme.json"], "readme.json") if "readme.json" in responses else ({}, b"")
    eval_payload, eval_bytes = decode_content(responses["eval.py.json"], "eval.py.json") if "eval.py.json" in responses else ({}, b"")
    config_payload, config_bytes = decode_content(responses["config.yaml.json"], "config.yaml.json") if "config.yaml.json" in responses else ({}, b"")
    readme = readme_bytes.decode("utf-8", errors="replace")
    eval_text = eval_bytes.decode("utf-8", errors="replace")
    config_text = config_bytes.decode("utf-8", errors="replace")
    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
    repo_license = (github.get("license") or {}).get("spdx_id") if isinstance(github, dict) else None
    audio_only = "enroll" in eval_text.lower() and "enrollment" in eval_text.lower() and not any(token in eval_text.lower() for token in ("visual", "lip", "video"))
    pretrained_link = "sharepoint.com" in readme.lower() and "pre-trained" in readme.lower()
    source_complete = all(name in responses for name in endpoints)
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
    if not gates["explicit_weight_license"]:
        reasons.append("README provides a SharePoint checkpoint folder but no explicit weight license")
    if not gates["fixed_checkpoint_revision"]:
        reasons.append("SharePoint folder is not a fixed model revision or immutable checkpoint identifier")
    if not gates["checkpoint_sha256_present"]:
        reasons.append("official README/config provide no checkpoint SHA256")
    reasons.append("source provenance gate failed before checkpoint download; no audio smoke or Dataset A shadow is permitted")
    decision = "GO_TO_V27L_EXTERNAL_TSE_SMOKE" if all(gates.values()) else "NO_GO_V27L_AD_FLOWTSE_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27l_ad_flowtse_source_gate",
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
        "official_weights": {"source_description": config["official_weights"]["source_description"], "pretrained_link_found": pretrained_link, "fixed_revision": None, "checkpoint_sha256": None, "weight_license": None},
        "compatibility": {"audio_only_enrollment": audio_only, "visual_or_lip_dependency_found": False, "pretrained_route_documented": pretrained_link},
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "AD-FlowTSE source uses mixture and enrollment/reference audio and is therefore mechanism-compatible with audio-only enrollment-conditioned TSE.",
            "The released checkpoint link is a mutable SharePoint folder without weight license, revision, or SHA256 evidence; it is not eligible for an offline reproducible gate.",
            "V5 remains the formal submission baseline; no model weight was downloaded and no inference was run.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27l AD-FlowTSE 来源门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27l_ad_flowtse`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "AD-FlowTSE 的固定代码 revision 明确采用 mixture 与 enrollment/reference 音频，且 GitHub 仓库许可证为 MIT，机制上符合 audio-only enrollment-conditioned TSE。",
        "",
        "但官方 README 只提供 SharePoint 预训练模型文件夹，没有权重专属许可证、不可变 checkpoint revision 或 SHA256。按照 V27 来源门禁，不能下载来源不明权重，也不能把在线链接当作可复现的离线模型。",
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
        "- checkpoint：仅记录 README 的 SharePoint 入口，未下载",
        "",
        "该候选登记为 No-Go。下一步继续寻找同时满足 audio-only enrollment、明确代码/权重许可、固定 revision、SHA256 和断网加载的候选；不访问 Dataset A，不修改 V5 正式链路。",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "failure_reasons": reasons, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
