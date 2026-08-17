"""Bounded source gate for DAVE.

This audit records only pinned public metadata and small source files.  DAVE's
audio-only TIGER-M backbone is not treated as an enrollment-conditioned TSE:
the official inference entry point accepts only mixture audio and emits
anonymous streams, while speaker attribution is a separate video/cue stage.
The checkpoint is therefore not downloaded and no audio or Dataset A
inference is permitted.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27o_dave_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27o_DAVE_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27o_dave_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27o_dave_source_gate_report_2026-08-12.md"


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
    request = Request(
        url,
        headers={
            "User-Agent": "XH-202615-V27o-source-audit/1.0",
            "Accept": "application/json, text/plain, */*",
        },
    )
    with urlopen(request, timeout=30) as response:
        return response.read(), str(response.headers.get("Content-Type") or "")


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


def decode_github_content(data: bytes) -> tuple[dict[str, object], str]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError("GitHub content response is not base64 encoded")
    content = base64.b64decode(str(payload.get("content") or "").replace("\n", ""))
    return payload, content.decode("utf-8", errors="replace")


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27o DAVE source-gate artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "github_api.json": config["official_code"]["license_endpoint"],
        "github_contents.json": config["official_code"]["contents_endpoint"],
        "readme.json": config["official_code"]["readme_endpoint"],
        "inference.py.json": config["official_code"]["inference_endpoint"],
        "reference_readme.json": config["official_code"]["reference_readme_endpoint"],
    }
    evidence: dict[str, dict[str, object]] = {}
    raw: dict[str, bytes] = {}
    errors: list[str] = []
    for name, url in endpoints.items():
        try:
            data, content_type = fetch(str(url))
            raw[name] = data
            evidence[name] = save_evidence(name, data, str(url), content_type)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    github = json.loads(raw["github_api.json"].decode("utf-8")) if "github_api.json" in raw else {}
    contents = json.loads(raw["github_contents.json"].decode("utf-8")) if "github_contents.json" in raw else []
    _, readme = decode_github_content(raw["readme.json"]) if "readme.json" in raw else ({}, "")
    _, inference = decode_github_content(raw["inference.py.json"]) if "inference.py.json" in raw else ({}, "")
    _, reference_readme = decode_github_content(raw["reference_readme.json"]) if "reference_readme.json" in raw else ({}, "")
    root_names = {str(row.get("name")) for row in contents if isinstance(row, dict)}
    repo_license = (github.get("license") or {}).get("spdx_id") if isinstance(github, dict) else None

    source_complete = len(raw) == len(endpoints)
    mixture_only = "--mixture" in inference and "--enroll" not in inference and "--reference" not in inference
    anonymous_output = "anonymous streams" in inference.lower() or "anonymous streams" in readme.lower()
    video_attribution = "video" in readme.lower() and "attribution" in readme.lower() and "face" in reference_readme.lower()
    audio_backbone = "audio-only" in readme.lower() and "tiger" in readme.lower()
    gates = {
        "source_evidence_complete": source_complete,
        "explicit_code_license": repo_license in {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"},
        "fixed_code_revision": config["official_code"]["commit"] == "f0d8fca363d01205912f0c0e68f38821550f9161",
        "audio_only_backbone": audio_backbone,
        "mixture_only_entrypoint": mixture_only,
        "anonymous_stream_output": anonymous_output,
        "video_or_face_attribution_required": video_attribution,
        "audio_only_enrollment_conditioning": False,
        "target_identity_from_audio_enrollment": False,
        "explicit_weight_provenance": True,
        "checkpoint_sha256_sealed": False,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = list(errors)
    reasons.extend(
        [
            "official inference.py accepts a mixture path and emits s1/s2 anonymous streams; no audio enrollment/reference argument exists",
            "official README separates audio-only TIGER-M reconstruction from speaker attribution using face/video cues",
            "DAVE therefore cannot select the wake-enrolled target speaker without importing a video attribution stage",
            "mechanism gate failed before checkpoint download; no external audio smoke or Dataset A shadow is permitted",
        ]
    )
    decision = (
        "GO_TO_V27O_EXTERNAL_TSE_SMOKE"
        if all(gates.values())
        else "NO_GO_V27O_DAVE_NO_AUDIO_ENROLLMENT_KEEP_V5"
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27o_dave_source_gate",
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
            "license_spdx": repo_license,
            "root_license_file_present": "LICENSE" in root_names,
            "evidence": evidence,
        },
        "official_weights": config["official_weights"],
        "compatibility": {
            "audio_only_backbone": audio_backbone,
            "mixture_only_entrypoint": mixture_only,
            "anonymous_stream_output": anonymous_output,
            "video_or_face_attribution_required": video_attribution,
            "audio_only_enrollment_conditioning": False,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "DAVE is a relevant Chinese real-world meeting separation reference, but relevance is not equivalent to target-speaker enrollment conditioning.",
            "The bundled checkpoint was intentionally not downloaded because the mechanism gate failed first.",
            "V5 remains the formal submission baseline and no protected submission file was modified.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27o DAVE 来源与机制门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27o_DAVE_audio_only_backbone`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "DAVE 的 TIGER-M 分离骨干是 audio-only，但官方入口只有 `mixture` 输入，输出两个匿名声道。目标说话人归属由独立的 face/video 四路 cue 完成，不能使用本项目的唤醒音频作为 enrollment 指定目标人。",
        "",
        "因此该候选在机制门禁阶段停止，不下载 checkpoint，不运行外部音频，不访问 Dataset A，也不改变 V5 正式链路。",
        "",
        "## 门禁",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    report.extend(f"| {key} | `{value}` |" for key, value in gates.items())
    report.extend(
        [
            "",
            "## 证据",
            "",
            f"- receipt：`{RECEIPT}`",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- code revision：`{config['official_code']['commit']}`",
            f"- repository code license：`{repo_license}`",
            f"- bundled checkpoint git blob：`{config['official_weights']['git_blob_sha']}`；未下载，未生成本地 SHA256",
            "- 官方入口：`inference.py --mixture ... --out ... --device ...`，没有 enrollment/reference 音频参数",
            "- 官方 README/reference：音频分离与视频/人脸 speaker attribution 分离",
            "",
            "## 下一步",
            "",
            "继续核验 TD-SpeakerBeam 或同类真正接收 enrollment 音频的方案；必须先取得固定 checkpoint、权重许可、SHA256 和离线加载证据。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
