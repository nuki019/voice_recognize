"""Authenticated corrected source gate for DAVE.

The first V27o receipt records a transient GitHub TLS failure and is kept
immutable.  This version uses the authenticated ``gh api`` client to seal
the pinned repository metadata and source files.  It still does not download
the checkpoint: DAVE's official audio entry point separates anonymous streams
and assigns identity with face/video cues, so it is not audio-enrollment TSE.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27o_dave_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27o_DAVE_source_gate_corrected_v2")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27o_dave_source_gate_receipt_corrected_v2.json"
REPORT = ROOT / "docs" / "v27o_dave_source_gate_report_2026-08-12_corrected_v2.md"
COMMIT = "f0d8fca363d01205912f0c0e68f38821550f9161"
REPO = "TaurenMountain/DAVE"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def gh_api(endpoint: str) -> bytes:
    last_error = ""
    for attempt in range(1, 6):
        result = subprocess.run(
            ["gh", "api", endpoint, "--header", "Accept: application/vnd.github+json"],
            cwd=ROOT,
            check=False,
            capture_output=True,
        )
        if result.returncode == 0 and result.stdout:
            return bytes(result.stdout)
        last_error = (
            f"attempt={attempt}, returncode={result.returncode}, "
            f"stderr={result.stderr.decode('utf-8', errors='replace').strip()}"
        )
        if attempt < 5:
            import time

            time.sleep(2)
    raise RuntimeError(f"gh api failed: {last_error}")


def save_evidence(name: str, data: bytes, endpoint: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "source_evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(data)
    return {
        "path": str(path),
        "endpoint": endpoint,
        "bytes": len(data),
        "sha256": sha256_file(path),
    }


def decode_content(payload_bytes: bytes) -> tuple[dict[str, Any], str]:
    payload = json.loads(payload_bytes.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError("GitHub content response is not base64 encoded")
    decoded = base64.b64decode(str(payload.get("content") or "").replace("\n", ""))
    return payload, decoded.decode("utf-8", errors="replace")


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("corrected V27o DAVE artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "repo.json": f"repos/{REPO}",
        "root_contents.json": f"repos/{REPO}/contents?ref={COMMIT}",
        "readme.json": f"repos/{REPO}/contents/README.md?ref={COMMIT}",
        "inference.py.json": f"repos/{REPO}/contents/inference.py?ref={COMMIT}",
        "reference_readme.json": f"repos/{REPO}/contents/reference/README.md?ref={COMMIT}",
        "tree.json": f"repos/{REPO}/git/trees/{COMMIT}?recursive=1",
    }
    raw: dict[str, bytes] = {}
    evidence: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name, endpoint in endpoints.items():
        try:
            data = gh_api(endpoint)
            raw[name] = data
            evidence[name] = save_evidence(name, data, endpoint)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    if errors:
        raise RuntimeError("corrected source evidence incomplete: " + "; ".join(errors))
    repo = json.loads(raw["repo.json"].decode("utf-8"))
    root = json.loads(raw["root_contents.json"].decode("utf-8"))
    readme_payload, readme = decode_content(raw["readme.json"])
    inference_payload, inference = decode_content(raw["inference.py.json"])
    reference_payload, reference_readme = decode_content(raw["reference_readme.json"])
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
    tree_paths = {str(row.get("path")) for row in tree_payload.get("tree", []) if isinstance(row, dict)}
    repo_license = (repo.get("license") or {}).get("spdx_id")
    audio_backbone = "audio-only" in readme.lower() and "tiger" in readme.lower()
    mixture_only = "--mixture" in inference and "--enroll" not in inference and "--reference" not in inference
    anonymous_output = "anonymous streams" in inference.lower() or "anonymous streams" in readme.lower()
    video_attribution = (
        "video" in readme.lower()
        and "attribution" in readme.lower()
        and "face" in reference_readme.lower()
    )
    gates = {
        "source_evidence_complete": True,
        "explicit_code_license": repo_license == "Apache-2.0",
        "fixed_code_revision": COMMIT == config["official_code"]["commit"],
        "audio_only_backbone": audio_backbone,
        "mixture_only_entrypoint": mixture_only,
        "anonymous_stream_output": anonymous_output,
        "video_or_face_attribution_required": video_attribution,
        "audio_only_enrollment_conditioning": False,
        "target_identity_from_audio_enrollment": False,
        "checkpoint_sha256_sealed": False,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    decision = "NO_GO_V27O_DAVE_NO_AUDIO_ENROLLMENT_KEEP_V5"
    reasons = [
        "official inference.py accepts a mixture path and emits two anonymous streams; it has no enrollment/reference audio argument",
        "official README/reference separates audio-only TIGER-M reconstruction from face/video speaker attribution",
        "DAVE cannot identify the wake-enrolled target speaker in this audio-only contest input",
        "checkpoint was intentionally not downloaded after the mechanism gate failed",
    ]
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27o_dave_source_gate_corrected",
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
            "commit": COMMIT,
            "license_spdx": repo_license,
            "root_license_file_present": "LICENSE" in root_names,
            "evidence": evidence,
            "content_sha256": {
                "readme_api": readme_payload.get("sha"),
                "inference_api": inference_payload.get("sha"),
                "reference_readme_api": reference_payload.get("sha"),
            },
            "tree_api_sha": tree_payload.get("sha"),
        },
        "official_weights": {
            **config["official_weights"],
            "checkpoint_sha256": None,
            "downloaded": False,
        },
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
            "This corrected receipt supersedes no historical receipt; the first V27o receipt remains the transient-fetch record.",
            "The DAVE checkpoint was not downloaded and no audio or Dataset A inference was run.",
            "V5 remains the formal submission baseline.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27o DAVE 来源与机制门禁报告（更正）",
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
        "DAVE 的 TIGER-M 骨干是 audio-only，但官方入口只接收 `mixture`，输出两个匿名流。目标说话人归属由独立的 face/video cue 阶段完成，不能把赛题唤醒音频作为 enrollment 来指定目标人。",
        "",
        "因此在机制门禁阶段停止：不下载 checkpoint，不运行外部音频，不访问 Dataset A，不改变 V5 正式链路。",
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
            "## 固定证据",
            "",
            f"- corrected receipt：`{RECEIPT}`",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- code revision：`{COMMIT}`",
            f"- repository license：`{repo_license}`",
            f"- checkpoint path present in pinned tree：`{'model/real_avse_tiger_m.ckpt' in tree_paths}`；本轮未下载",
            f"- GitHub API README blob：`{readme_payload.get('sha')}`",
            f"- GitHub API inference blob：`{inference_payload.get('sha')}`",
            "",
            "更正说明：原始 `v27o_dave_source_gate_receipt.json` 记录了网络抓取失败；本文件使用已认证 `gh api` 完成固定来源证据，不覆盖原始记录。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
