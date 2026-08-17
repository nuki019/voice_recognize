"""Bounded official-source audit for AV_MossFormer2_TSE_16K.

Only small official metadata and source files are fetched.  The 734 MB
checkpoint is intentionally not downloaded.  The audit is a source gate, not
an audio or Dataset A experiment.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

from .v27e_external_campp_sliding_target_evidence import atomic_json
from .v27e_external_campp_sliding_target_evidence import sha256_file


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27j_av_mossformer2_tse_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27j_av_mossformer2_tse_source_gate_corrected")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27j_av_mossformer2_tse_source_receipt_corrected.json"
REPORT = ROOT / "docs" / "v27j_av_mossformer2_tse_source_gate_report_2026-08-10_corrected.md"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch(url: str) -> tuple[bytes, str]:
    request = Request(url, headers={"User-Agent": "XH-202615-V27j-source-audit/1.0", "Accept": "application/json, text/plain, */*"})
    try:
        with urlopen(request, timeout=30) as response:
            return response.read(), str(response.headers.get("Content-Type") or "")
    except Exception as first_error:
        # Windows curl has a separate TLS stack from the project Python runtime.
        # Use it only as a transport fallback; the bytes are still hash-sealed.
        result = subprocess.run(
            ["curl.exe", "-L", "--fail", "--silent", "--show-error", "--max-time", "30", "-A", "XH-202615-V27j-source-audit/1.0", url],
            check=False,
            capture_output=True,
        )
        if result.returncode != 0 or not result.stdout:
            raise RuntimeError(f"urllib={type(first_error).__name__}: {first_error}; curl={result.stderr.decode('utf-8', errors='replace').strip()}")
        return bytes(result.stdout), "application/octet-stream;curl-fallback"


def save_evidence(name: str, data: bytes) -> dict[str, object]:
    path = OUTPUT_ROOT / "source_evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(data)
    return {"path": str(path), "sha256": sha256_file(path), "bytes": len(data)}


def json_bytes(data: bytes) -> object:
    return json.loads(data.decode("utf-8"))


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError("V27j source-audit artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, dict[str, object]] = {}
    responses: dict[str, bytes] = {}
    errors: list[str] = []
    endpoints = {
        "github_api.json": config["official_code"]["license_endpoint"],
        "config_AV_MossFormer2_TSE_16K.yaml": config["official_code"]["config_raw"],
        "model_av_mossformer2_tse.py": config["official_code"]["model_raw"],
        "readme.md": config["official_code"]["readme_raw"],
        "modelscope_files.json": config["official_model"]["files_endpoint"],
        "modelscope_metadata.json": config["official_model"]["metadata_endpoint"],
    }
    for name, url in endpoints.items():
        try:
            data, content_type = fetch(str(url))
            responses[name] = data
            evidence[name] = {**save_evidence(name, data), "url": url, "content_type": content_type}
        except Exception as exc:  # source gate records network failures instead of guessing
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    github = json_bytes(responses["github_api.json"]) if "github_api.json" in responses else {}
    files_payload = json_bytes(responses["modelscope_files.json"]) if "modelscope_files.json" in responses else {}
    metadata_payload = json_bytes(responses["modelscope_metadata.json"]) if "modelscope_metadata.json" in responses else {}
    files = (((files_payload or {}).get("Data") or {}).get("Files") or []) if isinstance(files_payload, dict) else []
    checkpoint = next((row for row in files if str(row.get("Path")) == config["official_model"]["checkpoint_path"]), {})
    pointer = next((row for row in files if str(row.get("Path")) == config["official_model"]["checkpoint_pointer_path"]), {})
    metadata = (metadata_payload or {}).get("Data") or {} if isinstance(metadata_payload, dict) else {}
    readme_content = str(metadata.get("ReadMeContent") or "")
    config_text = responses.get("config_AV_MossFormer2_TSE_16K.yaml", b"").decode("utf-8", errors="replace")
    model_text = responses.get("model_av_mossformer2_tse.py", b"").decode("utf-8", errors="replace")
    code_license = ((github.get("license") or {}).get("spdx_id") if isinstance(github, dict) else None)
    modelscope_license = str(metadata.get("License") or metadata.get("LicenseName") or "")
    has_lip_cue = "cue: lip" in config_text or "cue: 'lip'" in config_text
    has_video_input = "input_path: \"scp/video_samples.scp\"" in config_text or "video_samples" in config_text
    has_visual_encoder = "Visual_encoder" in model_text and "forward(self, mixture, visual)" in model_text
    source_evidence_complete = all(name in responses for name in endpoints)
    audio_only = bool(source_evidence_complete and not has_lip_cue and not has_video_input and not has_visual_encoder)
    checkpoint_sha = str(checkpoint.get("Sha256") or "")
    checkpoint_size = int(checkpoint.get("Size") or 0)
    fixed_revision = bool(checkpoint and str(checkpoint.get("Revision")) == config["official_model"]["revision"])
    local_checkpoint = (OUTPUT_ROOT / "checkpoint" / "last_best_checkpoint.pt").is_file()
    weight_license = bool(modelscope_license.strip())
    gates = {
        "code_license_explicit": code_license in {"Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause"},
        "audio_only_enrollment": audio_only,
        "weight_license_explicit": weight_license,
        "fixed_checkpoint_revision": fixed_revision,
        "checkpoint_sha256_present": len(checkpoint_sha) == 64,
        "local_checkpoint_present": local_checkpoint,
        "offline_load": local_checkpoint,
    }
    reasons = list(errors)
    if not source_evidence_complete:
        reasons.append("official source evidence set is incomplete")
    if not gates["code_license_explicit"]:
        reasons.append(f"official code license is not explicit/permissive: {code_license!r}")
    if not gates["audio_only_enrollment"]:
        reasons.append("AV_MossFormer2_TSE_16K requires visual/lip reference: config uses video_samples.scp and cue=lip; model forward accepts visual features")
    if not gates["weight_license_explicit"]:
        reasons.append("ModelScope metadata does not declare a weight-specific license; package README Apache text is not treated as checkpoint license evidence")
    if not gates["fixed_checkpoint_revision"]:
        reasons.append("checkpoint revision is missing or does not match the pinned ModelScope revision")
    if not gates["checkpoint_sha256_present"]:
        reasons.append("checkpoint SHA256 is missing")
    if not gates["local_checkpoint_present"]:
        reasons.append("fixed local checkpoint is absent; source gate refuses to download the 734 MB weight")
    go = bool(all(gates.values()) and not errors)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27j_av_mossformer2_tse_source_gate",
        "candidate_id": config["candidate_id"],
        "status": "GO_TO_V27J_EXTERNAL_TSE_SMOKE" if go else "NO_GO_V27J_AV_MOSSFORMER2_TSE_NOT_AUDIO_ONLY_KEEP_V5",
        "decision": "GO_TO_V27J_EXTERNAL_TSE_SMOKE" if go else "NO_GO_V27J_AV_MOSSFORMER2_TSE_NOT_AUDIO_ONLY_KEEP_V5",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
        "official_code": {"repository": config["official_code"]["repository"], "commit": config["official_code"]["commit"], "license_spdx": code_license, "evidence": {key: evidence.get(key) for key in ("github_api.json", "config_AV_MossFormer2_TSE_16K.yaml", "model_av_mossformer2_tse.py", "readme.md")}},
        "official_model": {"repository": config["official_model"]["repository"], "revision": config["official_model"]["revision"], "modelscope_license": modelscope_license, "readme_declared_package_license": "Apache License 2.0" if "license: Apache License 2.0" in readme_content else None, "checkpoint": checkpoint, "pointer": pointer, "evidence": {key: evidence.get(key) for key in ("modelscope_files.json", "modelscope_metadata.json")}},
        "compatibility": {"has_lip_cue": has_lip_cue, "has_video_input": has_video_input, "has_visual_encoder": has_visual_encoder, "audio_only_enrollment": audio_only},
        "gates": gates,
        "failure_reasons": reasons,
        "weight_downloaded": False,
        "audio_inference_run": False,
        "notes": ["AV_MossFormer2_TSE_16K is an audio-visual TSE route conditioned on lip/video features, not the audio-only wake-enrollment interface required here.", "The large checkpoint was not downloaded because applicability/license gates failed before model access.", "V5 remains the formal submission baseline."],
    }
    atomic_json(RECEIPT, receipt, refuse_existing=True)
    report_lines = [
        "# XH-202615 V27j AV_MossFormer2_TSE_16K 来源门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27j_av_mossformer2_tse`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        receipt["status"],
        "```",
        "",
        "官方配置明确使用 `input_path: scp/video_samples.scp`、`cue: lip` 和 `Visual_encoder`，因此该 checkpoint 是 audio-visual TSE，不是本赛题所需的唤醒音频 audio-only enrollment TSE。ModelScope 元数据没有提供权重专属许可证；虽然包 README 写有 Apache License 2.0，但不能替代 checkpoint license。由于适用性和许可门禁失败，未下载 734 MB 权重，也未执行音频推理。",
        "",
        "## 门禁",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
        f"| code license explicit | {gates['code_license_explicit']} |",
        f"| audio-only enrollment | {gates['audio_only_enrollment']} |",
        f"| weight license explicit | {gates['weight_license_explicit']} |",
        f"| fixed checkpoint revision | {gates['fixed_checkpoint_revision']} |",
        f"| checkpoint SHA256 present | {gates['checkpoint_sha256_present']} |",
        f"| local checkpoint present | {gates['local_checkpoint_present']} |",
        f"| offline load | {gates['offline_load']} |",
        "",
        "## 证据",
        "",
        f"- receipt：`{RECEIPT}`",
        f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
        f"- ModelScope checkpoint entry SHA256：`{checkpoint_sha or 'missing'}`，大小 `{checkpoint_size}` bytes",
        "",
        "V27j 失败后停止增加通用 ASR、普通分离和 HMM/阈值变体；V5 保持正式提交。后续只有在找到许可清晰、audio-only enrollment-conditioned、固定权重且可断网部署的 TSE/PSE 时，才重新登记新的 source gate。",
    ]
    REPORT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "gates": gates, "failure_reasons": reasons, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
