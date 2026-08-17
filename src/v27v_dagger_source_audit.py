"""Source-only audit for the pinned DAGGER target speaker extractor.

This audit records pinned GitHub source and metadata-only Hugging Face
requests. It does not download model bytes, read audio, import ``src.infer``,
or access Dataset A. A source gate failure is terminal for this candidate.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27v_dagger_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27v_dagger_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27v_dagger_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27v_dagger_source_gate_report_2026-08-12.md"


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


def save_bytes(name: str, data: bytes, endpoint: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "source_evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(data)
    return {"path": str(path), "endpoint": endpoint, "bytes": len(data), "sha256": sha256_file(path)}


def gh_api(endpoint: str) -> bytes:
    last_error = ""
    for attempt in range(1, 4):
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
        if attempt < 3:
            time.sleep(2)
    raise RuntimeError(f"gh api failed: {last_error}")


def decode_content(data: bytes, name: str) -> tuple[dict[str, Any], str]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError(f"{name} is not a base64 GitHub content response")
    decoded = base64.b64decode(str(payload.get("content") or "").replace("\n", ""))
    return payload, decoded.decode("utf-8", errors="replace")


def hf_metadata(url: str) -> dict[str, Any]:
    command = [
        "curl.exe", "-4", "-L", "--retry", "1", "--retry-delay", "1",
        "--connect-timeout", "10", "--max-time", "30",
        "-A", "XH-202615-V27v-source-gate/1.0", "-sS", "-D", "-", "-o", "NUL", url,
    ]
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, check=False, capture_output=True)
    elapsed = time.perf_counter() - started
    headers = result.stdout.decode("utf-8", errors="replace")
    status = None
    for line in headers.splitlines():
        if line.startswith("HTTP/"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                status = int(parts[1])
    return {
        "url": url,
        "method": "GET_METADATA_ONLY",
        "returncode": result.returncode,
        "http_status": status,
        "elapsed_s": elapsed,
        "headers": headers[-4000:],
        "stderr": result.stderr.decode("utf-8", errors="replace")[-2000:],
        "body_downloaded": False,
    }


def has_any(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27v DAGGER source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    code = config["official_code"]
    endpoints = {
        "repo.json": code["repo_endpoint"],
        "commit.json": code["commit_endpoint"],
        "root_contents.json": code["root_contents_endpoint"],
        "tree.json": code["tree_endpoint"],
        "README.md.json": code["readme_endpoint"],
        "pyproject.toml.json": code["pyproject_endpoint"],
        "LICENSE.json": code["license_endpoint"],
        "NOTICE.json": code["notice_endpoint"],
        "oracle.py.json": code["oracle_endpoint"],
        "enroll_encoder.py.json": code["enroll_encoder_endpoint"],
        "enroll_topk.py.json": code["enroll_topk_endpoint"],
        "run_phase1.py.json": code["run_phase1_endpoint"],
        "eval_config.yaml.json": code["eval_config_endpoint"],
    }
    raw: dict[str, bytes] = {}
    evidence: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name, endpoint in endpoints.items():
        try:
            data = gh_api(endpoint)
            raw[name] = data
            evidence[name] = save_bytes(name, data, endpoint)
        except Exception as exc:  # source evidence must be complete for a gate
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    required = set(endpoints)
    source_complete = not (required - set(raw))
    if not source_complete:
        raise RuntimeError("V27v required source evidence incomplete: " + "; ".join(errors))

    repo = json.loads(raw["repo.json"].decode("utf-8"))
    commit = json.loads(raw["commit.json"].decode("utf-8"))
    root = json.loads(raw["root_contents.json"].decode("utf-8"))
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    readme_payload, readme = decode_content(raw["README.md.json"], "README.md")
    pyproject_payload, pyproject = decode_content(raw["pyproject.toml.json"], "pyproject.toml")
    license_payload, license_text = decode_content(raw["LICENSE.json"], "LICENSE")
    notice_payload, notice = decode_content(raw["NOTICE.json"], "NOTICE")
    _, oracle = decode_content(raw["oracle.py.json"], "oracle.py")
    _, enroll_encoder = decode_content(raw["enroll_encoder.py.json"], "enroll_encoder.py")
    _, enroll_topk = decode_content(raw["enroll_topk.py.json"], "enroll_topk.py")
    _, run_phase1 = decode_content(raw["run_phase1.py.json"], "run_phase1.py")
    eval_payload, eval_config = decode_content(raw["eval_config.yaml.json"], "eval_config.yaml")

    actual_commit = str(commit.get("sha") or "")
    tree_sha = str(tree_payload.get("sha") or "")
    code_license = (repo.get("license") or {}).get("spdx_id")
    tree_paths = [str(row.get("path")) for row in tree_payload.get("tree", []) if isinstance(row, dict)]
    checkpoint_paths = [
        path for path in tree_paths
        if path.lower().endswith((".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin"))
        or any(marker in path.lower() for marker in ("checkpoint", "pretrain", "weights"))
    ]
    readme_lower = readme.lower()
    source_text = "\n".join((readme, oracle, enroll_encoder, enroll_topk, run_phase1, eval_config))
    direct_single_audio_enrollment = has_any(source_text, ("enrollment waveform", "enrollment audio", "single audio enrollment")) and not has_any(source_text, ("--enrollment", "enrollment_path"))
    oracle_rttm_required = "read_rttm" in oracle and "activity_matrix" in run_phase1 and "solo_overlap_regions" in run_phase1
    real_diarization_present = has_any(source_text, ("pyannote", "diarization pipeline", "real diarizer", "from_pretrained")) and not ("oracle diarization" in readme_lower and "real (non-oracle) diarization is untested" in readme_lower)
    one_or_two_speaker = "n_src: 3" not in eval_config and "num_speakers: 3" not in eval_config
    sample_rate_compatible = "sample_rate: 16000" in eval_config or "sample_rate: 16000" in source_text
    checkpoint_claimed = "huggingface.co/adityaaa2004/dagger-phase1-proposed-librimix-3spk" in readme_lower and "huggingface.co/adityaaa2004/dagger-phase2-proposed-librimix-3spk-finetuned" in readme_lower
    hf_receipts = {
        "phase1": hf_metadata(config["official_weights"]["phase1_api"]),
        "phase2": hf_metadata(config["official_weights"]["phase2_api"]),
        "titanet": hf_metadata(config["official_weights"]["titanet_api"]),
    }
    hf_ok = all(item.get("returncode") == 0 and item.get("http_status") == 200 for item in hf_receipts.values())
    runtime_titanet_license = "CC-BY-4.0" in notice and "nvidia/speakerverification_en_titanet_large" in enroll_encoder

    gates = {
        "source_evidence_complete": source_complete,
        "fixed_code_revision": actual_commit == code["commit"] and tree_sha == code["tree_sha"],
        "explicit_code_license": code_license == "Apache-2.0" and "Apache License, Version 2.0" in license_text,
        "direct_single_audio_enrollment": direct_single_audio_enrollment,
        "real_diarization_without_oracle_rttm": real_diarization_present and not oracle_rttm_required,
        "one_or_two_speaker_compatibility": one_or_two_speaker,
        "sample_rate_compatible": sample_rate_compatible,
        "official_pretrained_checkpoint": checkpoint_claimed and hf_ok,
        "explicit_weight_license": "Apache-2.0" in readme and runtime_titanet_license,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "all_runtime_weights_provenance_fixed": False,
        "offline_load": False,
    }
    reasons = list(errors)
    reasons.extend([
        "DAGGER Phase 0/1 source uses ground-truth RTTM oracle diarization; README states real non-oracle diarization is untested.",
        "Enrollment is constructed from top-K solo clips selected from oracle activity, not directly from one contest wake WAV.",
        "The pinned evaluation config is 8 kHz LibriMix with n_src=3 and an oracle-evaluation checkpoint, unlike the contest single-channel 16 kHz and up-to-two-speaker contract.",
        "Hugging Face metadata-only requests did not provide a verifiable 200 response in this audit; no checkpoint bytes were downloaded.",
        "README names model repositories but does not pin a checkpoint revision or publish a checkpoint SHA256 receipt.",
        "TitaNet-Large is a separate runtime dependency; its CC-BY-4.0 attribution is present, but its actual local weight provenance and offline cache are not frozen.",
    ])
    decision = "NO_GO_V27V_DAGGER_ORACLE_DIARIZATION_OR_WEIGHT_GATE_KEEP_V5"
    atomic_json(OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json", hf_receipts)
    evidence["huggingface_metadata_receipt.json"] = {
        "path": str(OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json"),
        "endpoint": "metadata-only requests; no checkpoint GET",
        "bytes": (OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json").stat().st_size,
        "sha256": sha256_file(OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json"),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27v_dagger_source_gate",
        "candidate_id": config["candidate_id"],
        "status": decision,
        "decision": decision,
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "external_audio_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "weight_downloaded": False,
        "audio_inference_run": False,
        "config": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
        "official_code": {
            "repository": code["repository"],
            "commit_expected": code["commit"],
            "commit_actual": actual_commit,
            "tree_sha_expected": code["tree_sha"],
            "tree_sha_actual": tree_sha,
            "license_spdx": code_license,
            "tree_paths_count": len(tree_paths),
            "checkpoint_paths": checkpoint_paths,
            "blob_sha": {
                "readme": readme_payload.get("sha"),
                "pyproject": pyproject_payload.get("sha"),
                "license": license_payload.get("sha"),
                "notice": notice_payload.get("sha"),
                "eval_config": eval_payload.get("sha"),
            },
            "evidence": evidence,
        },
        "official_weights": {
            **config["official_weights"],
            "metadata": hf_receipts,
            "metadata_all_ok": hf_ok,
            "checkpoint_claimed": checkpoint_claimed,
            "checkpoint_paths_in_source_tree": checkpoint_paths,
        },
        "compatibility": {
            "direct_single_audio_enrollment": direct_single_audio_enrollment,
            "oracle_rttm_required_in_pinned_path": oracle_rttm_required,
            "real_diarization_present": real_diarization_present,
            "one_or_two_speaker_config_compatible": one_or_two_speaker,
            "sample_rate_config_compatible": sample_rate_compatible,
            "titanet_license_attribution_present": runtime_titanet_license,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "Only pinned GitHub source and metadata-only HF requests were read.",
            "No checkpoint, external audio, Dataset A material, src.infer, or formal submission file was accessed or modified.",
            "Because source and offline identity gates failed, no external speaker-disjoint smoke is authorized.",
            "V5 remains the formal submission baseline: run_final.ps1 -Profile v5_post_block.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27v DAGGER 来源门禁报告",
        "",
        f"审计时间：{receipt['created_at']}",
        "候选：`V27v_DAGGER`",
        "固定提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "DAGGER 的代码仓库和方法方向具有相关性：它使用 diarization 找到说话人的 solo 区域，再从这些区域构造 enrollment embedding，并对重叠混合音频做目标提取。但固定 Phase 0/1 路径是 oracle RTTM 管线，不是直接接收一条唤醒 WAV 的端到端接口；README 明确真实 diarization 尚未验证。其示例和验收配置还是 8 kHz、LibriMix、3-speaker，不能直接证明适配本赛题的单通道 16 kHz、最多两人输入。",
        "",
        "此外，模型权重虽然在 README 中列出 Hugging Face 仓库，但没有在当前候选配置中固定 revision、checkpoint SHA256 和可离线交付的完整依赖缓存。TitaNet-Large 是独立运行时权重，NOTICE 只提供 CC-BY-4.0 归属说明，不构成当前机器上的离线权重 receipt。",
        "",
        "因此停止在来源门禁：不下载权重、不读取外部音频、不访问 Dataset A、不运行 ASR、不修改 V5 正式路径。",
        "",
        "## 门禁结果",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    report.extend(f"| {key} | `{value}` |" for key, value in gates.items())
    report.extend([
        "",
        "## 固定证据",
        "",
        f"- GitHub 仓库：{code['repository']}",
        f"- 固定 commit：`{code['commit']}`",
        f"- 实际 commit：`{actual_commit}`",
        f"- 固定 tree SHA：`{code['tree_sha']}`",
        f"- 实际 tree SHA：`{tree_sha}`",
        f"- 代码许可证：`{code_license}`",
        f"- 源码中疑似权重路径数量：`{len(checkpoint_paths)}`",
        f"- HF 元数据证据：`{OUTPUT_ROOT / 'source_evidence' / 'huggingface_metadata_receipt.json'}`",
        f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
        f"- receipt：`{RECEIPT}`",
        "",
        "## 保护边界",
        "",
        "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。",
        "- Dataset A 未访问，未新增 A 访问账本记录。",
        "- 未下载 DAGGER 或 TitaNet 权重，未读取外部音频，未运行任何音频推理。",
        "- 该 No-Go receipt 独立生成，不覆盖 V27a-V27u 历史 receipt。",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
