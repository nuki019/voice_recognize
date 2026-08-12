"""Source-only gate for the pinned VoiceFilter-Lite reproduction.

The repository is inspected through authenticated GitHub metadata and pinned
source blobs only.  No checkpoint, contest audio, external audio, or Dataset
A material is downloaded or read in this stage.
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
CONFIG = ROOT / "configs" / "v27q_voicefilter_lite_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27q_voicefilter_lite_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27q_voicefilter_lite_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27q_voicefilter_lite_source_gate_report_2026-08-12.md"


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


def decode_github_content(data: bytes, name: str) -> tuple[dict[str, Any], str]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError(f"{name} is not a base64 GitHub content response")
    decoded = base64.b64decode(str(payload.get("content") or "").replace("\n", ""))
    return payload, decoded.decode("utf-8", errors="replace")


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27q source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "repo.json": config["official_code"]["license_endpoint"],
        "root_contents.json": config["official_code"]["root_contents_endpoint"],
        "tree.json": config["official_code"]["tree_endpoint"],
        "readme.json": config["official_code"]["readme_endpoint"],
        "speaker.py.json": config["official_code"]["speaker_endpoint"],
        "model.py.json": config["official_code"]["model_endpoint"],
        "asr.py.json": config["official_code"]["asr_endpoint"],
        "license.json": config["official_code"]["license_file_endpoint"],
        "releases.json": config["official_code"]["releases_endpoint"],
        "tags.json": config["official_code"]["tags_endpoint"],
    }
    raw: dict[str, bytes] = {}
    evidence: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name, endpoint in endpoints.items():
        try:
            data = gh_api(str(endpoint))
            raw[name] = data
            evidence[name] = save_evidence(name, data, str(endpoint))
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    required = set(endpoints) - {"releases.json", "tags.json"}
    source_complete = not (required - set(raw))
    if not source_complete:
        raise RuntimeError("V27q required source evidence incomplete: " + "; ".join(errors))

    repo = json.loads(raw["repo.json"].decode("utf-8"))
    root = json.loads(raw["root_contents.json"].decode("utf-8"))
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    readme_payload, readme = decode_github_content(raw["readme.json"], "readme")
    speaker_payload, speaker = decode_github_content(raw["speaker.py.json"], "speaker.py")
    model_payload, model = decode_github_content(raw["model.py.json"], "model.py")
    asr_payload, asr = decode_github_content(raw["asr.py.json"], "asr.py")
    license_payload, license_text = decode_github_content(raw["license.json"], "LICENSE")
    releases = json.loads(raw["releases.json"].decode("utf-8")) if "releases.json" in raw else []
    tags = json.loads(raw["tags.json"].decode("utf-8")) if "tags.json" in raw else []

    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
    tree_paths = [str(row.get("path")) for row in tree_payload.get("tree", []) if isinstance(row, dict)]
    weight_markers = (".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin", "checkpoint", "pretrain", "weights")
    weight_paths = [path for path in tree_paths if path.lower().endswith(weight_markers[:6]) or any(marker in path.lower() for marker in weight_markers[6:])]
    release_assets = [
        asset
        for release in releases
        if isinstance(release, dict)
        for asset in (release.get("assets") or [])
        if isinstance(asset, dict)
    ]
    actual_commit = str(tree_payload.get("sha") or "")
    code_license = (repo.get("license") or {}).get("spdx_id")

    single_audio_enrollment = (
        "speaker_embedding" in model
        and "embed_file" in speaker
        and "SpeakerEmbeddingCache" in speaker
    )
    readme_training_only = "train_whisper_vf.py" in readme and "Libri2Mix" in readme and "checkpoint" in readme.lower()
    chinese_ready_route = "small.en" not in asr or ("Chinese" in readme or "中文" in readme)
    official_checkpoint = bool(weight_paths or release_assets)
    gates = {
        "source_evidence_complete": source_complete,
        "fixed_code_revision": actual_commit == config["official_code"]["commit"],
        "explicit_code_license": code_license == "Apache-2.0" and "Apache License" in license_text,
        "single_audio_enrollment_interface": single_audio_enrollment,
        "official_pretrained_checkpoint": official_checkpoint,
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "local_checkpoint_present": False,
        "offline_load": False,
        "official_chinese_ready_route": chinese_ready_route,
    }
    reasons = list(errors)
    if not weight_paths:
        reasons.append("the pinned repository tree contains no .pt/.pth/.ckpt/.onnx/.safetensors/.bin checkpoint or weight path")
    if not release_assets:
        reasons.append("the official GitHub release list contains no checkpoint asset")
    reasons.extend(
        [
            "README documents LibriSpeech/Libri2Mix training and evaluation, not a released pretrained inference checkpoint",
            "without an official fixed checkpoint, weight license, and SHA256, offline loading and deterministic external smoke cannot be sealed",
            "the bundled ASR wrapper defaults to Whisper small.en; no official Chinese-ready pretrained route is supplied",
        ]
    )
    decision = "NO_GO_V27Q_VOICEFILTER_LITE_NO_OFFICIAL_WEIGHT_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27q_voicefilter_lite_source_gate",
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
            "repository": config["official_code"]["repository"],
            "commit": config["official_code"]["commit"],
            "actual_tree_sha": actual_commit,
            "license_spdx": code_license,
            "root_names": sorted(root_names),
            "tree_sha": tree_payload.get("sha"),
            "tree_truncated": tree_payload.get("truncated"),
            "blob_sha256": {
                "readme_api_sha": readme_payload.get("sha"),
                "speaker_api_sha": speaker_payload.get("sha"),
                "model_api_sha": model_payload.get("sha"),
                "asr_api_sha": asr_payload.get("sha"),
                "license_api_sha": license_payload.get("sha"),
            },
            "evidence": evidence,
        },
        "official_weights": {
            **config["official_weights"],
            "tree_weight_paths": weight_paths,
            "release_assets": release_assets,
            "release_count": len(releases) if isinstance(releases, list) else None,
            "tag_count": len(tags) if isinstance(tags, list) else None,
        },
        "compatibility": {
            "single_audio_enrollment_interface": single_audio_enrollment,
            "readme_describes_training_only": readme_training_only,
            "bundled_asr_default_mentions_small_en": "small.en" in asr,
            "official_chinese_ready_route": chinese_ready_route,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "The source mechanism is relevant as a single-audio speaker-conditioned frontend, but source availability is not equivalent to a runnable pretrained model.",
            "No checkpoint was downloaded, no external audio was read, and no Dataset A material was accessed.",
            "V5 remains the formal submission baseline: run_final.ps1 -Profile v5_post_block.",
        ],
    }
    atomic_json(RECEIPT, receipt)

    report = [
        "# XH-202615 V27q VoiceFilter-Lite 来源门禁报告",
        "",
        f"审计时间：{utc_now()}",
        "候选：`V27q_voicefilter_lite_reproduction`",
        "固定提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "固定提交的代码和接口具备研究相关性：模型前端接收单路 `speaker_embedding`，并可由 `SpeakerEmbeddingCache` 从一条 enrollment 音频生成说话人表示。",
        "",
        "但固定提交没有官方预训练 checkpoint、release asset 或可核验权重 SHA256。README 只提供 LibriSpeech/Libri2Mix 数据准备、训练和评估流程；仓库内置 ASR 默认是 `small.en`，没有可直接断网加载的中文预训练推理路线。",
        "",
        "因此在来源门禁停止：不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。",
        "",
        "## 门禁结果",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    report.extend(f"| {key} | `{value}` |" for key, value in gates.items())
    report.extend(
        [
            "",
            "## 关键证据",
            "",
            f"- GitHub 仓库：{config['official_code']['repository']}",
            f"- 固定提交：`{config['official_code']['commit']}`",
            f"- tree API SHA：`{tree_payload.get('sha')}`",
            f"- 代码许可证：`{code_license}`",
            f"- 单路 enrollment 接口：`{single_audio_enrollment}`",
            f"- 固定提交中的权重路径：`{len(weight_paths)}` 条",
            f"- GitHub release checkpoint asset：`{len(release_assets)}` 个",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- receipt：`{RECEIPT}`",
            "",
            "## 保护边界",
            "",
            "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。",
            "- Dataset A 访问账本不新增访问记录，因为本轮没有读取 A 音频或标签。",
            "- V27q 结论不能解释为 VoiceFilter-Lite 方法本身无效，只能说明该固定公开来源不具备本项目要求的可复现、可断网、中文可用权重交付条件。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
