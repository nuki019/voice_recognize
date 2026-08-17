"""Source-only gate for the pinned TD-SpeakerBeam PyTorch implementation.

Only authenticated GitHub metadata and pinned source blobs are saved.  The
gate stops before any checkpoint or audio is downloaded, and never reads
Dataset A material.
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
CONFIG = ROOT / "configs" / "v27s_td_speakerbeam_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27s_td_speakerbeam_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27s_td_speakerbeam_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27s_td_speakerbeam_source_gate_report_2026-08-12.md"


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


def decode_content(data: bytes, name: str) -> tuple[dict[str, Any], str]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError(f"{name} is not a base64 GitHub content response")
    decoded = base64.b64decode(str(payload.get("content") or "").replace("\n", ""))
    return payload, decoded.decode("utf-8", errors="replace")


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27s TD-SpeakerBeam source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "repo.json": config["official_code"]["license_endpoint"],
        "tree.json": config["official_code"]["tree_endpoint"],
        "README.md.json": config["official_code"]["readme_endpoint"],
        "td_speakerbeam.py.json": config["official_code"]["model_endpoint"],
        "librimix_informed.py.json": config["official_code"]["dataset_endpoint"],
        "eval.py.json": config["official_code"]["eval_endpoint"],
        "LICENSE.json": config["official_code"]["license_file_endpoint"],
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

    required = set(endpoints) - {"releases.json", "tags.json", "eval.py.json"}
    if required - set(raw):
        raise RuntimeError("V27s required source evidence incomplete: " + "; ".join(errors))

    repo = json.loads(raw["repo.json"].decode("utf-8"))
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    readme_payload, readme = decode_content(raw["README.md.json"], "README.md")
    model_payload, model = decode_content(raw["td_speakerbeam.py.json"], "td_speakerbeam.py")
    dataset_payload, dataset = decode_content(raw["librimix_informed.py.json"], "librimix_informed.py")
    license_payload, license_text = decode_content(raw["LICENSE.json"], "LICENSE")
    eval_payload = None
    eval_text = ""
    if "eval.py.json" in raw:
        try:
            eval_payload, eval_text = decode_content(raw["eval.py.json"], "eval.py")
        except Exception as exc:
            errors.append(f"eval.py.json decode: {type(exc).__name__}: {exc}")
    releases = json.loads(raw["releases.json"].decode("utf-8")) if "releases.json" in raw else []
    tags = json.loads(raw["tags.json"].decode("utf-8")) if "tags.json" in raw else []

    actual_commit = str(tree_payload.get("sha") or "")
    code_license = (repo.get("license") or {}).get("spdx_id")
    tree_paths = [str(row.get("path")) for row in tree_payload.get("tree", []) if isinstance(row, dict)]
    weight_suffixes = (".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin")
    weight_paths = [
        path
        for path in tree_paths
        if path.lower().endswith(weight_suffixes)
        or any(marker in path.lower() for marker in ("checkpoint", "pretrain", "weights"))
    ]
    release_assets = [
        asset
        for release in releases
        if isinstance(release, dict)
        for asset in (release.get("assets") or [])
        if isinstance(asset, dict)
    ]
    single_audio_enrollment = (
        "enroll" in model.lower()
        and "enroll_emb" in model
        and "read enrollment" in dataset.lower()
        and "sf.read(enroll_path" in dataset
    )
    documented_model_path = "best_model.pth" in readme
    official_checkpoint = bool(weight_paths or release_assets)
    gates = {
        "source_evidence_complete": not (required - set(raw)),
        "fixed_code_revision": actual_commit == config["official_code"]["commit"],
        "explicit_code_license": code_license == "Apache-2.0" and "Apache License" in license_text,
        "single_audio_enrollment_interface": single_audio_enrollment,
        "official_pretrained_checkpoint": official_checkpoint,
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = list(errors)
    if documented_model_path:
        reasons.append("README names exp/speakerbeam/best_model.pth as an evaluation input, but does not provide an official download or immutable source")
    if not weight_paths:
        reasons.append("the pinned repository tree contains no .pt/.pth/.ckpt/.onnx/.safetensors/.bin checkpoint or weight path")
    if not release_assets:
        reasons.append("the official GitHub release list contains no checkpoint asset")
    reasons.extend(
        [
            "the repository is a code port and its documented workflow trains SpeakerBeam locally on Libri2Mix before evaluation",
            "without a fixed checkpoint, weight license, and SHA256, offline external smoke cannot be reproduced or sealed",
        ]
    )
    decision = "NO_GO_V27S_TD_SPEAKERBEAM_NO_OFFICIAL_WEIGHT_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27s_td_speakerbeam_source_gate",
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
            "tree_paths_count": len(tree_paths),
            "tree_sha": tree_payload.get("sha"),
            "tree_truncated": tree_payload.get("truncated"),
            "blob_sha": {
                "readme": readme_payload.get("sha"),
                "model": model_payload.get("sha"),
                "dataset": dataset_payload.get("sha"),
                "eval": eval_payload.get("sha") if eval_payload else None,
                "license": license_payload.get("sha"),
            },
            "evidence": evidence,
        },
        "official_weights": {
            **config["official_weights"],
            "tree_weight_paths": weight_paths,
            "release_assets": release_assets,
            "release_count": len(releases) if isinstance(releases, list) else None,
            "tag_count": len(tags) if isinstance(tags, list) else None,
            "documented_model_path_present": documented_model_path,
        },
        "compatibility": {
            "single_audio_enrollment_interface": single_audio_enrollment,
            "documented_local_model_path": documented_model_path,
            "eval_source_mentions_model_path": "model_path" in eval_text,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "The TD-SpeakerBeam mechanism is relevant and accepts a clean enrollment waveform, but the pinned public checkout does not deliver a runnable pretrained model.",
            "No checkpoint was downloaded, no external audio was read, and no Dataset A material was accessed.",
            "V5 remains the formal submission baseline: run_final.ps1 -Profile v5_post_block.",
        ],
    }
    atomic_json(RECEIPT, receipt)

    report = [
        "# XH-202615 V27s TD-SpeakerBeam 来源门禁报告",
        "",
        f"审计时间：{utc_now()}",
        "候选：`V27s_TD_SpeakerBeam_PyTorch`",
        "固定提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "固定源码具备目标人提取所需的单路 enrollment 接口：`librimix_informed.py` 读取 `enroll_path`，模型通过 `enroll_emb` 进入 informed mask 网络。",
        "",
        "但固定提交是代码移植和 Libri2Mix recipe，不是可直接运行的预训练模型交付。README 只把 `exp/speakerbeam/best_model.pth` 作为评估时的本地输入，没有官方 checkpoint 下载、release asset、固定权重 revision 或 SHA256。",
        "",
        "因此在权重来源门禁停止：不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。",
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
            "## 固定证据",
            "",
            f"- GitHub 仓库：{config['official_code']['repository']}",
            f"- 固定提交：`{config['official_code']['commit']}`",
            f"- tree API SHA：`{actual_commit}`",
            f"- 代码许可证：`{code_license}`",
            f"- 单路 enrollment 接口：`{single_audio_enrollment}`",
            f"- 文档模型路径：`{config['official_weights']['documented_local_path']}`",
            f"- 固定提交中的权重路径：`{len(weight_paths)}` 条",
            f"- GitHub release checkpoint asset：`{len(release_assets)}` 个",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- receipt：`{RECEIPT}`",
            "",
            "## 保护边界",
            "",
            "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。",
            "- Dataset A 未访问，不新增 A 访问账本记录。",
            "- No-Go 针对的是该固定公开来源缺少可复现权重，不否定 TD-SpeakerBeam 作为目标人提取机制的研究价值。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
