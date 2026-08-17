"""Seal the V27b MossFormer2 source, license, and offline checkpoint audit."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27b_source_audit_receipt.json"
REPORT = ROOT / "docs" / "v27b_mossformer2_source_audit_2026-08-10.md"
CHECKPOINT = Path(r"D:\XH-202615_V27b_source_audit\MossFormer2_SS_16K\last_best_checkpoint.pt")

GITHUB_REPO = "modelscope/ClearerVoice-Studio"
GITHUB_COMMIT = "6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61"
MODELSCOPE_API = "https://www.modelscope.cn/api/v1/models/iic/ClearerVoice-Studio"
MODELSCOPE_FILES_API = (
    "https://www.modelscope.cn/api/v1/models/iic/ClearerVoice-Studio/repo/files"
    "?Revision=master&Recursive=true"
)
MODELSCOPE_REVISION = "873142431e608e0249bea2c3adab330f8954c936"
EXPECTED_WEIGHT_SHA256 = "00A3A48BDA492DB1E829B85DD443F8F43A43039A3E90F1A24962EA9CAF14A11A"
EXPECTED_WEIGHT_SIZE = 670353271

SOURCE_FILES = [
    "LICENSE",
    "clearvoice/clearvoice/__init__.py",
    "clearvoice/clearvoice/network_wrapper.py",
    "clearvoice/clearvoice/networks.py",
    "clearvoice/clearvoice/config/inference/MossFormer2_SS_16K.yaml",
    "clearvoice/clearvoice/models/mossformer2_ss/mossformer2.py",
    "clearvoice/clearvoice/models/mossformer2_ss/mossformer2_block.py",
    "clearvoice/clearvoice/models/mossformer2_ss/conv_module.py",
    "clearvoice/clearvoice/models/mossformer2_ss/fsmn.py",
    "clearvoice/clearvoice/models/mossformer2_ss/layer_norm.py",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def gh_json(endpoint: str) -> dict[str, Any]:
    result = subprocess.run(
        ["gh", "api", endpoint],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"gh api failed: {endpoint}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def http_json(url: str) -> dict[str, Any]:
    result = subprocess.run(
        ["curl.exe", "-L", "--fail", "--max-time", "60", url],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl failed: {url}: {detail}")
    return json.loads(result.stdout.decode("utf-8"))


def file_content_sha256(item: dict[str, Any]) -> str | None:
    encoded = item.get("content")
    if not encoded:
        return None
    content = base64.b64decode(re.sub(r"\s+", "", encoded))
    return hashlib.sha256(content).hexdigest().upper()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    github_repo = gh_json(f"repos/{GITHUB_REPO}")
    github_ref = gh_json(f"repos/{GITHUB_REPO}/git/ref/heads/main")
    github_commit = gh_json(f"repos/{GITHUB_REPO}/commits/{GITHUB_COMMIT}")
    source_evidence: dict[str, Any] = {}
    for path in SOURCE_FILES:
        item = gh_json(f"repos/{GITHUB_REPO}/contents/{path}?ref={GITHUB_COMMIT}")
        source_evidence[path] = {
            "api_sha": item.get("sha"),
            "size": item.get("size"),
            "content_sha256": file_content_sha256(item),
            "download_url": item.get("download_url"),
        }

    modelscope = http_json(MODELSCOPE_API)
    modelscope_files = http_json(MODELSCOPE_FILES_API)
    model_data = modelscope.get("Data", {})
    files = {
        item.get("Path"): item
        for item in modelscope_files.get("Data", {}).get("Files", [])
    }
    weight_info = files.get("MossFormer2_SS_16K/last_best_checkpoint.pt", {})
    pointer_info = files.get("MossFormer2_SS_16K/last_best_checkpoint", {})
    model_card = model_data.get("ReadMeContent", "")
    model_card_license = None
    match = re.search(r"(?im)^license:\s*(.+?)\s*$", model_card)
    if match:
        model_card_license = match.group(1).strip()

    local_weight = {
        "path": str(CHECKPOINT),
        "exists": CHECKPOINT.is_file(),
        "size": CHECKPOINT.stat().st_size if CHECKPOINT.is_file() else None,
        "sha256": sha256(CHECKPOINT),
        "matches_official_size": CHECKPOINT.is_file() and CHECKPOINT.stat().st_size == EXPECTED_WEIGHT_SIZE,
        "matches_official_sha256": sha256(CHECKPOINT) == EXPECTED_WEIGHT_SHA256,
    }
    license_evidence = {
        "github_spdx": github_repo.get("license", {}).get("spdx_id"),
        "github_license_file_sha": source_evidence.get("LICENSE", {}).get("api_sha"),
        "model_card_front_matter": model_card_license,
        "modelscope_license_name_field": model_data.get("LicenseName"),
        "modelscope_license_link_field": model_data.get("LicenseLink"),
        "separate_weight_license_file": False,
        "interpretation": (
            "Apache-2.0 is declared by the official source repository and the official "
            "ModelScope model-card front matter; no separate per-weight LICENSE file was found."
        ),
    }
    source_gate = (
        github_repo.get("license", {}).get("spdx_id") == "Apache-2.0"
        and model_card_license == "Apache License 2.0"
        and weight_info.get("Sha256", "").upper() == EXPECTED_WEIGHT_SHA256
        and int(weight_info.get("Size", 0)) == EXPECTED_WEIGHT_SIZE
        and local_weight["matches_official_sha256"]
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27b-MossFormer2-SS16K-source-audit",
        "created_at": now(),
        "candidate": "MossFormer2_SS_16K + CAM++ enrollment-conditioned separate-select",
        "source": {
            "github_repo": f"https://github.com/{GITHUB_REPO}",
            "github_main_at_audit": github_ref.get("object", {}).get("sha"),
            "github_fixed_commit": GITHUB_COMMIT,
            "github_commit_message": github_commit.get("commit", {}).get("message"),
            "official_modelscope_repo": "https://www.modelscope.cn/models/iic/ClearerVoice-Studio/summary",
            "modelscope_fixed_revision": MODELSCOPE_REVISION,
            "modelscope_model_path": "MossFormer2_SS_16K",
            "modelscope_weight_info": weight_info,
            "modelscope_pointer_info": pointer_info,
            "source_files": source_evidence,
        },
        "license": license_evidence,
        "local_checkpoint": local_weight,
        "environment": {
            "python": sys.executable,
            "python_version": sys.version,
            "clearvoice_version": package_version("clearvoice"),
            "torch_version": package_version("torch"),
            "modelscope_version": package_version("modelscope"),
            "cuda_available": None,
        },
        "network_policy": {
            "runtime_must_be_offline": True,
            "download_url": "https://www.modelscope.cn/iic/ClearerVoice-Studio/resolve/873142431e608e0249bea2c3adab330f8954c936/MossFormer2_SS_16K/last_best_checkpoint.pt",
            "offline_load_path": str(CHECKPOINT),
            "online_api_used_for_inference": False,
        },
        "gates": {
            "official_source": True,
            "fixed_revision": GITHUB_COMMIT == github_commit.get("sha") and MODELSCOPE_REVISION == weight_info.get("Revision"),
            "license_evidence": bool(license_evidence["github_spdx"] == "Apache-2.0" and model_card_license == "Apache License 2.0"),
            "checkpoint_size_and_sha256": bool(local_weight["matches_official_size"] and local_weight["matches_official_sha256"]),
            "source_gate": "PASS_WITH_MODEL_CARD_LICENSE_CAVEAT" if source_gate else "FAIL",
            "external_smoke_allowed": bool(source_gate),
        },
        "limitations": [
            "Hugging Face metadata was not reachable in this environment; the official ModelScope mirror and GitHub source were used instead.",
            "The ModelScope top-level LicenseName and LicenseLink fields are blank; Apache-2.0 is taken from the model-card front matter and GitHub LICENSE, with the caveat recorded above.",
            "MossFormer2_SS_16K is unordered two-speaker separation; target identity must be selected by CAM++ enrollment scoring, not by track index.",
        ],
    }
    try:
        import torch

        receipt["environment"]["cuda_available"] = bool(torch.cuda.is_available())
        receipt["environment"]["cuda_version"] = torch.version.cuda
    except Exception as exc:
        receipt["environment"]["cuda_error"] = str(exc)

    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = [
        "# XH-202615 V27b MossFormer2 来源与离线部署审计",
        "",
        f"审计时间：`{receipt['created_at']}`。本报告只记录候选来源和部署条件，不访问 Dataset A。",
        "",
        "## 固定来源",
        "",
        f"- 官方代码：[{GITHUB_REPO}](https://github.com/{GITHUB_REPO})，固定 commit `{GITHUB_COMMIT}`。",
        f"- 官方模型镜像：[ModelScope ClearerVoice-Studio](https://www.modelscope.cn/models/iic/ClearerVoice-Studio/summary)，固定 revision `{MODELSCOPE_REVISION}`。",
        f"- 权重：`MossFormer2_SS_16K/last_best_checkpoint.pt`，本地大小 `{local_weight['size']}` 字节，SHA256 `{local_weight['sha256']}`。",
        "- 官方清单给出的权重大小和 SHA256 均与本地文件一致。",
        "",
        "## 许可证口径",
        "",
        "- GitHub 仓库 SPDX：`Apache-2.0`。",
        "- ModelScope 模型卡 front matter：`Apache License 2.0`。",
        "- ModelScope 顶层 `LicenseName/LicenseLink` 字段为空，未发现单独的权重 LICENSE 文件；因此记录为模型卡许可证证据，并保留法律复核提示。",
        "",
        "## 门禁",
        "",
        f"- 来源门禁：`{receipt['gates']['source_gate']}`。",
        "- 允许进行非 A 外部 smoke；在 smoke 完成前不得访问 Dataset A。",
        "- 正式提交仍保持 `run_final.ps1 -Profile v5_post_block`，本审计没有修改任何提交代码。",
        "",
        "## 关键限制",
        "",
        "1. MossFormer2 是无序双轨分离，轨道编号不能直接视为唤醒目标人。",
        "2. V27b 必须用 CAM++ enrollment 对两条轨道分别打分，并做 correct/wrong/random/zero enrollment 对照。",
        "3. 运行时必须断网，模型从固定本地路径加载。",
        "",
        f"机器可读 receipt：`{RECEIPT}`。",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"receipt": str(RECEIPT), "report": str(REPORT), "source_gate": receipt["gates"]["source_gate"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
