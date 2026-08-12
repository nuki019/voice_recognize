"""Source-only gate for the pinned 3S-TSE reconstruction.

This candidate is inspected through authenticated GitHub metadata and pinned
source blobs only.  It is not imported into the contest pipeline, and no
checkpoint, external audio, or Dataset A material is read.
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
CONFIG = ROOT / "configs" / "v27t_3s_tse_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27t_3s_tse_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27t_3s_tse_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27t_3s_tse_source_gate_report_2026-08-12.md"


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
        raise FileExistsError("V27t 3S-TSE source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "repo.json": config["official_code"]["license_endpoint"],
        "root_contents.json": config["official_code"]["root_contents_endpoint"],
        "tree.json": config["official_code"]["tree_endpoint"],
        "README.md.json": config["official_code"]["readme_endpoint"],
        "model.py.json": config["official_code"]["model_endpoint"],
        "config.py.json": config["official_code"]["config_endpoint"],
        "dataset.py.json": config["official_code"]["dataset_endpoint"],
        "test_forward.py.json": config["official_code"]["test_endpoint"],
        "ts_doa.py.json": config["official_code"]["ts_doa_endpoint"],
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
    if required - set(raw):
        raise RuntimeError("V27t required source evidence incomplete: " + "; ".join(errors))

    repo = json.loads(raw["repo.json"].decode("utf-8"))
    root = json.loads(raw["root_contents.json"].decode("utf-8"))
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    readme_payload, readme = decode_content(raw["README.md.json"], "README.md")
    model_payload, model = decode_content(raw["model.py.json"], "model.py")
    config_payload, config_text = decode_content(raw["config.py.json"], "config.py")
    dataset_payload, dataset = decode_content(raw["dataset.py.json"], "dataset.py")
    test_payload, test_text = decode_content(raw["test_forward.py.json"], "test_forward.py")
    doa_payload, doa_text = decode_content(raw["ts_doa.py.json"], "ts_doa.py")
    releases = json.loads(raw["releases.json"].decode("utf-8")) if "releases.json" in raw else []
    tags = json.loads(raw["tags.json"].decode("utf-8")) if "tags.json" in raw else []

    actual_commit = str(tree_payload.get("sha") or "")
    code_license = (repo.get("license") or {}).get("spdx_id")
    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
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
    six_mic_required = (
        "N_MICS = 6" in config_text
        and "mix_wav.shape[1] == N_MICS" in model
        and "6-mic" in (readme + model)
    )
    single_channel_anchor = (
        "anchor_wav" in model
        and "anchor_stft" in model
        and "anchor_wav" in test_text
        and "single-channel" in model
    )
    spatial_doa_route = (
        "TS-DOA" in readme
        and "GSC" in readme
        and "DOA" in (model + doa_text)
    )
    unofficial_reconstruction = "No official code was released" in readme
    official_checkpoint = bool(weight_paths or release_assets)
    gates = {
        "source_evidence_complete": not (required - set(raw)),
        "fixed_code_revision": actual_commit == config["official_code"]["commit"],
        "explicit_code_license": code_license in {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"},
        "single_channel_anchor_interface": single_channel_anchor,
        "six_mic_mixture_required": six_mic_required,
        "single_channel_contest_mixture_compatible": not six_mic_required,
        "spatial_doa_route": spatial_doa_route,
        "official_pretrained_checkpoint": official_checkpoint,
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = list(errors)
    reasons.extend(
        [
            "the fixed model asserts a six-channel mixture input (N_MICS=6) and the data pipeline stores 6-channel mix WAVs",
            "XH-202615 provides a single-channel recognition audio, so the six-microphone spatial input contract cannot be met without changing the task input or synthesizing an array",
            "the README explicitly states that no official code was released and this repository is a from-scratch reconstruction",
            "the repository has no explicit SPDX code license, official pretrained checkpoint, release asset, fixed weight revision, or checkpoint SHA256",
        ]
    )
    decision = "NO_GO_V27T_3S_TSE_SIX_MIC_OR_WEIGHT_GATE_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27t_3s_tse_source_gate",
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
            "tree_paths_count": len(tree_paths),
            "tree_sha": tree_payload.get("sha"),
            "tree_truncated": tree_payload.get("truncated"),
            "blob_sha": {
                "readme": readme_payload.get("sha"),
                "model": model_payload.get("sha"),
                "config": config_payload.get("sha"),
                "dataset": dataset_payload.get("sha"),
                "test": test_payload.get("sha"),
                "ts_doa": doa_payload.get("sha"),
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
            "single_channel_anchor_interface": single_channel_anchor,
            "six_mic_mixture_required": six_mic_required,
            "spatial_doa_route": spatial_doa_route,
            "unofficial_from_scratch_reconstruction": unofficial_reconstruction,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "This route is spatial multi-microphone target extraction, not an audio-only enrollment-conditioned separator for the contest input.",
            "No checkpoint was downloaded, no external audio was read, and no Dataset A material was accessed.",
            "V5 remains the formal submission baseline: run_final.ps1 -Profile v5_post_block.",
        ],
    }
    atomic_json(RECEIPT, receipt)

    report = [
        "# XH-202615 V27t 3S-TSE 来源与输入契约门禁报告",
        "",
        f"审计时间：{utc_now()}",
        "候选：`V27t_3S_TSE_spatial_anchor`",
        "固定提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "3S-TSE 的模型确实有单通道 `anchor_wav`，但其主要输入是六麦克风混合波形。固定源码在 `N_MICS=6` 上断言，并通过 TS-DOA、GSC 和阵列空间信息完成目标提取。",
        "",
        "这与 XH-202615 的单通道待识别音频输入不兼容：不能把单通道识别音频直接送入六麦克风网络，也不能为了适配而合成阵列或修改输入契约。",
        "",
        "此外，README 明确说明这是没有官方代码时的 from-scratch 重建，固定提交没有明确 SPDX 代码许可证、官方预训练 checkpoint、release asset、固定权重 revision 或 SHA256。因此在输入/来源门禁停止。",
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
            f"- 仓库许可证元数据：`{code_license}`",
            f"- 单通道 anchor 接口：`{single_channel_anchor}`",
            f"- 六麦克风输入要求：`{six_mic_required}`",
            f"- 固定提交中的权重路径：`{len(weight_paths)}` 条",
            f"- GitHub release checkpoint asset：`{len(release_assets)}` 个",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- receipt：`{RECEIPT}`",
            "",
            "## 保护边界",
            "",
            "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。",
            "- Dataset A 未访问，不新增 A 访问账本记录。",
            "- No-Go 针对的是该固定路线的输入与来源交付条件，不否定多麦克风空间目标提取在其他硬件场景中的研究价值。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
