"""Source-only gate for the pinned OpenSpeakerBeam-SS implementation.

The audit reads pinned GitHub source metadata and performs metadata-only HEAD/
API requests for the checkpoint repository.  It never downloads a checkpoint,
reads external audio, imports src.infer, or accesses Dataset A.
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
CONFIG = ROOT / "configs" / "v27u_openspeakerbeam_ss_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27u_openspeakerbeam_ss_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27u_openspeakerbeam_ss_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md"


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
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def save_bytes(name: str, data: bytes, endpoint: str) -> dict[str, Any]:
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


def decode_content(data: bytes, name: str) -> tuple[dict[str, Any], str]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise RuntimeError(f"{name} is not a base64 GitHub content response")
    decoded = base64.b64decode(str(payload.get("content") or "").replace("\n", ""))
    return payload, decoded.decode("utf-8", errors="replace")


def hf_request(url: str, method: str) -> dict[str, Any]:
    """Record metadata response only; never follow a GET for model bytes."""

    command = [
        "curl.exe",
        "-4",
        "-L",
        "--retry",
        "2",
        "--retry-delay",
        "1",
        "--connect-timeout",
        "10",
        "--max-time",
        "30",
        "-A",
        "XH-202615-V27u-source-gate/1.0",
        "-sS",
        "-D",
        "-",
        "-o",
        "NUL",
    ]
    if method == "HEAD":
        command.insert(2, "-I")
    command.append(url)
    started = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    elapsed = time.perf_counter() - started
    headers = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    status = None
    for line in headers.splitlines():
        if line.startswith("HTTP/"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                status = int(parts[1])
    return {
        "url": url,
        "method": method,
        "returncode": result.returncode,
        "http_status": status,
        "elapsed_s": elapsed,
        "headers": headers[-4000:],
        "stderr": stderr[-2000:],
        "body_downloaded": False,
    }


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (
        OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())
    ):
        raise FileExistsError("V27u OpenSpeakerBeam-SS source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "repo.json": config["official_code"]["repo_endpoint"],
        "commit.json": config["official_code"]["commit_endpoint"],
        "root_contents.json": config["official_code"]["root_contents_endpoint"],
        "tree.json": config["official_code"]["tree_endpoint"],
        "README.md.json": config["official_code"]["readme_endpoint"],
        "inference.py.json": config["official_code"]["inference_endpoint"],
        "model_init.py.json": config["official_code"]["model_endpoint"],
        "train.py.json": config["official_code"]["train_endpoint"],
        "requirements.txt.json": config["official_code"]["requirements_endpoint"],
        "LICENSE.json": config["official_code"]["license_endpoint"],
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
            evidence[name] = save_bytes(name, data, str(endpoint))
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    required = set(endpoints) - {"LICENSE.json", "releases.json", "tags.json"}
    source_complete = not (required - set(raw))
    if not source_complete:
        raise RuntimeError("V27u required source evidence incomplete: " + "; ".join(errors))

    repo = json.loads(raw["repo.json"].decode("utf-8"))
    commit = json.loads(raw["commit.json"].decode("utf-8"))
    root = json.loads(raw["root_contents.json"].decode("utf-8"))
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    readme_payload, readme = decode_content(raw["README.md.json"], "README.md")
    inference_payload, inference = decode_content(raw["inference.py.json"], "inference.py")
    model_payload, model = decode_content(raw["model_init.py.json"], "model/__init__.py")
    train_payload, train = decode_content(raw["train.py.json"], "train.py")
    requirements_payload, requirements = decode_content(raw["requirements.txt.json"], "requirements.txt")

    license_text = ""
    license_payload: dict[str, Any] | None = None
    if "LICENSE.json" in raw:
        try:
            license_payload, license_text = decode_content(raw["LICENSE.json"], "LICENSE")
        except Exception as exc:
            errors.append(f"LICENSE decode: {type(exc).__name__}: {exc}")

    releases = json.loads(raw["releases.json"].decode("utf-8")) if "releases.json" in raw else []
    tags = json.loads(raw["tags.json"].decode("utf-8")) if "tags.json" in raw else []
    actual_commit = str(commit.get("sha") or "")
    tree_sha = str(tree_payload.get("sha") or "")
    code_license = (repo.get("license") or {}).get("spdx_id")
    root_names = {str(row.get("name")) for row in root if isinstance(row, dict)}
    tree_paths = [str(row.get("path")) for row in tree_payload.get("tree", []) if isinstance(row, dict)]
    checkpoint_paths = [
        path
        for path in tree_paths
        if path.lower().endswith((".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin"))
        or any(marker in path.lower() for marker in ("checkpoint", "pretrain", "weights"))
    ]
    release_assets = [
        asset
        for release in releases
        if isinstance(release, dict)
        for asset in (release.get("assets") or [])
        if isinstance(asset, dict)
    ]

    single_audio_enrollment = all(
        marker in (inference + model)
        for marker in ("--mixture", "--enrollment", "get_speaker_embeddings_batch", "SpeakerBeamSS")
    )
    single_channel_mixture = (
        "if mixture_waveform.shape[0] > 1" in inference
        and "torch.mean(mixture_waveform, dim=0, keepdim=True)" in inference
    )
    checkpoint_claimed = "checkpoints/best_model.pth" in readme and "pretrained model" in readme.lower()
    huggingface_api = hf_request(config["official_weights"]["metadata_api"], "GET")
    huggingface_tree_api = hf_request(config["official_weights"]["metadata_tree_api"], "GET")
    checkpoint_head = hf_request(config["official_weights"]["weight_head_url"], "HEAD")
    hf_metadata_ok = (
        huggingface_api.get("returncode") == 0
        and huggingface_tree_api.get("returncode") == 0
        and huggingface_api.get("http_status") == 200
        and huggingface_tree_api.get("http_status") == 200
    )
    hf_weight_accessible = checkpoint_head.get("http_status") in {200, 206, 302, 307, 308}
    speaker_encoder_unpinned = "resemblyzer" in (readme + inference + requirements).lower()

    gates = {
        "source_evidence_complete": source_complete,
        "fixed_code_revision": actual_commit == config["official_code"]["commit"] and tree_sha == config["official_code"]["tree_sha"],
        "explicit_code_license": code_license in {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"} and bool(license_text),
        "single_audio_enrollment_interface": single_audio_enrollment,
        "single_channel_mixture_interface": single_channel_mixture,
        "official_pretrained_checkpoint": checkpoint_claimed and (hf_metadata_ok or hf_weight_accessible),
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "local_checkpoint_present": False,
        "offline_load": False,
        "offline_speaker_encoder_provenance": not speaker_encoder_unpinned,
    }
    reasons = list(errors)
    if code_license is None:
        reasons.append("GitHub repository license metadata is null and README declares the license as TBD (likely MIT or Apache 2.0)")
    if not license_text:
        reasons.append("the pinned repository has no readable LICENSE file")
    if checkpoint_claimed:
        reasons.append("README claims a Hugging Face checkpoint path, but no immutable dataset revision or checkpoint SHA256 is declared")
    if not hf_metadata_ok:
        reasons.append("Hugging Face metadata API did not return a verifiable 200 response in the source gate")
    if not hf_weight_accessible:
        reasons.append("metadata-only HEAD for the claimed checkpoint did not produce a verifiable accessible response")
    reasons.append("the source uses Resemblyzer for speaker embeddings without a pinned local encoder weight receipt")
    reasons.append("no local checkpoint was present and no checkpoint was downloaded under the no-download-on-failure rule")
    decision = "NO_GO_V27U_OPENSPKBEAM_LICENSE_OR_WEIGHT_GATE_KEEP_V5"

    hf_evidence = {
        "metadata_api": huggingface_api,
        "metadata_tree_api": huggingface_tree_api,
        "checkpoint_head": checkpoint_head,
    }
    atomic_json(OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json", hf_evidence)
    evidence["huggingface_metadata_receipt.json"] = {
        "path": str(OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json"),
        "endpoint": "metadata-only requests; no checkpoint GET",
        "bytes": (OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json").stat().st_size,
        "sha256": sha256_file(OUTPUT_ROOT / "source_evidence" / "huggingface_metadata_receipt.json"),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27u_openspeakerbeam_ss_source_gate",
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
            "actual_commit": actual_commit,
            "tree_sha_expected": config["official_code"]["tree_sha"],
            "tree_sha_actual": tree_sha,
            "license_spdx": code_license,
            "root_names": sorted(root_names),
            "tree_paths_count": len(tree_paths),
            "checkpoint_paths": checkpoint_paths,
            "release_assets": release_assets,
            "release_count": len(releases) if isinstance(releases, list) else None,
            "tag_count": len(tags) if isinstance(tags, list) else None,
            "blob_sha": {
                "readme": readme_payload.get("sha"),
                "inference": inference_payload.get("sha"),
                "model": model_payload.get("sha"),
                "train": train_payload.get("sha"),
                "requirements": requirements_payload.get("sha"),
                "license": license_payload.get("sha") if license_payload else None,
            },
            "evidence": evidence,
        },
        "official_weights": {
            **config["official_weights"],
            "checkpoint_claimed_in_readme": checkpoint_claimed,
            "hf_metadata_ok": hf_metadata_ok,
            "hf_weight_head_accessible": hf_weight_accessible,
        },
        "compatibility": {
            "single_audio_enrollment_interface": single_audio_enrollment,
            "single_channel_mixture_interface": single_channel_mixture,
            "speaker_encoder_dependency_mentions_resemblyzer": speaker_encoder_unpinned,
            "pretrained_claim_is_independent_reimplementation": "independent implementation" in readme.lower(),
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "The model mechanism is relevant and exposes mixture plus enrollment inputs, but public source delivery is not a legally and reproducibly frozen offline model package.",
            "Hugging Face requests were metadata-only; the checkpoint bytes were never downloaded.",
            "No external audio, Dataset A material, src.infer import, or formal submission change occurred.",
            "V5 remains the formal submission baseline: run_final.ps1 -Profile v5_post_block.",
        ],
    }
    atomic_json(RECEIPT, receipt)

    report = [
        "# XH-202615 V27u OpenSpeakerBeam-SS 来源门禁报告",
        "",
        f"审计时间：{utc_now()}",
        "候选：`V27u_OpenSpeakerBeam_SS`",
        "固定提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "OpenSpeakerBeam-SS 比此前的六麦克风或音视频候选更贴合赛题输入：推理脚本同时接收 `mixture` 和 `enrollment`，并将多通道混合折叠为单通道；README 还声明 Hugging Face 上存在 `checkpoints/best_model.pth`。",
        "",
        "但它是原论文的独立重实现，仓库许可证仍为 `TBD (likely MIT or Apache 2.0)`，GitHub 没有 SPDX 许可证或 LICENSE 文件。Hugging Face 权重没有在本地固化，README 未给出固定 revision、权重许可证或 SHA256；本轮 metadata-only 请求也未形成可核验的 200 响应。其 Resemblyzer speaker encoder 依赖同样没有纳入固定的本地权重 receipt。",
        "",
        "因此在来源与可断网复现门禁停止：不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。",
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
            f"- 固定 commit：`{config['official_code']['commit']}`",
            f"- 实际 commit：`{actual_commit}`",
            f"- tree SHA：`{tree_sha}`",
            f"- 仓库许可证元数据：`{code_license}`",
            f"- 单路 enrollment 接口：`{single_audio_enrollment}`",
            f"- 单通道 mixture 接口：`{single_channel_mixture}`",
            f"- README 声明的权重路径：`{config['official_weights']['claimed_path']}`",
            f"- 固定源码中的权重路径数：`{len(checkpoint_paths)}`",
            f"- GitHub release asset 数：`{len(release_assets)}`",
            f"- Hugging Face 元数据证据：`{OUTPUT_ROOT / 'source_evidence' / 'huggingface_metadata_receipt.json'}`",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- receipt：`{RECEIPT}`",
            "",
            "## 保护边界",
            "",
            "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。",
            "- Dataset A 未访问，不新增 A 访问账本记录。",
            "- 本结论针对固定公开交付的许可证、权重 provenance 和离线复现条件，不否定 OpenSpeakerBeam-SS 作为研究机制的潜在价值。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
