"""Source-only gate for the official DAE-TSE repository.

DAE-TSE is inspected as a mechanism candidate only.  The gate stops before
checkpoint download because the fixed input contract is keyword/phoneme text,
not a single wake-audio enrollment waveform.  No external audio and no
Dataset A material are read.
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
CONFIG = ROOT / "configs" / "v27r_dae_tse_source_gate.json"
OUTPUT_ROOT = Path(r"D:\XH-202615_V27r_dae_tse_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27r_dae_tse_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27r_dae_tse_source_gate_report_2026-08-12.md"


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
        raise FileExistsError("V27r DAE-TSE source-gate artifacts already exist")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    endpoints = {
        "repo.json": config["official_code"]["license_endpoint"],
        "tree.json": config["official_code"]["tree_endpoint"],
        "README.md.json": config["official_code"]["readme_endpoint"],
        "infer.py.json": config["official_code"]["infer_endpoint"],
        "dataset.py.json": config["official_code"]["dataset_endpoint"],
        "processor.py.json": config["official_code"]["processor_endpoint"],
        "AEDKWSASRPhone.py.json": config["official_code"]["kce_endpoint"],
        "LICENSE.json": config["official_code"]["license_file_endpoint"],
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

    if errors:
        raise RuntimeError("V27r source evidence incomplete: " + "; ".join(errors))

    repo = json.loads(raw["repo.json"].decode("utf-8"))
    tree_payload = json.loads(raw["tree.json"].decode("utf-8"))
    readme_payload, readme = decode_content(raw["README.md.json"], "README.md")
    infer_payload, infer = decode_content(raw["infer.py.json"], "infer.py")
    dataset_payload, dataset = decode_content(raw["dataset.py.json"], "dataset.py")
    processor_payload, processor = decode_content(raw["processor.py.json"], "processor.py")
    kce_payload, kce = decode_content(raw["AEDKWSASRPhone.py.json"], "AEDKWSASRPhone.py")
    license_payload, license_text = decode_content(raw["LICENSE.json"], "LICENSE")

    actual_commit = str(tree_payload.get("sha") or "")
    code_license = (repo.get("license") or {}).get("spdx_id")
    tree_paths = [str(row.get("path")) for row in tree_payload.get("tree", []) if isinstance(row, dict)]
    keyword_text_cue = (
        "only **keywords**" in readme
        and "no clean enrollment utterance" in readme
        and "test_text_enroll" in infer
        and "kw_label" in dataset
        and "phoneme" in (readme + processor + kce).lower()
    )
    audio_enrollment_input = any(
        marker in (infer + dataset + processor).lower()
        for marker in (
            "enrollment_audio",
            "enrollment_wav",
            "reference_audio",
            "reference_wav",
            "enroll_wav",
            "speaker_enrollment_path",
        )
    )
    chinese_ready_route = any(marker in readme.lower() for marker in ("chinese", "中文", "mandarin"))
    lib_mix_english_route = "librimix" in readme.lower() and "g2p_en" in readme.lower()
    gates = {
        "source_evidence_complete": True,
        "fixed_code_revision": actual_commit == config["official_code"]["commit"],
        "explicit_code_license": code_license == "Apache-2.0" and "Apache License" in license_text,
        "single_audio_enrollment_input": audio_enrollment_input,
        "keyword_text_cue_input": keyword_text_cue,
        "official_chinese_ready_route": chinese_ready_route,
        "official_checkpoint_and_sha256": False,
        "offline_load": False,
    }
    reasons = [
        "the official README defines the method as keyword-guided extraction and explicitly says no clean enrollment utterance is required",
        "the fixed inference entry point requires --test_text_enroll and constructs a TC-ASR keyword cue; it does not accept a wake-audio enrollment path",
        "the KCE model consumes phoneme/keyword labels (kw_label) and uses mixture-keyword cross-attention, so a Dataset A wake WAV cannot be passed as the required cue without changing the method",
        "the official example is LibriMix with g2p_en and ships English phoneme resources; no Chinese-ready official route is documented",
        "checkpoint provenance was not evaluated or downloaded after the input-contract gate failed",
    ]
    decision = "NO_GO_V27R_DAE_TSE_KEYWORD_CUE_NOT_AUDIO_ENROLLMENT_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27r_dae_tse_source_gate",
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
                "infer": infer_payload.get("sha"),
                "dataset": dataset_payload.get("sha"),
                "processor": processor_payload.get("sha"),
                "kce": kce_payload.get("sha"),
                "license": license_payload.get("sha"),
            },
            "evidence": evidence,
        },
        "official_weights": {
            **config["official_weights"],
            "downloaded": False,
            "provenance_status": "not_evaluated_after_input_contract_failure",
        },
        "compatibility": {
            "single_audio_enrollment_input": audio_enrollment_input,
            "keyword_text_cue_input": keyword_text_cue,
            "librimix_english_route": lib_mix_english_route,
            "official_chinese_ready_route": chinese_ready_route,
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "DAE-TSE is a relevant research mechanism for keyword-guided target extraction, but its keyword cue is not interchangeable with the contest wake-audio enrollment input.",
            "No checkpoint was downloaded; no external audio, Dataset A audio, labels, or evaluation key were accessed.",
            "V5 remains the formal submission baseline: run_final.ps1 -Profile v5_post_block.",
        ],
    }
    atomic_json(RECEIPT, receipt)

    report = [
        "# XH-202615 V27r DAE-TSE 来源与输入契约门禁报告",
        "",
        f"审计时间：{utc_now()}",
        "候选：`V27r_DAE_TSE_keyword_cue`",
        "固定提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "DAE-TSE 的研究目标与本题很接近：它利用目标说话人说出的关键词，通过 Detect–Attend–Extract 进行目标人提取。",
        "",
        "但固定官方实现的输入契约不是‘唤醒音频作为 enrollment’，而是 `--test_text_enroll` 指向的关键词文本/音素序列。README 明确写出 no clean enrollment utterance is required；推理入口要求 `test_text_enroll`，KCE 侧消费 `kw_label` 和 phoneme token。把赛题唤醒 WAV 替换成该 cue 需要改变输入契约和模型路径，不能作为无改动候选进入外部 smoke。",
        "",
        "官方示例是 LibriMix + `g2p_en` 的英文路线，没有中文关键词/中文音素的官方预训练推理路径。由于输入契约门禁已失败，本轮不下载 Hugging Face 权重、不评估权重 SHA256、不运行任何音频。",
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
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            f"- receipt：`{RECEIPT}`",
            "- 官方权重：README 中仅保留官方 Hugging Face 入口；因机制门禁失败，本轮未下载。",
            "",
            "## 保护边界",
            "",
            "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。",
            "- Dataset A 未访问，不新增 A 访问账本记录。",
            "- 该结论否定的是本题无改动接入条件，不否定 DAE-TSE 作为关键词条件目标人提取研究方向的学术价值。",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
