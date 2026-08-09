"""V25b Phase 0 audit.

The audit is deliberately independent of the submission inference path. It only
checks Dataset A container/audio coverage, frozen external-data metadata, the
frozen pVAD protocol, and protected default-file hashes. It never reads the
Dataset A reference-text value and never creates training examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import wave
from collections import Counter
from pathlib import Path
from typing import Any

from .v25b_phase0_materialize import validate_split_payload
from .v25b_pvad_scaffold import PVADArchitecture, expected_parameter_count


DEFAULT_MANIFEST = "configs/v25b_phase0_external_data_manifest.json"
DEFAULT_CONFIG = "configs/v25b_phase0_experiment.json"
DEFAULT_OUTPUT = "outputs/v25b_phase0_audit.json"
DEFAULT_REPORT = "docs/v25b_phase0_preflight_audit_2026-08-08.md"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_numeric(values: list[float]) -> dict[str, float | None]:
    return {
        "min": min(values) if values else None,
        "median": quantile(values, 0.5),
        "p95": quantile(values, 0.95),
        "max": max(values) if values else None,
    }


def inspect_audio(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        record["error"] = "missing"
        return record
    try:
        with wave.open(str(path), "rb") as wav:
            params = wav.getparams()
            record.update(
                {
                    "sample_rate_hz": params.framerate,
                    "channels": params.nchannels,
                    "sample_width_bytes": params.sampwidth,
                    "frames": params.nframes,
                    "duration_s": params.nframes / float(params.framerate),
                    "compression": params.comptype,
                    "valid": params.framerate > 0 and params.nframes > 0,
                }
            )
    except (OSError, EOFError, wave.Error, ZeroDivisionError) as exc:
        record["error"] = type(exc).__name__
        record["valid"] = False
    return record


def audit_dataset_a(repo_root: Path) -> dict[str, Any]:
    """Inspect only IDs, audio paths and WAV headers from the two A manifests."""

    manifests = [
        ("positive_manifest", repo_root / "datasetA" / "pos.jsonl"),
        ("negative_manifest", repo_root / "datasetA" / "neg_new.jsonl"),
    ]
    ids: list[str] = []
    audio_records: list[dict[str, Any]] = []
    manifest_rows: dict[str, int] = {}
    parse_errors: list[dict[str, Any]] = []

    for manifest_name, manifest_path in manifests:
        row_count = 0
        if not manifest_path.is_file():
            parse_errors.append({"manifest": str(manifest_path), "error": "missing_manifest"})
            manifest_rows[manifest_name] = 0
            continue
        for line_number, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                parse_errors.append(
                    {"manifest": str(manifest_path), "line": line_number, "error": type(exc).__name__}
                )
                continue
            row_count += 1
            ids.append(str(row.get("id", "")))
            for role in ("wake", "command"):
                field = "唤醒音频" if role == "wake" else "识别音频"
                value = row.get(field)
                audio_path = Path(str(value)) if value is not None else Path("")
                if not audio_path.is_absolute():
                    audio_path = repo_root / "datasetA" / audio_path
                audio = inspect_audio(audio_path)
                audio.update({"manifest": manifest_name, "row": row_count, "role": role})
                audio_records.append(audio)
        manifest_rows[manifest_name] = row_count

    valid_records = [record for record in audio_records if record.get("valid")]
    durations = [float(record["duration_s"]) for record in valid_records]
    sample_rates = Counter(str(record.get("sample_rate_hz")) for record in valid_records)
    channels = Counter(str(record.get("channels")) for record in valid_records)
    widths = Counter(str(record.get("sample_width_bytes")) for record in valid_records)
    invalid_records = [record for record in audio_records if not record.get("valid")]
    non_16k = [record for record in valid_records if record.get("sample_rate_hz") != 16000]
    non_mono = [record for record in valid_records if record.get("channels") != 1]
    non_pcm16 = [record for record in valid_records if record.get("sample_width_bytes") != 2]
    return {
        "mode": "unlabeled_format_coverage_only",
        "manifests": manifest_rows,
        "rows": sum(manifest_rows.values()),
        "audio_records": len(audio_records),
        "expected_audio_records": sum(manifest_rows.values()) * 2,
        "unique_ids": len(set(ids)),
        "duplicate_id_count": len(ids) - len(set(ids)),
        "parse_error_count": len(parse_errors),
        "parse_error_examples": parse_errors[:10],
        "valid_audio_records": len(valid_records),
        "invalid_audio_records": len(invalid_records),
        "invalid_examples": invalid_records[:10],
        "sample_rate_counts": dict(sample_rates),
        "channel_counts": dict(channels),
        "sample_width_counts": dict(widths),
        "non_16k_count": len(non_16k),
        "non_mono_count": len(non_mono),
        "non_pcm16_count": len(non_pcm16),
        "duration_s": summarize_numeric(durations),
        "label_values_read": False,
        "training_examples_created": False,
        "pseudo_labels_created": False,
        "hard_negative_mining_performed": False,
        "normalizer_fit_performed": False,
    }


def audit_external_manifest(repo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    datasets = manifest.get("datasets", [])
    required_ids = {"aishell3_slr93", "librispeech_slr12", "musan_slr17", "rirs_noises_slr28"}
    actual_ids = {str(item.get("id")) for item in datasets}
    archive_receipts = []
    for item in datasets:
        archive = item.get("local_archive")
        archive_path = repo_root / str(archive) if archive else None
        sha = item.get("sha256")
        actual_sha = sha256_file(archive_path) if archive_path and archive_path.is_file() else None
        sha_populated = bool(isinstance(sha, str) and re.fullmatch(r"[0-9A-Fa-f]{64}", sha))
        archive_receipts.append(
            {
                "id": item.get("id"),
                "download_status": item.get("download_status"),
                "archive_present": bool(archive_path and archive_path.is_file()),
                "archive_size_bytes": archive_path.stat().st_size if archive_path and archive_path.is_file() else None,
                "sha256_populated": sha_populated,
                "manifest_sha256": str(sha).upper() if sha_populated else None,
                "actual_sha256": actual_sha,
                "sha256_matches": bool(sha_populated and actual_sha and str(sha).upper() == actual_sha),
                "license": item.get("license"),
                "license_evidence_present": bool(item.get("license_evidence")),
            }
        )
    split = manifest.get("split_protocol", {})
    split_files = [repo_root / str(path) for path in split.get("speaker_manifest_files", [])]
    split_payloads = []
    for path in split_files:
        if not path.is_file():
            split_payloads.append({})
            continue
        try:
            split_payloads.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            split_payloads.append({})
    split_materialized_status = bool(split_files) and all(
        path.is_file() and payload.get("status") == "materialized"
        for path, payload in zip(split_files, split_payloads, strict=True)
    )
    split_validation: dict[str, Any] = {
        "ok": False,
        "reasons": ["split manifest is not materialized"],
        "per_dataset": {},
    }
    if split_payloads and split_materialized_status:
        split_validation = validate_split_payload(split_payloads[0], manifest, repo_root)
    license_gate = manifest.get("license_gate", {})
    license_paths = [repo_root / str(path) for path in license_gate.get("local_license_text_paths", [])]
    attribution_path = license_gate.get("attribution_record_path")
    attribution_present = bool(attribution_path and (repo_root / str(attribution_path)).is_file())
    license_texts_present = bool(license_paths) and all(path.is_file() for path in license_paths) and attribution_present
    split_materialized = split_materialized_status and bool(split_validation.get("ok"))
    return {
        "required_dataset_ids_present": actual_ids == required_ids,
        "source_license_evidence_verified": bool(manifest.get("license_gate", {}).get("source_license_evidence_verified")),
        "license_texts_present": license_texts_present,
        "license_text_paths": [str(path) for path in license_paths],
        "attribution_record_path": str(repo_root / str(attribution_path)) if attribution_path else None,
        "archive_receipts": archive_receipts,
        "all_archives_downloaded": all(
            item["download_status"] == "downloaded"
            and item["archive_present"]
            and item["sha256_populated"]
            and item["sha256_matches"]
            for item in archive_receipts
        ),
        "speaker_split_materialized": split_materialized,
        "split_materialized_status": split_materialized_status,
        "split_validation": split_validation,
        "split_manifest_files": [str(path) for path in split_files],
        "split_manifest_statuses": [payload.get("status") for payload in split_payloads],
        "split_seed": split.get("split_seed"),
        "ratios": split.get("ratios"),
        "speaker_disjoint_required": bool(split.get("speaker_disjoint")),
        "training_ready": False,
    }


def audit_experiment(repo_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    architecture = config.get("architecture", {})
    spec = PVADArchitecture(
        mel_dim=int(architecture.get("mel_dim", 0)),
        wake_embedding_dim=int(architecture.get("wake_embedding_dim", 0)),
        channels=int(architecture.get("channels", 0)),
        film_dim=int(architecture.get("film_dim", 0)),
        blocks=int(architecture.get("blocks", 0)),
        kernel_size=int(architecture.get("kernel_size", 0)),
        classes=len(architecture.get("frame_classes", [])),
    )
    expected = expected_parameter_count(spec)
    operating_points = config.get("operating_points", [])
    point_names = [str(point.get("name")) for point in operating_points]
    protected = config.get("protected_files", {})
    protected_results = {}
    for relative_path, expected_hash in protected.items():
        path = repo_root / relative_path
        actual_hash = sha256_file(path) if path.is_file() else None
        protected_results[relative_path] = {
            "exists": path.is_file(),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "unchanged": actual_hash == expected_hash,
        }
    run_final_text = (repo_root / "run_final.ps1").read_text(encoding="utf-8")
    return {
        "architecture_id": architecture.get("architecture_id"),
        "parameter_count_configured": architecture.get("parameter_count"),
        "parameter_count_recomputed": expected,
        "parameter_count_matches": architecture.get("parameter_count") == expected,
        "within_preferred_limit": expected <= int(architecture.get("preferred_limit", 500000)),
        "within_hard_limit": expected <= int(architecture.get("hard_limit", 1500000)),
        "random_seeds": config.get("random_seeds"),
        "two_seeds": len(config.get("random_seeds", [])) == 2,
        "operating_points": point_names,
        "three_operating_points": point_names == ["strict", "balanced", "recall"],
        "protected_files": protected_results,
        "default_profile_is_v5_post_block": '[string]$Profile = "v5_post_block"' in run_final_text,
        "run_final_default_unchanged": all(item.get("unchanged") for item in protected_results.values()),
        "online_integration_allowed": bool(config.get("promotion", {}).get("online_integration_allowed_in_phase0") is True),
    }


def git_state(repo_root: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return {"git_dirty": bool(result.stdout.strip()), "git_status_available": result.returncode == 0}
    except OSError:
        return {"git_dirty": None, "git_status_available": False}


def build_audit(repo_root: Path, manifest: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    dataset_a = audit_dataset_a(repo_root)
    external = audit_external_manifest(repo_root, manifest)
    experiment = audit_experiment(repo_root, config)
    dataset_a_format_ok = (
        dataset_a["rows"] > 0
        and dataset_a["audio_records"] == dataset_a["expected_audio_records"]
        and dataset_a["parse_error_count"] == 0
        and dataset_a["invalid_audio_records"] == 0
        and dataset_a["label_values_read"] is False
        and dataset_a["training_examples_created"] is False
        and dataset_a["pseudo_labels_created"] is False
        and dataset_a["hard_negative_mining_performed"] is False
        and dataset_a["normalizer_fit_performed"] is False
    )
    protocol_ok = (
        experiment["parameter_count_matches"]
        and experiment["within_preferred_limit"]
        and experiment["within_hard_limit"]
        and experiment["two_seeds"]
        and experiment["three_operating_points"]
    )
    default_ok = experiment["default_profile_is_v5_post_block"] and experiment["run_final_default_unchanged"]
    audit_ok = dataset_a_format_ok and protocol_ok and default_ok and external["source_license_evidence_verified"]
    training_ready = (
        audit_ok
        and external["all_archives_downloaded"]
        and external["license_texts_present"]
        and external["speaker_split_materialized"]
    )
    reasons = []
    if not external["all_archives_downloaded"]:
        reasons.append("external archive downloads and SHA256 receipts are incomplete")
    if not external["speaker_split_materialized"]:
        reasons.append("speaker/file split manifests are not materialized")
    if not external["source_license_evidence_verified"]:
        reasons.append("official license evidence is incomplete")
    if not external["license_texts_present"]:
        reasons.append("local license texts or attribution record are incomplete")
    if external.get("split_validation", {}).get("reasons"):
        reasons.extend(
            f"split validation: {reason}"
            for reason in external["split_validation"]["reasons"][:10]
            if reason != "split manifest is not materialized"
        )
    if not protocol_ok:
        reasons.append("frozen pVAD protocol does not pass internal consistency checks")
    if not default_ok:
        reasons.append("protected default inference files changed")
    return {
        "schema_version": 1,
        "status": "v25b_phase0_audit",
        "audit_ok": audit_ok,
        "training_ready": training_ready,
        "decision": "GO_TO_EXTERNAL_TRAINING" if training_ready else "NO_GO_UNTIL_EXTERNAL_ARTIFACTS_ARE_MATERIALIZED",
        "reasons": reasons,
        "dataset_a": dataset_a,
        "external": external,
        "experiment": experiment,
        "git": git_state(repo_root),
        "default_output_changed": False,
        "run_final_modified": False,
        "a_label_or_training_boundary": {
            "format_only_check": True,
            "label_values_read": False,
            "training": False,
            "pseudo_labeling": False,
            "hard_negative_mining": False,
            "normalizer_fit": False,
        },
    }


def write_report(path: Path, audit: dict[str, Any], manifest: dict[str, Any], config: dict[str, Any]) -> None:
    dataset_a = audit["dataset_a"]
    external = audit["external"]
    experiment = audit["experiment"]
    if external["speaker_split_materialized"]:
        next_steps = [
            "1. 保持四个归档、receipt、许可证正文和 split manifest 只读；如文件变化，必须重新运行导入、materialize 和审计。",
            "2. 本轮不训练 pVAD、不生成伪标签、不读取 Dataset A 标签，也不接入默认推理链路。",
            "3. 如另行批准外部训练，训练前重新运行本审计并保存 protocol/config/manifest 哈希。",
            "4. 外部 holdout 和 shadow 门禁通过后，才讨论 V25a/V25b 后续实验；任何门禁未过都不能进入 V26a。",
        ]
    else:
        next_steps = [
            "1. 下载并记录四个外部归档、license 文本和 SHA256。",
            "2. 生成官方 speaker/file 清单，运行同一脚本完成 train/dev/test 互斥审计。",
            "3. 仅在上述两项通过后启动两个 seed 的外部 pVAD 训练；训练前保存 protocol/config hash。",
            "4. 外部 holdout 通过后，再执行 V25a 强中文 ASR shadow ceiling test 与 V25b shadow 对齐；任何一方未过门禁都不能进入 V26a。",
        ]
    lines = [
        "# XH-202615 V25b Phase 0 外部数据与工程可行性预检",
        "",
        f"冻结日期：`{config['frozen_at']}`；协议：`{config['protocol_id']}`。",
        "",
        "## 结论",
        "",
        f"当前结论：**{audit['decision']}**。",
        "",
        "本轮只完成外部数据、许可证、划分协议、pVAD 架构和 shadow 边界预检，不训练任何模型，不读取 Dataset A 标签值，不修改默认推理输出或 `run_final.ps1`。",
        "",
        "No-Go 原因：" if audit["reasons"] else "当前未发现阻塞原因。",
    ]
    lines.extend(f"- {reason}。" for reason in audit["reasons"])
    lines.extend(
        [
            "",
            "## 外部数据与许可证",
            "",
            "| 数据源 | 角色 | 许可证证据 | 本地归档 | SHA256 | 状态 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item, receipt in zip(manifest["datasets"], external["archive_receipts"], strict=True):
        lines.append(
            f"| `{item['id']}` | {item['role']} | [{item['license']}]({item['source_page']}) | "
            f"{'已存在' if receipt['archive_present'] else '未下载'} | "
            f"{'已填充' if receipt['sha256_populated'] else '空'} | {item['download_status']} |"
        )
    lines.extend(
        [
            "",
            "许可证处理规则：CC BY 数据必须保留署名；Apache-2.0 需保留许可证文本和版权声明；任何 CC BY-NC、无 SPDX/无来源 checkpoint 不进入 primary 训练或提交包。",
            "",
            "## speaker-disjoint 划分冻结",
            "",
            f"split seed：`{external['split_seed']}`；比例：`{external['ratios']}`；speaker-disjoint：`{external['speaker_disjoint_required']}`。",
            "",
            "划分函数已冻结为：`sha256(dataset_id:speaker_id:split_seed) % 100`，0-79 为 train，80-89 为 dev，90-99 为 test。目标 speaker 的 wake enrollment 与 command 必须来自同一 speaker 的不同 utterance ID；non-target 必须来自不同 speaker。",
            "",
            (
                f"当前 materialized：`{external['speaker_split_materialized']}`。"
                "exact split manifest 已基于四个完整归档生成并通过互斥审计；这只表示外部材料齐备，不表示已经启动训练。"
                if external["speaker_split_materialized"]
                else
                f"当前 materialized：`{external['speaker_split_materialized']}`。"
                "在归档和官方 speaker/file 清单完成前，不能进入外部训练。"
            ),
            "",
            "## synthetic mixture 冻结",
            "",
            "条件：target-only、non-target-only、noise-only、target+non-target、target+noise、target+non-target+noise；overlap：0/25/50/75/100%；SNR/SIR：-5/0/5/10/15/20 dB；RIR 概率：0/0.5；enrollment 时长：0.5/1/2/3/4 s；noisy enrollment SNR：0/5/10/20 dB。",
            "",
            "embedding-near negatives 只允许在 external train split 内用冻结 CAM++ 产生，保留 cosine 最近的 top 10% 跨 speaker 对；禁止使用 Dataset A。",
            "",
            "## pVAD 架构与训练协议",
            "",
            f"架构：`{experiment['architecture_id']}`；重算参数量：`{experiment['parameter_count_recomputed']}`；首选上限：`500000`；硬上限：`1500000`；参数量校验：`{experiment['parameter_count_matches']}`。",
            "",
            "输入为 80 维 log-Mel + 冻结 CAM++ 192 维 wake embedding；4 个 64 通道、kernel=5 的 causal depthwise-separable TCN block；每层使用 FiLM 条件化；输出 target/non-target/non-speech 三分类帧后验和 target-present utterance 后验。",
            "",
            f"随机种子：`{experiment['random_seeds']}`；operating points：`{experiment['operating_points']}`。三点必须在外部 dev 冻结后最多选择一个，A 只允许做一次预声明点选择，不得调 backbone、normalizer 或增强桶。",
            "",
            "## Dataset A 仅格式覆盖检查",
            "",
            f"| 项目 | 结果 |",
            f"| --- | --- |",
            f"| manifest rows | `{dataset_a['rows']}` |",
            f"| audio records | `{dataset_a['audio_records']}/{dataset_a['expected_audio_records']}` |",
            f"| invalid audio | `{dataset_a['invalid_audio_records']}` |",
            f"| parse errors | `{dataset_a['parse_error_count']}` |",
            f"| sample rate counts | `{dataset_a['sample_rate_counts']}` |",
            f"| channel counts | `{dataset_a['channel_counts']}` |",
            f"| duration summary | `{dataset_a['duration_s']}` |",
            f"| label values read | `{dataset_a['label_values_read']}` |",
            f"| training/pseudo-label/mining/normalizer | `False/False/False/False` |",
            "",
            "这些统计只验证文件存在性、WAV header、采样率、声道、位宽和时长覆盖，不改变任何增强参数、normalizer、网络结构或阈值。",
            "",
            "## Go/No-Go 与异常回退",
            "",
            "外部 holdout 必须达到 target-present AUROC>=0.95、1% FPR 时 recall>=70%、SIR<=0dB recall>=50%，target-only 无显著过抑制，两个 seed 方向一致；A baseline-reject 子集只用于一次预声明 operating point 评估，precision>=0.90、覆盖率最低 0.15、目标 0.20。",
            "",
            "pVAD shadow 异常、NaN、超时、OOM、缺少 embedding、短/噪声 enrollment 或高 entropy 时逐条标记 unavailable 并保留当前 baseline 输出；Phase 0 不允许在线集成。",
            "",
            "## 下一步",
            "",
            *next_steps,
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit XH-202615 V25b Phase 0 without training.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--require-training-ready", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    manifest_path = repo_root / args.manifest
    config_path = repo_root / args.config
    manifest = read_json(manifest_path)
    config = read_json(config_path)
    audit = build_audit(repo_root, manifest, config)
    write_json(repo_root / args.output, audit)
    write_report(repo_root / args.report, audit, manifest, config)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.require_training_ready and not audit["training_ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
