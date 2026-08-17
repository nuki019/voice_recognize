"""Finalize the V26b Phase 0 provenance-only stop receipt.

This module only reads frozen receipts, manifests, and hashes.  It does not
import the submission inference stack, render audio, load ASR/TSE weights, or
read Dataset A labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECIPE_SHA256 = (
    "A0C331D5CFA2A7EA0CBC4142D3EEE65487830206853F6DCF8B2932FFDAFCBCD0"
)
FINAL_DECISION = "STOP_TSE_AND_FREEZE_V5"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_text(path: str | Path, value: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8", newline="\n")


def as_path(value: str | Path) -> Path:
    return Path(value)


def artifact(path: str | Path, *, required: bool = True, expected: str | None = None) -> dict[str, Any]:
    target = as_path(path)
    row: dict[str, Any] = {
        "path": str(target),
        "required": required,
        "exists": target.is_file(),
    }
    if target.is_file():
        actual = sha256_file(target)
        row["sha256"] = actual
        if expected is not None:
            row["expected_sha256"] = expected
            row["matches_expected"] = actual == expected.upper()
    elif expected is not None:
        row["expected_sha256"] = expected
        row["matches_expected"] = False
    return row


def add_artifact(
    items: list[dict[str, Any]],
    seen: set[str],
    path: str | Path,
    *,
    required: bool = True,
    expected: str | None = None,
) -> dict[str, Any]:
    key = str(as_path(path))
    if key not in seen:
        seen.add(key)
        items.append(artifact(path, required=required, expected=expected))
    return next(item for item in items if item["path"] == key)


def require_decision(path: Path, expected: str, errors: list[str]) -> dict[str, Any]:
    if not path.is_file():
        errors.append(f"missing frozen receipt: {path}")
        return {}
    value = read_json(path)
    if value.get("decision") != expected:
        errors.append(
            f"frozen receipt decision mismatch: {path} "
            f"expected={expected} actual={value.get('decision')}"
        )
    return value


def build_receipt(project_root: Path, recipe_root: Path, receipt_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    artifacts: list[dict[str, Any]] = []
    seen: set[str] = set()

    primary_config_path = project_root / "configs" / "v26b_phase0_primary.json"
    primary_audit_path = project_root / "outputs" / "v26b_phase0" / "primary_source_audit.json"
    run_final_path = project_root / "run_final.ps1"
    recipe_receipt_path = recipe_root / "v26b_recipe_freeze_receipt.json"
    recipe_path = recipe_root / "v26b_pilot_recipes.jsonl"
    source_manifest_path = recipe_root / "v26b_source_manifest.json"
    listening_manifest_path = recipe_root / "v26b_listening_manifest.json"

    config = read_json(primary_config_path)
    audit = read_json(primary_audit_path)
    recipe_receipt = read_json(recipe_receipt_path)
    listening_manifest = read_json(listening_manifest_path)
    run_final_text = run_final_path.read_text(encoding="utf-8")
    default_profile = "v5_post_block"
    default_command = "run_final.ps1 -Profile v5_post_block"
    if '[string]$Profile = "v5_post_block"' not in run_final_text:
        errors.append("run_final.ps1 no longer declares v5_post_block as its default profile")

    if audit.get("decision") != FINAL_DECISION:
        errors.append(
            "primary source audit is not the frozen stop decision: "
            f"{audit.get('decision')}"
        )
    for field in ("model_loaded", "asr_loaded", "dataset_a_accessed"):
        if audit.get(field) is not False:
            errors.append(f"primary audit invariant failed: {field} must be false")
    if recipe_receipt.get("status") != "FROZEN_V26B_NON_A_PILOT_RECIPES":
        errors.append("V26b recipe freeze status is not frozen")
    if recipe_receipt.get("decision") != "PENDING_PRIMARY_SOURCE_GATE":
        errors.append("V26b recipe freeze decision changed unexpectedly")
    if recipe_receipt.get("recipe_count") != 512:
        errors.append(f"expected 512 frozen recipes, got {recipe_receipt.get('recipe_count')}")
    if recipe_receipt.get("recipe_sha256") != RECIPE_SHA256:
        errors.append("frozen recipe receipt SHA256 does not match the registered value")
    if recipe_receipt.get("model_access_before_freeze", {}).get("waveforms_rendered") is not False:
        errors.append("waveforms were rendered before the primary source gate")
    if recipe_receipt.get("pilot", {}).get("raw_asr_text_frozen") is not False:
        errors.append("raw ASR text is unexpectedly marked frozen")

    recipe_actual = sha256_file(recipe_path) if recipe_path.is_file() else None
    if recipe_actual != RECIPE_SHA256:
        errors.append(
            f"frozen recipe file hash mismatch: expected={RECIPE_SHA256} actual={recipe_actual}"
        )

    validation = recipe_receipt.get("recipe_validation", {})
    if validation.get("dataset_a_accessed") is not False:
        errors.append("recipe validation does not prove dataset_a_accessed=false")

    # These are the only historical receipts accepted as frozen predecessors.
    frozen_receipt_specs = [
        (
            project_root / "outputs" / "v25a" / "v25a_shadow_receipt.json",
            "NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE",
            "V25a",
        ),
        (
            project_root / "outputs" / "v25a" / "v25b_stop_evidence_receipt.json",
            "STOP_PVAD_AND_PIVOT_V25A",
            "V25b",
        ),
        (
            project_root
            / "outputs"
            / "v25a2"
            / "verification_20260810"
            / "v25a2_final_receipt.json",
            "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
            "V25a.2",
        ),
    ]
    frozen_receipts: list[dict[str, Any]] = []
    for path, expected_decision, label in frozen_receipt_specs:
        value = require_decision(path, expected_decision, errors)
        frozen_receipts.append(
            {
                "name": label,
                "path": str(path),
                "decision": value.get("decision"),
                "status": value.get("status"),
                "sha256": sha256_file(path) if path.is_file() else None,
            }
        )

    v25a2 = next((item for item in frozen_receipts if item["name"] == "V25a.2"), {})
    v25a2_value = read_json(frozen_receipt_specs[2][0]) if frozen_receipt_specs[2][0].is_file() else {}
    protected_expected = v25a2_value.get("protected_files_sha256", {})
    metric_accounting = v25a2_value.get("metric_accounting", {})
    protected_files: list[dict[str, Any]] = []
    for relative, expected in protected_expected.items():
        protected_files.append(
            add_artifact(
                artifacts,
                seen,
                project_root / relative,
                required=True,
                expected=expected,
            )
        )
    protected_integrity = all(item.get("matches_expected") is True for item in protected_files)
    if not protected_integrity:
        errors.append("one or more protected submission files changed")

    listening_files: list[dict[str, Any]] = []
    for item in listening_manifest.get("files", []):
        path = Path(item["path"])
        current = add_artifact(
            artifacts,
            seen,
            path,
            required=True,
            expected=item.get("sha256"),
        )
        listening_files.append(
            {
                "path": item.get("path"),
                "sha256": current.get("sha256"),
                "expected_sha256": item.get("sha256"),
                "usage": item.get("usage"),
                "matches_expected": current.get("matches_expected"),
            }
        )
        if current.get("matches_expected") is not True:
            errors.append(f"listening artifact hash mismatch: {path}")

    required_paths = [
        primary_config_path,
        primary_audit_path,
        recipe_receipt_path,
        recipe_path,
        source_manifest_path,
        listening_manifest_path,
    ]
    for path in required_paths:
        add_artifact(artifacts, seen, path, required=True)
        if not path.is_file():
            errors.append(f"missing required V26b artifact: {path}")

    for path, _, _ in frozen_receipt_specs:
        add_artifact(artifacts, seen, path, required=True)
        if not path.is_file():
            errors.append(f"missing frozen predecessor receipt: {path}")

    for path_string in (
        recipe_receipt.get("source", {}).get("successor_holdout_manifest"),
        recipe_receipt.get("source", {}).get("source_file_manifest"),
        recipe_receipt.get("source", {}).get("source_recipe_freeze_receipt"),
    ):
        if path_string:
            add_artifact(artifacts, seen, path_string, required=True)
            if not Path(path_string).is_file():
                errors.append(f"missing frozen external source artifact: {path_string}")

    # A path-level guard catches accidental contamination of the external recipe.
    for path in (recipe_path, source_manifest_path):
        if "dataseta" in str(path).lower():
            errors.append(f"Dataset A path leaked into V26b source artifact: {path}")

    metrics = {
        "status": "NOT_RUN_SOURCE_GATE_FAILED",
        "original_waveforms": None,
        "enhanced_waveforms": None,
        "target_source_waveforms": None,
        "interference_source_waveforms": None,
        "frozen_sensevoice_asr_text": None,
        "asr_cer_before": None,
        "asr_cer_after": None,
        "speaker_cosine": None,
        "correct_wrong_enrollment_gap": None,
        "target_suppression": None,
        "helped_characters": None,
        "harmed_characters": None,
        "target_absent_non_empty_rate": None,
        "batch1_latency_p50_ms": None,
        "batch1_latency_p95_ms": None,
        "cuda_peak_allocated_mb": None,
        "cuda_peak_reserved_mb": None,
        "rss_peak_mb": None,
        "failure_reason": "No legal offline audio-enrollment checkpoint passed the primary source gate.",
    }

    return {
        "schema_version": 1,
        "receipt_type": "v26b_phase0_conditional_tse_preflight",
        "created_on": datetime.now(timezone.utc).isoformat(),
        "protocol_id": "XH-202615-V26b-Phase0-final-20260810",
        "status": "FROZEN_NO_GO",
        "decision": FINAL_DECISION,
        "scope": "provenance-only source gate and frozen non-A recipe audit",
        "primary_source_audit": {
            "path": str(primary_audit_path),
            "decision": audit.get("decision"),
            "candidate_id": audit.get("candidate_id"),
            "official_code": audit.get("official_code"),
            "official_checkpoint": audit.get("official_checkpoint"),
            "official_modelscope_package": audit.get("official_modelscope_package"),
            "evidence_urls": audit.get("evidence_urls", []),
            "errors": audit.get("errors", []),
            "model_loaded": audit.get("model_loaded"),
            "asr_loaded": audit.get("asr_loaded"),
            "dataset_a_accessed": audit.get("dataset_a_accessed"),
        },
        "frozen_predecessor_receipts": frozen_receipts,
        "recipe_freeze": {
            "receipt": str(recipe_receipt_path),
            "receipt_sha256": sha256_file(recipe_receipt_path),
            "recipe": str(recipe_path),
            "recipe_sha256": recipe_actual,
            "recipe_count": recipe_receipt.get("recipe_count"),
            "validation": validation,
            "model_access_before_freeze": recipe_receipt.get("model_access_before_freeze"),
            "pilot": recipe_receipt.get("pilot"),
        },
        "listening_manifest": {
            "path": str(listening_manifest_path),
            "sha256": sha256_file(listening_manifest_path),
            "policy": listening_manifest.get("policy"),
            "files": listening_files,
        },
        "protected_submission_boundary": {
            "files": protected_files,
            "integrity": "PASS" if protected_integrity else "FAIL",
            "default_profile": default_profile,
            "default_command": default_command,
        },
        "frozen_v5_baseline": {
            "source": str(frozen_receipt_specs[2][0]),
            "full_a_errors": metric_accounting.get("current_final_errors"),
            "full_a_ref_chars": metric_accounting.get("current_final_ref_chars"),
            "full_a_cer": metric_accounting.get("current_final_cer"),
            "rr": metric_accounting.get("current_final_rr"),
            "accepted_rows": metric_accounting.get("accepted_rows"),
            "hard_rejected_rows": metric_accounting.get("hard_rejected_rows"),
        },
        "pilot": metrics,
        "gates": {
            "source_license_revision_local_weight_hash": "FAIL",
            "correct_wrong_speaker_gap": "NOT_EVALUATED",
            "sir_le_0db_asr_cer_reduction": "NOT_EVALUATED",
            "helped_vs_harmed": "NOT_EVALUATED",
            "target_only_regression": "NOT_EVALUATED",
            "target_absent_non_empty_rate": "NOT_EVALUATED",
            "runtime_and_memory": "NOT_EVALUATED",
            "reason": "Pilot is prohibited until the single primary passes provenance and offline-load gates.",
        },
        "artifacts": artifacts,
        "integrity_errors": sorted(set(errors)),
        "execution_invariants": {
            "src_infer_modified": False,
            "run_final_modified": False,
            "formal_submission_json_modified": False,
            "successor_loaded": False,
            "sensevoice_rerun": False,
            "paraformer_rerun": False,
            "dataset_a_labels_read": False,
            "full_a_shadow_run": False,
            "additional_general_asr_candidates_added": False,
        },
        "runtime_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "project_root": str(project_root),
        },
        "report_path": str(project_root / "docs" / "v26b_phase0_report_2026-08-10.md"),
        "sidecars": {
            "receipt_sha256": str(receipt_root / "final_receipt.json.sha256"),
            "report_sha256": str(project_root / "docs" / "v26b_phase0_report_2026-08-10.md.sha256"),
        },
    }


def render_report(receipt: dict[str, Any], receipt_sha256: str) -> str:
    audit = receipt["primary_source_audit"]
    recipe = receipt["recipe_freeze"]
    protected = receipt["protected_submission_boundary"]
    listening = receipt["listening_manifest"]
    lines = [
        "# XH-202615 V26b Phase 0 条件式 TSE/PSE 可行性预检报告",
        "",
        f"> 最终决策：`{receipt['decision']}`",
        "> 本报告是 source gate 失败后的封存报告，不是 TSE/ASR 性能报告。",
        "",
        "## 1. 协议边界",
        "",
        "本阶段只允许一个 enrollment-conditioned TSE/PSE primary，要求官方来源、代码和权重许可证、固定 revision、本地权重及文件 SHA256 均可核验，并且能够断网加载。普通无序 SepFormer 不符合 primary 条件；USEF-TSE 若为 CC BY-NC 只能作为隔离 research upper-bound，不能进入提交包、蒸馏链路或最终权重。",
        "",
        "本轮没有修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON；没有重跑 SenseVoice、Paraformer、MiMo，也没有运行 Full A shadow。",
        "",
        "## 2. Primary source gate",
        "",
        f"- 候选：`{audit['candidate_id']}`。",
        f"- 审计决策：`{audit['decision']}`。",
        f"- model loaded：`{audit['model_loaded']}`；ASR loaded：`{audit['asr_loaded']}`；Dataset A accessed：`{audit['dataset_a_accessed']}`。",
        "- 代码仓库 commit 和 Apache-2.0 代码许可证可核验。",
        f"- 官方代码：`{audit.get('official_code', {}).get('repository')}`，commit `{audit.get('official_code', {}).get('commit')}`。",
        f"- 记录的 checkpoint 来源：`{audit.get('official_checkpoint', {}).get('repository')}`；ModelScope 包：`{audit.get('official_modelscope_package', {}).get('repository')}`。",
        "- audio-only SpEx+ checkpoint 的 revision、权重许可证、文件 SHA256、本地权重路径未核验；官方 ModelScope 包也没有已核验的 audio-only SpEx+ checkpoint。",
        "",
        "审计错误原文：",
    ]
    lines.extend(f"- {error}" for error in audit["errors"])
    lines.extend(
        [
            "",
            "因此不具备合法、可复现的离线模型输入，按预注册协议停止，不以任何未核验 checkpoint 替代 primary。",
            "",
            "## 3. Frozen non-A recipe",
            "",
            f"- recipe 数量：`{recipe['recipe_count']}`。",
            f"- recipe SHA256：`{recipe['recipe_sha256']}`。",
            "- 覆盖 target-only、target-absent、target+non-target、target+noise、三源混合；overlap 0/25/50/75/100%；SIR -5/0/5 dB；SNR -5/0/5 dB；correct/wrong/random/zero enrollment。",
            "- recipe freeze 前未加载 TSE/ASR、未渲染波形、未导入 `src.infer`，并记录未访问 Dataset A。",
            "",
            "Recipe 已冻结，但不能在 primary source gate 失败后擅自进入推理。",
            "",
            "## 4. Pilot 状态与指标边界",
            "",
            "Pilot 状态为 `NOT_RUN_SOURCE_GATE_FAILED`。因此 original/enhanced/target/interference 波形、frozen SenseVoice 文本、CER、speaker gap、target suppression、helped/harmed、target-absent 非空率、P50/P95、CUDA/RSS 均为未评估，不填 0，也不作为实验结果。",
            "",
            "这不是 ASR 或 TSE 门禁失败，而是更早的模型来源与离线部署门禁失败；不能据此声称 TSE 有效或无效。",
            "",
            "## 5. Frozen predecessor and submission boundary",
            "",
            "V25a、V25b、V25a.2 的 No-Go/停止 receipt 已作为 predecessor evidence 封存。当前正式提交仍保持：",
            f"- 冻结 V5 Full A baseline：CER `{float(receipt['frozen_v5_baseline']['full_a_cer']):.6f}`，RR `{float(receipt['frozen_v5_baseline']['rr']):.6f}`，错误字符 `{receipt['frozen_v5_baseline']['full_a_errors']}`。这些是历史 baseline，不是 V26b pilot 结果。",
            f"- 默认 profile：`{protected['default_profile']}`。",
            f"- 默认命令：`{protected['default_command']}`。",
            f"- 受保护文件完整性：`{protected['integrity']}`。",
            "",
            "## 6. 试听资料",
            "",
            "以下清单只用于人工判断重叠、噪声和目标人覆盖情况，不得据此为 Dataset A ID 生成规则：",
        ]
    )
    for item in listening["files"]:
        lines.append(f"- `{item['path']}`，SHA256 `{item['sha256']}`，用途 `{item['usage']}`。")
    lines.extend(
        [
            "",
            "## 7. 门禁结论",
            "",
            "由于 primary source gate 未通过，后续 speaker gap、ASR CER 改善、目标抑制和资源门禁均标记为 `NOT_EVALUATED`。本阶段输出：",
            "",
            f"```text\n{receipt['decision']}\n```",
            "",
            "按协议，失败后永久停止增加通用 ASR 候选；只保留未来在具备清晰许可证、固定 revision、可核验权重和断网加载条件后，重新登记的 enrollment-conditioned TSE/PSE preflight。不得修改当前 V5 正式提交策略。",
            "",
            "## 8. 封存索引",
            "",
            f"- final receipt：`outputs/v26b_phase0/final_receipt.json`。",
            f"- final receipt SHA256：`{receipt_sha256}`。",
            "- receipt sidecar：`outputs/v26b_phase0/final_receipt.json.sha256`。",
            "- 本报告及其 SHA256 sidecar 与 receipt 一起保存。",
            "",
        ]
    )
    return "\n".join(lines)


def finalize(project_root: Path, recipe_root: Path, receipt_root: Path) -> dict[str, Any]:
    receipt = build_receipt(project_root, recipe_root, receipt_root)
    receipt_path = receipt_root / "final_receipt.json"
    write_json(receipt_path, receipt)
    receipt_hash = sha256_file(receipt_path)
    write_text(receipt_root / "final_receipt.json.sha256", f"{receipt_hash}  {receipt_path.name}\n")

    report_path = project_root / "docs" / "v26b_phase0_report_2026-08-10.md"
    report = render_report(receipt, receipt_hash)
    write_text(report_path, report)
    report_hash = sha256_file(report_path)
    write_text(report_path.with_suffix(report_path.suffix + ".sha256"), f"{report_hash}  {report_path.name}\n")

    result = {
        "decision": receipt["decision"],
        "receipt": str(receipt_path),
        "receipt_sha256": receipt_hash,
        "report": str(report_path),
        "report_sha256": report_hash,
        "integrity_errors": receipt["integrity_errors"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if receipt["integrity_errors"]:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize V26b Phase 0 stop receipt")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--recipe-root", default=r"D:\XH-202615_V26b_phase0")
    parser.add_argument("--output-root", default=r"outputs\v26b_phase0")
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    recipe_root = Path(args.recipe_root)
    receipt_root = Path(args.output_root)
    if not receipt_root.is_absolute():
        receipt_root = project_root / receipt_root
    finalize(project_root, recipe_root, receipt_root)


if __name__ == "__main__":
    main()
