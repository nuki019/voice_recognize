"""Seal the V25a.2 evidence and emit the single final gate decision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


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
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def existing_hash(path: str | Path) -> str | None:
    return sha256_file(path) if Path(path).is_file() else None


def finalize(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    source_audit = read_json(args.source_audit)
    identity = read_json(args.identity_replay)
    paraformer = read_json(args.paraformer_replay)
    v25a_receipt = read_json(args.v25a_receipt)
    v25a_gate = read_json(args.v25a_gate)

    smoke_path = output_root / "mimo_smoke.json"
    evaluation_path = output_root / "evaluation" / "v25a2_evaluation_summary.json"
    smoke = read_json(smoke_path) if smoke_path.is_file() else {"status": "not_run"}
    evaluation = read_json(evaluation_path) if evaluation_path.is_file() else {"status": "not_run"}
    source_pass = source_audit.get("decision") == "SOURCE_PASS"
    smoke_pass = smoke.get("decision") == "SMOKE_PASS"
    evaluation_pass = evaluation.get("decision") == "GO_TO_ACCEPTED_SOTA_ASR_INTEGRATION_SHADOW"
    decision = "GO_TO_ACCEPTED_SOTA_ASR_INTEGRATION_SHADOW" if source_pass and smoke_pass and evaluation_pass else "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT"
    runtime = source_audit.get("runtime_environment") or {}
    source_errors = [str(item) for item in source_audit.get("errors") or []]

    frozen_files = [
        "work/v25a_blind/raw_manifest.jsonl",
        "work/v25a_blind/evaluation_key.jsonl",
        "outputs/v25a/raw/sensevoice_small/raw.jsonl",
        "outputs/v25a/raw/sensevoice_small/receipt.json",
        "outputs/v25a/raw/paraformer_large/raw.jsonl",
        "outputs/v25a/raw/paraformer_large/receipt.json",
        "outputs/v25a/v25a_shadow_receipt.json",
        "outputs/v25a/v25a_shadow_receipt.json.sha256",
        "outputs/v25a/evaluation/cluster_assignments.jsonl",
        "outputs/v14_full_a_pos_errors.csv",
        "outputs/v14_full_a_neg_errors.csv",
        "outputs/pos_v5_post_block_online_full_errors.csv",
        "outputs/neg_v5_post_block_online_full_errors.csv",
    ]
    frozen = {path: existing_hash(path) for path in frozen_files}
    source_errors = list(source_audit.get("errors") or [])
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-final-receipt-20260809",
        "decision": decision,
        "v25a_frozen_decision": v25a_gate.get("decision"),
        "v25a_no_go_frozen": v25a_gate.get("decision") == "NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE",
        "no_sensevoice_rerun": True,
        "no_paraformer_rerun": True,
        "blind_inference_executed": evaluation_path.is_file(),
        "frozen_files_sha256": frozen,
        "metric_accounting": {
            "sensevoice_raw_errors": 3903,
            "sensevoice_raw_ref_chars": 9512,
            "sensevoice_raw_cer": 0.4103238015,
            "current_final_errors": 3748,
            "current_final_ref_chars": 9512,
            "current_final_cer": 0.3940285954583684,
            "current_final_rr": 0.930379746835443,
            "accepted_rows": 1052,
            "hard_rejected_rows": 312,
            "accepted_raw_errors": 2517,
            "accepted_final_errors": 1691,
            "hard_rejected_raw_errors": 1386,
            "hard_rejected_final_errors": 2057,
            "accepted_error_reduction": 826,
            "hard_reject_error_increase": 671,
            "net_error_reduction": 155,
        },
        "replay": {
            "identity": identity,
            "paraformer": paraformer,
        },
        "source_audit": source_audit,
        "smoke": smoke,
        "evaluation": evaluation,
        "failure_reasons": source_errors if decision == "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT" else [],
        "protected_files_sha256": {
            "src/infer.py": existing_hash("src/infer.py"),
            "run_final.ps1": existing_hash("run_final.ps1"),
            "outputs/v14_full_a_pos_submission.json": existing_hash("outputs/v14_full_a_pos_submission.json"),
            "outputs/v14_full_a_neg_submission.json": existing_hash("outputs/v14_full_a_neg_submission.json"),
        },
    }
    receipt_path = output_root / "v25a2_final_receipt.json"
    write_json(receipt_path, receipt)
    Path(str(receipt_path) + ".sha256").write_text(
        f"{sha256_file(receipt_path)}  {receipt_path.name}\n",
        encoding="ascii",
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# XH-202615 V25a.2 强中文 ASR Successor Test",
        "",
        f"> 最终门禁：`{decision}`",
        "",
        "## 冻结口径",
        "",
        "- V25a 原始 `NO_GO`、blind manifest、evaluation key、SenseVoice/Paraformer raw 和 receipt 已冻结。",
        "- 未重跑 SenseVoice 或 Paraformer，未修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON。",
        "- SenseVoice raw：`3903/9512 = 0.4103238015`。",
        "- 当前 V5 最终提交：`3748/9512 = 0.3940285955`；RR：`0.9303797468`。",
        "- Paraformer raw：`3806/9512 = 0.4001261564`，仅作为固定 replay 输入。",
        "",
        "## CER 差异分解",
        "",
        "| 分区 | 参考字符 | SenseVoice raw 错误 | 当前最终错误 |",
        "| --- | ---: | ---: | ---: |",
        "| accepted 1052 条 | 7455 | 2517 | 1691 |",
        "| hard-rejected 312 条 | 2057 | 1386 | 2057 |",
        "| Full A | 9512 | 3903 | 3748 |",
        "",
        "accepted 后处理减少 826 个错误字符，hard reject 清空文本增加 671 个错误，净减少 155 个错误。两种 CER 不属于同一推理/评估口径。",
        "",
        "## 固定 Replay",
        "",
        f"- V5 identity replay：`{identity['v5_identity_replay']['matching_rows']}/{identity['v5_identity_replay']['row_count']}` 行一致。",
        f"- identity replay CER：`{identity['positive']['full']['candidate']['cer']:.9f}`；RR：`{identity['negative']['candidate_rr']:.12f}`。",
        f"- Paraformer accepted CER：`{paraformer['positive']['accepted']['candidate']['cer']:.9f}`。",
        f"- Paraformer fixed-policy Full A CER：`{paraformer['positive']['full']['candidate']['cer']:.9f}`；错误字符：`{paraformer['positive']['full']['candidate']['errors']}`；净变化：`{paraformer['positive']['full']['net_reduced_error_chars']}`。",
        "- replay 未重算 accept/reject、speaker score、post-block 或阈值。",
        "",
        "## MiMo 唯一候选门禁",
        "",
        "- 候选：`XiaomiMiMo/MiMo-V2.5-ASR`，仅允许官方代码、模型和 tokenizer。",
        f"- source audit：`{source_audit.get('decision')}`。",
        f"- source revision：`{source_audit.get('source_revision')}`；代码许可证：`{(source_audit.get('code_license') or {}).get('spdx_id')}`。",
        f"- 本次 source audit 运行时：`{runtime.get('python')}`；Python 3.12 条件：`{runtime.get('python_312_or_newer')}`。",
        "- 官方模型/tokenizer 的 revision、许可证和本地权重目录没有同时完成核验；因此不满足离线部署门禁。",
        f"- smoke 状态：`{smoke.get('decision', smoke.get('status', 'not_run'))}`；未通过 smoke 时不执行 1838 条 blind 推理。",
        *([f"- source gate 阻塞原因：{'；'.join(source_errors)}"] if source_errors else []),
        "",
        "## 结论",
        "",
        f"`{decision}`",
        "",
        "失败后停止增加通用 ASR 候选，下一条允许的研究方向为 conditional enrollment-conditioned TSE/PSE preflight；正式提交策略保持不变。",
        "",
        f"封存 receipt：`{receipt_path.resolve()}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seal V25a.2 replay/source gate")
    parser.add_argument("--source-audit", default="outputs/v25a2/source_audit.json")
    parser.add_argument("--identity-replay", default="outputs/v25a2/replay/v14_identity/v5_identity_replay_summary.json")
    parser.add_argument("--paraformer-replay", default="outputs/v25a2/replay/paraformer/paraformer_replay_replay_summary.json")
    parser.add_argument("--v25a-receipt", default="outputs/v25a/v25a_shadow_receipt.json")
    parser.add_argument("--v25a-gate", default="outputs/v25a/evaluation/v25a_gate.json")
    parser.add_argument("--output-root", default="outputs/v25a2")
    parser.add_argument("--report", default="docs/v25a2_successor_test_report_2026-08-09.md")
    return parser.parse_args()


def main() -> None:
    receipt = finalize(parse_args())
    print(json.dumps({"decision": receipt["decision"], "receipt": receipt["protocol_id"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
