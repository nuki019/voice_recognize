"""Finalize the already-sealed V27d external evaluation.

This is a receipt/report assembler only.  It does not run inference, read
Dataset A, or alter the V5 submission path.  The two earlier V27d evaluator
receipts are preserved as historical artifacts because they used V27c labels.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "outputs" / "v27_campaign"
LEGACY_RECEIPT = CAMPAIGN / "v27d_external_pse_gate_receipt_corrected.json"
CONFIG = ROOT / "configs" / "v27d_phase_consistent_pse_protocol.json"
AUTHORITATIVE_RECEIPT = CAMPAIGN / "v27d_phase_consistent_pse_gate_receipt.json"
REPORT = ROOT / "docs" / "v27d_phase_consistent_pse_gate_report_2026-08-10.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any, *, refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def artifact(path: str | Path, *, rows: int | None = None) -> dict[str, Any]:
    value = Path(path)
    result: dict[str, Any] = {"path": str(value), "sha256": sha256_file(value)}
    if rows is not None:
        result["rows"] = rows
    return result


def main() -> None:
    if AUTHORITATIVE_RECEIPT.exists():
        raise FileExistsError(f"refusing to overwrite authoritative V27d receipt: {AUTHORITATIVE_RECEIPT}")
    config = read_json(CONFIG)
    legacy = read_json(LEGACY_RECEIPT)
    if config.get("protocol_id") != "XH-202615-V27d-phase-consistent-conditioned-pse-v1":
        raise RuntimeError("unexpected V27d protocol id")
    raw_receipt_path = Path(legacy["raw_receipt"]["path"])
    raw_path = Path(legacy["raw_jsonl"]["path"])
    source_manifest_path = Path(legacy["source_manifest"]["path"])
    recipe_path = Path(legacy["test_recipe"]["path"])
    evaluated_path = Path(legacy["evaluated_rows"]["path"])
    failure_path = Path(legacy["failure_rows"]["path"])
    required = [raw_receipt_path, raw_path, source_manifest_path, recipe_path, evaluated_path, failure_path]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing sealed V27d artifact(s): " + "; ".join(missing))
    raw_receipt = read_json(raw_receipt_path)
    if raw_receipt.get("protocol_id") != config["protocol_id"]:
        raise RuntimeError("V27d raw receipt protocol mismatch")
    if raw_path.stat().st_size == 0 or evaluated_path.stat().st_size == 0:
        raise RuntimeError("sealed V27d artifacts are empty")
    if sha256_file(raw_path) != str(legacy["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27d raw SHA256 mismatch")
    if sha256_file(evaluated_path) != str(legacy["evaluated_rows"]["sha256"]).upper():
        raise RuntimeError("V27d evaluated rows SHA256 mismatch")
    if sha256_file(failure_path) != str(legacy["failure_rows"]["sha256"]).upper():
        raise RuntimeError("V27d failure rows SHA256 mismatch")
    if legacy.get("dataset_a_accessed") is not False or legacy.get("src_infer_imported") is not False:
        raise RuntimeError("V27d boundary flags are not clean")

    created_at = datetime.now(timezone.utc).isoformat()
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27d_phase_consistent_pse_gate",
        "candidate_id": "V27d_phase_consistent_conditioned_pse",
        "status": "NO_GO_V27D_PHASE_SYNTHESIS_KEEP_V5",
        "decision": "NO_GO_V27D_PHASE_SYNTHESIS_KEEP_V5",
        "created_at": created_at,
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "historical_evaluator_receipt": artifact(LEGACY_RECEIPT),
        "protocol": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
        "raw_receipt": artifact(raw_receipt_path),
        "raw_jsonl": artifact(raw_path, rows=int(legacy["raw_jsonl"]["rows"])),
        "source_manifest": {
            **artifact(source_manifest_path, rows=int(legacy["source_manifest"]["row_count"])),
            "all_match": bool(legacy["source_manifest"].get("all_match")),
            "mismatches": legacy["source_manifest"].get("mismatches", []),
        },
        "test_recipe": artifact(recipe_path, rows=int(legacy["test_recipe"]["rows"])),
        "evaluated_rows": artifact(evaluated_path, rows=int(legacy["evaluated_rows"]["rows"])),
        "failure_rows": artifact(failure_path, rows=int(legacy["failure_rows"]["rows"])),
        "synthesis": raw_receipt.get("synthesis", {}),
        "runtime": raw_receipt.get("runtime", {}),
        "deterministic": raw_receipt.get("deterministic", {}),
        "metrics_by_seed": legacy.get("metrics_by_seed", {}),
        "gates": legacy.get("gates", {}),
        "failure_reasons": [
            "phase-consistent reconstruction still severely degrades target-only CER",
            "target-absent outputs remain non-empty far above the 1% gate",
            "mixture CER improvement is negative and paired bootstrap p=1.0",
            "the candidate cannot be promoted to a V5 gray-zone enhancement",
        ],
        "notes": [
            "This receipt corrects only the V27d artifact identity and decision wording.",
            "The two earlier V27d receipts remain unchanged historical artifacts.",
            "No inference was rerun and no Dataset A labels or evaluation keys were read.",
            "V5 remains the only formal submission path.",
        ],
    }
    atomic_json(AUTHORITATIVE_RECEIPT, receipt, refuse_existing=True)

    metrics = receipt["metrics_by_seed"]
    lines = [
        "# XH-202615 V27d 相位一致重建外部门禁报告",
        "",
        "日期：2026-08-10  ",
        "候选：`V27d_phase_consistent_conditioned_pse`  ",
        "默认提交：仍为 `run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        "NO_GO_V27D_PHASE_SYNTHESIS_KEEP_V5",
        "```",
        "",
        "V27d 只替换 V27c 的波形重建为解析式 Hann overlap-add，模型、CAM++ enrollment、",
        "recipe、seed 和任何阈值均未改变。全部证据来自外部 AISHELL-3，未访问 Dataset A，",
        "未导入 `src.infer`，未修改正式提交路径。",
        "",
        "## 结果",
        "",
        "| 指标 | seed 20260810 | seed 20260811 | 门禁 |",
        "| --- | ---: | ---: | --- |",
        f"| target-only clean CER | {metrics['20260810']['target_only']['left_cer']:.6f} | {metrics['20260811']['target_only']['left_cer']:.6f} | 参考 |",
        f"| target-only enhanced CER | {metrics['20260810']['target_only']['right_cer']:.6f} | {metrics['20260811']['target_only']['right_cer']:.6f} | 退化 < 0.005，失败 |",
        f"| target-only 错误变化 | +{metrics['20260810']['target_only']['delta_errors_right_minus_left']} | +{metrics['20260811']['target_only']['delta_errors_right_minus_left']} | 失败 |",
        f"| mixture 相对 CER 变化 | {metrics['20260810']['relative_cer_reduction_vs_mixture']:.2%} | {metrics['20260811']['relative_cer_reduction_vs_mixture']:.2%} | >= 15%，失败 |",
        f"| target-absent 非空率 | {metrics['20260810']['target_absent']['nonempty_rate']:.3f} | {metrics['20260811']['target_absent']['nonempty_rate']:.3f} | <= 0.01，失败 |",
        f"| paired bootstrap p | {metrics['20260810']['bootstrap']['p_value_delta_ge_zero']:.3f} | {metrics['20260811']['bootstrap']['p_value_delta_ge_zero']:.3f} | < 0.05，失败 |",
        "| deterministic exact | 通过 | 通过 | 必须通过 |",
        "| source hashes | 通过 | 通过 | 必须通过 |",
        "",
        "## 失败原因",
        "",
        "1. 相位一致重建没有修复 V27c 的目标保持问题，target-only 音频仍被严重失真。",
        "2. target-absent 输出仍大量非空，不能作为拒识安全旁路。",
        "3. 混合场景相对 CER 变化为负，统计检验不支持收益。",
        "4. 因此不进入 Dataset A shadow，也不增加通用 ASR 候选。",
        "",
        "## 封存产物",
        "",
        f"- 权威 receipt：`{AUTHORITATIVE_RECEIPT}`",
        f"- 历史评估 receipt：`{LEGACY_RECEIPT}`（保留，不覆盖）",
        f"- raw：`{raw_path}`",
        f"- 逐条评估：`{evaluated_path}`",
        f"- 失败明细：`{failure_path}`",
        "",
        "下一条允许路线是外部-only CAM++ 滑窗 target evidence/target-mask 预研；不合成波形、",
        "不调用 ASR，先验证 enrollment 是否能在帧级区分目标、错误 enrollment 和 target absent。",
    ]
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite V27d report: {REPORT}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"receipt": str(AUTHORITATIVE_RECEIPT), "report": str(REPORT), "status": receipt["status"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
