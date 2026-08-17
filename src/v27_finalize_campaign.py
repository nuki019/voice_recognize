"""Close the XH-202615 V27 candidate registry from frozen evidence only.

This utility does not run inference, read Dataset A audio/labels, or alter the
formal V5 path. It verifies that every concrete V27 route has an immutable
receipt and report, writes a non-overwriting closure receipt/report, and
marks the research-only parent routes as exhausted rather than pending.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "outputs" / "v27_campaign" / "candidate_registry.json"
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27_closure_receipt_2026-08-12.json"
REPORT = ROOT / "docs" / "v27_campaign_closure_receipt_2026-08-12.md"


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


def evidence(name: str, receipt: str, report: str) -> dict[str, Any]:
    receipt_path = ROOT / receipt
    report_path = ROOT / report
    if not receipt_path.is_file():
        raise FileNotFoundError(f"{name}: missing receipt {receipt_path}")
    if not report_path.is_file():
        raise FileNotFoundError(f"{name}: missing report {report_path}")
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    decision = str(payload.get("decision") or payload.get("status") or "")
    if "NO_GO" not in decision:
        raise RuntimeError(f"{name}: evidence is not No-Go: {decision}")
    return {
        "id": name,
        "decision": decision,
        "receipt": str(receipt_path),
        "receipt_sha256": sha256_file(receipt_path),
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "dataset_a_accessed": payload.get("dataset_a_accessed", False),
        "formal_submission_modified": payload.get("formal_submission_modified", False),
    }


EVIDENCE = [
    ("V27a_FireRedASR2_AED", "outputs/v27a_firered_evaluation/v27a_firered_completion_receipt.json", "docs/v27a_firered_aed_final_report_2026-08-10.md"),
    ("V27b_MossFormer2_SS_16K_CAMPP_separate_select", "outputs/v27_campaign/v27b_external_gate_receipt.json", "docs/v27b_external_gate_report_2026-08-10.md"),
    ("V27c_USEF_TSE_official", "outputs/v27_campaign/v27c_usef_tse_source_gate_receipt.json", "docs/v27c_usef_tse_source_gate_2026-08-10.md"),
    ("V27c_self_trained_external_enrollment_conditioned_pse", "outputs/v27_campaign/v27c_external_pse_gate_receipt_corrected.json", "docs/v27c_external_pse_gate_report_2026-08-10.md"),
    ("V27d_phase_consistent_pse", "outputs/v27_campaign/v27d_phase_consistent_pse_gate_receipt.json", "docs/v27d_phase_consistent_pse_gate_report_2026-08-10.md"),
    ("V27e_CAMPP_sliding_target_evidence", "outputs/v27_campaign/v27e_external_campp_sliding_target_evidence_gate_receipt.json", "docs/v27e_external_campp_sliding_target_evidence_gate_report_2026-08-10.md"),
    ("V27f_CAMPP_cohort_presence", "outputs/v27_campaign/v27f_external_camp_cohort_presence_gate_receipt.json", "docs/v27f_external_camp_cohort_presence_gate_report_2026-08-10.md"),
    ("V27g_CAMPP_ASNorm", "outputs/v27_campaign/v27g_external_campp_asnorm_receipt.json", "docs/v27g_external_campp_asnorm_report_2026-08-10.md"),
    ("V27h_FPR_calibrated_ASNorm", "outputs/v27_campaign/v27h_external_fpr_calibrated_asnorm_receipt.json", "docs/v27h_external_fpr_calibrated_asnorm_report_2026-08-10.md"),
    ("V27i_HMM_target_mask", "outputs/v27_campaign/v27i_conditional_hmm_target_mask_receipt.json", "docs/v27i_conditional_hmm_target_mask_report_2026-08-10.md"),
    ("V27j_AV_MossFormer2_TSE", "outputs/v27_campaign/v27j_av_mossformer2_tse_source_receipt_corrected.json", "docs/v27j_av_mossformer2_tse_source_gate_report_2026-08-10_corrected.md"),
    ("V27k_WeSep", "outputs/v27_campaign/v27k_wesep_source_gate_receipt_corrected.json", "docs/v27k_wesep_source_gate_report_2026-08-10_corrected.md"),
    ("V27l_AD_FlowTSE", "outputs/v27_campaign/v27l_ad_flowtse_source_gate_receipt.json", "docs/v27l_ad_flowtse_source_gate_report_2026-08-10.md"),
    ("V27m_REAL_TSE", "outputs/v27_campaign/v27m_real_tse_source_gate_receipt.json", "docs/v27m_real_tse_source_gate_report_2026-08-10.md"),
    ("V27n_Target_Conversation_Extraction", "outputs/v27_campaign/v27n_target_conversation_extraction_source_gate_receipt.json", "docs/v27n_target_conversation_extraction_source_gate_report_2026-08-10.md"),
    ("V27o_DAVE", "outputs/v27_campaign/v27o_dave_source_gate_receipt_corrected_v2.json", "docs/v27o_dave_source_gate_report_2026-08-12_corrected_v2.md"),
    ("V27p_Pos_Neg_Enrollment_TSE", "outputs/v27_campaign/v27p_posneg_enroll_source_gate_receipt.json", "docs/v27p_posneg_enroll_source_gate_report_2026-08-12.md"),
    ("V27q_VoiceFilter_Lite", "outputs/v27_campaign/v27q_voicefilter_lite_source_gate_receipt_corrected_v2.json", "docs/v27q_voicefilter_lite_source_gate_report_2026-08-12_corrected_v2.md"),
    ("V27r_DAE_TSE_keyword_cue", "outputs/v27_campaign/v27r_dae_tse_source_gate_receipt_corrected_v2.json", "docs/v27r_dae_tse_source_gate_report_2026-08-12_corrected_v2.md"),
    ("V27s_TD_SpeakerBeam", "outputs/v27_campaign/v27s_td_speakerbeam_source_gate_receipt.json", "docs/v27s_td_speakerbeam_source_gate_report_2026-08-12.md"),
    ("V27t_3S_TSE", "outputs/v27_campaign/v27t_3s_tse_source_gate_receipt.json", "docs/v27t_3s_tse_source_gate_report_2026-08-12.md"),
    ("V27u_OpenSpeakerBeam_SS", "outputs/v27_campaign/v27u_openspeakerbeam_ss_source_gate_receipt.json", "docs/v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md"),
    ("V27v_DAGGER", "outputs/v27_campaign/v27v_dagger_source_gate_receipt.json", "docs/v27v_dagger_source_gate_report_2026-08-12.md"),
]


def main() -> None:
    if RECEIPT.exists() or REPORT.exists():
        raise FileExistsError("V27 closure artifacts already exist; refusing overwrite")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    rows = [evidence(*item) for item in EVIDENCE]
    if len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate concrete candidate in closure manifest")
    if any(row["dataset_a_accessed"] is True for row in rows):
        raise RuntimeError("a candidate receipt reports Dataset A access; closure requires explicit audit")
    if any(row["formal_submission_modified"] is True for row in rows):
        raise RuntimeError("a candidate receipt reports formal submission modification")

    parent = next((item for item in registry["candidates"] if item.get("id") == "V27c_conditional_TSE_or_SE_DiCoW"), None)
    if parent is None:
        raise RuntimeError("V27c parent route missing from registry")
    wesep = parent.get("v27k", {}).get("wesep", {})
    if wesep.get("decision") != "NO_GO_V27K_WESEP_CODE_LICENSE_UNCLEAR_KEEP_V5":
        raise RuntimeError("V27k WeSep child decision is not the frozen No-Go")

    closure_decision = "NO_GO_V27_PUBLIC_CANDIDATE_SEARCH_EXHAUSTED_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "artifact_type": "v27_campaign_closure",
        "protocol_id": "XH-202615-V27-campaign-closure-v1",
        "created_at": utc_now(),
        "status": closure_decision,
        "decision": closure_decision,
        "concrete_candidate_count": len(rows),
        "concrete_candidate_evidence": rows,
        "research_parent_routes": {
            "V27c_conditional_TSE_or_SE_DiCoW": {
                "status": "CLOSED_NO_GO_WAIT_NEW_SOURCE",
                "decision": "NO_GO_V27C_RESEARCH_ROUTES_EXHAUSTED_KEEP_V5",
                "reason": "USEF source/license, self-trained PSE, phase-consistent reconstruction, CAM++ target evidence, cohort/AS-Norm/HMM gates, and subsequent V27k-V27v public source gates all have frozen No-Go evidence.",
            },
            "V27k_licensed_audio_only_tse_source_gate": {
                "status": "CLOSED_NO_GO_WAIT_NEW_SOURCE",
                "decision": "NO_GO_V27K_PUBLIC_SOURCE_SEARCH_EXHAUSTED_KEEP_V5",
                "reason": "The evaluated WeSep source gate is No-Go on code-license clarity; no unexamined public candidate remains authorized without a new source satisfying the full gate.",
            },
        },
        "default_submission": {
            "script": "run_final.ps1",
            "profile": "v5_post_block",
            "cer": 0.3940285954583684,
            "rr": 0.930379746835443,
        },
        "invariants": {
            "dataset_a_accessed_by_closure": False,
            "new_audio_inference": False,
            "formal_submission_modified": False,
            "historical_receipts_overwritten": False,
            "next_route": "conditional_enrollment_conditioned_tse_pse_source_gate_only",
            "next_route_constraints": [
                "audio-only single-channel input",
                "single wake-audio enrollment",
                "explicit permissive code and weight licenses",
                "fixed revision and checkpoint SHA256",
                "offline load and batch=1 determinism",
                "external target identity and target-absent gates before any Dataset A access",
            ],
        },
        "registry_before_sha256": sha256_file(REGISTRY),
    }
    atomic_json(RECEIPT, receipt)

    parent["status"] = "CLOSED_NO_GO_WAIT_NEW_SOURCE"
    parent["decision"] = "NO_GO_V27C_RESEARCH_ROUTES_EXHAUSTED_KEEP_V5"
    parent["closure_receipt"] = str(RECEIPT)
    parent["closure_report"] = str(REPORT)
    parent["a_access"] = "not_allowed_until_new_external_evidence"
    parent["next_route"] = "conditional_enrollment_conditioned_tse_pse_source_gate_only"
    parent["v27k"]["status"] = "CLOSED_NO_GO_WAIT_NEW_SOURCE"
    parent["v27k"]["decision"] = "NO_GO_V27K_PUBLIC_SOURCE_SEARCH_EXHAUSTED_KEEP_V5"
    parent["v27k"]["closure_receipt"] = str(RECEIPT)
    parent["v27k"]["closure_report"] = str(REPORT)
    registry["updated_at"] = utc_now()
    atomic_json(REGISTRY, registry)
    receipt["registry_after_sha256"] = sha256_file(REGISTRY)
    atomic_json(RECEIPT, receipt)

    lines = [
        "# XH-202615 V27 候选闭环封存报告",
        "",
        f"封存时间：{receipt['created_at']}",
        "",
        "## 结论",
        "",
        "```text",
        closure_decision,
        "```",
        "",
        f"已核验 `{len(rows)}` 个具体 V27 候选的 frozen receipt 与报告。所有具体候选均为 No-Go；V27c 研究父路线及 V27k 公开来源占位同步关闭为等待新来源，不把尚未出现的新模型伪装成已评测候选。",
        "",
        "## 当前正式方案",
        "",
        "```text",
        "run_final.ps1 -Profile v5_post_block",
        "CER = 0.394028595",
        "RR  = 0.930379747",
        "```",
        "",
        "## 具体候选证据",
        "",
        "| 候选 | 决策 | receipt | 报告 |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(f"| `{row['id']}` | `{row['decision']}` | `{row['receipt']}` | `{row['report']}` |")
    lines.extend([
        "",
        "## 研究父路线",
        "",
        "- `V27c_conditional_TSE_or_SE_DiCoW`：所有已登记子路线均已封存 No-Go；后续只等满足完整 source gate 的新来源。",
        "- `V27k_licensed_audio_only_tse_source_gate`：WeSep 已因代码许可证门禁 No-Go；未来来源必须重新满足全部门禁，不能复用该失败候选。",
        "",
        "## 下一条路线",
        "",
        "只保留条件式 enrollment-conditioned TSE/PSE source gate，不进入默认链路。必须先通过单通道输入、单路唤醒 enrollment、代码/权重许可证、固定 revision/SHA256、断网加载、batch=1 确定性和外部身份/拒识门禁，之后才允许任何 Dataset A shadow。",
        "",
        "## 保护边界",
        "",
        "- 本次只读取已封存 receipt/report 和 registry；没有新增音频推理。",
        "- Dataset A 未访问，正式提交策略未修改，历史 No-Go receipt 未覆盖。",
        "- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 保持不变。",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": closure_decision, "candidate_count": len(rows), "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
