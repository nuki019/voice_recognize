# docs

[Root Directory](../CLAUDE.md) > **docs**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：清单约 223 个文件（08-27 为 211）。新增活冻结 `xh202615_r2g3_living_freeze_2026-08-28.md`（**A 诊断，有数字**）及若干 08-28 **计划**（落盘时 `PLAN_RECORDED_NO_EXECUTION`，同日部分已跑并 STOP）。流程图 SVG `xh202615_current_pipeline_flowchart_2026-08-28.svg` 不是成绩。
- 2026-08-27T12:20:00+08:00：编目约 211 个文档；精读 V27 交接、V28 gate 报告、A 调参 successor 边界、R2G1 计划收据与 scaffold 分析。

## Module Responsibilities

实验报告、runbook、计划与少量 **plan / freeze receipt JSON**。文件名含 `plan` 或 receipt 内 `PLAN_RECORDED_NO_EXECUTION` 的，不是已跑指标。活冻结 receipt 标 `FROZEN_A_DIAGNOSTIC_NO_NEW_INFERENCE` 的，是对已有缓存的归档，也不是 B 榜。

## Entry and Startup

无运行入口。代理应先读：

1. `AGENTS.md`（根）
2. `docs/xh202615_r2g3_living_freeze_2026-08-28.md`（当前 A 活口径）
3. `docs/v27_final_handoff_summary_2026-08-12.md`（V5 正式数字）
4. `docs/a_tuning_r2g1_v2_successor_boundary_2026-08-27.md`（R3 NO_GO）
5. `docs/final_test_runbook.md`

## External Interfaces

无 API。部分报告引用 `D:/XH-202615_*` 与 `outputs/` 哈希。

## Key Dependencies and Configuration

无。

## Data Models

三类必须分开：

1. **冻结脚本口径**：V27 交接 NO_GO；V5 `0.3940 / 0.9304`。
2. **冻结 A 诊断（08-28 活冻结）**：CER 0.2034 / RR 0.9072 / Q 0.8519；含 W2 缓存；`b_score_claimed: false`。
3. **计划收据**：`xh202615_r2g3_online_sub085_sats_next_plan_2026-08-28.receipt.json`、`xh202615_r2g3_target_speaker_asr_next_plan_2026-08-28.receipt.json` 落盘时 `PLAN_RECORDED_NO_EXECUTION`。随后 SATS / CAM++ 切段 / DiCoW 已 STOP——以活冻结「本轮已停」为准，不要把计划第一刀写成待跑成绩。

`xh202615_sdmtss_nv_moss_survey_and_next_plan_2026-08-28.md` 是调研+计划，无新 CER/RR。`xh202615_r2g3_hard_reject_12s_enroll_plan_2026-08-28.md` 步 B 已停。

## Testing and Quality

文档不测。数字必须回溯到 receipt，而不是互相转抄。旧计划里的 Q 0.842 / 0.850 与活冻结 0.8519 是不同候选，不要混。

## Frequently Asked Questions (FAQ)

**README 里的 Full A 表和 AGENTS.md 的 V5 数字为何略有出入？** 存在多口径：V23 前历史、V23 确定性、yaml 早期 online、V22e 审计。正式冻结以 AGENTS.md / V27 交接的 `0.3940285955` / `0.9303797468` 为准。

**08-28 计划还要不要执行？** 活冻结写明 CAM++ 切段、DiCoW、Qwen3-ASR、MOSS SATS 已 STOP。下一步不是重跑这些计划原文，而是另想办法打池顶错句与硬伤误拒。

## Related File List

高信号：`xh202615_r2g3_living_freeze_2026-08-28.md` + `.receipt.json`、`xh202615_r2g3_*_plan_2026-08-28.md`、`v27_final_handoff_summary_2026-08-12.md`、`v28_expanded_external_presence_gate_report_2026-08-13.md`、`a_tuning_r2g1_v2_successor_boundary_2026-08-27.md`、`final_test_runbook.md`。其余约 200 历史 v* 仅路径编目。
