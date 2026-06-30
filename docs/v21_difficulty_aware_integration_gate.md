# XH-202615 V21 难度感知集成门禁报告

本文档记录 V21 `v21_difficulty_aware` 是否允许进入运行链路的最终门禁判断。本阶段只做集成门禁审计，不创建在线 profile，不修改 `run_final.ps1`，不改变默认提交策略。

## 1. FAQ 约束

- A 集只用于开发和调参，最终入围依据是 B 集成绩、提交脚本核查和客观指标。
- 客观权重为 CER 40%、RR 40%、效率 20%，其中推理时间 10%、内存占用 10%。
- 正样本误拒按删除错误计入 CER；负样本只统计 RR。
- 提交 JSON 不需要也不应额外增加 RR、内存、runtime、`label`、`cer`、`ref_chars` 等本地字段。
- 唤醒音频不执行识别统计，只能作为目标说话人/相似度条件；待识别音频才参与评分。

## 2. 默认提交边界

```text
default profile = v5_post_block
fallback order = v5_post_block -> v42_balanced -> v2_safe
V21 online wiring = disabled
run_final.ps1 default = unchanged
```

## 3. 单模块门禁

| Module | Evidence | Gate | Key metric | Verdict | Reason |
| --- | --- | --- | --- | --- | --- |
| V17 shadow router | `outputs/v17_difficulty_router_shadow_summary.json` | `pass_shadow_only` | `rows=3638` | `shadow_tagging_available_not_runtime_profile` | 已具备 route/difficulty 离线标签，可用于审计；但它只是不改输出的 shadow mode，不是可提交 profile。 |
| V18 dynamic segment evidence | `outputs/v18_dynamic_segment_evidence_summary.json` | `fail` | `metric_safe_saved_rate=0.001886` | `audit_passed_but_do_not_promote_window_pruning_negligible_savings` | 窗口节省率过低，且 metric-safe 会改变 segment 特征；收益不足以承担 CER/RR 风险。 |
| V19 hardpath trigger | `outputs/v19_hardpath_enhancement_summary.json` | `fail` | `plan_locked_gate=fail; v19b_locked_rate=0.119444` | `plan_literal_rejected_v19b_trigger_candidate_found` | 原计划触发条件在 locked stress 上过宽；窄触发只够进入 V19b 研究，不能直接集成。 |
| V19b target preservation | `outputs/v19_target_preservation_summary.json` | `fail` | `preservation_pass_rate=0.391111` | `do_not_promote_preservation_gate_failed_or_incomplete` | 增强后目标保留通过率过低，未进入 ASR 复跑；不能作为 HardPath 在线增强。 |
| V20 fastpath acceleration | `outputs/v20_fastpath_acceleration_summary.json` | `fail` | `max_50pct_saving_rate=0.012732` | `do_not_promote_fastpath_acceleration_low_coverage` | FastPath 覆盖率低，全量节省上界不足；未做 FP16/ONNX 逐条一致性验证。 |

## 4. 集成判定

- 当前判定：`do_not_create_v21_runtime_profile_dependency_gates_failed`。
- 是否允许创建 V21 runtime profile：`false`。
- V17 只通过了 shadow tagging，适合继续做离线分桶和诊断。
- V18、V19b、V20 没有通过晋级门槛；V19 原计划触发条件也未通过 locked stress 宽度门禁。
- 因依赖门禁未过，不能把 `v21_difficulty_aware` 接入 `run_final.ps1`，也不能把它作为最终默认提交。

## 5. 后续方向

1. 质量方向：先围绕多模型共错样本和人工试听归因做数据闭环，不继续叠加未验证增强模块。
2. 效率方向：优先研究 ASR 批处理、speaker/segment evidence 批处理、跨阶段缓存；不要只做 FastPath FP16。
3. 若未来重启 V21，必须先让 V18/V19b/V20 各自通过 full A、locked/independent stress、runtime、显存和逐条 JSON 一致性门禁。
4. 所有研究 profile 继续保持可一键回退，最终提交默认仍为 `v5_post_block`。
