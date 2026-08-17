# XH-202615 V28 扩展外部 Presence Gate 报告

结论：`NO_GO_V28_FULL_GATE_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT`

本轮复用 V27h 已冻结 AS-Norm 阈值，不读取 Dataset A，不调阈值；仅在新的 file-disjoint 外部 test 上验证。

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| 外部 test 总数 | 1920 | 1920 |
| target-absent 数量 | 640 | >= 600 |
| target-absent false accept | 3 | 记录全部 |
| target-absent FPR | 0.004687 | 诊断 |
| target-absent Clopper-Pearson 单侧 95% 上界 | 0.012070 | <= 0.010000 |
| target-only recall | 0.971875 | >= 0.970000 |
| complex target-present recall | 0.767708 | >= 0.900000 |
| speaker-cluster bootstrap target-present 95% CI | [0.7900313439091161, 0.8449243769541329] | 记录 |
| speaker-cluster bootstrap target-absent 95% CI | [0.0, 0.010051095815210501] | 记录 |
| deterministic exact | True | true |
| source file disjoint | True | true |

## 证据

- 外部门禁 receipt：`D:\XH-202615_V28_expanded_external_presence_gate\external_gate_receipt.json`
- raw receipt：`D:\XH-202615_V28_expanded_external_presence_gate\raw\raw_receipt.json`
- 逐条评估：`D:\XH-202615_V28_expanded_external_presence_gate\evaluation\evaluated_rows.jsonl`
- 误接受清单：`D:\XH-202615_V28_expanded_external_presence_gate\evaluation\target_absent_false_accepts.jsonl`

A shadow 只有在本 gate 完成后才允许执行；即使通过，也不会自动改变 V5 默认提交。
