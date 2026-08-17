# XH-202615 V28 提交 / No-Go 交接

## 最终状态

```text
V28_NO_GO_WITH_COMPLETE_EVIDENCE
NO_GO_V28_FULL_GATE_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT
```

V28 外部门禁已完成，A shadow 未运行。正式系统保持 V5，不因本轮外部结果自动切换 profile。

## 当前正式提交

```powershell
.\run_final.ps1 -Profile v5_post_block
```

禁止把以下 V28 研究产物接入正式提交：

- `src/v28_external_presence_gate.py`
- `src/v28_finalize_external_gate.py`
- `configs/v28_expanded_external_presence_gate.json`
- `D:\XH-202615_V28_expanded_external_presence_gate\raw\campp_asnorm_raw.jsonl`

本轮未修改 `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml` 或正式 submission JSON。

## 证据读取

```powershell
$root = 'D:\XH-202615_V28_expanded_external_presence_gate'
Get-Content "$root\no_go_receipt.json"
Get-Content "$root\external_gate_receipt.json"
Get-Content "$root\experiment_matrix.csv"
```

试听入口：

```text
D:\XH-202615_V28_expanded_external_presence_gate\top50_listening.csv
D:\XH-202615_V28_expanded_external_presence_gate\listening_50\
```

## 门禁摘要

- exact repeat smoke：通过，最大 embedding 差异 `0.0`。
- target-only recall：`0.971875`，通过。
- complex target-present recall：`0.767708`，低于 `0.90`，失败。
- target-absent CP 上界：`0.0120701613`，高于 `0.01`，失败。
- Dataset A 访问：否。
- `src.infer` 导入：否。
- 正式提交修改：否。

## 不应执行的动作

1. 不要把外部 presence recall 改写为竞赛 CER/RR。
2. 不要用本轮 3 个 false accept 反向搜索 V27h threshold。
3. 不要因为 target-only 通过就运行 V28 A shadow。
4. 不要继续增加通用 ASR 候选；当前 campaign 的通用 ASR 扩展永久停止。
5. 不要覆盖 raw、evaluation、external gate 或 no-go receipt。

## 允许的下一条路线

只允许开展新的、外部数据隔离的条件式 enrollment-conditioned TSE/PSE preflight：

1. 在外部 dev 预注册目标轨提取/选择方法和触发条件。
2. 在 untouched external test 先验证 target-absent FPR 的 Clopper-Pearson 上界、target-only recall 和复杂混合 recall。
3. 只有新的外部门禁通过，才允许准备一次性 A shadow。
4. 新方案必须保留 V5 原子降级，且不能修改正式 V5 文件直到全部门禁通过。

## 关键文件

- 最终报告：`docs/v28_final_report_2026-08-13.md`
- 外部门禁报告：`docs/v28_expanded_external_presence_gate_report_2026-08-13.md`
- 封板工具：`src/v28_finalize_external_gate.py`
- 外部门禁实现：`src/v28_external_presence_gate.py`
- 协议配置：`configs/v28_expanded_external_presence_gate.json`
- No-Go receipt：`D:\XH-202615_V28_expanded_external_presence_gate\no_go_receipt.json`

## 规则族协议补充 No-Go

后续有限规则族验证已在 `freeze` 阶段完成容量审计，但没有启动推理。冻结配置要求两个 split 共使用 1920 个不重复的 MUSAN train 文件；历史外部实验源排除后只剩 1019 个，故协议不可物化。

这不是规则族指标，也不是新的 CER/RR 结果：

- raw inference：`NOT_RUN`
- dev rule selection：`NOT_RUN`
- test verification：`NOT_RUN`
- Dataset A：未访问
- 正式提交：未修改

详见 [v28_rule_family_external_no_go_2026-08-13.md](v28_rule_family_external_no_go_2026-08-13.md) 及：

- `D:\XH-202615_V28_rule_family_external\capacity_audit.json`
- `D:\XH-202615_V28_rule_family_external\protocol_freeze_receipt.json`
- `D:\XH-202615_V28_rule_family_external\no_go_receipt.json`
