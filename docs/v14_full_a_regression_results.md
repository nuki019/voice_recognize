# V14 Domain Correction Full-A Regression

本轮只修改 after-decision 文本纠错，不改变 ASR、CAM++、segment evidence、post-block 阈值、ASR 调用次数或拒识决策。

## 改动

- 接入 `博览烤箱 -> 勃朗烤箱`。
- 接入 `博朗烤箱 -> 勃朗烤箱`。
- 接入 `烟机申请 -> 烟机升起`。
- 不接入 `抽湿 -> 除湿`：Full A replay 显示改善 2 条但伤害 5 条，标签中同时存在合法的“抽湿”和“除湿”。
- 不接入 `关掉节能模式 -> 关闭节能模式`：Full A replay 显示改善 1 条但伤害 5 条，标签中同时存在合法的“关掉”和“关闭”表达。

## Full A 结果

| Profile | CER | RR | Quality 0.4/0.4 | Pos fail rows | Pos false rejects | Pos text errors | Neg false accepts | Duration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V5 post-block | 0.396131 | 0.930380 | 0.613700 | 626 | 312 | 314 | 33 | 547.0s |
| V12 text postprocess | 0.395606 | 0.930380 | 0.613910 | 625 | 312 | 313 | 33 | 542.5s |
| V13 numeric normalization | 0.394449 | 0.930380 | 0.614372 | 621 | 312 | 309 | 33 | 505.1s |
| V14 domain corrections | 0.394029 | 0.930380 | 0.614540 | 619 | 312 | 307 | 33 | 531.7s |

V14 相对 V13：

- CER: `-0.000421`
- RR: `+0.000000`
- 决策变化：`0`
- 正样本文本变化：`2`
- 负样本文本变化：`0`

## 变化样本

| ID | V13 输出 | V14 输出 | Label | CER 变化 |
| --- | --- | --- | --- | ---: |
| `pos/cmd_64.wav` | `取消博览烤箱` | `取消勃朗烤箱` | `取消勃朗烤箱` | 0.333333 -> 0 |
| `pos/cmd_219.wav` | `烟机申请` | `烟机升起` | `烟机升起` | 0.5 -> 0 |

## 真实链路验证

构造 `work/v14_domain_correction_smoke.jsonl` 覆盖上述 2 条样本：

- 带标签 smoke：CER `0.000000`。
- 严格 final JSON smoke：`forbidden_final_field_count=0`，`strict_final=true`。

## 失败样本追踪

本轮 full-A 计算 CER/RR 时已同步输出失败清单：

- 正样本失败：`outputs/v14_full_a_pos_errors_metric_failures.csv`，`619` 条。
- 负样本失败：`outputs/v14_full_a_neg_errors_metric_failures.csv`，`33` 条。
- 跨 profile 当前汇总：`outputs/metric_failures_v14_domain_corrections.csv`，`652` 条。
- 多模型共同失败/分歧：`outputs/common_error_samples.csv`，`699` 条。
- 后续人工粗听队列：`outputs/listen_review_samples.csv`，Top `80`。
- hard-case 汇总：`outputs/hard_error_samples_for_review.csv`，Top `120`。

这些文件只用于本地 A 集审计。`label`、`cer`、`ref_chars` 和人工试听结论不得进入正式提交 JSON 或推理特征。

## 运行证据

- Summary: `outputs/v14_full_a_regression_summary.json`
- Pos errors: `outputs/v14_full_a_pos_errors.csv`
- Neg errors: `outputs/v14_full_a_neg_errors.csv`
- Pos runtime: `outputs/v14_full_a_pos_runtime.json`
- Neg runtime: `outputs/v14_full_a_neg_runtime.json`
- Error audit report: `docs/a_set_error_audit_results.md`
- Failure case report: `docs/a_set_failure_case_summary_and_next_steps.md`

## 结论

V14 是低风险 CER-only 优化：它只改已接受文本，不改变放行/拒识，所以 RR 保持不变。当前仍保持 `run_final.ps1` 默认 profile 名称为 `v5_post_block`；实际默认链路已包含 V12、V13、V14 的 after-decision 文本后处理。
