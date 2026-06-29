# V12 Text Postprocess Full A 回归结果

本报告验证当前代码中的 V12 文本后处理是否在真实 `run_final.ps1` 链路中成立。该改动只做 after-decision 文本规范化，不改变 `v5_post_block` 的 speaker 阈值、post-ASR block 规则、ASR 调用或拒识策略。

## 运行命令

```powershell
.\run_final.ps1 -InputJsonl datasetA\pos.jsonl -Output outputs\v12_full_a_pos_submission.json -ErrorCsv outputs\v12_full_a_pos_errors.csv -RuntimeReport outputs\v12_full_a_pos_runtime.json -WithLabel
.\run_final.ps1 -InputJsonl datasetA\neg.jsonl -Output outputs\v12_full_a_neg_submission.json -ErrorCsv outputs\v12_full_a_neg_errors.csv -RuntimeReport outputs\v12_full_a_neg_runtime.json -WithLabel
```

说明：`-WithLabel` 只用于本地 A 集评估，最终提交仍禁止输出 `label/cer/ref_chars/识别文本` 等本地字段。

## 指标

| Profile | CER | RR | Quality 0.4/0.4 | Duration | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| old V5 post-block | 0.396131 | 0.930380 | 0.613700 | 约 547.0s | 旧基线 |
| current V5 + V12 text postprocess | 0.395606 | 0.930380 | 0.613910 | 542.451s | 当前代码 |

## Runtime

| Split | Rows | Duration | RTF | ASR calls | Segment evidence calls | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pos | 1364 | 404.654s | 0.115679 | 1226 | 1364 | 1000.207 MB |
| neg | 474 | 137.798s | 0.075379 | 181 | 474 | 997.050 MB |

## 差异审计

与旧 V5 error CSV 对比：

- 正样本文本变化：`7`
- 负样本文本变化：`1`
- 决策变化：`0`
- 正样本 CER 从 `3768/9512` 降到 `3763/9512`
- 负样本 RR 仍为 `441/474`

主要变化样本：

| ID | 旧输出 | 新输出 | 影响 |
| --- | --- | --- | --- |
| `pos/cmd_50.wav` | `灯着色温调到5000` | `灯的色温调到五千` | CER 从 `0.625` 到 `0` |
| `pos/cmd_149.wav` | `灯的亮度调到五千` | `灯的亮度调到五千` | 仅 raw ASR 数字规范化，最终内容不变 |
| `pos/cmd_168.wav` | `灯的色温调到五千K` | `灯的色温调到五千K` | 仅 raw ASR 数字规范化，最终内容不变 |
| `neg/cmd_5277.wav` | `他具备了一台5000瓦用瞬间的` | `他具备了一台五千瓦用瞬间的` | 仍是假接受，RR 不变 |

## 结论

- V12 文本后处理在真实 full A 链路中成立，收益小但不改变拒识边界。
- 当前默认 profile 仍是 `v5_post_block`；V12 只是默认链路内的文本后处理增强。
- V12 手工特征拒识 guard 已判定为 research-only，不应接入默认提交。
