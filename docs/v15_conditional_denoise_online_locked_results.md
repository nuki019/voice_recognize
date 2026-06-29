# V15 条件触发降噪 Online Locked Stress 验证

本文档记录 `v15_conditional_denoise_online` 在 locked stress manifest 上的固定验证。结论只用于 A 集后续研发，不改变最终提交默认策略。

## 1. 验证边界

- 默认提交 profile 仍为 `v5_post_block`。
- V15 online 触发规则固定为：`post_asr_blocked == true AND cmd_snr_db <= 10`。
- 未重新搜索或调整 `text_len`、`segment_mean_score`、`cmd_snr_db` 阈值。
- 本轮使用同一 locked stress manifest：
  - `outputs/stress_eval_pos_locked_b.jsonl`
  - `outputs/stress_eval_neg_locked_b.jsonl`
- 带 `-WithLabel` 与 `-ErrorCsv` 仅用于本地验证和错误审计；正式提交仍不得带本地字段。

## 2. 运行命令

V5 warm baseline：

```powershell
.\run_final.ps1 -DataRoot . -InputJsonl outputs\stress_eval_pos_locked_b.jsonl `
  -Output outputs\v15_online_eval_locked_v5_pos_warm_submission.json `
  -ErrorCsv outputs\v15_online_eval_locked_v5_pos_warm_errors.csv `
  -RuntimeReport outputs\v15_online_eval_locked_v5_pos_warm_runtime.json `
  -Profile v5_post_block -WithLabel

.\run_final.ps1 -DataRoot . -InputJsonl outputs\stress_eval_neg_locked_b.jsonl `
  -Output outputs\v15_online_eval_locked_v5_neg_warm_submission.json `
  -ErrorCsv outputs\v15_online_eval_locked_v5_neg_warm_errors.csv `
  -RuntimeReport outputs\v15_online_eval_locked_v5_neg_warm_runtime.json `
  -Profile v5_post_block -WithLabel
```

V15 online candidate：

```powershell
.\run_final.ps1 -DataRoot . -InputJsonl outputs\stress_eval_pos_locked_b.jsonl `
  -Output outputs\v15_online_eval_locked_v15_pos_submission.json `
  -ErrorCsv outputs\v15_online_eval_locked_v15_pos_errors.csv `
  -RuntimeReport outputs\v15_online_eval_locked_v15_pos_runtime.json `
  -Profile v15_conditional_denoise_online -WithLabel

.\run_final.ps1 -DataRoot . -InputJsonl outputs\stress_eval_neg_locked_b.jsonl `
  -Output outputs\v15_online_eval_locked_v15_neg_submission.json `
  -ErrorCsv outputs\v15_online_eval_locked_v15_neg_errors.csv `
  -RuntimeReport outputs\v15_online_eval_locked_v15_neg_runtime.json `
  -Profile v15_conditional_denoise_online -WithLabel
```

显著性检验：

```powershell
python -m src.paired_significance `
  --baseline-pos-csv outputs\v15_online_eval_locked_v5_pos_warm_errors.csv `
  --baseline-neg-csv outputs\v15_online_eval_locked_v5_neg_warm_errors.csv `
  --candidate-pos-csv outputs\v15_online_eval_locked_v15_pos_errors.csv `
  --candidate-neg-csv outputs\v15_online_eval_locked_v15_neg_errors.csv `
  --output outputs\paired_significance_v15_online_vs_v5_locked.json `
  --bootstrap-iters 2000
```

## 3. 指标结果

| Split | Profile | CER | RR | Duration | RTF | ASR calls | Segment calls | CUDA peak allocated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pos locked | V5 warm | 0.741628 | - | 232.135s | 0.062710 | 750 | 900 | 991.344 MB |
| pos locked | V15 online | 0.742254 | - | 259.729s | 0.070165 | 755 | 905 | 991.356 MB |
| neg locked | V5 warm | - | 0.873333 | 220.428s | 0.043915 | 434 | 900 | 994.143 MB |
| neg locked | V15 online | - | 0.873333 | 226.814s | 0.045187 | 450 | 916 | 994.143 MB |

合并观察：

| 项目 | V5 warm | V15 online | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 edits/ref | 4739/6390 | 4743/6390 | +4 edits |
| 正样本 CER | 0.741628 | 0.742254 | +0.000626 |
| 正样本误拒 | 466 | 467 | +1 |
| 负样本 RR | 0.873333 | 0.873333 | 0 |
| 负样本误接受 | 114 | 114 | 0 |
| 总 duration | 452.563s | 486.543s | +33.979s |
| 总 ASR calls | 1184 | 1205 | +21 |
| 总 segment calls | 1800 | 1821 | +21 |

## 4. 触发与变化

| Split | Rows | Triggers | Trigger rate | Changed |
| --- | ---: | ---: | ---: | ---: |
| pos locked | 900 | 5 | 0.005556 | 1 |
| neg locked | 900 | 16 | 0.017778 | 14 |

变化样本已输出：

```text
outputs/v15_online_eval_locked_changes_pos.csv
outputs/v15_online_eval_locked_changes_neg.csv
```

关键现象：

- 正样本 `pos_014_speech_snr-5_ov050` 从错误识别变为拒识，导致 CER 从 `0.5` 变为 `1.0`。
- 正样本 `pos_016_white_snr-5_ov000` 触发降噪后取消 post-block，但仍为空输出，CER 没有改善。
- 负样本触发主要集中在 white/steady 噪声样本，最终 RR 没变。
- V15 online 多出 21 次 ASR 与 21 次 segment evidence 调用，带来可见耗时增量。

## 5. 显著性检验

`outputs/paired_significance_v15_online_vs_v5_locked.json`：

| 项目 | 数值 |
| --- | ---: |
| CER delta | +0.000626 |
| bootstrap p-value candidate better | 1.000000 |
| RR delta | 0.000000 |
| McNemar p-value | 1.000000 |

该结果不支持“V15 online 优于 V5”。相反，它在 locked stress 上表现为轻微 CER 退化、RR 持平、效率变差。

## 6. Gate 判定

| Gate | 判定 | 说明 |
| --- | --- | --- |
| CER non-regression | fail | 正样本 CER 从 `0.741628` 变为 `0.742254` |
| RR non-regression | pass | 负样本 RR 持平 |
| runtime overhead | fail | warm 对照下总耗时增加约 `7.51%`，且无指标收益 |
| significance | fail | CER/RR 都无显著正向证据 |
| default promotion | fail | 不应替换 `v5_post_block` |

## 7. 结论

`v15_conditional_denoise_online` 完成了工程接线和固定验证，但 locked stress gate 未通过。当前应保持 research-only，不继续推进为默认提交候选。

后续若继续研究前端降噪，应改为更窄的灰区策略或离线特征归因，而不是把 post-block 后的样本直接二次降噪重跑。
