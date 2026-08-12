# XH-202615 V27a FireRedASR2-AED Successor Test 结果报告

日期：2026-08-10

最终门禁结论：`NO_GO_FIREREDASR2_KEEP_V5`

本轮严格按照 `docs/v27_sota_cer_breakthrough_plan_2026-08-10.md` 第 3 章执行。FireRedASR2-AED 是本轮唯一 successor；没有运行 Qwen3-ASR、GLM-ASR、TSE、降噪或其他 ASR。没有修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON。

## 1. 基线口径

当前工作区的 `outputs/pos_v5_post_block_online_full_errors.csv` 和 `outputs/neg_v5_post_block_online_full_errors.csv` 已被后续开发运行改写，当前正样本 CER 为 `0.396131`，不再作为 V27 基线。

V27 使用已封存的 V25a.2 zero-mismatch replay：

- 冻结基线：`3748/9512 = 0.3940285955`。
- 冻结 RR：`441/474 = 0.9303797468`。
- 接受正样本：`1052` 条；hard reject 正样本：`312` 条。
- frozen replay rows SHA256：`B1474E64F169562B256F5A57A222DB10FDA47A014F4E79126A3B7312A5138D00`。
- frozen replay summary SHA256：`C3ACD2800ADEB73AECB9F345DA4CD8E4E4CC49FD7766D6D82EB1BCA923F8A6E7`。

V25a/V25a.2 的 SenseVoice raw `3903/9512 = 0.4103238015`、Paraformer raw `3806/9512 = 0.4001261564` 均只作为历史冻结证据，不参与本轮 successor 选择或调参。

## 2. 来源与外部预检

FireRedASR2-AED 的官方来源、离线加载和外部 source/runtime 门禁通过；来源证据的原始 receipt 路径缺失，已用明确标注的 supplemental reconciliation 对齐，未伪造原始 receipt：

- 官方代码仓库：`FireRedTeam/FireRedASR2S`。
- 官方代码 revision：`4e7d9aaf4482a47cec1724807026b9b151926eb5`。
- 模型 revision：`4312e58c90c1c2c917429914a43840c2888ba0be`。
- 官方 README 声明 Apache License 2.0；模型目录没有独立 `LICENSE` 文件，许可证结论按官方 README/source evidence 记录。
- 模型文件 manifest SHA256：`14EA0B381447B64605AB905C711B899E0AE8103572DE30E3AEA0900B35D60778`。
- 参数量：`1,152,521,275`。
- 补充来源审计：[v27a_firered_source_audit_reconciliation_2026-08-10.md](v27a_firered_source_audit_reconciliation_2026-08-10.md)；机器可读文件位于 `D:\XH-202615_V27a_source_audit\source_audit_reconciliation.json`，其 SHA256 为 `72BCD12D510D15E95E034ADB559E863F06A0B53AD9F44E4055EF3013CB8B7F7B`。

外部 AISHELL-3 speaker-disjoint 预检固定为 512 条、8 个条件、每条件 64 条，包含低音量、RIR、MUSAN `5/0/-5 dB` 和 `50%/100%` 重叠：

- CER：`0.229474`。
- 空文本：`0`；重复输出：`0`；非法输出：`0`。
- 外部 source/runtime gate：通过。
- 重叠条件存在 37 条长度异常提示，但不影响本轮 source/完整性门禁；该现象已保留在外部逐条记录中。

## 3. Dataset A 一次性 blind shadow

FireRed raw 已在中性 1838 条 manifest 上只推理一次，推理过程未读取标签、evaluation key、V5 CSV、`src.infer` 或后处理配置。

- raw 行数：`1838/1838`，error rows：`0`。
- raw SHA256：`2628E820B2B593C5A69CB2AA2A2C5281BDE7095B6C044201117367699F8688E5`。
- raw positive CER：`0.303511`。
- accepted rows 候选最终 CER：`0.207512`，V5 accepted CER：`0.226828`。
- Full A 候选最终 CER：`0.378890`，比冻结 V5 降低 `144` 个错误字符，绝对下降 `0.015139`。
- helped/harmed：`532/388`，未达到 `helped >= 3 * harmed`。
- 负样本逐条决策差异：`0/474`；候选 RR：`0.9303797468`，与 V5 完全一致。

### 显著性与逐条差异

- 固定 CAM++ cluster assignment：`1003` 个 cluster。
- paired cluster bootstrap：1000 次，seed `20260810`。
- CER delta 95% CI：`[-0.039275, -0.000395]`。
- `p_candidate_not_better = 0.025`，显著性门禁通过。
- 全量逐条比较：`outputs/v27a_firered_evaluation/v27a_firered_vs_v5_rows.csv`。
- 分歧与试听清单：`outputs/v27a_firered_evaluation/v27a_firered_listen.csv`。
- 负样本逐条决策表：`outputs/v27a_firered_evaluation/v27a_firered_negative_decisions.csv`。

### 输出安全性

在 V5 accepted 的 1052 条中发现 16 条异常输出 union：

- 空输出：13 条。
- 重复输出：1 条。
- 长度异常：10 条。
- 非法字符：0 条。

因此输出安全门禁未通过。对应 row ID 已写入评估 summary 的 `candidate.output_sanity.sample_ids`，逐条文本和参考文本保存在 rows CSV。

## 4. 运行资源

| 指标 | FireRedASR2-AED | V5 报告口径 |
|---|---:|---:|
| 总推理时间 | `750.985463 s` | `546.975911 s` |
| 相对时间 | `1.372977x` | 基准 |
| RTF | `0.141` | 见 V5 runtime |
| P50/P95 单条延迟 | `0.370333/0.731900 s` | 见 V5 runtime |
| CUDA peak allocated | `2283.668 MB` | `1000.207 MB` |
| CUDA peak reserved | `2506.000 MB` | `1066.000 MB` |
| RSS peak | `9027.254 MB` | V5 未记录 RSS |
| 模型加载时间 | `6.332972 s` | 不适用 |

batch=1 总耗时增加超过 20%，效率门禁未通过。

## 5. 门禁汇总

| 门禁 | 结果 |
|---|---|
| 外部来源与预检 | 通过 |
| Full A CER 绝对下降 >= 0.015 | 通过 |
| helped >= 3 * harmed | **失败**，`532 < 1164` |
| paired cluster bootstrap | 通过，`p=0.025` |
| 负样本逐条 RR 一致 | 通过，`0/474` 差异 |
| accepted 输出安全性 | **失败**，16 条异常 union |
| batch=1 总耗时 <= V5 的 1.20x | **失败**，`1.373x` |

任一门禁失败即按协议输出：

```text
NO_GO_FIREREDASR2_KEEP_V5
```

## 6. 封存产物

- [V27a completion receipt](../outputs/v27a_firered_evaluation/v27a_firered_completion_receipt.json)
- [experiment matrix](../outputs/v27a_firered_evaluation/experiment_matrix.csv)
- [完整逐条结果](../outputs/v27a_firered_evaluation/v27a_firered_vs_v5_rows.csv)
- [逐条分歧/试听清单](../outputs/v27a_firered_evaluation/v27a_firered_listen.csv)
- [负样本决策一致性](../outputs/v27a_firered_evaluation/v27a_firered_negative_decisions.csv)
- [FireRed raw receipt](../outputs/v27a_firered_shadow/receipt.json)
- [FireRed runtime](../outputs/v27a_firered_shadow/runtime.json)
- [FireRed model info](../outputs/v27a_firered_shadow/model_info.json)

项目 Git commit：`52ea9c09a8a2924bdff81712427bf01df4642a9b`；工作区当时为 dirty，已在 experiment matrix 和 receipt 中记录。

本轮结论是保留 V5 默认提交策略，不把 FireRedASR2-AED 接入正式提交链路；不继续增加通用 ASR 候选。
