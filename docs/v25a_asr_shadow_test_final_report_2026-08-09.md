# XH-202615 V25a ASR Shadow 测试最终报告

> 日期：2026-08-09（Asia/Shanghai）
> 最终门禁：`NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE`
> 默认提交：保持 `run_final.ps1 -Profile v5_post_block`

## 1. 结论摘要

V25a 用一次 command-only、盲输入、只读的 Full A shadow pass，比较了
`SenseVoiceSmall` 和 `Paraformer-large` 的 raw ASR 上限。两种模型均完成
1838/1838 条推理，0 异常，raw schema 和标签隔离检查通过。

Paraformer-large 在当前 V5 accepted 正样本上有统计意义的 CER 改善，但改善幅度和
门禁要求不够，同时对 hard-rejected 正样本变差，并且负样本几乎全部产生非空文本。
因此它不能进入默认提交，也不能据此放宽 V5 拒识规则。SenseVoiceSmall 与当前
baseline raw ASR 完全一致。

本轮唯一允许的工程结论是：保留 V25a 逐条错误和试听证据，默认提交继续使用
`v5_post_block`；后续若继续研发，优先复核 enrollment-conditioned TSE/PSE 是否能
真正解决重叠语音中的目标说话人提取问题，但不能在本轮直接接入。

## 2. V25b 终止证据

V25b Phase 2 v0.2 已完成四个 variant/seed 的训练和 successor 单次验证。v0.2 两个
seed 均未通过硬门禁，终止结论为 `STOP_PVAD_AND_PIVOT_V25A`。这表示当前 pVAD
conditioned speaker 路线没有足够的身份选择证据，不表示 ASR shadow 结果已经接入提交。

完整哈希封存在
`outputs/v25a/v25b_stop_evidence_receipt.json`，其中包括四个 checkpoint、训练冻结
receipt、successor recipe receipt 和最终报告的 SHA256。

| v0.2 seed | AUROC | FPR | recall@1% FPR | SIR <= 0 dB recall | target-only recall | correct-wrong gap | 门禁 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 20260808 | 0.935530 | 0.011719 | 0.207031 | 0.449102 | 0.343750 | 0.001257 | FAIL |
| 20260809 | 0.910145 | 0.011719 | 0.058594 | 0.089820 | 0.500000 | 0.000886 | FAIL |

关键门禁分别要求 AUROC >= 0.95、FPR <= 1%、recall@1% FPR >= 0.70、SIR recall
>= 0.50、target-only recall >= 0.95、correct-wrong gap >= 0.02。当前结果不能支持
继续叠加 pVAD 或修改默认提交链路。

## 3. 数据和隔离

| 项目 | 数量/状态 |
| --- | --- |
| 正样本 | 1364 |
| 负样本 | 474 |
| command-only blind rows | 1838 |
| 音频 SHA256 唯一数 | 1838 |
| raw ASR pass | 每个候选一次，1838/1838 |
| raw schema 泄漏 | 0 |
| 推理阶段读取 evaluation key | 否 |
| 推理阶段读取标签、CER、人工修正文、A 词典 | 否 |
| 唤醒音频是否送 ASR | 否；只作为后续 speaker 研究的 enrollment 证据 |

盲测 manifest 和评估 key 分离保存：

- `work/v25a_blind/raw_manifest.jsonl`：`B7370F1325B594BCD0474A6810272B4D09435E44FFC7727AD673360BAA2A2F74`
- `work/v25a_blind/evaluation_key.jsonl`：`94005E82F1B65017ED6E2913A22C382B618A84660049FECF124B7DEFB2B06ED9`
- `work/v25a_blind/blind_receipt.json`：`5421657794CD140AC014389CC47AEEAEA70AA21009A69EDE91432FEB52BD8DAF`

评估器只在 raw pass 封存后读取 evaluation key 和 V5 错误 CSV。raw JSONL 保留模型
输出和运行字段，不包含 `label`、`cer`、`ref_chars`、`reference_text`、`pos/neg`
等本地评估字段。

## 4. 质量结果

### 4.1 总体和分组指标

这里的 `accepted` 和 `hard-rejected` 是冻结的 V5 baseline 分组，只用于回答 ASR
rescue ceiling 问题；V25a 没有重新执行拒识决策。

| 候选 | accepted CER | hard-rejected CER | Full A 正样本 CER | raw empty RR* | accepted 错误数 | 净减少错误 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SenseVoiceSmall | 0.337626 | 0.673797 | 0.410324 | 0.004219 | 2517 | 0 |
| Paraformer-large | 0.316298 | 0.703938 | 0.400126 | 0.000000 | 2358 | 159 |

Paraformer 的 accepted 组错误从 `2517` 降到 `2358`，但 hard-rejected 组错误从
`1386` 增至 `1448`；Full A 正样本错误从 `3903` 降到 `3806`，总体净减少仅 `97`。
accepted 组有 `633` 个 helped characters 和 `474` 个 harmed characters，harmed/helped
比例约为 `0.75`，高于门禁允许的 `0.20`。

SenseVoiceSmall 的 accepted、hard-rejected、Full A 文本与冻结 V5 raw baseline 完全
一致，负样本只有 2 条 raw 空文本。

`raw empty RR` 仅表示 raw ASR 输出为空的比例。由于 V25a 没有执行 V5 的
accept/reject 决策，表中的该字段不是正式比赛 RR，不能用于替代提交评测结果。

### 4.2 错误字符和 exact match 明细

下表中的 baseline 是冻结的 SenseVoice/V5 raw 对照，candidate 是对应候选 raw ASR。

| 候选 | 分组 | 样本数 | baseline 错误字符 | candidate 错误字符 | baseline exact match | candidate exact match |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SenseVoiceSmall | accepted | 1052 | 2517 | 2517 | 419 | 419 |
| SenseVoiceSmall | hard-rejected | 312 | 1386 | 1386 | 67 | 67 |
| SenseVoiceSmall | Full A 正样本 | 1364 | 3903 | 3903 | 486 | 486 |
| Paraformer-large | accepted | 1052 | 2517 | 2358 | 419 | 521 |
| Paraformer-large | hard-rejected | 312 | 1386 | 1448 | 67 | 89 |
| Paraformer-large | Full A 正样本 | 1364 | 3903 | 3806 | 486 | 610 |

### 4.3 显著性和门禁

Paraformer accepted 组 paired cluster bootstrap：

- 1000 次重采样，`p_candidate_not_better = 0.008`；
- candidate CER - baseline CER 的 95% CI：`[-0.03726459, -0.00509291]`；
- 这说明 accepted 子集上的改善具有统计信号，但没有满足 V25a 的质量安全门禁。

Paraformer hard-rejected 组：

- `p_candidate_not_better = 0.959`；
- CER 差值 95% CI：`[-0.00382226, 0.06615162]`；
- 错误字符增加 `62`，不支持直接 rescue 当前拒识样本。

V25a 主门禁为 accepted CER <= `0.1987`、净减少错误 >= `210`、paired bootstrap
`p < 0.05`、harmed <= helped * `0.20`。Paraformer 只通过了 bootstrap 这一项；
SenseVoiceSmall 没有产生新的改善。

### 4.4 cluster bootstrap 的统计限制

CAM++ 唤醒 embedding 以 cosine threshold `0.70` 构建 connected components，共
`1773` 个 cluster，其中 `1737` 个是 singleton。accepted bootstrap 实际使用
`1003` 个 cluster，hard-rejected bootstrap 使用 `312` 个 cluster。

因此 cluster bootstrap 可以作为比逐条重采样更保守的辅助证据，但当前 A 集可用于
重复说话人聚类的有效样本很少，不能把 `p=0.008` 解释为跨说话人稳定泛化，也不能
替代独立 speaker split 验证。

## 5. 性能和模型审计

两候选均为 batch size 1、单次全量 raw pass。性能数据来自各自 raw receipt，不能和
默认 V5 提交链路的 runtime 直接混为一谈。

| 候选 | 总推理时间 | RTF | P50/P95 (ms) | CUDA allocated/reserved (MB) | RSS peak (MB) | 参数量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SenseVoiceSmall | 197.807224 s | 0.03713903 | 56.519 / 486.723 | 952.527 / 1026.000 | 2461.684 | 233,999,167 |
| Paraformer-large | 701.999980 s | 0.13180306 | 115.606 / 953.753 | 1021.057 / 1042.000 | 1915.973 | 247,339,018 |

两个模型的本地权重和许可证均已记录为 Apache License 2.0。Paraformer 虽有
accepted CER 改善，但全量 raw 推理约为 SenseVoice 的 3.55 倍，且负样本 raw 输出
没有空结果；在当前门禁下没有质量或效率理由替换默认模型。

## 6. 逐条错误和试听清单

评估器已经按每条样本记录结果，便于人工试听归因：

- `outputs/v25a/evaluation/sensevoice_small_pos_errors.csv`
- `outputs/v25a/evaluation/sensevoice_small_neg_errors.csv`
- `outputs/v25a/evaluation/paraformer_large_pos_errors.csv`
- `outputs/v25a/evaluation/paraformer_large_neg_errors.csv`
- `outputs/v25a/evaluation/model_agreement.csv`
- `outputs/v25a/evaluation/all_models_common_errors.csv`
- `outputs/v25a/evaluation/top50_listening.csv`

其中：

- `all_models_common_errors.csv` 是不同 ASR 都失败的正样本优先集合；
- `model_agreement.csv` 保留每条样本的模型文本、错误数和 baseline 对照；
- `top50_listening.csv` 按共同错误、候选与 baseline 差异、负样本误接受和 hard-reject
  rescue 价值排序，包含 command/wake 原始音频路径；
- 这些 CSV 只用于试听和后续归因，不回写任何阈值、规则或正式提交 JSON。

## 7. 默认提交边界

V25a/V25b 均没有达到改变默认链路的条件。当前固定边界如下：

```text
正式提交：run_final.ps1 -Profile v5_post_block
V25a：research-only ASR shadow / rescue ceiling
V25b：STOP_PVAD_AND_PIVOT_V25A，research-only
TSE/PSE：仅保留为后续灰区预研，不在本轮接入
```

没有真实 B 集的本地成绩，因此不能声称任何候选已在官方 B 集验证。A 集结果只用于
研发和风险判断；最终提交仍必须按赛题脚本输出格式生成 JSON，并由正式校验链路检查。

## 8. 证据索引

| 证据 | 路径 |
| --- | --- |
| V25a 最终 receipt | `outputs/v25a/v25a_shadow_receipt.json` |
| V25b 终止证据 receipt | `outputs/v25a/v25b_stop_evidence_receipt.json` |
| V25a 自动评估报告 | `outputs/v25a/evaluation/v25a_evaluation_report.md` |
| V25a 汇总 JSON | `outputs/v25a/evaluation/v25a_evaluation_summary.json` |
| V25a 门禁 JSON | `outputs/v25a/evaluation/v25a_gate.json` |
| V25a 执行协议 | `docs/v25a_asr_shadow_test_protocol_2026-08-09.md` |
| V25b 最终评估 | `docs/v25b_phase2_v02_final_evaluation_2026-08-09.md` |

## 9. 后续建议

1. 当前比赛提交保持封板，不把 Paraformer 或 V25b pVAD 接入 `run_final.ps1`。
2. 先人工试听 `all_models_common_errors.csv` 和 `top50_listening.csv`，把共错样本按
   目标人缺失、噪声/音乐、方言发音、命令本身不可辨识、长闲聊误入等原因归档。
3. 只有当试听确认主要瓶颈是重叠语音中的目标人被干扰覆盖时，才建立独立灰区协议，
   评估 enrollment-conditioned TSE/PSE；仍需同时验证正样本 CER、负样本正式 RR、
   运行时间和显存，不能只看 raw ASR CER。
