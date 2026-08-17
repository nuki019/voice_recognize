# XH-202615 V25a 强中文 ASR Shadow Test 执行协议

> 协议日期：2026-08-09（Asia/Shanghai）
> 当前状态：`PROTOCOL_FROZEN_AND_EXECUTED`
> 触发结论：`STOP_PVAD_AND_PIVOT_V25A`
> 默认提交：保持 `run_final.ps1 -Profile v5_post_block`

## 1. 文档目的

V25a 用一次独立、盲输入、只读的 ASR shadow test，回答一个问题：**在不改变当前拒识决策的情况下，SenseVoiceSmall 的识别上限是否已经成为主要瓶颈，是否存在值得进入后续 V26/V27 研发的更强中文 ASR。**

本协议只负责冻结实验边界、候选、数据隔离、评估口径、性能记录和 Go/No-Go。它不是提交策略，也不把 shadow 结果直接接入比赛脚本。

## 1.1 执行完成状态

本协议已按冻结边界执行完毕。SenseVoiceSmall 与 Paraformer-large 各完成一次 1838 条 command-only raw pass，raw schema 校验通过；独立评估器随后才读取 evaluation key 和 V5 错误 CSV。最终门禁结论为：

```text
NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE
```

本轮没有修改 `src/infer.py`、`run_final.ps1`、`v5_post_block` 或正式提交 JSON。完整结果、逐条错误 CSV、共同错误和试听清单见 `docs/v25a_asr_shadow_test_final_report_2026-08-09.md` 与 `outputs/v25a/`。

本轮明确不做以下事情：

- 不修改 `src/infer.py`、`run_final.ps1`、`v5_post_block` 阈值或正式提交 JSON。
- 不训练 ASR，不用 Dataset A 标签微调、伪标注、调参或构造词典。
- 不把强 ASR 的结果直接作为拒识放行依据。
- 不运行普通 SepFormer/TSE，不在 V25a 中做波形增强、降噪或目标人提取。
- 不把 A 集结果写成隐藏 B 集成绩；A 集只用于研发 ceiling 判断。

## 2. 当前证据与决策边界

V25b Phase 2 v0.2 已完成 external train/dev 训练和 successor 单次验证，但两个 seed 均未通过硬门禁。因此当前冻结结论是：

```text
STOP_PVAD_AND_PIVOT_V25A
```

权威证据：

- `D:\XH-202615_V25b_external_data\phase2_v02\phase2_final_report.json`
- `D:\XH-202615_V25b_external_data\phase2_v02\phase2_training_summary.json`
- [V25b Phase 2 最终评估](v25b_phase2_v02_final_evaluation_2026-08-09.md)
- [V25b Phase 2 执行状态](v25b_phase2_v02_execution_status_2026-08-09.md)

V25b 的失败只说明当前 pVAD 不能进入在线链路，不说明强 ASR 无效；V25a 必须先独立测量 ASR ceiling，再决定是否进入目标条件 ASR 或灰区救援。

## 3. 候选矩阵

总候选数最多为 3 个，首轮候选固定如下：

| candidate | 角色 | 运行范围 | 进入条件 |
| --- | --- | --- | --- |
| `SenseVoiceSmall` | 当前基线 | Dataset A 全部 1838 条 command audio | 本地 FunASR/ModelScope 缓存可用 |
| `Paraformer-large` | 中文强 ASR 对照 | Dataset A 全部 1838 条 command audio | 本地 checkpoint、输入输出协议和许可证核验通过 |
| `candidate_3` | 可选第三候选 | Dataset A 全部 1838 条 command audio | 仅允许一个许可证清晰、可离线部署的模型 |

第三候选优先选择许可证清晰的中文 ASR；`Whisper large-v3/turbo` 只作为跨架构对照候选，不能因为下载方便就替换前两者，也不能超过总候选数 3。任何在线 API、未核验 checkpoint 或许可证不清晰的模型不计入正式证据。

每个候选在 A 集质量评估中只进行一次完整推理。候选的精确 model id、版本、权重路径、许可证 URL、权重 SHA256、FunASR/Transformers 版本和 device 必须写入 `candidate_manifest.json`；未完成这些记录前，不得启动全量推理。

## 4. 数据与盲输入隔离

### 4.1 数据规模

当前 A 集输入规模固定为：

| 来源 | 数量 | 用途 |
| --- | ---: | --- |
| `datasetA/pos.jsonl` | 1364 | 独立评估正样本 CER |
| `datasetA/neg_new.jsonl` | 474 | 独立评估负样本 RR |
| 合计 | 1838 | V25a 每个候选一次完整推理 |

`pos/neg`、`识别文本`、`唤醒文本` 和已有错误 CSV 只能由独立评估器读取。它们不能出现在 ASR raw manifest、音频中性路径、模型推理参数或候选选择逻辑中。

### 4.2 中性化 manifest

盲输入目录建议固定为：

```text
work/v25a_blind/
  command_audio/row_00000000.wav
  command_audio/row_00000001.wav
  ...
  raw_manifest.jsonl
  evaluation_key.jsonl       # 评估器专用，不传给 ASR
```

`raw_manifest.jsonl` 每行只允许包含：

```text
row_id
audio_path
audio_sha256
duration_s
```

其中 `audio_path` 只能指向 `row_XXXXXXXX.wav` 形式的中性路径。不得出现 `pos`、`neg`、`label`、`CER`、`ref_chars`、人工修正文或完整标签词典。`evaluation_key.jsonl` 单独保存原始 id、标签、参考文本、正负类别、冻结 baseline 决策和试听路径，权限和路径均与 raw manifest 分离。

V25a 不识别唤醒音频。唤醒音频只在后续目标说话人方案中作为 enrollment；本轮对每行的**待识别 command audio** 做 raw ASR，符合 FAQ“统计待识别音频结果”的口径。

### 4.3 一次性和哈希收据

盲测构造完成后必须生成并保存：

- 中性音频文件数量、总字节数和逐文件 SHA256；
- `raw_manifest.jsonl` SHA256；
- `evaluation_key.jsonl` SHA256；
- 随机种子、行序列化规则和来源映射摘要；
- 每个候选的 raw 输出 SHA256；
- 最终 `v25a_shadow_receipt.json`。

推理进程只读取中性音频和 raw manifest。评估器完成后才允许打开 evaluation key；任何推理日志、异常栈或输出文件包含标签字段，均判为泄漏并作废本轮。

## 5. 固定数据流

```text
Dataset A 原始 jsonl
    -> 中性 command audio 物化与 SHA256
    -> blind raw_manifest
    -> candidate manifest/license audit
    -> SenseVoiceSmall / Paraformer-large / optional candidate_3
       （每候选一次完整 1838 条推理）
    -> raw ASR JSONL + SHA256 receipt
    -> 独立 evaluator 关联 evaluation_key
    -> CER/RR、逐条错误、共错、显著性和资源报告
    -> Top 50 试听清单
    -> 唯一 V25a 门禁结论
```

raw ASR 输出不得带 `label`、`cer`、`ref_chars`、`accepted/rejected`、人工修正文本等评估字段。建议每个候选单独输出一个 raw 文件，行内只保留：

```text
row_id
text
status
asr_latency_ms
audio_duration_s
error_type
```

`candidate_id`、模型版本和运行环境放在文件级 receipt 或报告中，避免不同候选的 raw 行被错误混合。

## 6. 独立评估口径

评估器使用项目既有 CER/RR 实现，并读取冻结的 V5 错误 CSV：

- 正样本 baseline `rejected=True`：312 条 `hard_rejected_pos`；
- 正样本 baseline `rejected=False`：1052 条 `accepted_pos`；
- 负样本：474 条 `neg_new`。

必须同时报告以下结果：

1. 全体 1364 条正样本 CER、错误字符数和 exact match 数量。
2. `accepted_pos_1052` CER、错误字符数和 exact match 数量。
3. `hard_rejected_pos_312` CER、错误字符数和 exact match 数量。
4. 474 条负样本的输出数、误接受数和 RR。
5. 每条正样本相对 SenseVoice 的 `delta_errors`。
6. `helped_characters`、`harmed_characters`、候选替换/分歧数量。
7. 多模型共同错误、SenseVoice 独有错误、强 ASR 独有错误。
8. 按 baseline 决策、音频时长、speaker/segment evidence、SNR/重叠 stress 桶的分组结果。

V25a 只比较 raw ASR 的识别能力，不改变 V5 的 accept/reject 决策。因此 hard-rejected 样本的改善只能作为后续 rescue ceiling 证据，不能直接把这些文本写入正式提交。

### 6.1 显著性

候选与 SenseVoice 的正样本差异使用 paired cluster bootstrap，至少 1000 次，单侧 `p < 0.05` 才能称为有显著改善，并同时报告 95% CI。重采样单位必须是预先冻结的 wake/speaker cluster；如果现有 A 集无法提供可验证的 speaker cluster，必须明确标记 cluster bootstrap 不可用，不得用逐行 bootstrap 冒充该门禁。

负样本 RR 差异另报 exact McNemar 或等价的 paired 检验；不能只用平均 RR 判断候选是否安全。

## 7. 性能与许可证审计

质量推理按 batch=1 记录：

- 首条冷启动耗时；
- 暖启动单条 latency 的 P50/P95；
- 总耗时、平均耗时、RTF；
- ASR 调用次数和异常/回退次数；
- CUDA peak allocated/reserved；
- 进程 RSS 峰值；
- 模型参数量、权重大小和加载时间。

完整 A 质量 pass 不得为了测冷/暖启动而重复运行。冷/暖启动和 P50/P95 可在候选 manifest 锁定后，使用不带标签的预声明小样本性能 probe 记录；若只能从全量一次 pass 取得统计，必须如实标注“单次全量 pass 统计”。

每个候选的许可证记录至少包含：模型卡 URL、代码许可证、权重许可证、商业/竞赛使用限制、离线加载方式、权重 SHA256 和本地缓存路径。许可证不清晰时，候选只能作为未采用的研究线，不能进入正式推荐。

## 8. V25a 门禁与唯一结论

### 8.1 主门禁：已接受正样本 ASR ceiling

主门禁同时满足以下条件：

```text
accepted_pos CER <= 0.1987
相对 SenseVoice 净减少错误字符 >= 210
paired speaker-cluster bootstrap p < 0.05
harmed_characters <= helped_characters * 0.20
```

主门禁全部通过时，输出：

```text
GO_TO_V27B_ACCEPTED_ASR_SHADOW
```

这只允许进入下一阶段的双 ASR/已接受样本 shadow，不代表已经接入默认提交。

### 8.2 辅助门禁：hard-rejected ASR ceiling

辅助门禁为：

```text
hard_rejected_pos CER <= 0.50
相对 SenseVoice 的错误字符下降 >= 25%
```

仅辅助门禁通过时，输出：

```text
HARD_REJECT_ASR_CEILING_ONLY
```

该结论只能说明强 ASR 对当前误拒样本有潜在救援价值，不能改变 V5 拒识结果，也不能跳过后续目标说话人存在性和负样本安全验证。

### 8.3 失败结论

主门禁和辅助门禁均失败时，输出：

```text
NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE
```

此时不继续扩展第三个 ASR，不围绕 A 集 badcase 调阈值；下一步只允许依据失败归因审查 enrollment-conditioned TSE/PSE 是否值得进入独立预研。

## 9. 错误记录与人工试听

每次候选评估都必须生成逐条错误 CSV，不能只保存汇总指标。建议字段如下：

```text
row_id
candidate_id
baseline_decision
baseline_text
candidate_text
reference_text
baseline_errors
candidate_errors
delta_errors
helped_characters
harmed_characters
model_agreement
error_category
audio_path_for_listening
```

其中该 CSV 属于评估后本地文件，不得回写 raw ASR manifest 或提交 JSON。`error_category` 只用于人工归因，例如：

- 所有模型共同错；
- SenseVoice 错、候选改善；
- 候选伤害；
- baseline hard reject 但强 ASR 可能可读；
- 负样本误接受；
- 模型异常或空输出。

必须生成一个 Top 50 试听清单，优先级依次为：多模型共错、候选与基线分歧、帮助/伤害字符数大、负样本误接受、hard reject 中候选明显可读。试听清单只提供给人工分析，不允许把试听判断直接转成规则或阈值并回测同一 A 集。

## 10. 实现接口与固定顺序

当前仓库尚无 V25a 实现文件。后续新增脚本建议为：

```text
src/v25a_asr_shadow.py
src/v25a_asr_shadow_evaluate.py
configs/v25a_asr_candidates.json
outputs/v25a/
work/v25a_blind/
```

实现顺序固定为：

1. 检查 FunASR/ModelScope 缓存、CUDA、模型版本和许可证；缺失时先停止，不用在线 API 替代。
2. 从 A 集构造中性 command-only blind manifest，验证 1364+474=1838，写入 hash receipt。
3. 只接收 blind manifest 的 raw ASR runner；禁止 import 评估器、读取 evaluation key 或访问 `src.infer` 的标签路径。
4. 先完成 SenseVoiceSmall 和 Paraformer-large 的全量一次 pass，再决定是否添加第三候选。
5. 封存 raw JSONL 和 SHA256 后，才运行独立 evaluator 读取 evaluation key 与冻结 baseline CSV。
6. 生成逐条错误、共错、Top 50试听、统计检验、性能报告和许可证报告。
7. 只输出一个 V25a 门禁结论，并把结果写入新的报告，不修改默认提交链路。

建议的接口形状如下，实际命令需在脚本实现后以 `--help` 为准：

```powershell
python -m src.v25a_asr_shadow prepare-blind `
  --pos-jsonl datasetA\pos.jsonl `
  --neg-jsonl datasetA\neg_new.jsonl `
  --output-root work\v25a_blind `
  --seed 20260809

python -m src.v25a_asr_shadow run `
  --manifest work\v25a_blind\raw_manifest.jsonl `
  --candidate-config configs\v25a_asr_candidates.json `
  --output-root outputs\v25a\raw

python -m src.v25a_asr_shadow_evaluate `
  --raw-root outputs\v25a\raw `
  --evaluation-key work\v25a_blind\evaluation_key.jsonl `
  --baseline-pos-csv outputs\pos_v5_post_block_online_full_errors.csv `
  --baseline-neg-csv outputs\neg_v5_post_block_online_full_errors.csv `
  --output-root outputs\v25a\evaluation
```

上述命令在实现完成前只是冻结的 CLI 契约，不表示当前文件已经可以直接运行。

## 11. 验收清单

### 工程与隔离

- [ ] `python -m compileall -q src tests` 通过。
- [ ] 盲 manifest 仅含 1838 条中性 command audio，路径无 `pos/neg` 语义。
- [ ] raw 推理过程无法访问 evaluation key、标签、CER、ref_chars 和错误 CSV。
- [ ] 每个候选只完成一次全量质量 pass。
- [ ] raw output schema 和 SHA256 receipt 通过检查。
- [ ] `src/infer.py`、`run_final.ps1`、默认 `v5_post_block` 和提交 JSON 未修改。

### 结果与报告

- [x] 全体正样本、accepted、hard-rejected、负样本指标齐全。
- [x] 每条 `delta_errors`、helped/harmed、模型共错和异常清单齐全。
- [x] Top 50 试听清单已生成。
- [x] accepted/hard-rejected 的 paired cluster bootstrap 和 95% CI 已生成；由于 raw ASR 未执行拒识决策，正式 RR paired test 标记为 N/A，并单独记录 `raw_empty_rr`。
- [x] latency、RTF、CUDA peak、RSS、参数量和许可证报告齐全。
- [x] 只输出一个 V25a 门禁结论。

## 12. 与后续版本的关系

V25a 的结果只决定“是否值得继续做强 ASR/目标条件 ASR”，不直接决定比赛提交 profile：

```text
V25a 主门禁通过
    -> V27b accepted-ASR shadow

V25a 仅 hard-reject 辅助门禁通过
    -> 保留 ASR rescue ceiling，等待 V25b/目标人证据，不直接放行

V25a 两门禁均失败
    -> 复核 enrollment-conditioned PSE/TSE，仍保持默认 v5_post_block
```

在任何后续候选通过独立门禁、完成负样本安全和性能复核之前，正式提交仍固定为：

```powershell
.\run_final.ps1 -Profile v5_post_block ...
```

## 参考文档

- [future_version_roadmap.md](future_version_roadmap.md)
- [leaderboard_score_optimization_plan_2026-08-08.md](leaderboard_score_optimization_plan_2026-08-08.md)
- [v25b_phase2_v02_final_evaluation_2026-08-09.md](v25b_phase2_v02_final_evaluation_2026-08-09.md)
- [v23_faq_compliance_and_blind_input_audit.md](v23_faq_compliance_and_blind_input_audit.md)
- [README.md](../README.md)
