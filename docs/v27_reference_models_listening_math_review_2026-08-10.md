# XH-202615 受限模型参考、50 条试听设计与数学方法评审

> 日期：2026-08-10  
> 当前默认提交：`run_final.ps1 -Profile v5_post_block`  
> 当前 A 集基线：CER `3748/9512 = 0.394028595`，RR `441/474 = 0.930379747`  
> 本文用途：为下一轮机制选择提供证据，不修改已有模型、推理链路或历史 receipt。

## 1. 核心结论

1. `outputs/v25a/evaluation/top50_listening.csv` 值得保留，但**不适合作为唯一的 50 条试听清单**。它的 50 条全部是负样本，其中 49 条已经被 V5 正确拒识，不能回答当前最关键的“312 条正样本为什么被误拒”。
2. 下一轮 50 条应采用机制分层抽样，而不是按单一 priority 全局排序。至少一半配额必须来自 V5 误拒正样本。
3. API-only、权重许可不清或不能断网部署的模型不能进入提交链路，但其文档中“上下文偏置、N-best/置信度、说话人分段、条件路由”等设计可以转化为本地算法。
4. 项目已经做过 L2 Logistic、5:1 代价学习、Expected-Utility Router、声学特征融合、Pareto、Bootstrap/McNemar。下一步不应简单重复这些方法。
5. 当前最值得补充的数学工具是：
   - AS-Norm/PLDA 说话人似然比；
   - HMM/Viterbi 目标说话人活动平滑；
   - Neyman-Pearson 约束下的字符收益最大化；
   - 字符级 MBR/ROVER 多假设共识；
   - Conformal 风险控制；
   - 带推理成本的预算级联；
   - 分组 DRO/CVaR 和极值理论 impostor-tail 校准。

## 2. 对现有 `top50_listening.csv` 的审计

文件：`outputs/v25a/evaluation/top50_listening.csv`

### 2.1 实际构成

| 项目 | 审计结果 |
| --- | ---: |
| 总行数 | `50` |
| 正样本 | `0` |
| 负样本 | `50` |
| `negative_false_accept` | `50` |
| V5 已拒识 | `49` |
| V5 未拒识 | `1` |
| 唯一 command 音频 | `50` |

这里的 `negative_false_accept` 表示候选 ASR 对负样本产生了非空 raw transcript，不等价于最终 V5 放行。V5 已经拒识其中 49 条，所以该文件主要反映“负样本中最长、最容易被 ASR 转成文本的语音”，而不是当前最终系统的 Top 50 错误。

### 2.2 形成偏置的原因

`src/v25a_asr_shadow_evaluate.py` 中的排序逻辑为：

```text
negative_false_accept       base priority = 1200
hard_reject_candidate       base priority = 1100
all_models_common_error     base priority = 1000
candidate_harmed            base priority = 900
candidate_helped            base priority = 800

final priority = base priority + 10 * max(|error delta|)
```

负样本的 raw ASR 输出越长，候选错误数越大，排序分越高。由于负样本基础优先级最高，最终 Top 50 被长负样本完全占满。这不是文件损坏，但与“定位 CER 突破口”的目标不匹配。

### 2.3 是否值得阅读

结论是：**值得，但只能作为 RR 专项 casebook。**

建议用途：

- 从中选 5 条左右，观察广播、电视、长闲聊、设备提示音和疑似标签噪声。
- 检查 V5 为什么能正确拦截这些“ASR 文本很像正常句子”的负样本。
- 验证后续 FireRedASR2、MBR 或上下文偏置不会把这些样本错误救回。

不建议用途：

- 不要完整试听这 50 条后直接决定下一步 CER 路线。
- 不要根据其中反复出现的固定播报文本编写 A 专用字符串规则。
- 不要把 `split`、ID、路径类别或人工试听标签写入推理特征。

## 3. 推荐的 50 条分层试听清单

试听目标不是“多听一些错误”，而是回答以下三个互斥问题：

1. 目标语音本来清楚，只是 speaker decision 错了？
2. 目标语音存在，但 ASR 因方言、低音量、噪声或断句识别失败？
3. 目标语音被其他说话人覆盖，需要分离、TSE 或目标说话人 ASR？

### 3.1 固定配额

| 桶 | 数量 | 来源与筛选 | 要回答的问题 |
| --- | ---: | --- | --- |
| A. 误拒但 raw ASR 可救 | 15 | `run_final_v5_full_pos_errors.csv` 中 `rejected=True`，再按候选可净减少字符排序 | 是否应先做 AS-Norm/PLDA 或保守 rescue |
| B. 误拒且多 ASR 共错 | 10 | `all_models_common_errors.csv` 中 `baseline_rejected=True`，按声学风险分层 | 是否属于重叠、低 SNR、目标覆盖或不可辨识 |
| C. 已接受但 ASR 仍错 | 10 | `all_models_common_errors.csv` 中 `baseline_rejected=False`；共同错误与模型分歧各 5 条 | 是否值得换 FireRedASR2、做 MBR 或上下文偏置 |
| D. RR 保护样本 | 10 | 当前 V5 真正 false accept 5 条，加临界正确拒识 5 条 | 放宽或救援会伤害哪些负样本 |
| E. 盲听对照 | 5 | 易正样本 2、易负样本 2、疑似 bad label 1 | 校准听者尺度，发现确认偏差 |
| 合计 | **50** |  |  |

分桶内还应满足：

- 同一近重复音频/文本簇最多 2 条，避免 50 条被同一种设备播报占满。
- 覆盖不同 wake text、说话人性别、时长、SNR、speech ratio、speaker score 和 segment score。
- 误拒正样本的排序应优先考虑可节省的 `ref_chars`，不能只按样本数排序。
- 至少覆盖 speaker score 的低、灰、高三个区间，特别保留“speaker score 不低却仍被 post-block 拒识”的反例。

### 3.2 推荐数据来源

| 用途 | 文件 |
| --- | --- |
| 当前 V5 的 312 条误拒正样本 | `outputs/run_final_v5_full_pos_errors.csv`，筛选 `rejected=True` |
| 当前 V5 的真实负样本误放 | `outputs/run_final_v5_full_neg_errors.csv`，筛选 `rejected=False` |
| 两个 ASR 都失败的 694 条正样本 | `outputs/v25a/evaluation/all_models_common_errors.csv` |
| Paraformer 明显伤害的 accepted 正样本 | `outputs/v25a2/evaluation/paraformer_rehearsal/v25a2_top50_listening.csv` |
| 声学归因与抽样分层 | `outputs/acoustic_risk_action_candidates.csv` |
| RR 长语音/广播保护样本 | `outputs/v25a/evaluation/top50_listening.csv` |

现有 `all_models_common_errors.csv` 有 694 条正样本，其中 212 条被 V5 拒识、482 条被接受，适合同时覆盖“decision error”和“ASR error”。

### 3.3 盲听顺序

第一遍必须隐藏：

- `split`；
- `reference_text`；
- 模型输出；
- CER、错误数和模型优劣；
- 文件所属 `pos/neg` 路径。

第一遍流程：

1. 先听 wake audio，记录说话人音色和唤醒词可懂度。
2. 再听 command audio，不看标签，手工写下听到的命令或“不可辨识”。
3. 判断 command 中是否存在与 wake 同一说话人。
4. 标注重叠、目标可懂度、背景声类型和主导说话人。
5. 每条最多听 3 次，避免无限重听后把不可辨识样本主观解释出来。

第二遍才揭示 reference、模型文本和系统决策，用于判断错误来自标注、speaker decision、ASR 还是后处理。

### 3.4 建议标注字段

```text
listen_id
wake_intelligible: yes / partial / no
target_present: yes / uncertain / no
wake_command_same_speaker: yes / uncertain / no
overlap: none / partial / full
target_audibility: clear / understandable / weak / masked / absent
dominant_source: target / interferer / music_or_tv / noise / silence
noise_type: stationary / transient / music / broadcast / other_speech / reverb
blind_manual_transcript
label_consistency_after_reveal: correct / approximate / suspicious / wrong
primary_failure: decision / asr / overlap / vad_cut / label_noise / unsalvageable
recommended_mechanism: asnorm_plda / firered_asr / mbr / tse / keep_reject / none
listener_confidence: 1..5
notes
```

如果只有一名听者，应在 24 小时后随机重复 10 条并比较一致性；如果有两名听者，至少 15 条重叠标注，并报告 Cohen's kappa。人工结论只用于选择研究方向，不生成样本 ID 规则。

### 3.5 如何根据 50 条选择下一步

统计时按潜在错误字符加权，而不是只统计条数。为每条误拒正样本使用 `ref_chars`，计算各主因覆盖的删除错误字符比例。

| 试听结果 | 下一步 |
| --- | --- |
| 目标清楚、raw ASR 基本正确，但被拒字符占误拒试听字符 `>=40%` | 优先 AS-Norm/PLDA、质量感知校准和受约束 rescue |
| 无明显重叠，但目标清楚且多 ASR 文本错误占 `>=30%` | 优先 V27a FireRedASR2-AED，再考虑 MBR/context bias |
| partial/full overlap 或干扰人主导占 `>=30%` | 优先 V27b MossFormer2 + CAM++ 选轨或 TS-ASR |
| VAD 截断/停顿造成问题占 `>=20%` | 优先 FireRedVAD shadow 和 HMM/Viterbi 帧平滑 |
| target absent、标签明显可疑或人工也不可懂占 `>=10%` | 先估计标签噪声和可达上限，不用更激进 rescue 追这些样本 |
| RR 保护样本中大量出现疑似同说话人或标注争议 | 单独做标签噪声审计，不把 A 标签争议写进模型 |

这些比例是预注册的路线门槛，不是最终模型验收指标。

## 4. 不应直接使用但值得阅读的模型与服务

### 4.1 API-only / 闭源模型

| 模型或服务 | 为什么不能进入提交 | 可借鉴机制 | 本地可迁移方式 |
| --- | --- | --- | --- |
| ByteDance Seed-ASR | 未提供可离线核验的公开提交权重 | Audio-conditioned LLM，将连续语音表示和上下文共同送入 LLM；分阶段训练 | FireRed/Qwen 的 N-best 或 encoder 表示加外部领域 LM；只用外部智能家居文本 |
| Deepgram Nova-3 | 云 API，不满足断网提交 | Keyterm Prompting、即时词汇适配、置信度 | 对公开领域词做 shallow fusion，而非 A 标签硬替换 |
| ElevenLabs Scribe v2 | 云 API，不满足断网提交 | 最高 1000 keyterms、字级时间戳、speaker diarization、audio tags | 用本地 ASR 时间戳 + CAM++ 目标帧 + 受限词图复现 |
| Azure Speech | 云 API，不满足断网提交 | Phrase List 权重 `0~2`、Custom Speech、diarization、语言检测 | 实现可控强度的 WFST/浅融合，不做无限强制词典替换 |
| AWS Transcribe | 云 API，不满足断网提交 | Custom Vocabulary Table、`DisplayAs` 输出规范化 | 把数字、设备名、品牌名规范化与声学识别分开 |
| AssemblyAI Universal 系列 | 云 API，不满足断网提交 | 说话人数范围约束、utterance 级 diarization | 本赛题用 `1~2` 人先验和 CAM++ 轨道选择；短音频不照搬其长上下文策略 |
| OpenAI transcription API | 云 API，不满足断网提交；本轮官方文档未成功抓取 | 可继续核验 prompt、timestamps、logprobs 等输出能力 | 只借鉴“输出不确定性 + 上下文提示”结构，不上传 A/B 音频 |
| Google Chirp 3 | 托管服务；本轮官方页面未成功抓取 | 后续只核验 adaptation、diarization 和 language routing 文档 | 只借鉴机制，不使用 API 生成 A 伪标签 |
| Doubao/火山 ASR | 闭源服务 | 中文域鲁棒性、热词和上下文能力 | 参考 Seed-ASR/FireRed 的公开机制，不调用闭源服务训练 A selector |

官方/论文资料：

- Seed-ASR：<https://arxiv.org/abs/2407.04675>
- Deepgram Keyterm Prompting：<https://developers.deepgram.com/docs/keyterm>
- ElevenLabs Scribe：<https://elevenlabs.io/docs/overview/capabilities/speech-to-text>
- Azure Phrase List：<https://learn.microsoft.com/en-us/azure/ai-services/speech-service/improve-accuracy-phrase-list>
- AWS Custom Vocabulary：<https://docs.aws.amazon.com/transcribe/latest/dg/custom-vocabulary.html>
- AssemblyAI Diarization：<https://www.assemblyai.com/docs/speech-to-text/speaker-diarization>

### 4.2 论文/代码可见但当前不应提交

| 候选 | 阻塞项 | 可借鉴内容 |
| --- | --- | --- |
| USEF-TSE | checkpoint 为 CC BY-NC 4.0 | correct/wrong enrollment cross-attention、目标缺失训练 |
| DiCoW / SE-DiCoW 默认链路 | diarizer 含 CC BY-NC；Whisper 中文能力和耗时待验证 | 目标帧掩码、encoder cross-attention、直接 TS-ASR |
| ClearerVoice SpEx+ checkpoint | 权重 revision、独立许可和 SHA256 未完成核验 | 多尺度目标语音提取、speaker auxiliary loss |
| WeSep | 无明确 SPDX license，README 尚无可直接使用 pretrained model | 数据模拟、SpEx+/pBSRNN/pDPCCN 训练框架 |
| X-TF-GridNet | 仓库未检测到明确许可证 | 时频域目标人特征融合、强分离上限 |
| SpeakerBeam 系列 | 权重和许可证链不完整 | enrollment adaptation layer、目标人辅助分类 |
| 普通 SepFormer | 输出无序，单独使用不能指定目标人 | 只能与 CAM++ 选轨和 target-absent 门控组成系统 |

### 4.3 明确禁止的 API 使用方式

- 不上传 Dataset A/B 音频到第三方 API 生成伪标签或调参依据。
- 不把 API 输出蒸馏进提交模型，除非服务条款明确允许且训练数据完全为外部数据。
- 不把 API 模型的公开营销 WER/CER 当作本项目性能证据。
- 不在正式推理期间联网。
- 不因某 API 支持 keyterm，就把 A 的 `reference_text` 或完整标签词典变成热词表。

## 5. 从 API 产品可借鉴的共性设计

### 5.1 上下文偏置而不是硬替换

Deepgram、Azure 和 AWS 都把领域词作为“提高概率的上下文”，而不是无条件替换输出。对应本地解码目标可写为：

\[
\hat y = \arg\max_y \left[\log P_{ASR}(y\mid x)
      + \lambda \log P_{domain}(y)
      + \beta C_{coverage}(y)\right]
\]

其中 `lambda` 必须在外部数据上冻结。领域词只能来自公开智能家居语料、赛题明确提供的输入文本或通用词典，不能来自 A 标签。

### 5.2 输出结构化不确定性

值得复现的不是某个 API 文本，而是其输出结构：

- 字/词级 confidence；
- 时间戳；
- language probability；
- speaker segment；
- audio event/tag；
- N-best hypotheses。

这些字段允许本地系统做校准、MBR 和灰区触发，比把所有信息压成单个 transcript 更有价值。

### 5.3 说话人数与目标身份分开

API diarization 通常只回答“谁在什么时候说话”，不回答“哪一个是唤醒人”。本项目应分成：

```text
speaker activity/diarization
    -> 每个轨道/说话人片段
    -> 与 wake enrollment 做 CAM++/PLDA 匹配
    -> 目标轨 ASR
```

这比直接把 diarization speaker 0 当作目标人严谨。

## 6. 当前项目已经使用过的数学方法

| 方法 | 版本/证据 | 结论 |
| --- | --- | --- |
| L2 Logistic + 5 折 OOF | V4 calibrated decision | 曾显著救回部分误拒，但不是当前 CER/RR 瓶颈的完整解法 |
| 分段线性/Stump challenger | V4 | 可产生 Pareto 点，稳定性和泛化有限 |
| `C_FA:C_FR=5:1` 代价学习 | V4 | 已做过，不能把“再加大权重”当作新方案 |
| Expected-Utility post-ASR router | V6 | locked stress 上提高 RR 但明显伤 CER，No-Go |
| F0/HNR/谱特征融合 | V11 | OOF 未超过 V5，不能再做单特征硬阈值 |
| Bootstrap/McNemar/Pareto | V4/V5/V11 | 已形成正确验收框架，应继续保留 |
| enrollment-swap contrastive + top-k LSE | V25b pVAD v0.2 | conditioning gap 仍接近零，No-Go |

因此，新数学方案必须改变“分数建模、时间建模、多假设决策或风险控制”中的至少一项，不能只是换分类器名称。

## 7. 推荐数学方法与公式

### 7.1 比赛分数一致的 Bayes/Neyman-Pearson 决策

暂不计未知的效率换算，客观分为：

\[
S = 0.4\left(1-\frac{E}{N_c}\right)
  + 0.4\left(1-\frac{FA}{N_n}\right)
\]

其中 `N_c=9512` 为正样本参考字符数，`N_n=474` 为负样本数。救回 1 个错误字符的收益为 `0.4/9512`，新增 1 个 false accept 的损失为 `0.4/474`，所以：

\[
\frac{9512}{474}=20.0675
\]

即每新增一个 false accept，至少需要净减少 `20.07` 个错误字符才不降低 CER/RR 合成分。

对于候选样本，若 `q(x)=P(pos|x)`，接受后在正样本上预计能节省 `r(x)` 个字符，则忽略效率时仅当：

\[
q(x)\frac{r(x)}{N_c} > \frac{1-q(x)}{N_n}
\]

才值得救援，即：

\[
q(x)>\frac{N_c}{N_c+r(x)N_n}
\]

这解释了为什么长命令可能有更高 CER 救援价值，但 `r(x)` 必须由外部校准的 ASR confidence、长度和历史条件估计，不能使用 A 的 `ref_chars` 作为推理输入。

推荐实现形式不是无约束分类，而是：

\[
\max_\tau \; E[\text{saved characters}(\tau)]
\quad s.t. \quad FPR(\tau) \le \alpha
\]

这是 Neyman-Pearson 风格的受约束优化。建议外部集先取 `alpha=1%`，A shadow 要求不新增 false accept。

**优先级：P0。**

### 7.2 AS-Norm + PLDA/LLR 说话人评分

当前主要依赖 CAM++ cosine score。说话人验证中更成熟的做法是用外部 cohort 做自适应对称归一化：

\[
s_{asnorm}(e,t)=\frac{1}{2}
\left[
\frac{s(e,t)-\mu_e}{\sigma_e}
+\frac{s(e,t)-\mu_t}{\sigma_t}
\right]
\]

`mu_e/sigma_e` 来自 enrollment 对外部 top-K cohort 的得分，`mu_t/sigma_t` 来自 command 对 cohort 的得分。它可以减少录音条件、音量和说话人难度导致的 score shift。

进一步可训练 PLDA 或轻量 LLR：

\[
LLR(e,t)=\log\frac{p(e,t\mid H_{same})}{p(e,t\mid H_{different})}
\]

训练与 cohort 必须完全来自外部 speaker-disjoint 数据；A 只允许一次冻结 shadow。相比再训练一个 pVAD，这条路线复用现有 CAM++ embedding，成本低得多。

准入门槛：

- 外部 impostor FPR `<=1%`；
- target recall 显著优于 raw cosine；
- correct-wrong enrollment gap 的 bootstrap 95% CI lower `>0`；
- target-only 不退化；
- A shadow 不新增 false accept。

**优先级：P0，建议在重 TSE 前完成。**

### 7.3 HMM/Viterbi 目标说话人活动平滑

对每个时间窗计算 target speaker emission LLR，设隐藏状态：

```text
z_t in {target, non_target}
```

Viterbi 目标为：

\[
\hat z_{1:T}=\arg\max_{z_{1:T}}
\sum_t \log p(s_t\mid z_t)
+\sum_{t>1}\log p(z_t\mid z_{t-1})
\]

状态转移惩罚可以避免 CAM++ 窗口分数因瞬态噪声频繁跳变。它还可输出连续 target mask，供分离选轨、ASR 二次识别或目标覆盖率使用。

必须用 correct/wrong/random/zero enrollment 验证身份因果；若四种 enrollment 的 Viterbi mask 近似一致，则立即 No-Go。

**优先级：P0/P1。**

### 7.4 字符级 MBR / ROVER 多假设共识

当 SenseVoice、FireRedASR2、原音频和增强音频产生多个文本时，不用人工规则选模型，而是在候选集合中做最小 Bayes 风险：

\[
\hat y=\arg\min_{y\in\mathcal H}
\sum_k w_k d_{char}(y,y_k)
\]

其中 `d_char` 是归一化字符编辑距离，`w_k` 由外部集上的模型可靠度和当前 confidence 决定。只允许从已有 hypotheses 中选择，初版不生成新句子，以防 LLM 幻觉。

适用前提：试听发现多个 ASR 具有互补错误，而不是所有模型在同一声学片段上共同失败。

准入门槛：

- accepted 正样本净减少至少 100 个错误字符；
- `helped_characters >= 3*harmed_characters`；
- paired bootstrap `p<0.05`；
- 负样本仍由 V5 speaker decision 控制。

**优先级：P1，依赖 FireRedASR2 shadow。**

### 7.5 Split Conformal / 风险控制预测

在外部 calibration set 上构造 nonconformity score，例如：

\[
a(x)=1-\hat p_{target}(x)
\]

用分位数选择接受阈值，使误接受风险在交换性假设下受控。对 SNR、SIR、overlap、duration 做 Mondrian/group conformal，可避免一个全局阈值掩盖困难条件。

局限：隐藏 B 与外部数据可能分布漂移，理论覆盖保证不会自动成立。因此 conformal 应作为阈值安全边界，而不是“B 集保证”。

**优先级：P1。**

参考：Conformal Risk Control，<https://arxiv.org/abs/2208.02814>。

### 7.6 带效率成本的预算级联

对重模型触发决策加入时间成本：

\[
\text{trigger heavy model iff }
E[\Delta U\mid x] > \lambda_t T_h(x)+\lambda_m M_h(x)
\]

其中 `Delta U` 是预计 CER/RR 收益，`T_h/M_h` 是新增时间和显存。`lambda` 不依赖官方未公开公式，而由三个预注册 operating points 形成 Pareto：

```text
quality-first / balanced / efficiency-first
```

该方法适合 FireRedASR2-LLM、MossFormer2 或 TSE，只在灰区触发。硬约束仍为触发率 `<=20%`、全量平均耗时增幅 `<=10%`。

**优先级：P1。**

### 7.7 单调约束的质量感知校准

普通 GBDT/MLP 在 1838 条 A 数据上风险过高。若 AS-Norm 后仍需融合，可使用外部训练的 monotonic GAM/分段样条：

\[
logit\,P(target)=f_1(s_{asnorm})+f_2(s_{segment})
+f_3(SNR)+f_4(duration)
\]

并要求 `f_1' >= 0`、`f_2' >= 0`，防止模型学出“speaker evidence 越高反而越拒识”的非物理关系。它比无约束 GBDT 更容易审计，也比重复 V4 Logistic 更有结构差异。

**优先级：P1/P2。**

### 7.8 Group DRO / CVaR 困难条件优化

外部训练时把条件分成：

```text
clean / low-SNR / SIR<=0 / partial-overlap / full-overlap /
target-only / target-absent / wrong-enrollment
```

Group DRO：

\[
\min_\theta \max_g R_g(\theta)
\]

或优化高损失尾部的 CVaR：

\[
\min_\theta CVaR_\alpha(L_\theta)
\]

它适合未来自行训练 TSE、target mask 或 ASR adapter，避免平均 loss 被 clean 样本主导。不能在 A 上定义或更新 group 权重。

**优先级：P2，训练型方案。**

参考：Group DRO，<https://arxiv.org/abs/1911.08731>。

### 7.9 极值理论校准 impostor 高分尾部

RR 取决于少量高分 impostor。可在大规模外部非目标对上，对超过阈值 `u` 的高分尾部拟合 Generalized Pareto Distribution：

\[
P(S>u+x\mid S>u) \approx
\left(1+\xi\frac{x}{\beta}\right)^{-1/\xi}
\]

据此选择满足目标 FPR 的安全阈值。这比在 474 条 A 负样本上直接搜索最大分数更不容易过拟合，但依赖足够大的外部 impostor cohort 和尾部拟合稳定性。

**优先级：P2，只作为 RR 安全层。**

### 7.10 标签噪声和可达上限估计

官方已说明人工标注可能有约 `3%~5%` 误差。试听时应把 `label_consistency` 单独记录，并用 Beta-Binomial 或 bootstrap 给出争议比例区间。它的作用是估计指标噪声和人工上限，不是修改 A 标签训练模型。

禁止：

- 根据试听重写 A label 后重新调阈值；
- 删除“看起来标错”的 A 样本再报告 CER/RR；
- 把争议样本 ID 写成提交规则。

## 8. 推荐执行顺序

```text
Step 1  建立分层、去重、盲化的 50 条试听 manifest
Step 2  按错误字符而非条数汇总主因
Step 3  根据主因选择一个 successor：
          decision 主导 -> AS-Norm/PLDA + Neyman-Pearson rescue
          ASR 主导      -> FireRedASR2-AED + MBR
          overlap 主导  -> HMM target mask + MossFormer2/CAM++ 选轨
          label noise   -> 冻结 V5，先报告可达上限和不确定性
Step 4  只在外部 speaker-disjoint 数据上训练或校准
Step 5  外部门禁通过后执行一次冻结 A shadow
```

当前最优先的人工动作不是完整阅读现有 `top50_listening.csv`，而是用它提供 5 条 RR 保护样本，再补齐 25 条误拒正样本、10 条 accepted ASR 错误、5 条当前真实 false accept 和 5 条盲听对照。

## 9. 验收与项目边界

- 试听结果必须输出样本数和 `ref_chars` 加权两种统计。
- 不因人工听感直接修改阈值或规则。
- 数学候选必须绑定外部训练/校准集、Git commit、seed、配置和 SHA256。
- A 仅执行冻结 shadow；B 才决定比赛排名。
- 新候选必须报告 CER、RR、字符 helped/harmed、Bootstrap/McNemar、batch=1 时间、显存和触发率。
- 任一候选若新增 false accept，必须满足每条至少净减少 `20.07` 个错误字符的分数等效线。
- 未通过完整门禁前，保持 `v5_post_block`，不修改 `src/infer.py`、`run_final.ps1` 或正式 JSON。

## 10. 相关资料

- FireRedASR2S：<https://arxiv.org/abs/2603.10420>
- Qwen3-ASR：<https://arxiv.org/abs/2601.21337>
- Seed-ASR：<https://arxiv.org/abs/2407.04675>
- DiCoW：<https://arxiv.org/abs/2501.00114>
- SE-DiCoW：<https://arxiv.org/abs/2601.19194>
- ClearerVoice-Studio：<https://arxiv.org/abs/2506.19398>
- USEF-TSE：<https://arxiv.org/abs/2409.02615>
- SelectiveNet：<https://arxiv.org/abs/1901.09192>
- Conformal Risk Control：<https://arxiv.org/abs/2208.02814>
- Group DRO：<https://arxiv.org/abs/1911.08731>
- Permutation Invariant Training：<https://arxiv.org/abs/1607.00325>
- BOSARIS/检测代价与校准：<https://arxiv.org/abs/1304.2865>
