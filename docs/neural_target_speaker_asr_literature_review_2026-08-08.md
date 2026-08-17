# XH-202615 神经目标说话人识别文献证据与路线建议

更新时间：2026-08-08

对应仓库 Commit：`93d4ba2ea5705aea560cdd8bc30b9c468b08f026`

配套执行计划：`docs/leaderboard_score_optimization_plan_2026-08-08.md`

## 摘要

本报告围绕当前系统最主要的错误来源进行定向检索：V14 的 `3748` 个正样本错误字符中，`2057` 个来自 `312` 条误拒正样本，占 `54.9%`；这些样本直接使用当前 SenseVoice 的 CER 仍为 `0.6641`。因此，真正有价值的神经网络方案必须同时解决“目标说话人是否存在”和“存在时能否正确转写”，不能只替换一个二分类器，也不能只做波形增强。

文献证据支持一条由低风险到高上限的级联路线：

```text
冻结 CAM++ enrollment embedding
    -> 轻量 Personal VAD/TS-VAD 帧级目标人在场检测
    -> 高精度 rescue-only 门控
    -> 强中文 ASR 原音频救援
    -> 仅对高重叠/低信噪比子集执行个性化增强 PSE/TSE
    -> 最后才研究目标条件 ASR adapter
```

不建议在约 `1838` 条 A 集上直接训练通用 MLP、端到端 TSE 或完整 TS-ASR。A 集规模不足，且官方已明确提醒不能把 A 集训练进模型；神经网络权重、归一化统计和增强策略应全部由外部数据产生。

## 1. 研究问题

本次检索冻结三个问题：

1. 哪类神经网络能够使用唤醒音频作为 enrollment，弥补 CAM++ 全局/滑窗相似度对重叠语音和短时目标语音的漏检？
2. 哪类方法能够降低误拒正样本的 CER，同时把新增负样本误接受和 batch=1 推理成本控制在可提交范围？
3. 哪些论文方案可以直接转化为当前 `CAM++ + SenseVoice + V5` 工程，哪些只能作为预研？

## 2. 检索与核验方法

检索时间截至 2026-08-08。检索源包括 arXiv API、Crossref、OpenAlex、ISCA Archive、论文原文和项目 GitHub 仓库。每条核心证据至少核对论文题目、作者、年份、正式 DOI 或 arXiv ID；涉及参数量、计算量、WER/CER、训练资源和开源状态的结论均回查论文表格或仓库 README。

覆盖方向：

- Personal VAD、TS-VAD 和帧级目标说话人检测。
- enrollment-conditioned TSE/PSE，包括 VoiceFilter、SpeakerBeam、E3Net、USEF-TSE。
- 端到端 TS-ASR，包括 CONF-TSASR、TS-HuBERT、Whisper prompt tuning、DiCoW。
- 失败证据，包括增强失真、目标过抑制、oracle diarization 到真实 diarization 的落差、合成到真实场景的迁移问题。

说明：不同论文的数据、语言、重叠比例、归一化和 WER/CER 口径不同，表中数值只用于判断方法能力和工程量，禁止横向拼成“排行榜预期分数”。

## 3. 当前项目证据对神经路线的约束

| 已有结果 | 事实 | 对后续路线的约束 |
| --- | --- | --- |
| V4.1 ERes2NetV2 | 灰区触发 `28.94%`，平均增加 `51.67ms`；CER 仅改善 `0.001051`，bootstrap `p=0.155` | 第二个 utterance-level 声纹模型只能作为辅助，不能继续作为主突破口 |
| V8 TSE preflight | 没有可直接使用的 enrollment-conditioned TSE 后端；普通 SepFormer 存在输出排列问题 | 禁止把通用分离器误当成目标说话人提取器 |
| V11 声学融合 | F0/HNR/频谱特征放在最终判决层未超过 V5 | 物理特征只适合做路由、质量估计或神经网络辅助输入 |
| V19b 条件增强 | 目标保留通过率仅 `39.11%`，未进入 ASR 复跑 | 所有增强必须保留原音频，并由 ASR CER 与目标过抑制共同验收 |
| V22e batch-prefetch | Full A 合并提速 `8.96%`，但 locked stress 仅 `2.20%` | 新网络不能依赖“批量可摊薄”；官方 batch=1 才是主口径 |
| V23 合规审计 | blind input、ID 透传、离线运行与严格 schema 已通过 | 新模块必须保持相同无泄漏与可回退边界 |

## 4. 文献证据地图

### 4.1 Personal VAD：当前最高 ROI

Personal VAD 将每帧分成 `target-speaker speech`、`non-target-speaker speech` 和 `non-speech`，直接对应本赛题需要的证据，而当前 CAM++ 主要给出 utterance 或滑窗相似度。

原始 Personal VAD 论文采用 2 层、每层 64 单元的 LSTM。embedding-conditioned 版本只有约 `0.13M` 参数，8-bit 后约 `130KB`；在论文的噪声多条件测试中，target-speaker speech AP 从组合基线的 `0.777` 提高到 `0.916`。论文同时发现三分类优于简单的“目标/其他”二分类，并用 weighted pairwise loss 将 `non-speech` 与 `non-target` 的混淆权重设为 `0.1`，但保持目标与其他两类的混淆权重为 `1`。

Personal VAD 2.0 进一步使用有限左上下文、无右上下文的流式 Conformer，并比较输入拼接、FiLM 和 speaker pre-net。其 8-bit 模型约 `1.0MB`、`9.58M FLOPs`；在论文内部对话测试上，旧 Personal VAD 的 Concat WER 为 `41.0%`，Personal VAD 2.0 为 `32.7%`。该结果不能直接外推到中文 A/B 集，但证明 FiLM 条件化和轻量流式部署具有工程可行性。

对本项目的直接映射：

```text
已缓存 CAM++ wake embedding
    + command log-Mel frame
    -> FiLM-conditioned tiny Conformer/TCN
    -> p(target), p(non-target), p(non-speech)
    -> target-active duration / longest run / posterior margin
```

该模块不需要第二次运行 ERes2NetV2，可以复用现有 CAM++ enrollment 和音频前端。第一版只为当前拒识样本提供 rescue 证据，不允许主动拒绝当前已接受样本。

### 4.2 PSE/TSE：有上限，但必须晚于 Personal VAD

VoiceFilter 和 SpeakerBeam 已验证“参考音频 + 混合音频 -> 目标语音”的基本范式。较新的 USEF-TSE 用 enrollment 与 mixture 的多头 cross-attention 取代固定 speaker embedding，在 WSJ0-2mix、WHAM!/WHAMR! 等数据上获得较高 SI-SDRi，但其两个实例约为：

| 模型 | 参数量 | 论文计算量 |
| --- | ---: | ---: |
| USEF-SepFormer | `19.7M` | `45.8 GMAC/s` |
| USEF-TFGridNet | `15.2M` | `125.3 GMAC/s` |

这不是“轻量校准头”。USEF-TSE 官方代码和 checkpoint 存在，但仓库标注为 `CC BY-NC 4.0`，用于比赛提交前必须完成许可核查。WeSep 提供 SpEx+、pBSRNN、pDPCCN、动态混合和部署框架，但截至核验时 README 中 `Pretrained models` 仍为未完成项，GitHub 也未检测到明确 SPDX license；它适合作为训练框架候选，不能按“下载即用模型”写入计划。

E3Net 提供了更接近工业级效率的证据：论文中的 `4.5M` student 在单核 Xeon 上 RTF 为 `0.036`。但同一论文也显示，增强在“目标+干扰+噪声”场景把 WER 从 `43.03%` 降到约 `37.94%`，却在“目标+噪声”和“纯目标”场景分别把 WER 从 `13.35%`、`7.12%` 推高到 `19.68%`、`8.13%`。这证明全量增强会伤害清晰正样本，条件触发和原音频回退是硬要求。

MISP 2023 的第二名系统进一步证明：DNSMOS 更高不必然带来 CER 更低，按音质采用不同增强策略并直接用后端 ASR CER 训练/验收才有效。该论文是多通道音视频任务，不能直接复用模型，但其“按质量路由 + ASR-aware objective”原则可直接迁移。

### 4.3 TS-ASR：高上限，高训练与迁移风险

CONF-TSASR 将 TitaNet enrollment、Conformer mask 和 Conformer CTC ASR 联合训练，总参数约 `85.4M`，训练使用 `16` 张 V100；在英文合成数据 WSJ0-2mix-extr 上报告 `4.2%` TS-WER。它证明联合“目标选择 + 转写”可以远超单说话人 ASR，但不适合作为当前第一实现：语言不匹配、训练资源大、且论文主要是合成重叠数据。

TS-HuBERT 使用 raw enrollment 参与弱监督预训练，模型约 `104.37M`，在 LibriSpeech `960h` 上预训练 `400k` steps，论文实验使用 `8` 张 RTX 2080 Ti。它更适合作为长期预研，不是本项目的首个可交付版本。

Whisper prompt tuning 提供了较低训练成本的路径：冻结 Whisper，仅训练 target speaker embedding projection 和 soft prompt，推理新增任务参数约为 `0.69M/1.31M/1.97M`（small/medium/large）。论文在一张 RTX 3090 上训练，并指出小数据全量 fine-tuning 出现严重过拟合。该结论支持“冻结强 ASR + FiLM/LoRA/prompt adapter”，但原工作使用英文 Libri2Mix 和约 `15s` enrollment，不能直接假设短中文唤醒音频有效。

DiCoW 使用 diarization mask 对 Whisper 做 query-key biasing 或 Frame-level Diarization-Dependent Transformations。它证明帧级说话人后验可以直接条件化 ASR；同时论文报告从 oracle diarization 换成真实 diarization 后性能显著下降，并把高重叠、合成到真实迁移和每说话人独立推理列为限制。对本项目的启示不是直接部署 DiCoW，而是：

1. 先把 Personal VAD 做准，再让 ASR 使用其 soft posterior。
2. adapter 训练必须注入 Personal VAD 的模拟漏检、误检和边界抖动，不能只用 oracle mask。
3. 保留原始 ASR 路径，避免错误 mask 造成整段删除。

### 4.4 噪声 enrollment 与短 enrollment

2025 年的 Positive/Negative Enrollment TSE 研究表明，对含干扰的 enrollment，可比较目标发声片段与目标静默片段来提取更稳健的条件信息。该工作在论文设置下报告相对已有方法 `>2.1dB` 的 SI-SNRi 改善，但仍是预印本，代码仓库未检测到明确 license。

本项目可将这一思想降维为 enrollment quality head：利用唤醒文本只对 wake audio 做强制对齐或语音区间定位，把唤醒词语音作为 positive enrollment，把其余静音/背景区间作为 noise context；若 wake audio 没有足够非目标区间则关闭该特征。不得使用待识别文本标签，也不得跨 A ID 记忆 enrollment。

## 5. 方法比较与最终排序

| 路线 | 预计收益 | 工程成本 | B 集过拟合风险 | 性能成本 | 推荐级别 |
| --- | --- | --- | --- | --- | --- |
| 外部训练的 tiny Personal VAD | 直接降低误拒，保护 RR，可输出可解释帧级证据 | 中 | 低至中 | 低 | **Must-have，第一神经主线** |
| 强中文 ASR shadow | 同时改善误拒救援和已接受 CER | 中 | 低，若不使用 A 词典 | 中 | **Must-have，并行主线** |
| Personal VAD + 原音频强 ASR rescue | 最快形成真实 CER 收益 | 中 | 中 | 低至中 | **Must-have，首个在线候选** |
| 条件 E3Net/VoiceFilter 类 PSE | 处理高重叠、低 SNR | 高 | 中 | 中 | Should-have |
| USEF-TSE/TFGridNet | 高分离上限 | 高 | 高，且有许可问题 | 高 | Research/teacher-only |
| 冻结 ASR + FiLM/FDDT/LoRA adapter | 可能同时选择目标并识别 | 很高 | 中至高 | 中至高 | Should-have，V26 通过后 |
| CONF-TSASR/TS-HuBERT 从头训练 | 理论上限高 | 很高 | 高 | 高 | Nice-to-have |
| 在 A 集训练通用 MLP/深层融合器 | 很可能拟合 A 边界 | 低 | **极高** | 低 | **No-Go** |

## 6. 推荐神经架构

### 6.1 V25b：Wake-Conditioned Personal VAD

输入：

- 现有 CAM++ wake embedding，冻结且复用缓存。
- command audio 的 80 维 log-Mel；优先复用 ASR/VAD 已计算的前端。
- 可选的 wake quality、有效语音时长和 embedding norm，不使用 wake 词内容类别。

网络：

- 首选 2 到 4 层 causal Conformer 或 depthwise TCN，`d_model <= 64`。
- FiLM 注入 wake embedding；challenger 增加 frame speaker pre-net 和 cosine 通道。
- 三分类帧级 head：`target/non-target/non-speech`。
- 一个 utterance head 输出 target-present probability；只用于校准和门控。
- 参数目标 `<=1.5M`，首选 `<=0.5M`；不得为此再加载完整 speaker backbone。

训练损失：

```text
L = L_weighted_pairwise_frame
  + 0.3 * L_target_present
  + 0.1 * L_temporal_smooth
  + 0.1 * L_enrollment_consistency
```

其中目标相关类别对权重为 `1`，`non-target` 与 `non-speech` 的混淆权重初始为 `0.1`。权重只在外部 dev 上选择，不用 A 集逐轮搜索。

训练样本全部来自外部数据：同说话人 enrollment/command、异说话人干扰、目标缺席、噪声、混响、同音色 hard negative、`0%~100%` overlap、`-5~20dB` SNR/SIR。enrollment crop 桶必须先根据外部数据和比赛输入协议预声明；随后对 A 音频进行的无标签时长统计只检查这些桶是否覆盖输入，不得反向修改训练增强、normalizer 或网络结构。

### 6.2 V26a：Utility-Aware Rescue

初始决策只允许：

```text
baseline accept -> 原结果不变

baseline reject
AND pVAD target-present >= tau_p
AND target active duration >= tau_d
AND longest target run >= tau_c
AND strong ASR confidence/stability >= tau_a
-> 使用强 ASR 原音频结果救援

otherwise -> 保持拒识
```

不得在第一版用 pVAD block 当前已接受样本。所有阈值必须先在外部 dev 冻结；A-dev 最多从预声明的三个 operating points 中选择一个，A-holdout 只评一次。

### 6.3 V26b：Personal VAD 引导的条件 PSE/TSE

只有 V26a 通过后才启动。首选低风险顺序：

1. pVAD posterior 只做目标窗口定位和 ASR shadow，不改波形。
2. 对高置信 non-target 帧做 soft attenuation，保留上下文，不做硬切除。
3. E3Net/VoiceFilter 类轻量 PSE，训练加入 frozen ASR feature/CTC loss 和 target over-suppression loss。
4. USEF-TSE 只做离线 teacher/upper-bound；许可未通过时不得进入提交包或蒸馏链路。

每条增强样本同时保留 `ASR(original)` 和 `ASR(enhanced)`。在线选择器只能使用模型置信度、pVAD posterior、speaker preservation 和无标签音频质量特征，不能读取 CER 或人工修正文本。

### 6.4 V27：Soft-FDDT Target-Conditioned ASR Adapter

在 V25a 胜出的中文 ASR 上冻结 backbone，只添加：

- enrollment FiLM 或低秩 LoRA。
- pVAD soft posterior 驱动的 `target/non-target/non-speech/overlap` 四状态 affine transform。
- CTC/no-target 辅助 head，抑制 hallucination。

训练使用外部中文混合语音和目标 transcript；mask 同时混入随机漏检、误检和边界偏移，模拟真实 pVAD，不允许只用 oracle mask。该版本只能在灰区触发，不能全量替换单说话人 ASR。

## 7. 官方计分下的代价函数

固定 `false accept : false reject = 5:1` 不是普适真值。对当前 A 集：

```text
N_pos = 1364
N_neg = 474
N_ref_chars = 9512
```

在 CER/RR 等权时，一条新增负样本误接受的分数损失等价于：

```text
9512 / 474 = 20.07 个 CER 错误字符
```

312 条误拒正样本的平均参考长度为：

```text
2057 / 312 = 6.59 字符
```

若救援 ASR 在该子集的期望 CER 为 `r`，一条被救援样本平均挽回 `6.59*(1-r)` 个错误字符。按当前 corpus CER，抵消一条新增 false accept 所需的平均救援行数为：

```text
N_rescued_per_FA
    = (N_ref_chars / N_neg) / ((2057 / 312) * (1-r))
```

| 救援 ASR CER `r` | 抵消 1 条 false accept 所需平均救援行数 |
| ---: | ---: |
| `0.66` | `8.95` |
| `0.50` | `6.09` |
| `0.40` | `5.07` |

因此，只有当强 ASR/TSE 已把困难集 CER 降到约 `0.39~0.40` 时，`5:1` 才接近当前 A-local corpus CER 的等效成本。实施时应先校准概率，再按 `5/8/10` 三个成本点输出 Pareto；最终阈值由官方 score utility、RR 非劣门槛和 B 泛化共同决定，不能把成本权重直接写死在标签中。

## 8. 量化验收门槛

### 8.1 Personal VAD 外部验证

- 外部 speaker-disjoint holdout 的 target-present AUROC `>=0.95`。
- target-absent FPR `<=1%` 时，整体 recall `>=70%`；`SIR<=0dB` 桶 recall `>=50%`。
- target-only 桶不得出现显著过抑制；三分类 frame mAP 和分桶混淆矩阵完整。
- 两个随机种子方向一致，训练/验证 loss gap `<=0.1`；超过时早停并增强 L2/dropout。
- checkpoint、外部数据清单、license、seed 和 SHA256 完整，不含 Dataset A 音频或标签。

### 8.2 V26a 在线候选

- 从当前 `312` 条误拒正样本净减少至少 `210` 个错误字符，才能跨过 `CER<0.372` 第一门槛。
- 当前 RR `0.930380` 优先完全保持；最多容许新增 `1` 条负样本误接受，即 RR 不低于 `440/474=0.928270`。
- Full A CER paired cluster bootstrap `1000` 次，按 wake/speaker cluster 重采样，单侧 `p<0.05` 并报告 95% CI。
- 若宣称 RR 改善，McNemar `p<0.05`；若仅宣称 RR 不退化，则要求逐条无新增误接受或通过预声明非劣检验。
- A-holdout、外部 noisy/overlap stress 与 Full A 方向一致，不允许只靠 A-dev 提升。
- pVAD 增量平均 `<=5ms/sample`、P95 `<=10ms`、全量 duration 增幅 `<=3%`、CUDA/RSS 增量 `<=200MB`；V26a 含强 ASR 救援后的总 duration 增幅目标 `<=5%`、阶段硬上限 `<=10%`。

### 8.3 V26b PSE/TSE

- 触发子集以 ASR CER 为主指标，不能以 SI-SDR/PESQ/DNSMOS 代替。
- 触发子集 CER 相对原音频下降 `>=15%`，且帮助字符数至少为伤害字符数的 `3` 倍。
- target-only/easy 桶零退化；target speaker over-suppression 和 speaker-score delta 完整报告。
- 触发率目标 `<=10%`，硬上限 `15%`；全量 duration 增幅 `<=8%`。
- timeout、OOM、NaN、空波形、许可或权重缺失时逐条回退 `original audio + strong ASR`，不能中断进程。

### 8.4 V27 ASR Adapter

- 外部中文 target-only CER 相对 frozen backbone 绝对退化 `<0.005`。
- 外部中文 mixture target CER 相对 frozen backbone 下降 `>=20%`。
- `hard_rejected_pos` CER 目标 `<=0.45`，理想 `<=0.40`。
- 在 V26a 之上再净减少 `>=100` 个 Full A 错误字符，paired cluster bootstrap `p<0.05`。
- 灰区触发率 `<=15%`，全量 duration 增幅 `<=10%`。

## 9. 风险、许可与降级

| 风险 | 预警信号 | 处理 |
| --- | --- | --- |
| pVAD 拟合 A | A-dev 好、A-holdout/外部 stress 差 | 权重外部训练；撤销 A 阈值，回到 external operating point |
| enrollment 太短或含干扰 | wake quality 低、不同模型 embedding 不一致 | 降低 pVAD 权重或关闭救援；研究 positive/negative context |
| 增强提高 SI-SDR 但伤 CER | DNSMOS 上升、ASR 错误增加 | 以 CER/TSOS 为硬门禁，回退原音频 |
| hard mask 删除目标字 | 删除错误和 pVAD miss 增加 | 使用 soft posterior、上下文扩展和原始 ASR 双路 |
| adapter 幻觉 | 空目标样本输出长文本 | no-target/CTC loss、最大文本稳定性门控、回退 baseline |
| 模型许可不明 | 仓库无 license 或 CC BY-NC | 只作研究，不打包；优先自行实现论文结构并用可用数据训练 |
| L20 环境加载失败 | OOM、算子或版本不兼容 | 模块懒加载、异常熔断、V14/V5 fallback |

## 10. 对研究问题的回答

1. **降低误拒且维持 RR 的首选不是再加一个声纹模型，而是轻量 Personal VAD。** 它提供帧级目标人在场证据，参数和计算量可远低于第二个完整 speaker encoder，并与现有 CAM++ 互补。
2. **降低困难正样本 CER 必须采用级联。** 先由 pVAD 高精度确认目标，再用强 ASR；只有原音频仍因重叠/低 SNR 失败时才触发 PSE/TSE。所有增强以 ASR CER 而非音质指标晋级。
3. **高上限方向是 soft-pVAD-conditioned ASR adapter，而不是从零训练 CONF-TSASR。** 冻结强中文 ASR、只训练 FiLM/FDDT/LoRA，并显式模拟 pVAD 错误，更符合当前数据、资源和 B 泛化边界。

## 11. 参考文献

1. Ding, S. et al. “Personal VAD: Speaker-Conditioned Voice Activity Detection.” Odyssey 2020. DOI: [10.21437/Odyssey.2020-62](https://doi.org/10.21437/Odyssey.2020-62), arXiv: [1908.04284](https://arxiv.org/abs/1908.04284).
2. Ding, S. et al. “Personal VAD 2.0: Optimizing Personal Voice Activity Detection for On-Device Speech Recognition.” Interspeech 2022. DOI: [10.21437/Interspeech.2022-856](https://doi.org/10.21437/Interspeech.2022-856), arXiv: [2204.03793](https://arxiv.org/abs/2204.03793).
3. Wang, Q. et al. “VoiceFilter: Targeted Voice Separation by Speaker-Conditioned Spectrogram Masking.” Interspeech 2019. DOI: [10.21437/Interspeech.2019-1101](https://doi.org/10.21437/Interspeech.2019-1101), arXiv: [1810.04826](https://arxiv.org/abs/1810.04826).
4. Zmolikova, K. et al. “SpeakerBeam: Speaker Aware Neural Network for Target Speaker Extraction in Speech Mixtures.” IEEE JSTSP, 2019. DOI: [10.1109/JSTSP.2019.2922820](https://doi.org/10.1109/JSTSP.2019.2922820).
5. Thakker, M. et al. “Fast Real-time Personalized Speech Enhancement: End-to-End Enhancement Network (E3Net) and Knowledge Distillation.” Interspeech 2022. DOI: [10.21437/Interspeech.2022-10962](https://doi.org/10.21437/Interspeech.2022-10962), arXiv: [2204.00771](https://arxiv.org/abs/2204.00771).
6. Zeng, B., Li, M. “USEF-TSE: Universal Speaker Embedding Free Target Speaker Extraction.” IEEE/ACM TASLP, 2025. DOI: [10.1109/TASLPRO.2025.3572756](https://doi.org/10.1109/TASLPRO.2025.3572756), arXiv: [2409.02615](https://arxiv.org/abs/2409.02615).
7. Wang, S. et al. “WeSep: A Scalable and Flexible Toolkit Towards Generalizable Target Speaker Extraction.” Interspeech 2024. DOI: [10.21437/Interspeech.2024-1840](https://doi.org/10.21437/Interspeech.2024-1840), arXiv: [2409.15799](https://arxiv.org/abs/2409.15799).
8. Zhang, Y. et al. “Conformer-based Target-Speaker Automatic Speech Recognition for Single-Channel Audio.” ICASSP 2023. DOI: [10.1109/ICASSP49357.2023.10095115](https://doi.org/10.1109/ICASSP49357.2023.10095115), arXiv: [2308.05218](https://arxiv.org/abs/2308.05218).
9. Ma, H. et al. “Extending Whisper with Prompt Tuning to Target-Speaker ASR.” ICASSP 2024. DOI: [10.1109/ICASSP48485.2024.10447492](https://doi.org/10.1109/ICASSP48485.2024.10447492), arXiv: [2312.08079](https://arxiv.org/abs/2312.08079).
10. Zhang, W., Qian, Y. “Weakly-Supervised Speech Pre-training: A Case Study on Target Speech Recognition.” Interspeech 2023. DOI: [10.21437/Interspeech.2023-1280](https://doi.org/10.21437/Interspeech.2023-1280), arXiv: [2305.16286](https://arxiv.org/abs/2305.16286).
11. Han, R. et al. “An Audio-Quality-Based Multi-Strategy Approach for Target Speaker Extraction in the MISP 2023 Challenge.” ICASSP Workshops 2024. DOI: [10.1109/ICASSPW62465.2024.10627638](https://doi.org/10.1109/ICASSPW62465.2024.10627638), arXiv: [2401.03697](https://arxiv.org/abs/2401.03697).
12. Polok, A. et al. “DiCoW: Diarization-Conditioned Whisper for Target Speaker Automatic Speech Recognition.” Computer Speech & Language, 2025. DOI: [10.1016/j.csl.2025.101841](https://doi.org/10.1016/j.csl.2025.101841), arXiv: [2501.00114](https://arxiv.org/abs/2501.00114).
13. Xu, S. et al. “Target Speaker Extraction through Comparing Noisy Positive and Negative Audio Enrollments.” arXiv: [2502.16611](https://arxiv.org/abs/2502.16611), 2025.

## 【AI 自检】

存在以下不确定项，均已作为后续 preflight 门禁而非既定事实处理：

- 当前 A/B 唤醒音频的有效语音时长分布尚未在本轮重新统计，pVAD enrollment crop 桶需先做无标签统计后冻结。
- 当前可合法用于提交的中文 speaker-disjoint 外部数据、噪声数据和各模型 license 仍需逐项核查。
- L20-46G 上 pVAD、PSE 和 adapter 的实际 batch=1 延迟只能通过后续实测获得，论文 RTF 不能替代本项目性能结果。
- 主办方未公开 B 集正负比例和文本长度分布，因此 `5/8/10` 成本点必须全部保留，不能只选 A 集最优点。
