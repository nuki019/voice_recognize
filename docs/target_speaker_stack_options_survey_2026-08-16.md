# 从盲分离到目标说话人 ASR：XH-202615 可用方案调查与路线裁决

日期：2026-08-16  
项目提交基线：`run_final.ps1 -Profile v5_post_block`  
正式 V5：`CER=0.3940285955`，`RR=0.9303797468`  
本报告性质：文献、公开实现与本地证据的路线调查；不是新模型指标，也不改变正式提交路径。

## Abstract

本调查评估 SepFormer、SuDoRM-RF、Conv-TasNet、TF-GridNet-TSE、DiCoW、CALM，以及带 speaker 条件的 FireRed/Qwen3-ASR 是否适合 XH-202615。证据表明，问题的分界线不是“分离模型强不强”，而是模型是否原生接收 wake enrollment、能否处理 target-absent、以及分离波形是否真的改善后端中文 ASR。SepFormer、SuDoRM-RF 和 Conv-TasNet 都是无序盲分离器，必须额外选轨，不能独自解决 RR；其中 SpeechBrain 已提供 Aishell1Mix 中文 SepFormer recipe 和训练输出，适合作为替换 MossFormer 的快速波形质量对照。X-TF-GridNet 与 WeSep BSRNN/ECAPA 在机制上更匹配，但前者代码/权重无明确许可证，后者根仓库许可证仍不明确，当前都不能直接进入比赛包。CALM、SE-DiCoW 与 speaker-conditioned ASR 展示了更高长期上限，但前者没有公开实现，后者默认 diarizer 非商业，FireRed 又尚无公开微调代码。综合本项目 P0l/P0m 证据和 2026 SmartGlasses 普通话系统的独立结果，最稳的主线是：**显式 presence gate → 仅对重叠灰区运行短 enrollment 条件 TSE → 分离失败回退原音频 → FireRedASR2-AED → 外部训练的波形/文本选择器**。盲分离模型只应作为快速对照，不能全量替代该结构。

## 1. Introduction

P0l 已经把“选中的分离轨没有真正送进 ASR”的实现缺口补上，但结果同时给出了正反两面：对全部 V5 拒识正样本使用分离轨 FireRed，可将整体 CER 降至 `0.3017241379`；然而在同一批 312 条正样本上，FireRed 直接听原音频的整体 CER 为 `0.2956265770`，比分离轨少 58 个错误字符。分离轨有 92 条改善、121 条恶化、99 条持平。P0m 又显示三路 oracle 中有 80 条正样本确实由分离轨胜出。这说明分离有用，但当前 MossFormer 的波形伪影和选轨失误抵消了大部分收益。

本报告回答三个问题：

1. RQ1：候选方法中，哪些真正支持 wake enrollment 条件化，哪些只是无序盲分离？
2. RQ2：哪些方法有可运行代码、权重、可接受许可证和中文适配路径？
3. RQ3：结合本项目 CER/RR、target-absent 和效率约束，下一步最小实验应先验证哪条路线？

## 2. Methodology

检索截至 2026-08-16，使用 arXiv、Crossref、论文全文、GitHub 固定仓库、SpeechBrain recipe、Hugging Face/ModelScope 模型说明和本项目冻结报告。检索分为四个视角：盲分离器、enrollment-conditioned TSE、diarization/target-conditioned ASR、中文强 ASR 的可改造性。每个方案分别核验输入契约、公开实现、权重、许可证、语言/采样率、计算量和已报告限制。

不同论文的数据、重叠率、说话人数和指标不同，SI-SDRi、WER、CER、tcpCER 不能横向组成模型排行榜。论文结果只用于判断能力和风险；本项目是否提升只能由外部冻结测试与最终 B 集决定。

本地一级证据：

- `docs/v30_p0l_separated_asr_result_2026-08-16.md`
- `docs/v30_p0m_three_way_oracle_result_2026-08-16.md`
- `docs/v30_p0_trackability_result_and_pivot_2026-08-16.md`
- `docs/v27k_wesep_source_gate_report_2026-08-10_corrected.md`

## 3. Taxonomy

这些候选应按“目标身份从哪里进入模型”分类，而不是按模型年代分类：

1. **盲分离 + 后选轨**：SepFormer、SuDoRM-RF、Conv-TasNet。模型只输出无序轨道，wake speaker 身份在模型外部使用。
2. **enrollment-conditioned TSE**：X-TF-GridNet、WeSep BSRNN/ECAPA。wake embedding 或辅助音频在分离网络内部决定目标轨。
3. **diarization-conditioned ASR**：DiCoW/SE-DiCoW。先产生目标帧或自 enrollment，再在 ASR encoder 内条件化。
4. **端到端个性化 ASR**：CALM、speaker-conditioned FireRed/Qwen3-ASR。目标身份直接进入声学编码和转写模型。

当前没有一个公开方案同时满足“短中文 wake enrollment、target-absent、许可证清晰、开箱即用、低 batch=1 成本”。这个空缺正是最终系统必须通过级联和回退补上的地方。

## 4. 盲分离：适合查波形问题，不适合直接解决比赛任务

SepFormer、SuDoRM-RF 与 Conv-TasNet 都通过 PIT 学习无序声源，但都不读取 wake enrollment。三者若接入本项目，都必须执行：`双轨输出 → CAM++/ERes2NetV2 选轨 → FireRed`。因此它们可以回答“换分离器能否减少 MossFormer 伪影”，却不能回答“目标人是否存在”，更不能在 target-absent 时保证空输出。

| 方法 | 可用实现与权重 | 已核验优势 | 对本项目的主要问题 | 裁决 |
| --- | --- | --- | --- | --- |
| SepFormer | SpeechBrain 代码 Apache-2.0；WSJ0/WHAMR 权重；Aishell1Mix recipe 与公开训练输出 | 盲分离上限高；Aishell1Mix2 动态混合 SI-SNRi `13.4 dB`，已有中文训练路线 | 约 26M 级模型、Transformer 计算重；仍有轨道置换；checkpoint 许可证需在下载时单独冻结 | **最值得做快速中文盲分离对照** |
| SuDoRM-RF | 作者仓库根 LICENSE 为 MIT；Zenodo 权重 CC BY 4.0 | 轻量版本仅约 `0.51M`，作者在 RTX 2080 Ti 上报告 4 秒样本可达 `43.9 samples/s` | 官方权重主要是 8 kHz 英语双说话人；README 与根许可证文字存在历史不一致；分离质量上限低于重模型 | **最快的低成本灰区 challenger** |
| Conv-TasNet | SpeechBrain/Asteroid 有成熟实现；Asteroid 代码 MIT | 工程成熟、5.1M 级、因果和非因果版本齐全 | 经典权重以 8 kHz WSJ0 为主；作者明确指出长停顿、长时说话人追踪和换轨问题；部分权重受数据非商业条款约束 | **工程基线，不是主突破口** |

SepFormer 的新增价值在于 SpeechBrain 已经存在 Aishell1Mix2/3 中文 recipe，而不是论文 headline 数字本身。它可以以最少代码回答一个很具体的问题：当前 58 字净劣化究竟主要来自 MossFormer，还是任何盲分离在本数据上都会伤害 FireRed。SuDoRM-RF 更快，但 8 kHz 英语域差使它更适合效率下界，不适合期待显著 CER 突破。Conv-TasNet 的稳定实现最多作为第三个对照，继续在其上做全量替换的边际价值最低。[1]-[3]

## 5. enrollment-conditioned TSE：最匹配当前输入，但受许可证和域差阻塞

X-TF-GridNet 与 WeSep BSRNN/ECAPA 都在网络内部使用辅助音频或 speaker embedding，因此比盲分离更接近“唤醒人音轨提取”。两者共同解决了 PIT 后置选轨的结构性问题，但都没有天然解决 target-absent：训练时若总假设目标存在，目标缺席仍可能输出干扰人或残留语音。

### 5.1 X-TF-GridNet

X-TF-GridNet 的公开数据契约包含 `mix.scp/ref.scp/aux.scp`，其中 `aux` 是目标说话人辅助语音；模型通过固定 speaker embedding 与 adaptive embedding fusion 条件化。作者仓库包含 WHAMR! checkpoint。论文/README 报告基础版 `7.79M` 参数、`68.32 GMAC/s`，Large 版 `12.68M`、`113.24 GMAC/s`。[4]

它当前不适合作为比赛候选，原因不是机制不好，而是来源门失败：仓库没有 LICENSE，GitHub license 字段为空，checkpoint 也没有独立许可证。公开 checkpoint 还是 8 kHz、4 秒、英语 WHAMR! 配置。即使忽略许可，4.5 秒输入的基础版约需 307 GMAC，之后还要运行 FireRed，不适合全量 batch=1。

### 5.2 WeSep BSRNN/ECAPA

WeSep 明确是 TSE 工具包，支持 BSRNN、DPCCN、SpEx+、TF-GridNet、on-the-fly mixture 和 enrollment augmentation。[5] ModelScope 已物化 `bsrnn_ecapa_vox1.tar.gz`，权重数据集标为 Apache-2.0；但固定 WeSep revision `99eca54...` 的根目录没有 LICENSE/COPYING/NOTICE，GitHub API license 为 `null`。部分源文件带 Apache 头，不能替代整个仓库的明确授权。故 V27k 的 `NO_GO_V27K_WESEP_CODE_LICENSE_UNCLEAR_KEEP_V5` 仍成立。

尽管如此，WeSep BSRNN/ECAPA 是当前最值得争取许可证或自行重实现的 TSE 结构。2026 SmartGlasses 普通话多人系统使用 `overlap detection → WeSep BSRNN + ECAPA TSE → 失败回退 → FireRedASR2-AED`。其 Track 2 开发集上，SmartGlasses-adapted TSE 将 tcpCER 从 `24.69%` 降到 `23.64%`；对分离失败增加 dominant-speaker fallback 后进一步到 `22.88%`。在同一前端下，FireRedASR2-AED 为 `21.73%`，优于 Qwen3-ASR-1.7B 的 `22.88%`。该系统 Track 2 官方测试为 `34.04%`、第二名。TSE 约 `27.6M` 参数，完整系统约 `1.532B`。[6]

这篇独立结果与 P0l 指向同一个结论：**强 TSE 必须只处理重叠区域，并保留分离失败回退；全量替换原音频不是正确用法。** 但其 enrollment 长度要求为 5-20 秒，且训练使用官方任务数据；我们的短 wake enrollment 与 target-absent 仍需单独验证，不能直接外推其分数。

## 6. diarization-conditioned 与端到端 TS-ASR：上限更高，工程更重

### 6.1 DiCoW 与 SE-DiCoW

DiCoW 使用 Silence/Target/Non-target/Overlap 帧状态对 Whisper encoder 做 FDDT 或 query-key biasing；SE-DiCoW 又从对话中找目标最活跃片段作为 enrollment，并在各 encoder 层加入 cross-attention。相比 TSE 后接 ASR，它避免把波形伪影直接交给识别器。[7][8]

公开状态比 CALM 完整：`BUTSpeechFIT/DiCoW` 代码为 Apache-2.0，`BUT-FIT/SE-DiCoW` 权重声明为 CC BY 4.0。但默认 DiariZen 模型为 CC BY-NC 4.0，不能原样进入比赛包。仓库推理还会按每个 diarized speaker 复制输入并分别解码，成本随说话人数增长。它基于 Whisper，虽然论文和后续挑战结果显示 multilingual 保留，但没有针对本项目的中文短命令和 RR 证据。

它最有价值的用法不是整套照搬，而是替换默认 diarizer：用已有 wake enrollment + CAM++/轻量 pVAD 生成 target/non-target/overlap soft mask，先做一条单目标 DiCoW pilot。若该 pilot 的中文 CER 不能超过 FireRed 原音频，便无需继续投入。

### 6.2 CALM

CALM 把 ECAPA/RawNet3 speaker embedding 通过 FiLM 注入 WavLM-Large + Conformer ASR，并叠加动态词表 contextual biasing。论文在 LibriSpeech2Mix 将 B-WER `12.7→4.7`，在日语 CSJMix2 eval3 将 B-CER `16.6→8.4`。[9] 它证明“speaker 条件和词语条件联合”是可行的。

但 CALM 当前只适合作为架构参考：没有找到专属官方代码、recipe 或 checkpoint；训练数据为英语/日语，enrollment 为 5 秒或 15 秒；真实 AMI 上 B-WER 改善的同时，总体 WER 从 `37.4` 变为 `39.1`，短句归属和 insertion 是显式风险。其 linguistic branch 还依赖动态 bias vocabulary，而本赛题只提供 wake text，不能把 A 参考命令构成动态词表。

### 6.3 speaker-conditioned FireRed

FireRedASR2-AED 是当前最有价值的中文 backbone：本项目 raw CER 为 `0.3035113541`，SmartGlasses 同前端比较也优于 Qwen3-ASR-1.7B。[6][10] 最合适的长期改造是冻结大部分 FireRed encoder，在中间层加入 enrollment FiLM/cross-attention、soft target activity mask 和 no-target 辅助 head。

阻塞在训练工程，而不是理论：官方仓库截至固定 commit `4e7d9aaf...` 仍只发布权重和推理代码，README 写明 fine-tuning code “coming soon”。因此第一版需要自行编写训练 loop、数据 collator、checkpoint 兼容和 adapter 注入，短期风险高于 TSE + FireRed。

### 6.4 speaker-conditioned Qwen3-ASR

Qwen3-ASR 的工程开放度更好：Apache-2.0 仓库有 0.6B/1.7B 模型和官方全参数 SFT 脚本。[11] 但该脚本每条只接受 `audio + text + optional prompt`，没有 enrollment 音频或 speaker embedding 接口，也没有官方 LoRA、冻结层或 gradient checkpointing 选项。直接把 wake text 写进 prompt 不能提供音色；全参数训练也不适合 12GB 级开发 GPU。

可行的最低成本研究是把 `wake audio + 边界静音 + command mixture` 拼成一个合法单音频输入，用外部混合语音训练 Qwen3-ASR-0.6B LoRA，并在 prompt 中明确“转写与前段唤醒音频同一人的命令”。这个实验能判断模型是否会从同一音频上下文中利用音色，但仍需自行接 PEFT，且必须有大量 target-absent 负例抑制幻觉。它比改 FireRed 更容易训练，却没有 FireRed 当前中文 CER 优势，因此应作为 challenger，而不是主线。

## 7. Cross-branch synthesis

| 方案 | 原生 enrollment | target-absent 能力 | 中文开箱程度 | 许可状态 | 预计接入成本 | 本项目角色 |
| --- | --- | --- | --- | --- | --- | --- |
| SepFormer | 否 | 无 | 有 Aishell1Mix recipe/输出 | 代码清晰，checkpoint 需冻结 | 低至中 | 最快波形质量对照 |
| SuDoRM-RF | 否 | 无 | 无 | 代码/README 历史表述需确认 | 低 | 轻量效率对照 |
| Conv-TasNet | 否 | 无 | 训练方便、现成中文权重弱 | 实现清晰，部分权重受数据限制 | 低 | 传统基线 |
| X-TF-GridNet | 是 | 弱 | 8 kHz 英语 checkpoint | **无明确许可** | 中至高 | 暂停 |
| WeSep BSRNN/ECAPA | 是 | 需额外训练/门 | 有现成权重和中文团队工具链 | **代码许可不清** | 中 | 首选 TSE 结构，先解许可 |
| DiCoW/SE-DiCoW | soft mask/自 enrollment | 取决于 diarizer | Whisper multilingual，中文未专项验证 | 主代码/权重可用，默认 diarizer NC | 高 | 单目标 pilot/架构借鉴 |
| CALM | 是 | 有 VAD head 思路 | 无中文证据 | 无公开实现/权重 | 很高 | 架构参考 |
| speaker-FireRed | 需自研 | 可设计 no-target head | **backbone 最强** | 代码许可清晰，微调代码未发布 | 很高 | 长期主线 |
| speaker-Qwen3-ASR | 需自研 | 需负例训练 | 0.6B/1.7B 中文强 | Apache-2.0，官方 SFT 已发布 | 高 | 中期 challenger |

跨分支最一致的结论有四点：

1. **盲分离模型只能修复波形，不能保护 RR。** target-absent 仍必须由独立 presence gate 负责。
2. **TSE 不能全量启用。** P0l 和 SmartGlasses 都支持 overlap-only/灰区触发和原音频回退。
3. **后端仍优先 FireRed。** 当前本地 raw CER 和独立普通话挑战的同前端比较都支持这一点。
4. **最终指标必须是 ASR CER/RR，而不是 SI-SDRi。** 分离听感或 SI-SDR 提升可以与 ASR 恶化同时发生。

## 8. Open problems and next experiments

### 8.1 立即可做：替换 MossFormer 的一次性中文盲分离对照

先完成 SpeechBrain Aishell1Mix2 SepFormer checkpoint 的固定 revision、SHA256 和权重许可证核验。在不调 A 阈值的前提下，对同一协议比较：

1. FireRed 原音频；
2. 当前 MossFormer + wake 选轨；
3. SepFormer-Aishell1Mix + 同一 wake 选轨；
4. oracle-best-track，仅作为上限诊断。

分层报告 target-only、partial overlap、strong overlap、target-absent；指标为 FireRed CER、选轨身份、单说话人损害率、新增误接受、RTF/P50/P95/VRAM/RSS。若 SepFormer 不能显著减少当前 58 字净劣化，便停止继续枚举盲分离器；SuDoRM-RF 和 Conv-TasNet 只留作效率基线。

### 8.2 首选工程路线：许可清晰的短 enrollment BSRNN-TSE + FireRed

并行向 WeSep 作者请求明确仓库许可证；若不能及时获得，使用许可证清晰的基础组件自行实现 BSRNN-TSE，不能把许可不明代码复制进提交包。训练必须来自外部 speaker/file-disjoint 中文数据，enrollment 桶覆盖实际短 wake 时长，并显式包含：

- clean target-present、顺序双人、部分/强重叠；
- target-absent、wrong enrollment；
- 电视/音乐/长闲聊、混响、低 SIR；
- separation failure 和 target-only identity bypass。

在线链路固定为：

```text
presence gate
  ├─ target absent / uncertain -> V5 决策或空输出
  └─ target present
       ├─ non-overlap / separation uncertain -> FireRed(original)
       └─ strong overlap + reliable TSE -> FireRed(TSE)
                                      └─ selector 低置信 -> FireRed(original)
```

### 8.3 长期路线：FireRed encoder speaker adapter

在 TSE 外部测试通过后，再实现 CALM/SE-DiCoW 风格的 FireRed adapter：冻结 backbone，加入 enrollment FiLM/cross-attention、soft target/non-target/overlap mask、CTC/no-target head。外部训练时注入 pVAD 漏检、误检、边界抖动和短 enrollment，不允许只用 oracle mask。它的目标不是替代 FireRed，而是让 FireRed 在同一 encoder 表示中学会“听谁”。

## 9. Conclusion

RQ1：SepFormer、SuDoRM-RF、Conv-TasNet 都不是目标说话人模型；X-TF-GridNet、WeSep、CALM 和自研 speaker-ASR 才把 enrollment 放进模型。DiCoW 位于两者之间，依赖 diarization/目标帧条件。

RQ2：当前真正接近可运行的是 SpeechBrain SepFormer、SuDoRM-RF、DiCoW/SE-DiCoW 和 Qwen3-ASR；但只有前两者能低成本做波形对照，DiCoW 有非商业 diarizer 依赖，Qwen3 没有 speaker 输入。最匹配的 WeSep/X-TF-GridNet 都被许可阻塞，CALM 没有公开实现，FireRed 没有微调代码。

RQ3：**下一步不应在七个模型中任选一个全量替换，而应先用中文 SepFormer 判断 MossFormer 是否是 58 字净劣化的主因，同时把主工程押在短 enrollment BSRNN-TSE + FireRed + 分离失败回退。** speaker-conditioned FireRed 是长期上限路线；Qwen3-ASR-0.6B LoRA 拼接式 enrollment 是研究 challenger；DiCoW 和 CALM 暂不应成为第一实现。

## References

[1] C. Subakan, M. Ravanelli, S. Cornell, M. Bronzi, J. Zhong, “Attention is All You Need in Speech Separation,” ICASSP, 2021.

[2] E. Tzinis, Z. Wang, P. Smaragdis, “Sudo rm -rf: Efficient Networks for Universal Audio Source Separation,” MLSP, 2020.

[3] Y. Luo, N. Mesgarani, “Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation,” IEEE/ACM TASLP, 2019.

[4] F. Hao, X. Li, C. Zheng, “X-TF-GridNet: A Time-Frequency Domain Target Speaker Extraction Network with Adaptive Speaker Embedding Fusion,” Information Fusion, 2024.

[5] S. Wang, K. Zhang, S. Lin, et al., “WeSep: A Scalable and Flexible Toolkit Towards Generalizable Target Speaker Extraction,” Interspeech, 2024.

[6] X. He, G. Dong, X. Li, M. Chen, F. Zhu, “The tttAI System for the TSA-ASR Task of the SmartGlasses Challenge 2026,” arXiv:2607.17867, 2026.

[7] A. Polok, D. Klement, M. Kocour, et al., “DiCoW: Diarization-Conditioned Whisper for Target Speaker Automatic Speech Recognition,” Computer Speech & Language, 2026.

[8] A. Polok, D. Klement, S. Cornell, et al., “SE-DiCoW: Self-Enrolled Diarization-Conditioned Whisper,” ICASSP, 2026.

[9] M. Shakeel, Y. Fukumoto, C. Maeda, C.-J. Lin, S. Watanabe, “CALM: Joint Contextual Acoustic-Linguistic Modeling for Personalization of Multi-Speaker ASR,” ICASSP, 2026.

[10] K. Xu, Y. Jia, K. Huang, et al., “FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System,” arXiv:2603.10420, 2026.

[11] X. Shi, X. Wang, Z. Guo, et al., “Qwen3-ASR Technical Report,” arXiv:2601.21337, 2026.
