# 按链路检索外部成果：复盘与下一步优化

日期：2026-08-29  
性质：**文献与公开实现复盘 + 优化计划**。本文没有新的全 A CER/RR，不改 `v5_post_block`，不声称测试集 B。  
检索工具：arXiv / ISCA / GitHub / Hugging Face / ModelScope 公开页；对照仓库已冻结 STOP/NO_GO。部分检索串行完成，Whisper prompt-tuning 一篇二次检索失败，不引用未核到的细节。  
前作：`docs/target_speaker_stack_options_survey_2026-08-16.md`（机制分类仍成立）。本文补 08-28/29 实验结局，并按**现网六段链路**重排「还能动什么」。

当前 A 诊断（缓存，非 B）：`20260829_empty_u1_rescue`  
CER **0.1963** / RR **0.9072** / 错字 **1867** / 误接受 **44** / 等权 Q **0.855**。  
仓库脚本仍是 V5：CER 0.3940 / RR 0.9304。  
B 工作区配置已开 empty-U1；failover 打出的 tar 仍是 `20260828_firered_no_maxdomain`（Q 0.852）。

等权综合分 `0.5*(1-CER)+0.5*RR`。榜上 Overall≥0.9 的只有 CER≈0.13 且 RR≈0.96 那一档；靠选句和拧门到不了。

---

## Abstract

本赛题输入已有唤醒音频与唤醒文本，缺的是「从命令混音里抽出那个人再认中文短指令，且目标不在时保持空」。2023 年以来公开系统把这件事拆成四类：盲分离后选轨、enrollment 条件 TSE、帧级条件 TS-ASR、端到端个性化 ASR。现网已经把第一类做到缓存 Q 0.855；第二类被许可和「没有可用 16 kHz 中文预训练」挡住；第三类用自制掩码跑过 DiCoW，中文乱码 STOP；第四类没有可进包的微调代码。外部独立系统（SmartGlasses 2026 的 tttAI）用的是「重叠才 TSE + 失败回退原音频 + FireRedASR2-AED」，与本仓库 08-16 结论一致。下一步不应再换盲拆骨干或再挖文本池，而应做 **灰区/重叠才触发、许可清晰的音频 enrollment TSE，失败回退现网 FireRed**。ClearVoice 公开 TSE 是音视频模型，不能当音频注册用。

---

## 1. 问题（RQ）

- **RQ1**：现网六段链路（分离、注册、门控、ASR、选句、空拒救援）各自对应哪些 2023 年起的公开系统？哪些已经在本仓库停过？
- **RQ2**：要冲等权 Q≥0.9，外部成果里还有没有「开箱权重大、许可可进 B 包、吃短唤醒、能处理目标缺席」的整段替换？
- **RQ3**：若没有整段替换，最小下一刀应插在哪一段、覆盖哪些样本、何时停？

---

## 2. 现网链路与残差（复盘，不是新成绩）

```text
唤醒/命令混音
  → ① MossFormer2-SS 双轨（2s/1s）
  → ② 唤醒 coverage_top1 → CAM++ / ERes2NetV2 原型
  → ③ G3=0.45；灰区 [0.42,0.45) 邻窗≤2 仍解码
  → ④ 轨 FireRed 优先 + SenseVoice/Paraformer 池 + junk 才 Raw FireRed
  → ⑤ 关领域抢句
  → ⑥ 空输出且原分<0.36：短窗能量选轨 U1 救援（挡空调温度 /「我想听」无播放）
  → 失败回退无 A 词典 V5
```

相对 08-28 冻结（错字 1935、误拒 118），U1 只填了 10 条正样本空拒（−68 字），误接受仍 44。还剩：

| 桶 | 量级 | 含义 |
| --- | --- | --- |
| 池内有对句没选上 | ~91 条 / 381 字 | 选句；08-29 junk→PF/SV 更差 |
| 池内没有更好句 | ~150 条 / ~439 字 | **要新声学** |
| 硬伤空（轨上没字） | 原 69 条，U1 吃掉好救的 10 条 | 盲拆失败 |
| 误放 44 | 30 条分已过 0.45 | 加严门 S12：少 2 误放、多 97 错字 |

神谕选句 + 打掉池顶 ≈ Q 0.90 且 RR 不动。所以优化目标是池顶和硬伤，不是 RR。

---

## 3. 分类轴

按「目标人身份从哪进模型」分，不按发文年份：

1. 盲分离 + 后选轨（现网 ①②）
2. 注册音频进分离网的 TSE（缺）
3. 帧级掩码进 ASR 的 TS-ASR（试过，STOP）
4. 端到端个性化 ASR（无现成微调）

---

## 4. ① 分离：MossFormer2-SS 该不该换

**现网：** ClearVoice `MossFormer2_SS_16K`。论文：Zhao 等，*MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation*，ICASSP 2024（arXiv:2312.11825）。工具包：Zhao 等，*ClearerVoice-Studio*，Interspeech 2025。代码 Apache-2.0。固定两路、置换不变，**不读唤醒是谁**。三人同时或窗里没有目标人，是结构上限，不是窗长没调好。

**08-16 已写、failover 仍没跑的对照：** SpeechBrain SepFormer（Subakan 等，ICASSP 2021）有 Aishell1Mix 中文 recipe。它仍是盲拆，只能回答「换分离器能否少伤害 FireRed」，不能回答拒识。S07 因许可/镜像被 SKIP。

**不要做：** 全量换成另一套盲拆当冲 0.9 的主刀。P0l 已表明分离轨 FireRed 可以改善也可以变差。SuDoRM-RF / Conv-TasNet 更旧、8 kHz 英语权重大，边际更低。

**可做（诊断，半天到一天）：** 只在池顶 150 + 硬伤子集上，同一选轨规则对比 MossFormer vs SepFormer-Aishell1Mix vs 原混音，看 FireRed 错字，不调 G3。若净改善 <30 字，停止枚举盲拆。

---

## 5. ①′ TSE：唯一量级对得上，开箱几乎没有

这是冲 0.9 的主缺口。身份在网络内部，不再 PIT 后猜轨。

| 系统 | 年份 | 输入契约 | 许可 / 权重 | 对本赛题 | 裁决 |
| --- | --- | --- | --- | --- | --- |
| WeSep BSRNN+ECAPA | Interspeech 2024 | mix + enrollment 音频 | 权重数据集标 Apache-2.0；**仓库无 LICENSE**（V27k NO_GO） | 最贴短指令 TSE 接口 | **禁止拷源码进镜像**；结构可自研 |
| X-TF-GridNet | 2024 | mix + aux | 仓库无明确 LICENSE；8 kHz 英语 | 机制对，门禁不过 | 暂停 |
| USEF-TSE | arXiv:2409.02615 | 注册波形，免声纹 embedding | GitHub **CC BY-NC 4.0** | 脏注册时比 CAM++ 向量更吃上下文 | **不能进 B 包** |
| USEF-TP（TSE+pVAD） | arXiv:2501.03612 | 同上 + 个人 VAD | 同族 | 可借鉴「抽人和是否在说话一起做」 | 权重/代码 NC 则同样不能进包 |
| ClearVoice AV_MossFormer2_TSE | 2024–2025 | **视频+人脸** | Apache 工具包 | 赛题无视频 | **不可用** |
| ClearVoice 音频 TSE（8 kHz SpEx+） | 文档仍写 Sub-Task 1 | 参考语音 | 维护者 2025-03 称近期不发大数据预训练；issue #149 称代码里模型已不见 | 8 kHz、WSJ0-2mix、泛化差 | **不要当 16 kHz 中文主模型** |
| SpeakerBeam / TD-SpeakerBeam | 2019–2020 | enrollment | 教程代码，无现成 16 kHz 中文大权重 | 结构祖先 | 只作实现参考 |
| mellonella 硬门控 | 2026 | VAD+SV 帧门 | Apache 组件拼接 | 等价「像目标人才放行」 | 本仓库 CAM++ 切段已 STOP（913→934 字） |

**外部做成样本（不是我们的分）：** He 等，*The tttAI System for the TSA-ASR Task of the SmartGlasses Challenge 2026*，arXiv:2607.17867。普通话多人：重叠区 WeSep+ECAPA TSE，不可靠则占优说话人回退，后端 FireRedASR2-AED。Track 2 官方 tcpCER 34.04%、第二名。他们的注册更长（会议段），不能外推到本赛题 1 秒级唤醒，但级联形状可抄：**重叠才抽、失败回退、FireRed 认**。

**结论：** 没有「下完权重就能进 Docker」的 16 kHz 中文音频 TSE。主工程是 **自研短注册 BSRNN/USEF 结构 + 外部 speaker-disjoint 数据**，或拿到 WeSep 仓库 SPDX 后再用其推理（仍不要把不明 LICENSE 的树打进包）。

---

## 6. ② 注册：CAM++ / ERes2NetV2 / 短窗 U1

| 系统 | 文献 | 现网用法 | 还能否挖 |
| --- | --- | --- | --- |
| CAM++ | Wang 等，Interspeech 2023，arXiv:2303.00332；3D-Speaker 工具包 | G3 与 U1 | 换 ECAPA/min 已 STOP |
| ERes2NetV2 | Chen 等，Interspeech 2024；强调 2–3 秒短句 | 与 CAM++ 平均 | 单用 ERes 误放变多，已停 |
| 短有效区 MossFormer | 与 ① 同一模型 | empty-U1：词长窗补零到 2s | 全量 U1 换门 S04 STOP（盯梢 11 条会过 0.45）；只救空输出已做成 |
| W2 双尺度 | 缓存分差 | **runtime 未进** | 最多贴近缓存，不是 0.9 |

脏唤醒（硬伤里约 39 条 carrier=0）可借鉴 SD-MTSS（Zeng 等，2022）「从命令音自举单人段」，**不训、不换默认分离器**，只给 TSE/U1 垫注册。单独做不够 0.9。

---

## 7. ③ 门控：不要再拧 0.45

V28 外部 presence full-gate：**复杂目标召回约 0.768&lt;0.90，absent FPR 上界 &gt;0.01，NO_GO**。S12 灰区邻窗 2→1：误接受 44→42，错字 1935→2032。U1 灰区 `[0.36,0.45)`：错字 −111，误接受 46，Q 几乎不动。

Personal VAD（USEF-TP）理论上能代替「整句余弦」，但许可与中文短指令证据都不够，且切段 FireRed 已 STOP。门保持 G3=0.45；新声学只覆盖**已经决定要写或硬空**的子集，禁止靠降门救误拒。

---

## 8. ④ ASR：FireRed 继续当认字骨干

| 系统 | 文献 | 本仓库 | 还能否挖 |
| --- | --- | --- | --- |
| FireRedASR / FireRedASR2-AED | Xu 等，arXiv:2501.14350；FireRedASR2S，arXiv:2603.10420 | 轨上主识别；公开普通话 CER 强 | **不要换掉**。官方微调代码仍未作为可复制训练入口 |
| SenseVoice-Small | FunAudioLLM，arXiv:2407.04051 | 文本池 | junk 替换已更差 |
| Paraformer | Gao 等，Interspeech 2022（早于 2023，仅作现网组件） | 文本池 | 同上 |
| Fun-ASR-Nano | An 等，arXiv:2509.12508 | 轨上烟测 | 子集少 155 字，盯梢 +5 误放，**STOP** |
| Qwen3-ASR 0.6B/1.7B | Shi 等，arXiv:2601.21337，Apache-2.0 | 混音烟测 | 覆盖后错字升、盯梢 +5，**STOP**。论文强调噪声/会议，**不是目标人 ASR** |

无身份混音再换更大 ASR，只会把干扰人听得更清楚，RR 先破。Qwen3-ASR 若再试，必须接在 **TSE 或可靠切段之后**，且盯梢误放门与 08-28 相同（全库最多再放 3 条）。

CoT/RL 的 TS-ASR（*Thinking in Cocktail Party*，arXiv:2509.15612）是研究线，无可用比赛权重，不排进 GPU 队列。

---

## 9. ④′ TS-ASR：DiCoW 家族

| 系统 | 文献 | 条件信号 | 本仓库 |
| --- | --- | --- | --- |
| Target Speaker ASR with Whisper | Polok 等，ICASSP 2025 | 日志帧状态 | 思想来源 |
| DiCoW | Polok 等，CSL 2026；arXiv:2501.00114 | STNO 掩码 + FDDT | v3.3 + 自制 CAM++ 掩码：**中文乱码 STOP** |
| SE-DiCoW | arXiv:2601.19194 | 自举目标段 + 交叉注意 | 默认可依赖 DiariZen（CC BY-NC），不能原样进包 |
| CALM | Shakeel 等，ICASSP 2026 | 声纹 FiLM + 动态词表 | 无公开权重；动态词表不能用 A 命令表 |

再开 DiCoW 必须同时满足：不用 DiariZen、中文探针不再乱码、只打池顶/硬伤、盯梢误放≤2。08-28 自制掩码已经失败，**默认不再重跑**，除非换官方兼容的帧条件且有中文正例探针。

---

## 10. ⑤⑥ 选句与空拒：挖干了

关领域抢句优于开。junk→Paraformer/SenseVoice 错字 +7～14。开放 Qwen 裁判误接受 337（V42b）。empty-U1 过滤后填 10 正 0 负；不过滤误接受 53。

选句 381 字最多做成「三引擎文本完全一致才替换」。预期几十个字，给主路补，不当主刀。W2 进 runtime 是工程补齐，不是 0.9。

---

## 11. 跨段综合

RQ2 的答案：**没有**同时满足「短中文唤醒、目标可缺席、许可可进 B、开箱 16 kHz 权重」的整包。空缺只能用级联补：现网门控保留，重叠/硬伤才上 TSE，失败回退轨 FireRed。

与 08-16 调查相比，08-28/29 新增的否决是：DiCoW 自制掩码、SATS、Qwen3 混音、CAM++ 切段、Fun-ASR-Nano、全量 U1 换门、灰区加严。ClearVoice 音频 TSE 预训练路径比 08-16 更差（模型缺失/不计划大模型）。USEF-TSE 有代码和 HF 权重，但 NC。

---

## 12. 接下来怎么优化（看结果前写死）

正式默认仍是 `v5_post_block`。B 只改 `submission/r2g4_track/config/r2g4.json` 的 `iteration_id` / `postprocess`。G3=0.45 不降。误接受预算：现 44，全库 ≤47。

### 刀 0 · 提交工程（无新模型）

failover tar 是旧迭代。若近期交 B：按 empty-U1 打**新文件名** tar，禁止覆盖 `魏凡轶.tar`。这不提高 A 上的 0.855，只避免交错过期包。

### 刀 1 · 主刀：灰区/硬伤上的音频 enrollment TSE（预计数日，含许可）

对应 WeSep / tttAI / USEF 的「抽人」而不是再盲拆。

1. 许可：不复制 WeSep 源码。要么作者给 SPDX，要么用 Apache 组件自写 BSRNN+ECAPA 推理（ModelScope 权重数据集曾标 Apache-2.0，仍要冻结 SHA256 与使用条款）。USEF 权重 CC BY-NC，**研究可本地听，不进提交镜像**。
2. 覆盖：仅 池顶 150 + 剩余硬伤 + 盯梢 40（与 08-28 TS-ASR 计划同一名单）。非重叠已放行句走现网。
3. 失败：SI-SDR/听感变好但 FireRed 错字不降，或盯梢新误放 ≥3，或正样本有效覆盖 &lt;20 → STOP，B 包不动。
4. 做成：`FA_w≤2` 且少的错字 `Δ≥max(30, 40×FA_w)`（与 08-28 切段门相同）。通过后再全 A 封存一次。
5. 在线形状：

```text
现网 G3 决定写/空
  已接受且非 junk → 不动
  junk 或硬空或强重叠灰区 → TSE(唤醒短窗, 命令混音)
       可靠 → FireRed(抽出波形)，领域≥0.55 且非 junk 才覆盖
       不可靠 → 现网文本或空
```

### 刀 2 · 辅刀：盲拆对照（刀 1 权重未就绪时）

SepFormer-Aishell1Mix，同一 219 条。只回答 MossFormer 伪影是不是池顶主因。不进默认。S07 以前 SKIP 的是「进镜像」；本刀隔离目录即可。

### 刀 3 · 不要做

降 G3、关灰区、领域抢句、junk 换引擎、混音 Qwen3/SATS/Fun-ASR-Nano、DiCoW+自制掩码重跑、1.2s 只裁不拆、AV-TSE、把 NC 权重打进 Docker、用硬伤名单当在线特征（Q 0.859 那刀）。

### 刀 4 · 长期（刀 1 做成之后）

冻结 FireRed encoder，加 enrollment cross-attention / 软 STNO（CALM、SE-DiCoW 的结构，不用它们的 NC 日志器）。官方 FireRed 微调代码未发布，工作量大，排在 TSE 证明「抽出的波形 FireRed 能少错字」之后。

---

## 13. 回答 RQ

**RQ1：** 六段都有 2023+ 对应系统；分离/声纹/FireRed 已是近作；TSE 与 TS-ASR 是文献主攻，但本仓库能跑通且过门的只有盲拆+选轨+U1。其余按第 4–10 节停或禁。

**RQ2：** 没有开箱可进包的整段替换。最接近的 WeSep 卡在代码许可；ClearVoice TSE 是视频；USEF 是 NC；DiCoW 中文已 STOP。

**RQ3：** 下一刀插在「G3 之后、FireRed 之前」，只打池顶和硬伤，做许可干净的 enrollment TSE + 回退。提交侧先把 empty-U1 打成新 tar。综合分 0.9 仍取决于这一跳是否真能吃掉约 400 字池顶；吃不到就把目标改成守住 0.85 并交对包，不要再烧后处理。

---

## References

1. S. Zhao et al., “MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation,” ICASSP, 2024. arXiv:2312.11825.  
2. S. Zhao et al., “ClearerVoice-Studio: Bridging Advanced Speech Processing Research and Practical Deployment,” Interspeech, 2025.  
3. H. Wang et al., “CAM++: A Fast and Efficient Network for Speaker Verification Using Context-Aware Masking,” Interspeech, 2023. arXiv:2303.00332.  
4. Y. Chen et al., “ERes2NetV2: Boosting Short-Duration Speaker Verification Performance with Computational Efficiency,” Interspeech, 2024.  
5. K. Xu et al., “FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration,” arXiv:2501.14350, 2025.  
6. K. Xu et al., “FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System,” arXiv:2603.10420, 2026.  
7. Z. Gao et al., “Paraformer: Fast and Accurate Parallel Transformer for Non-autoregressive End-to-End Speech Recognition,” Interspeech, 2022.  
8. FunAudioLLM, “FunAudioLLM: Voice Understanding and Generation Foundation Models…,” arXiv:2407.04051, 2024.（SenseVoice）  
9. K. An et al., “Fun-ASR Technical Report,” arXiv:2509.12508, 2025.  
10. X. Shi et al., “Qwen3-ASR Technical Report,” arXiv:2601.21337, 2026.  
11. S. Wang et al., “WeSep: A Scalable and Flexible Toolkit Towards Generalizable Target Speaker Extraction,” Interspeech, 2024.  
12. B. Zeng et al., “USEF-TSE: Universal Speaker Embedding Free Target Speaker Extraction,” arXiv:2409.02615, 2024.  
13. B. Zeng et al., “Universal Speaker Embedding Free Target Speaker Extraction and Personal Voice Activity Detection,” arXiv:2501.03612, 2025.  
14. A. Polok et al., “DiCoW: Diarization-Conditioned Whisper for Target Speaker Automatic Speech Recognition,” *Computer Speech & Language*, 2026. arXiv:2501.00114.  
15. A. Polok et al., “SE-DiCoW: Self-Enrolled Diarization-Conditioned Whisper,” arXiv:2601.19194, 2026.  
16. A. Polok et al., “Target Speaker ASR with Whisper,” ICASSP, 2025.  
17. X. He et al., “The tttAI System for the TSA-ASR Task of the SmartGlasses Challenge 2026,” arXiv:2607.17867, 2026.  
18. C. Subakan et al., “Attention is All You Need in Speech Separation,” ICASSP, 2021.（SepFormer 对照）  
19. K. Žmolíková et al., “SpeakerBeam: Speaker Aware Neural Network for Target Speaker Extraction in Speech Mixtures,” IEEE JSTSP, 2019.  
20. 本仓库：`docs/target_speaker_stack_options_survey_2026-08-16.md`；`docs/v27k_wesep_source_gate_report_2026-08-10_corrected.md`；`docs/xh202615_r2g3_living_freeze_2026-08-28.md`；`submission/r2g4_track/compatibility/living_iteration_20260829_empty_u1_rescue.json`。
