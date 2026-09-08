# 多人语音系统调研 + 现有技术路线图 + 下一步方案

日期：2026-08-28  
性质：**调研与计划**，没有新的 CER/RR。正式默认仍是 `v5_post_block`。  
当前缓存最优（A 诊断，非 B）：`r2g3_raw_fr_challenger`，CER **0.2075**、RR **0.9072**、误接受 **44**、误拒 **118**、Q **0.8498**。  
证据：`D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_RECEIPT.json`

## 1. 结论和下一步

三个系统都对「多人叠音」有用，但**都不能整条替换**当前 MossFormer2 + CAM++/ERes2NetV2 + FireRed/SenseVoice/Paraformer 链路。

| 系统 | 它真正解决的问题 | 对本赛题 | 建议 |
| --- | --- | --- | --- |
| **SD-MTSS**（2022，交大/DKU/OPPO） | 会议里**没有注册音**时，用日志切出单人段当伪 enrollment，再同时抽多人 | 我们**已经有官方唤醒音**；硬伤 69 条是 enrollment 脏/空，不是「没有注册」 | **不训、不换分离器。** 只借鉴「脏注册时改从命令音里自举单人段」 |
| **NVIDIA Multitalker Parakeet**（2025，0.6B） | 日志活动当 speaker kernel，**不需要声纹注册**，叠音各开一个 ASR 实例 | 训练偏英文会议；中文短指令未证明；每人数一份实例，显存和 batch=1 效率差 | **先 20 条中文烟测**，不过关就停。过关才当灰区文本池，不换门控 |
| **MOSS-Transcribe-Diarize**（2026，0.9B，即用户说的 Transcribe-D） | 一次出带 `[S01]` 的长音频转写 | 中文会议 CER 公开数字强；输出是**匿名说话人**，不是「唤醒那个人」；为长会议设计，我们是短指令 | **灰区文本池优先候选。** Apache-2.0，可离线。必须用 CAM++ 把 `[Sxx]` 对齐到唤醒人 |

**下一步第一刀（可执行，仍不改正式入口）：** 对 **118 条剩余误拒 + 已接受但仍像垃圾的句子** 做隔离 GPU 烟测：只加 **MOSS-Transcribe-Diarize** 作为第三路文本，用唤醒 CAM++ 选说话人段，领域分 ≥0.55 才覆盖当前句。NVIDIA 只跑 20 条中文冒烟。SD-MTSS 不引入权重。

停条件见第 7 节。目标仍是 Q 往 0.9 走，RR≥0.90（误接受 ≤47）。

---

## 2. 现有技术路线（现在实际在跑什么）

两条入口不要混：

1. **正式默认**：`run_final.ps1 -Profile v5_post_block` → SenseVoice + CAM++ + 校准灰区 + post-ASR block。A 上 CER 0.394 / RR 0.930。
2. **B 提交包 / 当前研究主链**：`submission/r2g4_track/`，profile 名是 `r2g3_track_fixed`。下面这张图画的是这条，外加已经封存、尚未进 runtime 的缓存规则（灰区填空、领域选句、Raw FireRed challenger）。

```mermaid
flowchart TB
  subgraph IN["官方输入（推理可读）"]
    W["唤醒音频"]
    WT["唤醒文本"]
    C["待识别音频"]
  end

  subgraph SEP["① 分离  ClearVoice MossFormer2_SS_16K  双轨"]
    W --> SEPW["唤醒切窗 → 双轨"]
    C --> SEPC["命令切窗 → 双轨"]
  end

  subgraph ENR["② 目标人 enrollment"]
    SEPW --> ASR_W["轨上 ASR 覆盖唤醒词"]
    ASR_W --> CAR["coverage_top1 载体轨"]
    CAR --> EMB["CAM++ + ERes2NetV2 原型"]
    WT --> ASR_W
  end

  subgraph GATE["③ 门控  G3=0.45"]
    SEPC --> EMBC["命令轨 embedding"]
    EMB --> SCORE["余弦分 / 邻窗证据"]
    EMBC --> SCORE
    SCORE --> G3{"分 ≥ 0.45 ?"}
  end

  subgraph ASR["④ 多引擎 ASR 文本池"]
    SEPC --> FR["FireRed AED 优先"]
    SEPC --> SV["SenseVoice"]
    SEPC --> PF["Paraformer"]
    C --> RAW["Raw 混音 FireRed<br/>仅 junk 句 challenger"]
  end

  subgraph SEL["⑤ 选句 + 拒识"]
    G3 -->|否| GRAY["灰区：adj≤2 或 W2 分差<br/>或 G1 领域分≥0.7 才填"]
    G3 -->|是| POOL["FireRed 簇 → 领域语法最高句<br/>→ 词典纠正"]
    FR --> POOL
    SV --> POOL
    PF --> POOL
    RAW --> CHAL["轨文本像垃圾且 Raw 领域分≥0.55"]
    POOL --> CHAL
    GRAY --> OUT
    CHAL --> OUT["输出一句或空"]
  end

  subgraph FB["失败回退"]
    OUT -->|单条失败| V5["V5 clean 无 A 词典"]
  end
```

**模块对应（谁干什么）**

| 块 | 现在用的模型 | 已经试过、不要再当主方案 |
| --- | --- | --- |
| 分离 | MossFormer2 2.0s 双轨 | V32 BSRNN TSE **NO_GO**；raw 1.2s 裁剪 enrollment **STOP** |
| 声纹 | CAM++ + ERes2NetV2 | V28 外部 presence full-gate **NO_GO**（复杂召回 0.768，FPR 上界 >1%） |
| ASR | FireRed / SenseVoice / Paraformer | 无过滤 full 池会把 CER 打坏；Qwen 本轮不进 scaffold |
| 门 | G3 0.45 | 再降阈值会吃光误接受预算（现在 44/47） |
| 选择 | 领域语法 + junk→Raw | V5 句法填空 RR 贴 0.90，否决 |

缓存规则目前只在 `tools/r2g3_gray_firered_replay.py` 里封存，**还没写进** `r2g4_runtime.py`。

---

## 3. 三个系统分别是什么，怎么接到上图

### 3.1 SD-MTSS：日志感知的多目标提取

- 论文：Zeng, Suo, Wan, Li, *Simultaneous Speech Extraction for Multiple Target Speakers under the Meeting Scenarios*，arXiv:2206.08525（2022；期刊版交大学报 2026, 31(2)）。
- 结构：TS-VAD 日志 → 从**同一段长录音**里切单人段当参考 → SpEx+ 骨架的 **MTSS** 同时估计多人 mask，且 mask 和约束为 1（同一帧能量互相挤）。
- 公开数字：WSJ0-2mix-extr 相对 SpEx+ 约 +1.38 dB SDR；AliMeeting 说话人相关 CER **相对降 19.2%**。
- 卖点：**不需要会前注册音**。这是会议设定。
- 对本赛题：官方已经给了唤醒音。MossFormer2 也是「注册 → 抽目标」。SD-MTSS 有价值的地方只有：**唤醒轨已经脏了（硬伤 69）时，改从命令音自己的单人段自举**，而不是再裁 1.2s raw 唤醒。
- 工程现实：没有现成可下载的竞赛级权重和离线包，要从 SpEx+ + TS-VAD 重搭，周期长于本赛剩余窗口。近年更该看的同思路开源件是 **NVIDIA Sortformer / Streaming Sortformer**（2024–2025）和 **PixIT**（2024，日志+分离联合），而不是复现 2022 训练。
- **接入点**：上图 ② enrollment 的失败分支，不是换 ① 的 MossFormer2。

### 3.2 NVIDIA Multitalker Parakeet streaming 0.6B

- 权重：`nvidia/multitalker-parakeet-streaming-0.6b-v1`；论文 Wang et al. 2025, arXiv:2506.22646（self-speaker adaptation）。配套日志：`nvidia/diar_streaming_sortformer_4spk-v2.1`。
- 做法：每个说话人一份 FastConformer 实例，把该人的 **SAD/日志活动**打成 speaker kernel 注入编码器；**不用声纹、不用 enrollment**。叠音时各实例盯一个人。
- 公开数字（英文会议 cpWER，含叠音，延迟约 1.12s）：AMI IHM 21.26、AMI SDM 37.44、CH109 15.81、Mixer6 23.81。单人模式英文榜平均约 7.4 WER。
- 训练数据：AMI、NOTSOFAR、Fisher、LibriSpeech 等，**以英文为主**。
- 许可：NVIDIA Open Model License（可商用条款，提交前仍要人工核对赛方模型白名单）。
- 对本赛题的冲突：
  1. 中文智能家居短指令没有公开 CER。
  2. 输出是「每人一条转写」，仍要选「唤醒那个人」——等于还要 CAM++ 或覆盖唤醒词。
  3. 人数×0.6B + Sortformer，和已有 MossFormer+三 ASR 叠在一起，batch=1 效率 20% 权重会很难看。
- **接入点**：上图 ④ 文本池的灰区旁路，或 ③ 的「无干净 enrollment」旁路。禁止替换 G3。

### 3.3 MOSS-Transcribe-Diarize 0.9B（MOSS-Transcribe-D）

- 报告：MOSI.AI, arXiv:2601.01554（2026）；HF `OpenMOSS-Team/MOSS-Transcribe-Diarize`；Apache-2.0。
- 结构：Whisper-Medium 编码器 + Qwen3-0.6B 风格解码器，一次出 `[start][Sxx]文本[end]`。支持热词。为 **最长约 90 分钟** 会议/播客设计。
- 公开中文相关数字（越低越好）：

| 集合 | CER | cpCER |
| --- | ---: | ---: |
| AISHELL-4 | 14.84 | 15.83 |
| AliMeeting | 24.86 | 22.17 |
| 播客 | 5.97 | 7.37 |

Pro 版更好，但是线上模型，竞赛离线不可用。

- 对本赛题：
  - **优点**：中文、开源、热词可塞领域词、可当「混音上的说话人分段转写」，补 MossFormer 抽错轨时 FireRed 读到别人的问题。
  - **缺点**：`[S01]` 不是身份；短指令上可能整段当成一个人或乱切；0.9B 生成式，延迟高于 FireRed AED；AliMeeting CER 24.86 是会议口径，**不能直接和本赛 0.207 比**（分母、拒识、领域都不同）。
  - 正确用法：对命令混音出多段 → 每段 CAM++ 对唤醒原型 → 只保留最近的一段文本 → 再走现有领域分门槛。
- **接入点**：上图 ④ 与 ⑤ 之间，和 Raw FireRed challenger 并列，**只覆盖非空垃圾句或硬伤空输出里「混音上其实有字」的子集**。

---

## 4. 其他可替换「当前模型一块」的方案

按块列，全部是 2023 年后能拿到权重或强开源的，不替代整条链。

| 当前块 | 可替代/可并联 | 和本赛对应 | 优先级 |
| --- | --- | --- | --- |
| MossFormer2 分离 | USEF-TSE（2024，免说话人 embedding 的提取）；PixIT（2024）；Streaming Sortformer + 掩蔽 | 有唤醒音时 USEF 仍吃 enrollment，比 SD-MTSS 更贴；PixIT/Sortformer 适合脏注册自举 | 中：仅 69 硬伤失败后再考虑 |
| CAM++ 确认 | 已并联 ERes2NetV2；Wespeaker / 3D-Speaker 同类 | 再换嵌入模型对 0.45 门是新校准，容易打 RR | 低：不要本轮重校准全 A |
| SenseVoice 主 ASR | FireRed 已是轨上优先；Paraformer 已在池里 | 主矛盾不是缺第四个通用 ASR | 低 |
| FireRed 选句 | MOSS-T-D 热词转写；Qwen 语义（历史 scaffold 全拒） | Qwen 本轮继续排除；MOSS 热词比 Qwen 便宜 | 高：灰区池 |
| 无注册门 | NVIDIA Multitalker；Sortformer SAD | 负样本也会被「有人在说话」放行，必须绑唤醒匹配 | 中：20 条烟测后决定 |
| 前端增强 | ClearVoice 已有；V32 BSRNN **NO_GO** | 不再开新 TSE 训练 | 停 |

文献对应（给方法建议用）：SpEx+ / TD-SpeakerBeam 是「注册提取」老骨架；ClearVoice MossFormer2（2024 前后工业分离）是我们正在用的；CAM++（2023）、ERes2NetV2（2023/24）是确认；FireRedASR2（2025）是中文 ASR；Sortformer（Interspeech/ICML 线 2024–25）和 Multitalker Parakeet（2025）是「日志条件 ASR」；MOSS-T-D（2026）是端到端 SATS。

---

## 5. 和当前残差怎么对上

当前 Q=0.8498 的错字结构不变：

- 误拒 118 条，大约 776 字。其中 **69 条 G1 也没字** → 换选句无效，需要**另一种声学前端或混音 ASR**。
- 已接受仍错大约 1198 字。Raw challenger 已经用 36 句换回 144 字。下一块是「轨垃圾但 Raw 领域分不够 / 正确答案在别人轨或混音 SATS 里」。

三个系统各自打哪：

```text
69 硬伤空输出  →  混音 SATS（MOSS）或 日志自举提取（Sortformer 思路，不是重训 SD-MTSS）
已接受垃圾句   →  MOSS 段对齐 或 继续收紧 Raw/轨簇（已做一刀）
负样本 44/47   →  任何「不看唤醒身份」的 diarization-ASR 都可能误放，必须 CAM++ 对齐
```

到 Q=0.9：RR 不动时，大约还要再抠 **950 错字**。118 全救也不够。新模型如果只救误拒、把 FA 从 44 打到 48，Q 会先被 RR 一票否决。

---

## 6. 流程图：现有链 + 建议插入点（不要整段替换）

```mermaid
flowchart LR
  subgraph NOW["保持不动"]
    MF["MossFormer2"]
    SPK["CAM++ / ERes2NetV2"]
    G3["G3 = 0.45"]
    FR["FireRed 优先选句"]
  end

  subgraph ADD["只加灰区，失败回退现系统"]
    MOSS["MOSS-T-D<br/>混音 → 分段文本"]
    ALIGN["CAM++ 对齐 [Sxx] 到唤醒"]
    NV["NVIDIA Multitalker<br/>20 条中文烟测"]
    BOOT["脏 enrollment：命令音<br/>单人段自举（Sortformer 思路）"]
  end

  MF --> SPK --> G3 --> FR
  G3 -->|"硬伤空 / 轨 junk"| MOSS --> ALIGN
  ALIGN -->|"领域分 ≥0.55"| FR
  G3 -.->|"烟测失败则删除"| NV
  SPK -.->|"69 条注册失败"| BOOT
```

---

## 7. 下一步方案（落盘执行单）

**原则：** 不改 `src/infer.py`、`run_final.ps1`、`r2g4_runtime.py`。新代码只放 `tools/` + 本计划。权重下到 `D:/XH-202615_external_models`，不要写进 `D:/XH-202615_submission_models_r2g3`。

### 刀 A（CPU，当天，无新模型）

从已封存 hyp 里列出：当前 challenger 仍错、但 full 池或 raw 里有更高领域分的句子。只收紧规则，不引入 NVIDIA/MOSS。  
成功：错字再降且 FA≤47。失败：记下剩余 ID，供刀 B 用。

### 刀 B（GPU 烟测，小集合）

集合：118 误拒 + 刀 A 列的垃圾已接受句，上限约 200 条，**不要全 A**。

1. 装隔离环境，拉 `OpenMOSS-Team/MOSS-Transcribe-Diarize`。离线推理，热词用现有领域实体（不是 A 标签词典）。
2. 每条命令混音出分段 → CAM++ 对冻结唤醒原型 → 取最近一段。
3. 与当前 challenger 文本比：正样本错字是否下降；负样本是否新放行。
4. 另抽 **20 条中文命令**（10 正 10 负）跑 NVIDIA Multitalker + Sortformer。若乱码/英文幻觉/空 → **停 NVIDIA**。

**刀 B 停条件（任一即停该模型）：**

- 负样本新误接受 >3 的外推风险（本子集 FA 增量按比例会突破 47）。
- 正样本 118 里可用非空且领域分≥0.55 的不足 15 条。
- batch=1 单条 > 现 FireRed 轨推理的 3 倍且没有质量增益。
- 需要联网或 `trust_remote_code` 无法内网封存。

### 刀 C（仅刀 B 过门才做）

把 MOSS 段对齐写成 `tools/` replay，叠在 `raw_challenger` 上，封新 receipt，**不覆盖** `r2g3_raw_fr_challenger_RECEIPT.json`。全 A 只评估一次。

### 明确不做

- 重训 SD-MTSS / SpEx+。
- 用 NVIDIA 或 MOSS 替换 MossFormer2 或 G3。
- 下调 G3。
- 空输出无身份对齐就填 SATS 全文（会把别人的话写进正负样本）。
- 把本文件数字写成 B 成绩或已跑指标。

### 成功后的工程位置

若全 A 相对 0.8498 升 Q 且 RR≥0.90：再考虑是否迁入隔离 profile。迁 runtime 之前必须真实 batch=1 资源烟测。正式默认仍是 V5，直到用户明确改入口。

---

## 8. 引用（核实过的入口）

- SD-MTSS：https://arxiv.org/abs/2206.08525
- NVIDIA Multitalker：https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1 ；arXiv:2506.22646
- Sortformer：arXiv:2409.06656
- MOSS-Transcribe-Diarize：https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize ；arXiv:2601.01554
- USEF-TSE：arXiv:2409.02615
- PixIT：arXiv:2403.02288
