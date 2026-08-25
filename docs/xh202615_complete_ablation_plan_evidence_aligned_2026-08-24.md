# XH-202615 完整消融实验计划（证据校准版）

日期：2026-08-24  
状态：`EVIDENCE_ALIGNED_PLAN_NOT_RUN`  
来源：用户提供的 476 行《完整消融实验计划文档》  
正式默认：`run_final.ps1 -Profile v5_post_block`

> 本文是对原计划的结构重排、证据校准和优先级收敛，不是新实验结果。本文没有启动推理、训练或 Dataset A 评估，也不覆盖任何历史计划或冻结 receipt。

## 0. 结论先行

原计划的 A–E 五模块框架可以继续使用，但不能原样执行。已有实验已经证明：

1. 多 ASR 候选池有明显潜力；七路扩展池的正样本事后 oracle 错误字符由 1601 降至 851，下降 46.85%。
2. 当前最大问题不是“没有更多文本模型”，而是声学身份归属、轨道表示和候选路由。
3. 纯文本 Qwen、裸意图门、无身份门的多候选 OR、激进自我复核、固定频道身份假设等精确路线已经可以从正式候选中删除。
4. 多轨分离、滑窗、跨窗排列对齐、enrollment bank、声学 presence/identity gate、TSE 和多 ASR 本身尚未被公平证伪，不能因为旧实现失败而整体删除。
5. 当前最先要完成的不是下载更多模型，而是修复并验证 ClearVoice 两轨相对能量表示，再在外部数据上冻结身份门。

建议主链收敛为：

```text
唤醒段与命令段滑窗局部分离（K_local∈{0,1,2}）
→ raw-relative 轨道存在性/活动/泄漏判定
→ 置换不变的跨窗全局追踪（K_global 可变）
→ wake enrollment bank 与命令轨声学身份门
→ 只重建通过身份门的目标轨
→ V5/raw/target 多 ASR 固定候选池
→ 精确同文合并与确定性高重叠归并
→ 仅对真实低重叠冲突调用受限 Qwen
→ 只能选择已有候选 ID 或拒识
```

## 1. 状态标签

| 标签 | 含义 |
|---|---|
| `REUSE_EXISTING` | 已有冻结结果或缓存可直接复用，但不等于已通过提交门。 |
| `OPEN_EXPERIMENT` | 方向尚未按干净、同协议条件完成，仍应实验。 |
| `DROP_CONFIRMED` | 该精确路线已有完整 CER/RR 或闭合因果证据，不再作为正式候选，只可留作负对照。 |
| `DROP_IMPLEMENTATION_ONLY` | 当前实现或接口已证伪，底层技术方向没有被证伪。 |
| `BLOCKED_BY_UPSTREAM_REPRESENTATION` | 旧结果受错删、幅度失真或错误轨道表示污染，不能用于判断下游算法优劣。 |

一个实验可同时带两个标签，例如 `REUSE_EXISTING + OPEN_EXPERIMENT` 表示可复用上游资产，但最终比较仍未完成。

## 2. 赛题目标、协议与计算边界

### 2.1 主指标

赛题最终优化目标不是通用分离榜单，而是：

- 正样本 CER：总编辑错误字符 / 9512；正样本被拒识按整句删除错误计；
- 负样本 RR：`1 - 负样本非空数 / 474`；
- 等权质量：`0.5 * (1 - CER) + 0.5 * RR`；
- 官方效率：推理时间 10% + 内存 10%，最终必须在真实 batch=1 条件测量。

在 Dataset A 当前规模下，每新增 1 条负样本误接受，至少需要净减少约 20.07 个 CER 错误字符才数学打平；工程安全线采用 40.14 字符/新增误接受。

EER、minDCF、SI-SNRi、SDRi、聚类纯度、候选池召回等只作为模块诊断，不得替代完整 CER/RR。

### 2.2 数据隔离

- Dataset A 不得用于训练、阈值搜索、prompt 调整、AS-Norm cohort、hard-negative mining 或模型选择循环。
- 所有进入 A shadow 的有限候选必须先预注册并封存 1838 行预测，之后统一读取一次标签快照评估。
- 外部训练、阈值冻结和门禁必须 speaker-disjoint、file-disjoint；untouched external test 只评估一次。
- B 集不可见，A 结果只能作为诊断，不能据此继续追加同轮候选。
- 推理 trace 禁止出现 `split/reference/label/cer/pos/neg/original_id` 等标签或来源字段。

### 2.3 正式保护边界

截至本文核验，以下 SHA256 与冻结值一致：

| 文件 | SHA256 |
|---|---|
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` |

候选通过外部门禁、A shadow、异常降级、provenance 和 batch=1 效率前，不修改上述文件，不自动替换 V5。

### 2.4 实际算力

本机实测为单张 `NVIDIA GeForce RTX 5070 Ti Laptop GPU`，显存 12227 MiB，不是原计划假设的 4–6 张 A100。

- 长任务采用单写者、分阶段 checkpoint 和原子 receipt；
- 研究阶段可在等价性通过后提高 embedding、ASR 等环节 batch；
- 分离波形若未通过 batch 等价门，质量路径保持 batch=1；
- 官方效率始终另行真实 batch=1 测量，不能用缓存回放或高 batch 吞吐替代。

### 2.5 说话人数假设

保留“任一局部窗口瞬时最多两人重叠”的工程假设，但不能把整段音频限制为两名说话人：

- `K_local ∈ {0,1,2}`；
- 跨窗口 `K_global` 可变，默认上限 4；
- 轨道编号仅是局部输出位置，不是稳定说话人 ID；
- A→B→C 分时说话不要求任一窗口同时输出三轨。

## 3. 当前已验证基线与关键诊断

下表均为 Dataset A 历史/后验诊断，不代表 B 泛化。

| 方案 | CER | RR | 等权质量 | 结论 |
|---|---:|---:|---:|---|
| 冻结 V5 | 0.394029 | 0.930380 | 0.768176 | 正式默认 |
| FireRed raw | 0.303511 | 0.002110 | 0.349299 | ASR 强，但无身份门时 RR 几乎归零 |
| V42a：V5 + 裸文本意图门 | 0.584209 | 0.964135 | 0.689963 | 以大量正样本误拒换 RR，No-Go |
| V42b：十路纯文本会审 | 0.456371 | 0.289030 | 0.416329 | 不能从文本判断目标说话人 |
| Q0：固定轨道 top-1 | 0.203427 | 0.054852 | 0.425713 | 无身份门，448 条负样本误接受 |
| Q1：高重叠 Qwen selector | 0.203427 | 0.054852 | 0.425713 | 对 Q0 零指标增益 |
| Q2/Q3：多候选二元 OR/最终 selector | 0.340202 | 0.658228 | 0.659013 | 语义拒识恢复部分 RR，但仍显著差于 V5 |
| Q4：单候选二元判断 | 0.356392 | 0.681435 | 0.662521 | Q2 多候选收益不足以支付新增误接受 |
| E1：七路池单次选择 | 0.326640 | 0.582278 | 0.627819 | 候选池变强，路由仍放错人/选错字 |
| E2：七路池激进自我复核 | 0.527124 | 0.744726 | 0.608801 | RR 改善来自过度清空，CER 严重恶化 |
| V52b frozen replay | 0.380677 | 0.940928 | 0.780126 | 点估计同时优于 V5，但幅度与 CI 未过预设门；可复用半成品 |
| V53a fixed-channel replay | 0.272813 | 0.242616 | 0.484901 | 359 条误接受；固定局部频道不能承担身份 |

R2 滑窗主候选约 `CER≈0.94, RR=1.0` 不能解释为“多轨方案本身无效”：它们受到旧 A2 clipping 错删污染，主要机制是先清空正样本路径，再通过空输出获得假性高 RR。

## 4. 证据校准后的系统模块

### 4.1 模块 A：唤醒段与 enrollment bank

| 原编号 | 校准后的实验 | 状态 | 已有证据与执行要求 |
|---|---|---|---|
| A-1 | 不做重叠检测，直接从整段唤醒音频提 embedding | `OPEN_EXPERIMENT` | 作为必要负对照；“必然全崩”尚未被干净实验确认。 |
| A-2/A-3 | 规则重叠检测 vs 轻量神经重叠检测 | `OPEN_EXPERIMENT` | 只能在外部 speaker/file-disjoint 数据冻结；不得在 A 上调阈值。 |
| A-4 | 不分离 vs 可用两轨后端 | `BLOCKED_BY_UPSTREAM_REPRESENTATION` | 当前 ClearVoice 官方逐轨 RMS 恢复不能直接用于轨道存在性；先完成 raw-relative 修复，之后再比较后端。TF-GridNet 等尚无同协议结果。 |
| A-5 | 单候选 vs top-2/all-valid enrollment bank | `REUSE_EXISTING + OPEN_EXPERIMENT` | V52b 点估计有正信号，R3 已有轨道/embedding；但干净 bank 对照尚未完成。多处命中时保留 top-2，不强制单目标。 |
| A-6 | Wake CTC/KWD 有无及失败降级 | `REUSE_EXISTING + OPEN_EXPERIMENT` | R3 已有 1200 个四字短语投影；旧 wake ASR 受错误全局轨污染，不可直接接主链。 |
| A-7 | CAM++、ERes2NetV2 及融合 | `REUSE_EXISTING + OPEN_EXPERIMENT` | 两种 embedding 各 88040 行已完成；ECAPA/WavLM 尚未在同协议验证，不因榜单名次直接加入 P0。 |

唤醒段输出不是一个强制单向量，而是：

```text
target_bank = [{embedding_campp, embedding_eres2, coverage, stability, leakage_proxy, rank}, ...]
interferer_bank = [...]  # 只有证据可靠时存在
```

没有可靠干扰原型时必须回退 target-only，不能用零向量伪造 interferer。

### 4.2 模块 B：命令段局部分离与轨道表示

| 原编号 | 校准后的实验 | 状态 | 已有证据与执行要求 |
|---|---|---|---|
| B-1/B-2/B-3/B-4/B-5 | TF-GridNet / MossFormer2 / SepFormer / DPRNN / Conv-TasNet 同协议比较 | `OPEN_EXPERIMENT` | 尚无公平、同输入、同后处理、同 CER/RR 的结论。模型榜单 CER/SI-SNR 不能替代本项目实测。 |
| B-6/B-7 | 并行集成与级联 | `OPEN_EXPERIMENT` | 只在单后端通过轨道表示和身份门后进行；需同时报告质量与调用成本。 |
| B-8/B-9 | 2 s/1 s hop vs 4 s/2 s hop | `REUSE_EXISTING + OPEN_EXPERIMENT` | R3 已有 2 s/1 s 路径的 44020 窗 raw NPZ，可复用；旧 4.5 s 缓存不能冒充全长滑窗结果。 |
| B-10 | 分离器领域微调 | `OPEN_EXPERIMENT` | 仅在后端公平基线和外部域差异确认后启动，避免先训练后发现接口错误。 |
| B-11 | 轨道过滤 | `DROP_IMPLEMENTATION_ONLY + OPEN_EXPERIMENT` | 永久删除旧 A2 clipping 拒轨和 postscaled-RMS 活动门；重做 raw-relative 活动、重复、泄漏和混合一致性消融。 |
| B-12 | 无对齐 / 贪心 / DP 或全局图关联 | `OPEN_EXPERIMENT` | 固定 track-0/track-1 身份路线已 `DROP_CONFIRMED`；新实现必须对轨道置换不变。 |
| B-13 | 无边界处理 / overlap-add / crossfade / 丢边 | `OPEN_EXPERIMENT` | 同时检查时长、峰值、削波、空轨、路径错位和 ASR 退化。 |
| B-14 | VAD 跳过单人窗 | `OPEN_EXPERIMENT` | 质量基线冻结后再做效率消融；不能让跳过规则改变预测。 |

raw-relative 双域规则固定为：

```text
track_raw_relative = track_postscaled * raw_rms / postscaled_rms
```

- 存在性、相对能量、活动、重复和混合一致性：使用同窗共享 peak gain 的 raw-relative 轨；
- embedding 与 ASR 内容：可使用 postscaled 轨，但只有通过外部冻结清洗的节点才能进入；
- 禁止对两轨分别归一化后再判断强弱；
- singleton 稳定度记为不可估计，不能与自身质心比较后自动得 1.0。

### 4.3 模块 C：全局追踪、目标对齐与 TSE

| 原编号 | 校准后的实验 | 状态 | 已有证据与执行要求 |
|---|---|---|---|
| C-1/C-2/C-3/C-4 | DBSCAN / 谱聚类 / 层次聚类 / 在线聚类 | `BLOCKED_BY_UPSTREAM_REPRESENTATION + OPEN_EXPERIMENT` | 旧 G0 使用被放大的幽灵轨，不能判定任一聚类算法无效。Ward 只能配欧氏距离；若坚持 cosine，应改用 average/complete linkage。 |
| C-5 | 逐窗口独立匹配 | `OPEN_EXPERIMENT` | 保留为负对照，不作为默认生产路径。 |
| C-6 | max、quality-weighted、bank-to-track 分布对齐 | `OPEN_EXPERIMENT` | 需要 target-present/absent 外部真值；固定频道不得作为对齐方式。 |
| C-7 | KWD 命中后的加速路径 | `OPEN_EXPERIMENT` | KWD 只能缩小候选，不能跳过最终身份门。 |
| C-8 | 身份阈值敏感性 | `OPEN_EXPERIMENT` | 只在 external dev 扫描并冻结，在 untouched test 验证一次；禁止 A 阈值扫描。 |
| C-9 | 无 TSE / SpEx+ / TSE-SepFormer | `OPEN_EXPERIMENT` | TSE 尚未被公平证伪；先证明 enrollment 与目标路径可靠。 |
| C-10/C-11 | TSE 条件来源与自举轮数 | `OPEN_EXPERIMENT` | 原计划“2 轮收敛”只是待验证假设，不是现有结论。 |
| C-12 | TSE 失败回退 | `OPEN_EXPERIMENT` | 技术失败不得直接清空；逐条回退固定上层候选，整批失败原子回退 V5。 |
| C-13/C-14/C-15 | 跨窗出现率、分布方差、缺失处理 | `OPEN_EXPERIMENT` | 连续两窗门当前不是 R2 主故障，但也尚未冻结；短命令必须单独分层。 |

全局状态至少包括：

```text
OFF
UNKNOWN
TARGET_ON_GLOBAL_TRACK_j
```

输出 `coverage / unknown_fraction / switch_count / longest_run / path_margin / track_integrity`，并通过轨道置换不变性测试。

### 4.4 模块 D：目标轨重建与 ASR

原计划中的模型公开榜单 CER 只能视为外部资料，不能写成 XH-202615 实测。所有新模型必须固定来源、许可证、revision、权重 SHA256 和离线加载证据。

| 原编号 | 校准后的实验 | 状态 | 已有证据与执行要求 |
|---|---|---|---|
| D-1 | FireRedASR2-AED raw 与 target track | `REUSE_EXISTING + OPEN_EXPERIMENT` | raw 正样本 CER=0.303511，已证明有识别潜力；target track 仍需在修复后的路径重跑。原表的 FireRedASR-LLM 不是同一已验证模型。 |
| D-2 | Qwen3-ASR-1.7B | `OPEN_EXPERIMENT` | 尚无同协议项目实测，不因公开榜单直接替换主力。 |
| D-3 | SenseVoice/V5 文本 | `REUSE_EXISTING` | 作为正式基线和独立家族候选。 |
| D-4 | Paraformer | `REUSE_EXISTING + OPEN_EXPERIMENT` | 已有文本缓存可入候选池；分离轨输入效果尚未验证。 |
| D-5/D-6 | Whisper / Moonshine | `OPEN_EXPERIMENT` | 仅列为低优先级对照；没有项目证据证明无用，也没有证据支持进入 P0。 |
| D-7 | raw / 修复后分离轨 / TSE 轨 | `OPEN_EXPERIMENT` | 这是 P0 消融；已有历史观察表明 raw FireRed 有时优于旧分离轨，需检查分离伪影。 |
| D-8 | 精确合并、家族投票、受限选择 | `REUSE_EXISTING + OPEN_EXPERIMENT` | 七路池 oracle 明确改善；但无身份门的 Qwen/OR 已失败。模型家族去相关后再融合。 |

固定候选池优先复用：

```text
V5 / SenseVoice raw
FireRed raw
FireRed target top-1
FireRed target top-2（仅真实歧义时）
Paraformer raw
V45 family-vote text
其他可证明无 A 派生词典的独立 ASR 家族文本
```

候选池扩大与候选放行是两件事。任何文本只有对应声学路径先通过身份门，才有资格进入后续语义选择。

### 4.5 模块 E：声学身份门与受限语义终端

| 原编号 | 校准后的实验 | 状态 | 已有证据与执行要求 |
|---|---|---|---|
| E-1 | 单点 cosine / 多窗均值 / 分布检验 | `OPEN_EXPERIMENT` | external dev 冻结，untouched test 报 recall、FPR、CP95 和 speaker-cluster bootstrap。 |
| E-2 | CAM++ / ERes2NetV2 / 双骨干最小值或融合 | `REUSE_EXISTING + OPEN_EXPERIMENT` | 两套 embedding 已齐；ECAPA/WavLM 未做同协议比较。 |
| E-3 | 单 enrollment / top-2 bank / quality 加权 | `REUSE_EXISTING + OPEN_EXPERIMENT` | V52b 是半成品正信号，不等于 bank 已正式通过。 |
| E-4/E-5 | 固定阈值 / quality 自适应 / 不确定性 | `OPEN_EXPERIMENT` | 只允许低维、强正则、外部冻结；不使用 A 派生阈值。 |
| E-6 | 身份、连续性、ASR 共识的低维融合 | `OPEN_EXPERIMENT` | 声学身份是硬门，ASR 置信和语义不能覆盖声学 reject。 |
| E-7 | LLM 语义校验 | `DROP_CONFIRMED + OPEN_EXPERIMENT` | 删除“LLM 独自决定最终接受/拒绝”；只保留声学通过后的真实冲突候选 ID 选择。 |
| E-8 | 降级策略 | `OPEN_EXPERIMENT` | 逐条技术异常回退上一固定候选，整批异常回退 V5；不把模型故障当语义拒识。 |

受限 Qwen 终端固定拆成以下可解释消融：

```text
S0  精确同文直接合并，不调用 Qwen
S1  高重叠簇用确定性代表文本，不调用 Qwen
S2  低重叠候选分别做二元意图判断；票数不参与该判断
S3  仅一个通过：原样输出该候选
S4  全部未通过：拒识
S5  多个通过：Qwen 只能从已有 candidate_id 中选择
```

Prompt 可使用“先生成中文助手回答再自检”的内部思考脚手架，但解析器只接受最后一行严格 JSON，例如：

```json
{"decision":"accept|reject","candidate_id":"C00|null"}
```

最终输出只能复制候选池中的原始文本；禁止自由改写、补全、纠错或凭语义把声学拒绝改成接受。高重叠 Qwen selector 和通用二次自我复核不再进入主线。

## 5. 端到端联合消融

| 原编号 | 校准后的系统对照 | 状态 | 说明 |
|---|---|---|---|
| SYS-1 | 全系统外部冻结最优配置 | `OPEN_EXPERIMENT` | 只有全部模块门通过后才能定义“最优”。 |
| SYS-2 | 唤醒段不分离 | `OPEN_EXPERIMENT` | 与 top-2 enrollment bank 并列比较。 |
| SYS-3 | 不做全局关联，逐窗匹配 | `OPEN_EXPERIMENT` | 负对照；旧 G0 失真不能用于判死全局追踪。 |
| SYS-4 | 去掉 TSE | `OPEN_EXPERIMENT` | 盲分离路径基线。 |
| SYS-5 | 去掉跨窗一致性 | `OPEN_EXPERIMENT` | 检查短命令收益与 target-absent 风险。 |
| SYS-6 | 盲分离 only | `OPEN_EXPERIMENT` | 有效主线候选。 |
| SYS-7 | TSE only | `OPEN_EXPERIMENT` | enrollment 可靠后再做。 |
| SYS-8 | 盲分离 + TSE | `OPEN_EXPERIMENT` | 必须证明增益大于额外成本。 |
| SYS-9 | 无声学说话人验证，ASR/Qwen 直接输出 | `DROP_CONFIRMED` | 多组完整 CER/RR 已显示 RR 崩溃；只留负对照。 |
| SYS-10 | Oracle 分离 | `OPEN_EXPERIMENT` | 仅能在有干净源的合成/外部集做上界，不能在 A 人工试听后构造。 |

场景 S1–S8 保留，但所有分层必须来自外部预注册数据：纯净、单干扰、顺序多说话人、局部重叠、干扰人切换、目标离开、KWD 失败、唤醒段重叠。另增加：

- S9：分离弱泄漏轨/幽灵轨；
- S10：短命令与间歇目标；
- S11：raw ASR 正确但 target-track ASR 退化；
- S12：多个声学合格轨产生低重叠文本冲突。

## 6. 已被现有实验证明无用的精确路线

这里的“无用”严格指对应精确实现或决策位置，不泛化到整个技术家族。

### 6.1 `DROP_CONFIRMED`

1. **纯文本 Qwen 独自判断目标说话人身份。**  
   V42b 为 `CER=0.456371, RR=0.289030`，337 条负样本误接受；Q3 为 `0.340202/0.658228`，均显著差于 V5。文本能判断句意，不能知道是谁说的。

2. **裸文本意图门作为最终拒识门。**  
   V42a 把 V5 的 CER 从 0.394029 推高到 0.584209，虽然 RR 到 0.964135；多出 1809 个正样本错误字符。真实短命令和省略命令被大量误拒。

3. **通用的激进二次自我复核。**  
   E1→E2 虽修复 77 条误接受，却增加 1907 个正样本错误字符；406 行池内已有零错候选仍被清空。winner review 321 次、切换 0 次。

4. **高重叠候选交给 Qwen 选 winner。**  
   Q1 与确定性 Q0 的 CER/RR 完全相同；Q3 最终 selector 与固定 Q2 也完全相同。高重叠优先确定性合并，不值得常态调用 Qwen。

5. **无身份门的多候选 OR。**  
   Q2 相对 Q4 仅减少 154 个错误字符，却新增 11 条误接受，约 14 字符/新增误接受，远低于 40.14 安全线。只有每个候选先通过自己的声学身份门后，OR 才值得重新研究。

6. **固定 track-0/track-1 等于固定说话人身份。**  
   V53a fixed-channel replay 虽 CER=0.272813，但 RR=0.242616、359 条误接受。局部输出通道必须经置换不变的跨窗关联和 enrollment 对齐。

7. **`V5 reject → 永远为空` 的永久掩码。**  
   FireRed raw 正样本 CER=0.303511；继承 V5 对 312 条正样本误拒后只能约 0.378890。该掩码锁死了主要 CER 潜力。

8. **无声学身份验证直接提交 raw/target ASR。**  
   FireRed raw RR≈0.002110，Q0 RR≈0.054852，V53a replay RR≈0.242616。更强 ASR 不会自行解决非目标说话人误接受。

### 6.2 `DROP_IMPLEMENTATION_ONLY`

9. **旧 R2 A2 clipping 拒轨规则。**  
   它在未标定模型张量上做 PCM clipping 判断，错删 59.24% wake 轨和 58.13% command 轨，使 1596/1838 行 target bank 为空。五臂因果对照已闭合；永久改为 `audit_only_never_reject`。

10. **当前 ClearVoice 官方逐轨 RMS 恢复输出直接用于存在性、活动和聚类。**  
    两轨 raw RMS 比值中位数约 0.007365，后标定后约 1.0；弱泄漏轨被放大成幽灵轨。旧 G0 与旧 Wake FireRed ASR 只能作故障证据。这不证明盲分离无用，只证明该表示/后处理无效。

11. **未通过波形等价门的大 batch 分离替代质量路径。**  
    I3 最低 waveform cosine=0.959356，未达认证要求，因此只能回退 I1 batch=1。高 batch 仍可用于已验证等价的 embedding/ASR 研究阶段。

## 7. 不能误判为已证伪的方向

以下方向仍保留：

- 滑窗双轨局部分离与可变 `K_global` 全局追踪；
- 跨窗排列对齐、轨道过滤、活动连续性和 overlap 波形一致性；
- wake top-2 enrollment bank；
- 外部冻结的 target presence/identity gate；
- target-only 与 target-minus-interferer；
- TSE、SpEx+、TSE-SepFormer；
- DBSCAN、谱聚类、正确距离定义的层次聚类和在线聚类；
- TF-GridNet、MossFormer2、SepFormer、DPRNN 等同协议后端比较；
- Wake 覆盖 0.60、target similarity 0.45、连续两窗等阈值族。

最后一组阈值在 R2 中受到上游 A2 错删偏置：0.60 覆盖门在取消 A2 的最小因果核心中 target-present 通过率约 0.99；因此目前不能把它们直接放宽，也不能判死，只能在 external dev 重校准。

## 8. 分阶段执行顺序

### P0：修复可解释声学链

1. 补齐 raw-relative repair 的测试、compile、synthetic smoke、deterministic replay 和 freeze receipt。
2. 从已封存 I1 NPZ 生成 88040 行 local trace 和 44020 行 pair trace，不读取 role key。
3. 验证 RMS 恢复误差、同窗共享 gain、禁止字段、行数、顺序和哈希。
4. trace 封存后才连接 external-dev role key，比较清洗、关联和 enrollment 候选。
5. 重新生成全局轨与 Wake ASR/CTC；旧 G0/Wake ASR 只作为固定负对照。

### P1：外部冻结身份门

1. 比较单 enrollment、top-2 bank、target-only、target-minus-interferer。
2. 比较 CAM++、ERes2NetV2、双骨干最小值和低维强正则融合。
3. 报告 clean/complex target-present recall、target-absent FPR、Clopper-Pearson 单侧 95% 上界和 speaker-cluster bootstrap。
4. full gate 建议门：target-absent FPR 的 95% 上界≤0.01、clean recall≥0.97、complex recall≥0.90；不达标只保留高置信 rescue。
5. 在 untouched external test 上评估一次，不能根据 test 结果回调参数。

### P2：重建与多 ASR

1. 只对声学通过轨做 overlap-add/crossfade 重建。
2. 检查采样率、时长、峰值、削波、空轨、路径对齐及明确回退来源。
3. 固定比较 raw、target top-1、真实歧义 top-2 和 TSE 轨的 ASR。
4. 复用 V5、FireRed raw、SenseVoice、Paraformer、V45 等清洁文本池；先精确同文合并，再做家族去相关。
5. 目标轨无可靠活动时不能填入干扰音频；track ASR 失败回退 raw，再失败回退 V5。

### P3：受限 Qwen 终端

按 S0–S5 固定消融：确定性合并、高重叠不调用、低重叠逐候选二元判断、多通过时 ID 选择。禁止通用二次自我复核，禁止 Qwen 覆盖声学 reject。

### P4：一次性 A shadow

1. 在外部结果未知于 A 的条件下预注册有限候选和完整检验家族。
2. 生成、验证并封存全部 1838 行预测；prediction 仅含 `row_id/content`。
3. 所有候选封存或明确阻断后，原子快照 Dataset A evaluation key 与 cluster assignments，只读取一次。
4. 统一报告 CER、RR、错误字符、误接受、等权质量、逐样本改善/恶化、2000 次 paired cluster-assignment bootstrap、McNemar、Holm-Bonferroni 和 Pareto。
5. A 结果不得反馈到本轮阈值、prompt、候选池或路由。

### P5：正式效率与降级

- 对通过质量门的质量版和效率版分别运行真实 batch=1；
- 记录模型加载、总耗时、P50/P95、峰值 VRAM allocated/reserved、峰值 RSS；
- 记录 separator、top-1/top-2 track ASR、第二 ASR、Qwen 的真实调用次数；
- 测单条异常、超时、OOM、模型缺失、checkpoint 恢复和全局失败原子回退；
- 高 batch 研究吞吐不得写成官方效率。

## 9. 模块指标与完成定义

### 9.1 模块诊断

| 模块 | 诊断指标 |
|---|---|
| A | target bank recall、bank purity、wake 覆盖、稳定度、泄漏代理 |
| B | SI-SNRi/SDRi、正确 carrier retention、ghost rejection、轨道置换一致性 |
| C | 全局轨纯度、target path recall、coverage、unknown、switch、path margin |
| D | raw/track/TSE CER、空输出、重复、非法字符、分离伪影造成的 ASR 退化 |
| E | target recall、target-absent FPR、CP95、speaker-cluster bootstrap、校准误差 |

### 9.2 系统完成

只有同时满足以下条件才称为一个“完成候选”：

- 预注册协议、配置和模型哈希冻结；
- 1838 行完整、有序、唯一 sealed prediction；
- sealed trace 通过递归禁止字段扫描；
- 真实 CER/RR 和逐样本差异已生成；
- 可恢复、异常降级和 deterministic replay 通过；
- 若进入提交候选，再额外通过 external test、provenance 和真实 batch=1 效率。

计划、源码、下载、smoke、缓存、partial checkpoint、oracle 或只完成外部 dev 都不计为新的 CER/RR 成果。

## 10. 已有资产复用清单

| 资产 | 状态 | 复用方式 |
|---|---|---|
| R3 external-dev 7200 cases / 10800 音频 | 已封存 | 继续作为声学门开发集，不重建 |
| I1 44020 窗 / 88040 轨 raw NPZ | 已封存且完整性审计通过 | 直接做 raw-relative 恢复，理论上无需重跑约 4 小时分离 |
| CAM++ 88040 embeddings | 已完成 | 清洗后存活节点复用 |
| ERes2NetV2 88040 embeddings | 已完成 | 清洗后存活节点复用 |
| 旧 G0 25042 全局轨 | 故障证据 | 只作负对照，不进主链 |
| 旧 Wake FireRed 16151 轨 ASR | 故障证据 | 不接新 enrollment/acoustic decision |
| V5 / FireRed raw / SenseVoice / Paraformer / V45 文本 | 已有冻结缓存 | 按血缘与清洁性复核后进入固定文本池 |
| V52b frozen replay | A 后验半成品 | 作为 enrollment 正信号和对照，不直接称 B-clean |
| raw-relative repair 草稿 | 未验证 | 必须先补测试、smoke、freeze 和正式 receipt |

## 11. 对原计划优先级的最终调整

### P0 必做

- raw-relative 表示修复与轨道清洗；
- 置换不变跨窗关联；
- wake top-2 bank 与外部身份门；
- raw vs target-track FireRed/V5/SenseVoice；
- 无声学身份门负对照；
- 完整 CER/RR 与 batch=1 效率协议。

### P1 强烈建议

- 两种窗口尺度；
- CAM++/ERes2NetV2/融合；
- target-only vs minus-interferer；
- 无 TSE vs TSE；
- 确定性文本合并 vs 受限冲突 Qwen；
- 真实场景 S1–S12 分层。

### P2 有证据后再做

- 多分离后端大规模比较；
- 分离器领域微调；
- 更多 ASR、ECAPA/WavLM；
- 复杂 GBDT/动态阈值；
- 并行分离器集成。

### 从主线删除

- 纯文本目标身份判断；
- 裸意图最终门；
- 高重叠 Qwen winner selector；
- 通用二次自我复核；
- 无身份门的候选 OR；
- 固定频道身份；
- A2 clipping 拒轨；
- V5 永久拒识掩码；
- postscaled 两轨直接做存在性；
- 未过等价门的大 batch 分离质量路径。

## 12. 主要证据索引

- `D:\XH-202615_MULTITRACK_SEMANTIC_R2\R2_TOTAL_EVALUATION_RECEIPT.json`
- `D:\XH-202615_MULTITRACK_SEMANTIC_R2\MECHANISM_ATTRIBUTION.json`
- `D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT\R3_GATE_REVIEW_NOTE_20260822.md`
- `D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT\R3_GATE_REGISTRY.json`
- `docs/xh202615_multitrack_r3_pause_progress_report_2026-08-23.md`
- `docs/xh202615_multitrack_r3_raw_relative_repair_addendum_2026-08-23.md`
- `D:\XH-202615_QWEN_TRACK_TEXT_PIPELINE_R1\QWEN_TRACK_TEXT_PIPELINE_TOTAL_EVALUATION_RECEIPT.json`
- `D:\XH-202615_QWEN_EXTENDED_POOL_DIRECT_R1\ATTRIBUTION_ANALYSIS_REPORT.md`
- `docs/v42a_qwen35_text_intent_gate_result_2026-08-18.md`
- `docs/v42b_qwen35_all_expert_adjudicator_result_2026-08-18.md`

## 13. 本文边界

本文只完成计划整理和只读证据审计：

- 没有启动新实验；
- 没有读取新的 Dataset A 标签或 external-test role key；
- 没有修改正式 V5；
- 没有把 R3 的缓存、smoke 或未验证草稿写成新指标；
- 没有把模型公开榜单数字冒充本项目实测。
