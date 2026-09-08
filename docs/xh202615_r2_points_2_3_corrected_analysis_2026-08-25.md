# XH-202615 R2 第 2、3 点校正分析

日期：2026-08-25  
证据范围：Dataset A 的 R1/R2 已封存产物  
证据等级：`A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN`  
正式默认：继续保持 `run_final.ps1 -Profile v5_post_block`

## 1. 结论摘要

截图中的两个观察都抓到了真实问题，但表述需要校正：

1. `track pool CER 21.7%` 与 `full pool CER 28.7%` 是 **R2G1 最终系统结果**，不是 R2G3，也不是候选池 oracle CER。
2. 当前 `full_fixed` 的固定排序器确实被 Raw/V5 扩展候选干扰，但这不能证明 Raw ASR 无用。full pool 的 oracle 反而更好，说明问题在于 **Raw 候选缺乏受控准入与选择器失误**。
3. ClearVoice 逐轨 RMS 后标定确实会把弱泄漏轨放大为“幽灵轨”。当前 R1/R2 已把 raw-relative 信息用于相对能量和活动统计，但声纹 embedding、跨窗波形关联以及轨道 ASR 仍使用 postscaled 波形，因此属于 **部分接入，而非完全未修复或完全修复**。
4. G1 的 103 个负样本误接受并非主要来自低能量幽灵轨：选中命令轨能量占比中位数为 `95.74%`，只有 `13/103` 低于 `5%`。因此不能声称只要打通 raw-relative 就能消除全部误放。

## 2. 第 2 点：是否应删除未经分离的 Raw ASR

### 2.1 截图数字的正确归属

全量 Dataset A 上：

| 候选 | 声学门 | 候选池 | CER | RR | 错误字符 | 负样本误接受 |
|---|---|---|---:|---:|---:|---:|
| `R2G1_track_fixed` | G1 高召回门 | 目标轨道 ASR | 21.73% | 78.27% | 2067 | 103 |
| `R2G1_full_fixed` | G1 高召回门 | 目标轨道 + Raw/V5 | 28.76% | 78.27% | 2736 | 103 |

因此，截图中的 `21.7%` 和 `28.7%` 是相同 G1 声学门下两种固定选择系统的最终 CER。RR 相同，是因为二者使用同一个声学放行掩码，文本池只改变放行样本输出什么文本。

R2G3 对应结果则是：

| 候选 | CER | RR | 错误字符 | 负样本误接受 |
|---|---:|---:|---:|---:|
| `R2G3_track_fixed` | 31.16% | 93.67% | 2964 | 30 |
| `R2G3_full_fixed` | 37.74% | 93.67% | 3590 | 30 |

R2G3 同样呈现 track 优于 full，但不能将 G1 的 `21.7%/28.7%` 直接写成 R2G3 的结果。

### 2.2 full pool 为什么变差

`full` 相对 `track` 加入：

- V5 文本；
- raw FireRed；
- raw SenseVoice；
- raw Paraformer。

在 R2G1 的 1364 条正样本上，`full_fixed` 相对 `track_fixed`：

| 逐样本变化 | 行数 | 字符影响 |
|---|---:|---:|
| full 改善 | 105 | 减少 337 个错误字符 |
| full 恶化 | 209 | 增加 1006 个错误字符 |
| 不变 | 1050 | 0 |
| 净结果 | — | 增加 669 个错误字符 |

另外：

- full 完全正确、track 不正确：36 条；
- track 完全正确、full 不正确：115 条。

这说明当前固定排序规则在扩展候选池里发生了明显的 selection regret：未经目标说话人归属的 Raw/V5 文本更完整或得到更多家族支持时，可能压过已经正确的目标轨文本。

### 2.3 为什么不能直接删除 Raw/V5

对相同的 1295 条 G1 声学放行正样本，池内 oracle 为：

| 候选池 | oracle 错误字符 | 按全量正样本分母 9512 计算的 oracle CER |
|---|---:|---:|
| track pool | 1200 | 12.62% |
| full pool | 844 | 8.87% |

因此 full pool 实际包含更多低错误甚至正确文本，只是当前 selector 没有选中。失败的是 **Raw/V5 与目标轨候选平权竞争的机制**，不是 Raw ASR 的信息价值。

### 2.4 修正后的候选池策略

不应“永久删除所有 Raw ASR”，而应改为分层准入：

```text
目标轨候选稳定且多 ASR 一致
→ 直接采用 track 候选

目标轨为空、低置信或多个轨道 ASR 冲突
→ 才引入 Raw/V5 challenger

Raw/V5 与目标轨高重叠
→ 合并为支持证据，不新增独立多数票

Raw/V5 与目标轨严重冲突
→ 不按文本完整度或多数票覆盖目标轨
→ 只能由声学归属和冻结 selector 决定是否采用
```

建议将这条结论表述为：

> 以经过声学归属的目标轨文本为主池；Raw/V5 只作为受控 challenger 或异常回退，不能与目标轨文本无条件平权竞争。

## 3. 第 3 点：Raw-relative repair 到底修复了什么

### 3.1 原始故障

ClearVoice 官方解码会把两条输出轨分别缩放到近似相同的输入 RMS。历史审计观察到：

- 两轨模型原始 RMS 比值中位数约为 `0.007365`；
- 后标定后的 RMS 比值中位数约为 `1.0`；
- 弱轨相对强轨的幅度关系被扭曲约 136 倍。

raw-relative 恢复公式为：

```text
track_raw_relative
= track_postscaled × raw_rms / postscaled_rms
```

它恢复同一窗口两条输出轨在模型原始域中的相对幅度，使弱泄漏轨不再因为逐轨归一化而看起来与强轨同响。

### 3.2 当前 R1/R2 已接入哪些部分

当前 A-domain R1/R2 已使用 repair2 产物，并将以下信息建立在 raw-relative 域：

- `pair_energy_fraction`；
- `relative_activity_fraction`；
- `relative_activity_seconds`；
- 强轨/弱轨相对能量统计；
- 活动连续性相关决策特征。

但以下环节仍使用 postscaled 轨道波形：

| 环节 | 当前波形域 |
|---|---|
| CAM++ embedding | official postscaled WAV |
| ERes2NetV2 embedding | official postscaled WAV |
| 跨窗 waveform overlap 关联 | official postscaled WAV |
| Wake ASR | postscaled 轨道 WAV |
| Command track ASR | postscaled 轨道 WAV |

所以当前状态应称为：

> raw-relative 已接入活动和相对能量决策，但尚未作为 embedding、关联和 ASR 之前的完整轨道存在性门。

### 3.3 “100+ 负样本误放都是幽灵轨”是否成立

不成立。对 `R2G1_track_fixed` 的 103 个负样本误接受反查：

- 选中 wake 轨能量占比中位数：`99.76%`；
- 选中 command 轨能量占比中位数：`95.74%`；
- 选中 command 轨能量占比低于 `5%`：`13/103`；
- 声纹相似度融合分数中位数：`0.4154`。

这说明只有一小部分误接受符合“弱泄漏轨被当成正常命令轨”的直观解释；多数误接受发生在系统认为是强活动轨的路径上。

更可能的共同原因包括：

1. G1 为达到高召回使用较低阈值 `0.36`；
2. 两秒唤醒窗口内可能包含多个先后说话人，导致错误 enrollment；
3. MossFormer2 单窗固定双轨，三个先后出现的说话人可能被合并到两轨；
4. postscaled 波形仍参与 embedding 和跨窗关联；
5. 强干扰命令轨与错误 wake 轨产生较高声纹相似度；
6. 当前 target-present/target-absent 身份边界仍不充分。

G3 将相同 recipe 的门限提高到 `0.45` 后，全量负样本误接受从 103 条降到 30 条，RR 从 `78.27%` 提升到 `93.67%`。这证明效用门本身已经承担了主要安全控制；raw-relative 完整接入可能继续减少部分误放，但不能假定它会自动解决所有 RR 问题。

## 4. 与唤醒短窗问题的关系

raw-relative 与唤醒窗过长是两个不同但可能叠加的问题：

| 问题 | 作用机制 |
|---|---|
| 逐轨 RMS 后标定 | 把弱泄漏轨放大，破坏两轨相对能量语义 |
| 2 秒唤醒窗过长 | 单窗可能先后覆盖三个说话人，超过双轨分离容量并污染 enrollment |

即使 raw-relative 完全正确，如果 2 秒窗内三个人已经被 MossFormer2 合并成两条混合轨，仍然不能恢复第三个人的独立音色；反之，即使缩短窗口，如果继续逐轨等 RMS 后标定，也会放大短窗中的弱泄漏轨。

因此两项需要分别消融，再验证组合效果。

## 5. 推荐的后续主线

```text
唤醒端 2.0/1.0、1.0/0.5、0.8/0.4 秒消融
→ raw-relative 轨道存在性与活动判断
→ 删除或降权真正的弱泄漏轨
→ 唤醒词覆盖率 + 双骨干音色建立 enrollment bank
→ 命令端目标轨多 ASR
→ 同文合并和高重叠聚类
→ track-first 固定选择
→ Raw/V5 只在灰区作为 challenger
→ 低重叠真实冲突才调用受限 Qwen
```

建议优先验证三个问题：

1. 缩短唤醒窗是否减少无 carrier、低唤醒词覆盖率和低声纹相似度；
2. raw-relative 存在性门能否安全删除那 13 条低能量负样本误放，而不误删正样本；
3. track-first + 受控 Raw challenger 能否回收 full oracle 的增益，同时避免当前固定 full selector 的 1006 字符恶化。

## 6. 证据边界

- 本文结果来自 Dataset A 的预注册 dev/holdout 与全量统一评估，只能称为 A-adapted 诊断。
- 不证明 Dataset B 泛化，也不构成自动替换正式 V5 的依据。
- full pool oracle 使用参考文本进行事后计算，只用于诊断候选池上限，不能成为在线选择特征。
- 后续阈值、窗长或 selector 必须先注册，不能依据同一批 A 结果循环调参。

## 7. 主要证据文件

- `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/evaluation_r2/A_DOMAIN_R2_TOTAL_EVALUATION_RECEIPT.json`
- `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/evaluation_r2/candidates/*/evaluation_rows.csv`
- `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/A_DOMAIN_R2_GATE_TRACE_SEALED.jsonl`
- `configs/multitrack_a_domain_r1_acoustic_tracks.json`
- `src/multitrack_a_domain_r1_acoustic_tracks.py`
- `docs/xh202615_multitrack_r3_raw_relative_repair_addendum_2026-08-23.md`

