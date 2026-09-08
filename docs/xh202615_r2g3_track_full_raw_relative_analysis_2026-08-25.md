# XH-202615 R2G3：track/full 候选池与 Raw-relative 边界分析

日期：2026-08-25  
证据范围：已封存的 Dataset A R2 评估与无标签上游 trace  
证据级别：`A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN`  
正式默认：`run_final.ps1 -Profile v5_post_block`（未修改）

## 1. 结论先行

截图中的第 2、3 点抓住了两个真实风险，但表述需要收紧：

1. **track pool 的最终 CER 确实优于 full pool，但不能据此断言 Raw ASR 本身无用。**
   full pool 的候选 oracle 明显更好，说明它提供了更多潜在正确文本；当前主要失败点是把未经目标轨声学归属的 Raw/V5 文本与目标轨候选平权竞争时，selector 选错。
2. **ClearVoice 的逐轨 RMS 后标定确实是严重的历史表示错误。**
   R2 已经使用 raw-relative 统计量修正轨道强弱和活动特征，但 embedding/ASR 波形仍是 official postscaled 域。因此不能说“整个 R2 已完成 raw-relative 修复”，也不能把全部负样本误放归因于幽灵轨。
3. **R2G3 的 238 条正样本声学拒绝中，阈值工作点和上游轨道质量是两类不同问题。**
   其中 169 条在 G1 的低阈值下会放行，首先是 G3 为降低误接受而付出的门控代价；剩下低分/无分的样本才更像真正的 enrollment、分离或轨道覆盖失败。

因此当前更稳妥的主线是：

```text
目标轨声学归属
→ track-first 多 ASR 候选
→ 同文合并/高重叠聚类
→ 只有在灰区或轨道候选不足时引入 Raw/V5 challenger
→ 冲突时只选择已有候选，不生成新文本
```

## 2. 截图第 2 点：为什么 track pool 看起来更好

截图中的 `21.7%` 和 `28.7%` 对应的是 **R2G1 的最终固定选择系统**，不是候选池 oracle，也不是 R2G3：

| 系统（all） | 候选池 | CER | RR | 错误字符 | 负样本误接受 |
|---|---|---:|---:|---:|---:|
| `R2G1_track_fixed` | 目标轨候选 | 21.73% | 78.27% | 2067 | 103 |
| `R2G1_full_fixed` | 目标轨 + V5/raw 候选 | 28.76% | 78.27% | 2736 | 103 |
| `R2G3_track_fixed` | 目标轨候选 | 31.16% | 93.67% | 2964 | 30 |
| `R2G3_full_fixed` | 目标轨 + V5/raw 候选 | 37.74% | 93.67% | 3590 | 30 |

holdout 上趋势相同：

| 系统 | CER | RR | 错误字符 | 负样本误接受 |
|---|---:|---:|---:|---:|
| `R2G1_track_fixed` | 22.95% | 77.46% | 643 | 32 |
| `R2G1_full_fixed` | 32.66% | 77.46% | 915 | 32 |
| `R2G3_track_fixed` | 32.91% | 94.37% | 922 | 8 |
| `R2G3_full_fixed` | 41.90% | 94.37% | 1174 | 8 |

这里有两个不能混为一谈的层次：

### 2.1 最终 selector 结果

在相同声学门和相同样本上，加入 full 候选后，固定 selector 会受到更多冲突文本干扰。以正样本逐行比较：

| 比较 | full 改善 | full 恶化 | 持平 | 净错误字符变化 |
|---|---:|---:|---:|---:|
| G1 full vs track | 105 行 | 209 行 | 1050 行 | `+669` |
| G3 full vs track | 88 行 | 188 行 | 1088 行 | `+626` |

所以“full 不好”是当前**选择机制**的结论，而不是“Raw ASR 没有正确答案”的结论。

### 2.2 候选池 oracle

`pool_oracle_error` 表示在已经通过声学门的样本中，如果可以事后挑选池内最低编辑错误候选，池里还剩多少错误。它只能衡量候选供给上限，不能作为可部署指标。

| 工作点 | track oracle 错误字符 | full oracle 错误字符 |
|---|---:|---:|
| G1 | 1200 | 844 |
| G3 | 1037 | 762 |

full oracle 始终更低，说明 Raw/V5 候选确实救回了一部分轨道 ASR 没识别好的样本；但当前 selector 没能可靠知道什么时候应该信任它们。

因此截图中的“坚决剔除未经分离的 Raw ASR”应改成：

> 未经目标轨声学归属的 Raw/V5 文本不能与目标轨文本平权竞争；它们应保留为受控 challenger 或回退候选，只在声学灰区、目标轨为空或多 ASR 冲突时进入选择。

## 3. 截图第 3 点：ClearVoice RMS 问题到底修到了哪一步

### 3.1 历史错误是真实的

ClearVoice 官方解码曾对每条输出轨单独做近似如下的后标定：

```python
rms_out = (out[spk] ** 2).mean() ** 0.5
out[spk] = out[spk] / rms_out * rms_input
```

在 R3 暂停审计中，44020 个窗口的统计为：

| 统计 | 结果 |
|---|---:|
| 两轨原始 RMS 比值中位数 | `0.0073649966` |
| 两轨后标定 RMS 比值中位数 | `0.9999992450` |
| 后标定两轨相差不超过 2% | `44020/44020` |
| 弱轨原始 RMS `<0.05` | `27424/44020` |

这会把弱泄漏轨伪装成正常响度轨，污染活动判断、跨窗关联、Wake ASR 和 enrollment。这个结论来自表示审计，不等于证明所有盲分离模型都无效。

### 3.2 R2 已接入 raw-relative 的“决策特征”

R2/R1 repair2 使用：

```text
track_raw_relative = track_postscaled × raw_rms / postscaled_rms
```

并用同一窗口的共享 peak gain，计算：

- `pair_energy_fraction`
- `relative_activity_fraction`
- `relative_activity_seconds`
- raw RMS 恢复误差

因此当前 R2 不是完全没有修复。

### 3.3 但 R2 没有贯通到 embedding/ASR 波形

当前配置明确区分两个信号域：

| 下游环节 | 当前信号域 |
|---|---|
| 轨道强弱、活动与部分门控统计 | `model_output_unpostscaled_pair_shared_peak_scaled` |
| CAM++ / ERes2NetV2 embedding | `official_postscaled_output_times_pair_shared_serialization_gain` |
| 轨道 WAV 与 Track ASR | 由 `tracks_postscaled` 乘共享序列化增益生成的波形 |

也就是说，raw-relative 修复已经改善“这条轨是不是弱泄漏”的判断，但声纹和 ASR 看到的仍不是完整 raw-relative 波形。正确表述应是：

> raw-relative 已用于轨道存在性/强弱统计，但尚未作为 embedding、跨窗波形关联和 Track ASR 的统一输入域完成端到端验证。

## 4. “100+ 负样本误放都是幽灵轨”并不成立

G1 的负样本误接受为 103 条。把 gate trace、enrollment 和轨道能量做封存后的诊断连接后：

- 选中的唤醒轨能量占比中位数：`0.9976`
- 选中的命令轨能量占比中位数：`0.9574`
- 只有 `1/103` 条选中的唤醒轨能量低于 `0.05`
- 选中的命令轨能量低于 `0.05` 的为 `13/103`

这说明大多数误接受不是“0.74% 弱幽灵轨被放大”这么简单，更可能是：

1. G1 的工作点追求高召回，阈值为 `0.36`，对负样本较宽松；
2. 唤醒端 enrollment 可能绑定了错误但很强的说话人轨；
3. 双轨窗口把多个说话人混成了强轨；
4. 错误唤醒轨与命令干扰人的声纹相似度偶然较高；
5. target-absent 的声学身份边界尚未达到足够低的 FPR。

G3 将工作点提高到 `0.45` 后，负样本误接受由 103 降至 30，说明效用门本身已经承担了主要 RR 安全控制。不能等待 raw-relative 修复“自动解决”全部误接受。

## 5. R2G3 正样本拒绝与两秒唤醒窗

R2G3 在 1364 条正样本中有 238 条 `acoustic_gate_reject`，贡献 1589 个正样本错误字符。反查结果：

| 现象 | 数量/比例 |
|---|---:|
| 238 条拒绝中只有一个唤醒 2 秒窗口 | 169（71.0%）|
| 全部正样本只有一个唤醒窗口 | 947/1364（69.4%）|
| 单窗正样本拒绝率 | 169/947（17.85%）|
| 多窗正样本拒绝率 | 69/417（16.55%）|
| G3 拒绝但 G1 会放行 | 169 |
| G3 拒绝但 G2 会放行 | 160 |
| G3 拒绝但 G4 会放行 | 81 |

这说明两秒窗造成的“窗内多人超过双轨容量”是可信的结构风险，尤其集中在低分、无 carrier 和唤醒词覆盖率为零的样本；但现有 R2 数据没有证明单窗样本的拒绝率显著高于多窗样本。

更准确的判断是：

- **2 秒唤醒窗可能是上游瓶颈之一；**
- **它不能解释全部 238 条拒绝；**
- **其中 169 条主要是 G3 与 G1 的门限差异，不应全部归因于分离窗口。**

## 6. 当前应保留和应改进的模块

### 建议保留

- 目标说话人声学归属作为 ASR/Qwen 前置条件；
- track-first 候选池；
- 多 ASR 家族和同文/高重叠合并；
- G3 的显式 CER/RR 效用约束；
- Raw/V5 作为灰区 challenger，而不是完全删除。

### 建议改进

1. **唤醒端短窗消融**：固定命令端和 G3 工作点，只比较 `2.0/1.0`、`1.0/0.5`、`0.8/0.4`，先在外部 speaker/file-disjoint dev 冻结，不在 A 上调阈值。
2. **raw-relative 端到端分支**：在不分别归一化两轨的前提下，比较 postscaled 与 raw-relative pair-shared 波形对 embedding、跨窗关联和 Track ASR 的影响；分离失败必须回退 raw/V5。
3. **track-first selector**：只有 track 为空、低置信或低重叠冲突时才引入 Raw/V5；禁止文本多数直接推翻声学身份门。
4. **负样本专门诊断**：把跨人唤醒/命令、强干扰轨、相似声纹和低分边界分层报告，不能把所有误放归到幽灵轨。
5. **最终仍需外部验证**：R2 的所有数值只说明 A-adapted 发展方向，不能称为 Dataset B 泛化或正式替换依据。

## 7. 证据与可复核路径

- R2 总评估：`D:\XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE\evaluation_r2\A_DOMAIN_R2_TOTAL_EVALUATION_RECEIPT.json`
- R2 总 receipt SHA256：`E1805A9FBD9775B968DBB1AC40A428C4C458A7FD232D978D1A86D3C77369A3F8`
- R2 声学门配置：`configs/multitrack_a_domain_r2_gate_recall.json`
- R1/R2 轨道物化配置：`configs/multitrack_a_domain_r1_acoustic_tracks.json`
- R1/R2 轨道物化代码：`src/multitrack_a_domain_r1_acoustic_tracks.py`
- ClearVoice 表示故障审计：`docs/xh202615_multitrack_r3_pause_progress_report_2026-08-23.md`
- raw-relative repair2 freeze：`D:\XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION\raw_relative_trace_repair1\A_DOMAIN_R1_REPAIR2_RAW_RELATIVE_TRACE_FREEZE_RECEIPT.json`

本文件是对已封存结果的追加式技术分析，不修改候选、阈值、prompt、Dataset A 标签快照或正式 V5。
