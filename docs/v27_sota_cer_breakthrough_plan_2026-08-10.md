# XH-202615 V27 SOTA 路线与 CER 突破计划

> 日期：2026-08-10  
> 当前默认提交：`run_final.ps1 -Profile v5_post_block`  
> 当前 A 集可信基线：CER `3748/9512 = 0.394028595`，RR `441/474 = 0.930379747`  
> 本文性质：V25a/V25b/V26b 封存后的 successor 计划，不修改既有 No-Go receipt，不代表已取得新实验结果。

## 1. 结论摘要

当前系统的 CER 由两个性质不同的误差池构成：

| 误差池 | 规模 | 含义 |
| --- | ---: | --- |
| 已接受正样本的 ASR/后处理错误 | `1691` 字符 | 可由更强中文 ASR、VAD 和谨慎的候选融合改善 |
| 312 条误拒正样本造成的删除错误 | `2057` 字符 | 单纯替换 ASR 无法消除，必须救回目标说话人或改变目标人识别链路 |

因此：

- 保持 V5 拒识决策不变时，CER 的理论下限是 `2057/9512 = 0.2163`。
- 近期最高 ROI 是重新评估 `FireRedASR2-AED`，但它只能处理第一类错误。
- 真正突破 `CER 0.30` 甚至逼近 `0.25`，必须增加高精度的重叠语音目标轨救援。
- RR 已达到 `0.93038`，任何 CER 救援都不能靠无条件放宽阈值实现。
- 按当前 A 集计分尺度，一条新增 false accept 约需净减少 `20.07` 个 CER 错误字符才能抵消总分损失。

## 2. 新核验的 SOTA 候选

### 2.1 FireRedASR2S

官方来源：

- 论文：<https://arxiv.org/abs/2603.10420>
- 代码与模型入口：<https://github.com/FireRedTeam/FireRedASR2S>

公开结果：

| 模型 | 参数量 | 四个普通话公开集平均 CER | 本项目角色 |
| --- | ---: | ---: | --- |
| FireRedASR2-LLM | 8B+ | `2.89%` | 精度 upper-bound，不优先作为提交模型 |
| FireRedASR2-AED | 1B+ | `3.05%` | V27a 唯一 primary |

FireRedASR2-AED 的工程优势是支持置信度、字级时间戳、半精度和 TensorRT 路线。其公开普通话指标不能直接外推到本赛题，但相对当前 SenseVoice/Paraformer 值得进行一次受控 successor 测试。

### 2.2 Qwen3-ASR

官方来源：

- 论文：<https://arxiv.org/abs/2601.21337>
- 仓库：<https://github.com/QwenLM/Qwen3-ASR>

`Qwen3-ASR-0.6B` 采用 Apache-2.0，主打精度与吞吐平衡。但官方高并发吞吐不能替代比赛 `batch=1` RTF 测试。它只在 FireRedASR2-AED 未通过来源门禁或效率门禁时，作为独立 successor 候选；不得在 V27a 同时展开双模型搜索。

### 2.3 FireRedVAD

FireRedVAD 只有约 `0.6M` 参数，公开 F1 为 `97.57%`。本项目不应直接用它改变最终文本，而应先把它用于：

1. 去除命令音频中的长静音和稳定非语音段。
2. 为 CAM++ 提供更可靠的语音帧范围。
3. 生成 speech ratio、segment duration、VAD confidence 等路由特征。

它不能解决同一时间的双人重叠，但可能以很低成本减少噪声帧稀释 speaker score 的问题。

### 2.4 ClearerVoice MossFormer2

官方来源：

- 论文：<https://arxiv.org/abs/2506.19398>
- 仓库：<https://github.com/modelscope/ClearerVoice-Studio>

V26b 失败的是 audio-enrollment SpEx+ checkpoint 的来源、权重许可和离线固定门禁，不是 TSE 性能门禁。`MossFormer2_SS_16K` 是可获得的 16 kHz 双人分离模型。它本身输出无序音轨，但可以通过现有 CAM++ 与唤醒音频比对完成目标轨选择，从系统层面形成 enrollment-conditioned 路由。

### 2.5 DiCoW / SE-DiCoW

官方来源：

- DiCoW：<https://arxiv.org/abs/2501.00114>
- SE-DiCoW：<https://arxiv.org/abs/2601.19194>
- 代码：<https://github.com/BUTSpeechFIT/DiCoW>

SE-DiCoW 通过 enrollment cross-attention 直接完成目标说话人 ASR，在 EMMA MT-ASR 上相对原 DiCoW 报告 `52.4%` 的 macro tcpWER 降低。该结果不是本赛题 CER，也不能直接迁移。仓库默认 diarizer 含 CC BY-NC 组件，禁止直接进入提交包；未来只有在以现有可提交 CAM++/目标帧掩码替换该组件后，才可进入隔离预研。

## 3. V27a：FireRedASR2-AED Successor Test

### 3.1 重新开放理由

V25a.2 的停止结论基于 Paraformer 实测失败和 MiMo 官方权重/环境门禁失败。FireRedASR2-AED 是此前 successor 流程未覆盖、来源可核验、面向中文且具备离线部署路径的实质性新证据。因此允许新建 successor protocol，但不得修改或删除 V25a.2 receipt。

### 3.2 执行范围

1. 固定 `v5_post_block` 的 accept/reject、speaker score、post-block 和阈值。
2. 第一阶段只替换 ASR raw transcript，再执行与 V5 一致的规范化和后处理。
3. 先在外部中文、噪声、混响和重叠压力集完成来源与运行预检。
4. 外部门禁通过后，最多执行一次冻结的 Dataset A blind shadow。
5. 不读取 A 标签进行阈值、prompt、beam、length penalty 或样本级 selector 调参。

### 3.3 Go/No-Go 门禁

必须同时满足：

| 维度 | 门槛 |
| --- | --- |
| 固定路由 Full A CER | 相对 V5 绝对下降 `>= 0.015` |
| 字符收益 | `helped_characters >= 3 * harmed_characters` |
| 显著性 | paired bootstrap 1000 次，95% CI 不跨 0，或 `p < 0.05` |
| RR | 固定路由下必须与 V5 完全一致 |
| 稳定性 | 无新增空文本、长重复、乱码和明显幻觉 |
| batch=1 效率 | 总推理时长增幅 `<= 20%`，或 CER 下降 `>= 0.025` 时提交效率复审 |
| 部署 | L20/Linux 断网加载成功，模型、代码、配置和 tokenizer 均有 SHA256 |

通过输出：`GO_TO_V27B_CONDITIONAL_SEPARATE_SELECT`。  
失败输出：`NO_GO_FIREREDASR2_KEEP_V5`。

## 4. V27b：MossFormer2 分离 + CAM++ 目标轨选择

### 4.1 功能结构

```text
wake audio -> CAM++ enrollment embedding
command audio -> overlap/gray-zone detector
              -> MossFormer2_SS_16K -> track 1 / track 2
              -> CAM++ score(track 1, wake), score(track 2, wake)
              -> 最高分及分数间隔门控
              -> selected track ASR
              -> original/selected 双路可信度比较
              -> accept target text or fall back to original V5
```

### 4.2 触发边界

只在以下条件组合触发：

- V5 speaker evidence 位于预声明灰区。
- 检测到双人重叠或非平稳竞争语音证据。
- 原始 ASR confidence 较低，或原始/增强文本不稳定。
- 全量预计触发率 `<= 20%`。

禁止对所有样本全量分离。target-only、稳定高分目标样本和明确负样本必须沿用原始链路。

### 4.3 外部门禁

在 speaker-disjoint 外部集上必须同时满足：

| 指标 | 门槛 |
| --- | ---: |
| correct-wrong enrollment speaker-score gap | `>= 0.05` |
| speaker-cluster bootstrap 95% CI lower | `> 0` |
| `SIR <= 0 dB` ASR CER 相对下降 | `>= 15%` |
| helped/harmed 字符比 | `>= 3` |
| target-only CER 退化 | `< 0.005` |
| target-absent 非空输出率 | `<= 1%` |
| 全量平均耗时增幅 | `<= 10%` |
| 异常 | 无 NaN、OOM、空波形、轨道重复或目标过抑制 |

必须比较 correct、wrong、random 和 zero enrollment。若四种 enrollment 输出近似一致，说明身份条件没有因果作用，立即 No-Go。

### 4.4 A 集门禁

外部全部通过后，才允许一次冻结 A shadow：

- RR 不低于 `0.93038`。
- 综合分显著优于 V5。
- 每个新增 false accept 必须对应至少 `20.07` 个净减少错误字符。
- 输出共同错误列表、拒识样本列表、模型分歧列表和试听清单。
- 多模型共同失败样本必须提示人工试听，但试听结论不得转化为 A-ID 规则。

## 5. V27c：低成本辅助与研究上限

### 5.1 FireRedVAD 辅助

只作为 segmentation shadow。若它能改善目标帧覆盖且不增加负样本目标证据，再加入 V27b overlap detector；不得仅凭公开 VAD F1 替换当前链路。

### 5.2 条件降噪

MossFormerGAN/FRCRN 只处理“单目标说话人 + 低 SNR、无明显重叠”样本。必须保留原音频与增强音频双路 ASR，禁止以 PESQ、DNSMOS 或 SI-SDR 单独决定晋级。

### 5.3 SE-DiCoW 上限实验

仅在 V27b 无法救回重叠目标语音时启动。不得使用默认 CC BY-NC diarizer；只能接收由可提交组件生成的目标帧掩码。其主要问题是 Whisper 中文能力和额外延迟，因此只作为 TS-ASR 结构性上限，不阻塞主提交。

## 6. 版本顺序与停止条件

```text
V27a FireRedASR2-AED
  |-- Go -> V27b 使用 FireRedASR2-AED 作为 selected-track ASR
  |-- No-Go -> 保留 SenseVoice，仍可独立评估 V27b

V27b MossFormer2 + CAM++ separate-select
  |-- Go -> V27d 固定路由、效率和提交回归
  |-- No-Go -> 停止波形分离，进入 V27c/SE-DiCoW research-only

任一阶段不通过来源、许可、身份因果、target-absent 或 RR 门禁
  -> 立即回退 v5_post_block
```

不得因为时间充足而反复消费同一个 A holdout。每个候选只有一次冻结 Full A shadow；失败后必须改变机制或使用新的外部验证证据，不能围绕 A badcase 调参。

## 7. 乐观目标与合理预期

以下仅用于资源规划，不是预先宣称的结果：

- FireRedASR2-AED 若减少 accepted error 的 `15%~25%`，Full A CER 可能达到约 `0.350~0.367`。
- 若 separate-select 再净救回误拒删除错误的 `20%~30%`，理论上可额外降低约 `0.043~0.065`。
- 两者叠加的乐观工程目标约为 CER `0.29~0.33`，RR 保持 `>=0.93038`。
- CER `3%~5%` 是普通 ASR 数据上的参考，不能作为本赛题含拒识、重叠和目标身份条件下的可直接目标。

## 8. 项目硬边界

- Dataset A 不用于训练、伪标签、hard-negative mining、normalizer、prompt 或 adapter 更新。
- 推理不得读取 `pos/neg`、目录名、label、CER、人工修正文或 A-ID 先验。
- 使用 `neg_new.jsonl`；B 集不会提供 pos/neg 先验。
- 模型权重、代码、配置、数据 manifest、随机种子和 Git commit 必须可追溯。
- 所有推理断网运行，官方效率按 L20、`batch=1` 复核。
- 未通过完整门禁前，不修改 `src/infer.py`、`run_final.ps1` 和正式提交 JSON。
- V5 始终是故障回退路径；新模块超时、OOM、异常输出或加载失败时必须自动返回 V5。

## 9. 下一轮启动 `/goal`

```text
/goal 在 C:\Users\wfy\Desktop\voice_recognize 启动 V27a FireRedASR2-AED successor test。冻结并保留 V25a、V25a.2、V25b、V26b 的全部 No-Go receipt，不修改 src/infer.py、run_final.ps1、正式提交 JSON 或 v5_post_block。先核验 FireRedASR2-AED 官方代码、模型权重、tokenizer、许可证、固定 revision、SHA256、Python/Linux/L20 离线依赖和 batch=1 加载；来源门禁通过后，仅使用外部中文 speaker-disjoint 数据完成最多 512 条普通话、噪声、混响、低音量和重叠压力预检。外部预检通过后，冻结全部解码参数，只执行一次 Dataset A blind shadow：沿用 V5 的 accept/reject、speaker score、post-block 和阈值，仅替换 ASR raw transcript 并执行相同文本规范化。输出逐条原始/候选文本、helped/harmed 字符、共同错误和试听列表、paired bootstrap 1000 次 CI/p-value、batch=1 P50/P95/总时长、峰值 CUDA/RSS、模型与配置 SHA256、Git Commit ID、experiment_matrix.csv 和 completion receipt。Go 条件必须同时为：固定路由 Full A CER 比 0.394028595 绝对下降 >=0.015，helped_characters >=3*harmed_characters，95% CI 不跨 0 或 p<0.05，RR 与 0.930379747 完全一致，无新增空文本/重复/乱码/明显幻觉，batch=1 总耗时增幅 <=20%；否则输出 NO_GO_FIREREDASR2_KEEP_V5。通过时只输出 GO_TO_V27B_CONDITIONAL_SEPARATE_SELECT。禁止使用 A 标签调 beam、prompt、阈值、selector 或后处理规则，禁止顺带测试 Qwen3-ASR、GLM-ASR、TSE、降噪或其他模型。
```
