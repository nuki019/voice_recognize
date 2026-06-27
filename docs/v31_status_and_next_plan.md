# XH-202615 V3.1 状态总结与下一步计划

本文档用于承接当前工程状态，明确下一轮优化从哪里开始、先做什么、验收标准是什么。它不是替代完整方案文档，而是下一阶段开发执行文档。

## 1. 当前结论

当前项目已经从最初的 `SenseVoice + VAD + CAM++ 静态阈值` 推进到 `SenseVoice + VAD + CAM++ + 动态拒识 + 音频质量诊断 + 段级目标说话人证据`。

最重要的结论仍然成立：

- 当前问题不是单纯调一个 CAM++ 阈值可以解决。
- 静态阈值会在正样本误拒和负样本误接受之间反复折中。
- 真正需要的是唤醒音频条件下的目标说话人片段证据、动态拒识决策，以及后续可选的多说话人模型融合或目标说话人增强。

V3.1 的主要价值不是直接让 CER 大幅下降，而是把段级证据从“缺失严重、不可用”推进到“覆盖基本可用、可以进入校准搜索”。

## 2. 当前可用配置

### 2.1 平衡默认：Speaker-Aware V2

适用场景：优先保持 CER，同时 RR 不低于静态 CAM++ 基线。

关键结果：

| 指标 | 值 |
| --- | ---: |
| A 集正样本 CER | `0.402019` |
| A 集负样本 RR | `0.898734` |
| 正样本误拒 | `341/1364` |
| 负样本误接受 | `48/474` |

推荐定位：

- 作为当前最稳的平衡基线。
- 后续所有新模块都应先和它对比。
- 如果新方案 CER 高于 `0.402019` 且 RR 没有明显收益，不应替换默认方案。

### 2.2 RR 稳健备选：Speaker-Aware V3.1

适用场景：担心隐藏 B 中负样本更难、误触发代价更高，希望牺牲少量 CER 换 RR 稳定性。

V3.1 已完成改动：

- 放宽段级能量检测参数：
  - `segment_evidence_min_rms=0.001`
  - `segment_evidence_threshold_ratio=1.8`
  - `segment_evidence_min_segment_s=0.18`
  - `segment_evidence_merge_gap_s=0.25`
  - `segment_evidence_pad_s=0.12`
- 新增 `segment_evidence_fallback_full_score=true`。
- CSV 新增 `segment_fallback_used`。
- 低分救援分支默认启用轻量段证据底线：
  - `dynamic_low_min_segment_max_score=0.12`

段级证据覆盖提升：

| 配置 | 正样本无段 | 负样本无段 |
| --- | ---: | ---: |
| 旧 V3 | `409/1364` | `69/474` |
| V3.1 | `59/1364` | `5/474` |

V3.1 evidence run 本身不改变主决策时的全 A 结果：

| 指标 | 值 |
| --- | ---: |
| A 集正样本 CER | `0.402019` |
| A 集负样本 RR | `0.898734` |
| 正样本耗时 | `264.276s` |
| 负样本耗时 | `85.440s` |

低分救援段门控的 post-hoc 估计：

| 指标 | 值 |
| --- | ---: |
| A 集正样本 CER | `0.406013` |
| A 集负样本 RR | `0.907173` |
| 正样本误拒 | `347/1364` |
| 负样本误接受 | `44/474` |

推荐定位：

- V3.1 不应替代 V2 作为 CER 优先默认。
- V3.1 可作为 RR 稳健备选，尤其适合隐藏 B 负样本干扰更强的风险预案。
- 不要对灰区和高分样本启用硬段门控，目前段分数仍与正样本有明显重叠。

## 3. 当前问题诊断

### 3.1 ASR-only 仍是正样本 CER 上界参照

已知 `SenseVoice + VAD` 正样本 CER 为 `0.372056`。当前 V2/V3.1 的 CER 为 `0.402019`，主要差距来自 speaker decision 误拒，而不是 ASR 本身退化。

下一步要优化的不是盲目加强文本纠错，而是降低“真实目标说话人被拒识”的比例。

### 3.2 负样本误接受仍集中在二阶判别不足

当前负样本 RR `0.898734`，仍有 `48/474` 个负样本被接受。V3.1 的段证据显示：

| 分组 | `segment_max_score` 中位数 | p90 |
| --- | ---: | ---: |
| 正样本 accepted | `0.3895` | `0.5429` |
| 负样本 false accepted | `0.2693` | `0.4304` |
| 负样本 rejected | `0.0884` | `0.2231` |

说明段证据有区分度，但不能单独硬切。更合理的方向是把段证据与文本质量、speaker score、ASR domain score 做校准融合。

### 3.3 现有搜索仍偏网格规则，缺少校准模型

`search_decision_policy.py` 当前是规则网格搜索，优点是可解释、容易复现；缺点是只能搜索手工设定的阈值组合，无法学习特征交互。

下一阶段应增加一个轻量校准器，用 A 集交叉验证学习二次拒识分数，而不是继续无限扩展阈值网格。

## 4. 下一步推荐路线

推荐按下面顺序推进，不建议跳到大型 TSE 或微调，因为当前还有更低成本的收益空间。

### 阶段 1：实现校准型二阶拒识器

目标：在不重跑 ASR 的前提下，利用现有 error CSV 做离线校准。

输入特征：

- `speaker_score`
- `decision_speaker_score`
- `domain_score`
- `raw_asr_text` 长度
- unique char ratio
- `cmd_duration_s`
- `cmd_rms`
- `cmd_speech_ratio`
- `cmd_snr_db`
- `rms_ratio`
- `segment_max_score`
- `segment_top2_mean_score`
- `segment_kept_ratio`
- `segment_fallback_used`

实现建议：

- 新增 `src/calibrate_decision.py`。
- 先用纯 Python/NumPy 实现 logistic regression 或分段线性打分，避免新增重依赖。
- 使用 5 折交叉验证，按样本级划分。
- 输出候选阈值表和可复现 YAML 配置。
- 训练目标不要只最大化总 objective，要同时约束：
  - CER 不差于 V2 太多；
  - RR 高于 `0.898734`；
  - 负样本 false accepts 明显下降。

验收目标：

| 指标 | 优先目标 | 最低接受 |
| --- | ---: | ---: |
| A 集正样本 CER | `<=0.390` | `<=0.402019` |
| A 集负样本 RR | `>=0.910` | `>=0.898734` |
| 负样本误接受 | `<=42/474` | `<=48/474` |

如果无法同时达成，至少要产出清晰的 Pareto 曲线：CER/RR 之间每个可选点的代价。

### 阶段 2：ERes2NetV2 与 CAM++ 融合

目标：降低单一 CAM++ speaker score 的误拒和误接受。

实现建议：

- 在现有 `speaker_backend=funasr_eres2netv2` 基础上新增融合脚本，不先改主推理链路。
- 对 0.14-0.38 speaker score 灰区样本重算 ERes2NetV2 分数。
- 输出 `eres2net_score`、`score_gap`、`score_mean`、`score_min`、`score_max` 到增强 CSV。
- replay 搜索时加入融合特征。

建议数据流：

```text
已有 V3.1 error CSV
  -> 选取 speaker_score 0.14-0.38 样本
  -> 追加 ERes2NetV2 分数
  -> 融合 CAM++/ERes2NetV2/segment evidence
  -> 校准型二阶拒识
```

验收目标：

- 正样本误拒减少至少 `20` 条，且负样本误接受不增加。
- 或负样本误接受减少至少 `5` 条，且 CER 增幅不超过 `0.01`。

### 阶段 3：改进领域语法纠错，降低 dev 词典依赖

目标：保留文本后处理收益，但降低隐藏 B 过拟合风险。

当前原则：

- `configs/commands_from_dev.txt` 只作为本地对照和 accepted 后纠错资源。
- 不把完整 dev 标签词典作为负样本接受信号。

下一步实现：

- 建立设备、动作、数值、单位、场景、媒体、生活 QA 的规则实体表。
- 对 ASR 输出做局部实体归一化，而不是整句最近邻替换。
- 维护噪声文本黑名单，但黑名单只参与拒识，不参与正样本纠错。

验收目标：

- ASR-only + 规则纠错的 CER 明显低于 `0.372056`。
- 动态拒识链路中，规则纠错不能导致 RR 低于当前 V2。

### 阶段 4：目标说话人片段门控/TSE 预研

目标：真正处理重叠语音，而不是只做整段/片段打分。

短期低成本版本：

- 保留当前 V3.1 段检测。
- 对高相似片段做 soft gate，而不是硬拼接：
  - 高分段保留原幅度；
  - 低分段衰减 6-12dB；
  - 保持时间轴不变，避免 ASR 因拼接断裂退化。

中期高收益版本：

- 接入 SpeechBrain SepFormer 或其他 TSE/分离模型做离线实验。
- 只在灰区样本触发，控制推理耗时。
- 比较三种输入 ASR 的结果：
  - 原始音频；
  - soft gate 音频；
  - TSE 增强音频。

验收目标：

- 对重叠/低 SNR 子集 CER 有明显下降。
- 全 A 总耗时仍可控，目标不超过 `220s/全A集` 需要另做效率优化，否则只能作为增强备选。

### 阶段 5：SNR 与重叠增强评测集

目标：让验证集贴近赛题隐藏 B，而不是只在原始 A 集调参。

构造方法：

- 从正样本抽目标命令。
- 从负样本抽干扰人声。
- 混合成 SNR `-5/0/5dB`。
- 设置重叠率 `0/25/50/75/100%`。
- 加入白噪声、空调类稳态噪声。

输出指标：

- 每档 SNR 的 CER/RR。
- 每档重叠率的 CER/RR。
- 增强模块触发率与耗时。

验收目标：

- 新策略不能只在原始 A 集有效。
- 至少在 `0dB` 和 `50%` 重叠率下优于 V2。

## 5. 推荐执行顺序

1. 固化当前 V2/V3.1 结果，确保 README 和 docs 可复现。
2. 新增 `src/calibrate_decision.py`，先做离线校准，不改推理主链路。
3. 用 V3.1 CSV 跑 5 折校准，输出 Pareto 表。
4. 如果校准结果优于 V2，新增配置 `configs/speaker_aware_v4_calibrated.yaml`。
5. 追加 ERes2NetV2 灰区分数，重新校准。
6. 再考虑 soft segment gate 或 TSE，不要提前引入高耗时模块。
7. 最后补效率报告：总耗时、平均 RTF、显存峰值、模型参数量。

## 6. 下一轮最小任务清单

下一次开发建议只做一个闭环：

```text
V3.1 full A CSV
  -> calibrate_decision.py
  -> 5-fold CV
  -> Pareto CSV
  -> 推荐 V4 配置
  -> README/docs 更新
```

需要产出的文件：

- `src/calibrate_decision.py`
- `configs/speaker_aware_v4_calibrated.yaml`
- `docs/v4_calibrated_decision_results.md`
- `outputs/decision_calibration_v4.csv`，不提交到 Git

最小验收线：

- `python -m compileall src` 通过。
- `label_oracle` 正样本 CER 为 `0`。
- `empty` 负样本 RR 为 `1`。
- V4 replay 至少给出一个点满足：
  - CER `<=0.402019`
  - RR `>=0.898734`
- 如果达不到，必须保留 V2/V3.1，不替换默认配置。

