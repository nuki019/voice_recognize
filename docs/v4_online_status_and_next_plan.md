# XH-202615 V4 在线验证状态与下一步计划

本文档记录当前模型链路的真实状态、是否还需要重复跑全 A，以及下一阶段从哪里继续优化。结论先行：**当前不建议重复跑同一套全 A；应把 V4 在线结果固化，然后进入 V4.1 灰区 ERes2NetV2 融合与领域语法纠错。**

## 1. 当前结论

当前主链路已经从静态 `SenseVoice + CAM++ 阈值` 推进到：

```text
唤醒音频/识别音频
  -> VAD 与质量检测
  -> CAM++ 多维特征
  -> SenseVoice ASR
  -> 领域语法信号
  -> V2 动态拒识
  -> V4 校准模型二阶段救援
  -> 提交 JSON
```

V4 在线全 A 已经验证通过：

- 正样本 CER 从 V2 的 `0.402019` 降到 `0.390980`。
- 负样本 RR 保持 `0.898734`，没有增加负样本误接受。
- 正样本误拒从 V2 的 `341/1364` 降到 `295/1364`。
- 负样本误接受仍为 `48/474`。

因此，V4 可以作为当前最强的平衡候选，但仍必须保留 V2 作为安全回滚配置。当前剩余瓶颈不是单阈值，而是：**负样本误接受没有下降、目标说话人证据仍只靠 CAM++ 单模型、领域纠错仍有 dev 词典过拟合风险。**

## 2. 当前证据

### 2.1 固定基线

| 配置 | 正样本 CER | 负样本 RR | 正样本误拒 | 负样本误接受 | 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| `SenseVoice + VAD` ASR-only | `0.372056` | - | - | - | 正样本 ASR 上界参考 |
| `SenseVoice + CAM++ t=0.28 + 词典` | `0.460576` | `0.896624` | `369/1364` | `49/474` | 早期静态阈值基线 |
| Speaker-aware V2 | `0.402019` | `0.898734` | `341/1364` | `48/474` | 当前安全回滚 |
| V3.1 low segment gate post-hoc | `0.406013` | `0.907173` | `347/1364` | `44/474` | RR 优先备选 |
| V4 offline OOF | `0.392662` | `0.898734` | `285/1364` | `48/474` | 离线校准推荐点 |
| V4 online full A | `0.390980` | `0.898734` | `295/1364` | `48/474` | 当前最强平衡候选 |

V4 offline 推荐点为：

```yaml
model_type: l2_logistic
policy_mode: rescue_only
accept_threshold: 0.78
```

对应离线统计：

- CER bootstrap p-value: `0.000000`
- McNemar p-value: `0.000000`
- 校准器 p95 单样本数值耗时约 `0.0077ms`

### 2.2 V4 在线输出哈希

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/pos_v4_online_full_errors.csv` | `1364` | `07DCF9B931A653E2355D641674ABFACB84C5157B9AD456BFE1BC9CF00AD119B0` |
| `outputs/neg_v4_online_full_errors.csv` | `474` | `5F5B21EFB56D0097A3E513A0B733003182687609E24574B7EB5BF7CAB6E3AE7D` |
| `outputs/pos_v4_online_full.json` | - | `3F7C9332E3929CBBBE02B04CD526EBF55651C459FE0AD06D669065B26BE97AF2` |
| `outputs/neg_v4_online_full.json` | - | `975807EC07B77F141BCBE563301FD34EA75DFF86707E27BF55FDCEE5EEC93D94` |

V4 在线错误分布：

- 正样本 `calibrated_model_rescue`: `46`
- 负样本 `calibrated_model_rescue`: `0`
- 负样本误接受仍全部来自 V2 原本已接受的分支，说明 V4 `rescue_only` 策略没有破坏 RR，但也没有修复原有 false accept。

## 3. 是否继续跑全 A

当前不建议立刻重复跑全 A，理由如下：

- V4 在线全 A 已经产出完整正负集 CSV/JSON，并有哈希可追溯。
- 当前代码只新增了 V4 模型消费路径，没有改变 ASR、CAM++、VAD 或 V2 动态规则。
- 重复跑同一配置只会消耗 5-6 分钟级别的 GPU/ASR 时间，信息增量很低。

只有出现以下情况才需要重新跑全 A：

- 修改了 `src/infer.py` 的音频路径、VAD、ASR、speaker score 或最终决策逻辑。
- 修改了 `configs/speaker_aware_v4_calibrated.yaml` 中的模型系数、阈值或特征集合。
- 准备把 V4 设为默认提交配置，需要做最终复核。
- 需要补齐耗时、RTF、显存峰值等提交报告数据。

因此，下一步选择：**继续融合现有复杂场景方案，而不是重复跑同一套全 A。**

## 4. 下一阶段主线

推荐按下面顺序推进，所有阶段都以 V2 和 V4 online full A 作为双基线。

```text
V4 online CSV
  -> V4.1 ERes2NetV2 灰区补评分
  -> 融合 CAM++/ERes2NetV2/质量/文本/segment evidence
  -> 新校准器与 Pareto 搜索
  -> 可选在线灰区触发
  -> 领域语法纠错
  -> soft segment gate / TSE 预研
  -> SNR 与重叠压力评测
```

## 5. V4.1：ERes2NetV2 灰区融合

### 目标

解决单一 CAM++ 分数对重叠语音、相似音色、低信噪比场景的不稳定问题。V4 已经证明“只救援 V2 拒识样本”能降 CER 且不伤 RR，但不能降低 V2 原有 `48/474` 个负样本误接受。V4.1 应优先补强这部分的 speaker evidence。

### 实现方案

新增脚本：

```text
src/append_eres2net_scores.py
```

输入：

- `outputs/pos_v4_online_full_errors.csv`
- `outputs/neg_v4_online_full_errors.csv`
- 原始 `datasetA/pos.jsonl`、`datasetA/neg.jsonl`

触发策略：

- 默认只对不确定样本触发，控制耗时。
- 初始灰区建议：`0.14 <= speaker_score <= 0.38`。
- 另加一组二阶风险触发：V4 已接受但 `calibrated_model_score < 0.70` 或 `domain_score < 0.30`。
- 目标触发率：全 A `<=30%`，否则先不进主链路。

新增字段：

- `eres2net_score`
- `score_gap`
- `score_mean`
- `score_min`
- `score_max`
- `eres2net_status`
- `eres2net_latency_ms`

输出：

- `outputs/v41_eres2net_enriched.csv`
- `configs/speaker_aware_v41_fused.yaml`
- `docs/v41_eres2net_fusion_results.md`

### 验收指标

优先目标：

- 正样本 CER `<=0.385`
- 负样本 RR `>=0.905`
- 负样本误接受 `<=45/474`
- ERes2NetV2 触发率 `<=30%`

最低接受目标：

- 正样本 CER 不差于 V4 online `0.390980`
- 负样本 RR 不差于 V4/V2 `0.898734`
- 负样本误接受不超过 `48/474`

如果 V4.1 只降低 CER 但 RR 下降，不能替代 V4；如果只提升 RR 但 CER 回退到 V2 以上，则只作为 RR-priority 备选。

## 6. V4.2：领域语法纠错

### 目标

保留词典后处理收益，但降低隐藏 B 对 dev 标签全集的过拟合风险。

当前原则：

- `configs/commands_from_dev.txt` 只允许作为本地对照实验或 accepted-after-decision 纠错资源。
- 不把完整 dev 标签词典作为负样本接受信号。
- 不使用 `label`、`cer`、`ref_chars`、人工修正文本作为推理特征。

### 实现方案

新增轻量规则资源：

```text
configs/domain_entities.yaml
```

实体层级：

- 动作：打开、关闭、调高、调低、暂停、继续、播放、切换、查询
- 设备：灯、空调、窗帘、电视、音箱、风扇、热水器
- 数值：温度、亮度、音量、百分比、档位
- 单位：度、摄氏度、百分比、分钟、小时
- 场景：客厅、卧室、厨房、全部、主卧
- 媒体与生活查询：音乐、新闻、天气、时间

新增模块方向：

```text
ASR 文本
  -> 拼音/近音局部归一
  -> 动作/设备/数值/单位实体识别
  -> 命令模板校验
  -> 局部纠错
  -> 后置二次拒识信号
```

关键约束：

- 只做局部实体归一，不做整句 nearest-label 替换。
- 黑名单只参与拒识，不参与正样本纠错。
- 语法纠错必须做消融：ASR-only、V4、V4+grammar。

验收目标：

- `SenseVoice + VAD + grammar` 正样本 CER 低于 ASR-only `0.372056`。
- `V4 + grammar` RR 不低于 `0.898734`。
- 纠错导致的负样本误接受新增数为 `0`，否则规则需回滚。

## 7. V5：soft segment gate / TSE 预研

### 短期低风险版本

先做 soft segment gate，不做硬拼接：

```text
识别音频
  -> VAD/能量切片
  -> 每段与唤醒音频 CAM++/ERes2NetV2 打分
  -> 分数平滑
  -> 低分段衰减 6-12dB
  -> 保持原时间轴送 ASR
```

不继续使用早期硬 segment gate 作为主方案，因为硬拼接已显示会破坏 ASR 连续性，导致 CER 退化。

### 中期高收益版本

只在灰区样本触发 TSE：

- 输入 enrollment：唤醒音频。
- 输入 mixture：识别音频。
- 输出目标说话人增强音频。
- 对比原始音频、soft gate 音频、TSE 音频三种 ASR 结果。

验收目标：

- 在重叠语音/低 SNR 子集上 CER 明显低于 V4。
- 全 A 触发率可控，不能让总推理时间失控。
- 若全 A 收益不稳定，只作为隐藏 B 风险增强备选，不进入默认提交链路。

## 8. SNR 与重叠压力评测

目标是让验证集更贴近赛题隐藏 B：SNR `-5dB` 到 `5dB`、重叠语音 `0-100%`、最多 2 个说话人。

新增脚本方向：

```text
src/build_stress_eval.py
```

构造方法：

- 从正样本抽目标命令音频。
- 从负样本抽干扰人声或环境噪声。
- 混合 SNR：`-5/0/5dB`。
- 重叠率：`0/25/50/75/100%`。
- 额外加入白噪声、空调类稳态噪声。

输出指标：

- 每档 SNR 的 CER/RR。
- 每档重叠率的 CER/RR。
- ERes2NetV2、soft gate、TSE 的触发率与耗时。

验收目标：

- 新策略不能只在原始 A 集有效。
- 至少在 `0dB` 和 `50%` 重叠率下优于 V2。

## 9. 立即执行清单

### Step 0：固化 V4 在线集成

- 保留 `configs/speaker_aware_v4_calibrated.yaml`。
- 保留 `decision_policy=calibrated_model`。
- 文档记录 V4 online full A 指标、输出哈希、与 V2 对比。
- 运行 `python -m compileall src` 与 `git diff --check`。

### Step 1：实现 V4.1 灰区补评分

- 新增 `src/append_eres2net_scores.py`。
- 对 V4 online CSV 中灰区样本追加 ERes2NetV2 分数。
- 生成 `outputs/v41_eres2net_enriched.csv`。
- 记录触发率、耗时、失败样本。

### Step 2：重新校准融合模型

- 扩展 `src/calibrate_decision.py`，允许读取 `eres2net_*` 字段。
- 输出 `configs/speaker_aware_v41_fused.yaml`。
- 输出 `docs/v41_eres2net_fusion_results.md`。
- 与 V2、V3.1、V4 online 做 paired 对比。

### Step 3：实现规则语法纠错

- 新增 `configs/domain_entities.yaml`。
- 新增或扩展领域语法纠错模块。
- 做 ASR-only 与 V4/V4.1 下的消融。

### Step 4：再决定是否重跑全 A

只有当 V4.1 或 grammar 代码进入在线链路后，才重跑全 A。下一次全 A 必须同时报告：

- 正样本 CER
- 负样本 RR
- 误拒/误接受数量
- 总耗时
- 平均 RTF
- 显存峰值
- 新模块触发率

## 10. 当前推荐默认

短期推荐：

- 默认候选：V4 `calibrated_model`
- 安全回滚：V2 `calibrated_dynamic`
- RR 优先备选：V3.1 low segment gate post-hoc 或后续 V4.1 RR-priority 点

不要在没有 V4.1/grammar 消融前，把完整 dev 标签词典、强低分救援或硬 segment gate 作为默认提交链路。
