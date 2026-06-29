# XH-202615 V17 难度感知系统级重构计划

本文档基于当前项目文档、最新 V11/V15/V16 实验结果，以及新增分析材料，定义下一轮“大胆优化和重构”的实施路线。由于距离提交时间充足，后续可以探索结构性优化；但所有探索必须以当前可提交链路为安全基线，不能把未经完整验证的路由、降噪、TSE、FP16 或 ONNX 临时切入默认提交。

当前安全基线：

```text
run_final.ps1 default profile = v5_post_block
实际默认链路 = V5 post-block + V12/V13/V14 after-decision 文本后处理 + V16 deterministic feature cache
fallback = v42_balanced -> v2_safe
```

当前事实：

- V5 原始规则 `text_len>=11 AND segment_mean_score<=0.28` 是有效的后置止血规则，但不是难度感知系统。
- V12/V13/V14 已证明是低风险 after-decision 文本收益，未改变拒识边界。
- V11 acoustic fusion 在最终决策层融合 F0/HNR/频谱特征未超过 V5，说明物理特征放在最终决策层“来晚了”。
- V15 conditional denoise 在 locked stress online 验证中 CER 轻微退化、RR 持平、耗时增加，不能上线。
- V16 cache 不改变输出，能减少 `audio_quality` 阶段耗时，但端到端收益受 ASR、speaker score、segment evidence 主瓶颈限制，不能宣传为显著加速。

本轮总目标：

```text
从“全样本同一计算路径 + 静态后置规则”
升级为
“难度感知、资源自适应、可回退的抗干扰语音指令识别系统”
```

## 1. 核心判断

### 1.1 当前硬天花板

当前系统的主要瓶颈不再是单个阈值。

| 问题 | 当前表现 | 结论 |
| --- | --- | --- |
| V5 规则固定 | Easy/Hard 样本都走同一路径 | 无法按样本难度分配计算资源 |
| 物理特征后置 | V11 OOF 未超过 V5 | 物理特征应前置做路由/增强触发 |
| 降噪误伤 | V15 locked stress CER 退化、RR 持平 | 降噪只能极窄 HardPath 触发 |
| cache 收益弱 | V16 仅节省 audio quality 阶段 | 真正效率瓶颈是 ASR、CAM++、segment evidence |
| 全局平均掩盖问题 | Full A / locked-B 总分无法解释 Hard 桶 | 必须建立难度分桶验收体系 |

### 1.2 新方向

后续不再以“再堆一条拒识规则”为主线，而是建立四个支柱：

1. 难度感知分桶评估。
2. 物理声学特征前置路由。
3. HardPath 条件增强与目标保留性评估。
4. 动态计算图裁剪与效率回归。

## 2. 总体边界

1. 当前默认提交链路保持不变，所有新功能先走 research profile。
2. 新路由不得使用 `label`、`cer`、`ref_chars`、人工试听结论或完整 dev 标签词典作为推理特征。
3. 评估分桶可以使用 stress manifest 中的 `snr_db/overlap_pct/noise_mode`；真实推理路由不能使用这些 manifest 标签，只能使用音频可计算特征。
4. 所有阈值只能在 A 集训练/开发切分中确定，locked stress 作为冻结后验证，不允许反复调 locked stress。
5. 任一候选若 Easy 桶退化，直接否决，不得用 Hard 桶收益抵消。
6. 任一候选若不能一键回退到当前默认链路，不得进入 `run_final.ps1` 默认。

## 3. V17 阶段一：难度分桶与路由 Shadow Mode

### 3.1 目标

建立统一的难度分桶和路由诊断体系。第一阶段只打标签、不改变输出。

### 3.2 评估分桶

评估分桶用于分析，不一定都能作为真实推理特征。

| 维度 | Easy | Medium | Hard | 说明 |
| --- | --- | --- | --- | --- |
| SNR | `>10dB` | `0~10dB` | `<0dB` | 可由音频质量估计 |
| overlap | `0%` | `1~50%` | `>50%` | 仅 stress manifest 可直接使用，真实推理需用 proxy |
| noise mode | clean/white | steady | speech | 仅 stress manifest 可直接使用 |
| acoustic cluster | cluster 0 | cluster 1 | cluster 2 | 基于 F0/HNR/flatness/centroid 无监督聚类 |
| decision margin | high confidence | medium | low confidence | 基于 speaker/segment/domain/text risk |

真实推理路由只能使用：

```text
cmd_snr_db
cmd_speech_ratio
spectral_flatness
spectral_centroid
f0_similarity
hnr_similarity
speaker_score
domain_score
raw_text_len or content_len
```

不能使用：

```text
manifest overlap_pct
manifest noise_mode
label
cer
ref_chars
manual listening tags
```

### 3.3 路由标签

首版只输出 `route_tag`，不改变决策。

```text
FastPath:
  cmd_snr_db > 12
  AND f0_similarity > 0.65
  AND spectral_flatness_mean < 0.40
  AND speaker_score clearly above rejection boundary

HardPath:
  cmd_snr_db < 5
  OR noise_floor_flag == true
  OR f0_similarity < 0.35
  OR hnr_similarity low
  OR decision margin low

NormalPath:
  otherwise
```

这些阈值只作为初始规则，必须在 A 集开发切分中验证；若 locked stress 后再调，必须重新生成一个新的 held-out stress manifest。

### 3.4 实现

新增：

```text
src/build_difficulty_buckets.py
src/acoustic_router.py
configs/speaker_aware_v17_acoustic_router.yaml
docs/v17_difficulty_router_shadow_results.md
outputs/v17_route_shadow_full_a.csv
outputs/v17_route_shadow_locked_b.csv
```

### 3.5 输出

必须输出：

```text
route_tag
difficulty_bucket
snr_bucket
overlap_bucket
acoustic_cluster
decision_margin_bucket
route_feature_missing_flags
```

### 3.6 验收

| 项目 | 通过标准 |
| --- | --- |
| Shadow mode | 输出 JSON 与当前默认完全一致 |
| 特征覆盖 | 缺失率 `<1%`；缺失必须有 fallback |
| 路由耗时 | p95 目标 `<10ms/sample`，优化目标 `<5ms/sample` |
| 分桶报告 | Full A、locked stress 都输出 CER/RR by bucket |
| Easy 桶诊断 | 明确 Easy 桶当前基线错误来源 |
| Hard 桶诊断 | 明确 Hard 桶最主要 CER/RR 损失来源 |

## 4. V18 阶段二：Segment Evidence 自适应计算

### 4.1 目标

减少 segment evidence 的无效计算，同时不破坏 V5/V14 输出。

当前 runtime 审计显示主要瓶颈是：

```text
ASR + speaker_score + segment_evidence
```

V16 cache 只优化 audio quality，不够。V18 直接攻击 segment evidence 窗口数。

### 4.2 两级推进

#### 4.2.1 Exact-output 优化模式

目标是减少计算，但输出必须逐条一致。

策略：

- 短音频 `<3s`：减少候选窗口数量，但保留能覆盖原最高分窗口的保守机制。
- 长音频 `>6s`：先用 VAD/能量筛选 Top-N 段，再对 Top-N 细打分。
- 若 route 为 HardPath：恢复完整 segment evidence。
- 若任一必要特征缺失：回退原始全量 segment evidence。

验收：

```text
submission JSON 逐条一致
error CSV 关键字段一致或决策字段一致
CER/RR 完全一致
segment window count 下降 >=20%
end-to-end duration 有可测下降
```

#### 4.2.2 Metric-safe 候选模式

如果无法做到逐条一致，则候选必须过完整指标门槛。

验收：

```text
Full A CER/RR 不低于当前默认
locked stress CER/RR 不低于当前默认
Easy 桶不退化
RR McNemar 不显著变差
CER bootstrap 不显著变差
duration 下降 >=10%
```

### 4.3 实现

新增或修改：

```text
src/segment_evidence.py
src/infer.py
configs/speaker_aware_v18_dynamic_segment.yaml
docs/v18_dynamic_segment_evidence_results.md
outputs/v18_segment_window_audit.csv
```

建议参数：

```text
--dynamic-segment-mode off|exact|metric_safe
--dynamic-segment-fastpath-window-scale 0.5
--dynamic-segment-long-audio-top-k 3
--dynamic-segment-hardpath-full true
```

### 4.4 注意问题

- 当前 V5 post-block 依赖 `segment_mean_score`，不能简单跳过 segment evidence。
- FastPath 跳过 segment evidence 只有在“输出一致”或“指标完整通过”时才可接受。
- 如果只是 window count 下降但端到端耗时没降，不能作为效率成果宣传。

## 5. V19 阶段三：HardPath 条件增强

### 5.1 目标

只救 Hard 桶，不伤 Easy 桶。所有增强先作为 HardPath research profile，不能默认全量启用。

### 5.2 谱减法降噪替代 V15 Wiener/AGC

V15 失败说明全量或粗条件降噪会误伤。V19 改为更窄触发：

触发条件：

```text
route_tag == HardPath
AND cmd_speech_ratio < 0.25
AND noise_floor_flag == true
```

处理：

```text
spectral subtraction
-> re-analyze audio quality
-> if snr improvement < 1dB: fallback original audio
-> if target preservation check fails: fallback original audio
```

目标保留性检查：

```text
speaker_score_after >= speaker_score_before - 0.03
segment_max_after >= segment_max_before - 0.03
raw_asr_text_after not explosively longer
```

### 5.3 CAM++ 分数驱动软掩码

这是 soft gate 的受控重做，不再全量使用。

策略：

```text
segment_score >= 0.30: 保留原幅度
segment_score <= 0.15: 衰减 -20dB
0.15 < score < 0.30: 线性插值
```

熔断：

```text
single sample processing time > 2x V5 average: fallback original
target preservation check fail: fallback original
```

### 5.4 SepFormer / 双轨分离

SepFormer 不作为第一优先级。只有 V19 谱减法/软掩码无法解决 Hard 桶，且触发率足够低时才尝试。

若尝试，必须满足：

```text
best_track_campp_score - second_track_campp_score >= margin
otherwise fallback original
```

普通双人分离不是 enrollment-conditioned TSE，不能直接认为分离出的第一轨就是目标说话人。

### 5.5 实现

新增：

```text
src/hardpath_enhance.py
src/target_preservation_check.py
configs/speaker_aware_v19_hardpath_enhance.yaml
docs/v19_hardpath_enhancement_results.md
outputs/v19_hardpath_trigger_samples.csv
outputs/v19_hardpath_runtime.csv
```

### 5.6 验收

| Bucket | 验收标准 |
| --- | --- |
| Easy | CER/RR 不得退化 |
| Medium | CER/RR 持平或提升 |
| Hard | CER 下降 `>=3%`，RR 下降 `<1%` |
| Global | Full A 与 locked stress quality 不低于当前默认 |
| Runtime | 全量 duration 增幅 `<=10%` |
| Trigger | HardPath 触发率受控，建议 `<=15%` |
| Significance | V19 vs current default paired test 通过或至少不显著变差 |

## 6. V20 阶段四：FastPath FP16 / ONNX / 计算图裁剪

### 6.1 目标

在 Easy/FastPath 上做有限加速，不触碰 Normal/Hard 的边界样本。

### 6.2 FastPath FP16

不做全量 FP16。只在 FastPath 使用 `autocast`：

```text
route_tag == FastPath
AND decision_margin high
AND speaker_score far above boundary
```

验收：

```text
FastPath FP16 vs FP32 output identical rate = 100%
或 CER/RR 差值绝对值 < 0.001
Easy 桶无退化
Full A / locked stress 全量 delta < 0.002
```

### 6.3 ONNX / TensorRT

仅作为实验，不进入默认。

优先范围：

- SenseVoice encoder。
- 只用于 FastPath。
- VAD、decoder、speaker model 仍保留原后端。

原因：

- FastPath 样本远离拒识边界，数值扰动风险较低。
- Normal/Hard 样本更容易因阈值抖动造成 CER/RR 损失，不适合先上 ONNX/TensorRT。

### 6.4 ASR 调用裁剪

原则：不牺牲正样本 CER。

允许研究：

- 强拒样本跳过 ASR。
- 但必须保证正样本误拒不会上升。
- 任何 skip-ASR 策略必须先在 shadow mode 统计“如果跳过，会伤哪些正样本”。

禁止：

- 因 speaker score 低就直接全量跳过 ASR。
- 在未验证情况下用 acoustic route 直接拒识正样本。

### 6.5 实现

新增或修改：

```text
src/runtime_guard.py
src/infer.py
configs/speaker_aware_v20_fastpath_accel.yaml
docs/v20_fastpath_acceleration_results.md
outputs/v20_fp16_fastpath_regression.csv
outputs/v20_onnx_fastpath_smoke.json
```

### 6.6 验收

| 项目 | 标准 |
| --- | --- |
| FastPath 输出一致性 | `100%` 或指标差异 `<0.001` |
| Full A CER/RR | 差异绝对值 `<0.002` |
| locked stress CER/RR | 差异绝对值 `<0.002` |
| Easy 桶 | 不退化 |
| duration | FastPath 子集显著下降；全量有可测收益 |
| CPU fallback | 仍可输出标准 JSON |
| strict validation | 通过 |

## 7. V21 阶段五：统一路由系统集成

### 7.1 目标

只有 V17/V18/V19/V20 单项验证通过后，才允许集成统一路由 profile。

候选 profile：

```text
v21_difficulty_aware
```

数据流：

```text
input(wake, cmd)
  -> acoustic_router
  -> FastPath / NormalPath / HardPath
  -> path-specific ASR / speaker / segment / enhancement
  -> current V14 text postprocess
  -> post-ASR block or path-specific guard
  -> standard JSON
```

### 7.2 路由策略

```text
FastPath:
  optional FP16 / ONNX
  reduced or skipped segment evidence only if exact-output/metric-safe validated
  lightweight RR guard

NormalPath:
  current default V5/V14 pipeline

HardPath:
  full or fine-grained segment evidence
  optional spectral subtraction / CAM++ soft mask
  strict timeout and target preservation fallback
  RR extra guard
```

### 7.3 统一验收

| 维度 | 必须通过 |
| --- | --- |
| Full A quality | `>=` 当前默认 |
| Full A CER | 不差于当前默认，硬底线不差于 V2 |
| Full A RR | 不低于当前默认 `-0.002` |
| locked stress quality | `>=` 当前默认 |
| Easy bucket | 无退化 |
| Medium bucket | 持平或提升 |
| Hard bucket | CER 下降 `>=3%` 或 quality 显著提升 |
| Runtime | 全量 duration 下降，或新增增强后增幅 `<=10%` |
| Significance | CER bootstrap / RR McNemar 报告完整 |
| Validation | strict final JSON 通过 |
| Fallback | 可一键回退 current default / v42 / v2 |

## 8. 反过拟合纪律

1. A 集用于开发和阈值设定。
2. locked stress 作为冻结后验证，不允许反复调。
3. 若 locked stress 上调参超过一次，必须重新生成一个新的 held-out stress manifest。
4. 人工试听结论只用于归因和研究方向，不允许直接作为推理规则。
5. `label/cer/ref_chars` 只用于本地评估，不得写入推理特征和最终 JSON。
6. 每个候选必须输出失败样本列表、共错样本列表和 route bucket 分析。
7. 不允许只报告全局平均，必须报告 Easy/Medium/Hard 桶。

## 9. 推荐执行顺序

### Step 1：V17 Shadow Router

```text
只打 route_tag 和 difficulty_bucket，不改输出。
```

验收：分桶报告完整，输出不变。

### Step 2：V18 Dynamic Segment Evidence

```text
优先做 exact-output 优化。
```

验收：输出逐条一致，窗口数下降，端到端耗时有收益。

### Step 3：V20 FastPath FP16 Smoke

```text
只在 FastPath 子集验证 FP16。
```

验收：FastPath 输出一致或指标差异 `<0.001`。

### Step 4：V19 HardPath Enhancement

```text
只在 HardPath + low speech ratio + noise_floor_flag 样本试验。
```

验收：Easy 不退化，Hard 有真实收益，耗时受控。

### Step 5：V21 Integrated Profile

```text
仅当 V17/V18/V19/V20 都有通过项时集成。
```

验收：Full A、locked stress、bucket、runtime、validation 全部通过。

## 10. 当前禁止事项

- 不直接把 V17/V18/V19/V20 写入 `run_final.ps1` 默认。
- 不再围绕 V9 微调规则。
- 不全量降噪。
- 不全量 TSE/SepFormer。
- 不全量 FP16。
- 不在真实测试集上观察结果后调路由阈值。
- 不把 synthetic locked-B 当作官方 B 成绩宣传。

## 11. 成功标准

本轮系统级重构只有在满足以下条件时，才能认为真正超过当前默认：

```text
current default quality 被超过
Easy bucket 零退化
Hard bucket 有可解释收益
runtime 有实质收益或增强耗时被严格控制
所有输出可 strict validation
所有新模块可关闭并回退
```

如果这些条件不满足，则当前结论保持不变：

```text
默认提交：v5_post_block + V12/V13/V14 text postprocess + V16 safe cache
研究方向：difficulty-aware routing / dynamic segment / hardpath enhancement / fastpath acceleration
```
