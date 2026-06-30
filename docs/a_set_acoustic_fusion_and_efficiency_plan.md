# XH-202615 A 集后续增强计划：物理声学特征融合与工程效率优化

本文档用于承接当前 V5/V9 之后的研发方向。当前不再围绕 A 集万分之几的抖动继续堆规则，而是转向两条主线：

1. **物理声学特征融合**：用可解释的信号处理特征补充 CAM++ / segment evidence。
2. **工程效率硬仗**：在不显著影响 CER/RR 的前提下压缩推理时间和资源风险。

特别注意：本文档仍然是**针对 A 集开发和合成压力集验证的后续实验计划**。参赛最终只评估 B 集、提交脚本核查和效率，因此任何 A 集收益都不能直接等同于 B 集收益。后续所有实验都必须防止 A 集过拟合。

## 1. 当前状态与基本判断

当前仓库默认提交候选仍为：

```text
profile = v5_post_block
rule = text_len>=11 AND segment_mean_score<=0.28
```

当前可运行回退链路：

```text
v5_post_block -> v42_balanced -> v2_safe
```

当前关键判断：

- V5 与 V9 的拒识率和加权分已经非常接近。
- V9 `slot conservative block` 虽然在部分 A 集/locked stress 指标上有收益，但存在合法长文本误伤风险，且 Full A RR 提升不显著。
- 后续不建议继续围绕 V9 做 A 集边界规则堆叠。
- 下一步应围绕“更稳健的多证据融合”和“最终脚本效率/合规”推进。
- 当前 A 集负样本默认 manifest 改为 `datasetA/neg_new.jsonl`，它与旧 `neg.jsonl` 行数一致但修复了重复 `id`；旧 `neg.jsonl` 仍由 loader 自动回退到命令音频路径作为提交 id，用于历史兼容。

## 2. 重要边界

1. 不再默认推进 V9 `slot conservative block`。
2. 不允许把完整 dev 标签词典作为接受信号。
3. 不允许使用 `label`、`cer`、`ref_chars`、人工修正文本作为推理特征。
4. 所有新策略必须与 V5、V4.2、V2 在同一 manifest 上做 paired 对比。
5. A 集收益只能作为开发参考，不能声称官方 B 集有效。
6. 若新策略只在 A 集有微小收益，但 locked stress 或独立 stress 不稳，则不得替换 V5。
7. 默认提交链路继续保留 `v5_post_block -> v42_balanced -> v2_safe`，除非新方案通过完整验收。

## 3. 必须新增的错误样本审计输出

后续所有模型/规则对比实验，除了 CER/RR，还必须输出拒识样本、共错样本和人工试听样本。

当前落地状态：

- `run_final.ps1 -WithLabel -ErrorCsv ...` 已自动生成同名前缀的 `_metric_failures.csv`。
- `python -m src.evaluate ... --failure-csv ...` 已支持对已有 submission JSON 输出失败样本。
- `python -m src.a_set_error_audit --listen-limit 80` 已汇总 V2 / V4.2 / V5 / V12 / V9 的全量审计、指标失败样本、共错样本和试听队列。
- `python -m src.analyze_acoustic_risk_buckets` 已把失败样本中的声学风险标签分桶，输出 `docs/a_set_acoustic_risk_bucket_report.md`，用于决定哪些特征只做归因、哪些可进入灰区/前端降噪离线实验。
- V15 条件触发降噪已完成非默认 online wiring smoke，输出 `docs/v15_conditional_denoise_online_smoke.md`；locked stress online 固定验证见 `docs/v15_conditional_denoise_online_locked_results.md`，结论为 CER 轻微退化、RR 持平、耗时增加，因此保持 research-only，默认提交仍保持 `v5_post_block`。
- V17 难度感知 shadow router 已生成 `docs/v17_difficulty_router_shadow_results.md`，只对既有 full A / locked stress 声学特征 CSV 打 `FastPath/NormalPath/HardPath` 和难度桶标签，不修改提交 JSON，也不接入 `run_final.ps1` 默认 profile。
- V18 segment evidence 动态窗口审计已生成 `docs/v18_dynamic_segment_evidence_results.md`；baseline 本身平均窗口数很低，metric-safe 候选仅节省 `9/4773` 个窗口（`0.0019`），不足以抵消改变 segment 特征带来的 CER/RR 风险，因此不推进 online wiring。
- V19 HardPath 条件增强触发审计已生成 `docs/v19_hardpath_enhancement_results.md`；原计划字面触发在 locked stress 上触发率 `0.445556`，过宽，不适合直接上线；更窄的 `ultra_low_speech_snr6` 可作为 V19b research-only 触发候选，但必须先做目标保留性和在线 CER/RR/效率验证。
- V19b 已完成 research-only 谱减增强准备与 light-backend 目标保留性检查，见 `docs/v19b_hardpath_preservation_results.md` 和 `docs/v19b_target_preservation_results.md`；`ultra_low_speech_snr6` 共 225 条触发样本中仅 88 条通过 SNR+speaker+segment 保留性门槛（`0.391111`），因此不进入 ASR 复跑，不接入默认提交。
- V20 FastPath 加速收益审计已生成 `docs/v20_fastpath_acceleration_results.md`；FastPath-only ASR 加速 50% 的全量节省率上界约 `0.012732`，低于 `0.03` 在线实验门槛，因此不推进 FP16/ONNX 接线，后续效率方向应优先考虑 ASR/speaker/segment evidence 批处理或跨阶段缓存。
- V21 难度感知统一路由集成门禁已生成 `docs/v21_difficulty_aware_integration_gate.md`；由于 V18、V19/V19b、V20 依赖门禁均未通过，当前结论为 `do_not_create_v21_runtime_profile_dependency_gates_failed`，不创建 `v21_difficulty_aware` 在线 profile，不修改 `run_final.ps1` 默认 `v5_post_block`。
- V22 批处理与跨阶段缓存收益审计已生成 `docs/v22_batching_opportunity_results.md`；基于 V16 stage timing，`speaker_score + segment_evidence` 占整体估算耗时约 `0.543475`，若 CAM++ embedding 批处理达到 30% 阶段加速，全局节省上界约 `0.163042`，明显高于 FastPath FP16；下一步应优先做 research-only CAM++ embedding 批处理一致性 smoke，其次才是 ASR batch。
- V22a speaker batch 一致性 smoke 已生成 `docs/v22a_speaker_batch_smoke_results.md`；`light` 后端跑通 8 个样本、14 个 full/segment pair，分数差异 `0`、失败数 `0`，证明审计脚手架可用。
- V22b 已新增 research-only `src/batched_speaker.py` 和等价性审计 `docs/v22b_batched_speaker_equivalence_results.md`；FunASR/CAM++ 已在项目 conda 环境的 CUDA 小样本真实后端跑通，覆盖 16 个样本、28 个 full/segment pair，`max_abs_delta=0`、失败数 `0`，且 `batch_supported=true`；但仍未证明 Full A / locked stress 的在线加速收益。
- V22c 已新增 research-only `src/batched_asr.py`、`src/audit_v22c_batched_asr_equivalence.py` 和配置 `configs/speaker_aware_v22c_batched_asr.yaml`；SenseVoice/FunASR 已在项目 conda 环境的 CUDA 小样本真实后端跑通，覆盖 16 个样本，文本 mismatch 数 `0`，且 `batch_supported=true`；仍需 Full A + locked stress 门禁后才允许考虑 online batched ASR profile。
- V22d 已新增 research-only 集成门禁 `src/audit_v22d_batch_integration_gate.py` 和配置 `configs/speaker_aware_v22d_batch_integration_gate.yaml`；同一批样本同时审计 ASR batch 文本、整段 speaker score、segment speaker score。真实 FunASR/SenseVoice + CAM++ CUDA 小样本已通过：16 个样本，ASR mismatch 数 `0`，speaker failure 数 `0`，两路 batch 均 `batch_supported=true`。该门禁仍不修改 `src/infer.py` 或 `run_final.ps1`。
- V22e 已新增显式 `--speaker-batch-prefetch true` research-only online 接入，只批量预取 full speaker score 与 segment evidence，不批量 ASR，避免给本应拒识的样本增加 ASR 调用；CUDA 8 条小样本输出一致，duration saving ratio 为 `0.080992`，但小样本波动大，必须 Full A + locked stress 复跑后才可判断真实效率收益。
- 当前模型依赖已补齐 `funasr/modelscope/torchaudio`，并把 `numpy<2` 写入模型依赖约束；这是因为当前 Anaconda 环境中的 `scipy/sklearn/numba` 与用户级 NumPy 2 会触发 ABI 冲突，导致 FunASR import 失败。
- 这些 CSV 只用于本地 A 集诊断；`label`、`cer`、`ref_chars`、人工试听结论不得作为推理特征或正式 JSON 字段。

### 3.1 拒识样本列表

每个 profile 输出：

```text
outputs/reject_samples_<profile>.csv
```

字段至少包括：

| 字段 | 说明 |
| --- | --- |
| `id` | 样本 ID |
| `split` | 正样本/负样本 |
| `label` | 本地 A 集可用时记录 |
| `content` | 最终输出文本 |
| `raw_asr_text` | 原始 ASR 文本 |
| `rejected` | 是否拒识 |
| `reason` | 拒识/接受原因 |
| `speaker_score` | 整段 speaker 分数 |
| `segment_mean_score` | 段均分 |
| `segment_max_score` | 段最大分 |
| `domain_score` | 领域语法得分 |
| `text_len` | 输出文本长度 |
| `cer` | 本地 A 集可用时记录 |
| `audio_path` | 待识别音频路径 |
| `kws_audio_path` | 唤醒音频路径 |
| `profile` | 当前模型/规则名称 |

### 3.2 多模型共错样本列表

输出：

```text
outputs/common_error_samples.csv
```

目标是定位多个模型都容易犯错的样本，包括：

- 当前基线、V9、新融合模型都错；
- 多模型都误拒的正样本；
- 多模型都误接受的负样本；
- 当前基线对、新模型错；
- 当前基线错、新模型对。

字段至少包括：

| 字段 | 说明 |
| --- | --- |
| `id` | 样本 ID |
| `split` | 正样本/负样本 |
| `error_type` | 错误类型 |
| `profiles_failed` | 出错 profile 列表 |
| `profiles_passed` | 通过 profile 列表 |
| `label` | 本地标签 |
| `baseline_profile` | 当前基线 profile |
| `baseline_content` | 当前基线输出 |
| `candidate_content` | 候选模型输出 |
| `baseline_reason` | 当前基线决策原因 |
| `candidate_reason` | 候选模型决策原因 |
| `speaker_score` | speaker 分数 |
| `segment_mean_score` | segment 均分 |
| `f0_similarity` | F0 相似度 |
| `hnr_similarity` | HNR 相似度 |
| `noise_floor_flag` | 噪声基底标记 |
| `audio_path` | 待识别音频路径 |

### 3.3 需要人工试听样本列表

输出：

```text
outputs/listen_review_samples.csv
```

对于多个模型都容易引发错误的样本，必须在报告中明确提示用户需要人工试听。

优先试听样本类型：

- 多模型都误拒的正样本；
- 多模型都误接受的负样本；
- 当前基线与新模型决策相反，且影响 CER/RR 的样本；
- `segment_mean_score` 低但听感明显是目标说话人的样本；
- `text_len` 长、被拒识，但可能是合法长命令或生活查询的样本；
- 低 SNR、空调稳态噪声、重叠语音导致的边界样本。

报告中需要单独列出：

```text
建议人工试听 Top 50 样本
```

并说明每条样本为什么值得听。

## 4. 第一阶段：剥离伪提升，固化基线并重构决策特征

### 4.1 核心目标

将 V5 的“硬规则门禁”升级为“可泛化的多特征融合判决器”。

### 4.2 任务

1. 冻结当前参考基线：
   - V2
   - V4.2
   - V5
   - V9 offline replay，仅作为研究对照，不作为默认候选
2. 正式废弃 V9 `slot conservative block` 作为默认方向。
3. 重新审视 V5 规则：
   - 保留 `segment_mean_score` 作为核心拒识证据。
   - 实验性移除 `text_len>=11` 硬长度截断，避免未知 B 集合法长命令被误伤。
   - 该变体不得直接替换默认，必须离线 replay 和独立 stress 验证。
4. 提取底层物理声学特征：
   - 频谱质心 `spectral_centroid`
   - 谱平坦度 `spectral_flatness`
   - 噪声基底标记 `noise_floor_flag`
   - F0 轨迹统计
   - HNR
   - wake 与 command 的 F0 similarity
   - wake 与 command 的 HNR similarity
5. 训练轻量融合层：
   - Logistic Regression
   - Ridge Classifier
   - fold 内标准化
   - 输出特征权重和可解释报告

### 4.3 推荐输入特征

首版只使用：

```text
segment_mean_score
segment_max_score
speaker_score
f0_similarity
hnr_similarity
spectral_flatness_mean
spectral_centroid_mean
noise_floor_flag
asr_text_len
domain_score
```

如果 ASR 平均置信度不可稳定获取，不要伪造该字段；在报告中说明当前 ASR 后端未提供稳定 confidence。

### 4.4 产物

```text
src/acoustic_features.py
src/train_fusion_decision.py
configs/speaker_aware_v11_acoustic_fusion.yaml
docs/v11_acoustic_fusion_results.md
outputs/v11_fusion_oof_predictions.csv
outputs/v11_fusion_pareto.csv
outputs/reject_samples_v5.csv
outputs/reject_samples_v11.csv
outputs/common_error_samples.csv
outputs/listen_review_samples.csv
```

### 4.5 验收条件

| 项目 | 通过标准 |
| --- | --- |
| A 集近似质量分 | 稳定超过或持平 V5 `0.6137` |
| 5 折 CV 方差 | `<0.005` |
| Full A CER | 不差于 V2 `0.402019` |
| RR | 不显著低于 V5 |
| locked/independent stress | 不低于 V5 |
| 错误审计 | 输出拒识样本、共错样本、人工试听样本 |
| 移除长度截断变体 | 若 RR 明显下降，则不能替换 V5 |

## 5. 第二阶段：重叠语音灰区救急策略

### 5.1 核心目标

只在融合模型边界区间触发高级流程，攻克多人同时说话样本，同时避免全量推理耗时爆炸。

### 5.2 任务

1. 灰区定义：

```text
fusion_score in [0.4, 0.6]
```

具体阈值只能通过训练集/验证集确定，不能在测试集上调。

2. 对灰区样本调用轻量 SepFormer 或类似双轨分离模型。
3. 分离出两路音轨后：
   - 分别与唤醒音频计算 CAM++ 相似度；
   - 选择相似度显著更高的一轨；
   - 对目标轨重新送入 SenseVoice；
   - 或仅用于判断是否丢弃低分轨文本。
4. 加入耗时熔断：
   - 单条灰区样本处理时长不得超过 V5 单条耗时的 2 倍；
   - 超时则回退 V5 原输出。

### 5.3 产物

```text
src/grayzone_separation_rescue.py
configs/speaker_aware_v12_grayzone_sepformer.yaml
docs/v12_grayzone_separation_results.md
outputs/v12_grayzone_trigger_samples.csv
outputs/v12_separation_runtime.csv
```

### 5.4 验收条件

| 项目 | 通过标准 |
| --- | --- |
| 灰区触发率 | `<=10%`，硬上限 `<=20%` |
| 全量 duration | 增幅 `<=10%` |
| Full A CER/RR | 不低于 V5 |
| locked stress | `speech interference` 和 `50% overlap` 切片优于 V5 |
| 目标轨选择 | 若无法稳定指定目标说话人，不能进入默认链路 |

## 6. 第三阶段：前端降噪定向回归验证

### 6.1 核心目标

重新评估 RNNoise/Wiener 对 `-5dB`、空调稳态噪声、低信噪比样本的收益。

### 6.2 任务

1. 构造高价值压力子集：
   - V5 误拒的正样本；
   - V5 误放的负样本；
   - locked stress 中 `-5dB`；
   - `steady` 噪声；
   - `speech` 干扰；
   - 多模型共错样本。
2. 挂载前端降噪：
   - RNNoise
   - Wiener filter
   - 可选 spectral gating
3. 跑离线对比：

```text
raw audio + V5
denoised audio + V5
```

4. 只允许针对低 SNR / `noise_floor_flag` 样本启用，不允许全量默认。

### 6.3 产物

```text
src/frontend_denoise.py
src/evaluate_denoise_ablation.py
configs/speaker_aware_v13_denoise.yaml
docs/v13_denoise_ablation_results.md
outputs/v13_denoise_pressure_subset.csv
outputs/v13_denoise_comparison.csv
```

### 6.4 验收条件

| 项目 | 通过标准 |
| --- | --- |
| 压力子集 CER | 降低 |
| RR | 不显著退化 |
| Full A | 不低于 V5 |
| locked stress | 不低于 V5 |
| 耗时 | 增幅可控 |
| 噪声类型 | 若只改善白噪声但伤害 speech interference，不得进入默认 |

## 7. 第四阶段：效率与部署合规化

### 7.1 核心目标

在 CER/RR 漂移 `<0.002` 的前提下缩短推理耗时和显存占用。

### 7.2 任务

1. FP16 全量回归：
   - SenseVoice FP16
   - CAM++ FP16
   - segment evidence FP16
2. ONNX 预研：
   - 只做离线可行性；
   - 不直接替换默认；
   - 必须重新跑全量 A 和 stress。
3. CPU fallback：
   - 在入口检查 `torch.cuda.is_available()`；
   - 无 GPU 时平滑降级 CPU；
   - 允许慢，但不能崩溃。
4. 灰区 SepFormer 熔断：
   - 单条超时回退；
   - 总触发率受控；
   - runtime report 中记录触发次数、超时次数、回退次数。

### 7.3 产物

```text
src/runtime_fallback.py
src/runtime_guard.py
docs/v14_runtime_optimization_results.md
outputs/v14_fp16_regression.csv
outputs/v14_cpu_smoke_runtime.json
```

当前落地状态：

- 已新增 `src/runtime_guard.py`，在 `src.infer` 入口解析 `requested_device/effective_device`。
- 已将 runtime device 信息写入 runtime report，并纳入 package manifest 摘要。
- 已将阶段耗时 `stage_seconds/stage_percent_of_duration/stage_average_s` 写入 runtime report，用于定位 ASR、CAM++、segment evidence 等耗时瓶颈。
- 已新增 `docs/v14_runtime_optimization_results.md` 记录 CPU fallback smoke 边界。
- 已新增 V16 进程内确定性特征缓存，缓存 `duration_seconds` 与 `analyze_audio_quality`，并在 runtime report 中记录 cache hit/miss；locked stress 全量验证见 `docs/v16_runtime_cache_optimization_results.md`，CER/RR 与输出逐条一致，`audio_quality` 阶段耗时下降，但端到端收益受模型推理抖动影响，不应宣传为显著加速。
- 已将 V16 cache locked stress 结果纳入统一 runtime audit，输出 `docs/v16_runtime_stage_timing_audit.md`、`outputs/v16_runtime_audit.csv` 和 `outputs/v16_runtime_audit_summary.json`，用于后续判断 ASR、speaker score、segment evidence 的真实瓶颈。
- V22b/V22c/V22d 已完成 research-only 批处理接口、单组件等价性审计和组件级集成门禁，并已在项目 conda 环境完成 CUDA 小样本门禁；V22e 已显式接入 online batch-prefetch research 开关。下一步若继续推进，必须跑 Full A 和 locked stress，门槛仍是 CER/RR 绝对漂移 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
- 当前仍未启用 FP16、ONNX/TensorRT 或 segment evidence 跳过；这些属于数值型优化，必须 full A + locked stress 复跑后才能考虑。

### 7.4 验收条件

| 项目 | 通过标准 |
| --- | --- |
| FP16 全量回归 | CER/RR 与 FP32 差值绝对值 `<0.002` |
| CPU-only smoke | 能输出标准 JSON |
| 全量 duration | 不显著劣化 |
| 显存 | 不增加 |
| strict validation | 通过 |
| ONNX/TensorRT | 若导致阈值附近决策变化，必须回退 |

## 8. 第五阶段：答辩叙事与理论拔高

### 8.1 核心目标

把工程方案组织成具备严谨性和工业价值的完整方法论。

### 8.2 技术主题

```text
双路证据融合的抗干扰语音指令识别系统
```

### 8.3 叙事结构

1. 赛题不是普通 ASR，而是同时要求：
   - 目标说话人；
   - 命令识别；
   - 负样本拒识；
   - 低 SNR / 重叠语音；
   - 效率约束。
2. 一路证据：深度 speaker embedding。
   - CAM++
   - segment evidence
   - calibrated decision
3. 二路证据：物理声学特征。
   - F0
   - HNR
   - 频谱平坦度
   - 稳态噪声基底
4. 工业克制：
   - V9 虽然 A 集略有收益，但存在过拟合和误伤风险，因此不作为默认。
   - TSE/SepFormer 虽然有潜力，但效率和稳定性不足，因此只灰区触发。
   - 默认方案保持可解释、可回退、可复核。
5. 美的智能家居落地价值：
   - 不盲目堆大模型；
   - 端侧/边缘侧可提取物理特征；
   - 低资源设备上可部署轻量融合层；
   - 遇到强干扰时有稳定拒识机制。

### 8.4 产物

```text
docs/final_method_narrative.md
docs/v9_failure_case_review.md
docs/listen_review_summary.md
```

## 9. 最终验收准则

达成以下条件才允许考虑替换 V5：

1. 融合判决器 A 集加权分稳定超过或持平 V5 `0.6137`。
2. 5 折交叉验证方差 `<0.005`。
3. independent / locked stress 不低于 V5。
4. FP16 全量回归 CER/RR 与 FP32 差值 `<0.002`。
5. CPU + 无联网 smoke 能输出标准 JSON。
6. 灰区救急流程全量 duration 增幅 `<=10%`。
7. 多模型共错样本已输出。
8. 拒识样本列表已输出。
9. Top 50 人工试听样本已输出，并在报告中提示需要人工试听。
10. 没有引入标签污染或完整 dev 标签词典接受信号。
11. 若任何条件不满足，继续保持 V5 默认。

## 10. 当前优先级

请按以下顺序推进：

1. 先实现拒识样本列表、多模型共错样本列表、人工试听样本列表。
2. 再做物理声学特征提取与 V11 融合判决器。
3. 如果 V11 通过，再考虑灰区 SepFormer。
4. 如果 V11 不通过，不要继续堆重模型，先做错误样本人工试听和原因复盘。
5. 效率优化只在策略稳定后进行。
6. 所有结论都必须明确：这是 A 集和合成 stress 上的开发结论，不等于官方 B 集结果。

## 11. 本轮禁止事项

- 不再围绕 V9 的 A 集微小收益调规则。
- 不临场改 V5 阈值。
- 不默认全量 SepFormer/TSE。
- 不默认全量 RNNoise。
- 不把 A 集加权分当作最终 B 集排名保证。
- 不输出带 `label/cer/ref_chars` 的最终提交 JSON。
