# XH-202615 当前项目状态总览

更新时间：2026-06-30

本文档汇总当前 `voice_recognize` 项目的整体完成状况、默认提交策略、A 集与 locked stress 指标、各版本模块结论、剩余风险和下一步建议。它是当前多份阶段文档的总入口。

## 1. 一句话结论

当前项目已经具备**可提交条件**：

```text
默认提交 profile = v5_post_block
实际默认链路 = V5 post-block + V12/V13/V14 after-decision 文本后处理 + V16 safe cache
回退链路 = v42_balanced -> v2_safe
```

系统级重构 V17~V22 已完成一轮审计，但没有任何新模块达到替换默认提交链路的门槛。当前最合理状态是：

```text
提交线：保持当前默认，不再临场调阈值
研发线：优先推进 V22 批处理/跨阶段缓存，而不是继续堆拒识规则或降噪
```

## 2. 当前仓库状态

| 项目 | 状态 |
| --- | --- |
| 当前 Git 状态 | 以 `git status --short --branch` 和远端 `main` SHA 为准 |
| 工作区 | 持续研发中，提交前必须重新跑 `run_preflight.ps1` |
| 官方真实 B 集 | 当前工作区不存在 |
| 当前 A 集负样本 manifest | `datasetA/neg_new.jsonl`，旧 `neg.jsonl` 仅作重复 id 兼容 |
| 合成 locked stress | 已完成并用于 B 风险代理验证 |
| 默认提交脚本 | `run_final.ps1` |
| 默认 profile | `v5_post_block` |
| 回退 profile | `v42_balanced`、`v2_safe` |
| 提交校验 | strict validation 已接入 |
| runtime report | 已接入 |
| package manifest | 已接入 |

真实 B 集到手后，固定命令为：

```powershell
.\run_preflight.ps1

.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

## 3. 评测口径

根据赛题 FAQ，当前策略必须遵守：

- 正样本只计 CER。
- 正样本被错误拒识，会按删除错误计入 CER。
- 负样本只计 RR。
- 负样本输出任何非空内容，即为误接受。
- RR、内存、耗时不需要写入提交 JSON。
- 最终入围看 B 集、提交脚本核查、CER 40%、RR 40%、效率 20%。
- A 集只用于开发和临时榜参考，不能作为最终 B 集收益证明。
- 唤醒音频只作为目标说话人参考，不作为识别输出。

## 4. 当前核心指标

### 4.1 Full A 指标

| Profile / 版本 | CER | RR | 近似质量分 `0.4*(1-CER)+0.4*RR` | 判断 |
| --- | ---: | ---: | ---: | --- |
| V2 safe | `0.402019` | `0.898734` | `0.598686` | 安全回退 |
| V4.2 balanced | `0.389403` | `0.898734` | `0.603732` | A-like CER 候选 |
| 原 V5 post-block | `0.396131` | `0.930380` | `0.613700` | B-oriented 拒识基线 |
| V12 text postprocess | `0.395606` | `0.930380` | `0.613910` | 低风险 CER-only 收益 |
| V13 numeric normalization | `0.394449` | `0.930380` | `0.614372` | 低风险 CER-only 收益 |
| V14 domain corrections | `0.394029` | `0.930380` | `0.614540` | 当前默认代码行为的 A 集最佳状态 |
| V9 slot conservative block | `0.401493` | `0.936709` | `0.614086` | RR 更高但 CER 退化，不默认 |
| V11 acoustic fusion OOF | `0.408957` | `0.928270` | `0.607725` | 未过，不默认 |

当前应采用的表述：

```text
run_final.ps1 默认 profile 仍叫 v5_post_block；
但实际默认链路已包含 V12/V13/V14 的 after-decision 文本后处理。
```

### 4.1.1 指标口径说明

| 口径 | 命令/入口 | Full A 记录 | 用途 |
| --- | --- | --- | --- |
| 最终提交默认口径 | `run_final.ps1 -Profile v5_post_block`，默认 `UseLexicon=true`，包含 after-decision 词典和 V12/V13/V14 文本后处理 | CER `0.394029`，RR `0.930380` | 默认提交与回退决策 |
| V22e 审计口径 | `src/audit_v22e_online_batch_prefetch.py` 直接调用 `src.infer`，未带 `--command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision` | Full A positive CER `0.437763`，Full A negative RR `0.930380` | 只用于 sequential vs batch-prefetch 等价性和效率对照，不代表默认提交质量 |

### 4.2 Locked Stress 指标

| Profile | CER | RR | 判断 |
| --- | ---: | ---: | --- |
| V2 | `0.800313` | `0.795556` | 压力场景下明显不足 |
| V4.2 | `0.799531` | `0.795556` | 与 V2 接近 |
| V5 post-block | `0.741628` | `0.874444` | 当前 B-oriented 代理验证最优 |

locked stress 不是官方 B 集，只能证明当前策略更贴近题目描述的低 SNR、重叠和干扰说话人风险，不能替代官方 B 成绩。

## 5. 已完成并保留的能力

### 5.1 提交工程

已完成：

- `run_final.ps1` profile 化入口。
- 默认 `v5_post_block`。
- `v42_balanced`、`v2_safe` 回退。
- `run_preflight.ps1` 静态封板审计。
- `src.validate_submission` strict validation。
- `src.package_submission` 本地证据 manifest。
- runtime report：duration、RTF、显存、RSS、ASR 调用数、segment evidence 调用数。
- 禁止 `-WithLabel -PackageManifest` 混用，避免本地字段进入证据包。

状态：**通过，可提交。**

### 5.2 V12/V13/V14 文本后处理

这些模块只在 accepted 后修改文本，不改变拒识决策。

已保留：

- V12 文本规范化。
- V13 数字归一化。
- V14 领域词修正。

效果：

- CER 从原 V5 `0.396131` 降到 V14 `0.394029`。
- RR 保持 `0.930380`。
- 决策变化为 0。

状态：**通过，低风险保留。**

### 5.3 错误审计体系

已完成：

- `metric_failures_*.csv`
- `reject_samples_*.csv`
- `common_error_samples.csv`
- `listen_review_samples.csv`
- `hard_error_samples_for_review.csv`
- A 集失败分桶报告。
- 声学风险标签分桶。

当前发现：

- 多模型共同失败样本仍很多，说明主要瓶颈不是单个阈值。
- 正样本失败中既有误拒，也有 ASR 文本错误。
- 负样本误接受中有部分 domain score 较高，说明单靠语义规则不可靠。

状态：**通过，后续研发应继续使用。**

### 5.4 V16 safe cache

V16 仅缓存确定性音频特征：

- `duration_seconds(path)`
- `analyze_audio_quality(path)`

验证：

- locked stress 输出逐条一致。
- CER/RR 完全一致。
- `audio_quality` 阶段耗时下降。
- 端到端收益不稳定，因为主瓶颈是 ASR、speaker score、segment evidence。

状态：**可保留，但不能宣传为显著加速。**

## 6. 已完成但不应默认上线的模块

| 模块 | 结论 | 原因 |
| --- | --- | --- |
| V6 expected-utility router | 不默认 | RR 或许可提升，但 CER 伤害明显 |
| V7 target mask features | 不默认 | light 后端分数饱和，仅证明工具可用 |
| V8 TSE preflight | 不默认 | 无可直接使用的 enrollment-conditioned TSE 后端 |
| V9 slot confidence | 不默认 | Full A CER 退化，RR 提升不显著 |
| V11 acoustic fusion | 不默认 | OOF 差于 V5/V14 |
| V15 conditional denoise | 不默认 | locked stress CER 轻微退化、RR 持平、耗时增加 |
| V17 difficulty router | shadow-only | 可分桶诊断，但未改变输出 |
| V18 dynamic segment evidence | 不推进默认 | 窗口节省率仅 `0.0019` |
| V19 hardpath enhancement | 不推进默认 | 原触发过宽，V19b 目标保留性通过率低 |
| V20 FastPath acceleration | 不推进默认 | FastPath 覆盖率低，收益上界不足 |
| V21 difficulty-aware profile | 不创建 | V18/V19/V20 依赖门禁未过 |
| V22 batching opportunity | research-only | 找到 speaker+segment batch 作为最高收益效率方向 |
| V22a speaker batch smoke | research-only | light 后端一致性通过，证明脚手架可用 |
| V22b batched speaker scorer | research-only | 真实 CAM++ CUDA 小样本等价性通过，Full A 未验证 |
| V22c batched ASR | research-only | 真实 SenseVoice CUDA 小样本文本等价性通过，Full A 未验证 |
| V22d batch integration gate | research-only | ASR + full/segment speaker 批处理集成门禁 CUDA 小样本通过，Full A 未验证 |
| V22e online batch-prefetch | research-only | 显式开关接入 full speaker + segment evidence batch-prefetch；严格监测下 Full A 与 locked stress 均质量等价，但 locked stress 合并耗时只降 `2.20%`，未过 `>=5%` 门槛 |

## 7. V17~V22 系统级重构进展

### V17：难度分桶 / Shadow Router

状态：**完成 shadow mode。**

结果：

- Full A 与 locked stress 均输出 route/difficulty 分桶。
- route missing rate 为 0。
- route runtime p95 约 `0.02ms/sample`，开销极低。
- 只打标签，不改输出。

价值：

- 可用于分析 Easy/Medium/Hard 桶。
- 可指导后续效率和增强策略。

限制：

- 它不是可提交 profile。
- route 本身不能证明 CER/RR 会提升。

### V18：Segment Evidence 自适应窗口

状态：**审计完成，不推进默认。**

关键结果：

- exact 模式当前为 no-op。
- metric-safe 窗口节省率仅 `0.0019`。
- 收益太小，不值得承担 segment 特征变化风险。

结论：

```text
减少窗口数不是当前有效效率方向。
```

### V19 / V19b：HardPath 增强

状态：**research-only，不推进默认。**

结果：

- 原计划触发规则在 locked stress 上过宽。
- 推荐窄规则 `ultra_low_speech_snr6` 只能进入研究。
- V19b 增强音频目标保留性通过率仅 `0.391111`。

结论：

```text
HardPath 增强还不具备 ASR 复跑和上线条件。
```

### V20：FastPath FP16 / ONNX 加速机会

状态：**审计完成，不推进默认。**

结果：

- Full A FastPath 仅 `139/1838`，约 `7.56%`。
- locked stress FastPath 仅 `8/1800`。
- 50% FastPath ASR 加速假设下，全量收益不足 `3%`。

结论：

```text
FastPath FP16/ONNX 覆盖率太低，不是优先效率方向。
```

### V21：难度感知集成门禁

状态：**明确失败，不创建运行 profile。**

门禁结论：

```text
do_not_create_v21_runtime_profile_dependency_gates_failed
```

原因：

- V18 节省太小。
- V19/V19b 不具备增强上线条件。
- V20 加速覆盖太低。

### V22：批处理与跨阶段缓存机会审计

状态：**发现下一轮最有价值效率方向。**

当前主要耗时占比：

| 阶段 | 占比 |
| --- | ---: |
| ASR | 约 `36.3%` |
| speaker score | 约 `22.7%` |
| segment evidence | 约 `31.7%` |
| audio probe + quality | 约 `2.1%` |
| post-ASR | 约 `1.6%` |

最有价值机会：

| 方向 | 覆盖组件 | 理论收益潜力 | 判定 |
| --- | --- | ---: | --- |
| speaker + segment embedding batch | speaker score + segment evidence | 最高 | 下一轮优先 |
| ASR batch generate | ASR | 高 | 第二优先 |
| segment evidence embedding batch | segment evidence | 中高 | 可推进 |
| speaker full score batch | speaker score | 中 | 可推进 |
| audio probe cache only | audio probe + quality | 低 | 已基本完成，不是主线 |

V22 结论：

```text
下一轮效率主线应从“减少证据”转向“同样证据，批量执行”。
```

### V22a / V22b / V22c / V22d：批处理一致性与集成门禁

状态：**research-only；项目 conda 环境 CUDA 小样本真实后端已通过，尚未达到 online profile 门禁。**

当前结果：

- V22a 使用 `light` 后端跑通 8 个样本。
- V22a 覆盖 14 个 full/segment score pair，`max_abs_delta = 0`，失败数 `0`。
- V22b 新增 `src/batched_speaker.py`，提供 research-only `LightBatchSpeakerScorer` / `FunASRBatchSpeakerScorer` 接口。
- V22b light 后端等价性审计通过：8 个样本、14 个 pair，`max_abs_delta = 0`，失败数 `0`。
- V22b 真实 CAM++ 后端 CUDA 小样本已通过：16 个样本、28 个 full/segment pair，`max_abs_delta = 0`，失败数 `0`，`batch_supported = true`。
- V22c 新增 `src/batched_asr.py`、`src/audit_v22c_batched_asr_equivalence.py` 和 `configs/speaker_aware_v22c_batched_asr.yaml`。
- V22c 真实 SenseVoice/FunASR 后端 CUDA 小样本已通过：16 个样本，文本 mismatch 数 `0`，`batch_supported = true`。
- V22d 新增 `src/audit_v22d_batch_integration_gate.py` 和 `configs/speaker_aware_v22d_batch_integration_gate.yaml`，在同一批样本上统一审计 ASR batch 文本、整段 speaker score、segment speaker score。
- V22d 真实 FunASR/SenseVoice + CAM++ CUDA 小样本已通过：16 个样本，ASR mismatch 数 `0`，speaker failure 数 `0`，两路 batch 均 `batch_supported = true`。
- 当前 Python 环境已补齐 `funasr/modelscope/torchaudio`，并将 `numpy<2` 固化到模型依赖约束，避免 FunASR 在当前 Anaconda 环境触发 NumPy 2 ABI 冲突。
- 当前 CUDA 问题定位结论：项目 conda 环境 `C:\Users\wfy\.conda\envs\voice-recognize\python.exe` 为 CUDA Torch；系统 Anaconda `python` 是 CPU-only Torch。后续模型/CUDA 命令必须使用项目解释器或 `run_cuda_check.ps1` 确认环境。
- 这些结果只证明批处理接口和 CUDA 小样本等价性可用，不证明 Full A 上的 CER/RR 稳定性，也不证明官方 L20 GPU 环境的全量加速收益。

已完成的 CUDA 小样本命令：

```powershell
$py="$env:USERPROFILE\.conda\envs\voice-recognize\python.exe"
& $py -m src.audit_v22b_batched_speaker_equivalence --backend funasr_campp --device cuda --limit-per-manifest 8 --tolerance 0.00001
& $py -m src.audit_v22c_batched_asr_equivalence --backend funasr --model iic/SenseVoiceSmall --device cuda --vad-model fsmn-vad --language zh --use-itn --limit-per-manifest 8
& $py -m src.audit_v22d_batch_integration_gate --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --language zh --use-itn --limit-per-manifest 8 --speaker-tolerance 0.00001
```

后续若继续推进，才能实现 research-only online batched speaker/ASR profile；online 候选必须继续跑 Full A + locked stress，要求 CER/RR 绝对漂移 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。

### V22e：Online Batch Prefetch 显式接入

状态：**research-only；严格监测 Full A 与 locked stress 质量等价，但 locked stress runtime 门槛未过，不能默认上线。**

新增内容：

- `src.infer` 新增显式参数 `--speaker-batch-prefetch true`，默认仍为 `false`。
- `src/segment_evidence.py` 新增 `BatchSegmentEvidenceExtractor`，用于批量计算 segment evidence。
- `src/audit_v22e_online_batch_prefetch.py` 自动对比 sequential 与 batch-prefetch 输出、CER/RR、runtime，并采样 RSS、GPU 利用率、`nvidia-smi` 显存 used。
- `configs/speaker_aware_v22e_online_batch_prefetch.yaml` 固定边界和门禁。
- `docs/v22e_strict_monitoring_rerun_summary.md` 记录性能模式调整后的严格监测重跑结果。
- `docs/v22e_strict_locked_stress_summary.md` 记录 locked stress strict monitoring 复验结果。

严格监测重跑结果：

| Split | 质量指标 | mismatch | 时间节省 | 显存/RSS 观察 |
| --- | --- | ---: | ---: | --- |
| pos8 | CER `0.000000 -> 0.000000` | 0 | `4.73%` | allocated/RSS/GPU mem max 均微降 |
| neg8 | RR `0.750000 -> 0.750000` | 0 | `11.53%` | allocated/RSS/GPU mem max 均微降 |
| Full A positive | CER `0.437763 -> 0.437763` | 0 | `10.59%` | allocated/RSS/GPU mem max 下降，reserved 上升 |
| Full A negative | RR `0.930380 -> 0.930380` | 0 | `2.70%` | allocated 微降，RSS/GPU mem max/reserved 上升 |
| locked stress positive | CER `0.765415 -> 0.765415` | 0 | `1.24%` | allocated 微降，reserved/RSS/GPU mem max 上升 |
| locked stress negative | RR `0.874444 -> 0.874444` | 0 | `3.20%` | allocated 微降，reserved/RSS/GPU mem max 上升 |

Full A 合并口径：

```text
sequential = 592.449s
batch-prefetch = 539.357s
saving ratio = 8.96%
```

解释：

- 这说明显式 online batch-prefetch 接入路径在 Full A 上保持逐条输出、CER/RR 完全一致。
- 这里的 Full A positive CER `0.437763` 是 V22e 审计口径，不是 `run_final.ps1` 默认完整提交口径；它只用于证明 sequential 与 batch-prefetch 质量等价。
- 性能模式调整后，Full A 合并耗时出现约 `8.96%` 节省；此前非严格监测结果与本轮差异较大，说明该方向对机器状态和外部负载敏感。
- 显存侧不能只看单一指标：PyTorch allocated peak 基本微降，PyTorch reserved peak 在 Full A 上升，`nvidia-smi` used 在正样本下降、负样本上升。
- locked stress strict monitoring 已补跑，合并耗时只下降 `2.20%`，低于 `>=5%` 门槛；因此不能直接替换 `run_final.ps1` 默认路径。

## 8. 当前主要风险

### 8.1 官方 B 集未知

当前 locked stress 是合成压力集，不等于官方 B。

风险：

- 如果 B 集负样本/干扰人多，V5/V14 可能占优。
- 如果 B 集更多是强干扰正样本，需要真正恢复目标说话人内容，则当前系统仍偏弱。

### 8.2 当前仍不是目标说话人提取系统

当前默认策略本质是：

```text
ASR + speaker evidence + post-ASR block
```

它能更好地拒识和清空跑偏文本，但没有真正从重叠语音中提取目标说话人。

### 8.3 文档口径需要同步

部分旧文档仍写“V5 指标”为 `0.396131 / 0.930380`。当前更准确口径应是：

```text
默认 profile 仍为 v5_post_block；
当前代码默认链路已包含 V12/V13/V14；
Full A 当前默认行为约为 0.394029 / 0.930380。
```

另有 V22e 审计文档记录 Full A positive CER `0.437763`。该数字来自 `src/audit_v22e_online_batch_prefetch.py` 的等价性审计口径，未带默认 after-decision 词典，不代表最终提交默认质量。

### 8.4 人工试听覆盖仍偏少

目前已生成试听队列，但人工 notes 覆盖还少。继续研发前，建议先听 Top 50/80 高优先级样本，尤其是：

- 多模型共同误拒正样本。
- 多模型共同误接受负样本。
- V5/V14 与 V9 决策分歧样本。
- 低 segment mean 但可能是目标说话人的样本。

## 9. 下一步建议

### 如果目标是比赛提交

不要再修改默认策略。

执行：

```powershell
.\run_preflight.ps1

.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

若失败：

```text
v5_post_block -> v42_balanced -> v2_safe
```

### 如果目标是继续研发

优先级：

1. 人工试听 Top 50/80 共错样本，优先从 locked stress 逐条识别明细和试听候选排序表中选。
2. V22e：Full A 与 locked stress strict monitoring 均质量等价，但 locked stress runtime 未过门槛；只保留为 research-only 性能线。
3. V22b/V22c/V22d：CUDA 小样本已通过；只有后续能证明 locked stress 稳定节省 `>=5%`，才继续做更彻底的 online batched speaker/ASR profile。
4. 更新文档口径，把 V14 作为当前默认链路行为指标。
5. 暂停 V18/V19/V20/V21 默认化。

V22a 最低门槛：

```text
小样本逐条输出一致
Full A + locked stress CER/RR 绝对差 < 0.002
Full A + locked stress 合并 runtime 下降 >= 5%
PyTorch allocated、reserved、RSS、nvidia-smi used 无不可解释的大幅上升
strict validation 通过
```

## 10. 当前最终判断

当前项目已经完成：

- 可提交链路。
- 低风险文本后处理增强。
- 完整错误审计。
- 合成 B 风险验证。
- 多轮研究模块的正反证。
- 初步效率瓶颈定位。
- V22b/V22c/V22d 批处理接口、组件级集成门禁和 CUDA 小样本真实后端等价性审计。
- V22e research-only online batch-prefetch 显式接入、严格监测重跑与 Full A 质量等价性审计。

当前项目尚未完成：

- 官方 B 集验证。
- 真正目标说话人提取。
- 批处理级主耗时优化。
- V22e 的 locked stress online 门禁。
- 大规模人工试听归因闭环。

当前最稳决策：

```text
默认提交：v5_post_block + V12/V13/V14 + V16 safe cache
继续研发：V22 batching / speaker-segment embedding batch
不要默认：V9、V11、V15、V18、V19、V20、V21
```

一句话总结：

```text
项目已经达到可提交状态；后续真正值得投入的是批处理和主耗时阶段重构，而不是继续调拒识规则、降噪或 FastPath FP16。
```
