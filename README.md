# XH-202615 抗干扰语音指令识别

本项目面向 XH-202615 “复杂交互场景的抗干扰语音指令识别”赛题，当前主线是：

```text
SenseVoice ASR + FSMN-VAD + CAM++ speaker evidence + calibrated rejection + post-ASR block
```

目标是在嘈杂、远场、低信噪比和重叠语音场景下，同时优化正样本 CER、负样本 RR 和推理效率。当前默认提交入口固定为 `run_final.ps1` 的 `v5_post_block` profile；V22e 批处理预取和目标说话人提取相关工作均保持 research-only，不会自动影响最终提交。

## 赛题约束

FAQ 中影响工程实现的关键点：

| 项目 | 约束 |
| --- | --- |
| 质量指标 | CER 40%，RR 40% |
| 效率指标 | 推理时间 10%，内存占用 10% |
| A 集用途 | 开发、调参、临时排行榜参考 |
| B 集形式 | 与 A 集格式一致 |
| 计分音频 | 只统计待识别命令音频结果 |
| 负样本 | 只统计 RR，不统计 CER |
| 正样本误拒 | 按删除错误计入 CER |
| 提交 JSON | 不需要 RR、内存、耗时等额外字段 |

## 当前默认方案

默认 profile：`v5_post_block`

主要组件：

| 模块 | 当前配置 |
| --- | --- |
| ASR | `iic/SenseVoiceSmall` via FunASR |
| VAD | `fsmn-vad`，开启 merge VAD |
| 说话人证据 | FunASR CAM++ full score + segment evidence |
| 拒识策略 | V4 calibrated model + dynamic gray-zone features |
| 文本后处理 | V12/V13/V14 conservative normalization |
| 后置拦截 | `text_len>=11 AND segment_mean_score<=0.28` |
| 默认入口 | `run_final.ps1 -Profile v5_post_block` |

当前 Full A 本地记录：

| Profile / 版本 | Positive CER | Negative RR | 备注 |
| --- | ---: | ---: | --- |
| SenseVoice + VAD, no rejection | 0.372056 | - | ASR-only 召回基线 |
| V2 safe | 0.402019 | 0.898734 | 保守回退 |
| V4.2 balanced | 0.389403 | 0.898734 | A-like CER 候选 |
| V5 post-block original | 0.396131 | 0.930380 | RR 显著提升 |
| Pre-V23 default with V12/V13/V14 | 0.394029 | 0.930380 | V23 前历史默认口径 |
| V23 deterministic local reference | 0.392767 | 0.928270 | profile/阈值不变；逐 ASR RNG 重置后口径 |

这些指标是本地 A 集开发证据，不代表官方隐藏测试成绩。

V27 候选搜索已完成收束，23 个具体候选均有独立 No-Go receipt；正式提交仍保持 `v5_post_block`。统一交接入口见 [V27 最终交接总结](docs/v27_final_handoff_summary_2026-08-12.md)。

指标口径说明：

| 口径 | 命令/入口 | Full A 记录 | 用途 |
| --- | --- | --- | --- |
| V23 前默认历史口径 | `run_final.ps1 -Profile v5_post_block`，默认 `UseLexicon=true`，包含 after-decision 词典和 V12/V13/V14 文本后处理 | CER `0.394029`，RR `0.930380` | 历史默认提交与回退决策 |
| V23 当前确定性口径 | 同一 profile、模型、词典和阈值；增加元数据隔离与逐 ASR RNG 重置 | CER `0.392767`，RR `0.928270` | FAQ 无泄漏和顺序/路径不变性审计 |
| V22e 审计口径 | `src/audit_v22e_online_batch_prefetch.py` 直接调用 `src.infer`，未带 `--command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision` | Full A positive CER `0.437763`，Full A negative RR `0.930380` | 只用于 sequential vs batch-prefetch 等价性和效率对照，不代表默认提交质量 |

## 快速开始

创建环境：

```powershell
conda env create -f environment.yml
conda activate voice-recognize
```

在本机跑 GPU 模型前先确认 CUDA 环境：

```powershell
.\run_cuda_check.ps1 -MatmulSmoke
```

本机推荐 Python：

```text
C:\Users\wfy\.conda\envs\voice-recognize\python.exe
```

不要用系统 Anaconda 的 CPU-only Torch 环境跑 CUDA 实验。

## 提交前检查

不加载模型的静态 preflight：

```powershell
.\run_preflight.ps1
```

preflight 会检查：

- `src` 可编译。
- `run_final.ps1` 可解析。
- final submission schema smoke 通过。
- package manifest smoke 通过。
- V23 FAQ 合规与无泄漏构造 smoke 通过。
- final readiness static audit 通过。
- 最终 JSON 不包含 `label`、`cer`、`ref_chars`、`识别文本` 等本地字段。

提交守卫关键词：

| 守卫项 | 固定口径 |
| --- | --- |
| final 字段 | `label/cer/ref_chars/识别文本` 不得进入最终提交 JSON |
| final CER | `result.final_cer` 在 strict-final 提交中必须为空 |
| 本地标签输出 | `-WithLabel -PackageManifest` 禁止组合 |
| 一致性 | `runtime/validation/submission consistency` 必须通过 |
| manifest smoke | `package manifest consistency smoke` 必须通过 |
| Git 证据 | `Git branch/upstream provenance` 写入本地复核 manifest |

## 官方测试到手后的固定命令

默认提交命令：

```powershell
.\run_final.ps1 `
  -DataRoot <TEST_ROOT> `
  -InputJsonl <TEST_JSONL> `
  -Output outputs\submission.json `
  -RuntimeReport outputs\submission_runtime.json `
  -ValidateSubmission `
  -ValidationReport outputs\submission_validation.json `
  -PackageManifest outputs\submission_manifest.json
```

回退命令：

```powershell
.\run_final.ps1 -Profile v42_balanced -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v42.json -RuntimeReport outputs\submission_v42_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v42_validation.json -PackageManifest outputs\submission_v42_manifest.json

.\run_final.ps1 -Profile v2_safe -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v2.json -RuntimeReport outputs\submission_v2_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v2_validation.json -PackageManifest outputs\submission_v2_manifest.json
```

`run_final.ps1` 会在生成 package manifest 时强制 strict final validation。最终上传只需要比赛要求的 `submission.json`；runtime report、validation report 和 package manifest 是本地复核证据。

## 本地 A 集评估

正样本：

```powershell
.\run_final.ps1 `
  -DataRoot datasetA `
  -InputJsonl datasetA\pos.jsonl `
  -Output outputs\pos_final.json `
  -ErrorCsv outputs\pos_final_errors.csv `
  -RuntimeReport outputs\pos_final_runtime.json `
  -WithLabel
```

负样本建议使用 `datasetA\neg_new.jsonl`，它修复了旧 `neg.jsonl` 的重复 ID：

```powershell
.\run_final.ps1 `
  -DataRoot datasetA `
  -InputJsonl datasetA\neg_new.jsonl `
  -Output outputs\neg_final.json `
  -ErrorCsv outputs\neg_final_errors.csv `
  -RuntimeReport outputs\neg_final_runtime.json `
  -WithLabel
```

如果已有 submission JSON，可单独评估：

```powershell
python -m src.evaluate `
  --data-root datasetA `
  --input-jsonl datasetA\pos.jsonl `
  --submission outputs\pos_final.json `
  --failure-csv outputs\pos_final_eval_failures.csv
```

## V23 FAQ 合规与无泄漏盲测基座

V23 已完成。完整 A 输入被构造成去标签、正负混合、随机排序的 `dir1.jsonl` / `dir2.jsonl`，音频通过无语义路径硬链接，输入 id 保持不变。

最终门禁：

| 项目 | 结果 |
| --- | --- |
| 原始输入 vs dir1 盲输入 | 1838/1838 id 集合一致，content mismatch `0` |
| 顺序 | 原始、dir1、dir2 顺序均不同 |
| 标签 | 盲 manifest 标签字段 `0` |
| 路径 | 盲路径中的 pos/neg 语义命中 `0` |
| id 变异 probe | 16 条 content mismatch `0`，输出 id 原样透传 |
| 静态泄漏审计 | `sample.split/label/id` 不进入默认推理决策 |
| 唤醒输入 | `wake_all`，1838/1838 样本统一使用 |
| B strict-final | 禁用字段 `0`，strict validation 通过 |
| 离线权重 | SenseVoice、FSMN-VAD、CAM++ 本地缓存完整，离线实跑通过 |
| batch=1 | blind e2e RTF `0.120535`，RSS max `4449.805 MB`，CUDA allocated/reserved `1024.515/1098 MB` |

首轮审计曾出现 47 条 raw ASR 顺序差异；speaker/segment 分数完全一致。通过生产 ASR 元数据隔离、决策临时键改为行序号、每次 ASR 前重置 RNG 后，47 条难例 probe 和 1838 条全量对照均达到 mismatch `0`。该修复未调整模型权重、词典、CER/RR 阈值或拒识规则。

注意：V23 当前确定性口径的 Full A 本地指标为 CER `0.392767`、RR `0.928270`。相对 V23 前历史口径 CER `0.394029`、RR `0.930380`，CER 略好、RR 少 1 条正确拒识；这是确定性工程修复的输出变化，不是阈值调优。
## V22e 性能研究线

V22e 是当前最接近落地的效率优化线：它不追求改变 CER/RR，而是把 full speaker score 和 segment evidence 做 online batch-prefetch，目标是在输出近似或完全一致的前提下降低推理成本。

注意：下表中的 Full A positive CER `0.437763` 属于 V22e 审计口径，不能与 `run_final.ps1` 默认完整提交口径 CER `0.394029` 直接混用。

严格监测重跑结果：

| Split | 质量一致性 | 时间节省 | 资源结论 |
| --- | --- | ---: | --- |
| pos8 | CER 一致，mismatch 0 | 4.73% | 显存/RSS 微降 |
| neg8 | RR 一致，mismatch 0 | 11.53% | 显存/RSS 微降 |
| Full A positive | CER 一致，mismatch 0 | 10.59% | allocated/RSS/GPU mem max 下降，reserved 上升 |
| Full A negative | RR 一致，mismatch 0 | 2.70% | allocated 微降，RSS/GPU mem max/reserved 上升 |
| Full A combined | CER/RR 一致 | 8.96% | 资源指标混合 |
| locked stress positive | CER 一致，mismatch 0 | 1.24% | allocated 微降，reserved/RSS/GPU mem max 上升 |
| locked stress negative | RR 一致，mismatch 0 | 3.20% | allocated 微降，reserved/RSS/GPU mem max 上升 |
| locked stress combined | CER/RR 一致 | 2.20% | 资源指标混合，未过 5% 门槛 |

结论：

```text
quality_equivalent = true
full_a_combined_runtime_improved = true
locked_stress_runtime_gate = false
memory_evidence = mixed
default_ready = false
status = research_only
```

结论：V22e 在 Full A 和 locked stress 上都保持逐条输出一致，但 locked stress strict monitoring 合并耗时只下降 `2.20%`，未达到 `>=5%` 门槛；因此仍不应替换 `run_final.ps1` 默认 profile。

## 质量突破方向

当前默认系统仍是 ASR + speaker evidence + post-ASR block，不是真正的目标说话人提取系统。继续降低复杂场景 CER/RR 的高收益方向是：

```text
唤醒音频 enrollment -> CAM++ 滑窗目标人 mask / enrollment-conditioned TSE -> 灰区目标轨重识别
```

普通双轨分离或通用降噪不能保证选中唤醒音频指定的目标说话人，因此只作为窄触发研究备选。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `src/` | 推理、评估、验证、审计和研究脚本 |
| `configs/` | 默认 profile、校准模型、领域实体和命令词表 |
| `docs/` | 实验报告、方案文档、提交 runbook |
| `datasetA/` | 本地 A 集 manifest 与样本目录 |
| `outputs/` | 本地运行产物，默认不提交 |
| `work/` | 中间数据，默认不提交 |
| `run_final.ps1` | 最终提交入口 |
| `run_preflight.ps1` | 最终提交前静态检查 |
| `run_cuda_check.ps1` | CUDA 环境检查 |

## 关键文档

| 文档 | 用途 |
| --- | --- |
| `docs/final_test_runbook.md` | 官方测试到手后的固定执行手册 |
| `docs/final_submission_readiness_audit.md` | 最终提交前要求逐项审计 |
| `docs/current_project_status_summary_2026-06-30.md` | 当前全项目状态总览 |
| `docs/faq_aligned_status_and_next_plan_2026-07-17.md` | 最新 FAQ 对齐后的版本计划 |
| `docs/v23_faq_compliance_and_blind_input_audit.md` | V23 无泄漏盲测与 batch=1 审计结果 |
| `docs/v22e_strict_monitoring_rerun_summary.md` | V22e 严格监测重跑结果 |
| `docs/v22e_strict_locked_stress_summary.md` | V22e locked stress 严格监测复验结果 |
| `docs/a_set_acoustic_fusion_and_efficiency_plan.md` | A 集声学融合与效率计划 |
| `docs/future_version_roadmap.md` | 赛后或后续版本路线 |

## 研发边界

- `label_oracle` 只用于 pipeline smoke，不得用于排行榜或提交。
- `configs/commands_from_dev.txt` 只能作为本地对照，不应作为隐藏集强依赖。
- 任何提升召回的方案必须同时监控 RR，避免低分救援导致负样本误接受。
- V9、V11、V15/V19、V18/V20/V21 已有负面或收益不足证据，不应优先默认化。
- 修改默认提交策略前必须重新跑 Full A、locked stress、strict validation、runtime/resource report。
