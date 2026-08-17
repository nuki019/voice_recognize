# XH-202615 后续版本功能路线图

本文档面向 V5 post-block 封板之后的后续研发，目标是把未来几个可能版本的功能、实现方式、验收条件、项目边界和注意事项提前定义清楚，避免继续用零散阈值调参替代系统性改进。

本文档不是当前最终提交前的调参清单。当前比赛提交策略仍以 `run_final.ps1` 默认 `v5_post_block` 为准；除非真实测试 dry-run 或提交脚本校验失败，不应在提交前替换默认 profile。

当前基线判断：

- 当前最终默认候选：`v5_post_block`
- 当前规则：`text_len>=11 AND segment_mean_score<=0.28`
- 当前定位：B-oriented 二次拒识策略
- 当前回退：`v42_balanced` -> `v2_safe`
- 当前禁止事项：不再临场调 V5 阈值，不默认启用 soft gate/TSE，不把完整 dev 标签词典作为接受信号

## 0. 证据来源与边界

本文档只使用当前仓库内可核验材料作为事实来源：

- `XH-202615_复杂交互场景的抗干扰语音指令识别技术.pdf`
- `datasetA/readme.txt`
- `docs/final_v4_v5_implementation_report.md`
- `docs/final_submission_readiness_audit.md`
- `docs/v6_expected_utility_router_results.md`
- `docs/v61_target_consistency_results.md`
- `docs/v7_target_mask_features_results.md`
- `docs/v8_tse_preflight_results.md`
- `docs/v9_slot_rescoring_results.md`
- `docs/v10_runtime_audit_results.md`

其中赛题 PDF 已明确：测试集 B 不公开，最终排名以测试集 B 成绩和代码核查结果为准；核心指标为正样本 CER、负样本 RR 和模型推理效率，权重分别为 40%、40%、20%；测试数据分布覆盖 SNR `-5dB` 到 `5dB`、说话人重叠率 `0%` 到 `100%`、同一时间段最多 2 个说话人，并包含类似空调噪声的非人声干扰。

`datasetA/readme.txt` 已明确：`pos` 用于测试识别文本 CER，`neg` 用于测试拒识 RR，jsonl 的 `识别文本` 字段为本地 label，其他字段为输入；最终提交截止前必须上传模型和 GPU 推理脚本。

若后续官方 FAQ 或补充通知与上述本地文档不一致，应以最新官方说明为准，并在更新本文档前先记录来源。

后续版本应遵守上述官方材料和当前最终报告的核心口径：

- 正样本只计 CER，正样本被拒识会按删除错误计入 CER。
- 负样本只计 RR，负样本输出内容就是误接受。
- 最终排位看测试集 B、提交脚本核查、CER 40%、RR 40%、推理效率 20%。
- JSON 不需要也不应该额外增加 RR、耗时、内存字段。
- 唤醒音频只作为目标说话人参考，不作为最终识别输出。

## 1. 总体版本策略

| 版本 | 目标 | 风险 | 是否适合当前提交前做 |
| --- | --- | --- | --- |
| V5.1 | 提交工程加固、监控、异常回退 | 低 | 是，仅限工程封板 |
| V6 | 学习版 expected-utility post-ASR router | 中 | 不建议提交前替换默认，适合赛后或有新验证集时做 |
| V6.1 | 目标说话人一致性双路验证 | 中 | 适合灰区实验，不直接默认 |
| V7 | 轻量 TS-VAD / frame-level target mask | 中高 | 适合研发版 |
| V8 | 真正 TSE / separation / enrollment-conditioned enhancement | 高 | 只适合预研，不适合临场切默认 |
| V9 | 语法约束解码 / slot-level confidence / N-best rescoring | 中 | 适合与 V6 router 结合 |
| V10 | 推理效率优化、ONNX/TensorRT/批调度 | 中 | 适合稳定策略确定后做 |

当前推进状态：

| 版本 | 已完成到哪里 | 当前结论 | 默认 profile |
| --- | --- | --- | --- |
| V5.1 | 已完成提交工程加固：固定 `run_final.ps1` 默认 `v5_post_block`，补齐 strict validation、runtime report、package manifest、preflight 和回退 profile | 真实 B 到手前提交链路条件就绪；官方 B 未在本地验证 | 保持 `v5_post_block` |
| V6 | 已完成 expected-utility router 第一轮离线实现和 Full A / locked-B stress 对比 | RR 局部有收益，但正样本 CER 伤害明显，触发硬停止条件 | 不接入 |
| V6.1 | 已完成 target consistency 双路 ASR 小样本 probe | 可作为风险诊断；正样本救援弱、二次 ASR 成本高 | 不接入 |
| V7 | 已完成 target mask feature extractor 与 light 后端 smoke | 工程链路可用，但 light speaker 后端分数区分度不足，不能证明效果 | 不接入 |
| V8 | 已完成 TSE / separation 预研审计 | 当前无可直接使用的 enrollment-conditioned TSE 后端和固定本地权重 | 不接入 |
| V9 | 已完成 slot-level confidence 离线评估 | locked-B stress RR 提升，但 Full A CER 退化，不能替换 V5 | 不接入 |
| V10 | 已完成 runtime audit 和提交证据链审计 | 只保留审计，不做 ONNX/TensorRT/FP16 或 segment-skip 这类会改数值路径的加速 | 不接入 |
| V25b | 已完成 Phase 2 v0.2 四组训练和 successor 单次验证 | 两个 v0.2 seed 均未过身份条件硬门禁，结论为 `STOP_PVAD_AND_PIVOT_V25A` | 不接入 |
| V25a | 已完成 SenseVoiceSmall/Paraformer-large 各一次 1838 条 command-only raw pass | Paraformer accepted CER 有局部改善但主/辅门禁均失败；保留逐条错误和试听证据，结论为 `NO_GO_V25A_AND_REVIEW_CONDITIONAL_TSE` | 不接入 |

V25a 的执行协议已单独冻结在 [v25a_asr_shadow_test_protocol_2026-08-09.md](v25a_asr_shadow_test_protocol_2026-08-09.md)，完整结果见 [v25a_asr_shadow_test_final_report_2026-08-09.md](v25a_asr_shadow_test_final_report_2026-08-09.md)。V25a 只对 command audio 做盲推理，先封存 raw 文本，再由独立评估器关联 A 集标签；门禁失败后仍保持 `v5_post_block`，不把候选 ASR 或 pVAD 接入默认提交。

版本推进原则：

1. 每个新版本必须和 V2、V4.2、V5 在同一输入集上做 paired 对比。
2. 任何新策略必须报告 Full A、locked stress、真实测试 dry-run 的 CER/RR/RTF/显存。
3. 不能只用 A 集 CER 决策；必须同时看 RR、隐藏 B 风险切片和效率。
4. 若新模块不能关闭、不能回退、不能严格校验提交 JSON，则不得进入默认 profile。
5. 所有新增模型或规则必须明确是否使用了人工标签、dev 词典、评测字段；一旦推理特征污染标签，直接淘汰。

## 2. V5.1：提交工程加固版

### 目标

不改变算法策略，只提高真实测试集提交时的稳定性、可复核性和异常可定位性。

### 功能

- 固定 `run_final.ps1` 默认 profile 为 `v5_post_block`。
- 保留 `v42_balanced` 和 `v2_safe` 回退 profile。
- 强化 `ValidateSubmission`：
  - 检查 JSON 行数。
  - 检查缺失 ID、重复 ID、额外 ID。
  - 检查最终 JSON 是否误带 `label`、`cer`、`ref_chars`、`识别文本` 等本地评测字段。
  - 检查最终 JSON 的 `result.final_cer` 是否留空。
- 生成本地证据 manifest：
  - submission SHA256
  - runtime report SHA256
  - validation report SHA256
  - profile
  - Git commit、branch、upstream、ahead/behind
  - dirty 状态
  - validation/runtime/submission 一致性

### 实现方式

只修改提交脚本、校验脚本和文档，不修改模型决策。

建议固定命令：

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

### 验收条件

| 项目 | 验收标准 |
| --- | --- |
| `python -m compileall src` | 通过 |
| 默认 profile | `v5_post_block` |
| smoke submit | validation `ok == true` |
| final JSON | 不含 `label/cer/ref_chars/识别文本`，且 `result.final_cer == ""` |
| fallback | `v42_balanced`、`v2_safe` 均可运行 |
| runtime report | 正常记录 duration、RTF、显存、RSS、ASR 调用数 |

### 项目边界

- 不改 V5 阈值。
- 不新增模型。
- 不在真实测试集上根据输出内容临场调参。

### 注意问题

- 本地 `-WithLabel` 输出只用于开发，不能作为最终提交 JSON，也不能和 `-PackageManifest` 同用。
- manifest、runtime、validation 是本地证据，不一定是比赛上传内容。
- 如果真实测试集路径结构与 A 集不同，只允许修路径兼容，不允许改决策策略。

## 3. V6：Expected-Utility Post-ASR Router

### 目标

把 V5 固定规则升级为学习版二次决策器，用样本级期望损失判断“保留文本”还是“清空拒识”。

V5 当前规则是：

```text
text_len>=11 AND segment_mean_score<=0.28
```

V6 的目标是学习：

```text
keep_risk = predicted_CER_if_keep + false_accept_risk
reject_risk = predicted_deletion_CER_if_reject
decision = argmin(expected_competition_loss)
```

### 功能

- 训练一个轻量 router，只作用于 `final.rejected=False` 的 accepted 样本。
- 输出：
  - `post_asr_keep_probability`
  - `predicted_keep_loss`
  - `predicted_reject_loss`
  - `router_decision`
  - `router_reason`
- 生成 Pareto 曲线：
  - CER vs RR
  - quality score vs threshold
  - latency impact

### 推荐特征

只允许使用推理时可获得特征：

- `raw_asr_text` / `content` 长度
- unique char ratio
- repetitive pattern score
- `domain_score`
- grammar slot completeness
- blacklist hits
- `speaker_score`
- `calibrated_model_score`
- `segment_max_score`
- `segment_mean_score`
- `segment_kept_ratio`
- `segment_score_std`
- `segment_fallback_used`
- `cmd_duration_s`
- `cmd_speech_ratio`
- `cmd_snr_db`
- `rms_ratio`

禁止使用：

- `label`
- `cer`
- `ref_chars`
- 人工修正文本
- 完整 dev 标签词典匹配结果作为接受信号

### 算法建议

首选：

- L2 logistic regression
- isotonic 或 Platt 校准
- 分段线性 router 作为 fallback

谨慎使用：

- GBDT / XGBoost

若使用树模型，必须限制：

- max depth <= 2
- leaf 最小样本数 >= 30
- early stopping
- fold 内特征选择

### 实现方式

建议新增：

```text
src/train_post_asr_router.py
src/post_asr_router.py
configs/speaker_aware_v6_router.yaml
docs/v6_expected_utility_router_results.md
```

训练方式：

1. 从 V4.2/V5 full A CSV 与 stress CSV 中读取 accepted 样本。
2. 构造两个候选输出：
   - keep：保留当前 `content`
   - reject：输出空字符串
3. 对正样本计算 keep/reject 的 CER 损失。
4. 对负样本计算 keep/reject 的 RR 损失。
5. 用比赛权重近似构造样本级 expected utility。

### 验收条件

| 数据集 | 最低要求 | 推荐目标 |
| --- | --- | --- |
| Full A | CER 不差于 V2，RR 不差于 V5 | quality score 高于 V5 |
| locked stress | CER/RR 不差于 V5 | 关键切片显著优于 V5 |
| `0dB` | 不差于 V5 | CER/RR 均改善 |
| `50% overlap` | 不差于 V5 | CER/RR 均改善 |
| speech interference | RR 不低于 V5 | CER 下降 |
| 显著性 | V6 vs V5 paired test | p < 0.05 才可替换 |
| 耗时 | 新增 p95 < 5ms/sample | 接近 V5 |

### 项目边界

- V6 仍是 post-ASR 决策，不是声学增强。
- 不能宣称提升目标说话人提取能力。
- 若只是换一种方式提高 RR 但明显伤 CER，不应替换 V5。

### 注意问题

- V6 很容易学到 A/stress 构造偏差，必须有独立 manifest。
- 不能在 locked stress 上反复调阈值后再报告泛化。
- 若 hidden B 合法长命令比例高，文本长度特征可能误伤，需要 slot completeness 缓解。

## 4. V6.1：目标说话人一致性双路验证

### 目标

不直接上重 TSE，而是在灰区样本上比较“原始音频 ASR”和“目标说话人加权音频 ASR”的一致性，判断当前输出是否可信。

### 功能

对高风险 accepted 样本触发二路验证：

1. 原始 command audio -> ASR -> `text_raw`
2. target-weighted audio -> ASR -> `text_target_weighted`
3. 对比：
   - 文本相似度
   - domain slot 一致性
   - target segment coverage
   - speaker evidence

决策：

- 两路一致且 domain 合法：保留。
- 原始文本长、target-weighted 文本空或不合法、segment evidence 低：拒识。
- 原始文本混乱、target-weighted 文本短且合法：可考虑替换为 target-weighted 文本，但必须非常谨慎。

### 实现方式

建议新增：

```text
src/target_consistency_probe.py
src/target_weighted_audio.py
docs/v61_target_consistency_results.md
```

触发条件示例：

```text
accepted == true
AND (
  text_len >= 8
  OR segment_mean_score <= 0.30
  OR calibrated_model_score in gray zone
)
```

### 验收条件

| 项目 | 标准 |
| --- | --- |
| 触发率 | <= 20%，推荐 <= 10% |
| Full A CER | 不差于 V5 |
| Full A RR | 不差于 V5 |
| locked stress quality | 高于 V5 |
| 关键切片 | `speech`、`0dB`、`50% overlap` 不退化 |
| 耗时 | 总耗时增加 <= 15%，否则只能 ablation |

### 项目边界

- 只在灰区/高风险样本触发。
- 不全量跑第二次 ASR。
- 替换文本必须比清空更有证据，否则只做拒识增强。

### 注意问题

- 二次 ASR 成本可能明显增加。
- target-weighted audio 可能破坏 ASR 可懂度。
- 不能因为局部 probe 有收益就默认启用。

## 5. V7：轻量 TS-VAD / Frame-Level Target Mask

### 目标

用唤醒音频作为 enrollment，估计 command audio 中每一帧属于目标说话人的概率，替代当前较粗的能量切段。

### 功能

输出帧级或窗口级特征：

- `target_active_ratio`
- `target_active_duration_s`
- `target_confidence_mean`
- `target_confidence_max`
- `overlap_risk`
- `target_speech_continuity`
- `non_target_speech_ratio`

这些特征进入 V6 router 或 V5/V6 post-block。

### 实现方式

低成本版本：

- 使用 CAM++/ERes2NetV2 embedding 对滑窗打分。
- 每 0.5s 或 1.0s 窗口计算 speaker similarity。
- 平滑后得到 target mask。

中成本版本：

- 训练一个小 MLP：

```text
input = [wake_embedding, window_embedding, rms, snr, speech_ratio]
output = target_frame_probability
```

### 验收条件

| 项目 | 标准 |
| --- | --- |
| feature coverage | 缺失率 < 1% |
| target mask 稳定性 | 同一音频重复运行一致 |
| V6 router 增益 | 加入 TS-VAD 特征后 locked stress quality 提升 |
| Full A | 不低于 V5 |
| 运行成本 | segment evidence 总耗时增加 <= 20% |

### 项目边界

- V7 主要输出特征，不直接改 ASR 音频。
- 不应把 frame mask 当作硬剪切依据。
- 没有人工帧级标签时，不能声称训练了严格 TS-VAD。

### 注意问题

- 滑窗 speaker score 受短窗长度影响大。
- 目标说话人与干扰说话人音色相近时可能混淆。
- 若 hidden B 最多两个说话人，overlap risk 特征可能很有价值，但不能只靠它拒识。

## 6. V8：TSE / Separation 目标说话人增强

### 目标

真正尝试从重叠语音中提取目标说话人，提高正样本识别，而不是只靠 post-block 拒识。

### 可选方案

- SpeakerBeam
- VoiceFilter
- SepFormer + enrollment adaptation
- SpeechBrain separation/TSE
- Demucs 类语音增强模型

### 实现方式

只做灰区触发：

```text
accepted/rejected uncertain
OR overlap_risk high
OR speech interference risk high
OR V5 would reject but positive rescue risk exists
```

数据流：

```text
wake audio + command audio
-> TSE/enhancement
-> ASR
-> compare original ASR / enhanced ASR / empty
-> V6 router final decision
```

### 验收条件

| 项目 | 最低要求 |
| --- | --- |
| 触发率 | <= 10%，硬上限 <= 20% |
| Full A CER | 不差于 V5 |
| Full A RR | 不差于 V5 |
| locked stress positive CER | 明显低于 V5 |
| speech interference positive CER | 显著低于 V5 |
| negative RR | 不低于 V5 |
| 耗时 | 总耗时增加可控，需报告 L20 预估 |
| 显存 | L20-46G 下稳定，不 OOM |

### 项目边界

- 不默认全量 TSE。
- 不在提交前临场接入未充分验证的大模型。
- 若只改善少数 probe，不能进入默认。

### 注意问题

- TSE 可能产生伪影，反而提高 ASR 插入错误。
- 分离模型可能需要采样率/音频格式适配。
- 推理时间和依赖体积可能影响 20% 效率分。
- 若模型需联网下载，必须提前固化本地权重路径。

## 7. V9：语法约束、Slot-Level Confidence 与 N-best Rescoring

### 目标

把当前 after-decision grammar correction 升级为“命令可信度建模”，降低 ASR 幻觉和干扰人长文本误接受。

### 功能

Slot-level confidence：

- device slot 是否存在
- action slot 是否存在
- value/unit 是否合法
- slot 组合是否冲突
- 是否多个不相干命令拼接
- 是否命中噪声/闲聊黑名单

N-best rescoring：

- 若 ASR 支持 N-best 或 token confidence，则比较候选命令结构。
- 选择 slot 完整、speaker evidence 高、文本更短且合法的候选。

### 实现方式

建议新增：

```text
src/slot_confidence.py
src/asr_rescore.py
docs/v9_slot_rescoring_results.md
```

不要做整句 dev label 最近邻接受。应基于规则槽位和合法组合。

### 验收条件

| 项目 | 标准 |
| --- | --- |
| accepted 后纠错 | CER 下降 |
| before/post decision confidence | RR 不下降 |
| hidden-like stress | quality score 不低于 V5 |
| dev 词典依赖 | 不能作为接受信号 |
| 误伤合法长命令 | 必须单独统计 |

### 项目边界

- V9 是文本可信度增强，不是 speaker 模型增强。
- 不应把 domain grammar 变成“见过的 dev 标签词典匹配器”。

### 注意问题

- 过强 grammar 会误伤开放式生活 QA 命令。
- hidden B 可能有 A 集未覆盖表达，slot 规则必须保守。
- 黑名单只能拒识噪声文本，不能用于改写正样本。

## 8. V10：效率优化与部署稳定性

### 目标

在策略稳定后优化推理效率和资源占用，服务最终 20% 效率评分。

### 可选方向

- 固化模型缓存，避免重复加载。
- ASR / speaker verifier 批调度。
- ONNX 导出。
- TensorRT 加速。
- FP16 推理。
- segment evidence 触发裁剪。
- 低风险样本跳过 segment evidence。

### 实现方式

优先做不改变输出的优化：

1. 模型加载与缓存优化。
2. 批处理策略优化。
3. runtime report 对比。
4. 输出一致性 hash 对比。

谨慎做会改变数值输出的优化：

- FP16
- ONNX
- TensorRT

这些必须重新跑 Full A、locked stress 和 validation。

### 验收条件

| 项目 | 标准 |
| --- | --- |
| 输出一致性 | JSON 内容完全一致，或指标无统计退化 |
| Full A | CER/RR 不差于 V5 |
| locked stress | CER/RR 不差于 V5 |
| 总耗时 | 明显下降 |
| 显存 | 不上升或可解释 |
| 提交校验 | strict validation 通过 |

### 项目边界

- 不能为了加速牺牲 CER/RR。
- 不在真实提交前临场替换推理后端。
- 不引入评测环境不确定依赖。

### 注意问题

- TensorRT/ONNX 在 Windows 本地和 L20 环境可能行为不同。
- 数值微小变化可能改变 threshold 附近决策。
- 所有加速版本必须保留原 PyTorch/FunASR 回退。

## 9. 统一验收协议

每个后续版本都必须输出：

```text
docs/<version>_results.md
outputs/<version>_full_a_pos_errors.csv
outputs/<version>_full_a_neg_errors.csv
outputs/<version>_locked_stress_metrics.csv
outputs/<version>_runtime_pos.json
outputs/<version>_runtime_neg.json
outputs/<version>_paired_significance_vs_v5.json
```

最低报告表：

| Profile | Full A CER | Full A RR | locked stress CER | locked stress RR | quality score | total duration | CUDA peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | - | - | - | - | - | - | - |
| V4.2 | - | - | - | - | - | - | - |
| V5 | - | - | - | - | - | - | - |
| candidate | - | - | - | - | - | - | - |

显著性：

- 正样本 CER：paired bootstrap，至少 1000 次。
- 负样本 RR：McNemar。
- 关键切片：至少报告 `0dB`、`50% overlap`、`speech interference`。

资源：

- total duration
- RTF
- ASR calls/skipped
- speaker/segment evidence calls
- CUDA peak allocated/reserved
- RSS

## 10. 统一硬停止条件

出现以下情况，候选版本不得替换 V5：

1. Full A CER 差于 V2。
2. Full A RR 差于 V5，且 locked stress 没有显著补偿。
3. locked stress quality score 低于 V5。
4. `0dB`、`50% overlap`、`speech interference` 任一关键切片明显退化且无合理解释。
5. 新增模块导致 runtime 增长过大，影响效率分。
6. 依赖无法在统一 GPU 环境稳定安装或离线加载。
7. 输出 JSON strict validation 不通过。
8. 使用了 `label`、`cer`、`ref_chars`、人工修正文本或完整 dev 标签词典作为推理接受信号。
9. 需要人工判断测试集是 A-like 还是 B-like 才能选择 profile。
10. 不能一键回退 V5/V4.2/V2。

## 11. 推荐实际推进顺序

若当前目标是比赛提交：

1. 停止算法研发。
2. 固定 V5。
3. 等真实测试输入。
4. 跑 `run_final.ps1`。
5. 校验 JSON。
6. 上传赛题要求文件。

若比赛后继续研发：

1. 基于新的独立验证集重做 V6/V9，而不是复用已搜索过的 A / locked-B stress 阈值。
2. 先把 V9 slot completeness 做成更保守的特征，再和 V6 router 联合评估。
3. 用真实 CAM++/ERes2NetV2 后端重跑 V7 target mask，小样本有区分度后再进入全量评估。
4. 只在 V5 高风险灰区推进 V6.1 target consistency dual-ASR，且必须控制触发率和耗时。
5. V8 TSE 只有在具备本地固定权重、enrollment-conditioned 后端和灰区触发策略后才继续。
6. V10 只做输出完全一致的工程加速；任何数值变化型加速都必须重新跑 Full A、locked stress、显著性和 strict validation。

优先级理由：

- V6/V9 复用当前数据和特征，ROI 最高。
- V7 能补强 segment evidence，但成本仍可控。
- V6.1 和 V8 涉及额外 ASR/TSE，收益不确定且成本较高。
- V10 应在策略稳定后做，否则加速对象可能会变。
- 当前 V6-V10 第一轮均未达到替换 V5 的证据门槛；后续推进必须以新验证集或赛后研发为前提。

## 12. 最终结论

在当前本地证据下，V5 是条件就绪的 B-oriented 工程方案；但官方真实 B 集不在当前工作区，因此不能声称已在官方 B 上验证通过。后续真正有创新价值的方向不是继续手调阈值，而是把“拒识/保留”的规则升级为比赛损失感知的学习型 router，并逐步引入目标说话人帧级证据和灰区 TSE。

短期不要动默认提交策略；当前实际状态是 V5.1 已封板，V6/V6.1/V7/V8/V9/V10 均已完成第一轮低风险验证或审计，但都没有足够证据进入最终默认。中长期继续推进时，应先引入新的独立验证集，再按 V6+V9 -> V7 -> V6.1 -> V8 -> V10 的顺序做第二轮研发。

## 13. V27 外部候选搜索收束附录（2026-08-12）

V27a 至 V27v 的外部候选来源和输入契约门禁已经完成。V27u `OpenSpeakerBeam-SS` 虽然暴露单路 enrollment 和单通道 mixture 接口，但固定来源的代码许可证为 TBD，权重没有固定 revision、权重许可证、SHA256 和离线 speaker encoder provenance。V27v `DAGGER` 的 Apache-2.0 代码和固定 commit 通过，但固定 Phase 0/1 路径依赖 oracle RTTM，从 oracle solo 区域构造 enrollment；真实 diarization 尚未验证，评测配置为 8 kHz 三说话人 LibriMix，权重及运行时依赖也没有形成完整的离线 receipt。

V27v 的最终结论为：

```text
NO_GO_V27V_DAGGER_ORACLE_DIARIZATION_OR_WEIGHT_GATE_KEEP_V5
```

因此 V27 公开候选搜索在 V27v 收束，V5 仍是唯一正式提交方案：

```text
run_final.ps1 -Profile v5_post_block
CER = 0.394028595
RR  = 0.930379747
```

后续只有在出现同时满足“单通道输入、单路唤醒音频 enrollment、许可证清晰、固定权重 SHA256、断网加载、外部身份与拒识门禁通过”的 enrollment-conditioned TSE/PSE 时，才允许开启新的条件式预研；预研不得直接改变默认 profile，也不得访问 Dataset A 进行阈值或规则搜索。V27v 未通过 source gate，因此不授权外部 audio smoke 或 Dataset A shadow。

详见 [v27_campaign_final_closure_2026-08-12.md](v27_campaign_final_closure_2026-08-12.md)、[v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md](v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md) 和 [v27v_dagger_source_gate_report_2026-08-12.md](v27v_dagger_source_gate_report_2026-08-12.md)。
