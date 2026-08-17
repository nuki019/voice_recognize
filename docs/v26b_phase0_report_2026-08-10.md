# XH-202615 V26b Phase 0 条件式 TSE/PSE 可行性预检报告

> 最终决策：`STOP_TSE_AND_FREEZE_V5`
> 本报告是 source gate 失败后的封存报告，不是 TSE/ASR 性能报告。

## 1. 协议边界

本阶段只允许一个 enrollment-conditioned TSE/PSE primary，要求官方来源、代码和权重许可证、固定 revision、本地权重及文件 SHA256 均可核验，并且能够断网加载。普通无序 SepFormer 不符合 primary 条件；USEF-TSE 若为 CC BY-NC 只能作为隔离 research upper-bound，不能进入提交包、蒸馏链路或最终权重。

本轮没有修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON；没有重跑 SenseVoice、Paraformer、MiMo，也没有运行 Full A shadow。

## 2. Primary source gate

- 候选：`clearervoice_spex_plus`。
- 审计决策：`STOP_TSE_AND_FREEZE_V5`。
- model loaded：`False`；ASR loaded：`False`；Dataset A accessed：`False`。
- 代码仓库 commit 和 Apache-2.0 代码许可证可核验。
- 官方代码：`https://github.com/modelscope/ClearerVoice-Studio`，commit `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61`。
- 记录的 checkpoint 来源：`https://huggingface.co/alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk`；ModelScope 包：`https://modelscope.cn/models/iic/ClearerVoice-Studio`。
- audio-only SpEx+ checkpoint 的 revision、权重许可证、文件 SHA256、本地权重路径未核验；官方 ModelScope 包也没有已核验的 audio-only SpEx+ checkpoint。

审计错误原文：
- audio-enrollment checkpoint support is not verified
- official audio-enrollment checkpoint revision is missing
- official audio-enrollment checkpoint license is missing
- official audio-enrollment checkpoint file SHA256 is missing
- official audio-enrollment checkpoint local path is missing
- official ModelScope package has no verified audio-only SpEx+ checkpoint
- Hugging Face checkpoint provenance is unavailable in the current offline audit

因此不具备合法、可复现的离线模型输入，按预注册协议停止，不以任何未核验 checkpoint 替代 primary。

## 3. Frozen non-A recipe

- recipe 数量：`512`。
- recipe SHA256：`A0C331D5CFA2A7EA0CBC4142D3EEE65487830206853F6DCF8B2932FFDAFCBCD0`。
- 覆盖 target-only、target-absent、target+non-target、target+noise、三源混合；overlap 0/25/50/75/100%；SIR -5/0/5 dB；SNR -5/0/5 dB；correct/wrong/random/zero enrollment。
- recipe freeze 前未加载 TSE/ASR、未渲染波形、未导入 `src.infer`，并记录未访问 Dataset A。

Recipe 已冻结，但不能在 primary source gate 失败后擅自进入推理。

## 4. Pilot 状态与指标边界

Pilot 状态为 `NOT_RUN_SOURCE_GATE_FAILED`。因此 original/enhanced/target/interference 波形、frozen SenseVoice 文本、CER、speaker gap、target suppression、helped/harmed、target-absent 非空率、P50/P95、CUDA/RSS 均为未评估，不填 0，也不作为实验结果。

这不是 ASR 或 TSE 门禁失败，而是更早的模型来源与离线部署门禁失败；不能据此声称 TSE 有效或无效。

## 5. Frozen predecessor and submission boundary

V25a、V25b、V25a.2 的 No-Go/停止 receipt 已作为 predecessor evidence 封存。当前正式提交仍保持：
- 冻结 V5 Full A baseline：CER `0.394029`，RR `0.930380`，错误字符 `3748`。这些是历史 baseline，不是 V26b pilot 结果。
- 默认 profile：`v5_post_block`。
- 默认命令：`run_final.ps1 -Profile v5_post_block`。
- 受保护文件完整性：`PASS`。

## 6. 试听资料

以下清单只用于人工判断重叠、噪声和目标人覆盖情况，不得据此为 Dataset A ID 生成规则：
- `C:\Users\wfy\Desktop\voice_recognize\outputs\v25a\evaluation\all_models_common_errors.csv`，SHA256 `6E8C284C766189CAC9825FF896D1A6ECBA6E8FC782DCF5C192AA2684D22D4CBF`，用途 `manual_audio_only_no_rule_generation`。
- `C:\Users\wfy\Desktop\voice_recognize\outputs\v25a\evaluation\top50_listening.csv`，SHA256 `A7953D8682D690F5F8C61C9B9150EDA30B6FB4F63299F4F3E303F780A5AF9172`，用途 `manual_audio_only_no_rule_generation`。

## 7. 门禁结论

由于 primary source gate 未通过，后续 speaker gap、ASR CER 改善、目标抑制和资源门禁均标记为 `NOT_EVALUATED`。本阶段输出：

```text
STOP_TSE_AND_FREEZE_V5
```

按协议，失败后永久停止增加通用 ASR 候选；只保留未来在具备清晰许可证、固定 revision、可核验权重和断网加载条件后，重新登记的 enrollment-conditioned TSE/PSE preflight。不得修改当前 V5 正式提交策略。

## 8. 封存索引

- final receipt：`outputs/v26b_phase0/final_receipt.json`。
- final receipt SHA256：`69B96F3EEEDB625D8006DD8B12870B30EA74C2E0BE825CEF51165B9770FBDC4E`。
- receipt sidecar：`outputs/v26b_phase0/final_receipt.json.sha256`。
- 本报告及其 SHA256 sidecar 与 receipt 一起保存。
