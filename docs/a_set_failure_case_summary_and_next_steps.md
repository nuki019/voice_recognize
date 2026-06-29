# XH-202615 A 集失败样本统一汇总与下一步优化依据

本文档基于现有 A 集审计 CSV 自动生成，只做失败结构归因和下一步优先级排序，不新增推理规则。

## 1. 赛题与 FAQ 约束

- 正样本只计 CER；正样本被拒识按删除错误计入 CER。
- 负样本只计 RR；负样本输出非空内容就是 RR 失败。
- 最终综合看 CER 40%、RR 40%、效率 20%，效率包含推理时间和内存。
- 最终 JSON 不需要 RR、内存、`label`、`cer`、`ref_chars` 等本地字段。
- 测试数据关注 -5dB 到 5dB SNR、0-100% 重叠语音、最多 2 个说话人。

## 2. 当前 profile 指标

| Profile | CER | RR | 近似质量分 | 正样本误拒 | 负样本误接受 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2_safe | 0.402019 | 0.898734 | 0.598686 | 341 | 48 |
| v42_balanced | 0.389403 | 0.898734 | 0.603732 | 295 | 48 |
| v5_post_block | 0.396131 | 0.930380 | 0.613700 | 312 | 33 |
| v12_text_postprocess | 0.395606 | 0.930380 | 0.613910 | 312 | 33 |
| v13_numeric_normalization | 0.394449 | 0.930380 | 0.614372 | 312 | 33 |
| v14_domain_corrections | 0.394029 | 0.930380 | 0.614540 | 312 | 33 |
| v9_slot | 0.401493 | 0.936709 | 0.614086 | 315 | 30 |

当前汇总 baseline：`v14_domain_corrections`。

## 3. 失败结构

- 指标失败样本去重后共 `699` 条。
- 正样本失败 `651` 条，负样本失败 `48` 条。
- `all_profiles_fail`：`644` 条。
- `baseline_pass_some_profiles_fail`：`47` 条。
- `baseline_fail_some_profiles_pass`：`8` 条。

### 下一步动作分桶

- `asr_text_robustness_review`：`339` 条。
- `decision_rescue_risk_review`：`284` 条。
- `hard_negative_semantic_false_accept`：`28` 条。
- `speaker_acceptance_review`：`28` 条。
- `speaker_rejection_hard_negative`：`20` 条。

### Top 15 失败分桶

| Count | Split | Family | Action | Error | Failed profiles | Segment | Domain | SNR | Speech ratio | Duration | Post block |
| ---: | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| 61 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | <0.20 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 28 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | 0.34-0.50 | <0.20 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 26 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | <0.20 | 10-20dB | 0.20-0.50 | 3-6s | False |
| 21 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | >=0.50 | <0.20 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 19 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | <0.20 | 5-10dB | <0.20 | 1-3s | False |
| 19 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | <0.20 | >=20dB | 0.20-0.50 | 1-3s | False |
| 13 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | 0.20-0.28 | <0.20 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 12 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | <0.20 | >=20dB | 0.50-0.80 | 1-3s | False |
| 11 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | 0.20-0.28 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 10 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | 0.34-0.50 | 0.34-0.50 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 10 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | 0.20-0.28 | <0.20 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 10 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | 0.28-0.34 | <0.20 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 9 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | 0.28-0.34 | 0.34-0.50 | 10-20dB | 0.20-0.50 | 1-3s | False |
| 9 | pos | all_profiles_fail | decision_rescue_risk_review | positive_false_reject | 7 | <0.20 | <0.20 | 10-20dB | 0.50-0.80 | 1-3s | False |
| 8 | pos | all_profiles_fail | asr_text_robustness_review | positive_transcription_error | 7 | >=0.50 | <0.20 | 5-10dB | <0.20 | 1-3s | False |

## 4. 结论

- 最大失败面仍是跨 profile 共同失败，说明主要瓶颈不是单个阈值可解。
- 正样本失败中同时存在误拒和识别文本错误；误拒会直接按删除错误增加 CER，不能只追求 RR。
- 负样本 false accept 中有一部分领域分数较高，说明单靠领域语义或词典不能兜住 RR。
- V14 只做 after-decision 文本归一化，不改变拒识决策；V9 类更强拦截能减少部分 false accept，但也带来正样本误拒风险，不能直接替换默认提交策略。
- 后续人工试听只用于确认失败原因类别，例如低音量、噪声、重叠语音、方言发音、广播/独白干扰；不能直接把听感写成规则。

## 5. 人工粗听与声学特征覆盖

- 人工 notes 输入：`outputs/listen_review_manual_notes_round1.csv`，覆盖失败样本 `8` 条。
- 声学特征输入：`outputs/acoustic_features_common_errors.csv`，覆盖失败样本 `699` 条。
- 人工粗听标签 Top：
  - `weak_kws`：`2` 条。
  - `monologue_no_command`：`1` 条。
  - `false_accept_risk`：`1` 条。
  - `radio_broadcast`：`1` 条。
  - `non_target_media`：`1` 条。
  - `unclear_monologue`：`1` 条。
  - `no_command`：`1` 条。
  - `low_volume`：`1` 条。
  - `foreground_noise`：`1` 条。
  - `possible_prior_denoise`：`1` 条。
- 声学风险标签 Top：
  - `low_f0_similarity`：`164` 条。
  - `acoustic_noise_floor`：`158` 条。
  - `high_spectral_flatness`：`61` 条。
  - `low_voiced_ratio`：`38` 条。
- 人工 notes 与声学特征只用于归因和排序，不作为 `run_final.ps1` 的推理输入。

## 6. 下一步计划

1. 保持 `v5_post_block` 入口和 V14 文本后处理作为当前默认链路，不继续调 post-block 阈值。
2. 每次 full-A、stress 或候选 replay 计算 CER/RR 时，同步输出 `metric_failures_*.csv` 或 `--failure-csv`，明确记录本轮哪条跑不过。
3. 先处理 `hard_error_samples_for_review.csv` 中的 all-profile 正样本文本错误，寻找不依赖完整 dev 标签词典的通用文本归一化。
4. 对 all-profile 负样本误接受，优先查 speaker/segment 证据与高 domain score 的冲突，不使用标签或人工听感做推理特征。
5. 若要新增策略，必须在 V2 / V4.2 / V5 / V12 / V13 / V14 / V9 同 manifest 上重新输出 CER、RR、耗时、显存和失败样本清单。
6. 若下一轮收益只来自 A 集边界规则，必须进入 research-only，不替换最终默认 profile。

## 7. 输出文件

- `failure_case_all_samples`: `outputs\failure_case_all_samples.csv`
- `failure_case_summary_by_bucket`: `outputs\failure_case_summary_by_bucket.csv`
- `hard_error_samples_for_review`: `outputs\hard_error_samples_for_review.csv`
- `docs_report`: `docs/a_set_failure_case_summary_and_next_steps.md`
