# XH-202615 A 集声学风险分桶报告

本文档基于已有失败样本和声学特征生成，只用于离线归因和后续 V11/灰区实验设计；不修改默认推理链路，不把人工试听结论写入规则。

## 1. 结论

- 全局 V11 声学融合已经证明没有超过 V5，因此声学特征不应直接替换默认决策器。
- 声学风险标签更适合做失败归因、人工复核排序、灰区触发候选，而不是单独阈值规则。
- 任何基于这些标签的新策略都必须重新跑 V2/V4.2/V5/V14 同 manifest 对比，并同时报告 CER、RR、耗时和失败样本清单。

## 2. 标签统计

| Tag | Count |
| --- | ---: |
| `low_speech_ratio` | 365 |
| `low_f0_similarity` | 164 |
| `acoustic_noise_floor` | 158 |
| `low_snr` | 140 |
| `high_spectral_flatness` | 61 |
| `low_voiced_ratio` | 38 |

## 3. Top 声学风险分桶

| Count | Split | Action | Error | Tag | Recommended use | Manual tags | Mean F0 sim | Mean segment |
| ---: | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 164 | pos | asr_text_robustness_review | positive_transcription_error | `low_speech_ratio` | audit_feature_only |  | 0.716599 | 0.337800 |
| 160 | pos | decision_rescue_risk_review | positive_false_reject | `low_speech_ratio` | grayzone_rescue_research_only | foreground_noise:1;high_female_voice:1;possible_prior_denoise:1;low_volume:1;speaker_timbre_mismatch:1 | 0.602745 | 0.116007 |
| 111 | pos | asr_text_robustness_review | positive_transcription_error | `no_acoustic_tag` | audit_feature_only |  | 0.818990 | 0.436479 |
| 89 | pos | decision_rescue_risk_review | positive_false_reject | `low_f0_similarity` | target_speaker_consistency_research | foreground_noise:1;high_female_voice:1;possible_prior_denoise:1;low_volume:1;prosody_break:1 | 0.189492 | 0.097922 |
| 78 | pos | decision_rescue_risk_review | positive_false_reject | `no_acoustic_tag` | grayzone_rescue_research_only |  | 0.790184 | 0.131635 |
| 75 | pos | asr_text_robustness_review | positive_transcription_error | `acoustic_noise_floor` | frontend_denoise_or_asr_robustness_research |  | 0.709311 | 0.356910 |
| 67 | pos | asr_text_robustness_review | positive_transcription_error | `low_snr` | frontend_denoise_or_asr_robustness_research |  | 0.691066 | 0.340794 |
| 57 | pos | decision_rescue_risk_review | positive_false_reject | `acoustic_noise_floor` | grayzone_rescue_research_only | foreground_noise:1;high_female_voice:1;possible_prior_denoise:1;low_volume:1 | 0.567267 | 0.113506 |
| 56 | pos | decision_rescue_risk_review | positive_false_reject | `low_snr` | grayzone_rescue_research_only | foreground_noise:1;high_female_voice:1;possible_prior_denoise:1;low_volume:1 | 0.581789 | 0.121333 |
| 54 | pos | asr_text_robustness_review | positive_transcription_error | `low_f0_similarity` | audit_feature_only |  | 0.216748 | 0.346945 |
| 26 | pos | asr_text_robustness_review | positive_transcription_error | `high_spectral_flatness` | frontend_denoise_or_asr_robustness_research |  | 0.714274 | 0.345842 |
| 24 | pos | decision_rescue_risk_review | positive_false_reject | `high_spectral_flatness` | grayzone_rescue_research_only |  | 0.648843 | 0.126583 |
| 21 | pos | asr_text_robustness_review | positive_transcription_error | `low_voiced_ratio` | audit_feature_only |  | 0.678297 | 0.332402 |
| 15 | pos | speaker_acceptance_review | positive_false_reject | `low_speech_ratio` | audit_feature_only |  | 0.609257 | 0.353861 |
| 13 | neg | hard_negative_semantic_false_accept | negative_false_accept | `no_acoustic_tag` | rr_guard_candidate |  | 0.730117 | 0.223850 |
| 13 | pos | decision_rescue_risk_review | positive_false_reject | `low_voiced_ratio` | grayzone_rescue_research_only |  | 0.585099 | 0.073668 |
| 10 | pos | speaker_acceptance_review | positive_false_reject | `low_snr` | audit_feature_only |  | 0.520204 | 0.371177 |
| 10 | pos | speaker_acceptance_review | positive_false_reject | `no_acoustic_tag` | audit_feature_only |  | 0.881766 | 0.315601 |
| 9 | neg | speaker_rejection_hard_negative | negative_false_accept | `low_speech_ratio` | rr_guard_candidate | false_accept_risk:1;monologue_no_command:1;weak_kws:1;unclear_monologue:1;no_command:1 | 0.774003 | 0.334419 |
| 9 | pos | asr_text_robustness_review | positive_false_reject | `low_speech_ratio` | audit_feature_only |  | 0.539783 | 0.323132 |

## 4. 推荐用途边界

- `rr_guard_candidate` / `rr_guard_hard_negative_review`：只说明这类样本应优先保护 RR，不能直接扩大接受范围。
- `frontend_denoise_or_asr_robustness_research`：适合继续做前端降噪或 ASR 文本鲁棒性实验，但必须防止 speech interference 退化。
- `target_speaker_consistency_research`：适合后续灰区目标说话人一致性验证，不能作为单阈值拒识规则。
- `grayzone_rescue_research_only`：只允许离线 replay 和独立 stress 验证，不进入默认 `run_final.ps1`。

## 5. 样本候选

- 分桶候选样本已写入 `outputs/acoustic_risk_action_candidates.csv`。
- 分桶统计已写入 `outputs/acoustic_risk_bucket_summary.csv`。
- 摘要 JSON 已写入 `outputs/acoustic_risk_bucket_summary.json`。

### Top 20 候选样本

| ID | Split | Tag | Use | Priority | Error | Manual tags |
| --- | --- | --- | --- | ---: | --- | --- |
| pos/cmd_166.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_191.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2000.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2010.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2034.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2039.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2041.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2051.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2059.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2065.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_2095.wav | pos | `low_f0_similarity` | target_speaker_consistency_research | 178.0 | positive_false_reject |  |
| pos/cmd_166.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2008.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2010.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2020.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2052.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2092.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2095.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2103.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
| pos/cmd_2131.wav | pos | `acoustic_noise_floor` | grayzone_rescue_research_only | 178.0 | positive_false_reject |  |
