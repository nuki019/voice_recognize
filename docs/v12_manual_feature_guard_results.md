# V12 手工特征启发拒识 Guard 离线评估

本实验承接 Round 1 试听结论：平翘舌/方言问题先不用于放宽拒识；长独白、广播、弱唤醒、无强领域证据优先作为拒识保护方向验证。

该实验只基于已有 V5 error CSV replay：候选 guard 命中时把已接受文本改为空，再重新计算 CER/RR。它不改变默认 `v5_post_block` 推理策略。

## Guard 定义

- `long_no_domain`: Block accepted long text with no domain evidence. Targets radio/news/monologue outputs like manual sample 08 without touching domain-shaped commands.
- `long_action_only`: Block accepted long text whose only domain cue is a generic action word. Targets manual samples 06/07 where normal speech accidentally contains words such as control/continue.
- `weak_wake_long_no_strong_domain`: Block accepted long text when wake audio is very weak and command text has no strong domain evidence. This is a stricter variant for weak-wake broadcast cases.
- `manual_union_conservative`: Union of long_no_domain and long_action_only. This is the first candidate worth considering only if it is non-worse on stress and locked validation.
- `manual_union_plus_weak_wake`: manual_union_conservative plus weak-wake long text. Expected to be higher RR but riskier for CER.

## 指标汇总

| Dataset | Guard | CER | RR | Quality(0.4/0.4) | ΔCER | ΔRR | Pos harmed | Neg rescued | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| full_a | `long_no_domain` | 0.400757 | 0.936709 | 0.614381 | +0.004626 | +0.006329 | 2 | 3 | needs_stress_check |
| full_a | `long_action_only` | 0.402229 | 0.940928 | 0.615480 | +0.006098 | +0.010549 | 3 | 5 | reject |
| full_a | `weak_wake_long_no_strong_domain` | 0.397813 | 0.936709 | 0.615558 | +0.001682 | +0.006329 | 5 | 3 | needs_stress_check |
| full_a | `manual_union_conservative` | 0.402229 | 0.940928 | 0.615480 | +0.006098 | +0.010549 | 3 | 5 | reject |
| full_a | `manual_union_plus_weak_wake` | 0.403911 | 0.940928 | 0.614807 | +0.007780 | +0.010549 | 8 | 5 | reject |
| stress_20x20 | `long_no_domain` | 0.692782 | 0.923333 | 0.492221 | -0.003731 | +0.000000 | 0 | 0 | reject |
| stress_20x20 | `long_action_only` | 0.692782 | 0.924444 | 0.492665 | -0.003731 | +0.001111 | 0 | 1 | candidate |
| stress_20x20 | `weak_wake_long_no_strong_domain` | 0.696513 | 0.927778 | 0.492506 | +0.000000 | +0.004444 | 0 | 4 | candidate |
| stress_20x20 | `manual_union_conservative` | 0.692782 | 0.924444 | 0.492665 | -0.003731 | +0.001111 | 0 | 1 | candidate |
| stress_20x20 | `manual_union_plus_weak_wake` | 0.692782 | 0.927778 | 0.493998 | -0.003731 | +0.004444 | 0 | 4 | candidate |
| stress_ind10x10 | `long_no_domain` | 0.613394 | 0.935556 | 0.528865 | +0.000000 | +0.000000 | 0 | 0 | reject |
| stress_ind10x10 | `long_action_only` | 0.654795 | 0.935556 | 0.512304 | +0.041400 | +0.000000 | 10 | 0 | reject |
| stress_ind10x10 | `weak_wake_long_no_strong_domain` | 0.613394 | 0.935556 | 0.528865 | +0.000000 | +0.000000 | 0 | 0 | reject |
| stress_ind10x10 | `manual_union_conservative` | 0.654795 | 0.935556 | 0.512304 | +0.041400 | +0.000000 | 10 | 0 | reject |
| stress_ind10x10 | `manual_union_plus_weak_wake` | 0.654795 | 0.935556 | 0.512304 | +0.041400 | +0.000000 | 10 | 0 | reject |
| locked_b_synthetic | `long_no_domain` | 0.741628 | 0.874444 | 0.453127 | +0.000000 | +0.000000 | 0 | 0 | reject |
| locked_b_synthetic | `long_action_only` | 0.739593 | 0.874444 | 0.453941 | -0.002034 | +0.000000 | 0 | 0 | reject |
| locked_b_synthetic | `weak_wake_long_no_strong_domain` | 0.742097 | 0.874444 | 0.452939 | +0.000469 | +0.000000 | 2 | 0 | reject |
| locked_b_synthetic | `manual_union_conservative` | 0.739593 | 0.874444 | 0.453941 | -0.002034 | +0.000000 | 0 | 0 | reject |
| locked_b_synthetic | `manual_union_plus_weak_wake` | 0.740063 | 0.874444 | 0.453753 | -0.001565 | +0.000000 | 2 | 0 | reject |

## Round 1 手工样本覆盖

| Rank | ID | Guard | Hit | Tags | Decision |
| --- | --- | --- | --- | --- | --- |
| 01 | `pos/cmd_118.wav` | `long_no_domain` | False | low_volume;foreground_noise;possible_prior_denoise;high_female_voice | 不适合用局部 acoustic rescue 直接上线；归入低音量/降噪后弱目标人难例 |
| 02 | `pos/cmd_126.wav` | `long_no_domain` | False | hesitation;prosody_break | 更像 ASR 对迟疑/停顿不稳；优先考虑语法纠错或多候选，不调 speaker 阈值 |
| 03 | `pos/cmd_2177.wav` | `long_no_domain` | False | background_media;speaker_timbre_mismatch;music | 目标说话人一致性存疑，不能因文本能救回就放宽规则 |
| 04 | `pos/cmd_273.wav` | `long_no_domain` | False | background_music;dialect_flat_retroflex | 方言纠错可能有价值，但 KWS 被音乐污染，speaker 分数不稳定，不能单独救援 |
| 05 | `pos/cmd_336.wav` | `long_no_domain` | False | wake_prefix_speech;low_volume_keyword;segmentation_break | 适合作为 VAD/上下文难例归档；局部规则已在 stress 失败，不上线 |
| 06 | `neg/cmd_1023.wav` | `long_no_domain` | False | monologue_no_command;false_accept_risk | 必须保持过滤；长人声不能触发救援 |
| 07 | `neg/cmd_5010.wav` | `long_no_domain` | False | weak_kws;radio_broadcast;non_target_media | 必须保持过滤；广播/媒体声应作为强拒识类型 |
| 08 | `neg/cmd_5058.wav` | `long_no_domain` | True | weak_kws;unclear_monologue;no_command | 必须保持过滤；无有效命令时不应被语音存在性救援 |
| 01 | `pos/cmd_118.wav` | `long_action_only` | False | low_volume;foreground_noise;possible_prior_denoise;high_female_voice | 不适合用局部 acoustic rescue 直接上线；归入低音量/降噪后弱目标人难例 |
| 02 | `pos/cmd_126.wav` | `long_action_only` | False | hesitation;prosody_break | 更像 ASR 对迟疑/停顿不稳；优先考虑语法纠错或多候选，不调 speaker 阈值 |
| 03 | `pos/cmd_2177.wav` | `long_action_only` | False | background_media;speaker_timbre_mismatch;music | 目标说话人一致性存疑，不能因文本能救回就放宽规则 |
| 04 | `pos/cmd_273.wav` | `long_action_only` | False | background_music;dialect_flat_retroflex | 方言纠错可能有价值，但 KWS 被音乐污染，speaker 分数不稳定，不能单独救援 |
| 05 | `pos/cmd_336.wav` | `long_action_only` | False | wake_prefix_speech;low_volume_keyword;segmentation_break | 适合作为 VAD/上下文难例归档；局部规则已在 stress 失败，不上线 |
| 06 | `neg/cmd_1023.wav` | `long_action_only` | True | monologue_no_command;false_accept_risk | 必须保持过滤；长人声不能触发救援 |
| 07 | `neg/cmd_5010.wav` | `long_action_only` | True | weak_kws;radio_broadcast;non_target_media | 必须保持过滤；广播/媒体声应作为强拒识类型 |
| 08 | `neg/cmd_5058.wav` | `long_action_only` | True | weak_kws;unclear_monologue;no_command | 必须保持过滤；无有效命令时不应被语音存在性救援 |
| 01 | `pos/cmd_118.wav` | `weak_wake_long_no_strong_domain` | False | low_volume;foreground_noise;possible_prior_denoise;high_female_voice | 不适合用局部 acoustic rescue 直接上线；归入低音量/降噪后弱目标人难例 |
| 02 | `pos/cmd_126.wav` | `weak_wake_long_no_strong_domain` | False | hesitation;prosody_break | 更像 ASR 对迟疑/停顿不稳；优先考虑语法纠错或多候选，不调 speaker 阈值 |
| 03 | `pos/cmd_2177.wav` | `weak_wake_long_no_strong_domain` | False | background_media;speaker_timbre_mismatch;music | 目标说话人一致性存疑，不能因文本能救回就放宽规则 |
| 04 | `pos/cmd_273.wav` | `weak_wake_long_no_strong_domain` | False | background_music;dialect_flat_retroflex | 方言纠错可能有价值，但 KWS 被音乐污染，speaker 分数不稳定，不能单独救援 |
| 05 | `pos/cmd_336.wav` | `weak_wake_long_no_strong_domain` | False | wake_prefix_speech;low_volume_keyword;segmentation_break | 适合作为 VAD/上下文难例归档；局部规则已在 stress 失败，不上线 |
| 06 | `neg/cmd_1023.wav` | `weak_wake_long_no_strong_domain` | False | monologue_no_command;false_accept_risk | 必须保持过滤；长人声不能触发救援 |
| 07 | `neg/cmd_5010.wav` | `weak_wake_long_no_strong_domain` | True | weak_kws;radio_broadcast;non_target_media | 必须保持过滤；广播/媒体声应作为强拒识类型 |
| 08 | `neg/cmd_5058.wav` | `weak_wake_long_no_strong_domain` | True | weak_kws;unclear_monologue;no_command | 必须保持过滤；无有效命令时不应被语音存在性救援 |
| 01 | `pos/cmd_118.wav` | `manual_union_conservative` | False | low_volume;foreground_noise;possible_prior_denoise;high_female_voice | 不适合用局部 acoustic rescue 直接上线；归入低音量/降噪后弱目标人难例 |
| 02 | `pos/cmd_126.wav` | `manual_union_conservative` | False | hesitation;prosody_break | 更像 ASR 对迟疑/停顿不稳；优先考虑语法纠错或多候选，不调 speaker 阈值 |
| 03 | `pos/cmd_2177.wav` | `manual_union_conservative` | False | background_media;speaker_timbre_mismatch;music | 目标说话人一致性存疑，不能因文本能救回就放宽规则 |
| 04 | `pos/cmd_273.wav` | `manual_union_conservative` | False | background_music;dialect_flat_retroflex | 方言纠错可能有价值，但 KWS 被音乐污染，speaker 分数不稳定，不能单独救援 |
| 05 | `pos/cmd_336.wav` | `manual_union_conservative` | False | wake_prefix_speech;low_volume_keyword;segmentation_break | 适合作为 VAD/上下文难例归档；局部规则已在 stress 失败，不上线 |
| 06 | `neg/cmd_1023.wav` | `manual_union_conservative` | True | monologue_no_command;false_accept_risk | 必须保持过滤；长人声不能触发救援 |
| 07 | `neg/cmd_5010.wav` | `manual_union_conservative` | True | weak_kws;radio_broadcast;non_target_media | 必须保持过滤；广播/媒体声应作为强拒识类型 |
| 08 | `neg/cmd_5058.wav` | `manual_union_conservative` | True | weak_kws;unclear_monologue;no_command | 必须保持过滤；无有效命令时不应被语音存在性救援 |
| 01 | `pos/cmd_118.wav` | `manual_union_plus_weak_wake` | False | low_volume;foreground_noise;possible_prior_denoise;high_female_voice | 不适合用局部 acoustic rescue 直接上线；归入低音量/降噪后弱目标人难例 |
| 02 | `pos/cmd_126.wav` | `manual_union_plus_weak_wake` | False | hesitation;prosody_break | 更像 ASR 对迟疑/停顿不稳；优先考虑语法纠错或多候选，不调 speaker 阈值 |
| 03 | `pos/cmd_2177.wav` | `manual_union_plus_weak_wake` | False | background_media;speaker_timbre_mismatch;music | 目标说话人一致性存疑，不能因文本能救回就放宽规则 |
| 04 | `pos/cmd_273.wav` | `manual_union_plus_weak_wake` | False | background_music;dialect_flat_retroflex | 方言纠错可能有价值，但 KWS 被音乐污染，speaker 分数不稳定，不能单独救援 |
| 05 | `pos/cmd_336.wav` | `manual_union_plus_weak_wake` | False | wake_prefix_speech;low_volume_keyword;segmentation_break | 适合作为 VAD/上下文难例归档；局部规则已在 stress 失败，不上线 |
| 06 | `neg/cmd_1023.wav` | `manual_union_plus_weak_wake` | True | monologue_no_command;false_accept_risk | 必须保持过滤；长人声不能触发救援 |
| 07 | `neg/cmd_5010.wav` | `manual_union_plus_weak_wake` | True | weak_kws;radio_broadcast;non_target_media | 必须保持过滤；广播/媒体声应作为强拒识类型 |
| 08 | `neg/cmd_5058.wav` | `manual_union_plus_weak_wake` | True | weak_kws;unclear_monologue;no_command | 必须保持过滤；无有效命令时不应被语音存在性救援 |

## 结论

- `long_action_only` / `manual_union_conservative` 能覆盖人工试听的 06/07/08，但 Full A 正样本被误伤，`stress_ind10x10` 上 CER 回退约 `+0.041400`，不满足原计划的 stress 验收边界。
- `weak_wake_long_no_strong_domain` 在 Full A 上有 RR 收益，但仍误伤正样本；它只能解释“弱唤醒 + 长文本 + 无强领域证据”的风险，不能作为默认提交规则。
- 因此 V12 手工特征 guard 全部降级为 `rejected_research_only`，配置记录见 `configs/speaker_aware_v12_manual_feature_guards.yaml`。
- 方言/平翘舌纠错应另做 after-decision 文本实验，且只能作用于已经通过拒识门控的样本，避免影响 RR。
- 当前默认提交仍保持 `v5_post_block`，除非后续候选在 Full A、20x20 stress、ind10x10、locked_b 上同时通过验收。

## 下一步

1. 不再继续调 `long_*` / `weak_wake_*` guard 阈值。
2. 转向 after-decision 文本纠错 replay：数字规范化、少量领域词近音纠错、平翘舌混淆只在已接受文本上生效。
3. 若文本纠错 replay 的 RR 不变、CER 有稳定净收益，再考虑接入 `postprocess.py` 或 `domain_entities.yaml`；否则只写入报告作为错误分析。
