# XH-202615 V19 HardPath Enhancement Trigger Audit

本文档记录 V19 HardPath 条件增强的触发审计。当前只评估触发覆盖、风险和 oracle 上界，不执行降噪/软掩码，不生成或修改提交 JSON，也不接入 `run_final.ps1` 默认 profile。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- FAQ 约束保持不变：最终看 B 集、CER/RR 和效率；提交 JSON 不添加本地字段。
- 触发审计可使用 `label/metric_error_type` 计算上界，但这些字段不得进入真实推理规则。
- V15 online 已显示降噪会带来 CER 轻微退化和耗时增加，因此 V19 必须先证明触发足够窄。

## 2. Baseline

| Dataset | Rows | Pos | CER | Neg | RR | False accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_a` | 1838 | 1364 | 0.396131 | 474 | 0.930380 | 33 |
| `locked_stress` | 1800 | 900 | 0.741628 | 900 | 0.874444 | 113 |

## 3. Trigger Rules

| Dataset | Rule | Triggers | Rate | Error precision | Pos error | Neg FA | Oracle pos edit reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_a` | `v19_plan_literal` | 233 | 0.126768 | 0.480687 | 108 | 4 | 655 |
| `locked_stress` | `v19_plan_literal` | 802 | 0.445556 | 0.435162 | 301 | 48 | 2103 |
| `full_a` | `very_low_speech_low_segment` | 32 | 0.017410 | 0.562500 | 18 | 0 | 93 |
| `locked_stress` | `very_low_speech_low_segment` | 356 | 0.197778 | 0.376404 | 117 | 17 | 838 |
| `full_a` | `low_speech_low_snr_low_segment` | 38 | 0.020675 | 0.526316 | 20 | 0 | 106 |
| `locked_stress` | `low_speech_low_snr_low_segment` | 364 | 0.202222 | 0.373626 | 118 | 18 | 845 |
| `full_a` | `ultra_low_speech_snr6` | 10 | 0.005441 | 0.800000 | 8 | 0 | 46 |
| `locked_stress` | `ultra_low_speech_snr6` | 215 | 0.119444 | 0.506977 | 99 | 10 | 699 |
| `full_a` | `ultra_low_speech_snr6_low_speaker` | 9 | 0.004897 | 0.777778 | 7 | 0 | 38 |
| `locked_stress` | `ultra_low_speech_snr6_low_speaker` | 189 | 0.105000 | 0.476190 | 81 | 9 | 591 |
| `full_a` | `ultra_low_speech_snr5` | 5 | 0.002720 | 0.800000 | 4 | 0 | 23 |
| `locked_stress` | `ultra_low_speech_snr5` | 153 | 0.085000 | 0.509804 | 72 | 6 | 512 |
| `full_a` | `ultra_low_speech_snr5_low_segment` | 4 | 0.002176 | 0.750000 | 3 | 0 | 15 |
| `locked_stress` | `ultra_low_speech_snr5_low_segment` | 107 | 0.059444 | 0.411215 | 40 | 4 | 293 |
| `full_a` | `low_speech_low_snr_low_speaker` | 54 | 0.029380 | 0.574074 | 30 | 1 | 171 |
| `locked_stress` | `low_speech_low_snr_low_speaker` | 427 | 0.237222 | 0.421546 | 159 | 21 | 1131 |
| `full_a` | `low_speech_low_snr` | 77 | 0.041893 | 0.571429 | 43 | 1 | 256 |
| `locked_stress` | `low_speech_low_snr` | 491 | 0.272778 | 0.450102 | 198 | 23 | 1391 |
| `full_a` | `low_speech_low_segment` | 123 | 0.066921 | 0.487805 | 59 | 1 | 335 |
| `locked_stress` | `low_speech_low_segment` | 607 | 0.337222 | 0.375618 | 193 | 35 | 1387 |
| `full_a` | `low_speech_low_margin` | 123 | 0.066921 | 0.487805 | 59 | 1 | 335 |
| `locked_stress` | `low_speech_low_margin` | 610 | 0.338889 | 0.375410 | 194 | 35 | 1392 |
| `full_a` | `oracle_error_upper_bound` | 112 | 0.060936 | 1.000000 | 108 | 4 | 655 |
| `locked_stress` | `oracle_error_upper_bound` | 349 | 0.193889 | 1.000000 | 301 | 48 | 2103 |

## 4. Gate 判定

| Gate | Result | 说明 |
| --- | --- | --- |
| V19 plan literal full A trigger <= 0.15 | pass | 触发率见规则表 |
| V19 plan literal locked stress trigger <= 0.15 | fail | locked stress 上不能过宽 |
| Best fixed rule trigger gate | pass | 必须同时满足 full A 和 locked stress 触发率 |
| Online promotion | fail | 本轮未做增强和目标保留性复核，不允许接入默认 |

## 5. 结论

- 当前判定：`plan_literal_rejected_v19b_trigger_candidate_found`。
- 原计划字面规则 `route_tag == HardPath AND cmd_speech_ratio < 0.25 AND noise_floor_flag == true` 在 locked stress 上过宽，不适合作为 online enhancement 触发。
- 推荐 V19b 研究触发：`ultra_low_speech_snr6`。
- 更窄规则只可作为 V19b 候选，必须先实现目标保留性检查：`speaker_score_after >= before - 0.03`、`segment_max_after >= before - 0.03`、ASR 文本不过度变长。
- 若 V19b 增强仍无 CER/RR 收益或 runtime 增幅不可控，应转向 speaker score/ASR 侧效率优化。
