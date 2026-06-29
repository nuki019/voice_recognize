# XH-202615 V10 Runtime Audit 效率审计报告

本文档汇总已有 runtime report，不运行模型、不修改推理策略。阶段耗时字段只用于定位瓶颈，不参与 CER/RR 决策。

## 结论

- 默认提交仍保持 `run_final.ps1 -Profile v5_post_block`。
- ONNX/TensorRT/FP16、跳过 segment evidence 仍属于数值型优化，必须 full A + locked stress 复跑后才能考虑。
- 新版 runtime report 若包含 `stage_seconds`，本审计会展开 ASR、speaker score、segment evidence 等阶段耗时，便于后续判断优化优先级。
- 若 runtime report 包含 V16 cache 字段，本审计会显示 cache hit/miss；cache 命中只说明重复特征复用，不代表端到端显著加速。

## 运行概览

| run | rows | duration | rtf | asr calls | segment calls | cache hits | cuda peak | stage timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `full_a_v14_pos` | 1364 | 411.832s | 0.1177 | 1226 | 1364 | 0 | 1000.207 | no |
| `full_a_v14_neg` | 474 | 119.876s | 0.0656 | 181 | 474 | 0 | 997.050 | no |
| `v14_smoke_final` | 2 | 1.233s | 0.2987 | 2 | 2 | 0 | 952.875 | no |
| `full_a_v5_pos` | 1364 | 406.455s | 0.1162 | 1226 | 1364 | 0 | 1000.207 | no |
| `full_a_v5_neg` | 474 | 140.521s | 0.0769 | 181 | 474 | 0 | 997.050 | no |
| `locked_b_v2_pos` | 900 | 226.627s | 0.0612 | 750 | 0 | 0 | 985.145 | no |
| `locked_b_v2_neg` | 900 | 118.326s | 0.0236 | 434 | 0 | 0 | 985.717 | no |
| `locked_b_v42_pos` | 900 | 284.306s | 0.0768 | 750 | 900 | 0 | 991.344 | no |
| `locked_b_v42_neg` | 900 | 207.228s | 0.0413 | 434 | 900 | 0 | 994.143 | no |
| `locked_b_v5_pos` | 900 | 223.821s | 0.0605 | 750 | 900 | 0 | 991.344 | no |
| `locked_b_v5_neg_rerun` | 900 | 162.129s | 0.0323 | 434 | 900 | 0 | 994.143 | no |
| `stress_20x20_v42_pos` | 900 | 528.371s | 0.1382 | 666 | 900 | 0 | 997.217 | no |
| `stress_20x20_v42_neg` | 900 | 588.458s | 0.1092 | 313 | 900 | 0 | 1017.809 | no |
| `stress_20x20_soft_default_pos` | 900 | 779.541s | 0.2038 | 900 | 900 | 0 | 1001.173 | no |
| `stress_20x20_soft_default_neg` | 900 | 778.296s | 0.1444 | 900 | 900 | 0 | 1026.177 | no |
| `stress_20x20_soft_strict_pos` | 900 | 525.402s | 0.1374 | 900 | 900 | 0 | 1001.173 | no |
| `stress_20x20_soft_strict_neg` | 900 | 716.751s | 0.1330 | 900 | 900 | 0 | 1026.177 | no |
| `v14_cpu_fallback_smoke` | 1 | 0.016s | 0.0064 | 1 | 0 | 0 |  | no |
| `v14_stage_timing_smoke` | 1 | 0.016s | 0.0067 | 1 | 0 | 0 |  | yes |
| `locked_v5_warm_pos` | 900 | 232.135s | 0.0627 | 750 | 900 | 0 | 991.344 | yes |
| `locked_v5_warm_neg` | 900 | 220.428s | 0.0439 | 434 | 900 | 0 | 994.143 | yes |
| `locked_v16_cache_pos` | 900 | 231.550s | 0.0626 | 750 | 900 | 1760 | 991.344 | yes |
| `locked_v16_cache_neg` | 900 | 222.463s | 0.0443 | 434 | 900 | 1760 | 994.143 | yes |

## 阶段耗时 Top 组件

| run | component | seconds | percent of duration |
| --- | --- | ---: | ---: |
| `locked_v16_cache_pos` | `asr` | 100.863010s | 0.4356 |
| `locked_v5_warm_pos` | `asr` | 100.425912s | 0.4326 |
| `locked_v16_cache_neg` | `segment_evidence` | 91.508634s | 0.4113 |
| `locked_v5_warm_neg` | `segment_evidence` | 89.037404s | 0.4039 |
| `locked_v16_cache_pos` | `segment_evidence` | 65.460380s | 0.2827 |
| `locked_v16_cache_neg` | `asr` | 65.178935s | 0.2930 |
| `locked_v5_warm_pos` | `segment_evidence` | 64.992558s | 0.2800 |
| `locked_v5_warm_neg` | `asr` | 64.484066s | 0.2925 |
| `locked_v16_cache_neg` | `speaker_score` | 56.534965s | 0.2541 |
| `locked_v5_warm_neg` | `speaker_score` | 55.668905s | 0.2525 |
| `locked_v16_cache_pos` | `speaker_score` | 55.660836s | 0.2404 |
| `locked_v5_warm_pos` | `speaker_score` | 54.877799s | 0.2364 |
| `locked_v5_warm_neg` | `audio_quality` | 7.532710s | 0.0342 |
| `locked_v5_warm_pos` | `audio_quality` | 6.482550s | 0.0279 |
| `locked_v16_cache_neg` | `audio_quality` | 5.546405s | 0.0249 |
| `locked_v16_cache_pos` | `post_asr_processing` | 4.751397s | 0.0205 |
| `locked_v5_warm_pos` | `post_asr_processing` | 4.737524s | 0.0204 |
| `locked_v16_cache_pos` | `audio_quality` | 4.233259s | 0.0183 |
| `locked_v16_cache_neg` | `post_asr_processing` | 3.160148s | 0.0142 |
| `locked_v5_warm_neg` | `post_asr_processing` | 3.116767s | 0.0141 |

## V16 Cache 对照

| pair | left duration | right duration | delta | left rtf | right rtf |
| --- | ---: | ---: | ---: | ---: | ---: |
| `locked_v5_warm_to_v16_cache_pos` | 232.135s | 231.550s | -0.585s | 0.062710 | 0.062552 |
| `locked_v5_warm_to_v16_cache_neg` | 220.428s | 222.463s | 2.034s | 0.043915 | 0.044320 |

## 当前决策

```text
runtime audit: keep
default profile: keep v5_post_block
stage timing: audit-only, not a decision feature
numeric-changing acceleration: still blocked until paired full-A and locked-stress validation
```

## 输出产物

```text
outputs\v16_runtime_audit.csv
outputs\v16_runtime_audit_summary.json
docs\v16_runtime_stage_timing_audit.md
```
