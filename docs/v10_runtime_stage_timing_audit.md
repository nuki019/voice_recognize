# XH-202615 V10 Runtime Audit 效率审计报告

本文档汇总已有 runtime report，不运行模型、不修改推理策略。阶段耗时字段只用于定位瓶颈，不参与 CER/RR 决策。

## 结论

- 默认提交仍保持 `run_final.ps1 -Profile v5_post_block`。
- ONNX/TensorRT/FP16、跳过 segment evidence 仍属于数值型优化，必须 full A + locked stress 复跑后才能考虑。
- 新版 runtime report 若包含 `stage_seconds`，本审计会展开 ASR、speaker score、segment evidence 等阶段耗时，便于后续判断优化优先级。

## 运行概览

| run | rows | duration | rtf | asr calls | segment calls | cuda peak | stage timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `full_a_v14_pos` | 1364 | 411.832s | 0.1177 | 1226 | 1364 | 1000.207 | no |
| `full_a_v14_neg` | 474 | 119.876s | 0.0656 | 181 | 474 | 997.050 | no |
| `v14_smoke_final` | 2 | 1.233s | 0.2987 | 2 | 2 | 952.875 | no |
| `full_a_v5_pos` | 1364 | 406.455s | 0.1162 | 1226 | 1364 | 1000.207 | no |
| `full_a_v5_neg` | 474 | 140.521s | 0.0769 | 181 | 474 | 997.050 | no |
| `locked_b_v2_pos` | 900 | 226.627s | 0.0612 | 750 | 0 | 985.145 | no |
| `locked_b_v2_neg` | 900 | 118.326s | 0.0236 | 434 | 0 | 985.717 | no |
| `locked_b_v42_pos` | 900 | 284.306s | 0.0768 | 750 | 900 | 991.344 | no |
| `locked_b_v42_neg` | 900 | 207.228s | 0.0413 | 434 | 900 | 994.143 | no |
| `locked_b_v5_pos` | 900 | 223.821s | 0.0605 | 750 | 900 | 991.344 | no |
| `locked_b_v5_neg_rerun` | 900 | 162.129s | 0.0323 | 434 | 900 | 994.143 | no |
| `stress_20x20_v42_pos` | 900 | 528.371s | 0.1382 | 666 | 900 | 997.217 | no |
| `stress_20x20_v42_neg` | 900 | 588.458s | 0.1092 | 313 | 900 | 1017.809 | no |
| `stress_20x20_soft_default_pos` | 900 | 779.541s | 0.2038 | 900 | 900 | 1001.173 | no |
| `stress_20x20_soft_default_neg` | 900 | 778.296s | 0.1444 | 900 | 900 | 1026.177 | no |
| `stress_20x20_soft_strict_pos` | 900 | 525.402s | 0.1374 | 900 | 900 | 1001.173 | no |
| `stress_20x20_soft_strict_neg` | 900 | 716.751s | 0.1330 | 900 | 900 | 1026.177 | no |
| `v14_cpu_fallback_smoke` | 1 | 0.016s | 0.0064 | 1 | 0 |  | no |
| `v14_stage_timing_smoke` | 1 | 0.016s | 0.0067 | 1 | 0 |  | yes |

## 阶段耗时 Top 组件

| run | component | seconds | percent of duration |
| --- | --- | ---: | ---: |
| `v14_stage_timing_smoke` | `audio_duration_probe` | 0.000393s | 0.0241 |
| `v14_stage_timing_smoke` | `post_asr_processing` | 0.000028s | 0.0017 |
| `v14_stage_timing_smoke` | `speaker_score` | 0.000004s | 0.0003 |
| `v14_stage_timing_smoke` | `asr` | 0.000003s | 0.0002 |
| `v14_stage_timing_smoke` | `audio_quality` | 0.000000s | 0.0000 |
| `v14_stage_timing_smoke` | `segment_evidence` | 0.000000s | 0.0000 |
| `v14_stage_timing_smoke` | `enhancer` | 0.000000s | 0.0000 |

## 当前决策

```text
runtime audit: keep
default profile: keep v5_post_block
stage timing: audit-only, not a decision feature
numeric-changing acceleration: still blocked until paired full-A and locked-stress validation
```

## 输出产物

```text
outputs\v10_runtime_stage_timing_audit.csv
outputs\v10_runtime_stage_timing_audit_summary.json
docs\v10_runtime_stage_timing_audit.md
```
