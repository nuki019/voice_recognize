# XH-202615 V10 Runtime Audit 效率审计报告

本文档汇总已有 runtime report，不运行模型、不修改推理策略。阶段耗时字段只用于定位瓶颈，不参与 CER/RR 决策。

## 结论

- 默认提交仍保持 `run_final.ps1 -Profile v5_post_block`。
- ONNX/TensorRT/FP16、跳过 segment evidence 仍属于数值型优化，必须 full A + locked stress 复跑后才能考虑。
- 新版 runtime report 若包含 `stage_seconds`，本审计会展开 ASR、speaker score、segment evidence 等阶段耗时，便于后续判断优化优先级。

## 运行概览

| run | rows | duration | rtf | asr calls | segment calls | cuda peak | stage timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v2_safe_pos` | 90 | 20.063s | 0.0920 | 55 | 0 | 994.047 | yes |
| `v2_safe_neg` | 30 | 11.524s | 0.1374 | 30 | 0 | 987.732 | yes |
| `v42_balanced_pos` | 90 | 24.332s | 0.1116 | 55 | 90 | 994.099 | yes |
| `v42_balanced_neg` | 30 | 15.810s | 0.1885 | 30 | 30 | 987.755 | yes |
| `v5_post_block_pos` | 90 | 28.070s | 0.1288 | 55 | 90 | 994.099 | yes |
| `v5_post_block_neg` | 30 | 13.499s | 0.1609 | 30 | 30 | 987.755 | yes |
| `wiener_agc_v5_pos` | 90 | 34.336s | 0.1575 | 53 | 90 | 994.104 | yes |
| `wiener_agc_v5_neg` | 30 | 15.318s | 0.1826 | 27 | 30 | 987.755 | yes |

## 阶段耗时 Top 组件

| run | component | seconds | percent of duration |
| --- | --- | ---: | ---: |
| `wiener_agc_v5_pos` | `speaker_score` | 15.195227s | 0.4425 |
| `v5_post_block_pos` | `speaker_score` | 12.438633s | 0.4431 |
| `v2_safe_pos` | `speaker_score` | 12.421955s | 0.6191 |
| `v42_balanced_pos` | `speaker_score` | 10.563646s | 0.4341 |
| `wiener_agc_v5_pos` | `segment_evidence` | 9.512517s | 0.2770 |
| `wiener_agc_v5_pos` | `asr` | 8.395582s | 0.2445 |
| `v5_post_block_pos` | `asr` | 7.360236s | 0.2622 |
| `v2_safe_pos` | `asr` | 7.145913s | 0.3562 |
| `v5_post_block_pos` | `segment_evidence` | 7.046144s | 0.2510 |
| `v42_balanced_pos` | `segment_evidence` | 6.442334s | 0.2648 |
| `v42_balanced_pos` | `asr` | 6.327188s | 0.2600 |
| `wiener_agc_v5_neg` | `speaker_score` | 6.017386s | 0.3928 |
| `v42_balanced_neg` | `speaker_score` | 5.906978s | 0.3736 |
| `v2_safe_neg` | `speaker_score` | 5.851813s | 0.5078 |
| `v42_balanced_neg` | `asr` | 5.203640s | 0.3291 |
| `v2_safe_neg` | `asr` | 5.129513s | 0.4451 |
| `v5_post_block_neg` | `speaker_score` | 4.953477s | 0.3670 |
| `wiener_agc_v5_neg` | `asr` | 4.725319s | 0.3085 |
| `v5_post_block_neg` | `asr` | 4.312879s | 0.3195 |
| `wiener_agc_v5_neg` | `segment_evidence` | 3.924065s | 0.2562 |

## 当前决策

```text
runtime audit: keep
default profile: keep v5_post_block
stage timing: audit-only, not a decision feature
numeric-changing acceleration: still blocked until paired full-A and locked-stress validation
```

## 输出产物

```text
outputs/grayzone_acoustic_runtime_audit.csv
outputs/grayzone_acoustic_runtime_audit_summary.json
docs/a_set_grayzone_acoustic_runtime_audit.md
```
