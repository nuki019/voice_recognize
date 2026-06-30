# XH-202615 V22e Strict Locked Stress Summary

本文档记录 V22e `--speaker-batch-prefetch true` 在 locked stress 上的严格监测复跑结果。该审计口径与 `docs/v22e_strict_monitoring_rerun_summary.md` 一致：由 `src/audit_v22e_online_batch_prefetch.py` 直接调用 `src.infer`，未带 `run_final.ps1` 默认的 `--command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision`。因此本文 CER/RR 只用于 sequential vs batch-prefetch 等价性和效率判断，不代表最终提交默认质量；当前默认完整提交口径仍为 CER `0.394029`、RR `0.930380`。

V22e 仍为 research-only 路径。本轮不修改 `run_final.ps1` 默认 `v5_post_block`，不调整 V5 post-block 阈值，不扩展算法策略。

## 1. 审计范围

| Split | Input JSONL | Rows | Summary | Detail error CSV |
| --- | --- | ---: | --- | --- |
| locked stress positive | `outputs/stress_eval_pos_locked_b.jsonl` | 900 | `outputs/v22e_strict_locked_stress_pos_summary.json` | `outputs/v22e_strict_locked_stress_pos_seq_errors.csv`, `outputs/v22e_strict_locked_stress_pos_batch_errors.csv` |
| locked stress negative | `outputs/stress_eval_neg_locked_b.jsonl` | 900 | `outputs/v22e_strict_locked_stress_neg_summary.json` | `outputs/v22e_strict_locked_stress_neg_seq_errors.csv`, `outputs/v22e_strict_locked_stress_neg_batch_errors.csv` |

监测字段包含 `duration_s`、RTF、PyTorch CUDA allocated/reserved peak、Windows `tasklist` RSS、`nvidia-smi` GPU utilization/GPU memory used。逐条识别情况保留在 sequential 与 batch-prefetch 的 error CSV 中，后续可和 `outputs/locked_stress_unified_listen_candidates.csv` 一起筛选人工试听样本。

本轮另合并生成便于试听筛选的本地 CSV：

- `outputs/v22e_strict_locked_stress_recognition_details.csv`：seq vs batch 逐条对照，共 `1800` 行。
- `outputs/v22e_strict_locked_stress_listen_candidates.csv`：failures-only 试听候选，共 `827` 行。

试听候选失败类型分布：

| failure_type | rows |
| --- | ---: |
| positive_false_reject | 472 |
| positive_transcription_error | 242 |
| negative_false_accept | 113 |

## 2. 质量等价性

| Split | Content mismatch | Metric | Sequential | Batch-prefetch | 判定 |
| --- | ---: | --- | ---: | ---: | --- |
| locked stress positive | 0 | CER | 0.765415 | 0.765415 | 通过 |
| locked stress negative | 0 | RR | 0.874444 | 0.874444 | 通过 |

质量侧结论：V22e batch-prefetch 在 locked stress 上没有改变逐条输出，也没有改变 CER/RR。等价性门槛通过。

## 3. Runtime 与资源

| Split | Sequential duration | Batch duration | Saving ratio | Sequential RTF | Batch RTF | Runtime gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| locked stress positive | 218.759s | 216.052s | 1.24% | 0.059097 | 0.058366 | 未过 5% |
| locked stress negative | 211.892s | 205.113s | 3.20% | 0.042214 | 0.040864 | 未过 5% |
| locked stress combined | 430.650s | 421.165s | 2.20% | - | - | 未过 5% |

| Split | CUDA allocated peak | CUDA reserved peak | RSS max | nvidia-smi GPU mem max |
| --- | --- | --- | --- | --- |
| locked stress positive | 991.344 -> 990.693 MB | 1058.000 -> 1150.000 MB | 4452.695 -> 4456.543 MB | 4041 -> 4148 MB |
| locked stress negative | 994.143 -> 993.952 MB | 1060.000 -> 1116.000 MB | 4460.117 -> 4471.211 MB | 4017 -> 4111 MB |

资源侧结论：allocated peak 微降，但 CUDA reserved、RSS max 和 `nvidia-smi` GPU memory used 峰值均有上升。该上升幅度不算失控，但也不能作为稳定资源收益证据。

## 4. 门禁判定

门槛保持：

- 逐条输出 mismatch = 0，或 CER/RR 绝对漂移 `<0.002`。
- locked stress 合并耗时下降 `>=5%`。
- 显存/RSS 没有不可解释的大幅上升。

本轮结果：

```text
quality_equivalent = true
locked_stress_runtime_gate = false
locked_stress_combined_saving_ratio = 0.022025
memory_evidence = mixed
default_ready = false
status = research_only
```

最终判断：V22e 已证明 batch-prefetch 在 Full A 和 locked stress 上都能保持输出等价，但 locked stress strict monitoring 的耗时收益只有 `2.20%`，未达到 `>=5%` 门槛，且资源指标不是稳定下降。因此 V22e 不能进入默认提交路径，继续保留为赛后或进一步工程化性能优化方向。

## 5. 后续建议

短期不继续把 V22e 作为最终提交默认候选，也不再为它调整提交策略。若后续继续研究，只做工程性能侧验证：

- 降低 CAM++/segment evidence 的 Python 调度开销，而不是改变 CER/RR 决策。
- 保持输出完全一致作为硬门槛。
- 优先看 Full A + locked stress 合并耗时、RSS max、GPU memory used max，而不是只看单次 split 的局部加速。
