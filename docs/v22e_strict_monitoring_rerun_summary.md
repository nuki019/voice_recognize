# XH-202615 V22e Strict Monitoring Rerun Summary

本文档记录在电脑性能模式调整后，对 V22e `--speaker-batch-prefetch true` 重新执行的严格监测审计。V22e 仍为 research-only 路径，不修改 `run_final.ps1` 默认 `v5_post_block`。

口径说明：本文档的 Full A positive CER `0.437763` 来自 `src/audit_v22e_online_batch_prefetch.py` 直接调用 `src.infer` 的 V22e 审计口径，未带 `run_final.ps1` 默认的 `--command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision`。它只用于 sequential vs batch-prefetch 等价性判断，不代表最终提交默认口径；当前默认完整提交口径记录为 CER `0.394029`、RR `0.930380`。

## 1. 重跑范围

本轮覆盖四组 sequential vs batch-prefetch 对照：

| Split | Manifest | Limit | Summary |
| --- | --- | ---: | --- |
| pos8 | `datasetA\pos.jsonl` | 8 | `outputs\v22e_strict_pos8_summary.json` |
| neg8 | `datasetA\neg_new.jsonl` | 8 | `outputs\v22e_strict_neg8_summary.json` |
| Full A positive | `datasetA\pos.jsonl` | 0 | `outputs\v22e_strict_full_a_pos_summary.json` |
| Full A negative | `datasetA\neg_new.jsonl` | 0 | `outputs\v22e_strict_full_a_neg_summary.json` |

监测字段包含：

- `duration_s`、RTF、阶段耗时。
- PyTorch `cuda_peak_allocated_mb`、`cuda_peak_reserved_mb`。
- Windows `tasklist` 采样的进程 RSS。
- `nvidia-smi` 采样的 GPU 利用率、显存 used、功耗。

## 2. 质量一致性

| Split | Rows | Content mismatch | Metric | Sequential | Batch-prefetch | 判定 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| pos8 | 8 | 0 | CER | 0.000000 | 0.000000 | 一致 |
| neg8 | 8 | 0 | RR | 0.750000 | 0.750000 | 一致 |
| Full A positive | 1364 | 0 | CER | 0.437763 | 0.437763 | 一致 |
| Full A negative | 474 | 0 | RR | 0.930380 | 0.930380 | 一致 |

结论：V22e batch-prefetch 在本轮严格监测下未改变逐条输出，也未改变 CER/RR。质量侧等价性通过。

这里的“未改变 CER/RR”仅表示同一 V22e 审计口径下 sequential 与 batch-prefetch 完全一致，不表示 V22e 审计口径与 `run_final.ps1` 默认完整提交口径数值相同。

## 3. 时间与 RTF

| Split | Sequential duration | Batch duration | Saving ratio | Sequential RTF | Batch RTF | 时间门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pos8 | 3.604s | 3.433s | 4.73% | 0.155962 | 0.148584 | 未过 5% |
| neg8 | 3.259s | 2.884s | 11.53% | 0.166225 | 0.147066 | 通过 |
| Full A positive | 470.349s | 420.552s | 10.59% | 0.134460 | 0.120224 | 通过 |
| Full A negative | 122.100s | 118.805s | 2.70% | 0.066792 | 0.064990 | 未过 5% |

Full A 合并口径：

```text
sequential = 592.449s
batch-prefetch = 539.357s
saving ratio = 8.96%
```

解释：

- 性能模式调整后，Full A positive 从此前“不加速”变成显著加速，说明这条线对机器状态和外部负载敏感。
- Full A negative 加速较小，但仍未改变 RR。
- 如果只看 Full A 合并耗时，V22e 已显示效率收益；如果按正负 split 分别设 `>=5%` 门槛，负样本仍未过。

## 4. 显存、RSS 与 GPU 利用率

| Split | Torch allocated peak | Torch reserved peak | RSS max | nvidia-smi GPU mem max | GPU util avg |
| --- | --- | --- | --- | --- | --- |
| pos8 | 993.944 -> 992.956 MB | 1060.000 -> 1058.000 MB | 4252.563 -> 4248.965 MB | 3692 -> 3686 MB | 5.72% -> 6.33% |
| neg8 | 963.198 -> 962.206 MB | 1032.000 -> 1030.000 MB | 4254.453 -> 4236.289 MB | 3721 -> 3698 MB | 6.22% -> 5.47% |
| Full A positive | 1000.207 -> 996.527 MB | 1066.000 -> 1150.000 MB | 4469.008 -> 4324.527 MB | 3859 -> 3795 MB | 16.35% -> 14.08% |
| Full A negative | 997.050 -> 996.199 MB | 1062.000 -> 1212.000 MB | 4448.332 -> 4453.262 MB | 3689 -> 3863 MB | 12.61% -> 13.68% |

结论：

- PyTorch allocated peak 基本微降，说明 batch-prefetch 没有增加真实 tensor allocated 峰值。
- PyTorch reserved peak 在 Full A 上升，可能来自 CUDA caching allocator 的保留策略，不能直接等同于有效占用下降。
- 进程 RSS 在 Full A positive 明显下降，Full A negative 基本持平。
- `nvidia-smi` 显存 used 在 Full A positive 下降，在 Full A negative 上升；显存侧不是全指标同向改善。
- GPU 利用率均值不高，说明当前瓶颈仍不只是 GPU 算力占满问题，还包括 FunASR/CAM++ 调用开销、Python 调度、I/O 和模型内部非满载执行。

## 5. 当前判定

V22e 严格监测重跑后的结论：

```text
quality_equivalent = true
full_a_combined_runtime_improved = true
memory_evidence = mixed
default_ready = false
status = research_only_needs_locked_stress
```

这不是“失败”，也不是“可以直接默认上线”。更准确的判断是：

- 质量侧：已经具备扩大验证价值。
- 时间侧：Full A 合并口径已有约 8.96% 节省。
- 资源侧：allocated/RSS 有部分收益，但 reserved/nvidia-smi used 不是稳定下降。
- 提交侧：不能替换默认 `v5_post_block`，必须先过 locked stress 和 submission smoke。

## 6. 下一步

1. 在 locked stress 上按同样严格监测口径重跑 sequential vs batch-prefetch。
2. 门槛保持：
   - 逐条输出 mismatch = 0，或 CER/RR 绝对漂移 `<0.002`。
   - Full A + locked stress 合并耗时下降最好 `>=5%`。
   - 显存/RSS 没有不可解释的大幅上升。
3. 若 locked stress 也成立，再新建一个 research-only profile 文档化，不修改最终默认 profile。
4. 若 locked stress 显示负样本或压力集耗时/显存不稳，则 V22e 保留为赛后效率优化方向，不进入提交默认路径。
