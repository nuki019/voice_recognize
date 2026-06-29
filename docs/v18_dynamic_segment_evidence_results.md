# XH-202615 V18 Dynamic Segment Evidence Audit

本文档记录 V18a segment evidence 自适应计算的离线窗口审计。该阶段只统计候选窗口数量，不调用 speaker 模型打分，不生成或修改提交 JSON，也不接入 `run_final.ps1` 默认 profile。

## 1. FAQ 与边界

- A 集用于开发和调参；最终仍看 B 集、脚本核查和效率。
- CER/RR 权重最高，效率占 20%；因此 V18 目标是减少无效 segment evidence 计算，但不能牺牲 CER/RR。
- 提交 JSON 不需要也不应增加 RR、内存、runtime 或本地标签字段。
- 唤醒音频只作为目标说话人/相似度条件，不执行识别统计。
- 当前默认提交仍是 `v5_post_block`，本报告不改变最终提交 profile。

## 2. 参数

```json
{
  "frame_ms": 25.0,
  "hop_ms": 10.0,
  "min_rms": 0.001,
  "threshold_ratio": 1.8,
  "min_segment_s": 0.18,
  "merge_gap_s": 0.25,
  "pad_s": 0.12,
  "baseline_max_segments": 8,
  "short_audio_s": 3.0,
  "long_audio_s": 6.0,
  "fastpath_window_scale": 0.5,
  "short_audio_window_scale": 0.75,
  "long_audio_top_k": 3,
  "normalpath_top_k": 4,
  "hardpath_full": true
}
```

## 3. 总体窗口审计

| Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3638 | 4773 | 0 (0.0000) | 4764 | 9 (0.0019) | 9 (0.0025) | 0 (0.0000) |

解释：

- `exact` 当前是 no-op，因为离线删窗口无法证明 `segment_mean_score/segment_max_score/top2` 与原始全量计算逐条一致。
- `metric-safe` 是候选节省空间：它会改变部分样本的 segment 特征，只能在后续 online full A + locked stress 复跑后决定是否晋级。
- 如果 `metric-safe` 窗口节省率很低，则不应进入 online wiring；这会把风险转移到 CER/RR，却无法兑现 FAQ 中效率占比的实际收益。

## 4. By Dataset

| Bucket | Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_a_pos` | 1364 | 1593 | 0 (0.0000) | 1585 | 8 (0.0050) | 8 (0.0059) | 0 (0.0000) |
| `locked_stress_neg` | 900 | 1479 | 0 (0.0000) | 1479 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| `locked_stress_pos` | 900 | 1035 | 0 (0.0000) | 1034 | 1 (0.0010) | 1 (0.0011) | 0 (0.0000) |
| `full_a_neg` | 474 | 666 | 0 (0.0000) | 666 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |

## 5. By Route

| Bucket | Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HardPath` | 3034 | 4067 | 0 (0.0000) | 4067 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| `NormalPath` | 457 | 549 | 0 (0.0000) | 547 | 2 (0.0036) | 2 (0.0044) | 0 (0.0000) |
| `FastPath` | 147 | 157 | 0 (0.0000) | 150 | 7 (0.0446) | 7 (0.0476) | 0 (0.0000) |

## 6. By Difficulty

| Bucket | Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hard` | 3100 | 4153 | 0 (0.0000) | 4152 | 1 (0.0002) | 1 (0.0003) | 0 (0.0000) |
| `Medium` | 399 | 472 | 0 (0.0000) | 470 | 2 (0.0042) | 2 (0.0050) | 0 (0.0000) |
| `Easy` | 139 | 148 | 0 (0.0000) | 142 | 6 (0.0405) | 6 (0.0432) | 0 (0.0000) |

## 7. By Plan Reason

| Bucket | Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_hardpath` | 2648 | 4067 | 0 (0.0000) | 4067 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| `short_audio_scaled` | 405 | 428 | 0 (0.0000) | 428 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| `no_detected_segment_or_fallback` | 391 | 0 | 0 (0.0000) | 0 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| `normalpath_topk` | 140 | 197 | 0 (0.0000) | 197 | 0 (0.0000) | 0 (0.0000) | 0 (0.0000) |
| `fastpath_scaled` | 34 | 40 | 0 (0.0000) | 34 | 6 (0.1500) | 6 (0.1765) | 0 (0.0000) |
| `long_audio_topk` | 20 | 41 | 0 (0.0000) | 38 | 3 (0.0732) | 3 (0.1500) | 0 (0.0000) |

## 8. 判定

- 当前判定：`audit_passed_but_do_not_promote_window_pruning_negligible_savings`。
- metric-safe 窗口节省率：`0.0019`。
- 可以继续推进 V18b，但必须先新增 pre-segment router 或 online research profile，不能直接复用含 `segment_mean_score` 的 V17 完整 route 做真实推理路由。
- 若节省率低于 `5%`，建议不做 V18b online wiring，改攻 ASR 调用、speaker score 批处理/缓存或 HardPath 声学增强。
- 若未来重启 V18b，验收必须包含 full A 与 locked stress 的逐条输出对比、CER/RR、segment evidence calls、duration、RTF、CUDA/RSS 内存。

## 9. 下一步

1. 新增 pre-segment route：只允许使用 `speaker_score`、音频时长、SNR、speech ratio、flatness、F0/HNR proxy、ASR 前可得字段。
2. 在 `src/infer.py` 增加 research-only `--dynamic-segment-mode metric_safe`，默认仍为 `off`。
3. 对 V18b 跑小样本 smoke，再跑 full A + locked stress；若 CER/RR 任一退化或效率收益不可测，继续保持 research-only。
