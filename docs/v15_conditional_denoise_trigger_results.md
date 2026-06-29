# V15 条件触发前端降噪离线搜索

## 结论

- 本轮不修改默认 `v5_post_block`，只在已生成的 raw/denoise 结果上做离线路由 replay。
- 触发条件只使用 raw 推理阶段可获得的字段，例如 `post_asr_blocked`、`cmd_snr_db`、`cmd_speech_ratio`、`segment_mean_score`。
- 当前最佳候选是低触发率的 post-block 低 SNR 救援；它在固定压力集上改善 CER 且不降低 RR，但样本量很小，不能直接升默认。

## Baseline

| Variant | CER | RR | Quality(0.4/0.4) | Trigger | Runtime est |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 0.956307 | 0.469388 | 0.205232 | 0 | 73.417s |
| all denoise | 0.966173 | 0.612245 | 0.258429 | 260 | 150.097s |

## Best Candidate

| Field | Value |
| --- | --- |
| condition | `post_blocked_and_snr_le_10` |
| description | Trigger only when post-ASR block fired and cmd_snr_db <= 10. |
| CER | 0.945736 (1342/1419) |
| RR | 0.469388 (23/49) |
| quality | 0.209461 |
| trigger_count | 6 / 260 |
| trigger_rate | 0.023077 |
| pos_trigger_count | 6 |
| neg_trigger_count | 0 |
| pos_improved / pos_regressed | 3 / 0 |
| neg_improved / neg_regressed | 0 / 0 |
| runtime_overhead_est | 0.024102 |

## Top Candidates

| condition | CER | RR | quality | trigger | overhead_est | pos +/- | neg +/- | gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `all_denoise` | 0.966173 | 0.612245 | 0.258429 | 260 (1.000) | 1.044 | 8/11 | 9/2 | hold |
| `snr_le_18` | 0.972516 | 0.571429 | 0.239565 | 198 (0.762) | 0.795 | 7/11 | 7/2 | hold |
| `snr_le_15` | 0.973221 | 0.571429 | 0.239283 | 171 (0.658) | 0.687 | 6/10 | 6/1 | hold |
| `segment_mean_0.28_0.38` | 0.974630 | 0.571429 | 0.238719 | 15 (0.058) | 0.060 | 0/2 | 5/0 | hold |
| `snr_le_16` | 0.972516 | 0.551020 | 0.231402 | 190 (0.731) | 0.763 | 7/11 | 6/2 | hold |
| `segment_mean_0.22_0.34` | 0.978154 | 0.551020 | 0.229147 | 36 (0.138) | 0.145 | 1/4 | 6/2 | hold |
| `segment_mean_0.25_0.35` | 0.980973 | 0.551020 | 0.228019 | 22 (0.085) | 0.088 | 0/4 | 5/1 | hold |
| `snr_le_11_and_speech_ratio_le_0.22` | 0.970402 | 0.530612 | 0.224084 | 68 (0.262) | 0.273 | 5/7 | 3/0 | hold |
| `snr_le_11_and_segment_mean_le_0.32` | 0.970402 | 0.530612 | 0.224084 | 87 (0.335) | 0.349 | 5/7 | 3/0 | hold |
| `snr_le_11_and_segment_mean_le_0.34` | 0.970402 | 0.530612 | 0.224084 | 87 (0.335) | 0.349 | 5/7 | 3/0 | hold |
| `snr_le_11` | 0.970402 | 0.530612 | 0.224084 | 88 (0.338) | 0.354 | 5/7 | 3/0 | hold |
| `snr_le_14` | 0.973221 | 0.530612 | 0.222957 | 156 (0.600) | 0.627 | 6/10 | 4/1 | hold |

## Best Candidate Changed Samples

| id | split | raw | denoise | delta_edits | snr | speech | segment_mean |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `pos/cmd_2988.wav` | pos |  | 吃什么适合慢性疲劳 | -9 | 9.636463 | 0.215084 | 0.218723 |
| `pos/cmd_2680.wav` | pos |  | 现场播放大红妈妈的 | -4 | 8.554499 | 0.142458 | 0.224283 |
| `pos/cmd_2052.wav` | pos |  | 温度调到27谢谢温 | -2 | 7.964639 | 0.105769 | 0.167416 |

## 判定

- 自动判定：`fixed_candidate_for_next_validation`。
- 该候选符合“只在灰区/低 SNR 小比例触发”的方向，但当前证据来自同一压力集 replay，且触发样本只有少量正样本。
- 下一步应在 full A 或独立 stress 上只验证该固定触发条件，不再调阈值；若 RR 或效率变差，保持 research-only。

## 生成文件

- `outputs/v15_conditional_denoise_trigger_search.csv`
- `outputs/v15_conditional_denoise_trigger_best_changes.csv`
- `outputs/v15_conditional_denoise_trigger_summary.json`
- `docs/v15_conditional_denoise_trigger_results.md`
