# XH-202615 A 集灰区声学 Replay 矩阵结果

本文档汇总固定 acoustic gray-zone manifest 上的 V2、V4.2、V5 与 `wiener_agc + V5` replay。该 manifest 是困难子集，不代表 full A 或 B 集总体分布；结论只用于决定下一轮灰区、降噪和效率实验是否值得继续。

## 1. 固定输入

- manifest rows：`120`
- split counts：`{'neg': 30, 'pos': 90}`
- group counts：`{'denoise_or_asr': 30, 'grayzone_rescue': 30, 'rr_guard': 30, 'target_consistency': 30}`

## 2. 指标矩阵

| Run | CER | RR | 0.4/0.4 Quality | Duration | RTF | ASR Calls | Segment Calls | CUDA MB | Main Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v2_safe` | 0.959391 | 0.000000 | 0.016244 | 31.587s | 0.104636 | 85 | 0 | 994.047 | FR=63; TE=26; FA=30 |
| `v42_balanced` | 0.949239 | 0.000000 | 0.020305 | 40.142s | 0.132975 | 85 | 120 | 994.099 | FR=59; TE=30; FA=30 |
| `v5_post_block` | 0.949239 | 0.000000 | 0.020305 | 41.568s | 0.137699 | 85 | 120 | 994.099 | FR=60; TE=29; FA=30 |
| `wiener_agc_v5_post_block` | 0.913706 | 0.266667 | 0.141184 | 49.654s | 0.164484 | 80 | 120 | 994.104 | FR=65; TE=20; FA=22 |

## 3. 相对 V5 变化

| Candidate | ΔCER | ΔRR | ΔQuality | ΔDuration | ΔRTF | ΔASR Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_safe` | 0.010152 | 0.000000 | -0.004061 | -9.981s | -0.033062 | 0 |
| `v42_balanced` | 0.000000 | 0.000000 | 0.000000 | -1.426s | -0.004723 | 0 |
| `wiener_agc_v5_post_block` | -0.035533 | 0.266667 | 0.120880 | 8.086s | 0.026785 | -5 |

## 4. Denoise Paired 结论

- `wiener_agc + V5` 相对 raw V5：CER `-0.035533`，RR `0.266667`，耗时 `8.086s`。
- 正样本改善 `9` 条，变差 `8` 条；负样本改善 `8` 条，变差 `0` 条。
- 这说明该困难子集上前端降噪有真实信号，但仍不能直接默认启用：它只在困难子集验证，还需要 full A 和 locked/independent stress 复核，并且要控制额外耗时。

## 5. 决策

- 当前默认提交策略仍保持 `v5_post_block`，不接入全量降噪。
- 下一步应把 `wiener_agc` 作为低 SNR/灰区触发候选，而不是全量默认；触发条件不能在这 120 条困难子集上继续调。
- 若继续推进，必须在 full A 与 locked/independent stress 上复跑 raw V5、条件触发降噪、全量降噪三者，并同步报告 CER、RR、runtime、RTF、显存和失败样本。
