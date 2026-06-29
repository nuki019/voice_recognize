# V15 前端降噪压力集消融结果

## 结论

- 本次只验证 `wiener_agc` 离线前端降噪，不修改默认提交链路。
- 降噪在该固定困难子集上降低了正样本 CER，且没有降低 RR。
- 该结果仅支持继续做条件触发验证，不支持全量默认开启降噪。

## 数据与命令

- 正样本压力集：`work\grayzone_acoustic_candidates\pos.jsonl`，90 条。
- 负样本压力集：`work\grayzone_acoustic_candidates\neg.jsonl`，30 条。
- 推理链路：现有 `v5_post_block`，`enhancer_backend=none`，未接入新模型。
- 降噪方式：`wiener_agc`，仅处理待识别命令音频，唤醒音频保持原始拷贝。

## 信号侧变化

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| cmd mean RMS | 0.037082 | 0.020521 | -0.016561 |
| cmd mean SNR | 14.639583 | 16.312913 | 1.673330 |
| cmd speech ratio | 0.292482 | 0.354340 | 0.061858 |

## CER/RR 对比

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 CER | 0.949239 | 0.913706 | -0.035533 |
| 正样本 edits/ref | 561/591 | 540/591 | -21 |
| 负样本 RR | 0.000000 | 0.266667 | 0.266667 |
| 负样本拒识数 | 0/30 | 8/30 | 8 |

## 逐样本变化

| 类别 | 数量 |
| --- | ---: |
| 正样本改善 | 9 |
| 正样本变差 | 8 |
| 正样本不变 | 73 |
| 负样本改善 | 8 |
| 负样本变差 | 0 |
| 负样本不变 | 22 |
| 输出文本或决策发生变化的样本 | 37 |

## Runtime 对比

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| duration_s | 41.568 | 49.654 | 8.086 |
| rtf | 0.137699 | 0.164484 | 0.026785 |
| average_latency_s | 0.346402 | 0.413784 | 0.067382 |
| asr_calls | 85 | 80 | -5 |
| asr_skipped | 35 | 40 | 5 |
| segment_evidence_calls | 120 | 120 | 0 |
| cuda_peak_allocated_mb | 994.099 | 994.104 | 0.005 |

## 典型变化样本

| id | split | change_type | raw | wiener_agc | delta_edits |
| --- | --- | --- | --- | --- | ---: |
| `pos/cmd_224.wav` | pos | pos_improved |  | 我的羊绒大衣要用什么清洗模式 | -14 |
| `pos/cmd_2285.wav` | pos | pos_improved |  | 给我放九零八零乐团 | -9 |
| `pos/cmd_171.wav` | pos | pos_regressed | baB官法最新的装器叫什么 |  | 7 |
| `pos/cmd_2103.wav` | pos | pos_improved |  | 播放胖哥电影说 | -7 |
| `pos/cmd_189.wav` | pos | pos_regressed | 灯光烟机 |  | 4 |
| `pos/cmd_2151.wav` | pos | pos_improved | 也弱化了三星的优势 |  | -4 |
| `pos/cmd_2203.wav` | pos | pos_regressed | 讲一个文明的故事吧也 | 就个文明的故事呢也没有 | 3 |
| `pos/cmd_109.wav` | pos | pos_improved | 干衣机 | 干衣机开门 | -2 |
| `pos/cmd_2052.wav` | pos | pos_improved |  | 温度调到27谢谢温 | -2 |
| `pos/cmd_2085.wav` | pos | pos_regressed | 被风速才了最小峰被兄弟 | 素材料对小峰被兄弟 | 2 |
| `pos/cmd_100.wav` | pos | pos_regressed | 打开洗烘套装 | 干洗烘套装门 | 1 |
| `pos/cmd_2072.wav` | pos | pos_improved | 子弹有没有天呀 | 子弹也有天呀 | -1 |
| `pos/cmd_2086.wav` | pos | pos_improved | 中的会者会有新地 | 中的会者到新地 | -1 |
| `pos/cmd_2166.wav` | pos | pos_regressed | 开启防止车站不 |  | 1 |
| `pos/cmd_2206.wav` | pos | pos_improved | 歌吧今年里 | 歌吧今年 | -1 |
| `pos/cmd_2210.wav` | pos | pos_regressed | 违犯武汉罪要机格 | 非犯主犯罪机格量 | 1 |
| `pos/cmd_2258.wav` | pos | pos_regressed | 关闭啊无自行控制 |  | 1 |
| `pos/cmd_146.wav` | pos | pos_unchanged | 是 |  | 0 |
| `pos/cmd_152.wav` | pos | pos_unchanged | 灯调到了前厅 | 灯调到往前吹 | 0 |
| `pos/cmd_2004.wav` | pos | pos_unchanged | 关掉指控的证明 | 关掉自控了证明 | 0 |

## 判定

- 自动判定：`needs_full_a_validation`。
- 原因：当前结果只证明困难子集上存在正向信号，仍必须经过 full A、locked/independent stress 和效率门禁；未通过前不得接入默认提交链路。
- 当前耗时变化：`8.086s`；后续若做条件触发，必须同时报告 CER、RR、耗时、RTF 和显存。
- 下一步：不全量接入降噪；只保留脚本与报告，作为后续灰区/低 SNR 条件触发的候选实验基础。

## 生成文件

- `outputs/grayzone_acoustic_wiener_agc_ablation_summary.json`
- `outputs/grayzone_acoustic_wiener_agc_ablation_changes.csv`
- `docs/a_set_grayzone_acoustic_wiener_agc_ablation.md`
- `outputs/grayzone_*_errors_metric_failures.csv`：四组 CER/RR 失败样本明细。
