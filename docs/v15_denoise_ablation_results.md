# V15 前端降噪压力集消融结果

## 结论

- 本次只验证 `wiener_agc` 离线前端降噪，不修改默认提交链路。
- 在固定灰区压力集上，降噪提升了负样本拒识，但正样本 CER 变差，因此不得提升为默认策略。
- 该结果支持后续只在更严格的灰区/低 SNR 分流中继续小规模验证，不建议全量开启降噪。

## 数据与命令

- 正样本压力集：`work\grayzone_pressure\pos.jsonl`，211 条。
- 负样本压力集：`work\grayzone_pressure\neg.jsonl`，49 条。
- 推理链路：现有 `v5_post_block`，`enhancer_backend=none`，未接入新模型。
- 降噪方式：`wiener_agc`，仅处理待识别命令音频，唤醒音频保持原始拷贝。

## 信号侧变化

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| cmd mean RMS | 0.034164 | 0.019804 | -0.014360 |
| cmd mean SNR | 16.556300 | 18.230581 | 1.674281 |
| cmd speech ratio | 0.333599 | 0.389584 | 0.055985 |

## CER/RR 对比

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 CER | 0.956307 | 0.966173 | 0.009866 |
| 正样本 edits/ref | 1357/1419 | 1371/1419 | 14 |
| 负样本 RR | 0.469388 | 0.612245 | 0.142857 |
| 负样本拒识数 | 23/49 | 30/49 | 7 |

## 逐样本变化

| 类别 | 数量 |
| --- | ---: |
| 正样本改善 | 8 |
| 正样本变差 | 11 |
| 正样本不变 | 192 |
| 负样本改善 | 9 |
| 负样本变差 | 2 |
| 负样本不变 | 38 |
| 输出文本或决策发生变化的样本 | 32 |

## Runtime 对比

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| duration_s | 73.417 | 76.680 | 3.263 |
| rtf | 0.104563 | 0.109210 | 0.004647 |
| average_latency_s | 0.282374 | 0.294923 | 0.012549 |
| asr_calls | 129 | 117 | -12 |
| asr_skipped | 131 | 143 | 12 |
| segment_evidence_calls | 260 | 260 | 0 |
| cuda_peak_allocated_mb | 996.612 | 996.610 | -0.002 |

## 典型变化样本

| id | split | change_type | raw | wiener_agc | delta_edits |
| --- | --- | --- | --- | --- | ---: |
| `pos/cmd_33.wav` | pos | pos_regressed | 这一年我从直播小白到第一次扛相机去工地拍 |  | 20 |
| `pos/cmd_2285.wav` | pos | pos_improved |  | 给我放九零八零乐团 | -9 |
| `pos/cmd_2352.wav` | pos | pos_improved |  | 吃什么有利于脂肪肝 | -9 |
| `pos/cmd_2847.wav` | pos | pos_regressed | 更年期不适合吃什么 |  | 9 |
| `pos/cmd_2988.wav` | pos | pos_improved |  | 吃什么适合慢性疲劳 | -9 |
| `pos/cmd_2103.wav` | pos | pos_improved |  | 播放胖哥电影说 | -7 |
| `pos/cmd_2404.wav` | pos | pos_regressed | 开到二十三度 |  | 6 |
| `pos/cmd_2509.wav` | pos | pos_regressed | 开到二十八度 |  | 6 |
| `pos/cmd_286.wav` | pos | pos_regressed | 预约下午四点 |  | 6 |
| `pos/cmd_18.wav` | pos | pos_regressed | 关闭灯光 |  | 4 |
| `pos/cmd_2037.wav` | pos | pos_improved |  | 风速二十 | -4 |
| `pos/cmd_2680.wav` | pos | pos_improved |  | 现场播放大红妈妈的 | -4 |
| `pos/cmd_2683.wav` | pos | pos_improved |  | 降低温度 | -4 |
| `pos/cmd_2335.wav` | pos | pos_regressed |  | 应该决定什么可以自己一路打算在 | 3 |
| `pos/cmd_2522.wav` | pos | pos_regressed |  | 的老路是三1拆可以 | 3 |
| `pos/cmd_51.wav` | pos | pos_regressed | 你好co吗我要红羊毛我要洗衬衫你好锋衣 | 你耳喝吗我要红羊毛我要洗衬衫我要冲锋衣 | 3 |
| `pos/cmd_2052.wav` | pos | pos_improved |  | 温度调到27谢谢温 | -2 |
| `pos/cmd_2450.wav` | pos | pos_regressed |  | 我想听泡沫邓紫棋唱 | 1 |
| `pos/cmd_64.wav` | pos | pos_regressed | 取消勃朗烤箱 | 取消勃朗烤项 | 1 |
| `neg/cmd_1003.wav` | neg | neg_unchanged | 简的什么所有的物料画面价格比大 | 是么所有的物料画面价格比 |  |

## 判定

- 自动判定：`do_not_promote_to_default`。
- 原因：压力集上正样本 CER 由 raw 变差，说明当前前端降噪在救负样本的同时破坏了部分命令语音的可识别性。
- 下一步：不全量接入降噪；只保留脚本与报告，作为后续灰区低 SNR 条件触发的候选实验基础。

## 生成文件

- `outputs/v15_denoise_ablation_summary.json`
- `outputs/v15_denoise_ablation_changes.csv`
- `docs/v15_denoise_ablation_results.md`
- `outputs/grayzone_*_errors_metric_failures.csv`：四组 CER/RR 失败样本明细。
