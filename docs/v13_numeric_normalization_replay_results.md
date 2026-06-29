# V13 数字文本归一化 Replay

本报告评估 A 集 hard-case 中暴露出的数字表达问题。候选只作用于已接受文本，不参与拒识/放行决策。

## 约束

- 正样本只看 CER，负样本只看 RR。
- `label/cer/ref_chars` 只用于离线 replay，不允许作为推理特征。
- 只接入零正样本伤害、RR 不下降、语义通用的文本归一化。

## 指标汇总

| Dataset | Candidate | Decision | CER | Delta edits | RR | Delta rejects | Pos changed | Helped | Harmed | Neg changed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v12_full_a | `time_minute_digits` | promote | 0.395290 | -3 | 0.930380 | 0 | 1 | 1 | 0 | 0 |
| v12_full_a | `wind_speed_digits` | promote | 0.394870 | -7 | 0.930380 | 0 | 3 | 3 | 0 | 0 |
| v12_full_a | `time_and_wind_digits` | promote | 0.394554 | -10 | 0.930380 | 0 | 4 | 4 | 0 | 0 |
| v12_full_a | `standalone_digits_1_3` | reject_too_broad | 0.392977 | -25 | 0.930380 | 0 | 36 | 14 | 6 | 2 |
| v12_full_a | `action_temperature_digits` | research_only | 0.394659 | -9 | 0.930380 | 0 | 4 | 4 | 0 | 0 |
| stress_20x20 | `time_minute_digits` | promote | 0.696513 | 0 | 0.923333 | 0 | 0 | 0 | 0 | 0 |
| stress_20x20 | `wind_speed_digits` | promote | 0.696513 | 0 | 0.923333 | 0 | 0 | 0 | 0 | 0 |
| stress_20x20 | `time_and_wind_digits` | promote | 0.696513 | 0 | 0.923333 | 0 | 0 | 0 | 0 | 0 |
| stress_20x20 | `standalone_digits_1_3` | reject_too_broad | 0.696837 | 2 | 0.923333 | 0 | 4 | 0 | 2 | 0 |
| stress_20x20 | `action_temperature_digits` | research_only | 0.696513 | 0 | 0.923333 | 0 | 0 | 0 | 0 | 0 |
| stress_ind10x10 | `time_minute_digits` | promote | 0.613394 | 0 | 0.935556 | 0 | 0 | 0 | 0 | 0 |
| stress_ind10x10 | `wind_speed_digits` | promote | 0.613394 | 0 | 0.935556 | 0 | 0 | 0 | 0 | 0 |
| stress_ind10x10 | `time_and_wind_digits` | promote | 0.613394 | 0 | 0.935556 | 0 | 0 | 0 | 0 | 0 |
| stress_ind10x10 | `standalone_digits_1_3` | reject_too_broad | 0.609437 | -13 | 0.935556 | 0 | 11 | 10 | 1 | 0 |
| stress_ind10x10 | `action_temperature_digits` | research_only | 0.613394 | 0 | 0.935556 | 0 | 0 | 0 | 0 | 0 |
| locked_b_synthetic | `time_minute_digits` | promote | 0.741628 | 0 | 0.874444 | 0 | 0 | 0 | 0 | 0 |
| locked_b_synthetic | `wind_speed_digits` | promote | 0.741628 | 0 | 0.874444 | 0 | 0 | 0 | 0 | 1 |
| locked_b_synthetic | `time_and_wind_digits` | promote | 0.741628 | 0 | 0.874444 | 0 | 0 | 0 | 0 | 1 |
| locked_b_synthetic | `standalone_digits_1_3` | reject_too_broad | 0.741784 | 1 | 0.874444 | 0 | 11 | 2 | 3 | 2 |
| locked_b_synthetic | `action_temperature_digits` | research_only | 0.741628 | 0 | 0.874444 | 0 | 0 | 0 | 0 | 0 |

## 处置

- 接入 `time_minute_digits`：Full A 改善 3 edits，stress/locked 无伤害。
- 接入 `wind_speed_digits`：Full A 改善 7 edits，正样本无伤害；locked synthetic 只改变 1 条负样本文本但不改变 RR。
- `standalone_digits_1_3` 不接入：虽然 Full A 净改善 25 edits，但伤害 6 条正样本，规则过宽。
- `action_temperature_digits` 暂不接入：Full A 零伤害但命中包含明显 ASR 跑偏文本，隐藏集泛化风险高，先列为 research-only。

## 代表样本

| Candidate | Split | ID | Baseline | Candidate | Label |
| --- | --- | --- | --- | --- | --- |
| time_minute_digits | pos | pos/cmd_322.wav | 十四点55 | 十四点五十五 | 十四点五十五 |
| wind_speed_digits | pos | pos/cmd_2110.wav | 风50 | 风五十 | 风速五十 |
| wind_speed_digits | pos | pos/cmd_2124.wav | 风速100 | 风速一百 | 风速一百 |
| wind_speed_digits | pos | pos/cmd_2237.wav | 风速70 | 风速七十 | 风速七十 |
| time_and_wind_digits | pos | pos/cmd_322.wav | 十四点55 | 十四点五十五 | 十四点五十五 |
| time_and_wind_digits | pos | pos/cmd_2110.wav | 风50 | 风五十 | 风速五十 |
| time_and_wind_digits | pos | pos/cmd_2124.wav | 风速100 | 风速一百 | 风速一百 |
| time_and_wind_digits | pos | pos/cmd_2237.wav | 风速70 | 风速七十 | 风速七十 |
| standalone_digits_1_3 | pos | pos/cmd_322.wav | 十四点55 | 十四点五十五 | 十四点五十五 |
| standalone_digits_1_3 | pos | pos/cmd_2023.wav | 546元 | 五百四十六元 | 风速自动 |
| standalone_digits_1_3 | pos | pos/cmd_2043.wav | 开始8力显示屏随便 | 开始八力显示屏随便 | 关闭显示屏 |
| standalone_digits_1_3 | pos | pos/cmd_2088.wav | 不是6米7播放音乐谢谢你的爱 | 不是六米七播放音乐谢谢你的爱 | 播放小球听民乐数字歌 |
| standalone_digits_1_3 | pos | pos/cmd_2098.wav | 调到28 | 调到二十八 | 调到二十八度 |
| standalone_digits_1_3 | pos | pos/cmd_2110.wav | 风50 | 风五十 | 风速五十 |
| standalone_digits_1_3 | pos | pos/cmd_2124.wav | 风速100 | 风速一百 | 风速一百 |
| standalone_digits_1_3 | pos | pos/cmd_2165.wav | 75只有13 | 七十五只有十三 | 产妇适合吃哪些食物 |
| standalone_digits_1_3 | pos | pos/cmd_2180.wav | 一2开启最新节电视 | 一二开启最新节电视 | 开启智清洁 |
| standalone_digits_1_3 | pos | pos/cmd_2222.wav | 价格26岁 | 价格二十六岁 | 开到二十六度 |
| standalone_digits_1_3 | pos | pos/cmd_2224.wav | 不女方开口要15 | 不女方开口要十五 | 混乱博物馆我想听 |
| standalone_digits_1_3 | pos | pos/cmd_2237.wav | 风速70 | 风速七十 | 风速七十 |
