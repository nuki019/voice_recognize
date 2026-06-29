# V13 Numeric Normalization Full-A Regression

本轮只修改 after-decision 文本后处理，不改变 ASR、CAM++、segment evidence、post-block 阈值或拒识决策。

## 改动

- 接入 `time_minute_digits`：`十四点55 -> 十四点五十五`。
- 接入 `wind_speed_digits`：`风速100 -> 风速一百`、`风50 -> 风五十`。
- 不接入 `standalone_digits_1_3`：Full A 虽有净收益，但伤害 6 条正样本，规则过宽。
- 不接入 `action_temperature_digits`：Full A 零伤害但命中明显 ASR 跑偏文本，暂列 research-only。

## Full A 结果

| Profile | CER | RR | Quality 0.4/0.4 | Pos fail rows | Pos false rejects | Neg false accepts | Duration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V5 post-block | 0.396131 | 0.930380 | 0.613700 | 626 | 312 | 33 | 547.0s |
| V12 text postprocess | 0.395606 | 0.930380 | 0.613910 | 625 | 312 | 33 | 542.5s |
| V13 numeric normalization | 0.394449 | 0.930380 | 0.614372 | 621 | 312 | 33 | 505.1s |

V13 相对 V12：

- CER: `-0.001156`
- RR: `+0.000000`
- 决策变化：`0`
- 正样本文本变化：`4`
- 负样本文本变化：`0`

## 真实链路验证

构造 `work/v13_numeric_smoke.jsonl` 覆盖 4 条样本：

| ID | V13 输出 | Label | CER |
| --- | --- | --- | ---: |
| `pos/cmd_322.wav` | `十四点五十五` | `十四点五十五` | 0 |
| `pos/cmd_2110.wav` | `风速五十` | `风速五十` | 0 |
| `pos/cmd_2124.wav` | `风速一百` | `风速一百` | 0 |
| `pos/cmd_2237.wav` | `风速七十` | `风速七十` | 0 |

严格 final JSON smoke 通过：`forbidden_final_field_count=0`。

## 产物

- Summary: `outputs/v13_full_a_regression_summary.json`
- Pos errors: `outputs/v13_full_a_pos_errors.csv`
- Neg errors: `outputs/v13_full_a_neg_errors.csv`
- Pos runtime: `outputs/v13_full_a_pos_runtime.json`
- Neg runtime: `outputs/v13_full_a_neg_runtime.json`
- Replay report: `docs/v13_numeric_normalization_replay_results.md`

## 结论

V13 是低风险 CER-only 优化：它只改已接受文本的数字表达，未改变拒识决策和 RR。当前仍应保留 `v5_post_block` 作为提交 profile 名称，但代码行为已包含 V12/V13 后处理。
