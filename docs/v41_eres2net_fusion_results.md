# XH-202615 V4.1 ERes2NetV2 融合结果

本文档记录阶段 2 的 ERes2NetV2 灰区补评分与离线融合校准结果。结论先行：**V4.1 已完成可复现实验闭环，但当前不建议替换 V4 默认链路。** 它能提供 RR-priority 备选，但没有在 CER 与 RR 上同时显著优于 V4 online。

## 1. 实验输入

基线为 V4 online full A：

| 指标 | V4 online |
| --- | ---: |
| 正样本 CER | `0.390980` |
| 负样本 RR | `0.898734` |
| 正样本误拒 | `295/1364` |
| 负样本误接受 | `48/474` |

V4.1 输入文件：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/pos_v4_online_full_errors.csv` | `1364` | `07DCF9B931A653E2355D641674ABFACB84C5157B9AD456BFE1BC9CF00AD119B0` |
| `outputs/neg_v4_online_full_errors.csv` | `474` | `5F5B21EFB56D0097A3E513A0B733003182687609E24574B7EB5BF7CAB6E3AE7D` |

## 2. 灰区补评分

新增脚本：

```text
src/append_eres2net_scores.py
```

默认触发策略：

```text
0.16 <= speaker_score <= 0.36
```

选择该区间的原因：

- `[0.14, 0.38]` 会触发 `648/1838 = 35.26%`，超过 30% 约束。
- `[0.16, 0.36]` 触发 `532/1838 = 28.94%`，满足成本约束。

补评分结果：

| 指标 | 数值 |
| --- | ---: |
| 总样本 | `1838` |
| 触发样本 | `532` |
| 触发率 | `0.289445` |
| 正样本触发 | `397` |
| 负样本触发 | `135` |
| 成功评分 | `532` |
| 错误数 | `0` |
| 平均 ERes2NetV2 延迟 | `51.67ms/triggered sample` |
| p95 ERes2NetV2 延迟 | `68.321ms/triggered sample` |

输出文件：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/v41_eres2net_enriched.csv` | `1838` | `684EA0266E5FA98C71FBBAB9398E76C0FA9EC60BEBD8FA15146039299FDC8F77` |

新增字段：

- `eres2net_score`
- `score_gap`
- `score_mean`
- `score_min`
- `score_max`
- `eres2net_status`
- `eres2net_latency_ms`

未触发样本在校准时回退到 CAM++ 分数，并用 `eres2net_available=0` 标记；已触发样本使用真实 ERes2NetV2 分数，并用 `eres2net_available=1` 标记。

## 3. 融合校准

校准命令：

```powershell
python -m src.calibrate_decision --combined-csv outputs\v41_eres2net_enriched.csv --feature-set v41_eres2net --profile-name speaker_aware_v41_fused --baseline-name v4_online --summary-output outputs\decision_calibration_v41.csv --oof-output outputs\v41_oof_predictions.csv --pareto-output outputs\v41_pareto_front.csv --diff-output outputs\v41_confusion_diff_vs_v4.csv --config-output configs\speaker_aware_v41_fused.yaml --bootstrap-iters 1000 --max-summary-rows 200
```

输出文件：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/decision_calibration_v41.csv` | `200` | `4551738A741D058C30913BF86FAE1B89FBD49DA6E1442EBD61FD3224CEC8C3CB` |
| `outputs/v41_oof_predictions.csv` | `1838` | `492C09829D2E8C4320ADC1C41ABD47C78352487724E03E866CD919EA4CCEFD2F` |
| `outputs/v41_pareto_front.csv` | `67` | `B13F2C8B5EC8DE940F8DBC15A720E160190505B9D9093C9F8922C1E492F272E8` |
| `outputs/v41_confusion_diff_vs_v4.csv` | `13` | `D0898B99DF1269D5FF3A545A4C3ABA3D4523476BCEF0B7AF33F534473C548354` |
| `configs/speaker_aware_v41_fused.yaml` | - | `F5169BBFC89EEE89926BA9BA506FFEDADF6547FDE0A650E14AAA6A2F501BDC02` |

## 4. 主要结果

### 4.1 保守 CER 候选

推荐 logistic 点：

```yaml
model_type: l2_logistic
policy_mode: rescue_only
threshold: 0.86
```

| 指标 | V4 online | V4.1 logistic |
| --- | ---: | ---: |
| CER | `0.390980` | `0.389929` |
| RR | `0.898734` | `0.898734` |
| 正样本误拒 | `295` | `282` |
| 负样本误接受 | `48` | `48` |
| CER delta vs V4 | - | `-0.001051` |
| RR delta vs V4 | - | `0.000000` |
| bootstrap p-value | - | `0.155` |
| McNemar p-value | - | `0.000244` |

解释：

- 该点没有增加负样本误接受。
- 正样本误拒减少 `13` 条。
- CER 改善幅度较小，bootstrap p-value `0.155`，未达到显著性阈值 `0.05`。
- 因此不能作为替换 V4 默认的充分证据。

### 4.2 RR-priority 候选

最高 objective 的 stump 点：

```yaml
model_type: stump_ensemble
policy_mode: block_only
threshold: 0.16
```

| 指标 | V4 online | V4.1 stump block |
| --- | ---: | ---: |
| CER | `0.390980` | `0.398129` |
| RR | `0.898734` | `0.915612` |
| 正样本误拒 | `295` | `301` |
| 负样本误接受 | `48` | `40` |
| CER delta vs V4 | - | `+0.007149` |
| RR delta vs V4 | - | `+0.016878` |
| bootstrap p-value | - | `1.0` |
| McNemar p-value | - | `0.790527` |

解释：

- 负样本误接受减少 `8` 条，满足“减少 >=5 条”的 RR-priority 方向。
- CER 回退 `0.007149`，仍在 `0.005~0.01` 的可讨论范围内，但正样本误拒增加。
- 统计上不能证明整体二分类显著优于 V4，适合作为隐藏 B 负样本更难时的备选，不适合作为默认。

## 5. 验收判断

| 验收项 | 结果 | 结论 |
| --- | --- | --- |
| ERes2NetV2 触发率 <= 30% | `28.94%` | 通过 |
| 补评分过程不中断主流程 | `532/532` 成功，错误 `0` | 通过 |
| V4.1 CER 不差于 V4 | logistic `0.389929 <= 0.390980` | 通过 |
| V4.1 RR 不差于 V4 | logistic `0.898734 == 0.898734` | 通过 |
| CER 显著优于 V4 | bootstrap p=`0.155` | 不通过 |
| 同时降低误拒和误接受 | logistic 降误拒但不降误接受；stump 降误接受但 CER 回退 | 不通过 |

最终判断：

```text
V4.1 已完成离线融合闭环，但不替换 V4 online 默认候选。
保留 configs/speaker_aware_v41_fused.yaml 作为 ablation 与后续调参输入。
RR-priority 场景可参考 stump_ensemble block_only 0.16，但需要独立配置与在线复核。
```

## 6. 下一步

下一阶段不建议继续只调 speaker 阈值。更合理的方向是进入领域语法纠错：

1. 新增 `configs/domain_entities.yaml`，把动作、设备、数值、单位、场景、媒体、生活查询拆成实体表。
2. 扩展 `src/domain_grammar.py` 或新增轻量纠错模块，做局部实体归一，不做整句 dev 标签最近邻替换。
3. 做四组消融：
   - ASR-only
   - ASR-only + grammar
   - V4 online
   - V4 online + grammar
4. 验收底线：
   - ASR-only + grammar CER 低于 `0.372056`。
   - V4 + grammar RR 不低于 `0.898734`。
   - 纠错不能新增负样本误接受。
