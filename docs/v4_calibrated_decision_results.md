# V4 Calibrated Decision Results

本文档记录阶段 1 校准型二阶拒识器的离线 OOF 结果。V4 当前是 offline replay candidate：已经生成可复现配置，但 `infer.py` 尚未消费该配置，主链路仍必须保留 V2 作为安全回退。

## 1. 输入与约束

输入 CSV：

| Split | File | SHA256 |
| --- | --- | --- |
| Positive | `outputs/pos_v31_segment_evidence_full_errors.csv` | `f385230c37c86a14cfeb92121f1237c0f946c3461ee30a89d657507268e04d54` |
| Negative | `outputs/neg_v31_segment_evidence_full_errors.csv` | `805575c0e8ce11a70cf1199feb9e846f2548d831facb07c7f4a20c3b264ddc6f` |

固定基线：

| Baseline | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| V2 calibrated dynamic | `0.402019` | `0.898734` | `341/1364` | `48/474` |
| V3.1 low segment gate post-hoc | `0.406013` | `0.907173` | `347/1364` | `44/474` |

约束：

- 不重跑 ASR/CAM++。
- 不使用 `label`、`cer`、`ref_chars`、人工修正文本或完整 dev 标签词典作为推理特征。
- 特征标准化、模型训练均在 fold 内完成。
- 5 折 OOF 评估，seed=`202615`。
- 负样本误接受代价 `C_FA=5`，正样本误拒代价 `C_FR=1`。

## 2. 实现

新增脚本：

- `src/calibrate_decision.py`

输出文件：

| File | Rows | SHA256 |
| --- | ---: | --- |
| `outputs/decision_calibration_v4.csv` | `200` | `BE0D48E353D808CBA31302DE189661A73D7B167A26C2AD0F8F54DC4FF0C36776` |
| `outputs/v4_oof_predictions.csv` | `1838` | `C258A6AA2D2C6279A41D17A649F7CB16DAB1534E5DBCDD7750819686B36C397B` |
| `outputs/v4_pareto_front.csv` | `79` | `681C969532327D9019C49413A7F739A3C9A184DAC28E87C40E9E32727D1B6848` |
| `outputs/v4_confusion_diff_vs_v2.csv` | `56` | `F3A878E607F19EFF54518D2C85A1B7E8BAD2DB34289CF1C55E95FBFD7826DE60` |
| `configs/speaker_aware_v4_calibrated.yaml` | - | `68D2711D786A0C672FFD31E25F9D0CB73883D559D72FA7D454F37FE0B8017F1F` |

模型族：

- `l2_logistic`：主模型。
- `segmented_linear`：按 speaker score 低分/灰区/高分分段的低风险 fallback。
- `stump_ensemble`：轻量树模型 challenger。

策略族：

- `replace`：完全由模型概率决定接受/拒识。
- `block_only`：只在 V2 已接受样本中做二次拦截。
- `rescue_only`：保留 V2 接受结果，只救援高概率 V2 拒识样本。
- `refine`：双阈值策略，V2 accepted 用 block threshold，V2 rejected 用 rescue threshold。

## 3. 主要结果

### 3.1 推荐 V4 主模型

推荐点来自 `l2_logistic + rescue_only`：

```yaml
model_type: l2_logistic
policy_mode: rescue_only
accept_threshold: 0.78
```

OOF 指标：

| Metric | V2 | V4 logistic |
| --- | ---: | ---: |
| CER | `0.402019` | `0.392662` |
| RR | `0.898734` | `0.898734` |
| False rejects | `341` | `285` |
| False accepts | `48` | `48` |
| CER delta | - | `-0.009357` |
| RR delta | - | `0.000000` |
| Bootstrap p-value | - | `0.000000` |
| McNemar p-value | - | `0.000000` |

解释：

- V4 logistic 不增加负样本误接受。
- 它将正样本误拒从 `341` 降到 `285`。
- CER 从 `0.402019` 降到 `0.392662`，bootstrap 显著。
- 因为策略是 `rescue_only`，它不会改变 V2 已接受样本，只尝试救回 V2 拒识样本。

新增校准器推理耗时：

| Measurement | Value |
| --- | ---: |
| p50 single-sample `predict_proba` | `0.0075ms` |
| p95 single-sample `predict_proba` | `0.0077ms` |
| max single-sample `predict_proba` | `0.0330ms` |

该耗时只包含校准器数值计算，不包含 ASR/CAM++/特征提取。

### 3.2 Challenger：stump refine

最佳 objective 来自 `stump_ensemble + refine`：

```yaml
model_type: stump_ensemble
policy_mode: refine
threshold: block=0.15;rescue=0.60
```

OOF 指标：

| Metric | V2 | Stump refine |
| --- | ---: | ---: |
| CER | `0.402019` | `0.401177` |
| RR | `0.898734` | `0.913502` |
| False rejects | `341` | `306` |
| False accepts | `48` | `41` |
| CER delta | - | `-0.000841` |
| RR delta | - | `+0.014768` |
| Bootstrap p-value | - | `0.396000` |
| McNemar p-value | - | `0.000000` |

解释：

- 该点显著改善二分类接受/拒识结果，负样本误接受从 `48` 降到 `41`。
- 但 CER 改善很小，bootstrap p-value 未达 `0.05`。
- 因此它更适合作为 RR-priority challenger，不作为第一版 V4 默认。

另一个可关注 challenger：

| Model | Policy | Threshold | CER | RR | False rejects | False accepts | Bootstrap p-value |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `stump_ensemble` | `refine` | `block=0.15;rescue=0.50` | `0.395080` | `0.907173` | `273` | `44` | `0.037000` |

该点同时提升 CER 和 RR，且 CER bootstrap 显著，但模型族不是主模型，后续需要稳定性复核。

## 4. Pareto 结论

Pareto 前沿显示了三类可选策略：

- CER 优先：大量 rescue 会接近 ASR-only，但 RR 明显崩溃，不可作为默认。
- 平衡优先：`l2_logistic rescue_only 0.78` 满足 CER 优于 V2 且 RR 不低于 V2。
- RR 优先：stump/block/refine 策略可以把 RR 推到 `0.91+`，但 CER 会不同程度回退。

当前推荐：

1. 以 `configs/speaker_aware_v4_calibrated.yaml` 作为 V4 offline candidate。
2. 不立即删除或覆盖 V2。
3. 下一步把 V4 logistic rescue-only 接入 `infer.py` 的可选 `decision_policy=calibrated_model`。
4. 接入后必须重跑 full A，确认在线推理链路与 offline replay 一致。

## 5. 运行命令

```powershell
python -m src.calibrate_decision --bootstrap-iters 1000
```

静态检查：

```powershell
python -m compileall src
git diff --check
```

## 6. 验收状态

| Requirement | Status | Evidence |
| --- | --- | --- |
| 5 折 OOF | Pass | `outputs/v4_oof_predictions.csv` has `1838` rows |
| CER 不差于 V2 | Pass | `0.392662 <= 0.402019` |
| RR 不差于 V2 | Pass | `0.898734 >= 0.898734` |
| False accepts 不增加 | Pass | `48 <= 48` |
| 校准器 p95 <= 5ms/sample | Pass | `0.0077ms` |
| CER bootstrap 显著 | Pass | `p=0.000000` |
| McNemar 显著 | Pass | `p=0.000000` |
| 可直接替换默认推理链路 | Pending | `infer.py` 尚未集成 V4 模型策略 |

## 7. 下一步

优先级最高的下一步不是继续调阈值，而是做在线链路集成：

```text
configs/speaker_aware_v4_calibrated.yaml
  -> infer.py optional calibrated_model policy
  -> full A rerun
  -> verify replay/online consistency
  -> decide whether V4 can become default with V2 rollback
```

如果在线 V4 复现 OOF 趋势，再进入 V4.1：只在不确定样本上追加 ERes2NetV2 分数融合。

