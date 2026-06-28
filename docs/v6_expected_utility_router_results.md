# XH-202615 V6 Expected-Utility Router 初版结果

本文档记录 `docs/future_version_roadmap.md` 中 V6 方向的第一轮离线实现与验证。结论先行：**V6 router 初版只能作为研究产物保留，不能替换当前 `v5_post_block` 默认提交 profile。** 它在 locked-B stress 上能进一步降低负样本误接受，但对正样本 CER 的伤害明显，触发硬停止条件。

## 1. 边界

- 不修改 `run_final.ps1`。
- 不修改 V5 post-block 阈值。
- 不接入默认提交 profile。
- 只读取已有 error CSV 做离线 replay。
- 特征排除 `label`、`cer`、`ref_chars`、人工修正文本和完整 dev 标签词典接受信号。

新增文件：

- `src/post_asr_router.py`
- `src/train_post_asr_router.py`
- `configs/speaker_aware_v6_router.yaml`

实验矩阵已追加：

- `v6_router_oof_full_a`
- `v6_router_constrained_oof_full_a`

`configs/speaker_aware_v6_router.yaml` 标记为 `offline_research_not_default`，`default_recommended: false`。

## 2. 方法

V6 初版只作用于已 accepted 样本，学习在 post-ASR 阶段选择：

```text
keep: 保留当前 content
reject: 清空 content
```

训练目标按比赛损失近似构造：

- 正样本：比较保留文本的 CER 损失和清空后的删除损失。
- 负样本：保留非空文本计为误接受，清空计为正确拒识。
- 模型：L2 logistic regression。
- 训练/标准化：5 折 OOF 时在 fold 内完成。

使用特征均为推理时可得，包括 speaker score、calibrated score、domain grammar score、音频质量、segment evidence 和文本长度/唯一字符比例。

## 3. 命令

Full-A OOF：

```powershell
python -m src.train_post_asr_router --mode oof --train-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --train-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --pos-output outputs\v6_router_oof_full_a_pos_errors.csv --neg-output outputs\v6_router_oof_full_a_neg_errors.csv --summary-output outputs\v6_router_oof_full_a_summary.json --config-output configs\speaker_aware_v6_router.yaml --folds 5 --seed 202615 --l2 1.0
```

Locked-B stress eval：

```powershell
python -m src.train_post_asr_router --mode eval --train-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --train-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --eval-pos-csv outputs\stress_eval_pos_locked_b_v42_errors.csv --eval-neg-csv outputs\stress_eval_neg_locked_b_v42_errors.csv --pos-output outputs\v6_router_locked_b_pos_errors.csv --neg-output outputs\v6_router_locked_b_neg_errors.csv --summary-output outputs\v6_router_locked_b_summary.json --config-output configs\speaker_aware_v6_router.yaml --seed 202615 --l2 1.0
```

Significance vs V5：

```powershell
python -m src.paired_significance --baseline-pos-csv outputs\pos_v5_post_block_online_full_errors.csv --baseline-neg-csv outputs\neg_v5_post_block_online_full_errors.csv --candidate-pos-csv outputs\v6_router_oof_full_a_pos_errors.csv --candidate-neg-csv outputs\v6_router_oof_full_a_neg_errors.csv --output outputs\paired_significance_v6_oof_vs_v5_full_a.json --bootstrap-iters 1000 --seed 202615

python -m src.paired_significance --baseline-pos-csv outputs\stress_eval_pos_locked_b_v5_post_block_errors.csv --baseline-neg-csv outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv --candidate-pos-csv outputs\v6_router_locked_b_pos_errors.csv --candidate-neg-csv outputs\v6_router_locked_b_neg_errors.csv --output outputs\paired_significance_v6_vs_v5_locked_b.json --bootstrap-iters 1000 --seed 202615
```

保守阈值版本：

```powershell
python -m src.train_post_asr_router --mode oof --train-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --train-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --pos-output outputs\v6_router_constrained_oof_full_a_pos_errors.csv --neg-output outputs\v6_router_constrained_oof_full_a_neg_errors.csv --summary-output outputs\v6_router_constrained_oof_full_a_summary.json --config-output configs\speaker_aware_v6_router.yaml --folds 5 --seed 202615 --l2 1.0 --max-train-cer 0.396131 --min-train-rr 0.930380 --constraint-fallback no_op

python -m src.train_post_asr_router --mode eval --train-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --train-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --eval-pos-csv outputs\stress_eval_pos_locked_b_v42_errors.csv --eval-neg-csv outputs\stress_eval_neg_locked_b_v42_errors.csv --pos-output outputs\v6_router_constrained_locked_b_pos_errors.csv --neg-output outputs\v6_router_constrained_locked_b_neg_errors.csv --summary-output outputs\v6_router_constrained_locked_b_summary.json --config-output configs\speaker_aware_v6_router.yaml --seed 202615 --l2 1.0 --max-train-cer 0.396131 --min-train-rr 0.930380 --constraint-fallback no_op
```

## 4. 指标

### Full-A OOF

| Profile | CER | RR | False rejects | False accepts | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| V4.2 baseline | `0.389403` | `0.898734` | `295` | `48` | 训练输入基线 |
| V5 post-block | `0.396131` | `0.930380` | `312` | `33` | 当前默认 |
| V6 router OOF | `0.423150` | `0.926160` | `366` | `35` | 不达标 |
| V6 constrained OOF | `0.398024` | `0.902954` | `317` | `46` | CER 受控但 RR 明显差于 V5 |

V6 vs V5 full-A：

- CER delta: `+0.027019`
- CER bootstrap p(candidate better): `1.000000`
- RR delta: `-0.004219`
- RR McNemar p: `0.803619`

V6 constrained vs V5 full-A：

- CER delta: `+0.001892`
- CER bootstrap p(candidate better): `0.632000`
- RR delta: `-0.027426`
- RR McNemar p: `0.000977`

### Locked-B Stress

| Profile | CER | RR | False rejects | False accepts | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| V4.2 baseline | `0.799531` | `0.795556` | `409` | `184` | eval 输入基线 |
| V5 post-block | `0.741628` | `0.874444` | `466` | `113` | 当前默认 |
| V6 router | `0.792332` | `0.908889` | `472` | `82` | RR 提升但 CER 明显差于 V5 |
| V6 constrained | `0.799531` | `0.795556` | `409` | `184` | 约束下退回近似 no-op/V4.2，全面差于 V5 |

V6 vs V5 locked-B：

- CER delta: `+0.050704`
- CER bootstrap p(candidate better): `1.000000`
- RR delta: `+0.034444`
- RR McNemar p: `0.002152`

V6 constrained vs V5 locked-B：

- CER delta: `+0.057903`
- CER bootstrap p(candidate better): `1.000000`
- RR delta: `-0.078889`
- RR McNemar p: `8.470329e-22`

## 5. 判断

V6 初版触发硬停止条件：

- Full-A CER `0.423150` 差于 V2 `0.402019`。
- Full-A RR `0.926160` 低于 V5 `0.930380`。
- Locked-B CER `0.792332` 明显差于 V5 `0.741628`。
- 与 V5 的 CER paired bootstrap 不支持候选更优。
- 保守阈值版虽然把 Full-A CER 拉回到 `0.398024`，但 RR 显著低于 V5；在 locked-B 上退回到近似 V4.2 no-op，质量全面差于 V5。

因此：

```text
default_recommended: false
run_final.ps1: unchanged
V5 post-block: keep default
```

## 6. 后续修正方向

若继续 V6，应先解决正样本误伤，而不是追求更高 RR：

1. 把 threshold 选择目标从单纯 quality score 改成带硬约束：Full-A CER 不差于 V5 或至少不差于 V2。
2. 对正样本 reject 损失增加保护权重，避免过度清空长文本。
3. 只在 V5 post-block 的灰区附近训练 router，而不是覆盖所有 accepted 样本。
4. 引入 slot completeness 特征，降低对 `text_len` 的粗糙依赖。
5. 必须继续用独立 locked-B manifest 和 paired significance 与 V5 对比。
