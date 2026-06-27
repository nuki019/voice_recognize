# XH-202615 V5 Post-ASR Block 离线搜索结果

本文档记录 V5 下一步 post-ASR 二次拦截的实现、搜索结果、离线 replay 指标和是否进入默认链路的判断。结论先行：**`text_len>=11 AND segment_mean_score<=0.28` 是当前最强的 B-oriented V5 post-block 候选，能显著提升 A 集 RR 与 20x20 stress RR，同时 A 集 CER 仍优于 V2；但该规则来自 full A / 20x20 stress 离线搜索，必须锁死阈值并在未参与搜索的独立 stress manifest 上与 V2 / V4.2 同集复核，才能作为最终默认 profile。**

## 1. 实现内容

新增模块：

```text
src/search_post_asr_block.py
src/apply_post_asr_block.py
src/post_asr_block.py
```

`infer.py` 新增可选参数：

```powershell
--post-asr-block-rule "text_len>=11 AND segment_mean_score<=0.28"
```

行为约束：

- 只在 `final.rejected=False` 且 `content` 非空后触发。
- 只允许把 accepted 改为 rejected，不允许救援 rejected。
- 不使用 `label`、`cer`、`ref_chars`、完整 dev 标签词典或人工修正文本作为规则特征。
- 当前推荐规则依赖 `segment_mean_score`，因此在线使用时必须开启 `--segment-evidence true`。

## 2. 搜索命令

```powershell
python -m src.search_post_asr_block --a-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --a-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --stress-pos-csv outputs\stress_eval_pos_20x20_v42_errors.csv --stress-neg-csv outputs\stress_eval_neg_20x20_v42_errors.csv --output outputs\post_asr_block_search_v42_features.csv --top-k 200 --max-a-cer 0.402019 --min-a-rr 0.898734 --max-stress-cer-increase 0.025 --max-atoms 2 --pair-pool 160
```

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/post_asr_block_search_v42_features.csv` | `200` | `599E362C8587AF9298CFAD34A23422971AC40936A5A543BAD3687A15EECAAEEE` |

搜索约束：

- A 集 CER 必须 `<=0.402019`。
- A 集 RR 必须 `>=0.898734`。
- stress CER 增幅不得超过 `0.025`。
- 规则最多 2 个原子条件。

## 3. 候选规则

| Rule | A CER | A RR | Stress CER | Stress RR | 判断 |
| --- | ---: | ---: | ---: | ---: | --- |
| `raw_text_len>=11 AND segment_mean_score<=0.279773` | `0.398129` | `0.930380` | `0.705434` | `0.925556` | 搜索最高分 |
| `text_len>=11 AND segment_mean_score<=0.28` | `0.396131` | `0.930380` | `0.696513` | `0.923333` | 推荐候选，阈值更稳定、CER 更低 |
| `calibrated_model_score<=0.28 AND segment_mean_score<=0.28` | `0.401072` | `0.913502` | `0.740308` | `0.933333` | stress RR 更高，但 A 集收益较弱 |

推荐使用第二条作为 V5 post-block 候选：

```text
text_len>=11 AND segment_mean_score<=0.28
```

后续所有独立验证必须固定该规则，不再调 `text_len` 或 `segment_mean_score` 阈值。

理由：

- 特征简单，均为推理时可得。
- A 集 CER 比最高分规则更低。
- A 集 RR 与最高分规则相同。
- stress CER 最低，说明它不只是通过清空文本换 RR。

## 4. 推荐规则应用命令

```powershell
python -m src.apply_post_asr_block --input-csv outputs\pos_v4_grammar_online_full_errors.csv --output-csv outputs\pos_v42_post_block_textlen_segmean_errors.csv --rule "text_len>=11 AND segment_mean_score<=0.28"
python -m src.apply_post_asr_block --input-csv outputs\neg_v4_grammar_online_full_errors.csv --output-csv outputs\neg_v42_post_block_textlen_segmean_errors.csv --rule "text_len>=11 AND segment_mean_score<=0.28"
python -m src.apply_post_asr_block --input-csv outputs\stress_eval_pos_20x20_v42_errors.csv --output-csv outputs\stress_eval_pos_20x20_post_block_textlen_segmean_errors.csv --rule "text_len>=11 AND segment_mean_score<=0.28"
python -m src.apply_post_asr_block --input-csv outputs\stress_eval_neg_20x20_v42_errors.csv --output-csv outputs\stress_eval_neg_20x20_post_block_textlen_segmean_errors.csv --rule "text_len>=11 AND segment_mean_score<=0.28"
```

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/pos_v42_post_block_textlen_segmean_errors.csv` | `1364` | `566B43EDE7B35C9CBE9F8782FDE107E02F40BA286805F6B9E09784951D3B07AF` |
| `outputs/neg_v42_post_block_textlen_segmean_errors.csv` | `474` | `93A4C135C15ACB54DF8DD82802435AD9EB1E2F8488888A98E7E311CAD3AE0A5D` |
| `outputs/stress_eval_pos_20x20_post_block_textlen_segmean_errors.csv` | `900` | `5BEC568E94552758B4D9359EAB8D319E7AF1FE2A81745D88693845638899AF49` |
| `outputs/stress_eval_neg_20x20_post_block_textlen_segmean_errors.csv` | `900` | `23EC98859DBB82CC455ECCE5BB0D007C3E8456B65CB1A9FDA241964BC60DDACB` |
| `outputs/stress_eval_metrics_20x20_post_block_textlen_segmean.csv` | `162` | `DB7C0EDBED58407CE0F9149074F6BE82074876C6095C8A55242834B4EC69B64F` |

## 5. Full A 指标

| Profile | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| V2 safe baseline | `0.402019` | `0.898734` | `341` | `48` |
| V4.2 baseline | `0.389403` | `0.898734` | `295` | `48` |
| V5 post-block candidate | `0.396131` | `0.930380` | `312` | `33` |

变化：

- 相比 V4.2：CER 增加 `0.006728`，但仍优于 V2；RR 增加 `0.031646`，false accepts 从 `48` 降到 `33`。
- 相比 V3.1 RR-stable：RR 从 `0.907173` 提升到 `0.930380`，同时 CER 从 `0.406013` 改善到 `0.396131`。

## 6. 20x20 Stress 指标

| Profile | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| V4.2 baseline | `0.749067` | `0.857778` | `367` | `128` |
| soft default | `0.746959` | `0.861111` | `365` | `125` |
| soft strict | `0.764964` | `0.861111` | `373` | `125` |
| V5 post-block candidate | `0.696513` | `0.923333` | `420` | `69` |

关键切片：

| Slice | V4.2 CER/RR | Post-block CER/RR |
| --- | ---: | ---: |
| overall | `0.749067 / 0.857778` | `0.696513 / 0.923333` |
| `0dB` all modes | `0.743066 / 0.866667` | `0.695377 / 0.933333` |
| `50%` overlap all modes | `0.759935 / 0.822222` | `0.717762 / 0.916667` |
| `speech` all SNR/overlap | `1.169343 / 0.806667` | `1.011679 / 0.946667` |

说明：post-block 会增加 stress 正样本 false rejects，但不少被阻断的长文本本身是严重跑偏输出，清空后反而降低总 CER。

## 7. 在线运行方式

在 V4.2 命令基础上增加：

```powershell
--post-asr-block-rule "text_len>=11 AND segment_mean_score<=0.28"
```

并保留：

```powershell
--segment-evidence true
--audio-quality-features true
--domain-grammar-correction true
```

推荐配置记录在：

```text
configs/speaker_aware_v5_post_block.yaml
```

## 8. 在线一致性验证

在 V4.2 full A 命令基础上增加 `--post-asr-block-rule "text_len>=11 AND segment_mean_score<=0.28"` 后重跑 full A，在线结果与离线 apply 指标一致。

| Split | Rows | Metric | Value | Trigger |
| --- | ---: | --- | ---: | ---: |
| Positive full A | `1364` | CER `0.396131` | `3768/9512` edits | `17` blocks |
| Negative full A | `474` | RR `0.930380` | `33` false accepts | `15` blocks |

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/pos_v5_post_block_online_full_errors.csv` | `1364` | `B8E5B8288882F8CF3C66126DC350F0368E4868C4F8C27A5983F8F3193C51AAF0` |
| `outputs/neg_v5_post_block_online_full_errors.csv` | `474` | `D10445BF7AA46350C862828AD6E3A14DFD124F262A8D9075DF0F615B89C7D2EC` |
| `outputs/pos_v5_post_block_online_full_runtime.json` | - | `F49085049C55242C2F1F1538BC4868DF41C66E5DF7822E4A6CF296BD8E3A55D9` |
| `outputs/neg_v5_post_block_online_full_runtime.json` | - | `3DA6EA93F5B17F27C869972C92559C10C77A7DD60750D1E8AFF9A76BB378A88B` |

资源：

| Split | Duration | RTF | ASR calls/skipped | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: |
| Positive full A | `389.810s` | `0.1114` | `1226/138` | `1000.207 MB` |
| Negative full A | `116.145s` | `0.0635` | `181/293` | `997.050 MB` |

## 9. 风险判断

- 该规则由 full A 与 20x20 stress 离线搜索得到，20x20 分组稳定性不能视为独立泛化验证。
- 它偏向拦截长文本低 segment evidence 的 accepted 样本；若隐藏集命令天然更长，可能误伤。
- full A 上 V5 vs V4.2 的 RR McNemar p=`0.000061`，但 CER bootstrap p=`0.980`，说明 RR 改善显著，CER 不显著优于 V4.2。
- 默认配置仍应保留 V2；V4.2 保留为 A-like 临时榜候选；V5 post-block 是 B-oriented 主候选但尚需锁定验证和效率对比。

## 10. 下一步

1. 锁死规则，不再调阈值。
2. 使用 `src.build_stress_eval_set --exclude-source-manifest outputs\stress_eval_manifest_20x20.csv` 生成未参与搜索的独立 stress manifest，尽量排除搜索用 target 和 speech interferer 源样本。
3. 同 manifest 跑 V2 / V4.2 / V5，全部开启 `--runtime-report`。
4. 补 V5 vs V4.2、V5 vs V2 的 paired bootstrap / McNemar。
5. 计算 CER/RR/耗时/显存/ASR 调用数/segment evidence 调用数综合决策表。
6. 若 V5 在独立 stress 和 full A 都成立，再设为最终 B-oriented 默认候选；否则回退 V4.2 或 V4.1 RR-priority。

## 11. 20x20 分组稳定性检验

新增脚本：

```text
src/evaluate_post_block_stability.py
```

运行命令：

```powershell
python -m src.evaluate_post_block_stability --manifest outputs\stress_eval_manifest_20x20.csv --baseline-pos-csv outputs\stress_eval_pos_20x20_v42_errors.csv --baseline-neg-csv outputs\stress_eval_neg_20x20_v42_errors.csv --candidate-pos-csv outputs\stress_eval_pos_20x20_post_block_textlen_segmean_errors.csv --candidate-neg-csv outputs\stress_eval_neg_20x20_post_block_textlen_segmean_errors.csv --output outputs\post_block_stability_20x20.csv
```

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/post_block_stability_20x20.csv` | `182` | `370002B4A7B9CA13904B90542DB5287084812D8809B8243E9467A44F1B7EB674` |

稳定性摘要：

| 分组集合 | 正样本 CER 不劣 | 负样本 RR 不劣 |
| --- | ---: | ---: |
| `noise_mode + snr_db + overlap_pct + target_index` | `31/31` | `31/31` |

关键分组：

| Group | Positive CER V4.2 -> post-block | Negative RR V4.2 -> post-block |
| --- | ---: | ---: |
| overall | `0.749067 -> 0.696513` | `0.857778 -> 0.923333` |
| speech | `1.169343 -> 1.011679` | `0.806667 -> 0.946667` |
| steady | `0.489051 -> 0.489051` | `0.860000 -> 0.896667` |
| white | `0.588808 -> 0.588808` | `0.906667 -> 0.926667` |
| `0dB` | `0.743066 -> 0.695377` | `0.866667 -> 0.933333` |
| `50% overlap` | `0.759935 -> 0.717762` | `0.822222 -> 0.916667` |

按 `target_index` 的最弱结果仍未出现退化：

- 正样本：20 个目标源样本中 `20/20` CER 不劣。
- 负样本：20 个目标源样本中 `20/20` RR 不劣，其中若干目标本来已是 `RR=1.0`，post-block 保持不变。

判断：在已构造的 20x20 stress manifest 内，post-block 收益不是由单一噪声类型、单一 SNR、单一重叠率或个别源样本驱动；但它仍然是在参与搜索的同一 manifest 上验证，下一步需要独立 stress manifest 或隐藏集风格未参与搜索的数据复核。

## 12. 独立 stress 预检

已生成 `ind10x10` stress precheck：

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_ind10x10 --pos-output-jsonl outputs\stress_eval_pos_ind10x10.jsonl --neg-output-jsonl outputs\stress_eval_neg_ind10x10.jsonl --manifest-output outputs\stress_eval_manifest_ind10x10.csv --max-pos-targets 10 --max-neg-targets 10 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202616
```

该预检与搜索用 `20x20` 的目标源样本重叠 `1/20`，可作为风险信号，但不是最终锁定验证，因为还缺 V2 同 manifest 和完整效率对比。

| Profile | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| V4.2 baseline | `0.589041` | `0.900000` | `175` | `45` |
| V5 post-block | `0.613394` | `0.935556` | `217` | `29` |

显著性：

| Comparison | CER bootstrap p | RR McNemar p | 判断 |
| --- | ---: | ---: | --- |
| V5 vs V4.2 full A | `0.980` | `0.000061` | RR 显著提升，CER 不显著优于 V4.2 |
| V5 vs V4.2 ind10x10 | `0.948` | `0.000031` | RR 显著提升，CER 退化 |

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_ind10x10.csv` | `900` | `E33073AE161B968A99EC9E47B087A93D73BF5A013CD021E9AC32099824B0C702` |
| `outputs/stress_eval_pos_ind10x10.jsonl` | `450` | `626E6796B3945E7A8632600F679CEEA9B4DBCA99DEF39AC1EF5628A7A56464D6` |
| `outputs/stress_eval_neg_ind10x10.jsonl` | `450` | `CEDBEEC7640DC5DF52724E28106482B88470F8911A7DA2928009AD6203D69C99` |
| `outputs/stress_eval_metrics_ind10x10_v42.csv` | `162` | `7921E68DEF763990CBDA3D67336D96D393D1E4F40AFF8F7261EFC8A46E565D01` |
| `outputs/stress_eval_metrics_ind10x10_post_block_textlen_segmean.csv` | `162` | `8409315B7F8BAB5D3C6463D68D0DFF24698E38C5758AFC66FB0D45ADE84834EF` |
| `outputs/post_block_stability_ind10x10.csv` | `142` | `E91628118F4A665B4F859EF8592E86ADD51EE13060CFAE407F7B4173D6C61E21` |
| `outputs/paired_significance_v5_vs_v42_full_a.json` | - | `A1DC2A4D507B40BD94FE1A3786B046E9EADEB54120E4A5DD154CAEBC02F0D1DC` |
| `outputs/paired_significance_v5_vs_v42_ind10x10.json` | - | `9AC48B32B7AB6CE2E91BAB649AC06C76AC9476F657C6A8CC2AFD82DE0655337C` |

判断：V5 post-block 的核心价值是显著减少 false accept，而不是改善所有正样本 CER。最终是否设为默认，应以 `0.4*(1-CER)+0.4*RR` 加效率占比的综合表决策。
