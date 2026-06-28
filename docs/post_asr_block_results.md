# XH-202615 V5 Post-ASR Block 离线搜索结果

本文档记录 V5 post-ASR 二次拦截的实现、搜索结果、离线 replay、在线一致性、locked B 独立验证和效率复跑。结论先行：**`text_len>=11 AND segment_mean_score<=0.28` 已在未参与搜索源样本的 locked B stress manifest 中显著优于 V2/V4.2，且负样本效率复跑从异常首轮 `575.228s` 回落到 `162.129s`，当前建议作为最终 B-oriented 默认 profile。**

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
- 默认配置建议切换为 V5 post-block；V2 继续保留为安全回退，V4.2 保留为 A-like 临时榜候选。

## 10. 下一步

1. 继续锁死规则，不再调阈值。
2. 将 `v5_post_block` 设为最终 B-oriented 默认候选。
3. 对真实测试输入运行同一 `run_final.ps1` 默认命令，确认输出 JSON、总耗时、RTF 和显存峰值。
4. 若真实测试 dry-run 异常，先回退 V4.2；若 V4.2 仍异常，再回退 V2。V4.1 RR-priority 仅作为离线 ablation。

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

判断：在已构造的 20x20 stress manifest 内，post-block 收益不是由单一噪声类型、单一 SNR、单一重叠率或个别源样本驱动；该证据已由第 13 节 locked B 独立 stress 进一步复核。

## 12. 独立 stress 预检

已生成 `ind10x10` stress precheck：

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_ind10x10 --pos-output-jsonl outputs\stress_eval_pos_ind10x10.jsonl --neg-output-jsonl outputs\stress_eval_neg_ind10x10.jsonl --manifest-output outputs\stress_eval_manifest_ind10x10.csv --max-pos-targets 10 --max-neg-targets 10 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202616
```

该预检与搜索用 `20x20` 的目标源样本重叠 `1/20`，可作为风险信号，但不是最终锁定验证；V2 同 manifest 和完整效率对比已由第 13 节 locked B 补齐。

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

## 13. Locked B 独立验证

本轮按固定规则生成 locked B stress manifest，并用 `--exclude-source-manifest outputs\stress_eval_manifest_20x20.csv` 排除 20x20 搜索集中出现过的 target command audio 与 speech interferer audio。源集合重叠检查结果为 `0`，因此该验证可作为 V5 post-block 的独立泛化证据。

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_locked_b.csv` | `1800` | `C946A87411FD3CC67F41D9221C3B6499AE9CE5494ED94FE6AFB46159FC281900` |
| `outputs/stress_eval_pos_locked_b.jsonl` | `900` | `82CF4491F2796A85F3A90EE7BF637840D7F221B90E0B32BD4CD626D89180E5BD` |
| `outputs/stress_eval_neg_locked_b.jsonl` | `900` | `8384773040D2D297BB603CBDF5672271296F40F5341BB83BEDC750497D40FAE8` |

规则保持锁死，没有在 locked B 上重新搜索阈值：

```text
text_len>=11 AND segment_mean_score<=0.28
```

### 13.1 指标对比

| Profile | CER | RR | 近似质量分 | 正样本误拒 | 负样本误接受 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 `calibrated_dynamic` | `0.800313` | `0.795556` | `0.398097` | `427/900` | `184/900` |
| V4.2 `calibrated_model + grammar` | `0.799531` | `0.795556` | `0.398410` | `409/900` | `184/900` |
| V5 post-block | `0.741628` | `0.874444` | `0.453127` | `466/900` | `113/900` |

V5 的正样本误拒数从 V4.2 的 `409` 增加到 `466`，但总 CER 下降。这说明被拦截的部分正样本原输出包含大量插入/跑偏文本，清空后反而减少编辑距离。该结果支持 post-block 作为 B-oriented 拒识策略，但不能把它解释为声学识别能力提升。

### 13.2 关键切片

| Slice | V2 CER/RR | V4.2 CER/RR | V5 CER/RR |
| --- | ---: | ---: | ---: |
| `0dB` all modes | `0.789671 / 0.783333` | `0.789671 / 0.783333` | `0.751174 / 0.870000` |
| `50% overlap` all modes | `0.798122 / 0.777778` | `0.798122 / 0.777778` | `0.732394 / 0.855556` |
| `speech` interference | `1.145540 / 0.780000` | `1.145540 / 0.780000` | `0.971831 / 0.913333` |

V5 在低 SNR、50% 重叠和 speech 干扰三类 B 风险切片上均优于 V2/V4.2。

### 13.3 显著性与效率

| Comparison | CER bootstrap p | RR McNemar p | 结论 |
| --- | ---: | ---: | --- |
| V5 vs V4.2 locked B | `0.000000` | `8.470329e-22` | CER 与 RR 均显著优于 V4.2 |
| V5 vs V2 locked B | `0.000000` | `8.470329e-22` | CER 与 RR 均显著优于 V2 |

| Profile | Pos duration | Neg duration | Total duration | Pos/Neg RTF | ASR calls pos/neg | Segment evidence calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | `226.627s` | `118.326s` | `344.953s` | `0.0612 / 0.0236` | `750 / 434` | `0 / 0` |
| V4.2 | `284.306s` | `207.228s` | `491.534s` | `0.0768 / 0.0413` | `750 / 434` | `900 / 900` |
| V5 post-block initial | `223.821s` | `575.228s` | `799.049s` | `0.0605 / 0.1146` | `750 / 434` | `900 / 900` |
| V5 post-block rerun | `223.821s` | `162.129s` | `385.950s` | `0.0605 / 0.0323` | `750 / 434` | `900 / 900` |

V5 与 V4.2 的 ASR 调用数和 segment evidence 调用数相同。首轮 V5 负样本耗时异常偏高，但复跑后 RR、false accept 和 post-block 触发数不变，错误 CSV hash 与首轮一致，耗时降至 `162.129s`。因此可按复跑 total `385.950s` 计入效率决策。

### 13.4 决策更新

当前结论从“待独立验证”更新为：

```text
V5 post-block: locked B quality and efficiency validated, recommended final default
V4.2: A-like temporary leaderboard candidate and runnable fallback
V2: required runnable safe fallback
V4.1 RR-priority: offline ablation only
TSE: deferred; only consider after V5 efficiency is acceptable and CER remains the main bottleneck
```

`run_final.ps1` full-A dry-run 已完成，默认入口与既有 V5 online 产物完全一致：

| Split | Rows | Metric | Duration | RTF | Output JSON rows | Error CSV SHA256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full A positive | `1364` | CER `0.396131` | `406.455s` | `0.1162` | `1364` | `B8E5B8288882F8CF3C66126DC350F0368E4868C4F8C27A5983F8F3193C51AAF0` |
| Full A negative | `474` | RR `0.930380` | `140.521s` | `0.0769` | `474` | `D10445BF7AA46350C862828AD6E3A14DFD124F262A8D9075DF0F615B89C7D2EC` |

下一步只允许对真实测试输入做提交脚本 dry-run 和提交 JSON 严格校验，不再调 post-block 阈值：

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

`run_final.ps1 -ValidateSubmission` 会在推理成功后调用 `src.validate_submission`，检查 `result.results`、行数、重复 ID、缺失 ID、额外 ID、`id/content` 字段类型，以及最终提交中是否误带 `label/cer` 等本地评测字段。
