# XH-202615 V5 下一轮执行计划与运行监控

本文档承接 `docs/final_v4_v5_implementation_report.md`，用于指导下一轮实验执行。结论先行：**A 榜不是最终入围目标，最终应面向隐藏 B、脚本复核与效率占比选择一个固定默认 profile。V4.2 只保留为 A-like 临时榜候选；V5 post-block 已完成未参与搜索源样本的 locked B stress 验证，质量分显著高于 V2/V4.2；负样本效率复跑确认首轮 `575.228s` 为异常值，复跑后总耗时约 `385.950s`，当前建议将 V5 post-block 作为最终 B-oriented 固定默认 profile。**

## 1. 当前固定状态

| 配置 | 正样本 CER | 负样本 RR | 正样本误拒 | 负样本误接受 | 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| ASR-only `SenseVoice + VAD` | `0.372056` | - | - | - | 正样本上界参考 |
| V2 `calibrated_dynamic` | `0.402019` | `0.898734` | `341/1364` | `48/474` | 必须保留的安全回滚 |
| V4 online `calibrated_model` | `0.390980` | `0.898734` | `295/1364` | `48/474` | 平衡候选 |
| V4.2 online + grammar | `0.389403` | `0.898734` | `295/1364` | `48/474` | A-like 临时榜候选 |
| V4.1 RR-priority | `0.398129` | `0.915612` | `301/1364` | `40/474` | 离线 RR 优先参考 |
| V5 post-block | `0.396131` | `0.930380` | `312/1364` | `33/474` | B-oriented 主候选，建议最终默认 |

按 `0.4*(1-CER)+0.4*RR` 粗略估算质量分：

| 配置 | CER | RR | 近似质量分 |
| --- | ---: | ---: | ---: |
| V2 | `0.402019` | `0.898734` | `0.598686` |
| V4.2 | `0.389403` | `0.898734` | `0.603733` |
| V4.1 RR | `0.398129` | `0.915612` | `0.606993` |
| V5 post-block | `0.396131` | `0.930380` | `0.613700` |

因此，下一步不再把 A-like 最优作为主线；V5 post-block 已经在未参与搜索源样本的 locked B stress 上证明质量优势，并通过负样本效率复跑。当前主线收敛为最终提交脚本固定默认 profile 与回退 profile 梳理。

压力集小样本结果：

| Split | Rows | Metric | Value |
| --- | ---: | --- | ---: |
| Positive stress | `90` | CER | `0.858730` |
| Negative stress | `90` | RR | `0.622222` |
| `0dB` all modes | `30/30` | CER/RR | `0.909524 / 0.600000` |
| `50%` overlap all modes | `18/18` | CER/RR | `0.873016 / 0.500000` |

20x20 放大版结果：

| Split / Slice | Rows | Metric | Value |
| --- | ---: | --- | ---: |
| Positive stress 20x20 overall | `900` | CER | `0.749067` |
| Negative stress 20x20 overall | `900` | RR | `0.857778` |
| `0dB` all modes | `300/300` | CER/RR | `0.743066 / 0.866667` |
| `50%` overlap all modes | `180/180` | CER/RR | `0.759935 / 0.822222` |

这说明当前模型在原始 A 集有效，但对低 SNR、重叠语音、强干扰条件不稳。20x20 相比 2x2 更稳定，但仍不达隐藏 B 风险目标。

20x20 soft gate 复核：

| Profile | Positive CER | Negative RR | 结论 |
| --- | ---: | ---: | --- |
| V4.2 baseline | `0.749067` | `0.857778` | 压力基线 |
| soft default `0.28/9dB` | `0.746959` | `0.861111` | 弱收益，耗时增加 |
| soft strict `0.45/12dB` | `0.764964` | `0.861111` | CER 退化，不建议 |
| post-block `text_len>=11 AND segment_mean_score<=0.28` | `0.696513` | `0.923333` | 当前 V5 候选 |

## 2. 新增运行监控

`src/infer.py` 新增可选参数：

```powershell
--runtime-report outputs\<run_name>_runtime.json
```

运行结束后 JSON 会记录：

- 输入、输出、样本数、正负样本数。
- CER、RR、总耗时、单条平均耗时。
- 原始命令音频总时长、RTF。
- ASR 调用数、跳过 ASR 数。
- enhancer 类型、触发次数、触发率、保留片段比例。
- segment evidence 触发次数。
- 词典纠错与领域语法纠错次数。
- CUDA peak allocated/reserved 显存峰值。
- 进程 RSS 内存；若 `psutil` 不可用则为 `null`。

该参数只写运行报告，不改变推理决策。后续所有全 A、stress、soft gate/TSE 实验都应开启。

V4.2 示例：

```powershell
conda run -n voice-recognize python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v42_runtime.json --error-csv outputs\pos_v42_runtime_errors.csv --runtime-report outputs\pos_v42_runtime_report.json --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_model --calibrated-model-config configs\speaker_aware_v4_calibrated.yaml --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --domain-grammar-correction true --domain-entity-file configs\domain_entities.yaml --with-label
```

## 3. 下一轮执行顺序

### Step 0：锁定验证总规则

状态：已完成；locked B 质量验证和效率复跑均通过。

约束：

- V5 规则固定为 `text_len>=11 AND segment_mean_score<=0.28`，不再调阈值。
- 独立 stress manifest 必须尽量排除搜索用源音频；脚本已支持 `--exclude-source-manifest`，会排除搜索 manifest 中的 `target_cmd_audio` 和 speech `interferer_audio`。
- 同一 manifest 上必须跑 V2 / V4.2 / V5，不能只跑 V4.2 / V5。
- 三个 profile 都要开启 `--runtime-report`，并记录总耗时、RTF、CUDA peak allocated/reserved、RSS、ASR 调用数、segment evidence 调用数。
- V5 vs V4.2、V5 vs V2 都要输出 paired bootstrap / McNemar。
- 最终提交只能选择一个固定默认 profile；其他 profile 只作为 ablation 或回退。

建议命名：

```text
outputs/stress_eval_manifest_locked_b.csv
outputs/stress_eval_pos_locked_b.jsonl
outputs/stress_eval_neg_locked_b.jsonl
outputs/stress_eval_metrics_locked_b_<profile>.csv
outputs/paired_significance_locked_b_v5_vs_v42.json
outputs/paired_significance_locked_b_v5_vs_v2.json
```

构造命令：

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_locked_b --pos-output-jsonl outputs\stress_eval_pos_locked_b.jsonl --neg-output-jsonl outputs\stress_eval_neg_locked_b.jsonl --manifest-output outputs\stress_eval_manifest_locked_b.csv --max-pos-targets 20 --max-neg-targets 20 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202617 --exclude-source-manifest outputs\stress_eval_manifest_20x20.csv
```

显著性命令模板：

```powershell
python -m src.paired_significance --baseline-pos-csv outputs\<baseline_pos_errors.csv> --baseline-neg-csv outputs\<baseline_neg_errors.csv> --candidate-pos-csv outputs\<candidate_pos_errors.csv> --candidate-neg-csv outputs\<candidate_neg_errors.csv> --output outputs\paired_significance_locked_b_<candidate>_vs_<baseline>.json --bootstrap-iters 1000 --seed 202617
```

锁定验收：

| Gate | 通过标准 |
| --- | --- |
| 数据隔离 | target 源样本与 speech interferer 源样本尽量不与 `20x20` 搜索 manifest 重叠 |
| V5 RR | full A 与 locked stress 均高于 V2/V4.2 |
| V5 CER | full A 不差于 V2；locked stress 综合质量分不低于 V2/V4.2 |
| 显著性 | RR McNemar 显著；CER 若退化，必须由综合质量分与效率抵消 |
| 效率 | V5 总耗时、RTF、显存峰值不出现不可接受退化 |
| 泄漏 | 不使用 `label`、`cer`、`ref_chars`、人工修正文本或完整 dev 标签词典作为推理特征 |

### Step 1：放大 stress eval

状态：已完成。

目标：把小型 `2/2` 目标样本扩到至少 `20/20`，避免单样本偶然性。

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_20x20 --pos-output-jsonl outputs\stress_eval_pos_20x20.jsonl --neg-output-jsonl outputs\stress_eval_neg_20x20.jsonl --manifest-output outputs\stress_eval_manifest_20x20.csv --max-pos-targets 20 --max-neg-targets 20 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202615
```

验收：已生成 `900/900` stress rows，并记录 manifest hash。

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_20x20.csv` | `1800` | `9ACCD9EA26C223F21FBEF9A4C55F59A03B519570DA75A05E82DC9CA26DF97620` |
| `outputs/stress_eval_pos_20x20.jsonl` | `900` | `E23A28AFAC70556625017A72606ED7CFF6800DF6E5B46070D29A9B39D15412FC` |
| `outputs/stress_eval_neg_20x20.jsonl` | `900` | `2F8CF3AEF252C9961CA87675ABF63D8F0A79E777BB433E7D6551EA9AB9B3F84F` |

### Step 2：在同一 manifest 上跑 V4.2 baseline

状态：已完成。

目标：获得可与 soft gate/TSE 严格对比的基准，不再混用不同 stress 集。

要求：

- 正样本和负样本都开启 `--runtime-report`。
- `--data-root` 使用 `.`，因为 stress JSONL 同时引用 `datasetA/...` 和 `outputs/...`。
- 聚合输出独立命名为 `outputs/stress_eval_metrics_20x20_v42.csv`。

验收：

- 输出 overall、SNR、overlap、noise mode 分组指标。
- 同时记录总耗时、RTF、显存峰值。

结果：

| Split | Rows | CER/RR | Duration | RTF | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive stress 20x20 | `900` | CER `0.749067` | `528.371s` | `0.1382` | `997.217 MB` |
| Negative stress 20x20 | `900` | RR `0.857778` | `588.458s` | `0.1092` | `1017.809 MB` |

### Step 3：soft segment gate 对比

状态：已完成。结论：不默认启用；保留为 post-ASR block 特征来源。

先在同一 `20x20` stress manifest 上跑两档：

```text
soft_default: threshold=0.28, attenuation=9dB
soft_strict:  threshold=0.45, attenuation=12dB
```

目标不是直接替代 V4.2，而是回答两个问题：

- `0dB` 与 `50% overlap` 是否有稳定改善。
- 负样本 RR 是否能从 `0.622222` 的小样本水平恢复。

结果：

| Profile | Positive CER | Negative RR | Pos duration | Neg duration |
| --- | ---: | ---: | ---: | ---: |
| soft default | `0.746959` | `0.861111` | `779.541s` | `778.296s` |
| soft strict | `0.764964` | `0.861111` | `525.402s` | `716.751s` |

判断：soft gate 对 stress 只有弱收益，且 strict 会伤正样本 CER。不应继续把它作为默认音频增强链路，应转向 post-ASR block。

### Step 4：post-ASR 二次拦截

状态：离线搜索、apply、full A 在线一致性验证、20x20 分组稳定性、locked B 独立 stress 验证、显著性检验和负样本效率复跑均已完成；质量和效率证据支持 V5 作为 B-oriented 默认 profile。

当前 false accept 主要不是 V4 rescue 造成，而是 V2/V4 原本已接受的负样本。下一步应新增一个只拦截已接受样本的 post-ASR block 策略。

候选特征：

- `domain_score`
- `domain_grammar_syntax_valid`
- `domain_grammar_blacklist_hits`
- `cmd_duration_s`
- `cmd_speech_ratio`
- `cmd_snr_db`
- `rms_ratio`
- `segment_max_score`
- `segment_kept_ratio`
- `enhancer_kept_ratio`
- `enhancer_max_segment_score`

约束：

- 只允许把 accepted 改成 rejected，不允许用该模块救援 rejected。
- 不使用 `label`、`cer`、`ref_chars`、完整 dev 标签词典作为推理特征。
- 先在 full A CSV 和 `20x20` stress CSV 上离线搜索，再决定是否进 `infer.py`。

验收优先级：

1. A 集 RR 高于 `0.898734`，且 CER 不高于 `0.402019`。
2. stress RR 明显高于 V4.2 baseline。
3. `0dB`、`50% overlap` 两个切片不能比 V4.2 更差。

当前推荐规则已经锁死，后续独立验证不得再调 `text_len` 或 `segment_mean_score` 阈值：

```text
text_len>=11 AND segment_mean_score<=0.28
```

离线 replay 结果：

| Dataset | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| Full A V5 post-block | `0.396131` | `0.930380` | `312` | `33` |
| 20x20 stress V5 post-block | `0.696513` | `0.923333` | `420` | `69` |

在线一致性验证：

| Split | CER/RR | Trigger | Duration |
| --- | ---: | ---: | ---: |
| Full A positive online | CER `0.396131` | `17` blocks | `389.810s` |
| Full A negative online | RR `0.930380` | `15` blocks | `116.145s` |

分组稳定性验证：

| Group set | Positive CER non-worse | Negative RR non-worse |
| --- | ---: | ---: |
| `noise_mode + snr_db + overlap_pct + target_index` | `31/31` | `31/31` |

独立预检：

| Dataset | V4.2 CER/RR | V5 CER/RR | 结论 |
| --- | ---: | ---: | --- |
| `ind10x10` stress precheck | `0.589041 / 0.900000` | `0.613394 / 0.935556` | RR 提升显著，但 CER 退化 |

预检说明：

- `ind10x10` 与搜索用 `20x20` 的目标源样本重叠 `1/20`，可作为风险预检，但不是最终锁定验证。
- V5 vs V4.2 full A：CER bootstrap p=`0.980`，RR McNemar p=`0.000061`。
- V5 vs V4.2 `ind10x10`：CER bootstrap p=`0.948`，RR McNemar p=`0.000031`。
- 结论是：V5 的 RR 改善稳定且显著，但 CER 没有显著改善，必须进入综合质量分与效率决策，而不能称为全面优于 V4.2。

locked B 验证已使用 `src/build_stress_eval_set.py --exclude-source-manifest outputs\stress_eval_manifest_20x20.csv` 完成，并同 manifest 跑完 V2 / V4.2 / V5，全部开启 `--runtime-report`。

### Step 5：TSE 延后接入条件

TSE 不作为下一轮主线。只有满足以下条件，才进入 TSE 模型接入：

- 锁定独立 stress 上 V5 post-block 的 RR 仍稳定高于 V2/V4.2。
- V5 的正样本 CER 被低 SNR/重叠语音明显拖垮，且综合质量分无法胜过 V4.2/V4.1。
- TSE 必须灰区触发，不能全量默认启用。

TSE 触发范围应限制在灰区或压力高风险样本，避免全量耗时失控。

## 4. 最终提交前验收表

| 项目 | 最低要求 | 优先目标 |
| --- | --- | --- |
| Full A 正样本 CER | 不差于 V2 `0.402019` | 接近 V4.2 `0.389403` |
| Full A 负样本 RR | 不差于 `0.898734` | `>=0.915612` |
| 独立 stress 综合质量分 | 不低于 V2/V4.2 | V5 最高 |
| 独立 stress `0dB` CER/RR | 不差于 V4.2 stress baseline | 明显改善 |
| 独立 stress `50% overlap` CER/RR | 不差于 V4.2 stress baseline | 明显改善 |
| 显著性 | 报告 V5 vs V4.2、V5 vs V2 的 bootstrap / McNemar | RR 显著，CER 不显著退化 |
| 运行耗时 | 同机同代码记录 V2/V4.2/V5 总耗时、RTF、ASR 调用数 | V5 效率损失可接受 |
| 显存 | 记录 peak allocated/reserved 与 RSS | 不引入不可控峰值 |
| 泄漏风险 | 不使用标签字段/完整 dev 标签词典做接受信号 | 所有规则可解释、可关闭 |

## 5. 当前推荐

比赛最终提交必须选择一个固定默认 profile，不能依赖人工判断测试集是 A-like 还是 B-like。当前推荐优先级：

```text
recommended final B-oriented default: V5 post-block
temporary A-like leaderboard candidate and runnable fallback: V4.2 calibrated_model + after-decision grammar
required runnable fallback: V2 calibrated_dynamic
RR-priority offline ablation: V4.1 stump block
research only: soft_segment_gate / future TSE
```

locked B 验证和同机效率复跑已经按上述顺序完成。下一步不再调 V5 阈值，而是把 `v5_post_block` 固定为最终 B-oriented 默认 profile，并保留 `v42_balanced`、`v2_safe` 作为可运行回退。`v41_rr_priority` 只保留为离线 ablation，当前不作为 `run_final.ps1` 回退。

## 6. Locked B 验证结果

构造命令固定为：

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_locked_b --pos-output-jsonl outputs\stress_eval_pos_locked_b.jsonl --neg-output-jsonl outputs\stress_eval_neg_locked_b.jsonl --manifest-output outputs\stress_eval_manifest_locked_b.csv --max-pos-targets 20 --max-neg-targets 20 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202617 --exclude-source-manifest outputs\stress_eval_manifest_20x20.csv
```

数据隔离检查：搜索 manifest 源集合 `528` 个，locked B 源集合 `461` 个，交集 `0`。本轮没有调 `text_len` 或 `segment_mean_score` 阈值。

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_locked_b.csv` | `1800` | `C946A87411FD3CC67F41D9221C3B6499AE9CE5494ED94FE6AFB46159FC281900` |
| `outputs/stress_eval_pos_locked_b.jsonl` | `900` | `82CF4491F2796A85F3A90EE7BF637840D7F221B90E0B32BD4CD626D89180E5BD` |
| `outputs/stress_eval_neg_locked_b.jsonl` | `900` | `8384773040D2D297BB603CBDF5672271296F40F5341BB83BEDC750497D40FAE8` |

### 6.1 综合指标

| Profile | CER | RR | 近似质量分 | 正样本误拒 | 负样本误接受 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 `calibrated_dynamic` | `0.800313` | `0.795556` | `0.398097` | `427/900` | `184/900` |
| V4.2 `calibrated_model + grammar` | `0.799531` | `0.795556` | `0.398410` | `409/900` | `184/900` |
| V5 post-block | `0.741628` | `0.874444` | `0.453127` | `466/900` | `113/900` |

解释：V5 在 locked B 上的 CER 与 RR 均显著优于 V2/V4.2，近似质量分提升约 `+0.0547`。但 V5 正样本误拒更多，说明收益来自拦截大量长文本低目标人段均分的跑偏输出；这是 B-oriented 拒识收益，不是目标人声学召回增强。

### 6.2 关键切片

| Slice | V2 CER/RR | V4.2 CER/RR | V5 CER/RR |
| --- | ---: | ---: | ---: |
| `0dB` all modes | `0.789671 / 0.783333` | `0.789671 / 0.783333` | `0.751174 / 0.870000` |
| `50% overlap` all modes | `0.798122 / 0.777778` | `0.798122 / 0.777778` | `0.732394 / 0.855556` |
| `speech` interference | `1.145540 / 0.780000` | `1.145540 / 0.780000` | `0.971831 / 0.913333` |

V5 在三类关键 B 风险切片上均优于 V2/V4.2，尤其对 `speech` 干扰的 false accept 压制最明显。

### 6.3 显著性

| Comparison | CER bootstrap p | RR McNemar p | 结论 |
| --- | ---: | ---: | --- |
| V5 vs V4.2 locked B | `0.000000` | `8.470329e-22` | CER 与 RR 均显著优于 V4.2 |
| V5 vs V2 locked B | `0.000000` | `8.470329e-22` | CER 与 RR 均显著优于 V2 |

输出：

| 文件 | SHA256 |
| --- | --- |
| `outputs/paired_significance_locked_b_v5_vs_v42.json` | `582F93BA8039CA8E43A4028940ED22ECA8B1395CAA7D23B60856E801BDA83726` |
| `outputs/paired_significance_locked_b_v5_vs_v2.json` | `77C8937A8C7204A088C2C7CF5B40EA0CF4841CC110F905DC033D1F65A5977A84` |

### 6.4 效率与资源

| Profile | Pos duration | Neg duration | Total duration | Pos/Neg RTF | ASR calls pos/neg | Segment evidence calls | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | `226.627s` | `118.326s` | `344.953s` | `0.0612 / 0.0236` | `750 / 434` | `0 / 0` | `985.717 MB` |
| V4.2 | `284.306s` | `207.228s` | `491.534s` | `0.0768 / 0.0413` | `750 / 434` | `900 / 900` | `994.143 MB` |
| V5 post-block initial | `223.821s` | `575.228s` | `799.049s` | `0.0605 / 0.1146` | `750 / 434` | `900 / 900` | `994.143 MB` |
| V5 post-block rerun | `223.821s` | `162.129s` | `385.950s` | `0.0605 / 0.0323` | `750 / 434` | `900 / 900` | `994.143 MB` |

V5 与 V4.2 的 ASR 调用数、跳过 ASR 数和 segment evidence 调用数相同，显存峰值也相同。首轮 V5 负样本 `575.228s` 为异常值；复跑得到 `162.129s`，RR、false accept、post-block 触发数均不变，错误 CSV hash 与首轮一致。因此按复跑结果计算，V5 total `385.950s`，低于 V4.2 的 `491.534s`，效率不再阻碍默认替换。

### 6.5 当前决策

当前排序：

```text
quality leader on full A + locked B: V5 post-block
temporary A-like leaderboard candidate and runnable fallback: V4.2 calibrated_model + after-decision grammar
required runnable fallback: V2 calibrated_dynamic
RR-priority offline ablation: V4.1 stump block
deferred research: soft_segment_gate / TSE
```

下一步只做两件事：

1. 对真实提交输入运行 `run_final.ps1` 默认 `v5_post_block`，记录最终输出 JSON、总耗时、RTF、显存峰值。
2. 使用 `run_final.ps1 -ValidateSubmission` 自动校验提交 JSON 的行数、ID 完整性、重复项、额外项和本地评测字段泄露。
3. 保留 V4.2 作为 A-like 临时榜/可运行回退，保留 V2 safe 作为兜底；V4.1 RR-priority 仅作离线 ablation，TSE 仍只在灰区研究触发。

真实提交前固定命令：

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

`run_final.ps1` full-A dry-run 已完成，默认入口与既有 V5 online 产物完全一致：

| Split | Rows | Metric | Duration | RTF | Output JSON rows | Error CSV SHA256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full A positive | `1364` | CER `0.396131` | `406.455s` | `0.1162` | `1364` | `B8E5B8288882F8CF3C66126DC350F0368E4868C4F8C27A5983F8F3193C51AAF0` |
| Full A negative | `474` | RR `0.930380` | `140.521s` | `0.0769` | `474` | `D10445BF7AA46350C862828AD6E3A14DFD124F262A8D9075DF0F615B89C7D2EC` |
