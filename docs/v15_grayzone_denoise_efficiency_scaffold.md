# XH-202615 V15 灰区、前端降噪与效率优化脚手架

本轮承接 `docs/a_set_acoustic_fusion_and_efficiency_plan.md`。由于 V14 的文本后处理收益已经很小，本轮不继续堆 A 集边缘规则，而是把下一阶段的三条主线先做成可复现离线入口：

1. 语音灰区压力子集。
2. 前端降噪/AGC 离线 ablation。
3. 效率与资源审计。

默认提交入口仍是 `run_final.ps1 -Profile v5_post_block`。本轮不修改默认 profile、不修改 V5 post-block 阈值、不把降噪接入正式提交链路。

## 1. FAQ 边界

- 正样本只计 CER；正样本错误拒识按删除错误计入 CER。
- 负样本只计 RR；负样本输出非空文本就是 false accept。
- 最终综合看 CER 40%、RR 40%、效率 20%，效率包含推理时间和内存。
- 最终 JSON 不需要也不允许额外加入 RR、内存、`label`、`cer`、`ref_chars` 等本地字段。
- 唤醒音频不执行识别，统计的是待识别音频结果。

## 2. 新增工具

### 灰区压力子集

新增：

```text
src/build_grayzone_pressure_set.py
```

用途：从当前 V14 审计 CSV、共同失败样本和 hard-case 样本中构造固定 manifest，避免后续降噪/灰区救急实验每次换样本。

已运行命令：

```powershell
python -m src.build_grayzone_pressure_set `
  --baseline-csv outputs\audit_rows_v14_domain_corrections.csv `
  --common-csv outputs\common_error_samples.csv `
  --hard-csv outputs\hard_error_samples_for_review.csv `
  --output-csv outputs\grayzone_pressure_samples.csv `
  --output-dir work\grayzone_pressure `
  --summary-json outputs\grayzone_pressure_summary.json `
  --limit-per-bucket 60 `
  --control-limit 30 `
  --max-total 260
```

结果：

| Bucket | Count |
| --- | ---: |
| `positive_gray_or_noise_failure` | 60 |
| `common_error_review` | 60 |
| `hard_error_review` | 51 |
| `post_block_boundary` | 32 |
| `negative_gray_false_accept` | 25 |
| `low_snr_or_low_speech` | 17 |
| `calibrated_gray_band` | 15 |

总计 `260` 条，其中正样本 `211`，负样本 `49`。

生成 manifest：

```text
work/grayzone_pressure/pos.jsonl
work/grayzone_pressure/neg.jsonl
work/grayzone_pressure/all.jsonl
```

这些 manifest 是后续 raw-vs-denoise、gray-zone rescue、效率对比的固定输入。

### 前端降噪准备

新增：

```text
src/frontend_denoise.py
```

当前支持模式：

```text
copy
agc
wiener
spectral_gate
wiener_agc
spectral_agc
```

它只生成新的离线数据根目录和对应 JSONL，不改变默认推理脚本。小样本 smoke 命令：

```powershell
python -m src.frontend_denoise `
  --data-root datasetA `
  --input-jsonl work\grayzone_pressure\all.jsonl `
  --output-data-root work\denoise_wiener_agc_datasetA `
  --output-jsonl work\denoise_wiener_agc\all.jsonl `
  --mode wiener_agc `
  --apply-to cmd `
  --report-csv outputs\denoise_wiener_agc_prepare_report.csv `
  --summary-json outputs\denoise_wiener_agc_prepare_summary.json `
  --limit 20
```

Smoke 结果：

| 指标 | Before | After |
| --- | ---: | ---: |
| command mean SNR | 9.497898 | 10.446074 |
| command mean speech ratio | 0.204902 | 0.248877 |
| command mean RMS | 0.028073 | 0.018444 |

这只是音频统计改善，不代表 CER/RR 改善。下一步必须用 `run_final.ps1` 对 raw 与 denoised manifest 做 paired CER/RR。

### 前端降噪 paired 消融

新增：

```text
src/evaluate_denoise_ablation.py
```

已在固定压力集上完成 `raw audio + V5` 与 `wiener_agc + V5` 对比，命令音频全量 260 条已生成降噪副本。结果：

| 指标 | raw | wiener_agc | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 CER | 0.956307 | 0.966173 | +0.009866 |
| 正样本 edits/ref | 1357/1419 | 1371/1419 | +14 |
| 负样本 RR | 0.469388 | 0.612245 | +0.142857 |
| 负样本拒识数 | 23/49 | 30/49 | +7 |
| duration | 73.417s | 76.680s | +3.263s |
| RTF | 0.104563 | 0.109210 | +0.004647 |

逐样本变化：

| 类别 | 数量 |
| --- | ---: |
| 正样本改善 | 8 |
| 正样本变差 | 11 |
| 负样本改善 | 9 |
| 负样本变差 | 2 |

判定：`wiener_agc` 在困难负样本上有拒识收益，但会伤害正样本 CER，不允许提升为默认链路。后续只保留为“低 SNR/灰区触发”的候选实验，不做全量默认启用。

产物：

```text
docs/v15_denoise_ablation_results.md
outputs/v15_denoise_ablation_summary.json
outputs/v15_denoise_ablation_changes.csv
```

### 条件触发降噪搜索

新增：

```text
src/search_conditional_denoise_trigger.py
configs/speaker_aware_v15_conditional_denoise_trigger.yaml
```

该脚本只做离线 replay：如果样本满足某个在线可计算条件，则采用已生成的 denoised 输出，否则保持 raw 输出。搜索条件只能使用 raw 推理时可获得字段，例如：

```text
post_asr_blocked
cmd_snr_db
cmd_speech_ratio
segment_mean_score
domain_score
```

不允许使用 `label`、`cer`、`ref_chars`、人工试听结论作为触发特征。

已运行命令：

```powershell
python -m src.search_conditional_denoise_trigger `
  --raw-pos-errors outputs\grayzone_raw_pos_errors.csv `
  --raw-neg-errors outputs\grayzone_raw_neg_errors.csv `
  --denoise-pos-errors outputs\grayzone_wiener_agc_pos_errors.csv `
  --denoise-neg-errors outputs\grayzone_wiener_agc_neg_errors.csv `
  --ablation-summary outputs\v15_denoise_ablation_summary.json `
  --search-csv outputs\v15_conditional_denoise_trigger_search.csv `
  --best-changes-csv outputs\v15_conditional_denoise_trigger_best_changes.csv `
  --summary-json outputs\v15_conditional_denoise_trigger_summary.json `
  --report-md docs\v15_conditional_denoise_trigger_results.md
```

当前固定候选：

```text
post_asr_blocked == true AND cmd_snr_db <= 10
```

结果：

| 指标 | raw | 条件触发 | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 CER | 0.956307 | 0.945736 | -0.010571 |
| 正样本 edits/ref | 1357/1419 | 1342/1419 | -15 |
| 负样本 RR | 0.469388 | 0.469388 | 0 |
| 触发样本数 | 0/260 | 6/260 | +6 |
| 输出变化样本数 | 0 | 3 | +3 |
| 估计 runtime overhead | 0 | 0.024102 | +2.4102% |

判定：这是“固定候选，等待下一轮验证”，不是默认策略。不能在同一压力集继续调 `cmd_snr_db <= 10` 阈值；下一轮只能用该固定条件跑 full A 或独立 stress，对比 V5 raw、全量 denoise、条件触发三者。

产物：

```text
docs/v15_conditional_denoise_trigger_results.md
outputs/v15_conditional_denoise_trigger_search.csv
outputs/v15_conditional_denoise_trigger_best_changes.csv
outputs/v15_conditional_denoise_trigger_summary.json
```

### Full A 固定规则验证

新增：

```text
src/build_conditional_denoise_manifest.py
src/evaluate_conditional_denoise_full_a.py
```

流程：

1. 用 full A raw V14 error CSV 直接生成固定触发 manifest。
2. 只对触发样本生成 `wiener_agc` 音频，不做全量降噪。
3. 只重跑触发样本，然后把 denoised 输出合并回 full A raw 输出计算 CER/RR。

已运行命令：

```powershell
python -m src.build_conditional_denoise_manifest `
  --raw-pos-errors outputs\v14_full_a_pos_errors.csv `
  --raw-neg-errors outputs\v14_full_a_neg_errors.csv `
  --pos-jsonl datasetA\pos.jsonl `
  --neg-jsonl datasetA\neg.jsonl `
  --output-dir work\conditional_denoise_full_a_trigger `
  --output-csv outputs\v15_conditional_denoise_full_a_trigger_samples.csv `
  --summary-json outputs\v15_conditional_denoise_full_a_trigger_manifest_summary.json `
  --snr-threshold 10

python -m src.frontend_denoise `
  --data-root datasetA `
  --input-jsonl work\conditional_denoise_full_a_trigger\all.jsonl `
  --output-data-root work\denoise_wiener_agc_full_a_trigger_datasetA `
  --output-jsonl work\denoise_wiener_agc_full_a_trigger\all.jsonl `
  --mode wiener_agc `
  --apply-to cmd `
  --report-csv outputs\v15_conditional_denoise_full_a_prepare_report.csv `
  --summary-json outputs\v15_conditional_denoise_full_a_prepare_summary.json

.\run_final.ps1 `
  -DataRoot work\denoise_wiener_agc_full_a_trigger_datasetA `
  -InputJsonl work\conditional_denoise_full_a_trigger\pos.jsonl `
  -Output outputs\v15_conditional_denoise_full_a_trigger_pos_submission.json `
  -ErrorCsv outputs\v15_conditional_denoise_full_a_trigger_pos_errors.csv `
  -RuntimeReport outputs\v15_conditional_denoise_full_a_trigger_pos_runtime.json `
  -WithLabel

python -m src.evaluate_conditional_denoise_full_a `
  --raw-pos-errors outputs\v14_full_a_pos_errors.csv `
  --raw-neg-errors outputs\v14_full_a_neg_errors.csv `
  --trigger-csv outputs\v15_conditional_denoise_full_a_trigger_samples.csv `
  --denoise-pos-errors outputs\v15_conditional_denoise_full_a_trigger_pos_errors.csv `
  --raw-pos-runtime outputs\v14_full_a_pos_runtime.json `
  --raw-neg-runtime outputs\v14_full_a_neg_runtime.json `
  --denoise-trigger-runtime outputs\v15_conditional_denoise_full_a_trigger_pos_runtime.json `
  --prepare-summary outputs\v15_conditional_denoise_full_a_prepare_summary.json `
  --summary-json outputs\v15_conditional_denoise_full_a_summary.json `
  --changes-csv outputs\v15_conditional_denoise_full_a_changes.csv `
  --report-md docs\v15_conditional_denoise_full_a_results.md
```

结果：

| 指标 | raw V14/V5 | 条件触发 | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 CER | 0.394029 | 0.392452 | -0.001577 |
| 正样本 edits/ref | 3748/9512 | 3733/9512 | -15 |
| 负样本 RR | 0.930380 | 0.930380 | 0 |
| 质量分 0.4/0.4 | 0.614540 | 0.615171 | +0.000631 |
| 触发样本数 | 0 | 6/1838 | +6 |
| 输出变化样本数 | 0 | 3 | +3 |
| 估计 runtime overhead | 0 | 0.006240 | +0.6240% |

判定：full A 方向正确，但收益来自 3 条样本，不能证明泛化；该规则仍保持 offline candidate，不接入 `run_final.ps1`。下一步只能做独立 stress 固定验证，不能在 full A 上继续调阈值。

产物：

```text
docs/v15_conditional_denoise_full_a_results.md
outputs/v15_conditional_denoise_full_a_summary.json
outputs/v15_conditional_denoise_full_a_changes.csv
outputs/v15_conditional_denoise_full_a_trigger_samples.csv
```

### Locked-B stress 固定规则验证

新增：

```text
src/evaluate_conditional_denoise_merge.py
```

流程与 full A 相同，但输入换成 locked-B stress 的 V5 raw error/runtime。该 stress manifest 之前已经用于 V5 独立验证，并且不再调阈值。

已运行命令：

```powershell
python -m src.build_conditional_denoise_manifest `
  --raw-pos-errors outputs\stress_eval_pos_locked_b_v5_post_block_errors.csv `
  --raw-neg-errors outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv `
  --pos-jsonl outputs\stress_eval_pos_locked_b.jsonl `
  --neg-jsonl outputs\stress_eval_neg_locked_b.jsonl `
  --output-dir work\conditional_denoise_locked_b_trigger `
  --output-csv outputs\v15_conditional_denoise_locked_b_trigger_samples.csv `
  --summary-json outputs\v15_conditional_denoise_locked_b_trigger_manifest_summary.json `
  --snr-threshold 10

python -m src.frontend_denoise `
  --data-root . `
  --input-jsonl work\conditional_denoise_locked_b_trigger\all.jsonl `
  --output-data-root work\denoise_wiener_agc_locked_b_trigger_root `
  --output-jsonl work\denoise_wiener_agc_locked_b_trigger\all.jsonl `
  --mode wiener_agc `
  --apply-to cmd `
  --report-csv outputs\v15_conditional_denoise_locked_b_prepare_report.csv `
  --summary-json outputs\v15_conditional_denoise_locked_b_prepare_summary.json

.\run_final.ps1 `
  -DataRoot work\denoise_wiener_agc_locked_b_trigger_root `
  -InputJsonl work\conditional_denoise_locked_b_trigger\pos.jsonl `
  -Output outputs\v15_conditional_denoise_locked_b_trigger_pos_submission.json `
  -ErrorCsv outputs\v15_conditional_denoise_locked_b_trigger_pos_errors.csv `
  -RuntimeReport outputs\v15_conditional_denoise_locked_b_trigger_pos_runtime.json `
  -WithLabel

.\run_final.ps1 `
  -DataRoot work\denoise_wiener_agc_locked_b_trigger_root `
  -InputJsonl work\conditional_denoise_locked_b_trigger\neg.jsonl `
  -Output outputs\v15_conditional_denoise_locked_b_trigger_neg_submission.json `
  -ErrorCsv outputs\v15_conditional_denoise_locked_b_trigger_neg_errors.csv `
  -RuntimeReport outputs\v15_conditional_denoise_locked_b_trigger_neg_runtime.json `
  -WithLabel

python -m src.evaluate_conditional_denoise_merge `
  --dataset-name locked_b_stress `
  --raw-pos-errors outputs\stress_eval_pos_locked_b_v5_post_block_errors.csv `
  --raw-neg-errors outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv `
  --trigger-csv outputs\v15_conditional_denoise_locked_b_trigger_samples.csv `
  --denoise-pos-errors outputs\v15_conditional_denoise_locked_b_trigger_pos_errors.csv `
  --denoise-neg-errors outputs\v15_conditional_denoise_locked_b_trigger_neg_errors.csv `
  --raw-pos-runtime outputs\stress_eval_pos_locked_b_v5_post_block_runtime.json `
  --raw-neg-runtime outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_runtime.json `
  --denoise-pos-runtime outputs\v15_conditional_denoise_locked_b_trigger_pos_runtime.json `
  --denoise-neg-runtime outputs\v15_conditional_denoise_locked_b_trigger_neg_runtime.json `
  --prepare-summary outputs\v15_conditional_denoise_locked_b_prepare_summary.json `
  --summary-json outputs\v15_conditional_denoise_locked_b_summary.json `
  --changes-csv outputs\v15_conditional_denoise_locked_b_changes.csv `
  --report-md docs\v15_conditional_denoise_locked_b_results.md
```

结果：

| 指标 | raw V5 | 条件触发 | 变化 |
| --- | ---: | ---: | ---: |
| 正样本 CER | 0.741628 | 0.741628 | 0 |
| 正样本 edits/ref | 4739/6390 | 4739/6390 | 0 |
| 负样本 RR | 0.874444 | 0.874444 | 0 |
| 质量分 0.4/0.4 | 0.453127 | 0.453127 | 0 |
| 触发样本数 | 0 | 21/1800 | +21 |
| 正/负触发 | 0/0 | 5/16 | +5/+16 |
| 输出变化样本数 | 0 | 0 | 0 |
| 估计 runtime overhead | 0 | 0.022910 | +2.2910% |

判定：locked stress 无 CER/RR 退化，但也无收益；该规则只证明没有明显 stress 风险，不证明值得默认接入。若后续接入在线链路，必须重新跑 full A 与 locked stress，而不能只依赖离线合并。

产物：

```text
docs/v15_conditional_denoise_locked_b_results.md
outputs/v15_conditional_denoise_locked_b_summary.json
outputs/v15_conditional_denoise_locked_b_changes.csv
outputs/v15_conditional_denoise_locked_b_trigger_samples.csv
```

### 效率审计

更新：

```text
src/runtime_audit.py
```

新增纳入 V14 full-A runtime：

```text
outputs/v14_full_a_pos_runtime.json
outputs/v14_full_a_neg_runtime.json
outputs/v14_domain_correction_smoke_final_runtime.json
```

已运行命令：

```powershell
python -m src.runtime_audit `
  --output-csv outputs\runtime_audit_v14.csv `
  --summary-output outputs\runtime_audit_v14_summary.json
```

结果：

| 项目 | 数值 |
| --- | ---: |
| loaded runtime reports | 17 |
| V14 full-A total duration | 531.708663s |
| old V5 full-A total duration | 546.975911s |
| max CUDA peak allocated | 1026.177246 MB |

当前观察：segment evidence 在 V14/V5 关键运行中仍是全样本触发，理论上是效率优化点，但它参与 post-block 证据，不能直接跳过；任何跳过策略都必须 full-A 与 stress paired 复跑。

### Segment evidence 效率审计

新增：

```text
src/audit_segment_evidence_efficiency.py
configs/speaker_aware_v15_segment_efficiency_audit.yaml
```

已运行命令：

```powershell
python -m src.audit_segment_evidence_efficiency `
  --full-pos-errors outputs\v14_full_a_pos_errors.csv `
  --full-neg-errors outputs\v14_full_a_neg_errors.csv `
  --locked-pos-errors outputs\stress_eval_pos_locked_b_v5_post_block_errors.csv `
  --locked-neg-errors outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv `
  --full-pos-runtime outputs\v14_full_a_pos_runtime.json `
  --full-neg-runtime outputs\v14_full_a_neg_runtime.json `
  --locked-pos-runtime outputs\stress_eval_pos_locked_b_v5_post_block_runtime.json `
  --locked-neg-runtime outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_runtime.json `
  --output-json outputs\v15_segment_evidence_efficiency_audit.json `
  --output-csv outputs\v15_segment_evidence_efficiency_audit.csv `
  --risk-csv outputs\v15_segment_evidence_efficiency_risk_samples.csv `
  --report-md docs\v15_segment_evidence_efficiency_audit.md
```

结果：

| run | rows | segment calls | `text_len>=11` candidates | blocked | possible skip |
| --- | ---: | ---: | ---: | ---: | ---: |
| full A pos | 1364 | 1364 | 88 | 17 | 0.9355 |
| full A neg | 474 | 474 | 7 | 15 | 0.9852 |
| locked-B pos | 900 | 900 | 20 | 57 | 0.9778 |
| locked-B neg | 900 | 900 | 26 | 71 | 0.9711 |

汇总：`segment evidence` 当前调用 `3638/3638`，而 `text_len>=11` post-block 候选为 `141/3638`。这说明理论上二阶段计算有空间，但不能直接跳过，原因是：

- V4 calibrated model 使用 `segment_max_score`、`segment_kept_ratio`、`segment_fallback_used`。
- V5 post-block 使用 `segment_mean_score`。
- 如果把非候选样本的 segment 特征替换成空值，会改变 calibrated rescue/block 概率。

判定：当前只形成效率优化依据，不接入默认链路。若继续做效率优化，必须新建实验 profile 并重新跑 full A + locked stress；验收线仍是 CER/RR 漂移 `<0.002` 且耗时下降。

产物：

```text
docs/v15_segment_evidence_efficiency_audit.md
outputs/v15_segment_evidence_efficiency_audit.json
outputs/v15_segment_evidence_efficiency_audit.csv
outputs/v15_segment_evidence_efficiency_risk_samples.csv
```

## 3. 下一步固定顺序

1. 已完成 `work/grayzone_pressure/pos.jsonl` 和 `neg.jsonl` 的 raw V14/V5 默认链路回归。
2. 已完成完整 `work/grayzone_pressure/all.jsonl` 的 `wiener_agc` 数据根目录生成和 denoised V14/V5 回归。
3. 已完成 raw-vs-denoise 的 CER、RR、ASR 调用数、segment evidence 调用数、duration、CUDA peak 对比。
4. 已完成条件触发降噪离线搜索，固定候选为 `post_asr_blocked == true AND cmd_snr_db <= 10`。
5. 已完成 full A 与 locked-B stress 固定规则离线验证；下一步若继续推进，只能做真实在线 wiring 后的全量复跑。
6. 已完成 segment evidence 效率审计；二阶段精算有理论空间，但属于高风险优化，不能直接改默认。
7. 灰区救急只允许在固定压力子集上做触发率和耗时熔断验证，不允许全量默认启用。

## 4. 禁止事项

- 不把人工试听结论写成直接推理规则。
- 不把完整 dev 标签词典作为隐藏集接受信号。
- 不使用 `label`、`cer`、`ref_chars` 作为推理特征。
- 不默认全量 RNNoise/Wiener/SepFormer/TSE。
- 不用 A 集微小收益替换当前默认 profile。

## 5. 当前结论

V15 当前只是离线实验脚手架，价值是把灰区、降噪和效率实验变成可复现流程。它还不是新模型版本，也不能替代 V14/V5 默认链路。第一轮 raw-vs-denoise paired 实验已经证明：单纯 `wiener_agc` 不能全量默认启用；第二轮条件触发 replay 给出一个低触发率固定候选；第三轮 full A 固定规则验证方向正确但收益极小；第四轮 locked stress 固定验证无退化但也无收益；第五轮 segment evidence 审计说明存在理论效率空间但不能直接跳过。因此当前仍不建议接入默认链路，除非后续在线 wiring 复跑证明收益大于额外复杂度。
