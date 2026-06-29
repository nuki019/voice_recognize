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

## 3. 下一步固定顺序

1. 已完成 `work/grayzone_pressure/pos.jsonl` 和 `neg.jsonl` 的 raw V14/V5 默认链路回归。
2. 已完成完整 `work/grayzone_pressure/all.jsonl` 的 `wiener_agc` 数据根目录生成和 denoised V14/V5 回归。
3. 已完成 raw-vs-denoise 的 CER、RR、ASR 调用数、segment evidence 调用数、duration、CUDA peak 对比。
4. 当前 `wiener_agc` 不满足“压力子集 CER 降低且 RR 不退化”，因此不扩大到 full A 默认验证。
5. 下一步若继续灰区方向，应优先做低 SNR/灰区触发条件和耗时熔断，不做全量前端降噪。
6. 灰区救急只允许在固定压力子集上做触发率和耗时熔断验证，不允许全量默认启用。

## 4. 禁止事项

- 不把人工试听结论写成直接推理规则。
- 不把完整 dev 标签词典作为隐藏集接受信号。
- 不使用 `label`、`cer`、`ref_chars` 作为推理特征。
- 不默认全量 RNNoise/Wiener/SepFormer/TSE。
- 不用 A 集微小收益替换当前默认 profile。

## 5. 当前结论

V15 当前只是离线实验脚手架，价值是把灰区、降噪和效率实验变成可复现流程。它还不是新模型版本，也不能替代 V14/V5 默认链路。第一轮 raw-vs-denoise paired 实验已经证明：单纯 `wiener_agc` 不能全量默认启用；它最多作为低 SNR/灰区条件触发候选继续小规模验证。
