# XH-202615 A 集灰区声学 Replay Runbook

本文档由 `python -m src.build_grayzone_acoustic_replay_runbook` 生成，用于把固定 acoustic gray-zone manifest 转成可执行实验矩阵。它不修改默认 `run_final.ps1`，不调整 V5 post-block 阈值，也不把降噪或灰区救援接入正式提交链路。

## 1. FAQ 与提交边界

- A 集只用于开发和调参，不决定最终入围；最终仍看 B 集、提交脚本核查和效率。
- 正样本只计 CER，错误拒识按删除错误计入 CER。
- 负样本只计 RR，输出非空内容即 false accept。
- 最终 JSON 不应包含 `label`、`cer`、`ref_chars`、RR、内存占用等本地字段；本 runbook 的 `-WithLabel` 仅用于本地评估。
- 唤醒音频只作为说话人/条件证据，不执行识别；统计的是待识别音频结果。

## 2. 固定输入

- manifest summary：`outputs/grayzone_acoustic_candidate_manifest_summary.json`
- data root：`datasetA`
- selected rows：`120`

### Split 统计

| Split | Count |
| --- | ---: |
| `neg` | 30 |
| `pos` | 90 |

### 分组统计

| Group | Total | Pos | Neg |
| --- | ---: | ---: | ---: |
| `denoise_or_asr` | 30 | 30 | 0 |
| `grayzone_rescue` | 30 | 30 | 0 |
| `rr_guard` | 30 | 0 | 30 |
| `target_consistency` | 30 | 30 | 0 |

## 3. 验收门禁

1. V2、V4.2、V5 必须在同一 manifest 上 paired 对比。
2. 每次 CER/RR 计算必须保留 `ErrorCsv` 和自动生成的 `_metric_failures.csv`。
3. `wiener_agc` 或其他前端降噪若正样本 CER 变差，不得进入默认链路，即使 RR 改善。
4. 若触发型流程耗时增幅超过 10%，或 group probe 只在小样本有效，不得替换 V5。
5. 任何结果只能写成 A 集/固定压力集开发结论，不能声明 B 集有效。

## 4. 执行矩阵

| Stage | Command ID | Purpose | Gate |
| --- | --- | --- | --- |
| `baseline_profile_replay` | `run_v2_safe_pos` | Run v2_safe on fixed gray-zone acoustic pos manifest. | V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only. |
| `baseline_profile_replay` | `run_v2_safe_neg` | Run v2_safe on fixed gray-zone acoustic neg manifest. | V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only. |
| `baseline_profile_replay` | `run_v42_balanced_pos` | Run v42_balanced on fixed gray-zone acoustic pos manifest. | V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only. |
| `baseline_profile_replay` | `run_v42_balanced_neg` | Run v42_balanced on fixed gray-zone acoustic neg manifest. | V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only. |
| `baseline_profile_replay` | `run_v5_post_block_pos` | Run v5_post_block on fixed gray-zone acoustic pos manifest. | V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only. |
| `baseline_profile_replay` | `run_v5_post_block_neg` | Run v5_post_block on fixed gray-zone acoustic neg manifest. | V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only. |
| `denoise_prepare` | `prepare_wiener_agc` | Prepare wiener_agc command-audio copies for offline raw-vs-denoise replay. | Audio-quality statistics are not CER/RR evidence; denoise remains offline until paired replay passes. |
| `denoise_v5_replay` | `run_wiener_agc_v5_pos` | Run V5 on wiener_agc audio for pos samples. | Denoised V5 must not improve RR by sacrificing positive CER beyond the fixed acceptance gate. |
| `denoise_v5_replay` | `run_wiener_agc_v5_neg` | Run V5 on wiener_agc audio for neg samples. | Denoised V5 must not improve RR by sacrificing positive CER beyond the fixed acceptance gate. |
| `denoise_paired_evaluation` | `evaluate_raw_vs_denoise_v5` | Compare raw V5 and denoised V5 on the same acoustic gray-zone manifests. | Only promote to the next validation stage if CER does not regress and RR/runtime gates hold. |
| `runtime_audit` | `audit_grayzone_acoustic_runtime` | Summarize runtime, RTF, memory, ASR calls, and segment evidence calls for the replay matrix. | Efficiency is part of the final score; report runtime even for local A-set experiments. |
| `group_probe` | `run_v5_denoise_or_asr_pos` | Run V5 on denoise_or_asr/pos subgroup for failure attribution. | Subgroup probes are diagnostic only and must not replace full manifest or full A validation. |
| `group_probe` | `run_v5_grayzone_rescue_pos` | Run V5 on grayzone_rescue/pos subgroup for failure attribution. | Subgroup probes are diagnostic only and must not replace full manifest or full A validation. |
| `group_probe` | `run_v5_rr_guard_neg` | Run V5 on rr_guard/neg subgroup for failure attribution. | Subgroup probes are diagnostic only and must not replace full manifest or full A validation. |
| `group_probe` | `run_v5_target_consistency_pos` | Run V5 on target_consistency/pos subgroup for failure attribution. | Subgroup probes are diagnostic only and must not replace full manifest or full A validation. |

## 5. 完整命令

### run_v2_safe_pos

Run v2_safe on fixed gray-zone acoustic pos manifest.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_v2_safe_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v2_safe_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v2_safe_pos_runtime.json' `
  -Profile v2_safe `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v2_safe_pos_submission.json;outputs/grayzone_acoustic_v2_safe_pos_errors.csv;outputs/grayzone_acoustic_v2_safe_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_v2_safe_pos_runtime.json`

### run_v2_safe_neg

Run v2_safe on fixed gray-zone acoustic neg manifest.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\neg.jsonl' `
  -Output 'outputs/grayzone_acoustic_v2_safe_neg_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v2_safe_neg_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v2_safe_neg_runtime.json' `
  -Profile v2_safe `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v2_safe_neg_submission.json;outputs/grayzone_acoustic_v2_safe_neg_errors.csv;outputs/grayzone_acoustic_v2_safe_neg_errors_metric_failures.csv;outputs/grayzone_acoustic_v2_safe_neg_runtime.json`

### run_v42_balanced_pos

Run v42_balanced on fixed gray-zone acoustic pos manifest.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_v42_balanced_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v42_balanced_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v42_balanced_pos_runtime.json' `
  -Profile v42_balanced `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v42_balanced_pos_submission.json;outputs/grayzone_acoustic_v42_balanced_pos_errors.csv;outputs/grayzone_acoustic_v42_balanced_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_v42_balanced_pos_runtime.json`

### run_v42_balanced_neg

Run v42_balanced on fixed gray-zone acoustic neg manifest.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\neg.jsonl' `
  -Output 'outputs/grayzone_acoustic_v42_balanced_neg_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v42_balanced_neg_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v42_balanced_neg_runtime.json' `
  -Profile v42_balanced `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v42_balanced_neg_submission.json;outputs/grayzone_acoustic_v42_balanced_neg_errors.csv;outputs/grayzone_acoustic_v42_balanced_neg_errors_metric_failures.csv;outputs/grayzone_acoustic_v42_balanced_neg_runtime.json`

### run_v5_post_block_pos

Run v5_post_block on fixed gray-zone acoustic pos manifest.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_v5_post_block_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v5_post_block_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v5_post_block_pos_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v5_post_block_pos_submission.json;outputs/grayzone_acoustic_v5_post_block_pos_errors.csv;outputs/grayzone_acoustic_v5_post_block_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_v5_post_block_pos_runtime.json`

### run_v5_post_block_neg

Run v5_post_block on fixed gray-zone acoustic neg manifest.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\neg.jsonl' `
  -Output 'outputs/grayzone_acoustic_v5_post_block_neg_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v5_post_block_neg_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v5_post_block_neg_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v5_post_block_neg_submission.json;outputs/grayzone_acoustic_v5_post_block_neg_errors.csv;outputs/grayzone_acoustic_v5_post_block_neg_errors_metric_failures.csv;outputs/grayzone_acoustic_v5_post_block_neg_runtime.json`

### prepare_wiener_agc

Prepare wiener_agc command-audio copies for offline raw-vs-denoise replay.

```powershell
python -m src.frontend_denoise `
  --data-root 'datasetA' `
  --input-jsonl 'work\grayzone_acoustic_candidates\all.jsonl' `
  --output-data-root 'work/denoise_wiener_agc_grayzone_acoustic_datasetA' `
  --output-jsonl 'work\denoise_wiener_agc_grayzone_acoustic\all.jsonl' `
  --mode wiener_agc `
  --apply-to cmd `
  --report-csv 'outputs/grayzone_acoustic_wiener_agc_prepare_report.csv' `
  --summary-json 'outputs/grayzone_acoustic_wiener_agc_prepare_summary.json'
```

预期输出：`work\denoise_wiener_agc_grayzone_acoustic\all.jsonl;outputs/grayzone_acoustic_wiener_agc_prepare_report.csv;outputs/grayzone_acoustic_wiener_agc_prepare_summary.json`

### run_wiener_agc_v5_pos

Run V5 on wiener_agc audio for pos samples.

```powershell
.\run_final.ps1 `
  -DataRoot 'work/denoise_wiener_agc_grayzone_acoustic_datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_submission.json;outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_errors.csv;outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_runtime.json`

### run_wiener_agc_v5_neg

Run V5 on wiener_agc audio for neg samples.

```powershell
.\run_final.ps1 `
  -DataRoot 'work/denoise_wiener_agc_grayzone_acoustic_datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\neg.jsonl' `
  -Output 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_submission.json;outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_errors.csv;outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_errors_metric_failures.csv;outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_runtime.json`

### evaluate_raw_vs_denoise_v5

Compare raw V5 and denoised V5 on the same acoustic gray-zone manifests.

```powershell
python -m src.evaluate_denoise_ablation `
  --data-root 'datasetA' `
  --pos-jsonl 'work\grayzone_acoustic_candidates\pos.jsonl' `
  --neg-jsonl 'work\grayzone_acoustic_candidates\neg.jsonl' `
  --raw-pos-submission 'outputs/grayzone_acoustic_v5_post_block_pos_submission.json' `
  --raw-neg-submission 'outputs/grayzone_acoustic_v5_post_block_neg_submission.json' `
  --denoise-pos-submission 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_submission.json' `
  --denoise-neg-submission 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_submission.json' `
  --raw-pos-runtime 'outputs/grayzone_acoustic_v5_post_block_pos_runtime.json' `
  --raw-neg-runtime 'outputs/grayzone_acoustic_v5_post_block_neg_runtime.json' `
  --denoise-pos-runtime 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_runtime.json' `
  --denoise-neg-runtime 'outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_runtime.json' `
  --prepare-summary 'outputs/grayzone_acoustic_wiener_agc_prepare_summary.json' `
  --changes-csv 'outputs/grayzone_acoustic_wiener_agc_ablation_changes.csv' `
  --summary-json 'outputs/grayzone_acoustic_wiener_agc_ablation_summary.json' `
  --report-md 'docs/a_set_grayzone_acoustic_wiener_agc_ablation.md'
```

预期输出：`outputs/grayzone_acoustic_wiener_agc_ablation_changes.csv;outputs/grayzone_acoustic_wiener_agc_ablation_summary.json;docs/a_set_grayzone_acoustic_wiener_agc_ablation.md`

### audit_grayzone_acoustic_runtime

Summarize runtime, RTF, memory, ASR calls, and segment evidence calls for the replay matrix.

```powershell
python -m src.runtime_audit `
  --run v2_safe_pos=outputs/grayzone_acoustic_v2_safe_pos_runtime.json `
  --run v2_safe_neg=outputs/grayzone_acoustic_v2_safe_neg_runtime.json `
  --run v42_balanced_pos=outputs/grayzone_acoustic_v42_balanced_pos_runtime.json `
  --run v42_balanced_neg=outputs/grayzone_acoustic_v42_balanced_neg_runtime.json `
  --run v5_post_block_pos=outputs/grayzone_acoustic_v5_post_block_pos_runtime.json `
  --run v5_post_block_neg=outputs/grayzone_acoustic_v5_post_block_neg_runtime.json `
  --run wiener_agc_v5_pos=outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_runtime.json `
  --run wiener_agc_v5_neg=outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_runtime.json `
  --output-csv 'outputs/grayzone_acoustic_runtime_audit.csv' `
  --summary-output 'outputs/grayzone_acoustic_runtime_audit_summary.json' `
  --report-md 'docs/a_set_grayzone_acoustic_runtime_audit.md'
```

预期输出：`outputs/grayzone_acoustic_runtime_audit.csv;outputs/grayzone_acoustic_runtime_audit_summary.json;docs/a_set_grayzone_acoustic_runtime_audit.md`

### run_v5_denoise_or_asr_pos

Run V5 on denoise_or_asr/pos subgroup for failure attribution.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\denoise_or_asr_pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_submission.json;outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_errors.csv;outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_v5_post_block_denoise_or_asr_pos_runtime.json`

### run_v5_grayzone_rescue_pos

Run V5 on grayzone_rescue/pos subgroup for failure attribution.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\grayzone_rescue_pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_submission.json;outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_errors.csv;outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_v5_post_block_grayzone_rescue_pos_runtime.json`

### run_v5_rr_guard_neg

Run V5 on rr_guard/neg subgroup for failure attribution.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\rr_guard_neg.jsonl' `
  -Output 'outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_submission.json;outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_errors.csv;outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_errors_metric_failures.csv;outputs/grayzone_acoustic_v5_post_block_rr_guard_neg_runtime.json`

### run_v5_target_consistency_pos

Run V5 on target_consistency/pos subgroup for failure attribution.

```powershell
.\run_final.ps1 `
  -DataRoot 'datasetA' `
  -InputJsonl 'work\grayzone_acoustic_candidates\target_consistency_pos.jsonl' `
  -Output 'outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_submission.json' `
  -ErrorCsv 'outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_errors.csv' `
  -RuntimeReport 'outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_runtime.json' `
  -Profile v5_post_block `
  -WithLabel
```

预期输出：`outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_submission.json;outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_errors.csv;outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_errors_metric_failures.csv;outputs/grayzone_acoustic_v5_post_block_target_consistency_pos_runtime.json`
