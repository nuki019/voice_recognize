# XH-202615 A 集错误审计与失败样本追踪

本文档由 `python -m src.a_set_error_audit` 基于已有 full-A error CSV 生成，不重新跑模型、不修改阈值、不把人工试听结论写入推理规则。

## 1. 审计原则

- 正样本只按 CER 计分；正样本被拒识会按删除错误计入 CER。
- 负样本只按 RR 计分；负样本输出非空文本即视为 false accept。
- `run_final.ps1 -WithLabel -ErrorCsv ...` 会自动生成同名前缀的 `_metric_failures.csv`。
- `python -m src.evaluate ... --failure-csv ...` 可对已有 submission JSON 生成同样口径的失败清单。
- 每个 profile 都输出 `metric_failures_<profile>.csv`，逐条记录本次 CER/RR 失败样本。
- 多个 profile 都跑不过或决策相互冲突的样本统一写入 `common_error_samples.csv`。
- `listen_review_samples.csv` 只作为后续人工试听队列，不直接作为规则调参依据。
- `label`、`cer`、`ref_chars` 只用于本地 A 集审计，不允许进入正式提交 JSON 或推理特征。

## 2. Profile 指标汇总

| Profile | Pos rows | Neg rows | CER | RR | 近似质量分 | 正样本误拒 | 负样本误接受 | 指标失败行 | 拒识行 | 指标来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v2_safe | 1364 | 474 | 0.402019 | 0.898734 | 0.598686 | 341 | 48 | 692 | 767 | experiment_matrix |
| v42_balanced | 1364 | 474 | 0.389403 | 0.898734 | 0.603732 | 295 | 48 | 669 | 721 | experiment_matrix |
| v5_post_block | 1364 | 474 | 0.396131 | 0.930380 | 0.613700 | 312 | 33 | 659 | 753 | experiment_matrix |
| v12_text_postprocess | 1364 | 474 | 0.395606 | 0.930380 | 0.613910 | 312 | 33 | 658 | 753 | error_csv_recomputed |
| v13_numeric_normalization | 1364 | 474 | 0.394449 | 0.930380 | 0.614372 | 312 | 33 | 654 | 753 | error_csv_recomputed |
| v14_domain_corrections | 1364 | 474 | 0.394029 | 0.930380 | 0.614540 | 312 | 33 | 652 | 753 | error_csv_recomputed |
| v9_slot | 1364 | 474 | 0.401493 | 0.936709 | 0.614086 | 315 | 30 | 658 | 759 | error_csv_recomputed |

## 3. 输出文件

- `audit_rows_v2_safe`: `outputs\audit_rows_v2_safe.csv`
- `reject_samples_v2_safe`: `outputs\reject_samples_v2_safe.csv`
- `metric_failures_v2_safe`: `outputs\metric_failures_v2_safe.csv`
- `audit_rows_v42_balanced`: `outputs\audit_rows_v42_balanced.csv`
- `reject_samples_v42_balanced`: `outputs\reject_samples_v42_balanced.csv`
- `metric_failures_v42_balanced`: `outputs\metric_failures_v42_balanced.csv`
- `audit_rows_v5_post_block`: `outputs\audit_rows_v5_post_block.csv`
- `reject_samples_v5_post_block`: `outputs\reject_samples_v5_post_block.csv`
- `metric_failures_v5_post_block`: `outputs\metric_failures_v5_post_block.csv`
- `audit_rows_v12_text_postprocess`: `outputs\audit_rows_v12_text_postprocess.csv`
- `reject_samples_v12_text_postprocess`: `outputs\reject_samples_v12_text_postprocess.csv`
- `metric_failures_v12_text_postprocess`: `outputs\metric_failures_v12_text_postprocess.csv`
- `audit_rows_v13_numeric_normalization`: `outputs\audit_rows_v13_numeric_normalization.csv`
- `reject_samples_v13_numeric_normalization`: `outputs\reject_samples_v13_numeric_normalization.csv`
- `metric_failures_v13_numeric_normalization`: `outputs\metric_failures_v13_numeric_normalization.csv`
- `audit_rows_v14_domain_corrections`: `outputs\audit_rows_v14_domain_corrections.csv`
- `reject_samples_v14_domain_corrections`: `outputs\reject_samples_v14_domain_corrections.csv`
- `metric_failures_v14_domain_corrections`: `outputs\metric_failures_v14_domain_corrections.csv`
- `audit_rows_v9_slot`: `outputs\audit_rows_v9_slot.csv`
- `reject_samples_v9_slot`: `outputs\reject_samples_v9_slot.csv`
- `metric_failures_v9_slot`: `outputs\metric_failures_v9_slot.csv`
- `common_error_samples`: `outputs\common_error_samples.csv`
- `listen_review_samples`: `outputs\listen_review_samples.csv`
- `summary_json`: `outputs\a_set_error_audit_summary.json`

## 4. 失败样本解释

- `metric_failures_<profile>.csv` 是每次计算 CER/RR 后的主追踪文件。
- `positive_false_reject`：正样本被拒识，直接增加 CER 删除错误。
- `positive_transcription_error`：正样本未拒识但文本与本地标签不一致，直接增加 CER。
- `negative_false_accept`：负样本输出了非空文本，直接降低 RR。
- `reject_samples_<profile>.csv` 只表示被拒识样本集合，不等同于指标失败集合。

## 5. 共错与试听队列

- 共错/分歧样本数：`699`。
- 人工试听队列：Top `80` 已写入 `outputs\listen_review_samples.csv`。
- 试听时只需要粗略判断失败原因，例如低音量、噪声、重叠语音、方言发音、广播/独白干扰等。
- 试听结论先进入统一汇总，不直接改阈值；只有跨 profile 稳定失败的类别才进入下一阶段方案。

### Top 20 试听样本

| Rank | ID | Split | Type | Failed profiles | Passed profiles | Priority | Reason |
| ---: | --- | --- | --- | --- | --- | ---: | --- |
| 1 | pos/cmd_118.wav | pos | positive_false_reject | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | v2_safe;v42_balanced | 178.0 | positive false reject hurts CER directly; multiple profiles fail; baseline decision differs from another profile; low segment mean on positive sample; long positive text near post-block rule |
| 2 | pos/cmd_126.wav | pos | positive_false_reject | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | v2_safe;v42_balanced | 178.0 | positive false reject hurts CER directly; multiple profiles fail; baseline decision differs from another profile; low segment mean on positive sample; long positive text near post-block rule |
| 3 | pos/cmd_2177.wav | pos | positive_false_reject | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | v2_safe;v42_balanced | 178.0 | positive false reject hurts CER directly; multiple profiles fail; baseline decision differs from another profile; low segment mean on positive sample; long positive text near post-block rule |
| 4 | pos/cmd_273.wav | pos | positive_false_reject | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | v2_safe;v42_balanced | 178.0 | positive false reject hurts CER directly; multiple profiles fail; baseline decision differs from another profile; low segment mean on positive sample; long positive text near post-block rule |
| 5 | pos/cmd_336.wav | pos | positive_false_reject | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | v2_safe;v42_balanced | 178.0 | positive false reject hurts CER directly; multiple profiles fail; baseline decision differs from another profile; low segment mean on positive sample; long positive text near post-block rule |
| 6 | neg/cmd_1023.wav | neg | negative_false_accept | v2_safe;v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections | v9_slot | 165.0 | negative false accept hurts RR directly; multiple profiles fail; baseline decision differs from another profile |
| 7 | neg/cmd_5010.wav | neg | negative_false_accept | v2_safe;v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections | v9_slot | 165.0 | negative false accept hurts RR directly; multiple profiles fail; baseline decision differs from another profile |
| 8 | neg/cmd_5058.wav | neg | negative_false_accept | v2_safe;v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections | v9_slot | 165.0 | negative false accept hurts RR directly; multiple profiles fail; baseline decision differs from another profile |
| 9 | pos/cmd_2237.wav | pos | positive_false_reject | v2_safe;v42_balanced;v5_post_block;v12_text_postprocess;v9_slot | v13_numeric_normalization;v14_domain_corrections | 165.0 | positive false reject hurts CER directly; multiple profiles fail; baseline decision differs from another profile |
| 10 | pos/cmd_2383.wav | pos | positive_false_reject | v2_safe | v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 133.0 | positive false reject hurts CER directly; baseline decision differs from another profile; low segment mean on positive sample |
| 11 | pos/cmd_2509.wav | pos | positive_false_reject | v2_safe | v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 133.0 | positive false reject hurts CER directly; baseline decision differs from another profile; low segment mean on positive sample |
| 12 | pos/cmd_2521.wav | pos | positive_false_reject | v2_safe | v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 133.0 | positive false reject hurts CER directly; baseline decision differs from another profile; low segment mean on positive sample |
| 13 | pos/cmd_313.wav | pos | positive_false_reject | v2_safe | v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 133.0 | positive false reject hurts CER directly; baseline decision differs from another profile; low segment mean on positive sample |
| 14 | pos/cmd_110.wav | pos | positive_false_reject | v9_slot | v2_safe;v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections | 130.0 | positive false reject hurts CER directly; baseline decision differs from another profile; long positive text near post-block rule |
| 15 | pos/cmd_33.wav | pos | positive_false_reject | v9_slot | v2_safe;v42_balanced;v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections | 130.0 | positive false reject hurts CER directly; baseline decision differs from another profile; long positive text near post-block rule |
| 16 | neg/cmd_1024.wav | neg | negative_false_accept | v2_safe;v42_balanced | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 125.0 | negative false accept hurts RR directly; baseline decision differs from another profile |
| 17 | neg/cmd_5019.wav | neg | negative_false_accept | v2_safe;v42_balanced | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 125.0 | negative false accept hurts RR directly; baseline decision differs from another profile |
| 18 | neg/cmd_5039.wav | neg | negative_false_accept | v2_safe;v42_balanced | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 125.0 | negative false accept hurts RR directly; baseline decision differs from another profile |
| 19 | neg/cmd_5041.wav | neg | negative_false_accept | v2_safe;v42_balanced | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 125.0 | negative false accept hurts RR directly; baseline decision differs from another profile |
| 20 | neg/cmd_5107.wav | neg | negative_false_accept | v2_safe;v42_balanced | v5_post_block;v12_text_postprocess;v13_numeric_normalization;v14_domain_corrections;v9_slot | 125.0 | negative false accept hurts RR directly; baseline decision differs from another profile |

## 6. 后续使用方式

1. 每次 full-A 或 stress 计算 CER/RR 后，先保留对应 error CSV。
2. 若通过 `run_final.ps1 -WithLabel -ErrorCsv ...` 推理，本轮失败样本会自动落在 `_metric_failures.csv`。
3. 若只评估已有 JSON，使用 `python -m src.evaluate ... --failure-csv ...` 单独生成失败清单。
4. 对多个 profile 做汇总时，重新运行 `python -m src.a_set_error_audit --listen-limit 80`。
5. 运行 `python -m src.summarize_failure_cases` 生成跨模型失败分桶和下一步优化依据。
6. 查看 `metric_failures_<profile>.csv` 定位单模型失败样本。
7. 查看 `common_error_samples.csv` 定位多模型共同失败样本。
8. 现有计划完成后，把这些失败样本和人工粗听原因合并成下一轮计划依据。
