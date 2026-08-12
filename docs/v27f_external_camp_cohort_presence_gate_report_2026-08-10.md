# XH-202615 V27f CAM++ 固定 cohort 目标存在性外部门禁报告

日期：2026-08-10  
候选：`V27f_external_camp_cohort_presence_gate`  
默认提交：仍为 `run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27F_COHORT_PRESENCE_KEEP_V5
```

V27f 在 V27e 的滑窗分数上增加了预注册的 16 个 train-only、与 test speaker disjoint 的
CAM++ cohort。目标存在性要求 `correct_top1 >= 0.34` 且 `correct_top1 - cohort_max >= 0.05`，
两个条件均在推理前固定，未用任何 A 集信息搜索。

## 指标

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| target-only presence rate | 0.968750 | >= 0.95 |
| target-absent 非空率 | 0.000000 | <= 0.01 |
| target-present cohort gap | 0.217417 | >= 0.05 |
| target-present 固定 margin 区分率 | 0.875000 | >= 0.90 |
| cluster bootstrap p | 0.000000 | < 0.05 |
| cluster bootstrap 95% CI | [0.182550, 0.251662] | 下界 > 0 |
| deterministic exact | True | 必须为 true |

## 逐条证据

- 评估：`D:\XH-202615_V27f_external_camp_cohort_presence_gate\evaluation\evaluated_rows.jsonl`，共 `192` 条。
- 失败清单：`D:\XH-202615_V27f_external_camp_cohort_presence_gate\evaluation\failure_rows.jsonl`，共 `16` 条。
- raw 不含 condition、target、speaker、reference 或 label 字段。

V27f 失败则不进入 Dataset A shadow，也不再增加通用 ASR 候选；V5 继续保持正式提交。

- 权威 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27f_external_camp_cohort_presence_gate_receipt.json`
- raw receipt：`D:\XH-202615_V27f_external_camp_cohort_presence_gate\raw\cohort_presence_raw_receipt.json`
- protocol：`D:\XH-202615_V27f_external_camp_cohort_presence_gate\protocol_freeze_receipt.json`
