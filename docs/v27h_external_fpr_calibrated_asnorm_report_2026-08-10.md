# XH-202615 V27h 外部 FPR 校准 AS-Norm 门禁报告

日期：2026-08-10T13:43:00.245672+00:00
候选：`V27h_external_fpr_calibrated_asnorm`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27H_FPR_CALIBRATED_ASNORM_KEEP_V5
```

V27h 只在外部 dev recipe 上按预注册 1% target-absent FPR 生成一个 presence threshold，并在阈值封存后对新物化的 external test 做一次验证。没有访问 Dataset A，也没有修改 ASR 或正式提交路径。

## 指标

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| calibration observed target-absent FPR | 0.000000 | <= 0.010000 |
| locked AS-Norm presence threshold | 2.486222757 | dev 后锁死 |
| test target-only presence rate | 0.968750 | >= 0.95 |
| test target-absent nonempty rate | 0.015625 | <= 0.01 |
| test target-present identity accuracy | 1.000000 | >= 0.90 |
| test target-present mean AS-Norm gap | 5.115395 | >= 0.50 |
| cluster bootstrap p | 0.000000 | < 0.05 |
| cluster bootstrap 95% CI | [4.773437, 5.449897] | lower > 0 |
| deterministic exact | True | true |
| test source path disjoint from V27g | True | true |

## 证据

- V27h receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27h_external_fpr_calibrated_asnorm_receipt.json`
- protocol freeze：`D:\XH-202615_V27h_external_fpr_calibrated_asnorm\protocol_freeze_receipt.json`
- calibration receipt：`D:\XH-202615_V27h_external_fpr_calibrated_asnorm\calibration\threshold_receipt.json`
- test raw receipt：`D:\XH-202615_V27h_external_fpr_calibrated_asnorm\raw\test\asnorm_raw_receipt.json`
- evaluated rows：`D:\XH-202615_V27h_external_fpr_calibrated_asnorm\evaluation\evaluated_rows.jsonl`，共 `192` 条
- failure rows：`D:\XH-202615_V27h_external_fpr_calibrated_asnorm\evaluation\failure_rows.jsonl`，共 `1` 条

V27h 失败时保留 V5，不进入 Dataset A shadow，并转入条件式 enrollment-conditioned TSE/PSE 预研；V27h 通过时也只允许进入一次 A blind shadow 准备，不自动改变正式提交默认策略。
