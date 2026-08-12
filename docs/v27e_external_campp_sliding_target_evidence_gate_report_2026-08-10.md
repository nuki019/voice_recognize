# XH-202615 V27e CAM++ 滑窗目标人证据外部门禁报告

日期：2026-08-10  
候选：`V27e_external_campp_sliding_target_evidence`  
默认提交：仍为 `run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27E_CAMPP_SLIDING_EVIDENCE_KEEP_V5
```

V27e 不做波形重建、不替换 ASR，只用冻结 CAM++ enrollment 对固定 0.8 秒窗口、
0.4 秒步长的外部混合音频打分。raw 封存后才关联 recipe 条件和 speaker ID。

## 指标

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| target-only 正确 enrollment presence rate | 0.968750 | >= 0.95 |
| target-absent 正确 enrollment 非空率 | 0.031250 | <= 0.01 |
| target-absent 任一 enrollment 非空率 | 0.046875 | 诊断 |
| target-present correct-wrong top1 gap | 0.355772 | >= 0.05 |
| target-present 固定 margin 区分率 | 0.960938 | >= 0.90 |
| cluster bootstrap p | 0.000000 | < 0.05 |
| cluster bootstrap 95% CI | [0.317450, 0.392268] | 下界 > 0 |
| deterministic exact | True | 必须为 true |
| source hashes match | True | 必须为 true |

## 逐条证据

- 评估全量：`D:\XH-202615_V27e_external_campp_sliding_target_evidence\evaluation\evaluated_rows.jsonl`，共 `192` 条。
- 失败明细：`D:\XH-202615_V27e_external_campp_sliding_target_evidence\evaluation\failure_rows.jsonl`，共 `8` 条。
- `raw/campp_sliding_raw.jsonl` 不含 condition、target、speaker、reference 或 label 字段。

## 处理决定

若任一身份区分、target-absent 或确定性门禁失败，则不允许进入 Dataset A shadow，
也不再增加通用 ASR 候选；V5 继续作为正式提交基线。

- 权威 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27e_external_campp_sliding_target_evidence_gate_receipt.json`
- raw receipt：`D:\XH-202615_V27e_external_campp_sliding_target_evidence\raw\campp_sliding_raw_receipt.json`
- 协议冻结：`D:\XH-202615_V27e_external_campp_sliding_target_evidence\protocol_freeze_receipt.json`
