# XH-202615 V27g 对称 AS-Norm CAM++ 外部门禁报告

日期：2026-08-10  
候选：`V27g_external_campp_asnorm`  
默认提交：仍为 `run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27G_ASNORM_KEEP_V5
```

V27g 在固定 16 个 train-only CAM++ cohort 上使用预注册的对称 AS-Norm：enrollment 侧与 command 侧分别计算 cohort 均值/总体标准差，标准差下限为 0.01。所有阈值在推理前固定，未访问 Dataset A。

## 指标

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| target-only AS-Norm presence rate | 0.968750 | >= 0.95 |
| target-absent AS-Norm 非空率 | 0.031250 | <= 0.01 |
| target-present identity margin 区分率 | 0.984375 | >= 0.90 |
| target-present mean AS-Norm gap | 5.047264 | >= 0.50 |
| cluster bootstrap p | 0.000000 | < 0.05 |
| cluster bootstrap 95% CI | [4.593396, 5.463796] | 下界 > 0 |
| deterministic exact | True | 必须为 true |

## 逐条证据

- 评估：`D:\XH-202615_V27g_external_campp_asnorm\evaluation\evaluated_rows.jsonl`，共 `192` 条。
- 失败清单：`D:\XH-202615_V27g_external_campp_asnorm\evaluation\failure_rows.jsonl`，共 `4` 条。
- raw 不含 condition、target、speaker、reference 或 label 字段。

V27g 失败则保持 V5，不进入 Dataset A shadow，也不继续增加通用 ASR 候选。

- 权威 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27g_external_campp_asnorm_receipt.json`
- raw receipt：`D:\XH-202615_V27g_external_campp_asnorm\raw\asnorm_raw_receipt.json`
- protocol：`D:\XH-202615_V27g_external_campp_asnorm\protocol_freeze_receipt.json`
