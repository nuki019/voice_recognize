# XH-202615 V27i 条件式 HMM/Viterbi Target Mask 外部门禁报告

日期：2026-08-10T13:55:28.459165+00:00
候选：`V27i_conditional_hmm_target_mask`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27I_HMM_TARGET_MASK_KEEP_V5
```

V27i 只验证固定参数的 enrollment-conditioned CAM++ 窗口证据经 HMM/Viterbi 平滑后的目标轨因果性。新 test 同时避开 V27g 和 V27h 的 payload 路径；没有运行 ASR、没有合成增强音频，也没有访问 Dataset A。

## 指标

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| target-only presence rate | 0.937500 | >= 0.95 |
| target-absent nonempty rate | 0.000000 | <= 0.01 |
| target-present identity accuracy | 0.664062 | >= 0.90 |
| target-present mean ratio gap | 0.507478 | >= 0.05 |
| cluster bootstrap p | 0.000000 | < 0.05 |
| cluster bootstrap 95% CI | [0.451685, 0.568305] | lower > 0 |
| deterministic exact | True | true |
| source path disjoint | True | true |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27i_conditional_hmm_target_mask_receipt.json`
- protocol freeze：`D:\XH-202615_V27i_conditional_hmm_target_mask\protocol_freeze_receipt.json`
- raw receipt：`D:\XH-202615_V27i_conditional_hmm_target_mask\raw\hmm_raw_receipt.json`
- evaluated rows：`D:\XH-202615_V27i_conditional_hmm_target_mask\evaluation\evaluated_rows.jsonl`，共 `192` 条
- failure rows：`D:\XH-202615_V27i_conditional_hmm_target_mask\evaluation\failure_rows.jsonl`，共 `43` 条

若门禁失败，停止继续增加通用 ASR、普通分离或阈值变体；若门禁通过，也只进入条件式 TSE 的 A shadow 准备，不改变 V5 默认提交。
