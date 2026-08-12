# XH-202615 V27d 相位一致重建外部门禁报告

日期：2026-08-10  
候选：`V27d_phase_consistent_conditioned_pse`  
默认提交：仍为 `run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27D_PHASE_SYNTHESIS_KEEP_V5
```

V27d 只替换 V27c 的波形重建为解析式 Hann overlap-add，模型、CAM++ enrollment、
recipe、seed 和任何阈值均未改变。全部证据来自外部 AISHELL-3，未访问 Dataset A，
未导入 `src.infer`，未修改正式提交路径。

## 结果

| 指标 | seed 20260810 | seed 20260811 | 门禁 |
| --- | ---: | ---: | --- |
| target-only clean CER | 0.180473 | 0.180473 | 参考 |
| target-only enhanced CER | 0.615385 | 0.594675 | 退化 < 0.005，失败 |
| target-only 错误变化 | +147 | +140 | 失败 |
| mixture 相对 CER 变化 | -13.15% | -11.05% | >= 15%，失败 |
| target-absent 非空率 | 0.859 | 0.844 | <= 0.01，失败 |
| paired bootstrap p | 1.000 | 1.000 | < 0.05，失败 |
| deterministic exact | 通过 | 通过 | 必须通过 |
| source hashes | 通过 | 通过 | 必须通过 |

## 失败原因

1. 相位一致重建没有修复 V27c 的目标保持问题，target-only 音频仍被严重失真。
2. target-absent 输出仍大量非空，不能作为拒识安全旁路。
3. 混合场景相对 CER 变化为负，统计检验不支持收益。
4. 因此不进入 Dataset A shadow，也不增加通用 ASR 候选。

## 封存产物

- 权威 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27d_phase_consistent_pse_gate_receipt.json`
- 历史评估 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27d_external_pse_gate_receipt_corrected.json`（保留，不覆盖）
- raw：`D:\XH-202615_V27d_phase_consistent_pse\raw_test\pse_raw.jsonl`
- 逐条评估：`D:\XH-202615_V27d_phase_consistent_pse\evaluation_corrected_v2\evaluated_rows.jsonl`
- 失败明细：`D:\XH-202615_V27d_phase_consistent_pse\evaluation_corrected_v2\failure_rows.jsonl`

下一条允许路线是外部-only CAM++ 滑窗 target evidence/target-mask 预研；不合成波形、
不调用 ASR，先验证 enrollment 是否能在帧级区分目标、错误 enrollment 和 target absent。
