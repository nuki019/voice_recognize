# XH-202615 V15 条件触发降噪 Gate Review

本文档合并 `acoustic grayzone`、Full A 与 locked stress 的固定降噪证据。它只审查是否值得进入下一阶段，不修改默认 `run_final.ps1`，也不把 `wiener_agc` 接入正式提交链路。

## 1. FAQ 边界

- A 集是开发集，最终入围看 B 集、提交脚本核查和效率。
- CER 40%、RR 40%、效率 20%；推理时间和内存都要计入最终考虑。
- 正样本误拒按删除错误计入 CER；负样本非空输出计为 false accept。
- 最终 JSON 不应额外加入 RR、内存、`label`、`cer`、`ref_chars` 等本地字段。
- 唤醒音频不执行识别，统计的是待识别命令音频结果。

## 2. 证据矩阵

| Dataset | Rule | ΔCER | ΔRR | Trigger Rate | Changed | Runtime Overhead | Role | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `acoustic_grayzone_full_denoise` | wiener_agc on all fixed acoustic grayzone samples | -0.035533 | 0.266667 | 1.000000 | 37 | 0.194519 | pressure_signal_only | needs_full_a_validation |
| `full_a_fixed_rule` | post_asr_blocked == true AND cmd_snr_db <= 10 | -0.001577 | 0.000000 | 0.003264 | 3 | 0.006240 | fixed_rule_validation | hold_for_independent_validation |
| `locked_stress_fixed_rule` | post_asr_blocked == true AND cmd_snr_db <= 10 | 0.000000 | 0.000000 | 0.011667 | 0 | 0.022910 | fixed_rule_validation | passes_fixed_stress_gate_pending_online_wiring |

## 3. Gate 判断

| Gate | acoustic grayzone | full A | locked stress |
| --- | --- | --- | --- |
| `cer_non_regression` | pass | pass | pass |
| `rr_non_regression` | pass | pass | pass |
| `trigger_rate_ok` | fail | pass | pass |
| `runtime_overhead_ok` | fail | pass | pass |

## 4. 结论

- 默认提交策略：`keep_v5_post_block`。
- 条件降噪候选状态：`offline_candidate_passes_metric_gates_pending_online_wiring`。
- `acoustic grayzone` 的全量降噪结果说明前端处理有真实信号，但它是困难子集，不是 full A 或 B 集分布。
- Full A 固定规则收益很小，来自少数触发样本；locked stress 无退化但也无收益。
- 因此当前只能进入“可选在线 wiring 实验”阶段，不能替换默认 `v5_post_block`。

## 5. 下一步固定执行

1. 若继续推进，只能实现一个非默认 profile，例如 `v15_conditional_denoise_online`，规则固定为 `post_asr_blocked == true AND cmd_snr_db <= 10`。
2. online wiring 后必须重跑 full A 与 locked stress，且不得重新调阈值。
3. 验收必须同时报告 CER、RR、触发率、总耗时、RTF、CUDA peak、ASR calls、segment evidence calls 和失败样本。
4. 如果 online 结果相对 raw V5 的 CER/RR 漂移超过门禁，或耗时增幅超过 10%，保持 research-only。
