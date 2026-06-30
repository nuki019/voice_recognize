# XH-202615 V22e Online Batch Prefetch Audit

本文档记录 V22e research-only 在线批量预取审计。该路径只在显式传入 `--speaker-batch-prefetch true` 时启用，不修改 `run_final.ps1` 默认 `v5_post_block`。

口径说明：本报告的 final CER `0.437763` 是 V22e 审计口径，来自审计脚本直接调用 `src.infer`，未带 `run_final.ps1` 默认的 after-decision 词典参数。它只用于 sequential vs batch-prefetch 等价性和效率对照，不代表默认完整提交质量；默认完整提交口径记录为 CER `0.394029`、RR `0.930380`。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 本审计只验证 full speaker score 与 segment evidence 的 batch-prefetch 能否保持输出一致。
- ASR 仍按当前逐条策略执行，避免把本应拒识的样本额外送入 ASR。
- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计文件。
- 本审计不用于替代 `run_final.ps1` 默认提交指标。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| input jsonl | `datasetA\pos.jsonl` |
| limit | 0 |
| sequential rows | 1364 |
| batch rows | 1364 |
| content mismatch count | 0 |
| positive rows | 1364 |
| negative rows | 0 |
| same final CER | `True` |
| same RR | `True` |
| batch prefetch pairs | 2957 |
| batch supported | `True` |
| batch fallback | `none` |

## 3. Runtime

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| duration_s | 334.350 | 335.612 |
| RTF | 0.095581 | 0.095942 |
| cuda peak allocated MB | 1000.207 | 996.527 |
| cuda peak reserved MB | 1066.000 | 1150.000 |

- duration saving ratio: `-0.003774`。

Metric consistency:

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| final CER | 0.437763 | 0.437763 |

## 4. 判定

- 当前判定：`online_batch_prefetch_output_equivalent_runtime_gate_not_met`。
- 若输出不一致，不能继续扩大到 Full A。
- 若输出一致但 runtime 未达到 `>=5%` 节省，只能保留为 research-only，不得宣传为效率成果。
