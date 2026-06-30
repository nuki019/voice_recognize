# XH-202615 V22e Online Batch Prefetch Audit

本文档记录 V22e research-only 在线批量预取审计。该路径只在显式传入 `--speaker-batch-prefetch true` 时启用，不修改 `run_final.ps1` 默认 `v5_post_block`。

口径说明：本报告的 CER/RR 来自审计脚本直接调用 `src.infer` 的 V22e 审计口径，未带 `run_final.ps1` 默认的 `--command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision`。这些数值只用于 sequential vs batch-prefetch 等价性和效率对照，不代表默认完整提交质量；当前默认完整提交口径记录为 CER `0.394029`、RR `0.930380`。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 本审计只验证 full speaker score 与 segment evidence 的 batch-prefetch 能否保持输出一致。
- ASR 仍按当前逐条策略执行，避免把本应拒识的样本额外送入 ASR。
- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计文件。
- 本审计不用于替代 `run_final.ps1` 默认提交指标。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| input jsonl | `outputs/stress_eval_pos_locked_b.jsonl` |
| limit | 0 |
| sequential rows | 900 |
| batch rows | 900 |
| content mismatch count | 0 |
| positive rows | 900 |
| negative rows | 0 |
| same final CER | `True` |
| same RR | `True` |
| batch prefetch pairs | 1935 |
| batch supported | `True` |
| batch fallback | `none` |

## 3. Runtime

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| duration_s | 218.759 | 216.052 |
| RTF | 0.059097 | 0.058366 |
| cuda peak allocated MB | 991.344 | 990.693 |
| cuda peak reserved MB | 1058.000 | 1150.000 |
| process RSS avg MB | 4156.684 | 4000.169 |
| process RSS max MB | 4452.695 | 4456.543 |
| nvidia-smi GPU util avg % | 18.636 | 18.706 |
| nvidia-smi GPU util max % | 23.000 | 26.000 |
| nvidia-smi GPU memory used avg MB | 3680.318 | 3711.119 |
| nvidia-smi GPU memory used max MB | 4041.000 | 4148.000 |

- duration saving ratio: `0.012373`。
- monitor sample count: sequential `132`, batch-prefetch `126`。

Metric consistency:

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| final CER | 0.765415 | 0.765415 |

## 4. 判定

- 当前判定：`online_batch_prefetch_output_equivalent_runtime_gate_not_met`。
- 若输出不一致，不能继续扩大到 Full A。
- 若输出一致但 runtime/RTF/显存/RSS 未呈现稳定收益，只能保留为 research-only，不得替换默认提交路径。
