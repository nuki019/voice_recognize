# XH-202615 V22e Online Batch Prefetch Audit

本文档记录 V22e research-only 在线批量预取审计。该路径只在显式传入 `--speaker-batch-prefetch true` 时启用，不修改 `run_final.ps1` 默认 `v5_post_block`。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 本审计只验证 full speaker score 与 segment evidence 的 batch-prefetch 能否保持输出一致。
- ASR 仍按当前逐条策略执行，避免把本应拒识的样本额外送入 ASR。
- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计文件。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| input jsonl | `datasetA\neg_new.jsonl` |
| limit | 8 |
| sequential rows | 8 |
| batch rows | 8 |
| content mismatch count | 0 |
| positive rows | 0 |
| negative rows | 8 |
| same final CER | `True` |
| same RR | `True` |
| batch prefetch pairs | 17 |
| batch supported | `True` |
| batch fallback | `none` |

## 3. Runtime

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| duration_s | 3.259 | 2.884 |
| RTF | 0.166225 | 0.147066 |
| cuda peak allocated MB | 963.198 | 962.206 |
| cuda peak reserved MB | 1032.000 | 1030.000 |
| process RSS avg MB | 1692.187 | 1625.647 |
| process RSS max MB | 4254.453 | 4236.289 |
| nvidia-smi GPU util avg % | 6.222 | 5.471 |
| nvidia-smi GPU util max % | 16.000 | 14.000 |
| nvidia-smi GPU memory used avg MB | 2903.167 | 2892.294 |
| nvidia-smi GPU memory used max MB | 3721.000 | 3698.000 |

- duration saving ratio: `0.115260`。
- monitor sample count: sequential `18`, batch-prefetch `17`。

Metric consistency:

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| RR | 0.750000 | 0.750000 |

## 4. 判定

- 当前判定：`online_batch_prefetch_passed_runtime_gate_research_only`。
- 若输出不一致，不能继续扩大到 Full A。
- 若输出一致但 runtime/RTF/显存/RSS 未呈现稳定收益，只能保留为 research-only，不得替换默认提交路径。
