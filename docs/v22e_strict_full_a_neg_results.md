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
| limit | 0 |
| sequential rows | 474 |
| batch rows | 474 |
| content mismatch count | 0 |
| positive rows | 0 |
| negative rows | 474 |
| same final CER | `True` |
| same RR | `True` |
| batch prefetch pairs | 1140 |
| batch supported | `True` |
| batch fallback | `none` |

## 3. Runtime

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| duration_s | 122.100 | 118.805 |
| RTF | 0.066792 | 0.064990 |
| cuda peak allocated MB | 997.050 | 996.199 |
| cuda peak reserved MB | 1062.000 | 1212.000 |
| process RSS avg MB | 3984.961 | 3686.591 |
| process RSS max MB | 4448.332 | 4453.262 |
| nvidia-smi GPU util avg % | 12.610 | 13.675 |
| nvidia-smi GPU util max % | 19.000 | 30.000 |
| nvidia-smi GPU memory used avg MB | 3525.338 | 3600.792 |
| nvidia-smi GPU memory used max MB | 3689.000 | 3863.000 |

- duration saving ratio: `0.026987`。
- monitor sample count: sequential `77`, batch-prefetch `77`。

Metric consistency:

| Metric | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| RR | 0.930380 | 0.930380 |

## 4. 判定

- 当前判定：`online_batch_prefetch_output_equivalent_runtime_gate_not_met`。
- 若输出不一致，不能继续扩大到 Full A。
- 若输出一致但 runtime/RTF/显存/RSS 未呈现稳定收益，只能保留为 research-only，不得替换默认提交路径。
