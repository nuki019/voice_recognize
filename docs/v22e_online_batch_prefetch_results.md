# XH-202615 V22e Online Batch Prefetch Audit

本文档汇总 V22e research-only 在线批量预取审计。该路径只在显式传入 `--speaker-batch-prefetch true` 时启用，不修改 `run_final.ps1` 默认 `v5_post_block`。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 本审计只验证 full speaker score 与 segment evidence 的 batch-prefetch 能否保持输出一致。
- ASR 仍按当前逐条策略执行，避免把本应拒识的样本额外送入 ASR。
- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计文件。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| positive input jsonl | `datasetA\pos.jsonl` |
| negative input jsonl | `datasetA\neg_new.jsonl` |
| limit per split | 8 |
| positive content mismatch count | 0 |
| negative content mismatch count | 0 |
| positive same final CER | `True` |
| negative same RR | `True` |
| batch supported | `True` |
| batch fallback | `none` |

## 3. Runtime

| Split | Sequential duration | Batch-prefetch duration | Saving ratio | Sequential RTF | Batch RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| pos8 | 2.640s | 2.493s | 0.055846 | 0.114250 | 0.107870 |
| neg8 | 2.461s | 2.235s | 0.091807 | 0.125486 | 0.113965 |

CUDA peak allocated:

| Split | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| pos8 | 993.944MB | 992.956MB |
| neg8 | 963.198MB | 962.206MB |

Metric consistency:

| Split | Metric | Sequential | Batch-prefetch |
| --- | --- | ---: | ---: |
| pos8 | CER | 0.000000 | 0.000000 |
| neg8 | RR | 0.750000 | 0.750000 |

## 4. 判定

- 当前判定：`online_batch_prefetch_passed_small_sample_research_only`。
- 若输出不一致，不能继续扩大到 Full A。
- 当前正样本 8 条和负样本 8 条都达到 `>=5%` 小样本节省；但小样本波动仍然很大，因此只能说明接入路径输出一致且值得扩大验证，不能宣传为稳定全量效率成果。
- 下一步必须在 Full A 和 locked stress 上做同口径 sequential vs batch-prefetch 对比，门槛仍是 CER/RR 绝对漂移 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
