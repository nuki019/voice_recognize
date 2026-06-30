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
| pos8 | 2.472s | 2.271s | 0.080992 | 0.106959 | 0.098296 |
| neg8 | 2.206s | 2.181s | 0.011219 | 0.112508 | 0.111246 |

CUDA peak allocated:

| Split | Sequential | Batch-prefetch |
| --- | ---: | ---: |
| pos8 | 993.944MB | 992.956MB |
| neg8 | 963.198MB | 962.206MB |

## 4. 判定

- 当前判定：`online_batch_prefetch_output_equivalent_runtime_gate_unstable_research_only`。
- 若输出不一致，不能继续扩大到 Full A。
- 当前正样本 8 条达到 `>=5%` 小样本节省，负样本 8 条未达到；因此只能说明接入路径输出一致，不能宣传为稳定效率成果。
- 下一步必须在 Full A 和 locked stress 上做同口径 sequential vs batch-prefetch 对比，门槛仍是 CER/RR 绝对漂移 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
