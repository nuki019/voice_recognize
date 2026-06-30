# XH-202615 V22d Batch Integration Gate

本文档记录 V22d research-only 批处理组件集成门禁。本阶段只审计 ASR、整段 speaker score、segment speaker score 的批处理等价性，不修改 `src/infer.py`，不接入 `run_final.ps1`，不生成提交 JSON。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 本门禁只证明批处理组件可以作为后续 online wiring 的候选基础。
- 本次 CUDA 小样本只证明组件级等价性和本机 GPU 可运行，不能单独证明官方 L20 GPU 环境的 Full A 加速收益。
- 提交 JSON 不得加入 `label`、`cer`、`ref_chars`、runtime、RR、内存等本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| samples | 16 |
| ASR backend | `funasr` |
| ASR items | 16 |
| ASR mismatch count | 0 |
| ASR batch supported | `True` |
| speaker backend | `funasr_campp` |
| speaker pairs | 28 |
| speaker failure count | 0 |
| speaker batch supported | `True` |

## 3. 等价性结果

| Metric | Value |
| --- | ---: |
| ASR sequential duration | 1.769s |
| ASR batched duration | 1.334s |
| speaker sequential duration | 2.226s |
| speaker batched duration | 1.538s |
| speaker max abs delta | 0.000000 |
| speaker mean abs delta | 0.000000 |

## 4. 判定

- 当前判定：`batch_integration_gate_passed_research_only`。
- 若该门禁失败，不能实现 online batched profile。
- 若该门禁在 Full A、locked stress 都通过，下一步才允许把 batch executor 接入 research-only online profile。

## 5. 下一步

1. 若继续接入 online，先实现 research-only online batch executor，不改默认 `run_final.ps1`。
2. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
3. 若后续 CUDA 诊断异常，先运行 `.\run_cuda_check.ps1 -MatmulSmoke`，确认没有误用系统 CPU-only Python。
