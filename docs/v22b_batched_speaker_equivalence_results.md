# XH-202615 V22b Batched Speaker Scorer Equivalence

本文档记录 V22b research-only 批量 speaker scorer 的等价性审计。本阶段新增可复用批量 scorer 模块，但不修改默认逐条推理路径，不接入 `run_final.ps1`，不生成提交 JSON。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- V22b 只验证批量 scorer 接口与当前逐条 scorer 的分数等价。
- 本次已运行真实 CAM++ 后端，执行设备为 `cuda`；若为 CPU，只能证明小样本等价性，不能证明官方 GPU 环境的加速收益。
- 提交 JSON 不得加入本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| backend | `funasr_campp` |
| samples | 16 |
| pairs | 28 |
| full pairs | 16 |
| segment pairs | 12 |
| unique audio count | 44 |
| batch supported | `True` |
| batch fallback | `none` |

## 3. 等价性结果

| Metric | Value |
| --- | ---: |
| tolerance | 1e-05 |
| max abs delta | 0.000000 |
| mean abs delta | 0.000000 |
| failure count | 0 |
| sequential duration | 11.854s |
| batched duration | 6.518s |

## 4. 判定

- 当前判定：`batched_speaker_equivalence_passed_research_only`。
- 该模块可以作为后续 batched speaker verifier 的 research 基础，但还不能替代默认 `speaker.py`。
- 当前已完成真实 CAM++ CUDA 小样本等价性审计；下一步必须进入 Full A 和 locked stress 门禁后，才允许考虑 online profile。

## 5. 下一步

1. 若继续接入 online，先实现 research-only online batched verifier，不改默认 `run_final.ps1`。
2. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
3. 若后续 CUDA 诊断异常，先运行 `.\run_cuda_check.ps1 -MatmulSmoke`，确认没有误用系统 CPU-only Python。
