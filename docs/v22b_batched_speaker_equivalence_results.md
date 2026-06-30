# XH-202615 V22b Batched Speaker Scorer Equivalence

本文档记录 V22b research-only 批量 speaker scorer 的等价性审计。本阶段新增可复用批量 scorer 模块，但不修改默认逐条推理路径，不接入 `run_final.ps1`，不生成提交 JSON。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- V22b 只验证批量 scorer 接口与当前逐条 scorer 的分数等价。
- light 后端通过只证明接口和缓存逻辑可用；真实 CAM++ 仍必须在 FunASR 环境中单独验证。
- 提交 JSON 不得加入本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| backend | `light` |
| samples | 8 |
| pairs | 14 |
| full pairs | 8 |
| segment pairs | 6 |
| unique audio count | 22 |
| batch supported | `True` |
| batch fallback | `python_loop_light_backend` |

## 3. 等价性结果

| Metric | Value |
| --- | ---: |
| tolerance | 1e-06 |
| max abs delta | 0.000000 |
| mean abs delta | 0.000000 |
| failure count | 0 |
| sequential duration | 0.053s |
| batched duration | 0.066s |

## 4. 判定

- 当前判定：`batched_speaker_equivalence_passed_research_only`。
- 该模块可以作为后续 batched speaker verifier 的 research 基础，但还不能替代默认 `speaker.py`。
- 下一步必须在 `funasr_campp` 后端运行本脚本，得到 CAM++ score delta 分布后，才允许考虑 online profile。

## 5. 下一步

1. 完整模型环境运行：`python -m src.audit_v22b_batched_speaker_equivalence --backend funasr_campp --device cuda --limit-per-manifest 8 --tolerance 0.00001`。
2. 若 CAM++ 等价性通过，再实现 research-only online batched verifier。
3. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
