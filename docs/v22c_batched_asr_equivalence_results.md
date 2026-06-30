# XH-202615 V22c Batched ASR Equivalence

本文档记录 V22c research-only 批量 ASR 接口的等价性审计。本阶段新增批量 ASR wrapper，但不修改默认 `src/asr.py` 逐条推理路径，不接入 `run_final.ps1`，不生成提交 JSON。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- V22c 只验证批量 ASR 接口与当前逐条 ASR 后端输出文本是否一致。
- 本次已运行真实 FunASR/SenseVoice 后端，模型为 `iic/SenseVoiceSmall`，执行设备为 `cpu`；若为 CPU，只能证明小样本文本等价性，不能证明官方 GPU 环境的加速收益。
- 提交 JSON 不得加入本地字段；本脚本只输出离线审计 CSV/JSON/Markdown。

## 2. 覆盖

| Item | Value |
| --- | ---: |
| backend | `funasr` |
| samples | 4 |
| mismatch count | 0 |
| batch supported | `True` |
| batch fallback | `none` |

## 3. 等价性结果

| Metric | Value |
| --- | ---: |
| exact match count | 4 |
| mismatch count | 0 |
| sequential duration | 4.240s |
| batched duration | 4.526s |

## 4. 判定

- 当前判定：`batched_asr_equivalence_passed_research_only`。
- 该模块可以作为后续 ASR batch generate 的 research 基础，但还不能替代默认 ASR 后端。
- 当前已完成真实 FunASR/SenseVoice 小样本文本等价性审计；下一步必须进入 CUDA 小样本、Full A 和 locked stress 门禁后，才允许考虑 online profile。

## 5. 下一步

1. 在 CUDA 模型环境继续运行：`python -m src.audit_v22c_batched_asr_equivalence --backend funasr --model iic/SenseVoiceSmall --device cuda --vad-model fsmn-vad --language zh --use-itn --limit-per-manifest 8`。
2. 若文本逐条一致，再实现 research-only online batched ASR profile。
3. online 候选必须跑 Full A + locked stress，要求 CER/RR 绝对差 `<0.002`、runtime 下降 `>=5%`、显存峰值可解释。
