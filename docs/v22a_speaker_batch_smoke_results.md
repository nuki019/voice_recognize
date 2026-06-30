# XH-202615 V22a Speaker Batch Consistency Smoke

本文档记录 V22a 对 speaker embedding 批处理的一致性 smoke。本阶段是 research-only，不修改 `speaker.py` 默认运行路径，不接入 `run_final.ps1`，不生成提交 JSON。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 该 smoke 只比较当前逐条 speaker score 与批量 embedding 复算 score 的差异。
- `label`、`cer`、`ref_chars` 不参与推理；本脚本不输出提交 JSON。
- 当前执行后端为 `light`；若要验证真实 CAM++，需在安装 FunASR 后改用 `--backend funasr_campp --device cuda`。

## 2. 输入与覆盖

| Item | Value |
| --- | ---: |
| samples | 8 |
| score pairs | 14 |
| full pairs | 8 |
| segment pairs | 6 |
| unique audio files | 22 |
| batch supported | `True` |
| batch fallback | `python_loop_light_backend` |

## 3. 一致性结果

| Metric | Value |
| --- | ---: |
| max abs delta | 0.000000 |
| mean abs delta | 0.000000 |
| failures over tolerance | 0 |
| tolerance | 1e-06 |
| sequential score time | 0.049s |
| batch embedding time | 0.048s |

## 4. 判定

- 当前判定：`batch_score_consistency_passed_research_only`。
- light 后端通过只能证明批处理审计逻辑正确，不能证明 CAM++ 批处理可上线。
- CAM++ 后端通过后，仍需继续做 score delta 分布、Full A + locked stress CER/RR delta、runtime 和显存复核。
- 若 CAM++ `model.generate(input=[...])` 不支持批量，本方向仍可退化为预提取 embedding cache，但需要重新评估真实节省。

## 5. 下一步

1. 在完整模型环境运行：`python -m src.audit_v22a_speaker_batch_smoke --backend funasr_campp --device cuda --limit-per-manifest 8`。
2. 若 CAM++ score delta 全部在阈值内，再实现 research-only batched speaker verifier。
3. 只在小样本逐条一致后，才允许跑 Full A + locked stress runtime/CER/RR 对照。
