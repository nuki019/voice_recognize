# XH-202615 V19b Target Preservation Results

本文档记录 V19b research-only 增强音频的目标保留性检查。该阶段不执行 ASR 复跑，不生成提交 JSON，也不接入 `run_final.ps1` 默认 profile。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 默认 speaker backend 为 `light`，只用于快速 smoke；正式候选必须改用 CAM++ 复核。
- 本检查只覆盖 SNR、speaker score、segment max score；ASR 文本不过度变长需要后续在线复跑验证。

## 2. Summary

| Item | Value |
| --- | ---: |
| rows | 225 |
| preservation pass | 88 |
| preservation pass rate | 0.391111 |
| snr pass | 126 |
| speaker pass | 197 |
| segment max pass | 193 |
| mean speaker delta | -0.002954 |
| mean segment max delta | 0.009394 |
| speaker backend | `light` |

## 3. 判定

- 当前判定：`do_not_promote_preservation_gate_failed_or_incomplete`。
- 若保留性不过关，V19b 不能进入 ASR 复跑；若保留性过关，也只能进入小样本 research-only ASR 复跑。
