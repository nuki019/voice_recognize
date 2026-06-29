# XH-202615 V19b HardPath Enhancement Preparation

本文档记录 V19b research-only HardPath 增强音频准备结果。本阶段只生成增强音频和质量统计，不执行 ASR 复跑，不生成提交 JSON，也不接入 `run_final.ps1` 默认 profile。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 增强只针对 V19 审计推荐的窄触发规则。
- 本报告只证明音频准备链路可运行，不证明 CER/RR 提升。

## 2. Summary

| Item | Value |
| --- | ---: |
| rule | `ultra_low_speech_snr6` |
| mode | `spectral_gate` |
| rows | 225 |
| snr gate passed | 126 |
| mean snr delta | 2.261317 |
| output csv | `outputs/v19_hardpath_runtime.csv` |

## 3. 下一步

1. 运行 `python -m src.target_preservation_check` 计算 speaker/segment 目标保留性。
2. 只有目标保留性通过后，才允许小样本 ASR 复跑。
3. 任一阶段失败都回退原始音频，不进入默认提交。
