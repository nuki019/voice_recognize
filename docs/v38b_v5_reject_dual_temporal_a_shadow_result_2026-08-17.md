# V38b V5 拒绝分支双骨干救援：Dataset A 一次性评估

日期：2026-08-17  
裁决：`V38B_A_NO_GO_KEEP_V5`

## 结论

外部 test 通过的 V38b 固定规则在 Dataset A 上没有转化为 CER 收益。1838 条预测在标签关联前已封存；V5 接受分支 1085 条完全保持不变，753 条 V5 拒绝样本中仅有 1 条通过双骨干、两连续窗、峰值对齐和 Qwen 门。该条救援使错误字符增加 6 个，RR 不变，因此正式默认继续保留 V5。

| 系统 | CER | 错误字符 | RR | 误接受 | 等权质量 |
|---|---:|---:|---:|---:|---:|
| V5 | `0.3940285955` | `3748/9512` | `0.9303797468` | `33/474` | `0.7681755757` |
| V38b | `0.3946593776` | `3754/9512` | `0.9303797468` | `33/474` | `0.7678601846` |
| V38b - V5 | `+0.0006307822` | `+6` | `0` | `0` | `-0.0003153911` |

2000 次 paired cluster-assignment bootstrap 的等权质量差 95% CI 为 `[-0.0009709838, 0]`，`p_not_better=1.0`。CER 改善门、质量显著性门和质量 CI 门均失败。

## 唯一触发样本

- row：`row_00000596`，原 ID：`2531`
- 参考：`播放磨剑少年`
- V5：空输出，6 个删除错误
- V38b / FireRed：`智慧建材家居展会办得更好`，12 个错误
- Qwen log-odds：`2.25`
- 净变化：增加 6 个错误字符

该样本说明，V38b 虽在外部 LibriSpeech 条件下通过统计风险门，但在真实智能家居音频上仍可能把非目标或无关语音当成目标人在场；双骨干与两连续窗没有保证 FireRed 输出属于正确说话人。

## 协议状态

- 唯一候选：V5 接受文本原样保留；V5 拒绝且固定 V38b gate 通过时使用 guarded FireRed。
- 固定阈值没有在 A 上修改或搜索。
- prediction seal：`B83E33E1A9D28EE26849962C2B3045BFE9C7C642A81403DCDF8D5D9F5BEDD7FC`。
- Dataset A 标签只在 seal 后关联 1 次。
- `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml` 哈希未变。
- 正式默认仍为 `run_final.ps1 -Profile v5_post_block`。
- 这不是 Dataset B 泛化结果，也不是官方 batch=1 的 L20 效率测试。

## 证据

- 协议：`configs/v38b_v5_reject_dual_temporal_a_shadow.json`
- runner：`src/v38b_v5_reject_dual_temporal_a_shadow.py`
- 输出目录：`outputs/v38b_v5_reject_dual_temporal_a_shadow/`
- prediction seal：`outputs/v38b_v5_reject_dual_temporal_a_shadow/PREDICTION_SEAL_RECEIPT.json`
- evaluation receipt：`outputs/v38b_v5_reject_dual_temporal_a_shadow/A_EVALUATION_RECEIPT.json`
- 完整矩阵：`outputs/v38b_v5_reject_dual_temporal_a_shadow/experiment_matrix.csv`
- 逐样本变化：`outputs/v38b_v5_reject_dual_temporal_a_shadow/a_evaluation_rows.csv`

## 后续边界

本轮 A 访问已经消耗，禁止依据该条样本在本轮降低或提高阈值。若继续，只能把“外部域与智能家居域之间的 gate 迁移失败”形成新的外部协议，使用与 A 文件、说话人完全独立的中文智能家居混合数据验证；在新的外部 untouched test 通过前，不得再次访问 A 或替换正式 V5。
