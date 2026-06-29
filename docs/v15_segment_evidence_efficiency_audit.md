# V15 Segment Evidence 效率审计

## 结论

- `segment evidence` 当前不能直接关闭或跳过：V4 calibrated model 使用 `segment_max_score`、`segment_kept_ratio`、`segment_fallback_used`，V5 post-block 又依赖 `segment_mean_score`。
- 从 full A 和 locked-B stress 看，segment evidence 是全样本调用，而 post-block 真正候选样本比例很低；理论上存在二阶段精算空间。
- 但二阶段会改变 calibrated model 的输入特征，必须重新训练或固定 fallback 特征并做 full A + locked stress 在线复跑，不能只靠本报告替换默认链路。

## 数据集审计

| run | rows | segment calls | accepted content | text_len>=11 candidates | blocked | possible skip | duration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_a_pos` | 1364 | 1364 | 1052 | 88 (0.0645) | 17 (0.0125) | 0.9355 | 411.832s |
| `full_a_neg` | 474 | 474 | 33 | 7 (0.0148) | 15 (0.0316) | 0.9852 | 119.876s |
| `locked_b_pos` | 900 | 900 | 434 | 20 (0.0222) | 57 (0.0633) | 0.9778 | 223.821s |
| `locked_b_neg` | 900 | 900 | 113 | 26 (0.0289) | 71 (0.0789) | 0.9711 | 162.129s |

## 理论优化方向

1. **不可直接跳过**：当前 calibrated model 是 rescue-only，但 rescue 判断需要 segment 特征；如果缺省为 empty evidence，rescue 概率会变，CER/RR 可能漂移。
2. **可研究二阶段精算**：先用整段 CAM++、音频质量、ASR 文本长度做轻量决策；仅对 `text_len>=11` 或灰区样本计算 segment evidence，再执行 calibrated/post-block。
3. **必须重新验证**：任何二阶段实现都要 full A 和 locked stress 复跑，验收线仍是 CER/RR 漂移 `<0.002` 且耗时下降。

## 判定

- 自动判定：`do_not_skip_segment_evidence_without_retraining_and_full_rerun`。
- 当前只形成效率优化设计依据，不改 `run_final.ps1`。
- 下一步若继续效率方向，优先实现 no-op 等价的 runtime guard/CPU fallback；segment evidence 二阶段属于高风险优化。
