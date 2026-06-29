# XH-202615 V20 FastPath Acceleration Audit

本文档记录 V20 FastPath FP16/ONNX/计算图裁剪的收益上界审计。本阶段不启用 FP16/ONNX，不修改 `run_final.ps1`，不生成提交 JSON。

## 1. 边界

- 默认提交仍为 `v5_post_block`。
- 只评估 FastPath/Easy 样本，不触碰 Normal/Hard 边界样本。
- 本报告是 opportunity audit，不是 FP16 或 ONNX 实测。
- FAQ 中效率占 20%，但 CER/RR 权重最高；若加速收益上界很小，不应冒数值漂移风险。

## 2. FastPath Coverage

| Dataset | Rows | Fast rows | Fast row rate | Fast audio share | Fast CER | Fast RR | Fast false accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_a` | 1838 | 139 | 0.075626 | 0.069624 | 0.065714 | 0.000000 | 2 |
| `locked_stress` | 1800 | 8 | 0.004444 | 0.003903 | 0.542857 | 0.000000 | 3 |

## 3. Runtime Upper Bound

| Dataset | Duration | ASR share source | ASR share | Saving @25% | Saving @50% | Saving @75% |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `full_a` | 546.976s | `proxy_from_other_stage_timing` | - | 3.482s (0.006366) | 6.964s (0.012732) | 10.446s (0.019097) |
| `locked_stress` | 454.012s | `measured` | 0.365721 | 0.162s (0.000357) | 0.324s (0.000714) | 0.486s (0.001071) |

## 4. Gate 判定

| Gate | Result | 说明 |
| --- | --- | --- |
| Minimum global saving rate `0.03` | fail | 使用 50% FastPath ASR 加速假设 |
| FastPath baseline risk review | requires_delta_validation | 当前 FastPath 仍有错误，后续只能验 FP16/ONNX 相对 delta，不能假设 Easy 样本无风险 |
| Online promotion | fail | 未做 FP16/ONNX 实测一致性，不允许接入默认 |

## 5. 结论

- 当前判定：`do_not_promote_fastpath_acceleration_low_coverage`。
- FastPath 覆盖率太低，单独 FP16/ONNX 的全量收益上界有限。
- 当前 FastPath 并非零错误桶；若未来做 FP16/ONNX，只能用逐条输出一致性或 CER/RR delta 验收，不能只看 route 标签。
- 若后续继续 V20，应优先做小样本 `FastPath FP32 vs FP16` 输出一致性 smoke；但在没有可测全量收益前，不应进入默认提交。
- 更有价值的效率方向可能是 ASR 批处理、speaker/segment evidence 批处理或跨阶段缓存，而不是仅 FastPath FP16。
