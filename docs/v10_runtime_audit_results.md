# XH-202615 V10 Runtime Audit 效率审计报告

本文档记录 `docs/future_version_roadmap.md` 中 V10 方向的第一轮低风险推进。结论先行：**当前不应做 ONNX/TensorRT/FP16 或跳过 segment evidence 这类会改变数值或决策路径的优化；V10 当前最稳妥的价值是统一 runtime 审计、输出一致性检查和提交复核证据。现有证据下仍保持 `run_final.ps1` 默认 `v5_post_block`。**

## 1. 边界

本轮只读取已有 runtime report：

- 不跑全量模型。
- 不修改 `infer.py`。
- 不修改 `run_final.ps1`。
- 不改变输出 JSON。
- 不做 ONNX / TensorRT / FP16。
- 不跳过 segment evidence。

原因是效率只占最终评分 `20%`，不能为了加速牺牲 CER/RR；所有数值改变型优化都必须重跑 Full A、locked stress、paired significance 和 strict validation。

## 2. 实现内容

新增：

```text
src/runtime_audit.py
configs/speaker_aware_v10_runtime_audit.yaml
```

运行命令：

```powershell
python -m src.runtime_audit --output-csv outputs\v10_runtime_audit.csv --summary-output outputs\v10_runtime_audit_summary.json
```

脚本读取现有 runtime JSON，输出统一字段：

- rows / positive_rows / negative_rows
- duration / average latency / RTF
- ASR calls / skipped
- segment evidence calls / trigger rate
- enhancer calls / trigger rate
- post-ASR block count
- CUDA peak allocated / reserved
- RSS

## 3. 审计结果

### 3.1 V5 final dry-run

| Split | Rows | Metric | Duration | RTF | ASR calls/skipped | Segment evidence calls | CUDA peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full A positive V5 | `1364` | CER `0.396131` | `406.455s` | `0.1162` | `1226/138` | `1364` | `1000.207 MB` |
| Full A negative V5 | `474` | RR `0.930380` | `140.521s` | `0.0769` | `181/293` | `474` | `997.050 MB` |

Full A V5 total duration:

```text
546.976s
```

### 3.2 Locked-B stress

| Profile | Pos duration | Neg duration | Total duration | Pos/Neg RTF | ASR calls pos/neg | Segment evidence calls | CUDA peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V4.2 | `284.306s` | `207.228s` | `491.534s` | `0.0768 / 0.0413` | `750 / 434` | `900 / 900` | `994.143 MB` |
| V5 post-block | `223.821s` | `162.129s` | `385.950s` | `0.0605 / 0.0323` | `750 / 434` | `900 / 900` | `994.143 MB` |

V5 locked-B validated total duration:

```text
385.950s
```

V5 在 locked-B runtime 上比 V4.2 更快，同时质量指标也更好。因此当前没有为了效率回退 V4.2 的理由。

### 3.3 Soft gate cost

| Profile | Pos duration | Neg duration | Pos/Neg RTF | Enhancer |
| --- | ---: | ---: | ---: | --- |
| 20x20 V4.2 | `528.371s` | `588.458s` | `0.1382 / 0.1092` | none |
| 20x20 soft default | `779.541s` | `778.296s` | `0.2038 / 0.1444` | soft_segment_gate |

Soft gate default 相比 V4.2：

- positive duration ratio: `1.475x`
- negative duration ratio: `1.323x`
- CUDA peak allocated 从约 `1017.809 MB` 到 `1026.177 MB`

结合既有质量结果，soft gate 不值得作为默认效率优化对象。

## 4. Segment Evidence 观察

审计显示，V4.2/V5 的关键运行中 segment evidence 基本是全样本触发：

```text
segment_evidence_call_rate ~= 1.0
```

这意味着“跳过低风险样本的 segment evidence”看起来有潜在耗时收益，但它会影响 V5 post-block 依赖的 `segment_mean_score`，不能直接上线。

如果后续要尝试跳过 segment evidence，最低要求是：

1. 只对确定不会触发 post-block 的样本跳过。
2. 输出 JSON 与 V5 完全一致，或 CER/RR 不退化。
3. Full A 和 locked stress 都做 paired 对比。
4. strict validation 通过。
5. runtime 确实下降。

当前不建议在最终提交前做该改动。

## 5. ONNX / TensorRT / FP16 判断

当前不建议推进：

- ONNX/TensorRT 在 Windows 本地和最终 GPU 环境可能行为不同。
- FP16 可能让阈值附近分数变化，改变拒识决策。
- FunASR / SenseVoice / CAM++ 链路中多个组件不是单一可控模型导出。
- 任一数值变化都必须重新跑 Full A、locked stress、significance、runtime 和 validation，成本高于当前收益。

因此 V10 当前只做审计，不做加速替换。

## 6. 当前决策

```text
V10 runtime audit: keep
ONNX/TensorRT/FP16: do not start before final submission
skip segment evidence: research-only, requires full paired validation
default profile: keep v5_post_block
```

## 7. 产物 SHA256

| 文件 | SHA256 |
| --- | --- |
| `outputs/v10_runtime_audit_summary.json` | `D9491AC6A585BD081AAAA199238FB2FEBABD8BB6F8A7A7DF515CCABD3D9616FA` |
| `outputs/v10_runtime_audit.csv` | `204F2ADDE192789CF2EAE4E4BAE66738DE129900633D0D8541A6F1E8A93B8121` |
