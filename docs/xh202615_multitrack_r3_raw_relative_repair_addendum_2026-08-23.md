# XH-202615 多轨 R3 raw-relative 表示修复补充协议

状态：`PREREGISTERED_AFTER_POSTSCALE_RISK_AUDIT_BEFORE_ROLE_KEY_JOIN`

本补充协议不覆盖 R3 v2 计划或任何旧冻结产物。它修正 Stage-C 实施中发现的一项上游表示错误，并在读取 external-dev role key 前冻结。

## 1. 已确认的问题

ClearVoice 官方解码会把两条输出轨分别缩放到同一个输入 RMS。Stage-C 随后把这两条后标定轨直接用于活动统计、声纹、跨窗关联和 Wake ASR。全量 44,020 个窗口中，两轨原始 RMS 比值中位数为约 `0.00737`，但后标定后中位数约为 `1.0`，且 100% 窗口的两轨后标定 RMS 相差不超过 2%。因此很弱的泄漏/幽灵轨会被人为放大成正常响度。

旧 G0、旧全局轨 WAV 和基于它们完成的 Wake ASR 仍作为不可变故障证据保留，但不得原样进入声学主候选、Wake CTC 或 acoustic decisions。

## 2. 最小可恢复边界

I1 NPZ 同时封存了 `tracks_postscaled`、`raw_rms` 和 `postscaled_rms`。官方后标定对每条轨只是一个正的常数缩放，因此可逐窗逐轨恢复：

```text
track_raw_relative = track_postscaled * raw_rms / postscaled_rms
```

恢复只重建同窗两轨的相对幅度，不声称恢复物理声压。每对轨仅允许使用一个共同 peak gain 做数值保护，禁止分别归一化后再判断强弱、活动或混合一致性。

## 3. 双域使用规则

- 轨道存在性、相对能量、活动和混合一致性：使用 `model_output_unpostscaled_pair_shared_peak_scaled`。
- 声纹和 ASR 的声学内容：仍可使用 `official_postscaled_output`，但必须先由外部冻结的清洗/关联规则决定哪些节点可进入下游。
- `raw_rms`、raw-relative activity、重复和残差在 role-key join 前全部是 audit-only，不得凭本轮无标签分布直接设阈值。
- singleton 的稳定度记为不可估计，不能再以与自身质心余弦等于 1 的方式自动通过稳定门。

## 4. 追加式执行顺序

1. 冻结本补充协议和输入哈希，并写旧后标定链的传播停止 receipt。
2. 从 10,800 个 I1 NPZ 生成 88,040 条 local trace 和 44,020 条 pair trace；不读取 role key、external test 或 Dataset A。
3. 封存并验证 forbidden fields、行数、ID、哈希和恢复 RMS 误差。
4. 只在 trace 完整封存后连接 external-dev role key，比较 CLN0/CLN1/CLN2、G0/G1/G2、W0/W1/W2 和 C0/C1/C2。
5. 重新关联后才可重建全局轨、重跑 Wake ASR/CTC。旧 Wake ASR 仅作故障对照。

研究吞吐的声纹与 ASR 继续使用高 batch 和固定 OOM ladder；正式效率只在质量门通过后按 batch=1 测量。
