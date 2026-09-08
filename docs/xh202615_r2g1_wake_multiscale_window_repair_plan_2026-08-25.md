# XH-202615 `R2G1` 唤醒端多尺度滑窗修复计划

## 0. 目标与证据边界

本计划只修复唤醒音频侧的滑窗、局部双轨关联和 enrollment bank，不改命令端分离、命令轨 ASR、Qwen、正式 V5 或当前 R2G1 历史产物。

当前唤醒端使用：

```text
16 kHz
2.0 s 窗 / 1.0 s 步长
不足 2.0 s 右侧补零
MossFormer2 固定双轨
CAM++ + ERes2NetV2
最多 2 条 carrier + 2 条 other
```

Dataset A 的 1,838 条唤醒音频时长分布为：

| 统计量 | 数值 |
|---|---:|
| 最短 | 1.09 s |
| 中位数 | 1.81 s |
| 不超过 1.5 s | 509/1838 = 27.69% |
| 不超过 2.0 s | 1259/1838 = 68.50% |
| P90 | 2.48 s |
| P95 | 2.77 s |
| 最长 | 4.78 s |

因此，68.50% 的唤醒音频在当前方案中只有一个补零后的 2 秒窗口，没有真正的跨窗身份追踪。若不足 2 秒内先后出现目标人与三名干扰人，整窗双轨可能把多个身份串进同一输出轨，污染整轨 speaker embedding。

本轮属于 `A_ADAPTED_POSTHOC_DIAGNOSTIC`。任何 A 结果只用于诊断，不得宣称 B-clean，不得反馈搜索新的窗长、步长、阈值或组合。

## 1. 必须区分的两类多人场景

### 1.1 多人先后出现，任一时刻最多两人活跃

例如在 1.8 秒内依次出现 `B -> A(唤醒词) -> C -> D`。局部双轨后端在每个短窗内仍有能力分离，但 2 秒整窗可能输出：

```text
轨道 0：A 的前段 + C 的后段
轨道 1：B 的前段 + D 的后段
```

这是本计划能够处理的主要问题。修复原则是 `K_local<=2`、`K_global<=4`：每个局部窗最多两轨，整段允许关联出最多四个全局身份。

### 1.2 同一时刻超过两名说话人活跃

若目标人加三名干扰人同时说话，固定双轨后端无法把四个同时声源恢复为四轨。缩短窗口不能改变：

```text
4 个同时声源 -> 2 条局部输出
```

这类样本只能输出 `LOCAL_SOURCE_CAPACITY_EXCEEDED` 风险标记，并保留安全回退。没有真实三/四说话人后端或多麦波束形成时，不得声称已解决。

## 2. 固定主方案

采用长短双尺度，而不是把所有 2 秒窗直接替换成更短窗口：

```text
唤醒音频 + 已知唤醒文本
│
├─ 长尺度稳定分支
│  └─ 2.0 s 逻辑窗 / 1.0 s 步长，保持当前对照
│
└─ 短尺度切换分支
   └─ 1.0 s 逻辑窗 / 0.5 s 步长
      -> 每窗仍调用现有 2.0 s MossFormer2 接口
      -> 右侧补零至 2.0 s
      -> 输出后裁回 1.0 s 有效区
      -> 有效区 mask 禁止补零参与活动度和 embedding

两分支局部轨
-> raw-relative 幅度恢复与共享 peak gain
-> CAM++/ERes2NetV2 双骨干 embedding
-> 相邻窗跨窗身份关联
-> 最多 4 个全局身份
-> 唤醒文本 CTC/token 覆盖归属
-> top-1/top-2 carrier bank + 最多 3 个 interferer prototype
```

选择 1.0/0.5 秒作为主短尺度的原因：它足以把不足 2 秒内的先后身份变化拆开，同时比 0.5 秒窗保留更多说话人信息。`0.8/0.4 s` 只作为预注册的短窗敏感性消融；`0.5 s` 不进入正式候选，因为短片段 speaker embedding 和唤醒 token 覆盖可能不稳定。

## 3. 实现契约

### 3.1 追加式隔离实现

不得修改或覆盖现有 R1/R2 frozen runner、config、receipt 和轨道缓存。新增隔离文件建议为：

```text
configs/r2g1_wake_multiscale_window_protocol.json
src/r2g1_wake_multiscale_window.py
tests/test_r2g1_wake_multiscale_window.py
```

独立输出根目录：

```text
D:\XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE\
diagnostics\R2G1_wake_multiscale_window_20260825\
```

旧 2 秒分支只读复用；新短窗结果写新目录。正式默认继续为：

```text
run_final.ps1 -Profile v5_post_block
```

### 3.2 窗口生成

对每条唤醒音频生成：

- 长尺度：`logical_window=32000`、`hop=16000`；
- 短尺度：`logical_window=16000`、`hop=8000`；
- 短尺度消融：`logical_window=12800`、`hop=6400`；
- 始终包含 `start=0` 和确定性的最终起点；
- 尾窗只右补零，记录 `valid_samples`；
- 送入当前分离接口前统一补到 32000 样本；
- 输出裁回逻辑有效区，补零部分不得计入 RMS、VAD、speaker embedding、CTC 覆盖或关联分数。

每个窗口记录：

```text
sample_id / scale / window_index / start_sample
logical_samples / valid_samples / separator_input_samples
local_track_id / wav_sha256 / technical_status
```

### 3.3 分离幅度与质量

沿用已经确定的 raw-relative 规则：

```text
track_raw_relative = track_postscaled * raw_rms / postscaled_rms
```

同一窗口两条轨使用共享峰值增益，禁止逐轨独立归一化。短窗必须检查：

- 采样率、样本数、有限值；
- 有效区 RMS、静音比例、峰值和削波；
- 双轨能量比例；
- 补零泄漏；
- 同窗两轨完全重复；
- separator 技术失败。

### 3.4 跨窗身份关联

局部固定 `K_local=2`，全局上限 `K_global=4`。关联只使用在线可得信息：

- CAM++ 连续相似度；
- ERes2NetV2 连续相似度；
- 重叠有效区波形一致性；
- 活动连续性；
- 相邻窗或最多跨一个短空窗；
- 长、短尺度的身份一致性。

必须满足：

- 轨道编号置换不变；
- 同一窗口的两条局部轨不得合并为同一全局身份；
- 不允许仅因时间相邻就把不同身份串接；
- 长尺度与短尺度冲突时，禁止把 embedding 直接平均；
- 短尺度检测到身份切换时，长尺度整轨 embedding 只能作为混合/不确定证据，不能覆盖局部证据。

输出每个全局身份的：

```text
global_identity_id
covered_windows / active_seconds / temporal_coverage
CAM++ stability / ERes2NetV2 stability
long_short_agreement
switch_count / association_margin
```

### 3.5 唤醒文本归属

测试集 B 与 A 一样会提供唤醒音频和唤醒文本，因此唤醒文本可以作为在线输入使用。

固定流程：

1. 在 raw wake 上对已知唤醒文本做 CTC 强制对齐，获得 token 时间区间和置信度；
2. 在各局部分离轨有效区上计算对应 token 的覆盖/置信度；
3. 将跨窗属于同一全局身份的 token 证据累积；
4. 只有身份一致时才允许拼接跨窗 token；
5. 若两个身份都覆盖部分或完整唤醒词，保留 top-2 carrier，不强制单目标；
6. CTC 失败或覆盖不可靠时，回退当前整段 wake-ASR coverage 路线，不直接拒绝。

carrier 排名只使用预注册字段：

```text
token coverage
CTC alignment confidence
双骨干身份稳定度
有效语音时长
长短尺度一致性
```

不使用命令参考文本、正负标签、CER 或人工试听结论。

### 3.6 Enrollment bank

主候选固定输出：

- `target/carrier top-1`；
- margin 不足或多轨均覆盖唤醒词时保留 `target/carrier top-2`；
- 排除 carrier 后保留最多 3 个稳定干扰人 prototype；
- 对每个 bank member 记录来源尺度、token 覆盖、稳定度、泄漏代理和排名原因。

没有可靠干扰人轨时，interferer bank 为空，不得用零向量伪造。

## 4. 预注册消融矩阵

命令端轨道、命令 ASR、R2G1 gate 和文本选择全部冻结，只改变唤醒端 enrollment：

| 候选 | 唤醒端方案 | 目的 |
|---|---|---|
| `W0_current_2s` | 现有 2.0/1.0 秒双轨整段路径 | 历史对照 |
| `W1_short_1s_only` | 1.0/0.5 秒短窗、全局 K=4，不使用长分支 | 检查纯缩窗收益及 embedding 退化 |
| `W2_dualscale_2s_1s` | 2.0/1.0 + 1.0/0.5 双尺度，旧 coverage 选 carrier | 隔离多尺度本身的作用 |
| `W3_dualscale_ctc_top2` | W2 + 唤醒文本 CTC 归属 + top-2 carrier | 验证 token 对齐是否减少目标轨错选 |
| `W4_dualscale_ctc_k4_i3` | W3 + K_global=4 + 最多 3 个干扰 prototype | 主方案，处理三名先后干扰人 |
| `W5_short_08s_sensitivity` | 0.8/0.4 + 2.0 秒稳定分支 | 仅做窗长敏感性诊断，不因 A 结果追加新窗长 |

所有候选在运行前一次性冻结；不得看完某个 A 结果后再调整窗长、步长、关联阈值、bank 大小或融合规则。

## 5. 测试与门禁

### 5.1 纯工程测试

必须通过：

- 窗口起点、尾窗、补零和有效区 mask 的确定性测试；
- separator 固定 32000 输入、逻辑短窗正确裁回；
- raw-relative 幅度恢复和共享 peak gain；
- local track 编号置换不变；
- deterministic replay；
- partial checkpoint 精确恢复；
- 单窗失败、OOM、超时、模型缺失和整组失败回退；
- trace 递归禁止字段扫描；
- 三份保护文件 SHA256 不变。

### 5.2 合成/受控多人硬门

至少覆盖：

1. 单目标完整唤醒词；
2. 目标 + 1 名同时干扰人；
3. 目标与 3 名干扰人依次出现、任一时刻最多 2 人；
4. 唤醒词跨短窗边界；
5. 两个不同身份分别说出唤醒词的一部分；
6. 同时 3 人和同时 4 人压力场景。

场景 3 必须恢复至少 3 个有效全局身份，目标进入 top-2 carrier。场景 6 若双轨后端不能分解，必须正确写入能力不足标记，不得伪造 K=3/4 的局部轨。

### 5.3 短窗 embedding 稳定性门

在不读取 A 标签的条件下比较同一全局身份的长短尺度 embedding：

- CAM++ 和 ERes2NetV2 分开报告；
- 报告有效语音时长分层；
- 若 1 秒短窗在稳定单说话人样本上明显降低双骨干一致性，则 `W1_short_1s_only` 判 NO_GO；
- 双尺度分支仍可保留短窗作为切换探测器，但不得用不稳定短窗 embedding 单独覆盖长分支。

## 6. 执行顺序

未来实施时按以下阶段运行，单写者、追加式输出、每阶段原子 receipt：

```text
audit
duration-census
synthetic-smoke
freeze
prepare-wake-windows
separate-wake-short
extract-wake-embeddings
associate-global-identities
align-wake-text
build-enrollment-banks
verify-wake-artifacts
freeze-downstream-candidates
run-frozen-command-replay
seal-predictions
evaluate-once
verify-all
```

在 `freeze-downstream-candidates` 前不读取 A 标签。已有 A 后验发现（包括 R2G1 的 47 条未选轨更优样本）只能作为最终分层报告，不能用于选窗长、阈值或调参。

## 7. 指标

### 7.1 唤醒端机制指标

- 每条局部/全局轨道数分布；
- `K_global=1/2/3/4` 比例；
- CTC 对齐成功率、token 覆盖率；
- carrier top-1/top-2 有效率；
- top-2 触发率；
- 长短尺度身份一致率；
- 轨道切换数、关联 margin；
- 三名先后干扰人受控集上的 target top-1/top-2 identity accuracy；
- 同时超过两人的 `LOCAL_SOURCE_CAPACITY_EXCEEDED` 检出率；
- 分离、CTC、embedding、关联各阶段技术失败和回退次数。

### 7.2 冻结下游指标

所有候选完整封存后，统一报告：

- CER、错误字符、RR、误接受数和等权质量；
- 相对 `W0_current_2s` 的逐样本改善/恶化；
- R2G1 `all_pool_hypotheses_wrong`、`acoustic_gate_reject`、轨道选择 regret 的变化；
- 已知 47 条“未选轨更优”样本只作事后分层，不作为准入门；
- paired cluster-assignment bootstrap；cluster 单例过多时不得称 speaker bootstrap。

### 7.3 效率

研究阶段可以批量加速独立的 embedding/ASR，但必须验证逐样本等价。正式效率最后以 batch=1 测量：

- 总耗时、P50/P95；
- 峰值 VRAM、峰值 RSS；
- 长/短窗分离调用数；
- CTC 和双骨干调用数；
- 按需跳过率和回退次数。

## 8. 回退与停止条件

逐条回退顺序：

```text
W4/W3 多尺度失败
-> W2 无 CTC 双尺度
-> W0 当前 2 秒唤醒 enrollment
-> 正式 V5 决策
```

整组异常时原子回退 `W0_current_2s`；若候选链整体不可用，正式系统仍为 V5。

以下情况停止推广：

- 1 秒短窗在单说话人稳定性硬门失败；
- 受控“先后四身份”场景不能形成至少 3 个可靠全局身份；
- CTC 对齐失败被错误解释为目标不存在；
- 多尺度提高 top-2 覆盖但明显增加错误身份接受；
- trace 出现标签、CER、split 或人工结论；
- 保护文件或冻结输入哈希漂移；
- 对同时超过两名说话人的场景没有明确能力不足标记。

## 9. 本计划的预期结论边界

该方案能够验证：

```text
短唤醒内先后出现多个身份时，
长短双尺度 + token 对齐 + K_global=4
是否比单个 2 秒双轨窗口更稳定地找到说出唤醒词的人。
```

它不能验证或解决：

```text
同一时刻 3–4 名说话人被固定双轨后端完整分离。
```

若受控数据证明主要问题属于同时多于两人，而非短时身份切换，下一步必须评估真正的 3/4 说话人分离后端或多麦方案，继续缩短窗口没有意义。

本文件落盘时只完成设计，没有启动分离、embedding、CTC、ASR、Qwen、候选封存或 CER/RR 评估。
