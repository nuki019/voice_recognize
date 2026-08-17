# V30 P0m：V5 / FireRed / 分离轨逐条标签 Oracle

日期：2026-08-16

## 定义

本实验是使用 Dataset A 参考文本的事后上限分析，不是推理候选。正样本逐条选择 V5、FireRed 原音频 raw、P0l 分离轨 FireRed 中字符错误最少的已有输出；负样本只在三路已有结果中优先选择空输出，不凭空增加第四个拒识动作。同误差时按 V5、FireRed、分离轨的顺序打破平局。

## 结果

| 指标 | V5 | FireRed raw | 三路 Oracle |
|---|---:|---:|---:|
| 错误字符 | 3748 | 2887 | **1761** |
| CER | 0.3940285955 | 0.3035113541 | **0.1851345669** |
| exact | 745 | 808 | **983** |
| RR | 0.9303797468 | 不适用 | **0.9303797468** |
| 等权质量 | 0.7681755757 | 不适用 | **0.8726225900** |

相对 V5 减少 `1987` 个错误字符；相对 FireRed raw 减少 `1126` 个错误字符。

正样本获选来源：

- V5：968 条；
- FireRed 原音频：316 条；
- 分离轨：80 条。

负样本 474 条均由 V5 路径在平局规则下获选，因此保留 V5 的 33 个误接受，RR 与 V5 相同。

## 解释

该结果证明三路具有强互补性。分离轨不适合全量替代 V5 或原音频 FireRed，但在 80 条正样本上确实是字符错误最少的路线。因此后续可学习的目标不是“是否始终分离”，而是一个只读取输入和模型中间量的三路 selector：

1. presence head 先决定目标人是否在场，保护 RR；
2. V5、原音频 FireRed、音色条件式分离轨 FireRed 都生成候选；
3. selector 使用音色一致性、重叠度、分离 margin、ASR token 置信度和候选一致性近似 oracle 选择。

`CER=0.1851` 使用了参考标签，不得写入提交推理、训练标签或在线特征，也不能作为 Dataset B 的预期成绩。它只证明如果能学习到可靠 selector，当前三个分支本身已经包含远低于 V5 的文本候选。

## 一级证据

- `D:/XH-202615_V30_p0b_waketrack/three_way_oracle_p0m_v1/V30_P0M_THREE_WAY_ORACLE_RECEIPT.json`
- `D:/XH-202615_V30_p0b_waketrack/three_way_oracle_p0m_v1/three_way_oracle_rows.csv`
- runner：`src/v30_p0m_three_way_oracle.py`

正式 V5、`src/infer.py` 和 `run_final.ps1` 未修改。
