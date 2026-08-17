# V30 P0 音色轨迹探针结果与 P0b 转向

日期：2026-08-16  
正式结论：`V30_P0_TRACKABILITY_EXPLORATORY_NO_GO`

## 1. 一句话结论

P0 证明了“音色锚点用于两个已分离轨道之间的相对选轨”值得保留，但否定了“用 CAM++ 单一绝对阈值同时完成 open-set 目标缺席判断”。本结果不等于 WakeTrack-ASR 整体失败，也不证明 mixture 上的真实多人跟踪已经成功。

## 2. 实验边界

- 数据：V27b 冻结的 32 个外部双轨 case，仅作历史 exploratory scaffold。
- 固定划分：`case_01-16` calibration，`case_17-32` evaluation。
- 输入匿名：enrollment 为 `e0/e1/e2`，轨道为 `t0/t1`；raw 封存后才读取角色 key。
- 窗口：1.0 秒，hop 0.5 秒；CAM++ 逐窗打分，轨道聚合为 top-2 mean。
- Dataset A 音频访问 0 次，标签 join 0 次。
- 未修改 `src/infer.py`、`run_final.ps1` 或正式 V5 配置。

## 3. 结果

| 指标 | Calibration | Evaluation | 解释 |
|---|---:|---:|---|
| 目标 enrollment 选轨准确率 | 1.0000 | 1.0000 | 相对目标轨身份非常稳定 |
| 干扰 enrollment 反向选轨准确率 | 1.0000 | 0.9375 | 16 条中 1 条选错轨 |
| 逐窗一致率中位数 | 1.0000 | 1.0000 | 大多数 case 的轨迹方向稳定 |
| 逐窗一致率最低值 | 1.0000 | 0.0000 | 至少有一个完整失配 case |
| present recall | 0.96875 | 0.90625 | 绝对阈值造成 3/32 present enrollment 漏检 |
| 无关 enrollment 误接受 | 0/16 | 2/16 | evaluation FPR 为 0.125 |
| FPR 单侧 CP 95% 上界 | 0.17075 | 0.343825 | 样本量不足以证明低 FPR |

冻结阈值为 `0.28851562738418585`。evaluation 的无关 enrollment 在 `case_19` 和 `case_30` 被误接受；`case_22` 的干扰 enrollment 选错轨。该阈值还漏掉了 `case_27/e1`、`case_28/e1` 和 `case_31/e0` 三个 present enrollment。

预注册门要求 evaluation 无关 enrollment 经验 FPR `<=0.10`，实际为 `0.125`，因此必须停止在 P1 之前。不能通过继续换阈值把同一批 evaluation 数据重新包装成通过。

## 4. 保留与否定

保留：

- wake enrollment 与候选轨道的相对身份比较；
- 短窗音色证据和跨窗连续性；
- 最多两条内部说话人轨道；
- 共享声学编码器，避免重复运行两个完整 ASR。

否定：

- CAM++ 单一绝对分数承担 open-set presence；
- 以普通 MossFormer2 的预分离轨道直接构成 V30 前端；
- 在现有 32 case 上继续搜索窗口长度、聚合器或阈值；
- 由本 P0 直接进入文字解码或 Dataset A shadow。

## 5. 下一阶段：P0b mixture 条件跟踪与 open-set 头

P0b 仍不接文字 ASR，先在 mixture 本身上验证“跟踪 + 目标缺席”。模型只训练轻量轨道头：

1. 共享声学编码器产生帧级表示；
2. K=2 speaker activity/attractor 头产生两条潜在轨道；
3. wake enrollment 通过 cross-attention 查询两条轨道；
4. presence 使用 `目标轨证据 - 最佳其他轨证据`、activity 覆盖率和跨窗连续性联合判断；
5. 单独训练显式 `no-target` 类，不再从一个 cosine 阈值间接推断；
6. 使用 PIT assignment、wrong-enrollment 对比损失和跨窗 permutation consistency；
7. P0b 通过后才连接轨道 token/CTC 头进入 P2。

## 6. P0b 数据和硬门

必须使用新的外部 speaker-disjoint、file-disjoint 数据；现有 32 case 只保留为历史回归，不参与选择。每个 split 至少覆盖 clean、顺序说话、部分重叠、强重叠、target-absent 和 wrong-enrollment，并冻结源文件哈希、许可证、speaker 清单、随机种子和合成参数。

P0b 在新 evaluation 上至少报告：target activity recall、target identity accuracy、track-switch rate、target-absent FPR、wrong-enrollment FPR、单侧 Clopper-Pearson 95% 上界和 speaker-cluster bootstrap。最终进入共享 ASR 前仍要求：

- target identity accuracy `>=0.99`；
- clean target recall `>=0.97`；
- complex target recall `>=0.90`；
- target-absent 与 wrong-enrollment FPR 的单侧 95% 上界 `<=0.01`；
- 无 Dataset A 训练、阈值搜索或模型选择；
- 正式 V5 路径和受保护哈希保持不变。

若外部独立数据容量不足，应写 `DATA_CAPACITY_BLOCKED` receipt，而不是降低门、复用 evaluation 做调参或提前接 ASR。

## 7. 冻结证据

- `outputs/v30_waketrack_p0_trackability/V30_P0_TRACKABILITY_EVALUATION_RECEIPT.json`
  - SHA256 `7BB0CCBCC1D50D11A5D8E2CC9523670937E591A17AC5347DC3975F1DC9DF0B05`
- `outputs/v30_waketrack_p0_trackability/V30_P0_TRACKABILITY_NO_GO.json`
  - SHA256 `B884CB9CE009459BBB09A141F2F1B852C01006D80156D3958507EFC05A44E911`
- `outputs/v30_waketrack_p0_trackability/window_scores_raw.jsonl`
  - SHA256 `85CC623437D769BF7B0A91D7B7E15ADDC0D7B355CAD230A3514442A6077935AF`
- `outputs/v30_waketrack_p0_trackability/experiment_matrix.csv`
  - SHA256 `E2588FCA959110542A7418836A20CB8BB5B32871A172EC9E92B1C8A97AE9919B`

测试：`4/4` 通过；7 个 JSON/JSONL 产物全部可解析；experiment matrix 为 1 行、26 字段且决策一致；未发现 V30/V29/V28 Python 残留进程。
