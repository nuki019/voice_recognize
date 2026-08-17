# V29-P1b5 split-sealed external-dev No-Go 报告

日期：2026-08-16  
正式默认：`run_final.ps1 -Profile v5_post_block`，未修改  
Dataset A：音频推理 0 次，标签 join 0 次  
证据等级：外部 dev 机制诊断；不声称 untouched external test，更不声称 Dataset B 提升

## 结论

V29-P1b5 A2（wake-text 对齐后的 full/left/right 三原型）未通过外部 dev 门，冻结为 `DEV_NO_GO_STOP_BEFORE_DATASET_A`。不得运行 downstream FireRed CER、Dataset A shadow 或修改正式 V5。

失败不是阈值差一点，而是复杂多说话人条件下的目标证据整体塌陷，并且 A2 相对 whole-wake A0 显著更差。当前证据反对“仅靠 wake 文本对齐切片即可解决重叠说话人”这一假设。

## 执行前科学修正

第一次 CPU-only 物化未运行模型，但其 command/interferer 角色跨越后来定义的 calibration/evaluation 边界，且 wrong-enrollment 与普通 target-absent 同构。因此保留原 receipt，不覆盖；追加 split-sealed 物化：

- 30 名 calibration speaker + 2 名 calibration reserve；
- 30 名 evaluation speaker + 2 名 evaluation reserve；
- enrollment、command、interferer、identity comparator 均不得跨半区；
- 两半分别六条件 × 300，合计 3600 条；
- 3600 个 command 源文件全唯一；
- wrong-enrollment 改为“命令由 intended target 说出，但 enrollment wake 来自另一名同半区说话人”；
- calibration 只负责选择 threshold/rule；evaluation 只负责最终验门；
- identity 改为同半区 29-way hard comparator，并要求每位 comparator 的三条 clean wake 全部有效。

独立审计结果：跨 split 角色违规 0，wrong-enrollment 语义违规 0。

## 运行结果

### Alignment 与 embedding

- wake：360；有效 359，无效 1；
- 180 条 clean wake 全有效；唯一无效项为 `SSB0309` 的一条 contaminated wake，未伪造切分；
- sealed embedding：16593 条，519 batches，batch size 32；
- CAM++ inference：527.54 秒；
- 峰值 RSS：1853.16 MB；
- 峰值 CUDA allocated/reserved：93.96/176 MB；
- CAM++ 权重 SHA256：`3388CF5FD3493C9AC9C69851D8E7A8BADCFB4F3DC631020C4961371646D5ADA8`。

### calibration 选出的唯一 A2 诊断组合

- prototype aggregation：`max`；
- window rule：`length_corrected_max`；
- threshold：`0.520388119936021`；
- 该组合本身未通过 calibration 全门，因此只是一致性诊断点，不是候选冻结。

| 指标 | Calibration | Evaluation | 门槛 |
|---|---:|---:|---:|
| clean recall | 0.9867 | 0.9333 | ≥0.97 |
| complex recall | 0.3433 | 0.2333 | ≥0.90 |
| 29-way identity accuracy | 0.7383 | 0.6350 | ≥0.99 |
| target-absent observed FA | 0/300 | 0/300 | CP95≤0.01 |
| target-absent CP95 upper | 0.009936 | 0.009936 | ≤0.01 |
| wrong-enrollment observed error | 0/300 | 0/300 | CP95≤0.01 |
| wrong-enrollment CP95 upper | 0.009936 | 0.009936 | ≤0.01 |

Evaluation 的逐条件结果：

| 条件 | 接受/300 | Recall | Identity accuracy |
|---|---:|---:|---:|
| clean target | 280 | 0.9333 | 0.9867 |
| command 双人重叠 | 109 | 0.3633 | 0.5900 |
| 污染 wake + command 重叠 | 39 | 0.1300 | 0.4433 |
| 污染 wake + clean command | 62 | 0.2067 | 0.5200 |
| target absent | 0 次误接受 | 0 FPR | 不适用 |
| wrong enrollment | 0 次误接受 | 0 error rate | 不适用 |

### A2 相对 A0/A1 的 paired cluster bootstrap

在 evaluation 1800 条上，按 enrollment speaker 和 command speaker 分别做 2000 次 paired cluster bootstrap；presence correctness 与 joint identity correctness 都进入门禁。

- A2 相对 A0 presence delta：`-0.05889`，enrollment-cluster 95% CI `[-0.08444, -0.03444]`；
- A2 相对 A0 joint delta：`-0.05389`，95% CI `[-0.07889, -0.03000]`；
- command-cluster 结果方向相同；
- A2 相对 A1 小幅为正，但不足以弥补 A2 相对 A0 的显著退化。

因此 bootstrap 门失败，不能把 A2 写成有效改进。

## 为什么没有提升

1. **负样本安全与复杂正样本召回发生了硬冲突。** 为保证两类负样本 0/300 误接受，calibration 冻结阈值为 0.5204；evaluation 中重叠命令的目标证据中位数仅 0.4592，污染 wake + 重叠命令仅 0.3983，污染 wake + clean command 仅 0.4009。大量真目标天然落在安全阈值以下。

2. **wake-text 对齐切片丢失了可用的说话人信息。** A2 比 aligned-full A1 略好，但明显不如 whole-wake A0。说明 full/left/right 三段没有把目标音色从污染中稳定分离，反而减少了稳健的长时统计。

3. **真正瓶颈仍是双人重叠和污染 enrollment。** clean 条件接近可用，但一旦 command 或 wake 含第二说话人，presence 和 identity 同时下降；这与人工试听得到的“错误集中在多说话人重叠”一致。

4. **仅换 ASR 不能修复该门。** FireRed raw ASR 有显著 CER 潜力，但当前失败发生在 ASR 之前的 target-speaker presence/identity。直接运行 FireRed CER 不会使错误目标说话人的输出重新满足 RR 安全线，所以按协议停止。

## 下一步：P1b6 多方向计划

当前 evaluation 已解封，不能用它调参后再称为确认性证据。下一轮必须获得新的 speaker/source-disjoint 外部 calibration/evaluation 数据，再预注册以下路线：

1. **A0+A2 互补 enrollment，而不是 A2 替代 A0。** 保留 whole-wake 的长时音色统计，把 aligned segments 只作为辅助特征。候选选择器可使用 A0 evidence、A2 full/left/right evidence、目标与 hard-comparator margin、alignment confidence、wake contamination score；所有权重和阈值只能在新的 calibration 冻结。

2. **对污染 wake 做多说话人分解。** 先进行 speaker diarization/overlap detection，再从 wake 中提取多个 speaker track；结合 wake text alignment 判断哪条 track 更可能说出 wake text。不能把 CTC 文本对齐本身当成音色分离。

3. **对重叠 command 进行多候选识别。** 触发 overlap 时分别对原音频、分离后的各 speaker track、不同窗口进行 FireRed/V5 识别；候选选择必须综合 enrollment similarity、ASR 自身置信/重复/非法字符守卫和跨模型一致性，不使用参考文本、目录类别或 A 词典。

4. **分层 cascade 控制效率。** clean/high-margin 样本走单次 FireRed；仅灰区触发多窗口、第二 embedding backbone 或 TSE，预注册触发率≤30%。通过质量门后再测真实 batch=1 RTF、P50/P95、VRAM、RSS。

5. **数据门先于模型门。** 新外部数据必须覆盖 clean、wake contamination、command overlap、双污染、target absent、wrong enrollment，且 calibration/evaluation 的 enrollment、command、interferer、wake、source file 全部隔离。没有新的独立 speaker/source，就只能做工程原型，不能再次授权 Dataset A。

## 冻结证据

- `outputs/v29_p1b5_role_aware_dev/P1B5_SPLIT_AND_EVALUATION_IMPLEMENTATION_FREEZE_RECEIPT.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_SPLIT_SEALED_MATERIALIZE_RECEIPT.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_ALIGNMENT_RECEIPT.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_EMBEDDING_RECEIPT.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_DEV_GATE_RECEIPT.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_DEV_NO_GO.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_ALL_COMBINATION_METRICS.json`
- `outputs/v29_p1b5_role_aware_dev/P1B5_A2_CONDITION_ERROR_ROWS.jsonl`

正式 V5 保持：CER `0.3940285955`，RR `0.9303797468`。本轮没有产生新的 CER/RR，也没有任何 Dataset A/B 提升结论。
