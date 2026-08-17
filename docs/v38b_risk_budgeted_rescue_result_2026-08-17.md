# V38b：V5 拒绝分支风险预算救援结果

日期：2026-08-17

## 结论

V38 原规则“开发集零误放 + 双骨干同窗高置信 + 三连续窗”过严。其开发集目标存在总覆盖率仅为 `42/1200=3.50%`，已按冻结门禁判为 `NO_GO_STOP_BEFORE_TEST`。

冻结后的单一后继候选 V38b 将连续证据由 3 窗改为 2 窗，并把 CAM++/ERes2NetV2 raw 阈值由 `0.50` 降至 `0.45`；CAM++ AS-Norm 阈值 `3.0`、Qwen log-odds 阈值 `2.125`、双骨干峰值距离 `<=1` 均保持不变。该候选在阈值冻结后一次性通过 untouched external test 的全部门禁，裁决为：

`GO_PRE_REGISTER_UNLABELED_A_SEAL`

这只授权另行预注册一个单候选的 Dataset A 无标签预测封存，不授权修改正式 V5、读取 A 标签、直接提交或声称 CER/RR 已改善。

## 为什么选择 V38b

“零误放”不应作为有限开发集上的绝对要求。V38b 改用预注册的统计风险预算：总 target-absent FPR 的 Clopper-Pearson 单侧 95% 上界必须 `<=1%`，并限制两种负条件各自最多误放 3 条。这样仍保留双骨干、时间连续性、峰值一致性和 Qwen 声学似然四重约束，同时避免三连续窗造成的乘法式召回损失。

开发集上更激进的 `6/1200` 点没有被选择，因为其单侧上界为 `0.984465%`，几乎贴住 1% 红线。V38b 使用的是较低风险的 `5/1200` 点，单侧上界为 `0.874075%`。

## 冻结规则

| 条件 | V38 严格版 | V38b 冻结版 |
|---|---:|---:|
| CAM++ raw | `>=0.50` | `>=0.45` |
| CAM++ AS-Norm | 高置信 | `>=3.0` |
| ERes2NetV2 raw | `>=0.50` | `>=0.45` |
| 连续通过窗口 | `>=3` | `>=2` |
| 双骨干峰值索引距离 | `<=1` | `<=1` |
| Qwen log-odds | `>=2.125` | `>=2.125` |
| 风险约束 | 两类负样本均 0 误放 | 总 FPR 单侧 95% 上界 `<=1%`，每类误放 `<=3` |

## 外部验证结果

dev/test 各 2400 条，分别包含 600 条 target-only、600 条 target-plus-non-target、600 条 non-target-only、600 条 wrong-enrollment。dev/test 各 20 名说话人，交集为 0；Dataset A 音频和标签访问均为 0。

| 指标 | 外部 dev | untouched external test |
|---|---:|---:|
| target-only recall | `106/600 = 17.67%` | `125/600 = 20.83%` |
| complex recall | `81/600 = 13.50%` | `87/600 = 14.50%` |
| overall target-present recall | `187/1200 = 15.58%` | `212/1200 = 17.67%` |
| non-target-only false accepts | `3/600` | `3/600` |
| wrong-enrollment false accepts | `2/600` | `2/600` |
| total false accepts | `5/1200 = 0.417%` | `5/1200 = 0.417%` |
| FPR CP 单侧 95% 上界 | `0.8741%` | `0.8741%` |

untouched test 的 2000 次 speaker-cluster bootstrap：

- target-present recall 95% CI：`[14.748%, 20.583%]`
- target-absent FPR 95% CI：`[0.083%, 0.917%]`

全部预注册 test 门均通过：样本量、总 FPR 上界、两类分层误放、target-only recall、complex recall 和 overall recall。

## 工程与协议状态

- CAM++：2400 条完成，运行 86.48 秒，峰值 allocated VRAM 1342 MB。
- ERes2NetV2：2400 条完成，运行 195.18 秒，峰值 allocated VRAM 4680 MB。
- Qwen：2400 条完成，运行 251.70 秒，峰值 allocated VRAM 5674 MB。
- `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml` 的 SHA256 与冻结值一致。
- 正式默认仍为 `run_final.ps1 -Profile v5_post_block`。
- 没有运行 V5/FireRed ASR，没有得到本轮 CER/RR，也没有访问 Dataset A。

## 证据

- 冻结协议：`configs/v38b_v5_reject_risk_budgeted_rescue.json`
- 实现：`src/v38_v5_reject_dual_temporal_rescue.py`
- 原 V38 作废 receipt：`D:/XH-202615_V38_dual_temporal_rescue/V38_DEV_AUTHORIZATION_AUDIT_RECEIPT.json`
- V38b 冻结 receipt：`D:/XH-202615_V38b_risk_budgeted_rescue/V38_PROTOCOL_FREEZE_RECEIPT.json`
- untouched test 最终 receipt：`D:/XH-202615_V38b_risk_budgeted_rescue/V38_EXTERNAL_TEST_RECEIPT.json`
- 运行器阶段矩阵：`D:/XH-202615_V38b_risk_budgeted_rescue/experiment_matrix.csv`
- 完整审计矩阵：`outputs/v38b_risk_budgeted_rescue/experiment_matrix.csv`（补齐 commit、seed、数据划分、特征、模型哈希、统计检验、资源和协议哈希；CER/RR 因未运行 ASR 而明确记为 NA）

## 下一步边界

下一步若继续，应先冻结一个独立的 V38b A-shadow 协议，只允许这一个候选执行无标签预测并封存输出；预测封存后才可一次性解封 A 标签，评估 V5 与 `V5 accepted 保持不变、V5 rejected 且 V38b 通过时回退 guarded FireRed` 的 CER、RR、综合质量、逐样本变化和 paired speaker-cluster bootstrap。若新增误放不能按每条至少 40.14 个净 CER 错误字符的工程安全线换回收益，则仍应 No-Go。
