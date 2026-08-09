# XH-202615 V25b Phase 1R 完成与执行落实

> 状态：`COMPLETE`  
> 最终门禁：`GO_TO_V25B_V02_TRAINING`  
> 文档日期：2026-08-09  
> 适用范围：pVAD 外部数据线的 Phase 1R 只读失败归因，不代表已经完成 v0.2 训练或提交链路接入。

## 1. 结论

Phase 1R 已按照冻结协议完成。审计只使用了 external train/dev、Phase 1 已有 checkpoint、训练日志和已生成的审计文件；没有重新训练 v0.1、没有训练 v0.2、没有接入 `src.infer` 或 `run_final.ps1`。

主要失败归因为：

> **speaker conditioning 无效**

正确 enrollment 相比错误 enrollment 对正样本 score 的中位提升只有约 `0.006896`，相比 zero embedding 的中位提升约 `0.000627`。这说明当前模型虽然使用了 enrollment 输入，但尚未形成稳定、有效的目标说话人条件控制。

据此冻结的后继协议只允许两个预声明改动：

1. `enrollment-swap contrastive margin`
2. `log-sum-exp/top-k pooling`

当前唯一允许的下一阶段门禁是：

```text
GO_TO_V25B_V02_TRAINING
```

这表示可以进入独立的 v0.2 训练阶段，不表示 v0.2 已经训练完成，也不表示可以直接改写比赛提交链路。

## 2. 当前状态

| 项目 | 状态 | 说明 |
|---|---|---|
| Phase 0 外部数据与许可证 | 已冻结 | 四个原始归档、license、speaker/file split 已有 receipt |
| Phase 1 训练 | 已完成 | 既有模型，seed 为 `20260808`、`20260809` |
| Phase 1R 只读失败归因 | 已完成 | train `6144` 条，dev `1536` 条 |
| Phase 1R completion receipt | 已生成 | `D:\XH-202615_V25b_external_data\phase1r\phase1r_completion_receipt.json` |
| successor holdout | 已冻结 | 32 个 speaker，raw reader ID 交集为 0 |
| pVAD v0.2 训练 | 未开始 | `training_status=NOT_STARTED` |
| `src.infer` / `run_final.ps1` 接入 | 未进行 | 保持现有提交策略不变 |
| Dataset A | 未访问 | 不参与本阶段审计 |
| 旧 external test | historical regression | 本阶段未重新推理或评估 |

## 3. Phase 1R 审计证据

### 3.1 数据规模与 mixture 对齐

Phase 1R 读取的 recipe 数量为：

| split | recipe 数量 | 条件数量 |
|---|---:|---:|
| train | 6144 | 6 类，每类 1024 |
| dev | 1536 | 6 类，每类 256 |

覆盖的六类 mixture 条件为：

- `noise_only`
- `non_target_only`
- `target_only`
- `target_plus_noise`
- `target_plus_non_target`
- `target_plus_non_target_plus_noise`

对齐审计结果：

| 检查项 | 结果 |
|---|---:|
| 总行数 | 7680 |
| mixture 对齐失败 | 0 |
| 对齐检查 | PASS |
| target-present 语义不一致 | 57/7680，约 0.742% |
| 尾部 label 截断 | 7680 条，各 1 帧 |

尾部截断来自 `400-sample` 活动帧和 `512-point STFT` 帧网格的边界差异。该帧在 loss 计算前被截断，不构成 mixture 对齐失败；target-present 语义漏标需要在 v0.2 数据管线中修正，但规模不足以解释 speaker conditioning 几乎无效。

### 3.2 样本比例与 hard-negative 覆盖

hard-negative 覆盖固定定义为以下三类：

- `non_target_only`
- `target_plus_non_target`
- `target_plus_non_target_plus_noise`

覆盖量为：

| split | hard-negative recipe 数量 | 非目标活动帧 | 非语音帧 |
|---|---:|---:|---:|
| train | 3072 | 370848 | 754990 |
| dev | 768 | 90298 | 207032 |

因此当前失败不是因为审计集缺少非目标说话人或重叠条件。审计同时保留了每一类的 target/non-target/non-speech 帧比例，详见：

```text
D:\XH-202615_V25b_external_data\phase1r\sample_composition.csv
```

### 3.3 四组 enrollment 因果对照

两个 seed 均执行以下四组对照：

| 模式 | 含义 |
|---|---|
| `correct` | 正确的目标 speaker enrollment |
| `wrong` | 与正确 enrollment 不同 speaker 的 enrollment |
| `random_exchange` | 固定 seed 的随机交换 enrollment |
| `zero` | 全零 embedding |

关键结果：

| 指标 | 结果 |
|---|---:|
| 正确 - 错误 enrollment 正样本 score 中位差 | 0.006896 |
| 正确 - zero embedding 正样本 score 中位差 | 0.000627 |
| conditioning effect（seed 20260808） | 0.007120 |
| conditioning effect（seed 20260809） | 0.006673 |
| zero effect（seed 20260808） | -0.008953 |
| zero effect（seed 20260809） | 0.010206 |

正确 enrollment、错误 enrollment、随机交换和 zero embedding 的排序能力接近，说明当前输出很大程度由 utterance 声学内容和模型先验决定，而不是由 enrollment 身份决定。

### 3.4 两个 seed 与低 FPR 结果

| seed | AUROC | FPR 0.1% recall | FPR 0.5% recall | FPR 1% recall |
|---:|---:|---:|---:|---:|
| 20260808 | 0.941873 | 0.896% | 2.789% | 4.781% |
| 20260809 | 0.933864 | 1.295% | 3.486% | 5.777% |
| 均值 | 0.937869 | 1.096% | 3.137% | 5.279% |

两个 seed 在 `correct` 模式的 score 相关性为 `0.983668`；严格 operating point 的决策分歧为 `0`，balanced 分歧率约 `0.391%`，recall 分歧率约 `3.320%`。因此优化不稳定不是首要失败原因，但低 FPR 下的召回能力确实严重不足。

### 3.5 target-only、SIR 与重叠分桶

审计 summary 对两个 seed 均保留：

- target-only 条件的正负样本数量和接受率；
- SIR 分桶：`<=-5 dB`、`(-5,0]`、`(0,5]`、`(5,10]`、`>10 dB`；
- overlap 分桶：`0`、`(0,25]`、`(25,50]`、`(50,75]`、`(75,100]`；
- 每个分桶在 FPR `0.1%/0.5%/1%` 下的 recall 与接受率。

这些分桶结果支持一个明确判断：当前模型在重叠和低 SIR 区间的目标说话人区分能力不足，不能靠统一静态阈值解决。

### 3.6 pooling 与梯度

当前 target-present head 使用所有有效 hidden frame 的均值池化。pooling probe 显示：

| 指标 | 结果 |
|---|---:|
| target frame fraction P01 | 6.383% |
| target frame fraction P50 | 42.631% |
| non-speech frame fraction P50 | 45.516% |

这表明均值池化会把目标帧信号与大量非语音帧混合，属于重要次因。它不能单独解释正确/错误 enrollment 差异几乎为零，但为选择 `log-sum-exp/top-k pooling` 提供了直接依据。

梯度审计按两个 seed、五类 loss 分别保存：

- `frame`
- `utterance`
- `temporal`
- `consistency`
- `total`

每条记录包含 global gradient norm、与 total gradient 的 cosine、wake/input projection、frame head、utterance head 等字段。原始文件为：

```text
D:\XH-202615_V25b_external_data\phase1r\gradient_contributions_seed_20260808.csv
D:\XH-202615_V25b_external_data\phase1r\gradient_contributions_seed_20260809.csv
D:\XH-202615_V25b_external_data\phase1r\pooling_probe_seed_20260808.csv
D:\XH-202615_V25b_external_data\phase1r\pooling_probe_seed_20260809.csv
```

## 4. 失败归因结论

| 候选原因 | 证据 | 判定 |
|---|---|---|
| 标签/数据管线 | mixture 对齐失败为 0，语义漏标约 0.742% | 次要问题，不是主因 |
| speaker conditioning 无效 | 正确与错误/zero enrollment 的 score 差异接近 0 | **主要失败** |
| utterance pooling 稀释 | target P50 仅 42.631%，non-speech P50 为 45.516% | 重要次因 |
| 低 FPR 目标缺失 | FPR 1% 的平均 recall 仅 5.279% | 关键表现，但更像 conditioning 失效的结果 |
| 优化不稳定 | 两 seed 相关性高，strict 分歧为 0 | 不是首要原因 |

因此不再进行全局阈值搜索，也不把 hard-negative sampler、pAUC loss 或更多模型结构改动加入本轮协议。

## 5. successor holdout 冻结

为满足 v0.2 训练前的独立验证门禁，已建立独立的 LibriSpeech `train-clean-100` successor holdout：

| 项目 | 值 |
|---|---|
| 归档 | `D:\XH-202615_V25b_successor_holdout\archives\train-clean-100.tar.gz` |
| 文件大小 | 6387309499 bytes |
| SHA256 | `D4DDD1D5A6AB303066F14971D768EE43278A5F2A0AA43DC716B0E64ECBBBF6E2` |
| 许可证 | CC BY 4.0 |
| 归档 speaker 数 | 251 |
| 冻结 holdout speaker 数 | 32 |
| holdout 音频成员数 | 3613 |
| 与 Phase 0 namespaced speaker key 交集 | 0 |
| 与 Phase 0 LibriSpeech raw reader ID 交集 | 0 |

speaker 选择由固定 seed 和 `sha256(seed + ':' + speaker_id)` 排序产生，不在后续训练前重新选择。该 holdout 只保留 tar 元数据源文件清单，当前未解压、未用于训练。

核心文件：

```text
D:\XH-202615_V25b_successor_holdout\successor_holdout_manifest.json
D:\XH-202615_V25b_successor_holdout\source_file_manifest.jsonl
D:\XH-202615_V25b_successor_holdout\speaker_manifest.json
D:\XH-202615_V25b_successor_holdout\successor_holdout_receipt.json
D:\XH-202615_V25b_successor_holdout\successor_holdout_receipt.sha256
```

## 6. 冻结边界与禁止事项

本阶段已经明确冻结：

- 不读取或重新评估旧 external test 的模型结果；旧 test 仅作为 historical regression；
- 不访问 Dataset A；
- 不重新搜索提交阈值；
- 不修改 `src.infer`；
- 不修改 `run_final.ps1` 默认策略；
- 不训练 v0.2；
- 不把 successor holdout 混入 v0.2 train/dev；
- 不进行两个改动之外的组合搜索。

现有 completion receipt 的边界字段和 sidecar SHA256 已通过校验：

```text
D:\XH-202615_V25b_external_data\phase1r\phase1r_completion_receipt.json
D:\XH-202615_V25b_external_data\phase1r\phase1r_completion_receipt.sha256
```

## 7. Git 与工程落实

Phase 1 冻结 commit：

```text
e7ae7a5059b9a97c20e17f90687c0cad6c982e57
```

Phase 1R 工具和证据落实 commit 链：

```text
0c11f627bb2d9b7b331ea3f0a67093aeb087058c
e477d6b43a83e35e2ecaf8addbdcb9b8bc729815
b037cffc16a0a5f4d6d6b0187fae0f07509ab099
d0328dc51e29da775c1704422cdaa1f1b735c58c
```

新增工具：

- `src/v25b_phase1r_audit.py`：只读审计标签、mixture、pooling、梯度和 enrollment 因果对照；
- `src/v25b_phase1r_finalize.py`：生成最终 completion receipt 和证据摘要；
- `src/v25b_successor_holdout.py`：扫描 successor tar 元数据并冻结 speaker/file manifest。

已执行：

```powershell
python -m compileall -q src
git diff --check
```

两项检查均通过。工作区中另外三个未跟踪文档为此前已有文件，本阶段未纳入上述提交。

## 8. 下一阶段执行计划

### 8.1 v0.2 实现

1. 从现有 pVAD v0.1 建立 successor 分支或独立输出目录，保留 v0.1 checkpoint 不变。
2. 只实现 `enrollment-swap contrastive margin`。
3. 只实现 `log-sum-exp/top-k pooling`。
4. 保持两个 seed、同一 train/dev recipe、同一评估协议。
5. 不加入 pAUC loss、hard-negative balanced sampler 或其他结构变动。

### 8.2 v0.2 验证

1. 先在既有 dev 上做工程和 loss smoke，确认无 NaN、shape 错误和数据泄漏。
2. 完成两个 seed 的训练日志、checkpoint SHA256 和配置 SHA256。
3. 使用冻结的 successor holdout 做一次独立验证；不根据 holdout 重新选 speaker 或搜索阈值。
4. 对比 v0.1/v0.2 的 AUROC、FPR `0.1%/0.5%/1%` recall、target-only、SIR、overlap 和 seed 分歧。
5. 只有 successor holdout 通过后，才讨论 shadow 接入；在此之前保持提交链路不变。

### 8.3 失败回退

若 v0.2 在 successor holdout 上不能证明 conditioning 有效，或出现 NaN、OOM、明显 seed 分歧，则停止继续叠加模块，转入 `STOP_PVAD_AND_PIVOT_V25A`，保留 v0.1 和全部审计证据。

## 9. 权威证据索引

```text
D:\XH-202615_V25b_external_data\phase1\phase1_freeze_receipt.json
D:\XH-202615_V25b_external_data\phase1\phase1_completion_receipt.json
D:\XH-202615_V25b_external_data\phase1r\phase1r_summary.json
D:\XH-202615_V25b_external_data\phase1r\phase1r_completion_receipt.json
D:\XH-202615_V25b_successor_holdout\successor_holdout_receipt.json
```

本文件只记录已经完成并可由上述 receipt 复核的内容；任何 v0.2 训练结果必须另建报告，不得回写为本阶段结果。
