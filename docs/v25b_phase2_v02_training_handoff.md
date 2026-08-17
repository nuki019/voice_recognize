# XH-202615 V25b Phase 2 v0.2 训练执行交接文档

> 文档日期：2026-08-09  
> 当前分支：`v23-faq-compliance-audit`  触发提交：`52ea9c0`  
> 当前门禁：`GO_TO_V25B_V02_TRAINING`  
> 当前状态：协议已冻结；四组训练和 successor 单次验证均已完成，v0.2 两个 seed 硬门禁失败，最终结论为 `STOP_PVAD_AND_PIVOT_V25A`

> 当前执行进度详见 [v25b_phase2_v02_execution_status_2026-08-09.md](v25b_phase2_v02_execution_status_2026-08-09.md)。本文件保留冻结协议，执行状态以该进度文档和 D 盘 receipt/summary 为准。

## 1. 文档目的

本文档把 Phase 1R 已完成的失败归因转换为可执行的 Phase 2 v0.2 训练协议，供后续实现、训练、验收和复盘使用。它不是训练结果报告，也不代表 v0.2 已经达到 shadow 接入条件。

本轮只处理外部数据上的 pVAD 研发线，遵守以下边界：

- 不访问 Dataset A，不用 Dataset A 标签、统计量或错误样本做训练和阈值搜索。
- 不重新评估旧 external test；旧 test 只保留为 historical regression。
- 不修改 `src/infer.py`，不修改 `run_final.ps1`，不改变默认 `v5_post_block` 提交策略。
- 不把 successor holdout 混入训练或 dev。
- 不加入本文件列出的两项改动之外的结构、损失或采样策略。

## 2. 已完成结论

Phase 1R 已使用 external train/dev、Phase 1 checkpoint 和只读审计产物完成。核心结论是：

> 当前 pVAD 的主要失败原因是 **speaker conditioning 无效**，而不是单纯的阈值、hard-negative 覆盖或 mixture 对齐问题。

关键证据：

| 项目 | 结果 |
|---|---:|
| train recipes | 6144 |
| dev recipes | 1536 |
| mixture 对齐失败 | 0 |
| target-present 语义漏标 | 57/7680，约 0.742% |
| 正确 enrollment - 错误 enrollment 正样本 score 中位差 | 0.006896 |
| 正确 enrollment - zero embedding 正样本 score 中位差 | 0.000627 |
| 两个 seed 的正确 enrollment score 相关性 | 0.983668 |
| FPR 1% 下平均 recall | 0.052789 |

正确 enrollment 与错误/zero enrollment 的排序接近，说明当前输出主要由 utterance 声学内容和模型先验决定，尚未形成稳定的目标说话人条件控制。因此本阶段不再继续做全局阈值、pAUC loss、额外 hard-negative sampler 或更多结构搜索。

## 3. 权威证据与数据边界

### 3.1 Phase 1R receipt

| 证据 | 路径 | SHA256 |
|---|---|---|
| Phase 1R completion receipt | `D:\XH-202615_V25b_external_data\phase1r\phase1r_completion_receipt.json` | `DC008C5BD64D4F52A0B9FC4D42B39FB2152AFCB6785BE35C79676D350797F5EA` |
| train recipe | `D:\XH-202615_V25b_external_data\phase1\recipes\train.jsonl` | `DB6921B1136D852BC067F34A650FFE7EE8CB4A049B7D8084E4ECE9F0EE2F4952` |
| dev recipe | `D:\XH-202615_V25b_external_data\phase1\recipes\dev.jsonl` | `44411211AD7BEC65243D7F55EE0A96F1C173F5B6746FD6A19E0A3641965396C1` |
| label audit | `D:\XH-202615_V25b_external_data\phase1r\label_alignment.csv` | `61C91EAE101A818527BE1BB82A19FC63E29D6F86B88384CC6F3063DEA55D1D87` |

Phase 1R 的 `target_presence_mismatch` 分布为：

| split | condition | 数量 |
|---|---|---:|
| train | `target_only` | 16 |
| train | `target_plus_noise` | 15 |
| train | `target_plus_non_target_plus_noise` | 5 |
| train | `target_plus_non_target` | 1 |
| dev | `target_only` | 8 |
| dev | `target_plus_noise` | 8 |
| dev | `target_plus_non_target` | 3 |
| dev | `target_plus_non_target_plus_noise` | 1 |
| **合计** |  | **57** |

这 57 条记录中，recipe 语义字段表示存在 target，但当前能量规则得到的 `label_target_present` 为 false。mixture 的 feature/label 帧对齐仍然通过；因此它们是需要单独记录和修正的语义标签问题，不能写成 mixture 管线失败。

### 3.2 successor holdout

successor holdout 已冻结但尚未用于训练：

| 项目 | 值 |
|---|---|
| 归档 | `D:\XH-202615_V25b_successor_holdout\archives\train-clean-100.tar.gz` |
| 归档 SHA256 | `D4DDD1D5A6AB303066F14971D768EE43278A5F2A0AA43DC716B0E64ECBBBF6E2` |
| holdout speakers | 32 |
| holdout 音频成员 | 3613 |
| 与 Phase 0 namespaced speaker key 交集 | 0 |
| 与 Phase 0 LibriSpeech raw speaker ID 交集 | 0 |
| receipt | `D:\XH-202615_V25b_successor_holdout\successor_holdout_receipt.json` |

holdout speaker 选择规则已经写入 receipt；后续不得重新抽 speaker、重新拆分或根据 holdout 调阈值。

## 4. v0.2 冻结协议

### 4.1 对照组和实验组

为了把“标签修正收益”和“模型改动收益”分开，训练矩阵固定为：

| 变体 | 57 条语义标签 patch | enrollment-swap margin | top-k/log-sum-exp pooling |
|---|---:|---:|---:|
| `v0.1c` | 是 | 否 | 否 |
| `v0.2` | 是 | 是 | 是 |

两种变体均使用相同的：

- train/dev recipes、source audio、CAM++ embedding 和外部 train-only normalizer；
- batch、epoch、学习率、weight decay、早停和梯度裁剪设置；
- seed：`20260808`、`20260809`；
- dev operating points：`strict`、`balanced`、`recall`；
- successor holdout 一次性验证协议。

`v0.1c` 不是新的算法候选，而是 v0.2 的公平控制组。Phase 1 的旧 checkpoint 必须保留，不能被 v0.1c 覆盖。

### 4.2 改动一：enrollment-swap contrastive margin

仅对 target-present 且 enrollment speaker 与 target speaker 不同的训练构造有效的交换对。令：

- `z_correct`：正确 enrollment 下的 target-present logit；
- `z_swapped`：同一 mixture 使用错误 speaker enrollment 后的 target-present logit；
- `m = 0.20`。

新增损失固定为：

```text
L_swap = ReLU(m - (z_correct - z_swapped))
L_total = L_base + 0.25 * L_swap
```

要求：

- 正确 enrollment 与错误 enrollment 的 mixture、特征、随机增强必须完全相同；只替换 enrollment embedding。
- `noise_only`、无 target 的样本和同 speaker enrollment 不计算该项。
- 错误 enrollment 必须来自不同 speaker，不能用随机 zero embedding 代替。
- 不把 `z_swapped` 写入推理输出，不改变现有提交链路。

### 4.3 改动二：masked per-frame top-k normalized log-sum-exp pooling

只替换 utterance-level pooling，不改变 frame head、输入特征、模型宽度或分类类别。对有效帧 logits `z_i`：

```text
k = max(1, ceil(valid_frame_count * 0.25))
S = top_k(z_i, k)
z_pool = 0.50 * logsumexp(S / 0.50) - 0.50 * log(k)
```

固定参数：

- `top_k_ratio = 0.25`
- `temperature = 0.50`
- 使用 batch mask，padding 帧不得进入排序或 log-sum-exp。
- `k=1` 时仍按同一公式计算，避免另写分支造成数值差异。

该改动的依据是 Phase 1R pooling probe：target frame fraction 的中位数约为 `42.631%`，non-speech frame fraction 的中位数约为 `45.516%`，全帧均值会稀释目标帧信号。

### 4.4 明确排除项

本轮不允许加入：

- pAUC 或 focal 类新增损失；
- hard-negative balanced sampler；
- 更换 CAM++、增加 speaker encoder 训练；
- 追加 TSE、SepFormer、降噪或波形增强；
- 调整网络宽度、层数、因果结构或采样协议；
- 根据 successor holdout 或 Dataset A 搜索阈值；
- 修改 `src/infer.py`、`run_final.ps1` 或默认提交 JSON。

## 5. 待落地文件与实现顺序

以下文件已按冻结协议落盘；训练结果和最终验证仍需另行生成报告：

| 文件 | 用途 | 状态 |
|---|---|---|
| `configs/v25b_phase2_v02_experiment.json` | 固定 v0.1c/v0.2 变体、margin、pooling、loss、seed 和输出路径 | 已冻结 |
| `configs/v25b_phase2_label_patch_manifest.json` | 逐条记录 57 个 recipe 的语义修正，不覆盖原始 recipe | 已冻结 |
| `src/v25b_phase2_v02.py` | v0.1c/v0.2 smoke、训练、dev 校准和 holdout 一次性验证入口 | 已落盘 |
| `docs/v25b_phase2_v02_execution_status_2026-08-09.md` | 当前训练进度、产物索引和后续固定命令 | 已新增 |
| `docs/v25b_phase2_v02_training_report.md` | 训练完成后的结果报告，不能回写本交接文档 | 待训练完成后新增 |

### 5.1 label patch manifest 要求

patch manifest 必须以 `recipe_id` 为主键，并至少包含：

```text
recipe_id
split
condition
target_speaker_id
original_target_field_present
original_label_target_present
patched_target_present
reason
source_label_alignment_sha256
```

约束：

1. 恰好 57 条，不能通过阈值重新发现或扩大集合。
2. 原始 `train.jsonl`、`dev.jsonl` 保持不变；patch 作为训练读取时的 overlay。
3. 每条 patch 必须能回指 `label_alignment.csv` 的唯一 `recipe_id`。
4. patch 只修正已审计的语义 presence 字段；不得借机修改 source、gain、SNR、SIR、overlap、frame 边界或 enrollment。
5. 生成后记录 manifest SHA256，并在 v0.1c/v0.2 checkpoint 中写入该 hash。

## 6. 训练前检查

配置和 patch manifest 完成后，按以下顺序检查：

1. JSON 可解析，recipe 数量仍为 train `6144`、dev `1536`。
2. patch 数量为 `57`，recipe ID 无重复、无缺失、无越界。
3. train/dev recipe SHA256 与本文件第 3 节一致；若发生变化，停止并重新冻结，不得静默覆盖。
4. successor holdout 只作为验证输入，训练路径中不得出现 `D:\XH-202615_V25b_successor_holdout`。
5. 任意路径包含 `datasetA`、`Dataset A` 或其别名时直接失败。
6. 逐 batch 检查 feature、frame label、mask 和 embedding shape；检查所有 loss 与 gradient 为 finite。
7. v0.1 旧 checkpoint、v0.1c 输出、v0.2 输出使用不同目录。
8. 运行 `compileall` 和 `git diff --check`，再执行 `SMOKE_ONLY`；smoke 通过前不得启动全量训练。

Phase 2 入口已经落盘，下面的命令是已执行过的 smoke 固定接口；全量训练正在按同一配置继续执行：

```powershell
conda run -n voice-recognize python -m src.v25b_phase2_v02 smoke `
  --config configs/v25b_phase2_v02_experiment.json `
  --patch-manifest configs/v25b_phase2_label_patch_manifest.json `
  --external-root D:\XH-202615_V25b_external_data\phase1 `
  --successor-root D:\XH-202615_V25b_successor_holdout `
  --smoke-only
```

## 7. 固定训练与验证顺序

### 7.1 训练

仅在 smoke 通过后，依次训练四个任务：

```text
v0.1c / seed 20260808
v0.1c / seed 20260809
v0.2  / seed 20260808
v0.2  / seed 20260809
```

每个任务必须保存：

- 训练曲线和每 epoch loss；
- checkpoint 及 SHA256；
- phase2 config SHA256；
- patch manifest SHA256；
- train/dev recipe SHA256；
- normalizer 和 CAM++ embedding manifest SHA256；
- GPU、显存、耗时和数据缓存统计；
- NaN/Inf、OOM、early-stop 和 adaptive regularization 状态。

### 7.2 external dev operating point

每个 seed 只使用 external dev 选择 `strict`、`balanced`、`recall` 中的一个 operating point。选择规则预声明为：

1. 先要求接受样本 precision `>= 0.90`；
2. 在合格点中最大化 `recall_at_1pct_fpr`；
3. 若没有点满足 precision 门槛，记录失败，不新增阈值；
4. dev 选择结果不能再用 successor holdout 或 Dataset A 修改。

### 7.3 successor holdout

v0.1c 和 v0.2 各执行一次 successor holdout 验证，不能在 holdout 上重新训练、选 speaker、调 margin、调 pooling 参数或补 hard negative。对比必须使用相同验证脚本和相同 operating point 规则。

## 8. 验收门禁

### 8.1 工程硬门禁

- smoke 通过，所有张量 shape 一致；
- 全部 loss、gradient、预测 score 为 finite；
- 无 Dataset A 路径访问；
- 无 successor holdout 训练访问；
- 两个 seed 均产出完整 receipt；
- `v0.1c` 和 `v0.2` 的 recipes、normalizer、CAM++ embedding 一致；
- 不触碰 `src.infer.py`、`run_final.ps1`。

### 8.2 successor 外部质量门禁

每个 seed 均需检查：

| 指标 | 门槛 |
|---|---:|
| target-present AUROC | `>= 0.95` |
| FPR 1% 下整体 recall | `>= 0.70` |
| SIR `<= 0 dB` recall | `>= 0.50` |
| target-only decision recall | `>= 0.95` |
| 正确 enrollment - 错误 enrollment 中位 score 差 | `>= 0.02` |
| 主指标 bootstrap CI 下界 | `> 0` |
| 两个 seed 主指标方向 | 一致 |

“方向一致”至少覆盖 AUROC、FPR 1% recall、SIR `<=0dB` recall 和正确/错误 enrollment gap。单个 seed 通过、另一个 seed 失败时，不得进入 shadow。

### 8.3 允许的最终决策

训练和 successor 验证结束后，只允许写入以下两个结果之一：

```text
GO_TO_V25B_A_SHADOW
STOP_PVAD_AND_PIVOT_V25A
```

其中 `GO_TO_V25B_A_SHADOW` 还不等于修改默认提交链路；它只允许在预声明的灰度协议下对 Dataset A 做一次 shadow 评估。只有后续独立门禁也通过，才可讨论 shadow 集成。

## 9. 失败回退

出现以下任一情况，立即停止该变体，不再加模块：

- NaN、Inf、OOM 或重复失败的 CUDA/数据异常；
- patch 数量不是 57 或 recipe hash 漂移；
- 正确/错误 enrollment score gap 没有达到 `0.02`；
- successor holdout 的任一硬门禁失败；
- 两个 seed 方向相反或 bootstrap CI 下界不大于 0；
- 训练代码读取 Dataset A 或把 holdout 写入训练缓存。

回退时保留 v0.1、v0.1c 的完整日志和所有审计证据，但不接入 `src.infer`，不改 `run_final.ps1`，最终决策写为：

```text
STOP_PVAD_AND_PIVOT_V25A
```

## 10. 当前交接清单

- [x] Phase 0 外部归档、license 和 speaker/file split 已冻结。
- [x] Phase 1 train/dev recipes 已冻结。
- [x] Phase 1R 完成 receipt 已生成并校验 sidecar SHA256。
- [x] speaker conditioning 无效已作为主要失败原因冻结。
- [x] successor holdout 已冻结且与已知 speaker disjoint。
- [x] v0.2 只允许两项模型改动已冻结。
- [x] 写入并冻结 phase2 config。
- [x] 写入并冻结 57 条 label patch manifest。
- [x] 新增 Phase 2 smoke/训练/验证入口。
- [x] 完成四个训练任务（v0.1c/v0.2 各两个 seed，均已生成 checkpoint、curve、summary）。
- [x] 完成每个变体一次 successor holdout 验证。
- [x] 输出 `STOP_PVAD_AND_PIVOT_V25A`。

本交接文档完成后，下一次工程动作应从 phase2 config、patch manifest 和 `SMOKE_ONLY` 开始，不应直接启动全量训练，更不应修改比赛默认提交策略。
