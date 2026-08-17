# XH-202615 V25b Phase 2 v0.2 执行状态与交接

> 记录时间：2026-08-09 19:58（Asia/Shanghai）  
> 当前分支：`v23-faq-compliance-audit`  
> 当前训练门禁：`GO_TO_V25B_V02_TRAINING`  
> 当前最终结论：successor 单次验证已完成，逐 seed 硬门禁失败，结论为 `STOP_PVAD_AND_PIVOT_V25A`

## 1. 文档用途

本文档记录 V25b Phase 2 v0.2 从冻结协议进入实际执行后的状态、证据位置和下一步固定命令。它是执行交接记录，不是最终训练结果报告，也不代表 pVAD 已接入比赛提交链路。

原始协议仍以 [v25b_phase2_v02_training_handoff.md](v25b_phase2_v02_training_handoff.md) 为准；本文件只补充执行进度和已产生的产物。

## 2. 不可突破的边界

- 本阶段只使用 `D:\XH-202615_V25b_external_data\phase1` 的 external train/dev。
- 不访问 `datasetA`，不读取 Phase 1 test recipe，不重新评估旧 external test。
- successor holdout 只能在训练完成后做一次固定验证，不能参与训练、阈值搜索、speaker 选择或参数调整。
- 不修改 `src/infer.py`、`run_final.ps1`、默认 `v5_post_block` 提交策略或提交 JSON。
- 不增加第三版 pVAD、不增加 seed、不引入 TSE、SepFormer、降噪、pAUC/focal loss 或 hard-negative sampler。
- operating point 只能从 external dev 预声明的 `strict`、`balanced`、`recall` 三点中选择。

## 3. 当前完成情况

| 项目 | 状态 | 证据或说明 |
|---|---|---|
| Phase 1R 失败归因 | 已完成 | 结论为 speaker conditioning 无效，不是简单阈值问题 |
| v0.2 配置 | 已冻结 | `configs/v25b_phase2_v02_experiment.json`，SHA256 `72B14C2537EA3F039FE480344ADECA56B4D73DDC3DF5344EE677E860B0A8A6BD` |
| 57 条语义 label patch | 已冻结 | `configs/v25b_phase2_label_patch_manifest.json`，SHA256 `6178A752CBE2C49E565CCBD1005F449802FB60E973BB60707857CB8A45E47FD` |
| Phase 2 实现 | 已落盘 | `src/v25b_phase2_prepare.py`、`src/v25b_phase2_v02.py` |
| top-k pooling 实现 | 已落盘 | `src/v25b_pvad_scaffold.py`；默认 mean 路径保持不变 |
| 单元测试 | 已通过 | `tests/test_v25b_phase2.py`：7/7 |
| compileall / diff check | 已通过 | `python -m compileall -q src tests`、`git diff --check` |
| `SMOKE_ONLY` | 已通过 | v0.1c/v0.2 均参数量 `67684`，loss/gradient finite，v0.2 swap loss 非零 |
| successor recipe freeze | 已完成 | 1536 条，6 条件各 256 条；recipe SHA256 `2506B052E9013DFD965AB2E360CCF7CD34B78CB3F7FF8D124323C13C57449C43` |
| successor 源音频 | 已落盘 | 3613 个文件，823,499,984 bytes；当前尚未用于训练 |
| v0.1c 两个 seed | 已完成 | 两个 checkpoint、curve、summary 均已生成 |
| v0.2 seed 20260808 | 已完成 | 19:46:50 生成 checkpoint、curve、summary，loss gap gate 通过 |
| v0.2 seed 20260809 | 已完成 | 19:57:10 生成 checkpoint、curve、summary，loss gap gate 通过 |
| successor CAM++ embedding | 已完成 | 1254 个唯一音频，recipe hash 一致 |
| successor 最终验证 | 已完成 | 四个 variant/seed 各 1 次，生成 final report |
| A 集 shadow | 禁止 | v0.2 两个 seed 均未通过硬门禁 |

## 4. 已完成训练产物

### 4.1 v0.1c / seed 20260808

- checkpoint：`D:\XH-202615_V25b_external_data\phase2_v02\training\v0.1c\seed_20260808\pvad_v0_1c.pt`
- checkpoint SHA256：`B53077F296462F30B4A21CC2079203208B54F5B9AAE20F851886C5903FEF99A8`
- curve SHA256：`9A559172F8476BC4F0CB1BE9F6BA5EAF54E5C5043DEDD3E788D3619F470D0C28`
- 记录 epoch：8；最大 train-dev loss gap：`0.0150575`；gap gate：通过
- train/dev recipe：`6144 / 1536`
- `dataset_a_accessed=false`；`old_external_test_read=false`

### 4.2 v0.1c / seed 20260809

- checkpoint：`D:\XH-202615_V25b_external_data\phase2_v02\training\v0.1c\seed_20260809\pvad_v0_1c.pt`
- checkpoint SHA256：`D5C03029E354B260B33A0A6DB3203BB4683B1EFEDC6A3DBEAE34F5D3D5F44798`
- curve SHA256：`717C1A9CB12904654D2BDC5A2BA577B91D0D698B1311E113B15DB6E7E6D847F4`
- 记录 epoch：8；最大 train-dev loss gap：`0.00094895`；gap gate：通过
- train/dev recipe：`6144 / 1536`
- `dataset_a_accessed=false`；`old_external_test_read=false`

两个 summary 都记录了相同的 config/patch hash，且未覆盖 Phase 1 旧 checkpoint。

### 4.3 v0.2 / seed 20260808

- checkpoint：`D:\XH-202615_V25b_external_data\phase2_v02\training\v0.2\seed_20260808\pvad_v0_2.pt`
- checkpoint SHA256：`6DF2626B8A6C8B80452021BF41F8B542CB844053D27FA1F99C56B2F3DCC14A9B`
- curve SHA256：`F52BD84448B2D4B619AEA6E3A6BAA9BEBB48C7ED1A7E725FBFF12DC8CBEEAE5E`
- 记录 epoch：8；最大 train-dev loss gap：`0.0379378`；gap gate：通过
- train/dev recipe：`6144 / 1536`
- `dataset_a_accessed=false`；`old_external_test_read=false`

### 4.4 v0.2 / seed 20260809

- checkpoint：`D:\XH-202615_V25b_external_data\phase2_v02\training\v0.2\seed_20260809\pvad_v0_2.pt`
- checkpoint SHA256：`4564969101728753AB3799E9DD641B337E5C9DDB8F7FA3EE4D7FA3A7E1D6CC4B`
- curve SHA256：`3F5C272EE294C0A93C0154694362F7782A3AE0CFD9F50E9E2706BC0FE906D1F4`
- 记录 epoch：8；最大 train-dev loss gap：`0.0171851`；gap gate：通过
- train/dev recipe：`6144 / 1536`
- `dataset_a_accessed=false`；`old_external_test_read=false`

## 5. 当前正在运行的任务

固定命令为：

```powershell
conda run -n voice-recognize python -u -m src.v25b_phase2_v02 train `
  --config configs/v25b_phase2_v02_experiment.json `
  --phase0-config configs/v25b_phase0_experiment.json `
  --external-root D:\XH-202615_V25b_external_data\phase1 `
  --device cuda
```

四个训练任务均已完成，训练进程 PID `17416` / session `76037` 已正常退出。全量训练汇总位于 `D:\XH-202615_V25b_external_data\phase2_v02\phase2_training_summary.json`；不应重复启动训练。

## 6. successor 数据冻结证据

当前 successor recipe 目录：`D:\XH-202615_V25b_successor_holdout\phase2`

- 配方：`successor_mixture_recipes.jsonl`
- 条件：`target_only`、`non_target_only`、`noise_only`、`target_plus_non_target`、`target_plus_noise`、`target_plus_non_target_plus_noise`
- 数量：每条件 256 条，共 1536 条
- source audio：`source_audio\librispeech_slr12_train_clean_100`
- archive SHA256：`D4DDD1D5A6AB303066F14971D768EE43278A5F2A0AA43DC716B0E64ECBBBF6E2`

注意：`v25b_phase2_prepare.py` 已修复 successor receipt 自身 hash 的记录问题。当前 D 盘 receipt 是修复前生成的版本，正式 embedding/验证前必须按下节命令重新生成 receipt sidecar，并再次检查 recipe hash 不变。

## 7. 训练完成后的固定执行顺序

### 7.1 等待并核对四组训练产物

必须存在以下四组文件，每组都要有 checkpoint、`training_curve.csv` 和 `training_summary.json`：

```text
v0.1c / seed 20260808
v0.1c / seed 20260809
v0.2  / seed 20260808
v0.2  / seed 20260809
```

核对内容：variant/seed、parameter count、config hash、patch hash、train/dev recipe count、finite 状态、loss gap gate、Dataset A/旧 external test 访问标志和 checkpoint SHA256。

### 7.2 修正 successor receipt

```powershell
conda run -n voice-recognize python -m src.v25b_phase2_prepare `
  freeze-successor-recipes `
  --output-root D:\XH-202615_V25b_successor_holdout\phase2
```

要求 recipe 内容和 SHA256 与当前冻结记录一致；若发生漂移，立即停止，不得静默覆盖。

### 7.3 生成 successor CAM++ embedding

```powershell
conda run -n voice-recognize python -m src.v25b_phase2_v02 `
  prepare-successor-embeddings `
  --config configs\v25b_phase2_v02_experiment.json `
  --successor-root D:\XH-202615_V25b_successor_holdout `
  --device cuda
```

### 7.4 执行一次最终 successor 验证

```powershell
conda run -n voice-recognize python -m src.v25b_phase2_v02 `
  evaluate `
  --config configs\v25b_phase2_v02_experiment.json `
  --phase0-config configs\v25b_phase0_experiment.json `
  --external-root D:\XH-202615_V25b_external_data\phase1 `
  --successor-root D:\XH-202615_V25b_successor_holdout `
  --device cuda
```

### 7.5 验收输出

报告必须覆盖：

- correct / wrong / random / zero enrollment；
- target-present AUROC；FPR `0.1% / 0.5% / 1%` recall；
- target-only recall；
- SIR、overlap 分桶；
- bootstrap CI；
- v0.1c 与 v0.2、两个 seed 的方向一致性；
- batch=1 延迟、显存、RSS；
- 每个 variant/seed 的逐条失败清单，供后续人工试听和归因。

最终只能输出以下两个结论之一：

```text
GO_TO_V25B_A_SHADOW
STOP_PVAD_AND_PIVOT_V25A
```

在此之前不得读取 Dataset A，也不得修改默认提交链路。

## 8. 当前不应做的事

- 不要因 v0.1c 已完成而提前选择 v0.2 operating point。
- 不要在 successor holdout 上试阈值、改 pooling 或补样本。
- 不要把 v0.2 训练分数当作最终质量结论。
- 不要将 `GO_TO_V25B_A_SHADOW` 写入报告，除非四个训练任务和两 seed successor 门禁均完成。
- 不要删除或覆盖 v0.1、v0.1c 的 checkpoint 和 receipt。

## 9. 交接状态

当前阶段已闭环：配置、patch、实现、smoke、recipe freeze、四组训练、successor embedding 和四个 variant/seed 的单次验证均已完成。最终决策为 `STOP_PVAD_AND_PIVOT_V25A`，不得重跑 holdout、训练第三版 pVAD 或修改默认提交链路。详细结果见 [v25b_phase2_v02_final_evaluation_2026-08-09.md](v25b_phase2_v02_final_evaluation_2026-08-09.md)。

## 10. 本轮核验记录

- `conda run -n voice-recognize python -m unittest discover -s tests -p 'test_v25b_phase2.py' -v`：7/7 通过。
- `python -m compileall -q src tests`：通过。
- `git diff --check`：通过；仅有 Git 对 `src/v25b_pvad_scaffold.py` 的 LF/CRLF 提示，不是内容错误。
- 四个训练目录均存在 checkpoint、`training_curve.csv` 和 `training_summary.json`。
- 四个 summary 的 `epochs_recorded=8`、`loss_gap_pass=true`、`dataset_a_accessed=false`、`old_external_test_read=false`。
- 全量汇总 `D:\XH-202615_V25b_external_data\phase2_v02\phase2_training_summary.json` 状态为 `FULL_PHASE2_TRAINING_COMPLETE`。
- 当前环境未安装 pytest；本轮没有把 pytest 缺失误报为测试失败，使用 Python 标准库 unittest 完成验证。
- successor final report 已生成，四个 variant/seed 的 `successor_evaluation_passes=1`，且 final decision 为 `STOP_PVAD_AND_PIVOT_V25A`。
