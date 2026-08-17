# XH-202615 V25b Phase 2 v0.2 最终训练与 successor 验证报告

> 验证日期：2026-08-09
> 协议：`XH-202615-V25b-Phase2-v0.2`
> 最终决策：`STOP_PVAD_AND_PIVOT_V25A`

## 1. 结论

V25b v0.2 已按冻结协议完成独立训练和 successor holdout 单次验证。四个 variant/seed 均完成一次验证，但 v0.2 两个 seed 都未通过硬门禁，因此不能进入 `GO_TO_V25B_A_SHADOW`，也不能修改默认提交链路。

本报告的结论不是由两 seed 均值决定，而是逐 seed 检查后的结果：

```text
STOP_PVAD_AND_PIVOT_V25A
```

本轮不再训练第三版 pVAD，不重新评估旧 external test，不访问 Dataset A，不搜索 successor 阈值。

## 2. 冻结协议与数据边界

- v0.1c：57 条语义 patch + Phase 1 mean pooling，无模型新增项。
- v0.2：只增加 enrollment-swap contrastive margin 和 masked top-k normalized log-sum-exp pooling。
- swap loss：`L_total = L_base + 0.25 * ReLU(0.20 - (z_correct - z_swapped))`。
- pooling：`top_k_ratio=0.25`、`temperature=0.50`，`k=max(1, ceil(valid_frames*0.25))`。
- seed：`20260808`、`20260809`；train/dev recipe：`6144/1536`；epoch：8。
- successor recipes：1536 条，6 个条件各 256 条；recipe SHA256：`2506B052E9013DFD965AB2E360CCF7CD34B78CB3F7FF8D124323C13C57449C43`。
- successor embedding：1254 个唯一音频，1536 条 recipe 复用；设备为 CUDA。

最终报告的边界字段全部通过：

```text
dataset_a_accessed=false
old_external_test_read=false
phase1_test_recipe_read=false
src_infer_imported=false
run_final_modified=false
submission_chain_changed=false
```

`strict/balanced/recall` operating point 只在 external dev 上选择；四个报告最终均选择预声明的 `recall` 点，successor 未用于调点。

## 3. 主指标与逐 seed 门禁

阈值：AUROC `>=0.95`；实际 FPR 不超过 1%；recall@1% FPR `>=0.70`；SIR `<=0 dB` recall `>=0.50`；target-only decision recall `>=0.95`；correct-wrong 中位差 `>=0.02`。

| variant | seed | AUROC | 实际 FPR | recall@1% FPR | SIR<=0dB recall | target-only recall | correct-wrong gap | gate | 失败条数 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v0.1c | 20260808 | 0.802272 | 0.011719 | 0.000000 | 0.000000 | 0.375000 | -0.000148 | FAIL | 575 |
| v0.1c | 20260809 | 0.804564 | 0.011719 | 0.000000 | 0.000000 | 0.441406 | 0.000439 | FAIL | 500 |
| v0.2 | 20260808 | 0.935530 | 0.011719 | 0.207031 | 0.449102 | 0.343750 | 0.001257 | FAIL | 620 |
| v0.2 | 20260809 | 0.910145 | 0.011719 | 0.058594 | 0.089820 | 0.500000 | 0.000886 | FAIL | 487 |

实际 FPR 为 `0.011719` 是 512 个负样本上的有限分辨率结果，仍高于 1% 门槛。v0.2 相比 v0.1c 的 AUROC 和低 SIR recall 有改善，但没有达到独立验证门槛，且 enrollment 条件差距仍远低于 `0.02`。

## 4. correct/wrong/random/zero enrollment 对照

下表为 successor 上 target-present score 中位数 / AUROC。`random` 对应随机交换 enrollment，`zero` 对应 zero embedding。

| variant | seed | correct | wrong | random | zero |
|---|---:|---:|---:|---:|---:|
| v0.1c | 20260808 | 0.982919 / 0.802272 | 0.983464 / 0.789668 | 0.983122 / 0.800293 | 0.950092 / 0.803020 |
| v0.1c | 20260809 | 0.981050 / 0.804564 | 0.980626 / 0.785555 | 0.979532 / 0.783618 | 0.912610 / 0.788155 |
| v0.2 | 20260808 | 0.985069 / 0.935530 | 0.982862 / 0.914398 | 0.982660 / 0.913027 | 0.978485 / 0.914684 |
| v0.2 | 20260809 | 0.988415 / 0.910145 | 0.987104 / 0.893150 | 0.986998 / 0.891109 | 0.985201 / 0.882880 |

v0.2 的正确 enrollment 分数略高于错误 enrollment，但差距只有 `0.001257` 和 `0.000886`；zero embedding 仍接近正确 enrollment，说明目标说话人条件尚未形成足够稳定的身份选择能力。

## 5. Speaker-cluster bootstrap CI

每个 variant/seed 使用 32 个 speaker cluster、1000 次 bootstrap。区间为 95% percentile CI 的 `[lower, upper]`。

| variant | seed | AUROC CI | recall@1% FPR CI | SIR<=0dB CI | gap CI |
|---|---:|---:|---:|---:|---:|
| v0.1c | 20260808 | [0.772433, 0.832087] | [0, 0] | [0, 0] | [-0.001371, 0.000657] |
| v0.1c | 20260809 | [0.775455, 0.833228] | [0, 0] | [0, 0] | [-0.001491, 0.002430] |
| v0.2 | 20260808 | [0.922195, 0.947965] | [0.107035, 0.376961] | [0.251324, 0.680848] | [0.000772, 0.001880] |
| v0.2 | 20260809 | [0.891670, 0.927176] | [0.003952, 0.190993] | [0, 0.387535] | [0.000440, 0.001352] |

v0.2 两个 seed 的主要 gap CI 下界虽为正，但幅度仍远小于 `0.02`；seed 20260809 的 SIR CI 下界为 0，不能视为稳定通过。

## 6. 两个 seed 分歧

| variant | successor correct score cosine correlation | strict disagreement | balanced disagreement | recall disagreement |
|---|---:|---:|---:|---:|
| v0.1c | 0.987861 | 14.45% | 18.42% | 17.38% |
| v0.2 | 0.832687 | 11.78% | 15.30% | 14.78% |

v0.2 的 seed 相关性明显低于 v0.1c，说明该改动在 successor 上存在较强的 seed 敏感性；虽然决策方向字段被报告为一致，但这不抵消逐 seed 硬门禁失败。

## 7. batch=1 性能

以下是 pVAD batch=1 probe 的模型侧指标，不等同于完整比赛提交脚本的总耗时。

| variant | seed | mean ms | p95 ms | CUDA allocated MB | CUDA reserved MB | RSS MB |
|---|---:|---:|---:|---:|---:|---:|
| v0.1c | 20260808 | 3.357 | 3.861 | 10.620 | 124.0 | 5905.1 |
| v0.1c | 20260809 | 3.270 | 4.164 | 10.620 | 124.0 | 5911.4 |
| v0.2 | 20260808 | 3.522 | 5.064 | 10.620 | 124.0 | 6216.7 |
| v0.2 | 20260809 | 4.135 | 4.983 | 10.620 | 124.0 | 6219.6 |

v0.2 的资源占用和延迟略高于控制组，但质量硬门禁已经失败，因此不能用效率收益抵消质量失败。

## 8. 失败清单

每个 variant/seed 均保留逐条失败 CSV，包含 `recipe_id`、condition、target/enrollment speaker、预测分数、active ratio、target run、posterior margin、SIR bucket 和 overlap bucket，便于后续人工试听与归因。

| variant | seed | failure CSV |
|---|---:|---|
| v0.1c | 20260808 | `D:\XH-202615_V25b_external_data\phase2_v02\evaluation\v0.1c\seed_20260808\successor_correct_failures.csv` |
| v0.1c | 20260809 | `D:\XH-202615_V25b_external_data\phase2_v02\evaluation\v0.1c\seed_20260809\successor_correct_failures.csv` |
| v0.2 | 20260808 | `D:\XH-202615_V25b_external_data\phase2_v02\evaluation\v0.2\seed_20260808\successor_correct_failures.csv` |
| v0.2 | 20260809 | `D:\XH-202615_V25b_external_data\phase2_v02\evaluation\v0.2\seed_20260809\successor_correct_failures.csv` |

## 9. 证据索引与复现边界

- final report：`D:\XH-202615_V25b_external_data\phase2_v02\phase2_final_report.json`，当前文件 SHA256 `8C3EEB79E273A7CB2D1514B3A40DBF866E00516EBA360AD7833A5E59BA319344`。
- successor recipe receipt：`D:\XH-202615_V25b_successor_holdout\phase2\successor_recipe_freeze_receipt.json`，SHA256 `2A4A2DD0DFAA7BE10C1A67C32ABC0DAE3703CC54753E13D655D2442D4B63A789`。
- receipt sidecar：`D:\XH-202615_V25b_successor_holdout\phase2\successor_recipe_freeze_receipt.sha256`。
- successor embedding：`successor_camp_embeddings.npz` SHA256 `B845C17F5A88DA99FA73F2646906FAE4332BAFCD590C76FE1CED6D80C34C5CE7`；索引 JSON SHA256 `7639E0CF6CC65E8F91957176E577A3F804819D206BD7C94CCF42FF309812529E`。
- training summary：`D:\XH-202615_V25b_external_data\phase2_v02\phase2_training_summary.json`，状态 `FULL_PHASE2_TRAINING_COMPLETE`。

固定验证命令：

```powershell
conda run -n voice-recognize python -m src.v25b_phase2_v02 evaluate `
  --config configs\v25b_phase2_v02_experiment.json `
  --phase0-config configs\v25b_phase0_experiment.json `
  --external-root D:\XH-202615_V25b_external_data\phase1 `
  --successor-root D:\XH-202615_V25b_successor_holdout `
  --device cuda
```

该命令已执行一次；脚本拒绝第二次 holdout pass。后续不得通过重跑、换 seed、调阈值或修改 recipe 规避本次 No-Go。
