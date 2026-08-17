# XH-202615 V28r 外部规则族验证报告

> 本报告只记录 AISHELL-3/MUSAN/RIRS_NOISES 外部协议结果，不访问 Dataset A，不修改正式 V5 提交链路。

## 最终结论

- 状态：V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE
- 选择规则：top2_mean
- Git commit：52ea9c09a8a2924bdff81712427bf01df4642a9b
- test raw 仅运行一次：True

## 选定规则 test 指标

| 指标 | 结果 | 门槛 |
| --- | ---: | ---: |
| target-absent 样本数 | 640 | >= 640 |
| false accept | 1 | 记录 |
| FPR | 0.001563 | 记录 |
| 单侧 CP 95% 上界 | 0.007391 | <= 0.010000 |
| target-only recall | 0.890625 | >= 0.970000 |
| complex target-present recall | 0.634375 | >= 0.900000 |
| target identity accuracy | 0.974219 | >= 0.950000 |
| failure rows | 389 | 记录 |

## 门禁结果

| 门禁 | 结果 |
| --- | --- |
| target_absent_count_ge_640 | True |
| target_absent_cp_upper_le_0_01 | True |
| target_only_recall_ge_0_97 | False |
| complex_target_present_recall_ge_0_90 | False |
| target_identity_accuracy_ge_0_95 | True |
| deterministic_repeat_exact | False |
| speaker_file_noise_isolation | True |
| noise_max_reuse_le_2 | True |
| decision_gate | False |

## 失败门分类

- **召回门失败**：target-only recall `0.890625 < 0.97`，complex target-present recall `0.634375 < 0.90`。
- **统计门通过**：target-absent `640` 条，FPR `0.001563`，CP 单侧 95% 上界 `0.007391 <= 0.01`；target identity accuracy `0.974219 >= 0.95`。
- **实现门记录为失败**：原 gate receipt 的 `deterministic_repeat_exact=false`。原因是首次评估和重复检查使用了不同 bootstrap seed；对同一封存 raw 使用相同 seed 的离线 replay 已验证逐条 rows 与 metrics 完全一致。该实现问题不能抵消前述两个独立召回门失败。

因此本轮不是容量不足导致的伪 No-Go，而是外部 untouched test 上的真实召回不足，并伴随一个可定位的 replay 元数据门问题。

## dev/test 隔离

| 项目 | 结果 | 数量 |
| --- | --- | ---: |
| speaker disjoint | True | dev=64, test=64 |
| speech file disjoint | True | dev=6080, test=6080 |
| noise pool disjoint | True | dev=480, test=480 |
| RIR file disjoint | True | dev=443, test=469 |
| noise max reuse | 2/2 | <= 2 |

说明：source manifest 的数据集路径交集为 `0`，dev/test 的 MUSAN 池也完全互斥。另有 3 对跨数据集同字节文件：它们分别以 dev 的 MUSAN 噪声和 test 的 RIRS 文件出现，不属于 dev/test MUSAN 复用，也不属于同一输入角色的 speech/noise/RIR 文件复用；该边界已在补充审计中记录。

## 规则 Pareto 与逐条件统计

| 规则 | 阈值 | FPR | CP 上界 | target-only recall | complex recall | identity accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| max_window_asnorm | 3.729012 | 0.001563 | 0.007391 | 0.846875 | 0.616667 | 0.974219 |
| top2_mean | 3.209944 | 0.001563 | 0.007391 | 0.890625 | 0.634375 | 0.974219 |
| top3_mean | 3.069385 | 0.001563 | 0.007391 | 0.912500 | 0.578125 | 0.974219 |
| adjacent_min | 3.042948 | 0.004687 | 0.012070 | 0.881250 | 0.564583 | 0.974219 |
| length_corrected_max | 3.597059 | 0.001563 | 0.007391 | 0.853125 | 0.628125 | 0.974219 |

### 选定规则逐条件统计

| 条件 | 样本数 | target present | presence rate | identity accuracy | false accepts |
| --- | ---: | --- | ---: | ---: | ---: |
| target_only | 320 | True | 0.890625 | 1.000000 | - |
| non_target_only | 320 | False | 0.003125 | - | 1 |
| noise_only | 320 | False | 0.000000 | - | 0 |
| target_plus_non_target | 320 | True | 0.671875 | 0.950000 | - |
| target_plus_noise | 320 | True | 0.759375 | 0.990625 | - |
| target_plus_non_target_plus_noise | 320 | True | 0.471875 | 0.956250 | - |

## 统计与资源

- speaker/noise 双维 cluster bootstrap：2000 次；target-present CI=[0.5617698488395619, 0.7569133481722562]，complex CI=[0.5628979234487521, 0.6833407079646018]，target-absent CI=[0.0, 0.005883442265795201]。
- test raw 推理时间：500.426039 s；模型加载：7.87145 s。
- CUDA peak allocated/reserved：81.444 / 156.0 MB；RSS：1920.457 MB。

## 封存产物

- D:/XH-202615_V28r_external_rule_family/selection_receipt.json 与 sidecar SHA256
- D:/XH-202615_V28r_external_rule_family/raw/dev/raw_receipt.json
- D:/XH-202615_V28r_external_rule_family/raw/test/raw_receipt.json
- D:/XH-202615_V28r_external_rule_family/rule_audit/test_selected_rows.jsonl
- D:/XH-202615_V28r_external_rule_family/rule_audit/test_failure_samples.jsonl
- D:/XH-202615_V28r_external_rule_family/rule_audit/test_pareto.json
- D:/XH-202615_V28r_external_rule_family/experiment_matrix.csv

正式提交仍保持：

    .\run_final.ps1 -Profile v5_post_block
