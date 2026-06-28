# XH-202615 最终提交就绪审计

本文档按原 `/goal` 要求，对 V4/V5 工程闭环、交付物、验证证据和剩余边界做最终审计。结论先行：**当前仓库已经具备固定默认 profile、可运行回退、runtime report、提交 JSON 严格校验和完整实验报告；但当前工作区没有官方真实 B 集，因此只能称为“真实 B 提交前条件就绪”，不能声称已经在官方 B 集上验证通过。**

## 1. 当前边界

| 项目 | 状态 | 证据 |
| --- | --- | --- |
| 官方真实 B 集 | 不存在于当前工作区 | 根目录只有 `datasetA`，未发现 `datasetB`、`testB`、`hidden`、`submit` 类真实输入文件 |
| 合成 locked-B stress | 已完成 | `outputs/stress_eval_manifest_locked_b.csv`，`1800` 行，SHA256 `C946A87411FD3CC67F41D9221C3B6499AE9CE5494ED94FE6AFB46159FC281900` |
| 真实提交默认 profile | 已固定 | `run_final.ps1` 默认 `v5_post_block` |
| V5 规则 | 已锁死 | `configs/speaker_aware_v5_post_block.yaml` 中 `rule_locked: true`、`threshold_tuning_allowed: false` |
| 最终提交校验 | 已接入 | `run_final.ps1 -ValidateSubmission -ValidationReport ...` |
| 可运行回退 | 已保留 | `v42_balanced` 与 `v2_safe` |
| V4.1 RR-priority | 仅离线 ablation | `configs/speaker_aware_v41_fused.yaml` 状态为 `offline_replay_candidate` |
| GitHub main 同步 | 已完成 | 使用 `gh api repos/nuki019/voice_recognize/commits/main --jq .sha` 验证远端 main |

真实 B 集到手后只允许运行固定命令：

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

## 2. 阶段审计

| 阶段 | 原要求 | 当前状态 | 主要证据 | 审计判断 |
| --- | --- | --- | --- | --- |
| 阶段 0 复现实验基座 | 固化 V2/V3.1 指标，建立实验矩阵 | 已完成 | `docs/reproducibility_baseline.md`；`outputs/experiment_matrix.csv` 24 行，SHA256 `2F6499D9B9B7B5627DBC520AB8B04FCC24BFB864889405E5361D32DFEDAC65F6` | 通过 |
| 阶段 1 V4 校准型二阶拒识器 | 5 折 OOF、V2 paired 对比、Pareto、配置 | 已完成 | `src/calibrate_decision.py`；`configs/speaker_aware_v4_calibrated.yaml`；`docs/v4_calibrated_decision_results.md` | 通过 |
| 阶段 2 V4.1 ERes2NetV2 融合 | 灰区触发、触发率 <=30%、融合配置和报告 | 已完成为离线闭环 | `src/append_eres2net_scores.py`；`configs/speaker_aware_v41_fused.yaml`；`docs/v41_eres2net_fusion_results.md` | 通过，但不作为在线回退 |
| 阶段 3 领域语法纠错 | dev 词典风险隔离，局部实体归一，消融报告 | 已完成 | `src/domain_grammar.py`；`configs/domain_entities.yaml`；`docs/domain_grammar_correction_results.md` | 通过 |
| 阶段 4 soft gate / TSE 预研 | soft gate 实现，低 SNR/重叠 probe，不破坏主链路 | 已完成 probe | `src/soft_segment_gate.py`；`docs/soft_gate_tse_probe_results.md` | 通过，结论是不默认启用 |
| 阶段 5 SNR/重叠压力评测 | 构造 -5/0/5dB、0-100% 重叠 stress 集，输出切片指标 | 已完成并扩展 locked-B stress | `src/build_stress_eval_set.py`；`docs/stress_eval_results.md`；`outputs/stress_eval_metrics_locked_b_*.csv` | 通过 |
| 阶段 6 V5 post-ASR block | 锁定规则、独立 stress、显著性、效率、默认 profile | 已完成 | `src/post_asr_block.py`；`docs/post_asr_block_results.md`；`configs/speaker_aware_v5_post_block.yaml` | 通过 |

## 3. 关键指标审计

| 配置 | Full A CER | Full A RR | locked-B stress CER | locked-B stress RR | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| V2 | `0.402019` | `0.898734` | `0.800313` | `0.795556` | 安全回退 |
| V4.2 | `0.389403` | `0.898734` | `0.799531` | `0.795556` | A-like 候选和可运行回退 |
| V5 post-block | `0.396131` | `0.930380` | `0.741628` | `0.874444` | 当前 B-oriented 默认候选 |

V5 post-block 的锁定规则：

```text
text_len>=11 AND segment_mean_score<=0.28
```

该规则只拦截已接受样本，不救援已拒识样本；特征来自推理时可获得的 accepted 文本长度和 segment evidence mean score。

## 4. 显著性与效率审计

| 项目 | 证据 | 判断 |
| --- | --- | --- |
| V5 vs V4.2 locked-B CER | bootstrap p=`0.000000` | 显著优于 V4.2 |
| V5 vs V4.2 locked-B RR | McNemar p=`8.470329e-22` | 显著优于 V4.2 |
| V5 vs V2 locked-B CER | bootstrap p=`0.000000` | 显著优于 V2 |
| V5 vs V2 locked-B RR | McNemar p=`8.470329e-22` | 显著优于 V2 |
| V5 locked-B validated runtime | `385.950s`，按负样本复跑计 | 优于 V4.2 `491.534s` |
| Full-A final script dry-run | positive `406.455s`，negative `140.521s` | 默认入口可运行 |
| 提交 JSON strict 校验 | full-A negative `474/474` 通过；默认 V5 正/负 limit=1 strict smoke 通过；`v42_balanced`、`v2_safe` limit=1 strict smoke 通过 | 提交流程可校验 |
| 提交证据 manifest | `src.package_submission` smoke 通过；`run_final.ps1` 禁止 `-WithLabel -PackageManifest`；默认要求 strict-final validation；clean 状态下 manifest `git.dirty=false`；记录 branch/upstream/ahead/behind；submission SHA256、runtime rows/input/output 与 validation/submission 一致 | 本地证据链可生成 |

注意：`locked-B` 是合成压力集，不是官方真实 B。它只能证明当前策略比 V2/V4.2 更贴近题目描述风险，不能替代官方 B 分数。

## 5. 最终交付审计

| 原最终交付项 | 当前文件或证据 | 状态 |
| --- | --- | --- |
| V2 默认安全配置仍可用 | `configs/speaker_aware_v2.yaml`；`run_final.ps1 -Profile v2_safe` smoke 通过 | 已满足 |
| V3.1 RR-stable 配置仍可用 | `configs/speaker_aware_v3.yaml`；`docs/stage2_dynamic_and_segment_gate_results.md` | 已满足 |
| V4 calibrated 配置 | `configs/speaker_aware_v4_calibrated.yaml` | 已满足 |
| 若有效，V4.1 fused 配置 | `configs/speaker_aware_v41_fused.yaml`，离线候选 | 已满足，但不进入在线提交 |
| 完整实验矩阵 | `outputs/experiment_matrix.csv`，SHA256 `2F6499...` | 已满足 |
| Pareto 前沿 | `outputs/v4_pareto_front.csv`、`outputs/v41_pareto_front.csv` | 已满足 |
| 显著性检验结果 | `src/paired_significance.py`；`outputs/paired_significance_*.json` | 已满足 |
| 灰度切流策略 | `docs/final_v4_v5_implementation_report.md` 第 6 节 | 已满足 |
| 降级策略 | `docs/final_v4_v5_implementation_report.md` 第 7 节 | 已满足 |
| 最终总结文档 | `docs/final_v4_v5_implementation_report.md` | 已满足 |
| 提交前 JSON 校验 | `src/validate_submission.py`；`run_final.ps1 -ValidateSubmission`；strict 模式递归拦截 `label/cer/ref_chars/识别文本` | 已补齐 |
| 提交证据 manifest | `src/package_submission.py`；`run_final.ps1` 入口禁止 `-WithLabel -PackageManifest`；默认要求 strict-final validation，并校验 validation、runtime、submission 三者一致性 | 已补齐 |

## 6. 硬停止条件审计

| 硬停止条件 | 当前证据 | 判断 |
| --- | --- | --- |
| V4/V4.1 无法同时满足 `CER<=0.402019` 和 `RR>=0.898734` | V4 online `0.390980/0.898734`；V4.1 logistic `0.389929/0.898734` | 未触发 |
| 显著性检验未通过 | V4 对 V2 OOF 显著；V4.1 不显著所以未替换默认；V5 locked-B 显著 | 未触发 |
| ERes2NetV2 触发率超过 30% 且无法压缩 | V4.1 使用 `[0.16,0.36]`，触发 `28.94%` | 未触发 |
| 新增模块导致推理崩溃或无法稳定回退 | `run_final.ps1` 默认、`v42_balanced`、`v2_safe` smoke 均有记录 | 未触发 |
| 发现训练特征存在标签污染 | V4/V5 文档明确不使用 `label/cer/ref_chars` 作为推理特征；dev 词典仅 after-decision/local ablation | 未触发 |

## 7. 最终提交操作清单

真实 B 集到手后，按以下顺序执行，不调阈值、不换策略：

1. 运行静态封板审计：

```powershell
.\run_preflight.ps1
```

该命令不加载模型、不跑推理，会执行 `python -m compileall src`、解析 `run_final.ps1`、运行 `python -m src.final_submission_schema_smoke`、运行 `python -m src.final_package_manifest_smoke`，并运行 `python -m src.final_readiness_audit --output outputs\final_readiness_static_audit.json`，检查默认 profile、V5 post-block 规则、配置锁定、strict-final/manifest 守门、提交 JSON schema、package manifest 一致性和关键文档口径。

2. 运行默认 V5：

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

3. 检查 `outputs\submission_validation.json`：

```text
ok == true
strict_final == true
missing_count == 0
extra_count == 0
submission_duplicate_id_count == 0
strict_extra_field_rows == 0
forbidden_final_field_count == 0
result_final_cer_empty == true
result_duration_present == true
```

同时检查 `outputs\submission_manifest.json`：

```text
validation_ok == true
git.dirty == false
git.branch 记录当前分支
git.upstream 记录 upstream
git.ahead / git.behind 记录本地与 upstream 分叉计数
consistency.runtime_rows_match_validation == true
consistency.runtime_output_matches_submission == true
consistency.validation_submission_matches_submission == true
consistency.runtime_input_matches_expected == true
consistency.validation_input_matches_expected == true
consistency.runtime_data_root_matches_expected == true
consistency.validation_data_root_matches_expected == true
```

4. 如需重新生成本地提交证据 manifest：

```powershell
python -m src.package_submission --submission outputs\submission.json --runtime-report outputs\submission_runtime.json --validation-report outputs\submission_validation.json --output outputs\submission_manifest.json --profile v5_post_block --data-root <TEST_ROOT> --input-jsonl <TEST_JSONL>
```

该 manifest 会记录 `submission.json`、runtime report、validation report 的 SHA256、文件大小、关键 runtime 摘要、validation 摘要、Git branch/upstream/ahead/behind 和 cross-report consistency。默认情况下，`run_final.ps1` 会拒绝 `-WithLabel -PackageManifest`，`src.package_submission` 会拒绝非 strict-final validation report，也会拒绝 submission、validation report 与 runtime report 不一致的证据组合；只有开发调试才允许显式传入 `--allow-non-strict-validation`。比赛上传仍只上传赛题要求的 `outputs\submission.json`。

5. 若默认 V5 dry-run 异常，先回退 V4.2：

```powershell
.\run_final.ps1 -Profile v42_balanced -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v42.json -RuntimeReport outputs\submission_v42_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v42_validation.json -PackageManifest outputs\submission_v42_manifest.json
```

6. 若 V4.2 仍异常，再回退 V2：

```powershell
.\run_final.ps1 -Profile v2_safe -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v2.json -RuntimeReport outputs\submission_v2_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v2_validation.json -PackageManifest outputs\submission_v2_manifest.json
```

## 8. 不再继续投入的方向

- 不再调 V5 post-block 阈值。
- 不把 A-like 最优作为最终主线。
- 不把 V4.1 RR-priority 当作当前 `run_final.ps1` 在线回退。
- 不默认启用 soft gate 或 TSE。
- 不把完整 dev 标签词典作为接受信号。

## 9. 审计结论

当前状态为：

```text
条件就绪：可以等待真实 B 输入并按固定命令生成提交 JSON。
未完全闭环：官方真实 B 集不在当前工作区，无法验证官方 B 实际 CER/RR/效率。
```

因此，后续唯一高优先级动作是拿到真实测试输入后运行固定提交命令并保存 runtime、validation 和 SHA256。除非真实 dry-run 失败，不应继续扩展模型或重新搜索阈值。真实测试集到手后的逐步执行清单见 `docs/final_test_runbook.md`。

后续研发方向另见 `docs/future_version_roadmap.md`。该文档只用于提交后或新验证集到位后的版本规划，不改变当前封板默认策略。
