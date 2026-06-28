# XH-202615 V4/V5 语音拒识优化最终实施报告

本文档汇总阶段 0 到阶段 5 的工程闭环、关键指标、是否替换默认配置的判断，以及后续人工决策建议。结论先行：**A 榜不决定最终入围，最终提交应面向隐藏 B、脚本复核与效率选择一个固定默认 profile。V4.2 是原始 A 集最佳平衡候选，但只适合 A-like 临时榜；V5 post-block 已在未参与搜索源样本的 locked B stress manifest 上显著优于 V2/V4.2，且负样本效率复跑通过，当前建议设为最终 B-oriented 固定默认 profile。**

## 1. 当前基线

| 配置 | 正样本 CER | 负样本 RR | 正样本误拒 | 负样本误接受 | 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| ASR-only `SenseVoice + VAD` | `0.372056` | - | - | - | 正样本识别上界参考 |
| 早期 `SenseVoice + CAM++ t=0.28 + 词典` | `0.460576` | `0.896624` | `369/1364` | `49/474` | 静态阈值基线 |
| V2 `calibrated_dynamic` | `0.402019` | `0.898734` | `341/1364` | `48/474` | 必须保留的安全回退 |
| V3.1 RR-stable posthoc | `0.406013` | `0.907173` | `347/1364` | `44/474` | RR 优先备选 |
| V4 online `calibrated_model` | `0.390980` | `0.898734` | `295/1364` | `48/474` | A 集平衡候选 |
| V4.2 online + grammar | `0.389403` | `0.898734` | `295/1364` | `48/474` | A-like 临时榜候选 |
| V5 post-block candidate | `0.396131` | `0.930380` | `312/1364` | `33/474` | B-oriented 主候选，建议最终默认 |

按 `0.4*(1-CER)+0.4*RR` 粗略估算，V5 post-block 在 full A 的质量分约 `0.613700`，高于 V4.2 的 `0.603733` 和 V4.1 RR-priority 的 `0.606993`。因此最终决策不能只看 A 集 CER，应同时看 RR、独立 stress 泛化与效率。

## 2. 阶段方法

### 阶段 0：复现实验基座

产物：

- `docs/reproducibility_baseline.md`
- `outputs/experiment_matrix.csv`

作用：

- 固化 V2/V3.1 指标、输入 CSV hash、字段表头和实验矩阵格式。
- 约束后续所有实验必须记录 commit、dirty 状态、输入 hash、随机种子和关键指标。

### 阶段 1：V4 校准型二阶拒识器

产物：

- `src/calibrate_decision.py`
- `src/calibrated_model.py`
- `configs/speaker_aware_v4_calibrated.yaml`
- `docs/v4_calibrated_decision_results.md`
- `docs/v4_online_status_and_next_plan.md`

方法：

- 使用 V3.1 full A CSV 离线训练 L2 logistic 二阶段模型。
- 特征只来自推理时可获得字段：speaker score、domain score、文本长度、质量特征、segment evidence。
- 不使用 `label`、`cer`、`ref_chars`、人工修正文本或完整 dev 标签词典作为推理特征。

结果：

| 指标 | V4 OOF | V4 online |
| --- | ---: | ---: |
| CER | `0.392662` | `0.390980` |
| RR | `0.898734` | `0.898734` |
| 正样本误拒 | `285` | `295` |
| 负样本误接受 | `48` | `48` |
| bootstrap p-value | `0.000000` | - |
| McNemar p-value | `0.000000` | - |

判断：V4 显著降低 CER 且不增加 false accept，可作为 A 集主候选，但 V2 保留为回退。

### 阶段 2：V4.1 ERes2NetV2 融合

产物：

- `src/append_eres2net_scores.py`
- `configs/speaker_aware_v41_fused.yaml`
- `docs/v41_eres2net_fusion_results.md`

方法：

- 只在 CAM++ 灰区 `[0.16, 0.36]` 触发 ERes2NetV2。
- 触发 `532/1838 = 28.94%`，满足 `<=30%` 成本约束。

结果：

| 候选 | CER | RR | 正样本误拒 | 负样本误接受 | 判断 |
| --- | ---: | ---: | ---: | ---: | --- |
| V4.1 logistic rescue | `0.389929` | `0.898734` | `282` | `48` | CER 小幅改善，但 bootstrap p=`0.155`，不替换 V4 |
| V4.1 stump block RR | `0.398129` | `0.915612` | `301` | `40` | RR 提升，CER 回退，作为离线 RR-priority 参考 |

判断：V4.1 保留为离线 ablation/RR-priority 参考，不作为默认，也不作为当前 `run_final.ps1` 在线回退；配置文件自身仍标注为 `offline_replay_candidate`。

### 阶段 3：V4.2 领域语法纠错

产物：

- `configs/domain_entities.yaml`
- `src/evaluate_domain_correction.py`
- `docs/domain_grammar_correction_results.md`
- `infer.py` after-decision grammar 开关

方法：

- 只做局部实体归一，不做整句 dev label 最近邻替换。
- `--domain-grammar-correction true` 只在 `final.rejected=False` 后修改文本，不重新决策。
- 默认关闭，显式开启才使用。

结果：

| 指标 | V4 online | V4.2 online |
| --- | ---: | ---: |
| CER | `0.390980` | `0.389403` |
| edits/ref | `3719/9512` | `3704/9512` |
| RR | `0.898734` | `0.898734` |
| 正样本误拒 | `295/1364` | `295/1364` |
| 负样本误接受 | `48/474` | `48/474` |
| 正样本 grammar 改动 | - | `9` |
| 负样本 grammar 改动 | - | `0` |
| 决策 discordance vs V4 | - | `0` |

判断：V4.2 是当前原始 A 集最佳平衡候选。风险是收益很小，且不能用于拒识前救援。

### 阶段 4：V5 soft segment gate / TSE 预研

产物：

- `src/soft_segment_gate.py`
- `--enhancer-backend soft_segment_gate`
- `docs/soft_gate_tse_probe_results.md`

方法：

- 保持原时间轴，不硬拼接。
- 低目标相似窗口按 `9dB` 或 `12dB` 衰减。
- 在 20 条 V4.2 误拒和 20 条 V4.2 误接受上做 probe。

结果：

| Probe | 正样本 CER | 负样本 RR | 判断 |
| --- | ---: | ---: | --- |
| baseline subset | `1.000000` | `0.000000` | 20 条均为高风险失败样本 |
| soft gate default `0.28/9dB` | `0.958042` | `0.050000` | 收益很弱 |
| soft gate strict `0.45/12dB` | `0.944056` | `0.050000` | 正样本略好，RR 不改善 |

判断：soft gate 工程可用，但不能默认启用。单纯音频衰减不足以解决 false accept，需要 TSE 或 post-ASR block。

### 阶段 5：SNR / 重叠压力评测

产物：

- `src/build_stress_eval_set.py`
- `src/evaluate_stress_results.py`
- `docs/stress_eval_results.md`
- `outputs/stress_eval_manifest.csv`
- `outputs/stress_eval_metrics.csv`

方法：

- 构造 SNR `-5/0/5dB`、重叠 `0/25/50/75/100%`。
- 干扰模式：speech / white / steady。
- 小型 probe：90 正样本 stress、90 负样本 stress。
- 放大版 baseline：900 正样本 stress、900 负样本 stress，来自 `20/20` 个源目标样本。

V4.2 stress baseline：

| Split | Rows | Metric | Value |
| --- | ---: | --- | ---: |
| Positive stress | `90` | CER | `0.858730` |
| Negative stress | `90` | RR | `0.622222` |
| Positive stress 20x20 | `900` | CER | `0.749067` |
| Negative stress 20x20 | `900` | RR | `0.857778` |

重点切片：

| Slice | Positive CER | Negative RR |
| --- | ---: | ---: |
| `0dB` all modes | `0.909524` | `0.600000` |
| `50%` overlap all modes | `0.873016` | `0.500000` |
| `0dB` all modes 20x20 | `0.743066` | `0.866667` |
| `50%` overlap all modes 20x20 | `0.759935` | `0.822222` |

判断：V4.2 在原始 A 集有效，但对隐藏 B 风格条件不稳。20x20 放大后指标比 2x2 小样本更稳定，但仍低于原始 A 集，尤其语音干扰下正样本 CER 达 `1.169343`、负样本 RR 仅 `0.806667`。后续优化必须以 stress eval 为主验证集。

### 阶段 6：V5 post-ASR block

产物：

- `src/search_post_asr_block.py`
- `src/apply_post_asr_block.py`
- `src/post_asr_block.py`
- `src/paired_significance.py`
- `configs/speaker_aware_v5_post_block.yaml`
- `docs/post_asr_block_results.md`

推荐离线候选：

```text
text_len>=11 AND segment_mean_score<=0.28
```

指标：

| Dataset | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| Full A V4.2 | `0.389403` | `0.898734` | `295` | `48` |
| Full A V5 post-block | `0.396131` | `0.930380` | `312` | `33` |
| 20x20 stress V4.2 | `0.749067` | `0.857778` | `367` | `128` |
| 20x20 stress V5 post-block | `0.696513` | `0.923333` | `420` | `69` |

判断：post-block 是当前最有效的 V5 RR/stress 候选，优于 soft gate 单独替换音频。full A 在线一致性、20x20 分组稳定性、locked B 独立 stress 验证、显著性检验和负样本效率复跑均已完成；当前建议替换为最终 B-oriented 默认提交 profile。

独立预检结果：

| Dataset | V4.2 CER/RR | V5 CER/RR | 判断 |
| --- | ---: | ---: | --- |
| `ind10x10` stress precheck | `0.589041 / 0.900000` | `0.613394 / 0.935556` | RR 提升，CER 退化 |

该预检与搜索用 `20x20` 目标源样本重叠 `1/20`，因此只作为风险信号，不作为最终锁定验证。最终锁定验证见第 11 节 `locked_b`，其中已补齐 V2 / V4.2 / V5 同 manifest、显著性和效率对比。

## 3. 实验矩阵与哈希

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/experiment_matrix.csv` | `24` | `2F6499D9B9B7B5627DBC520AB8B04FCC24BFB864889405E5361D32DFEDAC65F6` |
| `outputs/v4_pareto_front.csv` | `79` | `681C969532327D9019C49413A7F739A3C9A184DAC28E87C40E9E32727D1B6848` |
| `outputs/v41_pareto_front.csv` | `67` | `B13F2C8B5EC8DE940F8DBC15A720E160190505B9D9093C9F8922C1E492F272E8` |
| `outputs/stress_eval_metrics.csv` | `162` | `897EA33800E564245AA1F723E7BFBAD38BF3F0F9944538E17650253D9FC7B4A8` |
| `outputs/stress_eval_metrics_20x20_v42.csv` | `162` | `DD7380592178E6AB200EE1B5B20EDA8DC90CD0CD50133AD9DC4A81486121C9EC` |
| `outputs/stress_eval_metrics_20x20_soft_default.csv` | `162` | `703169CA7D9CCDF3D134329A44E16FE60A610CFE03FA8310731A1694C78F88BE` |
| `outputs/stress_eval_metrics_20x20_soft_strict.csv` | `162` | `BC3C7252212473F4F46E0F2E23E2F1B8CFA18779F53945D5D0326EF105ACC442` |
| `outputs/post_asr_block_search_v42_features.csv` | `200` | `599E362C8587AF9298CFAD34A23422971AC40936A5A543BAD3687A15EECAAEEE` |
| `outputs/stress_eval_metrics_20x20_post_block_textlen_segmean.csv` | `162` | `DB7C0EDBED58407CE0F9149074F6BE82074876C6095C8A55242834B4EC69B64F` |
| `outputs/post_block_stability_20x20.csv` | `182` | `370002B4A7B9CA13904B90542DB5287084812D8809B8243E9467A44F1B7EB674` |
| `outputs/pos_v5_post_block_online_full_errors.csv` | `1364` | `B8E5B8288882F8CF3C66126DC350F0368E4868C4F8C27A5983F8F3193C51AAF0` |
| `outputs/neg_v5_post_block_online_full_errors.csv` | `474` | `D10445BF7AA46350C862828AD6E3A14DFD124F262A8D9075DF0F615B89C7D2EC` |
| `outputs/stress_eval_metrics_ind10x10_post_block_textlen_segmean.csv` | `162` | `8409315B7F8BAB5D3C6463D68D0DFF24698E38C5758AFC66FB0D45ADE84834EF` |
| `outputs/post_block_stability_ind10x10.csv` | `142` | `E91628118F4A665B4F859EF8592E86ADD51EE13060CFAE407F7B4173D6C61E21` |
| `outputs/paired_significance_v5_vs_v42_full_a.json` | - | `A1DC2A4D507B40BD94FE1A3786B046E9EADEB54120E4A5DD154CAEBC02F0D1DC` |
| `outputs/paired_significance_v5_vs_v42_ind10x10.json` | - | `9AC48B32B7AB6CE2E91BAB649AC06C76AC9476F657C6A8CC2AFD82DE0655337C` |
| `outputs/stress_eval_metrics_locked_b_v2.csv` | `162` | `A3E766870FFF32A1CDD3DC99F8703EE3C624C5B1FB41EE4C7DA7021198900978` |
| `outputs/stress_eval_metrics_locked_b_v42.csv` | `162` | `97DA0408AE67EFE866562FAFB7C3111C6C36172DB5C4D28B8CF195A70A2F2373` |
| `outputs/stress_eval_metrics_locked_b_v5_post_block.csv` | `162` | `1617818FB689EFDD379BA82A7A5811F613F0EE39CDC70E86553DF342A2CF3E07` |

大型 CSV/JSON 均保留在 `outputs/`，默认不提交 Git；文档记录 hash 作为复现证据。

## 4. 资源耗时

| Run | Rows | Duration |
| --- | ---: | ---: |
| V4.2 positive full A | `1364` | `382.137s` |
| V4.2 negative full A | `474` | `119.672s` |
| ERes2NetV2 gray scoring | `532 triggered` | mean `51.67ms`，p95 `68.321ms` |
| soft gate default probe positive | `20` | `13.073s` |
| soft gate default probe negative | `20` | `16.688s` |
| stress positive V4.2 | `90` | `17.849s` |
| stress negative V4.2 | `90` | `19.389s` |
| stress positive 20x20 V4.2 | `900` | `528.371s`，RTF `0.1382`，CUDA peak allocated `997.217 MB` |
| stress negative 20x20 V4.2 | `900` | `588.458s`，RTF `0.1092`，CUDA peak allocated `1017.809 MB` |
| stress positive 20x20 soft default | `900` | `779.541s`，RTF `0.2038`，CUDA peak allocated `1001.173 MB` |
| stress negative 20x20 soft default | `900` | `778.296s`，RTF `0.1444`，CUDA peak allocated `1026.177 MB` |
| stress positive 20x20 soft strict | `900` | `525.402s`，RTF `0.1374`，CUDA peak allocated `1001.173 MB` |
| stress negative 20x20 soft strict | `900` | `716.751s`，RTF `0.1330`，CUDA peak allocated `1026.177 MB` |
| post-ASR block offline apply | `3162` | CSV replay only，未重跑 ASR |
| V5 post-block online full A positive | `1364` | `389.810s`，RTF `0.1114`，CUDA peak allocated `1000.207 MB` |
| V5 post-block online full A negative | `474` | `116.145s`，RTF `0.0635`，CUDA peak allocated `997.050 MB` |
| independent stress precheck V4.2 positive | `450` | `359.281s`，RTF `0.1927`，CUDA peak allocated `994.917 MB` |
| independent stress precheck V4.2 negative | `450` | `103.703s`，RTF `0.0478`，CUDA peak allocated `996.610 MB` |

显存峰值已通过 `--runtime-report` 自动记录到 `outputs/stress_eval_pos_20x20_v42_runtime.json` 与 `outputs/stress_eval_neg_20x20_v42_runtime.json`；后续全 A、soft gate、TSE 实验都应保留该参数。

## 5. 是否建议替换默认配置

比赛提交脚本最终必须有一个确定默认策略，不能依赖人工判断测试集是 A-like 还是 B-like。当前推荐策略：

| 场景 | 推荐配置 | 理由 |
| --- | --- | --- |
| 必须保留回退 | V2 `configs/speaker_aware_v2.yaml` | 稳定、简单、可作为脚本异常或策略失败时的安全配置 |
| 临时 A-like 榜单 | V4.2 `calibrated_model + after_decision grammar` | 原始 A 集 CER 最低且 RR 不降 |
| RR 优先离线参考 | V4.1 stump block 或 V3.1 RR-stable | false accept 更少，但 CER 回退；V4.1 当前未接入 `run_final.ps1` 在线回退 |
| 最终 B-oriented 默认候选 | V5 post-block | full A 与 locked B 近似质量分均最高，locked B 显著优于 V2/V4.2；负样本复跑耗时 `162.129s/900`，效率可接受 |
| TSE / soft gate | 暂不作为主线 | soft gate 收益弱，TSE 只有在 V5 独立验证后仍暴露 CER 瓶颈时灰区触发 |

不建议：

- 不建议把 V4.1 logistic 作为默认，因为 CER 改善不显著。
- 不建议默认开启 soft segment gate，因为 probe 收益弱。
- 20x20 stress 复核后仍不建议默认开启 soft segment gate：default 仅 `0.746959/0.861111`，strict 为 `0.764964/0.861111`，都不足以抵消全量增强/ASR 触发成本。
- 不建议把 grammar 放到 before-decision，因为 raw ASR 模式已出现负样本改动。
- 不建议启用完整 dev label 词典作为接受信号。

## 6. 固定 Profile 与回退策略

部署可以保留多 profile，但比赛最终提交只能选择一个固定默认 profile。当前 profile 定义：

```text
profile=v2_safe
  -> calibrated_dynamic
  -> after-decision dev lexicon only

profile=v42_balanced
  -> calibrated_model V4
  -> after-decision grammar
  -> temporary A-like leaderboard candidate

profile=v41_rr_priority
  -> ERes2NetV2 gray fusion / stump block
  -> offline ablation only until matching online feature extraction is implemented

profile=v5_probe
  -> soft_segment_gate / future TSE
  -> stress-eval only, not default

profile=v5_post_block
  -> V4.2 + post_asr_block_rule
  -> recommended final B-oriented default
```

切换门槛：

- V5 设为最终默认。
- 若提交脚本 dry-run 出现异常或线上脚本复核失败，则回退 `v42_balanced`；若 V4.2 仍异常，再回退 `v2_safe`。
- V4.1 RR-priority 只保留为离线 ablation，不作为当前比赛脚本回退。
- 任何新模块必须能关闭并回退到 V2/V4.2。

## 7. 降级策略

- ERes2NetV2 加载失败：回退 CAM++ / V4。
- grammar YAML 缺失：禁用 grammar，使用原输出。
- soft gate 失败：回退原始 cmd audio。
- 提交脚本 dry-run 或运行环境异常：回退 V4.2 / V2。
- GitHub push 不稳定：继续使用 GitHub API，以远端真实 HEAD 为 parent。

## 8. 隐藏 B 风险判断

隐藏 B 明确包含低 SNR、重叠语音和最多 2 个说话人。stress eval 已显示：

- 正样本 CER 从 A 集 `0.389403` 退化到 `0.858730`。
- 负样本 RR 从 A 集 `0.898734` 退化到 `0.622222`。
- `0dB`、`50%` overlap 切片均不达标。
- 20x20 放大后仍退化：整体 CER/RR 为 `0.749067/0.857778`，`0dB` 为 `0.743066/0.866667`，`50%` overlap 为 `0.759935/0.822222`。
- soft gate default 仅小幅改善到 `0.746959/0.861111`，strict 则让 CER 退化到 `0.764964`，说明单独音频衰减不能解决隐藏 B 风险。
- post-block 候选改善到 `0.696513/0.923333`，说明当前隐藏 B 风险更适合后置二次拒识，而不是继续单独增强音频。
- 20x20 分组稳定性显示：`noise_mode + snr_db + overlap_pct + target_index` 下正样本 `31/31` 组 CER 不劣、负样本 `31/31` 组 RR 不劣。
- 独立 `ind10x10` 预检显示 V5 RR 仍提升到 `0.935556`，但 CER 从 `0.589041` 退到 `0.613394`，说明 V5 不是全面识别增强，而是强拒识候选。

因此，当前系统对隐藏 B 仍有高风险，但 V5 post-block 已在未参与搜索源样本的 locked B stress 上证明质量优势，并通过效率复跑和提交脚本级 full-A dry-run。下一步优先级不是扩展 TSE，而是在真实提交输入上执行同一默认脚本并记录最终 runtime。

## 9. 下一步人工决策建议

1. 保持 V5 post-block 规则 `text_len>=11 AND segment_mean_score<=0.28` 锁死，不再调阈值。
2. 将 `v5_post_block` 设为最终 B-oriented 固定默认 profile；V4.2 只保留为 A-like 临时榜候选。
3. 对真实提交输入运行同一 `run_final.ps1` 默认命令，记录总耗时、RTF、显存峰值和输出 JSON 完整性。
4. 若真实提交 dry-run 异常，先回退到 V4.2；若 V4.2 仍异常，再回退到 V2。V4.1 RR-priority 仅作为离线 ablation；TSE 只作为后续灰区研究。

## 10. 20x20 运行环境

20x20 stress baseline 使用的本地代码提交：

```text
7ae3491 Add runtime reporting and V5 execution plan
```

baseline 当时远端 `main` 对应的 API 同步提交：

```text
9972f7204f855ebfebaf82e7729411b78ecaf31c
```

20x20 soft gate default/strict 使用的本地代码提交：

```text
07af27f Fix runtime report ASR skip counting
```

soft gate 当时远端 `main` 对应的 API 同步提交：

```text
91b929ce54af631986c520179a2dcf44783d0eb2
```

两轮实验运行前本地工作区均为 clean；本轮新增的大型 CSV/JSON 仍保留在 `outputs/`，按约定不提交 Git，只在文档与 `outputs/experiment_matrix.csv` 中记录 hash。

## 11. Locked B 独立 stress 验证

为避免 V5 post-block 在 `20x20` 搜索 manifest 上过拟合，本轮新建 `locked_b` stress manifest，并使用 `--exclude-source-manifest outputs\stress_eval_manifest_20x20.csv` 排除搜索集中出现过的 target command audio 和 speech interferer audio。源集合检查结果：搜索 manifest 源集合 `528` 个，locked B 源集合 `461` 个，交集 `0`。

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_locked_b.csv` | `1800` | `C946A87411FD3CC67F41D9221C3B6499AE9CE5494ED94FE6AFB46159FC281900` |
| `outputs/stress_eval_pos_locked_b.jsonl` | `900` | `82CF4491F2796A85F3A90EE7BF637840D7F221B90E0B32BD4CD626D89180E5BD` |
| `outputs/stress_eval_neg_locked_b.jsonl` | `900` | `8384773040D2D297BB603CBDF5672271296F40F5341BB83BEDC750497D40FAE8` |

V5 规则保持锁死：

```text
text_len>=11 AND segment_mean_score<=0.28
```

没有在 locked B 上调 `text_len` 或 `segment_mean_score`。

### 11.1 质量结果

| Profile | CER | RR | 近似质量分 `0.4*(1-CER)+0.4*RR` | 正样本误拒 | 负样本误接受 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 `calibrated_dynamic` | `0.800313` | `0.795556` | `0.398097` | `427/900` | `184/900` |
| V4.2 `calibrated_model + grammar` | `0.799531` | `0.795556` | `0.398410` | `409/900` | `184/900` |
| V5 post-block | `0.741628` | `0.874444` | `0.453127` | `466/900` | `113/900` |

V5 在 locked B 上显著优于 V2/V4.2，但它的正样本误拒更多。原因是 post-block 拦截的部分正样本原本会输出很长的跑偏文本，编辑距离高于清空输出；因此 V5 的收益本质是更强的二次拒识与插入错误抑制，不是目标说话人召回增强。

### 11.2 B 风险切片

| Slice | V2 CER/RR | V4.2 CER/RR | V5 CER/RR |
| --- | ---: | ---: | ---: |
| `0dB` all modes | `0.789671 / 0.783333` | `0.789671 / 0.783333` | `0.751174 / 0.870000` |
| `50% overlap` all modes | `0.798122 / 0.777778` | `0.798122 / 0.777778` | `0.732394 / 0.855556` |
| `speech` interference | `1.145540 / 0.780000` | `1.145540 / 0.780000` | `0.971831 / 0.913333` |

这些切片贴近隐藏 B 的低 SNR、重叠语音和干扰人声风险。V5 在三类切片上都优于 V2/V4.2，尤其是 `speech` 干扰场景的 RR 从 `0.780000` 提升到 `0.913333`。

### 11.3 Paired 显著性

| Comparison | CER bootstrap p | RR McNemar p | 结论 |
| --- | ---: | ---: | --- |
| V5 vs V4.2 locked B | `0.000000` | `8.470329e-22` | CER 与 RR 均显著优于 V4.2 |
| V5 vs V2 locked B | `0.000000` | `8.470329e-22` | CER 与 RR 均显著优于 V2 |

| 文件 | SHA256 |
| --- | --- |
| `outputs/paired_significance_locked_b_v5_vs_v42.json` | `582F93BA8039CA8E43A4028940ED22ECA8B1395CAA7D23B60856E801BDA83726` |
| `outputs/paired_significance_locked_b_v5_vs_v2.json` | `77C8937A8C7204A088C2C7CF5B40EA0CF4841CC110F905DC033D1F65A5977A84` |

### 11.4 效率结果

| Profile | Pos duration | Neg duration | Total duration | Pos/Neg RTF | ASR calls pos/neg | Segment evidence calls | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | `226.627s` | `118.326s` | `344.953s` | `0.0612 / 0.0236` | `750 / 434` | `0 / 0` | `985.717 MB` |
| V4.2 | `284.306s` | `207.228s` | `491.534s` | `0.0768 / 0.0413` | `750 / 434` | `900 / 900` | `994.143 MB` |
| V5 post-block initial | `223.821s` | `575.228s` | `799.049s` | `0.0605 / 0.1146` | `750 / 434` | `900 / 900` | `994.143 MB` |
| V5 post-block rerun | `223.821s` | `162.129s` | `385.950s` | `0.0605 / 0.0323` | `750 / 434` | `900 / 900` | `994.143 MB` |

V5 与 V4.2 的 ASR 调用数、segment evidence 调用数和显存峰值相同。首轮 V5 locked B 负样本 `575.228s` 为异常值；复跑 `162.129s`，RR、false accept 与 post-block 触发数均不变，错误 CSV hash 与首轮一致。因此 V5 按复跑 total `385.950s` 计，效率优于 V4.2 的 `491.534s`。

### 11.5 当前结论

当前证据支持：

- V5 post-block 是 full A + locked B 的质量主候选。
- V4.2 只保留为 A-like 临时榜候选和效率/质量回退。
- V2 继续保留为最小复杂度安全回退。
- TSE 不进入下一步主线；只有在 V5 效率可接受但正样本 CER 仍是主要瓶颈时，才以灰区触发方式预研。

最终默认 profile 的硬门槛：

1. 默认设为 `v5_post_block`。
2. 提交脚本必须固定一个默认 profile，不能按测试集身份人工切换。
3. 若 dry-run 或脚本复核异常，默认回退 `v42_balanced`；若 V4.2 仍异常，再回退 `v2_safe`。

## 12. 提交脚本状态

`run_final.ps1` 已从旧的 `reject-threshold 0.28` 静态策略切换为 profile 化入口，默认 profile 为：

```text
v5_post_block
```

默认命令等价于 V4.2 calibrated model + after-decision grammar + segment evidence + V5 post-ASR block：

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

也可以单独手动执行严格校验：

```powershell
python -m src.validate_submission --data-root <TEST_ROOT> --input-jsonl <TEST_JSONL> --submission outputs\submission.json --strict-final --summary-output outputs\submission_validation.json
```

`src.validate_submission` 会检查 `result.results` 结构、输出行数、重复 ID、缺失 ID、额外 ID、`id/content` 字段类型，以及 `--strict-final` 下是否误带本地评测字段 `label/cer/ref_chars/识别文本`。strict final 还要求提交 JSON 中的 `result.final_cer` 留空，并在 validation summary 中记录 `forbidden_final_field_count`、`result_final_cer_empty`、`result_duration_present`。真实隐藏 B 提交流程应同时保留 `outputs\submission_runtime.json` 与 `outputs\submission_validation.json`，用于记录总耗时、RTF、显存峰值、RSS、ASR 调用数、segment evidence 调用数和提交 JSON SHA256。

提交校验通过后，也可手动重新生成本地证据 manifest：

```powershell
python -m src.package_submission --submission outputs\submission.json --runtime-report outputs\submission_runtime.json --validation-report outputs\submission_validation.json --output outputs\submission_manifest.json --profile v5_post_block --data-root <TEST_ROOT> --input-jsonl <TEST_JSONL>
```

比赛上传文件仍以赛题要求为准；manifest、runtime report 和 validation report 只作为本地复核证据。`run_final.ps1` 已禁止 `-WithLabel -PackageManifest` 组合；`src.package_submission` 默认拒绝非 strict-final validation report，并校验 submission、validation report 与 runtime report 的行数、输入路径、输出路径和 SHA256 一致性，同时记录 Git branch、upstream、ahead/behind 和 tree 匹配信息，便于复核本地代码状态。

保留回退：

```powershell
.\run_final.ps1 -Profile v42_balanced -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v42.json -RuntimeReport outputs\submission_v42_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v42_validation.json -PackageManifest outputs\submission_v42_manifest.json
.\run_final.ps1 -Profile v2_safe -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v2.json -RuntimeReport outputs\submission_v2_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v2_validation.json -PackageManifest outputs\submission_v2_manifest.json
```

Smoke 验证：

```powershell
.\run_final.ps1 -DataRoot datasetA -InputJsonl datasetA\pos.jsonl -Output outputs\run_final_v5_smoke.json -ErrorCsv outputs\run_final_v5_smoke_errors.csv -RuntimeReport outputs\run_final_v5_smoke_runtime.json -Limit 2 -WithLabel
```

结果：`final_cer=0.000000`，`0/32` edits，`2/2` rows，runtime report 正常写入。

Full-A 提交脚本 dry-run：

```powershell
.\run_final.ps1 -DataRoot datasetA -InputJsonl datasetA\pos.jsonl -Output outputs\run_final_v5_full_pos.json -ErrorCsv outputs\run_final_v5_full_pos_errors.csv -RuntimeReport outputs\run_final_v5_full_pos_runtime.json -WithLabel
.\run_final.ps1 -DataRoot datasetA -InputJsonl datasetA\neg.jsonl -Output outputs\run_final_v5_full_neg.json -ErrorCsv outputs\run_final_v5_full_neg_errors.csv -RuntimeReport outputs\run_final_v5_full_neg_runtime.json
```

| Split | Rows | Metric | Duration | RTF | ASR calls/skipped | Post-blocked | CUDA peak allocated | Error CSV SHA256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Full A positive | `1364` | CER `0.396131` | `406.455s` | `0.1162` | `1226/138` | `17` | `1000.207 MB` | `B8E5B8288882F8CF3C66126DC350F0368E4868C4F8C27A5983F8F3193C51AAF0` |
| Full A negative | `474` | RR `0.930380` | `140.521s` | `0.0769` | `181/293` | `15` | `997.050 MB` | `D10445BF7AA46350C862828AD6E3A14DFD124F262A8D9075DF0F615B89C7D2EC` |

输出 JSON 行数分别为 `1364` 和 `474`，结构完整；error CSV hash 与既有 V5 online full-A 产物完全一致，说明 `run_final.ps1` 默认入口未引入决策偏差。下一步只需把同一命令换成真实测试集输入。

提交 JSON 校验 smoke：

| Split | Mode | Result |
| --- | --- | --- |
| Full A negative | `--strict-final` | 通过；`474/474` 行，0 missing，0 extra，0 duplicate |
| Full A positive | non-strict local labeled output | 通过结构校验；因本地 `-WithLabel` 输出包含 `label/cer` 等开发字段，仅作为开发验证，不作为最终提交格式 |
| `run_final.ps1 -ValidateSubmission` smoke | `v2_safe` negative `limit=1` | 通过；`1/1` 行，RR `1.000000`，validation SHA256 `414EFF1BDC52A0C71AEF686B564D7255A8208F2667E7678D58E34B60B35B6E11` |

回退 profile smoke：

| Profile | Split | Rows | Result | Runtime report |
| --- | --- | ---: | ---: | --- |
| `v42_balanced` | positive | `2` | CER `0.000000` | `outputs/run_final_v42_smoke_pos_runtime.json` |
| `v2_safe` | negative | `2` | RR `1.000000` | `outputs/run_final_v2_smoke_neg_runtime.json` |

这证明最终脚本不仅默认 V5 可用，A-like 回退和安全回退也可以通过同一入口执行。

## 13. 最终就绪审计

最终提交前的逐项审计已固化到：

```text
docs/final_submission_readiness_audit.md
```

审计结论为“条件就绪”：当前仓库已有固定默认 profile、可运行回退、runtime report、提交 JSON 严格校验和完整实验报告；但当前工作区没有官方真实 B 集，因此不能声称已在官方 B 上验证通过。真实 B 集到手后，只运行第 12 节的固定提交命令，不再调阈值或临场启用 TSE。
