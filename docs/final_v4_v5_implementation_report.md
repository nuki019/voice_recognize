# XH-202615 V4/V5 语音拒识优化最终实施报告

本文档汇总阶段 0 到阶段 5 的工程闭环、关键指标、是否替换默认配置的判断，以及后续人工决策建议。结论先行：**V4.2 是当前原始 A 集上的最佳平衡候选，但由于 stress eval 明显退化，不建议无条件替换 V2 默认安全配置；建议保留 V2 作为默认回退，V4.2 作为 A-like / 主提交候选，V3.1 与 V4.1 RR-priority 作为备选。**

## 1. 当前基线

| 配置 | 正样本 CER | 负样本 RR | 正样本误拒 | 负样本误接受 | 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| ASR-only `SenseVoice + VAD` | `0.372056` | - | - | - | 正样本识别上界参考 |
| 早期 `SenseVoice + CAM++ t=0.28 + 词典` | `0.460576` | `0.896624` | `369/1364` | `49/474` | 静态阈值基线 |
| V2 `calibrated_dynamic` | `0.402019` | `0.898734` | `341/1364` | `48/474` | 默认安全回退 |
| V3.1 RR-stable posthoc | `0.406013` | `0.907173` | `347/1364` | `44/474` | RR 优先备选 |
| V4 online `calibrated_model` | `0.390980` | `0.898734` | `295/1364` | `48/474` | A 集平衡候选 |
| V4.2 online + grammar | `0.389403` | `0.898734` | `295/1364` | `48/474` | 当前 A 集最佳平衡候选 |
| V5 post-block candidate | `0.396131` | `0.930380` | `312/1364` | `33/474` | 隐藏 B / RR 优先候选 |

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
| V4.1 stump block RR | `0.398129` | `0.915612` | `301` | `40` | RR 提升，CER 回退，作为 RR-priority 备选 |

判断：V4.1 保留为 ablation/RR-priority，不作为默认。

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

判断：post-block 是当前最有效的 V5 RR/stress 候选，优于 soft gate 单独替换音频。但它来自离线搜索，尚需分组稳定性检验和在线一致性验证，暂不替换 V2 默认安全配置。

## 3. 实验矩阵与哈希

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/experiment_matrix.csv` | `18` | `479C4FC1630EFF61A6B0D165F47707C026020D2A1C86DBE2D590BD9C5C478883` |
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

显存峰值已通过 `--runtime-report` 自动记录到 `outputs/stress_eval_pos_20x20_v42_runtime.json` 与 `outputs/stress_eval_neg_20x20_v42_runtime.json`；后续全 A、soft gate、TSE 实验都应保留该参数。

## 5. 是否建议替换默认配置

推荐策略：

| 场景 | 推荐配置 | 理由 |
| --- | --- | --- |
| 默认安全回退 | V2 `configs/speaker_aware_v2.yaml` | 稳定、简单、RR 不低于当前基线 |
| A-like 主候选 | V4.2 `calibrated_model + after_decision grammar` | 原始 A 集 CER 最低且 RR 不降 |
| RR 优先 | V4.1 stump block 或 V3.1 RR-stable | false accept 更少，但 CER 回退 |
| 隐藏 B / RR 优先候选 | V5 post-block | A 集 RR `0.930380`，stress RR `0.923333`，但需稳定性验证 |
| 隐藏 B 压力场景 | 暂不替换，继续 TSE/post-block | stress eval 未通过 |

不建议：

- 不建议把 V4.1 logistic 作为默认，因为 CER 改善不显著。
- 不建议默认开启 soft segment gate，因为 probe 收益弱。
- 20x20 stress 复核后仍不建议默认开启 soft segment gate：default 仅 `0.746959/0.861111`，strict 为 `0.764964/0.861111`，都不足以抵消全量增强/ASR 触发成本。
- 不建议把 grammar 放到 before-decision，因为 raw ASR 模式已出现负样本改动。
- 不建议启用完整 dev label 词典作为接受信号。

## 6. 灰度切流策略

建议提交/部署时保留四档：

```text
profile=v2_safe
  -> calibrated_dynamic
  -> after-decision dev lexicon only

profile=v42_balanced
  -> calibrated_model V4
  -> after-decision grammar
  -> default candidate for A-like validation

profile=v41_rr_priority
  -> ERes2NetV2 gray fusion / stump block
  -> only when false accept cost is higher

profile=v5_probe
  -> soft_segment_gate / future TSE
  -> stress-eval only, not default

profile=v5_post_block
  -> V4.2 + post_asr_block_rule
  -> RR/stress candidate, requires stability validation
```

灰度门槛：

- V4.2 只有在目标环境接近原始 A 集时才可替换 V2。
- 若线上/隐藏集更接近 stress eval，必须继续保留 V2 或转 RR-priority。
- 任何新模块必须能关闭并回退到 V2/V4。

## 7. 降级策略

- ERes2NetV2 加载失败：回退 CAM++ / V4。
- grammar YAML 缺失：禁用 grammar，使用原输出。
- soft gate 失败：回退原始 cmd audio。
- stress eval 未通过：不得把 V5 增强作为默认。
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

因此，当前系统对隐藏 B 仍有高风险，主要瓶颈不是阈值，而是目标说话人条件增强/TSE 和更强后置拒识。

## 9. 下一步人工决策建议

1. 若当前只需提交 A-like 最优候选：使用 V4.2，但在报告中说明 V2 回退。
2. 若隐藏 B 权重大：优先开发 post-ASR block 与 TSE，不要继续只调 CAM++ 阈值。
3. stress eval 已放大到 20 个正样本目标和 20 个负样本目标，soft gate default/strict 和 post-ASR block 均已在同一 manifest 上复核；分组稳定性检验未发现切片退化。
4. 资源监控字段已接入 `--runtime-report`；full A 在线 post-block 已确认与离线 apply 一致，下一步做独立 stress manifest 或隐藏集风格数据验证。
5. 将 `outputs/experiment_matrix.csv` 随最终实验包导出，Git 只提交脚本和文档。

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
