# XH-202615 多轨 R3 唤醒注册修复实验计划

日期：2026-08-21  
状态：`SUPERSEDED_DESIGN_ONLY_NOT_RUN`  
证据级别：`REPAIR_PROTOCOL_DRAFT_NO_NEW_CER_RR`  
建议独立工作目录：`D:\XH-202615_MULTITRACK_SEMANTIC_R3_WAKE_REPAIR\`  
正式默认：`run_final.ps1 -Profile v5_post_block`，保持不变

> 本设计已由 `docs/xh202615_multitrack_r3_gate_aware_repair_experiment_plan_v2_2026-08-21.md` 取代。旧文档保留用于审计，不再作为执行依据。

## 1. 计划结论

R3 不在 R2 上修改阈值或覆盖产物，而是建立一个全新的、可审计的修复实验。实验按以下顺序执行：

1. 修正 MossFormer2 的输入归一化、输出幅值恢复和批量推理契约；
2. 删除把内部网络张量误当 PCM 波形的 `raw abs >= 0.999` 硬拒绝；
3. 在全新外部 speaker/file-disjoint 数据上冻结唤醒词承载轨判定；
4. 同时重建 wake 和 command 两侧分离产物，禁止复用 R2 的分离/清洗缓存作为新结果；
5. 只在主候选 R3b 的全部科学外部门、R3a/R3b 的技术完整性门通过后，生成两个预注册候选并执行一次新的 Dataset A blind shadow；
6. 质量门通过后再测官方 batch=1 效率。研究推理阶段允许提高 batch，并记录 OOM/减半与实际 batch。

R2 的 14 个候选、receipt、预测和评价保持冻结，只作为对照和故障证据。R3 不是对 R2 receipt 的修订。

## 2. R2 故障事实与修复边界

### 2.1 冻结证据

| 产物 | SHA256 |
|---|---|
| `R2_PROTOCOL_FREEZE_RECEIPT.json` | `D33CE791F078EC7229313D0A5D6D2154110281503FF9945537FB920322429E69` |
| `R2_COMPLETION_AUDIT_RECEIPT.json` | `2F3E3CBE570E9E231A4FE4C4F33B804007464EAEB88DD37CC741DCCAE7D35191` |
| `WAKE_ENROLLMENT_BANK_RECEIPT.json` | `8AA1608FBF3262D62D410C1984470295F7BD0E5E8710B3E440F4B756CBA6755C` |
| wake `LOCAL_TRACK_FEATURE_RECEIPT.json` | `0B043C5801258E0FECE072356EC06C33DD98584638AA5674369F846E2423385C` |
| `R2_TOTAL_EVALUATION_RECEIPT.json` | `3A7B3B59D93126886AA4110AEE802D4B609D3B743AE0CDCFBDCC0E514D1B5744` |
| `MECHANISM_ATTRIBUTION.json` | `D07C023BD06454B2CD6D4F9A31A369FF3CC5AF458F8FE18C5FE9C8E69E86247C` |

### 2.2 已确认故障

| 项目 | R2 观察值 |
|---|---:|
| 总样本 | 1838 |
| 无 target enrollment bank | 1596，86.83% |
| 没有 wake 全局轨 | 679 |
| 有轨但 wake coverage 失败 | 917 |
| wake 局部候选轨被判 `clipped` | 2935/4954，59.25% |
| 所有候选轨都被 `clipped` 清空 | 677/679 个无全局轨样本 |
| 只留一轨的窗口中，删除能量更强轨 | 1028/1029 |
| coverage 失败且全部 ASR 为空 | 518/917 |

原始 1838 个 wake 文件没有任何一个达到 2% 削波；模型内部输出却出现 raw peak 中位数 `11.78`、最大 `79.52`。因此 R2 的 `clipped` 主要是幅值接口/量纲错误，不是实际 PCM 削波。

### 2.3 允许修复的内容

- MossFormer2 官方输入归一化和输出幅值恢复；
- batch 版与官方 batch=1 参考路径的等价实现；
- 局部轨有限值、长度、活动、重复、泄漏清理；
- wake 内容承载者的外部冻结判定；
- 因上述改动必须重建的 wake/command 分离、embedding、全局关联和下游候选。

### 2.4 禁止事项

- 不修改、删除或覆盖 `D:\XH-202615_MULTITRACK_SEMANTIC_R2\`；
- 不在 Dataset A 上试 clipping 阈值、字符阈值、CTC 阈值、组合权重或 top-2 margin；
- 不把 R2 后验样例中的具体词对写成别名表，包括但不限于已观察到的同音字和中英文音译对；
- 不使用 `configs/commands_from_dev.txt`、参考文本、参考长度、CER、pos/neg 或人工试听结论生成在线特征；
- 不修改 `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml`；
- 不把 synthetic smoke、外部测试、缓存或 A 未解封预测称为新的 CER/RR 结果。

## 3. 研究问题与假设

### RQ1：幅值契约修复能否恢复主要说话人轨？

`H1`：采用 ClearVoice 官方输入归一化和输出恢复后，不再依据内部张量的 `abs >= 0.999` 删除强轨，wake/command 局部目标轨保留率会显著提高。

### RQ2：字符整句相似度是否仍是主要注册瓶颈？

`H2`：在幅值修复后，基于已知 wake_text 的 CTC 内容对齐能比整句字符相似度更稳定地处理短词、同音字和混合文字，同时不提高 reference-absent 误注册率。

### RQ3：修复是否能转化为最终 CER/RR 改善？

`H3`：完整重建 wake 和 command 两侧后，R3 的目标路径覆盖率和正样本 CER 会改善；若 RR 明显下降，则说明恢复的轨道仍缺乏足够的目标身份精度，候选必须 No-Go。

## 4. R3 变量隔离与候选定义

### 4.1 分离接口对照

| ID | 定义 | 用途 |
|---|---|---|
| `I0_r2_internal_raw` | R2 直接调用内部 `model(tensor)` 的冻结行为 | 故障对照，不晋级 |
| `I1_clearvoice_official_b1` | ClearVoice 官方 DataReader、decode、幅值恢复，batch=1 | 波形参考真值 |
| `I2_batched_official_equivalent` | 与 I1 相同的归一化/恢复，支持真实 batch | R3 唯一可晋级接口 |

I2 必须先证明与 I1 在允许的轨道置换下等价，之后才能进入外部实验。不得用“最终都归一化到 RMS 0.05”掩盖接口差异。

### 4.2 清洗规则

R3 的硬清洗只允许：

1. 非有限值；
2. 输出维度或长度不符合契约；
3. 输入静音；
4. 轨道近零或有效活动不足；
5. 在 CAM++ 与 ERes2NetV2 都可用后判定的重复/低能泄漏轨。

以下值只记录，不作为硬拒绝：

- 内部网络输出的绝对峰值；
- 幅值恢复前 `abs >= 0.999` 的比例；
- 为限制最终峰值到 `0.98` 所用的统一 gain；
- 输出/输入 RMS 比和双轨和信号残差。

最终波形使用单一全轨增益限制峰值，禁止逐样点截断。必须记录 `pre_limit_peak`、`applied_gain` 和 `post_limit_peak`。

### 4.3 wake 内容承载规则候选

只在外部 dev 比较以下有限规则族：

| ID | 定义 |
|---|---|
| `W0_char060_control` | R2 的整句字符编辑相似度 `>=0.60`，仅作对照 |
| `W1_ctc_alignment` | FireRed encoder CTC 对已知 wake_text 的长度归一化 log posterior，阈值由外部 dev 冻结 |
| `W2_ctc_phonetic_hybrid` | W1 加通用拼音/Latin phoneme 相似度；不得含 A 词表或人工别名 |

CTC 分数固定为：

```text
ctc_score = log P_ctc(tokenize(wake_text) | global_track_frames) / encoder_frame_count
```

同时记录强制对齐 token 覆盖率、每 token 平均 log posterior、对齐跨度比例和 track 间 score margin。不得以强制对齐成功本身作为通过，因为任意文本都可能被强制分配到某些帧。

外部 dev 选择规则采用固定优先级：

1. reference-absent FPR 的单侧 95% Clopper-Pearson 上界 `<=0.01`；
2. clean carrier recall `>=0.97`；
3. complex carrier recall 最大；
4. 若差值的 speaker-cluster bootstrap 95% CI 重叠，则选择更简单的 W1；
5. top-2 margin 只允许在外部 dev 冻结一次。

外部 dev 冻结后，W1/W2 中只有一个成为 `W*`，在 untouched external test 上只评估一次。

### 4.4 最终 A shadow 候选

只允许两个新候选进入 A：

| 候选 | 幅值/清洗 | wake 内容规则 | 目的 |
|---|---|---|---|
| `R3a_scale_repair_char_control` | I2 + R3 safe cleaning，wake/command 都重建 | W0 | 隔离幅值修复贡献 |
| `R3b_scale_repair_external_alignment` | 与 R3a 完全相同 | 外部冻结 W* | 主修复候选 |

R3a/R3b 后续 command 关联、目标路径、三路 ASR、文本守卫、Qwen prompt、候选 ID、输出 schema 和 reject sentinel 全部沿用 R2 冻结定义。任何额外下游改动必须另起版本，不能混入 R3。

## 5. 外部数据与隔离

### 5.1 首选来源

优先使用已物化并有来源 receipt 的 AISHELL-1 SLR33：

- 来源根：`D:\XH-202615_V41e_aishell1_content_selected_tracker\source\`；
- 许可证：Apache-2.0；
- 官方归档 SHA256：`A4A0313CDE0A933E0E01A451F77DE0A23D6C942F4694AF5BB7F40B9DC38143FE`；
- source receipt SHA256：`CD1AED8F13693671D53C818AD625ECCE121FBBC837ADED80D290F40F90585CA7`；
- train speaker 总数：340。

V41e 已使用的 60 个 calibration speaker、48 个 virgin-test speaker，以及任何历史外部 dev/test/stress 使用过的 speaker、文件名和 SHA256 必须进入全局排除账本。不得复用 V41e 的 virgin test 作为 R3 untouched test。

噪声与混响只允许复用有哈希和许可证记录的 MUSAN SLR17、RIRS_NOISES SLR28；其具体文件在 dev/test 间不得重用。

### 5.2 容量门

重建全局历史排除账本后，必须同时满足：

- 至少 120 个全新可用中文 speaker；
- dev 60 speaker，untouched test 60 speaker；
- speaker、源文件、音频 SHA256、噪声文件、RIR 文件全部跨 split 不相交；
- 每个 speaker 至少 12 个未使用源文件；
- 每个 split 至少 3600 个 wake 注册 case 和 3600 个 end-to-end case；
- 单个源语音文件在一个 split 内最多使用一次；
- 性别分层尽量均衡，并在冻结 split 前记录统计。

若不能满足，输出 `R3_DATA_INDEPENDENCE_BLOCKED_RECEIPT.json`，Dataset A 访问次数保持 0，停止实验。不得降低 60+60 约束来继续。

### 5.3 wake 注册外部 case

每个 split 固定六类、每类 600 条：

1. `clean_single_carrier`；
2. `carrier_plus_interferer_sir_plus5`；
3. `carrier_plus_interferer_sir_0`；
4. `carrier_plus_interferer_sir_minus5`；
5. `two_independent_carriers_same_reference`；
6. `reference_absent_wrong_phrase`。

wake_text 来自外部官方 transcript 的真实对齐片段。片段由既有严格 CTC frame-to-waveform 投影方法生成，但必须使用新的 speaker 和文件；禁止人工改写 transcript。

### 5.4 end-to-end 外部 case

每个 split 固定六类、每类 600 条：

1. `clean_target_present`；
2. `wake_contaminated_command_clean`；
3. `command_overlap`；
4. `wake_contaminated_command_overlap`；
5. `target_absent`；
6. `wrong_enrollment`。

角色 key 在预测封存后才允许连接。外部 dev 与 test 都必须先生成中性 manifest、无角色 raw 结果和 seal receipt。

## 6. 分阶段执行

### E0：只读审计与新根初始化

动作：

- 核验 R2 六个冻结证据哈希；
- 核验模型、ClearVoice 代码、FireRed、CAM++、ERes2NetV2 哈希；
- 记录 Git commit、dirty diff 摘要和保护文件哈希；
- 建立 R3 单写者锁和 append-only 输出根；
- 建立全局历史排除账本；
- 审计 AISHELL-1 剩余 speaker/file 容量。

产物：

```text
R3_READ_ONLY_AUDIT_RECEIPT.json
R3_GLOBAL_HISTORY_EXCLUSION_LEDGER.json
R3_EXTERNAL_CAPACITY_RECEIPT.json
R3_WRITER.lock
```

通过条件：所有来源/hash/容量门通过，且 Dataset A audio/label access 均为 0。

### E1：幅值接口合同测试

使用合成信号和至少 512 条未使用外部语音窗口，比较 I0/I1/I2：

- 静音、近静音、单人、双人混合；
- 输入增益 `{-30,-20,-10,0}` dB；
- 长度 `{0.5,2.0,4.5,6.0,12.0}` 秒；
- batch `{1,8,16,32}`，显存允许时增加 64；
- 每个 batch 结果与 I1 batch=1 做置换对齐。

I2 硬门：

- shape/length/finite 失败为 0；
- 置换对齐 waveform cosine `>=0.999`；
- 相对 RMS 误差 `<=1%`；
- 最大绝对误差 `<=5e-3`；
- CAM++ 与 ERes2NetV2 embedding cosine `>=0.995`；
- batch 与 batch=1 的保留/清洗决定完全一致；
- `rejected_only_because_internal_abs_ge_0999 = 0`；
- 四档输入增益下，归一化后轨道 embedding cosine `>=0.98`。

任一硬门失败，输出 `R3_INTERFACE_NO_GO_RECEIPT.json` 并停止。

### E2：外部 dev 幅值与清洗验证

在外部 dev 上运行 I0/I2，角色 key 解封后报告：

- 每窗保留 0/1/2 轨比例；
- oracle carrier track retention；
- 强轨被拒绝数及原因；
- global track count；
- wake carrier recall/identity；
- target-absent 与 wrong-phrase 误注册；
- 按 SIR、时长、说话人数和增益分层。

I2 + safe cleaning 硬门：

- clean carrier local-track retention `>=0.99`；
- complex carrier local-track retention `>=0.95`；
- 因内部幅值过大单独拒绝的轨为 0；
- technical error/OOM unrecovered 为 0；
- 相对 I0 的 carrier retention 改善方向在 speaker-cluster bootstrap 95% CI 中一致。

### E3：外部 dev 冻结 wake 内容规则

在同一 dev manifest 上计算 W0/W1/W2，严格只比较预注册规则族。阈值、top-2 margin、拼音/Latin G2P 版本和 tokenizer hash 写入冻结 receipt。

不得新增词表、人工查看失败音频后改规则、查看 untouched test 或 Dataset A。

产物：

```text
R3_WAKE_RULE_DEV_ROWS.jsonl
R3_WAKE_RULE_DEV_METRICS.json
R3_WAKE_RULE_FREEZE_RECEIPT.json
```

若 W1/W2 均不能同时满足 reference-absent CP 上界和 recall 门，输出 `R3_WAKE_RULE_NO_GO_RECEIPT.json`，停止。

### E4：untouched external test

先使用同一份中性 manifest 对 I2 + W0、I2 + W* 分别生成并封存预测，再连接一次角色 key。不得在看到 test 指标后改阈值或回到 dev 新增规则。W0 只用于归因幅值修复，不能参与 W* 的再选择。

硬门：

- reference-absent case `>=600`；
- reference-absent FPR 单侧 95% CP 上界 `<=0.01`；
- clean carrier recall `>=0.97`；
- SIR `<=0 dB` complex carrier recall `>=0.90`；
- 单 carrier 身份准确率 `>=0.98`；
- two-carrier top-2 recall `>=0.90`；
- end-to-end target-present recall `>=0.95`；
- end-to-end target-absent FPR 单侧 95% CP 上界 `<=0.01`；
- speaker-cluster bootstrap 2000 次，recall CI 下界和 FPR CI 上界均报告；
- R3a/R3b 的 technical error、错位 ID、非有限输出、半行 JSON 均为 0。

除最后一条技术完整性门同时适用于 R3a/R3b 外，上述科学准入门以主候选 R3b 为准。R3a 的外部 recall/FPR 必须完整报告；即使 R3a 未达到科学准入门，只要其技术完整性通过，也只能作为同一次 A snapshot 中的预注册归因对照，永不具备提交晋级资格。

任一硬门失败则 `NO_GO_EXTERNAL_KEEP_V5`，不得访问 A。

### E5：A 前冻结

外部门通过后冻结：

- R3a/R3b 完整配置；
- 所有模型、代码、外部规则和 tokenizer/G2P hash；
- batch=1 与研究 batch 决策等价 receipt；
- neutral manifest 生成方法；
- 两个候选的 Holm 检验家族；
- bootstrap seed；
- 失败回退行为；
- 保护文件哈希。

冻结后不得再改任何在线逻辑。

### E6：一次性 Dataset A blind shadow

顺序必须是：

```text
准备 1838 行中性 manifest
→ 无标签重建 wake/command 全部 R3 产物
→ 生成 R3a/R3b 全量预测
→ 原子封存预测和 decision trace
→ 验证行数、ID、禁止字段和 SHA256
→ 写 ALL_CANDIDATES_VERIFIED_RECEIPT
→ 最后一次连接冻结 A snapshot 评价
```

raw/seal 产物禁止出现：

```text
split / reference / label / cer / pos / neg
```

A 标签只解封一次。解封后不得新增 R3c、调整阈值、修改 W* 或改变文本守卫。

在连接冻结 A snapshot 前，先执行只依赖官方输入和技术 trace 的机制门：

- 1838 行全部完成，R3a/R3b prediction 与 decision trace 行数、ID 完全一致；
- 非空 wake enrollment bank 覆盖率 `>=0.95`，即至少 `1747/1838`；
- `rejected_only_because_internal_abs_ge_0999 = 0`；
- wake/command 分离未恢复 OOM、技术异常和缺失 shard 均为 0。

这组阈值在运行前冻结，不得根据 A 输入侧统计调整。若失败，写 `R3_A_INPUT_MECHANISM_NO_GO_RECEIPT.json`，停止并保持 Dataset A label access 为 0；不得以“先解封看看 CER/RR”绕过根因门。

### E7：统计、决策与归档

统一报告 V5、R2 P2、R3a、R3b：

- CER、错误字符数、RR、负样本误接受数；
- `0.5*(1-CER)+0.5*RR`；
- 80%质量贡献；
- 逐样本 helped/harmed；
- wake bank 漏斗和 target path 漏斗；
- 2000 次 paired speaker-cluster bootstrap；
- Holm 校正后的 CER/RR/quality 显著性；
- McNemar 作为样本级附加检验；
- 失败样本清单，但不得回写本轮规则。

## 7. A shadow 最低验收门

R3b 进入后续提交工程必须同时满足：

1. 相对 V5 的绝对 CER 改善 `>=0.03`；
2. RR `>=0.92`；
3. 等权质量显著高于 V5，95% paired cluster bootstrap CI 方向一致且 Holm-adjusted `p<0.05`；
4. technical failure、输出缺行、ID 错位、非法字符和未恢复 OOM 均为 0；
5. R3b 不得比 R3a 新增无法由外部 test 支持的误接受模式；
6. 正式保护文件哈希不变。

决策：

- 全部门通过：`GO_TO_R3_BATCH1_EFFICIENCY_AND_ISOLATED_PROFILE_INTEGRATION`；
- 外部通过、A 质量失败：`NO_GO_R3_QUALITY_KEEP_V5`；
- RR 失败：`NO_GO_R3_IDENTITY_KEEP_V5`；
- CER 失败：`NO_GO_R3_RECOGNITION_KEEP_V5`；
- 数据独立性失败：`R3_DATA_INDEPENDENCE_BLOCKED`；
- 技术失败：写独立技术 receipt，可在不改变冻结定义的前提下从 checkpoint 恢复。

## 8. batch、资源与恢复

- 研究阶段 separator 初始 batch 建议 32；显存允许可升至 64；
- OOM ladder 固定为 `64,48,32,24,16,8,4,2,1`；
- FireRed、CAM++、ERes2NetV2 分别记录实际 batch histogram；
- 在正式大跑前用至少 32 条外部样本验证 batch 与 batch=1 的最终决定完全一致；
- 每 64 行或一个 shard 写 checkpoint，单写者、原子 rename；
- 每个阶段结束立即写 receipt；
- 进程中断后先校验已完成 shard 的 ID 和 SHA256，再续跑；
- 候选单条异常回退 V5；候选全局不可用则原子切回 V5；
- 效率门按用户要求后置，质量通过前不把高 batch 吞吐当作官方效率结果。

## 9. 计划实现文件与产物

计划中的新实现文件：

```text
configs/multitrack_semantic_r3_wake_repair_protocol.json
src/multitrack_semantic_r3_wake_repair.py
tests/test_multitrack_semantic_r3_wake_repair.py
scripts/run_multitrack_r3_vram_capped.py
```

新输出根至少包含：

```text
R3_READ_ONLY_AUDIT_RECEIPT.json
R3_GLOBAL_HISTORY_EXCLUSION_LEDGER.json
R3_EXTERNAL_CAPACITY_RECEIPT.json
R3_INTERFACE_EQUIVALENCE_RECEIPT.json
R3_EXTERNAL_DEV_RECEIPT.json
R3_WAKE_RULE_FREEZE_RECEIPT.json
R3_EXTERNAL_TEST_PREDICTION_SEAL_RECEIPT.json
R3_EXTERNAL_TEST_EVALUATION_RECEIPT.json
R3_PROTOCOL_FREEZE_RECEIPT.json
A_NEUTRAL_MANIFEST_RECEIPT.json
R3_A_INPUT_MECHANISM_NO_GO_RECEIPT.json（仅机制门失败时）
WAKE_SLIDING_SEPARATION_RECEIPT.json
COMMAND_SLIDING_SEPARATION_RECEIPT.json
LOCAL_TRACK_CLEANING_RECEIPT.json
WAKE_ENROLLMENT_BANK_RECEIPT.json
TARGET_PATH_RECEIPT.json
TARGET_RECONSTRUCTION_RECEIPT.json
TARGET_MULTI_ASR_RECEIPT.json
ALL_CANDIDATES_SEALED_RECEIPT.json
ALL_CANDIDATES_VERIFIED_RECEIPT.json
R3_TOTAL_EVALUATION_RECEIPT.json
R3_COMPLETION_AUDIT_RECEIPT.json
experiment_matrix.csv
```

`experiment_matrix.csv` 至少记录：时间、阶段、commit、dirty diff hash、随机种子、split hash、模型 hash、接口候选、wake 规则、阈值、batch histogram、OOM 次数、行数、technical error、外部 recall/FPR/CP/bootstrap、A CER/RR/quality、运行时、VRAM、RSS 和决策。

## 10. 执行前检查表

- [ ] R2 六个冻结证据哈希一致；
- [ ] 新工作目录不存在或为空，不覆盖任何旧证据；
- [ ] 全局历史排除账本覆盖 V25b、V27、V28、V29、V30、V41、R2 相关外部评价；
- [ ] 至少 120 个未使用 AISHELL-1 speaker 通过容量门；
- [ ] I1/I2 幅值恢复实现已逐行审计；
- [ ] synthetic smoke 包含真实模型输出幅值分布，不再丢弃 `_qa`；
- [ ] W0/W1/W2 和选择规则已在 test/A 之前冻结；
- [ ] untouched external test 已对 W0/W* 使用同一中性 manifest 分别封存预测；
- [ ] A 后验词对没有进入规则、词表或测试夹具；
- [ ] batch=1/高 batch 决策等价；
- [ ] 两个 A 候选、统计检验家族和 bootstrap seed 已冻结；
- [ ] `src/infer.py`、`run_final.ps1`、V5 config 哈希一致；
- [ ] 单写者、checkpoint、异常回退和全局回退测试通过；
- [ ] A 标签解封前，wake bank 覆盖至少 `1747/1838`，且内部幅值不再单独触发拒绝；
- [ ] 在全部外部门通过前，Dataset A audio/label access 均为 0。

## 11. 当前状态

本文件只完成修复实验设计，没有创建 R3 config/runner，没有运行外部 dev/test，没有重新访问 Dataset A，也没有产生新的 CER/RR。下一步若获准实施，应从 E0 只读审计和外部容量门开始，而不是直接重跑 A。
