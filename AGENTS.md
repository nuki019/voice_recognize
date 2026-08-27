# XH-202615 项目代理约束

## 0. 当前工作方式（2026-08-27 起优先）

后文第 4–11 节保留历史科学门与 receipt 索引，日常执行以本节为准，不要为锁、预注册哈希、DPAPI escrow、单写者仪式停工。

- 始终用**易懂简体中文**汇报：先说结论和下一步，再用数字支撑；少用协议黑话。必要时用一句话解释 CER、RR、误接受、误拒。
- 方法与改进建议优先引用**近几年（约 2023 年起）**的公开文献与系统：目标说话人提取/分离、说话人确认与 AS-Norm、中文 ASR（FireRed / Paraformer / SenseVoice 一类）、多候选选择与 LLM 文本门。写清论文或系统名、年份、和本赛题的对应关系；不要用过时综述代替当前主线。
- **实验进度汇报必须完整**：已做完什么、数字是多少、证据在哪个 D 盘目录、还差哪一步、卡在哪、下一刀切什么。区分「已有数字的诊断」和「还没跑完」；计划、smoke、缓存、部分推理不算成绩。
- **为更快得出结论，不必纠结于锁和协议。** 已有 receipt 当目录和防覆盖索引即可。分析、对比、消融、试听、写结论时直接读已封存预测和评估表。不要为补锁、重跑协议机、对齐执行器哈希而耽误判断。不要静默改 `v5_post_block`，不要覆盖历史有效文件，不要把 A 数字说成 B 成绩。除此之外，以尽快形成可执行结论为先。

## 1. 沟通与职责

- 始终使用简体中文回复，并遵守第 0 节的完整进度汇报要求。
- 先读取实际项目、最新报告、D 盘实验根和冻结 receipt，再做判断；不得把计划、源码审计、下载完成、smoke、部分推理或缓存视为指标成果。
- 默认目标是提升测试集 B 的泛化成绩，不是继续追逐 Dataset A 的小数点抖动。
- 需要落盘时追加新目录或新 receipt，禁止覆盖历史有效证据。日常分析不必先重建单写者锁。

## 2. 赛题事实与优化目标

- 最终入围以测试集 B 和脚本核查为准。官方权重为 CER 40%、RR 40%、效率 20%，效率含推理时间 10% 和内存 10%。
- 正样本只计 CER；正样本被拒识按整句删除错误计。负样本只计 RR；输出任意非空文本即误接受。
- 唤醒音频、唤醒文本和待识别音频均为输入；只有待识别文本是标签。唤醒音频不需要识别。
- B 与 A 的输入格式一致，但 B 不提供 pos/neg 先验，目录可能为 `dir1/dir2`。不得使用目录名、文件名前缀或清单来源推断类别。
- 推理应离线运行；统一 GPU 预计为 L20 46GB；效率核查默认 batch size 为 1。
- 网站等权质量分可写为 `0.5*(1-CER)+0.5*RR`。在当前 A 规模下，每新增 1 个负样本误接受，至少需要净减少约 `9512/474=20.07` 个 CER 错误字符才打平；工程安全线取 `40.14` 个字符。

## 3. 当前冻结基线与关键证据

- 正式默认仍为 `run_final.ps1 -Profile v5_post_block`，不得静默替换。
- 冻结 V5：`CER=3748/9512=0.3940285955`，`RR=441/474=0.9303797468`。
- V5 在 1364 条正样本中接受 1052 条、误拒 312 条；在 474 条负样本中误接受 33 条。
- FireRedASR2-AED 全部正样本 raw CER 为 `2887/9512=0.3035113541`，相对 V5 绝对改善 `0.0905172414`。
- V27a 将 FireRed 限制在 V5 已接受的 1052 条上，仍强制清空 312 条误拒样本，因此最终仅到约 `0.3788898234`，RR 不变。此前约十小时无大提升的主要原因是旧拒识掩码和不匹配比赛效用的硬门，而不是 FireRed 没有能力。
- V27h 外部冻结 AS-Norm 阈值为 `2.48622275668442`。独立 test 上 target-only presence 为 `31/32=0.96875`，target-absent false accept 为 `1/64=0.015625`，target identity accuracy 为 1.0。它只因 `1/64>1%` 被一票否决；64 条不足以稳定证明 1% FPR。
- `configs/commands_from_dev.txt` 与 A 派生标签有关。竞赛干净候选不得使用它，也不得用人工修正文本、参考长度或 CER 构造在线特征/输出守卫。
- 使用 `datasetA/neg_new.jsonl`，不得退回有重复 ID 的旧 `neg.jsonl`。

## 4. 数据隔离硬约束

- Dataset A 标签只允许在预注册预测文件封存后做一次评估；不得用于训练、阈值搜索、AS-Norm cohort、hard-negative mining、模型选择循环、伪标签或后处理词典。
- 推理阶段只能读取官方输入可提供的信息：ID、唤醒音频、唤醒文本、待识别音频。不得读取识别文本、split、pos/neg、CER、人工试听结论或源目录类别。
- 外部训练/校准必须 speaker-disjoint、file-disjoint，并记录来源、许可证、SHA256、随机种子和划分清单。
- 所有 A shadow 必须遵循：准备中性 manifest -> 无标签 raw 推理 -> 无标签封存候选预测 -> 最后解封标签评估。raw/seal 产物中出现 `split/reference/label/cer/pos/neg` 即判协议失败。
- A 上只允许比较事先注册的有限候选，不得看结果后新增阈值或组合。任何后验分析只能形成下一版外部协议，不能改写本轮 receipt。

## 5. V28 优先路线

V28 必须同时验证三条预注册策略，不能再只验证 V5 accepted 子集：

1. `accepted_guarded`：V5 接受时使用 FireRed raw 文本；FireRed 空输出、固有重复或非法字符时回退 V5；V5 拒绝保持空。它是输出守卫对照组。
2. `rescue_guarded`：在策略 1 基础上，仅当外部冻结的目标说话人 presence gate 通过时，救援 V5 拒绝样本。
3. `full_gate_guarded`：不继承 V5 决策掩码；presence gate 通过才输出 FireRed，否则为空。这是获取约 9 点 raw CER 潜力的高收益路线。

文本守卫只能依赖预测自身。允许去控制 token、检测空输出、明显循环重复和非法字符；禁止使用参考文本长度、参考 CER、A 词典或人工修正。

## 6. Presence Gate 科学要求

- 先在外部 dev 冻结 gate，再对 untouched external test 评估。至少构造 600 条 target-absent 和足量 target-present；报告独立源文件数、说话人数和条件分层，不能用重复少量源文件虚增样本量。
- 报告 target recall、FPR、Clopper-Pearson 单侧 95% 上界和 speaker-cluster bootstrap。仅有经验 FPR 不足以准入。
- 优先修复 `max(window score)` 的多重比较问题。可预注册并外部比较：长度校正阈值、top-k mean、相邻窗口连续证据、Sidak/极值校正或受约束的轻量逻辑回归。不得在 A 上选择这些规则。
- 全量门建议目标：target-absent FPR 的 95% 上界 `<=0.01`；clean target-only recall `>=0.97`；复杂 target-present recall `>=0.90`。若不能达到，full-gate 不准推广，只保留高置信 rescue。
- 每个预计新增 false accept 应换回至少 40.14 个错误字符；同时报告实际 Pareto，而不是只报一个阈值点。

## 7. A Shadow 与统计验收

- 对 V5、三条 V28 候选统一报告 CER、错误字符数、RR、等权质量分、80%质量贡献、逐样本变化和 Pareto 前沿。
- CER/综合质量使用至少 2000 次 paired speaker-cluster bootstrap；`p<0.05` 且 95% CI 方向一致才算有效。样本级完全正确/拒识差异可附 McNemar 检验。
- 进入提交工程的最低 A 诊断门建议为：相对 V5 绝对 CER 改善 `>=0.03`、RR `>=0.92`、综合质量显著提高。A 通过只代表候选成立，不能单独证明 B 泛化。
- 输出 V5 与 V28 都容易出错的拒识/误放样本清单。需要人工试听时，优先抽取：多模型共同失败、决策边界附近、FireRed 可救援的 V5 误拒、presence gate 新增误接受、长音频单窗口尖峰，共 50 条并分层抽样。

## 8. 效率、容错与降级

- 质量门优先，随后以真实 batch=1 测 RTF、P50/P95、峰值 VRAM、峰值 RSS。不得用 batch=32 的研究吞吐冒充官方 batch=1 效率。
- FireRed 历史全 A 推理约为 V5 的 `1.373x`。若采用 FireRed 主 ASR，不应同时无条件运行 SenseVoice；应评估只加载 FireRed、复用 CAM++ embedding、两级 presence cascade 和灰区窗口化。
- 高成本窗口 AS-Norm、ERes2NetV2 或 TSE 只允许按外部冻结的灰区触发，目标触发率不超过 30%。
- 所有候选必须具备异常、超时、OOM 和模型加载失败降级：单条失败返回 V5 决策；候选全局不可用则原子切回 V5。不得产生崩溃、半行 JSON 或错位 ID。
- `src/infer.py`、`run_final.ps1` 和正式 submission 在候选完成全部门禁前受保护。新方案先作为隔离 profile，实现后必须能一键回退 `v5_post_block`。

## 9. 证据、版本与 Git

- 每次实验绑定 Git commit ID；工作区 dirty 时同时记录 diff 摘要和关键文件 SHA256。
- 每轮写 `experiment_matrix.csv`，至少包含时间、commit、随机种子、数据划分、特征、阈值/正则、模型哈希、CER、RR、统计检验、耗时、显存、RSS 和决策。
- 冻结产物只追加，不覆盖。失败必须写独立 `NO_GO` receipt，说明失败门、已消耗的 A 访问次数和下一条外部路线。
- 工作区已有大量未提交 V25/V27 文件。不得 reset、checkout 或删除非本代理创建的内容；只处理与当前目标直接相关的文件。

## 10. 2026-08-13 V28 半成品状态

- `configs/v28_firered_asnorm_rescue_protocol.json`、`src/v28_firered_asnorm_rescue.py` 和 `tests/test_v28_firered_asnorm_rescue.py` 是中断前产生的草稿，不是已验证实现。
- `work/v28_blind/` 已生成 1838 行中性成对清单及 3676 个硬链接；必须先审计 receipt 和哈希后才能复用。
- `D:/XH-202615_V28_a_shadow/windows/` 是被中断任务留下的窗口缓存。GPU embedding 约执行到 `12288/14228` 后被用户停止；没有封存 raw receipt、预测或指标，严禁把它写成完成结果。
- 当前已确认没有仍在运行的 V28 raw 进程。后续代理可审计后续跑或安全重建，但必须生成新的完整 receipt。

## 11. A_TUNING_POLICY_V2（2026-08-26）

- 依据本地官方 QA，Dataset A 可用于开发、调参和了解水平；Dataset B 仍是最终成绩依据。该条仅适用于新建并明确注册 `A_TUNING_POLICY_V2` 的协议。
- 历史协议的“一次诊断”结论、冻结 receipt 和指标不重解释、不覆盖；本策略不把历史 A 结果改标为可泛化证据。
- 新协议必须先完成中性输入审计、全部候选预测封存和 seal，再执行一次 A 标签 join；同一事务先冻结 dev 胜者，再只读 holdout 确认，holdout 不得反向修改候选、阈值或文本。
- 首轮短窗全链路只重组已有 R2G1 唤醒缓存、R2 gate 配置和已封存文本/ASR 缓存；不合成数据、不下载模型、不训练。候选数上限 32，CER 为第一目标，`RR>=0.90` 为硬底线。
- 本轮沿用现有行级 pair-hash 切分（dev `955/332`、holdout `409/142`），必须明确报告“未证明 speaker-disjoint”；不得把 A 调参产物标记为 B-clean。
- 正式默认继续为 `v5_post_block`。只有 holdout CER/RR/等权质量、paired-cluster bootstrap、误接受经济门和真实 batch=1 资源 smoke 全部通过，才可生成隔离的 `a_tuned_r2g1_v2` profile；不得自动改写正式入口，且必须保留 V5 回滚指针。
- 推理/候选文本不得读取参考文本、标签、CER、split、类别或人工修正词典构造在线特征；异常、超时、OOM、模型加载失败按单行或全局原子回退 V5。
- `A_TUNING_POLICY_V2` 不放宽 R3 外部验证、B-clean 推理、提交输入隔离或历史 receipt 保护要求；若与历史“禁止 A 调参”表述冲突，仅对新注册的 V2 协议适用上述有限例外。
- 日常分析与结论优先遵守第 0 节：不必为 V2 的锁/escrow 仪式停工。R3 根目录保持历史 `NO_GO`，不要重解释为 holdout 通过。

## 12. D 盘实验根索引（2026-08-27 整理）

大型产物不在 Git 里，在 `D:/XH-202615_*`。下面是目录用途和当前结论，均为 **A 诊断或外部门禁**，不是测试集 B 成绩。分析时直接打开对应根目录；不要为“协议是否可续跑”卡住。

### 12.1 当前最该看

| 目录 | 用途 | 结论（A / 外部，非 B） |
| --- | --- | --- |
| `D:/XH-202615_A_TUNING_R2G1_V2_20260827_R3` | A 调参 V2 全链路 R3 | **NO_GO**，V5 保留。holdout CER 未改善（约 -0.0018），RR `0.894<0.90`，多 5 个误接受。dev 名义胜者 `W2_dualscale_2s_1s__G3_utility40__track_fixed`。另有协议不合规附录：holdout 在 dev winner 之前已物化，不能当独立 holdout 通过。更早的 `_20260826` / `_20260827` / `_R2` 是同系列旧根，不要混用。 |
| `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE` | R2 门控、文本池、G1–G4 评估 | 主评估在 `evaluation_r2/`。`R2G1_track_fixed`：CER `0.2173`、RR `0.7827`、误接受 103。`R2G3_track_fixed`：CER `0.3116`、RR `0.9367`、误接受 30（B 提交包选用的 A 证据）。`R2G4_track_fixed`：CER `0.2653`、RR `0.8987`、误接受 48（RR 低于 0.90）。唤醒多尺度窗口诊断在 `diagnostics/`；`R2G1_WAKE_MULTISCALE_EVALUATION_NO_GO` 是写 receipt 时的技术失败，不代表窗口无效。 |
| `D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION` | R1 分离、轨道、enrollment、文本池、V5 封存预测 | R2 的上游缓存。V5 封存预测：`evaluation_r1/baseline/V5/`。 |
| `D:/XH-202615_submission_models_r2g3` | B 提交镜像用的本地模型缓存 | SenseVoice / Paraformer / FireRed / CAM++ / ERes2NetV2 / ClearVoice MossFormer2。权重不在 Git；`MODEL_ROOT` 指向这里。 |
| `D:/XH-202615_external_models` | 额外外部模型缓存 | 与提交镜像分开，避免污染 `submission_models_r2g3`。 |
| `D:/XH-202615_LLM_models` | Qwen 等本地 LLM 权重 | 语义门/选择器实验用。 |

### 12.2 多轨与文本

| 目录 | 用途 | 结论要点 |
| --- | --- | --- |
| `D:/XH-202615_MULTITRACK_SEMANTIC_R2` | 外部语义 R2 研究管线 | 与 A 域 R2 评估根分开。 |
| `D:/XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT` | R3 外部 gate 审计、最小因果核 | 含 batch 加速 NO_GO 等；未改正式 V5。 |
| `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_PROMPT_ABLATION` | R2 prompt 消融 | 服务 Qwen 全拒归因，不改已封存候选。 |
| `D:/XH-202615_QWEN_TRACK_TEXT_PIPELINE_R1` | Qwen 轨道文本管线 | 研究线。 |
| `D:/XH-202615_QWEN_EXTENDED_POOL_DIRECT_R1` | 扩展池直接选择 | 研究线。 |

### 12.3 已收束的外部 / TSE / presence（多数 NO_GO）

| 目录 | 结论 |
| --- | --- |
| `D:/XH-202615_V28_expanded_external_presence_gate` | **NO_GO** full-gate：复杂目标召回约 `0.768<0.90`，absent FPR 上界约 `0.012>0.01`。 |
| `D:/XH-202615_V28_a_shadow` | 中断缓存。`windows/` 约停在 `12288/14228` embedding，**不是完成结果**。 |
| `D:/XH-202615_V28r_external_rule_family`、`D:/XH-202615_V28_rule_family_external` | 外部规则族审计，不是可提交系统。 |
| `D:/XH-202615_V32_bsrnn_tse` | **NO_GO**：attribution / presence / FPR 未过门。 |
| `D:/XH-202615_V27a_*` 至 `D:/XH-202615_V27v_*` | V27 来源门禁，23 候选全部未进正式入口；`V27a_code` / `V27a_source_audit` 是 FireRed 代码与审计。 |
| `D:/XH-202615_V27h_external_fpr_calibrated_asnorm` | 阈值已冻 `2.486...`，因 `1/64>1%` 否决 full-gate。 |
| `D:/XH-202615_V30_p0b_waketrack` | 唤醒跟踪能力审计，多子实验未替换 V5。 |
| `D:/XH-202615_V25b_*`、`D:/XH-202615_V26b_phase0`、`D:/XH-202615_V29_P1b3_aishell1_source_data` | 外部数据与 holdout 准备，供后续协议引用。 |

### 12.4 后期 A shadow / Qwen / 效率（未改正式入口）

`D:/XH-202615_V37_*`、`V38_*`、`V38b_*`、`V41*`、`V42*`、`V43_V56`：均为隔离实验根。需要数字时读该根下的 `*_RECEIPT.json` 和 `experiment_matrix.csv`。`D:/XH-202615_UPLOAD_PACKAGES` 是打包目录。`D:/XH-202615_codex_tmp_20260826` 是临时目录，不当证据。

### 12.5 怎么用这些目录

1. 问「现在最好的 A 系统是谁」：先看 R2 `evaluation_r2` 与提交选用的 `R2G3_track_fixed`，同时报 RR 和误接受，不要只报 CER。
2. 问「能不能换默认」：A 调参 R3 是否决；正式入口仍是 `v5_post_block`。
3. 问「下一步」：优先能在 B 上跑的在线链路（提交包 `r2g3_track_fixed` + `D:/XH-202615_submission_models_r2g3`），以及用已有缓存做选择器/门控消融；不要再为锁和协议机开新仪式。
