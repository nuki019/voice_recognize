# XH-202615 项目代理约束

## 1. 沟通与职责

- 始终使用简体中文回复。
- 先读取实际项目、最新报告和冻结 receipt，再做判断；不得把计划、源码审计、下载完成、smoke、部分推理或缓存视为指标成果。
- 默认目标是提升测试集 B 的泛化成绩，不是继续追逐 Dataset A 的小数点抖动。
- 实验必须可中断、可恢复、可审计。长任务使用单写者，阶段结束立即写原子 receipt；禁止覆盖历史有效证据。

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

