# XH-202615 Q5：V5 候选池扩展与 Qwen 自我复核实验计划

## 0. 文档状态

- 状态：`DESIGN_ONLY_NOT_RUN`
- 日期：2026-08-21
- 建议独立工作目录：`D:\XH-202615_QWEN_V5_SELF_REVIEW_R2\`
- 当前正式默认：继续保持 `run_final.ps1 -Profile v5_post_block`
- 本计划不修改或停止当前正在运行的其他实验，不重跑分离、ASR 或声学身份门。
- 本计划由已经解封的 Dataset A 后验结果提出，因此即使重新封存预测，也必须标为 `A_POSTHOC_SUCCESSOR_DIAGNOSTIC`，不能改称 B-clean 或外部泛化证据。

## 1. 现有证据支持的判断

### 1.1 Q3 的主要问题不在最后一个 ID selector

现有 Q0–Q4 封存结果显示：

| 现象 | 数量或结果 |
|---|---:|
| Q3 负样本误接受 | 162 |
| 其中像完整命令或问题、文本层无法判断身份 | 136 |
| 其中陈述或残句仍被语义门放行 | 26 |
| Q3 正样本拒识 | 408 |
| Q3 相对 V5 改善的正样本 | 371 |
| Q3 相对 V5 恶化的正样本 | 323 |
| Q0→Q1 高重叠 selector 改变输出 | 1 行，CER/RR 不变 |
| Q2→Q3 最终 ID selector 改变输出 | 2 行，CER/RR 不变 |
| 多假设 OR 相对单假设净救回 | 154 个字符 |
| 多假设 OR 新增负样本误接受 | 11 |

因此，下一轮不应继续把主要精力放在旧的最后一次 ID 选择上，而应分开验证：

1. 候选池是否缺少 V5 这类互补文本；
2. 二元语义判断是否过度拒绝；
3. 多个已通过候选之间是否选错；
4. 无身份门时，完整命令型负样本是否构成无法由文本层消除的硬上限。

### 1.2 把 V5 加入候选池有明确的事后上界价值

只读复算现有 1838 行封存结果得到：

| 事后诊断 | 结果 |
|---|---:|
| 当前 `track_top1 / track_top2 / reject` 标签 oracle 错误字符 | 1601 |
| 加入 `V5 / track_top1 / track_top2 / reject` 后的标签 oracle 错误字符 | 1091 |
| 候选池扩展可再减少的错误字符 | 510 |
| 扩展候选池标签 oracle CER | 0.1146972246 |
| V5 比当前轨道池 oracle 更好的正样本 | 171 |
| V5 比 Q3 输出更好的正样本 | 323 |
| V5 完全正确但 Q3 仍错误 | 260 |
| 其中 Q3 直接拒识 | 158 |
| 其中 Q3 输出了错误轨道文本 | 102 |
| “已达轨道池最优但 ASR 仍错”样本 | 196 |
| 上述 196 条中 V5 更好 | 100 |
| 上述 196 条中 V5 完全正确 | 91 |

这说明用户观察成立：V5 不是只适合作为异常回退，它本身应作为一个正常文本假设参与后续流程。

### 1.3 只把 V5 丢进旧 OR 流程仍然不够

V5 在全部 1838 行中有 1085 行非空，其中：

- 619 行与同一行的 top-1 或 top-2 完全同文，可直接合并，不增加判断调用；
- 现有共享二元判断缓存已覆盖 694 行；
- 真正需要新增旧二元 prompt 推理的只有 379 个唯一 V5 文本。

但是，在“V5 完全正确但 Q3 仍错误”的 260 条里：

- 37 条现有旧二元判断为 `keep`；
- 118 条现有旧二元判断为 `reject`；
- 105 条尚未由旧二元 prompt 判断。

因此，仅扩候选池而复用原二元判断，至少已有 118 条关键样本仍会在进入最终选择前被错误删除。

另一个后验反事实也说明简单 OR 不够：

| 机械组合（非新封存结果） | CER | RR | 等权质量 |
|---|---:|---:|---:|
| V5 非空优先，否则 Q3 | 0.2714 | 0.6245 | 0.6765 |
| Q3 非空优先，否则 V5 | 0.2183 | 0.6245 | 0.7031 |

二者的负样本误接受都是 178。也就是说，V5 能明显补 CER，但只做候选并集不会解决身份缺失，仍达不到 V5 的 `RR=0.9304`。

## 2. 本轮要回答的四个问题

1. **候选池问题**：加入 V5 后，真实流程能否兑现一部分 510 字的候选池上界收益？
2. **二元判断问题**：让 Qwen 对自己的首次 keep/reject 进行反向审查，能否同时减少“有效命令被拒”和“陈述残句被放行”？
3. **最终选择问题**：让 Qwen 对首次 winner 进行反证式复核，能否从多个已通过文本中稳定切换到更完整的候选？
4. **身份硬上限问题**：在没有声学身份门时，136 条完整意图型负样本还剩多少，确认哪些错误确实不能由文本 prompt 修复？

## 3. 候选池设计

### 3.1 第一阶段固定候选

每行最多使用以下三个非空文本假设：

```text
v5_anchor
track_top1
track_top2
```

规则：

1. V5 不再只是系统异常回退，而是与 top-1/top-2 同级的正常候选；
2. 空文本不是供 Qwen 选择的 candidate ID；只有“所有独立二元判断均拒绝”时才输出空；
3. 统一文本归一化后完全同文的候选合并，只保留一个匿名 candidate ID；
4. 合并 receipt 保留真实来源集合，但 Qwen prompt 中不暴露 `V5`、`FireRed`、`top-1` 等来源名称，避免模型凭名称偏置选择；
5. 匿名 ID 使用按 `row_id + frozen_seed` 生成的确定性排列，例如 `hyp_a/hyp_b/hyp_c`；
6. 参考文本、split、CER、人工试听结论绝不进入 prompt、预测或在线 trace。

### 3.2 第二阶段可选扩展候选

只有在第一阶段全部候选预注册后，才可将以下已有清洁、可证明血缘的文本作为固定扩展组一起运行：

```text
FireRed raw
V45 family-vote text
其他无 A 派生词典的已封存独立 ASR 家族文本
```

如果来源哈希、模型血缘或 A 派生关系无法证明，写 `BLOCKED_EXTENDED_POOL_LINEAGE`，不得临时换用其他缓存。

## 4. 新 Pipeline

```text
V5 + track top-1 + track top-2
        ↓
归一化、完全同文合并、匿名化
        ↓
每个唯一文本独立做首次二元判断
        ↓
每个唯一非空候选执行二元“自我怀疑”复核
        ↓
0 个 keep → 输出空
1 个 keep → 原样输出该候选
2–3 个 keep → 首次匿名 ID 选择
        ↓
冲突样本触发 winner“自我怀疑”复核
        ↓
只能确认或切换到已有 candidate ID，原样输出
```

### 4.1 不再让高重叠前置选择永久删除候选

Q0→Q1 只改变 1 行且没有指标变化。新方案中：

- 完全同文仍合并；
- 高重叠文本只记录为同一 overlap group，不在二元判断前永久删除其中一项；
- 数字、否定、方向、设备、动作、曲名存在差异时必须全部保留；
- 高重叠信息可在最终选择 prompt 中提示“它们属于同一近似组”，但不能据此跳过独立判断。

这样可以避免 V5 被一个几乎无收益的前置 selector 提前丢弃。

## 5. “自我怀疑”不是自由生成，而是两次受约束复核

### 5.1 二元判断的反向审查

首次二元判断继续使用当前用户确认的语义规则，并允许先生成一句简短中文助手响应帮助理解；程序仍只解析最后一行 JSON。

随后按初判结果使用两个方向相反的审查 prompt。为得到干净消融，`Q5e/Q5g` 第一轮对每个唯一非空候选都执行一次复核，不用 A 后验风险规则筛选；复核结果按 `candidate_text_sha256 + initial_decision + review_prompt_sha256` 缓存。只有质量验证完成后，才允许另开效率候选研究条件触发：

#### A. 初判 keep 的怀疑

```text
先假设刚才的 keep 是错的。
检查原文是否其实只是新闻、对白、客观陈述、情绪、摘抄或残句；
若必须把原文改写成问题或补出动作，才能让助手响应，则改为 reject。
完整命令或明确问题不能仅因措辞奇怪而拒绝。
```

它主要针对现有 26 条“陈述/残句也通过”，但不能承诺解决目标身份错误。

#### B. 初判 reject 的怀疑

```text
先假设刚才的 reject 是错的。
检查它是否是省略式命令、设备+数值、动作+对象、方向调节、播放曲名、
明确疑问或口语 ASR 略有破损但仍保留了可执行槽位。
只有通过改写或脑补才成立的任务仍应 reject。
```

它主要针对 408 条正样本拒识和旧 prompt 已拒掉的 V5 正确文本。

复核最后一行固定为：

```json
{
  "final_decision": "keep|reject",
  "changed": false,
  "counterevidence": "explicit_task|question|elliptical_command|mere_statement|fragment|needs_rewrite|none"
}
```

约束：

- 每条候选仍然独立判断，不能看到其他候选的 keep 票数；
- 不能改写、纠正或拼接候选文本；
- 复核失败或 JSON 非法时使用首次二元决定；
- 初判和复核原始输出都进入无标签 trace，但最终 prediction 仍只有 `row_id/content`。

### 5.2 最终 winner 的反证式审查

当至少两个不同文本均通过二元判断时：

1. 第一次选择器只输出一个匿名 candidate ID；
2. 第二次选择器看到全部通过候选和首次 winner；
3. 明确要求“先假设首次 winner 是错的，寻找最强反证”；
4. 逐项检查截断、漏词、数字、否定、方向、设备、动作、对象、曲名和语法完整性；
5. 没有明确反证时确认原选择，有明确反证时切换到另一个已有 ID。

最终一行固定为：

```json
{
  "winner_id": "hyp_a",
  "changed": false,
  "risk": "none|truncation|number|negation|direction|device|action|object|title|grammar"
}
```

最终选择器：

- 不能输出空；
- 不能推翻前面的 OR 放行规则；
- 不能生成、纠正或拼接文本；
- 只能确认或切换已有匿名 ID；
- JSON 非法时回退首次 winner。

## 6. 预注册消融矩阵

所有候选必须在新一轮运行前一次性冻结，不能看完一个 A 指标再修改下一项。

| 候选 | V5 入池 | 高重叠提前删候选 | 二元自我复核 | winner 自我复核 | 多 keep 处理 |
|---|---:|---:|---:|---:|---|
| `Q5a_v5_pool_track_first` | 是 | 保持旧逻辑 | 否 | 否 | `track1 > track2 > V5` 固定顺序 |
| `Q5b_v5_pool_v5_first` | 是 | 保持旧逻辑 | 否 | 否 | `V5 > track1 > track2` 固定顺序 |
| `Q5c_v5_pool_single_selector` | 是 | 保持旧逻辑 | 否 | 否 | 单次匿名 ID selector |
| `Q5d_v5_pool_no_early_drop` | 是 | 否，只分组 | 否 | 否 | 单次匿名 ID selector |
| `Q5e_binary_self_review` | 是 | 否 | 是 | 否 | 单次匿名 ID selector |
| `Q5f_winner_self_review` | 是 | 否 | 否 | 是 | 两次匿名 ID selector |
| `Q5g_dual_self_review` | 是 | 否 | 是 | 是 | 两次匿名 ID selector |
| `Q5h_extended_clean_pool` | 是，并加入清洁扩展组 | 否 | 是 | 是 | 两次匿名 ID selector；血缘不合格则 BLOCKED |

其中“保持旧逻辑”固定表示：先按原 Q1 规则在 `track_top1/track_top2` 内形成一个或两个代表，再把不与代表同文的 V5 作为第三个候选加入；不得临时改变旧 track 路由。

固定对照：

- V5；
- 已封存 Q3；
- 已封存 Q4；
- `V5 + top1 + top2 + reject` 标签 oracle，仅作为 A 后验候选池上界。

矩阵的可解释关系：

- `Q5a/Q5b`：检查静态来源先验；
- `Q5c-Q5a/Q5b`：检查单次文本选择是否优于固定顺序；
- `Q5d-Q5c`：检查取消无效前置淘汰是否有价值；
- `Q5e-Q5d`：只测二元自我复核；
- `Q5f-Q5d`：只测 winner 自我复核；
- `Q5g-Q5d`：测两种复核的组合效果；
- `Q5h-Q5g`：只测额外模型家族的边际价值。

## 7. 运行与缓存策略

### 7.1 不重跑的部分

- 不重跑音频分离；
- 不重跑 V5；
- 不重跑 FireRed top-1/top-2 ASR；
- 复用现有封存文本及其 SHA256；
- 首次二元 prompt 完全相同时可复用 1816 条现有 binary 决策；原有 72 条 overlap 和 111 条 final selector 因候选集合或匿名 ID 改变，不作为新 selector 的缓存；
- 新增 V5 后，旧二元 prompt 预计只需处理 379 个尚未覆盖的唯一文本。

### 7.2 必须新跑的部分

- 新 prompt 的二元自我复核；
- 新匿名三候选 selector；
- winner 自我复核；
- 每个 Q5 候选的完整 1838 行派生、封存和验证。

研究吞吐阶段可按显存使用较高 batch，并保留 OOM 阶梯；正式效率报告仍单独使用真实 batch=1。所有 Qwen 请求按 `prompt_sha256 + candidate_payload_sha256` 缓存，partial checkpoint 必须精确恢复。

## 8. 封存与评估协议

每个候选生成：

```text
protocol.json
prepare_receipt.json
prediction_seal_receipt.json
predictions_sealed.jsonl
decision_trace_sealed.jsonl
evaluation_rows.csv
evaluation_receipt.json
experiment_matrix.csv
result.md
```

要求：

- prediction 只含 `row_id/content`；
- trace 禁止 `split/reference/label/cer/pos/neg/original_id`；
- 1838 行、唯一 row_id、严格顺序；
- 新候选先全部封存，再只读取既有不可变 Dataset A snapshot 统一评估；
- 不再次读取原始 `pos.jsonl/neg_new.jsonl` 作为新的 join key；
- 三个保护文件哈希保持不变；
- 单条异常回退该候选的首次决定，整组 Qwen 不可用时原子回退 V5，并写技术 NO_GO。

## 9. 指标与专项归因

除 CER、RR、错误字符、误接受和等权质量外，必须新增：

1. V5 候选被实际保留、被二元拒绝、被最终选择的次数；
2. 260 条“V5 完全正确但 Q3 错误”中救回多少；
3. 100 条“轨道池最优仍错但 V5 更好”中救回多少；
4. 二元自我复核：
   - `reject→keep` 数量、减少字符、引入误接受；
   - `keep→reject` 数量、修复误接受、增加字符；
5. winner 自我复核：
   - confirm/switch 数量；
   - switch 后改善、恶化、等错数量；
   - 数字、否定、方向、设备、动作等 risk 分层；
6. 136 条完整意图型负样本剩余多少；
7. 26 条语义门自身误放修复多少；
8. Qwen 调用次数、缓存命中、P50/P95、峰值 VRAM/RSS。

统计仍使用成对逐样本比较、2000 次 cluster-assignment bootstrap 和 McNemar；不能把单例过多的 cluster 文件称为真实 speaker bootstrap。

## 10. 决策门

### 10.1 自我复核有效

相对各自单次判断对照，至少满足：

- 等权质量提高且 paired 95% CI 方向一致；
- 每新增 1 个负样本误接受，至少减少 20.07 个错误字符；工程保留优先要求 40.14 个字符；
- 复核不是只改变极少行而指标不变；若改变少于 10 行或净指标为零，标记 `INERT_REVIEW_STAGE`；
- 非法 JSON、系统性回退和过度切换率在 receipt 中单列。

### 10.2 候选池扩展有效

- `Q5c/Q5d` 相对 Q3 必须减少错误字符；
- RR 损失必须由字符收益按上述成本线覆盖；
- 260 条 V5 正确失败队列的救回率必须单独报告，不能只报总 CER；
- 如果 V5 入池后主要表现为简单 OR，负样本误接受接近 178 且等权质量仍低于 V5，则判定 `POOL_EXPANSION_WITHOUT_ATTRIBUTION_NO_GO`。

### 10.3 不带身份门的结论边界

即使 `Q5g` 显著改善 CER，也不能因文本候选变好而宣称解决目标说话人归属。若完整命令型负样本仍大量误放，结论应是：

```text
候选池扩展和自我复核对 ASR/语义选择有效，
但无声学身份门时 RR 存在结构性上限；
下一步必须把该文本层接回声学身份门，而不是继续无限调 prompt。
```

## 11. 实施顺序

1. 等当前其他写者自然结束，不抢占其 GPU、checkpoint 或实验目录；
2. 只读核验 Q0–Q4、V5、top-1/top-2 的 sealed hashes；
3. 新建独立 R2 协议与目录，冻结 Q5a–Q5h、prompt、匿名化规则和检验家族；
4. synthetic smoke：完整命令、问题、陈述、残句、省略命令、数字/否定冲突；
5. 生成三候选中性 manifest，验证 1838 行与严格顺序；
6. 复用旧 prompt 缓存，补跑约 379 个唯一 V5 文本的首次二元判断；
7. 跑二元自我复核与匿名 selector/self-review；
8. 一次派生并封存全部 Q5 预测；
9. strict-final、禁止字段、replay、checkpoint、异常回退和保护哈希验证；
10. 使用既有 Dataset A snapshot 统一评估并生成新的独立复盘页；
11. 只把通过成本门的文本层模块交给另一条完整声学身份 pipeline；正式默认仍不自动替换。

## 12. 预期最快验证点

本轮无需重跑音频模型，新增旧二元判断只有约 379 个唯一 V5 文本。最先应该查看的不是总 CER，而是三张表：

1. 260 条 V5 完全正确但 Q3 错误的救回表；
2. 二元 `reject→keep` 与 `keep→reject` 的收益/代价表；
3. winner self-review 的 confirm/switch 改善/恶化表。

只要这三张表显示 V5 候选确实被保留、自我复核不是随机翻转，并且误接受成本可控，就证明新的文本 pipeline 有继续接回声学身份门的价值。
