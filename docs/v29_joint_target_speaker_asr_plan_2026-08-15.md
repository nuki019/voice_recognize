# XH-202615 V29 联合目标说话人识别计划

日期：2026-08-15

状态：**预注册计划草案，不是已实现候选，不是指标成果**

正式默认：`run_final.ps1 -Profile v5_post_block`

## 1. 监管结论

本计划联合三条思路：

1. V5 与 FireRed raw 生成互补候选，利用各自中间量选择输出；
2. 使用 `wake_audio + wake_text` 定位唤醒人，建立稳健 enrollment，并在命令音频中识别或提取该说话人的音轨；
3. 对多人重叠灰区做目标说话人提取或有限的多轨分离，对各轨分别识别，再依据目标身份与声学支持选择候选。

总体裁决为：**Accept with Revisions，值得执行，但必须按阶段验证。**

近期首发路线不是直接上完整多轨系统，而是：

> `wake-text aligned enrollment` → `target-aware V5/FireRed raw selector` → `joint safety gate`

条件式 TSE/PSE 或两轨分离作为第二阶段增强。CAM++/AS-Norm 单标量 presence 规则族已经被 V28s 冻结关闭，不得以换阈值、换窗口聚合的方式重新包装为 V29。

## 2. 对三个想法的逐项评估

### 2.1 V5 与 FireRed 联合识别

评价：**近期最高优先级，机制成立。**

50 条分层试听中的 42 条正样本显示：

- V5 精确、FireRed raw 错误：5 条；
- FireRed raw 精确、V5 错误：20 条；
- 两者同时精确：0 条；
- V5 + FireRed raw 的精确 oracle 为 25/42；
- 六模型 oracle 只多 1 条，而该条来自 V27a 的 A 派生词典后处理，不能作为 competition-clean 增益。

这说明联合识别的主要价值不是文本投票，而是判断“本条应信 V5 还是 FireRed”。

必须修正的风险：

- V5 与 FireRed 的 raw confidence 不同尺度，不能直接比较数值；
- 两个模型可能识别不同说话人，文本更流畅的一路反而可能是干扰者；
- V27a guarded 的 `firered_final_text` 使用 `configs/commands_from_dev.txt`，不得进入新候选；
- 若 V5 与 FireRed 每条都顺序执行，历史时间粗略相加可达到 V5 的约 `2.37x`，会明显损害效率分。

因此，研究阶段可以双模型全跑以获得外部训练数据，提交候选必须采用便宜的 V5 fast path，并只在外部冻结的灰区触发 FireRed。

### 2.2 从唤醒词锁定音色并提取唤醒人音轨

评价：**中期核心，是联合选择和分轨识别共同依赖的上游。**

正样本通常满足唤醒人与命令说话人相同，因此 `wake_audio + wake_text` 是合法且高价值的 enrollment 信息。试听中多条“命令本身清楚但仍被拒识”的样本，实际可能来自整段 wake embedding 被更响的外人、音乐或电视污染。

推荐方法不是识别唤醒词文本输出，而是：

1. 用官方 `wake_text` 对 `wake_audio` 做 CTC/forced alignment；
2. 只在真正支持唤醒短语的片段内提取多个 speaker embedding；
3. 用稳健聚合或多 prototype 保留说话人表示，不以整段最大能量说话人为目标；
4. 在命令音频中计算帧级目标身份、连续性及 wrong-enrollment margin；
5. 若对齐失败或身份不确定，逐条回退 V5，不扩大接受范围。

关键限制：负样本中可能仍有同一个说话人讲话，因此“同一音色”只证明目标人出现，不证明应该输出。身份门后必须继续经过命令有效性门。

### 2.3 多轨分离、多次识别、选择最佳候选句

评价：**高收益、高风险，适合条件触发，不适合全量执行。**

试听支持多人重叠是最重要的失效簇，但不能扩大成“全部错误都来自重叠”。低重叠样本仍存在 V5 过拒、wake enrollment 污染、VAD 和重复文本守卫问题。

多轨路线分两种实现：

1. 优先路线：enrollment-conditioned TSE/PSE，直接提取唤醒人的目标轨；
2. 备选路线：最多分离为两轨，对每轨做说话人身份匹配，再只识别高目标相关轨。

候选选择顺序必须是：

```text
目标身份硬门
  → 候选文本是否有连续声学支持
  → 命令是否完整有效
  → 在剩余候选中比较校准后的 ASR 质量
```

禁止先按 ASR 置信度、文本长度、语义通顺度或领域关键词选轨。强播音干扰通常比低音量目标说话人更清楚，错误选择器会稳定偏向干扰者。

## 3. Idea Evaluator 审查

### 3.1 定位

- 类型：Innovative Technique + Application Research；
- 一句话故事：用唤醒文本对齐获得目标说话人 enrollment，再让 V5、FireRed 和条件式分轨候选围绕“是否来自唤醒人”进行受约束选择；
- 论文新颖性：本计划首先是竞赛工程协议，不在当前阶段主张论文新颖性；如后续转论文，需单独检索 target-speaker ASR、SpeakerBeam、VoiceFilter、TS-ASR 和 mixture-of-ASR routing 的最近工作。

### 3.2 致命风险审计

| 风险 | 严重度 | 防御 |
|---|---|---|
| 多轨后按文本“最好看”选句，会偏向更响的非目标说话人 | MAJOR | 身份硬门先于文本评分；外部设置“非目标人说完整合法命令”压力集 |
| selector、enrollment、分离一次性同时上线，无法归因且容易在 A 上后验调参 | MAJOR | 分成 P0-P5；每阶段只有一个新变量，外部 test 失败即冻结 No-Go |
| V28s 已证明 CAM++ scalar presence 无法同时守住召回和 RR | 已反驳旧机制，不否定新方案 | 禁止继续 scalar 聚合；新方案必须使用文本对齐 enrollment、候选支持帧或目标条件提取 |

### 3.3 五维评分

| 维度 | 分数 | 依据 |
|---|---:|---|
| Higher | 8/10 | V5/FireRed 在分层样本上互补强；机制成立，但真实增益需外部 selector 和一次 A shadow 验证 |
| Faster | 4/10 | 双 ASR、多轨分离天然昂贵；必须通过 fast path、条件触发和最多两轨控制成本 |
| Stronger | 9/10 | 直接针对多人重叠、wake 污染、wrong speaker 和噪声泛化，是方案最强维度 |
| Cheaper | 4/10 | 需要外部 speaker-disjoint 混合数据，TSE/PSE 还可能需要自训练权重 |
| Broader | 6/10 | enrollment、候选帧归属和受约束选择可统一多 ASR 与目标说话人提取，但目前仅验证一个赛题 |

结论：突出 `Higher + Stronger`，不要把方案包装成效率方法。

## 4. V29 总体架构

```text
wake_audio + wake_text
        │
        ├─ wake-text forced alignment
        └─ robust multi-prototype enrollment E
                          │
command_audio ── cheap acoustic/overlap router
        │                 │
        ├─ V5 candidate ──┤
        │                 ├─ candidate-support frame attribution
        ├─ FireRed raw ───┤
        │                 ├─ target identity + continuity gate
        └─ gray only: TSE/PSE or 2-stream separation
                          │
                          ├─ per-stream ASR candidates
                          ├─ acoustic support/output-health gate
                          ├─ externally frozen command-validity gate
                          └─ constrained selector or reject
```

每个候选统一写成：

```text
candidate_id
source_model
source_track
text
token/frame alignment
model-calibrated ASR confidence
target speaker similarity
target continuity
wrong-enrollment margin
command-validity score
output-health flags
runtime and fallback state
```

## 5. 分阶段执行计划

### P0：证据与特征能力审计

目标：不训练、不访问 A 标签，确认中间量是否真正可获得。

任务：

- 冻结 V5、FireRed raw 的模型与运行参数；
- 列出 V5 当前可用的 speaker score、segment evidence、decision reason、raw ASR text；
- 确认 FireRed 是否可返回 token posterior、attention/time alignment 或 n-best；
- 若 FireRed 无稳定时间戳，预注册一个独立 forced aligner，不从 A 选择；
- 证明新链路不加载 `configs/commands_from_dev.txt`、A 派生热词或 reference 相关守卫；
- 定义上节的 candidate schema、原子 receipt 和单写者状态。

Go：中间量定义完整、同输入重复输出一致、禁止字段为 0、离线加载成功。

No-Go：核心特征依赖 reference、A 词典或不可复现的模型内部状态。

### P1：外部 wake-text aligned enrollment

数据必须 speaker-disjoint、file-disjoint，且噪声、RIR、干扰源文件不得跨 split。至少覆盖：

- clean wake；
- 更响非目标人覆盖唤醒短语；
- 非目标人只在唤醒词外讲话；
- 男女交叉；
- 电视、播音、钢琴、稳态噪声；
- 低音量、混响、削波；
- wrong enrollment；
- target absent。

dev 用于冻结对齐、prototype 聚合和身份模型；untouched test 只评估一次。

硬门：

- target-absent FPR 的 Clopper-Pearson 单侧 95% 上界 `<=0.01`；
- clean target recall `>=0.97`；
- complex target recall `>=0.90`；
- target identity accuracy `>=0.99`；
- wrong-enrollment 错选率的单侧 95% 上界 `<=0.01`；
- clean target-only downstream CER 相对未对齐 enrollment 退化 `<=0.005`。

### P2：无分离的 V5/FireRed selector

先在外部数据上全跑双 ASR，只用于训练和评估 selector；不得直接作为提交效率口径。

预注册四个外部对照：

1. `S0_V5`；
2. `S1_FireRed_raw_unconditional`，仅作风险对照；
3. `S2_text_confidence_selector`，证明只看文本/置信度是否会选错人；
4. `S3_target_aware_selector`，使用对齐 enrollment、候选支持帧、身份连续性和模型内校准特征。

S3 只有两个动作域：

- `rescue_only`：V5 为空时，高置信 FireRed 才允许输出；
- `accepted_switch`：V5 非空时，只有 FireRed 的目标身份证据显著更强才切换，否则保持 V5。

关键外部负类每类建议至少 600 条独立样本：

- target absent；
- wrong enrollment；
- 非目标人说完整合法命令；
- 同一目标说话人说非命令内容；
- 只含关键词或残句；
- 多人杂谈和电视播音。

进入 P3 的门：

- 各关键负类 FPR 单侧 95% 上界 `<=0.01`；
- clean/complex recall 分别 `>=0.97/0.90`；
- clean target-only CER 退化 `<=0.005`；
- 外部综合质量相对 V5 的 paired speaker-cluster bootstrap 显著提高；
- 每新增一次误接受，外部净减少错误字符 `>=40.14`；
- 任一模型失败、超时或 OOM 时逐条返回 V5。

### P3：条件式目标轨提取或两轨分离

仅在 P2 已证明 selector 有效，但对强重叠仍有系统性残差时启动。

优先级：

1. 合规的 enrollment-conditioned TSE/PSE；
2. 最多两轨普通分离 + 每轨目标身份选择；
3. 不增加第三个普通 ASR。

Source gate 必须先满足：

- 代码和权重许可证明确且允许目标用途；
- 固定 Git revision、checkpoint SHA256 和本地文件；
- speaker encoder 也有完整 provenance；
- 单通道 mixture + 单路 wake enrollment 契约；
- 可断网加载、batch=1 确定执行。

性能门：

- target-only CER 退化 `<=0.005`；
- target leakage 与 wrong-enrollment 错选率的单侧 95% 上界 `<=0.01`；
- complex recall `>=0.90`；
- 高成本分离触发率 `<=30%`；
- 分离失败、目标保持失败或轨数异常时使用原音频并回退 P2/V5。

### P4：联合候选与生产级级联

目的：把研究阶段“全跑”收缩为满足效率的级联。

建议执行顺序：

1. V5 + aligned enrollment 作为 fast path；
2. 高置信 V5 且无重叠风险时直接返回；
3. V5 拒识、灰区、候选身份不连续或重叠风险时才运行 FireRed；
4. 强重叠灰区才运行 TSE/PSE 或两轨分离；
5. 联合安全门最终决定 V5、FireRed、目标轨候选或拒识；
6. 所有异常原子回退 V5。

在同一 L20、batch=1 协议下报告：

- RTF；
- P50/P95；
- 峰值 VRAM；
- 峰值 RSS；
- FireRed 触发率；
- TSE/分离触发率；
- 各路径超时、OOM、fallback 数。

不得用 batch=32 吞吐替代正式效率口径，也不得无条件同时运行 V5、FireRed 和分离模型。

### P5：一次性 Dataset A shadow

只有 P1-P4 外部门全部通过后，才允许冻结至多一个 V29 候选：

1. 准备中性 manifest；
2. 无标签 raw 推理；
3. 无标签 seal；
4. 最后一次解封 A 标签评估；
5. 失败立即写独立 `V29_NO_GO`，不得回到 A 调 selector、阈值或词典。

A 准入门：

- 相对 V5 绝对 CER 改善 `>=0.03`；
- RR `>=0.92`；
- 每新增 1 个 false accept，净减少至少 `40.14` 个 CER 错误字符；
- 至少 2000 次 paired speaker-cluster bootstrap；
- 综合质量 `p<0.05` 且 95% CI 全为正；
- OOM、崩溃、错位 ID、半行 JSON 为 0；
- batch=1 效率满足预注册预算。

通过 A 只代表候选成立，不代表 B 泛化已经得到证明。

## 6. 可并行但不进入首发主链的修复

### 6.1 输出守卫

废弃“四个相同字符即异常”的简单规则。外部建立合法重复与真实循环测试集，至少包含：

- “邦邦邦邦”“哈哈哈哈”等合法拟声词；
- 口语重复和叠词；
- 单字符、双字符长循环；
- 控制 token、乱码；
- 输出长度远超音频时长的幻觉。

只允许使用预测自身和解码状态，不使用参考长度或 CER。

### 6.2 AGC 与 VAD

只做外部冻结的窄范围实验：

- LUFS/峰值约束归一；
- 防削波 AGC；
- VAD 起止点扩展；
- 命令结束后的长尾噪声裁剪。

clean target-only CER 退化必须 `<=0.005`，不得依据 A 的“低音量”人工标签触发。

## 7. 必须保存的诊断输出

每轮外部实验除汇总指标外，还必须写：

- V5/FireRed/各目标轨候选全文；
- 每个候选的支持帧、身份分、连续性和 command-validity；
- 最终选择理由与被否决候选理由；
- `V5_only_correct`、`FireRed_only_correct`、`both_wrong`、`wrong_speaker_selected` 清单；
- selector 混淆矩阵与 oracle gap；
- 各环境、说话人、SIR/SNR、重叠比例分层结果；
- helped/harmed、错误字符收益与新增 false accept；
- runtime、显存、RSS、触发率和 fallback；
- Git commit、dirty diff 摘要、数据/模型/配置 SHA256、随机种子。

## 8. 明确禁止事项

- 不在 Dataset A 上训练或选择 selector；
- 不把 50 条试听的 best model 当训练标签；
- 不使用 `configs/commands_from_dev.txt`、人工修正文本或 A 派生词典；
- 不用目录名、文件名前缀、split 或 pos/neg 先验；
- 不继续搜索 CAM++ scalar threshold/window aggregation；
- 不把 ASR 置信度最高、文本最长或最像命令直接等同于目标候选；
- 不全量运行高成本分离；
- 不覆盖 V27/V28 冻结证据；
- 不修改正式 `src/infer.py`、`run_final.ps1`、V5 配置或 submission，直到 V29 全部门禁通过。

## 9. 第一轮应执行的唯一任务

第一轮只做 **P0 + P1**，不要同时实现完整 selector 和 TSE：

1. 审计 V5/FireRed 可用中间量并冻结 candidate schema；
2. 构建纯外部、speaker/file/source-disjoint 的 wake 污染 dev/test；
3. 实现并冻结 wake-text aligned multi-prototype enrollment；
4. 在 untouched external test 上验证身份、召回、FPR、wrong-enrollment 和 downstream clean CER；
5. 通过后才批准 P2；失败则写 `V29_P1_NO_GO`，分析对齐、短唤醒文本或 speaker embedding 的失效，不访问 A。

这一步是三条路线的共同地基，也是当前信息增益最高、风险最可控的下一步。
