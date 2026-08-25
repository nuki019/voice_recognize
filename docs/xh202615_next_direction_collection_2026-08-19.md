# XH-202615 接下来可走方向集合

日期：2026-08-19  
用途：供讨论和审阅，不按历史版本号排序  
状态：`DIRECTION_COLLECTION_NOT_AN_EXPERIMENT_RESULT`  
正式默认：仍为 `run_final.ps1 -Profile v5_post_block`

## 先说结论

你提出的三条路都值得做，但它们解决的问题不同：

1. **“该做什么 / 该回答什么”语义门**：适合快速拦住新闻、陈述、节目内容等显著负样本。它便宜、见效快，但看不到音色，不能判断一句真实命令是不是干扰人说的。
2. **先投票，再让 Qwen 判断是否有效**：很值得马上做。现有十路候选的同文现象非常强，投票能先把杂乱候选压成一个或少数几个代表文本，再让小模型只做“是否需要响应”的简单任务。但票数必须按模型家族去相关，不能把多个同源模型当成多个独立证人。
3. **唤醒端和命令端的多轨分离、目标音色锚定与追踪**：这是长期主线，也是唯一真正回答“是谁说的”这件事的方向。需要从一开始就把代码和数据结构设计成可容纳三条以上轨道，但必须承认当前 MossFormer2 本身仍是双轨模型，光把数组开到三轨不会自动获得三人同时分离能力。

我建议采用“两层快速试验 + 一条声学主线”的组合：

```text
短期：家族去相关投票 -> 结构化“是否需要响应”语义门

并行：审计并精确重放已有 accepted/rejected 分支组合

主线：多假设 wake enrollment -> N 轨命令追踪 -> 可信目标轨 ASR
      -> 家族投票/文本语义门只做最后选优
```

`pro模型思路.md` 中最有价值的部分是：成本敏感效用、目标锚点减干扰人锚点、三状态时序路径和按需触发。最需要修改的部分是：**当前项目约束不允许使用 Dataset A 标签训练 GBDT、选 λ、挖 hard negative 或调门限**。这些机制可以保留，但训练和冻结必须转到外部 speaker/file-disjoint 数据；A 只能在预测封存后做一次诊断。

## 一、当前已经知道什么

### 1. 文本候选池有能力，但文本裁判没有接近 oracle

| 系统 | CER | RR | 说明 |
|---|---:|---:|---|
| V5 | 0.394029 | 0.930380 | 当前正式回退 |
| Qwen3.5 十路文本裁判 | 0.456371 | 0.289030 | 大量负样本误放，也误拒不少正样本 |
| Luna 本轮文本裁判 | 0.825904 | 0.898734 | 强烈偏向拒识，正样本大量被清空 |
| 十路候选标签 oracle | 0.167262 | 1.000000 | 只说明候选池上限，不可部署 |

Luna 本轮还不是严格的“只换模型”对照：它使用的 Prompt 哈希和候选标签排序规则与 Qwen 轮次不同。因此它能证明这套 Luna 工作流很差，但不能单独证明 Luna 模型一定比 Qwen 差。

更重要的是，Qwen 和 Luna 都只看到文本。对“金明精机和东方网力布局机器人领域的消息一经公布”这类新闻陈述，文本语义本来就足够拒识，属于 Prompt/任务拆分没有做好；但如果负样本里出现“打开客厅灯”这种干扰人说出的完整命令，任何纯文本门都无从知道它不是目标人。

### 2. “同文投票”信号确实非常强

对十路候选按项目的文本归一化规则做精确同文聚类，1838 条样本中：

| 每条最高非空同文票数 | 样本数 |
|---:|---:|
| 1 | 13 |
| 2 | 152 |
| 3 | 233 |
| 4 | 211 |
| 5 | 204 |
| 6 | 267 |
| 7 | 321 |
| 8 | 229 |
| 9 | 208 |

也就是说：

- `1825/1838` 条至少有 2 个系统同文；
- `1673/1838` 条至少有 3 票同文；
- `1440/1838` 条至少有 4 票同文。

这是很强的文本压缩信号。但是，A 上的后验诊断也说明它不能单独负责拒识：

- 永远输出最高票非空文本，CER 可到约 `0.29710`，但 RR 为 `0`；
- 即使空票数不低于最高非空票时就拒识，CER 约 `0.34851`，RR 也只有约 `0.14135`。

这些数字是看过 A 标签后的方向诊断，不是新的清洁候选成绩。它们只说明一件事：**票数很适合找“大家听成了什么”，不适合判断“目标人是否应该被响应”。**

### 3. 十票不是十个独立专家

部分输出高度相关：

- FireRed raw 与 V32-v1 同文约 `87.2%`；
- FireRed raw 与 V41g 同文约 `77.0%`；
- 多个 V32 checkpoint 使用相同的分离/ASR体系；
- separated FireRed 与 raw FireRed 共享同一个 ASR 家族；
- V5 与 SenseVoice 也不是完全独立来源。

因此简单计数会把一个模型家族的共同错误放大成多数意见。后续必须同时报告：

```text
raw_vote_count       原始十路同文票数
family_vote_count    每个模型家族最多计一票
source_diversity     支持该文本的独立家族数
empty_family_votes   输出空的独立家族数
```

### 4. 分离有互补，但不能全量替代原音频

已有结果非常一致：

- FireRed 原音频在全部正样本 raw CER 约为 `0.30351`，说明识别器本身有潜力；
- 在相同 V5 拒识正样本上，分离轨 FireRed 比原音频 FireRed多 58 个错误字符；
- 分离轨仍有 92 条比原音频改善，说明它是有价值的条件候选；
- 无门地使用分离轨会让 RR 崩溃；
- 双音色 embedding 在一批块上会一起选错，继续堆第三个静态声纹模型未必解决问题；
- 高纯度局部选轨曾达到接近 0.99 的身份精度，但目标覆盖不足，说明真正的困难是“高纯度和高覆盖同时成立”。

所以分离应是候选生成器，不是永久前处理；原音频必须保留。

## 二、方向 A：把 Prompt 改成“系统是否有明确事情要做”

### 核心想法

不要直接问模型“这是正样本还是负样本”，也不要只问“像不像智能家居命令”。先要求它做一个非常具体的中间判断：

> 听到这句话后，助手是否有一个由原句明确提出、可以直接执行或回答的任务？如果有，任务是什么；如果没有，就拒识。

这里不需要让模型输出长篇思维过程。建议用结构化中间字段把任务拆开：

```json
{
  "speech_act": "statement",
  "response_obligation": "none",
  "grounded_request": "",
  "decision": "reject"
}
```

对明确命令：

```json
{
  "speech_act": "device_command",
  "response_obligation": "execute",
  "grounded_request": "打开客厅灯",
  "decision": "accept"
}
```

对完整问题：

```json
{
  "speech_act": "question",
  "response_obligation": "answer",
  "grounded_request": "查询今天是否下雨",
  "decision": "accept"
}
```

对你给出的例子：

```text
金明精机和东方网力布局机器人领域的消息一经公布
```

期望结果应是：

```json
{
  "speech_act": "news_or_background_statement",
  "response_obligation": "none",
  "grounded_request": "",
  "decision": "reject"
}
```

### 为什么它可能比现有 Prompt 好

现有 Prompt 把三个难题混在一起：判断是否是目标人、判断是否需要响应、从十个候选中选字最对的一条。小模型很容易抓住“句子通顺”“包含设备或动作词”等表面特征。

新 Prompt 把任务缩成一个语用问题：原句有没有明确向助手提出义务。新闻陈述即使语法完整、内容通顺，也没有要求助手执行或回答任何事情。

### 它解决不了什么

- 干扰人说“打开空调”时，文本层仍会接受；
- ASR 把问题识别成陈述时可能误拒；
- “有点热”“太暗了”等隐含意图需要定义是否属于可执行愿望；
- 中文 ASR 通常没有问号，不能只靠标点判断问题；
- 模型可能擅自给陈述配一个“可以回答的内容”，因此必须要求请求由原句明确提出，禁止推断话题需求。

### 建议的最小对照

在外部文本集上先冻结两套 Prompt：

| 对照 | 输入 | 输出 |
|---|---|---|
| A0 | 现有 V42b 语义规则 | accept/reject |
| A1 | `speech_act -> response_obligation -> decision` | 结构化 JSON |

外部文本集至少覆盖命令、愿望、媒体控制、完整问题、新闻、广告、节目对白、普通陈述、残句、孤立名词和干扰人完整命令。A1 必须同时看“该保留的用户意图召回”和“显著背景内容拒绝率”，不能只展示几个成功例子。

第一版禁止 `correct` 自由改写，只做 `accept/reject`，避免把语义门变成生成器。

## 三、方向 B：家族去相关投票，再做语义门

### 推荐流程

```text
十路文本
  -> 归一化、去控制 token、去明显重复
  -> 精确同文聚类
  -> 按模型家族计票，每个家族对同一文本最多一票
  -> 选出 top-1，保留 top-2 和票差作为灰区证据
  -> Qwen 只判断 top-1 是否让助手有明确事情要做
  -> 有效则原样输出 top-1，无效则拒识
```

第一轮只给 Qwen 一个代表文本和统计摘要：

```json
{
  "text": "关闭卧室灯",
  "family_votes": 3,
  "raw_votes": 7,
  "independent_families": 3
}
```

不要给模型真实来源名，也不要告诉它 V5、FireRed 或 V32 谁更可靠。

### 为什么先压成一个文本有好处

- 把十候选选择题变成二分类，任务明显更简单；
- 避免模型因为候选冲突而过度拒识；
- 避免模型被少数异常长文本或流畅背景文本吸引；
- 推理输入更短，Qwen3.5-2B 在 L20 上更省时；
- 可以把投票本身作为不依赖 LLM 的基线。

### 为什么必须做家族去相关

V32 的多个 checkpoint、FireRed raw、分离轨 FireRed、V41g 的输出并不独立。如果 7 票里有 5 票来自同一个 FireRed/TSE 系谱，那么它更接近“同一个判断重复了五次”，不是五个独立专家共同确认。

建议预先冻结模型家族，不根据 A 结果调整：

```text
SenseVoice family   : V5、SenseVoice raw/相关后处理
FireRed raw family  : FireRed raw、直接复用 FireRed 文本的门控输出
TSE/track family    : V32 系列、separated FireRed（内部再去重）
Paraformer family   : Paraformer
```

具体归类要依据各产物的真实数据流审计，而不是名字猜测。每个家族在同一文本簇最多贡献 1 票。

### 推荐比较的四个有限候选

| 候选 | 目的 |
|---|---|
| B0 | 原始十路简单同文最高票 | 观察未去相关投票 |
| B1 | 家族去相关最高票 | 隔离相关性修正价值 |
| B2 | B1 + 现有 direct 语义门 | 基准 Prompt |
| B3 | B1 + “该做什么/该回答什么”结构化语义门 | 主候选 |

如果 B3 拒绝 top-1，第一轮直接输出空，不自动救援 top-2。自动检查 top-2 会重新扩大误放面。只有后续声学层确认目标人在场、且 top-1/top-2 都来自目标可信轨时，才允许让模型在两者中选择。

### 判定标准

- B1 相对 B0 是否减少家族重复造成的错误多数；
- B3 是否显著减少新闻/陈述/节目误放；
- B3 是否因强拒识大量伤害短命令、愿望和无问号问题；
- 任何新增误接受至少换回 40.14 个错误字符，工程主点建议按更保守的 60 字符观察；
- Prompt、模型、温度、JSON schema、家族定义全部在外部数据冻结后，才允许一个固定候选做 A shadow；A 不用于继续选 Prompt。

## 四、方向 C：真正的 N 轨目标说话人链路

### 1. 先把“支持三轨以上”定义清楚

“代码能存三条轨”和“模型能分出三个同时说话的人”不是一回事。

建议从第一版就使用可变长轨道接口：

```python
tracks: list[TrackHypothesis]  # K 可以是 0、1、2、3、4...
```

每条轨至少保存：

```text
window_id / local_track_id / waveform / activity
separation_confidence / leakage / RMS
CAM++ embedding / ERes2NetV2 embedding
wake_phrase_coverage / ASR candidates
```

测试必须覆盖 `K=1,2,3,4`，并随机交换轨道顺序验证输出不变。配置可先预留 `max_tracks=4`，但 receipt 必须明确实际 separator 的能力。

当前 MossFormer2 仍只能在一个窗口内给出两轨。它可以处理“整句话里先后出现三个人、但任一时刻最多两人重叠”的情况：窗口级双轨分离后，通过跨窗口聚类维护多个全局说话人。它不能可靠处理同一时刻三人同时重叠。对此需要真正的三人分离模型或新的多源 separator；递归把双轨继续拆分只能作为消融，因为伪影和身份漂移会逐层累积。

### 2. 唤醒端：不是选一条轨，而是建立目标假设库

```text
原始唤醒音频
  -> overlap/diarization
  -> 多轨或多段候选
  -> 每轨检查已知唤醒词覆盖
  -> 目标候选 top-1/top-2 + 原始 whole-wake
  -> 未承载唤醒词的稳定轨形成干扰人原型
```

目标 enrollment bank 建议包括：

- `E_raw`：原始完整唤醒音频；
- `E_target_1..h`：说出唤醒词的多个目标候选；
- `E_interferer_1..q`：没有说唤醒词且轨内稳定的干扰人原型；
- 每个原型的唤醒词覆盖、轨内稳定度、泄漏和重叠质量；
- top-1/top-2 目标假设差距。

如果唤醒词泄漏到多轨、两个说话人都说了唤醒词，或分离质量不足，不要强制唯一化，保留 top-2，让命令端继续消歧。

### 3. 命令端：窗口分离后做跨窗身份追踪

每个命令窗口得到 `K_t` 条匿名轨。对每条轨计算目标减干扰人的相对分数：

```text
target_margin(t,j)
  = robust_target_similarity(E_target_*, track[t,j])
  - beta * max_similarity(E_interferer_*, track[t,j])
```

CAM++ 和 ERes2NetV2 分别计算，再保留：

- 两骨干最小 margin；
- top-k mean；
- 连续正 margin 时长；
- 两骨干一致时长；
- 最佳轨与次佳轨差；
- 轨内相邻窗口 embedding 连续性；
- overlap 区波形/embedding 一致性。

不能再逐窗口选最大值。建议先做确定性动态规划，状态推广为：

```text
OFF
UNKNOWN
TARGET_ON_LOCAL_TRACK_1
...
TARGET_ON_LOCAL_TRACK_Kt
```

转移不依赖固定的 track-0/track-1 编号，而依赖相邻窗口的音色、活动和重叠区连续性。目标短暂停顿时进入 OFF；证据不足时进入 UNKNOWN；最佳与次佳路径接近时保留两条轨迹，不强行输出。

### 4. 重建、ASR 与文本层

```text
可信 target path
  -> overlap-add/crossfade 重建完整时长目标轨
  -> 保留 raw command 作为对照
  -> V5(raw)、FireRed(raw)、FireRed(target top-1)、可选 top-2
  -> 只保留声学上能归属给目标人的候选
  -> 家族去相关投票
  -> 结构化语义门 / Qwen ID 选择
```

三条硬边界：

1. 声学层判定目标不在场时，Qwen 不得翻转；
2. 分离轨不是默认输出，raw FireRed 必须保留；
3. 第一版 Qwen 只能选候选 ID 或拒识，禁止自由改写。

### 5. 这条主线最可能失败在哪里

- wake 中干扰人也说了唤醒词，目标锚点无法唯一化；
- 三人同时重叠超出双轨 separator 容量；
- negative prototype 本身混入目标人，减分反而伤害目标；
- 高身份精度仍伴随低覆盖，CER 被大量误拒拖垮；
- 分离波形身份正确，但 ASR 伪影使文字比 raw 更差；
- N 轨、双 embedding、双 ASR 的 batch=1 成本侵蚀效率分。

因此每个模块都要允许 abstain 和回退，不能把错误一路强制传到最终文本。

## 五、对 `pro模型思路.md` 的具体评价

读取位置：`C:\Users\wfy\Downloads\pro模型思路.md\pro模型思路.md`。下面不采用它的版本顺序，只评价机制。

### 1. “V36 accepted + V31 rejected”分支拼接

**判断：值得做成最快的行级重放审计，但文中的粗估分数不能直接使用。**

理由：

- V36 只改 V5 已接受分支，历史 A 上少了 165 个错误字符，RR 不变；
- V31 只处理 V5 rejected 分支，机制上确实近似正交；
- 因此逐条拼接是很自然的低成本候选。

但有三个问题：

1. V36 历史 A 文本继承过 A 派生词典，清洁 B runner 不打包该词典，历史成绩不能直接当清洁脚本成绩；
2. V31a/b/c 报告的是重复嵌套 CV 平均和多数投票诊断，不等于一个已经冻结、可部署的单模型预测；
3. 汇总 CER 相加默认两条分支的基线、行顺序和改变集合完全对齐，必须用逐条 sealed prediction 重新算，不能用四舍五入结果推导。

建议只保留两个可解释候选：

- clean V36 accepted + 可部署 V31b conservative rejected；
- clean V36 accepted + 当前 V5 empty rejected，作为 accepted 分支对照。

V31a/V31c 的误放成本证据较差，不建议作为主点。若无法形成一个确定性的 clean runner，则这条只保留为历史后验组合，不包装成 B 候选。

### 2. 成本敏感 utility router

**判断：目标函数非常正确，是 pro 文档里最值得保留的建模思想之一；但当前不能按文档建议在 A 上训练。**

它不再问“是不是目标人在场”，而是直接问“输出哪个候选能否带来正的竞赛效用”：

```text
正样本收益 = 空输出错误 - 候选输出错误
负样本非空 = 固定大额惩罚
```

这比普通 presence 分类更贴近 CER/RR 联合目标，也能自然比较 `empty / FireRed(raw) / FireRed(track) / SenseVoice pre-mask`。

当前硬约束是：Dataset A 标签不得用于训练、阈值搜索、hard-negative mining、模型选择循环或伪标签。因此以下提议目前不允许进入竞赛干净候选：

- 用 A 训练 GBDT；
- 用 A OOF 选择 `lambda=40/60/80`；
- oversample V41g 在 A 上的 92 个新增误放；
- 用 A OOF 选择特征、树深、阈值或最终 Profile。

合规改写是：

- 在外部 speaker/file-disjoint、多说话人中文混合数据上定义 utility；
- 在 external dev 用 group OOF 冻结 GBDT、lambda 和 threshold；
- untouched external test 只评估一次；
- 通过后封存固定模型，再做一次 A shadow；
- A 的 92 个误放只用于归因和设计下一批外部 hard-negative 条件，不直接成为训练样本。

模型选择方面，小型 GBDT、深度 3-5、强正则、低维手工特征的思路是合理的，明显比直接塞 2048 维 Qwen hidden state 更适合当前样本量。

### 3. “目标锚点减干扰人锚点”

**判断：高优先级，和你的多轨想法完全一致。**

绝对相似度容易被强干扰人、录音条件和分离泄漏影响。相对 margin 能利用同一条 wake 中的局部负对照：

```text
sim(command_track, target_anchor)
- beta * sim(command_track, interferer_anchor)
```

但干扰人锚点必须有质量权重。若“另一条 wake 轨”也混有目标人，不能把它当强负原型。建议在外部数据只比较少量冻结 beta，并同时保留不减负原型的基线。

### 4. 三状态 Viterbi

**判断：适合作为第一版 tracker 基线，但需要推广到可变 K。**

双轨时的 `OFF / TARGET_TRACK_0 / TARGET_TRACK_1` 很清楚；三轨以上应推广为 `OFF / UNKNOWN / TARGET_TRACK_j`。它比直接训练序列网络便宜、可解释，也容易检查 track switch 和单窗尖峰。

Viterbi 不直接决定最终接受，只输出路径总分、最长连续段、OFF/UNKNOWN 比例、switch 数和 top-1/top-2 path margin，交给外部冻结的 presence/utility gate。

### 5. 便宜模块先筛、昂贵模块后触发

**判断：方向正确，但要在质量链固定后做逐条等价优化。**

建议顺序：

```text
cheap V5 / overlap / speaker evidence
  -> 清洁且高置信：直接走简单路径
  -> 文本同文：不调用 Qwen
  -> 明确拒识：不运行 track FireRed
  -> 身份或文本灰区：才运行 N 轨、第二 ASR、Qwen
```

先验证质量，再在相同输出上减少调用率。否则同时改质量和效率，出问题时无法归因。

## 六、统一后的完整架构

```text
唤醒音频 + 已知唤醒词
  -> overlap/diarization + 可变 K 轨接口
  -> wake phrase coverage
  -> target top-1/top-2 enrollment bank
  -> 可信 interferer prototypes
                         |
                         v
命令音频
  -> cheap overlap/presence probe
  -> 灰区按窗口分离为 K_t 轨
  -> 每窗每轨双骨干 embedding
  -> target-minus-interferer margin
  -> OFF/UNKNOWN/TARGET_j 时序追踪
  -> target absent：声学硬拒识
  -> target present：重建 top-1/top-2 目标轨
                         |
                         v
V5(raw) / FireRed(raw) / FireRed(target tracks)
  -> 文本守卫
  -> 按真实数据流划分模型家族
  -> 同文聚类 + family-balanced vote
  -> 单一高置信代表：结构化“是否需要响应”语义门
  -> 多个目标可信候选冲突：Qwen 只选 ID 或 abstain
  -> 任一异常：回退该条 V5；全局失败：原子回退 V5
```

## 七、建议的实验卡，不按版本号

### 实验卡 T1：结构化语义门

- 输入：单一候选文本；
- 对照：现有 direct gate vs `speech_act/response_obligation/decision`；
- 数据：外部命令、问题、新闻、对白、陈述和碎片文本；
- 成功信号：显著背景拒绝增加，同时短命令和完整问题召回不下降；
- 失败信号：模型把普通陈述强行解释成可回答问题，或再次形成强拒识偏置；
- 成本：低。

### 实验卡 T2：家族去相关投票

- 输入：现有十路 sealed 候选；
- 对照：raw vote、family vote、family vote + T1；
- 先验冻结：模型家族来自真实数据流审计，不按 A 得分重分组；
- 成功信号：代表文本 CER 潜力保持，新闻/陈述误放明显下降；
- 失败信号：正确的少数候选经常被同源多数压掉；
- 成本：低。

### 实验卡 F1：clean 分支拼接

- 输入：clean V36 accepted 行级预测、可部署 V31b rejected 行级预测；
- 前置：确认无 `commands_from_dev.txt`、同一 row_id、同一 V5 mask、完整 seal；
- 成功信号：逐条精确合并后质量优于各单分支，且能形成唯一在线 runner；
- 失败信号：只有 CV 多数诊断而没有可部署单模型，或 clean runner 无法复现 accepted 收益；
- 成本：低到中。

### 实验卡 A1：N 轨工程容量

- 输入：无标签合成 K=1/2/3/4 轨对象；
- 目标：可变长数据结构、轨交换不变、断点恢复、全长重建；
- 成功信号：任意轨排列输出身份关系一致；
- 注意：它只证明工程容量，不证明三人分离质量；
- 成本：中。

### 实验卡 A2：wake target / interferer bank

- 输入：外部 speaker-disjoint 污染 wake；
- 对照：whole-wake、唯一 wake 轨、top-2 target bank、target-minus-interferer；
- 成功信号：污染 wake 下目标覆盖提高，wrong-enrollment 与 target-absent 安全门不下降；
- 失败信号：负原型被污染后反向压制目标；
- 成本：中到高。

### 实验卡 A3：可变 K 时序 tracker

- 输入：窗口级匿名轨和双骨干 embedding；
- 对照：逐窗 argmax、双轨三状态 DP、可变 K 的 OFF/UNKNOWN/TARGET_j DP；
- 成功信号：身份 precision、目标 speech recall、track-switch、row presence 同时通过；
- 失败信号：再次出现约 0.99 纯度但覆盖不足；
- 成本：高。

### 实验卡 A4：目标轨重建与 ASR

- 输入：raw command、tracker top-1/top-2；
- 对照：FireRed(raw)、FireRed(track)、固定声学 waveform selector；
- 成功信号：复杂 target-present CER 降低，raw 路径不被分离伪影伤害；
- 失败信号：身份正确但 track ASR 仍系统性差于 raw；
- 成本：高。

### 实验卡 U1：外部成本敏感 utility router

- 动作：empty、FireRed raw、FireRed target track、可选 pre-mask SenseVoice；
- 特征：低维声学 margin、轨迹、候选一致性、ASR 自身特征；
- 模型：强正则小型 GBDT；
- 训练：仅 external dev，speaker/file-disjoint；
- 测试：untouched external test；
- 成功信号：在严格误放预算下，每个新增误放换回足够字符；
- 失败信号：外部到 A 再次出现高分负样本尾部；
- 成本：中。

## 八、优先级建议

### 第一优先：最快得到信息

1. 审计十路来源家族并冻结 family map；
2. 做 T1 结构化语义门；
3. 做 T2 的 B0-B3 有限对照；
4. 同时审计 F1 是否真的存在可部署、清洁、逐条对齐的分支产物。

这一步不需要重新跑大型音频模型，最适合先回答：Qwen 的失败有多少来自任务太复杂、多少来自文本本身没有身份信息。

### 第二优先：最可能真正提高隐藏 B

1. A1 可变 K 轨工程基座；
2. A2 target/interferer enrollment bank；
3. A3 OFF/UNKNOWN/TARGET_j tracker；
4. A4 raw/track waveform selector。

这是最有可能修复目标说话人错归属的路线，但工程量和外部数据要求最高。

### 第三优先：在声学证据上做效用路由

只有 A2/A3 产生稳定信号后，才训练 U1。不要用 GBDT 替代尚未获得的身份信息，也不要让文本 LLM 决定 target presence。

### 最后再做效率

质量链固定后，再把 separator、第二 embedding、track FireRed 和 Qwen 变成灰区触发。最终必须在 L20 46GB、batch size 1 测 RTF、P50/P95、峰值 VRAM 和 RSS。

## 九、研究想法评价

### 第一印象

- 类型：面向复杂场景目标说话人 ASR 的新系统设定与组合方法；
- 一句话故事：先用多轨声学证据确认“谁在说”，再用去相关共识和语用语义确认“说了什么、是否需要响应”。

### 两个主要风险

| 风险 | 严重度 | 处理办法 |
|---|---|---|
| 把文本 actionability 当成 target identity | MAJOR | 声学 REJECT 不允许 LLM 翻转；文本门只拦显著背景内容 |
| 用双轨 separator 声称支持三人同时重叠 | MAJOR | 可变 K 工程接口与真正 K-speaker 后端能力分开报告；三人同时重叠单独验收 |

### 五个维度

| 维度 | 评分 | 依据 |
|---|---:|---|
| Higher | 9/10 | 十路 oracle 很高，FireRed raw 与分离轨存在明确互补；多轨身份证据直接瞄准主错误来源。机制强，但尚未被完整在线实验确认 |
| Faster | 6/10 | 投票压缩和按需触发有清晰省时机制；N 轨、双 embedding、双 ASR 本身很贵，需后续等价优化 |
| Stronger | 8/10 | OFF/UNKNOWN、top-2 假设、target-minus-interferer 和跨窗追踪都针对污染 wake、重叠和轨交换；仍需外部多说话人泛化验证 |
| Cheaper | 7/10 | 文本投票、Prompt 和小 GBDT 可复用既有缓存；真正 N 轨外部数据和分离推理成本不低 |
| Broader | 7/10 | 可变 K、候选家族和声学/文本职责解耦可以推广到其他唤醒式语音助手场景；当前仍围绕单一赛题验证 |

### 结论

**Accept with Revisions，值得推进，但必须按“文本快速对照 + 声学主线”拆开验证。**

它不是“再换一个 Prompt 就能接近 oracle”的故事。真正可能形成突破的是：

```text
目标/干扰人相对音色证据
+ 可变 K 的跨窗身份轨迹
+ raw/track 多候选
+ 家族去相关文本共识
+ 只负责语用有效性的轻量 LLM
```

## 十、审阅时需要你拍板的四件事

1. 文本层第一轮是否固定为“top-1 family vote + 结构化是否需要响应”，不允许 correct 和 top-2 救援？
2. 多轨工程是否按 `max_tracks=4` 准备，同时诚实把 MossFormer2 标成每窗最多双轨？
3. `pro模型思路.md` 的 utility router 是否接受“外部训练、A 只评估”的合规改写？
4. clean 分支拼接若无法复现 V36 的历史词典收益，是否直接放弃该收益而不重新引入 A 派生词典？

## 证据边界

- 本文使用的 CER/RR 均来自已有冻结报告或明确标注的后验方向诊断；
- 同文票数统计不等于新候选结果；
- Prompt、投票、N 轨和 utility router 目前都不是完成实验；
- Dataset A 的既有错误只能帮助提出下一版外部协议，不能进入当前在线特征或训练；
- Dataset B 和脚本核查仍是最终泛化依据；
- 正式 V5、`src/infer.py`、`run_final.ps1` 和提交产物均未因本文修改。
