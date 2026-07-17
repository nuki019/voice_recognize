# XH-202615 FAQ 对齐的项目深度总结与下一步实施计划

更新时间：2026-07-17

本文档以主办方最新 FAQ 为最高优先级事实源，并结合当前仓库的默认链路、Full A 指标、locked stress、错误审计、V22e 性能结果和提交工程状态，重新判断项目完成度与后续研发优先级。

本文档只给出工程决策与实施计划，不把 A 集结果宣称为官方 B 集结果，也不把任何 research-only 模块自动升级为默认提交方案。

## 1. 执行结论

当前项目应重新定性为：

```text
提交工程：已基本就绪
当前可运行基线：v5_post_block + V12/V13/V14 + V16 safe cache
隐藏 B 泛化证据：仍不充分
FAQ 合规与防泄漏：需要新增专项门禁
下一阶段主线：质量优先，batch=1 性能其次
```

最新 FAQ 对现有路线带来两项关键纠偏：

1. **官方 RTF 按 batch=1 测量。** V22e 在 Full A 合并口径下曾有 `8.96%` 节省，但 locked stress 仅节省 `2.20%`，而且现有跨样本 batch-prefetch 收益不能直接等价为官方 batch=1 收益。因此 V22e 不再是近期默认化主线，只保留为工程研究。
2. **A 是测试集，不应被完整训练或记忆。** 当前 `run_final.ps1` 默认 `UseLexicon=true`，会加载 `configs/commands_from_dev.txt`；V4 校准器也基于 A 集 error CSV 做了 5 折 OOF 和最终配置固化。它们不在推理时直接读取标签，但仍存在明显的 A 标签依赖和隐藏 B 过拟合风险。必须补一个不依赖 A 标签词典、保留冻结 holdout 的 competition-clean 基线。

因此，下一步不应继续平均投入 V9、V11、V15、V18-V22，而应按以下顺序推进：

```text
P0  FAQ 合规与无泄漏盲测基座
P1  无 A 标签依赖的清洁基线与冻结评估协议
P2  外部数据增广 + 目标说话人帧级证据
P3  强 ASR 影子验证 / 灰区重识别
P4  官方 batch=1 条件下的性能优化
P5  模型锁定与离线提交封板
```

## 2. FAQ 事实与工程含义

### 2.1 统一输入与唯一预测目标

每条测试样本的有效输入是：

```text
id
唤醒音频
唤醒文本
识别音频
```

唯一标签和最终预测目标是：

```text
识别文本
```

因此正确的系统接口应表达为：

```text
content = F(唤醒音频, 唤醒文本, 识别音频; model)
submission_id = 原输入 id 原样透传
```

其中 `id` 只用于结果对应，不得作为模型特征；唤醒音频和唤醒文本不需要输出，也不能拼入最终识别文本。

### 2.2 唤醒信息的使用必须全样本一致

主办方明确要求：对于所有样本，推理脚本输入处理必须一致。工程上只允许比较两种完整系统：

```text
方案 A：所有样本都使用唤醒音频/唤醒文本
方案 B：所有样本都不使用唤醒信息
```

禁止以下行为：

- 根据 A 集 `pos/neg` 文件名决定是否使用唤醒音频。
- 根据目录名、manifest 名、路径前缀选择不同模型或阈值。
- 对已知负样本直接输出空文本。
- 对 `dir1/dir2` 做人工含义推断。

当前代码中 `Sample.split` 来自 JSONL 文件名，现有只读审计只看到它进入本地统计和错误 CSV，未看到直接进入推理决策；但这仍需要通过目录重命名与混合清单不变性测试正式证明。

### 2.3 B 集不会提供 pos/neg 先验

B 集结构与 A 一致，但可能使用 `dir1/dir2` 等名称，并把正负样本混在一起。模型必须在不知道样本类别的前提下完成以下联合任务：

1. 判断识别音频中是否存在应输出的目标内容。
2. 若应输出，完成识别文本转写。
3. 若应拒识，输出空字符串。

这意味着当前系统不能被理解为简单的“pos 跑 ASR、neg 输出空”，也不能把拒识标签严格等同为“同说话人/异说话人”。主办方明确说明人工标注可能有约 `3%~5%` 误差，个别 neg 听感上可能与唤醒人相似。

### 2.4 CER 与 RR 的实际代价

- 正样本只计算 CER。
- 正样本被拒识时 CER 等于 `1`，即整句删除错误。
- 负样本只计算 RR。
- 负样本输出任何非空文本都会降低 RR。
- 网站质量排序形式为 `w1 * (1-CER) + w2 * RR`。
- 最终客观权重为 CER 40%、RR 40%、推理时间 10%、内存 10%。

因此，拒识器必须把正样本误拒和负样本误接受视为两个对称但业务代价不同的错误，不能只追求 RR，也不能通过全量放宽接受阈值降低 CER。

### 2.5 自然 query 与新唤醒词

主办方确认：

- B 集可能出现 A 中没有的唤醒词，但会提供对应唤醒文本。
- 正样本不只包含设备控制命令，也包含天气、时间、温度、健康、生活查询等自然 query。

这对现有方案有直接影响：

- 不能把闭集命令词典当作最终答案空间。
- 不能因为文本长、像问句或不属于设备控制槽位就自动拒识。
- V5 的 `text_len>=11 AND segment_mean_score<=0.28` 必须在长 query、问句和未见意图切片上单独验证。
- `commands_from_dev.txt` 只能保留为本地 A 对照，不应继续作为 competition-clean 默认依赖。

### 2.6 数据与预训练模型边界

主办方允许：

- 使用外部训练数据。
- 使用数据增广。
- 使用预训练模型。

但明确不建议：

- 把 A 集音频或标签训练进模型。
- 在完整 A 上微调后再用完整 A 证明收益。
- 用 A 的 pos/neg 路径或类别作为输入先验。

推荐协议是：

```text
模型训练：外部数据
阈值/校准：A-dev 或外部开发集
最终内部选择：冻结 A-holdout + 独立外部 stress
官方结论：只以 B 集为准
```

### 2.7 batch 与性能口径

主办方允许高 batch 推理，但官方测 RTF 时会使用 `batch=1`。因此：

- 跨样本 batch 吞吐提升不能作为官方 RTF 的主要证据。
- V22e Full A 合并加速只能证明工程方向有价值，不能直接折算为比赛效率分。
- 后续性能优化必须以“外层 batch=1、单条样本完整端到端”为主口径。
- 仍可批量处理单条样本内部的多个 segment/window，因为这属于 batch=1 样本内优化。

### 2.8 离线与提交约束

- 推理环境不应依赖公网。
- 模型权重、依赖和配置必须本地化。
- B 集输出 id 必须与输入 id 完全一致。
- A 集自测/展示 JSON 可以包含本地 `label/cer/avg_cer/avg_rr/duration`；B 集最终提交与脚本核查必须使用严格无标签输出，不能混用两种 schema。
- 初赛结束会锁定模型，必须在锁定前完成模型、配置、依赖和推理脚本封板。

## 3. 当前项目完成情况

### 3.1 已完成且有价值的能力

| 能力 | 当前状态 | 评价 |
| --- | --- | --- |
| SenseVoice + FSMN-VAD | 已完成 | 稳定 ASR 主干 |
| CAM++ full/segment speaker evidence | 已完成 | 能利用唤醒音频做目标人证据 |
| V4 校准型决策 | 已完成 | A 集 OOF 和在线闭环完整 |
| V5 post-ASR block | 已完成 | Full A RR 和 locked stress 明显优于 V2/V4.2 |
| V12/V13/V14 文本后处理 | 已完成 | 低风险 CER 收益，不改变拒识决策 |
| V16 deterministic cache | 已完成 | 输出等价，端到端收益有限 |
| 错误 CSV、共错样本、试听队列 | 已完成 | 已具备逐条归因基础 |
| Full A / locked stress | 已完成 | 有本地压力验证，但不能替代 B |
| strict validation / package manifest | 已完成 | 提交工程较成熟 |
| V22e batch-prefetch | 已完成 research 验证 | 质量等价，官方 batch=1 价值不足 |

当前默认完整 A 集记录为：

| 配置 | CER | RR | 说明 |
| --- | ---: | ---: | --- |
| ASR-only | `0.372056` | - | 正样本转写参考 |
| V2 safe | `0.402019` | `0.898734` | 安全回退 |
| V4.2 | `0.389403` | `0.898734` | A-like CER 候选 |
| 原 V5 | `0.396131` | `0.930380` | RR 提升明显 |
| V23 前 V5 + V12/V13/V14 | `0.394029` | `0.930380` | V23 前历史默认口径 |
| V23 deterministic local reference | `0.392767` | `0.928270` | profile/阈值不变；逐 ASR RNG 重置 |

locked stress 中，V5 记录约为 CER `0.741628`、RR `0.874444`，优于 V2/V4.2。但这些 stress 音频仍由 A 源音频和本地合成规则构造，只能作为风险代理。

### 3.2 当前默认方案的真实定位

当前系统本质仍是：

```text
ASR + 说话人相似度证据 + 校准拒识 + 长文本低 segment 后置拦截
```

它已经是一个可运行、可回退、可审计的工程系统，但还不是：

- 真正的 enrollment-conditioned 目标说话人提取系统。
- 对未知唤醒词和开放 query 充分验证的系统。
- 不依赖 A 标签衍生资源的 competition-clean 系统。
- 在官方 batch=1 RTF 口径下完成性能优化的系统。

### 3.3 当前主要失败结构

现有错误汇总中：

- 去重失败样本约 `699` 条。
- 正样本失败约 `651` 条，负样本失败约 `48` 条。
- `all_profiles_fail` 约 `644` 条。
- `asr_text_robustness_review` 约 `339` 条。
- `decision_rescue_risk_review` 约 `284` 条。

这说明主要瓶颈不是再调一个 speaker threshold，而是两类问题同时存在：

1. 目标内容被拒识或被干扰人覆盖。
2. 已接受音频的 ASR 文本本身错误严重。

### 3.4 V22e 的最终判断

V22e 已证明 Full A 和 locked stress 上逐条输出一致，但：

| 范围 | 合并耗时节省 | 结论 |
| --- | ---: | --- |
| Full A | `8.96%` | 有收益信号 |
| locked stress strict | `2.20%` | 未过 `>=5%` 门槛 |

同时资源指标混合：Torch allocated 略降，但 reserved、RSS max、`nvidia-smi` used 并非稳定下降。结合官方 batch=1 RTF 口径，V22e 继续保持 research-only 是正确结论。

## 4. 必须纠正的现有假设

### 4.1 默认 dev 词典不能继续作为清洁提交依据

当前 `run_final.ps1` 默认：

```text
UseLexicon = true
command_lexicon_file = configs/commands_from_dev.txt
lexicon_apply_stage = after_decision
```

它只修改已经接受的文本，不直接控制接受/拒识，因此风险低于“词典匹配后放行”；但词典内容明显来自 A 标签，仍会记忆 A 的 query 和表达方式。新 FAQ 下应做以下处理：

1. 当前结果保留为 `A-local-reference`，不删除。
2. 新建 `competition-clean` profile，默认禁用完整 dev 词典。
3. V12/V13 这类通用数字和格式规范化可保留。
4. V14 领域实体修正必须逐条审计来源；来自公开产品词表或通用规则的可保留，直接从 A 标签归纳的必须移除或仅作 ablation。
5. 最终候选必须同时报告 clean 与 local-reference 两套指标。

### 4.2 V4/V5 的 A 校准不能替代冻结 holdout

V4 使用 5 折 OOF 是科学的开发评估，但最终配置仍基于完整 A 的 error CSV 和统计量固化。新 FAQ 下必须补充：

- A-dev：允许用于阈值和校准。
- A-holdout：在版本开始前冻结，不参与调参。
- 外部 stress：用于低 SNR、重叠、广播和相似音色风险。
- 每个版本只允许在 A-holdout 上做一次正式晋级评估，失败后不得继续针对同一 holdout 调参。

### 4.3 V5 长文本规则需要开放 query 专项验证

V5 的收益是真实的，但它依赖：

```text
text_len >= 11 AND segment_mean_score <= 0.28
```

主办方确认测试中包含较多问题类和其他自然 query，因此需要新增：

- 长 query 正样本切片。
- 问句/生活查询切片。
- 未见领域和未见唤醒词切片。
- 长文本但目标说话人证据较弱的高风险切片。

若 V5 在这些切片上系统性误拒，则不能只凭 A 总体 RR 和 synthetic stress 把它锁成最终唯一候选。

### 4.4 RR=1 不是合理优化目标

主办方已提示 A 的 neg 可能含坏数据，人工标注误差约 `3%~5%`。因此：

- 不追求把 A RR 调到 `1.0`。
- 对跨模型共同误接受但听感疑似标签问题的样本，进入人工复核队列。
- 人工试听只用于评估标签可信度和失败类别，不直接写入推理规则。
- 训练轻量决策器时应采用 L2、样本权重、软标签或噪声鲁棒策略，避免硬拟合少数争议样本。

## 5. 重构后的版本计划

## V23：FAQ 合规与无泄漏盲测基座（Must-have）

### 目标

证明模型只依赖官方允许的统一输入，不依赖 A 的 pos/neg 先验、目录名、manifest 名或标签字段。

### 实现任务

1. 构造无标签混合 manifest：
   - 合并 A 的正负输入。
   - 删除 `识别文本`。
   - 随机打乱顺序。
   - 重命名为 `dir1.jsonl`、`dir2.jsonl` 或其他无语义名称。
2. 构造路径重命名副本：
   - 保持音频内容和 id 不变。
   - 改变 `pos/neg` 目录前缀。
3. 对原始与盲测 manifest 做逐 id 输出比较。
4. 静态审计推理决策路径：
   - `sample.split` 只能用于本地日志。
   - `id` 只能用于输出关联。
   - `label` 不得进入模型、阈值、文本后处理或 fallback。
5. 明确唤醒信息使用模式：
   - `wake_all`：所有样本统一使用唤醒音频/文本。
   - `wake_none`：所有样本统一忽略唤醒信息。
   - 禁止逐样本切换。
6. 区分两种输出 schema：
   - A 本地评估：允许本地指标字段。
   - B strict-final：仅官方要求字段，id 原样透传。
7. 增加断网运行检查和本地权重清单。

### 验收门禁

| 项目 | 通过标准 |
| --- | --- |
| 目录/manifest 重命名 | 每个 id 的输出完全一致 |
| 顺序打乱 | 每个 id 的输出完全一致 |
| pos/neg 混合 | 不发生策略切换 |
| 输入 id | 输出 id 与输入逐条完全一致 |
| 标签字段 | strict-final 中为 0 |
| 唤醒输入 | 所有样本处理路径一致 |
| 断网 | 能完整启动、加载权重并输出结果 |
| batch=1 | 能完成端到端推理与 runtime report |

### 产物建议

```text
docs/v23_faq_compliance_and_blind_input_audit.md
outputs/v23_blind_manifest.jsonl
outputs/v23_path_invariance_report.json
outputs/v23_id_schema_report.json
```

### 实施结果（2026-07-17）

V23 已完成，结果见 `docs/v23_faq_compliance_and_blind_input_audit.md`。

- 1838 条 original vs dir1 blind 按 id 比较，content mismatch = `0`。
- dir1/dir2 均去标签、混合两类来源、随机排序，路径不含 pos/neg 语义。
- 16 条 id 变异 probe 内容 mismatch = `0`，输出 id 原样透传。
- `sample.split`、`sample.label`、提交 id 已从默认决策路径隔离；生产 FunASR 不接收完整 Sample 元数据。
- 1838/1838 样本统一使用 wake_all；B strict-final 禁用字段为 `0`。
- SenseVoice、FSMN-VAD、CAM++ 本地权重齐全，显式离线实跑通过。
- blind batch=1 端到端 RTF = `0.120535`，进程树 RSS max = `4449.805 MB`。
- 未调整 CER/RR 阈值，未修改默认模型权重或 profile；仅增加确定性和元数据隔离。
- V24 尚未开始。

## V24：Competition-Clean 基线与冻结评估协议（Must-have）

### 目标

去除完整 A 标签词典依赖，建立能真实估计 B 泛化能力的基线。

### 候选矩阵

| 候选 | 唤醒输入 | A 标签词典 | 拒识策略 | 用途 |
| --- | --- | --- | --- | --- |
| ASR-only clean | 不使用 | 无 | 无 | CER 下界参考 |
| V4.2 clean | 全样本使用 | 无 | calibrated rescue | 平衡参考 |
| V5 clean | 全样本使用 | 无 | V5 post-block | RR/stress 候选 |
| Current local reference | 全样本使用 | 有 | 当前完整链路 | 仅量化 A 词典收益 |

### 数据划分

推荐在版本开始前固化：

```text
A-dev       70%：阈值、校准和消融
A-holdout   30%：冻结，只做晋级判断
External stress：独立说话人、噪声和文本分布
```

划分必须尽量按以下 group 隔离，而不是简单随机行切分：

- 唤醒音频或目标说话人来源。
- 原始 command 音频来源。
- 合成 stress 的源音频和干扰音频。
- 唤醒词文本类别。

### 专项切片

- 长 query。
- 问句和生活查询。
- 新唤醒词/未见唤醒文本。
- 低 SNR。
- 25%/50%/75%/100% 重叠。
- speech interference。
- 广播、独白、媒体声 hard negative。
- 疑似标注争议样本。

### 验收门禁

1. competition-clean profile 不加载 `commands_from_dev.txt`。
2. A-holdout 在首次评估前冻结并记录 SHA256。
3. clean 与 local-reference 的差值必须单独报告，不混为一个“默认指标”。
4. V5 必须证明在长 query/问句切片上不存在系统性 CER 退化。
5. 所有比较使用 paired bootstrap 1000 次；RR 使用 McNemar。
6. 未通过 holdout 的候选不得继续针对同一 holdout 调参。

## V25：外部数据增广与目标说话人帧级证据（质量主线，Should-have）

### 为什么这是最高质量潜力方向

现有系统已经证明：

- 只调 CAM++ 阈值会在 CER/RR 之间来回交换。
- V9 语义拦截会误伤合法正样本。
- V11 通用声学融合 OOF 未超过 V5/V14。
- 通用降噪和 soft gate 不能稳定解决目标说话人身份。

真正缺少的信息是：

```text
识别音频的每个时间片中，目标说话人存在的概率是多少？
```

### 外部训练数据构造

只使用许可允许的外部语音、说话人和噪声数据，不使用 A 音频训练。至少构造：

1. 正样本：enrollment 说话人在 command 中说出目标 query。
2. 负样本：只有非 enrollment 说话人说话，即使内容像合法命令也应拒识。
3. 正样本重叠：目标 query 与更响的干扰人声重叠。
4. 相似音色：同性别、相近音高和相近说话风格。
5. 媒体 hard negative：广播、电视、短视频、独白。
6. 自然 query：天气、时间、健康、生活问题，不局限设备控制。
7. 唤醒坏样本：低音量、噪声、截断或唤醒词不完整，用于 enrollment 质量鲁棒性。

### 模型方向

优先顺序：

1. CAM++/ERes2Net 滑窗 target posterior。
2. 帧级 target mask + continuity/overlap 特征。
3. 轻量 L2 logistic / Ridge router，避免小样本 GBDT 过拟合。
4. 若帧级证据稳定，再进入 enrollment-conditioned TSE。

唤醒文本可以用于一个统一的 enrollment 质量特征：对所有样本用轻量 ASR 检查唤醒音频与已知唤醒文本的一致性。如果唤醒音频疑似 badcase，只能降低 speaker 证据置信度，不能根据 A 的正负标签选择性切换。

### 晋级门禁

候选相对 V24 clean baseline 至少满足一种：

```text
CER 绝对下降 >= 0.005，且 RR 下降不超过 0.002
或
RR 绝对上升 >= 0.010，且 CER 上升不超过 0.003
```

并同时满足：

- A-holdout 与 external stress 方向一致。
- speech interference / overlap 切片有明确收益。
- bootstrap 或 McNemar `p < 0.05`。
- 争议标签样本不主导整体收益。
- batch=1 RTF 增幅在质量研究阶段不超过 `20%`。

## V26：强 ASR 影子验证与灰区重识别（Should-have）

### 定位

MiMo-V2.5-ASR、Qwen 系列 ASR 或其他强模型不直接替换 SenseVoice，而是承担两种角色：

1. 外部数据的 teacher/pseudo-label 生成器。
2. 只对高价值灰区触发的 shadow ASR。

### 灰区触发前提

必须先有可靠目标说话人证据，再考虑强 ASR：

```text
target posterior 不确定
或
SenseVoice 文本与目标 mask 不一致
或
V5 将拒识但目标说话人连续性较高
```

禁止仅因为文本像命令就触发 rescue。

### 输出策略

- 强 ASR 只提供候选文本或一致性特征。
- 目标说话人证据不足时，即使强 ASR 转写很流畅也不能放行。
- 不使用完整命令词典做最近邻替换。
- 自然 query 必须保留开放文本能力。

### 门禁

| 项目 | 标准 |
| --- | --- |
| 触发率 | 目标 `<=5%`，硬上限 `<=10%` |
| CER | 相对 V25 明确下降 |
| RR | 不显著退化 |
| batch=1 总 RTF | 增幅 `<=10%`，否则只作 teacher |
| 内存 | L20-46G 可稳定运行，无 OOM |
| 网络 | 权重本地化，完全离线 |

## V27：官方 batch=1 性能优化（Should-have）

### 原则

优化目标从“跨样本吞吐”改为“单样本端到端延迟”。V22e 保留为研究参考，但不作为官方 RTF 主证据。

### 优先项

1. 单条样本内一次计算并复用 wake embedding。
2. 同一条 command 的多个 segment/window 做样本内批量 embedding。
3. 避免 full speaker score 与 segment evidence 重复解码音频。
4. 模型常驻、预热、减少 Python/FunASR wrapper 调度。
5. 复用 VAD、waveform、采样率转换和音频质量结果。
6. 在逐条输出等价前提下评估 FP16、ONNX/TensorRT。
7. 使用统一 L20-like、batch=1、warm/cold 分离的 benchmark。

### 门禁

```text
逐条输出 mismatch = 0，或 CER/RR 绝对漂移 < 0.002
batch=1 端到端 RTF 下降 >= 5%
峰值显存不增加超过 10%
RSS 无不可解释增长
连续多次复跑收益方向一致
```

## V28：最终模型选择与锁定（Must-have）

### 选择原则

最终模型不能根据 B 输出临场调参，也不能只看 Full A 总分。选择顺序应为：

1. FAQ 合规门禁通过。
2. competition-clean A-holdout 指标。
3. external stress 和自然 query 切片。
4. batch=1 RTF 与资源。
5. strict-final、断网和 L20 环境可运行。

### 最终候选包

至少保留：

```text
Primary：最佳 competition-clean 候选
Fallback 1：clean V4.2 balanced
Fallback 2：clean V2 safe
```

当前 `v5_post_block` 可继续作为 reference/Primary 候选，但只有在 V23/V24 完成后才能确认是否保留其默认地位。

### 锁定前检查

- Git Commit ID 固定。
- 配置、权重、依赖 hash 固定。
- 无网络运行。
- 输入使用 `dir1/dir2` 无语义名称仍输出一致。
- 不使用 A pos/neg 先验。
- 输入 id 与输出 id 完全一致。
- strict-final 不含标签和本地评测字段。
- batch=1 runtime/resource report 完整。
- 所有模型文件在 L20-46G 可加载。

## 6. 科学实验与可复现性协议

### 6.1 每次实验必须记录

```text
Git Commit ID
实验 ID
模型与权重 hash
输入 manifest SHA256
数据来源与许可证
是否使用 A-dev
是否接触 A-holdout
是否使用 commands_from_dev.txt
唤醒信息使用模式
随机种子
batch=1 RTF
CUDA allocated/reserved
RSS
nvidia-smi memory used
CER / RR / composite quality
失败样本 CSV
```

统一写入 `experiment_matrix.csv`，不得只在 Markdown 中手工记录最终数字。

### 6.2 统计检验

- CER：paired bootstrap，至少 1000 次。
- RR：McNemar exact test。
- 置信区间：报告 95% CI。
- 只有 `p < 0.05` 且效应量达到业务门槛时才称为有效提升。
- 对标注争议样本同时报告“全量”和“争议样本敏感性分析”，但正式分数仍按原标签计算。

### 6.3 失败样本输出

每个正式候选必须输出：

- 正样本误拒列表。
- 正样本文本错误列表。
- 负样本误接受列表。
- 多模型共错列表。
- 长 query/问句失败列表。
- 未见唤醒词失败列表。
- 人工试听 Top 50/80 队列。

人工试听结论只用于归因和数据集设计，不得直接编码为针对 A 样本的规则。

## 7. 方案优先级与停止条件

| 方向 | 当前判断 | 下一步 |
| --- | --- | --- |
| V5/V14 当前默认 | 保留为可运行 reference | 先过 V23/V24 clean 门禁 |
| `commands_from_dev.txt` 默认依赖 | 高过拟合风险 | 从 competition-clean profile 移除 |
| V22e 跨样本 batch-prefetch | 质量等价但官方价值不足 | research-only，停止默认化 |
| V7/V25 target mask | 质量突破潜力最高 | 用外部数据正式推进 |
| enrollment-conditioned TSE | 高上限、高风险 | target mask 有信号后再做 |
| MiMo/强 ASR | 可能改善复杂文本 | teacher/shadow，不全量默认 |
| V9 语义硬拦截 | 伤害开放 query 风险高 | 不默认 |
| V11 A 集声学融合 | OOF 未过 | 不继续原配方 |
| V15/V19 降噪 | locked stress 无稳定收益 | 仅窄场景研究 |
| V18/V20/V21 | 已有负门禁 | 停止默认化 |

硬停止条件：

1. 使用 pos/neg 路径、manifest 名、标签字段或输入 id 作为决策特征。
2. 把完整 A 标签词典或 A 音频训练进最终模型后仍用完整 A 作为证明。
3. 只在 A 总体分数上提升，冻结 holdout 或 external stress 退化。
4. 只提高 RR，却通过大量正样本拒识造成 CER 上升。
5. 只提高 CER，却使负样本误接受明显增加。
6. 仅在 batch>1 有加速，batch=1 无收益。
7. 模型需要联网、无法在 L20-46G 稳定加载或无法离线复现。

## 8. 风险与降级策略

### A 标签依赖风险

降级：关闭完整 dev 词典，使用 competition-clean V4.2/V5；只保留通用数字规范化和外部来源实体规则。

### 新唤醒词风险

降级：依赖文本无关 speaker embedding；唤醒文本仅作统一的 enrollment 质量检查，不做闭集匹配。

### 唤醒音频 badcase

降级：降低 speaker 证据置信度并回到保守 ASR/decision 路径，不能依据 pos/neg 标签切换。

### 自然 query 误拒

降级：关闭 text-length hard block，回退 clean V4.2；不得用闭集命令词典强行纠正。

### 强 ASR 超时或 OOM

降级：只保留 SenseVoice；强 ASR 仅作离线 teacher，不进入最终脚本。

### 性能优化不稳定

降级：关闭 V22e/FP16/ONNX 开关，回到逐条等价基线；质量结果优先于局部速度收益。

## 9. 下一轮执行顺序

建议严格按以下顺序，不并行扩散多个模型方向：

1. 完成 V23 FAQ 合规和盲输入不变性审计。
2. 完成 V24 competition-clean 基线，量化关闭 A 标签词典后的真实代价。
3. 冻结 A-holdout 和外部 stress manifests。
4. 扩大人工试听到至少 Top 50，标记疑似 `3%~5%` 标签争议样本。
5. 使用外部数据推进 V25 target mask。
6. V25 有显著收益后，再做 V26 强 ASR/TSE 灰区实验。
7. 质量方案稳定后，才做 V27 batch=1 性能优化。
8. 在主办方模型锁定前完成 V28 离线封板。

## 10. 下一轮 `/goal` 最小指令

```text
/goal 审计并实现 XH-202615 V23 FAQ 合规与无泄漏盲测基座：构造去标签、混合、随机排序且使用 dir1/dir2 无语义名称的输入 manifest；验证原始输入与重命名输入按 id 的输出完全一致；确认 sample.split、pos/neg 路径、label、id 均不进入推理决策；区分 A 本地评估 JSON 与 B strict-final JSON；验证所有样本统一使用唤醒输入；以 batch=1 记录端到端 RTF 和资源。只完成 V23，不调 CER/RR 阈值，不修改默认模型。
```

V23 通过后，下一轮再启动：

```text
/goal 实现 V24 competition-clean 基线：关闭 configs/commands_from_dev.txt，审计 V12/V13/V14 规则来源，冻结 A-dev/A-holdout 分组清单，比较 ASR-only clean、V4.2 clean、V5 clean 与当前 local-reference，输出 CER、RR、batch=1 RTF、显存、paired bootstrap、McNemar 和失败样本列表。
```

## 11. 最终判断

结合最新 FAQ，当前项目不应再简单描述为“V5 已封板、下一步只做 V22”。更准确的判断是：

```text
现有工程已经具备提交和复核能力；
现有质量结果仍混有 A 调参、A 标签词典和 synthetic stress 的泛化不确定性；
V22e 不符合官方 batch=1 性能主口径；
下一步第一优先级是 FAQ 合规与 competition-clean 基线；
真正可能同时突破 CER/RR 的方向是外部数据训练的目标说话人帧级证据，
强 ASR 和 TSE 只能在该证据成熟后作为灰区增强。
```
