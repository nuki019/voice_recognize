# XH-202615 新对话交接：从 V43 继续

日期：2026-08-19  
工作目录：`C:\Users\wfy\Desktop\voice_recognize`  
当前状态：已停止实验；V43 尚未实现、尚未运行；没有新的 CER/RR  
正式回退：`run_final.ps1 -Profile v5_post_block`

## 1. 给下一位代理的最短说明

用户刚刚把后续想法统一整理为 V43-V56，并明确要求：

1. 用户自己的想法与 `pro模型思路.md` 中的想法同级处理；
2. 版本号从 V42 之后继续，按 V43、V44……顺序记录；
3. 每个版本跑出一组完整的新 CER/RR 就算完成；
4. 某个版本只要有实际提升，就保留它或其中有效的模块；
5. 没有提升也要记录结果，然后继续后面的独立方向；
6. 不要再把大量时间花在 Dataset A 的小数点反复调整上，最终目标仍是测试集 B 泛化。

已经写好的统一计划是：

`C:\Users\wfy\Desktop\voice_recognize\docs\xh202615_v43_v56_continuous_experiment_plan_2026-08-19.md`

下一步直接执行 **V43：Qwen 结构化判断“系统该做什么／该回答什么”**。V43 优先复用已经封存的文本候选，不需要重跑 V5、FireRed 或音频分离。

## 2. 接手后的阅读顺序

按以下顺序阅读，避免重新翻完整历史：

1. 项目根目录 `AGENTS.md`；
2. 本交接文档；
3. `docs/xh202615_v43_v56_continuous_experiment_plan_2026-08-19.md`；
4. `docs/v42a_qwen35_text_intent_gate_result_2026-08-18.md`；
5. `docs/v42b_qwen35_all_expert_adjudicator_result_2026-08-18.md`；
6. `docs/v41g_a_shadow_report_2026-08-18.md`；
7. 需要查完整历史时再读 `docs/xh202615_v1_v41_complete_iteration_history_2026-08-18.md`。

用户提供的外部想法文件位于：

`C:\Users\wfy\Downloads\pro模型思路.md\pro模型思路.md`

其 SHA256 为：

`4102E00DF97A5AA0A5C942BCA626AB52C12783CC22BA92C67CB814EDFD002B85`

这些想法已经并入 V43-V56，无需再另写一份方向清单。

## 3. 当前停机状态

- 没有正在运行的 V41、V42、Qwen、Luna、FireRed、MossFormer2 或训练进程。
- 没有启动 V43 推理。
- 没有下载新模型。
- 没有修改正式推理入口。
- 没有产生 V43 或更高版本的新 CER/RR。
- 本轮只新增计划文档和本交接文档。

不要把以下内容称为新指标成果：

- V43-V56 计划；
- Prompt 草案；
- 已存在的 ASR 缓存；
- 模型已经下载；
- smoke 测试；
- 部分行推理；
- 只有预测、尚未计算 CER/RR 的文件。

## 4. 当前正式基线

正式默认仍然是 V5：

| 项目 | 数值 |
|---|---:|
| CER | `3748/9512 = 0.3940285955` |
| RR | `441/474 = 0.9303797468` |
| 负样本误接受 | `33` |
| 等权质量 | `0.7681755757` |

V5 在 1364 条正样本中接受 1052 条、拒绝 312 条；在 474 条负样本中误接受 33 条。

正式命令：

```powershell
.\run_final.ps1 -Profile v5_post_block
```

任何新版本都先写独立配置、代码和输出目录，不要直接改正式默认。

## 5. 最近结果的正确解释

以下数值用于了解已有证据，不代表它们都能部署到 B。

| 版本／方案 | CER | RR | 证据性质 | 关键解释 |
|---|---:|---:|---|---|
| V5 | `0.394029` | `0.930380` | 冻结正式基线 | 当前回退版本 |
| FireRed raw | `0.303511` | 约 `0.002110` | 正样本 raw ASR／无拒识 | ASR 强，但不能单独负责 RR |
| V36 | `0.376682` | `0.930380` | 历史 A shadow | 文本选优有效；历史文本继承过 A 派生词典 |
| V31/P0n best | `0.361712` | `0.927426` | A 嵌套 CV 开发信号 | 不能直接当 B 泛化结果 |
| V39 prompt-best | `0.360282` | `0.926160` | A 后验调优 | 只作方向参考 |
| V39 full-A fit | `0.191442` | `1.000000` | 同集拟合 | 依赖 A 正确答案训练，不能作为泛化成绩 |
| V41f | `0.359020` | `0.905063` | A shadow | CER 改善，但 RR 下降 |
| V41g | `0.316442` | `0.736287` | 封存后 A shadow | CER 很低，但新增 92 个误接受，综合变差 |
| V42a：V5 文本 + Qwen | `0.584209` | `0.964135` | 封存后 A shadow | RR 提高，但大量真实短命令被清空 |
| V42b：Qwen 十路会审 | `0.456371` | `0.289030` | 封存后 A shadow | 文字裁判既误放负样本，也误拒正样本 |
| V42c：Luna 十路裁判 | `0.825904` | `0.898734` | 封存后 A shadow | 过度拒识，正样本 CER 极差 |
| 十路候选 oracle | `0.167262` | `1.000000` | 标签 oracle | 只说明候选池有潜力，不可部署 |

注意：连续计划把 Luna 结果记为 **V42c**，但它的外部工作目录仍沿用“V42b Luna replacement”命名。不要因此误以为有两组 Luna 结果。

Luna 本轮工作流并不是严格的“只替换模型”科学对照，因为 Prompt 和候选标签处理与 Qwen 轮次存在差异。它的 CER/RR 是真实评估值，但不能仅凭这次结果断言 Luna 模型本身一定比 Qwen 差。

## 6. 已经确认的核心问题

### 6.1 语言流畅度不是主要问题

V5、FireRed、SenseVoice、Paraformer 和分离轨结果中，通常已经存在通顺文字。真正困难的是：

- 这句话是不是目标说话人说的；
- 目标人是否真的在命令段出现；
- 多个 ASR 是否共同识别了同一个干扰人；
- 分离后的轨道是否持续对应唤醒人。

### 6.2 文本 oracle 高，不代表 Qwen 可以接近 oracle

标签 oracle 知道正负标签和参考答案。Qwen 只看文字时，看不出“打开客厅灯”是目标人、干扰人还是电视节目说的。因此十路 oracle 的 `0.167262 / 1.0` 主要证明候选集合有能力，不证明纯文本裁判具备目标人身份信息。

### 6.3 纯文本仍有一部分明确可解决的问题

“金明精机和东方网力布局机器人领域的消息一经公布”这类新闻陈述，从文本本身就可以判断系统没有明确动作或回答义务。V43 的目的就是先把这类简单问题从“说话人身份问题”中拆出来。

### 6.4 多模型同文很强，但专家并不独立

1838 条样本中有 1825 条至少出现两票同文。但是多个 FireRed/V32/分离轨候选共享 ASR 或分离链路，同文票数不能直接当作十个独立证人。因此 V45 要按模型家族去相关。

### 6.5 多轨方案必须包含音色追踪

仅把 MossFormer2 输出两条轨道再分别 ASR 不够，因为轨道编号会交换，且样本可能有三个以上说话人。后续音频路线必须同时处理：

- 唤醒词所在轨的目标音色锚点；
- 其他说话人的干扰音色原型；
- 命令段跨窗口、跨轨的目标人时序追踪；
- raw 音频与目标轨 ASR 并行保留，避免分离伪影。

## 7. 用户已经确认的 V43-V56 顺序

| 版本 | 方向 | 完成标志 |
|---|---|---|
| V43 | Qwen 判断“系统该做什么／该回答什么” | 三路完整 CER/RR |
| V44 | 十路候选精确同文最高票 | V44a/b 完整 CER/RR |
| V45 | 按模型家族去相关投票 | V45a/b 完整 CER/RR |
| V46 | 去相关投票后做结构化语用判断 | V46a/b/c 完整 CER/RR |
| V47 | V36 accepted 与 V31 rejected 分支拼接 | 组合矩阵 CER/RR |
| V48 | 成本敏感候选效用选择 | 三种代价设置 CER/RR |
| V49 | 低维、强正则 GBDT 路由 | V49a/b/c 完整 CER/RR |
| V50 | 目标音色减干扰人音色 | V50a/b/c 完整 CER/RR |
| V51 | OFF／目标轨三状态动态规划 | V51a/b/c 完整 CER/RR |
| V52 | 唤醒音频多假设分离与 enrollment bank | V52a-d 完整 CER/RR |
| V53 | 命令音频可变多轨和全局追踪 | 每个可运行方案 CER/RR |
| V54 | 重建目标轨，raw/track 多 ASR | V54a-d 完整 CER/RR |
| V55 | 声学归属、家族投票和 Qwen 组合 | V55a-d 完整 CER/RR |
| V56 | 减少分离、第二 ASR 和 Qwen 调用 | 新 CER/RR 与耗时 |

完整设计细节不要从本交接复制，直接读取 V43-V56 计划文档。

## 8. 滚动保留规则

每个版本跑完后，至少记录：

```text
CER
RR
错误字符数
负样本误接受数
等权质量 0.5*(1-CER)+0.5*RR
相对上一保留版本的逐样本变化
预测文件路径
评估 receipt 路径
运行耗时（如实际测量）
```

保留方式：

- CER 下降：保留为 CER 候选；
- RR 上升：保留为 RR 候选；
- 等权质量上升：保留为综合主版本；
- 只对部分样本有效：保留模块及逐条输出，供后续选择器组合；
- 没有任何改善：保留结果和失败归因，但不把该模块强行加入下一条主组合；
- 无论后续结果如何，V5、最低 CER、最高 RR、最高综合质量四个参照都不删除。

用户所说“每版跑出新 CER/RR 就算完成”，指的是不要把一个实验卡在层层晋级判断中。项目的数据隔离、预测封存、ID 对齐和产物完整性仍然必须遵守。

## 9. V43 的具体恢复任务

### 9.1 目标

V43 不让 Qwen 同时承担选十路候选、自由改写和目标人判断。它只看一条已经存在的代表文本，输出：

```json
{
  "speech_act": "news_or_statement",
  "response_obligation": "none",
  "grounded_request": "",
  "decision": "reject"
}
```

`response_obligation` 只允许：

```text
execute：原句明确要求执行设备、播放、提醒、通信或导航操作
answer：原句明确提出需要回答的问题
none：只是陈述、报道、对白、播报或残缺内容
```

Qwen 必须写出原句直接要求系统执行或回答的内容，不能因为文本提到空调、机器人、音乐或天气，就自行补出用户意图。

### 9.2 三路输入

同一个冻结 Prompt 分别处理：

1. V5 文本；
2. FireRed raw 文本；
3. 十路候选的当前精确同文最高票文本。

第三路的同文最高票可在 V43 内确定性计算，用于本轮输入；V44 再把投票本身作为独立版本完整分析。

### 9.3 可以直接复用的中性清单

三路文本清单：

`D:\XH-202615_V42a_qwen35_intent_gate\neutral_three_source_manifest.jsonl`

结构：

```text
row_id
source_outputs.firered_raw
source_outputs.v41g
source_outputs.v5
```

十路候选清单：

`D:\XH-202615_V42b_qwen35_all_expert_adjudicator\neutral_all_expert_manifest.jsonl`

结构：

```text
row_id
candidates.firered_raw
candidates.paraformer_large
candidates.sensevoice_small
candidates.separated_firered
candidates.v32_v1_best
candidates.v32b_epoch20
candidates.v32c_epoch07
candidates.v32c_epoch08
candidates.v41g
candidates.v5
```

十路 manifest SHA256：

`8F25878F6D67DE866E3E09443395C4855BD4BF9291B81E51BC5A1270F273DF04`

### 9.4 本地 Qwen 模型

模型目录：

`D:\XH-202615_LLM_models\v34_qwen_selector\Qwen3.5-2B`

可复用实现：

- `src/v42a_qwen35_intent_gate.py`
- `configs/v42a_qwen35_intent_gate.json`
- `tests/test_v42a_qwen35_intent_gate.py`

不要覆盖 V42a。建议为 V43 新建：

```text
configs/v43_qwen_response_obligation.json
src/v43_qwen_response_obligation.py
tests/test_v43_qwen_response_obligation.py
D:\XH-202615_V43_qwen_response_obligation\
```

### 9.5 推荐执行顺序

1. 审计两个中性 manifest 的行数、row_id 唯一性和 SHA256；
2. 写 V43 独立配置、代码和测试；
3. 用纯合成句做少量格式 smoke，不读取 A 标签；
4. 冻结 Prompt、模型哈希、输入哈希和输出 schema；
5. 一次性跑完所有不同文本，支持 partial checkpoint 和断点恢复；
6. 生成 1838 行、三路最终预测并封存；
7. 检查预测中不含 `split/reference/label/cer/pos/neg`；
8. 封存后再读取 evaluation key，计算三组 CER/RR；
9. 写 V43 结果文档、receipt 和实验矩阵；
10. 将结果追加到 V43-V56 计划末尾；
11. 有提升则保留；没有提升也结束 V43，继续 V44。

### 9.6 V43 不要做的事

- 不重跑音频 ASR；
- 不让 Qwen自由生成全新命令；
- 不把候选来源名、参考文本或正负标签放进 Prompt；
- 不根据 A 结果继续改 Prompt 后重跑 V43；
- 不把 V43 的文本判断说成目标说话人判断；
- 不修改正式 V5 默认。

## 10. 关键冻结产物

### 10.1 V41g A shadow

根目录：

`D:\XH-202615_V41g_A_shadow`

关键文件：

```text
V41G_A_PREDICTION_SEAL_RECEIPT.json
V41G_A_EVALUATION_RECEIPT.json
testA_predictions_v41g_sealed.jsonl
testA_decision_trace_v41g_sealed.jsonl
v41g_a_evaluation_rows.csv
```

V41g A 指标：`CER=0.3164423886`、`RR=0.7362869198`。它不是正式替代版本。

### 10.2 V42a Qwen 单文本判断

根目录：

`D:\XH-202615_V42a_qwen35_intent_gate`

关键文件：

```text
neutral_three_source_manifest.jsonl
qwen35_unique_decisions_sealed.jsonl
v42a_all_sources_predictions_sealed.jsonl
V42A_PREDICTION_SEAL_RECEIPT.json
V42A_EVALUATION_RECEIPT.json
V42A_NO_GO_RECEIPT.json
```

### 10.3 V42b Qwen 十路会审

根目录：

`D:\XH-202615_V42b_qwen35_all_expert_adjudicator`

关键文件：

```text
neutral_all_expert_manifest.jsonl
qwen35_adjudications_sealed.jsonl
v42b_predictions_sealed.jsonl
V42B_PREPARE_RECEIPT.json
V42B_PREDICTION_SEAL_RECEIPT.json
V42B_EVALUATION_RECEIPT.json
V42B_NO_GO_RECEIPT.json
```

### 10.4 Luna 十路裁判

根目录：

`D:\XH-202615_V42b_luna_replacement`

最新、可信的评估文件是：

`LUNA_EVALUATION_RECEIPT_2026-08-19.json`

不要只读旧的 `LUNA_HANDOFF.md` 或早期 `LUNA_EVALUATION_RECEIPT.json`，因为它们形成于可靠 Dataset A 对齐恢复之前，内容可能停留在“尚未评估”状态。

最新 receipt 已确认：

```text
rows = 1838
CER = 0.8259041211
RR = 0.8987341772
error_characters = 7856
negative_false_accepts = 48
equal_weight_quality = 0.5364150281
```

## 11. 数据与评估约束

- Dataset A 共 1838 条：1364 正样本、474 负样本；正样本参考文本共 9512 字符。
- 负样本使用 `datasetA/neg_new.jsonl`，不要退回旧 `neg.jsonl`。
- B 不提供正负先验，不能从目录名、文件名前缀或清单来源推断类别。
- 在线推理只能读取 ID、唤醒音频、唤醒文本和命令音频。
- Dataset A 标签不能进入 Prompt、模型输入、训练特征或输出生成。
- 需要学习参数的 V48-V53，按当前项目约束使用外部 speaker-disjoint、file-disjoint 数据训练。
- `configs/commands_from_dev.txt` 与 A 派生标签有关，不能进入清洁候选。
- 预测和标签必须通过唯一 row_id 一一对齐，不能按文件顺序或候选文字反查。
- 每轮先封存完整预测，再计算 A 的 CER/RR。

## 12. Git 状态

检查时间：2026-08-19。

```text
branch: v41-speaker-tracking-sync-20260817
HEAD: 5861810f5162f90453a71821340c529295da58ca
upstream: origin/v41-speaker-tracking-sync-20260817
local state: ahead 7
remote: https://github.com/nuki019/voice_recognize.git
```

工作区不是 clean，主要是未跟踪的用户资产和本轮文档。不要 reset、checkout、clean 或批量删除。

当前重要未跟踪文件包括：

```text
archive/
datasetA.zip
model_error_review.html
cross_version_listening_review.html
v30_p0l_separation_listening_review.html
docs/luna_v42b_qwen_replacement_prompt_2026-08-19.md
docs/xh202615_next_direction_collection_2026-08-19.md
docs/xh202615_v1_v41_complete_iteration_history_2026-08-18.md
docs/xh202615_v43_v56_continuous_experiment_plan_2026-08-19.md
scripts/build_model_error_review.py
scripts/build_v1_v41_report_figures.py
scripts/evaluate_luna_v42b.py
scripts/markdown_to_xelatex_report.py
```

不要为了“整理仓库”提交或删除这些文件。若用户要求同步 Git，先单独审计本轮相关文件，再做窄范围提交。

## 13. 受保护文件及当前 SHA256

```text
src/infer.py
09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B

run_final.ps1
1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F

configs/speaker_aware_v5_post_block.yaml
D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B

datasetA/neg_new.jsonl
768A6D3ABADB1CD5788A24E18F1C0879142886CDF1AA7CBC23D4C6840219A3C2
```

V43-V56 完成前不要静默改写前三个正式文件。

## 14. 当前计划文件身份

```text
path:
C:\Users\wfy\Desktop\voice_recognize\docs\xh202615_v43_v56_continuous_experiment_plan_2026-08-19.md

SHA256:
098A1502EA5431E662A015FFA80262E4B2F9F47415A6C8140D62441D8D7AC3A4

sections:
V43 through V56, 14 version sections
```

该文件目前是计划，不是实验 receipt。

## 15. 给新对话可直接使用的开场指令

用户可以在新对话中直接发送：

```text
请先阅读 AGENTS.md 和 docs/codex_handoff_2026-08-19_v43_v56.md，
然后按 docs/xh202615_v43_v56_continuous_experiment_plan_2026-08-19.md 开始 V43。
复用现有封存文本，不重跑 ASR。跑满 1838 条并封存后，一次性计算三路 CER/RR。
有提升就保留，没有提升也记录并结束 V43。不要修改正式 V5。
```

## 16. 交接结论

当前没有需要等待的后台任务，也没有需要恢复的部分推理。新的对话可以从一个干净的逻辑起点开始：

```text
V43 实现
  -> 1838 条三路文本判断
  -> 预测封存
  -> CER/RR
  -> 写结果与保留决定
  -> V44
```

不要重新讨论 V1-V42，也不要重新跑现有 ASR。当前最有价值的动作是尽快得到 V43 的真实 CER/RR，然后沿 V44-V56 连续推进。
