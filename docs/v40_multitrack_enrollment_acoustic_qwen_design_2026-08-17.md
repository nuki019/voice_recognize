# V40 多轨 Enrollment、声学身份归属与 Qwen 受约束选优设计备忘

日期：2026-08-17  
项目：XH-202615 复杂智能家居语音识别  
文档状态：`DESIGN_ONLY_NOT_AN_EXPERIMENT_RESULT`  
Git 基线：`52ea9c09a8a2924bdff81712427bf01df4642a9b`，工作区已有大量 V25-V39 未提交资产  
正式默认：仍为 `run_final.ps1 -Profile v5_post_block`，本文不修改正式入口、默认配置或提交结果

## 1. 决策摘要

本轮讨论的三段式方向成立，但必须按下面的顺序实现：

```text
多假设保留
    -> 声学身份归属与 target presence/reject
    -> 可信目标轨上的多专家 ASR
    -> Qwen 只做候选文本排序或 abstain
    -> 低置信/异常回退 V5
```

三项核心结论：

1. 唤醒音频可以先分离，但不能用单个分离轨强制替代原始 whole-wake；应建立包含原始音频、多个分离轨和对齐片段的 enrollment bank。
2. 命令音频可以做多轨分离并逐轨识别，但原音频 ASR 必须保留，以抵抗 MossFormer2 等分离模型引入的 ASR 伪影。
3. Qwen 不能根据文本判断说话人身份。Qwen 只能进入声学门已经确认的候选集合，做智能家居场景下的文本选优；target presence 和拒识权不能交给 Qwen。

本文只是下一轮外部验证与隔离实现的设计备忘，不是协议冻结、smoke、完成推理、CER/RR 提升或 Dataset B 泛化证据。

## 2. 三个问题与对应机制

### 2.1 唤醒音频本身混入其他人：enrollment 不纯

不能继续把整段唤醒音频压成一个唯一 embedding，也不能把 wake-text 对齐切片直接视为纯净目标人。

建议构造 enrollment bank：

- `E_raw`：原始完整唤醒音频的 embedding，保留长时统计；
- `E_sep_1 ... E_sep_k`：唤醒音频各分离轨的 embedding；
- `E_align_*`：已知唤醒文本的对齐片段，只作为辅助证据；
- `wake_phrase_coverage`：每条分离轨对已知唤醒文本的覆盖度；
- `speaker_stability`：轨内不同窗口 embedding 的稳定度；
- `leakage/overlap_score`：轨道泄漏、重叠和污染程度；
- `negative_prototypes`：未承载唤醒词的其他 wake 轨，可作为当前样本内干扰人的负原型。

目标 enrollment 不要求立即唯一化。若唤醒词同时泄漏到两条轨、被切断或分离置信度不足，应保留 top-2 目标假设及 `E_raw`，让命令端的跨音频身份匹配继续消歧。

禁止以下简化：

- 永远选择 `track-0`；
- 只保留唤醒文本匹配度最高的一轨；
- 用 wake-text 对齐替代真正的说话人分离；
- 删除原始 whole-wake enrollment；
- 让 Qwen 根据唤醒词文本决定哪条轨属于目标人。

### 2.2 命令中目标人与干扰人重叠：通用 embedding 被强说话人拉走

命令端同时保留：

- `C_raw`：原始命令音频；
- `T_1 ... T_m`：窗口级或全段多轨分离结果；
- 每条轨的语音活动、分离置信、泄漏、RMS、窗口连续性和 embedding；
- 原音频与各可信轨的 V5/FireRed 候选文本及 ASR 自身置信量。

对 enrollment bank 和命令轨计算置换不变的两两相似度矩阵：

```text
S_ij = speaker_similarity(E_i, T_j)
```

目标轨分数建议由外部数据冻结的稳健聚合构成：

```text
target_score(T_j)
  = robust_agg(sim(target_enrollments, T_j))
  - lambda * max(sim(wake_interferer_prototypes, T_j))
  + identity_margin
  + temporal_consistency
  + activity/reconstruction_quality
```

其中 `robust_agg` 不应直接采用任意窗口的单次最大值；应在外部 calibration 中预注册比较 top-k mean、长度校正、相邻连续窗或其他多重比较修正。

MossFormer2 的 `track-0/track-1` 无固定人物语义，因此轨道编号不能进入决策。对超过两名说话人的音频，也不能无限递归双轨分离；优先采用：

1. overlap/diarization 找到需要处理的窗口；
2. 窗口内双轨分离；
3. 依据 embedding 在跨窗口聚类和重排轨道；
4. 用 overlap-add/crossfade 重建完整长度目标轨；
5. 保留原音频作为分离伪影对照候选。

### 2.3 MossFormer2 会引入 ASR 伪影，轨道身份也不固定

分离不是无条件前处理，而是一个候选生成器。候选池至少包含：

- `V5(raw)`；
- `FireRed(raw)`；
- `FireRed(T_j)`，其中 `T_j` 必须通过声学身份筛选；
- 灰区中可选的 `V5(T_j)`；
- 必要时不同时间窗或不同分离模型的候选，但必须受效率触发率约束。

原音频候选也不能因为“目标人在整段中出现”就自动视为目标文本。重叠场景下，原音频 ASR 可能转写更强的干扰人。原音频候选应结合目标人活动占比、token/时间窗归属或目标优势证据；无法归属时，不应仅凭文本流畅度交给 Qwen。

## 3. 推荐完整数据流

```text
唤醒音频 + 已知唤醒文本
  |-- 原始 whole-wake E_raw
  |-- overlap/diarization
  `-- 分离轨 E_sep_1...E_sep_k
          |-- wake phrase coverage
          |-- speaker stability / leakage
          `-- target hypotheses + interferer prototypes
                              |
                              v
命令音频 ----------------> overlap/diarization
  |-- 原音频 C_raw
  `-- 分离轨 T_1...T_m
                              |
                              v
enrollment-track 两两声学矩阵 + 连续窗 + margin + activity
  |-- 无可信目标人：拒识，输出空文本
  `-- 存在可信目标轨：生成受约束 ASR 候选池
                              |
                              v
V5(raw) / FireRed(raw) / FireRed(trusted tracks) / optional V5(tracks)
                              |
                              v
预测自身文本守卫 + 去重 + 声学归属过滤
                              |
                              v
Qwen 智能家居候选排序：只返回 candidate_id/confidence/abstain
  |-- 高置信：采用候选原文
  `-- 低置信、超时、解析失败：回退该条 V5 决策
```

## 4. Qwen 的职责边界

### 4.1 允许做的事情

- 在已经通过声学身份门的候选中，判断哪条更像完整、自然且自洽的智能家居指令；
- 识别明显的 ASR 循环、截断、非法字符或不完整表达；
- 利用 V5、FireRed、分离轨之间的一致性进行排序；
- 在无法可靠选择时返回 `abstain=true`；
- 第一阶段只选择现有候选 ID，不自由生成新句子。

推荐输出格式：

```json
{
  "winner_id": "cand_03",
  "confidence": 0.87,
  "abstain": false
}
```

Prompt 只描述“智能家居语音识别候选选优”，不需要明示人物角色。说话人身份已经由前面的声学层处理。

### 4.2 禁止做的事情

- 根据文本是否像智能家居命令决定 target presence；
- 覆盖声学拒识结论；
- 在包含不可信说话人轨道的开放候选集合中自由投票；
- 读取 `pos/neg`、split、参考文本、CER、目录类别、文件名前缀、人工试听结论或 `commands_from_dev.txt`；
- 使用 Dataset A oracle winner、参考长度或逐样本错误数作为在线输入；
- 第一版自由改写或拼接候选文本。

### 4.3 为什么不能让 Qwen 先投票

Dataset A 中，负样本的 ASR 也可能是完整、流畅的智能家居命令。文本 LLM 看不到音色，会把“像命令”误当成“是目标人命令”。因此 Qwen 最多是文本 reranker，不能是 presence gate。

## 5. 在线决策与回退

建议明确区分三类决策：

1. `REJECT`：声学证据未确认目标人在场，输出空文本；Qwen 不得翻转。
2. `ACCEPT_SINGLE`：只有一个高置信、身份归属明确的候选，直接使用，不必调用 Qwen。
3. `RERANK_GRAY`：存在多个声学可信候选且文本冲突，才调用 Qwen 排序。

容错规则：

- 单条分离、embedding、ASR、Qwen 超时/OOM/异常：该条回退 V5 原决策；
- Qwen 返回非法 JSON、未知 ID 或低置信：该条回退 V5；
- 候选链全局加载失败：原子切回正式 V5；
- 不得产生半行 JSON、错位 ID 或部分提交文件；
- 正式 `src/infer.py`、`run_final.ps1` 和 V5 配置在全部门禁通过前保持不变。

## 6. 当前项目证据

### 6.1 V29：仅做 wake-text 对齐切片不足

`docs/v29_p1b5_split_sealed_dev_no_go_2026-08-16.md` 的 A2 是 wake-text 对齐后的 full/left/right 原型，不是真正的 speaker separation。它在外部 evaluation 上：

- complex recall：`0.2333`；
- 29-way identity accuracy：`0.6350`；
- 相对 whole-wake A0 的 presence delta：`-0.05889`；
- 相对 A0 的 joint delta：`-0.05389`。

这反对“只用对齐切片替代 whole-wake”，但不反对“真正分离 + enrollment bank + 多假设归属”。

### 6.2 V30-P0l：分离轨有局部互补，但不能全量替代

在相同 V5 正样本拒识集合上：

- 原音频 FireRed 整体 CER：`0.2956265770`；
- 分离轨 FireRed 整体 CER：`0.3017241379`；
- 分离轨多 `58` 个错误字符；
- 逐样本仍有 `92` 条改善、`121` 条恶化、`99` 条持平。

无门地使用分离轨虽然把 CER 降到 `0.3017241379`，却让 RR 降到 `0.1898734177`。因此必须同时保留原音频候选、分离轨候选和独立 presence gate。

### 6.3 V30-P0m：三路候选池存在很强互补上限

V5、FireRed 原音频、分离轨逐正样本标签 Oracle：

- 错误字符：`1761/9512`；
- CER：`0.1851345669`；
- 在 P0m 的负样本选择定义下，RR 保持 V5 的 `0.9303797468`；
- 正样本获选来源：V5 `968`、FireRed raw `316`、Separated `80`。

这只是使用参考文本的不可部署上限，证明候选互补，不证明在线 selector 能达到该数字。

### 6.4 V30-P0n：在线声学 selector 有 A-CV 正信号，但不是独立泛化证据

`three_way_budget1` repeated grouped CV 平均：

- CER：`0.3617115223`；
- RR：`0.9274261603`；
- 等权质量：`0.7828573190`，高于 V5 `0.7681755757`。

但现有 cluster 几乎都是单例，且 V5 和中间量已经在 A 上开发，因此只能作为增量开发信号，不能声称 speaker-disjoint 或 Dataset B 泛化。

### 6.5 V39：纯文本语义不能替代身份门

- 纯 prompt 最好点：CER `0.360282`、RR `0.926160`；
- Qwen3.5-2B 隐藏向量线性头 5-fold OOF：CER `0.372582`、RR `0.892405`；
- full-A 同集拟合：CER `0.191442`、RR `1.0`，但状态明确为 `A_TUNED_EXPLORATORY_NON_SUBMITTABLE`。

full-A fit 接近 label oracle 说明模型有记忆/拟合容量；OOF 和纯 prompt 的回落说明仅凭文本语义没有学到可靠的可迁移目标说话人规则。V40 必须先补声学身份归属，再让 Qwen 做受约束排序。

## 7. 下一轮外部验证设计

### 7.1 数据隔离

新路线先在新的外部 speaker-disjoint、file-disjoint 数据上冻结，不得继续用 Dataset A 调整：

- 分离模型/触发规则；
- enrollment 聚合方式；
- AS-Norm cohort；
- top-k、连续窗或 margin；
- presence/reject 阈值；
- Qwen prompt、候选格式、置信阈值或 fallback；
- selector 模型、正则和特征集合。

外部数据至少覆盖：

1. clean target；
2. 污染 wake + clean command；
3. clean wake + command overlap；
4. 污染 wake + command overlap；
5. target absent；
6. wrong enrollment。

应记录来源、许可证、SHA256、随机种子、说话人数、独立源文件数及 calibration/test 划分。target-absent 至少 600 条，禁止靠重复少量源文件虚增样本量。

### 7.2 预注册消融

建议只比较以下有限候选：

| 编号 | 系统 | 目的 |
| --- | --- | --- |
| R0 | 冻结 V5 | 正式安全基线 |
| R1 | 原始 wake + 原始命令的 V5/FireRed，外部 presence gate | 判断不分离时多专家收益 |
| R2 | 原始 wake + 命令多轨，声学 selector | 隔离命令分离价值 |
| R3 | enrollment bank + 命令多轨，声学 selector | 验证污染 enrollment 修复 |
| R4 | R3 + Qwen 候选 ID reranker | 隔离 Qwen 的净增益 |

第一轮不加入 Qwen 自由改写。只有 R4 相对 R3 在不增加 false accept 的前提下降低 CER，才考虑下一轮受约束文本修复。

### 7.3 科学门槛

- target-absent FPR 的 Clopper-Pearson 单侧 95% 上界 `<=0.01`；
- wrong-enrollment error 的单侧 95% 上界 `<=0.01`；
- clean target-only recall `>=0.97`；
- complex target-present recall `>=0.90`；
- 目标轨身份准确率建议 `>=0.99`；
- 报告 speaker-cluster bootstrap，而不是只报经验比例；
- 每新增一个 false accept，至少换回 `40.14` 个错误字符；
- R4 若相对 R3 增加 false accept 或综合质量 CI 不为正，则 Qwen 分支 No-Go；
- 外部 test 通过后，才允许封存一个固定候选并进行一次 Dataset A shadow；A 结果不能反向调参；
- Dataset B 是最终泛化依据。

### 7.4 效率门

质量门通过后再测统一 L20 46GB、真实 batch size 1：

- 端到端 RTF；
- P50/P95；
- 峰值 VRAM；
- 峰值 RSS；
- 分离、第二 embedding、第二次 ASR、Qwen 的实际触发率。

推荐 cascade：clean/high-margin 样本不分离、不调用 Qwen；仅 overlap/身份灰区调用多轨和 Qwen，复杂路径目标触发率不超过 30%。

## 8. 建议实现边界

若后续授权实现，先新建隔离的 V40 文件，不修改正式入口：

- `configs/v40_multitrack_enrollment_qwen_protocol.json`；
- `src/v40_multitrack_enrollment_qwen.py`；
- `tests/test_v40_multitrack_enrollment_qwen.py`；
- `outputs/v40_multitrack_enrollment_qwen/` 下的 append-only receipt、seal、矩阵和失败记录。

实现应先完成：

1. 中性 manifest 和禁止字段审计；
2. enrollment bank 数据结构；
3. track permutation invariant 的相似度与重排；
4. 完整时长轨道重建；
5. presence/reject 与 source selection 解耦；
6. Qwen candidate-ID-only 接口；
7. 单条失败与全局失败回退测试；
8. 16 条无标签 smoke；
9. 外部 calibration/test 冻结与统计验门；
10. 通过后再决定是否授权一次 A shadow。

## 9. 保护状态

本文落盘时，正式保护文件哈希仍为：

| 文件 | SHA256 |
| --- | --- |
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` |

当前冻结 V5 仍为：CER `3748/9512 = 0.3940285955`，RR `441/474 = 0.9303797468`。V40 在完成外部身份门、质量、统计、效率和容错验证前，不得替换正式默认。

