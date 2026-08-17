# V41 Enrollment 锚定的目标说话人时序追踪实验计划

日期：2026-08-17  
项目：XH-202615 复杂智能家居语音识别  
状态：`PLAN_ONLY_NOT_PROTOCOL_FREEZE_NOT_EXPERIMENT_RESULT`  
父设计：`docs/v40_multitrack_enrollment_acoustic_qwen_design_2026-08-17.md`  
Git 基线：`52ea9c09a8a2924bdff81712427bf01df4642a9b`，工作区已有大量 V25-V40 未提交资产  
正式默认：`run_final.ps1 -Profile v5_post_block`，本计划不修改正式推理路径

## 1. 本轮要验证的核心假设

V41 不再把“音色追踪”当作一个静态相似度特征，而把它作为独立声学任务：

> 从可能受污染的唤醒音频建立目标音色锚点，在命令音频的匿名分离轨之间进行跨窗口身份关联，得到包含 `TARGET/OFF/UNKNOWN` 的稳定目标轨迹；只有轨迹与 presence 同时可信，才进入 ASR 和 Qwen。

本轮分三个可证伪假设：

- **H1：多假设 enrollment bank 优于单个 whole-wake embedding。** 它应提高污染 wake 下的目标假设覆盖率，同时利用 wake 内其他轨作为干扰人负原型。
- **H2：真正的序列 tracker 优于逐窗口独立选最大轨。** 它应在保持目标轨纯度的同时，把 P0k 仅 `56.7%` 的目标在场覆盖率提高到可用水平。
- **H3：声学身份门通过后，Qwen 才可能产生净 CER 收益。** Qwen 不负责 target presence，只在声学可信候选中返回候选 ID 或 abstain。

任何一项失败都单独写 No-Go；不能靠后续 Qwen、ASR 流畅度或 Dataset A 调参掩盖前端身份失败。

## 2. 为什么这不是重复 V27i/P0g/P0i/P0j

### 2.1 已经做过但不足的内容

- V27i 对 enrollment-conditioned CAM++ 窗口分数做固定 HMM/Viterbi 平滑，但没有匿名分离轨之间的身份关联；它得到 target-absent `0` 误放，却只有 target identity `0.6641`。
- P0g 已允许每个窗口重新选择 MossFormer2 轨道，但仍是逐窗口独立选择；holdout dynamic attribution `0.9451`，complex recall `0.8478`。
- P0i 融合 ERes2NetV2 与 CAM++，但两个模型共同选错的块仍有24个；全部有效块身份归因只有 `0.9316`。
- P0j 增加 reliability/abstain，把高置信块纯度提高到 `0.9869`，但 complex recall `0.8778`，仍未通过；它没有维护可持续的 speaker state。
- P0k 的外部测试证明高精度局部选轨可行：selected chunk identity `0.9939055`；但 target-present row coverage 只有 `0.5670833`，target-absent 与 wrong-enrollment 各误放 `2/600`。

### 2.2 V41 的新增结构

V41 必须同时具备以下四点，缺一不可：

1. **固定 enrollment 锚点**：命令音频不能无约束地自更新成强干扰人的音色。
2. **轨道置换感知的跨窗转移**：不奖励“沿用相同 track 编号”，而根据相邻窗口重叠区、音色连续性和活动连续性连接人物。
3. **显式 OFF/UNKNOWN 状态**：目标停顿、目标缺席和证据不足时，不强制从两条轨中选一条。
4. **top-2 轨迹保留与 abstain**：最佳与次佳轨迹接近时保留不确定性，不用一次局部 argmax 把错误固化。

## 3. 系统边界

### 3.1 第一版固定组件

为隔离 tracker 的贡献，V41 第一版不同时更换全部模型：

- 盲分离器：复用当前 MossFormer2；
- 说话人 embedding：ERes2NetV2 为主，CAM++ 为独立一致性证据；
- ASR：V5 与 FireRedASR2-AED；
- 文本选择：冻结 Qwen3.5-2B，最后阶段才启用；
- 原始 whole-wake、原始命令音频和原音频 ASR 始终保留。

只有 V41 证明 tracker 结构有效而波形质量仍受限时，才允许 V41b 在完全相同 tracker 下替换一次分离器，例如中文 SepFormer 对照。不能同时更换 separator、tracker、presence 和 Qwen prompt，否则无法归因。

### 3.2 多说话人能力边界

- 支持整条命令中先后出现多个全局说话人；tracker 可维护多个干扰人状态。
- 第一版只保证任一时刻最多两人同时说话，因为 MossFormer2 只有两条输出。
- 三人同时重叠作为独立 stress diagnostic，不计入首轮主门；若该条件占实际任务的重要比例，V41 必须明确 No-Go 到 K=3 separator/TSE，而不能声称双轨 tracker 已解决。

## 4. 数据与隔离协议

### 4.1 旧数据的使用边界

- 既有 V30 train/dev/holdout/evaluation 已被多轮观察，只允许用于代码回归、shape 检查和故障注入。
- 旧集上的改进不得写成新确认性指标，也不得用于选择 V41 超参数。
- Dataset A 在 P0-P3 阶段音频访问和标签 join 均为 `0`。

### 4.2 新外部数据最低容量

在任何确认性运行前，物化新的 speaker-disjoint、file-disjoint 数据：

| 划分 | 最低独立说话人数 | 用途 |
| --- | ---: | --- |
| train | 120 | 仅当需要轻量 emission/presence 头时训练 |
| calibration | 60 | 冻结窗口、转移权重、presence 阈值、Qwen prompt/阈值 |
| untouched test | 60 | 一次性确认性评估 |

说话人、wake、command、interferer、RIR、noise 和具体源文件均不得跨划分。enrollment 与目标命令来自同一说话人但必须是不同文件。

untouched test 最低配方：

| 条件 | 最低行数 | 说明 |
| --- | ---: | --- |
| clean wake + clean target | 300 | target-only bypass 与基础音色稳定性 |
| contaminated wake + clean target | 300 | enrollment 污染 |
| sequential 2/3 speakers | 300 | 目标停顿、离开、重新出现 |
| partial overlap | 300 | 局部换轨与交叠边界 |
| strong overlap | 300 | 强干扰人和低 SIR |
| contaminated wake + overlap | 300 | 双重污染主难例 |
| target absent | 600 | RR 主门 |
| wrong enrollment | 600 | 错误 enrollment 主门 |

另建至少100条三人同时重叠 stress diagnostic，只报告能力边界，不混入双轨主门。

所有配方必须冻结：源、许可证、SHA256、随机种子、SIR/SNR、重叠率、响度、混响、说话人角色和划分清单。不能通过重复少量源文件虚增600条负样本。

### 4.3 唤醒污染配方

污染 wake 至少覆盖：

- 干扰人先说、后说和与唤醒词部分重叠；
- 干扰人更响；
- 电视/远场人声与近讲目标人；
- 唤醒词被 separator 泄漏到两轨；
- 短 wake、长 wake、静音头尾和混响。

官方提供的 wake text 只用于确定“哪条分离轨承载唤醒词”的内容证据，不作为命令词典。

## 5. V41-P0：工程回归，不产生新科学结论

目标：先证明实现真的在做 speaker tracking，而不是把 P0k 改名。

### 5.1 必做合成单元测试

构造不依赖真实身份标签的确定性 toy sequences：

1. 目标始终在 track-0；
2. 目标每个窗口在 track-0/track-1 交替；
3. 目标说话、停顿、重新出现；
4. 干扰人比目标人更响；
5. 两条轨都与 enrollment 不相似；
6. 两条轨短时串音；
7. top-1/top-2 轨迹接近，必须 abstain；
8. separator/Qwen/ASR 单条失败和全局失败。

必须验证：轨道编号整体交换后，target trajectory、presence 和最终文本决策完全不变。

### 5.2 旧 V30 回归

在旧 V30 资产上只验证：

- P0k 独立选轨基线可复现；
- V41 能处理完整命令长度，不再固定截断4.5秒；
- overlap-add/crossfade 没有静音孔洞、幅度爆炸和错位；
- receipt、断点恢复和单写者正确。

P0 结束只允许写 `ENGINEERING_READY_FOR_NEW_EXTERNAL_DATA`，不能写 CER/RR 改善。

## 6. V41-P1：污染 wake 的多假设 enrollment bank

### 6.1 候选构造

对每条 wake 生成：

- `E0_raw_whole`：原始整段；
- `E1_raw_aligned`：wake-text 对齐片段，只作为辅助；
- `E2_sep_track0/1`：分离轨全段与对齐片段；
- 各候选的 ERes2NetV2/CAM++ embedding；
- wake phrase coverage、CTC/ASR 对齐置信、轨内稳定性、泄漏和有效语音时长。

目标候选由 wake phrase coverage 与音色稳定性共同确定。未承载唤醒词且音色稳定的轨道进入 `wake_interferer_prototypes`。如果两个轨道都可能承载唤醒词，则保留 top-2；禁止强行 top-1。

### 6.2 P1 预注册消融

| 候选 | Enrollment | 目的 |
| --- | --- | --- |
| E0 | whole-wake 单 embedding | 当前长时统计基线 |
| E1 | wake-text 对齐片段 | 复现已知弱基线 |
| E2 | 分离后 top-1 wake 轨 | 判断真实分离是否优于混合切片 |
| E3 | `E0 + top-2 sep/aligned` bank | 验证多假设覆盖 |
| E4 | E3 + wake 干扰轨负原型 | 验证强干扰人抑制，V41 主候选 |

### 6.3 P1 指标与停止门

预测必须先封存，之后才能 join 外部角色 key。报告：

- clean wake target top-1 identity；
- contaminated wake target recall@1/recall@2；
- bank 中目标候选覆盖率；
- 干扰轨误标为目标的比例；
- 同一 speaker 不同 wake 的 prototype 稳定度；
- 对后续命令轨的 target-vs-interferer margin。

P1 的必要门：

- clean wake target recall@1 `>=0.99`；
- contaminated wake target recall@2 `>=0.95`；
- E3/E4 相对 E0 的 joint identity/presence 在 speaker-cluster bootstrap 中方向为正；
- E4 不得降低 target-absent/wrong-enrollment 安全性。

P1 只是 enrollment 可用性门；通过后仍不能接 Dataset A。

## 7. V41-P2：真正的 enrollment-anchored sequence tracker

### 7.1 观测与状态

命令按重叠窗口分离。每个窗口 `w` 的本地匿名轨 `j` 产生：

```text
z_wj               speaker embedding
target_score_wj    与 target enrollment bank 的稳健相似度
negative_score_wj  与 wake 干扰原型/外部 cohort 的相似度
activity_wj        有效语音活动
quality_wj         分离泄漏、RMS、重建可靠性
```

Viterbi/beam 状态不是固定人物编号，而是：

```text
TARGET(track-0) / TARGET(track-1) / OFF / UNKNOWN
```

若需要维护多个全局干扰人，可在辅助聚类中使用 `INTERFERER_k`，但最终输出只保留目标路径。

### 7.2 Emission

第一版冻结如下结构，不在 test 上搜索形式：

```text
emission(w,j)
  = robust_target_bank_score(w,j)
  - lambda * best_interferer_score(w,j)
  + activity_term(w,j)
  + separation_quality_term(w,j)
  + dual_backbone_agreement(w,j)
```

`robust_target_bank_score` 使用 calibration 冻结的 top-k/加权聚合，不使用任意窗口 max，不读取参考文本或类别。

### 7.3 Transition

相邻窗口的转移依据：

- speaker embedding 连续性；
- 两窗口重叠区域的波形/mask 一致性；
- 目标活动连续性；
- OFF 后重新进入的 enrollment 相似度；
- 不合理的短时来回跳变惩罚。

不能设置“track 编号不变奖励”。MossFormer2 若在相邻窗口交换人物，`track-0 -> track-1` 应在重叠区证据支持时成为低代价正确转移。

### 7.4 Anchor 更新

主候选使用冻结 enrollment bank，全句不更新，先消除漂移风险。

仅作为预注册消融增加一个 gated-update 候选：只有连续不少于3窗、双 backbone 一致、高 margin 且与初始 enrollment 接近时，才允许小权重 EMA 更新；任一条件失败立即使用原始锚点。若 gated-update 在 wrong-enrollment 或强干扰条件退化，永久删除，不继续调 EMA。

### 7.5 P2 消融

| 候选 | 说明 |
| --- | --- |
| T0 | P0k 等价的逐块 ERes2NetV2 独立 argmax |
| T1 | whole-wake 固定锚点 + Viterbi/OFF |
| T2 | E4 enrollment bank + Viterbi/OFF/UNKNOWN，主候选 |
| T3 | T2 + 严格 gated anchor update，风险消融 |

所有转移权重、emission 权重、持续时间与 presence 阈值只在 calibration 冻结。untouched test 只运行一次固定候选集合。

### 7.6 Presence 与路径选择必须解耦

tracker 首先给出 top-1/top-2 目标路径和路径分数；row-level presence 再使用：

- target path 相对全 OFF/best competitor 的长度校正 log-likelihood ratio；
- 有效目标活动总时长；
- 最长连续 target run；
- top-1/top-2 trajectory margin；
- 高置信目标块覆盖率。

任何单个窗口尖峰不得独立触发整句接受。

### 7.7 P2 主门

在 untouched external test 上同时满足：

- selected target chunk/frame identity precision `>=0.99`；
- target speech recall `>=0.90`；
- track-switch error `<=0.01`/有效相邻 target transition；
- clean target row recall `>=0.97`；
- complex target-present row recall `>=0.90`；
- target-absent FPR 单侧 CP95 上界 `<=0.01`；
- wrong-enrollment FPR 单侧 CP95 上界 `<=0.01`；
- T2 相对 T0 的 identity/coverage Pareto 显著更好；
- speaker-cluster bootstrap 2000 次，核心方向的95% CI一致。

这里不只看 identity precision。若再次得到“纯度很高但覆盖约0.57”，仍判 No-Go。

## 8. V41-P3：完整目标轨重建与 ASR

只有 P2 全门通过，才运行 FireRed/V5。

### 8.1 波形重建

- 根据 top-1 target path 选择每个窗口的目标轨；
- OFF/UNKNOWN 段不强行填入干扰轨；
- 使用互补窗 overlap-add/crossfade 重建完整原始命令时长；
- clean/high-margin target-only 直接 bypass 分离，使用原音频；
- top-1/top-2 path margin 低时保留两条轨迹候选，不强制波形唯一化。

### 8.2 固定 ASR 候选

- `V5(raw)`；
- `FireRed(raw)`；
- `FireRed(tracker_top1)`；
- 灰区可选 `FireRed(tracker_top2)`；
- 不把 separator 输出的 track 编号、参考长度或 oracle source 作为文本选择特征。

### 8.3 P3 消融

| 候选 | 目的 |
| --- | --- |
| A0 | FireRed(raw) | 原音频文本基线 |
| A1 | FireRed(P0k-style independent reconstruction) | 旧动态选轨基线 |
| A2 | FireRed(V41 tracker reconstruction) | 检验真正追踪的 ASR 价值 |
| A3 | acoustic waveform selector 在 A0/A2 间选择 | 抵抗分离伪影 |

最终判断以目标文本 CER/RR 为准，SI-SDRi、听感和 speaker score 只能解释机制。

P3 通过条件：

- A2/A3 在复杂 target-present 上相对 A0 降低 CER，paired speaker-cluster bootstrap 95% CI 方向为正；
- target-only bypass 不得显著伤害 clean CER；
- acoustic gate 的两类负样本安全门保持通过；
- 每新增一个 false accept 至少换回 `40.14` 个错误字符。

若 tracker 身份通过但 A2 仍比 A0 差，判定为 separator waveform No-Go；此时才授权 V41b 固定 tracker、只替换 separator。

## 9. V41-P4：Qwen 候选投票/选优

只有 P3 证明候选池存在外部 CER 互补，才启用 Qwen。

### 9.1 调用条件

Qwen 只在以下条件同时满足时调用：

- acoustic presence 已接受；
- 至少两个候选通过目标身份归属；
- 候选文本不一致；
- acoustic source selector 处于预注册灰区；
- 总触发率不超过30%。

### 9.2 输入与输出

输入只含候选 ID、候选文本、预测自身的重复/非法字符/ASR 置信摘要和粗粒度声学可信等级。Prompt 只说明智能家居候选选优，不提供 pos/neg、参考文本、CER、目录、人工试听或 oracle winner。

输出固定：

```json
{"winner_id":"cand_02","confidence":0.83,"abstain":false}
```

第一版禁止自由生成、拼接或改写文本。

### 9.3 P4 对照与门

| 候选 | 说明 |
| --- | --- |
| Q0 | acoustic selector | 不用文本 LLM |
| Q1 | 加权 MBR/ROVER | 非生成文本基线 |
| Q2 | Qwen3.5-2B candidate-ID reranker | 主挑战者 |

Qwen prompt、解码参数、confidence/abstain 阈值只在外部 calibration 冻结。test 上 Q2 必须满足：

- 相对 Q0/Q1 的 CER 改善在 paired bootstrap 中方向为正；
- 不得翻转声学 REJECT；
- 不增加 false accept；
- 解析失败、超时、低置信均回退 V5 原决策；
- 若无显著净增益，删除 Qwen，不影响 acoustic tracker 候选继续评估。

## 10. Dataset A shadow 与 Dataset B

只有 P1-P4 的固定链路在 untouched external test 全门通过，才允许一次 Dataset A shadow：

1. 准备中性 manifest；
2. 无标签 raw 推理；
3. 封存预测、模型哈希、协议、运行参数和禁止字段审计；
4. 最后一次性 join A 标签评估；
5. A 结果不得反向调整 threshold、tracker、Qwen 或 source selector。

A 最低诊断门沿用：

- 相对 V5 绝对 CER 改善 `>=0.03`；
- RR `>=0.92`；
- 等权质量显著提高；
- 2000次 paired speaker-cluster bootstrap 的95% CI方向一致；
- 报告每个新增误放换回的错误字符。

通过 A 只说明固定候选值得进行一次赛方 B 探索；Dataset B 才是泛化结论。

## 11. 效率与 L20 验收

研究阶段可以批量提取 embedding，但最终必须在 L20 46GB、batch size 1 测：

- 端到端 RTF；
- P50/P95；
- 峰值 VRAM；
- 峰值 RSS；
- overlap detector、separator、第二 embedding、第二次 FireRed 和 Qwen 的触发率。

级联建议：

```text
V5/低成本声学探针
  |-- clean/high-margin：不分离，不调用 Qwen
  `-- overlap/identity gray：separator + tracker
         |-- 单一可信候选：直接 ASR
         `-- 多个可信候选：Qwen rerank
```

复杂路径总触发率目标 `<=30%`。质量未通过前不以 batch=32/512 的研究吞吐冒充官方效率。

## 12. 实现、receipt 与回退要求

若授权实现，新建隔离文件：

- `configs/v41_enrollment_anchored_tracker_protocol.json`；
- `src/v41_enrollment_anchored_tracker.py`；
- `tests/test_v41_enrollment_anchored_tracker.py`；
- `outputs/v41_enrollment_anchored_tracker/`。

每阶段使用单写者、可恢复 checkpoint 和原子 receipt：

- `V41_P0_ENGINEERING_RECEIPT.json`；
- `V41_P1_ENROLLMENT_BANK_RECEIPT.json`；
- `V41_P2_TRACKER_DEV_FREEZE_RECEIPT.json`；
- `V41_P2_UNTOUCHED_TEST_RECEIPT.json`；
- `V41_P3_ASR_RAW_SEAL_RECEIPT.json`；
- `V41_P4_QWEN_SELECTOR_RECEIPT.json`；
- 对每个失败阶段写独立 `NO_GO`，不覆盖历史。

`experiment_matrix.csv` 至少记录 commit、dirty diff、seed、数据/模型 SHA256、窗口、hop、emission/transition、presence 阈值、CER、RR、身份、覆盖、switch、统计检验、RTF、显存、RSS和裁决。

容错：

- 单条 separator/tracker/ASR/Qwen 异常：该条回退 V5；
- 全局候选不可用：原子切回 V5；
- target path 不可信：保持声学拒识，Qwen 不得救援；
- 不产生半行 JSON、错位 ID 或未封存的部分提交文件。

## 13. 执行顺序与停止条件

```text
P0 工程回归
  -> 新外部数据容量/来源门
  -> P1 enrollment bank
  -> P2 sequence tracker
  -> P3 waveform + ASR
  -> P4 Qwen reranker
  -> batch=1 L20 efficiency
  -> 一次冻结 A shadow
  -> 最多一次 B 探索提交
```

立即停止并写 No-Go 的条件：

- 新外部数据不能满足 speaker/source 隔离；
- P1 无法可靠覆盖污染 wake 的目标轨；
- P2 继续出现高纯度、低覆盖，或负样本 CP 门失败；
- P3 tracker 波形相对原音频 FireRed 无 CER 收益；
- P4 Qwen 无显著净增益或增加误放；
- batch=1 成本使效率分不可接受；
- 任何阶段发现 A 标签、参考文本、目录类别或人工标注进入在线特征。

## 14. 当前保护状态

计划落盘时，不启动下载、训练、推理或 Dataset A 访问。正式 V5 仍为：

- CER：`3748/9512 = 0.3940285955`；
- RR：`441/474 = 0.9303797468`。

保护文件必须继续保持：

| 文件 | SHA256 |
| --- | --- |
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` |

V41 在外部身份、presence、CER、统计、效率和容错门全部通过前，不得替换正式默认。

