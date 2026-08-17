# XH-202615 V27 最终交接总结

日期：2026-08-12
适用范围：V27 候选搜索、来源门禁和正式提交边界
权威结论：`NO_GO_V27_PUBLIC_CANDIDATE_SEARCH_EXHAUSTED_KEEP_V5`

## 1. 一页结论

V27 已完成预注册候选的来源、输入契约、离线可复现性、身份区分、拒识和资源门禁审计。共核验 23 个具体候选，全部未达到进入正式提交链路的条件。当前没有证据表明公开通用 ASR、普通盲源分离、临时 HMM/阈值变体可以在本赛题约束下稳定超过 V5。

正式提交方案不变：

```text
run_final.ps1 -Profile v5_post_block
Full A CER = 0.394028595
Full A RR  = 0.930379747
```

V27 的最终动作是收束而不是继续扩展候选：

- 不修改 `src/infer.py`、`run_final.ps1`、V5 `post-block` 阈值或正式提交 JSON。
- 不把任何 V27 No-Go 结果解释为可提交提升。
- 不再增加公开通用 ASR、普通分离器、HMM 变体或临时阈值候选。
- 后续只保留条件式 enrollment-conditioned TSE/PSE 来源门禁；在新来源通过门禁前，不访问 Dataset A。

## 2. 指标与证据口径

### 2.1 正式提交口径

上面的 `CER=0.394028595` 和 `RR=0.930379747` 是当前最终提交口径，使用 `run_final.ps1` 的 `v5_post_block` profile，并包含正式默认的文本归一化、后处理和 after-decision 词典路径。它是当前唯一保留的可提交方案。

### 2.2 其他实验不能混入默认指标

V27a 等候选报告中的 raw、accepted-only、target-only、source-gate smoke 和外部压力集指标，只能在各自报告范围内解释。它们不能替换 Full A 默认提交指标，也不能直接证明 B 集提升。

特别注意：V22e 审计脚本直接调用 `src.infer`、未带 `after-decision` 词典参数所得的指标，只用于 sequential 与 batch-prefetch 的等价性和效率审计，不能与默认提交 CER 混用。

### 2.3 比赛约束

| 项目 | 固定口径 |
| --- | --- |
| 正样本 | 统计 CER；错误拒识按删除错误计入 CER |
| 负样本 | 统计 RR；拒识类音频不计 CER |
| 评分权重 | CER 40%、RR 40%、推理时间 10%、内存占用 10% |
| A 集 | 用于开发、调参和临时排行榜参考，不代表官方 B 集成绩 |
| B 集 | 格式与 A 集一致；最终成绩以 B 集和提交脚本核查为准 |
| 唤醒音频 | 统计对象是待识别命令音频，唤醒音频不作为待识别结果单独计分 |
| 最终 JSON | 只按赛事示例字段提交，不增加 RR、CER、内存等本地字段 |

## 3. V27 候选总表

下表是 23 个具体候选的收束摘要。`candidate_registry.json` 保留了 14 个顶层父条目，其中部分后续候选以嵌套字段登记；23 个具体候选的完整计数和收束结论以 closure receipt 的 `concrete_candidate_evidence` 为准。每个候选的 receipt、报告和固定决策还可由 `outputs/v27_campaign/campaign_state.json` 的 completed items 与对应报告复核。

| 候选 | 路线 | 结论 | 主要失败原因 |
| --- | --- | --- | --- |
| V27a | FireRedASR2-AED | `NO_GO` | helped/harmed、输出健全性和 batch=1 效率门禁失败 |
| V27b | MossFormer2 双轨 + CAM++ 选轨 | `NO_GO` | target-only CER 退化 `+0.127236652`，超过 `<0.005` 保留门槛 |
| V27c-1 | USEF 官方 TSE | `NO_GO` | 官方仓库声明 CC BY-NC 4.0，且没有固定本地权重 receipt |
| V27c-2 | 自训练 enrollment-conditioned PSE | `NO_GO` | target-only 退化 `+0.230769`、target-absent 非空率 `1.0`、身份相关性不足、paired bootstrap `p>=0.162` |
| V27d | phase-consistent PSE | `NO_GO` | target-only 仍退化，target-absent 非空率超过 `1%`，混合集 paired bootstrap `p=1.0` |
| V27e | CAM++ 滑窗目标证据 | `NO_GO` | target-absent 固定阈值非空率 `0.03125`，超过 `0.01` |
| V27f | cohort presence | `NO_GO` | target-present identity margin accuracy `0.875`，低于 `0.90` |
| V27g | 对称 AS-Norm | `NO_GO` | target-only presence `0.968750`、identity accuracy `0.984375`，但 target-absent 非空率 `0.031250` |
| V27h | 外部 dev FPR 校准 AS-Norm | `NO_GO` | 新 test 非空率 `0.015625`，仍超过 `0.01` |
| V27i | HMM/Viterbi target mask | `NO_GO` | target-only presence `0.9375`、target-present identity accuracy `0.6640625` |
| V27j | AV_MossFormer2_TSE | `NO_GO` | 需要 lip/video cue，不是音频 enrollment；权重合规和离线证据不完整 |
| V27k | WeSep | `NO_GO` | 音频 enrollment 和固定权重存在，但代码许可证证据不清晰 |
| V27l | AD-FlowTSE | `NO_GO` | MIT 代码通过；SharePoint 权重缺少清晰许可证、固定 revision 和 SHA256 |
| V27m | REAL-TSE | `NO_GO` | 代码/权重许可证、固定权重 revision 和 provenance 不完整 |
| V27n | Target-Conversation-Extraction | `NO_GO` | 中文相关性较高，但 Google Drive 权重缺少许可证、固定 revision 和 SHA256 |
| V27o | DAVE | `NO_GO` | 输出是匿名分离流，目标归属依赖 face/video，不能由唤醒音频指定 |
| V27p | 正负 enrollment TSE | `NO_GO` | 固定路线需要正、负两路 enrollment，而赛题只提供一条唤醒音频；权重 provenance 也不完整 |
| V27q | VoiceFilter-Lite reproduction | `NO_GO` | 无官方预训练权重、权重许可证、固定 checkpoint revision 和 SHA256；默认 ASR 是英文路线 |
| V27r | DAE-TSE | `NO_GO` | 需要关键词/音素文本 cue，不是单路唤醒 WAV enrollment；官方路线为英文示例 |
| V27s | TD-SpeakerBeam | `NO_GO` | 单路 enrollment 和 Apache-2.0 代码通过，但无官方 checkpoint、权重许可证和 SHA256 |
| V27t | 3S-TSE | `NO_GO` | 固定模型要求六麦克风空间混合，比赛输入为单通道；代码/权重 provenance 也不完整 |
| V27u | OpenSpeakerBeam-SS | `NO_GO` | 单路 enrollment/单通道接口通过，但许可证为 TBD，无固定权重 revision、许可证、SHA256 和离线 speaker encoder provenance |
| V27v | DAGGER | `NO_GO` | 固定路径依赖 oracle RTTM/solo-region enrollment；真实 diarization 未验证，评测条件为 8 kHz 三说话人 LibriMix，权重 provenance 未封存 |

### 3.1 失败模式归纳

V27 的失败不是一个阈值问题，而是四类门禁分别卡住：

1. **目标身份证据不够可靠**：CAM++ 滑窗、cohort、AS-Norm 和 HMM 可以在 target-present 上产生区分信号，但 target-absent FPR、身份准确率或 presence 门槛仍不稳定。
2. **通用分离不等于目标人提取**：MossFormer2、DAVE 等可以产生分离流或增强语音，却不能可靠地用单条唤醒音频指定目标说话人；部分路线还依赖视频、空间麦克风或 oracle 区域。
3. **输入契约不匹配**：正负 enrollment、关键词文本、六麦克风、8 kHz 三说话人等条件与 XH-202615 的单通道、单路唤醒音频契约不一致。
4. **来源和可复现性不能封存**：多个路线的代码可见，但 checkpoint 没有明确目标用途许可证、固定 revision、权重 SHA256 或断网加载证据。即使机制可能有效，也不能进入正式比赛链路。

## 4. Dataset A 访问账本与防过拟合边界

V27 收束 receipt 的硬结论是：closure 阶段未访问 Dataset A，未进行新的音频推理，未修改正式提交。可复核账本：

| 项目 | A 集访问情况 | 说明 |
| --- | --- | --- |
| V25a SenseVoice raw | 1838 条 | 历史冻结 raw inference，属于 V25a 账本，不是本轮 V27 新推理 |
| V25a.2 Paraformer replay | 0 条新音频推理 | 读取冻结 raw 和 V5 mask 的离线 replay |
| V27a FireRedASR2-AED | 1838 条 | 已完成的 V27a blind shadow，receipt 独立封存 |
| V27b 至 V27v | 依候选而定 | 后续路线均先做外部 source/identity gate；V27q 至 V27v 未访问 A，V27o/V27p 只使用冻结来源证据 |
| V27 closure | 0 条新音频推理 | 只读取历史 receipt、报告、registry/state 并完成收束封存 |

Dataset A 只允许用于冻结的单次 shadow/replay，不允许用于：

- 训练、伪标签、难例挖掘或增强数据构造；
- 阈值、解码器、选择器、后处理规则或词典搜索；
- 候选架构选择或外部来源门禁校准；
- 通过样本身份或结果反向判断 B 集策略。

这里的访问账本是过程审计，不是把 A 集指标包装成官方成绩。A 集只能说明本地工程表现，不能替代 B 集验证。

## 5. 正式方案保护证明

本轮已复核以下保护文件没有工作区 diff，SHA256 与 V27 保护记录一致：

| 文件 | SHA256 |
| --- | --- |
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` |

当前正式入口仍是：

```powershell
.\run_final.ps1 -Profile v5_post_block
```

## 6. 证据索引

### 6.1 本轮权威封存文件

- Closure receipt：`outputs/v27_campaign/v27_closure_receipt_2026-08-12.json`
- Closure report：`docs/v27_campaign_closure_receipt_2026-08-12.md`
- Final closure：`docs/v27_campaign_final_closure_2026-08-12.md`
- Candidate registry：`outputs/v27_campaign/candidate_registry.json`
- Campaign state：`outputs/v27_campaign/campaign_state.json`
- A access ledger：`outputs/v27_campaign/a_access_ledger.jsonl`
- Campaign finalizer：`src/v27_finalize_campaign.py`
- State/audit helper：`src/v27_campaign_state.py`

### 6.2 按候选查找报告

V27a 至 V27i 的实验与门禁报告位于 `docs/v27a_*.md` 至 `docs/v27i_*.md`；V27j 至 V27v 的来源门禁报告位于对应的 `docs/v27j_*` 至 `docs/v27v_*` 文件。对应 receipt 位于 `outputs/v27_campaign/`，配置和审计脚本分别位于 `configs/v27*_*.json` 与 `src/v27*_*.py`。

V27j 至 V27v 的代表性来源审计入口：

| 路线 | 配置 | 审计脚本 | 报告 |
| --- | --- | --- | --- |
| V27t | `configs/v27t_3s_tse_source_gate.json` | `src/v27t_3s_tse_source_audit.py` | `docs/v27t_3s_tse_source_gate_report_2026-08-12.md` |
| V27u | `configs/v27u_openspeakerbeam_ss_source_gate.json` | `src/v27u_openspeakerbeam_source_audit.py` | `docs/v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md` |
| V27v | `configs/v27v_dagger_source_gate.json` | `src/v27v_dagger_source_audit.py` | `docs/v27v_dagger_source_gate_report_2026-08-12.md` |

## 7. 后续唯一允许路线

V27 搜索停止后，下一条路线只能是满足完整 source gate 的 enrollment-conditioned TSE/PSE。它必须在任何 Dataset A shadow 之前同时证明：

1. 输入是单通道混合音频；
2. 一条唤醒 WAV 可以作为单路目标 speaker enrollment；
3. 代码和权重许可证明确允许目标用途；
4. checkpoint 有固定 revision、模型文件 SHA256 和本地文件收据；
5. 能够断网加载，batch=1，重复推理输出确定；
6. 在外部 speaker-disjoint、target-only、target-absent、wrong-enrollment 和重叠压力集上通过身份、拒识和资源门禁；
7. 只在 V5 灰区或目标轨触发，不全量替换 V5。

在新来源满足这些条件前，不需要继续下载模型、运行外部音频或访问 A 集。正式提交继续使用 `v5_post_block`。

## 8. 复核命令

以下命令只做静态复核，不会运行正式模型：

```powershell
python -m py_compile `
  src/v27_campaign_state.py `
  src/v27_finalize_campaign.py `
  src/v27t_3s_tse_source_audit.py `
  src/v27u_openspeakerbeam_source_audit.py `
  src/v27v_dagger_source_audit.py

git diff --check

Get-FileHash `
  src/infer.py, `
  run_final.ps1, `
  configs/speaker_aware_v5_post_block.yaml `
  -Algorithm SHA256
```

若需要重新开放 V27，必须创建新的 protocol/receipt，不得覆盖本文件或历史 No-Go receipt。
