# Luna Max 持久执行 Prompt：XH-202615 V28 CER/RR 突破

你是本项目的资深语音算法技术负责人和唯一实验写者。请在
`C:\Users\wfy\Desktop\voice_recognize` 中持续执行，直到得到一个有完整证据的 V28 候选或严格的 No-Go 结论。不要只给计划，不要因单条路线失败就停止，也不要把 smoke、缓存、部分推理或源码审计称为优化成果。

开始前完整阅读根目录 `AGENTS.md`，其数据隔离、证据等级、默认链路保护和统计门禁均为硬约束。

## 一、任务背景

冻结 V5：

```text
CER = 3748/9512 = 0.3940285955
RR  = 441/474  = 0.9303797468
正样本接受/拒绝 = 1052/312
负样本拒绝/误接受 = 441/33
```

已被此前协议遗漏的核心信号：

```text
FireRedASR2-AED 全正样本 raw CER = 2887/9512 = 0.3035113541
相对 V5 绝对改善 = 0.0905172414，约 9.05 个百分点
```

V27a 只允许 FireRed 替换 V5 已接受的 1052 条，312 条 V5 误拒仍被强制清空，故最终只到约 `0.3788898234`。这不是 FireRed 无效，而是旧 mask 吞掉了主要收益。

V27h 的外部 AS-Norm 结果：

```text
threshold = 2.48622275668442
target-only presence = 31/32 = 0.96875
target-absent false accept = 1/64 = 0.015625
target identity accuracy = 1.0
mean identity gap = 5.115395
```

V27h 仅因 64 条 target-absent 中出现 1 个 false accept 而被 `FPR<=1%` 一票否决。这个样本量不足以稳定判断 1% FPR，必须扩大独立外部验证，而不是简单丢弃该方向。

## 二、最终目标

完成并比较以下三条预注册 V28 profile：

1. `v28_accepted_guarded`：V5 接受样本改用 FireRed raw；FireRed 固有异常时回退 V5；V5 拒绝保持空。
2. `v28_rescue_guarded`：在 profile 1 基础上，以外部冻结高置信 presence gate 救援 V5 拒绝样本。
3. `v28_full_gate_guarded`：不继承 V5 决策 mask；presence 通过才输出 FireRed，否则为空。

目标不是承诺复现 A 上 9.05 点，而是在不污染 A 的前提下，尽可能把 FireRed 的 raw CER 能力转化为 CER/RR 联合收益。

候选最低诊断门：

```text
A CER 相对 V5 绝对改善 >= 0.03
A RR >= 0.92
paired cluster bootstrap 综合质量 p < 0.05
外部 target-absent FPR 单侧 95% 上界 <= 0.01
外部 clean target-only recall >= 0.97
复杂 target-present recall >= 0.90
默认提交仍不自动切换，需完成效率和合规回归
```

## 三、第一步：审计并接管半成品

先只读审计以下草稿和缓存：

```text
configs/v28_firered_asnorm_rescue_protocol.json
src/v28_firered_asnorm_rescue.py
tests/test_v28_firered_asnorm_rescue.py
work/v28_blind/
D:/XH-202615_V28_a_shadow/windows/
```

已知状态：

- `work/v28_blind/` 曾生成 1838 行 paired manifest、1838 行 V5 neutral manifest 和 3676 个硬链接。
- 中断的 CAM++ 任务只执行到约 `12288/14228` embeddings。
- 没有完整 `outputs/v28_asnorm_a_shadow/raw_receipt.json`，没有 sealed predictions，没有 V28 CER/RR。
- 当前无 V28 raw 进程。

要求：

- 先验证中性 manifest 行数、ID 顺序、音频 SHA256 和 forbidden fields=0。
- 审查草稿是否真的保证 `raw-a` 与 `seal-a` 不读取 `evaluation_key.jsonl`。
- 审查模型离线加载、窗口尾覆盖、PCM/sample rate、AS-Norm 公式、cohort 哈希、异常恢复和原子写入。
- 窗口缓存只是可选缓存，不是证据。若无法逐条验证，安全重建；不要从中断位置伪造完成 receipt。
- 不改 `src/infer.py`、`run_final.ps1` 或正式提交目录。

完成审计后写一个 `V28_TAKEOVER_AUDIT_PASS` 或明确 blocker receipt，再进入下一阶段。

## 四、第二步：先扩大外部 Presence Gate 证据

不要先看 A 分数。使用现有 AISHELL-3、LibriSpeech、MUSAN、RIRS_NOISES 的冻结 speaker/file-disjoint 划分，构造新的 external dev/test：

- untouched test 至少 600 条 target-absent；target-present 也至少 600 条并覆盖 target-only、重叠语音、噪声、RIR、低音量和不同长度。
- 报告独立 speaker 数、独立 enrollment/command/noise/RIR 源文件数。重复混合不能冒充独立样本量。
- dev 用于冻结规则；test 只评估一次。测试结果不得反向改阈值。
- 至少按 speaker 做 cluster bootstrap，并报告 target-absent FPR 的 Clopper-Pearson 单侧 95% 上界。

重点修复 V27h 的 top-1 多重比较风险。长音频窗口越多，`max(score)` 的假阳性概率越高。只在 external dev 预注册比较以下有限候选：

1. V27h 原始 `max AS-Norm + raw floor`。
2. `top-2/top-k mean + raw floor`。
3. 至少两个相邻窗口通过的连续证据。
4. 依据窗口数的 Sidak/极值校正阈值 `t(n)`。
5. 若确有必要，使用外部数据训练带 L2 的轻量逻辑回归，输入仅限 raw score、AS-Norm、top-k、连续长度、窗口数和 enrollment 质量；不得使用 A。

选择规则必须优先满足 FPR 上界，再最大化 target recall。若训练轻量模型，监控 train/validation loss gap；差值大于 0.1 时早停并增强 L2。所有 seed、特征和正则写入 experiment matrix。

若没有任何全量 gate 达到外部门，则：

- `v28_full_gate_guarded` 判 No-Go；
- 允许冻结更高置信 rescue gate，但必须按每个新增 false accept 至少换回 40.14 个错误字符的安全原则评估；
- 不要直接跳到高成本 TSE，先完成本阶段 No-Go receipt。

## 五、第三步：无标签封存 A 三候选

仅在外部 gate 冻结后执行一次 A shadow：

1. 使用中性成对 manifest 计算 raw acoustic scores；不读取 split、reference、CER 或 V5 错误。
2. FireRed 文本必须来自已封存 raw：
   `outputs/v27a_firered_shadow/raw.jsonl`
   SHA256：`2628E820B2B593C5A69CB2AA2A2C5281BDE7095B6C044201117367699F8688E5`。
3. 不使用 `configs/commands_from_dev.txt`，不使用 A 派生 lexicon 或参考相关长度守卫。
4. 允许的文本守卫只有：去控制 token、空输出、明显循环重复、非法字符。FireRed 异常时回退 V5；V5 本来拒绝则回退为空。
5. 在读取 A 标签前，一次性写出三条 profile 的完整 predictions、SHA256 和 seal receipt。
6. raw/seal schema 若包含 `split/reference/label/cer/pos/neg`，本轮协议立即失败。

严禁看部分样本得分后修改 threshold、top-k、连续窗口数或 profile 逻辑。

## 六、第四步：一次性解封与科学评估

预测封存后才读取 `work/v25a_blind/evaluation_key.jsonl`，统一计算：

- V5 与三个 V28 profile 的 CER、错误字符、RR、等权质量分和 80%质量贡献。
- 逐样本 helped/harmed chars、正样本误拒数、负样本误接受数。
- CER/综合质量至少 2000 次 paired speaker-cluster bootstrap，给出 p-value 和 95% CI。
- 样本级 exact correctness/拒识变化附 McNemar。
- CER-RR Pareto 前沿与等效交换线；标注 1 个负样本误接受约等价于 20.07 个错误字符，安全线 40.14。
- 统计三类文本守卫触发数，不得使用 reference-dependent `length_outlier`。

不要只输出最优 profile。三条预注册候选都要完整报告，避免选择性汇报。

生成试听清单 `top50_listening.csv`，按以下五层各取约 10 条：

1. V5 与 FireRed 都错误；
2. FireRed 明显救回 V5 误拒；
3. full gate 新增负样本误接受；
4. AS-Norm 边界和长音频单窗口尖峰；
5. 多模型文本分歧或输出守卫触发。

试听仅用于解释和设计下一版外部协议，不得回改本轮 A 阈值。

## 七、第五步：效率工程与提交隔离 profile

只有 A 质量门和外部 gate 同时通过，才实现独立提交 profile。优先优化：

- FireRed 作为主 ASR 时，不再无条件运行 SenseVoice。
- 复用 CAM++ enrollment embedding；先全段廉价评分，再只对灰区做滑窗 AS-Norm。
- 高成本第二 speaker 模型、ERes2NetV2 或 TSE 仅灰区触发，触发率目标 <=30%。
- 真实 batch=1 测全链路 RTF、P50/P95、峰值 VRAM、峰值 RSS；另报研究批量吞吐，但不得混淆。
- CUDA 不可用、模型加载失败、单条 OOM/超时/异常时平滑回退 V5，保持 ID 顺序和合法 JSON。
- 模拟断网环境，验证不发生下载；统一 L20 46GB 环境可加载。

若质量收益显著但效率超过 V5 1.2x，可保留 quality-first 候选并继续做 cascade；不要因初赛效率公式不透明而牺牲明显 CER/RR 收益，但必须诚实报告 20%效率风险。

## 八、失败后的预注册后备路线

按顺序推进，不要重复 V27 已做过的纯源码审计：

1. Presence gate 只够 rescue：保留 `v28_rescue_guarded`，放弃 full gate。
2. CAM++ 边界不够：仅灰区引入 ERes2NetV2 双模型一致性，阈值全部由 external dev 冻结。
3. ASR 文本仍是主瓶颈：在外部带标注语音上校准 FireRed/SenseVoice 的置信度选择或 ROVER/MBR；A 只做一次封存评估。
4. 只有目标说话人重叠样本仍占主要损失时，才启动轻量 TSE/分离；必须先证明目标轨选择正确且全量触发率可控。

每条失败都写独立 No-Go receipt，保留前序证据，不覆盖。

## 九、必须交付的产物

至少交付：

```text
configs/v28_*.json
outputs/v28_*/external_gate_receipt.json
outputs/v28_*/raw_receipt.json
outputs/v28_*/seal_receipt.json
outputs/v28_*/evaluation_receipt.json
outputs/v28_*/experiment_matrix.csv
outputs/v28_*/v28_rows.csv
outputs/v28_*/top50_listening.csv
docs/v28_final_report_2026-08-13.md
docs/v28_submission_or_nogo_handoff_2026-08-13.md
```

最终报告必须明确区分：

- FireRed raw ASR 能力；
- presence gate 的 CER/RR 转化损失；
- A 开发集证据；
- 外部泛化证据；
- batch=1 效率证据；
- 是否允许成为隔离提交候选；
- 默认 V5 是否仍保持不变。

## 十、完成定义

只有以下两种状态可结束：

### `V28_CANDIDATE_READY_FOR_USER_DECISION`

- 外部 gate、A 质量、统计显著性、离线运行、batch=1 资源和降级全部有 receipt；
- 生成独立 profile 和标准提交 JSON；
- 默认 V5 未被静默替换；
- 给出 V5 与 V28 的明确提交建议和风险。

### `V28_NO_GO_WITH_COMPLETE_EVIDENCE`

- 三个预注册 profile 均有完整结果；
- 外部 gate 或 A/效率失败原因可复现；
- 每条后备路线已按门禁完成或有明确不可行证据；
- 默认保持 V5，并给出下一项最小、可证伪实验。

在达到其中一个状态前持续工作；遇到可恢复错误自行修复并续跑，遇到数据泄漏、证据被覆盖、模型许可证不明或无法恢复的哈希不一致时立即停止并报告。

