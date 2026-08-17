# V29-P1b6：V5 + FireRed 联合识别计划

## 结论先行

V5 + FireRed 没有整体失败。已经失败的是“靠 presence gate 救援 V5 拒识”的 P1b5 路线；FireRed 的文本识别能力仍明显强于 V5。P1b6 因此先把问题拆开：第一步只替换 V5 已接受样本的文本，不改变接受/拒识决策；等新外部数据证明可靠后，再研究选择器和多轨救援。

正式默认仍是 `run_final.ps1 -Profile v5_post_block`。P1b6 全部在隔离 profile 中运行，不修改 `src/infer.py`、`run_final.ps1` 或正式 V5 配置。

## 三条路线和顺序

### 1. accepted_replace（现在执行）

- V5 接受：优先输出通过文本守卫的 FireRed 结果。
- FireRed 为空、异常、含非法控制字符或明显循环重复：回退 V5 文本。
- V5 拒绝：仍输出空文本。
- 因 V5 掩码逐条保持不变，理论上 RR 完全不变；实验中还要做字节级决策一致性检查。

这是低风险、最容易先拿到 CER 收益的候选。它不解决 V5 的 312 条误拒，因此上限低于 FireRed 全正样本 raw CER，但足以验证联合识别是否值得继续。

### 2. learned_text_selector（新外部数据到位后）

只在 V5 已接受样本内选择 V5 或 FireRed。允许使用两模型预测长度、重复率、非法字符、两预测间编辑距离、音频时长/质量、重叠特征和说话人 evidence；严禁把参考文本、参考长度或 CER 当在线特征。

选择器必须在新的外部 calibration 训练，在 speaker-disjoint evaluation 上一次验证。模型限定为小型正则化逻辑回归或同等可审计模型，不能在 Dataset A 上调参。

### 3. enrollment-conditioned multitrack rescue（远期）

多说话人重叠确实是主要错误来源，但普通无条件 MossFormer2 双轨分离已经在 V27b 显示 target-only CER 退化约 0.127，不能重复。后续只考虑：

- 用唤醒音频作为 enrollment 的 TSE；
- 每轨独立识别后，用目标说话人证据选轨；
- 仅在外部确认集证明“目标保真 + 复杂场景改善 + 负样本安全”后，才允许救援 V5 rejected。

## 数据和证据等级

P1b5 calibration 的 1800 条已经解封，只能做 exploratory engineering。首轮从六种条件各取 8 条，共 48 条，用于检查：行序、无禁用字段、V5/FireRed 可运行、文本守卫、逐条回退和 batch=1 资源。

真正的确认性证据必须来自新的许可明确、speaker-disjoint、file-disjoint 外部语料。AISHELL-1 官方镜像的既有 P1b3m egress gate 已冻结为 No-Go，实测只有约 9–20 KB/s，且旧 503,808-byte partial 明确不得恢复或修改。因此本轮不会越过冻结 receipt 强行续传；需要新建数据源路线或获得本地/高速合规副本。

只有一个唯一候选通过新外部门后，才允许在 Dataset A 做一次 shadow。A 不用于训练、阈值搜索、选择器选择或多轨规则选择；最终泛化证据仍是赛方隐藏 B。

## 当前执行阶段

1. 冻结本协议与父证据哈希。
2. 生成 48 条中性 manifest 和单独 reference key；raw 阶段只读中性 manifest。
3. 运行 `v5_core_no_a_lexicon`，明确它不等同于含 A 派生 lexicon 的正式 V5 文本后处理。
4. 运行 FireRedASR2-AED batch=1 raw，支持逐条异常回退并写资源 receipt。
5. 最后解封 exploratory key，比较 V5 core 与 `accepted_replace` 的 CER、错误字符、helped/harmed 和逐条件变化。
6. smoke 通过后才扩展到 P1b5 calibration 的完整 1800 条；该结果仍只用于设计确认性协议。

## 准入门

- `accepted_replace` 的 V5 接受/拒识掩码必须 100% 一致。
- FireRed 任一单条失败不得导致任务崩溃或 ID 错位，必须回退 V5。
- 新外部确认集上绝对 CER 至少改善 0.03，paired speaker-cluster bootstrap 2000 次的 95% CI 方向一致。
- 质量门通过后再测真实 batch=1 RTF、P50/P95、峰值 VRAM 和 RSS。
- Dataset A 前只允许冻结一个候选，且 `LABEL_ACCESS_STARTED` 必须在读取 key 前原子落盘。

## 明确不做

- 不用 Dataset A 调参或挖 hard cases。
- 不读取 `configs/commands_from_dev.txt`。
- 不用人工试听评论构造在线规则。
- 不把 P1b5 calibration smoke 写成确认性提升。
- 不修改或恢复 P1b3 的 503,808-byte AISHELL-1 partial。
- 不把普通无条件分离重新包装成新路线。
