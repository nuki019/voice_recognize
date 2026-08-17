# XH-202615 Codex 监督交接

> 快照时间：2026-08-13  
> 适用对象：下一位负责审证、规划和下达 `/goal` 的 Codex 监督代理  
> 不适用对象：Luna Max 实验执行代理

## 0. 文档边界

本文件只交接监督层上下文，不复述 Luna 的实验实现、数据构造、运行命令或长任务恢复方法。Luna 的执行协议应继续放在独立 prompt/receipt 中，两者不得互相覆盖。

下一位 Codex 的职责只有四项：

1. 读取最新冻结 receipt，判断证据等级和 Go/No-Go。
2. 防止 Dataset A 标签泄漏、后验调参和默认提交链路被静默修改。
3. 根据已完成证据选择下一条最小、可证伪路线，并给 Luna 一条明确 `/goal`。
4. Luna 返回结果后只做审计与裁决，不替 Luna 重跑实验。

## 1. 当前一句话状态

`V28r top2_mean` 已在 untouched external test 上正式 No-Go：FPR 统计门通过，但目标召回严重不足；不得进入 `full_gate_guarded` A shadow，也没有产生新的正式 CER/RR。当前唯一可提交方案仍是 V5：

```powershell
.\run_final.ps1 -Profile v5_post_block
```

当前没有 V28/V28r 进程在运行。

## 2. 冻结事实

### 2.1 正式基线与 ASR 上限证据

| 项目 | 冻结结果 | 解释 |
| --- | ---: | --- |
| V5 CER | `3748/9512 = 0.3940285955` | 当前正式口径 |
| V5 RR | `441/474 = 0.9303797468` | 使用 `neg_new.jsonl` |
| V5 正样本误拒 | `312/1364` | 当前 CER 最大结构性损失 |
| FireRed raw 正样本 CER | `2887/9512 = 0.3035113541` | 证明 ASR 仍有约 `9.05` 个百分点空间 |
| V27a 受 V5 掩码后的 CER | 约 `0.3788898234` | 312 条误拒仍被清空，仅兑现约 `1.51` 个百分点 |

关键结论：当前瓶颈不是继续寻找通用 ASR，而是如何在不明显损伤 RR 的情况下救回目标说话人。

### 2.2 Presence gate 证据演进

| 版本 | 外部 test 结果 | 准确结论 |
| --- | --- | --- |
| V28 固定 max-window | target-only `0.971875`；complex `0.767708`；FA `3/640`；CP 上界 `0.012070` | 固定 V27h max-window full gate No-Go |
| V28 旧规则族协议 | 因过严的全局噪声文件不复用要求，所需 `1920` 个独立噪声文件而可用仅 `1019` | 协议容量 No-Go，不是规则质量 No-Go |
| V28r 受控噪声复用 | top2_mean；target-only `0.890625`；complex `0.634375`；FA `1/640`；CP 上界 `0.007391`；identity `0.974219` | 规则质量 No-Go，不进入本协议 A shadow |

V28r 六条件中，目标召回分别为：

- `target_only = 0.890625`
- `target_plus_non_target = 0.671875`
- `target_plus_noise = 0.759375`
- `target_plus_non_target_plus_noise = 0.471875`

这说明身份判定在“已经检出目标”的条件下尚可，真正失败点是混合场景中的 target presence recall。继续围绕 CAM++ 窗口分数做 max/top-k/相邻窗口阈值微调，已经不太可能同时跨过 FPR 与召回门。

## 3. 当前正式裁决

```text
V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE
```

该裁决的作用域是本轮五种 CAM++/AS-Norm 窗口聚合规则，不应扩大为“所有 enrollment-conditioned 方法均失败”。同时必须遵守：

- 不运行三 profile V28 A shadow。
- 不将 `top2_mean` 用作全量 `full_gate_guarded`。
- 不因同种子 replay 可重复而改写质量门失败。
- 不产生或宣称新的 V28 CER/RR。
- 不修改正式 V5 profile、`src/infer.py` 或 `run_final.ps1`。

## 4. 一级证据索引

证据优先级为：冻结 receipt/raw > sidecar/hash > 派生 Markdown > 对话摘要。

| 证据 | 路径 | 当前 SHA256 / 说明 |
| --- | --- | --- |
| V28r test gate receipt | `D:/XH-202615_V28r_external_rule_family/external_test_gate_receipt.json` | `7DA5C09ED62B139724D14D80C201035930DD94423E896294747FC1B386919D23` |
| V28r dev selection receipt | `D:/XH-202615_V28r_external_rule_family/selection_receipt.json` | `FD19FE710131EDAC14E5195BEAB065745DCA69A54D801F89D2124E616027A9EF` |
| V28r test raw receipt | `D:/XH-202615_V28r_external_rule_family/raw/test/raw_receipt.json` | `ABEB230439D9895A78F5B4168BBFE4DE3F99B36B3D58116C28DAD8BFF2DEA7A7` |
| V28r protocol | `configs/v28r_external_rule_family_protocol.json` | `967E53E28C9B883C43D94E34B029421B9FD7FE5D340304443203885171C3C112` |
| V28r runner | `src/v28r_external_rule_family.py` | `9F935F8BF04E2050B77D0AA9321957CC5895653BC64F3769C6838422CB27A000` |
| V28r 派生报告 | `docs/v28r_external_rule_family_report_2026-08-13.md` | 当前为 `7E370FCD...`，不是一级冻结证据 |
| V28r 补充审计 | `docs/v28r_external_rule_family_audit_2026-08-13.md` | 当前为 `31FEEF93...` |

### 4.1 两个证据治理注意项

1. `external_test_gate_receipt.json` 内记录的初版报告哈希为 `21415C19...`，当前 Markdown 后续补充后哈希变为 `7E370FCD...`。指标没有因此变化，但报告已不是 receipt 当时封存的原字节。以后修正应新增 successor/audit receipt，不得覆盖历史 receipt。
2. 原 gate receipt 的 `deterministic_repeat_exact=false` 来自两次 bootstrap seed 不同。对同一封存 raw 使用相同 seed 的离线 replay 已确认逐条决策和指标完全一致。这个问题应在新协议中修复元数据逻辑，但不能抵消 target-only 与 complex recall 两项独立失败。

## 5. Git 与工作区边界

- 当前 HEAD：`52ea9c09a8a2924bdff81712427bf01df4642a9b`。
- V28/V28r 源码、配置、报告和大量 V25/V27 产物仍未被该 commit 完整捕获。
- 工作区已有大量用户/Luna 产物和修改；不得 `reset`、`checkout --`、批量删除或替用户整理历史文件。
- receipt 中记录 commit ID 只能说明运行时 HEAD，不能说明 dirty diff 已被版本化。若未来需要提交复现包，应单独做 source-only 清单和哈希治理，不能把 Git commit 当成当前全部证据的代理。

## 6. Codex 与 Luna 的职责分离

### Codex 监督代理负责

- 审核输入契约、标签隔离、统计门、资源门和 receipt 完整性。
- 明确候选作用域是 full gate、rescue-only 还是 ASR 替换。
- 控制 A shadow 次数和候选数量。
- 给出 Go/No-Go，并生成下一条 Luna `/goal`。

### Luna 执行代理负责

- 按独立 prompt 实现、运行、恢复和封存实验。
- 生成 raw、receipt、失败样本、统计结果和资源记录。
- 不自行放宽门槛，不自行进入 A，不自行替换默认提交。

Codex 不应复制 Luna 的实现步骤；Luna 也不应替 Codex解释失败为成功。

## 7. 下一位监督代理应作出的决策

### 7.1 立即结案项

先确认 V28r 已关闭，禁止继续在同一 external test 上搜索第六种规则、降低阈值或组合 Pareto 点。那会把 untouched test 变成开发集。

### 7.2 推荐的最小后续路线

V28r 不满足 full-gate 召回门，但其 `1/640`、CP 上界 `0.007391` 表明高置信证据仍可能适合 **rescue-only**，因为 rescue 不要求覆盖全部目标样本，只要求每次新增误接受换回足够多的 CER 字符。

因此下一位监督代理应先做一次书面裁决：是否创建一个独立、预注册、仅含一个候选的 `rescue_guarded` successor shadow。若批准，边界必须是：

- 固定使用外部已锁定的 top2_mean 参数，不在 A 上调阈值。
- 只救援 V5 拒绝样本；不得启用 full gate。
- 中性 manifest -> 无标签 raw -> 封存预测 -> 最后一次解封评估。
- 每新增 1 个负样本误接受，至少净减少 `40.14` 个 CER 错误字符作为工程安全线。
- 最低诊断门仍为 CER 绝对改善 `>=0.03`、RR `>=0.92`、paired speaker-cluster bootstrap 显著。
- 失败后立即写独立 No-Go，不再围绕 A 调整规则。

若监督方认为原 V28r 协议的硬门不允许这次独立 rescue-only shadow，或该单候选 shadow 失败，则停止 CAM++ 标量规则族，转向满足来源、许可证、固定权重和单路 enrollment 契约的 TSE/PSE。不要再扩展普通 ASR、通用分离器、HMM 或窗口阈值搜索。

### 7.3 暂不授权事项

- `full_gate_guarded` A shadow。
- 三 profile 同时 A shadow。
- 在 A 上训练、校准、hard-negative mining 或试听后改规则。
- 使用 `commands_from_dev.txt`、旧 `neg.jsonl`、目录名或 pos/neg 先验。
- 修改正式提交链路或宣称 V28 已改善 CER/RR。

## 8. 新对话最小阅读顺序

下一位 Codex 无需重读全部 V1-V27 历史，按以下顺序即可恢复：

1. `AGENTS.md`
2. 本文件
3. `D:/XH-202615_V28r_external_rule_family/external_test_gate_receipt.json`
4. `docs/v28r_external_rule_family_audit_2026-08-13.md`
5. `docs/v27_final_handoff_summary_2026-08-12.md`，仅在需要追溯候选失败原因时阅读

## 9. 新 Codex 对话启动语

```text
只担任 XH-202615 项目的监督与决策代理，不实现或运行实验。先读取 AGENTS.md、docs/codex_supervision_handoff_2026-08-13.md 和 V28r external_test_gate_receipt.json，确认最新证据范围；然后判断是否批准单候选 rescue_guarded successor shadow，或直接转入合规 enrollment-conditioned TSE/PSE，并给出一条不与既有 Luna prompt 重合的下一阶段 /goal。不得访问 Dataset A、不得修改默认 V5、不得重跑 V28r test。
```

## 10. 不确定项

唯一需要用户/下一位监督方显式裁决的是：是否允许把已外部冻结、但未通过 full-gate recall 门的 `top2_mean` 降格为单候选 `rescue_guarded`，创建一个全新且一次性的 A shadow 协议。除此之外，V28r 的 No-Go、V5 默认状态和禁止 full-gate 的结论均已明确。
