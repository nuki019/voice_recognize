# V29-P1b6 48 条 smoke 结果与路线转向

## 决策

`accepted_replace` 不扩展到 1800 条：它通过了工程完整性门，但在当前外部 exploratory smoke 上造成明确 CER 退化。正式 V5 不变，Dataset A 仍不授权。

这不是“V5 + FireRed 整体失败”。结果反而把联合识别应当发生的位置定位得更清楚：V5 已接受时应该优先保留 V5；FireRed 的主要潜力出现在 V5 已拒识的正样本中，但必须有高精度目标说话人 gate 才能安全救援。

## 工程门结果

- 48 条，六种条件各 8 条。
- 中性 raw manifest 无 split、condition、target_present、reference、label 或 CER。
- V5 core 明确禁用 `commands_from_dev.txt`。
- FireRed 48/48 成功，无异常行。
- V5 与联合候选接受/拒识 mask 错位数为 0。
- RR 保持 `0.9375 -> 0.9375`。
- 正式 `src/infer.py`、`run_final.ps1` 和 V5 配置哈希未变。
- Dataset A 音频推理 0 次，标签 join 0 次。

FireRed batch=1 smoke：P50 约 0.445 秒，P95 约 0.713 秒，峰值 allocated VRAM 约 2312 MB，峰值 reserved VRAM 2546 MB，进程 RSS 约 9200 MB。V5 core RTF 约 0.0797。两者是分开运行的工程资源数据，不能写成最终联合端到端效率。

## 质量结果

32 条正样本合计 317 个参考字符：

| 候选 | 错误字符 | CER |
|---|---:|---:|
| V5 core no-A-lexicon | 158 | 0.4984 |
| accepted_replace | 240 | 0.7571 |

在 20 条 V5 已接受正样本上：

- V5：27/186，CER 0.1452；
- FireRed：248/186，CER 1.3333；
- 逐样本 oracle 选择 V5/FireRed：26/186，CER 0.1398；
- FireRed 只改善 1 条，伤害 14 条，另外 5 条不变或文本相同。

因此即使存在一个完美的 accepted-subset selector，这个小样本上也只少 1 个错误字符，收益远小于无条件替换带来的风险。`learned_text_selector` 暂时降为次优先级。

## 真正有价值的区间：V5 rejected

12 条 V5 误拒正样本共 131 个参考字符：

- V5 空输出：131 个错误字符；
- FireRed raw：64 个错误字符；
- 若只看正样本并把 FireRed 用于这些 rejected 行，整组正样本理论 CER 可从 `158/317=0.4984` 降到 `91/317=0.2871`。

收益主要来自：

- `wake_non_target_louder_command_clean`：68 -> 29 错误字符；
- `wake_contamination_command_overlap`：48 -> 21；
- `command_target_non_target_overlap`：15 -> 14。

但 15 条 V5 已正确拒绝的负样本上，FireRed 15/15 都输出非空文本。无条件 rescue 会把这 15 条全部变成 false accept，使本 smoke 的 RR 从 0.9375 变成 0。因此 rescue 的核心不是 ASR，而是“精确判断命令里是否存在唤醒人”。

## 为什么 P1b5 gate 还不能直接接上

把现有 P1b5 A2 selected gate 回放到这 27 条 V5 rejected 样本：

- 12 条 rejected 正样本救回 0 条；
- 15 条 rejected 负样本新增误放 0 条；
- 整体 CER 和 RR 都不变。

这与 P1b5 的正式结论一致：A2 很保守，但复杂正样本 recall 崩溃，不能释放 FireRed 的 rescue 潜力。

## 下一步路线

优先级改为：

1. `keep_v5_when_accepted`：V5 已接受一律保留 V5 文本，FireRed 只作为诊断候选。
2. `high_precision_rescue_when_rejected`：只在 V5 rejected 中研究救援；输入是 V5 的 speaker score、calibrated score、segment evidence、拒识原因，加上 whole-wake/A0 相似度、identity margin、FireRed 文本自检和音频重叠特征。
3. `enrollment_conditioned_multitrack`：仅对 overlap 灰区触发，先做目标说话人选轨，再比较各轨 ASR；不重复普通无条件 MossFormer2。
4. 新外部确认集：任何 rescue 阈值/选择器都必须在新 calibration 冻结，在 speaker-disjoint evaluation 上验证；P1b5 calibration 只做工程特征筛查。

下一轮最小实验不是再跑 1800 条 FireRed，而是先对现有 48 条生成无标签、去敏的 V5 中间量表，检查 rejected 正负样本能否形成可解释的高精度 Pareto。只有出现“负样本零/极低新增误放，同时稳定救回正样本”的区间，才扩到 1800 条 exploratory。

## AISHELL-1 状态

既有 P1b3m 官方镜像 egress gate 已冻结为 No-Go：三个官方镜像实测约 9–20 KB/s 或证书失效，旧 503,808-byte partial 被协议明确冻结为不得恢复/修改。当前不能把“恢复下载”写成已开始。确认性数据的下一步是寻找新许可明确的高速副本、本地物化副本或新外部语料，并另立 source gate。
