# XH-202615 多轨 R3 非破坏性文本末端附录

日期：2026-08-22  
状态：`PREREGISTERED_BEFORE_FULL_EXTERNAL_DEV_ROLE_KEY_JOIN_NO_NEW_CER_RR`  
配置：`configs/multitrack_semantic_r3_nondestructive_text_terminal.json`  
正式默认：`run_final.ps1 -Profile v5_post_block`，保持不变

## 1. 为什么必须补这个附录

R3 v2 已经取消无物理意义的 `A2_raw_clip` 删轨，但原计划仍把 `D0_p2_text_frozen` 放在所有声学栈末端。已有封存数据证明，这个末端会把“不确定”转换为空输出：R2 P2 在 A 后验诊断中拒绝 `1291/1364` 个正样本，得到 `CER=0.9556349874`、`RR=1.0`。七路扩展池诊断中，E1 与 E2 分别有 168 和 406 条“池内已有零错候选却被清空”的正样本；E1 到 E2 虽减少 77 个负样本误接受，却新增 1907 个正样本错误字符。

这说明继续冻结 P2 的“末端硬拒识权”会重现已经观测到的结构性失败：上游声学身份门辛苦找回目标轨，最后又被文本门无条件清空。该判断使用的是历史、已封存的 A 后验诊断，只用于形成本轮尚未连接 full external-dev role key 前的新预注册协议；不会回写历史预测，也不会在本轮 A 上调参。

## 2. 最小修复

本附录只替换文本末端的一个权限，不改变分离、embedding、跨窗关联、wake carrier、command identity、ASR 模型、ASR 解码或候选来源：

1. 声学身份门拒绝时仍输出空，文本模型不得救援。
2. 声学身份门放行后，先删除预测自身明确无效的候选：空、控制 token、明显循环重复、非法控制字符。
3. 只要还存在至少一个有效 ASR 候选，文本末端必须保留至少一个候选。
4. Qwen 只能选择已有 `candidate_id`；它的 binary keep/reject 只可作为审计或软排序信息，不能删除候选。
5. Qwen 返回 reject、空、越界 ID、非法 schema、超时、OOM 或全局不可用时，按冻结 source priority 回退到现有有效候选。
6. 只有“声学门拒绝”或“所有候选均被预测自身守卫判为无效”两种情况可以输出空。
7. 最终输出必须逐字节复制一个已有候选，模型生成的回答正文永不进入结果。

新末端 ID 为 `D1_acoustic_admitted_nondestructive_selector`。旧 `D0_p2_text_frozen` 只保留为历史故障对照，不再进入 external test、A shadow 或提交工程。

## 3. 为什么不会把 RR 责任偷偷转给文本

RR 的主责任回到可验证的声学身份门：target-absent 与 wrong-enrollment FPR 必须在 speaker-disjoint external dev/test 上满足预注册统计门，失败就不访问 A。文本语义可以帮助在多个合法 ASR 文本之间选择，但不能用“全部清空”制造虚假的高 RR。

因此，后续若 RR 不够，必须修 command identity/presence 证据，而不是再次用末端大面积拒绝正样本来换取 `RR=1.0`。

## 4. 候选一致性与冻结边界

`X0_interface_control`、`X1_gate_aware_main`、`R3a_interface_control`、`R3b_gate_aware_external_frozen` 必须引用同一个 D1 配置 hash。两条外部栈和两条 A 栈只能在声学前端不同，文本末端不得分叉。

冻结前必须满足：

- full external-dev role key access 为 0；
- external test、Dataset A audio/label access 均为 0；
- 配置、本文、实现、测试和两份历史证据的 SHA256 全部写入独立 receipt；
- `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml` 哈希不变；
- 测试覆盖声学拒绝、正常选择、Qwen reject/解析失败回退、全候选无效、越界 ID 和逐字节复制。

本附录不产生新 CER/RR，也不改变已经封存的 Stage-C 轨道或 embedding。
