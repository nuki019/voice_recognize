# XH-202615 多轨 R3 v2.1 最小因果核执行附录

日期：2026-08-21  
状态：`PREREGISTERED_ADDENDUM_BEFORE_GPU_NO_NEW_CER_RR`  
主协议：`configs/multitrack_semantic_r3_gate_audit_protocol.json`  
主协议 SHA256：`D3E0BF44CF7B452EFA029D4832B126B479B5F6D225D651CF6EA78FEBA0DDEAD7`  
作用：补足 v2 中 `F0_legacy_replay -> F1_representation_safe` 同时改变多项因素、不能严格拆分根因的问题。  
边界：本附录只增加 external-dev 诊断臂，不改变主协议、外部 test 候选、A 候选、文本末端、阈值选择或正式 V5。

## 1. 重新表述问题

R2 的 `1596/1838` 不是“1596 条都在识别唤醒词时失败”，而是 **1596 条没有建立可供 command 阶段使用的 wake enrollment bank**：

- 679 条更早就没有 wake 全局轨；
- 518 条有轨，但所有幸存轨 ASR 为空；
- 399 条有非空 ASR，但最大字符覆盖低于 0.60；
- 只有 242 条完成注册。

因此，旧漏斗把至少四类问题压成了一个“唤醒注册失败”：

1. ClearVoice 输入/输出表示契约错误；
2. `A2_raw_clip > 2%` 在模型内部未后标定张量上误删轨；
3. 其他能量、活动、重复或泄漏清洗继续删轨；
4. 幸存轨的跨窗关联、ASR 内容匹配或身份门失败。

不能仅凭 `1596` 推断唤醒词 ASR 本身是主因，也不能仅凭删掉强轨的统计推断 2% 门是唯一原因。

## 2. 已确认事实与仍待验证内容

### 2.1 已确认，不再拿来调参

- R2 绕过了 ClearVoice 文件模式的逐文件 `audio_norm`、官方补齐/分段、拼接、逐轨 RMS 后标定与截断。
- `A2_raw_clip` 统计的是 `model_output_unpostscaled` 中 `abs(x) >= 0.999` 的比例，不是原始 PCM 是否削波。
- 原始 1838 个 wake WAV 没有一个达到 2% PCM 削波；模型内部输出 peak 中位数约 11.78、最大约 79.52。
- 在 1029 个“只剩一轨”的 wake 窗口中，1028 次被删除的是模型输出 RMS 更强的轨。这说明门在惩罚内部尺度更大的输出，不是在可靠地删除坏轨。
- `A2_raw_clip` 永久失去在线删轨权限，只能保留为 audit 字段；不得通过改成 3%、5% 或 10% 延续同类错误。

### 2.2 仍必须用 external dev 验证

- 单独修复 ClearVoice 接口能恢复多少正确 carrier；
- 单独取消 2% 删轨能恢复多少正确 carrier；
- 两者是否存在强交互；
- 其余 `A1/S0/S1/S2` 清洗门是否仍造成额外损害；
- 恢复更多轨后，跨窗关联、wake 内容匹配和 command identity 是否成为新瓶颈；
- 最终改善是否能在 target-absent/wrong-enrollment FPR 受控时成立。

## 3. 最小修复的精确定义

最小可执行修复 `M_min` 等同主协议的 `F1_representation_safe`：

1. separator 改为通过 E1 认证的 ClearVoice 官方单条等价接口；
2. 只允许 shape、length、NaN/Inf、严格全零等技术错误永久拒轨；
3. `A1_raw_near_zero`、`A2_raw_clip`、`S0_activity`、`S1_duplicate`、`S2_leakage` 全部继续计算，但只记录，不删轨；
4. 跨窗关联、wake 字符规则、speaker stability、command identity/path 和 `D0_p2_text_frozen` 保持 R2 定义；
5. 不修改 `src/infer.py`、`run_final.ps1` 或正式 V5 profile。

这不是“把阈值放宽一点”，而是先恢复正确的数据表示，再取消没有合法物理含义的删轨动作。其余门仍作为冻结对照存在，之后才逐因素重校准。

## 4. 2×2 根因矩阵

在 external dev 的固定 512-case 因果探针上同时回放以下诊断臂：

| 臂 | separator 接口 | 2% 门动作 | 其他 R2 清洗动作 | 用途 |
|---|---|---|---|---|
| `D00_legacy_clip_on` | I0 旧直调 | 硬删轨 | 全部保持 | 冻结故障对照 |
| `D01_legacy_clip_audit` | I0 旧直调 | 只记录 | 全部保持 | 估计旧接口下 2% 门主效应 |
| `D10_official_clip_on` | I1 官方单条 | 故意硬删轨，仅诊断 | 全部保持 | 估计接口主效应及尺度交互 |
| `D11_official_clip_audit` | I1 官方单条 | 只记录 | 全部保持 | 接口与 2% 门联合修复 |
| `D12_minimal_safe` | `I_certified` | 只记录 | `A1/S0/S1/S2` 也只记录 | 实际最小修复 `M_min/F1` |

`D10` 中继续使用 2% 硬门并不表示它重新合法，只是为了测量交互；它永不进入 external test、A 或提交工程。

### 4.1 固定因果探针

- 只从已分配的 external dev recipe 中选择，不新取文件；
- 共 512 case，按 speaker、性别和条件确定性分层；
- 条件固定为：`clean_single_carrier` 128、`carrier_plus_interferer_sir_0` 128、`carrier_plus_interferer_sir_minus5` 128、`reference_absent_wrong_phrase` 128；
- 每个 case 的全部诊断臂使用同一输入、同一轨置换对齐和同一标签；
- 选择规则、row ID 列表和 SHA256 必须在首次 GPU 推理前封存；
- 此探针只用 external dev，不访问 external test 或 Dataset A。

### 4.2 必报指标

- separator shape/length/finite 错误数；
- 每窗保留 0/1/2 轨分布；
- 正确 carrier top-1 retention 与 top-2 retention；
- 错误 carrier/ghost retention；
- 被每道门删除的正确 carrier 数、错误 carrier 数；
- 被删轨的输入 PCM RMS、内部输出 RMS、官方后标定 RMS 分布；
- wake ASR 非空率、字符覆盖通过率和 enrollment 成功率；
- 逐 case 配对差异与 speaker-cluster bootstrap 95% CI。

### 4.3 归因规则

- `D01-D00` 大、`D10-D00` 小：2% 动作是主要直接损害；
- `D10-D00` 大、`D01-D00` 小：接口错误是主要损害；
- `D11` 明显高于 `D01` 与 `D10`：接口与 2% 门存在交互，不能归咎单一因素；
- `D12` 明显高于 `D11`：其余清洗门仍是待修因素；
- 轨保留改善但 enrollment 不改善：瓶颈已转移到跨窗关联、ASR 或 wake 内容/身份门；
- enrollment 改善但 target-absent/wrong-enrollment FPR 恶化：不能把“多输出”当作修复成功。

禁止只报告通过率或只挑有利臂。所有五臂必须成对报告。

## 5. 接口认证先于质量结论

E1 使用至少 512 个外部窗口覆盖静音/近静音、单人/双人、不同 SIR、增益与时长。`I1_clearvoice_file_b1_float` 是参考；`I3_per_item_batched_equivalent` 只有在逐样本等价门全部通过后才能用于研究加速。

- 研究 batch 从 64 开始，OOM ladder 固定为 `64,48,32,24,16,8,4,2,1`；
- 高 batch 必须逐样本归一化，禁止 batch 共享 RMS；
- 同一输入放入不同 batch 组合时输出不得变化；
- I3 任一等价门失败只写 acceleration No-Go，并回退 I1 batch=1；
- 不得为了保住 batch 而放宽 waveform、RMS、embedding 或决定等价容差；
- 官方效率仍只在质量通过后以真实 batch=1 单测。

## 6. 重新排列后的执行顺序

### Stage A：证据与数据独立性

1. 保留现有 E0 audit、gate registry、历史排除账本和 P2 文本子配置冻结 receipt；
2. 完成 dev/test 唯一 source-slot 分配；
3. 验证 60+60 speaker 不相交、每 split 16200 个 path/SHA 唯一、dev/test SHA 交集为空；
4. Dataset A audio/label access 均保持 0。

### Stage B：最小接口和因果核

1. 物化固定 512-case dev 因果探针；
2. 先完成 I1/I3 E1 等价认证；
3. 一次性运行并封存 D00/D01/D10/D11/D12；
4. 只解封 external-dev role key 做配对归因；
5. 写 `R3_MINIMAL_CAUSAL_CORE_RECEIPT.json`，不得写 CER/RR。

### Stage C：完整 external dev

只有 Stage B 技术完整后才物化完整 7200-case dev：

1. F1 表示安全基线；
2. F2a 安全清洗；
3. F2b 跨窗关联；
4. F3 wake carrier；
5. F4 command identity；
6. 文本末端始终是同一 `D0_p2_text_frozen`。

### Stage D：untouched external test

- 只封存 `X0_interface_control` 与 `X1_gate_aware_main`；
- 两栈先无角色预测并原子 seal，再一次性连接 test role key；
- X1 任一科学门失败，本轮 No-Go，Dataset A access 仍为 0；
- D00/D01/D10/D11/D12 诊断臂绝不进入 untouched test。

### Stage E：一次性 A shadow 与效率

- external test 通过后才允许构建 A neutral manifest；
- 只封存 R3a/R3b 两候选，最后一次连接 A snapshot；
- 完整报告 CER、错误字符、RR、误接受、等权质量、配对统计和每新增误接受换回字符数；
- 质量通过后再测 batch=1 RTF、P50/P95、VRAM 和 RSS。

## 7. 最小因果核的停止门

Stage B 只有同时满足下列条件才可进入完整 F2-F4：

1. I1 shape/length/finite 与官方后标定契约全部通过；
2. I3 通过则用于加速，否则已原子回退 I1；
3. 五个诊断臂 512 行全部存在、ID 对齐、没有异常回退或缺失；
4. `A2_raw_clip` 在 D01/D11/D12 中从未触发永久删除；
5. D12 相对 D00 的正确 carrier retention 95% speaker-cluster bootstrap CI 不低于 0；
6. D12 的错误 carrier/ghost retention 没有无界增加，并完整报告 Pareto；
7. 所有结论都来自 external dev，Dataset A access 仍为 0。

若 D12 没有恢复正确 carrier，不继续把计算量投入语义端；先写 `R3_MINIMAL_CAUSAL_CORE_NO_GO_RECEIPT.json`，将瓶颈定位到 separator 能力、轨置换/关联或外部合成契约。若只恢复“更多轨”而非“正确轨”，同样 No-Go。

## 8. 当前已完成的可复用证据

截至本附录冻结前：

- 主协议、v2 计划、R2 receipts、模型、ClearVoice 源码与受保护文件哈希已核对；
- 全新 external dev/test 各 60 speaker，和历史 156 speaker 不相交；
- dev/test 各分配 7200 recipe、16200 个唯一语音 source slot；
- 两个 split 共 32400 个 path 唯一，dev/test audio SHA256 交集为空；
- 每个 split 的 60 位 speaker 均严格使用 270 个 source slot；
- 双 carrier 同 reference 已分配 600 case/split，dev 有 394 个唯一短语、test 有 417 个；
- CTC phrase projection、音频物化、E1、external dev/test、Dataset A 推理与新 CER/RR 均尚未完成。

以上仍只是数据与协议准备，不是质量结果。

