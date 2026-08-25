# XH-202615 多轨 R3 门级因果修复实验计划 v2

日期：2026-08-21  
状态：`DESIGN_ONLY_NOT_RUN`  
证据级别：`REFACTORED_GATE_AWARE_PROTOCOL_NO_NEW_CER_RR`  
独立工作目录：`D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT\`  
正式默认：`run_final.ps1 -Profile v5_post_block`，保持不变  
取代的旧设计：`docs/xh202615_multitrack_r3_wake_registration_repair_experiment_plan_2026-08-21.md`，旧设计被标记 superseded 前的原始内容 SHA256 `E59DFD6B3C2A9552CD2C9AA97737118E107CC1E6A6539272373ACC4CF51F5EF4`

## 1. 重构结论

R2 不是简单地“一个 clipping 阈值太严”，而是把不同量纲、不同作用、不同证据等级的门混在了一起。上游错误删轨后，后面的唤醒覆盖、声纹相似度和连续窗口门只在一小批偏置幸存样本上运行，因此不能直接根据 R2 的通过率判断这些门是否合理。

R3 v2 改成五条原则：

1. **先认证信号接口，再讨论阈值。** 每个数值必须声明所在信号域、单位和计算时点；模型内部张量不得冒充 PCM 波形。
2. **外部 dev 先做无损 trace。** 除形状、长度、NaN/Inf 等技术错误外，不提前永久删除轨道；先把所有门的分数和反事实决定记录完整。
3. **一次只引入一组因素。** 依次验证接口、轨道清洗、wake carrier、command identity，不把四类改动混成一个黑箱候选。
4. **外部数据决定门，A 只做一次封存后的诊断。** 不在 A 上调整 `0.02`、`0.60`、`0.45`、连续窗口数或任何组合权重。
5. **高注册覆盖不是目标本身。** 删除旧计划中未经外部证明的 `1747/1838` A 覆盖硬门；目标是 target-present recall 与 target-absent/wrong-enrollment FPR 的可验证 Pareto。

R2 全部产物继续冻结。R3 不修改 R2 receipt，不覆盖 R2 缓存，不修改正式 V5 文件。

受保护文件始终为 `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml`；E0、E5、E7 均重新核对 SHA256，候选通过全部门前不得编辑。

## 2. 反思：旧计划哪些地方不够严谨

### 2.1 把已证实事实和待验证假设混在了一起

已证实：

- R2 直接调用 `model(tensor)`，绕过 ClearVoice 文件路径的逐文件输入归一化、官方补齐/分段和逐轨输出 RMS 后标定；
- R2 在官方输出后标定前计算 `mean(abs(model_output) >= 0.999)`；
- 原始 1838 个 wake WAV 没有一个达到 2% 削波，而模型输出 peak 中位数为 `11.78`、最大为 `79.52`；
- wake 4954 条候选轨中 2935 条被判 `clipped`；只有一条轨通过的 1029 个窗口中，1028 次删掉的是模型输出 RMS 更强的轨。

尚未证实：

- 完整复现 ClearVoice 接口后一定能恢复正确说话人，而不仅仅是恢复更多轨；
- `phrase_coverage >= 0.60` 本身过严；
- `target_similarity >= 0.45` 本身过严；
- CTC/音素规则一定优于字符规则；
- Dataset A 应当有至少 95% 的非空 wake bank。

v2 不再把这些假设写成既定结论。

### 2.2 `1747/1838` 不是科学准入门

旧计划要求 A 标签解封前 wake bank 覆盖至少 95%。这个数字没有独立外部依据，而且可能鼓励把错误说话人也注册进 bank。高覆盖若换来高误注册，会直接损害 RR。因此 v2 只在 A 前检查技术完整性，不用 A 的无标签覆盖率反推阈值或准入。

### 2.3 外部数据文件预算前后矛盾

旧计划同时写了“每人至少 12 个文件”“每个 split 7200 个案例”“源文件最多使用一次”，三者无法同时满足。v2 改成按 recipe 的实际 source slot 建账：先生成所有 target、wake、command、interferer、noise、RIR 槽位，再验证每个源文件和音频 SHA 的使用次数，而不是用模糊的每人最少文件数代替容量证明。

### 2.4 官方 batch 路径不能想当然

ClearVoice 文件模式会逐文件做 `audio_norm`；当前 tensor batch 路径使用 batch 共享 RMS，异响度样本可能互相影响。源码复核还确认：DataReader 虽返回原幅恢复因子，但 separation 输出为 list，`networks.py` 当前版本不会将该因子乘回；官方 decode 实际把每条输出按归一化输入 RMS 做后标定。v2 以**官方文件模式的单条浮点输出**为参考，不直接把现有 tensor batch 包装当作真值。可晋级 batch 实现必须逐样本复现归一化、补齐/分段、拼接、逐轨后标定和截断，禁止擅自“恢复”到原始输入 RMS。

### 2.5 “删弱轨”也依赖量纲

旧 duplicate/leakage 逻辑使用模型输出 RMS 判断强弱。接口修复后，这个统计的分布会改变；官方逐轨 RMS 后标定会主动抹平轨间 RMS 差。因此 v2 首轮将所有未经外部验证的能量型删轨规则改为 audit-only，不能一边修表示契约一边继续用旧量纲删轨。

## 3. R2 冻结漏斗：只作归因起点

### 3.1 冻结证据

| 产物 | SHA256 |
|---|---|
| `R2_PROTOCOL_FREEZE_RECEIPT.json` | `D33CE791F078EC7229313D0A5D6D2154110281503FF9945537FB920322429E69` |
| `R2_COMPLETION_AUDIT_RECEIPT.json` | `2F3E3CBE570E9E231A4FE4C4F33B804007464EAEB88DD37CC741DCCAE7D35191` |
| `WAKE_ENROLLMENT_BANK_RECEIPT.json` | `8AA1608FBF3262D62D410C1984470295F7BD0E5E8710B3E440F4B756CBA6755C` |
| wake `LOCAL_TRACK_FEATURE_RECEIPT.json` | `0B043C5801258E0FECE072356EC06C33DD98584638AA5674369F846E2423385C` |
| `R2_TOTAL_EVALUATION_RECEIPT.json` | `3A7B3B59D93126886AA4110AEE802D4B609D3B743AE0CDCFBDCC0E514D1B5744` |
| `MECHANISM_ATTRIBUTION.json` | `D07C023BD06454B2CD6D4F9A31A369FF3CC5AF458F8FE18C5FE9C8E69E86247C` |

### 3.2 wake 注册漏斗

| 互斥结果 | 数量 |
|---|---:|
| 无 wake 全局轨 | 679 |
| 有轨，但所有轨 ASR 为空 | 518 |
| ASR 非空，但最大字符覆盖 `<0.60` | 399 |
| target bank 成功 | 242 |

这四项合计 1838。没有样本在字符覆盖通过后仅因 `speaker_stability <0.40` 被挡住，但这是在错误删轨后的条件分布，不证明 `0.40` 已经普遍有效。

### 3.3 command 目标路径漏斗

只看已有 target bank 的 242 行：

| 互斥结果 | 数量 |
|---|---:|
| target path 接受 | 98 |
| 最大 target similarity `<0.45` | 130 |
| 有有效节点但连续支持 `<2` 窗 | 8 |
| command 无可用轨 | 6 |

`target_only` 与 `minus_interferer` 在这 242 行上的接受集合完全相同，说明 interferer margin 不是当前幸存样本的主要拒绝源；它仍需在修复后的外部数据上验证。

这些数字是**条件漏斗**，不能相加解释因果。例如 130 条 similarity 失败是在已经通过错误 wake bank 的 242 条上观察到的，不能外推到修复后的 1838 条。

## 4. 门注册表：每道门必须有类型、单位和证据

实现前必须生成 `R3_GATE_REGISTRY.json`，每个门至少含：`gate_id`、输入信号域、统计量、单位、阈值、动作、校准来源、当前证据状态、失败回退和下游影响。

| Gate | 当前规则 | 信号域/单位 | v2 状态 |
|---|---|---|---|
| `T0_contract` | 16 kHz、shape/length、finite | 文件/张量契约 | 保留硬门，不参与调参 |
| `A0_input_silence` | input RMS `<1e-4` | 原始 float PCM RMS | 暂保留，外部低音量分层验证 |
| `A1_raw_near_zero` | raw RMS `<1e-5` | 未类型化模型输出 | 退役为 audit-only，不能原值迁移 |
| `A2_raw_clip` | `abs(raw)>=0.999` 比例 `>0.02` | 未后标定模型输出比例 | 确认无效，永久取消删轨动作 |
| `S0_activity` | 活动 `<0.15s` 或 `<8%` | 官方后标定波形时间/比例 | 接口修复后外部复核 |
| `S1_duplicate` | wave cos `>=0.985` 且双 embedding `>=0.98` | 波形/声纹相似度 | dev 首轮 audit-only |
| `S2_leakage` | RMS ratio `<0.08` 等 | 混合量纲 | 重新定义后外部验证 |
| `G0_link` | 跨窗 link score `>=0` | 加权 z-score | F1 控制沿用，F2 可外部冻结替代规则 |
| `W0_char` | wake 字符覆盖 `>=0.60` | 归一化编辑相似度 | 仅作接口修复对照 |
| `W_stability` | 双声纹最小稳定度 `>=0.40` | cosine | 外部重新验证，不在 A 调整 |
| `W_top2` | score 差 `<0.12` 保留两轨 | 组合分数差 | 路由门，不是直接拒绝门 |
| `C0_identity` | target similarity `>=0.45` | 双声纹最小 cosine | F1 控制沿用，主规则外部冻结 |
| `C1_interferer` | interferer `>= target+0.03` 拒绝 | cosine margin | 外部验证 |
| `C2_persistence` | 至少连续 2 窗 | 窗口数 | 按音频长度外部验证 |
| `C_top2` | 路径差 `<0.05` 标歧义 | 路径分数差 | 路由门，不直接拒绝 |
| `TXT0_text_overlap` | 编辑相似度 `>=0.80` | 文本相似度 | R3 冻结，不参与声学修复 |
| `TXT1_semantic` | Qwen keep/reject/候选 ID | 冻结 schema | R3 冻结，不翻转声学拒绝 |
| `P0_promotion` | CER/RR/统计/效率 | 候选级指标 | 保留；不是样本删轨门 |

信号对象必须显式分成：

```text
input_pcm
normalized_input
model_output_unpostscaled
official_postscaled_output
serialization_limited_output
```

任何 QA 字段都必须带 `signal_domain`。禁止再使用无域名的 `raw_peak`、`raw_rms` 或 `clipped_fraction` 决定删轨。

## 5. 研究问题与逐因素路线

### RQ1：接口修复是否恢复正确轨，而不仅是更多轨？

比较 `F0_legacy_replay` 与 `F1_representation_safe`。F1 完整复现 ClearVoice 单条契约，并将所有依赖未类型化绝对幅值或强弱关系的清洗降为 audit-only；wake 字符规则、跨窗关联、command identity 与 `D0_p2_text_frozen` 全部冻结。F1 是一个“表示契约修复包”，不把后续门改进混入其中。

### RQ2：输入/轨道有效性与清洗规则是否在正确量纲上具有净收益？

在外部 dev 的无损 trace 上比较 technical-only、外部校准的输入/活动门、双 embedding 重复清洗、加入混合一致性残差的清洗。只有同时提高 carrier retention、且不增加 ghost/泄漏轨错误归属的规则才可进入 `F2a_safe_cleaning`。

### RQ3：wake 注册剩余失败来自内容匹配还是全局轨断裂？

先在同一批保留轨上比较 G0/G1/G2，冻结 `F2b_global_association`；再在同一批冻结全局轨上比较 W0/W1/W2。分别报告“无完整轨”“跨人错误合并”“同人碎裂”“ASR 空”“内容分数低”“身份不稳定”，不能再把它们统称 coverage failure。

### RQ4：command identity 的 `0.45+连续两窗` 是否适配长度和窗口数？

比较固定阈值、长度校正聚合、连续证据/全局簇规则；先满足 target-absent 与 wrong-enrollment FPR，再比较 recall。

### RQ5：逐因素改善能否转化为最终 CER/RR，而不牺牲 RR？

只将接口安全对照和完整外部冻结主候选带入同一次 A shadow。

### 5.1 唯一冻结文本末端

R3a 与 R3b 的共同文本末端写死为 `D0_p2_text_frozen`：采用原协议主候选 `P2_answer_scaffold_binary_or` **从 target ASR 开始的文本流程**，只把输入目标轨替换为相应 R3 声学栈的输出。不得继承 R2 `a2` 的声学接受掩码、target path 决定或分离/关联缓存。

`D0_p2_text_frozen` 固定以下内容：三路 ASR 模型与解码、预测自身的空输出/固有重复/非法字符守卫、完全同文合并、编辑相似度 `0.80` 的高重叠簇、簇内现有候选 ID 选择、回答脚手架独立二元判断、多假设 OR、最终现有候选 ID 选择、source priority、异常回退、prompt、parser、schema 和 reject sentinel。最终只能逐字节复制一个已有 ASR 候选，或输出空；模型生成的回答正文永不作为识别结果。

冻结基线配置为 `configs/multitrack_semantic_r2_protocol.json`，当前 SHA256 为 `7AF6F31D0219622779485BD38130DF9D5DB47DFBE99F5FFC6905BF326AB718A2`。E0 必须重新验证该 hash；E5 还需把抽取后的 P2 文本子配置单独规范化并写入 SHA256。R3 不比较 P1/P3/P4/P5，也不允许因声学栈不同而使用不同的文本规则。

## 6. 接口候选与认证

| ID | 路径 | 用途 |
|---|---|---|
| `I0_r2_raw_direct` | 原始 PCM 直接 `model(tensor)`，再按轨 RMS 归一化 | 冻结故障对照，不晋级 |
| `I1_clearvoice_file_b1_float` | DataReader `audio_norm` + 官方单文件补齐/分段 decode + 逐轨 RMS 后标定，截取写盘前 float；不乘回 DataReader scalar | 参考路径，也是合法质量回退 |
| `I2_clearvoice_tensor_b1` | 当前 tensor-to-tensor batch=1 包装 | 诊断是否与 I1 一致，不自动晋级 |
| `I3_per_item_batched_equivalent` | 每行独立 audio_norm、复现官方补齐/分段与拼接、模型 true batch、逐行逐轨 RMS 后标定 | 通过等价认证后才可用的加速路径 |

I3 不允许使用 batch 共享 RMS。必要的峰值控制在 `official_postscaled_output` 之后，对同一窗口的两条轨使用一个共同 gain；禁止逐样点 clip，也禁止用该 gain 反推轨道质量。

冻结接口记为 `I_certified`：I3 通过全部等价门时取 I3；否则写 `R3_BATCH_ACCELERATION_NO_GO_RECEIPT.json` 并取 I1。I2 永不因“接近”而晋级。I3 失败只代表不能用高 batch 加速，不得把它误写成声学修复失败；只有 I1 本身无法满足 shape/length/finite、确定性或官方输出后标定契约时，R3 才因接口失败停止。

### E1 数据与测试矩阵

- 至少 512 条未使用外部语音窗口；
- 静音、近静音、单人、双人、不同 SIR；
- 输入增益 `{-30,-20,-10,0}` dB；
- 时长 `{0.5,2.0,4.5,6.0,12.0}` 秒；
- batch `{1,8,16,32}`，显存允许时增加 48/64；
- 每条结果在两轨置换后与 I1 对齐。

### E1 硬门

- shape、length、finite 失败为 0；
- I3 对 I1 的 waveform cosine `>=0.999`；
- 官方后标定输出 RMS 相对误差 `<=1%`；
- 最大绝对误差 `<=5e-3`；
- CAM++ 与 ERes2NetV2 embedding cosine `>=0.995`；
- batch 与逐条 I3 的所有技术/活动决定完全一致；
- 不同 batch 组成不能改变同一行的输出；
- `model_output_unpostscaled abs>=0.999` 只记录，永不触发 reject；
- 输入增益变化后，同一内容的 embedding cosine `>=0.98`。

I3 任一等价门失败时写批量加速 No-Go 并回退 I1；I1 自身任一契约门失败才写 `R3_INTERFACE_NO_GO_RECEIPT.json` 并停止。不得通过调大容差、统一 RMS 到固定 0.05 或只比较最终候选文本掩盖接口差异。

## 7. 外部数据与独立性

### 7.1 首选来源

AISHELL-1 SLR33 已物化来源：

- 根目录：`D:\XH-202615_V41e_aishell1_content_selected_tracker\source\`；
- 许可证：Apache-2.0；
- data archive SHA256：`A4A0313CDE0A933E0E01A451F77DE0A23D6C942F4694AF5BB7F40B9DC38143FE`；
- source receipt SHA256：`CD1AED8F13693671D53C818AD625ECCE121FBBC837ADED80D290F40F90585CA7`；
- train speaker：340。

V41e 已使用 60 个 dev speaker 和 48 个 test speaker；E0 又确认 V41g 随后使用了 48 个与 V41e 不相交的 fresh-test speaker。两轮 AISHELL-1 历史并集为 156 speaker，因此 R3 当前最多只能从剩余 184 speaker 中选人。旧版“只排除 V41e 后还剩 232 speaker/82094 WAV”仅是过时的中间容量提示，不得用于 R3 划分；必须以全局历史排除账本和重新计算的 eligible file/source-slot 审计为准。

### 7.2 容量与 source-slot 约束

先重建覆盖 V25b/V27/V28/V29/V30/V41/R2 的全局历史 speaker、basename、audio SHA256 排除账本。随后必须满足：

- 全新 dev 60 speaker、untouched test 60 speaker，speaker 完全不相交；
- dev/test 的源文件、音频 SHA256、噪声文件、RIR 文件完全不相交；
- wake 注册每个 split 6 类 × 600 = 3600 case；
- end-to-end 每个 split 6 类 × 600 = 3600 case；
- recipe 生成器先展开所有 source slot，再验证容量；
- 同一语音源文件在同一 split 的所有 recipe 中最多出现一次；
- 每个 speaker 的 target/interferer 角色和条件分布设上限，防止少数 speaker 主导；
- 所有 recipe 报告独立 speaker 数、独立源文件数、每文件复用直方图和条件分层。

若任何条件无法满足，写 `R3_DATA_INDEPENDENCE_BLOCKED_RECEIPT.json`，Dataset A audio/label access 保持 0，不降低 60+60 或复用历史 test。

### 7.3 条件单元

wake 注册：

1. `clean_single_carrier`；
2. `carrier_plus_interferer_sir_plus5`；
3. `carrier_plus_interferer_sir_0`；
4. `carrier_plus_interferer_sir_minus5`；
5. `two_independent_carriers_same_reference`；
6. `reference_absent_wrong_phrase`。

end-to-end：

1. `clean_target_present`；
2. `wake_contaminated_command_clean`；
3. `command_overlap`；
4. `wake_contaminated_command_overlap`；
5. `target_absent`；
6. `wrong_enrollment`。

wake_text 只来自外部官方 transcript 的真实片段。使用严格 CTC frame-to-waveform 投影获得音频片段，不人工改写、不引入 A 词表或后验同音别名。

## 8. 外部 dev：无损 trace 与逐因素消融

### 8.1 无损 trace

外部 dev 首次推理除 `T0_contract` 外不做不可逆删轨。每条候选轨都继续生成：

- 五个信号域的 peak/RMS/finite/length；
- 活动比例与时长；
- 两轨 waveform cosine、混合重建残差；
- CAM++、ERes2NetV2 embedding；
- 跨窗 link score 和所有可行 global track；
- FireRed wake ASR、CTC 特征和字符/音素分数；
- command target/interferer 分数与连续支持；
- 每道门在各预注册规则下的 counterfactual keep/reject。

产物 `R3_EXTERNAL_DEV_GATE_EVENT_TRACE.jsonl` 和 `R3_EXTERNAL_DEV_COUNTERFACTUAL_MATRIX.parquet` 不包含 Dataset A 字段。

### 8.2 固定因素阶梯

| 因素 | 定义 | 目的 |
|---|---|---|
| `F0_legacy_replay` | R2 接口与全部旧门 | 故障基线，不晋级 |
| `F1_representation_safe` | `I_certified` + 旧 `A0_input_silence` + `CLN0_technical_only`；`A1_raw_near_zero`/`A2_raw_clip`/`S0_activity`/`S1_duplicate`/`S2_leakage` 只记录；`W0_char`/`W_stability`/`W_top2`/`G0_link`/`C0_identity`/`C1_interferer`/`C2_persistence`/`C_top2` 与 `D0_p2_text_frozen` 保持旧定义 | 隔离接口/量纲修复 |
| `F2a_safe_cleaning` | F1 + 外部冻结的输入有效性、活动、重复、泄漏规则 | 测清洗净收益 |
| `F2b_global_association` | F2a + 外部冻结的跨窗关联规则 | 单独测错误合并与轨道碎裂 |
| `F3_wake_carrier` | F2b + 外部冻结 wake carrier 规则 | 修复注册内容/身份 |
| `F4_command_identity` | F3 + 外部冻结 command identity/path 规则；`D0_p2_text_frozen` 仍不变 | 完整声学主候选 |

禁止跳过 F1 直接比较 F0 与 F4 后宣称 clipping 是全部原因。F2a 与 F2b 也必须分别报告，不能合并成一个清洗包。每一级必须报告相对前一级的 carrier retention、错误 carrier、目标路径 recall 和 false accept 增量。

### 8.3 轨道清洗有限规则族

| ID | 定义 |
|---|---|
| `CLN0_technical_only` | 只拒绝 shape/length/NaN/Inf、严格全零轨 |
| `CLN1_activity_dual_embedding` | CLN0 + 外部冻结的 input PCM 静音门和 official-postscaled-output 活动门；重复必须 waveform 与双 embedding 同时支持 |
| `CLN2_mixture_consistency` | CLN1 + 混合重建残差/泄漏证据；不使用未恢复绝对 peak |

若 CLN1/CLN2 不能在 speaker-cluster bootstrap 中同时维持 carrier recall 且减少 ghost/leakage，选择更简单的 CLN0；不得为了“看起来干净”强制删轨。F1 中保留旧 `A0_input_silence` 仅为单因素接口对照；F2a 起是否保留或替换它，只由外部 dev 冻结，不能在 A 上决定。

### 8.4 跨窗关联有限规则族

| ID | 定义 |
|---|---|
| `G0_legacy_fixed` | R2 的双 embedding z-score、wave overlap、activity continuity、gap penalty 与固定 link threshold |
| `G1_dual_embedding_calibrated` | 固定双 embedding/overlap 特征，speaker-disjoint OOF 校准 link 概率；逐相邻窗做确定性一对一匹配 |
| `G2_offline_global_constrained` | 在 G1 分数上做全段受约束聚类；每个局部节点只能归属一次，同窗两轨不得归为同一人，不固定 `K_global` |

G1/G2 与 W/C 学习型规则共用第 8.5 节的 5-fold speaker-disjoint cross-fitting 纪律。选择顺序先约束 cross-speaker merge rate 的单侧 95% CP 上界 `<=0.01`，再要求 same-speaker link recall `>=0.97`，最后最小化每分钟轨道碎裂数；CI 重叠时选择 G0，再选择 G1，不为减少碎裂而容忍跨人合并。

### 8.5 wake carrier 有限规则族

| ID | 定义 |
|---|---|
| `W0_char060_control` | FireRed 整句字符相似度 `>=0.60`，仅作冻结对照 |
| `W1_ctc_calibrated` | token-normalized CTC log posterior、token coverage、blank ratio、对齐跨度、track margin；固定特征的 L2 logistic |
| `W2_ctc_phonetic_hybrid` | W1 + 通用拼音/Latin 音素相似度；不得含 A 别名或 A 词表 |

W1/W2 不再使用旧计划中单一的“按 encoder frame 数归一化 logP”作为充分条件。external dev 的 60 个 speaker 使用预注册的 5-fold speaker-disjoint cross-fitting：每折只在另外四折拟合，在留出 speaker 上产生 out-of-fold 分数；阈值和正则只根据全部 OOF 分数冻结，随后在 60 speaker 上重拟合一次并应用 untouched test。固定 fold hash、seed、特征顺序、正则候选和 tie-break。选择优先级：

1. `reference_absent_wrong_phrase` FPR 单侧 95% Clopper-Pearson 上界 `<=0.01`；
2. clean carrier recall `>=0.97`；
3. SIR `<=0 dB` carrier recall `>=0.90`；
4. 单 carrier 身份准确率 `>=0.98`；
5. two-carrier top-2 recall 最大；
6. CI 重叠时选择更简单的 W1，再次重叠选择 W0。

### 8.6 command identity/path 有限规则族

| ID | 定义 |
|---|---|
| `C0_legacy_fixed` | 双声纹最小相似度 `>=0.45`，连续 2 窗，旧 interferer margin |
| `C1_length_corrected_topk` | 按窗口数校正的 top-k mean + 双声纹一致性 + 外部冻结阈值 |
| `C2_cluster_consecutive` | 全局簇 prototype + 相邻连续证据 + 长度分层阈值 |

任何学习型 C 规则也使用与 G1/G2、W1/W2 相同的 5-fold speaker-disjoint cross-fitting 和 OOF 冻结，不得在同一 speaker 的拟合内分数上选择阈值。

选择优先级：

1. target-absent 与 wrong-enrollment FPR 的单侧 95% CP 上界均 `<=0.01`；
2. clean target-present recall `>=0.97`；
3. complex target-present recall `>=0.90`；
4. target identity accuracy `>=0.98`；
5. speaker-cluster bootstrap CI 重叠时选择更简单规则。

## 9. untouched external test

external dev 冻结后，只在同一个 neutral manifest 上封存两个栈：

| 栈 | 定义 | 地位 |
|---|---|---|
| `X0_interface_control` | F1 的声学栈 + `D0_p2_text_frozen` | 接口归因对照，不自动晋级 |
| `X1_gate_aware_main` | F4 的声学栈 + `D0_p2_text_frozen` | 唯一主候选 |

顺序：中性 manifest → 两栈无角色预测 → 原子 seal → 禁止字段/行数/ID/hash 验证 → **仅一次**连接 external role key。untouched test 的 role key 一旦连接，本轮 test access 计为 1；之后不得改规则、重封候选或在同一 test 上重试。

X1 必须同时满足第 8 节 wake 和 command 科学门；technical error、错位 ID、非有限输出、半行 JSON、未恢复 OOM 均为 0。报告 2000 次 speaker-cluster bootstrap、条件分层和全部 Pareto，而不是只报告选中阈值。

X1 任一科学门失败，写 `R3_EXTERNAL_NO_GO_KEEP_V5_RECEIPT.json`，不得访问 Dataset A。下一轮若修规则，必须重新走 dev 并换一组全新 speaker/file-disjoint test；X0 指标无论好坏都不能替代 X1 的外部准入。

## 10. A 前冻结与一次性 blind shadow

### 10.1 只允许两个 A 候选

| 候选 | 定义 | 用途 |
|---|---|---|
| `R3a_interface_control` | 与 external X0 声学配置一致 + `D0_p2_text_frozen` | 归因接口修复 |
| `R3b_gate_aware_external_frozen` | 与 external X1 声学配置一致 + `D0_p2_text_frozen` | 唯一晋级候选 |

两者唯一允许不同的是前端声学栈；target ASR 及其后的每一个字节级配置都必须引用同一个 `D0_p2_text_frozen` hash。禁止让 R3a 使用 P2、R3b 使用另一条文本链，禁止增加 R3c，也禁止在看到 A 输入漏斗后换规则。

### 10.2 A 前只做技术门，不做覆盖率门

允许检查：

- 1838 行完整、canonical ID 唯一且顺序一致；
- 两候选 prediction/decision trace 行数完全一致；
- raw/seal 中没有 `split/reference/label/cer/pos/neg`；
- 所有模型、代码、配置、外部规则、seed 和输入 hash 一致；
- shape/length/finite、技术错误、未恢复 OOM、缺失 shard 为 0；
- 内部 `abs>=0.999` 从未触发 reject；
- 保护文件 hash 不变。

禁止将 wake bank 覆盖率、target path 接受率、非空输出率与 A 历史结果比较后调整阈值。可记录这些无标签计数，但不得据此新增规则或选择候选。

A 推理阶段只允许读取 canonical ID、wake audio、wake text 和 command audio。禁止读取或派生 `split/reference/label/cer/pos/neg`，禁止用目录名、文件名前缀、manifest 来源推断类别，禁止读取 `configs/commands_from_dev.txt`、人工修正文、参考长度或 A 派生词典。最终统一评估负样本只使用 `datasetA/neg_new.jsonl`，不得退回含重复 ID 的旧 `neg.jsonl`。

### 10.3 唯一合法顺序

```text
准备 1838 行中性 manifest
→ 同时重建 R3a/R3b 的 wake 和 command 全链路
→ 生成两份全量预测和 decision trace
→ 原子封存
→ 验证行数、ID、禁止字段、SHA256
→ 写 ALL_CANDIDATES_VERIFIED_RECEIPT
→ 最后一次连接冻结 A snapshot
→ 统一评价 V5/R2/R3a/R3b
```

A 标签只解封一次。解封后不得修改任何在线逻辑；后验错误分析只能产生下一轮外部协议。

## 11. A 统计与晋级门

统一报告：

- CER、错误字符数、RR、负样本误接受数；
- `0.5*(1-CER)+0.5*RR` 和 80%质量贡献；
- 逐样本 helped/harmed；
- 每一级门的无标签漏斗和解封后的类别分层；
- 2000 次 paired speaker-cluster bootstrap；
- 两个候选相对 V5 的 Holm 校正；
- McNemar 作为附加检验；
- 每个新增 false accept 换回的净错误字符数。

R3b 进入隔离提交工程必须同时满足：

1. 相对 V5 绝对 CER 改善 `>=0.03`；
2. RR `>=0.92`；
3. 等权质量 95% paired cluster bootstrap CI 全部高于 0，Holm-adjusted `p<0.05`；
4. 每个新增 false accept 至少换回 `40.14` 个净错误字符；
5. technical failure、缺行、错位 ID、非法字符、未恢复 OOM 为 0；
6. 保护文件 hash 不变。

R3a 永远只是因果对照，即使 A 指标较好也不能绕过 X1 外部门自动提交。A 通过只说明候选在 A 成立，不证明 B 泛化。

## 12. batch、恢复与效率

- I3 通过认证后，separator 研究初始 batch 32，可升至 64；I3 未通过则质量实验使用 I1 batch=1，不伪造批量等价；
- OOM ladder 固定为 `64,48,32,24,16,8,4,2,1`；
- 每个模型记录 batch histogram、OOM、回退和 batch=1 等价 hash；
- 每 64 行或每 shard 原子 checkpoint，单写者；
- 恢复前验证已完成 shard 的行 ID、配置 hash 和内容 SHA256；
- 单条异常回退 V5，候选全局不可用则原子切回 V5；
- 质量通过后才以真实 batch=1 测 RTF、P50/P95、峰值 VRAM、峰值 RSS；
- 高 batch 吞吐不作为官方效率结果。

## 13. 实现文件与证据产物

新实现文件：

```text
configs/multitrack_semantic_r3_gate_audit_protocol.json
src/multitrack_semantic_r3_gate_audit.py
tests/test_multitrack_semantic_r3_gate_audit.py
scripts/run_multitrack_r3_gate_audit.py
```

核心新产物：

```text
R3_READ_ONLY_AUDIT_RECEIPT.json
R3_GLOBAL_HISTORY_EXCLUSION_LEDGER.json
R3_EXTERNAL_CAPACITY_RECEIPT.json
R3_GATE_REGISTRY.json
R3_INTERFACE_EQUIVALENCE_RECEIPT.json
R3_EXTERNAL_DEV_GATE_EVENT_TRACE.jsonl
R3_EXTERNAL_DEV_COUNTERFACTUAL_MATRIX.parquet
R3_EXTERNAL_RULE_FREEZE_RECEIPT.json
R3_EXTERNAL_TEST_ALL_STACKS_SEALED_RECEIPT.json
R3_EXTERNAL_TEST_EVALUATION_RECEIPT.json
R3_PROTOCOL_FREEZE_RECEIPT.json
R3_P2_TEXT_SUBCONFIG_FREEZE_RECEIPT.json
A_NEUTRAL_MANIFEST_RECEIPT.json
ALL_CANDIDATES_SEALED_RECEIPT.json
ALL_CANDIDATES_VERIFIED_RECEIPT.json
R3_TOTAL_EVALUATION_RECEIPT.json
R3_COMPLETION_AUDIT_RECEIPT.json
experiment_matrix.csv
```

每个失败阶段写独立 `NO_GO` receipt，说明失败门、外部 test 使用次数、Dataset A audio/label access 次数和合法下一步。产物只追加，不覆盖。

## 14. 分阶段执行与停止条件

| 阶段 | 动作 | 通过条件 | 失败动作 |
|---|---|---|---|
| E0 | R2/hash/Git/模型/数据容量审计 | 全部来源可追溯，A access 0 | audit/capacity blocked |
| E1 | I0/I1/I2/I3 接口认证 | I1 契约有效；I3 通过则加速，否则冻结回退 I1 | I1 失败才 interface No-Go；I3 失败仅 acceleration No-Go |
| E2 | external dev 无损 trace | 行/轨/字段完整 | technical No-Go |
| E3 | F0–F4 逐因素冻结 | 规则族有限、选择只用 dev | rule No-Go |
| E4 | untouched external test | X1 全部科学门通过 | keep V5，A access 0 |
| E5 | A 前冻结 | 两候选/hash/seed/统计族固定 | freeze No-Go |
| E6 | 一次性 A blind shadow | 两候选先 seal 后一次解封 | protocol failure No-Go |
| E7 | 统计/归档 | 完整 CER/RR/CI/receipts | keep V5 |
| E8 | batch=1 效率与隔离 profile | 质量先通过、可原子回退 | keep V5 |

## 15. 当前状态

本文件只完成计划重构。尚未创建 R3 v2 config、runner 或测试；未启动外部 dev/test；未重新访问 Dataset A；未产生新的 CER/RR；正式 V5 未修改。下一步若获准实施，从 E0 只读审计和门注册表开始，不直接重跑 A，也不先调任何阈值。
