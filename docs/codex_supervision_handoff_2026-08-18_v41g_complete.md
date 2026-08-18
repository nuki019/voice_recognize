# XH-202615 V41g 完成交接（2026-08-18）

## 1. 当前停机状态

- 本轮按用户要求已经停止在 **V41g fresh external test 完成 + 交接**，未启动 V41h、第二套 fresh test、Dataset A 重评或正式提交集成。
- 当前没有仍在运行的 V41/V41g Python 或 GPU 推理进程。
- 正式默认没有变化，仍为 `run_final.ps1 -Profile v5_post_block`。
- `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml` 三个保护文件哈希均未变化。
- Dataset A 本轮音频访问为 0、标签访问为 0；V41g 的训练、阈值选择和 fresh test 均来自外部 AISHELL-1。

## 2. 最重要的结论

V41g 的外部泛化信号很强。预注册主点在 48 名全新说话人、3600 条外部多说话人样本上得到：

- target recall：`2394/2400 = 0.997500`
- false accept：`0/1200`
- empirical FPR：`0.000000`
- FPR 单侧 Clopper-Pearson 95% 上界：`0.00249333`
- clean target recall：`599/600 = 0.998333`
- speaker-cluster bootstrap recall 95% CI：`[0.995008, 0.999170]`
- 目标音色轨道 identity precision：`0.991790`
- 状态：`V41G_FRESH_EXTERNAL_GO`

但这仍然是 **presence gate 外部指标，不是 CER/RR**。本轮没有再次访问 A 标签，因此不能把 recall/FPR 直接改写成 A 或 B 的 CER/RR。最近一次真实 A 指标仍是 V41f：

- CER：`0.3590201850`
- RR：`0.9050632911`
- 等权质量：`0.7730215531`
- 相对 V5：CER 改善 `0.0350084104`，但新增 12 个误接受，RR 下降 `0.0253164557`
- V41f 结论：`V41F_A_SHADOW_NO_GO`

因此当前最准确的判断是：**V41g 明显改善了外部说话人 presence 泛化，值得成为下一版隔离提交候选的门；它尚未证明最终 CER/RR。**

## 3. V41g 做了什么

### 3.1 特征和模型

- enrollment 只使用 wake 文本内容选中的分离 wake 轨。
- 两个说话人骨干：CAM++、ERes2NetV2。
- 每条样本提取 71 维固定特征：两骨干及逐元素最小值的多窗/top-k/阈值命中/相邻窗统计，加内容选轨置信统计。
- 禁止 raw wake speaker score、Qwen、Dataset A 标签、参考文本、CER 和目录类别特征。
- 模型：`StandardScaler + LogisticRegression(C=1, class_weight=balanced, max_iter=3000)`。
- 训练与阈值选择：V41e 外部 calibration 的 60 名说话人，按 enrollment speaker 做 5-fold Group OOF。
- 模型文件 SHA256：`EECD5307B15C16ABBF0383DCFC4B3DEB29145AD5D27D826D3C594C570280363E`。

### 3.2 在看 fresh test 之前冻结的三档阈值

| operating point | 阈值 | 外部 dev OOF recall | OOF FA | OOF FPR | OOF CP95 上界 |
|---|---:|---:|---:|---:|---:|
| `primary_knee_5fa` | 0.6713562244 | 0.992083 | 5/1200 | 0.004167 | 0.008741 |
| `balanced_8fa` | 0.4462028325 | 0.994167 | 8/1200 | 0.006667 | 0.011997 |
| `wide_10fa` | 0.3196842601 | 0.995000 | 10/1200 | 0.008333 | 0.014094 |

主点是预注册决策；另外两档用于响应“门不要太严”的要求，三档在解封 fresh role key 之前一起写入同一个 seal。

## 4. Fresh external test 构造

- 来源：OpenSLR SLR33 AISHELL-1 官方 train 分区，Apache-2.0。
- V41e 已使用 60 名 dev + 48 名旧 test 说话人；V41g 从剩余 232 名 eligible 说话人中确定性选择 48 名新说话人。
- 性别：24 M + 24 F。
- 与 V41e 108 名说话人的交集：0。
- 样本：3600 条，六种条件各 600 条：
  - clean target present
  - wake contaminated + command clean
  - command overlap
  - wake contaminated + command overlap
  - target absent
  - wrong enrollment
- 使用 5088 个唯一源文件，source reuse max 为 1。
- neutral manifest 的禁用字段命中数为 0。
- speaker split SHA256：`CDBA9C5C45DDE0C21F1F0E65A917D805882A995346A3A33984365EA77F92E907`。

## 5. Fresh test 三档结果

| operating point | target recall | false accept | FPR | CP95 上界 | RR presence proxy | equal presence proxy |
|---|---:|---:|---:|---:|---:|---:|
| `primary_knee_5fa` | 0.997500 | 0/1200 | 0.000000 | 0.002493 | 1.000000 | 0.998750 |
| `balanced_8fa` | 0.999167 | 1/1200 | 0.000833 | 0.003947 | 0.999167 | 0.999167 |
| `wide_10fa` | 0.999583 | 1/1200 | 0.000833 | 0.003947 | 0.999167 | 0.999375 |

分条件结果：

- 主点四个 target-present 条件接受数分别为 `599/600`、`599/600`、`597/600`、`599/600`。
- 主点 `target_absent=0/600`、`wrong_enrollment=0/600`。
- balanced/wide 的唯一误接受均来自 `target_absent=1/600`；`wrong_enrollment=0/600`。
- wide 是解封后 equal presence proxy 的诊断最优点，但不能后验替换预注册主点。若未来想推广 wide，应在另一批从未使用的说话人上重新冻结确认。

与 V41e 旧 test 的 `recall=0.978333, FPR=0.004167` 相比，V41g fresh test 的主点更好；但两者使用不同说话人，不能写成严格配对提升。

## 6. 音色追踪附加结果

V41g 的样本级门不直接产生逐窗轨道路径。为满足 identity 审计，seal 后使用纯无标签规则生成诊断路径：每个窗口选择 `min(ERes2NetV2, CAM++)` 对内容选中 enrollment 轨得分最高的 command track。该路径不改变概率或 accept/reject 决策。

- valid target windows：6943
- selected windows：6943
- identity correct：6886
- identity precision：`0.9917902924`
- track switch error：`60/4543 = 0.0132071319`
- 分条件 identity precision：`0.989062` 至 `0.993685`

这证明“分离后音色追踪”已经实际进入评估，不只是做了 presence 分类；但正式 B 推理仍需明确 FireRed 使用 raw command 还是选中 command track 的 ASR 文本。

## 7. 必须披露的解封恢复事件

第一次运行 `evaluate-fresh` 时，代码已经读取 fresh role key，随后才在 identity 附加统计处因缺少 `v41b_neutral_diagnostics.jsonl` 抛出 `FileNotFoundError`，没有生成指标 receipt。

恢复步骤：

1. 保留原模型、三档阈值、概率和 seal，不重跑、不修改。
2. 从已经封存的双骨干 score shard 确定性生成无标签 tracker diagnostics。
3. 用同一个 sealed prediction 重新评估。

因此 presence 指标仍来自解封前冻结且完全未改的预测，科学数值可用；但 fresh role key 实际读取尝试为 2 次，严格“一次 join”协议记账已经突破。最终 evaluation receipt 内的 `fresh_test_role_key_joins=1` 不能单独引用，必须同时引用纠正 receipt。

- attempt-1 failure receipt SHA256：`B1415300CCE4DB242DFE85AB17CB0C5394D54A228024FA54A647878280EDFEB1`
- correction receipt SHA256：`91F99E5E269A8DA202DA5BB324373B689EFD3FD87E3BA8D036504DA344D7F9F6`
- 纠正状态：`METRICS_VALID_AND_SEAL_INTACT_BUT_STRICT_SINGLE_JOIN_ACCOUNTING_BREACHED`

后续报告可以说“预测在解封前封存且未修改”，不能说“评估过程严格只读取一次 role key”。

## 8. 运行与资源证据

本轮是研究批处理，不是官方 L20 batch=1 效率测量，不能拿这些数字申报效率分。

| 阶段 | rows | runtime | peak allocated VRAM | peak RSS |
|---|---:|---:|---:|---:|
| wake separation | 288 | 146.03 s | 7812 MB | 2391 MB |
| wake FireRed content selection | 288 | 132.27 s | 2691 MB | 8790 MB |
| wake ERes embeddings | 288 | 118.50 s | 12337 MB | 9092 MB |
| wake CAM++ embeddings | 288 | 4.66 s | 3694 MB | 9181 MB |
| command separation | 3600 | 1848.38 s | 8026 MB | 9718 MB |
| command ERes scores | 3600 | 1771.43 s | 12615 MB | 3431 MB |
| command CAM++ scores | 3600 | 245.58 s | 3774 MB | 2522 MB |

上述核心阶段合计约 `4266.84 s`（约 71.1 分钟），不含准备、模型 freeze、seal、bootstrap 和解封 identity 评估的小额时间。

## 9. 关键代码与 Git

新增文件：

- `configs/v41g_external_linear_acoustic_head.json`
- `src/v41g_external_linear_acoustic_head.py`
- `tests/test_v41g_external_linear_acoustic_head.py`

提交：

- `7605dee`：V41g 71 维线性声学头、三档阈值、fresh test 协议与 runner。
- `5cbdb17`：补充 seal 后无标签 identity diagnostics 与恢复路径。

测试：

- `13 passed`：V41e/V41f/V41g 定向回归。
- `python -m py_compile src/v41g_external_linear_acoustic_head.py` 通过。
- `python -m src.v41g_external_linear_acoustic_head verify` 通过。

当前分支：`v41-speaker-tracking-sync-20260817`。

未跟踪的 `archive/`、`cross_version_listening_review.html`、`datasetA.zip`、`v30_p0l_separation_listening_review.html` 是用户资产，没有删除或提交。

## 10. 关键外部 receipt

根目录：`D:/XH-202615_V41g_external_linear_acoustic_head`

- head freeze：`models/V41G_LINEAR_HEAD_FREEZE_RECEIPT.json`
  - SHA256 `B591ABB94273F320A7EA6ABF8FC9563E2B939826FEEDCE983BF1DDB0DB26C066`
- fresh prepare：`V41G_PREPARE_RECEIPT.json`
  - SHA256 `CFD24352AC6915BA7FBCEFC45678821F024046BC26E0BAC538C6D5D121645BA5`
- prediction seal：`fresh_test/V41G_FRESH_TEST_PREDICTION_SEAL_RECEIPT.json`
  - SHA256 `54C8C2EC9AFE333195ED219127329CE2D132A760F848F5ED01F7D9A78D85D27C`
- sealed predictions：`fresh_test/v41g_all_operating_points_sealed.jsonl`
  - SHA256 `F7969AC480DD2EB7DAF3FF71D42BB0432AA71523D03D43C4285D45DD6FF45F91`
- evaluation：`fresh_test/V41G_FRESH_TEST_EVALUATION_RECEIPT.json`
  - SHA256 `34FB92D37C0BC38D79DD096BBFF4B1B8E56F8F7BBC871FB3BD59CB53B146FF69`
- attempt-1 failure：`fresh_test/V41G_EVALUATION_ATTEMPT_1_FAILURE_RECEIPT.json`
- role-key join correction：`fresh_test/V41G_ROLE_KEY_JOIN_CORRECTION_RECEIPT.json`
- identity diagnostics：`virgin_test/command/V41G_LABEL_FREE_IDENTITY_DIAGNOSTICS_RECEIPT.json`

## 11. 下一位代理的边界与建议

当前按用户要求暂停，不要自动启动以下工作。

若用户恢复：

1. 不再用 Dataset A 标签选择 V41g 阈值，也不要把 V39 full-A fit 的 `0.904279` 当泛化证据。
2. 预注册主点仍是 `primary_knee_5fa`；wide 只是后验诊断最优，不能静默替换。
3. 若必须恢复“严格 untouched 一次 join”证明，应从剩余未使用 AISHELL-1 说话人再建一批测试，并确保 identity diagnostics 在 seal 阶段生成；不得覆盖本轮 receipt。
4. 若目标是最终 CER/RR，应建立隔离候选：V41g presence gate + guarded FireRed，先明确使用 raw command 还是追踪轨 ASR，再在 B 或合法的一次盲测上评估。不要从 external recall/FPR 反推 CER/RR。
5. 正式路径和默认 profile 在完成真实 batch=1、异常/OOM/V5 fallback、JSON 行完整性和 B 泛化门前保持不变。
6. 若继续做效率，必须另跑 L20 batch=1；本轮研究 batch 的 71 分钟不能冒充官方效率结果。

## 12. 安全复核命令

以下命令只读取已有 receipt，不会重跑 GPU：

```powershell
C:\Users\wfy\.conda\envs\voice-recognize\python.exe -m src.v41g_external_linear_acoustic_head verify
C:\Users\wfy\.conda\envs\voice-recognize\python.exe -m src.v41g_external_linear_acoustic_head freeze-head
C:\Users\wfy\.conda\envs\voice-recognize\python.exe -m src.v41g_external_linear_acoustic_head evaluate-fresh
```

不要执行 `run-fresh` 或 `run-all`，除非用户明确恢复实验。
