# XH-202615 V28 外部 Presence Gate 最终报告

## 1. 结论

本轮结论为：

```text
V28_NO_GO_WITH_COMPLETE_EVIDENCE
NO_GO_V28_FULL_GATE_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT
```

V28 的外部 Presence Gate 已完成唯一一次 raw 推理、封存、标签关联和独立门禁评估。target-only 识别通过，但复杂目标人混合场景的 presence recall 明显不足，target-absent 的经验 FPR 虽低于 1%，其 Clopper-Pearson 单侧 95% 上界仍高于 1%。因此不进入 V28 A shadow，不改变正式提交，不继续增加通用 ASR 候选。

正式提交仍保持：

```text
run_final.ps1 -Profile v5_post_block
```

## 2. 协议边界

- 本轮只使用 AISHELL-3 SLR93、MUSAN 和 RIRS_NOISES 构造的外部 test。
- 外部 test 共 1920 条，每个预注册条件 320 条。
- target-present 共 1280 条，target-absent 共 640 条。
- 新的语音源文件与 V27 blocked recipe/file-disjoint；语音源文件在本轮内部不复用。
- MUSAN 官方 test 池较小，按冻结协议允许确定性复用；RIR 复用情况已写入冻结 receipt。
- 未读取 Dataset A，未导入 `src.infer`，未修改 `run_final.ps1`、V5 配置或正式提交 JSON。
- V27h 的 AS-Norm threshold `2.48622275668442` 和 raw score floor `0.34` 未重新搜索、未校准。

## 3. 固定实现

数据流为：

```text
外部 enrollment + 外部混合音频
  -> CAM++ embedding
  -> symmetric AS-Norm
  -> 0.8 s window / 0.4 s hop
  -> max-window presence evidence
  -> frozen threshold evaluation
```

模型为 `damo/speech_campplus_sv_zh-cn_16k-common`，revision `v1.0.0`。raw 推理使用 batch size 32；这只是外部门禁的研究批处理，不代表比赛提交的 batch=1 效率。

## 4. 门禁结果

| 指标 | 结果 | 门禁 | 结果 |
| --- | ---: | ---: | --- |
| 外部 test 总数 | 1920 | 1920 | 通过 |
| target-absent | 640 | >= 600 | 通过 |
| target-absent false accept | 3/640 | 记录全部 | 诊断 |
| target-absent 经验 FPR | 0.0046875 | 诊断 | 不是最终门禁 |
| target-absent CP 单侧 95% 上界 | 0.0120701613 | <= 0.01 | **失败** |
| target-only recall | 311/320 = 0.971875 | >= 0.97 | 通过 |
| target-present recall | 1048/1280 = 0.818750 | 记录 | 诊断 |
| complex target-present recall | 737/960 = 0.767708 | >= 0.90 | **失败** |
| exact repeat smoke | true | true | 通过 |
| speaker/file disjoint | true | true | 通过 |

按条件拆分：

| 条件 | 通过数 | 总数 | recall / FPR |
| --- | ---: | ---: | ---: |
| `target_only` | 311 | 320 | 0.971875 |
| `non_target_only` | 3 | 320 | 0.009375 FPR |
| `noise_only` | 0 | 320 | 0.000000 FPR |
| `target_plus_non_target` | 273 | 320 | 0.853125 |
| `target_plus_noise` | 257 | 320 | 0.803125 |
| `target_plus_non_target_plus_noise` | 207 | 320 | 0.646875 |

speaker-cluster bootstrap 使用 28 个 speaker cluster、2000 次重复：

- target-present recall 95% CI：`[0.7900313439, 0.8449243770]`。
- target-absent FPR 95% CI：`[0.0000000000, 0.0100510958]`。

## 5. 失败原因判断

这不是 CUDA、确定性、数据隔离或 raw 封存失败。主要失败集中在复杂混合条件：

1. 纯目标人条件达到 `0.971875`，说明 enrollment、CAM++ 加载和基本身份匹配链路可工作。
2. 加入非目标语音后 recall 降至 `0.853125`；加入噪声后降至 `0.803125`。
3. 同时存在非目标语音和噪声时 recall 进一步降至 `0.646875`，说明当前 CAM++ 滑窗证据仍在观察混合信号，而不是稳定提取 enrollment 对应的目标轨。
4. target-absent 只有 3 个经验误接受，但在 640 个样本下，统计上界为 `0.0120701613`，不能宣称满足 1% FPR 要求。

因此，当前证据支持“需要目标说话人提取或更强的 enrollment-conditioned source evidence”，不支持继续通过调通用 ASR、调 V5 阈值或扩大 max-window 规则解决。

## 6. 运行资源

| 项目 | 结果 |
| --- | ---: |
| 唯一音频数 | 16500 |
| 窗口数 | 12660 |
| CAM++ 模型加载 | 7.065731 s |
| raw 推理总耗时 | 474.803766 s |
| CUDA peak allocated | 81.727 MB |
| CUDA peak reserved | 152.000 MB |
| RSS | 1898.723 MB |
| batch backend | CAM++ batch supported |

上述资源结果属于外部门禁 batch=32 运行，不能直接替代比赛 batch=1 评测。

## 7. 封存证据

外部根目录：`D:\XH-202615_V28_expanded_external_presence_gate`

- `protocol_freeze_receipt.json`
- `materialize_receipt.json`
- `smoke_receipt.json`
- `raw/raw_receipt.json`
- `raw/campp_asnorm_raw.jsonl`
- `external_gate_receipt.json`
- `evaluation/evaluated_rows.jsonl`
- `evaluation/failure_rows.jsonl`
- `evaluation/target_absent_false_accepts.jsonl`
- `no_go_receipt.json`
- `experiment_matrix.csv`
- `top50_listening.csv`
- `listening_50/`

关键 SHA256：

| 文件 | SHA256 |
| --- | --- |
| raw `campp_asnorm_raw.jsonl` | `CC66E77BD701B12E7EC2863B1BD363624CD7BEF7F3E0028109F8CCA422C89942` |
| raw receipt | `ECE6E8FB4CDE80EF6404F0BA856CF49758A516BA7457DB5C0251E009D81B0B66` |
| external gate receipt | `0C874C7394D2D9EA76DB42B07A88494DC4A542E82451E590A74F6030840C9CC1` |
| no-go receipt | `4D09E33E69DE96DB2EA9EC4CEDEA59500B531C3C68E1B35E36CD565FB0022AA9` |
| experiment matrix | `DD5C72DF84310884421E93EDCEF96B554FF77DB4B6D7FEC8F2143A54BE050B60` |
| top50 listening CSV | `8DFD53B1453A27EE33452B565E6FE79EBEAEB2973391A8AFD6E0C05CD1FABBB5` |

## 8. 试听清单

`top50_listening.csv` 包含 50 条唯一外部 case，分层如下：

| 分层 | 数量 |
| --- | ---: |
| 复杂 target-present presence miss | 20 |
| target-only miss / boundary | 10 |
| target-absent false accept / boundary | 5 |
| 复杂场景 boundary | 10 |
| 高重叠复杂场景 | 5 |

该清单用于解释 Presence Gate 在噪声、重叠和边界条件下的失败，不是 Dataset A 的 CER/RR 错误试听清单。

## 9. 下一步边界

本轮之后只保留条件式 enrollment-conditioned TSE/PSE preflight：

- 先在外部 dev 冻结目标人提取/选择门禁，再用 untouched external test 验证。
- 目标是直接改善复杂混合条件的目标轨证据，不能把普通无 enrollment 分离器当作解决方案。
- 必须保持 V5 降级路径，单条失败、OOM、超时或模型不可用时回退 V5。
- 未通过新的外部门禁前，不进入 A shadow，不修改正式提交。

## 10. 规则族协议可执行性复核

在上述 Presence Gate 结论之后，已按预注册的有限规则族协议继续执行 `freeze` 阶段。该协议要求 dev/test 两个 split 的 MUSAN 源文件全程不复用。冻结配置每个 split 有 3 个含噪条件、每个条件 320 条，因此需要 `2 x 3 x 320 = 1920` 个独立 MUSAN train 文件；排除既有 V27/V28 外部实验源后，MUSAN train 仅剩 `1019` 个可用文件。

因此规则族协议在数据容量门禁处停止，未运行 raw CAM++、未选择 dev 规则、未访问 test、未进入 A shadow。该结果是“协议不可执行”而不是“规则质量失败”，不能与上一节已完成的 Presence Gate 外部 test 指标混用。

独立交接文档：`docs/v28_rule_family_external_no_go_2026-08-13.md`。

对应产物：

- `D:\XH-202615_V28_rule_family_external\capacity_audit.json`
- `D:\XH-202615_V28_rule_family_external\protocol_freeze_receipt.json`
- `D:\XH-202615_V28_rule_family_external\experiment_matrix.csv`
- `D:\XH-202615_V28_rule_family_external\no_go_receipt.json`

最终策略不变：保持 `run_final.ps1 -Profile v5_post_block`，下一条研究路线仍限定为重新预注册的条件式 enrollment-conditioned TSE/PSE preflight。
