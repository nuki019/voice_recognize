# V28 规则族外部协议 No-Go 记录

## 结论

本阶段在 `freeze` 阶段被协议容量门禁阻断，结论为：

```text
V28_RULE_FAMILY_PROTOCOL_NO_GO_WITH_COMPLETE_EVIDENCE
NO_GO_V28_RULE_FAMILY_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT
```

这不是规则质量或 CAM++ 识别质量结果。由于冻结的外部协议无法按“dev/test 全程噪声文件不复用”的要求物化，因此没有运行 dev/test raw 推理、没有选择阈值、没有读取 Dataset A，也没有生成伪造的规则族指标。

## 协议与边界

- 配置：`configs/v28_rule_family_external_protocol.json`
- 执行器：`src/v28_rule_family_external.py`
- 外部根目录：`D:\XH-202615_V28_rule_family_external`
- speech：AISHELL-3 SLR93 train，排除固定 CAM++ cohort 和历史 V27/V28 源文件
- noise：MUSAN train，要求 dev/test 间和各自内部均不复用
- RIR：RIRS_NOISES train，要求不复用
- 每个 split：6 个条件，每个条件 320 条
- 每个 split 的含噪条件：3 个，因此两 split 共需 `2 x 3 x 320 = 1920` 个独立 MUSAN 文件

## 容量门禁

| 资源 | 需要 | 排除历史源后可用 | 结果 |
| --- | ---: | ---: | --- |
| 目标说话人 | 128 人 | 162 人可选 | 通过 |
| 语音源文件 | 约 12160 | 62231 | 通过 |
| MUSAN 噪声文件 | 1920 | 1019 | **失败** |
| RIR 文件上界 | 3840 | 48720 | 通过 |

阻断原因是 MUSAN train。当前冻结配置明确要求从 `train` 取噪声，排除历史使用后只剩 1019 个文件，不足以满足 1920 个无复用噪声文件；因此不能将已有噪声重复使用后继续声称“source-file-disjoint”。

## 已封存产物

- `D:\XH-202615_V28_rule_family_external\capacity_audit.json`
- `D:\XH-202615_V28_rule_family_external\protocol_freeze_receipt.json`
- `D:\XH-202615_V28_rule_family_external\experiment_matrix.csv`
- `D:\XH-202615_V28_rule_family_external\no_go_receipt.json`

本阶段关键哈希：

| 产物 | SHA256 |
| --- | --- |
| `capacity_audit.json` | `D983C4FF7CFD3B860C58D6C3568C13054E48C554CE5A04A3864EA6851EB65739` |
| `protocol_freeze_receipt.json` | `2A2D2C9E7F291771C87A5C6D67E1234736D6739D7AD7694E26D6D896E5DDA3E9` |
| `experiment_matrix.csv` | `BF5055B14CAEC6312526F17C3501BC1A61A9368AA7526716493DAE11F6AF22DF` |
| `no_go_receipt.json` | 以当前文件封存时 receipt 中记录的产物哈希为准 |

receipt 明确记录：

- `dataset_a_accessed=false`
- `src_infer_imported=false`
- `formal_submission_modified=false`
- `raw_inference=NOT_RUN`
- `dev_rule_selection=NOT_RUN`
- `test_verification=NOT_RUN`

此前 `D:\XH-202615_V28_expanded_external_presence_gate` 下的 raw、evaluation 和 No-Go 证据未被覆盖；其复杂混合 Presence Gate 失败结论仍然有效且独立。

## 当前提交策略

正式提交保持：

```powershell
.\run_final.ps1 -Profile v5_post_block
```

本阶段不修改 `src/infer.py`、`run_final.ps1`、V5 配置或正式提交 JSON。下一条允许路线仍是单独冻结的条件式 enrollment-conditioned TSE/PSE preflight；若要重启规则族，只能先新建版本化协议，明确放宽噪声复用或降低样本规模，不能直接改写本阶段 receipt。
