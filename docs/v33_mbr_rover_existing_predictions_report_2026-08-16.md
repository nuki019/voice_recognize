# V33：既有冻结预测的 MBR / ROVER 重放结果

日期：2026-08-16  
裁决：`V33_MBR_ROVER_NO_GO_KEEP_V5`

## 范围与数据隔离

本轮仅对已经封存且无标签的 1,838 条文本预测做 CPU 侧重放；没有重跑音频、ASR 或 GPU 推理，也没有下载模型。预测封存后才进行一次 Dataset A 标签关联。

使用的冻结来源为：V5 neutral、V27a FireRed raw、V28s rescue-guarded、V25a SenseVoiceSmall、V25a Paraformer-large，以及 V32d 的四个 TSE checkpoint 文本。所有来源的行 ID 均为 `row_00000000..row_00001837`，且 SHA256 已在 prepare/seal receipt 中复核。

V27 与 V28 是 FireRed/V5 派生路径，不能作为额外独立投票者。因此每行先按归一化文本去重；V5 拒识是硬外门，753 条 V5 拒识在所有候选中都强制输出空文本。文本守卫只检查控制 token、空输出、固有循环重复和非法字符，不使用参考文本、CER、词典或人工标注。

预注册的四个候选为：

- `mbr_core_v5_hard_gate_deduplicated`
- `rover_core_v5_hard_gate_deduplicated`
- `mbr_all_frozen_v5_hard_gate_deduplicated`
- `rover_all_frozen_v5_hard_gate_deduplicated`

MBR 在去重候选中选择平均字符编辑风险最低的文本，平局固定优先 V5。ROVER 为 V5 锚定的字符对齐投票，平局保留 V5。

## 结果

| 候选 | CER | 错误字符 | RR | 负样本误接受 | 等权质量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V5 neutral hard gate | 0.394029 | 3748 | 0.930380 | 33 | 0.768176 |
| 核心 MBR | 0.394029 | 3748 | 0.930380 | 33 | 0.768176 |
| 核心 ROVER | 0.394029 | 3748 | 0.930380 | 33 | 0.768176 |
| 全冻结 MBR | 0.406539 | 3867 | 0.930380 | 33 | 0.761920 |
| 全冻结 ROVER | 0.395500 | 3762 | 0.930380 | 33 | 0.767440 |

核心集的 1,085 条 V5 接受样本中，661 条去重后只有一种文本、424 条只有两种文本；在既定平局规则下两种方法均逐条回退为 V5。全冻结集虽将可选文本扩展到每条最多 8 种，但并未带来互补：MBR 比 V5 多 119 个错误字符，ROVER 多 14 个。

全冻结 MBR 的等权质量差（候选减 V5）bootstrap 95% CI 为 `[-0.011364, -0.001108]`，`p_not_better=0.990`；全冻结 ROVER 的 CI 为 `[-0.003513, 0.002159]`，`p_not_better=0.700`。两者均未通过预注册的 CER、Bonferroni 校正显著性与质量 CI 门槛。RR 和误接受数完全不变，原因是 V5 硬拒识外门未被改写。

## 证据与限制

- 预测 seal：`outputs/v33_mbr_rover_existing_predictions/predictions.jsonl`，SHA256 `B53991C95A478DF2F4F074813DE94C12DA2DF817AD732E2408C90F09B2B8493B`。
- evaluation receipt：`outputs/v33_mbr_rover_existing_predictions/evaluation_receipt.json`，SHA256 `3ADF75D620D35CC794AD0FCC1217727A25B49C39D08688C8A9CE1F9C03E28041`。
- 本轮 cluster assignment bootstrap 有 1,773 簇，其中 1,737 个单例；因此它只能作为既有 cluster assignment 的配对重采样，不能外推成强说话人统计证据。
- 本轮耗时仅为文本重放，不能当成 L20、官方 batch=1 的完整 RTF/P50/P95/显存/RSS 效率结果。

`src/infer.py`、`run_final.ps1` 和 V5 配置哈希保持冻结值不变。正式入口继续为：

```powershell
.\run_final.ps1 -Profile v5_post_block
```

下一步不应再用这些高度相关的既有文本做投票扩容；若要继续 MBR/ROVER，需要新增一个独立、离线合规且先在外部数据通过目标人在场门的 ASR 专家。
