# V27c 外部自训练 enrollment-conditioned PSE 门禁报告

日期：2026-08-10  
候选：`conditioned_stft_irm_film_v0_1` + CAM++ enrollment  
默认提交：仍为 `run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27C_SELF_TRAINED_PSE_KEEP_V5
```

本候选只在外部数据上训练和验证，未访问 Dataset A，未导入 `src.infer`，未修改
`run_final.ps1`、`src/infer.py` 或正式提交 JSON。外部门禁失败后，不进入 Dataset A
blind shadow。

## 固定证据

| 项目 | 结果 |
| --- | ---: |
| AISHELL-3 speaker split | train/dev/test = 176/14/28，交集为 0 |
| frozen test recipe | 192 条 |
| 外部源文件哈希 | 377/377 一致 |
| CAM++ enrollment embedding | 218 条，192 维 |
| 训练 seed | 20260810、20260811 |
| PSE 参数量 | 140,769 |
| raw rows | 768 = 192 x 2 seed x 2 enrollment |
| raw SHA256 | `6CBD69D5238B919ACED73A07A1123B2CD4AFFBF43A0C65A7CFA4F12698DFEE3C` |

raw 输出在封存后才由独立评估器关联 AISHELL-3 reference。首次评估器曾把
SenseVoice 控制标签计入 CER，相关 receipt 保留为历史失败记录；corrected evaluator
只剥离 `<|...|>` 控制标签，未搜索模型、阈值或后处理规则。

## corrected 结果

| 指标 | seed 20260810 | seed 20260811 | 门禁 |
| --- | ---: | ---: | --- |
| target-only clean CER | 0.180473 | 0.180473 | 参考 |
| target-only enhanced CER | 0.411243 | 0.411243 | 退化 < 0.005，失败 |
| target-only 错误字符变化 | +78 | +78 | 失败 |
| overlap/noise mixture CER | 0.852691 | 0.852691 | 参考 |
| enhanced mixture CER | 0.838527 | 0.841360 | 下降不足 |
| 相对 CER 下降 | 1.661% | 1.329% | >= 15%，失败 |
| helped / harmed 字符 | 44 / 29 | 38 / 26 | 仅作诊断 |
| target-absent 非空率 | 64/64 = 1.000 | 64/64 = 1.000 | <= 1%，失败 |
| paired cluster bootstrap p | 0.162 | 0.170 | < 0.05，失败 |
| dev deterministic repeat | exact | exact | 通过 |

正确与错误 enrollment 的 target correlation 均值分别为：

- seed 20260810：`0.162854` vs `0.163059`；
- seed 20260811：`0.161535` vs `0.161951`。

这表明当前模型输出基本没有形成可用的 enrollment 身份选择。当前 raw synthesis
还暴露出输出能量和目标保真度失控，不能把它作为灰区增强直接接入。

## 失败原因

1. **目标保持失败**：对 target-only 音频也产生明显谱掩码失真，enhanced CER 比 clean
   CER 高约 `0.23077`。
2. **目标缺失未拒识**：没有目标说话人时仍保留大量混合能量，64 条中 64 条超过固定
   非空比例门限。
3. **身份条件未生效**：正确和错误 enrollment 的输出相关性几乎相同。
4. **收益不显著**：混合场景只有约 1.3% 至 1.7% 的相对 CER 下降，paired cluster
   bootstrap 均未通过。

## 封存产物

- 协议与 recipe：`D:/XH-202615_V27c_external_pse/protocol_freeze_receipt.json`
- embedding：`D:/XH-202615_V27c_external_pse/embeddings_manifest.json`
- 训练：`D:/XH-202615_V27c_external_pse/training/training_summary.json`
- raw：`D:/XH-202615_V27c_external_pse/raw_test/pse_raw_receipt.json`
- corrected gate：`outputs/v27_campaign/v27c_external_pse_gate_receipt_corrected.json`
- 逐条评估：`D:/XH-202615_V27c_external_pse/evaluation_corrected/evaluated_rows.jsonl`
- 失败清单：`D:/XH-202615_V27c_external_pse/evaluation_corrected/failure_rows.jsonl`

## 下一条路线

预注册 `V27d_phase_consistent_conditioned_pse`：只允许在同一外部 speaker-disjoint
协议下改进相位一致的重建、显式 target-only preservation loss 和固定 target-absent
abstention；仍然先做外部门禁，未通过不得访问 Dataset A。该路线不是通用 ASR 候选，
也不改变 V5 默认提交策略。
