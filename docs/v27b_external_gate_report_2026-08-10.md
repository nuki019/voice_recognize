# XH-202615 V27b 外部门禁报告

> 生成日期：2026-08-10  
> 候选：`MossFormer2_SS_16K + CAM++ 目标轨选择`  
> 结论：`NO_GO_V27B_MOSSFORMER2_KEEP_V5`

## 1. 结论

V27b 在外部 speaker-disjoint AISHELL-3 stress 上证明了 CAM++ 可以利用 enrollment 做出有效的目标轨身份选择，但通用 MossFormer2 分离会给目标单人语音引入明显伪影。由于 selected-track 相对 target-only 的平均 CER 退化为 `+0.127236652`，远大于预注册的 `<0.005` 门禁，本候选不得进入提交链路，也不允许执行 Dataset A shadow。

正式默认仍为：`run_final.ps1 -Profile v5_post_block`，V5 Full A `CER=0.394028595`、`RR=0.930379747`。

## 2. 证据封存

| 证据 | 路径 | SHA256 / 说明 |
| --- | --- | --- |
| 来源审计 | `outputs/v27_campaign/v27b_source_audit_receipt.json` | 见 receipt |
| 身份 stress receipt | `D:\XH-202615_V27b_external_identity_stress_32\v27b_external_identity_smoke_receipt.json` | 32 条、161 个源文件 |
| ASR raw | `D:\XH-202615_V27b_external_asr_sir_stress_32\sensevoice_external_raw.jsonl` | `48DBD4B44845ACE5682BCB028DCE4ADEC7400FA240726E2F93E04389596859D1` |
| postprocess replay | `D:\XH-202615_V27b_external_asr_sir_postprocess_stress_32\postprocessed_evaluated.jsonl` | 由 gate receipt 记录 |
| 独立 gate receipt | `outputs/v27_campaign/v27b_external_gate_receipt.json` | write-once |

本轮仅读取外部 AISHELL-3 数据，`dataset_a_not_accessed=true`；没有导入 `src.infer`、没有重跑 Dataset A、没有修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON。

## 3. 来源与身份门禁

- 官方代码仓库：`modelscope/ClearerVoice-Studio`
- GitHub 固定 commit：`6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61`
- ModelScope 固定 revision：`873142431e608e0249bea2c3adab330f8954c936`
- 权重：`MossFormer2_SS_16K/last_best_checkpoint.pt`
- 权重 SHA256：`00A3A48BDA492DB1E829B85DD443F8F43A43039A3E90F1A24962EA9CAF14A11A`
- 许可证证据：官方仓库 Apache-2.0，模型卡声明 Apache License 2.0；receipt 保留“无单独 per-weight LICENSE”的限制说明。

独立复核结果：

| 项目 | 结果 |
| --- | ---: |
| speaker-disjoint cases | `32` |
| 正确 enrollment 选中目标轨 | `32/32` |
| 错误 enrollment 选中干扰轨 | `31/32` |
| correct-wrong 平均目标轨分差 | `0.423002402` |
| cluster bootstrap 95% 下界 | `0.368680977` |
| 源 manifest | `161/161` 文件存在且 SHA256 一致 |
| 确定性/异常 | 通过；无 NaN、OOM、空轨、重复轨 |

这说明身份条件有真实区分度，但只说明“选轨”有效，不等于分离后的目标音频可安全交给 ASR。

## 4. ASR/SIR 固定 replay

ASR raw 已在推理后封存；本阶段只使用现有 `src.postprocess.postprocess_text` 做离线文本规范化，不搜索规则、阈值或后处理参数。输出结构为 `32 x 4`：`target_only`、`mixture_0db`、`selected_track`、`other_track`。

| 视图 | 平均 CER | corpus errors / ref chars |
| --- | ---: | ---: |
| target-only | `0.228125` | `16/181` |
| 0 dB mixture | `1.008586` | `127/181` |
| CAM++ selected track | `0.355362` | `72/181` |

相对 0 dB mixture，selected track 平均 CER 相对下降 `44.2901%`，字符级 `helped/harmed=58/3`。但相对本来就应该保持的 target-only 输入，CER 增加 `0.127236652`，因此不能作为灰区增强直接接入。

注意：上表平均 CER 沿用冻结 replay receipt 的“逐 case CER 再取均值”口径；`errors/ref_chars` 是额外的 corpus 汇总，不能混用为同一个数值口径。

## 5. 门禁结果

| 门禁 | 结果 |
| --- | --- |
| 官方来源、固定 revision、许可和权重哈希 | PASS |
| 32 条身份选择与源文件哈希复核 | PASS |
| replay 结构、音频映射和字符统计 | PASS |
| 0 dB mixture 相对 CER 下降 `>=15%` | PASS |
| target-only CER 退化 `<0.005` | **FAIL，实际 `+0.127236652`** |
| Dataset A 访问 | 未访问 |
| 正式提交策略 | 未修改 |

target-absent 非空率和运行效率不用于挽救这一硬失败；没有必要为一个已违反 target-preservation 的通用分离器申请 A 集 shadow。

## 6. 下一步

V27b 登记为 `NO_GO_V27B_MOSSFORMER2_KEEP_V5`。后续只允许进入研究性的 `V27c enrollment-conditioned TSE/PSE` preflight：

1. 必须使用唤醒音频 enrollment 直接条件化目标说话人提取，不能继续使用无身份约束的普通双轨分离。
2. 先在新的外部 speaker-disjoint 数据上验证 target-only preservation、target-absent 空输出率、正确/错误 enrollment 因果差异和确定性。
3. 仅允许灰区触发，原始 V5 路径必须保留为逐条回退；未通过外部门禁不得访问 Dataset A。
4. 若无法同时保持目标单人语音和负样本拒识，永久保留 V5，不再增加通用 ASR 或普通分离候选。
