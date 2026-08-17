# V31 V5 + FireRed 联合识别：Dataset A 开发结果

日期：2026-08-16  
证据范围：Dataset A 本地开发与重复嵌套交叉验证；不代表 Dataset B 已提升。  
正式默认：仍为 `run_final.ps1 -Profile v5_post_block`，未修改。

## 1. 赛制与数据角色修正

本项目本地只有公开的 Dataset A，Dataset B 仅在赛方提交时可见。因此后续不再把 A 解释为“绝对不可访问的隐藏测试集”，而是：

- A 用于本地开发、训练和交叉验证；
- B 是最终隐藏泛化检验；
- A 上的结果必须明确标为开发结果，不能写成 B 提升；
- 为降低 A 内过拟合，模型与阈值使用嵌套交叉验证：内层选模型/阈值，外层只计分；
- 旧 V27-V30 receipt 保持原字节和原结论，不追溯改写。

## 2. 联合策略

本轮复用了已经封存的 1838 条 V5 中间量和 FireRed raw 输出，无需重新跑全 A ASR。

在线策略只有两条：

1. V5 已接受：保留 V5 文本，不让 FireRed 替换；
2. V5 已拒识：用线上可得的 V5 声纹/片段/音频质量/ASR 中间量和 V5-FireRed 文本一致性估计目标人在场概率；超过阈值且 FireRed 自身输出守卫通过时，输出 FireRed 文本，否则保持空。

模型不读取 `split`、参考文本、CER、人工试听标注或目录类别。人工标注只用于解释错误，不进入特征。

## 3. 三轮重复嵌套交叉验证

冻结 V5 基线：CER `0.3940285955`，RR `0.9303797468`，等权质量分 `0.7681755757`。

| 版本 | 规则 | 重复 CV 平均 CER | 平均 RR | 平均新增误放 | 多数投票 CER / RR | 结论 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| V31a | 6 个模型族，内层按 40.14 字/误放选择 | 0.372161 | 0.921238 | 4.33 | 0.373528 / 0.919831 | No-Go：误放与 bootstrap 门失败 |
| V31b | 固定 HGB-7，内层新增误放必须为 0 | 0.385723 | 0.929536 | 0.40 | 0.384251 / 0.930380 | No-Go：显著且 RR 不降，但平均 CER 改善 0.00831，未达预注册 0.01 |
| V31c | 固定 HGB-7，内层最多 1 个新增误放 | 0.381245 | 0.926160 | 2.00 | 0.378049 / 0.921941 | No-Go：幅度门通过，bootstrap 下界未过 0 |

V31b 的多数投票诊断减少 93 个错误字符，未新增负样本误放；质量分 bootstrap 95% CI 为 `[0.002273, 0.007801]`，`P(delta<=0)=0`。这证明保守联合救援机制有效，但效应量尚不足以按本轮预注册门替换正式 V5。

V31c 的每个重复划分都比 V5 的质量分高，但多数投票诊断每个新增误放仅换回 38 个错误字符，低于 40.14 工程安全线；不能因 CER 更漂亮而推广。

## 4. 可运行的隔离候选

已实现隔离入口：

```powershell
.\run_v31b_candidate.ps1 `
  -DataRoot <数据根目录> `
  -InputJsonl <赛题输入.jsonl> `
  -Output <输出.json> `
  -WorkDir <运行目录> `
  -VerifyFireRedHashes
```

执行顺序为：

```text
V5 全量推理 -> 仅挑出 V5 rejected -> FireRed batch=1 -> V31b presence 模型 -> 输出守卫 -> 合并 JSON
```

异常策略：FireRed 全局加载失败、模型文件漂移或联合模型异常时，整批原子回退 V5；单条 FireRed 失败时该条保持 V5 空输出。V5 已接受样本从不被候选改写。

外部中性 smoke 结果：16 条输入，V5 接受 10 条、拒识 6 条；FireRed 只运行 6 条且 6/6 成功，本次阈值未救援任何条目。最终 JSON 16/16 对齐、无多余字段、`final_cer` 为空，通过 strict-final 校验。该 smoke 只证明工程链路，不是质量证据。

## 5. 当前裁决与下一步

正式裁决仍是保留 V5 默认。V31b 作为唯一值得保留的低风险隔离候选，暂不直接替换提交链路。

下一步建议二选一：

1. **赛方允许多次提交时**：把 V31b 作为一次低风险探索提交，与 V5 成对提交；B 分数是唯一真正的独立验证。不要提交 V31a/V31c。
2. **提交次数很宝贵时**：先继续训练目标说话人/重叠语音模块；V31b 只作为后备。下一模型仍应以“减少 V5 rejected 中的正样本”为目标，而不是替换 V5 accepted 文本。

下一轮模型方向应利用本轮的确定结论：固定 `keep_v5_when_accepted`，只优化 rejected rescue；优先加入可靠的重叠/目标音色轨迹证据。普通无条件分离器仍不应直接上线，因为历史 MossFormer2 已显示 target-only 失真。

## 6. 一级证据

- `outputs/v31a_joint_a_cv/V31A_NESTED_CV_RECEIPT.json`
- `outputs/v31b_conservative_joint_a_cv/V31B_NESTED_CV_RECEIPT.json`
- `outputs/v31c_balanced_joint_a_cv/V31C_NESTED_CV_RECEIPT.json`
- `outputs/v31b_isolated_smoke16/V31B_ISOLATED_INFERENCE_RECEIPT.json`
- `outputs/v31b_isolated_smoke16/validation.json`

V31b nested-CV receipt SHA256：`D13CE95CDAFCE596B95EA6AA74591A2E78304A9D23E2213A8E110D8D8E74A8C5`。  
V31c nested-CV receipt SHA256：`AD22E2238547CBE7CC929BC2A447D00DE28597E7DF6E36F0AC4E3DE34C5D698D`。  
smoke strict validation SHA256：`88C755711F5B7F5202A445F1A4474AF7FC88E95BDEF3A7611C848C75FE768BBF`。
