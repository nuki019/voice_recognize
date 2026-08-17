# XH-202615 V25a.2 强中文 ASR Successor Test

> 最终门禁：`PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT`

## 冻结口径

- V25a 原始 `NO_GO`、blind manifest、evaluation key、SenseVoice/Paraformer raw 和 receipt 已冻结。
- 未重跑 SenseVoice 或 Paraformer，未修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON。
- SenseVoice raw：`3903/9512 = 0.4103238015`。
- 当前 V5 最终提交：`3748/9512 = 0.3940285955`；RR：`0.9303797468`。
- Paraformer raw：`3806/9512 = 0.4001261564`，仅作为固定 replay 输入。

## CER 差异分解

| 分区 | 参考字符 | SenseVoice raw 错误 | 当前最终错误 |
| --- | ---: | ---: | ---: |
| accepted 1052 条 | 7455 | 2517 | 1691 |
| hard-rejected 312 条 | 2057 | 1386 | 2057 |
| Full A | 9512 | 3903 | 3748 |

accepted 后处理减少 826 个错误字符，hard reject 清空文本增加 671 个错误，净减少 155 个错误。两种 CER 不属于同一推理/评估口径。

## 固定 Replay

- V5 identity replay：`1838/1838` 行一致。
- identity replay CER：`0.394028595`；RR：`0.930379746835`。
- Paraformer accepted CER：`0.262642522`。
- Paraformer fixed-policy Full A CER：`0.422098402`；错误字符：`4015`；净变化：`-267`。
- replay 未重算 accept/reject、speaker score、post-block 或阈值。

## MiMo 唯一候选门禁

- 候选：`XiaomiMiMo/MiMo-V2.5-ASR`，仅允许官方代码、模型和 tokenizer。
- source audit：`PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT`。
- 当前未发现可核验的本地官方权重/Tokenizer；官方 Python 3.12/Linux 前提也未在当前 voice 环境满足。
- 非 A smoke runner 在模型加载前因 Python 3.12 前置条件失败，未产生任何 ASR 文本；因此未执行 1838 条 blind 推理。

## 结论

`PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT`

失败后停止增加通用 ASR 候选，下一条允许的研究方向为 conditional enrollment-conditioned TSE/PSE preflight；正式提交策略保持不变。

封存 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v25a2\v25a2_final_receipt.json`
