# V12 After-Decision 文本纠错 Replay

本实验承接 Round 1 试听中的方言/平翘舌、迟疑和数字表达问题，只在已经被 V5 接受的文本上做保守替换；不把纠错结果作为放行证据，因此理论上不改变 RR。

## Correction Sets

- `number_5000_boundary`: Normalize standalone 5000 / 5000K to 五千 / 五千K without touching 45000K.
- `domain_near_sound_conservative`: Small domain near-sound fixes for color/temp, appliance, and dialect-like command words.
- `combined_conservative`: Apply number_5000_boundary then domain_near_sound_conservative.

## 指标汇总

| Dataset | Correction | CER | RR | ΔCER | ΔRR | Pos changed | Helped | Harmed | Neg changed | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| full_a | `number_5000_boundary` | 0.395711 | 0.930380 | -0.000421 | +0.000000 | 1 | 1 | 0 | 1 | candidate |
| full_a | `domain_near_sound_conservative` | 0.395921 | 0.930380 | -0.000210 | +0.000000 | 3 | 2 | 1 | 0 | reject |
| full_a | `combined_conservative` | 0.395500 | 0.930380 | -0.000631 | +0.000000 | 4 | 3 | 1 | 1 | reject |
| stress_20x20 | `number_5000_boundary` | 0.696513 | 0.923333 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| stress_20x20 | `domain_near_sound_conservative` | 0.696513 | 0.923333 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| stress_20x20 | `combined_conservative` | 0.696513 | 0.923333 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| stress_ind10x10 | `number_5000_boundary` | 0.613394 | 0.935556 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| stress_ind10x10 | `domain_near_sound_conservative` | 0.613394 | 0.935556 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| stress_ind10x10 | `combined_conservative` | 0.613394 | 0.935556 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| locked_b_synthetic | `number_5000_boundary` | 0.741628 | 0.874444 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| locked_b_synthetic | `domain_near_sound_conservative` | 0.741628 | 0.874444 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |
| locked_b_synthetic | `combined_conservative` | 0.741628 | 0.874444 | +0.000000 | +0.000000 | 0 | 0 | 0 | 0 | no_effect |

## 结论

- 只有 `pos_harmed=0` 且所有 stress/locked 数据集 `ΔCER<=0` 的 correction set 才能考虑接入默认后处理。
- 若收益只来自 Full A 的个别标签形式，且 stress/locked 无覆盖，则应保留为报告证据，不直接默认启用。
- 任何文本纠错仍必须在最终提交 JSON 中只输出 `id/content`，不能引入 `label/cer/ref_chars`。

## 处置

- `number_5000_boundary` 已接入 `src/postprocess.py`：只替换独立的 `5000` / `5000K`，不触碰 `45000K`。
- 接入理由：Full A replay 中 CER 从 `0.396131` 降到 `0.395711`，RR 保持 `0.930380`，正样本无伤害；stress/locked replay 均无变化。
- `domain_near_sound_conservative` 不接入：它能修正 `博览烤箱->勃朗烤箱` 和一个 `风度->风速`，但会误伤一个标签本身就是“风度”的正样本。
- 记录配置见 `configs/speaker_aware_v12_text_correction.yaml`；默认 profile 名称仍保持 `v5_post_block`。

## 真实链路 Smoke

已构造 `work/v12_text_smoke.jsonl`，覆盖三个样本：

| ID | 用途 | 输出 | 结论 |
| --- | --- | --- | --- |
| `pos/cmd_50.wav` | 验证 `5000 -> 五千` 正收益 | `灯的色温调到五千` | 修复生效，真实 `run_final.ps1` 链路输出与期望一致 |
| `pos/cmd_241.wav` | 验证不误改 `45000K` | `灯的45000K` | 边界规则没有把 `45000K` 改坏；剩余 ASR 错误不属于本修复范围 |
| `neg/cmd_5277.wav` | 验证负样本边界 | `他具备了一台五千瓦用瞬间的` | 仍是假接受，说明本修复只改善 CER，不解决该类 RR 失败 |

运行命令：

```powershell
.\run_final.ps1 -InputJsonl work\v12_text_smoke.jsonl -Output outputs\v12_text_smoke_submission.json -ErrorCsv outputs\v12_text_smoke_errors.csv -RuntimeReport outputs\v12_text_smoke_runtime.json -ValidateSubmission -ValidationReport outputs\v12_text_smoke_validation.json
```

验证结果：

- strict final validation: passed
- forbidden final fields: `0`
- `result.final_cer`: empty
- rows: `3`
- duration: `1.587s`
