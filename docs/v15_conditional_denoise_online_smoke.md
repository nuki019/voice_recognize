# V15 条件触发降噪 Online Wiring Smoke

本文档记录 `v15_conditional_denoise_online` 的在线接线 smoke。该 profile 只用于验证固定规则的工程闭环，不替换默认提交策略。

## 1. 边界

- 默认提交 profile 仍为 `v5_post_block`。
- 新增 profile 为 `v15_conditional_denoise_online`，必须显式指定才会启用。
- 触发规则固定为：`post_asr_blocked == true AND cmd_snr_db <= 10`。
- 未重新搜索或调整 `text_len`、`segment_mean_score`、`cmd_snr_db` 阈值。
- 当前只完成在线 wiring smoke，不能作为 full A 或 B 集收益结论。

## 2. 实现状态

`src.infer` 新增非默认参数：

```text
--conditional-denoise-rerun true
--conditional-denoise-rule post_blocked_snr_le
--conditional-denoise-snr-threshold 10
--conditional-denoise-mode wiener_agc
--conditional-denoise-output-dir outputs\conditional_denoise_online
```

在线流程：

```text
raw V5 pass -> post-ASR block 判断 -> 固定规则触发 -> 生成 wiener_agc 命令音频
-> 重跑 speaker score / audio quality / segment evidence / ASR / 纠错 / decision / post-ASR block
-> 输出最终结果与 runtime report
```

## 3. Smoke 命令

开发输出 smoke：

```powershell
.\run_final.ps1 `
  -DataRoot datasetA `
  -InputJsonl work\conditional_denoise_full_a_trigger\pos.jsonl `
  -Output outputs\v15_online_conditional_denoise_smoke_submission.json `
  -ErrorCsv outputs\v15_online_conditional_denoise_smoke_errors.csv `
  -RuntimeReport outputs\v15_online_conditional_denoise_smoke_runtime.json `
  -Profile v15_conditional_denoise_online `
  -WithLabel
```

正式 JSON shape smoke：

```powershell
.\run_final.ps1 `
  -DataRoot datasetA `
  -InputJsonl work\conditional_denoise_full_a_trigger\pos.jsonl `
  -Output outputs\v15_online_conditional_denoise_strict_smoke_submission.json `
  -RuntimeReport outputs\v15_online_conditional_denoise_strict_smoke_runtime.json `
  -Profile v15_conditional_denoise_online `
  -Limit 1
```

## 4. Smoke 结果

| 项目 | 结果 |
| --- | ---: |
| 开发 smoke 样本数 | 6 |
| 开发 smoke 正样本 CER | 0.750000 |
| 开发 smoke duration | 21.314s |
| 开发 smoke RTF | 1.014477 |
| ASR calls | 12 |
| segment evidence calls | 12 |
| conditional denoise triggers | 6 |
| conditional denoise changed | 3 |
| CUDA peak allocated | 984.003 MB |
| CUDA peak reserved | 1050.000 MB |

正式 shape smoke 结果：

| 项目 | 结果 |
| --- | --- |
| 输出结构 | `{"result": {"results": [...]}}` |
| 单条结果字段 | `id`, `content` |
| 禁止字段检查 | 未发现 `label`、`cer`、`ref_chars`、`final_cer`、`runtime`、`memory`、`rr` |
| conditional denoise triggers | 1/1 |

## 5. 当前结论

- 在线接线已跑通：固定触发、降噪音频生成、二次推理、runtime report、CSV 诊断字段均可生成。
- 该 profile 会显著增加触发样本的 ASR 与 segment evidence 调用数，因此必须把效率纳入后续 gate。
- 目前仍保持 `v5_post_block` 为默认提交候选，`v15_conditional_denoise_online` 只进入下一步离线验证。

## 6. 下一步

1. 固定规则不变，重跑 full A：`v5_post_block` vs `v15_conditional_denoise_online`。
2. 固定规则不变，重跑 locked stress：`v5_post_block` vs `v15_conditional_denoise_online`。
3. 同时报告 CER、RR、触发率、输出变化数、总耗时、RTF、CUDA peak、ASR calls、segment evidence calls。
4. 若在线 full A / locked stress 相对 raw V5 收益极小或耗时增幅超过 10%，保持 research-only，不进入默认提交链路。
