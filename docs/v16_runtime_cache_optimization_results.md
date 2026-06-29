# V16 Runtime Cache Optimization Results

本文档记录 V16 的低风险效率优化：只缓存确定性音频特征，不改变模型、阈值或决策策略。

## 1. 改动边界

- 默认提交 profile 仍为 `v5_post_block`。
- 未修改 ASR、CAM++、segment evidence、post-ASR block 阈值。
- 未修改任何 CER/RR 决策逻辑。
- 仅在单次 `src.infer` 进程内缓存：
  - `duration_seconds(path)`
  - `analyze_audio_quality(path)`
- cache key 使用进程内已解析的 `str(path)`，避免额外文件系统访问。

该优化适合 A/B 格式中唤醒音频重复出现的情况，也适合 locked stress 中同一唤醒音频被多种噪声/重叠条件复用的情况。

## 2. Runtime Report 新增字段

```text
duration_cache_hits
duration_cache_misses
duration_cache_size
audio_quality_cache_hits
audio_quality_cache_misses
audio_quality_cache_size
```

这些字段只进入 runtime report，不进入提交 JSON。

## 3. Smoke 验证

使用同一 locked stress 正样本前 20 条：

```powershell
.\run_final.ps1 `
  -DataRoot . `
  -InputJsonl outputs\stress_eval_pos_locked_b.jsonl `
  -Output outputs\v16_cache_after_pos20_submission.json `
  -ErrorCsv outputs\v16_cache_after_pos20_errors.csv `
  -RuntimeReport outputs\v16_cache_after_pos20_runtime.json `
  -Profile v5_post_block `
  -WithLabel `
  -Limit 20
```

对比缓存前输出：

| 检查项 | 结果 |
| --- | --- |
| submission `id/content/label/cer` | 完全一致 |
| error CSV 关键字段 | 完全一致 |
| final CER | 1.011111 -> 1.011111 |
| ASR calls | 18 -> 18 |
| ASR skipped | 2 -> 2 |
| post-ASR blocked | 2 -> 2 |

缓存命中：

| 字段 | 数值 |
| --- | ---: |
| duration cache hits | 19 |
| duration cache misses | 21 |
| duration cache size | 21 |
| audio quality cache hits | 19 |
| audio quality cache misses | 21 |
| audio quality cache size | 21 |

耗时 smoke 只作为参考，因为 20 条样本受运行抖动影响较大：

| 项目 | 缓存前 | 缓存后 |
| --- | ---: | ---: |
| duration | 8.109s | 6.759s |
| RTF | 0.081572 | 0.067994 |
| audio quality stage | 0.166s | 0.106s |

## 4. Gate 判定

| Gate | 判定 | 说明 |
| --- | --- | --- |
| 输出一致性 | pass | submission 与关键 error 字段完全一致 |
| CER/RR 风险 | pass | 不改变推理结果，只复用确定性特征 |
| runtime report | pass | cache hit/miss 已记录 |
| default profile | pass | `run_final.ps1` 默认仍为 `v5_post_block` |

## 5. 下一步

1. 在 full A 或 locked stress warm run 中观察 cache hit/miss 和 stage timing。
2. 若 cache 命中稳定且输出一致，可保留为默认安全优化。
3. 不应把 20 条 smoke 的耗时差直接宣传为全量收益；全量收益必须以同机 warm run 为准。
