# XH-202615 V22 批处理与跨阶段缓存收益审计

本文档记录 V22 对 ASR、CAM++ speaker score、segment evidence 的批处理/缓存重构收益上界审计。本阶段不运行模型、不修改推理策略、不生成提交 JSON，也不接入 `run_final.ps1` 默认 profile。

## 1. 边界

- 默认提交仍为 `v5_post_block`，回退链路仍为 `v5_post_block -> v42_balanced -> v2_safe`。
- FAQ 权重为 CER 40%、RR 40%、效率 20%；效率值得优化，但不能牺牲 CER/RR。
- 批处理类优化必须以逐条输出一致性或 CER/RR delta 验收，不能只看理论速度。
- 提交 JSON 不得增加 `label`、`cer`、`ref_chars`、runtime、内存等本地字段。

## 2. Runtime 输入

| Run | Dataset | Rows | Duration | RTF | ASR calls | Segment calls | Stage source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `full_a_pos` | `full_a` | 1364 | 406.455s | 0.116194 | 1226 | 1364 | estimated |
| `full_a_neg` | `full_a` | 474 | 140.521s | 0.076869 | 181 | 474 | estimated |
| `locked_v16_pos` | `locked_stress` | 900 | 231.550s | 0.062552 | 750 | 900 | measured |
| `locked_v16_neg` | `locked_stress` | 900 | 222.463s | 0.044320 | 434 | 900 | measured |

说明：Full A 的旧 runtime report 没有 `stage_seconds`，因此本报告用 locked V16 stage timing 的 per-call/per-row 均值估算 Full A 阶段耗时；locked V16 使用实测 stage timing。

## 3. 阶段耗时汇总

| Scope | Duration | ASR | Speaker score | Segment evidence | Audio probe+quality | Post-ASR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | 1000.988s | 363.357s (0.362998) | 226.760s (0.226536) | 317.252s (0.316939) | 20.959s (0.020939) | 15.990s (0.015974) |
| `full_a` | 546.976s | 197.315s (0.360738) | 114.564s (0.209451) | 160.283s (0.293034) | 10.589s (0.019359) | 8.079s (0.014770) |
| `locked_stress` | 454.012s | 166.042s (0.365721) | 112.196s (0.247121) | 156.969s (0.345737) | 10.370s (0.022841) | 7.912s (0.017426) |

## 4. 收益上界

| Opportunity | Components | Share | Saving @15% | Saving @30% | Saving @45% | Gate | Risk |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `speaker_plus_segment_embedding_batch` | `speaker_score`, `segment_evidence` | 0.543475 | 81.602s (0.081521) | 163.204s (0.163042) | 244.805s (0.244564) | `implementation_candidate` | medium_requires_campp_embedding_identity |
| `asr_batch_generate` | `asr` | 0.362998 | 54.504s (0.054450) | 109.007s (0.108899) | 163.511s (0.163349) | `implementation_candidate` | medium_requires_exact_output_regression |
| `segment_evidence_embedding_batch` | `segment_evidence` | 0.316939 | 47.588s (0.047541) | 95.176s (0.095082) | 142.763s (0.142622) | `implementation_candidate` | medium_requires_exact_output_regression |
| `speaker_full_score_batch` | `speaker_score` | 0.226536 | 34.014s (0.033980) | 68.028s (0.067961) | 102.042s (0.101941) | `implementation_candidate` | medium_requires_exact_output_regression |
| `audio_probe_cache_only` | `audio_duration_probe`, `audio_quality` | 0.020939 | 3.144s (0.003141) | 6.288s (0.006282) | 9.432s (0.009422) | `audit_only_low_saving` | low_but_low_saving |

## 5. 判定

- 当前判定：`batching_research_candidate_found_not_default`。
- V18 已证明“减少 segment 窗口数”收益太小；V22 的方向应改为“同样证据、批量执行”。
- 最高优先级是 `speaker_plus_segment_embedding_batch`：它覆盖 CAM++ 全段 speaker score 与 segment evidence 两个大阶段，理论收益明显高于 FastPath FP16。
- 第二优先级是 `asr_batch_generate`：需要验证 FunASR/SenseVoice 批量输入后文本逐条一致或 CER/RR delta 在门槛内。
- `audio_probe_cache_only` 风险低但收益上界小，不应作为下一轮主线。

## 6. V22a 实施门槛

1. 先实现 research-only 批处理后端，不改变 `run_final.ps1` 默认 profile。
2. 小样本要求：逐条输出 JSON 完全一致，或差异样本全部进入 failure CSV 审计。
3. Full A + locked stress 要求：CER/RR 绝对差 `<0.002`，runtime target saving `>=5%`，显存峰值增幅可解释。
4. 若 CAM++ 批量 embedding 导致分数浮动，必须先做 score delta 分布审计，再决定是否允许进入在线 profile。
5. 任一门槛不满足，则继续保持 V22 audit-only，默认提交仍为 `v5_post_block`。
