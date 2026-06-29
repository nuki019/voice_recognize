# XH-202615 A 集灰区声学 V5 Replay 结果

本文档记录固定 acoustic gray-zone manifest 上的 V5 baseline replay。该子集是从失败样本和声学风险中刻意抽取的困难集，只用于后续灰区、前端降噪和效率实验的对照锚点，不代表 full A 或 B 集总体表现。

## 1. 总体指标

| 指标 | 数值 |
| --- | ---: |
| 正样本 CER | 0.949239 |
| 正样本 edits/ref | 561/591 |
| 负样本 RR | 0.000000 |
| 负样本拒识数 | 0/30 |
| 总耗时 | 41.568s |
| 平均 latency | 0.346s |
| RTF | 0.137699 |
| ASR calls | 85 |
| segment evidence calls | 120 |
| CUDA peak allocated | 994.099 MB |

## 2. 分组失败情况

| Group | Split | Selected | Failures | Failure Rate | Main Error Counts |
| --- | --- | ---: | ---: | ---: | --- |
| `denoise_or_asr` | `pos` | 30 | 29 | 0.966667 | positive_transcription_error=29 |
| `grayzone_rescue` | `pos` | 30 | 30 | 1.000000 | positive_false_reject=30 |
| `rr_guard` | `neg` | 30 | 30 | 1.000000 | negative_false_accept=30 |
| `target_consistency` | `pos` | 30 | 30 | 1.000000 | positive_false_reject=30 |

## 3. 解释

- `rr_guard` 负样本在本次 V5 replay 中 RR 为 `0/30`，说明这组确实是强误接受难例，适合作为后续拒识保护和前端降噪副作用的压力锚点。
- 正样本困难组大多不是轻微错字，而是误拒或严重转写错误；如果后续降噪只提升负样本 RR 但继续拉高正样本 CER，不能进入默认链路。
- 本次 replay 已记录 `_metric_failures.csv` 和 runtime report，满足后续 paired 对比所需的失败样本和效率证据。

## 4. 后续固定顺序

1. 继续跑 V2/V4.2 在同一 manifest 上的 pos/neg replay。
2. 运行 `wiener_agc` prepare 与 denoised V5 replay。
3. 用 `src.evaluate_denoise_ablation` 做 raw-vs-denoise paired 对比。
4. 用 `src.runtime_audit` 汇总耗时、RTF、显存、ASR calls 和 segment evidence calls。
5. 若结果只在该困难子集有效，不得接入默认 `run_final.ps1`。

## 5. Top 失败样本

| ID | Split | Group | Error | Edits | Ref Chars | Tags |
| --- | --- | --- | --- | ---: | ---: | --- |
| `pos/cmd_100.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 2 | 6 | acoustic_noise_floor;high_segment_score;low_domain_score;low_snr;low_speech_ratio |
| `pos/cmd_109.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 2 | 5 | acoustic_noise_floor;low_domain_score;low_segment_score;low_snr;low_speech_ratio |
| `pos/cmd_111.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 2 | 6 | acoustic_noise_floor;high_domain_score;low_segment_score;low_snr;low_speech_ratio |
| `pos/cmd_125.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 4 | 6 | acoustic_noise_floor;low_domain_score;low_snr;low_speech_ratio |
| `pos/cmd_146.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 6 | 6 | acoustic_noise_floor;low_domain_score;low_f0_similarity;low_segment_score;low_snr;low_speech_ratio |
| `pos/cmd_152.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 6 | 9 | acoustic_noise_floor;high_domain_score;low_segment_score;low_snr;low_speech_ratio |
| `pos/cmd_171.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 9 | 16 | acoustic_noise_floor;high_segment_score;long_output_text;low_f0_similarity;low_snr;low_speech_ratio |
| `pos/cmd_189.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 2 | 6 | acoustic_noise_floor;high_segment_score;low_snr;low_speech_ratio |
| `pos/cmd_2004.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 4 | 5 | acoustic_noise_floor;low_segment_score;low_snr;low_speech_ratio |
| `pos/cmd_2023.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 4 | 4 | acoustic_noise_floor;high_segment_score;low_domain_score;low_snr;low_speech_ratio |
| `pos/cmd_2050.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 4 | 4 | acoustic_noise_floor;high_spectral_flatness;low_domain_score;low_snr;low_speech_ratio |
| `pos/cmd_2055.wav` | `pos` | `denoise_or_asr` | positive_transcription_error | 4 | 9 | acoustic_noise_floor;high_domain_score;low_snr;low_speech_ratio |
