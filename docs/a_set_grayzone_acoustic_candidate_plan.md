# XH-202615 A 集灰区声学候选 Manifest 计划

本文档由 `python -m src.build_grayzone_acoustic_manifests` 生成。它只固定后续离线 replay 的候选样本，不修改默认 `run_final.ps1`，也不把标签、人工试听或错误类型接入推理。

## 1. 生成结果

- 候选输入：`outputs/failure_case_all_samples.csv`
- 选中样本：`120`
- 输出 CSV：`outputs/grayzone_acoustic_candidate_manifest.csv`
- 输出目录：`work/grayzone_acoustic_candidates`

### 分组统计

| Group | Count | Purpose |
| --- | ---: | --- |
| `denoise_or_asr` | 30 | 验证前端降噪或 ASR 鲁棒性是否能降低正样本文本错误 |
| `grayzone_rescue` | 30 | 只做灰区救援离线研究，必须同时守住 RR |
| `rr_guard` | 30 | 验证负样本保护和强拒识，不允许扩大接受范围 |
| `target_consistency` | 30 | 验证唤醒/命令目标说话人一致性特征是否能解释误拒 |

### 分组/Split 统计

| Group | Pos | Neg |
| --- | ---: | ---: |
| `denoise_or_asr` | 30 | 0 |
| `grayzone_rescue` | 30 | 0 |
| `rr_guard` | 0 | 30 |
| `target_consistency` | 30 | 0 |

### Split 统计

| Split | Count |
| --- | ---: |
| `neg` | 30 |
| `pos` | 90 |

## 2. 使用边界

- 这些 manifest 只能用于 A 集和合成 stress 的固定离线实验。
- `rr_guard` 组优先保护 RR，不能作为低分救援样本。
- `denoise_or_asr` 组若验证前端降噪，必须同时报告正样本 CER 和负样本 RR，防止 speech interference 退化。
- `target_consistency` 和 `grayzone_rescue` 只允许灰区触发，不允许全量默认启用。
- 若任何策略只在这些样本上有效，但 full A 或 locked stress 不稳定，必须保持 research-only。

## 3. 固定命令

```powershell
python -m src.build_grayzone_acoustic_manifests
```

后续 replay 可直接使用：

```text
all: work\grayzone_acoustic_candidates\all.jsonl
pos: work\grayzone_acoustic_candidates\pos.jsonl
neg: work\grayzone_acoustic_candidates\neg.jsonl
denoise_or_asr: work\grayzone_acoustic_candidates\denoise_or_asr.jsonl
denoise_or_asr_pos: work\grayzone_acoustic_candidates\denoise_or_asr_pos.jsonl
denoise_or_asr_neg: work\grayzone_acoustic_candidates\denoise_or_asr_neg.jsonl
grayzone_rescue: work\grayzone_acoustic_candidates\grayzone_rescue.jsonl
grayzone_rescue_pos: work\grayzone_acoustic_candidates\grayzone_rescue_pos.jsonl
grayzone_rescue_neg: work\grayzone_acoustic_candidates\grayzone_rescue_neg.jsonl
rr_guard: work\grayzone_acoustic_candidates\rr_guard.jsonl
rr_guard_pos: work\grayzone_acoustic_candidates\rr_guard_pos.jsonl
rr_guard_neg: work\grayzone_acoustic_candidates\rr_guard_neg.jsonl
target_consistency: work\grayzone_acoustic_candidates\target_consistency.jsonl
target_consistency_pos: work\grayzone_acoustic_candidates\target_consistency_pos.jsonl
target_consistency_neg: work\grayzone_acoustic_candidates\target_consistency_neg.jsonl
```

## 4. Top 20 样本

| ID | Split | Group | Use | Priority | Tags |
| --- | --- | --- | --- | ---: | --- |
| neg/cmd_1003.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;high_segment_score;long_output_text;low_snr;low_speech_ratio |
| neg/cmd_1006.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;low_segment_score;low_snr;low_speech_ratio |
| neg/cmd_1020.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | low_speech_ratio |
| neg/cmd_1028.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;low_snr;low_speech_ratio |
| neg/cmd_1038.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | high_domain_score;low_f0_similarity;low_segment_score;low_speech_ratio |
| neg/cmd_1075.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;high_domain_score;high_spectral_flatness;low_segment_score;low_speech_ratio |
| neg/cmd_1076.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | high_domain_score;long_output_text;low_speech_ratio |
| neg/cmd_5028.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;high_spectral_flatness;low_snr;low_speech_ratio |
| neg/cmd_5096.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | high_domain_score;low_voiced_ratio |
| neg/cmd_5155.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;high_domain_score;high_spectral_flatness;low_f0_similarity;low_segment_score;low_speech_ratio |
| neg/cmd_5183.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | high_domain_score;low_f0_similarity;low_segment_score |
| neg/cmd_5267.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | high_segment_score;long_output_text;low_domain_score;low_speech_ratio |
| neg/cmd_5303.wav | neg | `rr_guard` | rr_guard_candidate | 176.000 | acoustic_noise_floor;high_spectral_flatness;low_segment_score;low_voiced_ratio |
| neg/cmd_1013.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 | high_segment_score |
| neg/cmd_1031.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 | high_domain_score;low_segment_score |
| neg/cmd_1067.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 |  |
| neg/cmd_1068.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 | high_domain_score;high_segment_score |
| neg/cmd_1069.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 | low_segment_score |
| neg/cmd_5034.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 | high_domain_score |
| neg/cmd_5077.wav | neg | `rr_guard` | rr_guard_candidate | 168.000 | high_domain_score |
