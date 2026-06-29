# XH-202615 V11 声学融合判决器离线结果

本文档汇总 `python -m src.train_acoustic_fusion_decision` 的 full-A 5 折 OOF 结果。V11 目前只是离线候选，不接入 `run_final.ps1`，也不修改 `v5_post_block` 默认阈值。

## 1. 输入与边界

- 输入特征：`outputs/v11_full_a_v5_acoustic_features.csv`
- 候选文本：当前 V5 已接受样本使用 `content`；V5 拒识样本使用 `raw_asr_text` 作为可救援文本。
- 决策任务：只决定接受候选文本或输出空串拒识。
- 推理特征不使用 `label`、`cer`、`ref_chars`；这些字段只用于离线 OOF 监督和指标计算。

## 2. 指标

| Profile | CER | RR | 近似 A 分 | 正样本误拒 | 负样本误接受 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline_v5 | 0.396131 | 0.930380 | 0.613699 | 312 | 33 |
| v11_oof | 0.409693 | 0.928270 | 0.607431 | 333 | 34 |

## 3. Fold 阈值

| Fold | Threshold | Train CER | Train RR | Train quality | Constraint met |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.610000 | 0.409487 | 0.950649 | 0.616465 | False |
| 1 | 0.460000 | 0.395489 | 0.921875 | 0.610554 | False |
| 2 | 0.570000 | 0.400626 | 0.953930 | 0.621321 | True |
| 3 | 0.490000 | 0.396123 | 0.935135 | 0.615605 | False |
| 4 | 0.580000 | 0.401618 | 0.956186 | 0.621827 | True |

## 4. 权重提示

| Feature | Mean abs weight | Mean signed weight |
| --- | ---: | ---: |
| calibrated_model_score | 0.909633 | 0.909633 |
| domain_score | 0.778293 | 0.778293 |
| raw_text_len | 0.762442 | -0.762442 |
| text_len | 0.650172 | 0.650172 |
| kws_snr_db | 0.497043 | -0.497043 |
| cmd_duration_s | 0.479199 | 0.479199 |
| cmd_spectral_flatness_mean | 0.349101 | -0.349101 |
| segment_mean_score | 0.337127 | -0.337127 |
| speaker_score | 0.271305 | 0.271305 |
| decision_speaker_score | 0.271305 | 0.271305 |
| cmd_spectral_centroid_mean_hz | 0.263228 | 0.263228 |
| cmd_snr_db | 0.213936 | 0.213936 |

## 5. 判断

- V11 OOF 未超过 V5，当前只能作为分析特征，不应替换默认。
- 下一步若继续推进，只能在相同 A manifest 上补 paired bootstrap/McNemar，并在 stress 集复核。
