# XH-202615 A 集声学特征 Probe 结果

本文档由 `python -m src.acoustic_features` 基于错误审计样本生成，只用于离线分析；没有接入默认推理链路，也没有改变 V5 post-block 阈值。

## 1. 输入与输出

- 输入样本数：`1838`
- 特征 CSV：`outputs\v11_full_a_v5_acoustic_features.csv`
- 摘要 JSON：`outputs\v11_full_a_v5_acoustic_features_summary.json`
- 声学读取失败：`0`

## 2. 统计摘要

- `noise_floor_flag=True`：`328`
- 平均 `f0_similarity`：`0.626633`
- 平均 `hnr_similarity`：`0.953806`
- 平均 `cmd_snr_db`：`16.740216`
- 平均 `cmd_spectral_flatness_mean`：`0.331916`

## 3. 样本类型分布

| Type | Count |
| --- | ---: |
| pass | 1179 |
| positive_transcription_error | 314 |
| positive_false_reject | 312 |
| negative_false_accept | 33 |

## 4. 使用边界

- `F0/HNR` 是轻量自相关近似值，只适合做候选特征和人工复核排序，不能直接作为最终阈值。
- `noise_floor_flag` 只表示低 SNR、高谱平坦度或低 speech ratio 风险，不等价于噪音类别标签。
- 下一步若训练融合判决器，必须使用交叉验证，并禁止把 `label/cer/ref_chars` 作为推理特征。
