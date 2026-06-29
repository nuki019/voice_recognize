# XH-202615 V17 Difficulty Router Shadow Results

本文档记录 V17 阶段一 shadow router。该阶段只读取既有推理/声学特征 CSV，输出 route 和 difficulty 标签，不生成或修改提交 JSON。

## 1. 边界

- 默认提交仍保持 `run_final.ps1 -Profile v5_post_block`。
- 本轮不修改 ASR、CAM++、segment evidence、post-ASR block 或提交 JSON。
- 路由只使用推理期可计算特征；`label/cer/ref_chars` 仅用于离线分桶评估。
- stress 中解析到的 `snr/overlap/noise_mode` 只用于评估分桶，不参与 `route_tag` 判定。

## 2. Router 阈值

```json
{
  "fast_snr_db": 12.0,
  "fast_f0_similarity": 0.65,
  "fast_flatness": 0.4,
  "fast_speaker_score": 0.42,
  "fast_segment_mean": 0.34,
  "fast_domain_score": 0.35,
  "hard_snr_db": 5.0,
  "hard_speech_ratio": 0.2,
  "hard_f0_similarity": 0.35,
  "hard_hnr_similarity": 0.35,
  "hard_speaker_score": 0.22,
  "hard_segment_mean": 0.2,
  "low_margin_speaker": 0.28,
  "low_margin_segment": 0.28,
  "high_margin_speaker": 0.42,
  "high_margin_segment": 0.34
}
```

## 3. Dataset: `full_a`

- input: `outputs/v11_full_a_v5_acoustic_features.csv`
- output: `outputs/v17_route_shadow_full_a.csv`
- rows: `1838`
- CER: `0.396131`
- RR: `0.930380`
- route missing rate: `0.000000`
- route runtime p95: `0.021 ms/sample`

### 3.1 By Route

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HardPath` | 1309 | 855 | 0.472429 | 2793/5912 | 299 | 454 | 0.953744 | 21 |
| `NormalPath` | 390 | 372 | 0.355294 | 906/2550 | 13 | 18 | 0.444444 | 10 |
| `FastPath` | 139 | 137 | 0.065714 | 69/1050 | 0 | 2 | 0.000000 | 2 |

### 3.2 By Difficulty

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hard` | 1309 | 855 | 0.472429 | 2793/5912 | 299 | 454 | 0.953744 | 21 |
| `Medium` | 390 | 372 | 0.355294 | 906/2550 | 13 | 18 | 0.444444 | 10 |
| `Easy` | 139 | 137 | 0.065714 | 69/1050 | 0 | 2 | 0.000000 | 2 |

### 3.3 By Decision Margin

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low` | 1041 | 593 | 0.578815 | 2295/3965 | 291 | 448 | 0.962054 | 17 |
| `high` | 474 | 469 | 0.243794 | 825/3384 | 2 | 5 | 0.000000 | 5 |
| `medium` | 323 | 302 | 0.299584 | 648/2163 | 19 | 21 | 0.476190 | 11 |

## 3. Dataset: `locked_stress`

- input: `outputs/v11_local_rescue_locked_b_acoustic_features.csv`
- output: `outputs/v17_route_shadow_locked_b.csv`
- rows: `1800`
- CER: `0.741628`
- RR: `0.874444`
- route missing rate: `0.000000`
- route runtime p95: `0.024 ms/sample`

### 3.1 By Route

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HardPath` | 1725 | 844 | 0.726894 | 4365/6005 | 450 | 881 | 0.892168 | 95 |
| `NormalPath` | 67 | 51 | 1.014286 | 355/350 | 16 | 16 | 0.062500 | 15 |
| `FastPath` | 8 | 5 | 0.542857 | 19/35 | 0 | 3 | 0.000000 | 3 |

### 3.2 By Difficulty

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hard` | 1791 | 893 | 0.742032 | 4703/6338 | 464 | 898 | 0.876392 | 111 |
| `Medium` | 9 | 7 | 0.692308 | 36/52 | 2 | 2 | 0.000000 | 2 |

### 3.3 By Decision Margin

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low` | 1495 | 642 | 0.758538 | 3487/4597 | 411 | 853 | 0.903869 | 82 |
| `medium` | 210 | 170 | 0.742550 | 897/1208 | 53 | 40 | 0.400000 | 24 |
| `high` | 95 | 88 | 0.606838 | 355/585 | 2 | 7 | 0.000000 | 7 |

### 3.4 Stress Buckets

#### SNR

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `medium` | 1200 | 600 | 0.735446 | 3133/4260 | 304 | 600 | 0.873333 | 76 |
| `hard` | 600 | 300 | 0.753991 | 1606/2130 | 162 | 300 | 0.876667 | 37 |

#### Overlap

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hard` | 720 | 360 | 0.793818 | 2029/2556 | 200 | 360 | 0.872222 | 46 |
| `medium` | 720 | 360 | 0.707746 | 1809/2556 | 170 | 360 | 0.872222 | 46 |
| `easy` | 360 | 180 | 0.705008 | 901/1278 | 96 | 180 | 0.883333 | 21 |

#### Noise Mode

| Bucket | Rows | Pos | CER | Edits/Ref | False Rejects | Neg | RR | False Accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | 600 | 300 | 0.644131 | 1372/2130 | 119 | 300 | 0.843333 | 47 |
| `hard` | 600 | 300 | 0.971831 | 2070/2130 | 235 | 300 | 0.913333 | 26 |
| `medium` | 600 | 300 | 0.608920 | 1297/2130 | 112 | 300 | 0.866667 | 40 |

## 4. Gate 判定

| Gate | Result | 说明 |
| --- | --- | --- |
| Shadow mode | pass | 本脚本只生成 CSV/报告，不修改提交 JSON |
| 特征覆盖 | pass if missing rate < 1% | 见各 dataset `route missing rate` |
| 路由耗时 | pass if p95 < 10ms/sample | 见各 dataset p95 |
| 分桶报告 | pass | Full A 与 locked stress 均输出 route/difficulty bucket |
| 默认策略 | pass | 未接入 `run_final.ps1` 默认 profile |

## 5. 下一步

1. 基于本报告选择 V18 dynamic segment evidence 的 Fast/Normal/Hard shadow 条件。
2. V18 必须先做 exact-output 优化；若输出不一致，则转入 metric-safe 候选完整验证。
3. 不允许根据 locked stress 结果反复调 V17 阈值；如需调参，应在 A 集开发切分中完成并重新生成 held-out stress。
