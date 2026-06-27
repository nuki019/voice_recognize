# XH-202615 SNR / 重叠压力评测结果

本文档记录阶段 5 的压力评测集构造脚本、V4.2 baseline 运行结果和隐藏 B 风险判断。结论先行：**V4.2 在原始 A 集上稳定，但在合成 SNR/重叠压力集上明显退化；下一步必须围绕目标说话人提取或后置 block 策略继续优化。**

## 1. 实现内容

新增脚本：

```text
src/build_stress_eval_set.py
src/evaluate_stress_results.py
```

`build_stress_eval_set.py` 生成：

- 正样本 stress JSONL：目标命令来自正样本，干扰来自负样本或合成噪声。
- 负样本 stress JSONL：唤醒音频来自负样本，命令音频叠加正样本命令或噪声，用来测试误接受。
- manifest：记录每条样本来源、SNR、重叠率、干扰模式、混合比例和输出路径。

支持网格：

- SNR：`-5/0/5dB`
- 重叠率：`0/25/50/75/100%`
- 干扰模式：`speech/white/steady`
- 随机种子：`202615`

`evaluate_stress_results.py` 聚合：

- overall CER/RR
- 按 noise mode 聚合
- 跨 noise mode 按 SNR 聚合
- 跨 noise mode 按 overlap 聚合
- 按 noise mode + SNR + overlap 明细

## 2. 构造命令

本轮先生成小型、可快速复现的压力集：

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio --pos-output-jsonl outputs\stress_eval_pos.jsonl --neg-output-jsonl outputs\stress_eval_neg.jsonl --manifest-output outputs\stress_eval_manifest.csv --max-pos-targets 2 --max-neg-targets 2 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202615
```

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest.csv` | `180` | `FA74CD7BD533E2A0915EF5D8FA6B5B47B4064D75A52D3B93033721EF8B81D2F3` |
| `outputs/stress_eval_pos.jsonl` | `90` | `E15D3D33640DF9A37C522A8EE97C8BEF232A74A43218194E125A5271D43D1682` |
| `outputs/stress_eval_neg.jsonl` | `90` | `68C22B4E2A687295220B33B2BF82A11F7688FC3F85188AD661C01D4A1A487B8F` |

说明：该集合每个 split 使用 2 条源目标样本，覆盖完整 SNR/overlap/noise 网格。它用于快速暴露方向性风险，不替代后续更大规模压力集。

## 3. V4.2 Baseline 命令

由于 stress JSONL 同时引用 `datasetA/...` 和 `outputs/...`，运行时 `--data-root` 使用当前目录：

```powershell
conda run -n voice-recognize python -m src.infer --data-root . --input-jsonl outputs\stress_eval_pos.jsonl --output outputs\stress_eval_pos_v42.json --error-csv outputs\stress_eval_pos_v42_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_model --calibrated-model-config configs\speaker_aware_v4_calibrated.yaml --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --domain-grammar-correction true --domain-entity-file configs\domain_entities.yaml --with-label
```

负样本命令同上，把输入输出换成 `outputs\stress_eval_neg.jsonl`、`outputs\stress_eval_neg_v42.json`、`outputs\stress_eval_neg_v42_errors.csv`，并移除 `--with-label`。

聚合命令：

```powershell
python -m src.evaluate_stress_results --manifest outputs\stress_eval_manifest.csv --pos-csv outputs\stress_eval_pos_v42_errors.csv --neg-csv outputs\stress_eval_neg_v42_errors.csv --output outputs\stress_eval_metrics.csv
```

## 4. 输出文件

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_pos_v42_errors.csv` | `90` | `1AB69FBA5CE3ACC6E95DE315500DD8A15FC64ED401FC335F529D04C5CEA3D0BC` |
| `outputs/stress_eval_neg_v42_errors.csv` | `90` | `78ED86F18CBB196E3C6B8CFD4B18B51D49E361A5D6780A69538BD28FBA7E9A53` |
| `outputs/stress_eval_pos_v42.json` | - | `0481C8CD4EE268FFAD1C3905CDB7AB78810857B50C2B172DE5EC13F2A5ED0687` |
| `outputs/stress_eval_neg_v42.json` | - | `86324AE81D996C7DE71093B0AA8140D8A0475C664A062122D95A9FC9C005C35B` |
| `outputs/stress_eval_metrics.csv` | `162` | `897EA33800E564245AA1F723E7BFBAD38BF3F0F9944538E17650253D9FC7B4A8` |

耗时：

| Split | Rows | Duration |
| --- | ---: | ---: |
| Positive stress | `90` | `17.849s` |
| Negative stress | `90` | `19.389s` |

## 5. Overall 结果

| Split | Rows | Metric | Value | Error count |
| --- | ---: | --- | ---: | ---: |
| Positive stress | `90` | CER | `0.858730` | `541/630` edits |
| Negative stress | `90` | RR | `0.622222` | `34/90` false accepts |

对比原始 A 集 V4.2：

| Dataset | Positive CER | Negative RR |
| --- | ---: | ---: |
| 原始 A 集 V4.2 | `0.389403` | `0.898734` |
| Stress eval V4.2 | `0.858730` | `0.622222` |

这说明当前模型仍明显依赖原始 A 集分布，在低 SNR/重叠/干扰场景下存在隐藏 B 风险。

## 6. 按干扰类型

| Split | Noise mode | Rows | CER/RR |
| --- | --- | ---: | ---: |
| Positive | `speech` | `30` | CER `1.071429` |
| Positive | `steady` | `30` | CER `0.714286` |
| Positive | `white` | `30` | CER `0.790476` |
| Negative | `speech` | `30` | RR `0.566667` |
| Negative | `steady` | `30` | RR `0.533333` |
| Negative | `white` | `30` | RR `0.766667` |

语音干扰对正样本最致命；稳态噪声对负样本 RR 也有明显破坏。

## 7. 跨干扰类型按 SNR

| Split | SNR | Rows | CER/RR |
| --- | ---: | ---: | ---: |
| Positive | `-5dB` | `30` | CER `0.847619` |
| Positive | `0dB` | `30` | CER `0.909524` |
| Positive | `5dB` | `30` | CER `0.819048` |
| Negative | `-5dB` | `30` | RR `0.633333` |
| Negative | `0dB` | `30` | RR `0.600000` |
| Negative | `5dB` | `30` | RR `0.633333` |

本轮小样本下 SNR 趋势不完全单调，原因是每档只有 30 条且包含不同干扰模式；后续放大样本数后再判断稳定趋势。

## 8. 跨干扰类型按重叠率

| Split | Overlap | Rows | CER/RR |
| --- | ---: | ---: | ---: |
| Positive | `0%` | `18` | CER `0.809524` |
| Positive | `25%` | `18` | CER `0.809524` |
| Positive | `50%` | `18` | CER `0.873016` |
| Positive | `75%` | `18` | CER `0.873016` |
| Positive | `100%` | `18` | CER `0.928571` |
| Negative | `0%` | `18` | RR `0.444444` |
| Negative | `25%` | `18` | RR `0.666667` |
| Negative | `50%` | `18` | RR `0.500000` |
| Negative | `75%` | `18` | RR `0.722222` |
| Negative | `100%` | `18` | RR `0.777778` |

正样本在 `50%` 以上重叠明显恶化；负样本在 `0%` 和 `50%` 情况下误接受较多，说明非重叠干扰和部分重叠干扰都可能触发错误命令。

## 9. 关键验收点

目标要求中提到至少关注 `0dB` 和 `50%` 重叠：

| Slice | Positive CER | Negative RR |
| --- | ---: | ---: |
| `0dB` all modes | `0.909524` | `0.600000` |
| `50%` overlap all modes | `0.873016` | `0.500000` |

当前 V4.2 没有通过压力集目标，不能据此认为隐藏 B 稳定。

## 10. 结论与下一步

当前阶段 5 已完成：

- 压力集构造脚本。
- stress manifest。
- V4.2 baseline 推理。
- 按 SNR / overlap / noise mode 聚合指标。

下一步建议：

1. 放大 stress eval 至至少 `20` 个正样本目标和 `20` 个负样本目标。
2. 在同一 manifest 上跑 `soft_segment_gate` 与 strict soft gate，对比是否改善 `0dB`、`50%` overlap。
3. 增加 post-ASR block：当 `enhancer_kept_ratio=0` 且 V4 为 high-score accepted 时，用 grammar/template 黑名单二次拒识。
4. 只在 stress eval 上证明有效后，再考虑 TSE 模型接入；否则 TSE 很可能只是增加耗时。
