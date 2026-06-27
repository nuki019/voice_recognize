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

1. 已完成 20x20 放大版 stress eval baseline，见下一节。
2. 在同一 20x20 manifest 上跑 `soft_segment_gate` 与 strict soft gate，对比是否改善 `0dB`、`50%` overlap。
3. 增加 post-ASR block：当 V4 已接受但文本/语法/分段证据弱时，只允许二次拦截，不允许二次救援。
4. 只在 stress eval 上证明有效后，再考虑 TSE 模型接入；否则 TSE 很可能只是增加耗时。

## 11. 20x20 放大版 V4.2 Baseline

为降低 2x2 小样本偶然性，本轮把 stress eval 放大到 `20` 个正样本目标和 `20` 个负样本目标。每个 split 覆盖：

- SNR：`-5/0/5dB`
- 重叠率：`0/25/50/75/100%`
- 干扰模式：`speech/white/steady`
- 正样本 stress rows：`900`
- 负样本 stress rows：`900`
- manifest rows：`1800`

构造命令：

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_20x20 --pos-output-jsonl outputs\stress_eval_pos_20x20.jsonl --neg-output-jsonl outputs\stress_eval_neg_20x20.jsonl --manifest-output outputs\stress_eval_manifest_20x20.csv --max-pos-targets 20 --max-neg-targets 20 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202615
```

输入与 manifest：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_20x20.csv` | `1800` | `9ACCD9EA26C223F21FBEF9A4C55F59A03B519570DA75A05E82DC9CA26DF97620` |
| `outputs/stress_eval_pos_20x20.jsonl` | `900` | `E23A28AFAC70556625017A72606ED7CFF6800DF6E5B46070D29A9B39D15412FC` |
| `outputs/stress_eval_neg_20x20.jsonl` | `900` | `2F8CF3AEF252C9961CA87675ABF63D8F0A79E777BB433E7D6551EA9AB9B3F84F` |

V4.2 baseline 输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_pos_20x20_v42_errors.csv` | `900` | `AA43354860130F8B875524B342CCD0A70A318CBC78BA1C31812F81157EA3F788` |
| `outputs/stress_eval_neg_20x20_v42_errors.csv` | `900` | `B70F82C21052E2BDA8CF1BAAADB6381DA966A9616FDEAD2FE2CD1DE1615251DA` |
| `outputs/stress_eval_metrics_20x20_v42.csv` | `162` | `DD7380592178E6AB200EE1B5B20EDA8DC90CD0CD50133AD9DC4A81486121C9EC` |
| `outputs/stress_eval_pos_20x20_v42_runtime.json` | - | `18B98F223D9EED302E05B60A9D4F34D84BF53F59DB55D8916A951ADF0F26D1A0` |
| `outputs/stress_eval_neg_20x20_v42_runtime.json` | - | `3EEC901C2F66A30D55C771B5A7AE000D18B9CF69DEE0BD6E13F099955E426BA7` |

整体结果：

| Split | Rows | Metric | Value | Error count |
| --- | ---: | --- | ---: | ---: |
| Positive stress 20x20 | `900` | CER | `0.749067` | `4618/6165` edits |
| Negative stress 20x20 | `900` | RR | `0.857778` | `128/900` false accepts |

运行资源：

| Split | Duration | RTF | ASR calls | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: |
| Positive stress 20x20 | `528.371s` | `0.1382` | `666/900` | `997.217 MB` |
| Negative stress 20x20 | `588.458s` | `0.1092` | `313/900` | `1017.809 MB` |

按干扰类型：

| Split | Noise mode | Rows | CER/RR | Error count |
| --- | --- | ---: | ---: | ---: |
| Positive | `speech` | `300` | CER `1.169343` | false rejects `168` |
| Positive | `steady` | `300` | CER `0.489051` | false rejects `92` |
| Positive | `white` | `300` | CER `0.588808` | false rejects `107` |
| Negative | `speech` | `300` | RR `0.806667` | false accepts `58` |
| Negative | `steady` | `300` | RR `0.860000` | false accepts `42` |
| Negative | `white` | `300` | RR `0.906667` | false accepts `28` |

按 SNR：

| Split | SNR | Rows | CER/RR | Error count |
| --- | ---: | ---: | ---: | ---: |
| Positive | `-5dB` | `300` | CER `0.815572` | false rejects `143` |
| Positive | `0dB` | `300` | CER `0.743066` | false rejects `117` |
| Positive | `5dB` | `300` | CER `0.688564` | false rejects `107` |
| Negative | `-5dB` | `300` | RR `0.860000` | false accepts `42` |
| Negative | `0dB` | `300` | RR `0.866667` | false accepts `40` |
| Negative | `5dB` | `300` | RR `0.846667` | false accepts `46` |

按重叠率：

| Split | Overlap | Rows | CER/RR | Error count |
| --- | ---: | ---: | ---: | ---: |
| Positive | `0%` | `180` | CER `0.729116` | false rejects `55` |
| Positive | `25%` | `180` | CER `0.740470` | false rejects `60` |
| Positive | `50%` | `180` | CER `0.759935` | false rejects `67` |
| Positive | `75%` | `180` | CER `0.755069` | false rejects `85` |
| Positive | `100%` | `180` | CER `0.760746` | false rejects `100` |
| Negative | `0%` | `180` | RR `0.805556` | false accepts `35` |
| Negative | `25%` | `180` | RR `0.833333` | false accepts `30` |
| Negative | `50%` | `180` | RR `0.822222` | false accepts `32` |
| Negative | `75%` | `180` | RR `0.900000` | false accepts `18` |
| Negative | `100%` | `180` | RR `0.927778` | false accepts `13` |

20x20 结论：

- 放大后整体 RR 从小样本 `0.622222` 回升到 `0.857778`，说明 2x2 小样本对负样本风险有偏置，但仍低于原始 A 集 `0.898734`。
- 正样本 CER 从小样本 `0.858730` 改善到 `0.749067`，但仍远差于原始 A 集 V4.2 的 `0.389403`。
- 语音干扰是最大瓶颈：正样本 CER `1.169343`，负样本 RR `0.806667`。
- `0dB` 和 `50% overlap` 切片仍未通过压力目标：`0dB` CER/RR 为 `0.743066/0.866667`，`50% overlap` CER/RR 为 `0.759935/0.822222`。
- 下一步应在同一 20x20 manifest 上跑 soft gate default/strict；若仍无收益，优先做 post-ASR block，而不是继续调静态阈值。

## 12. 20x20 Soft Gate 对比

本轮在相同 `outputs/stress_eval_manifest_20x20.csv` 上评估 soft gate default 与 strict。两档均为全量触发，即 `enhancer_trigger_rate=1.0`。

参数：

| Profile | threshold | attenuation | window | hop |
| --- | ---: | ---: | ---: | ---: |
| `soft_default` | `0.28` | `9dB` | `1.2s` | `0.6s` |
| `soft_strict` | `0.45` | `12dB` | `1.2s` | `0.6s` |

输出文件：

| Profile | 文件 | 行数 | SHA256 |
| --- | --- | ---: | --- |
| `soft_default` | `outputs/stress_eval_pos_20x20_soft_default_errors.csv` | `900` | `0E28C12CF5E74A2BC4A31B4859508A5A44CE194B94A72A77C3512AD6F160C0F0` |
| `soft_default` | `outputs/stress_eval_neg_20x20_soft_default_errors.csv` | `900` | `B55231F4E431123CF1429B65F3091693285D421CA863763D2DA02B32A8E2A48C` |
| `soft_default` | `outputs/stress_eval_metrics_20x20_soft_default.csv` | `162` | `703169CA7D9CCDF3D134329A44E16FE60A610CFE03FA8310731A1694C78F88BE` |
| `soft_default` | `outputs/stress_eval_pos_20x20_soft_default_runtime.json` | - | `F5AE5B1AB39BFEBCD6D4DA97CB1DCE8F4A57ED5AC98E32C67143B4E41468F2F9` |
| `soft_default` | `outputs/stress_eval_neg_20x20_soft_default_runtime.json` | - | `EAA4D2C06C892261C8D85172964116BC6E91B3C833F34BFEB50166AB65A857EC` |
| `soft_strict` | `outputs/stress_eval_pos_20x20_soft_strict_errors.csv` | `900` | `6A1C433915A643A1ABB8499187D3D54A47CCF2E0EACBC2128B1F944E58CF0C6E` |
| `soft_strict` | `outputs/stress_eval_neg_20x20_soft_strict_errors.csv` | `900` | `C34004E044B9D26121620C2DA8B8F0F014E49122764435AAD7A79A40AA2EAFBB` |
| `soft_strict` | `outputs/stress_eval_metrics_20x20_soft_strict.csv` | `162` | `BC3C7252212473F4F46E0F2E23E2F1B8CFA18779F53945D5D0326EF105ACC442` |
| `soft_strict` | `outputs/stress_eval_pos_20x20_soft_strict_runtime.json` | - | `671A55B0CDE70DD1382DB35289821079804604DAA3BC74FDD24F7EA03C13699B` |
| `soft_strict` | `outputs/stress_eval_neg_20x20_soft_strict_runtime.json` | - | `85F30221DBE6C5979B539449E94E94BA5AC820173E0FE7A0FD8B182DF229D21A` |

整体对比：

| Profile | Positive CER | Negative RR | False rejects | False accepts | Pos duration | Neg duration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V4.2 baseline | `0.749067` | `0.857778` | `367` | `128` | `528.371s` | `588.458s` |
| soft default | `0.746959` | `0.861111` | `365` | `125` | `779.541s` | `778.296s` |
| soft strict | `0.764964` | `0.861111` | `373` | `125` | `525.402s` | `716.751s` |

关键切片：

| Profile | `0dB` CER/RR | `50% overlap` CER/RR | speech CER/RR |
| --- | ---: | ---: | ---: |
| V4.2 baseline | `0.743066 / 0.866667` | `0.759935 / 0.822222` | `1.169343 / 0.806667` |
| soft default | `0.730414 / 0.870000` | `0.765612 / 0.827778` | `1.163504 / 0.810000` |
| soft strict | `0.756204 / 0.873333` | `0.781833 / 0.827778` | `1.171776 / 0.810000` |

资源与触发：

| Profile | Pos RTF | Neg RTF | Pos kept ratio | Neg kept ratio | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.2 baseline | `0.1382` | `0.1092` | - | - | `1017.809 MB` |
| soft default | `0.2038` | `0.1444` | `0.172114` | `0.007954` | `1026.177 MB` |
| soft strict | `0.1374` | `0.1330` | `0.042802` | `0.000000` | `1026.177 MB` |

结论：

- soft default 有方向性但收益很小：整体 CER 只降低 `0.002108`，RR 只提升 `0.003333`。
- soft default 对 `0dB` CER 有改善，但 `50% overlap` CER 变差，说明它不是稳定的重叠语音解决方案。
- soft strict 没有比 default 多带来 RR，且整体 CER 明显变差。
- 两档 soft gate 都不建议进入默认链路；下一步应使用 `enhancer_kept_ratio`、`enhancer_max_segment_score`、语法信号和质量信号训练/搜索 post-ASR block，而不是继续单独替换 ASR 音频。

## 13. 20x20 Post-ASR Block 对比

在同一 20x20 manifest 上，离线搜索得到当前推荐规则：

```text
text_len>=11 AND segment_mean_score<=0.28
```

该规则只拦截已接受样本，不救援已拒识样本。

整体对比：

| Profile | Positive CER | Negative RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| V4.2 baseline | `0.749067` | `0.857778` | `367` | `128` |
| soft default | `0.746959` | `0.861111` | `365` | `125` |
| soft strict | `0.764964` | `0.861111` | `373` | `125` |
| post-ASR block | `0.696513` | `0.923333` | `420` | `69` |

关键切片：

| Slice | V4.2 CER/RR | Post-block CER/RR |
| --- | ---: | ---: |
| `0dB` all modes | `0.743066 / 0.866667` | `0.695377 / 0.933333` |
| `50%` overlap all modes | `0.759935 / 0.822222` | `0.717762 / 0.916667` |
| `speech` all SNR/overlap | `1.169343 / 0.806667` | `1.011679 / 0.946667` |

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/post_asr_block_search_v42_features.csv` | `200` | `599E362C8587AF9298CFAD34A23422971AC40936A5A543BAD3687A15EECAAEEE` |
| `outputs/stress_eval_metrics_20x20_post_block_textlen_segmean.csv` | `162` | `DB7C0EDBED58407CE0F9149074F6BE82074876C6095C8A55242834B4EC69B64F` |

结论：post-ASR block 明显优于 soft gate 单独替换音频，是当前最值得继续验证的 V5 方向。由于规则来自 full A + stress 离线搜索，下一步必须做分组稳定性检验和在线一致性验证，不能直接替换默认 V2。
