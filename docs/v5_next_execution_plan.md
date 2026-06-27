# XH-202615 V5 下一轮执行计划与运行监控

本文档承接 `docs/final_v4_v5_implementation_report.md`，用于指导下一轮实验执行。结论先行：**V4.2 仍是原始 A 集上的最佳平衡候选，但 stress eval 已暴露隐藏 B 风险；20x20 放大版 baseline、soft gate 对比、post-ASR block 离线搜索、full A 在线一致性验证和分组稳定性检验已完成，下一步应做独立 stress manifest 验证。**

## 1. 当前固定状态

| 配置 | 正样本 CER | 负样本 RR | 正样本误拒 | 负样本误接受 | 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| ASR-only `SenseVoice + VAD` | `0.372056` | - | - | - | 正样本上界参考 |
| V2 `calibrated_dynamic` | `0.402019` | `0.898734` | `341/1364` | `48/474` | 默认安全回滚 |
| V4 online `calibrated_model` | `0.390980` | `0.898734` | `295/1364` | `48/474` | 平衡候选 |
| V4.2 online + grammar | `0.389403` | `0.898734` | `295/1364` | `48/474` | 当前 A-like 最佳候选 |
| V4.1 RR-priority | `0.398129` | `0.915612` | `301/1364` | `40/474` | RR 优先备选 |

压力集小样本结果：

| Split | Rows | Metric | Value |
| --- | ---: | --- | ---: |
| Positive stress | `90` | CER | `0.858730` |
| Negative stress | `90` | RR | `0.622222` |
| `0dB` all modes | `30/30` | CER/RR | `0.909524 / 0.600000` |
| `50%` overlap all modes | `18/18` | CER/RR | `0.873016 / 0.500000` |

20x20 放大版结果：

| Split / Slice | Rows | Metric | Value |
| --- | ---: | --- | ---: |
| Positive stress 20x20 overall | `900` | CER | `0.749067` |
| Negative stress 20x20 overall | `900` | RR | `0.857778` |
| `0dB` all modes | `300/300` | CER/RR | `0.743066 / 0.866667` |
| `50%` overlap all modes | `180/180` | CER/RR | `0.759935 / 0.822222` |

这说明当前模型在原始 A 集有效，但对低 SNR、重叠语音、强干扰条件不稳。20x20 相比 2x2 更稳定，但仍不达隐藏 B 风险目标。

20x20 soft gate 复核：

| Profile | Positive CER | Negative RR | 结论 |
| --- | ---: | ---: | --- |
| V4.2 baseline | `0.749067` | `0.857778` | 压力基线 |
| soft default `0.28/9dB` | `0.746959` | `0.861111` | 弱收益，耗时增加 |
| soft strict `0.45/12dB` | `0.764964` | `0.861111` | CER 退化，不建议 |
| post-block `text_len>=11 AND segment_mean_score<=0.28` | `0.696513` | `0.923333` | 当前 V5 候选 |

## 2. 新增运行监控

`src/infer.py` 新增可选参数：

```powershell
--runtime-report outputs\<run_name>_runtime.json
```

运行结束后 JSON 会记录：

- 输入、输出、样本数、正负样本数。
- CER、RR、总耗时、单条平均耗时。
- 原始命令音频总时长、RTF。
- ASR 调用数、跳过 ASR 数。
- enhancer 类型、触发次数、触发率、保留片段比例。
- segment evidence 触发次数。
- 词典纠错与领域语法纠错次数。
- CUDA peak allocated/reserved 显存峰值。
- 进程 RSS 内存；若 `psutil` 不可用则为 `null`。

该参数只写运行报告，不改变推理决策。后续所有全 A、stress、soft gate/TSE 实验都应开启。

V4.2 示例：

```powershell
conda run -n voice-recognize python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v42_runtime.json --error-csv outputs\pos_v42_runtime_errors.csv --runtime-report outputs\pos_v42_runtime_report.json --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_model --calibrated-model-config configs\speaker_aware_v4_calibrated.yaml --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --domain-grammar-correction true --domain-entity-file configs\domain_entities.yaml --with-label
```

## 3. 下一轮执行顺序

### Step 1：放大 stress eval

状态：已完成。

目标：把小型 `2/2` 目标样本扩到至少 `20/20`，避免单样本偶然性。

```powershell
python -m src.build_stress_eval_set --data-root datasetA --pos-jsonl datasetA\pos.jsonl --neg-jsonl datasetA\neg.jsonl --output-dir outputs\stress_eval_audio_20x20 --pos-output-jsonl outputs\stress_eval_pos_20x20.jsonl --neg-output-jsonl outputs\stress_eval_neg_20x20.jsonl --manifest-output outputs\stress_eval_manifest_20x20.csv --max-pos-targets 20 --max-neg-targets 20 --snrs=-5,0,5 --overlaps 0,25,50,75,100 --noise-modes speech,white,steady --seed 202615
```

验收：已生成 `900/900` stress rows，并记录 manifest hash。

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/stress_eval_manifest_20x20.csv` | `1800` | `9ACCD9EA26C223F21FBEF9A4C55F59A03B519570DA75A05E82DC9CA26DF97620` |
| `outputs/stress_eval_pos_20x20.jsonl` | `900` | `E23A28AFAC70556625017A72606ED7CFF6800DF6E5B46070D29A9B39D15412FC` |
| `outputs/stress_eval_neg_20x20.jsonl` | `900` | `2F8CF3AEF252C9961CA87675ABF63D8F0A79E777BB433E7D6551EA9AB9B3F84F` |

### Step 2：在同一 manifest 上跑 V4.2 baseline

状态：已完成。

目标：获得可与 soft gate/TSE 严格对比的基准，不再混用不同 stress 集。

要求：

- 正样本和负样本都开启 `--runtime-report`。
- `--data-root` 使用 `.`，因为 stress JSONL 同时引用 `datasetA/...` 和 `outputs/...`。
- 聚合输出独立命名为 `outputs/stress_eval_metrics_20x20_v42.csv`。

验收：

- 输出 overall、SNR、overlap、noise mode 分组指标。
- 同时记录总耗时、RTF、显存峰值。

结果：

| Split | Rows | CER/RR | Duration | RTF | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive stress 20x20 | `900` | CER `0.749067` | `528.371s` | `0.1382` | `997.217 MB` |
| Negative stress 20x20 | `900` | RR `0.857778` | `588.458s` | `0.1092` | `1017.809 MB` |

### Step 3：soft segment gate 对比

状态：已完成。结论：不默认启用；保留为 post-ASR block 特征来源。

先在同一 `20x20` stress manifest 上跑两档：

```text
soft_default: threshold=0.28, attenuation=9dB
soft_strict:  threshold=0.45, attenuation=12dB
```

目标不是直接替代 V4.2，而是回答两个问题：

- `0dB` 与 `50% overlap` 是否有稳定改善。
- 负样本 RR 是否能从 `0.622222` 的小样本水平恢复。

结果：

| Profile | Positive CER | Negative RR | Pos duration | Neg duration |
| --- | ---: | ---: | ---: | ---: |
| soft default | `0.746959` | `0.861111` | `779.541s` | `778.296s` |
| soft strict | `0.764964` | `0.861111` | `525.402s` | `716.751s` |

判断：soft gate 对 stress 只有弱收益，且 strict 会伤正样本 CER。不应继续把它作为默认音频增强链路，应转向 post-ASR block。

### Step 4：post-ASR 二次拦截

状态：离线搜索、apply 和 full A 在线一致性验证均已完成；仍需独立验证，不能直接替换默认配置。

当前 false accept 主要不是 V4 rescue 造成，而是 V2/V4 原本已接受的负样本。下一步应新增一个只拦截已接受样本的 post-ASR block 策略。

候选特征：

- `domain_score`
- `domain_grammar_syntax_valid`
- `domain_grammar_blacklist_hits`
- `cmd_duration_s`
- `cmd_speech_ratio`
- `cmd_snr_db`
- `rms_ratio`
- `segment_max_score`
- `segment_kept_ratio`
- `enhancer_kept_ratio`
- `enhancer_max_segment_score`

约束：

- 只允许把 accepted 改成 rejected，不允许用该模块救援 rejected。
- 不使用 `label`、`cer`、`ref_chars`、完整 dev 标签词典作为推理特征。
- 先在 full A CSV 和 `20x20` stress CSV 上离线搜索，再决定是否进 `infer.py`。

验收优先级：

1. A 集 RR 高于 `0.898734`，且 CER 不高于 `0.402019`。
2. stress RR 明显高于 V4.2 baseline。
3. `0dB`、`50% overlap` 两个切片不能比 V4.2 更差。

当前推荐规则：

```text
text_len>=11 AND segment_mean_score<=0.28
```

离线 replay 结果：

| Dataset | CER | RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| Full A V5 post-block | `0.396131` | `0.930380` | `312` | `33` |
| 20x20 stress V5 post-block | `0.696513` | `0.923333` | `420` | `69` |

在线一致性验证：

| Split | CER/RR | Trigger | Duration |
| --- | ---: | ---: | ---: |
| Full A positive online | CER `0.396131` | `17` blocks | `389.810s` |
| Full A negative online | RR `0.930380` | `15` blocks | `116.145s` |

分组稳定性验证：

| Group set | Positive CER non-worse | Negative RR non-worse |
| --- | ---: | ---: |
| `noise_mode + snr_db + overlap_pct + target_index` | `31/31` | `31/31` |

下一步：重新生成一个未参与搜索的 stress manifest 做独立验证。

### Step 5：TSE 接入决策

只有满足以下任一条件，才进入 TSE 模型接入：

- soft gate 在 stress 上有方向性收益，但上限不足。
- post-ASR block 能控 RR，但正样本 CER 仍被重叠语音拖垮。

TSE 触发范围应限制在灰区或压力高风险样本，避免全量耗时失控。

## 4. 最终提交前验收表

| 项目 | 最低要求 | 优先目标 |
| --- | --- | --- |
| A 集正样本 CER | 不差于 V2 `0.402019` | `<=0.389403` |
| A 集负样本 RR | 不差于 `0.898734` | `>=0.915612` |
| stress `0dB` CER/RR | 不差于 V4.2 stress baseline | 明显改善 |
| stress `50% overlap` CER/RR | 不差于 V4.2 stress baseline | 明显改善 |
| 运行耗时 | 记录总耗时与 RTF | 全 A 尽量接近 V2/V4 |
| 显存 | 记录 peak allocated/reserved | 不引入不可控峰值 |
| 泄漏风险 | 不使用标签字段/完整 dev 标签词典做接受信号 | 所有规则可解释、可关闭 |

## 5. 当前推荐

短期提交仍建议保留：

```text
default rollback: V2 calibrated_dynamic
A-like candidate: V4.2 calibrated_model + after-decision grammar
RR-priority: V4.1 stump block
research only: soft_segment_gate / future TSE
```

下一步优先执行独立 stress manifest 验证；只有在未参与搜索的数据上仍稳定的模块，才进入默认候选链路。
