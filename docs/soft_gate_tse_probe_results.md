# XH-202615 V5 Soft Segment Gate / TSE 预研结果

本文档记录阶段 4 的 soft segment gate 实现与小型真实 ASR probe。结论先行：**soft segment gate 已完成可运行工程闭环，但当前只适合作为预研与压力集候选，不建议替换 V4/V4.2 默认链路。**

## 1. 目标

早期 hard `segment_gate` 会把高分片段硬拼接后送入 ASR，已经在 Stage 2 probe 中证明会破坏语音连续性，导致正样本 CER 严重退化。本阶段改成 soft gate：

```text
识别音频
  -> 固定滑窗
  -> 每个窗口与唤醒音频做 speaker similarity
  -> 低相似窗口衰减 6-12dB
  -> 平滑增益包络
  -> 保持原时间轴写出 soft_gated.wav
  -> SenseVoice ASR
```

该方案不删除片段、不拼接片段，因此比 hard gate 更适合作为 TSE 前的低风险预研。

## 2. 实现内容

新增：

```text
src/soft_segment_gate.py
```

核心行为：

- 输出音频长度与原始识别音频一致。
- 默认窗口 `1.2s`，probe 使用 hop `0.6s`。
- 默认低相似窗口衰减 `9dB`。
- 对重叠窗口使用 Hann 权重生成平滑 gain envelope。
- 只写 `soft_gated.wav`，临时窗口 wav 评分后删除。

扩展：

```text
src/enhance.py
src/infer.py
```

新增 backend：

```text
--enhancer-backend soft_segment_gate
--segment-gate-hop-s 0.6
--soft-gate-attenuation-db 9.0
```

仍复用已有 enhancer 字段：

- `enhancer_backend`
- `enhanced_audio`
- `asr_audio`
- `enhancer_kept_segments`
- `enhancer_total_segments`
- `enhancer_kept_ratio`
- `enhancer_max_segment_score`
- `enhancer_mean_kept_score`

## 3. 工程 smoke

直接调用 enhancer：

| 检查项 | 结果 |
| --- | ---: |
| 输入音频时长 | `4.36s` |
| 输出音频时长 | `4.36s` |
| 输入 RMS | `0.039790` |
| 输出 RMS | `0.039771` |
| 输出文件 | `outputs/soft_gate_smoke/soft_gate_smoke/soft_gated.wav` |

`infer.py` smoke：

| 测试 | 结果 |
| --- | ---: |
| `label_oracle + speaker_backend=light + soft_segment_gate`，正样本 `limit=5` | CER `0.000000` |
| `empty + speaker_backend=light + soft_segment_gate`，负样本 `limit=5` | RR `1.000000` |

这只证明管线可运行，不作为模型效果证据。

## 4. Probe 构造

从 V4.2 grammar online full A 输出中抽取高风险样本：

- 正样本：20 条 V4.2 误拒样本，且 `speaker_score >= 0.14`。
- 负样本：20 条 V4.2 误接受样本，按 `speaker_score` 从高到低取前 20。

Probe manifest：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/soft_gate_probe_pos.jsonl` | `20` | `519030D935978E0208611205CFF07AEABD208419C39B43A6266D1931B2E9C661` |
| `outputs/soft_gate_probe_neg.jsonl` | `20` | `C4D30BE8ADCB8CABFE868330946168D43B34660C0B153D1708A0A8053DE89F89` |

V4.2 baseline on this probe：

| Split | Baseline |
| --- | ---: |
| 正样本 CER | `1.000000` |
| 正样本编辑数 | `143/143` |
| 负样本 RR | `0.000000` |
| 负样本误接受 | `20/20` |

## 5. Probe 结果

### 5.1 Default soft gate

参数：

```text
threshold=0.28
attenuation_db=9
window_s=1.2
hop_s=0.6
```

| Split | Metric | Value |
| --- | --- | ---: |
| 正样本 | CER | `0.958042` |
| 正样本 | edits/ref | `137/143` |
| 正样本 | rejects | `17/20` |
| 正样本 | mean kept ratio | `0.422976` |
| 负样本 | RR | `0.050000` |
| 负样本 | false accepts | `19/20` |
| 负样本 | mean kept ratio | `0.535043` |
| 正样本 | duration | `13.073s` |
| 负样本 | duration | `16.688s` |

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/soft_gate_probe_pos_errors.csv` | `20` | `B6B9471920154EE862EC03EF82CC8DD284B6E1ED7A67EFFFBDA458D332A1F9BD` |
| `outputs/soft_gate_probe_neg_errors.csv` | `20` | `4E718C1AB92CB16707A891C448FB440D293B12D4BE23E789F7C5DD821907F3B0` |
| `outputs/soft_gate_probe_pos.json` | - | `2EF864163EA735E2112812919ECB3616089BE48D61F6642D8555D9C6F5F238DE` |
| `outputs/soft_gate_probe_neg.json` | - | `DC845EF8F35ED1E95121D2243C5538AC86EDF7068658CFA1CFF7A6725AE8AC80` |

### 5.2 Strict soft gate

参数：

```text
threshold=0.45
attenuation_db=12
window_s=1.2
hop_s=0.6
```

| Split | Metric | Value |
| --- | --- | ---: |
| 正样本 | CER | `0.944056` |
| 正样本 | edits/ref | `135/143` |
| 正样本 | rejects | `18/20` |
| 正样本 | mean kept ratio | `0.057619` |
| 负样本 | RR | `0.050000` |
| 负样本 | false accepts | `19/20` |
| 负样本 | mean kept ratio | `0.085962` |
| 正样本 | duration | `17.120s` |
| 负样本 | duration | `18.404s` |

输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/soft_gate_probe_pos_strict_errors.csv` | `20` | `443DC3D421ACBF58A85571FB93089B6D4A2F24565493562E00442BD6D325AB63` |
| `outputs/soft_gate_probe_neg_strict_errors.csv` | `20` | `0075998DB08150641BD74126A46CDA070AC2FBAA37814CA252A3E8D14C2E05E0` |
| `outputs/soft_gate_probe_pos_strict.json` | - | `3D870749B20B423184EB8CD9A9B0C04460193F60627E613F44436670C4C14136` |
| `outputs/soft_gate_probe_neg_strict.json` | - | `C5AD7F5718549AFF2372D61ECE60070C8E7D7957B29A9E6316D4E512DF1038E9` |

## 6. 诊断

本轮 probe 说明：

- soft gate 比 hard gate 安全，因为它不破坏时间轴，正样本 CER 没有出现 Stage 2 hard gate 那种接近 `0.96` 的全局灾难；但在误拒样本上只救回少量文本。
- 负样本误接受主要来自原始 speaker score 和文本领域规则已经放行。即使 strict soft gate 把 mean kept ratio 降到 `0.085962`，V4 仍会保留大量 high-score baseline accept。
- 单独改变 ASR 音频不足以解决 false accept；需要把 soft gate 的 `kept_ratio/max_segment_score` 作为后置 block 特征，或进入真正的 target speaker extraction。

因此，当前结论为：

```text
soft_segment_gate backend 可保留；
不建议默认开启；
不建议只靠 soft gate 音频替换来修复 RR；
下一步应在压力集上评估 TSE 或 soft gate + decision block 的组合策略。
```

## 7. TSE 预研判断

短期不直接把 SpeechBrain/SepFormer 类模型接入默认链路，原因：

- 当前 false accept 中有大量高 speaker score 样本，说明仅靠分段相似度不稳定。
- TSE 会显著增加耗时和显存，必须先限定触发条件。
- 没有 SNR/重叠压力集前，全 A 原始集不能证明 TSE 对隐藏 B 有收益。

建议 TSE 只在以下条件同时满足时触发：

- `speaker_score` 位于灰区或 V4 posterior 低置信；
- `segment_max_score` 与 full speaker score 冲突；
- 音频质量显示低 SNR 或高 speech overlap 风险；
- 触发率控制在 `<=30%`。

## 8. 下一步

阶段 5 应优先构造 SNR/重叠压力评测集，再比较：

- V4.2 grammar baseline
- V4.2 + soft_segment_gate
- V4.2 + soft_segment_gate + post-ASR block
- V4.2 + TSE 备选

只有在 `0dB`、`50%` 重叠等压力条件下稳定优于 V4.2，soft gate/TSE 才有资格进入默认候选。

## 9. 20x20 Stress Eval 复核

阶段 5 已在同一 `20x20` stress manifest 上复核 soft gate default/strict。结论比小型 probe 更明确：**soft gate 单独替换 ASR 音频只有很弱收益，不应默认启用。**

整体结果：

| Profile | Positive CER | Negative RR | False rejects | False accepts |
| --- | ---: | ---: | ---: | ---: |
| V4.2 baseline | `0.749067` | `0.857778` | `367` | `128` |
| soft default `0.28/9dB` | `0.746959` | `0.861111` | `365` | `125` |
| soft strict `0.45/12dB` | `0.764964` | `0.861111` | `373` | `125` |

关键压力切片：

| Profile | `0dB` CER/RR | `50% overlap` CER/RR | speech CER/RR |
| --- | ---: | ---: | ---: |
| V4.2 baseline | `0.743066 / 0.866667` | `0.759935 / 0.822222` | `1.169343 / 0.806667` |
| soft default | `0.730414 / 0.870000` | `0.765612 / 0.827778` | `1.163504 / 0.810000` |
| soft strict | `0.756204 / 0.873333` | `0.781833 / 0.827778` | `1.171776 / 0.810000` |

运行资源：

| Profile | Pos duration | Neg duration | Pos RTF | Neg RTF | Trigger rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.2 baseline | `528.371s` | `588.458s` | `0.1382` | `0.1092` | - |
| soft default | `779.541s` | `778.296s` | `0.2038` | `0.1444` | `1.0` |
| soft strict | `525.402s` | `716.751s` | `0.1374` | `0.1330` | `1.0` |

判断：

- default 只减少 `2` 个正样本误拒和 `3` 个负样本误接受，代价是全量 enhancer/ASR 触发。
- strict 没有额外 RR 收益，且正样本 CER 退化到 `0.764964`。
- soft gate 的分段统计仍有价值，但应作为 post-ASR block 的特征，而不是单独作为增强音频默认链路。
