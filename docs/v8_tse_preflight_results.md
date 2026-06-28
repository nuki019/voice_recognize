# XH-202615 V8 TSE / Separation 预研审计报告

本文档记录 `docs/future_version_roadmap.md` 中 V8 方向的第一轮预研审计。结论先行：**当前工程环境没有可直接使用的 enrollment-conditioned TSE 后端和固定本地权重；SpeechBrain/SepFormer 这类通用分离模型不能直接解决“唤醒音频指定目标说话人”的身份选择问题；已有 soft gate / V6.1 证据也不足以支持二次 ASR 或 TSE 进入默认提交链路。因此 V8 当前只能保留为预研，不应修改 `run_final.ps1` 默认 `v5_post_block`。**

## 1. 预研边界

本轮只做可行性审计和依赖 preflight：

- 不安装新大模型。
- 不联网下载模型权重。
- 不修改 `run_final.ps1`。
- 不改变提交 JSON。
- 不把 soft gate 当成真正 TSE。
- 不把通用 speech separation 当成 enrollment-conditioned target speaker extraction。

## 2. 外部资料结论

本轮核对了以下公开资料：

- SpeechBrain separation 文档：`SepformerSeparation` 是 ready-to-use speech separation 接口，适合把混合语音分成多个源，但它本身不接收“唤醒音频 enrollment”来指定哪个输出必须是目标说话人。
- SpeechBrain `sepformer-wsj02mix` 模型卡：该模型是 WSJ0-2Mix 上的通用两人语音分离模型，输出源存在排列问题，不能直接作为目标说话人提取器。
- VoiceFilter 论文：目标是用目标说话人的 reference signal 生成 speaker embedding，再由 spectrogram masking network 提取目标声音。这和本赛题“唤醒音频作为 enrollment”方向一致，但需要专门模型，不是把任意分离模型接进来即可。
- SpeakerBeam / TSE 相关论文：TSE 的核心是用 enrollment 指定目标说话人，且在相似音色、同性别、强噪声场景下仍有混淆风险；实时或轻量 TSE 还需要额外关注 RTF。

因此，对本项目最关键的区别是：

```text
speech separation: mixture -> source_1 + source_2
target speaker extraction: enrollment + mixture -> target_speaker
```

前者可能分出两路声音，但不知道哪一路是唤醒人；后者才符合赛题目标说话人约束。

## 3. 本地 Preflight

新增：

```text
src/tse_preflight.py
configs/speaker_aware_v8_tse_preflight.yaml
```

运行命令：

```powershell
$py="$env:USERPROFILE\.conda\envs\voice-recognize\python.exe"
& $py -m src.tse_preflight --output outputs\v8_tse_preflight_summary.json
```

结果摘要：

| 项目 | 状态 |
| --- | --- |
| Python | `C:\Users\wfy\.conda\envs\voice-recognize\python.exe` |
| Python version | `3.10.20` |
| torch | available, `2.11.0+cu128` |
| CUDA | available |
| GPU | `NVIDIA GeForce RTX 5070 Ti Laptop GPU` |
| GPU memory | `12226 MB` |
| torchaudio | available |
| soundfile / librosa | available |
| funasr | available |
| speechbrain | not installed |
| asteroid | not installed |
| demucs | not installed |
| ready enrollment-conditioned TSE backend | `false` |

Preflight hard-stop：

```text
can_run_enrollment_conditioned_tse_now = false
```

原因：

- 没有检测到固定本地权重的 enrollment-conditioned TSE 后端。
- SpeechBrain/SepFormer 通用分离存在输出说话人排列不确定，不能直接选择唤醒人。
- 已有 soft gate probe 收益弱，不能作为 TSE 替代方案。

## 4. 当前仓库证据

已有 soft gate 证据：

| Profile | Positive CER | Negative RR | 判断 |
| --- | ---: | ---: | --- |
| V4.2 baseline probe | `1.000000` | `0.000000` | 高风险失败样本 |
| soft default `0.28/9dB` | `0.958042` | `0.050000` | 收益弱 |
| soft strict `0.45/12dB` | `0.944056` | `0.050000` | RR 仍弱 |

20x20 stress 复核也显示 soft gate 单独替换音频收益有限：

| Profile | Positive CER | Negative RR |
| --- | ---: | ---: |
| V4.2 baseline | `0.749067` | `0.857778` |
| soft default | `0.746959` | `0.861111` |
| soft strict | `0.764964` | `0.861111` |

V6.1 二路一致性 probe：

| Probe | Target CER | Target RR | 判断 |
| --- | ---: | ---: | --- |
| soft default | `0.958042` | `0.050000` | 只暴露少量风险 |
| soft strict | `0.944056` | `0.050000` | 仍不够 |

这些证据共同说明：**当前问题不能靠已有 soft gate 或通用分离临场解决。**

## 5. V8 安全接入条件

若以后继续 V8，必须先满足硬条件：

1. 有固定本地权重，推理时不联网下载。
2. 模型是 enrollment-conditioned TSE，而不是普通 two-speaker separation。
3. 只在灰区触发，推荐触发率 `<=10%`，硬上限 `<=20%`。
4. 输出音频必须可回退到原始 command audio。
5. Full A CER 不差于 V5。
6. Full A RR 不差于 V5。
7. locked stress positive CER 明显低于 V5。
8. speech interference positive CER 显著低于 V5。
9. negative RR 不低于 V5。
10. runtime、RTF、CUDA peak、RSS 全部报告。
11. strict submission validation 通过。

## 6. 推荐触发策略

V8 若进入后续实验，只允许灰区触发：

```text
(
  V5 would reject but positive rescue risk exists
  OR accepted sample has high overlap_risk
  OR accepted sample has speech_interference_risk
  OR calibrated_model_score in uncertainty band
)
AND trigger_rate <= 10%
```

不允许：

- 全量 TSE。
- 对真实隐藏测试输出临场观察后调触发阈值。
- 因少数 probe 样本变好就替换默认。
- 用完整 dev label 词典判断 TSE 结果是否可接受。

## 7. 当前决策

```text
V8 TSE: preflight only
default profile: keep v5_post_block
fallback: v42_balanced -> v2_safe
```

当前不继续实现 TSE 后端，原因是：

- 本地依赖未就绪。
- 没有固定本地 enrollment-conditioned TSE 权重。
- 已有 soft gate / V6.1 证据不足。
- TSE 可能显著增加效率成本，而比赛效率占 20%。
- 官方真实 B 集不在当前工作区，不能在没有独立证据时临场换默认策略。

## 8. 产物 SHA256

| 文件 | SHA256 |
| --- | --- |
| `outputs/v8_tse_preflight_summary.json` | `133FCA2CB1A7220480968305551761F1C7CF3B7AA6A1C3E6BC0F7DA6D7C19272` |

## 9. 参考资料

- [SpeechBrain separation documentation](https://speechbrain.readthedocs.io/en/latest/API/speechbrain.inference.separation.html)
- [SpeechBrain sepformer-wsj02mix model card](https://huggingface.co/speechbrain/sepformer-wsj02mix)
- [VoiceFilter: Targeted Voice Separation by Speaker-Conditioned Spectrogram Masking](https://arxiv.org/abs/1810.04826)
- [Improving speaker discrimination of target speech extraction with SpeakerBeam](https://arxiv.org/abs/2001.08378)
- [Target Speaker Extraction through Comparing Noisy Positive and Negative Enrollments](https://arxiv.org/html/2502.16611v1)
