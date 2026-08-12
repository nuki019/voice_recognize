# XH-202615 V27q VoiceFilter-Lite 来源门禁报告

审计时间：2026-08-12T13:03:55.940620+00:00
候选：`V27q_voicefilter_lite_reproduction`
固定提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27Q_VOICEFILTER_LITE_NO_OFFICIAL_WEIGHT_KEEP_V5
```

固定提交的代码和接口具备研究相关性：模型前端接收单路 `speaker_embedding`，并可由 `SpeakerEmbeddingCache` 从一条 enrollment 音频生成说话人表示。

但固定提交没有官方预训练 checkpoint、release asset 或可核验权重 SHA256。README 只提供 LibriSpeech/Libri2Mix 数据准备、训练和评估流程；仓库内置 ASR 默认是 `small.en`，没有可直接断网加载的中文预训练推理路线。

因此在来源门禁停止：不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。

## 门禁结果

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| fixed_code_revision | `True` |
| explicit_code_license | `True` |
| single_audio_enrollment_interface | `True` |
| official_pretrained_checkpoint | `False` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| local_checkpoint_present | `False` |
| offline_load | `False` |
| official_chinese_ready_route | `False` |

## 关键证据

- GitHub 仓库：https://github.com/DavidZago/voicefilter_lite_reproduction
- 固定提交：`c61e1b887437f39d393c5bca812a3ec9a98604aa`
- tree API SHA：`c61e1b887437f39d393c5bca812a3ec9a98604aa`
- 代码许可证：`Apache-2.0`
- 单路 enrollment 接口：`True`
- 固定提交中的权重路径：`0` 条
- GitHub release checkpoint asset：`0` 个
- source evidence：`D:\XH-202615_V27q_voicefilter_lite_source_gate_corrected_v2\source_evidence`
- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27q_voicefilter_lite_source_gate_receipt_corrected_v2.json`

## 保护边界

- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。
- Dataset A 访问账本不新增访问记录，因为本轮没有读取 A 音频或标签。
- V27q 结论不能解释为 VoiceFilter-Lite 方法本身无效，只能说明该固定公开来源不具备本项目要求的可复现、可断网、中文可用权重交付条件。
