# XH-202615 V27u OpenSpeakerBeam-SS 来源门禁报告

审计时间：2026-08-12T14:00:10.732129+00:00
候选：`V27u_OpenSpeakerBeam_SS`
固定提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27U_OPENSPKBEAM_LICENSE_OR_WEIGHT_GATE_KEEP_V5
```

OpenSpeakerBeam-SS 比此前的六麦克风或音视频候选更贴合赛题输入：推理脚本同时接收 `mixture` 和 `enrollment`，并将多通道混合折叠为单通道；README 还声明 Hugging Face 上存在 `checkpoints/best_model.pth`。

但它是原论文的独立重实现，仓库许可证仍为 `TBD (likely MIT or Apache 2.0)`，GitHub 没有 SPDX 许可证或 LICENSE 文件。Hugging Face 权重没有在本地固化，README 未给出固定 revision、权重许可证或 SHA256；本轮 metadata-only 请求也未形成可核验的 200 响应。其 Resemblyzer speaker encoder 依赖同样没有纳入固定的本地权重 receipt。

因此在来源与可断网复现门禁停止：不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。

## 门禁结果

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| fixed_code_revision | `True` |
| explicit_code_license | `False` |
| single_audio_enrollment_interface | `True` |
| single_channel_mixture_interface | `True` |
| official_pretrained_checkpoint | `False` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| local_checkpoint_present | `False` |
| offline_load | `False` |
| offline_speaker_encoder_provenance | `False` |

## 固定证据

- GitHub 仓库：https://github.com/helloooideeeeea/OpenSpeakerBeam-SS
- 固定 commit：`0afde1c5646afd05e36b1f36036b220aff3fc053`
- 实际 commit：`0afde1c5646afd05e36b1f36036b220aff3fc053`
- tree SHA：`f379137f5a23ede2a77918b90b9fc5bf65da1c62`
- 仓库许可证元数据：`None`
- 单路 enrollment 接口：`True`
- 单通道 mixture 接口：`True`
- README 声明的权重路径：`checkpoints/best_model.pth`
- 固定源码中的权重路径数：`0`
- GitHub release asset 数：`0`
- Hugging Face 元数据证据：`D:\XH-202615_V27u_openspeakerbeam_ss_source_gate\source_evidence\huggingface_metadata_receipt.json`
- source evidence：`D:\XH-202615_V27u_openspeakerbeam_ss_source_gate\source_evidence`
- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27u_openspeakerbeam_ss_source_gate_receipt.json`

## 保护边界

- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。
- Dataset A 未访问，不新增 A 访问账本记录。
- 本结论针对固定公开交付的许可证、权重 provenance 和离线复现条件，不否定 OpenSpeakerBeam-SS 作为研究机制的潜在价值。
