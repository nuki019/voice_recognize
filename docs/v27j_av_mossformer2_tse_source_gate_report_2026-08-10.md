# XH-202615 V27j AV_MossFormer2_TSE_16K 来源门禁报告

日期：2026-08-10T14:02:34.988842+00:00
候选：`V27j_av_mossformer2_tse`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27J_AV_MOSSFORMER2_TSE_NOT_AUDIO_ONLY_KEEP_V5
```

官方配置明确使用 `input_path: scp/video_samples.scp`、`cue: lip` 和 `Visual_encoder`，因此该 checkpoint 是 audio-visual TSE，不是本赛题所需的唤醒音频 audio-only enrollment TSE。ModelScope 元数据没有提供权重专属许可证；虽然包 README 写有 Apache License 2.0，但不能替代 checkpoint license。由于适用性和许可门禁失败，未下载 734 MB 权重，也未执行音频推理。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| code license explicit | False |
| audio-only enrollment | True |
| weight license explicit | False |
| fixed checkpoint revision | False |
| checkpoint SHA256 present | False |
| local checkpoint present | False |
| offline load | False |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27j_av_mossformer2_tse_source_receipt.json`
- source evidence：`D:\XH-202615_V27j_av_mossformer2_tse_source_gate\source_evidence`
- ModelScope checkpoint entry SHA256：`missing`，大小 `0` bytes

V27j 失败后停止增加通用 ASR、普通分离和 HMM/阈值变体；V5 保持正式提交。后续只有在找到许可清晰、audio-only enrollment-conditioned、固定权重且可断网部署的 TSE/PSE 时，才重新登记新的 source gate。
