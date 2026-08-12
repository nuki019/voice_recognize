# XH-202615 V27o DAVE 来源与机制门禁报告

日期：2026-08-12T12:18:12.014278+00:00
候选：`V27o_DAVE_audio_only_backbone`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27O_DAVE_NO_AUDIO_ENROLLMENT_KEEP_V5
```

DAVE 的 TIGER-M 分离骨干是 audio-only，但官方入口只有 `mixture` 输入，输出两个匿名声道。目标说话人归属由独立的 face/video 四路 cue 完成，不能使用本项目的唤醒音频作为 enrollment 指定目标人。

因此该候选在机制门禁阶段停止，不下载 checkpoint，不运行外部音频，不访问 Dataset A，也不改变 V5 正式链路。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `False` |
| explicit_code_license | `False` |
| fixed_code_revision | `True` |
| audio_only_backbone | `False` |
| mixture_only_entrypoint | `False` |
| anonymous_stream_output | `False` |
| video_or_face_attribution_required | `False` |
| audio_only_enrollment_conditioning | `False` |
| target_identity_from_audio_enrollment | `False` |
| explicit_weight_provenance | `True` |
| checkpoint_sha256_sealed | `False` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27o_dave_source_gate_receipt.json`
- source evidence：`D:\XH-202615_V27o_DAVE_source_gate\source_evidence`
- code revision：`f0d8fca363d01205912f0c0e68f38821550f9161`
- repository code license：`None`
- bundled checkpoint git blob：`0b4d567841d7ab2e5222b73101d0821ccd099d26`；未下载，未生成本地 SHA256
- 官方入口：`inference.py --mixture ... --out ... --device ...`，没有 enrollment/reference 音频参数
- 官方 README/reference：音频分离与视频/人脸 speaker attribution 分离

## 下一步

继续核验 TD-SpeakerBeam 或同类真正接收 enrollment 音频的方案；必须先取得固定 checkpoint、权重许可、SHA256 和离线加载证据。
