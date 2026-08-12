# XH-202615 V27o DAVE 来源与机制门禁报告（更正）

日期：2026-08-12T12:50:04.201241+00:00
候选：`V27o_DAVE_audio_only_backbone`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27O_DAVE_NO_AUDIO_ENROLLMENT_KEEP_V5
```

DAVE 的 TIGER-M 骨干是 audio-only，但官方入口只接收 `mixture`，输出两个匿名流。目标说话人归属由独立的 face/video cue 阶段完成，不能把赛题唤醒音频作为 enrollment 来指定目标人。

因此在机制门禁阶段停止：不下载 checkpoint，不运行外部音频，不访问 Dataset A，不改变 V5 正式链路。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| explicit_code_license | `True` |
| fixed_code_revision | `True` |
| audio_only_backbone | `True` |
| mixture_only_entrypoint | `True` |
| anonymous_stream_output | `True` |
| video_or_face_attribution_required | `True` |
| audio_only_enrollment_conditioning | `False` |
| target_identity_from_audio_enrollment | `False` |
| checkpoint_sha256_sealed | `False` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 固定证据

- corrected receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27o_dave_source_gate_receipt_corrected_v2.json`
- source evidence：`D:\XH-202615_V27o_DAVE_source_gate_corrected_v2\source_evidence`
- code revision：`f0d8fca363d01205912f0c0e68f38821550f9161`
- repository license：`Apache-2.0`
- checkpoint path present in pinned tree：`True`；本轮未下载
- GitHub API README blob：`5fab0e820a5d49074300f7d621c4e02295ef8b7b`
- GitHub API inference blob：`4c0822eaca3291f754e9eae9f6469cb53b552047`

更正说明：原始 `v27o_dave_source_gate_receipt.json` 记录了网络抓取失败；本文件使用已认证 `gh api` 完成固定来源证据，不覆盖原始记录。
