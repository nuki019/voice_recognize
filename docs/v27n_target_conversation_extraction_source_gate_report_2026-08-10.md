# XH-202615 V27n Target-Conversation-Extraction 来源门禁报告

日期：2026-08-10T14:52:46.353167+00:00
候选：`V27n_target_conversation_extraction`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27N_TARGET_CONVERSATION_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5
```

该项目明确研究‘给定目标说话人 enrollment，提取其目标对话’，并包含 Aishell/ASR-RAMC 中文路线，场景和机制均高度相关。

但模型 checkpoint 仅通过 Google Drive 文件夹发布，没有权重许可证、固定 revision 或 SHA256，无法形成断网可复核的候选。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| audio_only_enrollment | `True` |
| mandarin_or_domain_relevance | `True` |
| explicit_code_license | `True` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| pretrained_route_documented | `True` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27n_target_conversation_extraction_source_gate_receipt.json`
- source evidence：`D:\XH-202615_V27n_target_conversation_extraction_source_gate\source_evidence`
- code revision：`5a3c2feafdee9097ed75bef2590c9ea15e75d9d4`
- checkpoints：仅记录 README 中的 pretrain/Mandarin Google Drive 入口，未下载

该候选登记为 No-Go。下一步继续寻找代码和权重许可均清晰、固定 SHA256 且可离线加载的 audio-only enrollment-conditioned TSE/PSE；不访问 Dataset A，不修改 V5 正式链路。
