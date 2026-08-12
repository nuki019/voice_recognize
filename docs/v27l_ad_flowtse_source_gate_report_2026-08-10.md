# XH-202615 V27l AD-FlowTSE 来源门禁报告

日期：2026-08-10T14:42:42.944624+00:00
候选：`V27l_ad_flowtse`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27L_AD_FLOWTSE_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5
```

AD-FlowTSE 的固定代码 revision 明确采用 mixture 与 enrollment/reference 音频，且 GitHub 仓库许可证为 MIT，机制上符合 audio-only enrollment-conditioned TSE。

但官方 README 只提供 SharePoint 预训练模型文件夹，没有权重专属许可证、不可变 checkpoint revision 或 SHA256。按照 V27 来源门禁，不能下载来源不明权重，也不能把在线链接当作可复现的离线模型。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| audio_only_enrollment | `True` |
| explicit_code_license | `True` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| pretrained_route_documented | `True` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27l_ad_flowtse_source_gate_receipt.json`
- source evidence：`D:\XH-202615_V27l_ad_flowtse_source_gate\source_evidence`
- code revision：`101fbde9c0ed5ef16d6eead6cf04e9370912a8ee`
- checkpoint：仅记录 README 的 SharePoint 入口，未下载

该候选登记为 No-Go。下一步继续寻找同时满足 audio-only enrollment、明确代码/权重许可、固定 revision、SHA256 和断网加载的候选；不访问 Dataset A，不修改 V5 正式链路。
