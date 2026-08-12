# XH-202615 V27m REAL-TSE WeSep 来源门禁报告

日期：2026-08-10T14:48:43.283665+00:00
候选：`V27m_real_tse_wesep_baseline`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27M_REAL_TSE_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5
```

REAL-TSE 官方 baseline 明确支持 `mixture.wav + enroll.wav`，并面向真实会话、普通话、多 enrollment 和重叠语音场景，机制上高度符合本项目的目标人提取方向。

但其 pinned WeSep 仓库许可证字段为空、根目录无 LICENSE；README 给出的 Google Drive checkpoint 也没有权重许可证、不可变 revision 或 SHA256。因此不能作为可复现、可断网、可合规的候选进入外部音频门禁。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| audio_only_enrollment | `True` |
| explicit_code_license | `False` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| pretrained_route_documented | `True` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27m_real_tse_source_gate_receipt.json`
- source evidence：`D:\XH-202615_V27m_real_tse_source_gate\source_evidence`
- code revision：`2a540977a348fbaa92e623210505430e2cec608d`
- checkpoint source：`https://drive.google.com/uc?export=download&id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC`（仅记录，未下载）

该候选登记为 No-Go。下一步继续寻找代码与权重许可均清晰、具有固定 checkpoint SHA256 且可离线加载的 audio-only enrollment-conditioned TSE/PSE；不访问 Dataset A，不修改 V5 正式链路。
