# XH-202615 V27k WeSep BSRNN+ECAPA 来源门禁报告

日期：2026-08-10T14:30:35.039493+00:00
候选：`V27k_wesep_bsrnn_ecapa_vox1`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27K_WESEP_CODE_LICENSE_UNCLEAR_KEEP_V5
```

WeSep 的 `Extractor.extract_speech(audio_path, audio_path_2)` 明确提供混合音频与 enrollment 音频的 audio-only 目标人提取接口。ModelScope 数据集 revision `b77ec86561b647a08717d4c27c9e0c971d694252` 提供 `bsrnn_ecapa_vox1.tar.gz`，大小为 `261570027` 字节，SHA256 已由官方文件元数据给出，数据集许可证为 Apache License 2.0。

但 GitHub 仓库 API 的许可证字段为 `null`，固定 revision 根目录没有 `LICENSE`、`COPYING` 或 `NOTICE`，实际使用的 `extractor.py`、`convtasnet.py` 和 `checkpoint.py` 也没有文件级许可证声明。根据 V27k 的合规门禁，代码许可不清晰时不得下载权重、运行 smoke 或进入 Dataset A shadow。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| audio_only_enrollment | `True` |
| explicit_code_license | `False` |
| explicit_weight_license | `True` |
| fixed_checkpoint_revision | `True` |
| checkpoint_sha256_present | `True` |
| pretrained_route_documented | `True` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27k_wesep_source_gate_receipt_corrected.json`
- source evidence：`D:\XH-202615_V27k_wesep_source_gate_corrected\source_evidence`
- code revision：`99eca54b60300d39b9353d93cf285a14bba37854`
- weight revision：`b77ec86561b647a08717d4c27c9e0c971d694252`
- weight SHA256：`a129b8247e47a2a2fe7407768c69a55c0f97433ba1016c943e9afa1ad2414ffb`

V27k WeSep 候选登记为 No-Go。不得把该候选的音频-only 接口证据误写成性能证据；下一步继续寻找代码与权重许可均清晰、可断网加载的 enrollment-conditioned TSE/PSE，V5 保持唯一正式提交策略。
