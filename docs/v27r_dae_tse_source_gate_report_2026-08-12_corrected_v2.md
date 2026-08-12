# XH-202615 V27r DAE-TSE 来源与输入契约门禁报告

审计时间：2026-08-12T13:16:36.622402+00:00
候选：`V27r_DAE_TSE_keyword_cue`
固定提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27R_DAE_TSE_KEYWORD_CUE_NOT_AUDIO_ENROLLMENT_KEEP_V5
```

DAE-TSE 的研究目标与本题很接近：它利用目标说话人说出的关键词，通过 Detect–Attend–Extract 进行目标人提取。

但固定官方实现的输入契约不是‘唤醒音频作为 enrollment’，而是 `--test_text_enroll` 指向的关键词文本/音素序列。README 明确写出 no clean enrollment utterance is required；推理入口要求 `test_text_enroll`，KCE 侧消费 `kw_label` 和 phoneme token。把赛题唤醒 WAV 替换成该 cue 需要改变输入契约和模型路径，不能作为无改动候选进入外部 smoke。

官方示例是 LibriMix + `g2p_en` 的英文路线，没有中文关键词/中文音素的官方预训练推理路径。由于输入契约门禁已失败，本轮不下载 Hugging Face 权重、不评估权重 SHA256、不运行任何音频。

## 门禁结果

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| fixed_code_revision | `True` |
| explicit_code_license | `True` |
| single_audio_enrollment_input | `False` |
| keyword_text_cue_input | `True` |
| official_chinese_ready_route | `False` |
| official_checkpoint_and_sha256 | `False` |
| offline_load | `False` |

## 固定证据

- GitHub 仓库：https://github.com/GnafiY/DAE-TSE
- 固定提交：`b306b2ac70e33a95047f9366cc9bb5fde29c0de6`
- tree API SHA：`b306b2ac70e33a95047f9366cc9bb5fde29c0de6`
- 代码许可证：`Apache-2.0`
- source evidence：`D:\XH-202615_V27r_dae_tse_source_gate_corrected_v2\source_evidence`
- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27r_dae_tse_source_gate_receipt_corrected_v2.json`
- 官方权重：README 中仅保留官方 Hugging Face 入口；因机制门禁失败，本轮未下载。

## 保护边界

- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。
- Dataset A 未访问，不新增 A 访问账本记录。
- 该结论否定的是本题无改动接入条件，不否定 DAE-TSE 作为关键词条件目标人提取研究方向的学术价值。
