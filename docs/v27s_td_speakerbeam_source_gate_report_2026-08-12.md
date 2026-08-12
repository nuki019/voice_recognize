# XH-202615 V27s TD-SpeakerBeam 来源门禁报告

审计时间：2026-08-12T13:23:41.637883+00:00
候选：`V27s_TD_SpeakerBeam_PyTorch`
固定提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27S_TD_SPEAKERBEAM_NO_OFFICIAL_WEIGHT_KEEP_V5
```

固定源码具备目标人提取所需的单路 enrollment 接口：`librimix_informed.py` 读取 `enroll_path`，模型通过 `enroll_emb` 进入 informed mask 网络。

但固定提交是代码移植和 Libri2Mix recipe，不是可直接运行的预训练模型交付。README 只把 `exp/speakerbeam/best_model.pth` 作为评估时的本地输入，没有官方 checkpoint 下载、release asset、固定权重 revision 或 SHA256。

因此在权重来源门禁停止：不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。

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

## 固定证据

- GitHub 仓库：https://github.com/HailongDing/td-speakerbeam-pytorch
- 固定提交：`8712a5b3af26eabb4d3032faebb37c6ae1833bf1`
- tree API SHA：`8712a5b3af26eabb4d3032faebb37c6ae1833bf1`
- 代码许可证：`Apache-2.0`
- 单路 enrollment 接口：`True`
- 文档模型路径：`exp/speakerbeam/best_model.pth`
- 固定提交中的权重路径：`0` 条
- GitHub release checkpoint asset：`0` 个
- source evidence：`D:\XH-202615_V27s_td_speakerbeam_source_gate\source_evidence`
- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27s_td_speakerbeam_source_gate_receipt.json`

## 保护边界

- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。
- Dataset A 未访问，不新增 A 访问账本记录。
- No-Go 针对的是该固定公开来源缺少可复现权重，不否定 TD-SpeakerBeam 作为目标人提取机制的研究价值。
