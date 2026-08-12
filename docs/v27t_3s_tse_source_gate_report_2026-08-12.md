# XH-202615 V27t 3S-TSE 来源与输入契约门禁报告

审计时间：2026-08-12T13:34:05.118107+00:00
候选：`V27t_3S_TSE_spatial_anchor`
固定提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27T_3S_TSE_SIX_MIC_OR_WEIGHT_GATE_KEEP_V5
```

3S-TSE 的模型确实有单通道 `anchor_wav`，但其主要输入是六麦克风混合波形。固定源码在 `N_MICS=6` 上断言，并通过 TS-DOA、GSC 和阵列空间信息完成目标提取。

这与 XH-202615 的单通道待识别音频输入不兼容：不能把单通道识别音频直接送入六麦克风网络，也不能为了适配而合成阵列或修改输入契约。

此外，README 明确说明这是没有官方代码时的 from-scratch 重建，固定提交没有明确 SPDX 代码许可证、官方预训练 checkpoint、release asset、固定权重 revision 或 SHA256。因此在输入/来源门禁停止。

## 门禁结果

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| fixed_code_revision | `True` |
| explicit_code_license | `False` |
| single_channel_anchor_interface | `True` |
| six_mic_mixture_required | `True` |
| single_channel_contest_mixture_compatible | `False` |
| spatial_doa_route | `True` |
| official_pretrained_checkpoint | `False` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 固定证据

- GitHub 仓库：https://github.com/hkafri/3s_tse
- 固定提交：`6d718684edb3d36c8c575b7594892680d3492d7f`
- tree API SHA：`6d718684edb3d36c8c575b7594892680d3492d7f`
- 仓库许可证元数据：`None`
- 单通道 anchor 接口：`True`
- 六麦克风输入要求：`True`
- 固定提交中的权重路径：`0` 条
- GitHub release checkpoint asset：`0` 个
- source evidence：`D:\XH-202615_V27t_3s_tse_source_gate\source_evidence`
- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27t_3s_tse_source_gate_receipt.json`

## 保护边界

- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。
- Dataset A 未访问，不新增 A 访问账本记录。
- No-Go 针对的是该固定路线的输入与来源交付条件，不否定多麦克风空间目标提取在其他硬件场景中的研究价值。
