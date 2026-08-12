# XH-202615 V27v DAGGER 来源门禁报告

审计时间：2026-08-12T14:14:26.458799+00:00
候选：`V27v_DAGGER`
固定提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27V_DAGGER_ORACLE_DIARIZATION_OR_WEIGHT_GATE_KEEP_V5
```

DAGGER 的代码仓库和方法方向具有相关性：它使用 diarization 找到说话人的 solo 区域，再从这些区域构造 enrollment embedding，并对重叠混合音频做目标提取。但固定 Phase 0/1 路径是 oracle RTTM 管线，不是直接接收一条唤醒 WAV 的端到端接口；README 明确真实 diarization 尚未验证。其示例和验收配置还是 8 kHz、LibriMix、3-speaker，不能直接证明适配本赛题的单通道 16 kHz、最多两人输入。

此外，模型权重虽然在 README 中列出 Hugging Face 仓库，但没有在当前候选配置中固定 revision、checkpoint SHA256 和可离线交付的完整依赖缓存。TitaNet-Large 是独立运行时权重，NOTICE 只提供 CC-BY-4.0 归属说明，不构成当前机器上的离线权重 receipt。

因此停止在来源门禁：不下载权重、不读取外部音频、不访问 Dataset A、不运行 ASR、不修改 V5 正式路径。

## 门禁结果

| 门禁 | 结果 |
| --- | --- |
| source_evidence_complete | `True` |
| fixed_code_revision | `True` |
| explicit_code_license | `True` |
| direct_single_audio_enrollment | `False` |
| real_diarization_without_oracle_rttm | `False` |
| one_or_two_speaker_compatibility | `False` |
| sample_rate_compatible | `False` |
| official_pretrained_checkpoint | `False` |
| explicit_weight_license | `True` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| all_runtime_weights_provenance_fixed | `False` |
| offline_load | `False` |

## 固定证据

- GitHub 仓库：https://github.com/RohanBanerjee88/dagger
- 固定 commit：`206cf3a3bc55ae676c4feb51017784a1e201d891`
- 实际 commit：`206cf3a3bc55ae676c4feb51017784a1e201d891`
- 固定 tree SHA：`0b724af2e07e25152750f895945514f2cb94704d`
- 实际 tree SHA：`0b724af2e07e25152750f895945514f2cb94704d`
- 代码许可证：`Apache-2.0`
- 源码中疑似权重路径数量：`0`
- HF 元数据证据：`D:\XH-202615_V27v_dagger_source_gate\source_evidence\huggingface_metadata_receipt.json`
- source evidence：`D:\XH-202615_V27v_dagger_source_gate\source_evidence`
- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27v_dagger_source_gate_receipt.json`

## 保护边界

- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 未修改。
- Dataset A 未访问，未新增 A 访问账本记录。
- 未下载 DAGGER 或 TitaNet 权重，未读取外部音频，未运行任何音频推理。
- 该 No-Go receipt 独立生成，不覆盖 V27a-V27u 历史 receipt。
