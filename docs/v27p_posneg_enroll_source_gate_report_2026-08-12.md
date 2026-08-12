# XH-202615 V27p 正负 enrollment TSE 来源门禁报告

日期：2026-08-12T12:46:38.751715+00:00
候选：`V27p_TSE_Pos_Neg_Enroll`
正式提交保持：`run_final.ps1 -Profile v5_post_block`

## 结论

```text
NO_GO_V27P_POS_NEG_ENROLL_INPUT_OR_LICENSE_KEEP_V5
```

该方法需要正 enrollment 和负 enrollment 两路音频，通过比较目标人说话与静默片段建立条件。赛题输入只有唤醒音频，没有第二路负 enrollment；同时固定仓库没有明确 LICENSE，权重许可、不可变 revision 和 SHA256 也未封存。

因此在来源/接口门禁停止，不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。

## 门禁

| 门禁 | 结果 |
| --- | --- |
| source_checkout_present | `True` |
| fixed_revision | `True` |
| positive_negative_enrollment_interface | `True` |
| single_audio_enrollment_compatible | `False` |
| explicit_code_license | `False` |
| explicit_weight_license | `False` |
| fixed_checkpoint_revision | `False` |
| checkpoint_sha256_present | `False` |
| local_checkpoint_present | `False` |
| offline_load | `False` |

## 证据

- receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27p_posneg_enroll_source_gate_receipt.json`
- fixed source：`D:\XH-202615_V27p_posneg_source`
- source revision：`c8fb49bdd2a25f0753563b2884fd49c2a35ee8e6`
- source evidence：`D:\XH-202615_V27p_posneg_source_gate\source_evidence`
- 官方 README：`https://github.com/xu-shitong/TSE-through-Positive-Negative-Enroll`
- 官方权重入口：`https://huggingface.co/ShitongXu/TSE-Pos-Neg-Enroll`；未下载
