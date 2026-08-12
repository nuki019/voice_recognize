# XH-202615 V27b MossFormer2 来源与离线部署审计

审计时间：`2026-08-10T05:31:21.145393+00:00`。本报告只记录候选来源和部署条件，不访问 Dataset A。

## 固定来源

- 官方代码：[modelscope/ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)，固定 commit `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61`。
- 官方模型镜像：[ModelScope ClearerVoice-Studio](https://www.modelscope.cn/models/iic/ClearerVoice-Studio/summary)，固定 revision `873142431e608e0249bea2c3adab330f8954c936`。
- 权重：`MossFormer2_SS_16K/last_best_checkpoint.pt`，本地大小 `670353271` 字节，SHA256 `00A3A48BDA492DB1E829B85DD443F8F43A43039A3E90F1A24962EA9CAF14A11A`。
- 官方清单给出的权重大小和 SHA256 均与本地文件一致。

## 许可证口径

- GitHub 仓库 SPDX：`Apache-2.0`。
- ModelScope 模型卡 front matter：`Apache License 2.0`。
- ModelScope 顶层 `LicenseName/LicenseLink` 字段为空，未发现单独的权重 LICENSE 文件；因此记录为模型卡许可证证据，并保留法律复核提示。

## 门禁

- 来源门禁：`PASS_WITH_MODEL_CARD_LICENSE_CAVEAT`。
- 允许进行非 A 外部 smoke；在 smoke 完成前不得访问 Dataset A。
- 正式提交仍保持 `run_final.ps1 -Profile v5_post_block`，本审计没有修改任何提交代码。

## 关键限制

1. MossFormer2 是无序双轨分离，轨道编号不能直接视为唤醒目标人。
2. V27b 必须用 CAM++ enrollment 对两条轨道分别打分，并做 correct/wrong/random/zero enrollment 对照。
3. 运行时必须断网，模型从固定本地路径加载。

机器可读 receipt：`C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27b_source_audit_receipt.json`。
