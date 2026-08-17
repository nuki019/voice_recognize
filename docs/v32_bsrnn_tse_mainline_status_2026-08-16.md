# V32 clean-room BSRNN-TSE 主线阶段报告

日期：2026-08-16  
正式默认：`run_final.ps1 -Profile v5_post_block`，未改变  
本报告性质：外部数据上的 TSE 开发证据；不是新 CER/RR，不代表 Dataset B 提升或提交授权。

## 结论

主线已经从“方案”进入真实训练。V32-v1 和 V32b 两个小规模 capacity probe 依次定位了模型容量、损失尺度和小样本泛化问题；V32c 随后使用全部 3600 条外部 train recipe 完成 8 epoch 训练，并在全部 3600 条 speaker-disjoint dev 上评估。

V32c 的重叠目标提取已经产生有效外部改善：

- 重叠 SI-SDRi：`+2.5847800247 dB`；
- 重叠目标归属准确率：`0.8391666667`；
- target-absent/wrong-enrollment 输出能量衰减：`51.4960777511 dB`；
- 内置 presence head 在固定 0.5 阈值下：recall `0.8358333333`，FPR `0.105`。

因此，V32c 通过了波形改善和负样本能量抑制门，但未达到预注册的归属 `>=0.85`、presence recall `>=0.90`、FPR `<=0.05`。正式 receipt 为 `V32C_BSRNN_TSE_EXTERNAL_DEV_NO_GO`，已经停止在 external evaluation、Dataset A 和 FireRed 之前。

## 三轮证据链

### V32-v1：微型模型 No-Go

- 参数量：194,069；batch=12；
- probe-train 重叠 SI-SDRi：`+0.0457 dB`；
- probe-dev 重叠 SI-SDRi：约 `0 dB`；
- probe-dev 目标归属：`0.5417`；
- probe-dev 负样本输出反而放大约 `2.20 dB`。

这说明旧式微型网络学成了近似恒等 mask，且原始未归一化负样本能量项尺度错误。

### V32b：容量恢复但小样本不泛化

- 参数量：3,326,997；batch=8；
- 加入归一化重建损失和可微 presence 波形门；
- 第 20 epoch 在 144 条 probe-train 上达到重叠 SI-SDRi `+2.6213 dB`、归属 `0.9583`、FPR `0`；
- 但 72 条 speaker-disjoint probe-dev 仍为 SI-SDRi `-1.0789 dB`、归属 `0.7083`。

这证明模型确实能学会“谁在说话”，但 144 条混音不足以支持未见说话人泛化。

### V32c：全量外部训练

- train：3,600 条，99 名说话人；
- dev：3,600 条，60 名 speaker-disjoint 说话人；
- quick-dev：180 条，仅用于预注册 epoch 选择；
- external evaluation：0 条读取；
- Dataset A：0 次访问；
- FireRed：0 次调用；
- 训练：8 epoch，batch=8，4 workers，BF16；
- 运行时间：1,137.0 秒；
- 峰值显存：allocated 2,399.57 MB，reserved 2,648 MB；
- 冻结最佳：epoch 7。

完整 dev 结果表明，扩大外部覆盖有效地把 speaker-disjoint 重叠 SI-SDRi 从负值提高到 `+2.585 dB`，归属从约随机提高到 `83.92%`。但内置 presence head 尚不能独立承担比赛 RR。

## 下一步主线

下一版必须显式拆成两个职责，而不是在 V32c dev 上事后调整 0.5 阈值：

1. `independent presence gate` 只负责 target-absent/RR，继续遵守外部 CP 上界和独立测试要求；
2. `V32 TSE` 只在 presence 已通过且重叠明显时负责目标波形提取；
3. `FireRed(original)` 与 `FireRed(TSE)` 由外部冻结的可靠性选择器决定，低置信时回退原音频；
4. 先建立新的 append-only successor 协议，再决定是否读取一次仍封存的 external evaluation；
5. 只有外部 evaluation 通过，才预注册 A shadow，并在封存 raw 预测后产生新的 CER/RR。

不能把当前 `+2.585 dB` 写成 CER 改善，也不能因为归属只差约 1.08 个百分点就降低 V32c 已冻结门或覆盖其 No-Go receipt。

## 证据

- V32-v1 receipt：`D:/XH-202615_V32_bsrnn_tse/capacity_probe_v1/V32_BSRNN_TSE_CAPACITY_PROBE_RECEIPT.json`
- V32b receipt：`D:/XH-202615_V32_bsrnn_tse/capacity_recovery_v32b/V32B_BSRNN_TSE_CAPACITY_RECOVERY_RECEIPT.json`
- V32b late-epoch diagnostic：`D:/XH-202615_V32_bsrnn_tse/capacity_recovery_v32b/V32B_LATE_EPOCH_CAPACITY_DIAGNOSTIC.json`
- V32c receipt：`D:/XH-202615_V32_bsrnn_tse/full_external_train_v32c/V32C_BSRNN_TSE_FULL_EXTERNAL_DEV_RECEIPT.json`
- V32c selected checkpoint：`D:/XH-202615_V32_bsrnn_tse/full_external_train_v32c/best.pt`

