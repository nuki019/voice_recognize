# V30 P0i 双音色模型联合跟踪结果（2026-08-16）

## 结论

P0i-v3 为科学 No-Go，不得启动 untouched external evaluation、Dataset A shadow 或正式提交替换。它解决了 P0h 的唯一负样本穿透，但没有解决复杂重叠召回和目标轨身份归因：

- holdout target-absent：`0/300`，CP 单侧 95% 上界 `0.0099361`，通过；
- holdout wrong-enrollment：`0/300`，CP 单侧 95% 上界 `0.0099361`，通过；
- clean recall：`295/300=0.983333`，通过；
- complex recall：`798/900=0.886667`，失败；
- overall present recall：`1093/1200=0.910833`，通过；
- 全部有效块身份归因：`477/512=0.931641`，失败；
- 已接受块身份归因：`308/323=0.953560`，失败。

ERes2NetV2 与 CAM++ 的 holdout 单模型逐块归因分别为 `479/512=0.935547`、`466/512=0.910156`。即使事后 oracle 在两者中任选正确者，上限也只有 `488/512=0.953125`；有 24 个块两者同时错误。因此继续调当前 selector 的轮数、阈值或 loss 不可能达到 `>=0.99`，需要新增跨时间/源分离证据，而不是继续刷参。

## Batch 与资源

- MossFormer2 分离固定 batch=32；P0f 已验证 GPU 利用率可达 100%，且继续升高会进入显存换页。
- CAM++ 代表性离线梯度：batch 32/128/512 分别约 `302.28/459.20/451.59` rows/s；因此本轮 operational batch 预注册为 128。
- v3 在真实首 shard 的混合路径梯度中，batch 32/128/512 为 `296.24/411.04/456.35` rows/s；batch=512 峰值 reserved `3970MB`，仍安全。后继版本若重新提取 CAM++，可预注册 batch=512，但必须重新保留逐条等价门。
- 1276 条双模型特征耗时 `711.42s`；全阶段峰值 allocated/reserved `7838.61/9352MB`，RSS `2803.58MB`；无 OOM。
- 训练头 batch=512，峰值 allocated/reserved `110.44/192MB`。
- 官方效率验收仍必须另测 batch=1，研究批量吞吐不能代替官方效率证据。

## 工程与证据边界

P0i-v1 在运行时发生并发源码变更，已隔离为 `INTERRUPTED_QUARANTINED_NOT_EVIDENCE`。P0i-v2 的 batch 等价阈值错误地设成近乎逐位相等，已在 feature extraction 前 No-Go。P0i-v3 使用新的 append-only root，并冻结了 realistic batch 等价门。

训练 run1 在第一步优化前因 `Tensor.size`/`Tensor.numel()` 工程错误退出，已写独立 failure receipt；修复一行后训练 run2 完成。特征 receipt 绑定 feature runner 哈希，训练 receipt 绑定修复后的 training runner 哈希，二者没有混写。

Dataset A audio/label access、external evaluation decode/embedding 均为 0；`src/infer.py`、`run_final.ps1` 和正式 V5 未修改。没有产生新 CER/RR。

## 下一步

停止当前“两个独立 speaker embedding 对同一通用分离轨投票”的路线。下一版只允许二选一：

1. P0j 低成本继任：复用 P0g 长窗连续证据和 P0h 原始块证据，训练 presence + reliability/abstain 双头；目标轨仍由 ERes2NetV2 选择，仅在低可靠度时拒绝。它必须在 untouched external evaluation 上同时达到两类负样本各 0 FA、complex recall >=0.90、已输出目标身份 >=0.99，才允许接 ASR。
2. 若 P0j 仍失败，停止通用 MossFormer2 前端，转向 target-speaker extraction 或共享声学编码器上的 speaker-conditioned token head；这是解决 24 个“双模型同时选错块”的必要结构变化。

## 冻结证据

- batch receipt：`D:/XH-202615_V30_p0b_waketrack/dual_speaker_consensus_p0i_v3/V30_P0I_BATCH_EQUIVALENCE_RECEIPT.json`，SHA256 `197E5958556422FF5B86E4A0BDD75A4A28F29CE46F08639688D498041A072EBE`
- feature receipt：`D:/XH-202615_V30_p0b_waketrack/dual_speaker_consensus_p0i_v3/V30_P0I_DUAL_SPEAKER_FEATURE_RECEIPT.json`，SHA256 `1C5542CAA84DF05F367A652EBCADF7A821511447BDD86FB92FB067A7CE3582ED`
- dev No-Go receipt：`D:/XH-202615_V30_p0b_waketrack/dual_speaker_consensus_p0i_v3/training/V30_P0I_DUAL_SPEAKER_DEV_RECEIPT.json`，SHA256 `33C0741E97804489035006285013BB7FC1DB17F98D4F2CB20A78D2F40AD982F4`

