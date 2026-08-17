# V30 P0l：目标轨重建后送入 FireRed 的 A 开发结果

日期：2026-08-16

## 结论

P0l 已修正 P0k/P0k2 的实现缺口：不再只把选轨结果用作原音频 FireRed 文本的门，而是将三个 2 秒窗口中的目标轨按 ERes2NetV2 逐窗选择，以互补正弦平方 crossfade 重建到 4.5 秒时间轴，再把重建波形实际送入 FireRedASR2-AED。

机制上已经得到明确正信号：若对全部 V5 拒识样本使用分离轨 FireRed 文本，A 正样本 CER 从 `0.3940285955` 降到 `0.3017241379`，绝对下降 `0.0923044575`，少 `878` 个错误字符，exact 从 `745` 增至 `845`。

但该策略不是可提交候选，因为它会把 RR 从 `0.9303797468` 降到 `0.1898734177`。当前最保守的预注册触发策略也只有 `CER=0.3641715728, RR=0.8902953586`，等权质量仍低于 V5。因此正式默认继续保持 V5。

## 预注册候选结果

| 候选 | CER | 相对 V5 少字符 | RR | 等权质量 | 救援行数 |
|---|---:|---:|---:|---:|---:|
| V5 | 0.3940285955 | 0 | 0.9303797468 | 0.7681755757 | 0 |
| sep_all_guarded | 0.3017241379 | 878 | 0.1898734177 | 0.4440746399 | 613 |
| sep_domain065_agree2 | 0.3641715728 | 284 | 0.8902953586 | 0.7630618929 | 62 |
| sep_domain045_agree2 | 0.3473507149 | 444 | 0.8544303797 | 0.7535398324 | 104 |

`sep_domain065_agree2` 的等权质量变化为 `-0.0051136827`，2000 次 paired cluster bootstrap 的 95% CI 为 `[-0.0151294374, 0.0046052334]`，`P(delta<=0)=0.851`。`sep_domain045_agree2` 的质量下降则显著，95% CI 为 `[-0.0282572646, -0.0023874496]`。

## 一个必须保留的反证

9.23 个点的 CER 降幅不能全部归因于“分离改善了 ASR”。在相同 312 条 V5 正样本拒识上做成对比较：

- 保留 V5 已接受文本，对拒识正样本直接用 FireRed 原音频 raw：整体 CER `0.2956265770`；
- 保留 V5 已接受文本，对拒识正样本用 P0l 分离轨 FireRed：整体 CER `0.3017241379`；
- 分离轨比原音频 FireRed 多 `58` 个错误字符；逐样本为 92 条改善、121 条恶化、99 条持平。

其中只有 6 条正样本命令长于 4.5 秒，截断解释约 25 个净劣化字符；剩余劣化主要仍来自 MossFormer 分离伪影。与此同时，高 ERes/CAM++ 分数、高 margin 和 3/3 窗口一致的子集呈正收益，说明分离轨应该是条件式路径，而不是全量替换原音频。

## 运行与封存

- 重建：753/753，零静音，4.62 秒；无需再次解码 Dataset A 原音频，复用冻结 P0k2 双轨缓存。
- FireRed：753/753，零错误；94 个 batch=8 和 1 个 batch=1；推理 138.62 秒。
- 峰值显存：allocated 2476.33 MB，reserved 2766 MB；RSS 9309.81 MB。
- raw 在读取标签前封存；本轮候选和阈值已写入协议后才进行一次标签关联。
- `src/infer.py`、`run_final.ps1` 和正式 V5 配置均未修改。

一级证据：

- `D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/V30_P0L_RECONSTRUCTION_RECEIPT.json`
- `D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/V30_P0L_FIRERED_RAW_SEAL_RECEIPT.json`
- `D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/V30_P0L_A_EVALUATION_RECEIPT.json`
- `D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/p0l_a_evaluation_rows.csv`

## 下一步

下一版不能继续在 A 上搜索阈值。应在外部数据冻结两个互相独立的门：

1. presence gate：只决定目标说话人是否在场，负责 RR；目标是把新增误放压到 A 等价预算的 4 条以内。
2. waveform selector：在原音频 FireRed 与分离轨 FireRed 之间选择，优先使用 ERes/CAM++ 高一致、高 margin 的分离子集，其他样本保留原音频，避免分离伪影。

还应把重建扩展到完整命令长度，并对 target-only 路径做 identity bypass；这两项只修复波形损伤，不替代 presence gate。
