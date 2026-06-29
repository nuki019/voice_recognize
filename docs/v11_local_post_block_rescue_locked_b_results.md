# XH-202615 V11 Local Post-Block Rescue Locked Stress 复核结果

本文档将 full-A 上搜索到的固定局部救援规则原样应用到 locked stress，不重新搜索阈值，不修改默认 `v5_post_block`。

## 1. 基线

- V5 CER/RR/近似 A 分：`0.741628` / `0.874444` / `0.453127`
- V5 正样本误拒/负样本误接受：`466` / `113`

## 2. 最佳候选

- 规则：`cmd_duration_s>=3.25 AND cmd_zero_crossing_rate_mean<=0.112075`
- CER/RR/近似 A 分：`0.766354` / `0.845556` / `0.431681`
- delta CER/RR/quality：`0.024726` / `-0.028889` / `-0.021446`
- rescued pos/neg：`24` / `26`
- extra false accepts：`26`

paired 显著性：

- CER bootstrap candidate-better p-value：`1.0`
- RR McNemar p-value：`2.980232e-08`
- 文件：`outputs/paired_significance_v11_local_rescue_vs_v5_locked_b.json`

## 3. 判断

- 固定规则在 locked stress 上同时伤 CER 和 RR，且 RR 退化显著。
- 该规则属于 full-A 局部过拟合，不应进入默认提交链路。
- 默认继续保持 `v5_post_block`。
