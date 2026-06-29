# XH-202615 V11 Local Post-Block Rescue 搜索结果

本文档只评估 V5 post-block 已经拦截的 32 条样本上的局部救援规则，不修改默认 `v5_post_block`。

## 1. 基线

- V5 CER/RR/近似 A 分：`0.396131` / `0.930380` / `0.613699`
- V5 正样本误拒/负样本误接受：`312` / `33`

## 2. 最佳候选

- 规则：`cmd_duration_s>=3.25 AND cmd_zero_crossing_rate_mean<=0.112075`
- CER/RR/近似 A 分：`0.388772` / `0.930380` / `0.616643`
- delta CER/RR/quality：`-0.007359` / `0.000000` / `0.002944`
- rescued pos/neg：`5` / `0`
- extra false accepts：`0`

## 3. 判断

- 存在 A 集局部收益候选，但由于搜索空间直接来自 full-A post-block 样本，只能作为待人工试听和 stress 复核的候选，不能直接进入默认。
- 下一步若推进，必须先人工试听被救援正样本和可能误放负样本，再在独立 stress 上验证。
