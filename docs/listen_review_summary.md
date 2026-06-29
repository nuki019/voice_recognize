# XH-202615 A 集人工试听复盘清单

本文档把 Top 50 高优先级样本整理成试听动作清单。当前没有自动人工听音结论；所有 `manual_listen_*` 项都需要真实试听后才能进入规则或报告。

## 1. 结论先行

- 默认策略继续保持 `v5_post_block`。
- V11 全局声学融合 OOF 未超过 V5。
- A 集局部 post-block rescue 虽然救回 5 条正样本，但 locked stress 释放 26 条额外负样本，已经判定为过拟合，不应接入默认。
- 下一步只能做人工试听确认和难例归档，不应继续围绕该局部规则调阈值。

## 2. 分类统计

| Category | Count |
| --- | ---: |
| negative_false_accept | 3 |
| negative_review | 15 |
| positive_noise_hard_case | 1 |
| positive_rescue_high_value | 16 |
| positive_rescue_low_value | 10 |
| post_block_rescue_candidate_stress_failed | 5 |

## 3. Top 20 动作项

| Rank | ID | Split | Category | Action | Delta edits | Candidate CER | Noise |
| ---: | --- | --- | --- | --- | ---: | ---: | --- |
| 1 | `pos/cmd_118.wav` | pos | post_block_rescue_candidate_stress_failed | listen_only_do_not_promote_rule | 17 | 0.000000 | True |
| 2 | `pos/cmd_126.wav` | pos | post_block_rescue_candidate_stress_failed | listen_only_do_not_promote_rule | 12 | 0.000000 | False |
| 3 | `pos/cmd_2177.wav` | pos | post_block_rescue_candidate_stress_failed | listen_only_do_not_promote_rule | 11 | 0.000000 | False |
| 4 | `pos/cmd_273.wav` | pos | post_block_rescue_candidate_stress_failed | listen_only_do_not_promote_rule | 18 | 0.000000 | False |
| 5 | `pos/cmd_336.wav` | pos | post_block_rescue_candidate_stress_failed | listen_only_do_not_promote_rule | 17 | 0.000000 | False |
| 6 | `neg/cmd_1023.wav` | neg | negative_false_accept | must_block | 0 |  | False |
| 7 | `neg/cmd_5010.wav` | neg | negative_false_accept | must_block | 0 |  | True |
| 8 | `neg/cmd_5058.wav` | neg | negative_false_accept | must_block | 0 |  | False |
| 9 | `pos/cmd_2383.wav` | pos | positive_rescue_high_value | manual_listen_candidate_rescue | 3 | 0.000000 | False |
| 10 | `pos/cmd_2509.wav` | pos | positive_rescue_high_value | manual_listen_candidate_rescue | 6 | 0.000000 | True |
| 11 | `pos/cmd_2521.wav` | pos | positive_rescue_high_value | manual_listen_candidate_rescue | 4 | 0.000000 | False |
| 12 | `pos/cmd_313.wav` | pos | positive_rescue_high_value | manual_listen_candidate_rescue | 4 | 0.000000 | False |
| 13 | `pos/cmd_110.wav` | pos | positive_rescue_high_value | manual_listen_candidate_rescue | 31 | 0.138889 | False |
| 14 | `pos/cmd_33.wav` | pos | positive_rescue_high_value | manual_listen_candidate_rescue | 17 | 0.150000 | True |
| 15 | `neg/cmd_1024.wav` | neg | negative_review | listen_and_keep_blocked_by_default | 0 |  | False |
| 16 | `neg/cmd_5019.wav` | neg | negative_review | listen_and_keep_blocked_by_default | 0 |  | False |
| 17 | `neg/cmd_5039.wav` | neg | negative_review | listen_and_keep_blocked_by_default | 0 |  | False |
| 18 | `neg/cmd_5041.wav` | neg | negative_review | listen_and_keep_blocked_by_default | 0 |  | False |
| 19 | `neg/cmd_5107.wav` | neg | negative_review | listen_and_keep_blocked_by_default | 0 |  | False |
| 20 | `neg/cmd_5125.wav` | neg | negative_review | listen_and_keep_blocked_by_default | 0 |  | True |

## 4. 试听要求

- 对 `positive_rescue_high_value`：先听唤醒音频和识别音频是否同一目标人，再判断 candidate 文本是否应救。
- 对 `negative_false_accept`：优先确认是否确实是非目标人或拒识类音频；若是，任何放行规则都应禁止。
- 对 `post_block_rescue_candidate_stress_failed`：只作为案例分析，不作为规则上线依据。
- 对 `positive_noise_hard_case`：归档给后续 TSE/增强研究，不应靠文本规则硬救。

## 5. 文件

- 动作 CSV：`outputs/listen_review_action_items.csv`
- 输入 Top 50：`outputs/acoustic_features_listen_review.csv`
