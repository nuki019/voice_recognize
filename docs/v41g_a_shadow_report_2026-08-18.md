# V41g 固定主点 Dataset A Shadow 报告

日期：2026-08-18

状态：`V41G_A_SHADOW_NO_GO`
实验 Git commit：`261d5ecb8f1749981a491af4dc941f62788fb032`

## 1. 协议

- 只评估一个候选：外部冻结 V41g `primary_knee_5fa`。
- 阈值固定为 `0.6713562244077564`；没有在 Dataset A 上比较或选择 balanced/wide。
- 使用 V41c 已封存的 753 条 V5 拒识样本双骨干 score shard，确定性重建 V41g 71 维特征；没有重新运行分离或 embedding。
- V5 已接受分支使用 guarded FireRed raw，文本守卫失败时回退 V5。
- V5 拒识分支仅在 V41g 主门通过且文本守卫通过时输出 guarded FireRed raw，否则保持空。
- 先生成并封存 1838 行预测，再读取 Dataset A evaluation key 一次。
- 正式 `src/infer.py`、`run_final.ps1` 和 `v5_post_block` 均未修改。

## 2. 封存结果

- 1838 行预测与 1838 行 decision trace 完整。
- V5 拒识样本：753。
- V41g presence 主门接受：347。
- 通过文本守卫进入 FireRed rescue：344。
- seal 禁用字段命中：0。
- seal 前 Dataset A 标签访问：0。

## 3. CER/RR

| 候选 | CER | 错误字符 | RR | 误接受 | 等权质量 |
|---|---:|---:|---:|---:|---:|
| V5 | 0.3940285955 | 3748 | 0.9303797468 | 33 | 0.7681755757 |
| V41f | 0.3590201850 | 3415 | 0.9050632911 | 45 | 0.7730215531 |
| V41g 固定主点 | 0.3164423886 | 3010 | 0.7362869198 | 125 | 0.7099222656 |

相对 V5：

- CER 绝对改善：`0.0775862069`，少 `738` 个错误字符。
- RR 下降：`0.1940928270`，新增 `92` 个误接受。
- 每个新增误接受只换回 `8.0217` 个错误字符，远低于 `40.14` 安全线。
- 等权质量下降：`0.0582533101`。

## 4. 统计验收

- CER delta 95% CI：`[-0.1010348961, -0.0551319812]`，CER 改善显著。
- RR delta 95% CI：`[-0.2298411150, -0.1581054793]`，RR 下降显著。
- 等权质量 delta 95% CI：`[-0.0794921152, -0.0371587842]`，综合质量显著变差。
- 仅通过 CER 改善门；RR、综合质量、显著性方向和误放成本门均失败。

## 5. 门行为归因

在 312 条 V5 拒识正样本中：

- V41g 接受 `254/312`，最终输出 252 条。
- 161 条相对 V5 改善，62 条恶化。

在 441 条 V5 拒识负样本中：

- V41g 接受 `93/441`，最终误放 92 条。
- V41f 只接受其中 12 条。
- V41g 相对 V41f 额外接受 213 条，其中正样本 132、负样本 81。

V41g probability 在 A 负样本上出现明显高分尾部：V5 拒识负样本的 P50 为 `0.01227`，P90 达到 `0.97165`。因此外部 AISHELL-1 合成条件上的强 presence 泛化没有迁移成 A 的 RR；不能从外部 recall/FPR 直接推断比赛 CER/RR。

## 6. 决策

`NO_GO`。不得替换正式 V5，也不得依据本次 A 结果回调 V41g 阈值。

若继续，下一轮必须在新的外部、speaker-disjoint 数据上补足更接近比赛负样本的强说话人、非目标对话、污染 wake 和多说话人条件，再冻结新的校准或级联规则。A 本轮只能用于解释失败，不能继续做阈值搜索。

## 7. 冻结证据

- prediction seal：`D:/XH-202615_V41g_A_shadow/V41G_A_PREDICTION_SEAL_RECEIPT.json`

  SHA256 `02F605EA8BA6CEFC79A1404FA7D741440448E0C9F202C90EA368B27825EADC55`
- evaluation / No-Go receipt：`D:/XH-202615_V41g_A_shadow/V41G_A_EVALUATION_RECEIPT.json`

  SHA256 `F84C90E5DCA303A42F82BD15FF11F749F1D00F146A85A615F694C6FB13C77703`
- sealed predictions：`D:/XH-202615_V41g_A_shadow/testA_predictions_v41g_sealed.jsonl`

  SHA256 `0D5804BB89EB4D939B7C7EE1F1346E3732DDDCE595110316E9DADDB8E54902D8`
- decision trace：`D:/XH-202615_V41g_A_shadow/testA_decision_trace_v41g_sealed.jsonl`

  SHA256 `D3698EFEEFE5488FCAB0D873F61286DAB9977B57E94C8DBCD75ECA5A6AEB8C62`
- evaluation rows：`D:/XH-202615_V41g_A_shadow/v41g_a_evaluation_rows.csv`

  SHA256 `64441AFC32E49530287526FCF86D4953DBBD1412453141791C9621E5F7F2D501`

本轮复用了已有 label-free cache，几秒级封存/评估耗时不是官方 L20 batch=1 推理效率，不能作为效率分证据。
