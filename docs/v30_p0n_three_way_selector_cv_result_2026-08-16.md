# V30 P0n 三路在线选择器：Dataset A 嵌套交叉验证结果

日期：2026-08-16  
正式默认：仍为 `run_final.ps1 -Profile v5_post_block`，未修改。  
证据范围：Dataset A 本地开发；Dataset B 访问次数为 0。

## 结论

P0n 得到目前最明确的可学习联合识别正信号：固定保留所有 V5 已接受文本，只在 V5 rejected 样本中，在“继续拒识、原音频 FireRed、音色选轨后的分离音频 FireRed”三路之间选择。

预注册的 `three_way_budget1` 在五次外层 grouped CV 中平均达到：

- CER `0.3617115223`，相对 V5 绝对改善 `0.0323170732`；
- RR `0.9274261603`；
- 平均新增误放 `1.4` 条；
- 等权质量 `0.7828573190`，高于 V5 的 `0.7681755757`；
- 五次重复的等权质量全部高于 V5。

因此科学裁决是：

```text
A_CV_GO_TO_ISOLATED_INTEGRATION
```

这不是“Dataset B 已提升”，也不是“可以直接提交”。现阶段仍缺完整在线 runner、batch=1 效率、异常回退验证，以及真实 speaker-disjoint 证据。

## 三个预注册策略

| 策略 | 外层平均 CER | 绝对 CER 改善 | 平均 RR | 平均新增误放 | 平均等权质量 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_strict0` | 0.381749 | 0.012279 | 0.928692 | 0.8 | 0.773471 | No-Go：幅度门、bootstrap 下界失败 |
| `three_way_strict0` | 0.370143 | 0.023886 | 0.928270 | 1.0 | 0.779064 | Go 到隔离集成 |
| `three_way_budget1` | **0.361712** | **0.032317** | 0.927426 | 1.4 | **0.782857** | **选中，Go 到隔离集成** |

`three_way_budget1` 的五次外层结果中，新增误放分别为 `1/2/2/0/2` 条；每次综合质量均高于 V5。它不是靠大量放宽 RR 换 CER，而是在每次新增误放上分别换回至少约 `134.5` 个错误字符，高于 `40.14` 字符工程安全线。

## 多数投票诊断

多数投票只用于观察五次 OOF 决策的稳定交集，不是单个可部署模型：

- `three_way_strict0`：CER `0.3720563499`、RR `0.9303797468`、减少 `209` 个错误字符、新增误放 `0`；cluster bootstrap 质量差 95% CI `[0.00740594, 0.01501367]`。
- `three_way_budget1`：CER `0.3625946173`、RR `0.9303797468`、减少 `299` 个错误字符、新增误放 `0`；cluster bootstrap 质量差 95% CI `[0.01148128, 0.02046798]`。

全 A 训练前的分组 OOF 阈值选择得到阈值 `0.9639107331`，对应减少 `310` 个错误字符、新增误放 `0`。该数字仍属于 A 开发结果，不能替代 B。

## 在线特征与标签隔离

P0n 使用 68 个在线可得特征，来源只有：

- V5 的声纹、片段、音频质量和 raw ASR 中间量；
- 原音频 FireRed 与分离轨 FireRed 的预测自身特征；
- ERes2NetV2/CAM++ 对当前行 wake enrollment 与双轨的相似度；
- 三窗口时间连续性、双模型一致性和重建音频 RMS。

双轨分数全部变成对全局 track-0/track-1 交换不敏感的 max/min/margin、winner switch 和双模型一致性特征。定向测试验证了该不变性。

以下字段只用于 fold 内训练目标、inner utility 或外层计分，不进入在线特征：

```text
split / pos-neg / reference_text / label / CER / oracle_source /
oracle_errors / manual annotation / directory class / commands_from_dev.txt
```

正样本的 guarded 三路 oracle 标签为：继续拒识 `53` 条、原音频 FireRed `179` 条、分离轨 FireRed `80` 条。它们只作为训练标签，不会写入在线推理输入。

## 必须保留的局限

1. 当前所谓 `cluster_id` 不是可靠真实说话人标签：全 A 为 `1838` 行、`1773` 簇；rejected 为 `753` 行、`749` 簇，rejected 单例簇比例 `0.99466`。因此本轮只能称 repeated grouped CV，不能称 speaker-disjoint CV。
2. V5 自身和历史中间量已经在 A 上开发过。P0n 评估的是“冻结 V5 上新增 selector 的增量”，不是从原始数据端到端完全未见 A 的泛化估计。
3. 当前分离轨只重建前 `4.5` 秒，长命令可能截断；P0l 已观察到由此造成的部分 CER 损伤。
4. 在线成本较高：V5 rejected 行需要原音频 FireRed、MossFormer2、ERes2NetV2、CAM++、重建和第二次 FireRed。质量门已出现正信号，但效率分尚未验证。

## V31b 工程审计发现

`configs/v31b_conservative_joint_a_cv_protocol.json` 声明禁止 `commands_from_dev.txt`，但 `src/v31b_joint_infer.py` 的 V5 命令实际仍传入该文件。由于 lexicon 是 after-decision，它不改变 P0n 复用的 rejected mask 和 rejected raw 声学特征；但 V31b 当前隔离 runner 不能按“竞赛干净候选”直接提交。

P0n 没有修改 V31b，也没有把该词典作为 selector 特征。后续 P0n runner 必须显式禁用该 lexicon，并在 receipt 中记录实际 argv。

## 下一步硬门

只允许把 `three_way_budget1` 做成一个隔离候选：

1. 实现完整在线 runner，V5 accepted 永不改写；全局失败原子回退 V5，单条失败保持该条 V5 空输出。
2. runner 必须用官方输入字段解析音频，禁用 `commands_from_dev.txt`，不得读取目录类别、参考文本或人工标注。
3. 先做 16 条中性 smoke，核对 ID、输出行数、严格 final JSON、模型哈希、track-swap 不变性和失败回退。
4. 再测真实 batch=1 端到端 RTF、P50/P95、峰值 VRAM、峰值 RSS；研究 batch 吞吐不能代替官方效率口径。
5. 若效率不可接受，优先做灰区触发和模型复用；不得用 A 参考文本重新改阈值。
6. 完成后才可作为一次赛方 B 探索提交；B 分数是唯一独立泛化结论。

## 一级证据

- `outputs/v30_p0n_three_way_selector_cv/V30_P0N_NESTED_CV_RECEIPT.json`
  - SHA256 `623D9C3B519BF8659227027850F3151D8291C5373C4A81190EF023E845666417`
- `outputs/v30_p0n_three_way_selector_cv/nested_cv_oof_rows.csv`
  - SHA256 `70936E93F42B9D09CB579782271F3827DFC27FAE9C60A307FFFE45B1B3829ECD`
- `outputs/v30_p0n_three_way_selector_cv/p0n_presence_model.joblib`
  - SHA256 `8E43FFCBBE6659CC93D7BE374F36939696B4B533A8AB1817B32F51C69A500261`
- `outputs/v30_p0n_three_way_selector_cv/p0n_source_model.joblib`
  - SHA256 `7854A3C82BFCEECD3E5978FE76B67332EDDEF6C1D97A4BFB4DD596CD0053FA77`
- `outputs/v30_p0n_three_way_selector_cv/p0n_final_policy.json`
  - SHA256 `04B9A350B5C30626C86B346B77AD32DF305F1FFB475057C52D3233FC67B1C1F8`
- 协议：`configs/v30_p0n_three_way_selector_cv.json`
- runner：`src/v30_p0n_three_way_selector_cv.py`
- 测试：`tests/test_v30_p0n_three_way_selector_cv.py`

