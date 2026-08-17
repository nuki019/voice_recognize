# V39 Qwen 语义门 Dataset A 直接探索结果

## 结论

按用户授权，本轮直接读取 Dataset A 标签和参考文本，使用 A 搜索 prompt、阈值与 source bias，并进一步使用 A oracle 候选位置监督 Qwen3.5-2B 的线性语义头。所有产物均为 `A_TUNED_EXPLORATORY_NON_SUBMITTABLE`，没有替换正式 `v5_post_block`。

全 A 拟合版本得到：

- CER：`1821/9512 = 0.1914423886`
- RR：`1.0000000000`（0 个负样本误接受）
- 等权质量：`0.9042788057`
- 三路 core label oracle：`1761/9512 = 0.1851345669`，RR `1.0`
- 距 core oracle：只差 60 个错误字符，即 CER 绝对差 `0.0063078217`

这满足“在 Dataset A 上快速输出接近 oracle 的结果”，但它是训练集拟合结果，不是可提交的 B 泛化证据。

## 对比

| 系统 | CER | RR | 误接受 | 等权质量 | 解释 |
| --- | ---: | ---: | ---: | ---: | --- |
| V5 | 0.394029 | 0.930380 | 33 | 0.768176 | 正式冻结基线 |
| V36 Qwen3.5 | 0.376682 | 0.930380 | 33 | 0.776849 | 保留 V5 硬门 |
| V39 prompt 最优 | 0.360282 | 0.926160 | 35 | 0.782939 | A 上阈值/偏置搜索，仍是纯 prompt 路线的最好点 |
| V39 生成式 JSON | 0.376682 | 0.930380 | 33 | 0.776849 | 最优策略是不救援，生成式语义门无净增益 |
| V39 Qwen 线性头 5-fold OOF | 0.372582 | 0.892405 | 51 | 0.759912 | 当前样本未参与该折训练，但 C/阈值仍在 A 上选择 |
| **V39 Qwen 线性头 full-A fit** | **0.191442** | **1.000000** | **0** | **0.904279** | 同一 A 上训练和评估，只表示记忆/容量 |
| core label oracle | 0.185135 | 1.000000 | 0 | 0.907433 | V5/FireRed/separated 逐正样本选最小 CER，负样本全拒绝 |

## 为什么纯 prompt 到不了 oracle

原 V5 拒绝集合有 312 条正样本和 441 条负样本。生成式 deliberate prompt 放行 222 条，其中只有 98 条正样本，却有 124 条负样本；A 中不少负样本的 ASR 文本本身就是完整智能家居命令，例如“打开智能灯”或“请你把空调温度打到二十三”。只看文本语义时，它们与正样本没有可辨认的角色信息，因此 Qwen 把“像命令”当成“应接受”会直接损伤 RR。

纯 prompt 的最好点来自保留 V36 已接受分支，只在极高置信度下救援原 V5 拒绝样本：CER `0.360282`，RR `0.926160`。它比 V36 好，但仍远离 label oracle。

## 近 oracle 版本究竟做了什么

1. 冻结本地 Qwen3.5-2B，不更新大模型参数。
2. 对每条样本的 V5/FireRed/分离轨候选构造统一智能家居 prompt，抽取最后层 2048 维隐藏向量。
3. 用 Dataset A 的 label-oracle 决策训练一个多项逻辑回归头，类别是 `拒绝 / 候选 A / 候选 B`。
4. 在同一 Dataset A 上选择 C 和拒绝阈值并评估，因此可以记忆 A 的类别边界。

这证明 Qwen 表征加 A 监督后有足够容量拟合到 oracle 附近；5-fold OOF 明显回落则证明当前近 oracle 数字主要不是可迁移的语义规律。

## 产物

- 最佳预测：`outputs/v39_qwen_semantic_gate_a_tuned/probe_predictions_full_A_fit_and_eval_best_quality.jsonl`
- 最佳预测 SHA256：`6D0DC14918A19E83BEB6CFC4B30D9D9D94A134E1BBF24BC4D831AB9D85B86D91`
- 最终 receipt：`outputs/v39_qwen_semantic_gate_a_tuned/V39_A_TUNED_NEAR_ORACLE_RECEIPT.json`
- 全部 probe 结果：`outputs/v39_qwen_semantic_gate_a_tuned/qwen_semantic_probe_results.csv`
- 汇总矩阵：`outputs/v39_qwen_semantic_gate_a_tuned/experiment_matrix.csv`

独立复算确认最佳预测共 1838 行、正样本错误字符 1821、负样本误接受 0。`src/infer.py`、`run_final.ps1` 和正式 V5 配置哈希保持不变。
