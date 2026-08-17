# V39 Dataset A 拟合复现包

## 结论

本包复现以下 Dataset A 同集拟合结果：

- CER：`1821/9512 = 0.1914423886`
- RR：`1.0`，负样本误接受 `0/474`
- 等权质量：`0.9042788057`
- 距 V5/FireRed/Separated 三路 label oracle：60 个错误字符

## 重要边界

这是 `A_TUNED_EXPLORATORY_NON_SUBMITTABLE` 复现包，不是隐藏测试集 B 的有效推理包。

线性头的训练标签直接来自 Dataset A：负样本训练为拒绝，正样本训练为 V5、FireRed 或 Separated 中参考 CER 最低的候选位置；`C=10` 和拒绝阈值 `2.5835953528027225` 也在同一 Dataset A 上选择。因此 `CER=0.191442/RR=1.0` 表示训练集拟合能力，不表示 B 泛化性能。

本包没有把该数字伪装为原始音频端到端结果：Separated 候选来自 A 专用缓存，当前不存在可接收任意 B 输入的一键链路；完整官方 batch=1 端到端耗时也未测得。

## 文件

- `01_code_results_v39_A_FIT_ONLY.zip`：复现脚本、序列化线性头、冻结 embedding、候选表、预测、receipt 和 JSON；
- `02_model_v5.zip`：与 V36 包相同的 V5 模型；
- `03_model_firered.zip`：与 V36 包相同的 FireRed 模型；
- `04_model_qwen35.zip`：与 V36 包相同的 Qwen3.5-2B 模型；
- `testA_result_v39_A_fit.json`：仅含 `id/content` 的 1838 行结果；
- `testA_runtime_v39_A_fit.json`：如实记录缓存 embedding、线性头复算及缺失的端到端耗时证据；
- `testA_metrics_v39_A_fit.json`：冻结指标与泛化诊断。

三个模型 ZIP 使用与 V36 包相同的字节内容；本地打包目录优先使用 NTFS 硬链接，避免重复占用约 9.6GB 空间。

## 复算

解压 `01_code_results_v39_A_FIT_ONLY.zip` 后运行：

```powershell
python scripts/replay_v39_a_fit.py `
  --candidate-csv artifacts/all_model_outputs.csv `
  --embeddings artifacts/qwen35_core_semantic_embeddings.npz `
  --frozen-prediction artifacts/probe_predictions_full_A_fit_and_eval_best_quality.jsonl `
  --head-output models/v39_full_A_fit_head.npz `
  --output results/testA_result_v39_A_fit_replayed.json `
  --audit-output results/testA_replay_audit.json
```

所需版本：Python 3.10、NumPy 2.2.6、SciPy 1.15.3、scikit-learn 1.7.2。

## 时间说明

历史 Qwen embedding 抽取耗时为 `82.282 s`，但使用 batch size 24；线性头复算耗时在 runtime JSON 中单列。它们都不能代替赛方要求的 L20、batch size=1、原始音频完整链路耗时。
