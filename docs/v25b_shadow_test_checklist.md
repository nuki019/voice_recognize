# XH-202615 V25b Shadow 测试清单

本清单对应 `XH-202615-V25b-Phase0`。Phase 0 只冻结协议和工程边界，不训练、不接入 `src.infer`、不改变 `run_final.ps1` 默认输出。

## Phase 0 运行

```powershell
python -m src.v25b_phase0_audit `
  --repo-root . `
  --manifest configs/v25b_phase0_external_data_manifest.json `
  --config configs/v25b_phase0_experiment.json `
  --output outputs/v25b_phase0_audit.json `
  --report docs/v25b_phase0_preflight_audit_2026-08-08.md
```

审计应同时产生：

- `outputs/v25b_phase0_audit.json`
- `docs/v25b_phase0_preflight_audit_2026-08-08.md`
- `configs/v25b_phase0_external_data_manifest.json`
- `configs/v25b_phase0_experiment.json`

归档与 speaker/file split 已落地时，最终审计应为 `training_ready=true`、`decision=GO_TO_EXTERNAL_TRAINING`。这只表示外部材料齐备，不表示已经启动训练。

## 外部数据落地后再执行

- [x] 归档来源 URL、观察时间、文件大小、SHA256 和 license 文本已保存。
- [x] AISHELL-3 speaker ID 已从官方归档音频目录组件解析；不使用文件名猜测或手工补全。
- [x] train/dev/test speaker 集合交集均为空。
- [x] wake enrollment 与 target command 为同 speaker、不同 utterance ID。
- [x] non-target 选自不同 speaker；noise/RIR 按 source file 隔离，不跨 split 复用。
- [x] manifest 记录 `dataset_id/speaker_id/split/utterance_id/archive_sha256/license_id`。
- [x] 外部归档目录与 `datasetA`、探索包和提交产物无路径交集。
- [x] 审计确认 Dataset A 仅做格式覆盖检查，未进入训练、伪标签、normalizer 和 hard-negative mining。

以上 Phase 0 条目以 `outputs/v25b_phase0_audit.json` 为准；原始网络传输日志未保留，receipt 已明确记录该证据边界。

## Synthetic mixture 覆盖

- [ ] target-only
- [ ] non-target-only
- [ ] noise-only
- [ ] target + non-target
- [ ] target + noise
- [ ] target + non-target + noise
- [ ] overlap = 0/25/50/75/100%
- [ ] SNR = -5/0/5/10/15/20 dB
- [ ] SIR = -5/0/5/10/15/20 dB
- [ ] RIR probability = 0/0.5
- [ ] enrollment duration = 0.5/1/2/3/4 s
- [ ] noisy enrollment SNR = 0/5/10/20 dB
- [ ] external-train-only embedding-near negatives, top 10% nearest non-target speaker pairs
- [ ] 每条 mixture 保存 source IDs、speaker IDs、gain、overlap、SNR、SIR、RIR ID 和 seed

## pVAD 训练与模型审计

- [ ] 模型为 `pvad_film_depthwise_tcn_v0_1`，精确参数量为 67,684。
- [ ] 只有两个 seed：20260808、20260809。
- [ ] 只有三个预声明 operating points：strict、balanced、recall。
- [ ] train/validation loss gap 大于 0.1 时立即早停，不增加层数。
- [ ] 保存 checkpoint SHA256、config SHA256、数据 manifest SHA256 和 license manifest SHA256。
- [ ] 输出三分类帧后验和 target-present utterance 后验。

## Shadow 记录字段

每条样本记录以下字段，不写回默认提交 JSON：

```text
id
pvad_target_mean
pvad_target_max
pvad_target_p95
pvad_target_active_ratio
pvad_longest_target_run_ms
pvad_target_present_prob
pvad_non_target_ratio
pvad_entropy
pvad_status
latency_ms
baseline_decision
speaker_score
snr_bucket
overlap_bucket
wake_duration_bucket
fallback_reason
```

必须额外生成：

- 正样本误拒和文本错误列表
- 负样本误接受列表
- 多模型共错列表
- shadow 与 baseline 的逐条分歧列表
- Top 50 人工试听队列

## Go/No-Go

### 外部 speaker-disjoint holdout 硬门禁

- target-present AUROC >= 0.95
- FPR <= 1% 时整体 recall >= 70%
- SIR <= 0 dB recall >= 50%
- target-only 无显著过抑制
- 两个随机种子在主指标上方向一致

### A 只做一次的冻结评估

- 仅使用 baseline-reject 子集
- 只从 strict/balanced/recall 三点选一个
- precision >= 0.90
- 误拒正样本覆盖率最低 0.15，目标 0.20
- 不能根据 A 标签重新训练、调参、挖 hard negative 或拟合 normalizer

### 性能门禁

- 平均增量 <= 5 ms/sample
- P95 <= 10 ms/sample
- batch=1 全量 duration 增幅 <= 3%
- CUDA 或 RSS 增量 <= 200 MB

## 固定回退

任何 NaN、超时、OOM、缺少 wake embedding、空波形、短/噪声 enrollment 或高 entropy 事件均逐条标记 `unavailable`，保留当前 baseline 输出。Phase 0 和 V25b shadow 期间不得让 pVAD 改写 `run_final.ps1` 或默认提交 JSON；pVAD 不可用时继续使用 `SenseVoice + CAM++ + v5_post_block`。
