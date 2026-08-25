# XH-202615 存储审计与归档建议

审计时间：2026-08-16  
范围：`C:\Users\wfy\Desktop\voice_recognize` 与 D 盘所有 `XH-202615*` 目录  
状态：只读盘点；未删除、未移动任何历史证据

## 容量概况

- 项目目录逻辑统计约 87.6 GiB，但 `work\v25b_phase0_external_data` 是指向 `D:\XH-202615_V25b_external_data` 的 junction，逻辑统计重复计入约 72.9 GiB。项目目录自身主要空间为 `outputs` 10.34 GiB、非 junction 的 `work` 约 4.04 GiB、Dataset A 与压缩包约 0.46 GiB。
- D 盘项目数据的最大部分是外部训练语料：`V25b_external_data`、`V25b_datasets` 和 `V25b_successor_holdout`。其中 `V25b_external_data\archives` 又是指向 `V25b_datasets\archives` 的 junction，不能把两处 29.61 GiB 当成两份物理副本。
- 当前可明确直接清理的可再生/未封存数据约 3.2 GiB。
- 若接受“保留 receipt、预测和最终 checkpoint，放弃中间缓存/恢复训练能力”，第二阶段候选合计约 21.95 GiB；其中部分应先转移到冷存储，不能直接删。

## 可直接删除候选

精确路径见 `delete_candidates.csv`。优先级最高的是：

1. `outputs\v29_p1b5_role_aware_dev\partial_prepare_failed_20260816T004946Z`：约 2.27 GiB。receipt 明确标记为 `INCOMPLETE_UNSEALED_SCRATCH_QUARANTINED`，且说明没有冻结 materialization receipt 引用该目录。
2. `D:\XH-202615_V28_a_shadow\windows`：约 0.30 GiB。中断缓存，没有完整 raw seal、预测或指标。
3. V32d 四个 checkpoint 子目录下的 `wav`：合计约 0.64 GiB。FireRed raw、总 prediction seal、evaluation receipt 和逐条评估已经冻结；这些 WAV 只是可重建中间波形。
4. 项目 `tmp\pdfs`、`.pytest_cache`、空工作目录，以及已确认 PID 30748 不存在的 V29-P1b5 旧 `WRITER.lock`。

删除以上内容前仍建议写一份 append-only cleanup receipt，记录路径、大小、原状态和删除时间；不要改写原实验 receipt。

## 建议归档后再删

精确路径见 `archive_candidates.csv`。这些内容不是当前最终指标所必需，但删除会降低离线重跑或恢复训练能力：

- `work\wheels\torch-2.11.0+cu128-...whl`：2.56 GiB。环境已安装后可移到冷存储；保留则有利于离线重装。
- V29-P1b5 的旧 `materialized`：约 2.28 GiB。最终 closure 只绑定 `materialized_split_sealed`，但旧目录可作为恢复材料。
- V32 中间 epoch：约 0.99 GiB。建议保留 `capacity_probe_v1\best.pt`、V32b 的 `best.pt/epoch_20.pt`、V32c 的 `best.pt/epoch_07.pt/epoch_08.pt`，其余 epoch 冷归档。
- V27a `.git\lfs\objects`：4.41 GiB，与工作树 `model.pth.tar` 构成 LFS 缓存副本。只有确认不需要离线 checkout 且保留模型 SHA256 后，才运行 Git LFS 清理。
- V27b identity smoke/stress 各自复制了一份相同 SHA256 的 639.30 MiB MossFormer checkpoint。可改为只保留 source-audit 主副本，或用硬链接去重。
- V30 的 separation shards、audio cache、重建波形和 source_audio：约 7–8 GiB。已有 No-Go/预测/评估 receipt，但未来继续 P0n/分离轨研究会复用这些缓存。
- 历史 stress WAV、重复 listening-review 包、`datasetA.zip`：适合放进根目录归档区；删除前确认没有交付/试听需求。

## 必须保留

- `datasetA`、赛题 PDF、FAQ、`AGENTS.md`。
- `src`、`configs`、`tests`、`docs`、正式入口和全部 Git 源码状态。
- 所有 frozen receipt、No-Go receipt、prediction seal、evaluation rows、experiment matrix、哈希清单。
- 正式 V5 三个保护文件。
- FireRed 工作树与至少一份模型权重。
- V30 oracle/P0n/P0l 的最终 receipt、封存 raw 和模型；V32d prediction/evaluation receipt 与选中的 checkpoint。
- `work\v25a_blind`、`work\v28_blind` 等被冻结协议直接引用的中性 manifest/硬链接结构。
- 外部语料的许可证、来源页、SHA256、speaker/file split manifest。若删除原始压缩包，将失去最强的来源复核能力。

## 危险 junction

以下路径是链接，不是普通副本：

- `work\v25b_phase0_external_data` -> `D:\XH-202615_V25b_external_data`
- `D:\XH-202615_V25b_external_data\archives` -> `D:\XH-202615_V25b_datasets\archives`

不要对这些路径执行递归删除来“去重”；必须先区分 junction 本身与真实 target。

## 建议的归档结构

```text
archive/
  2026-08-16_storage-audit/      # 本次清单，不移动证据
  legacy-reports/                # 旧 HTML、试听包、过期报告副本
  frozen-receipts/               # 只复制 receipt/sha256/index，不改原路径
  cold-checkpoints/              # 中间 epoch；确认后从热目录移走
  cleanup-receipts/              # 每次真实删除的追加式记录
```

不建议立即把冻结证据整体移动进 `archive`：大量 receipt 使用绝对路径，移动会破坏可复核性。更安全的方式是先复制索引和 receipt，真正要腾空间时只删除已列明的可再生缓存。
