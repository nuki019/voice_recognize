# XH-202615 多轨声学语义 R3 暂停交接文档

日期：2026-08-23  
工作目录：`C:\Users\wfy\Desktop\voice_recognize`  
实验目录：`D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT`  
交接状态：**MANUAL_PAUSE_BY_USER；不要自动恢复实验**  
正式默认：`run_final.ps1 -Profile v5_post_block`

## 0. 给下一位代理的最短说明

用户要求先暂停。当前没有 R3 推理、评估或 GPU 后台进程，也没有残留 writer lock。不要把暂停标记成 complete、blocked 或 No-Go；在用户明确说“继续”前，只允许只读核查，不得启动 compile、smoke、推理、role-key join、external test 或 Dataset A shadow。

当前最大的技术结论是：ClearVoice 官方解码会把每条分离轨分别恢复到输入 RMS，抹掉同窗两轨的相对能量。旧 G0 和基于它完成的 Wake FireRed ASR 已被这一表示错误污染，只能保留作故障证据。接手后不要从 acoustic decisions 或 Wake CTC 继续跑；必须先完成 raw-relative 修复 trace。

## 1. 接手后的阅读顺序

1. 项目根目录 `AGENTS.md`；
2. `docs/xh202615_multitrack_r3_pause_progress_report_2026-08-23.md`；
3. 本交接文档；
4. `docs/xh202615_multitrack_r3_raw_relative_repair_addendum_2026-08-23.md`；
5. `configs/multitrack_semantic_r3_stage_c_raw_relative_repair.json`；
6. `src/multitrack_semantic_r3_stage_c_raw_relative_repair.py`；
7. 需要追溯门级因果证据时读 `D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT\R3_GATE_REVIEW_NOTE_20260822.md`；
8. 需要追溯原始设计时再读 `docs/xh202615_multitrack_acoustic_semantic_pipeline_protocol_2026-08-20.md` 与 `docs/xh202615_multitrack_r3_gate_aware_repair_experiment_plan_v2_2026-08-21.md`。

## 2. 机器与进程状态

暂停核查时：

- 没有命令行包含 `voice_recognize`、`multitrack`、`stage_c`、`firered`、`clearvoice`、`asnorm` 或 `v28` 的项目 Python 进程；
- GPU 进程列表中没有项目推理进程，仅有 Windows/桌面图形程序；
- `D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT` 下没有 `.lock`；
- 以下目录不存在，说明没有未封存的对应运行需要续写：
  - `...\stage_c_external_dev\raw_relative_repair`
  - `...\stage_c_external_dev\wake_ctc`
  - `...\stage_c_external_dev\wake_ctc_smoke_20260822`

不要为了“确认”而重新启动任何模型。恢复时仍需先重复一次进程、GPU、lock 与 protected hash 核查。

## 3. Git 与受保护文件

- Git HEAD：`5861810f5162f90453a71821340c529295da58ca`
- 提交时间：`2026-08-19 00:20:29 +0800`
- 提交说明：`tools: add V42b Qwen error review table`
- tracked worktree changes：0。
- `git status --porcelain=v1 --untracked-files=all` 共 183 个状态条目，均应按用户资产处理；不要 reset、checkout、删除或批量整理。

受保护文件：

| 文件 | 当前 SHA256 | 要求 |
|---|---|---|
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` | 不修改 |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` | 不修改 |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` | 不修改 |

任何候选失败、异常、OOM 或模型加载失败都必须能原子回退 V5。

## 4. 完整 receipt 台账

| 阶段 | 状态 | 关键数量 | receipt SHA256 |
|---|---|---:|---|
| external-dev 物化 | `FULL_7200_EXTERNAL_DEV_NEUTRAL_INPUTS_MATERIALIZED` | 7,200 case / 10,800 音频 | `EB515F079A2C150C6C9D5199F4B731DBF4C6CE245867FE06D217E9C8E582478E` |
| CTC 投影 | `FULL_EXTERNAL_DEV_CTC_PHRASE_PROJECTION_COMPLETE` | 600 case / 1,200 item | `5B607A295B1C2A234B67E23F5E470B2E88313D617D6F370DD8C860200B24D796` |
| I1 分离 | `FULL_10800_I1_SEPARATION_COMPLETE` | 10,800 item / 44,020 window | `CD83D15FEF64E732C9EB928219C86727A8FB273930B7C1D937C00EE4D5DE2F75` |
| I1 raw 完整性 | `I1_RAW_SEAL_COMPLETE_AND_AUDITED` | 88,040 track | `F25BCE8742CF146805B4EB65C07C73CACC5AB0833160539D3F2296FADC27E16F` |
| 局部轨物化 | `FULL_88040_ROLE_BLIND_TRACKS_MATERIALIZED` | 88,040 track | `F86A7CD7A671D45FD103A13D3E68FDC70FAEE9FEB483226D07B2923B3C724FA2` |
| CAM++ embedding | `FULL_ROLE_BLIND_TRACK_EMBEDDINGS_COMPLETE` | 88,040 × 192 | `D98128F0812E16CA1FE523A97464193B3A1D995D8DE90565CB374B35D96F5278` |
| ERes2NetV2 embedding | `FULL_ROLE_BLIND_TRACK_EMBEDDINGS_COMPLETE` | 88,040 × 192 | `00D2CFC0882FD7CCB2C6FD713D0B2757472043A595F7E5B39C6A9AD33C1A78CB` |
| 旧 G0 trace | `FULL_ROLE_BLIND_ACOUSTIC_GATE_TRACE_COMPLETE` | 25,042 global track | `2501BF579936E64D68C8DE35B82454FCDA6B1452BE9432B5D053FE739923796C` |
| 旧 Wake FireRed | `FULL_ROLE_BLIND_WAKE_ASR_COMPLETE` | 16,151 row | `B67BDAB798F90F683ACB27D4837C9A2AC8F962FC4BCDBBA46A40AA8192947F7C` |
| acoustic decision smoke | `FULL_STATIC_JOIN_SYNTHETIC_SMOKE_PASS` | synthetic only | `A4D5F02FF4EF06909E014078414F5CFE82A057F5E751E4675269C211326F15C1` |
| acoustic decision freeze | `FROZEN_BEFORE_FULL_ROLE_BLIND_ACOUSTIC_DECISIONS` | 无正式 decision | `60627DB64B2DE55FE5C90A9A4DDB9E05437BBE3415DCD01F88369F3D709DD1E5` |

receipt 路径均在 `D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT\stage_c_external_dev` 对应子目录。所有表中阶段的 external test access、Dataset A audio/label access 均为 0，且 `new_CER_RR=false`。

## 5. 证据有效性分级

### A. 可直接复用

- external-dev 中性音频与清单；
- CTC 四字短语投影片段；
- I1 NPZ、分离 index 与 raw integrity receipt；
- 88,040 条局部轨清单；
- CAM++、ERes2NetV2 embedding。它们只能在 raw-relative 规则先判定节点存活后使用；不得把“已有 embedding”误写成“轨道有效”。

### B. 只作故障对照，不得进入主候选

- `R3_STAGE_C_G0_GLOBAL_TRACK_MANIFEST.jsonl`；
- 旧 G0 全局轨 WAV 与 prototypes；
- `R3_STAGE_C_WAKE_FIRERED_RAW.jsonl`；
- 旧 acoustic decision freeze/smoke 所绑定的 G0 输入。

### C. 仅是草稿，不是实现成果

| 文件 | SHA256 |
|---|---|
| `configs/multitrack_semantic_r3_stage_c_raw_relative_repair.json` | `472A1F3D73ED586430F19CD2A4731E521964447AA788FD8B053E2524F96815EE` |
| `src/multitrack_semantic_r3_stage_c_raw_relative_repair.py` | `7A622DEDBE36928D05EBCDAA854CAEB9BB694DCA474D192A8DA055A63E613648` |
| `scripts/run_multitrack_r3_stage_c_raw_relative_repair.py` | `751907317F6FD615E69E54276C21274A746B2BEE88F633D4DB55993346CFB5B8` |
| `docs/xh202615_multitrack_r3_raw_relative_repair_addendum_2026-08-23.md` | `C06B897B871013D22C5067042D8714102498C65046D73CBE57BB5FD0D4449CCA` |

这些文件尚未 compile、测试、smoke 或运行。不要把其存在写成修复完成。

## 6. 根因与全量统计

ClearVoice 安装文件：

`C:\Users\wfy\.conda\envs\voice-recognize\Lib\site-packages\clearvoice\utils\decode.py`

第 120–123 行对每条轨独立执行 RMS 恢复：

```python
for spk in range(args.num_spks):
    rms_out = (out[spk] ** 2).mean() ** 0.5
    out[spk] = out[spk] / rms_out * rms_input
```

对封存的 88,040 条轨重新汇总得到：

- 44,020 个窗口的 raw 两轨 RMS 比值中位数：`0.00736499658583423`；
- postscaled 两轨 RMS 比值中位数：`0.9999992450150501`；
- postscaled 比值 `>=0.98`：`44020/44020`；
- 弱轨 raw RMS `<0.05`：`27424/44020`；
- 旧 postscaled S0 只触发：`147/88040`。

因此不能再在 `official_postscaled_output` 域判断两轨谁弱、哪条不存在或是否是泄漏。正确的双域规则是：

- 轨道存在性、相对能量、活动、重复与混合一致性：`model_output_unpostscaled_pair_shared_peak_scaled`；
- 通过清洗后的节点做声纹与 ASR：可继续使用 `official_postscaled_output`；
- singleton stability：`不可估计`，绝不能设成 1；
- A2 的 2% unpostscaled clip 统计：只作 audit，永不 reject。

旧 G0 的碎轨统计：

- wake 超过两条全局轨：`1667/7200`；
- command 超过两条全局轨：`1098/3600`；
- singleton：`2813/25042`。

旧 Wake ASR：16,151 行中 3,865 行为空，空率 23.93%。

## 7. raw-relative 草稿的已知停点

预期恢复公式：

```text
raw_track ~= tracks_postscaled * raw_rms / postscaled_rms
```

预期输出：

- `R3_STAGE_C_RAW_RELATIVE_LOCAL_TRACK_TRACE.jsonl`：88,040 行；
- `R3_STAGE_C_RAW_RELATIVE_PAIR_TRACE.jsonl`：44,020 行；
- freeze、propagation-halt、smoke、final 四类 receipt；
- 全程 role-key/external-test/Dataset-A access=0；
- forbidden fields 命中 0。

当前明确缺陷：

1. `tests/test_multitrack_semantic_r3_stage_c_raw_relative_repair.py` 不存在；
2. `freeze()` 第 214 行读取该测试文件 SHA256，因而当前必然先失败；
3. 没有任何 raw-relative 输出目录或 receipt；
4. 暂停前做过的少量 NPZ 恢复误差观察没有封存 receipt，只能当开发线索，恢复后必须由测试和 smoke 重证；
5. 代码尚未经过语法、纯函数、异常恢复、原子写入、resume 与 forbidden-field 测试。

## 8. Wake CTC 配置错误

`configs/multitrack_semantic_r3_stage_c_wake_ctc.json` 登记的 `dict.txt` SHA256 为：

`4F86DB5FD3493C9AC9C69851D8E7A8BADCFB4F3DC631020C4961371646D5ADA8`

实际 `D:\XH-202615_V27a_source_audit\dict.txt` SHA256 为：

`4F86DB5542D6A1A2AF73A796CFCC74ABB82427C7C0B008AED01F0A8362BCE465`

因此旧 Wake CTC 配置不要运行。修复哈希时必须生成新版本/新 freeze，不能静默改写已经预注册的旧配置；而且 Wake CTC 应在 raw-relative 清洗和重新关联之后才运行。

## 9. 数据隔离边界

- external-dev role-key 文件存在是物化流程的一部分，不等于已经评估；物化 receipt 记录 `join_count=0`。
- 完成的 Stage-C 计算 receipt 均记录 `role_key_access=0`。
- external test access=0。
- Dataset A audio access=0。
- Dataset A label access=0。
- 尚无新 CER/RR。

不要读取 `R3_EXTERNAL_DEV_ROLE_KEY.jsonl` 并连接到 trace，直到 raw-relative trace 完整封存。连接后要写一次性 join receipt，记录访问次数；不得用 external test 或 Dataset A 调阈值。

## 10. 用户恢复后唯一安全的接手顺序

以下步骤只在用户明确要求继续后执行：

1. 再次核查进程、GPU、lock、Git HEAD、dirty 摘要和三个 protected hash。
2. 逐行审查 raw-relative 草稿，不直接运行。
3. 新建 `tests/test_multitrack_semantic_r3_stage_c_raw_relative_repair.py`，至少覆盖：
   - RMS 恢复误差；
   - 两轨共享 gain，禁止逐轨归一化；
   - 活动统计边界；
   - singleton stability 不可估计；
   - forbidden fields 递归检测；
   - 原子写、已有文件 hash drift、stale lock/resume；
   - protected hash 与 access counter。
4. 只运行 compile 和纯函数测试；失败时不生成 freeze receipt。
5. 修复所有测试问题后，跑 8 个 source row 的 smoke；核对行数、ID、恢复 RMS、forbidden fields 和访问计数。
6. smoke 通过后，以单写者全量生成 88,040 local trace 和 44,020 pair trace；每个 shard 原子 receipt，可中断恢复。
7. 全量 verify 通过后才允许连接一次 external-dev role key。
8. 在 external-dev 上预注册并比较有限的 `CLN0/1/2 -> G0/1/2 -> W0/1/2 -> C0/1/2` 规则；singleton stability 必须为不可估计，并加入 speaker-cluster-aware 统计。
9. 规则冻结后重新关联并重建全局轨，再重跑 Wake FireRed ASR 与修正后的 CTC；旧 16,151 行 Wake ASR 只能作为对照。
10. external-dev 通过后才触碰 untouched external test；external test 通过后才准备 Dataset A 中性清单、无标签推理、封存预测和一次解封评估。
11. 只有完整新 CER/RR、逐样本 delta、cluster bootstrap 和 receipt 齐全，才算一个候选完成。
12. 质量门通过后再按真实 batch=1 测 RTF、P50/P95、VRAM 和 RSS；batch=32 只算研究吞吐。

## 11. raw-relative 验收硬门

- final receipt 状态必须为 `FULL_ROLE_BLIND_RAW_RELATIVE_REPAIR_TRACE_COMPLETE`；
- local trace 恰好 88,040 行；pair trace 恰好 44,020 行；
- 恢复 RMS 最大绝对误差不超过配置中的 `2e-6`；
- forbidden-field hits 为空；
- role-key、external test、Dataset A audio/label access 全为 0；
- protected hash 与本交接表一致；
- 没有半行 JSON、错位 ID、孤立临时文件或残留 writer lock；
- 只有验收完成后，旧后标定链的 propagation halt 才能被新链取代；历史产物仍不覆盖、不删除。

## 12. 不能写成成果的内容

- raw-relative 配置、源码或补充协议已经存在；
- 少量 NPZ 抽样看起来可恢复；
- compile/pytest/smoke 通过；
- embedding、G0 或 Wake ASR 已经跑完；
- role-key 尚未接入的 counterfactual；
- partial shard、cache 或 progress 文件；
- 只有预测、没有完整 CER/RR 和统计检验。

当前可以对外准确表达的结论只有：**上游数据和大部分无标签特征已完整封存；发现并量化了 ClearVoice 每轨 RMS 后标定导致的能量语义丢失；主候选链已暂停在 raw-relative 修复验证之前；没有新 CER/RR。**

