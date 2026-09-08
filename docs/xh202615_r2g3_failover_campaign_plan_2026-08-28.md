# R2G3 长战役：失败换下一个模型，全程记账，最后打 Docker 包

日期：2026-08-28  
性质：**战役计划 + 编排约定**。本文落盘时没有新的全 A CER/RR。正式默认仍是 `v5_post_block`。  
冠军起点（A 诊断，非 B）：活冻结 `firered_no_maxdomain`  
CER **0.2034** / RR **0.9072** / 误接受 **44** / 误拒 **118** / 错字 **1935** / Q **0.8519**（含 W2 缓存，W2 未进 runtime）。

编排入口：`tools/r2g3_failover_campaign.py`  
启动器：`scripts/run_r2g3_failover_campaign.ps1`  
账本根：`D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_failover_campaign_20260828/`

## 1. 结论和下一步

这不是再开一次「单模型烟测」。这是一条**预先排好的队列**：一个槽失败或超时，立刻写收据、冠军不变、换下一个；某个槽过门，才更新冠军指针。队列走完（或你手动 `--finalize`），**无论有没有新胜者**都开 Docker、打一份提交包。旧包 `submission/r2g4_track/魏凡轶.tar` **禁止覆盖**，新包用带时间戳的文件名。

失败换下一个，不换赛题目标：

- 正样本看 CER（拒识按整句删除）。
- 负样本看 RR（非空即误接受）。RR≥0.90 ⇒ 误接受 ≤47。现在 44，**全战役任何冠军最多再放 3 条**。
- 等权 Q = `0.5*(1-CER)+0.5*RR`。官方成绩还含效率 20%，本战役先锁质量，打包前做 batch=1 烟测，不拿研究吞吐冒充。

下一步：先跑编排器的「已知停用入账」（很快），再按第 5 节从 S01 往后 GPU。不要并行开两个会抢同一块 GPU 的槽。

## 2. 冠军规则（看结果之前写死）

当前冠军记在账本根 `CHAMPION.json`。初始值就是活冻结，证据类 `A_ADAPTED_NOT_B_CLEAN`。

只有同时满足才允许替换冠军：

1. 预测已封存（无标签 jsonl + SHA256），再 join Dataset A **一次**。
2. `RR >= 0.90`（误接受 ≤47）。
3. Q 严格高于当前冠军；若 Q 持平，取误接受更少；再持平取错字更少。
4. 相对当前冠军，每多 1 个误接受，必须净少至少 **40** 个错字（工程安全线）。本轮预算紧，**优先要求误接受不增**。
5. 不得靠降低 G3、关掉灰区去「做」出 RR。
6. 不得使用 `commands_from_dev.txt`、参考文本、split/pos/neg 当在线特征。

替换失败时：收据写 `KEEP_CHAMPION`，队列继续。全部槽结束时冠军仍可能是起点——这也算战役完成，照样打包**当前冠军对应的提交行为**（起点就是现在的 B 包迭代）。

## 3. 每个槽必须留下的东西

每个槽一个子目录 `slots/Sxx_<id>/`，至少：

| 文件 | 何时写 |
| --- | --- |
| `STARTED.json` | 进槽立刻，含 UTC、git HEAD、dirty 摘要、机器、CUDA 可见性 |
| `COMMAND.txt` | 实际 argv |
| `heartbeat.log` | 每 5 分钟一行（pid、已运行秒、最后一行日志） |
| `EVAL_RECEIPT.json` 或 `STOP_RECEIPT.json` 或 `SKIP_RECEIPT.json` | 结束时三选一，禁止空结束 |
| `predictions.jsonl` | 仅当本槽产出了可评估预测 |
| `LEDGER 追加一行` | 与上面同一秒 |

账本 `ledger.jsonl` 只追加不改写。崩溃、杀进程、OOM：编排器重启后看到 `STARTED` 而无结束收据，记 `CRASH_OR_TIMEOUT`，视为失败，换下一个。超时默认：烟测 **90 分钟**，子集 GPU **6 小时**，全 A 缓存回放 **3 小时**，全 A 在线 GPU **不在本战役默认队列里**（那是另一条 10 小时线，避免本战役被它卡死）。

## 4. 明确不再重跑（入账为 SKIP，节省 GPU）

这些已经停过。编排器启动时写成 `SKIP_KNOWN`，**不算本战役新失败，也不占用冠军挑战权**。写进账本是为了「看起来像没做过」不再发生。

| 槽外编号 | 系统 | 已有结论（A / 烟测） | 证据 |
| --- | --- | --- | --- |
| K01 | Fun-ASR-Nano 换轨识别 | 子集净少 155 字，盯梢 5/40 新放行，RR 会破 0.90 | `.../R2G3_funasr_nano_track_smoke_20260828/` |
| K02 | SenseVoice+Paraformer 共识换句 | 换 47 条，错字 1935→1984 | `.../R2G3_sv_pf_consensus_20260828/` |
| K03 | 领域分抢句 | 宽门 FA 103；G3 上抢句 CER 0.2075 差于关掉 | 活冻结 / R2G1 |
| K04 | Qwen 开放裁判 / 语义清空 | RR 0.29 / 误接受 337 等 | V42b NO_GO |
| K05 | 封闭 Qwen 选句 | 正样本放行很少，已跳过 | 用户 08-28 结论 |
| K06 | CAM++ 切段 + FireRed | 覆盖后错字 913→934 | 活冻结 |
| K07 | DiCoW v3.3 | 中文乱码 | STOP_DICOW |
| K08 | Qwen3-ASR 混音 | STOP | 活冻结 |
| K09 | MOSS SATS / Transcribe-Diarize | STOP | 活冻结 |
| K10 | 换 ECAPA / min 双声纹 | STOP 或掉 Q | 活冻结 |
| K11 | 1.2s 唤醒**只裁不拆** | 正样本分下降 | `.../R2G3_wake_12s_enroll_20260828/` |
| K12 | WeSep 源码进提交包 | V27k 许可不清 NO_GO | 不得把未许可代码打进镜像 |
| K13 | V32 BSRNN TSE | 外部门禁 NO_GO | 不得当本轮默认 TSE |
| K14 | 关灰区/G1 抬 RR | 误拒暴涨 | 活冻结 |
| K15 | A 调参 R3 的 W1/W5 空预测 | CER 0.92–0.96 | 禁用 |

K 组入账之后，GPU 时间全部留给第 5 节 S 组。

## 5. 挑战队列（失败就下一个；故意排长）

顺序固定。前一个没写结束收据，禁止开始下一个。命令端默认仍用现成 R1/R2 轨，除非该槽自己要重拆。

近年文献对应写在槽内：短而干净的 enrollment（CAM++ 2023、ERes2NetV2 2024）、盲分离容量（MossFormer2-SS）、目标人抽取（WeSep / SpeakerBeam 一类，本队列只做**许可清晰或只读推理、不进镜像源码**）、中文 ASR（FireRed / Paraformer / SenseVoice）。

### 阶段 A · 唤醒切窗（预计累计 8–14 小时）

对应计划 `docs/xh202615_r2g3_wake_window_retry_enroll_track_plan_2026-08-28.md`。

| 槽 | 模型/做法 | 做什么 | 过门 | 失败后 |
| --- | --- | --- | --- | --- |
| S01 | CPU 普查 | 44 误接受 / 69 硬伤 / 40 盯梢的词长档、现网分、carrier | 表写完即过（无 CER） | 不能过则战役技术失败，仍 finalize 打现冠军包 |
| S02 | MossFormer2 短有效区 · L 档 1.2s | **新分离唤醒**（补零到 2s 再裁回），子集同上 | 新 carrier 率 ≥ 现网，且 44 条上新原型分中位数不上升 | 换 S05，跳过 S03–S04（没有新原型就不要 U1/U2） |
| S03 | 同左 · M 档 1.0s | 仅 n==3；可复用诊断根 W1 **波形**，禁用空预测 | 同 S02 的子集口径 | 保留 S02 产物，继续 S04 |
| S04 | U1 只换 enrollment | 命令轨冻结，G3=0.45 重打分 | 误接受 ≤44，已放行正样本新拒识错字 <+40 | 不更新冠军；仍把预测封存备查 |
| S05 | U2 每窗 argmax 选轨 | 新 `e_wake` 引导命令窗两路 | 在 S04 的 RR 约束上错字净降 | 丢掉 U2，enrollment-only 若过门可当冠军 |

S04/S05 若过第 2 节冠军规则，**立刻**写新 `CHAMPION.json`，后续槽拿新冠军当对照。

### 阶段 B · 引导分离的「下一个模型」（预计 10–18 小时）

S02 失败才需要这些；S02 成功也仍然跑，因为 TSE 是另一层。任一过门同样可挑战冠军。

| 槽 | 模型 | 约束 | 过门 | 失败后 |
| --- | --- | --- | --- | --- |
| S06 | ClearVoice **MossFormer2-TSE 音频版**（若本地权重存在且许可可进包） | 唤醒当 enrollment 抽命令；失败回退盲拆轨 | 子集误接受不增，硬伤 69 有字率上升 | 换 S07 |
| S07 | SpeechBrain SepFormer（Aishell1Mix 类中文配方，若已在 `D:/XH-202615_external_models`） | 只对照波形/选轨，**默认不进提交镜像** | 同上；进包还要许可证+体积 | 换 S08 |
| S08 | 命令端双尺度 2s+1s（C-W2） | **仅当**冠军已是新 enrollment（S04 或更好）。否则 SKIP_PREREQ | 全子集 Q 不低于冠军 | 换 S09 |
| S09 | 轨上 Paraformer 重解（不换门） | 只覆盖 junk/循环句 | 错字降、误接受不增 | 换 S10 |
| S10 | 轨上 SenseVoice 重解 junk | 同 S09，二选一覆盖 | 同 S09 | 换阶段 C |

S06 若许可仍不清：收据 `SKIP_LICENSE`，**不要把 WeSep 仓库打进 Docker**。V27k 结论有效，除非新拿到 SPDX。

### 阶段 C · 文本池边缘（预计 4–8 小时）

只动已放行句或 junk 覆盖，空输出保持拒识。

| 槽 | 做法 | 过门 |
| --- | --- | --- |
| S11 | Raw FireRed 门槛 0.55→0.60（先验，不看 A 调） | RR 不降，错字不升则差；错字降且 FA≤44 才挑战 |
| S12 | 灰区邻窗 2→1（先验加严拒识） | 误接受下降且错字增加 < 40/个误接受 |
| S13 | 固定领域词表只用于 junk 判定，不抢句 | 与当前冠军比 Q |

S11–S13 是规则不是新神经网络，但要完整封存回放，照样写收据。故意放在后面，避免一上来拧规则。

### 阶段 D · 打包前（无论 ABC 成败都做）

| 槽 | 做什么 |
| --- | --- |
| S14 | 把 `CHAMPION.json` 映射到 `config/r2g4.json` 的 `iteration_id` / `postprocess`。若冠军仍是起点，**配置可以零 diff**。 |
| S15 | `verify_package.ps1` |
| S16 | `docker build` + `docker save` 到**新 tar** |
| S17 | 写 `CAMPAIGN_CLOSE.json`：每个槽结局、最终冠军、tar 路径与 SHA256 |

S16 失败：记 `DOCKER_FAIL`，不删账本，人工修 Dockerfile 后只重跑 S15–S17，禁止重跑 GPU。

## 6. 时间故意拉长的原因

单槽烟测很容易「十分钟看个探针就停」。本战役要求：

- 子集至少覆盖 **44+69+40**，不够 150 条的槽要写明为什么更小。
- 过门的槽必须再做一次 **冻结对照回放**（相对当前冠军的逐条差），不是只报均值。
- S02/S06 分离类：允许跑满 6 小时超时；超时当失败换下一个，**产物目录保留**，便于以后续跑但默认不自动续（避免和下一槽抢 GPU）。要续跑用 `--resume-slot S02`，且当时不能有别的槽 STARTED。

粗算墙钟：K 组 20 分钟；A 阶段 8–14h；B 10–18h；C 4–8h；D 1–3h（含 docker save 约 12GB）。合计大约 **一天到两天** 量级，中间可以关机，账本接着跑。

## 7. Docker / 提交包（成败都打）

- 包路径仍是 `submission/r2g4_track/`（登记名 r2g4，声学门 R2G3=0.45）。
- 镜像标签：`r2g3-track:20260828-failover`（不要覆盖旧 `r2g3-track:20260825` / `20260826` 除非你明确要求）。
- tar：`submission/r2g4_track/魏凡轶_failover_20260828.tar`（日期以实际 finalize 为准）。**禁止**覆盖已有 `魏凡轶.tar`。
- `MODEL_ROOT` 默认 `D:/XH-202615_submission_models_r2g3`。S06 若不能合法进包，镜像里就不要多拷一份外部 TSE。
- 申请人参数：`-ApplicantName 魏凡轶` 只影响 tar 名前缀；failover 文件名由编排器加后缀。
- 打包后跑 `verify_package.ps1` 与 `demo_run_test.sh --smoke`。smoke 不是 Full A。
- 效率：镜像内仍 batch=1。本战役不声称官方效率分。

「最好的提交包」= **战役结束时的冠军**对应的 runtime 行为，不是「Q 最高但 RR 破 0.90 的那次」。破底线的槽只留 STOP 收据。

## 8. 和正式入口的关系

- 不改 `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml`。
- 挑战只允许改 B 包 `config/r2g4.json` 的 `iteration_id` 与 `postprocess`，以及确有必要的 `runtime` 唤醒窗逻辑（S04/S05 过门之后）。改 runtime 必须能一键回退当前冻结 json。
- 单条失败仍回退无 A 词典的 V5 clean。
- A 数字不得写成测试集 B 成绩。

## 9. 怎么跑

```powershell
conda activate voice-recognize
$py = "C:\Users\wfy\.conda\envs\voice-recognize\python.exe"
# 已知停用入账
& $py tools\r2g3_failover_campaign.py --ingest-known
# 按队列跑到结束（可过夜）
& $py tools\r2g3_failover_campaign.py --run
# 任何时候收工打包（队列未完也可）
& $py tools\r2g3_failover_campaign.py --finalize-docker
```

或：`.\scripts\run_r2g3_failover_campaign.ps1`（ingest → run → finalize）。`--SkipGpu` 只入账 + 打现冠军包，用于 Docker 机没有卡的时候。

## 10. 做成 / 停 / 仍打包

- **战役成功**：至少一个 S 槽按第 2 节换了冠军，Docker 包行为与冠军一致。
- **战役无新胜者**：全部 S 失败或 SKIP，冠军仍是 `firered_no_maxdomain`，Docker 仍打这一包。这是允许的结局，不是脚本崩溃。
- **战役技术失败**：账本无法写、或 S01 普查都做不成。仍然尝试 S15–S17 打现网包。
- 单个槽 STOP 只换下一个，不叫战役失败。

## 11. 缺口

- S02/S06 的隔离执行器若尚未写完，编排器会写 `SLOT_WAITING_IMPLEMENTATION` 并继续——**这会被当成该槽失败**，符合「换下一个」。因此开跑前应先把 `tools/r2g3_wake_window_retry.py` 的步 1 接到 S02。
- 全 A 在线 GPU shadow 仍 15/1838，本战役默认不做完它。
- 效率 20% 不在本战役优化范围。
