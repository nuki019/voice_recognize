# 下一步：接受在线略低于 0.85，灰区 SATS 烟测

日期：2026-08-28  
性质：**计划**，本文件没有新的 CER/RR。正式脚本默认仍是 `v5_post_block`。B 入口仍是 `submission/r2g4_track/`，当前 iteration `20260828_domain_gray_raw`。  
本轮**接受在线全 A 综合分略低于缓存 0.850**：不把 W2 双尺度搬进 runtime，也不为对齐 0.85 开十小时 GPU shadow。

调研背景：`docs/xh202615_sdmtss_nv_moss_survey_and_next_plan_2026-08-28.md`。  
1.2s 唤醒裁剪 enrollment：**已停**（`docs/xh202615_r2g3_hard_reject_12s_enroll_plan_2026-08-28.md` 步 B）。

---

## 1. 结论和下一步

缓存选句已经挖干。上传 JSON 是 **W2 缓存 replay** 的 A 诊断（Q **0.8498**），不是测试集 B，也不是提交包在线重跑。在线链路没有 W2，综合分会略低，**本轮按这个落差接受**，把工程时间用在还能涨分的声学/混音 ASR。

**本轮第一刀：** 隔离 GPU 烟测 **MOSS-Transcribe-Diarize**（2026 SATS），只打「硬伤误拒 + 池里没有更好句的已接受错句」，上限约 **200 条**，不要全 A。NVIDIA Multitalker 只跑 **20 条**中文。SD-MTSS **不训、不换分离器**；硬伤 69 里 carrier=0 的，只借鉴「从命令音切单人段当伪注册」。

成功：该子集相对当前 challenger 少错字，且外推不会把全 A 误接受顶过 **47**。失败：写独立 STOP receipt，B 包保持现 iteration。

---

## 2. 两条数字不要混

| 口径 | 是什么 | CER / RR / Q / 误接受 | 证据 |
| --- | --- | --- | --- |
| 缓存最优（含 W2） | 已上传 JSON 的来源 | 0.2075 / 0.9072 / **0.8498** / 44 | `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_RECEIPT.json`；全 A shadow `.../R2G3_q085_fullA_shadow_20260828/` |
| 在线提交包（无 W2） | MossFormer2 + G3=0.45 + 领域选句 + 灰区 `[0.42,0.45)` + Raw challenger | **未封存全 A**；预期 **Q &lt; 0.850** | `submission/r2g4_track/config/r2g4.json`；`compatibility/living_iteration_20260828.json` |
| 冻结 R2G3 无后处理 | 提交包声学门本体 | 0.3116 / 0.9367 / 0.813 / 30 | R2 `evaluation_r2` |
| 正式 V5 脚本 | 回退入口，不改 | 0.3940 / 0.9304 | `AGENTS.md` |

在线略低的原因（已写进 config，不是猜测）：W2 要再跑唤醒双尺度分离，runtime **故意不搬**。灰区填空、领域选句、Raw FireRed challenger 已在 `r2g4_runtime` / `text_postprocess`。

RR 硬底线：误接受 ≤47。现在缓存 44，**只能再放 3 条**。

---

## 3. 残差（2026-08-28 CPU，challenger 封存预测）

分母仍是 9512 参考字。总错字 1974。

| 块 | 条数 | 错字 | 含义 |
| --- | ---: | ---: | --- |
| 正样本误拒 | 118 | 776 | 声学门清空；整句删除 |
| 其中硬伤（G1/轨无字） | 69 | （含在 776） | 选句无效；39 条 carrier=0 |
| 其中软误拒（轨有字，分 0.36–0.45） | 49 | （含在 776） | 10 条在灰区 `[0.42,0.45)` 但邻窗过滤没放过 |
| 已接受仍错 | 367 | 1198 | 主头；118 全救且 FA 不加，Q 也只到约 **0.891** |
| 池里有更低 CER 的句 | 87 | — | 看标签才知道哪句更好，不能当在线规则 |
| 轨+full 池都没有更好句 | **207** | — | 现有 ASR 池天花板 |
| 合法领域分 +0.05 换句且真降 CER | 29 | **81** | 缓存拧规则上限约 Q **0.854**，本轮不当主刀 |

已否决、不要再开：

- 降 G3，或用领域分 0.55 填软误拒：空负样本大约多放 **9** 条 → RR 破 0.90。
- Raw 领域门从 0.55 降到 0.35：大约只少 **3** 个错字。
- 原始唤醒能量裁 1.2s 当 enrollment：正样本分中位数下降。
- 复用 A 调参空的 W1/W5 预测。
- 为对齐 0.85 把 W2 搬进 runtime，或先跑完 1838 在线 shadow。

到 Q=0.9 且 RR 不动：大约还要再抠 **950** 字。新模型如果只救误拒、把 FA 打到 48，先被 RR 一票否决。

---

## 4. 文献对应（近年系统 → 本赛题插入点）

| 系统 | 年份 | 对应 | 本轮用法 |
| --- | --- | --- | --- |
| ClearVoice MossFormer2 | 2024 前后工业分离 | 现有双轨 | **不动** |
| CAM++ / ERes2NetV2 | 2023–2024 | G3=0.45 | **不重校准** |
| FireRedASR2-AED | 2025 | 轨优先 ASR + Raw challenger | **不动主路径** |
| MOSS-Transcribe-Diarize | 2026，arXiv:2601.01554 | 混音一次出 `[Sxx]` 分段 | 灰区第三路文本；必须 CAM++ 对齐唤醒 |
| NVIDIA Multitalker Parakeet | 2025，arXiv:2506.22646 | 无注册、按说话人开 ASR | 仅 20 条中文烟测 |
| Sortformer | 2024，arXiv:2409.06656 | 日志说话人活动 | 辅助切单人段，不换门 |
| SD-MTSS / SpEx+ | 2022 | 无注册时自举 enrollment | **不训**；只借「命令音单人段当伪注册」 |
| USEF-TSE / PixIT | 2024 | 提取/混合 | 69 硬伤且 SATS 失败后再议 |

插入点：现有 G3 之后、输出之前。只覆盖「空输出硬伤」或「已接受 junk 且池内无更好句」。失败回退当前 challenger / 在线 postprocess。禁止无身份对齐就填 SATS 全文。

---

## 5. 固定规则（看结果之前写死）

在线只读：`id`、唤醒音频、唤醒文本、待识别音频。热词只用 `configs/domain_entities.yaml` 一类领域实体，**不用** `commands_from_dev.txt`、不用参考文本。

| 项 | 冻结值 |
| --- | --- |
| G3 阈值 | 0.45 |
| Raw challenger 领域门 | 0.55 |
| SATS 覆盖门（预注册） | 对齐段非空 **且** 领域分 ≥0.55 **且** 不是 junk（拉丁比≥0.5 / 循环 / 归一化长度≥18 / 领域分&lt;0.35） |
| 空输出 | 不对齐就不填；不对负样本「有人说话」就放行 |
| 单条失败 | 回退当前输出；全局不可用回退 V5 clean |
| 权重目录 | `D:/XH-202615_external_models`，不写入 `D:/XH-202615_submission_models_r2g3` |
| 新代码 | `tools/`；本轮**不改** `src/infer.py`、`run_final.ps1`、`r2g4_runtime.py` |
| 产物 | 只追加；不覆盖 `r2g3_raw_fr_challenger_*` 与已上传 JSON |

---

## 6. 分步（每步都能停）

输出根（新建、不覆盖）：  
`D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_sats_smoke_20260828/`

### 步 0（CPU，当天）

从 challenger 预测 + `A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl` + `evaluation_rows.csv` 写出：

- `hard_reject_69.ids`：正样本空输出且轨池无字。
- `pool_miss_207.ids`：正样本非空仍错，且 track/full 簇 CER 都不低于当前句。
- `neg_holdout_for_fa.jsonl`：当前仍正确拒绝的负样本里，原分最高的 40 条（盯误放，不是调阈值）。

清单 `row_id` 来自 R2 评估表。计划本身不算成绩。

### 步 1（GPU 烟测，MOSS，≤200 条）

集合 = 硬伤 69 ∪ pool-miss 截断后合计 ≤200。另加步 0 的 40 条负样本只算 FA，不算 CER。

1. 隔离环境拉取 `OpenMOSS-Team/MOSS-Transcribe-Diarize`，离线、`HF_HUB_OFFLINE=1`。
2. 对**命令混音**推理，得到带 `[Sxx]` 的段。
3. 每段短音频用现成 CAM++ 对冻结唤醒原型打分，取最高段文本。
4. 过第 5 节覆盖门才替换当前 hyp；否则保持 challenger。

对照只对这 ≤200+40 条算错字差和新增非空负样本。**不要**把子集 CER 写成全 A。

### 步 2（GPU 烟测，NVIDIA，20 条）

10 正（从硬伤与 pool-miss 各抽）+ 10 负（从仍拒对的负样本抽）。跑 Multitalker + 如需则 Sortformer。乱码、英文幻觉、空输出、或负样本无门控就非空 → **停 NVIDIA**，不进文本池。

### 步 3（仅步 1 过门）

`tools/` 里写 SATS replay，叠在 challenger 上，新目录封存预测，**一次**全 A 标签 join。不覆盖历史 receipt。RR 必须 ≥0.90。

### 步 4（仅步 3 全 A 过门且用户明确要求）

再考虑是否把 SATS 灰区迁入提交包：新 `iteration_id`，失败回退现 postprocess。本轮**不**为 Q 对齐 0.85 而迁 W2。迁之前必须真实 batch=1 资源烟测。正式默认仍是 V5，直到用户改入口。

---

## 7. 做成 / 停

**步 1 做成（同时满足）：**

- 正样本子集错字净减少，且可用覆盖（非空 + 领域≥0.55）不少于 **15** 条。
- 40 条盯梢负样本新增误接受 = 0；若子集外推「全 A 再 +3 以上」则不算做成。
- batch=1 单条不高于现 FireRed 轨推理约 3 倍，或虽慢但错字下降足够（记录 RTF，不当效率成绩）。

**步 1 停（任一）：**

- 外推会把全 A 误接受打到 ≥48。
- 118 误拒里可用覆盖不足 15，且 207 里也几乎不降 CER。
- 必须联网或无法封存 `trust_remote_code` 权重。
- 不对齐身份就只能出混在一起的全文。

**步 2 停：** 20 条中文不可用（见上）。不影响步 1 独立结论。

**明确不做：** 全 A MOSS；降 G3；W2 进 runtime；MossFormer 1.2s 全分离；重训 SD-MTSS；改 `v5_post_block`；把本计划或烟测子集写成 B 成绩。

---

## 8. 缺口与下一刀之外

| 已有 | 缺口 |
| --- | --- |
| 缓存 0.85 已封存、已上传 | 在线全 A 未跑；本轮接受略低 |
| Raw challenger 36 句 / 144 字 | 207 条需要新文本源 |
| 1.2s raw 唤醒 enrollment STOP | 命令侧自举尚未跑 |
| 提交包可迭代 postprocess | SATS 权重不在镜像里 |

步 1 STOP 之后：再评估「命令音单人段自举 + 原 MossFormer」只打 39 条 carrier=0，仍不改 G3。不要回头拧缓存选句。
