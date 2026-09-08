# 唤醒选轨：拼音/声学匹配 + 双注册/灰区/命令再比（六路计划）

日期：2026-08-31  
性质：**计划**，本文件没有新的 CER/RR。落盘时没有新推理。  
正式脚本默认仍是 `run_final.ps1 -Profile v5_post_block`，不得静默替换。  
B 入口仍是 `submission/r2g4_track/`，当前 iteration `20260830_long_adj_reject`（G3=0.45，长邻窗加拒、灰区填空、轨 FireRed 优先、empty-U1；领域抢句关；W2 未进 runtime）。  
等你点头后再跑；本文件只规定顺序、冻结规则和停门。

---

## 1. 结论和下一步

覆盖度=0 的 317 条（全 A 17.2%）不是「排序选错稍差点的轨」，而是**汉字 CER 覆盖度给不出谁在说唤醒词**。现网公式是听写字符串对 `wake_text` 的字符重合；两边都是 0 时 `coverage_top1` 退化成比能量。这 317 条在打包长邻窗口径上 CER **0.337**、负样本误接受 **14/55**，约占剩余错字 36%、剩余误接受 41%。

实锤（缓存，不是成绩）：`a1_0085B108B403235644FFD55C`，`wake_text=hi colmo`，轨听写 `嗨科姆` 覆盖度 **0**，`let's go` 约 **0.14**。发音对的轨被判成 0，字符沾边的英文垃圾反而更高。

**本轮只动「用哪条唤醒轨当 enrollment」以及不确定时怎么跟命令轨配对。** 不换 MossFormer、不改 G3=0.45、不重开领域抢句/语义全拒、不从 A 挖品牌别名表、不训新网络（P2 只用已有 SenseVoice 前向）。

推荐执行顺序（每步都能停）：

```text
P1 拼音/音素覆盖度（CPU，打全部 enrollment 听写缓存）
  → 若能稳定翻盘选轨：P4/P5/P6 用新分做缓存重打分（仍 CPU）
  → 若拼音仍大量打平：P2 SenseVoice CTC 路径分（GPU，优先 317 条唤醒轨）
  → 仍不够再开 P3 热词重听写（GPU，最贵）
```

成功：全 A 缓存相对父预测少错字且误接受不破 47。失败：独立 STOP，B 包不动。

---

## 2. 口径（A 诊断，不是 B）

父预测（打包长邻窗，含 empty-U1，**无 W2**）：

| 项 | 数字 | 路径 |
| --- | ---: | --- |
| CER | 1901/9512 = **0.1999** | `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_long_adj_reject_20260830/` |
| RR | 440/474 = **0.9283**（FA **34**） | 同上 `empty_u1_long_adj_reject_predictions.jsonl` |
| Q | **0.8642** | `0.5*(1-CER)+0.5*RR` |
| 空拒 | 113 | 正样本清空 |
| 汉字 max_cov=0 | **317 / 17.2%** | R1 enrollment 听写 |

RR≥0.90 ⇒ 全库误接受 ≤47。现在 34，**最多再放 13 条**才破底线。本轮主目标是 cov=0 子集少错字、少误放；工程打平仍按每多 1 条误接受至少净少 **40** 个错字。

对照（不要当成新成绩）：裸 R2G3 `0.3116 / 0.9367`；08-28 活冻结含 W2 `0.2034 / 0.9072`。P1–P6 的数字必须单独写在本计划输出根，禁止覆盖上述目录。

输入只读：

- R1 enrollment 听写：`D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl`
- 中性清单唤醒词：同根 `dev/`、`holdout/` 的 `A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl`（字段 `wake_text`，官方输入，不是识别标签）
- 唤醒/命令轨 embedding 与配对：R1 银行 npz + R2 `A_DOMAIN_R2_GATE_FEATURES.jsonl` / association
- 父预测 jsonl：长邻窗目录

禁止：用 A 的识别文本、pos/neg、CER 去拟合拼音规则、热词表或 CTC 阈值。阈值只能用**事先写死**的规则或外部数据冻结后再一次性 A 诊断。

---

## 3. 文献对应（约 2023 起）

| 系统 | 年份 | 和本赛题 | 本轮用法 |
| --- | --- | --- | --- |
| 拼音/同音热词检测 | Interspeech 2024 | 汉字 CER 对不上中英混写唤醒词 | **P1**：G2P 后编辑距离，不换 ASR |
| Fun-ASR 音素编辑距离捞热词 | 2025 技术报告 | CTC 假说与词表在音素空间比 | P1 的距离定义；P3 若开热词后仍走拼音比 |
| PhonMatchNet | Interspeech 2023 | 用户自定义词、专名、易混音 | 思路：音频–音素，不直接用英文公开权重当中文 SOTA |
| AdaKWS / 均质音频–文本 KWS | ICASSP 2024 | 开放词表、文本注册 | 对照文献；本轮不训 |
| W-CTC 流式 OV-KWS | Interspeech 2025 | CTC 对齐后比音频–文本嵌入 | **P2** 用 SenseVoice CTC 路径分近似，不新训 |
| SenseVoice CTC forced align | FunAudioLLM 2024 | 已在提交镜像 | P2 前向；不改权重 |
| KWS-Whisper / OV-KWS prompt | 2023–2024 | 热词偏置仍可能写出「嗨科姆」 | **P3** 热词后必须再 P1，禁止回到汉字 CER |
| WeKws | ICASSP 2023 | 闭集关键词 | **不用**（唤醒词开放） |
| Enroll-on-Wakeup TSE | 2026 对照研究 | 短脏唤醒当注册 | **P4/P6**：不确定则双注册，命令侧再消歧；本轮不做全量 WeSep |
| WeSep / SpEx+ | 2024 / 2020 | 条件提取 | 本轮不换分离器；P4 做成后再考虑灰区触发 TSE |
| 现网 `retain_top2` | 仓库 R2 `coverage_040` | 分差 &lt;0.12 留两条 | **P4** 搬到拼音分上；`coverage_top1` 当前只留 1 条 |

插入点：MossFormer 两轨已经拆完、轨 ASR 已有听写之后、CAM++/ERes 配对之前。只替换「选哪条唤醒轨 / 留几条 / 命令跟哪对」。最终字符串规则（FireRed 优先、灰区填空、长邻窗加拒）第一轮**冻结**，避免和选轨效果缠在一起。

---

## 4. 固定规则（看 A 分数之前写死）

在线只读：`id`、唤醒音频、唤醒文本、待识别音频。不用 `commands_from_dev.txt`，不用参考命令文本。

### 4.1 拼音/音素串（P1，全六路共用，禁止看 A 再改）

对任意字符串 `s`（唤醒词或轨听写）：

1. `normalize_text`（与现网 CER 同一套）。
2. 按字符切：连续汉字一块、连续拉丁字母一块、其它丢掉。
3. 汉字块：`pypinyin` `Style.NORMAL`（**去调**），得到音节列表，如 `嗨科姆` → `hai ke mu`。
4. 拉丁块：小写后按空格分词；每个词用**公开英文 G2P**（优先 `g2p_en` / CMUdict；没有就用字母串当单音节，并在 receipt 写明降级）。得到 ARPAbet 后再用下面**写死**的粗映射收到与拼音可比的串（不是从 A 学的品牌表）：

| ARPAbet 族 | 映射 |
| --- | --- |
| IY, IH, IX | i |
| EH, AE, AH, AX, ER | e |
| AA, AO | a |
| UW, UH | u |
| OW | o |
| AY | ai |
| EY | ei |
| AW | ao |
| OY | oi |
| 辅音字母名 | 小写拉丁（K→k，L→l，M→m，…） |

5. 得到音节序列 `phones(s)`。空串覆盖度定义为 0。

**覆盖度（拼音）**

```text
cov_py(wake, hyp) = max(0, 1 - ED(phones(wake), phones(hyp)) / max(|wake|, |hyp|, 1))
```

`ED` 为音节级 Levenshtein（替换/插入/删除代价 1）。另报附录：最长公共子串长度 / `|phones(wake)|`（子串覆盖），主排序用 `cov_py`，子串只诊断。

**禁止：** 把 A 上出现的 `嗨科莫/嗨科姆/hi come on` 写成在线别名表。若拼音规则本身能对上，那是 G2P 的泛化；对不上就交给 P2，不要补 A 词表。

### 4.2 选轨（替换汉字 `wake_phrase_coverage`）

与现网 `coverage_top1` 相同的资格：`asr_status=ok`、听写非空、`active_seconds` ≥ 现网 `singleton_minimum_activity_seconds`。

排序键改为：`(-cov_py, -energy_mean, uid)`。  
**汉字覆盖度只作对照列，不再当排序键。**

### 4.3 不确定区（P4/P5，写死阈值）

令 `c0 ≥ c1` 为前两名 `cov_py`。

| 状态 | 条件 | 动作 |
| --- | --- | --- |
| 明确 | `c0 ≥ 0.35` 且 `c0 - c1 ≥ 0.12` | 只留第一名（与现网 top1 同形） |
| 双注册 | `c0 < 0.35` **或** `c0 - c1 < 0.12` | 留前两名（资格轨不足两条则全留） |
| 灰区加严 | 双注册 **且** `c0 < 0.15` | 命令门仍 0.45，但**关掉灰区填空**（`[0.42,0.45)` 保持空）；长邻窗加拒仍开 |

`0.35 / 0.12 / 0.15` 来自现网汉字门（0.20/0.40 档、retain_top2=0.12）和「拼音仍接近 0」的先验，**不是**扫 A 得到的。附录可报 0.25/0.08 灵敏度，不能反过来改主结论。

**禁止**在 `c0=c1=0` 时用能量单独决胜（这正是当前 317 条的问题）。能量只在双注册排序的第三键，用于「两条都留谁排前面」，两条都要进配对。

### 4.4 命令侧再比（P6）

现网：一条唤醒原型 × 所有命令轨，融合 `mean(CAM++, ERes)`，取最高命令轨，再过 0.45。

双注册时：对每个命令轨，对两条唤醒原型都打分，**该命令轨得分 = 两对里的 max**（与 R2 配方 `any_wake` + 每命令 best_pair 同形）。样本分仍是命令轨最高分。  
**禁止**无条件 `any_wake` 打全体无资格轨（历史 RR 差）；只对 4.3 留下的 1～2 条唤醒轨。

### 4.5 工程与停门

| 项 | 冻结值 |
| --- | --- |
| G3 | 0.45 不改 |
| 长邻窗加拒 | 仍 `mean<0.48 且 adj≥4` 清空 |
| 领域抢句 | 关 |
| 单条失败 | 回退父预测该条 |
| 代码 | 只加 `tools/` + 本计划输出根；**不改** `src/infer.py`、`run_final.ps1`、除非 P1 缓存胜出且你点头再改 runtime |
| 权重 | P2/P3 只用 `D:/XH-202615_submission_models_r2g3` 里 SenseVoice；热词若开只用官方 `wake_text` 一条，不用领域命令词冒充唤醒 |
| 环境 | `voice-recognize`；P1 可 CPU |

**做成（全 A 缓存，相对父预测）：**

- 误接受 ≤47，且相对父预测 **FA 不增超过 2**；
- 错字净减少 `Δ ≥ max(30, 40 × max(0, ΔFA))`；
- cov=0 子集（汉字定义的那 317 条）必须单独报：选轨翻盘条数、翻盘后 exact/FR/FA。

**STOP：** 全库 FA≥48；或 ΔFA≥3 且不够本；或 P1 在 317 条上「拼音仍全平局」≥80% 且 P2 未开就宣称做成。

---

## 5. 六路分别怎么做

输出根（新建、不覆盖）：  
`D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_phonetic_enroll_20260831/`

### P1 拼音/音素覆盖度（第一刀，CPU）

1. 对 1838 条每条唤醒轨算 `cov_py`，写出 `phonetic_coverage.jsonl`（row_id、wake_text、各轨 asr_text、汉字 cov、拼音 cov、是否翻盘）。
2. 诊断：汉字 max=0 的 317 条里，拼音能否分出高低；`hi colmo` vs `嗨科姆` 必须作为固定单元测试（期望拼音分明显高于 `let's go`）。
3. 若翻盘：用 R1 已存 CAM++/ERes，按新 carrier 重算命令配对分（**不跑分离、不跑 ASR**），再套现网 0.45 + 长邻窗 + 灰区填空，得到 `P1_top1_predictions.jsonl`。
4. 做成/STOP 见 4.5。拼音全平局 → 不宣称 P1 失败等于方向错，转入 P2。

### P2 SenseVoice CTC 声学匹配（P1 不够才开，GPU）

对每条**唤醒轨 wav**（不是混音）：把官方 `wake_text` 经 4.1 得到的汉字/拉丁混合串作为 CTC 目标（汉字保持汉字，拉丁保持拉丁，与 SenseVoice 词表对齐方式写进 receipt）。用已有 `ctc_forced_align` / CTC 前向得到路径对数似然，长度归一化：

```text
s_ctc = (sum log p*(t_k | x)) / max(T, 1)
```

选轨键改为 `(-s_ctc, -cov_py, -energy, uid)`。先 **317 条**（每条最多 3 轨），看与拼音、与汉字的一致率和听感抽 20 条。子集做成标准：317 里选轨与「人耳像唤醒词的轨」一致率先验不设数字（无标签）；**用配对命令分重打后的 Δ 错字 / ΔFA** 作为唯一门。子集不够本或 FA 爆 → STOP，不上全 A。子集够本再全 A 唤醒轨 CTC（仍不跑命令 ASR）。

不做：FireRed AED 当 CTC 分；不在 A 上扫似然阈值当分类器（只用于两条轨比大小）。

### P3 热词重听写（最后开，GPU）

仅当 P1+P2 仍大量平局。对唤醒轨用 SenseVoice **hotword=`wake_text`** 再解码一遍，然后**必须**走 4.1 拼音覆盖度，禁止用新听写的汉字 CER。范围先 317。FunASR 热词与 Whisper prompt 只开 SenseVoice 一条，避免双模型。STOP：相对 P2 无净收益，或负样本轨被热词「喊出唤醒词」导致选错人（盯梢 FA）。

### P4 双注册

在 P1（或 P2）分数上应用 4.3 双注册 + 4.4 max 配对。单独文件 `P4_dual_predictions.jsonl`。历史警告：`any_wake_mean` 抬 CER、砸 RR。本路只在不确定样本双留。相对 P1_top1：FA 升则必须满足 40 字/条。

### P5 灰区

在 P4 上对 `c0 < 0.15` 关灰区填空。单独 `P5_gray_predictions.jsonl`。预期：少误放、略增空拒。做成优先看 FA↓ 且正样本 exact 掉得起。

### P6 命令侧再比

P6 不是第三套声学，而是 4.4 的配对规则本身。消融必须拆开报：

| ID | 唤醒候选 | 命令配对 |
| --- | --- | --- |
| P1_top1 | 拼音第一名 | 现网：一唤醒 × 多命令 |
| P4 | 双注册 | max 过两条唤醒 |
| P6a | 拼音第一名 | 仍只跟第一名（对照：再比一次若不换原型则应与 P1 几乎相同） |
| P6b | 双注册 | 对每条命令取 max（与 P4 相同，作为确认） |

若 P6a 与 P1 不一致，说明实现把命令轨集合改了，判技术失败。P6 的独立价值只在「双候选之后的 max」，不要空跑一遍单候选叫再比。

---

## 6. 分步（每步都能停）

### 步 0（CPU，当天）

写 `PLAN_START_RECEIPT.json`：git commit、父预测 sha256、317 条 id 清单、`hi colmo` 单元的汉字/拼音分。安装 `pypinyin`（及可选 `g2p_en`）到 `voice-recognize`，记版本。本步不算成绩。

### 步 1（CPU，P1 普查 + 可选重打分）

`phonetic_coverage.jsonl` + 翻盘表。有翻盘则 `P1_top1` 全 A 缓存评估（封存预测后再 join 标签一次）。做成/STOP 见 4.5。

### 步 2（CPU，P4/P5/P6 消融）

仅当步 1 的新分能区分至少一部分样本。三套预测分文件，一次评估事务。主结论事先指定 **P4**（双注册 + max 配对）；P5 为拒识加严附录；P6a 为完整性对照。

### 步 3（GPU，P2）

步 1 显示 317 条里拼音仍平局过多（≥80% 分差 &lt;0.12）才开。先 317，再决定全 A。

### 步 4（GPU，P3）

步 3 仍平局才开。默认 STOP 倾向：热词贵、易把干扰轨听成唤醒词。

晋升：仅当某套全 A 缓存过 4.5，且你点头后，才把选轨键写进 `submission/r2g4_track` 的隔离 iteration（新 `iteration_id`），G3 与 V5 回退不变。在线全 A GPU 仍是另一次事务，本计划不声称 B。

---

## 7. 明确不做

- 不改 `v5_post_block` / `src/infer.py`
- 不从 A 挖掘唤醒别名、不把 `commands_from_dev.txt` 当拼音词典
- 不训 PhonMatchNet / AdaKWS，不下载视觉唇读
- 不重开 DiCoW / Qwen3-ASR / SATS / 领域抢句
- 不把能量决胜重新定义为「拼音失败时的主规则」
- 不把本文件或 smoke 写成 CER/RR 成绩

---

## 8. 你点头后我做的第一件事

步 0 + 步 1 的 `phonetic_coverage.jsonl` 和 `hi colmo` 单元测试，仍零 GPU。拼音能翻盘再做 P1 全 A 缓存重打分。
