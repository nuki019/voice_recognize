# XH-202615 排行榜分数优化实施计划

更新时间：2026-08-08

对应仓库 Commit：`93d4ba2ea5705aea560cdd8bc30b9c468b08f026`

适用范围：Dataset A 开发与临时榜优化、隐藏 Dataset B 泛化准备、最终 GPU 推理脚本封板。

本文档基于最新排行榜、官方 CER 评估脚本、当前 V14/V5 输出以及目标说话人神经网络文献重新制定。论文证据、开源状态和适用性详见 `docs/neural_target_speaker_asr_literature_review_2026-08-08.md`。当前默认模型、阈值和 `run_final.ps1` 暂不修改，任何候选必须通过本文门禁后才能晋级。

## 1. 执行结论

当前应停止继续堆叠拒识硬规则，也不再把第二个 utterance-level 声纹模型当作主突破口。V4.1 已证明 ERes2NetV2 灰区融合只有 `-0.001051` CER 改善且 bootstrap `p=0.155`，不足以支撑继续投入。后续主线调整为：

```text
P0 纠正提交产物与官方指标口径
V24 冻结 competition-clean 评估基线
V25a 强中文 ASR shadow ceiling test
V25b 外部数据训练的 Wake-Conditioned Personal VAD
V26a pVAD + 强 ASR 的 utility-aware rescue-only 链路
V26b 仅对高重叠/低 SNR 灰区执行个性化 PSE/TSE
V27 冻结强 ASR + soft-pVAD 条件 adapter，并行保留已接受样本双 ASR 纠错
V28 batch=1 效率优化、许可核查、离线封板与回退包
```

优先级依据：最新榜单第一名与我们的 RR 均为 `0.9304`，主要差距全部来自 CER。`312` 条误拒正样本贡献 `54.9%` 的 CER 错误，而第二声纹、声学后置融合和通用增强均未形成显著收益。Personal VAD 能用已存在的 wake enrollment 在帧级区分目标、非目标和非语音，计算量可远低于第二个完整声纹模型，因此是当前最高 ROI 的神经模块；强中文 ASR 与其并行推进，避免“能救回但仍识别错误”。

优先级定义：

| 级别 | 阶段 | 含义 |
| --- | --- | --- |
| Must-have | P0、V24、V25a、V25b、V26a、V28 | 不完成就无法科学判断神经方案是否有效，也无法形成可提交闭环 |
| Should-have | V26b、V27 的 parameter-efficient adapter、已接受样本双 ASR 纠错 | 提升 CER 上限，但必须建立在 V26a 已通过的条件上 |
| Nice-to-have | USEF-TSE teacher、CONF-TSASR、TS-HuBERT、生成式 TSE | 预研留底，不得阻塞主提交版本 |

## 2. 排行榜与计分口径

### 2.1 最新榜单关键点

| 位置 | CER | RR | Overall | 对当前方案的含义 |
| --- | ---: | ---: | ---: | --- |
| 第 1 名 | `0.2007` | `0.9304` | `0.8648` | 与我们 RR 相同，差距完全由 CER 造成 |
| 第 2 名 | `0.2519` | `0.9515` | `0.8498` | 证明 CER/RR 可以同时较高，不是必然二选一 |
| 当前榜单旧结果 | `0.4618` | `0.9304` | `0.7343` | 已确认上传位置/文件有误，不能作为当前代码真实指标 |
| 当前 V14 本地正确结果 | `0.394029` | `0.930380` | `0.768176` | 后续实验的 A-local reference |

Dataset A 榜单公式由现有数值可确认：

```text
Overall_A = 0.5 * (1 - CER) + 0.5 * RR
```

最终比赛仍应按 FAQ 区分质量与效率：CER 40%、RR 40%、推理时间 10%、内存 10%。A 榜 Overall 只用于开发排序，不能代替 B 集和脚本核查。

### 2.2 同 RR 下的 CER 目标

以 RR 固定为 `0.9304` 估算：

| 目标 Overall | 所需 CER | 参考位置 |
| ---: | ---: | --- |
| `0.7682` | `0.3940` | 当前正确提交，约第 6 |
| `0.7792` | `<0.3720` | 竞争当前第 5 |
| `0.8258` | `<0.2788` | 竞争当前第 4 |
| `0.8406` | `<0.2492` | 竞争当前第 3 |
| `0.8498` | `<0.2308` | 竞争当前第 2 |
| `0.8648` | `<0.2008` | 竞争当前第 1 |

第一阶段必须先把 CER 从 `0.3940` 降到 `0.37` 以下；中期目标为 `0.28`；冲击第一梯队要求接近 `0.23`。

## 3. 当前 CER 错误分解

官方 CER 脚本对当前 V14 提交结果的计算为：

```text
positive rows = 1364
total errors = 3748
total reference chars = 9512
CER = 3748 / 9512 = 0.394028595
```

进一步分解：

| 子集 | 行数 | 错误字符 | 参考字符 | CER | 占总错误 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 被拒正样本 | `312` | `2057` | `2057` | `1.0000` | `54.9%` |
| 已接受正样本 | `1052` | `1691` | `7455` | `0.2268` | `45.1%` |
| 全部正样本 | `1364` | `3748` | `9512` | `0.3940` | `100%` |

对 312 条误拒正样本直接使用当前 SenseVoice 输出：

```text
困难误拒集 ASR CER = 1366 / 2057 = 0.6641
V14 accepted + 全量误拒 ASR oracle CER = (1691 + 1366) / 9512 = 0.3214
```

由此得到三个工程判断：

1. 单独放宽拒识阈值不够。被拒样本本身就是 ASR 困难样本，直接放行仍有 `0.6641` CER，并会伤害 RR。
2. 单独替换 ASR也不够。必须先证明强 ASR 能显著改善困难误拒集，再用更强目标说话人证据选择性救援。
3. V5 post-block 不是主要瓶颈。17 条被 post-block 的正样本恢复原始 ASR 最多减少 59 个错误字符，CER 收益上限约 `0.0062`，但可能明显降低 RR。

## 4. 总体优化原则

### 4.1 决策原则

- 当前已接受样本默认保持接受，避免无必要地破坏 RR/CER。
- 新模块优先采用 `rescue-only`，只处理当前被拒识的灰区样本。
- 强 ASR、Personal VAD、PSE/TSE 和 ASR adapter 先运行 shadow，不直接改变提交输出。
- 所有 CER 使用官方脚本计算，正样本和负样本必须分开统计。
- A 榜结果、competition-clean 结果和 external stress 结果分别报告，不混用指标。

### 4.2 数据边界

- 推理特征不得包含 `pos/neg` 路径、split、ID、label 或人工修正文本。
- 不再扩展 `configs/commands_from_dev.txt` 作为最终 B 默认依赖。
- 外部数据与预训练模型允许使用，但所有神经网络权重、归一化统计和数据增强参数均不得使用 Dataset A 音频或标签训练。
- A 集只用于评估、分桶和冻结 holdout。A-dev 最多从预先声明的三个 operating points 中选择一个，或校准一个标量阈值；不得在 A 上更新 backbone、adapter、Personal VAD 或 TSE 参数。
- enrollment crop、SNR/SIR、overlap 和噪声增强范围必须先由外部数据及比赛输入协议预声明。A 的无标签时长/格式统计只允许做覆盖检查，不得反向修改增强桶、normalizer 或网络结构。
- A-dev/A-holdout 必须按 wake 音频哈希、speaker embedding cluster、命令音频来源和唤醒词分组，防止近重复 enrollment 跨折。
- 人工试听用于失败归因和标签质量确认，不直接生成针对 A ID 的规则。

### 4.3 官方计分下的神经救援成本

当前 A 集一条新增负样本误接受造成的 RR 损失为 `1/474`，在 CER/RR 等权时等价于：

```text
9512 / 474 = 20.07 个 CER 错误字符
```

误拒正样本平均参考长度为 `2057/312=6.59` 字符。若救援 ASR 的困难集 CER 为 `r`，每条被救援样本平均挽回 `6.59*(1-r)` 个错误字符。按当前 corpus CER，抵消一条新增 false accept 所需的平均救援行数为：

```text
N_rescued_per_FA
    = (9512 / 474) / ((2057 / 312) * (1-r))
```

| 救援 ASR CER | 抵消 1 条 false accept 所需平均救援行数 |
| ---: | ---: |
| `0.66` | `8.95` |
| `0.50` | `6.09` |
| `0.40` | `5.07` |

因此不再把 `5:1` 当作固定训练真值。所有 rescue 模型先输出校准概率，再同时报告 `5/8/10` 三个成本点和完整 Pareto。只有强 ASR 将困难集 CER 降到约 `0.39~0.40` 时，`5:1` 才接近当前 A-local corpus CER 的等效成本。

## 5. P0：提交产物与官方指标核验

### 目标

确保排行榜使用的确实是当前 V14 结果，先拿到不改模型即可获得的真实分数。

### 操作

1. 核对上传文件 SHA256：

```text
B93713C95F2CE86FE8295FB0A0A8CCEE584A2F2F6F33FC2A503F5A0C3CB700C9
```

2. 上传前使用官方 CER 脚本重新计算：

```text
CER = 0.394029
RR = 0.930380
Overall_A = 0.768176
```

3. 核对 `1838` 条输入 ID、唯一性、`neg_new.jsonl` 和 JSON schema。
4. 保存云盘文件名、上传时间、文件大小和 SHA256。

### 门禁

只有排行榜刷新为约 `0.3940 / 0.9304 / 0.7682`，或主办方明确说明不同口径后，才把排行榜作为后续决策证据。

## 6. V24：冻结评估基线与困难样本清单

### 目标

建立后续所有模型共享的固定输入，防止不同版本使用不同样本或计算口径。

### 固定分桶

```text
hard_rejected_pos_312       当前被拒的 312 条正样本
accepted_pos_1052           当前已接受的 1052 条正样本
false_accept_neg_33         当前误接受的 33 条负样本
correct_reject_neg_441      当前正确拒识的 441 条负样本
post_block_pos_17           被 V5 post-block 的正样本
common_model_failures       多模型共同失败样本
listen_priority_top50       优先人工试听样本
```

每份 manifest 记录行数、随机种子、构造规则和 SHA256。A-dev/A-holdout 必须按唤醒音频、说话人来源、命令音频来源和唤醒词分组，禁止简单随机行切分。

### 门禁

- 官方 CER 脚本与现有 V14 指标完全复现。
- 所有候选使用同一 manifest 和同一 official scorer。
- A-holdout 首次评估后冻结，不允许继续针对其调参。

## 7. V25a：强中文 ASR Shadow Ceiling Test

### 目标

在不改变任何拒识决策的前提下，判断强 ASR 对困难误拒样本和已接受样本的真实上限。

### 候选矩阵

| 候选 | 角色 | 首轮范围 |
| --- | --- | --- |
| SenseVoiceSmall | 当前基线 | 全部固定分桶 |
| Paraformer-large | 中文效率优先候选 | 312 误拒 + 1052 已接受 |
| 本地可部署强中文 ASR | 主候选 | 同上 |
| MiMo-V2.5-ASR | 强 teacher/shadow | 先跑困难子集，不全量接入 |
| Whisper large-v3/turbo | 跨架构对照 | 困难子集及代表性控制组 |

所有候选关闭 A 标签词典，输出未经人工修正的 raw ASR 文本。

MiMo-V2.5-ASR 属于工程候选而非本文核心论文证据。只有官方模型卡、离线 checkpoint、许可证、输入输出协议和 batch=1 资源均核验通过后才进入实测；任何在线 API 结果不得作为可提交证据。

### 输出指标

- `hard_rejected_pos_312` CER、错误字符和 exact-match 数量。
- `accepted_pos_1052` CER。
- 相对 SenseVoice 的逐条 `delta_errors`。
- 两 ASR 一致率、冲突率和冲突样本清单。
- batch=1 冷启动、暖启动、P50/P95 延迟、RTF、CUDA peak、RSS。
- 按 SNR、时长、重叠、speaker score、segment score 分桶。

### Go/No-Go

强 ASR 进入 V26a 原音频救援至少满足：

```text
hard_rejected_pos CER <= 0.50，理想 <= 0.40
困难集错误字符相对 SenseVoice 下降 >= 25%
paired cluster bootstrap p-value < 0.05
估算全量触发率 <= 20%，硬上限 30%
```

`accepted_pos CER<=0.20` 只作为进入 V27b 双 ASR 纠错的资格，不阻塞 V26a，因为 V26a 不改变当前已接受样本。

若全体困难误拒集 CER 未达到 `0.50`，允许一次预声明的联合替代门禁：在 V25b external-frozen strict point 选中的子集上，强 ASR CER `<=0.40`、误拒正样本覆盖率 `>=20%`，并在扣除 `20.07 * 新增 false accepts` 后净减少 `>=210` 个错误字符。该 selector 不得根据 A 标签重新设计。若所有强 ASR 在困难集仍高于 `0.55` 且联合替代门禁也失败，则停止原音频直接救援，优先做条件 PSE/TSE upper-bound。

## 8. V25b：Wake-Conditioned Personal VAD

### 目标

训练一个外部数据驱动的轻量帧级网络，输出 `target-speaker / non-target-speaker / non-speech` 后验，弥补 CAM++ 全局与滑窗分数对短时目标语音、重叠语音和低 SNR 的漏检。V25b 只运行 shadow，不改变任何提交输出。

### 为什么替换“双声纹主线”

- V4.1 已完整验证 ERes2NetV2，平均增加 `51.67ms/trigger`，CER 改善不显著。
- Personal VAD 文献给出 `0.13M` 参数原型和约 `1MB` 的 8-bit Conformer 版本，能直接给出帧级目标活动。
- 现有 CAM++ wake embedding 已在主链路计算，Personal VAD 可以复用，避免再加载完整 speaker encoder。

ERes2NetV2、segment statistics、F0/HNR 和音频质量保留为审计特征或 challenger 输入，不再作为独立主模型。

### 输入与网络

```text
frozen CAM++ wake embedding
command 80-dim log-Mel frames
wake effective duration / embedding norm / quality flag
    -> FiLM-conditioned causal Conformer or depthwise TCN
    -> frame posterior: target / non-target / non-speech
    -> utterance target-present probability
```

硬约束：

- 网络参数 `<=1.5M`，首选 `<=0.5M`。
- 2 到 4 层、`d_model<=64`，有限左上下文、无右上下文。
- 不重复运行 CAM++；log-Mel 优先复用现有前端缓存。
- 若 embedding、音频特征或网络输出异常，标记 unavailable 并回退 baseline。

### 外部训练数据

神经权重只使用可核验许可的外部 speaker-disjoint 数据。动态合成必须覆盖：

```text
target only
non-target only
noise only
target + non-target
target + noise
target + non-target + noise
overlap 0%~100%
SNR/SIR -5dB~20dB
same-gender and embedding-near hard negatives
short/noisy/reverberant enrollment
```

每个样本由同说话人的不同语句组成 wake enrollment 和 target command，防止内容泄漏。外部数据 train/dev/test 按 speaker 严格隔离。Dataset A 不进入训练集、伪标签集、hard-negative mining 或归一化统计。

### 损失与过拟合控制

第一候选采用 weighted pairwise frame loss：目标与其他两类的混淆权重为 `1`，`non-target` 与 `non-speech` 的混淆权重初始为 `0.1`；另加 utterance target-present、temporal smoothness 和 enrollment consistency 辅助损失。

```text
train/validation loss gap > 0.1
    -> 立即早停
    -> 增强 L2/dropout
    -> 缩小网络，不允许继续堆层
```

至少训练两个随机种子；若外部 holdout 方向不一致，则 No-Go，不进入 A 集 replay。

### Shadow 输出

```text
pvad_target_mean / max / p95
pvad_target_active_ratio
pvad_longest_target_run_ms
pvad_target_present_prob
pvad_non_target_ratio
pvad_entropy
pvad_status / latency_ms
```

输出按 baseline accept/reject、speaker score、SNR、overlap stress、wake 时长和多模型共错桶统计。所有错误样本继续生成拒识列表、共错列表和试听优先级，不把试听结论写回特征。

### V25b Go/No-Go

外部 speaker-disjoint holdout：

```text
target-present AUROC >= 0.95
FPR <= 1% 时整体 recall >= 70%
SIR <= 0dB 时 recall >= 50%
target-only 桶无显著过抑制
两随机种子方向一致
```

冻结 A-holdout 的 baseline-reject 子集：

```text
候选 precision >= 0.90
误拒正样本覆盖率 >= 0.15，目标 >= 0.20
相对 CAM++/segment 分数有增量信息
```

性能：

```text
增量平均 <= 5ms/sample
P95 <= 10ms/sample
全量 batch=1 duration 增幅 <= 3%
CUDA/RSS 增量 <= 200MB
```

V25b 不满足任一硬门禁时停止在线集成，保留特征与论文复现实验，不修改 `v5_post_block`。

## 9. V26：Personal VAD 驱动的分级救援

### 9.1 V26a：原音频强 ASR Rescue-Only

V26a 是第一个允许改变提交输出的神经候选。它不先做波形增强，而是用 V25b 确认目标说话人在场，再使用 V25a 胜出的强 ASR 对原始 command audio 转写。

```text
baseline accept
    -> 保持当前输出

baseline reject
AND pVAD target-present >= tau_p
AND target-active duration >= tau_d
AND longest target run >= tau_c
AND strong-ASR confidence/stability >= tau_a
AND no-target hallucination guard passes
    -> 使用 strong ASR(raw command audio)

otherwise
    -> 保持拒识
```

阈值策略：

- 在 external dev 预先冻结 `strict/balanced/recall` 三个 operating points。
- A-dev 最多选择其中一个，不允许连续搜索阈值。
- A-holdout 首次运行后冻结；若失败，不得针对 badcase 回调阈值再测同一 holdout。
- ERes2NetV2 一致性可作为 strict point 的附加条件，但不得成为必需依赖。

首个突破门槛由当前错误字符直接定义：

```text
当前 errors = 3748
CER < 0.372 所需 errors <= 3538
至少净减少 210 个正样本错误字符
```

V26a 晋级必须同时满足：

```text
Full A CER < 0.3720
净减少错误字符 >= 210
RR 优先保持 0.930380
硬底线 RR >= 440/474 = 0.928270（最多新增 1 条误接受）
Overall_A >= 0.7792
CER paired cluster bootstrap 1000 次，单侧 p < 0.05
```

若新增 `m` 条负样本误接受，必须额外挽回超过 `20.07*m` 个字符，并在 Pareto 图中单独标注；这只说明 A-local utility 为正，不自动证明 B 集可晋级。

性能门禁：

```text
在线救援触发率目标 <= 20%，硬上限 25%
Full A batch=1 duration 增幅目标 <= 5%，阶段硬上限 <= 10%
P95 单条不得超过 baseline 的 2 倍
CUDA peak / RSS / RTF 报告完整
```

处于 `+5%~+10%` 的候选只能标记为 quality challenger，必须在 V28 压回目标范围后才能成为最终 Primary。

### 9.2 V26b：高重叠/低 SNR 条件 PSE/TSE

只有 V26a 已通过且失败归因确认“目标存在，但原音频强 ASR 仍被干扰”时才启动 V26b。

候选顺序：

1. pVAD posterior 只做目标窗口定位，原音频 ASR shadow；不改波形。
2. 对高置信 non-target 帧做带上下文的 soft attenuation，禁止硬切除整段。
3. E3Net/VoiceFilter 类轻量 personalized enhancement，使用 frozen ASR feature/CTC loss 和 target-over-suppression loss。
4. USEF-TSE 只作离线 teacher/upper-bound；`CC BY-NC` 许可未确认前不得进入提交包或蒸馏数据生成。

通用 SepFormer 仍不合格：它只能输出无序声源，不能由 wake enrollment 指定目标。WeSep 可作为训练框架候选，但当前没有可假设为现成可用的 pretrained model，且许可必须先核验。

V26b 数据流：

```text
wake enrollment + command audio + pVAD soft posterior
    -> conditional PSE/TSE
    -> target preservation check
    -> ASR(original) + ASR(enhanced)
    -> label-free confidence/risk selector
    -> enhanced result or original fallback
```

V26b 晋级门禁：

```text
触发子集 CER 相对原音频下降 >= 15%
帮助字符数 >= 伤害字符数 * 3
Full A 在 V26a 基础上再减少 >= 100 个错误字符
easy/target-only 桶零退化
RR >= 0.928270
触发率目标 <= 10%，硬上限 15%
相对 V26a 的 batch=1 duration 增量 <= 3%
相对 baseline 的总 duration 增幅目标 <= 8%，硬上限 <= 10%
paired cluster bootstrap p < 0.05
```

SI-SDR、PESQ、DNSMOS 只作诊断。任何音质指标提升但 CER 退化的模型直接 No-Go。timeout、OOM、NaN、空波形、speaker-preservation 失败或模型不可用时逐条回退 `original audio + V26a`，不得使主进程退出。

## 10. V27：目标条件 ASR 与已接受样本纠错

### 10.1 V27a：Soft-pVAD-Conditioned ASR Adapter

目标是在 V25a 胜出的强中文 ASR 上冻结 backbone，只训练少量目标条件参数，使 ASR 在重叠语音中关注 wake speaker。该阶段参考 FiLM、Whisper prompt tuning 和 DiCoW/FDDT，但不直接照搬英文 Whisper 模型。

新增模块：

```text
CAM++ enrollment FiLM or rank-8 LoRA
pVAD soft posterior -> target/non-target/non-speech/overlap affine transform
CTC/no-target auxiliary head
```

训练边界：

- 仅使用带 speaker identity 和 target transcript 的外部中文语音合成 mixture。
- frozen backbone；A 集不参与 adapter、LoRA、prompt 或 CTC head 更新。
- 训练 mask 同时注入 pVAD 漏检、误检、延迟和边界抖动，禁止只用 oracle mask。
- 加入 target-only、target-absent 和新唤醒词条件，防止 adapter 只会重叠语音或记忆 enrollment 内容。

晋级门禁：

```text
external target-only CER 绝对退化 < 0.005
external mixture target CER 相对 frozen backbone 下降 >= 20%
hard_rejected_pos CER <= 0.45，目标 <= 0.40
在 V26a/V26b 之上再净减少 Full A 错误字符 >= 100
RR >= 0.928270
灰区触发率 <= 15%
全量 batch=1 duration 增幅 <= 10%
paired cluster bootstrap p < 0.05
```

若真实 pVAD posterior 下明显差于 oracle mask、出现空目标 hallucination，或 target-only 退化，则 V27a 降级为 research-only。

### 10.2 V27b：已接受样本双 ASR 分歧纠错

该路线与 V27a 并行，目标是将当前已接受样本 CER 从 `0.2268` 降到 `0.20` 以下：

- SenseVoice 与强 ASR 一致时保留快速结果。
- 两模型不一致时才进入重排序或强 ASR 替换。
- 使用 ASR token confidence、跨随机解码稳定性、声学质量、数字结构、通用语言合法性和外部领域词表判断。
- 数字、温度、风量、模式、设备实体规则必须来自公开词表或外部语料。
- 不使用 A 标签派生的完整命令词典，不允许 LLM 看到人工修正文本后再选答案。

V27b 门禁：

```text
accepted_pos CER <= 0.20
Full A CER 再下降 >= 0.010
RR 决策完全不变
候选文本替换的 harmed characters <= helped characters * 0.20
paired cluster bootstrap p < 0.05
```

V27a 与 V27b 必须分别通过消融，最后再验证组合效果；不得只报告组合最优点而隐藏单模块退化。

## 11. V28：效率优化与最终封板

质量候选固定后再进行：

- 模型常驻，避免灰区模型重复加载。
- batch=1 FP16/AMP 等价性验证。
- CAM++ enrollment embedding、log-Mel、pVAD posterior 和音频质量特征只计算一次。
- tiny pVAD 优先 ONNX/TensorRT 或 INT8 等价性验证；不得为低 FLOPs 模块引入高额 Python/GPU launch 开销。
- 强 ASR、PSE/TSE 和 adapter 分别设置超时熔断与触发率上限。
- CUDA OOM、模型缺失和异常输入回退到 SenseVoice + V5。
- 断网环境、本地权重、JSON schema 和 ID 透传复核。
- 生成 `third_party_model_manifest.md`，记录每个代码仓库、checkpoint、数据集的版本、SHA256 和 license；无许可或 `CC BY-NC` 未获确认的模型不得进入提交包。
- 在模拟 L20-46G、batch=1 下分别报告冷启动和暖启动，不用本机 batch-prefetch 数值替代官方效率口径。

晋级标准：

```text
CER/RR absolute drift < 0.002
最终 Primary 相对 baseline 的 Full A duration 增幅目标 <= 5%，硬上限 <= 10%
无单条崩溃、OOM 或空结果结构
batch=1 runtime report 完整
断网、模型缺失、pVAD/PSE/adapter 人工注入异常时 fallback 全部通过
最终包内所有第三方模型和数据衍生权重通过许可核查
```

最终包保留：

```text
Primary    最佳 competition-clean 质量候选
Fallback 1 clean V5/V14
Fallback 2 clean V4.2 balanced
Fallback 3 V2 safe
```

## 12. 统一科学验收标准

所有可改变提交输出的实验必须同时满足：

1. 使用官方 CER 脚本，仅在正样本上计算 CER。
2. 负样本单独计算 RR，非空输出即 false accept。
3. 输出 `Overall_A = 0.5*(1-CER)+0.5*RR`，同时保留最终比赛 40/40/20 口径说明。
4. CER 使用 paired cluster bootstrap 1000 次；重采样单位是冻结的 wake 音频哈希/speaker cluster，而不是假设每行独立。主张改善时单侧 `p<0.05`，同时报告 95% CI；普通逐行 bootstrap 只能作为敏感性分析。
5. RR 改善使用 exact McNemar `p<0.05`；RR 保持使用逐条一致或预声明非劣门槛，并报告 false-accept rate 的 Clopper-Pearson 95% CI。对重复 wake/speaker，再补充 cluster bootstrap 的 RR 差值区间。
6. 每阶段预注册一个 primary candidate、一个 primary metric 和至多三个 operating points。其余模型/分桶属于 secondary analysis；并行比较多个候选时使用 Holm 校正，不得从大量试验中只报告未校正的最小 p-value。
7. 报告总体、A-dev、A-holdout、external stress 和困难分桶结果。
8. 输出 CER/RR Pareto 前沿，同时标注 `CER = 1-RR` 的 Equal Error 参考线和 `RR-CER=constant` 的 A 榜等分效用线。由于 CER 按字符、RR 按负样本行统计，Equal Error 线只作诊断，不是 speaker-verification EER 或选阈值依据；另标注“一条新 false accept = 20.07 个 A 集 CER 字符”的 A-local 等效关系。
9. 记录 batch=1 总耗时、RTF、P95、CUDA peak、RSS 和触发率。
10. 新默认至少需要两个随机种子或两次独立复跑，避免 GPU 非确定性误判。
11. 神经权重、normalizer、adapter 和数据增强参数必须提供“未使用 Dataset A”的机器可审计清单；A 只允许选择预声明 operating point。
12. 所有比较同时给出 `helped/harmed characters`、新增/减少 false accept 数和拒识样本列表，不能只给平均 CER/RR。

## 13. 实验记录与产物

所有实验写入：

```text
outputs/score_optimization/experiment_matrix.csv
```

必填字段：

```text
experiment_id
timestamp
git_commit
git_dirty
official_scorer_sha256
input_manifest_sha256
model_name_and_revision
checkpoint_sha256
parameter_count / model_license
external_dataset_manifest_sha256 / external_dataset_license
random_seed
feature_set
training_loss / validation_loss / loss_gap
dataset_A_training_usage=false / audit_manifest_sha256
split_protocol_sha256 / resampling_unit
experiment_role=primary|secondary / preregistered
decision_thresholds
cost_ratio_operating_point
trigger_rate
CER / RR / Overall_A
helped_characters / harmed_characters
pvad_AUROC / recall_at_1pct_FPR
CER_CI95 / RR_CI95
bootstrap_p_value / mcnemar_p_value / holm_adjusted_p_value
duration / RTF / P95
CUDA_peak / RSS_peak
false_reject_ids
false_accept_ids
listen_candidate_ids
promotion_decision
```

每轮保留：

- 正样本误拒列表。
- 负样本误接受列表。
- 多模型共同错误列表。
- Top 50 人工试听清单。
- ASR 分歧和逐条 `delta_errors`。
- pVAD 帧级摘要、target-active 区间和错误 posterior 可视化。
- PSE/TSE 的 original/enhanced 双路文本、speaker preservation、TSOS 和逐条耗时。
- 外部数据 speaker split、增强范围、模型卡和第三方许可清单。
- 失败样本的音频路径只用于本地审计，不进入模型输入。

## 14. 明确停止投入的方向

- 不继续单独搜索 `text_len` 或 segment hard-block 阈值。
- 不以 RR=1 为目标。
- 不再把第二个 utterance-level 声纹编码器或 ERes2NetV2 融合作为主要突破路线；它们只保留为 strict operating point 的可选辅助证据。
- 不在 Dataset A 上训练深层 MLP、pVAD、PSE/TSE、ASR adapter、normalizer 或任何可学习融合层；A-dev 只允许从三个预声明 operating points 中选择一个，或校准一个标量阈值。
- 不全量启用 RNNoise、Wiener、SepFormer、PSE 或 TSE；增强只允许在 V26a 通过后，对已证明存在重叠/低 SNR 的小比例灰区触发。
- 不用 oracle speaker mask 训练后直接部署。训练必须注入 pVAD 漏检、误检、边界抖动和延迟，并用真实 pVAD posterior 完成验收。
- 不从零训练 CONF-TSASR、TS-HuBERT 等大规模 TS-ASR 作为近期提交依赖；仅保留为长期预研或 teacher 上限。
- 不先推进 V22e 跨样本 batching；官方性能主口径是 batch=1。
- 不使用 A 标签扩充最终词典、训练文本纠错器或记忆 A 音频。
- 不因 A 集万分位抖动替换默认配置。
- 不在没有困难子集 shadow 证据时直接接入大模型。

## 15. 风险与降级

| 风险 | 识别信号 | 降级策略 |
| --- | --- | --- |
| pVAD 只拟合 synthetic mixture 或 A 的边界 | external holdout 很好但 A-holdout/stress 方向不一致，两个随机种子结论相反 | pVAD 保持 shadow；扩大外部说话人、房间和噪声覆盖，禁止用 A badcase 做 hard-negative mining |
| pVAD 错误 mask 删除目标字 | target-only CER 上升、target-active 区间短于真实语音、增强后空文本增加 | 在线只传 soft posterior，不硬删除整段；保留原音频 ASR，target-preservation guard 失败即逐条回退 |
| 空目标或负样本上的强 ASR 幻觉 | RR 下降、无目标帧仍输出长文本、跨解码文本不稳定 | 强 ASR 仅在 pVAD、时长、连续帧和无目标防幻觉门禁同时通过时救援；否则维持拒识 |
| PSE/TSE 过抑制或引入失真 | 增强音质指标上升但 CER、speaker preservation 或 TSOS 退化 | 禁用增强结果并使用 `original audio + V26a`；原音频和增强音频必须双路保留到最终选择 |
| 短、噪声或错误 wake enrollment | embedding norm 异常、pVAD entropy 高、不同 crop 输出分歧大 | 标记 enrollment unreliable，关闭 pVAD/PSE 救援并回退当前 CAM++ + V5 |
| 外部数据域偏移 | 外部验证提升但真实 A 各噪声/重叠桶无增益 | 增加与 A 无关的公开噪声、房间响应和重叠合成；只允许预声明增强范围，不反向拟合 A 桶 |
| 外部数据或模型许可证不允许随提交分发 | license 缺失、条款冲突、checkpoint 来源不可追溯 | 不下载或不打包不明权重；`CC BY-NC` 未获书面确认时只作隔离研究，Primary 使用许可清晰的替代实现 |
| 强 ASR、PSE 或 adapter 超时/OOM | P95、CUDA peak、RSS 或错误率越界 | 降低触发率，启用已验证的 FP16/INT8、超时熔断；异常逐条回退 SenseVoice/V5，主进程不得退出 |
| 新唤醒词或未知 query | 新 enrollment/命令桶显著退化、词典命中下降 | 保持文本无关 enrollment 条件；只使用公开或外部通用词表，不使用 A 标签派生词典 |
| 多轮试验造成 A-holdout 选择偏差 | 同一 holdout 被重复查看，最优点只在 A 成立 | 首次运行即封存；失败候选不得回调后复测同一 holdout，所有尝试写入实验矩阵 |
| A 人工标签噪声 | 多模型共同错误且试听与标签冲突 | 标记争议样本并报告含/不含争议样本的敏感性分析，不围绕单条样本创建规则 |

统一降级顺序固定为：当前候选异常时，回退到已通过的最高级候选，再按 `V26a（若已通过） -> clean V5/V14 -> clean V4.2 balanced -> V2 safe` 逐级下降。降级不得改变输入 schema、ID 顺序或输出 JSON 结构。

## 16. 下一轮 `/goal` 指令

```text
/goal 执行 XH-202615 V25b Phase 0：完成 Wake-Conditioned Personal VAD 的外部数据、许可证和工程可行性 preflight，并冻结后续训练协议。先核验 Git 状态、当前 V14 A-local reference 与 competition-clean 输入边界。调研并固定至少一组许可清晰、speaker-disjoint 的外部中文/多语种说话人数据和噪声/RIR 数据，生成 train/dev/test speaker 隔离清单、SHA256、license 及 synthetic mixture 规范，覆盖 target-only、non-target-only、noise-only、0%~100% overlap、SNR/SIR -5dB~20dB、短/噪声 enrollment 和 embedding-near negatives；先根据外部数据和比赛输入协议预声明 enrollment crop 桶，再仅对 Dataset A 输入做不使用标签的时长、采样率、声道和异常率覆盖检查，禁止据此修改增强桶、normalizer、网络结构，禁止训练、伪标注或 hard-negative mining。冻结一个参数不超过 0.5M、硬上限 1.5M 的 causal FiLM-TCN/Conformer pVAD 设计、损失函数、两个随机种子、strict/balanced/recall 三个 operating points、shadow 输出字段、失败回退和本文 V25b Go/No-Go。只产出审计报告、数据/许可 manifest、实验配置与最小 shadow scaffold/测试清单，不训练 Dataset A、不改变任何默认推理输出、不改 run_final.ps1；最后明确是否具备进入 V25b 外部训练的条件，并同时给出 V25a 强中文 ASR shadow ceiling test 的并行启动依赖。
```

该 `/goal` 是最小安全起点。Phase 0 通过后，下一轮才训练 pVAD shadow；V25a 强 ASR ceiling test 可并行执行，但两条路线都通过各自门禁前不得进入 V26a。

## 17. 最终决策树

```text
P0：官方 scorer / JSON / ID / neg_new 核验
    |
    +-- 未复现 CER=0.394029、RR=0.930380 ?
    |      +-- 是 -> 停止模型比较，先纠正评估或提交产物
    |      +-- 否 -> 冻结 V24 manifests 与 A-holdout
    |
    +-- 并行执行 V25a 与 V25b
           |
           +-- V25a：全困难集门禁或 pVAD strict 子集联合替代门禁通过 ?
           |      +-- 否 -> 不做原音频直接救援；只允许 V26b/TSE upper-bound 研究
           |      +-- 是 -> 标记 strong-ASR-ready
           |
           +-- V25b：external gate、A-holdout precision/coverage、5ms 性能门禁均通过 ?
                  +-- 否 -> pVAD 保持 shadow，默认继续 V5/V14
                  +-- 是 -> 标记 pVAD-ready
                         |
                         +-- strong-ASR-ready 与 pVAD-ready 同时成立 ?
                                +-- 否 -> 不进入在线神经救援
                                +-- 是 -> V26a rescue-only
                                           |
                                           +-- CER<0.3720、RR>=0.928270、p<0.05、duration硬上限<=+10% ?
                                                  +-- 否 -> 保持 shadow，回退 V5/V14
                                                  +-- 是 -> 首个 Primary 质量候选
                                                             |
                                                             +-- 残差来自高重叠/低 SNR -> V26b 条件 PSE/TSE
                                                             +-- 残差来自目标条件建模 -> V27a soft-pVAD adapter
                                                             +-- 残差来自已接受文本 -> V27b 双 ASR 纠错
                                                                    |
                                                                    +-- 每个模块独立过门禁 -> 组合消融
                                                                    +-- 任一模块失败 -> 删除该模块
                                                                           |
                                                                           +-- V28 效率、许可、断网与 fallback 封板
                                                                                  +-- 全通过 -> 最终 Primary
                                                                                  +-- 任一失败 -> 上一级已通过候选
```

当前默认结论保持不变：在新候选通过完整门禁前，`v5_post_block + V12/V13/V14` 仍是 reference；强 ASR、Personal VAD、PSE/TSE 和 adapter 均不得直接替换提交路径。论文指标只能证明路线值得实验，不能替代本项目 A-holdout、external stress、统计显著性和 batch=1 性能证据。

## 18. 【AI 自检】

当前仍有以下不确定项，但均可由 V25b Phase 0 或 P0 核验，不应靠假设填补：

- 排行榜是否已读取正确上传文件仍需以刷新后的 `0.3940 / 0.9304 / 0.7682` 或主办方说明确认；本地 A 指标不能代替官方 B 结果。
- MiMo-V2.5-ASR、其他强中文 ASR 和外部 pVAD/TSE checkpoint 的离线可获得性、许可证及 L20 batch=1 实际性能尚未完成项目内实测。
- 可用于训练 pVAD 的外部数据组合、容量、下载预算和本地训练 GPU 预算尚未冻结。
- Dataset A/B 的真实重叠比例、噪声域、新唤醒词分布和 3%~5% 人工标签噪声无法由 A 榜精确外推，因此所有阈值必须保持少量、预声明且可回退。

需要人工确认的首要问题：最终提交包是否允许包含 `CC BY-NC` 权重或其蒸馏衍生物。未获得明确书面确认前，本文按“不允许”处理。
