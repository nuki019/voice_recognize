# V30 WakeTrack-ASR：唤醒音色锚定的多人识别计划

当前状态（2026-08-16）：P0 已完成并因 open-set FPR 门失败而科学 No-Go；保留相对选轨机制，转向 mixture 条件的 P0b 跟踪/no-target 头。P0b 外部容量门已通过并冻结 99 train / 60 dev / 60 evaluation；10,800 条混音配方已冻结，下一步只授权提取所引用音频、计算逐文件 SHA256/时长并物化混音。详见 `docs/v30_p0_trackability_result_and_pivot_2026-08-16.md` 与 `docs/v30_p0b_capacity_result_2026-08-16.md`。

## 1. 定位

V30 不继承 V5 的接受/拒识掩码，也不使用 FireRed 的在线输出。系统以官方提供的 `wake_audio + wake_text` 作为目标说话人 enrollment，在 `command_audio` 内部同时建模最多两名说话人的活动、连续音色轨迹和文字 token，最终只输出与唤醒人匹配的轨道；目标人缺席时输出空。

正式默认仍保持 `run_final.ps1 -Profile v5_post_block`。V30 在完成外部质量、拒识和 batch=1 效率门之前，只是隔离研究路线。

## 2. 为什么不继续“分离音频再识别”

V27b 已证明普通 MossFormer2 的双轨身份可选：正确 enrollment 选中目标轨 `32/32`。但它把 target-only 下游 CER 绝对恶化约 `0.1272`。因此 V30 不把普通波形分离器作为核心，也不重复“分离两路音频，再各跑一个完整 ASR”。

V30 的目标结构是共享声学编码器上的双轨表示：

```text
wake_audio ── speaker encoder ── target anchor e_target
                                      │
command_audio ── shared acoustic encoder
                    ├─ speaker attractor / activity head (K<=2)
                    ├─ track-0 token head
                    ├─ track-1 token head
                    └─ no-target/open-set head
                                      │
                         target anchor 与轨道关联
                                      │
                         目标轨文本或空输出
```

训练时允许 permutation-invariant assignment 或 serialized-output 辅助目标；推理时轨道身份由连续音色状态维持。这样可以避免通用波形分离伪影，并只加载一个共享声学主干。

## 3. 分阶段路线

### P0：音色轨迹可分性探针（现在执行）

复用 V27b 已冻结的 32 组外部双轨音频，但只把它们当作历史诊断 scaffold，不把 MossFormer2 晋升为候选。将每条轨道切成重叠窗口，用 CAM++ 对三种中性 enrollment 编号逐窗评分，再最后解封角色 key。

P0 回答四个问题：

1. 正确 enrollment 能否在多数窗口持续选择目标轨；
2. 干扰人 enrollment 能否持续选择另一轨；
3. 无关 enrollment 能否形成可校准的 open-set 拒绝区间；
4. 短窗音色分数是否足够稳定，值得训练联合 track head。

32 个 case 按固定编号分为 calibration `01-16` 与 evaluation `17-32`。该数据历史上已经解封，所以结果仍是 exploratory，不是确认性 test。

### P1：外部合成的 speaker-track 数据

在纯外部、speaker-disjoint、file-disjoint 数据上构造最多两说话人的单通道训练集：clean、顺序说话、部分重叠、完全重叠、目标缺席、wrong enrollment。保存每个源说话人的 activity mask、文本和来源哈希。

训练目标先只包含：

- 双轨 activity；
- 轨道 speaker embedding / attractor；
- 跨窗口 permutation consistency；
- target-present/no-target 分类。

P1 不训练文字解码，先证明音色跟踪可以在 mixture 本身上工作，而不是依赖 oracle 分离轨。

### P2：共享编码器的双轨 token 解码

冻结或部分冻结一个许可证明确的中文 ASR 声学主干，新增 K=2 的轻量 token/CTC 头。训练时用 speaker assignment 约束 token 归属；输出目标轨 token，不生成目标波形。

对照至少包括：

- 单路 mixture ASR；
- oracle target clean ASR 上限；
- 通用分离 + 单轨 ASR 历史 V27b；
- 无音色约束的双轨 token 模型；
- 完整 WakeTrack-ASR。

### P3：一次外部确认与生产化

在新来源的 speaker-disjoint evaluation 上冻结唯一模型，报告 target CER、target-absent/wrong-enrollment FPR、speaker attribution、轨道切换率和 batch=1 RTF/P50/P95/VRAM/RSS。通过后才允许一次 Dataset A shadow。

## 4. P0 后的继续条件

P0 只是机制探针。建议继续到 P1 需同时满足：

- evaluation 正确 enrollment 的整条选轨准确率 `>=0.90`；
- evaluation 干扰 enrollment 的反向选轨准确率 `>=0.90`；
- 正确/干扰 enrollment 的逐窗预期轨一致率中位数 `>=0.75`；
- random enrollment 的经验误接受率 `<=0.10`，并同时报告单侧 Clopper-Pearson 95% 上界；
- 无 NaN、空 embedding、行序错位或模型异常。

即使 P0 通过，也只授权 P1 数据与 track head 开发，不授权 Dataset A、提交替换或普通 MossFormer2 接入。

## 5. 最终科学门

V30 进入 A 前必须在新外部确认集满足：

- target-absent 与 wrong-enrollment FPR 的单侧 95% 上界 `<=0.01`；
- clean target recall `>=0.97`；
- complex target recall `>=0.90`；
- target identity accuracy `>=0.99`；
- target-only CER 不劣于同一声学主干的单说话人路径；
- 重叠条件 target CER 显著改善；
- batch=1 无 OOM/崩溃，异常逐条返回空或隔离 baseline，不产生错位 ID。

Dataset A 仍只允许一个外部冻结候选的一次 shadow；不得用于训练、阈值搜索、轨道数选择或模型选择循环。

## 6. 当前明确禁止

- 不把 V27b 的轨道身份成功写成 V30 模型成功；
- 不把普通 MossFormer2 重新包装为 V30 前端；
- 不读取 Dataset A 或人工试听标签训练 track head；
- 不使用 `commands_from_dev.txt`、目录类别或参考长度；
- 不从零训练完整大模型；优先冻结声学主干并训练轻量轨道头；
- 不在 P0/P1 阶段修改正式 `src/infer.py`、`run_final.ps1` 或 V5 配置。
