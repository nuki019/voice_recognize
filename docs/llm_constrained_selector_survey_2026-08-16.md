# 面向复杂场景多 ASR 的本地 LLM 受约束选择器：精度增益与拒识安全之间的边界

日期：2026-08-16
项目：XH-202615 / `voice_recognize`
性质：模型与部署调研、硬件审计、待执行的 L20 基准协议；**不是 L20 实测结果，不改变 `v5_post_block` 正式默认路径。**

## 摘要

复杂场景下让多个 ASR 并行产生候选，再由 LLM 选择文本，只有在多个 ASR 的错误互补、且选择器被严格限制为“从既有候选中选一个”时才有成立空间。LLM 的语言先验无法看到原始声学证据；若允许它自由重写，则会把文本流畅性误当作声学正确性，并可能把本应拒识的负样本改为非空文本。已有研究表明 LLM 可用于 ASR 的重排序与纠错 [2]，中文 ASR 的 LLM 纠错也已有专门工作 [3][4]；但这些文献不能证明本赛题的目标说话人身份、RR 或 batch=1 效率。

本机实际审计为 RTX 5070 Ti Laptop（12,227 MiB 显存）、32 GB RAM、i9-13900HX；项目环境具有 `torch 2.11.0+cu128`、`transformers 5.10.2` 与 `accelerate`，没有 `bitsandbytes`、`llama_cpp` 或 `flash-attn`。因此，本机可先做 `Qwen3-4B` 的 BF16 功能/提示词预检；赛方预期 L20 46 GB 是 `Qwen3-8B` BF16 的首选正式基准目标。推荐的最终候选不是更大的模型，而是 **Qwen3-8B、关闭 thinking、贪心解码、仅返回候选编号**；`Qwen3-4B` 是本机开发候选，`Qwen3-14B` 仅在 8B 的外部留出集失败时作为有成本上限的消融项。当前没有可访问的 L20，因此没有任何模型下载、加载或延迟/显存实测。

## 1. 研究问题

- **RQ1：** 多 ASR 文本可否由本地 LLM 安全地选择，而不增加 target-absent 的误接受？
- **RQ2：** 在本机 12 GB 显存与赛方预期 L20 46 GB、batch=1 的约束下，哪一个开源、可离线、许可明确的 LLM 最适合作为首测？
- **RQ3：** 哪种评测顺序能区分“LLM 真的提升了选择”与“在 Dataset A 上事后挑到了更好规则”？

本调研的裁决角度是：**对短中文多假设选择，候选约束、声学证据和拒识隔离比把 LLM 做大更重要。**

## 2. 方法与证据边界

检索覆盖四个视角：LLM-ASR 重排序/纠错、中文纠错、无生成的候选共识、以及本地模型部署。纳入的公开资料均核验题名、作者与摘要或官方技术报告；本地结论来自当前工作区、`nvidia-smi` 和项目 Python 环境的只读审计。

不将以下内容当作证据：公开模型榜单、吞吐宣传、batch 大于 1 的结果、仅能联网的 API，以及尚未发生的 L20 测试。Qwen3 技术报告确认该家族提供 dense/MoE 模型、支持非思考模式，并以 Apache-2.0 公开 [1]；这满足候选来源的第一层条件，但仍需在下载时固定 revision、文件 SHA256 与离线加载 receipt。

## 3. 为什么不能把 LLM 直接当“最佳文本生成器”

LLM-ASR 文献给出正反两面。Yang 等将冻结 LLM 用于 N-best 重排序与纠错，并在两个域外任务上报告与领域 LM 重排序有竞争力的结果 [2]；Tang 等则把中文 ASR 的 pinyin regularization [3] 和长文本纠错 [4] 作为问题对象。它们共同支持“语言模型能利用候选间的文本规律”，但 [2] 的目标是文本后处理，[3][4] 也没有 target speaker、target-absent 拒识或本赛题效率验证。因此，它们不能支持让语言模型覆盖声纹/presence 判决。

本项目的冻结证据与这个边界一致：FireRed 原音频的正样本文本 CER 显著优于 V5，但直接输出会误接受几乎全部负样本；V32 的 TSE/presence 路线又没有稳定守住 RR。故安全结构必须是“先由可审计的 acoustic/presence 链路决定是否允许非空，再由 selector 在非空候选中选文本”。让 LLM 输出任意新句子，会破坏这个因果分工。

无 LLM 的字符级 MBR/ROVER 需要先作为基线：它只能在已有候选中最小化加权字符编辑风险，既无额外模型显存，也不会产生候选外文本。若 LLM 不能稳定超过这一基线，就没有部署价值。

## 4. 选择器接口与拒识隔离

### 4.1 唯一可接受的 V1 接口

```text
wake audio + command audio
  -> V5 presence / target-speaker safety gate
  -> 多个 ASR 产生候选及其在线可得证据
  -> MBR/ROVER baseline
  -> 仅在预注册灰区触发 LLM selector
  -> 解析候选编号；编号必须精确属于输入候选集合
  -> 否则回退 MBR/ROVER；最终输出候选原始字符串
```

输入只可包含：候选文本、候选 ASR 的置信度/平均 log-prob/时间戳是否完整、候选之间的编辑距离、音频时长、VAD/质量指标、目标说话人和 presence 分数、以及每个模型的异常状态。所有这些都是比赛推理期可得信息。

输入明确禁止出现：参考文本、参考长度、CER、`pos/neg`、split、源目录、人工试听结论、`commands_from_dev.txt` 派生词典、Dataset A 统计或 oracle winner。LLM 不读取音频本身时尤其不能承担 target-present 判定；V5 拒识支路不得被 LLM 单独改为非空。

### 4.2 输出守卫

提示词固定为“只返回 `{"choice": <candidate_id>}`；不得解释、不得修改或复述候选”。运行参数固定为非 thinking、`do_sample=false`、`temperature=0`、`max_new_tokens<=16`。程序不得采用 LLM 返回的自由文本：

1. JSON 解析失败、编号越界、输出包含多余字段、超时或 OOM：回退 MBR/ROVER；
2. 被选文本逐字节从输入候选复制，不接受模型重新生成的文本；
3. presence gate 未通过：跳过 LLM 并输出空；
4. 模型加载失败：整批原子回退正式 V5；单条失败：该条回退预注册的非 LLM 路径。

这使 LLM 的最大作用变成“选择”，而非“创造”。它也把 prompt injection 风险缩小为候选编号解析问题：转写文本必须置于不可执行的数据分隔符中，不能被当作指令跟随。

## 5. 模型候选与硬件匹配

下表的权重体积是按参数量的理论下界估计（BF16 为 2 byte/parameter），不是实测显存；真实峰值还会包含 KV cache、算子临时量、CUDA allocator 和与 ASR 共存的资源。Q4 估算也不是当前可用路径，因为本机未安装量化运行时。

| 候选 | 许可与能力依据 | BF16 权重下界 | 本机 12 GB | 预期 L20 46 GB | 本项目裁决 |
| --- | --- | ---: | --- | --- | --- |
| `Qwen3-4B` | Qwen3 官方技术报告：Apache-2.0、支持 non-thinking [1] | 约 7.5 GiB | 可先做 BF16 功能/提示词预检，但需独占 GPU | 轻松可跑 | **开发候选**；不是最终性能假设 |
| `Qwen3-8B` | 同上 | 约 14.9 GiB | 原生 BF16 不适合；Q4 需新增并验证量化栈 | 与 FireRed/V5 顺序或共存均有合理余量 | **首选正式候选** |
| `Qwen3-14B` | 同上 | 约 26.1 GiB | 不适合原生 BF16 | 可以加载，但时间/显存代价更高 | 仅在 8B 外部留出结果不足时作预注册消融 |
| `Qwen3-30B-A3B` | 同上；MoE 总参数仍决定权重驻留 | 约 55.9 GiB | 不可行 | BF16 超过 46 GB；Q4 另需量化验证 | 不进入首轮 |
| 任意云端闭源 LLM | 无可核验离线模型与运行栈 | 不适用 | 不适用 | 不适用 | 不可进入比赛推理 |

`Qwen3-8B` 胜出的理由不是宣称它“最强”，而是它在语言/结构化选择能力、清晰的 Apache-2.0 来源、L20 BF16 容量、以及仅生成极短 JSON 的延迟之间提供了最小的可检验折中。Qwen3 将 thinking 与 non-thinking 放进同一框架 [1]，本任务必须固定 non-thinking；否则推理链会把不需要的推理 token 记入 batch=1 时间成本。

本机当前环境的工程结论：`transformers 5.10.2` 和 `accelerate` 已存在，故 Qwen3-4B 的原生 BF16 preflight 不需要先换框架；`bitsandbytes=false`、`llama_cpp=false`、`flash_attn=false`，所以任何 Q4、GGUF 或 FlashAttention 加速都必须新建依赖锁定和离线 receipt，不能把它们当成已经可用。

## 6. L20 实测协议（尚未执行）

当前会话可见 GPU 是 RTX 5070 Ti Laptop，不是 L20；项目交接也确认尚未下载或运行任何 LLM。因此下列是待 L20 访问恢复后执行的预注册式基准，而非结果。

### 6.1 预检与固定项

1. 记录 L20 型号、驱动、CUDA、可用/总显存、CPU/RAM、Linux 版本、git commit 与工作区 diff 摘要；
2. 下载一次后固定 Qwen revision、tokenizer、权重、提示词、generation config 和每个文件 SHA256；断网重新加载；
3. 单写者、可中断状态文件、每阶段原子 receipt；不改 `src/infer.py`、`run_final.ps1` 或 `v5_post_block`；
4. 外部 speaker-disjoint、file-disjoint calibration 与 untouched test 先行；Dataset A 只在唯一冻结候选产生 raw seal 后做一次预注册 shadow。

### 6.2 三组必须对照

| 组别 | 决策 | 用途 |
| --- | --- | --- |
| B0 | V5 及其原有输出 | 正式安全基线 |
| B1 | 固定权重的 MBR/ROVER，只从候选中选 | 检验“多 ASR 是否真的互补” |
| B2 | Qwen3-4B selector（本机预检后） | 容量下界 |
| B3 | Qwen3-8B selector（L20） | 主候选；同一候选池、同一灰区、同一回退 |

不允许在看过 B2/B3 的 Dataset A 指标后新增模型、改 prompt、改灰区或改候选池。14B 只有在外部 test 上 B3 未过门且事先登记后才可加入。

### 6.3 质量与效率门

- **安全：** LLM 不可改变已冻结的 target-absent 决策；V5 已拒识且未通过独立 presence gate 的条目必须保持空。任何新误放须按至少 40.14 个净减少错误字符的保守交换线审计。
- **有效性：** 在外部 untouched test 上，相对 B1 的 CER/选择正确率使用至少 2000 次 paired speaker-cluster bootstrap；95% CI 方向一致且 `p<0.05`，再考虑 A shadow。
- **全链路效率：** L20、batch=1、冷启动与暖启动分开报告 total RTF、每条 P50/P95、峰值 VRAM、RSS、LLM 实际触发率与解析/回退率。`max_new_tokens<=16` 不是效率证明，必须实测。
- **泛化：** A 通过只表示开发候选成立；最终仍由 Dataset B 和官方脚本核查。

## 7. 对三项研究问题的回答

**RQ1：可以，但只有在文本选择被候选集合约束、且 presence/RR 在 LLM 之前已锁定时。** 自由纠错或让 LLM 决定是否输出，会把语言先验越权用于声学/身份决策。

**RQ2：选择 `Qwen3-8B` 作为 L20 首测，`Qwen3-4B` 作为本机预检。** 8B 原生 BF16 在 L20 上留有足够的工程空间，而 14B 和 30B-A3B 没有与本任务相称的已验证收益。当前本机没有量化栈，不能承诺 8B 在 12 GB 上可运行。

**RQ3：先证明 B1 的候选互补，再证明 B3 超过 B1，最后才做一次 A shadow 和 batch=1 L20 端到端审计。** 若 B1 已经不输 B3，则应保留无 LLM 的共识器；如果 LLM 无法在外部数据上显著超过 B1，它不应进入提交链路。

## 参考文献

[1] A. Yang et al., “Qwen3 Technical Report,” arXiv:2505.09388, 2025.

[2] C.-H. H. Yang, Y. Gu, Y.-C. Liu, et al., “Generative Speech Recognition Error Correction With Large Language Models and Task-Activating Prompting,” 2023 IEEE ASRU, 2023. DOI: 10.1109/ASRU57964.2023.10389673.

[3] Z. Tang, D. Wang, S. Huang, et al., “Pinyin Regularization in Error Correction for Chinese Speech Recognition with Large Language Models,” Interspeech 2024, 2024. DOI: 10.21437/Interspeech.2024-987.

[4] Z. Tang, D. Wang, S. Huang, et al., “Full-text Error Correction for Chinese Speech Recognition with Large Language Model,” ICASSP 2025, 2025. DOI: 10.1109/ICASSP49660.2025.10890161.

[5] Y. Leng, X. Tan, W. Liu, et al., “SoftCorrect: Error Correction with Soft Detection for Automatic Speech Recognition,” AAAI, 2023. DOI: 10.1609/aaai.v37i11.26531.
