# XH-202615 R3 E1：WDDM 有效 OOM 执行附录

状态：`FROZEN_EXECUTION_ONLY_ADDENDUM`  
日期：2026-08-21  
适用阶段：E1 `I3_per_item_batched_equivalent`；不修改正式 V5，也不修改任何科学阈值。

## 1. 触发事实

在 64 条组成不变性子集上尝试 preferred batch 32 时，每条原始音频为 2.0 秒、32,000 samples，但官方 ClearVoice 短音频规则会先补齐到 56,000 samples，再送入模型。Windows 任务管理器显示：

- 专用 GPU 内存：11.6 / 12.0 GB；
- 共享 GPU 内存：5.8 / 15.9 GB；
- GPU 利用率：0%；
- CUDA 未抛出 `torch.cuda.OutOfMemoryError`，且没有生成任何 b32 输出。

该状态按 `WDDM_EFFECTIVE_OOM` 处理。判断依据不是“显存占用高”本身，而是专用显存接近耗尽后大量溢出到共享系统内存，同时计算停止。等待 CUDA 异常没有意义。

冻结证据为：

- `R3_E1_EFFECTIVE_OOM_BATCH32_RECOVERY_RECEIPT.json`；
- 截图 SHA256：`A8A2FCA7490AB5E060ECA81E661A0EC05E2EE52A6732D265304AA9257526AAFC`；
- 恢复前缓存：主输出 504，b1/b8/b16 各 64，b32/b48/b64 均为 0；
- 仅删除了死 PID 6672 留下的 `R3_E1_WRITER.lock`，没有删除或重算任何已完成输出。

## 2. 最小执行修复

保持用户要求的 preferred batch 32，但在 CUDA 张量分配前根据实际模型输入长度设置硬上限：

| 模型任务长度 | preferred batch | 实际最大 batch | 原因 |
|---:|---:|---:|---|
| 32,000 samples | 32 | 32 | 已完成主路径，未出现共享内存溢出 |
| 56,000 samples | 32/48/64 | 16 | batch 32 已出现 WDDM 有效 OOM；batch 16 已完整通过 64 条组成检查 |

运行日志和 receipt 必须同时记录 `requested_preferred_batch` 与 `effective_max_batch`。b32/b48/b64 仍表示预注册的调用偏好和组成实验分组，不得伪称真实执行了 32/48/64 张 56,000-sample 输入；其实际批量应明确记为 16。

若真实 CUDA OOM 仍发生，固定降档为 `32 -> 16 -> 8 -> 4 -> 2 -> 1`，并在同一任务长度剩余调用中保持已成功的较小批量，避免反复撞 OOM。

## 3. 不变项

- E1 的 512 条输入、I1 参考输出和 64 条组成子集不变；
- 逐样本归一化、补齐、分段、后标定、裁切和轨道置换对齐不变；
- waveform cosine、RMS、max-abs、CAM++ 与 ERes2NetV2 embedding 门不变；
- `abs(x) >= 0.999` 比例继续只审计，不能用于删轨；
- Dataset A 音频/标签访问仍为 0，external test 访问仍为 0；
- 官方效率仍只允许用质量通过后的真实 batch=1 测量。

对应机器可执行配置：`configs/multitrack_semantic_r3_e1_throughput_execution_amendment_v3.json`。
