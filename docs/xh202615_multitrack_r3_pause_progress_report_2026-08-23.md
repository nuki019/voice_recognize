# XH-202615 多轨声学语义 R3 暂停时进度汇报

日期：2026-08-23  
工作目录：`C:\Users\wfy\Desktop\voice_recognize`  
实验目录：`D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT`  
当前状态：**用户主动暂停；没有正在运行的 R3 推理、评估或 GPU 后台任务**  
正式回退：`run_final.ps1 -Profile v5_post_block`

## 1. 结论先行

- 按本报告定义的 10 个证据里程碑，当前完成 6 个，工程与证据准备约为 **60%**。这个百分比不是剩余耗时估计，也不是模型质量。
- 按最终目标衡量，新的完整 CER/RR 仍为 **0 组**；external test、Dataset A shadow 和正式 batch=1 效率都未运行。
- 已完成的上游计算量很大：7,200 个 external-dev case、10,800 个音频项、44,020 个分离窗口、88,040 条局部轨、两套 88,040 行声纹 embedding。
- 旧 G0 跨窗关联和旧 Wake FireRed ASR 虽然都有完整 receipt，但发现了一个上游表示错误：ClearVoice 把每条分离轨分别恢复到输入 RMS，弱泄漏轨被放大到与强轨几乎同响。旧 G0 和旧 Wake ASR 因此只能作为**故障证据**，不能进入主候选。
- 最小修复方案已经写成配置、代码和补充协议草稿，但还没有测试文件、compile、smoke、正式 trace 或 receipt，不能称为已验证实现。

## 2. 当前进度表

| 证据里程碑 | 状态 | 当前成果 |
|---|---|---|
| 1. R3 协议、外部数据划分和冻结边界 | 完成 | 正式 V5 受保护；external-dev/test 与 Dataset A 隔离 |
| 2. external-dev 中性输入物化 | 完成 | 7,200 case；7,200 wake + 3,600 command，共 10,800 个音频文件 |
| 3. 四字 CTC 短语投影 | 完成 | 600 case、1,200 个短语片段 |
| 4. I1 ClearVoice 分离与 raw 完整性封存 | 完成 | 10,800 项、44,020 窗、88,040 轨；batch=1；技术错误 0 |
| 5. 局部轨物化与双骨干声纹 | 完成 | CAM++、ERes2NetV2 各 88,040 行；研究 batch=32 |
| 6. 旧链故障定位与 raw-relative 修复预注册 | 完成到“问题和方案冻结” | 能量失真已用全量统计确认；修复代码仍是未验证草稿 |
| 7. raw-relative local/pair trace | 未开始 | 输出目录不存在；应为 88,040 local + 44,020 pair |
| 8. 清洗后重关联、Wake ASR/CTC、声学决策 | 未开始 | 旧 G0/Wake ASR 不可复用为主链；正式 acoustic decisions 只有 smoke/freeze |
| 9. external-dev role-key 评估与 untouched external test | 未开始 | role-key join=0；external test access=0 |
| 10. Dataset A shadow、完整 CER/RR、统计与 batch=1 效率 | 未开始 | Dataset A audio/label access=0；new CER/RR=false |

## 3. 已完成且可以继续复用的成果

### 3.1 external-dev 输入与投影

- external-dev 物化 receipt 状态：`FULL_7200_EXTERNAL_DEV_NEUTRAL_INPUTS_MATERIALIZED`。
- 条件共 12 类，每类 600 case。
- 中性清单 7,200 行，音频共 10,800 个。
- CTC 投影 receipt 状态：`FULL_EXTERNAL_DEV_CTC_PHRASE_PROJECTION_COMPLETE`。
- 投影得到 1,200 个四字短语片段，未发生 OOM。

### 3.2 I1 分离与局部特征

- I1 receipt 状态：`FULL_10800_I1_SEPARATION_COMPLETE`。
- 10,800 个音频项产生 44,020 个窗口、88,040 条轨。
- 官方文件接口使用 batch=1，耗时约 14,610.95 秒，技术错误 0。
- raw 完整性 receipt 状态：`I1_RAW_SEAL_COMPLETE_AND_AUDITED`；封存的 `raw_rms`、`postscaled_rms` 和波形字段完整。
- 局部轨物化状态：`FULL_88040_ROLE_BLIND_TRACKS_MATERIALIZED`；技术有效轨 88,040，技术无效轨 0。
- CAM++ 与 ERes2NetV2 embedding 各 88,040 行，均使用研究 batch=32 完成，无 OOM。它们可作为“通过后续 raw-relative 清洗后仍存活节点”的声纹特征复用，但不能证明全部 88,040 条轨都是真实说话人轨。

## 4. 已完成但只能作为故障证据的成果

### 4.1 旧 G0 跨窗关联

- 状态：`FULL_ROLE_BLIND_ACOUSTIC_GATE_TRACE_COMPLETE`。
- 10,800 个音频项、88,040 条局部轨被关联为 25,042 条全局轨。
- 碎轨明显：7,200 个 wake 中 1,667 个产生超过 2 条全局轨；3,600 个 command 中 1,098 个超过 2 条。
- 25,042 条全局轨中有 2,813 条 singleton。旧实现会把 singleton 与自身质心的余弦当作稳定度，因此它们天然得到 1.0；这个稳定度没有统计意义。

### 4.2 旧 Wake FireRed ASR

- 状态：`FULL_ROLE_BLIND_WAKE_ASR_COMPLETE`。
- 对旧 G0 的 16,151 条 wake 全局轨完成解码；技术错误 0。
- 空输出 3,865 条，空率约 23.93%。
- 主要使用 batch=12，耗时约 4,910.75 秒。
- 因输入全局轨来自受能量失真影响的旧 G0，这批 ASR 只能用于复盘故障，不能直接接到新的 Wake 注册或声学决策上。

## 5. 当前最严重的问题

安装的 ClearVoice 官方解码在每条轨上分别执行：

```python
rms_out = (out[spk] ** 2).mean() ** 0.5
out[spk] = out[spk] / rms_out * rms_input
```

这会把原本非常弱的泄漏轨单独拉回输入响度。全量 44,020 个窗口的现有数据表明：

| 统计 | 结果 |
|---|---:|
| 两轨原始 RMS 比值中位数 | `0.0073649966` |
| 两轨后标定 RMS 比值中位数 | `0.9999992450` |
| 后标定两轨 RMS 相差不超过 2% | `44020/44020` |
| 弱轨原始 RMS `<0.05` 的窗口 | `27424/44020` |
| 旧 S0 活动门挡住的轨 | `147/88040` |

通俗地说，原本平均只有强轨约 0.74% 能量尺度的弱轨，被处理成了和强轨几乎一样响；相对差距被放大约 136 倍。后续 S0、重复/泄漏判断、跨窗关联、Wake ASR 都看到了大量“声音很正常”的幽灵轨，因此出现碎轨、错注册和空 ASR。

这与已经修复的旧 `A2_raw_clip > 2%` 问题不同：A2 现在只能 audit，严禁重新作为删轨条件；当前问题是每轨 RMS 后标定抹掉了同窗两轨的相对能量。

## 6. 已写但尚未验证的最小修复

现有草稿：

- `configs/multitrack_semantic_r3_stage_c_raw_relative_repair.json`
- `src/multitrack_semantic_r3_stage_c_raw_relative_repair.py`
- `scripts/run_multitrack_r3_stage_c_raw_relative_repair.py`
- `docs/xh202615_multitrack_r3_raw_relative_repair_addendum_2026-08-23.md`

恢复公式为：

```text
track_raw_relative = track_postscaled * raw_rms / postscaled_rms
```

I1 NPZ 已经保留公式所需字段，因此理论上不必重跑约 4 小时的 ClearVoice 分离。两条轨只能共享同一个 peak gain，禁止再次分别归一化。

当前草稿的实际状态：

- 对应测试文件 `tests/test_multitrack_semantic_r3_stage_c_raw_relative_repair.py` 不存在；
- `freeze()` 会先计算该测试文件 SHA256，因此当前直接运行会失败；
- 尚未 compile、pytest、8 条 smoke 或全量运行；
- `raw_relative_repair` 输出目录不存在；
- 没有 freeze/smoke/final receipt，也没有正式 local/pair trace。

## 7. 其他会影响 CER/RR 泛化的风险

1. external-dev 的 wake_text 中位数为 13 字，wake 时长中位数为 4.379 秒；只有 600/7,200 是四字短语。多数样本是 AISHELL-1 完整句，与真实短唤醒词任务存在域差异。
2. 当前 external-dev 没有独立的噪声/RIR 条件分层，外部结论对真实环境的代表性有限。
3. 普通 case-level Clopper–Pearson 会忽略同一 speaker 的相关样本；后续准入必须增加 speaker-cluster bootstrap 或 cluster-aware 上界。
4. `configs/multitrack_semantic_r3_stage_c_wake_ctc.json` 中 `dict.txt` 的登记 SHA256 错误。配置写的是 `4F86DB5F...D5ADA8`，当前实际文件是 `4F86DB5542D6A1A2AF73A796CFCC74ABB82427C7C0B008AED01F0A8362BCE465`。旧配置不得直接运行。
5. 暂停前的 W0/bank 模拟没有形成正式 receipt；相关临时数字只能作为排查线索，恢复后必须重现并封存，不能写入论文或候选结论。

## 8. 数据隔离与正式基线

- external-dev role-key 文件已随物化生成，但 receipt 中 `join_count=0`；所有已完成 Stage-C 推理 receipt 的 `role_key_access=0`。
- external test access=0。
- Dataset A audio access=0，Dataset A label access=0。
- 所有相关 receipt 均为 `new_CER_RR=false`。
- 正式 V5 未修改：

| 文件 | SHA256 |
|---|---|
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` |

冻结 V5 仍为 `CER=3748/9512=0.3940285955`、`RR=441/474=0.9303797468`。

## 9. 暂停点

- 没有相关 Python 推理/评估进程。
- 没有项目 GPU 计算进程；`nvidia-smi` 中只看到桌面/图形应用。
- `D:\XH-202615_MULTITRACK_SEMANTIC_R3_GATE_AUDIT` 下没有 `.lock` 文件。
- Wake CTC、Wake CTC smoke、raw-relative repair 三个输出目录均不存在。
- 当前暂停不是科学 No-Go、不是任务完成，也不是阻塞结论；它只是用户要求的人工停机点。

