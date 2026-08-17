# XH-202615 V27 候选闭环阶段性封板总结

日期：2026-08-10

## 当前提交边界

正式提交仍固定为：

```text
run_final.ps1 -Profile v5_post_block
CER = 0.394028595
RR  = 0.930379747
```

本轮没有修改 `src/infer.py`、`run_final.ps1`、正式提交 JSON 或 V5 默认规则。Dataset A 没有被用于训练、阈值搜索、规则搜索或候选样本选择；V27 所有外部 raw 均先封存，再由独立评估器关联外部 recipe 标签。

## 候选结果

| 候选 | 路线 | 结果 | 主要失败原因 |
| --- | --- | --- | --- |
| V27a | FireRedASR2-AED | `NO_GO` | helped/harmed、输出健全性和 batch=1 效率门禁失败 |
| V27b | MossFormer2 双轨 + CAM++ 选轨 | `NO_GO` | target-only CER 退化超过 `0.005` |
| V27c | 自训练 enrollment-conditioned PSE | `NO_GO` | target-only 退化、target-absent 非空率 `1.0`、身份相关性不足 |
| V27d | phase-consistent PSE | `NO_GO` | target-only 仍退化，target-absent 非空率超 `1%` |
| V27e | CAM++ 滑窗目标证据 | `NO_GO` | target-absent 非空率 `0.03125` |
| V27f | 固定 cohort presence | `NO_GO` | identity margin accuracy `0.875`，低于 `0.90` |
| V27g | 对称 AS-Norm | `NO_GO` | identity 区分很强，但 target-absent 非空率 `0.03125` |
| V27h | 外部 dev FPR 校准 AS-Norm | `NO_GO` | dev 锁定阈值后，新 test 非空率 `0.015625`，仍高于 `0.01` |
| V27i | 固定 HMM/Viterbi target mask | `NO_GO` | target-only presence `0.9375`，身份准确率 `0.6640625` |
| V27j | AV_MossFormer2_TSE 来源审计 | `NO_GO` | 需要 lip/video 条件，不是 audio-only enrollment；权重许可和本地断网权重也不完整 |

## 关键证据

### V27g/V27h：分数归一化能增强身份差异，但不能形成可靠拒识

V27g 的 target-present identity accuracy 为 `0.984375`，mean AS-Norm gap 为 `5.047264`，cluster bootstrap `p=0.0`，但 target-absent 非空率为 `0.03125`。V27h 只使用独立 dev recipe 的 128 条 target-absent case 生成固定阈值 `2.48622275668442`，未使用 V27g test 或 Dataset A 调阈值；新 test 上身份准确率达到 `1.0`，但仍有 1/64 false accept，非空率为 `0.015625`。

结论是：CAM++/AS-Norm 有目标说话人区分信号，但孤立的高分 impostor 仍然存在，单纯继续改阈值会在召回和 RR 之间反复交换，不能作为稳定的 V5 替换。

### V27i：时间平滑降低了 false accept，但破坏目标召回和身份选择

固定 HMM 在新 test 上把 target-absent nonempty rate 降到 `0.0`，ratio gap 的 cluster bootstrap `p=0.0`；同时 target-only presence 降至 `0.9375`，target-present identity accuracy 只有 `0.6640625`。因此它只能作为失败归因证据，不能继续通过调 transition、run length 或 mask threshold 挖掘局部收益。

### V27j：公开 TSE 适用性边界

官方 `AV_MossFormer2_TSE_16K` 配置使用 `scp/video_samples.scp`、`cue: lip` 和视觉编码器，属于 audio-visual TSE。它不满足“唤醒音频作为 enrollment”的接口要求。ModelScope 文件条目虽然给出了固定 revision、权重大小和 SHA256，但模型元数据没有权重专属许可证，本地权重也未存在，因此没有下载或推理。

## 阶段结论

当前没有新的可提交候选通过完整准确率、RR、显著性、资源和合规门禁。V27a 至 V27j 的失败均已登记到：

- `outputs/v27_campaign/candidate_registry.json`
- `outputs/v27_campaign/campaign_state.json`

V5 仍是唯一 submit-ready 策略。下一条路线不是新的 ASR、普通分离器、HMM 变体或临时阈值，而是等待一个真正满足以下条件的 audio-only enrollment-conditioned TSE/PSE：

1. 官方代码与权重许可清晰且允许目标用途；
2. 固定 revision、checkpoint SHA256 和本地权重可复核；
3. 断网可加载，batch=1 资源可记录；
4. 在 external speaker-disjoint target-only、target-absent、wrong-enrollment 和重叠压力集上先通过身份、拒识、确定性和资源门禁；
5. 只在 V5 灰区或目标轨触发，不能全量替换 V5。

在上述外部条件出现前，不再访问 Dataset A，不再增加通用 ASR 候选，不改正式提交默认链路。
