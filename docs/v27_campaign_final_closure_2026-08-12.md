# XH-202615 V27 候选搜索最终收束记录

日期：2026-08-12

## 1. 当前正式提交边界

本轮 V27 工作只做外部候选的来源、输入契约、离线可复现性和身份门禁审计。正式提交链路没有被替换：

```text
run_final.ps1 -Profile v5_post_block
CER = 0.394028595
RR  = 0.930379747
```

以下文件和策略保持不变：

- `src/infer.py`
- `run_final.ps1`
- V5 `post-block` 阈值
- 正式提交 JSON
- Dataset A 的标签、阈值、规则和候选选择边界

V27q、V27r、V27s、V27t、V27u、V27v 均未访问 Dataset A，未下载候选权重，未执行外部音频推理；V27o、V27p 的 source-gate 也只使用冻结来源证据。

## 2. 候选结果

| 候选 | 路线 | 结果 | 不能进入正式链路的原因 |
| --- | --- | --- | --- |
| V27a | FireRedASR2-AED | `NO_GO` | helped/harmed、输出健全性和 batch=1 效率门禁失败 |
| V27b | MossFormer2 双轨 + CAM++ 选轨 | `NO_GO` | target-only CER 退化 `+0.127236652`，超过 `0.005` 门槛 |
| V27c | 自训练 enrollment-conditioned PSE | `NO_GO` | target-only 退化、target-absent 非空率 `1.0`、身份相关性不足 |
| V27d | phase-consistent PSE | `NO_GO` | target-only 仍退化，target-absent 非空率超过 `1%` |
| V27e | CAM++ 滑窗目标证据 | `NO_GO` | target-absent 非空率 `0.03125` |
| V27f | cohort presence | `NO_GO` | identity margin accuracy `0.875`，低于 `0.90` |
| V27g | 对称 AS-Norm | `NO_GO` | 目标身份区分较强，但 target-absent 非空率 `0.03125` |
| V27h | 外部 dev FPR 校准 AS-Norm | `NO_GO` | 新 test 非空率 `0.015625`，仍超过 `0.01` |
| V27i | HMM/Viterbi target mask | `NO_GO` | target-only presence `0.9375`，身份准确率 `0.6640625` |
| V27j | AV_MossFormer2_TSE | `NO_GO` | 需要 lip/video cue，不是音频 enrollment；权重合规和离线证据不完整 |
| V27k | WeSep | `NO_GO` | 音频 enrollment 和固定权重存在，但代码许可证证据不清晰 |
| V27l | AD-FlowTSE | `NO_GO` | MIT 代码通过，SharePoint 权重没有清晰许可证、固定 revision 和 SHA256 |
| V27m | REAL-TSE | `NO_GO` | 代码/权重许可证与固定权重 provenance 不完整 |
| V27n | Target-Conversation-Extraction | `NO_GO` | 中文相关性较高，但 Google Drive 权重缺少许可证、固定 revision 和 SHA256 |
| V27o | DAVE | `NO_GO` | 音频输出是匿名流，目标归属依赖 face/video，不能由唤醒音频指定 |
| V27p | 正负 enrollment TSE | `NO_GO` | 需要正、负两路 enrollment，而赛题只有一条唤醒音频；权重 provenance 也不完整 |
| V27q | VoiceFilter-Lite | `NO_GO` | 代码和单路 enrollment 接口可用，但无官方预训练权重及可核验权重 SHA256；默认 ASR 为英文路线 |
| V27r | DAE-TSE | `NO_GO` | 固定实现需要关键词/音素文本 cue，不是唤醒 WAV enrollment；官方示例为英文路线 |
| V27s | TD-SpeakerBeam | `NO_GO` | 单路 enrollment 和 Apache-2.0 代码通过，但仓库没有官方 checkpoint、权重许可证和 SHA256 |
| V27t | 3S-TSE | `NO_GO` | 固定模型要求六麦克风空间混合，比赛输入为单通道；同时缺少清晰代码/权重 provenance |
| V27u | OpenSpeakerBeam-SS | `NO_GO` | 单路 enrollment 和单通道接口通过，但代码许可证为 TBD，且没有固定权重 revision、权重许可证、SHA256 和离线 speaker encoder provenance |
| V27v | DAGGER | `NO_GO` | 固定路径依赖 oracle RTTM/solo-region enrollment，真实 diarization 未验证；评测为 8 kHz 三说话人 LibriMix，权重 revision、SHA256 和离线运行时 provenance 未封存 |

每个候选的固定提交、receipt 和报告均已登记在：

- `outputs/v27_campaign/candidate_registry.json`
- `outputs/v27_campaign/campaign_state.json`

V27v 的权威结论为：

```text
NO_GO_V27V_DAGGER_ORACLE_DIARIZATION_OR_WEIGHT_GATE_KEEP_V5
```

## 3. 收束结论

当前没有新的候选同时通过以下条件：

1. 与 XH-202615 单通道输入契约一致；
2. 唤醒音频可以作为单路目标说话人 enrollment；
3. 代码和权重许可证允许目标用途；
4. checkpoint 有固定 revision、SHA256、本地文件和断网加载证据；
5. 能在外部 speaker-disjoint、target-only、target-absent、wrong-enrollment 和重叠压力集上通过身份、拒识、确定性和资源门禁。

因此，V5 是当前唯一可提交方案。V27 不再继续增加公开通用 ASR、普通分离器、HMM 变体或临时阈值候选。V27u 和 V27v 的来源门禁均未通过，不授权后续外部 smoke 或 Dataset A shadow；公开候选搜索至 V27v 收束。

## 4. 后续唯一保留路线

后续只保留条件式 enrollment-conditioned TSE/PSE 预研，且必须先满足 source gate，再允许任何 A shadow：

- 单通道音频输入；
- 单路唤醒音频 enrollment；
- 明确且允许目标用途的代码和权重许可证；
- 固定 checkpoint revision 与 SHA256；
- 本地断网加载、batch=1 确定性和资源记录；
- 外部数据先通过 target identity、target-absent FPR、wrong-enrollment 和重叠压力门禁；
- 只允许在 V5 灰区或目标轨触发，不得全量替换 V5。

在新的外部来源满足这些条件前：

- 不访问 Dataset A；
- 不修改 `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON；
- 不把任何 V27 No-Go 结果解释为可提交提升；
- 继续使用 `run_final.ps1 -Profile v5_post_block` 作为正式方案。

## 5. 可复核证据

- V27t 配置：`configs/v27t_3s_tse_source_gate.json`
- V27t 审计脚本：`src/v27t_3s_tse_source_audit.py`
- V27t receipt：`outputs/v27_campaign/v27t_3s_tse_source_gate_receipt.json`
- V27t 报告：`docs/v27t_3s_tse_source_gate_report_2026-08-12.md`
- 外部来源证据目录：`D:\XH-202615_V27t_3s_tse_source_gate\source_evidence`
- V27u 配置：`configs/v27u_openspeakerbeam_ss_source_gate.json`
- V27u 审计脚本：`src/v27u_openspeakerbeam_source_audit.py`
- V27u receipt：`outputs/v27_campaign/v27u_openspeakerbeam_ss_source_gate_receipt.json`
- V27u 报告：`docs/v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md`
- V27u 外部来源证据目录：`D:\XH-202615_V27u_openspeakerbeam_ss_source_gate\source_evidence`
- V27v 配置：`configs/v27v_dagger_source_gate.json`
- V27v 审计脚本：`src/v27v_dagger_source_audit.py`
- V27v receipt：`outputs/v27_campaign/v27v_dagger_source_gate_receipt.json`
- V27v 报告：`docs/v27v_dagger_source_gate_report_2026-08-12.md`
- V27v 外部来源证据目录：`D:\XH-202615_V27v_dagger_source_gate\source_evidence`

静态验证已通过：

```text
python -m py_compile src/v27t_3s_tse_source_audit.py src/v27u_openspeakerbeam_source_audit.py src/v27v_dagger_source_audit.py src/v27_campaign_state.py
git diff --check -- configs/v27u_openspeakerbeam_ss_source_gate.json configs/v27v_dagger_source_gate.json src/v27u_openspeakerbeam_source_audit.py src/v27v_dagger_source_audit.py
```
