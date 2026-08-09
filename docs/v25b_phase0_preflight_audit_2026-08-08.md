# XH-202615 V25b Phase 0 外部数据与工程可行性预检

冻结日期：`2026-08-08`；协议：`XH-202615-V25b-Phase0`。

## 结论

当前结论：**GO_TO_EXTERNAL_TRAINING**。

本轮只完成外部数据、许可证、划分协议、pVAD 架构和 shadow 边界预检，不训练任何模型，不读取 Dataset A 标签值，不修改默认推理输出或 `run_final.ps1`。

当前未发现阻塞原因。

## 外部数据与许可证

| 数据源 | 角色 | 许可证证据 | 本地归档 | SHA256 | 状态 |
| --- | --- | --- | --- | --- | --- |
| `aishell3_slr93` | primary_target_and_non_target_speech | [Apache-2.0](https://www.openslr.org/93/) | 已存在 | 已填充 | downloaded |
| `librispeech_slr12` | cross_lingual_replication_and_speaker_disjoint_sanity | [CC-BY-4.0](https://www.openslr.org/12/) | 已存在 | 已填充 | downloaded |
| `musan_slr17` | noise_music_and_non_target_noise_source | [CC-BY-4.0](https://www.openslr.org/17/) | 已存在 | 已填充 | downloaded |
| `rirs_noises_slr28` | room_impulse_response_and_reverberation_source | [Apache-2.0](https://www.openslr.org/28/) | 已存在 | 已填充 | downloaded |

许可证处理规则：CC BY 数据必须保留署名；Apache-2.0 需保留许可证文本和版权声明；任何 CC BY-NC、无 SPDX/无来源 checkpoint 不进入 primary 训练或提交包。

## speaker-disjoint 划分冻结

split seed：`20260808`；比例：`{'train': 0.8, 'dev': 0.1, 'test': 0.1}`；speaker-disjoint：`True`。

划分函数已冻结为：`sha256(dataset_id:speaker_id:split_seed) % 100`，0-79 为 train，80-89 为 dev，90-99 为 test。目标 speaker 的 wake enrollment 与 command 必须来自同一 speaker 的不同 utterance ID；non-target 必须来自不同 speaker。

当前 materialized：`True`。exact split manifest 已基于四个完整归档生成并通过互斥审计；这只表示外部材料齐备，不表示已经启动训练。

## synthetic mixture 冻结

条件：target-only、non-target-only、noise-only、target+non-target、target+noise、target+non-target+noise；overlap：0/25/50/75/100%；SNR/SIR：-5/0/5/10/15/20 dB；RIR 概率：0/0.5；enrollment 时长：0.5/1/2/3/4 s；noisy enrollment SNR：0/5/10/20 dB。

embedding-near negatives 只允许在 external train split 内用冻结 CAM++ 产生，保留 cosine 最近的 top 10% 跨 speaker 对；禁止使用 Dataset A。

## pVAD 架构与训练协议

架构：`pvad_film_depthwise_tcn_v0_1`；重算参数量：`67684`；首选上限：`500000`；硬上限：`1500000`；参数量校验：`True`。

输入为 80 维 log-Mel + 冻结 CAM++ 192 维 wake embedding；4 个 64 通道、kernel=5 的 causal depthwise-separable TCN block；每层使用 FiLM 条件化；输出 target/non-target/non-speech 三分类帧后验和 target-present utterance 后验。

随机种子：`[20260808, 20260809]`；operating points：`['strict', 'balanced', 'recall']`。三点必须在外部 dev 冻结后最多选择一个，A 只允许做一次预声明点选择，不得调 backbone、normalizer 或增强桶。

## Dataset A 仅格式覆盖检查

| 项目 | 结果 |
| --- | --- |
| manifest rows | `1838` |
| audio records | `3676/3676` |
| invalid audio | `0` |
| parse errors | `0` |
| sample rate counts | `{'16000': 3676}` |
| channel counts | `{'1': 3676}` |
| duration summary | `{'min': 0.992, 'median': 2.07, 'p95': 4.447, 'max': 10.736}` |
| label values read | `False` |
| training/pseudo-label/mining/normalizer | `False/False/False/False` |

这些统计只验证文件存在性、WAV header、采样率、声道、位宽和时长覆盖，不改变任何增强参数、normalizer、网络结构或阈值。

## Go/No-Go 与异常回退

外部 holdout 必须达到 target-present AUROC>=0.95、1% FPR 时 recall>=70%、SIR<=0dB recall>=50%，target-only 无显著过抑制，两个 seed 方向一致；A baseline-reject 子集只用于一次预声明 operating point 评估，precision>=0.90、覆盖率最低 0.15、目标 0.20。

pVAD shadow 异常、NaN、超时、OOM、缺少 embedding、短/噪声 enrollment 或高 entropy 时逐条标记 unavailable 并保留当前 baseline 输出；Phase 0 不允许在线集成。

## 下一步

1. 保持四个归档、receipt、许可证正文和 split manifest 只读；如文件变化，必须重新运行导入、materialize 和审计。
2. 本轮不训练 pVAD、不生成伪标签、不读取 Dataset A 标签，也不接入默认推理链路。
3. 如另行批准外部训练，训练前重新运行本审计并保存 protocol/config/manifest 哈希。
4. 外部 holdout 和 shadow 门禁通过后，才讨论 V25a/V25b 后续实验；任何门禁未过都不能进入 V26a。
