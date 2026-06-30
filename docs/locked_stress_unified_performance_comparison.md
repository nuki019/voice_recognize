# XH-202615 Locked Stress 统一监测性能对比

本文档记录在同一 locked stress JSONL、同一 Python/CUDA 环境、同一 tasklist + nvidia-smi 采样口径下，对 V22e 与现有方案的固定复跑结果。

## 1. 实验边界

- 正样本输入：`outputs/stress_eval_pos_locked_b.jsonl`。
- 负样本输入：`outputs/stress_eval_neg_locked_b.jsonl`。
- stress manifest：`outputs/stress_eval_manifest_locked_b.csv`。
- Python：`C:\Users\wfy\.conda\envs\voice-recognize\python.exe`。
- 所有 profile 均开启 `--with-label`、`--error-csv`、`--metric-failure-csv`，用于本地 CER/RR 和逐条识别审计。
- 所有 profile 均使用 `configs/commands_from_dev.txt` 的 after-decision lexicon，与 `run_final.ps1` 默认本地评估口径保持一致。
- V22e 仍为 research-only；本实验不修改 `run_final.ps1` 默认 `v5_post_block`。

## 2. 汇总对比

| Profile | Pos CER | Neg RR | 质量分 0.4*(1-CER)+0.4*RR | 总耗时 | RTF | ASR calls | Segment calls | CUDA alloc peak | CUDA reserved peak | RSS max | GPU mem max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v15_conditional_denoise_online | 0.742254 | 0.873333 | 0.452432 | 451.833s | 0.051809 | 1205 | 1821 | 994.143 MB | 1060.000 MB | 4488.988 MB | 4127.000 MB |
| v22e_batch | 0.741628 | 0.873333 | 0.452682 | 429.087s | 0.049201 | 1184 | 1800 | 993.952 MB | 1150.000 MB | 4462.250 MB | 4237.000 MB |
| v22e_seq | 0.741628 | 0.873333 | 0.452682 | 419.666s | 0.048120 | 1184 | 1800 | 994.143 MB | 1060.000 MB | 4459.855 MB | 4113.000 MB |
| v2_safe | 0.800313 | 0.795556 | 0.398097 | 409.606s | 0.046967 | 1184 | 0 | 985.717 MB | 1056.000 MB | 4455.562 MB | 3961.000 MB |
| v42_balanced | 0.799531 | 0.795556 | 0.398410 | 603.514s | 0.069201 | 1184 | 1800 | 994.143 MB | 1060.000 MB | 4455.332 MB | 4114.000 MB |
| v5_post_block | 0.741628 | 0.873333 | 0.452682 | 426.040s | 0.048851 | 1184 | 1800 | 994.143 MB | 1060.000 MB | 4458.547 MB | 4131.000 MB |

## 3. V22e 等价性与性能

| 项目 | 数值 |
| --- | ---: |
| pos content mismatch | 0 |
| neg content mismatch | 0 |
| seq pos CER | 0.741628 |
| batch pos CER | 0.741628 |
| seq neg RR | 0.873333 |
| batch neg RR | 0.873333 |
| seq 总耗时 | 419.666s |
| batch 总耗时 | 429.087s |
| saving ratio | -0.022450 |

- 质量等价：`true`。
- runtime gate `saving_ratio >= 0.05`：`false`。
- 当前 locked stress 结论：V22e batch-prefetch 在本轮逐条输出等价，但没有带来 locked stress 耗时收益，且 reserved/GPU used 峰值更高；因此不能替换默认 `v5_post_block`。

## 4. 逐条识别与试听材料

- 全量逐条识别明细：`outputs/locked_stress_unified_recognition_details.csv`，共 `10800` 行。
- 试听候选排序表：`outputs/locked_stress_unified_listen_candidates.csv`，共 `844` 行。

逐条明细包含 profile、split、stress_id、label、content、raw_asr_text、CER、拒识原因、speaker/segment/domain 分数、SNR、overlap、噪声类型、唤醒音频和待识别音频路径。后续人工试听优先查看 `listen_priority` 高、多个 profile 同时失败的样本。

### 试听候选 Top 20

| Rank | Split | stress_id | profiles_failed | failure_types | label | candidate_contents | SNR | overlap | cmd_audio |
| ---: | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| 1 | pos | pos_007_speech_snr+5_ov075 | v15_conditional_denoise_online;v22e_batch… | positive_transcription_error | 关闭电视 | 关闭电视可能是因为输给马龙的关键球多了一些 | 5 | 75 | outputs/stress_eval_audio_locked_b/pos_007_speech_snr+5_o… |
| 2 | pos | pos_003_speech_snr+0_ov050 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 风量最小 | 风量小越来越多的上市公司看好机器人 | 0 | 50 | outputs/stress_eval_audio_locked_b/pos_003_speech_snr+0_o… |
| 3 | pos | pos_005_speech_snr+5_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关掉顶灯 | 关掉顶灯王某竟然拉来自己的姐妹参与卖淫 | 5 | 25 | outputs/stress_eval_audio_locked_b/pos_005_speech_snr+5_o… |
| 4 | pos | pos_007_speech_snr+5_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关闭电视 | 关闭电视你可以使用遥控或APP打开功能 | 5 | 25 | outputs/stress_eval_audio_locked_b/pos_007_speech_snr+5_o… |
| 5 | pos | pos_017_speech_snr-5_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 吃什么适合解酒 | 是什么是合解酒呃你那你你就控制喽我差不多这到具个位置你一变变灯 | -5 | 25 | outputs/stress_eval_audio_locked_b/pos_017_speech_snr-5_o… |
| 6 | pos | pos_015_speech_snr+5_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_transcription_error | 拆滤网的步骤 | 蛟河市中医院昨日亮相的还有国内第一代消防机器人 | 5 | 25 | outputs/stress_eval_audio_locked_b/pos_015_speech_snr+5_o… |
| 7 | pos | pos_007_speech_snr-5_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关闭电视 | 关闭电视国务院听取蓬莱溢邮处理汇报 | -5 | 25 | outputs/stress_eval_audio_locked_b/pos_007_speech_snr-5_o… |
| 8 | pos | pos_007_speech_snr+0_ov000 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关闭电视 | 关闭电视变温设温度设定零下七度的 | 0 | 0 | outputs/stress_eval_audio_locked_b/pos_007_speech_snr+0_o… |
| 9 | pos | pos_007_speech_snr+0_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关闭电视 | 关闭电视也是小金库滋生的主要领域 | 0 | 25 | outputs/stress_eval_audio_locked_b/pos_007_speech_snr+0_o… |
| 10 | pos | pos_015_speech_snr+0_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_transcription_error | 拆滤网的步骤 | 蛟河市中医院给我把空调温度切换成16 | 0 | 25 | outputs/stress_eval_audio_locked_b/pos_015_speech_snr+0_o… |
| 11 | pos | pos_005_speech_snr+5_ov000 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关掉顶灯 | 关掉顶灯天津市马奥电器产业公司 | 5 | 0 | outputs/stress_eval_audio_locked_b/pos_005_speech_snr+5_o… |
| 12 | pos | pos_005_speech_snr-5_ov000 | v15_conditional_denoise_online;v22e_batch… | positive_transcription_error | 关掉顶灯 | 关掉顶灯机器人云上实验搜狐IT | -5 | 0 | outputs/stress_eval_audio_locked_b/pos_005_speech_snr-5_o… |
| 13 | pos | pos_007_speech_snr-5_ov050 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 关闭电视 | 关闭电源他们杀了我面的库存压 | -5 | 50 | outputs/stress_eval_audio_locked_b/pos_007_speech_snr-5_o… |
| 14 | pos | pos_016_speech_snr-5_ov050 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 告诉我怎么拆滤网 | 告诉我西安网友陈先儿倾诉说男朋友不欢跟她做的抢首付 | -5 | 50 | outputs/stress_eval_audio_locked_b/pos_016_speech_snr-5_o… |
| 15 | pos | pos_013_speech_snr+5_ov075 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 吃什么适合舒缓压力 | 模功能已关闭您可以使用遥控器或APP打开语音功能 | 5 | 75 | outputs/stress_eval_audio_locked_b/pos_013_speech_snr+5_o… |
| 16 | pos | pos_015_speech_snr-5_ov000 | v15_conditional_denoise_online;v22e_batch… | positive_transcription_error | 拆滤网的步骤 | 蛟河市中医院把温度减小为二十四度 | -5 | 0 | outputs/stress_eval_audio_locked_b/pos_015_speech_snr-5_o… |
| 17 | pos | pos_005_speech_snr+0_ov050 | v15_conditional_denoise_online;v22e_batch… | positive_transcription_error | 关掉顶灯 | 客厅灯的色温调为冷色 | 0 | 50 | outputs/stress_eval_audio_locked_b/pos_005_speech_snr+0_o… |
| 18 | pos | pos_006_speech_snr-5_ov025 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 减肥吃什么好 | 减肥吃什么请给我把空调调度切换到二十四度 | -5 | 25 | outputs/stress_eval_audio_locked_b/pos_006_speech_snr-5_o… |
| 19 | pos | pos_010_speech_snr+5_ov000 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 播放一千零一夜故事 | 播放一千零一夜故事西安网友陈先儿倾诉说男朋友付不算跟她说的想首付 | 5 | 0 | outputs/stress_eval_audio_locked_b/pos_010_speech_snr+5_o… |
| 20 | pos | pos_012_speech_snr+5_ov000 | v15_conditional_denoise_online;v22e_batch… | positive_false_reject;positive_tran… | 备孕不推荐吃什么 | 东发远庆蒸餐厅请帮我把温度设为至成十九度 | 5 | 0 | outputs/stress_eval_audio_locked_b/pos_012_speech_snr+5_o… |
