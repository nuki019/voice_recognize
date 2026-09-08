# src

[Root Directory](../CLAUDE.md) > **src**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：相对 08-27 清单约 288 个文件（含本文件）。**无新官方入口脚本。** `a_tuning_*` / `r2g1_wake_*` 已在 08-27 快照中。08-28 工程焦点在 `tools/r2g3_*` 与提交包 runtime，不在本目录新增战役。
- 2026-08-27T12:20:00+08:00：模块快照。精读 `infer.py` 头部、`data.py`、`decision.py`、`asr.py`、`speaker.py`、`evaluate.py`、`a_tuning_campaign.py` 头部。其余版本化实验脚本仅按文件名编目。

## Module Responsibilities

官方推理、评估、提交校验，以及大量**隔离**的版本化实验执行器。正式默认路径只有 `python -m src.infer`（由 `run_final.ps1` 调用）。`a_tuning_*`、`multitrack_*`、`r2g1_*`、`v28_*` 等不得改写 V5 入口。测试集 B 不走本模块，走 `submission/r2g4_track/`。

## Entry and Startup

| 入口 | 调用方 | 作用 |
| --- | --- | --- |
| `infer.py` | `run_final.ps1` → `-m src.infer` | SenseVoice + CAM++ + 校准拒识 + post-ASR block |
| `evaluate.py` | 本地有标签评估 | 对已有 submission JSON 算 CER/RR |
| `package_submission.py` / `final_package_manifest_smoke.py` | preflight / 打包 | 提交 JSON 字段与 manifest 一致性 |
| `a_tuning_campaign.py` | 受控 A 调参 CLI | audit→freeze→compose→seal→select-dev→holdout→promote；**不改** `v5_post_block`；R3 已 NO_GO |
| `a_tuning_batch1_measure.py` | 调参资源门 | 仅对冻结 request 做真实 batch=1 测量 |
| `r2g1_wake_multiscale_window.py` / `r2g1_wake_replay.py` / `r2g1_wake_multiscale_eval.py` | 唤醒多尺度 | 研究缓存；W2 未进 B runtime |

`data.Sample` 字段：`id`、唤醒音频/文本、识别音频；`label` 来自 `识别文本`，仅评估阶段使用。推理决策不得依赖 label/split。

## External Interfaces

- CLI：`--data-root`、`--input-jsonl`、`--output`、ASR/speaker/VAD/decision 开关。
- 决策：`decision.decide` / `decide_calibrated_dynamic` / `decide_with_gray_zone`；`post_asr_block` 解析 `text_len>=11 AND segment_mean_score<=0.28`。
- ASR 后端：`FunASRASR`（默认 SenseVoice）；`LabelOracleASR` 仅 smoke，禁止排行榜。
- Speaker：`funasr_campp`；另有 noop / 频谱占位。
- 提交写出：`submission.write_submission`；最终 JSON 不得含 `label/cer/ref_chars/识别文本`。
- `domain_grammar.py`：B 包 `text_postprocess` 与 `tools/r2g3_*` 复用领域打分；在线不得读 `commands_from_dev.txt`。

## Key Dependencies and Configuration

FunASR、ModelScope、Torch CUDA、soundfile。配置由 `run_final.ps1` 注入，不在 `infer.py` 内写死 profile 名。V5 使用 `configs/speaker_aware_v4_calibrated.yaml` + post-block 规则字符串。`configs/commands_from_dev.txt` 经 `--command-lexicon-file` 可选加载；B-clean 路径禁止。

## Data Models

- `Sample`（`data.py`）：行 ID、提交 ID、唤醒/命令音频路径、可选标签、split=清单文件名。
- `ASRResult`、`SpeakerScore`、`SegmentEvidence`、`Decision`、`QualitySignals`。
- 实验侧：中性 jsonl、prediction seal、evaluation_rows.csv、各类 `*_RECEIPT.json`（多数写到 `D:/` 或 `outputs/`）。

## Testing and Quality

对应测试在 `tests/test_*.py`。`tests/test_a_tuning_campaign.py` 覆盖 32 候选轴、封存、holdout escrow、V5 fallback。`test_v28_firered_asnorm_rescue.py` 对应**草稿**协议，不能证明 V28 已完成。本轮未跑 pytest。

## Frequently Asked Questions (FAQ)

**改 `infer.py` 会不会自动变成新提交？** 会直接影响仓库正式入口。协议把该文件 SHA256 冻结为受保护文件。测试集 B 已改走提交包，不要靠改 `infer.py` 迭代 B。

**`multitrack_semantic_r2.py` 能直接提交吗？** 不能。那是 Dataset A 多阶段审计管线。B 在线边界在 `submission/r2g4_track/runtime/r2g4_runtime.py`。

**08-28 有没有新 src 战役脚本？** 没有。新 GPU/缓存刀在 `tools/r2g3_*`。

**V28 脚本算不算完成？** `v28_firered_asnorm_rescue.py` 在 AGENTS.md 中明确为中断前草稿。扩展 presence gate 已有外部 **NO_GO** 报告。

## Related File List

核心（正式路径）：`infer.py`、`asr.py`、`speaker.py`、`batched_speaker.py`、`decision.py`、`calibrated_model.py`、`segment_evidence.py`、`post_asr_block.py`、`postprocess.py`、`domain_grammar.py`、`command_lexicon.py`、`audio.py`、`frontend_denoise.py`、`enhance.py`、`runtime_guard.py`、`metrics.py`、`evaluate.py`、`submission.py`、`data.py`。

近期研究：`a_tuning_campaign.py`、`a_tuning_batch1_measure.py`、`r2g1_wake_multiscale_window.py`、`r2g1_wake_multiscale_eval.py`、`r2g1_wake_replay.py`、`multitrack_*.py`、`v28_*.py`。其余 `v25*`–`v56*` 为历史隔离战役，未在本轮精读。
