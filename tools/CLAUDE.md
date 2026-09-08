# tools

[Root Directory](../CLAUDE.md) > **tools**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：清单 22 个 `.py`（08-27 为 11）。新增一整组 **R2G3 缓存 replay / 子集烟测**，独立于 `src.infer` 与 B runtime。活冻结已记录多数 STOP；脚本存在 ≠ 成绩、≠ 还要再跑。
- 2026-08-27T12:20:00+08:00：编目 11 个工具文件；未精读实现。职责来自文件名与 submission README 引用。

## Module Responsibilities

R2/R2G1/R2G4 诊断与 A shadow 编排，以及 08-28 起的 R2G3 选择器回放与第三方 ASR 烟测。全部标明不改 `v5_post_block`、不声称 Dataset B。

## Entry and Startup

### 既有（08-27）

| 工具 | 用途 |
| --- | --- |
| `run_r2g4_a_shadow.py` / `run_r2g4_shadow_matrix.py` | 中性 1838 行 → 多候选推理 → 封存后再读 A 标签 |
| `export_r2g4_experiment_matrix.py` / `export_r2g1_partial_matrix.py` | 导出 matrix |
| `analyze_r2g1_track_fixed_root_causes.py` | R2G1 track_fixed 残差根因 |
| `prepare_r2_prompt_ablation_variants.py` / `audit_r2_prompt_ablation_protocol.py` | prompt 消融准备与协议审计 |
| `run_direct_qwen_prompt_compare.py` / `evaluate_direct_qwen_prompt_compare.py` | Qwen prompt 对照 |
| `build_r2_failure_review.py` | 失败样本试听包 |
| `generate_v43_v56_roadmap_svg.py` | 路线图图 |

### 08-28 新增（诊断/烟测；多数已 STOP）

| 工具 | 输出根（D:） | 口径 |
| --- | --- | --- |
| `r2g3_gray_firered_replay.py` | `.../R2G3_wake_text_window_20260827/` | 缓存回放：灰区 + 轨 FireRed + W2 分差 |
| `r2g3_wake_text_window_replay.py` | 同上 | 词长窗 mix；只读已封存 W0–W5 |
| `r2g3_selector_replay.py` | `.../R2G3_selector_replay_20260828/` | 选出 `firered_no_max_domain`（活冻结来源） |
| `seal_r2g3_q085_full_a_shadow.py` | `.../R2G3_q085_fullA_shadow_20260828/` | 缓存 challenger 全 A seal；Q 0.8498；**不是**在线 GPU |
| `r2g3_hard_reject_12s_step_ab.py` | `.../R2G3_wake_12s_enroll_20260828/` | 1.2s enrollment；步 B 已停 |
| `r2g3_sats_smoke.py` | `.../R2G3_sats_smoke_20260828/` | MOSS-Transcribe-Diarize；活冻结 STOP |
| `r2g3_qwen3_asr_smoke.py` | `.../R2G3_qwen3asr_smoke_20260828/` | 混音 Qwen3-ASR；STOP |
| `r2g3_tsasr_smoke.py` | `.../R2G3_tsasr_smoke_20260828/` | CAM++ 切段 + FireRed；STOP |
| `r2g3_dicow_smoke.py` | `.../R2G3_dicow_smoke_20260828/` | DiCoW v3.3；中文乱码 STOP |
| `r2g3_fa_timbre_diag.py` | `.../R2G3_fa_timbre_20260828/` | 误放音色诊断 |
| `r2g3_cmd_exclusive_enroll.py` | `.../R2G3_cmd_exclusive_enroll_20260828/` | 命令轨自举 enrollment 烟测 |

## External Interfaces

`tools/run_r2g4_shadow_matrix.py`：统一跑 `V5_clean_fallback`、`R2G3_track_fixed`、`R2G4_track_fixed`，receipt 标记 `A_ADAPTED_NOT_B_CLEAN`。在线 GPU shadow 仍停在 15/1838（`compatibility/r2g3_online_shadow_status.json`）。

08-28 烟测读 `work/v28_blind` 音频硬链接与 R2 `evaluation_rows.csv` / text pool；写 D: `diagnostics/`。

## Key Dependencies and Configuration

`configs/r2_prompt_ablation_protocol.json`、`configs/domain_entities.yaml`、`submission/r2g4_track` runtime、D: R2/R1 根。第三方权重在 `D:/XH-202615_external_models/`，不要写入提交镜像。

## Data Models

Shadow 输出为无标签预测 jsonl + seal receipt；评估 receipt 在协议 `output_root`。子集烟测只出覆盖表，**不产出全 A CER/RR**。

## Testing and Quality

`tests/test_r2g4_a_shadow.py`。新 `r2g3_*` 工具本轮无对应 pytest。

## Frequently Asked Questions (FAQ)

Shadow 矩阵里的 R2G4 CER 优于 V5，仍只是 A 诊断。R2G4 全量 A 的 RR 0.8987 低于 0.90 硬底线，不能当正式默认。

**`seal_r2g3_q085_full_a_shadow.py` 是不是在线全 A？** 不是。它封存的是缓存 replay 预测，不跑 GPU runtime。

## Related File List

目录内 22 个 `.py` 全部相关。优先读 `r2g3_selector_replay.py` 与 `r2g3_gray_firered_replay.py` 理解活冻结数字从哪来。
