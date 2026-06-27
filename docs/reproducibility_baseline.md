# V4/V5 Reproducibility Baseline

本文档固化 V4/V5 优化闭环的阶段 0 基线。它的作用是把后续所有 V4 校准、V4.1 融合、语法纠错、soft gate/TSE 和压力评测都绑定到可追溯的输入、配置、指标和 Git 状态上。

## 1. Capture State

| Item | Value |
| --- | --- |
| Workspace | `C:\Users\wfy\Desktop\voice_recognize` |
| Capture time | `2026-06-27T13:24:16+08:00` |
| Git commit | `a584a4e22a1837e57b76b776927e5d4e9c17e77b` |
| Git dirty at capture | `true` |
| Dirty/untracked file at capture | `docs/v31_status_and_next_plan.md` |
| Python environment used for full model runs | `conda run -n voice-recognize ...` |
| Large generated artifacts | `outputs/` is ignored by Git and must be tracked by hash in this document/matrix |

The dirty state is intentional: the V3.1 next-plan document had just been written and was not yet committed when this baseline capture was made. Future experiment rows must always record both `git_commit` and `git_dirty`.

## 2. Source Documents And Configs

| File | SHA256 |
| --- | --- |
| `docs/v31_status_and_next_plan.md` | `B843C0D8CDE03F61D106E4BBC96FE95659D5289A5DE95334D44E6D76E414C902` |
| `docs/stage1_gray_zone_results.md` | `77D162A7C4461BE82B8FF2FDDD6C939EE1ACBE397DA85682F604FBB96DF4D34B` |
| `docs/stage2_dynamic_and_segment_gate_results.md` | `C85EC43B1E22E88042D47A37CBE8570CD5132F9B71028542E5FFA2BBF1BF7C02` |
| `configs/speaker_aware_v2.yaml` | `6C2671CE63537C22B32DD0B37CF3A5B7A1EF986C6ED5372621C60CD7507DB1D4` |
| `configs/speaker_aware_v3.yaml` | `9A706396E1295CA11D5FBA9185BBF91BD0CC2155EA95EA6662C3C9FADCF4C877` |

## 3. Fixed Baselines

These are the current authoritative local A-set baselines for future paired comparison.

| Experiment | Positive CER | Negative RR | False rejects | False accepts | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| V2 calibrated dynamic | `0.402019` | `0.898734` | `341/1364` | `48/474` | Current balanced fallback |
| V2 quality-record run | `0.402019` | `0.898734` | `341/1364` | `48/474` | Same policy with quality fields recorded |
| V3.1 segment evidence record-only | `0.402019` | `0.898734` | `341/1364` | `48/474` | Evidence extraction only, no segment gate in the run |
| V3.1 low-score segment gate post-hoc | `0.406013` | `0.907173` | `347/1364` | `44/474` | RR-stability fallback, not CER default |

Reference ASR-only positive CER remains `0.372056`; it is not a rejection-policy baseline because it has no negative RR.

## 4. Input CSV Inventory

| File | Rows | Columns | SHA256 |
| --- | ---: | ---: | --- |
| `outputs/pos_v2_default_full_errors.csv` | `1364` | `32` | `4fd92897e34a3b14319f74b8364425a69d65cee8c00afd033974c36ec1de4bff` |
| `outputs/neg_v2_default_full_errors.csv` | `474` | `32` | `857578a5484a7c6decdaad5c648a95a204b79f662bd633b2acf5e2688dbe7212` |
| `outputs/pos_v2_default_full_quality_errors.csv` | `1364` | `37` | `29df61a57c39c4b16be541c604fc6360f38495b70ce3c1a28db5a63241ab8473` |
| `outputs/neg_v2_default_full_quality_errors.csv` | `474` | `37` | `15eccda0edba621ae9c1cfebda22561016abde4cd63e7195e38077d30124f33e` |
| `outputs/pos_v31_segment_evidence_full_errors.csv` | `1364` | `56` | `f385230c37c86a14cfeb92121f1237c0f946c3461ee30a89d657507268e04d54` |
| `outputs/neg_v31_segment_evidence_full_errors.csv` | `474` | `56` | `805575c0e8ce11a70cf1199feb9e846f2548d831facb07c7f4a20c3b264ddc6f` |
| `outputs/decision_policy_search_v31_segment.csv` | `200` | `23` | `1eec7c089129e7198d26ce1fefdb42c237f6dadf3d0e6e2c4fb18b3528c7a31a` |

## 5. Header Groups

### V2 Default Header

`id`, `split`, `kws_text`, `label`, `raw_asr_text`, `content`, `cer`, `rejected`, `reason`, `speaker_score`, `decision_speaker_score`, `enhancer_backend`, `enhanced_audio`, `asr_audio`, `enhancer_kept_segments`, `enhancer_total_segments`, `enhancer_kept_ratio`, `enhancer_max_segment_score`, `enhancer_mean_kept_score`, `domain_score`, `domain_reason`, `domain_device_hits`, `domain_action_hits`, `domain_unit_hits`, `domain_scene_hits`, `domain_media_hits`, `domain_life_hits`, `lexicon_changed`, `lexicon_candidate`, `lexicon_distance`, `lexicon_normalized_distance`, `ref_chars`.

### V2 Quality Added Fields

Adds `cmd_duration_s`, `cmd_rms`, `cmd_speech_ratio`, `cmd_snr_db`, `cmd_clipped_ratio`.

### V3.1 Added Fields

Adds full quality fields for command and wake audio plus:

`rms_ratio`, `segment_evidence_enabled`, `segment_count`, `segment_scored_count`, `segment_speech_ratio`, `segment_max_score`, `segment_top2_mean_score`, `segment_mean_score`, `segment_score_std`, `segment_kept_ratio`, `segment_kept_speech_ratio`, `segment_fallback_used`.

## 6. Experiment Matrix Format

The current matrix is written to `outputs/experiment_matrix.csv`. This file is intentionally under `outputs/` and is not committed by default. It must be copied or regenerated when sharing a full experiment bundle.

Required columns:

- `experiment_id`
- `timestamp`
- `git_commit`
- `git_dirty`
- `input_pos_csv`
- `input_neg_csv`
- `seed`
- `feature_set`
- `model_type`
- `threshold`
- `cer`
- `rr`
- `false_rejects`
- `false_accepts`
- `bootstrap_p_value`
- `mcnemar_p_value`
- `latency_p95_ms`
- `memory_mb`
- `notes`

This project additionally records `input_pos_sha256`, `input_neg_sha256`, `pos_rows`, `neg_rows`, `ref_chars`, `duration_pos_s`, and `duration_neg_s` when available.

## 7. Leakage Rules For V4+

V4/V5 experiments must not use any of the following as inference-time features:

- `label`
- `cer`
- `ref_chars`
- any manually corrected text
- complete dev label dictionary as an acceptance signal

Allowed use:

- `label`, `cer`, and `ref_chars` may be used only for offline evaluation, loss calculation, statistical testing, and reporting.
- `configs/commands_from_dev.txt` may be used only as accepted-after-decision correction or ablation, not as a negative acceptance signal.
- Feature normalization, imputation, feature selection, and threshold selection must be fit inside each fold for OOF experiments.

## 8. Verification Commands

Recompute CSV metrics:

```powershell
@'
import csv
from pathlib import Path
from src.metrics import cer_counts

def load(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def metric(pos_path, neg_path):
    pos = load(pos_path)
    neg = load(neg_path)
    edits = 0
    chars = 0
    false_rejects = 0
    for row in pos:
        e, c = cer_counts(row.get("label") or "", row.get("content") or "")
        edits += e
        chars += c
        false_rejects += row.get("rejected") == "True"
    false_accepts = sum(row.get("rejected") != "True" for row in neg)
    print(edits / max(chars, 1), 1 - false_accepts / max(len(neg), 1), false_rejects, false_accepts)

metric("outputs/pos_v2_default_full_errors.csv", "outputs/neg_v2_default_full_errors.csv")
metric("outputs/pos_v31_segment_evidence_full_errors.csv", "outputs/neg_v31_segment_evidence_full_errors.csv")
'@ | python -
```

Recompute hashes:

```powershell
Get-FileHash -Algorithm SHA256 outputs\pos_v2_default_full_errors.csv,outputs\neg_v2_default_full_errors.csv,outputs\pos_v31_segment_evidence_full_errors.csv,outputs\neg_v31_segment_evidence_full_errors.csv
```

## 9. Phase 0 Status

Phase 0 is complete when:

- this document exists and records V2/V3.1 metrics;
- `outputs/experiment_matrix.csv` exists with at least the baseline rows above;
- hashes and row counts are recorded;
- the next V4 calibration step can consume the V3.1 full A CSVs without rerunning ASR.

The next implementation step is `src/calibrate_decision.py`.

