# XH-202615 Voice Recognize Baseline

This repo contains a runnable baseline scaffold for the XH-202615 anti-interference voice command recognition task.

## Quick Start

Create environment:

```powershell
conda env create -f environment.yml
conda activate voice-recognize
```

Smoke test the data/evaluation/submission pipeline:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_oracle.json --asr-backend label_oracle --limit 20 --with-label
python -m src.infer --data-root datasetA --input-jsonl datasetA\neg_new.jsonl --output outputs\neg_empty.json --asr-backend empty --limit 20 --with-label
```

Run with FunASR after installing model dependencies:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_funasr.json --asr-backend funasr --with-label
python -m src.infer --data-root datasetA --input-jsonl datasetA\neg_new.jsonl --output outputs\neg_funasr.json --asr-backend funasr --speaker-backend funasr_campp --reject-threshold 0.50 --with-label
```

## Notes

- `label_oracle` is only for pipeline validation. Do not use it for leaderboard submission.
- Submission JSON follows the contest example and does not add RR or memory fields.
- Current A-set negative runs should use `datasetA\neg_new.jsonl`; it only fixes
  the duplicate `id` values in the legacy `neg.jsonl`. When manifest IDs are
  unique, submissions use the manifest `id`. For legacy duplicate-ID manifests,
  the loader falls back to the command audio path to keep local validation
  unambiguous.

## Current Best Local Profile

The recommended final local profile is `v5_post_block`, exposed by
`run_final.ps1` and documented in `configs/speaker_aware_v5_post_block.yaml`:

- ASR: `iic/SenseVoiceSmall`
- VAD: `fsmn-vad`
- Speaker rejection: FunASR CAM++
- Decision policy: V4 calibrated model
- After-decision grammar correction: enabled
- Segment evidence: enabled
- Post-ASR block: `text_len>=11 AND segment_mean_score<=0.28`
- Current text postprocess: V12 `5000/5000K` normalization, V13 numeric
  normalization, and V14 conservative domain corrections.

Run on a labeled positive set with the same submission entrypoint:

```powershell
.\run_final.ps1 -DataRoot datasetA -InputJsonl datasetA\pos.jsonl -Output outputs\pos_final.json -ErrorCsv outputs\pos_final_errors.csv -RuntimeReport outputs\pos_final_runtime.json -WithLabel
```

When `-WithLabel` and `-ErrorCsv` are used together, `run_final.ps1`
also writes `outputs\pos_final_errors_metric_failures.csv` by default.
That file contains only samples that contribute to local CER/RR failures:
positive false rejects, positive transcription errors, and negative false
accepts. Use `-MetricFailureCsv <PATH>` to override the path.

Existing submission JSON files can be scored with the same failure tracking:

```powershell
python -m src.evaluate --data-root datasetA --input-jsonl datasetA\pos.jsonl --submission outputs\pos_final.json --failure-csv outputs\pos_final_eval_failures.csv
```

After several profiles have produced audit CSVs, regenerate the cross-profile
failure summary:

```powershell
python -m src.a_set_error_audit --listen-limit 80
python -m src.summarize_failure_cases
```

The second command writes `outputs\failure_case_all_samples.csv`,
`outputs\failure_case_summary_by_bucket.csv`,
`outputs\hard_error_samples_for_review.csv`, and
`docs\a_set_failure_case_summary_and_next_steps.md`.

Run on an unlabeled test set for submission. The default script profile is now
`v5_post_block`, which is the locked B-oriented candidate:

```powershell
.\run_final.ps1 -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json -RuntimeReport outputs\submission_runtime.json -ValidateSubmission -ValidationReport outputs\submission_validation.json -PackageManifest outputs\submission_manifest.json
```

For the full fixed checklist to use when the official hidden input is available,
see `docs/final_test_runbook.md`.

Before a final dry-run, run the static preflight. It does not load models or run
inference. It compiles `src`, parses `run_final.ps1`, runs the no-model strict
submission schema smoke, runs the package manifest consistency smoke, and
checks final readiness guardrails:

```powershell
.\run_preflight.ps1
```

Both `run_preflight.ps1` and `run_final.ps1` default to the
`voice-recognize` conda Python. If that default path is missing, they fall back
to `python` on `PATH`; pass `-Python <PYTHON_EXE>` to force a specific runtime.
On this workstation, the system Anaconda Python may contain a CPU-only Torch
build. Before GPU model runs, verify the project environment explicitly:

```powershell
.\run_cuda_check.ps1 -MatmulSmoke
```

Expected local result is `verdict="cuda_ready"` with
`python_executable` under `C:\Users\wfy\.conda\envs\voice-recognize\`.
If a bare `python` command reports `torch.version.cuda = None`, it is using the
wrong interpreter for CUDA model tests.

Manual validation can also be run separately:

```powershell
python -m src.validate_submission --data-root <TEST_ROOT> --input-jsonl <TEST_JSONL> --submission outputs\submission.json --strict-final --summary-output outputs\submission_validation.json
```

The validator checks `result.results`, row count, duplicate IDs, missing IDs,
extra IDs, string `id/content` fields, rejects local-only
`label/cer/ref_chars/识别文本` fields in `--strict-final` mode, and requires
`result.final_cer` to be empty for final-style submission JSON.

After validation passes, the command above also creates a local reproducibility
manifest with file hashes, runtime/validation/submission consistency checks, and
Git branch/upstream provenance. It can be regenerated manually:

```powershell
python -m src.package_submission --submission outputs\submission.json --runtime-report outputs\submission_runtime.json --validation-report outputs\submission_validation.json --output outputs\submission_manifest.json --profile v5_post_block --data-root <TEST_ROOT> --input-jsonl <TEST_JSONL>
```

`run_final.ps1` rejects `-WithLabel -PackageManifest` because labeled local
outputs are development artifacts, not final submission packages. Upload only
the contest-required `outputs\submission.json`; keep the manifest, runtime
report, and validation report as local evidence.

Fallback profiles are explicit and should be used only for ablation or rollback:

```powershell
.\run_final.ps1 -Profile v42_balanced -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v42.json -RuntimeReport outputs\submission_v42_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v42_validation.json -PackageManifest outputs\submission_v42_manifest.json
.\run_final.ps1 -Profile v2_safe -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission_v2.json -RuntimeReport outputs\submission_v2_runtime.json -ValidateSubmission -ValidationReport outputs\submission_v2_validation.json -PackageManifest outputs\submission_v2_manifest.json
```

Both rollback profiles have smoke coverage through the same script entrypoint:
`v42_balanced` on 2 positive rows and `v2_safe` on 2 negative rows.

Local A-set checkpoints:

| Profile | Positive CER | Negative RR | Duration |
| --- | ---: | ---: | ---: |
| Paraformer + CAM++ scores, no rejection | 0.400126 | - | 291.6s |
| SenseVoice + VAD, no rejection | 0.372056 | - | 123.7s |
| SenseVoice + VAD + dev command lexicon, no rejection (offline estimate) | 0.316548 | - | - |
| SenseVoice + VAD + CAM++ t=0.28 + lexicon | 0.460576 | - | 200.7s |
| SenseVoice + VAD + CAM++ t=0.28 on negatives | - | 0.896624 | 46.6s |
| Speaker-aware V2 default, full positives | 0.402019 | - | 319.4s |
| Speaker-aware V2 default, full negatives | - | 0.898734 | 59.9s |
| Speaker-aware V3.1 evidence, full positives | 0.402019 | - | 264.3s |
| Speaker-aware V3.1 evidence, full negatives | - | 0.898734 | 85.4s |
| Speaker-aware V4 calibrated model, full positives | 0.390980 | - | - |
| Speaker-aware V4 calibrated model, full negatives | - | 0.898734 | 95.6s |
| V4.2 calibrated + after-decision grammar | 0.389403 | 0.898734 | - |
| V5 post-block final, full positives | 0.396131 | - | 406.5s |
| V5 post-block final, full negatives | - | 0.930380 | 140.5s |
| V5 post-block + V12 text postprocess, full positives | 0.395606 | - | 404.7s |
| V5 post-block + V12 text postprocess, full negatives | - | 0.930380 | 137.8s |
| V5 post-block + V13 numeric normalization, full positives | 0.394449 | - | 380.4s |
| V5 post-block + V13 numeric normalization, full negatives | - | 0.930380 | 124.7s |
| V5 post-block + V14 domain corrections, full positives | 0.394029 | - | 411.8s |
| V5 post-block + V14 domain corrections, full negatives | - | 0.930380 | 119.9s |

The old static threshold command is retained only as `-Profile static_threshold`.
The recommended final profile is V5 post-block because it improves the locked
B-oriented quality score versus V2/V4.2 while keeping the rerun runtime
acceptable.

See `docs/final_submission_readiness_audit.md` for the final requirement-by-
requirement audit and `docs/final_test_runbook.md` for the fixed execution
checklist. Current status is conditionally ready for official B input: the
submission path is fixed and validated, but no official B set is present in this
workspace.

## Experimental Speaker-Aware V2

Stage 1 added a gray-zone decision policy. Stage 2 adds a calibrated dynamic
policy that combines speaker score, ASR text quality, expanded domain grammar,
text length, and optional low-score rescue.

The profile is documented in `configs/speaker_aware_v2.yaml`. Example:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v2_dynamic.json --error-csv outputs\pos_v2_dynamic_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_dynamic --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --with-label
```

Full A verification of this default reached positive CER `0.402019` and negative
RR `0.898734`. It is better than the static CAM++ profile on CER while barely
preserving the original RR baseline.

Stage 3 adds optional audio quality diagnostics:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v2_quality.json --error-csv outputs\pos_v2_quality_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_dynamic --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --audio-quality-features true --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --with-label
```

Quality hard gates are off by default because the first full-set analysis showed
speech ratio, RMS, and estimated SNR alone do not separate false accepts from
valid positives reliably.

The first broad gray-zone experiment (`0.18-0.34`) reached positive CER `0.463835`
and negative RR `0.909283`; it improved RR but was too slow and did not improve CER.

The unrestricted dynamic low-score rescue experiment reached positive CER
`0.330425`, but negative RR dropped to `0.683544`. Therefore low-score rescue now
has a speaker-score floor and should be calibrated with:

```powershell
python -m src.search_decision_policy --pos-csv outputs\pos_dynamic_calibrated_full_errors.csv --neg-csv outputs\neg_dynamic_calibrated_full_errors.csv --min-rr 0.896624 --output outputs\decision_policy_search_v2.csv
```

Stage 2 adds an experimental target-speaker segment gate. It splits the command
audio into short windows, scores each window against the wake audio, concatenates
the retained windows, and sends the gated audio to ASR. This is off by default
because the current fixed-window probe hurt positive CER and negative RR.

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v2_segment_gate_smoke.json --error-csv outputs\pos_v2_segment_gate_smoke_errors.csv --asr-backend label_oracle --speaker-backend light --decision-policy gray_zone --gray-zone-low 0.28 --gray-zone-high 0.34 --gray-zone-domain-threshold 0.30 --enhancer-backend segment_gate --segment-gate-threshold 0.28 --limit 5 --with-label
```

## Experimental Speaker-Aware V3

V3 adds VAD/energy-aligned target-speaker segment evidence. Unlike the older
segment gate, this does not rewrite the ASR audio. It only records per-sample
speaker evidence fields for dynamic rejection and offline replay:

- `segment_max_score`
- `segment_top2_mean_score`
- `segment_kept_ratio`
- `segment_speech_ratio`
- `segment_count`
- `segment_fallback_used`

Example diagnostic run:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v3_segment_evidence.json --error-csv outputs\pos_v3_segment_evidence_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_dynamic --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --audio-quality-features true --segment-evidence true --segment-evidence-min-rms 0.001 --segment-evidence-threshold-ratio 1.8 --segment-evidence-min-segment-s 0.18 --segment-evidence-merge-gap-s 0.25 --segment-evidence-pad-s 0.12 --segment-evidence-fallback-full-score true --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --with-label
```

V3.1 uses looser energy segmentation and full-audio score fallback to reduce
missing segment evidence before any hard segment gate is considered.
The current V3.1 config enables only a light low-score-rescue segment floor
(`dynamic_low_min_segment_max_score=0.12`). Offline replay estimates this
RR-stability profile at CER `0.406013` and RR `0.907173` on A, while the
more aggressive RR-priority replay reaches CER `0.462994` and RR `0.919831`.

Replay search can then include segment evidence:

```powershell
python -m src.search_decision_policy --pos-csv outputs\pos_v3_segment_evidence_errors.csv --neg-csv outputs\neg_v3_segment_evidence_errors.csv --min-rr 0.896624 --preset focused --use-segment-evidence --output outputs\decision_policy_search_v3_segment.csv
```

See `docs/stage2_dynamic_and_segment_gate_results.md` for the latest Stage 2
measurements and failure analysis.

## Experimental Speaker-Aware V4

V4 adds a lightweight calibrated second-stage rejection model on top of the V2
dynamic policy. The current config is `configs/speaker_aware_v4_calibrated.yaml`.
It uses `l2_logistic + rescue_only + threshold=0.78`: V2 accepted samples are
kept, and only high-confidence V2 rejected samples may be rescued.

Full A online verification reached positive CER `0.390980` and negative RR
`0.898734`, with `295/1364` positive false rejects and `48/474` negative false
accepts. This improves V2 CER without increasing false accepts, but V2 remains
the safe rollback until V4.1 fusion and grammar ablations are complete.

Example:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v4_online.json --error-csv outputs\pos_v4_online_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_model --calibrated-model-config configs\speaker_aware_v4_calibrated.yaml --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --with-label
```

See `docs/v4_online_status_and_next_plan.md` for the online evidence, hashes,
replacement gate, and next implementation plan.

## V4.2 After-Decision Domain Grammar

`configs/domain_entities.yaml` provides conservative local entity corrections
for accepted text only. The switch is off by default and must not be used as a
pre-decision rescue signal.

V4 + after-decision grammar full A verification reached positive CER
`0.389403` and negative RR `0.898734`; decisions were unchanged from V4, with
`9` positive text corrections and `0` negative text corrections.

Add these flags to the V4 command when running the V4.2 grammar candidate:

```powershell
--domain-grammar-correction true --domain-entity-file configs\domain_entities.yaml
```

See `docs/domain_grammar_correction_results.md` for the ablation, online hashes,
and unsafe-rule rollback notes.

## Experimental V5 Soft Segment Gate

`--enhancer-backend soft_segment_gate` keeps the original command-audio timeline
and attenuates low target-speaker similarity windows instead of concatenating
segments. It is implemented for V5/TSE pre-research only.

Small high-risk probes showed only weak gains, so this backend is not a default
submission path. Use it only for ablations and stress-eval experiments:

```powershell
--enhancer-backend soft_segment_gate --enhancer-apply-before-reject true --segment-gate-hop-s 0.6 --soft-gate-attenuation-db 9.0
```

See `docs/soft_gate_tse_probe_results.md` for the probe metrics and TSE trigger
recommendations.

## V5 Post-ASR Block Final Candidate

V5 adds an optional post-ASR block rule that only turns accepted samples into
rejections. It is the default profile used by `run_final.ps1`.

Current offline candidate:

```powershell
--post-asr-block-rule "text_len>=11 AND segment_mean_score<=0.28"
```

This requires `--segment-evidence true`. Full-A online verification reached CER
`0.396131` and RR `0.930380`; after the V12 text-only `5000/5000K`
normalization, V13 numeric normalization, and V14 conservative domain
corrections, the current code rerun reaches CER `0.394029` and RR `0.930380`
with no decision changes versus V13. On locked B stress, V5 reached CER
`0.741628` and RR
`0.874444`, significantly better than V2/V4.2 on paired tests. A negative
locked-B efficiency rerun kept RR unchanged and reduced duration from the
anomalous first-run `575.228s` to `162.129s`, so V5 remains the recommended final
B-oriented default. Keep V4.2 and V2 as rollback profiles.

See `docs/v14_full_a_regression_results.md` for the current V14 full-A rerun,
`docs/v13_full_a_regression_results.md` for the V13 numeric-normalization
rerun, `docs/v12_full_a_regression_results.md` for the V12 text-postprocess
rerun, and `docs/post_asr_block_results.md` for the original V5 search
commands, hashes, and slice metrics.

## V15 Gray-Zone, Denoise, And Efficiency Scaffold

The next optimization stage is intentionally offline-first. It adds fixed
pressure manifests and a lightweight denoise data-preparation tool without
changing `run_final.ps1` defaults:

```powershell
python -m src.build_grayzone_pressure_set --baseline-csv outputs\audit_rows_v14_domain_corrections.csv --common-csv outputs\common_error_samples.csv --hard-csv outputs\hard_error_samples_for_review.csv --output-csv outputs\grayzone_pressure_samples.csv --output-dir work\grayzone_pressure --summary-json outputs\grayzone_pressure_summary.json --max-total 260
python -m src.frontend_denoise --data-root datasetA --input-jsonl work\grayzone_pressure\all.jsonl --output-data-root work\denoise_wiener_agc_datasetA --output-jsonl work\denoise_wiener_agc\all.jsonl --mode wiener_agc --apply-to cmd --report-csv outputs\denoise_wiener_agc_prepare_report.csv --summary-json outputs\denoise_wiener_agc_prepare_summary.json
python -m src.runtime_audit --output-csv outputs\runtime_audit_v14.csv --summary-output outputs\runtime_audit_v14_summary.json
```

The first fixed pressure-set ablation has been completed with the existing
`v5_post_block` chain:

| Variant | Pressure CER | Pressure RR | Duration |
| --- | ---: | ---: | ---: |
| raw audio | 0.956307 | 0.469388 | 73.417s |
| `wiener_agc` command denoise | 0.966173 | 0.612245 | 76.680s |

`wiener_agc` improves rejection on this difficult subset but worsens positive
CER, so it remains research-only and must not be promoted to the default
submission path. See `docs/v15_denoise_ablation_results.md`.

An offline conditional-trigger replay then searched small denoise routing rules
using only raw online fields. The fixed next-validation candidate is:

```text
post_asr_blocked == true AND cmd_snr_db <= 10
```

On the same pressure set it triggered `6/260` samples, changed only 3 outputs,
reduced pressure CER from `0.956307` to `0.945736`, kept RR at `0.469388`, and
estimated runtime overhead at `2.41%`. This is still not wired into
`run_final.ps1`; it is a fixed candidate for full-A or independent-stress
validation only. See `docs/v15_conditional_denoise_trigger_results.md`.

The same fixed rule has now been replayed on full A by denoising only triggered
samples. It triggered `6/1838` samples, changed 3 outputs, improved CER from
`0.394029` to `0.392452`, kept RR at `0.930380`, and adds an estimated
`0.62%` runtime overhead. This remains offline evidence pending independent
stress validation. See `docs/v15_conditional_denoise_full_a_results.md`.

Locked-B stress fixed-rule replay has also been completed. It triggered
`21/1800` samples, changed 0 final outputs, kept CER at `0.741628`, kept RR at
`0.874444`, and adds an estimated `2.29%` runtime overhead. This passes the
no-regression stress gate but provides no stress gain, so default wiring still
remains unchanged. See `docs/v15_conditional_denoise_locked_b_results.md`.

A segment-evidence efficiency audit was also added. Across full A and locked-B
stress, `segment evidence` is called for every sample, while `text_len>=11`
post-block candidates are only `141/3638` rows. This shows theoretical room for
two-stage calculation, but it is not safe to skip today because the calibrated
model also depends on segment features. See
`docs/v15_segment_evidence_efficiency_audit.md`.

See `docs/v15_grayzone_denoise_efficiency_scaffold.md`. These commands prepare
local `outputs/` and `work/` artifacts; those directories are intentionally not
committed. Denoise or gray-zone rescue must not become default unless paired
CER/RR and runtime checks pass on the fixed manifests, full A, and stress sets.

## V5 Stress Eval

`src/build_stress_eval_set.py` builds a reproducible SNR/overlap stress set with
speech, white-noise, and steady-noise interference. The first V4.2 stress
baseline reached positive CER `0.858730` and negative RR `0.622222` on a small
90/90 split probe, confirming that hidden-B style conditions remain high risk.

See `docs/stress_eval_results.md` for construction commands, hashes, and
SNR/overlap breakdowns.

## Runtime Reports

`src.infer` can write a JSON runtime/resource report without changing inference
decisions:

```powershell
--runtime-report outputs\<run_name>_runtime.json
```

The report records row counts, CER/RR, total duration, average latency, command
audio RTF, ASR/enhancer/segment-evidence trigger counts, grammar edit counts,
CUDA peak memory, and process RSS when `psutil` is available. Use it on all
full-A and stress-eval runs that feed the final report.

## Final V4/V5 Report

The consolidated implementation and decision report is
`docs/final_v4_v5_implementation_report.md`. It records the current default
recommendation, rollback profiles, significance evidence, stress-eval risk, and
next manual decision points.

The final submission readiness audit is
`docs/final_submission_readiness_audit.md`. It is the current checklist for
hidden-test submission: keep `v5_post_block` fixed, run the packaged validation
command, and use `v42_balanced` then `v2_safe` only as rollback profiles.

Post-submission research ideas are separated into
`docs/future_version_roadmap.md`. That document is not a pre-submission tuning
plan; it records evidence requirements and hard stop conditions for future V6+
work.
