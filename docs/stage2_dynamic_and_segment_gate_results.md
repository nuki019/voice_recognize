# Stage 2 Dynamic Decision and Segment-Gate Results

This note records the second implementation pass after Stage 1 gray-zone
experiments. The goal was to test whether target-speaker segment gating and a
calibrated dynamic decision policy can reduce false rejection without losing RR.

## Implemented Changes

- Added `decision_policy=calibrated_dynamic`.
- Added expanded domain grammar signals for device, action, unit, scene, media,
  and life/QA-style commands.
- Added `lexicon_apply_stage=after_decision` so the dev-label lexicon can correct
  accepted text without deciding whether a negative sample is accepted.
- Added segment-gate rescue controls:
  - `enhancer_apply_before_reject`
  - `enhancer_min_speaker_score`
  - `enhancer_max_speaker_score`
  - `enhancer_score_mode`
  - `segment_gate_empty_action`
  - `segment_gate_fallback_kept_ratio`
- Added `dynamic_low_rescue_min_speaker_score` to avoid accepting low-score
  negative samples that ASR happens to decode as valid commands.
- Added optional lightweight audio quality diagnostics and gates:
  - `audio_quality_features`
  - `dynamic_min_duration_s`
  - `dynamic_max_duration_s`
  - `dynamic_min_speech_ratio`
  - `dynamic_low_score_min_speech_ratio`
  - `dynamic_min_cmd_rms`
  - `dynamic_min_snr_db`
  - `dynamic_min_rms_ratio`
  - `dynamic_max_clipped_ratio`

## Segment-Gate Probe

Probe set:

- 40 positive samples near the static CAM++ rejection boundary.
- 40 negative high-risk samples near or above the static CAM++ rejection boundary.

Configuration:

- `decision_policy=gray_zone`
- `gray_zone_low=0.28`
- `gray_zone_high=0.34`
- `enhancer_backend=segment_gate`
- `enhancer_apply_before_reject=true`
- `enhancer_score_mode=max_segment`
- `segment_gate_threshold=0.28`
- `segment_gate_empty_action=reject`

Results:

| Split | Result |
| --- | ---: |
| Positive probe CER | `0.961089` |
| Negative probe RR | `0.550000` |

Diagnosis:

- Positive probe samples had useful ASR-only text, but the current fixed-window
  gate removed too much target speech.
- Negative probe samples were often accepted after max-segment scoring lifted
  the effective speaker score.
- Conclusion: current `segment_gate` is useful as an explainable ablation, but it
  should not be a default profile. The next target-speaker extraction step should
  use VAD-aligned segments or a real TSE/separation model instead of blind
  fixed-window concatenation.

## Calibrated Dynamic Full Run

Configuration:

- `decision_policy=calibrated_dynamic`
- `gray_zone_low=0.18`
- `gray_zone_high=0.38`
- `dynamic_gray_domain_threshold=0.25`
- `dynamic_high_domain_threshold=0.0`
- `dynamic_low_domain_threshold=0.45`
- `dynamic_allow_low_score_rescue=true`
- `dynamic_low_rescue_min_speaker_score=0.0`
- `lexicon_apply_stage=after_decision`
- `enhancer_backend=none`

Results:

| Split | Metric | Value | Duration |
| --- | --- | ---: | ---: |
| Positive | CER | `0.330425` | `447.659s` |
| Negative | RR | `0.683544` | `474.279s` |

Diagnosis:

- Positive CER improved substantially versus both ASR-only `0.372056` and static
  `SenseVoice+CAM++ t=0.28+lexicon` `0.460576`.
- Negative RR collapsed because unrestricted low-score rescue accepted many
  negative samples with very low or even negative CAM++ scores when ASR produced
  command-like text.
- The raw-ASR CSV from this run is valuable for offline threshold replay.

## Offline Replay From Dynamic CSV

Using:

- `outputs/pos_dynamic_calibrated_full_errors.csv`
- `outputs/neg_dynamic_calibrated_full_errors.csv`

Best replay candidates show the tradeoff:

| Constraint | Positive CER | Negative RR | Notes |
| --- | ---: | ---: | --- |
| `RR >= 0.896624` | about `0.445858` | about `0.898734` | Recommended default; improves CER vs static `0.460576` while preserving RR. |
| `RR >= 0.92` | about `0.468461` | about `0.921941` | RR-priority profile; CER is worse than static. |
| Unrestricted low-score rescue | `0.330425` | `0.683544` | Not acceptable for final submission. |

The best balanced replay profile near the current default is:

```yaml
decision_policy: calibrated_dynamic
gray_zone_low: 0.22
gray_zone_high: 0.38
dynamic_gray_domain_threshold: 0.30
dynamic_high_domain_threshold: 0.0
dynamic_low_domain_threshold: 0.65
dynamic_allow_low_score_rescue: true
dynamic_low_rescue_min_speaker_score: 0.14
dynamic_max_command_chars: 60
dynamic_min_unique_char_ratio: 0.30
dynamic_repetitive_min_chars: 12
lexicon_apply_stage: after_decision
enhancer_backend: none
```

Replay estimate:

- Positive CER about `0.445858`
- Negative RR about `0.898734`

An RR-priority alternative from the focused search is:

```yaml
gray_zone_low: 0.26
gray_zone_high: 0.34
dynamic_gray_domain_threshold: 0.30
dynamic_high_domain_threshold: 0.25
dynamic_low_domain_threshold: 0.65
dynamic_low_rescue_min_speaker_score: 0.16
```

Replay estimate:

- Positive CER about `0.474453`
- Negative RR about `0.930380`

This is not yet a final competitive profile, but it is a safer default than
unrestricted rescue and gives a reproducible starting point for calibration.

## Default V2 Full A Verification

The replay estimate was followed by a real full A run with the default
`configs/speaker_aware_v2.yaml` profile:

```yaml
decision_policy: calibrated_dynamic
gray_zone_low: 0.22
gray_zone_high: 0.38
dynamic_gray_domain_threshold: 0.30
dynamic_high_domain_threshold: 0.0
dynamic_low_domain_threshold: 0.65
dynamic_allow_low_score_rescue: true
dynamic_low_rescue_min_speaker_score: 0.14
dynamic_max_command_chars: 60
dynamic_min_unique_char_ratio: 0.30
lexicon_apply_stage: after_decision
enhancer_backend: none
```

Results:

| Split | Metric | Value | Duration |
| --- | --- | ---: | ---: |
| Positive | CER | `0.402019` | `319.412s` |
| Negative | RR | `0.898734` | `59.902s` |

Decision distribution:

| Split | Key count |
| --- | ---: |
| Positive rejected | `341/1364` |
| Negative false accepts | `48/474` |
| Positive below rescue floor | `138` |
| Positive gray rejects for low domain score | `126` |
| Negative gray accepts | `24` |
| Negative high-score accepts | `15` |
| Negative low-score domain rescues | `9` |

Speaker-score buckets:

| Bucket | Positive n | Positive rejected | Positive CER | Negative n | Negative false accepts | Negative RR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<0.14` | 138 | 138 | `1.000000` | 293 | 0 | `1.000000` |
| `0.14-0.22` | 105 | 69 | `0.647577` | 89 | 9 | `0.898876` |
| `0.22-0.28` | 126 | 48 | `0.462366` | 43 | 12 | `0.720930` |
| `0.28-0.38` | 251 | 81 | `0.400824` | 34 | 12 | `0.647059` |
| `>=0.38` | 744 | 5 | `0.264276` | 15 | 15 | `0.000000` |

Conclusion:

- Default V2 improves positive CER versus static CAM++ `0.460576` while barely
  preserving the static negative RR baseline `0.896624`.
- It still trails ASR-only CER `0.372056` because speaker filtering clears many
  true positive commands.
- The remaining error is not a simple threshold problem: the `>=0.38` negative
  bucket contains only 15 samples, but all 15 are false accepts. These need a
  stronger second-stage speaker/target-speaker check or a calibrated text/audio
  policy, not just a higher single threshold.

## Audio Quality Diagnostics

The next low-risk fusion step from the full-chain proposal was to expose audio
quality features. The implementation computes:

- command duration
- command RMS and peak
- command speech-ratio proxy from short-frame RMS
- clipped-sample ratio
- estimated SNR from active/noise frame RMS percentiles
- the same wake-audio features plus command/wake RMS ratio

Smoke tests:

| Test | Result |
| --- | ---: |
| `label_oracle` positive with quality fields | CER `0.000000` |
| `empty` negative with quality fields | RR `1.000000` |
| forced `dynamic_min_speech_ratio=0.6` | quality gate triggered `dynamic_high_reject_low_speech_ratio` |

Offline quality analysis on the default V2 full A outputs showed that hard
quality thresholds are not safe defaults:

| Group | cmd speech ratio median | cmd RMS median | SNR median |
| --- | ---: | ---: | ---: |
| Positive accepted | `0.3780` | `0.0326` | `13.6576` |
| Positive rejected | `0.3347` | `0.0197` | `12.2960` |
| Negative false accepted | `0.3776` | `0.0248` | `14.6714` |
| Negative rejected | `0.4694` | `0.0188` | `17.1591` |

Example single-feature filters:

| Filter | Blocks false accepts | Blocks accepted positives |
| --- | ---: | ---: |
| `cmd_speech_ratio >= 0.12` | `2/48` | `57/1023` |
| `cmd_speech_ratio >= 0.18` | `4/48` | `136/1023` |
| `cmd_rms >= 0.006` | `14/48` | `181/1023` |
| `cmd_snr_db >= 10` | `4/48` | `172/1023` |

Focused replay with `--use-quality-gates` on the enriched full A CSV completed in
about 12 seconds. The best candidate still did not enable any quality gate:

```yaml
gray_zone_low: 0.26
gray_zone_high: 0.34
dynamic_gray_domain_threshold: 0.30
dynamic_high_domain_threshold: 0.25
dynamic_low_domain_threshold: 0.65
dynamic_low_rescue_min_speaker_score: 0.16
dynamic_max_command_chars: 60
dynamic_min_cmd_rms: null
dynamic_min_speech_ratio: null
dynamic_min_snr_db: null
```

Replay metrics:

- Positive CER `0.474979`
- Negative RR `0.930380`
- Positive rejects `536`
- Negative false accepts `33`

Conclusion:

- Keep quality fields for diagnostics, replay search, and future calibrated
  policies.
- Do not enable hard quality thresholds in the default config yet.
- The next practical fusion step should be calibrated feature combinations or a
  VAD-aligned target-speaker gate, not standalone RMS/SNR/speech-ratio gates.

## Stage 3 Segment Evidence

Stage 3 implements the VAD/energy-aligned target-speaker evidence path proposed
after the full A verification. It differs from the earlier `segment_gate`:

- it does not concatenate or rewrite audio for ASR;
- it detects continuous active speech regions with short-frame RMS;
- it scores each speech region against the wake audio with the configured speaker
  backend;
- it writes segment evidence fields into the error CSV;
- it can optionally gate dynamic decisions when `dynamic_min_segment_*`
  parameters are provided.

New fields:

| Field | Meaning |
| --- | --- |
| `segment_count` | detected speech regions after padding/merge |
| `segment_scored_count` | regions actually scored by speaker verifier |
| `segment_speech_ratio` | detected speech duration divided by command duration |
| `segment_max_score` | strongest target-speaker evidence |
| `segment_top2_mean_score` | mean of top two segment speaker scores |
| `segment_kept_ratio` | ratio of segments above `segment_evidence_keep_threshold` |
| `segment_kept_speech_ratio` | duration ratio of kept target-like segments |
| `segment_fallback_used` | whether missing segment evidence was filled by the full-audio speaker score |

Smoke tests:

| Test | Result |
| --- | ---: |
| `label_oracle` positive with `speaker_backend=light` and `segment_evidence=true` | CER `0.000000` |
| `empty` negative with `speaker_backend=light` and `segment_evidence=true` | RR `1.000000` |
| forced `dynamic_min_segment_max_score=0.99` | triggered `dynamic_high_reject_low_segment_max_score` |
| `search_decision_policy --use-segment-evidence` on smoke CSV | completed and wrote search CSV |

The smoke tests use the lightweight spectral speaker backend only to verify the
pipeline. They are not evidence that segment scores separate positive and
negative samples. The next required experiment is a real CAM++ full A evidence
run followed by replay search.

### CAM++ Full A Evidence Run

Configuration:

- `speaker_backend=funasr_campp`
- `segment_evidence=true`
- `audio_quality_features=true`
- default V2 calibrated dynamic decision parameters
- no `dynamic_min_segment_*` hard gate enabled

Results:

| Split | Metric | Value | Duration |
| --- | --- | ---: | ---: |
| Positive | CER | `0.402019` | `240.562s` |
| Negative | RR | `0.898734` | `147.673s` |

The metrics match V2 because this run only records evidence and does not change
the decision policy.

Evidence distribution:

| Group | `segment_max_score` median | `segment_max_score` p90 | Missing segment score |
| --- | ---: | ---: | ---: |
| Positive accepted | `0.2575` | `0.4847` | - |
| Positive rejected | `0.0445` | `0.2737` | - |
| Negative false accepted | `0.1419` | `0.3092` | - |
| Negative rejected | `0.0625` | `0.2028` | - |
| All positives | - | - | `409/1364` |
| All negatives | - | - | `69/474` |

Focused replay with `--use-segment-evidence` did not select any segment evidence
hard gate. The best replay candidate remained the RR-priority non-segment
profile:

- Positive CER `0.474979`
- Negative RR `0.930380`
- Positive rejects `536`
- Negative false accepts `33`

Post-hoc segment gates were also checked by applying `segment_max_score`
thresholds only to selected accepted-sample groups:

| Scope | Best checked threshold | CER | RR | Note |
| --- | ---: | ---: | ---: | --- |
| all accepted samples | `0.10` | `0.559853` | `0.943038` | Too much positive damage |
| low-score rescue only | `0.18` | `0.420179` | `0.913502` | Better RR, but objective below current V2 |
| gray + low accepted | `0.10` | `0.469364` | `0.926160` | RR gain with large CER loss |
| high-score accepted only | `0.10` | `0.492380` | `0.915612` | Cannot fix high-score negatives cheaply |

Conclusion:

- Segment evidence is diagnostically useful: false-accepted negatives have lower
  median segment evidence than accepted positives.
- Hard segment thresholds are not yet a good default because many valid positives
  have no detected segment or low segment score.
- The next implementation should improve evidence recall before using it as a
  gate: tune energy segmentation, score more low-energy speech regions, or add
  ERes2NetV2/CAM++ score fusion.

## Next Actions

1. Rerun full A with the V3.1 recall profile: `segment_evidence_min_rms=0.001`,
   `segment_evidence_threshold_ratio=1.8`, `segment_evidence_min_segment_s=0.18`,
   `segment_evidence_merge_gap_s=0.25`, `segment_evidence_pad_s=0.12`, and
   `segment_evidence_fallback_full_score=true`.
2. Add ERes2NetV2/CAM++ score fusion for the 0.14-0.38 speaker-score band before
   further relaxing low-score rescue.
3. Use `search_decision_policy.py --use-quality-gates` on enriched CSV files
   when testing calibrated combinations.
4. Keep `commands_from_dev.txt` as an ablation-only correction resource; do not
   use it as the acceptance signal for hidden B.

## Stage 3.1 Segment Evidence Recall Patch

The first CAM++ full A evidence run showed that hard segment thresholds are not
ready because segment scores were missing for `409/1364` positive samples and
`69/474` negative samples. Before adding new rejection rules, the evidence
extractor was changed to improve recall:

- default energy segmentation changed from `min_rms=0.002`,
  `threshold_ratio=2.2`, `min_segment_s=0.25`, `merge_gap_s=0.18`,
  `pad_s=0.08` to `min_rms=0.001`, `threshold_ratio=1.8`,
  `min_segment_s=0.18`, `merge_gap_s=0.25`, `pad_s=0.12`;
- when no segment is detected, the extractor can reuse the already-computed
  full-audio CAM++ score as fallback evidence;
- the CSV now records `segment_fallback_used` so replay experiments can exclude
  or separately calibrate fallback evidence.

A no-speaker-model segmentation probe on the full A audio showed the expected
coverage improvement:

| Profile | Positive no-segment | Negative no-segment | Positive median speech ratio | Negative median speech ratio |
| --- | ---: | ---: | ---: | ---: |
| Old V3 defaults | `409/1364` | `69/474` | `0.269` | `0.381` |
| V3.1 recall profile | `59/1364` | `5/474` | `0.594` | `0.693` |

This is not yet a metric improvement by itself. It is a prerequisite for the
next CAM++ evidence run and replay search because segment gates should not be
calibrated on a feature that is absent for many valid positives.

### V3.1 CAM++ Full A Evidence Run

Configuration:

- `speaker_backend=funasr_campp`
- V3.1 recall profile and `segment_evidence_fallback_full_score=true`
- default V2 calibrated dynamic decision parameters
- no gray/high-score segment hard gate

Results:

| Split | Metric | Value | Duration |
| --- | --- | ---: | ---: |
| Positive | CER | `0.402019` | `264.276s` |
| Negative | RR | `0.898734` | `85.440s` |

The metric values again match V2 because the first V3.1 run only changed
evidence extraction. The useful change is coverage:

| Split | `segment_fallback_used` | Main scored-count distribution |
| --- | ---: | --- |
| Positive | `59/1364` | `1:1113`, `2:218`, `3:29`, `4:4` |
| Negative | `5/474` | `1:320`, `2:118`, `3:30`, `4:5`, `5:1` |

The updated `segment_max_score` distribution separates the groups better than
the old run, but still overlaps:

| Group | `segment_max_score` median | `segment_max_score` p90 |
| --- | ---: | ---: |
| Positive accepted | `0.3895` | `0.5429` |
| Positive rejected | `0.1636` | `0.3408` |
| Negative false accepted | `0.2693` | `0.4304` |
| Negative rejected | `0.0884` | `0.2231` |

Focused replay with the expanded segment grid found an RR-priority candidate:

```yaml
gray_zone_low: 0.22
gray_zone_high: 0.34
dynamic_gray_domain_threshold: 0.30
dynamic_high_domain_threshold: 0.25
dynamic_low_domain_threshold: 0.65
dynamic_low_rescue_min_speaker_score: 0.12
dynamic_low_min_segment_max_score: 0.12
```

Replay metrics:

- Positive CER `0.462994`
- Negative RR `0.919831`
- Positive rejects `509`
- Negative false accepts `38`

A less aggressive low-score-rescue-only gate on the current V2 defaults gives a
smaller but cleaner RR lift:

- `dynamic_low_min_segment_max_score=0.12`
- Positive CER `0.406013`
- Negative RR `0.907173`
- Positive rejects `347`
- Negative false accepts `44`

Recommended use:

- Keep V2 as the balanced default when CER is the priority.
- Use V3.1 low-score segment gating as an RR-stability profile when hidden-B
  negative rejection risk is more important than a small CER regression.
- Do not gate gray/high-score paths yet; the overlap is still too large.
