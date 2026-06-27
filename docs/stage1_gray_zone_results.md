# Stage 1 Gray-Zone Decision Results

This note records the first full experiment after adding the `gray_zone` decision policy.

## Baselines

| Profile | Positive CER | Negative RR | Duration |
| --- | ---: | ---: | ---: |
| SenseVoice + VAD, no rejection | `0.372056` | - | `123.743s` |
| SenseVoice + VAD + CAM++ `t=0.28` + dev lexicon | `0.460576` | - | `200.653s` |
| SenseVoice + VAD + CAM++ `t=0.28` on negatives | - | `0.896624` | `46.609s` |

## Broad Gray-Zone Run

Command profile:

- `decision_policy=gray_zone`
- `gray_zone_low=0.18`
- `gray_zone_high=0.34`
- `gray_zone_domain_threshold=0.45`
- `command_lexicon_file=configs/commands_from_dev.txt`

Results:

| Split | Metric | Value | Duration |
| --- | --- | ---: | ---: |
| Positive | CER | `0.463835` | `795.980s` |
| Negative | RR | `0.909283` | `296.448s` |

Error composition:

- Positive rejected samples: `413/1364`.
- Negative rejected samples: `431/474`.
- Positive score bucket `0.28-0.34` had CER `0.5942` because `80/148` samples were rejected after ASR.
- Negative score bucket `0.28-0.34` improved RR because only `2/23` samples stayed non-empty.

## Conclusion

The broad gray-zone policy improves RR but is not a good default:

- Positive CER is slightly worse than the static `t=0.28` profile.
- Runtime increases sharply because many low-score samples now run ASR.
- Domain grammar is useful for rejecting borderline negatives, but it is too weak to recover target-speaker content by itself.

The default V2 config is therefore conservative: keep the proven `0.28` lower reject boundary, use domain screening only in the `0.28-0.34` band, and treat this as an RR-priority ablation rather than a final profile. The next meaningful improvement should be target-speaker segment gating or extraction, not more single-threshold tuning.

