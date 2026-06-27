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
python -m src.infer --data-root datasetA --input-jsonl datasetA\neg.jsonl --output outputs\neg_empty.json --asr-backend empty --limit 20 --with-label
```

Run with FunASR after installing model dependencies:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_funasr.json --asr-backend funasr --with-label
python -m src.infer --data-root datasetA --input-jsonl datasetA\neg.jsonl --output outputs\neg_funasr.json --asr-backend funasr --speaker-backend funasr_campp --reject-threshold 0.50 --with-label
```

## Notes

- `label_oracle` is only for pipeline validation. Do not use it for leaderboard submission.
- Submission JSON follows the contest example and does not add RR or memory fields.
- `neg.jsonl` has non-unique numeric `id` values, so this code uses the command audio path as the submitted `id`.

## Current Best Local Profile

The strongest local profile so far is saved in `configs/final_sensevoice_campp.yaml`:

- ASR: `iic/SenseVoiceSmall`
- VAD: `fsmn-vad`
- Speaker rejection: FunASR CAM++
- Rejection threshold: `0.28`
- Optional command lexicon: `configs/commands_from_dev.txt`

Run on a labeled positive set:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_final.json --error-csv outputs\pos_final_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --reject-threshold 0.28 --command-lexicon-file configs\commands_from_dev.txt --with-label
```

Run on an unlabeled test set for submission:

```powershell
python -m src.infer --data-root <TEST_ROOT> --input-jsonl <TEST_JSONL> --output outputs\submission.json --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --reject-threshold 0.28 --command-lexicon-file configs\commands_from_dev.txt
```

Local A-set checkpoints:

| Profile | Positive CER | Negative RR | Duration |
| --- | ---: | ---: | ---: |
| Paraformer + CAM++ scores, no rejection | 0.400126 | - | 291.6s |
| SenseVoice + VAD, no rejection | 0.372056 | - | 123.7s |
| SenseVoice + VAD + dev command lexicon, no rejection (offline estimate) | 0.316548 | - | - |
| SenseVoice + VAD + CAM++ t=0.28 + lexicon | 0.460576 | - | 200.7s |
| SenseVoice + VAD + CAM++ t=0.28 on negatives | - | 0.896624 | 46.6s |

Threshold `0.28` is best under the current simple `0.4 * (1 - CER) + 0.4 * RR` objective. Use `0.24-0.26` if the priority is to reduce false rejection on positives.

## Experimental Speaker-Aware V2

Stage 1 of the optimization plan adds a gray-zone decision policy. The conservative
profile keeps the current `0.28` lower rejection boundary to avoid extra low-score
ASR cost, then applies domain grammar screening only in the `0.28-0.34` band.

The profile is documented in `configs/speaker_aware_v2.yaml`. Example:

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v2_gray.json --error-csv outputs\pos_v2_gray_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy gray_zone --gray-zone-low 0.28 --gray-zone-high 0.34 --gray-zone-domain-threshold 0.30 --command-lexicon-file configs\commands_from_dev.txt --with-label
```

The first broad gray-zone experiment (`0.18-0.34`) reached positive CER `0.463835`
and negative RR `0.909283`; it improved RR but was too slow and did not improve CER.

Stage 2 adds an experimental target-speaker segment gate. It splits the command
audio into short windows, scores each window against the wake audio, concatenates
the retained windows, and sends the gated audio to ASR. This is off by default
because it calls the speaker verifier multiple times per sample.

```powershell
python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v2_segment_gate_smoke.json --error-csv outputs\pos_v2_segment_gate_smoke_errors.csv --asr-backend label_oracle --speaker-backend light --decision-policy gray_zone --gray-zone-low 0.28 --gray-zone-high 0.34 --gray-zone-domain-threshold 0.30 --enhancer-backend segment_gate --segment-gate-threshold 0.28 --limit 5 --with-label
```
