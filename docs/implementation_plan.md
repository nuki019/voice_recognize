# XH-202615 Implementation Plan

## Current Baseline

- Data reader for `pos.jsonl` and `neg.jsonl`
- Submission JSON writer using command audio path as stable `id`
- Local CER and RR evaluation
- Pluggable ASR backends: `label_oracle`, `empty`, `funasr`
- Pluggable speaker backends: `none`, lightweight spectral score
- Error CSV for threshold analysis

## Next Milestones

1. Install CUDA PyTorch and FunASR.
2. Run ASR-only baseline on `pos.jsonl`.
3. Add CAM++ or WeSpeaker speaker verification.
4. Generate `pos` and `neg` error CSVs, then search rejection thresholds.
5. Add gray-zone decision and domain text normalization.
6. Package final `infer.py`, model weights, and usage documentation.

## Submission Notes

- FAQ says RR and memory fields are not required in JSON.
- Positive samples are evaluated by CER only.
- Negative samples are evaluated by RR only.
- Final ranking uses test B plus code/runtime verification.
- Keep logs for total duration, average RTF, and GPU memory even though they are not submitted in JSON.
