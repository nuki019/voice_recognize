# -*- coding: utf-8 -*-
"""P2: SenseVoice CTC forced-align score of official wake_text on each wake track.

Cache wavs + pretrained SenseVoice only. Not B. Does not modify v5_post_block.
Only applied on Dataset A diagnostic cov=0 rows.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from funasr import AutoModel
from funasr.models.sense_voice.utils.ctc_alignment import ctc_forced_align

from src.multitrack_semantic_r3_gate_audit import read_jsonl

OUT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_phonetic_enroll_20260831")
R1 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION")
MODEL = Path(r"D:/XH-202615_submission_models_r2g3/sensevoice")
WAV = R1 / "global_tracks_r1/A_DOMAIN_R1_GLOBAL_TRACK_WAV_MANIFEST.jsonl"


def token_ids_for(tokenizer, text: str) -> list[int]:
    tokens = tokenizer.text2tokens(str(text or ""))
    ids = tokenizer.tokens2ids(tokens)
    flat: list[int] = []
    if ids and isinstance(ids[0], list):
        for part in ids:
            if part:
                flat.extend(part)
            else:
                flat.append(124)
    else:
        flat = [int(x) for x in ids if x is not None]
    # drop language/event query tokens if they leaked as leading specials
    return [int(x) for x in flat if int(x) >= 0]


def path_mean_logprob(log_probs: torch.Tensor, align: torch.Tensor, length: int) -> float:
    path = align[0, :length]
    gathered = log_probs[0, torch.arange(length, device=log_probs.device), path]
    finite = gathered[torch.isfinite(gathered)]
    if finite.numel() == 0:
        return -1e9
    return float(finite.mean().item())


def score_wav(bundle: dict, wav_path: str, wake_text: str) -> dict:
    tokenizer = bundle["tokenizer"]
    ids = token_ids_for(tokenizer, wake_text)
    if not ids:
        return {"ok": False, "reason": "empty_token_ids", "score": None}
    return score_wav_encoder(bundle, wav_path, ids)


def score_wav_encoder(bundle: dict, wav_path: str, ids: list[int]) -> dict:
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank

    sv = bundle["sv"]
    frontend = bundle["frontend"]
    device = bundle["device"]
    with torch.no_grad():
        return _score_wav_encoder_inner(sv, frontend, device, wav_path, ids)


def _score_wav_encoder_inner(sv, frontend, device, wav_path: str, ids: list[int]) -> dict:
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank

    audio_sample_list = load_audio_text_image_video(wav_path, fs=frontend.fs, audio_fs=16000, data_type="sound")
    speech, speech_lengths = extract_fbank(audio_sample_list, data_type="sound", frontend=frontend)
    speech = speech.to(device)
    speech_lengths = speech_lengths.to(device)
    language_query = sv.embed(torch.LongTensor([[0]]).to(device)).repeat(speech.size(0), 1, 1)
    event_emo_query = sv.embed(torch.LongTensor([[1, 2]]).to(device)).repeat(speech.size(0), 1, 1)
    speech = torch.cat((language_query, event_emo_query, speech), dim=1)
    speech_lengths = speech_lengths + 3
    encoder_out, encoder_out_lens = sv.encoder(speech, speech_lengths)
    if isinstance(encoder_out, tuple):
        encoder_out = encoder_out[0]
    logits = sv.ctc.log_softmax(encoder_out)
    # skip first 4 frames (lang/event queries), same as timestamp path
    t = int(encoder_out_lens[0].item())
    speech_logits = logits[:, 4:t, :]
    t_speech = speech_logits.size(1)
    if t_speech < 2 or len(ids) == 0:
        return {"ok": False, "reason": "too_short", "score": None, "n_ids": len(ids)}
    targets = torch.tensor([ids], dtype=torch.long, device=device)
    if targets.size(1) >= t_speech:
        targets = targets[:, : max(1, t_speech - 1)]
    align = ctc_forced_align(
        speech_logits.float(),
        targets,
        torch.tensor([t_speech], dtype=torch.long, device=device),
        torch.tensor([targets.size(1)], dtype=torch.long, device=device),
        blank=int(getattr(sv, "blank_id", 0)),
        ignore_id=int(getattr(sv, "ignore_id", -1)),
    )
    score = path_mean_logprob(speech_logits, align, t_speech)
    return {"ok": True, "score": score, "n_ids": int(targets.size(1)), "t": t_speech}


def main() -> None:
    started = time.perf_counter()
    cov0 = json.loads((OUT / "cov0_row_ids.json").read_text(encoding="utf-8"))
    census = {}
    with (OUT / "phonetic_coverage.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            census[row["row_id"]] = row
    wav_by_uid = {}
    for row in read_jsonl(WAV):
        if str(row.get("stream")) == "wake":
            wav_by_uid[str(row["global_track_uid"])] = str(row["wav_path"])

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModel(model=str(MODEL), device=device, disable_update=True, disable_pbar=True)
    bundle = {
        "sv": model.model,
        "tokenizer": model.kwargs.get("tokenizer") if hasattr(model, "kwargs") else getattr(model, "tokenizer", None),
        "frontend": model.kwargs.get("frontend") if hasattr(model, "kwargs") else getattr(model, "frontend", None),
        "device": device,
    }
    if bundle["tokenizer"] is None:
        bundle["tokenizer"] = getattr(model, "tokenizer", None)
    if bundle["frontend"] is None:
        bundle["frontend"] = getattr(model, "frontend", None)
    if bundle["tokenizer"] is None or bundle["frontend"] is None:
        # FunASR AutoModel stores these on inner objects
        bundle["tokenizer"] = getattr(model, "tokenizer", None) or getattr(model.model, "tokenizer", None)
        bundle["frontend"] = model.kwargs["frontend"] if isinstance(getattr(model, "kwargs", None), dict) else None
    if bundle["frontend"] is None:
        raise SystemExit(f"cannot find frontend on AutoModel attrs={dir(model)[:40]}")

    out_path = OUT / "P2_ctc_scores.jsonl"
    n_ok = n_fail = 0
    n_sep = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for i, rid in enumerate(cov0, start=1):
            row = census[rid]
            wake_text = row["wake_text"]
            scored = []
            for track in row["tracks"]:
                uid = track["uid"]
                wav = wav_by_uid.get(uid)
                rec = {"uid": uid, "wav": wav, "asr_text": track.get("asr_text")}
                if not wav:
                    rec.update({"ok": False, "reason": "missing_wav", "score": None})
                else:
                    try:
                        rec.update(score_wav(bundle, wav, wake_text))
                    except Exception as exc:  # noqa: BLE001
                        rec.update({"ok": False, "reason": type(exc).__name__, "error": str(exc)[:300], "score": None})
                scored.append(rec)
            ok_scores = [float(x["score"]) for x in scored if x.get("ok") and x.get("score") is not None]
            margin = (max(ok_scores) - min(ok_scores)) if len(ok_scores) >= 2 else 0.0
            if len(ok_scores) >= 2 and margin >= 0.05:
                n_sep += 1
            n_ok += sum(1 for x in scored if x.get("ok"))
            n_fail += sum(1 for x in scored if not x.get("ok"))
            handle.write(json.dumps({"row_id": rid, "wake_text": wake_text, "tracks": scored, "margin": margin}, ensure_ascii=False) + "\n")
            if i == 1 or i % 20 == 0:
                print({"done": i, "total": len(cov0), "ok": n_ok, "fail": n_fail, "sep": n_sep}, flush=True)

    receipt = {
        "artifact_type": "XH202615_R2G3_P2_CTC_SCORES",
        "status": "P2_COV0_SCORED",
        "n_rows": len(cov0),
        "n_ok_tracks": n_ok,
        "n_fail_tracks": n_fail,
        "n_margin_ge_0_05": n_sep,
        "device": device,
        "runtime_seconds": time.perf_counter() - started,
        "b_score_claimed": False,
    }
    (OUT / "P2_CTC_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
