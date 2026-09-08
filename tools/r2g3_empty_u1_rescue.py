"""U1 short-window enroll on champion-empty rows with frozen G3 < 0.36.

Purpose: see if the online rescue rule leaks extra false accepts on the
remaining empty negatives. Writes a new directory only.

Does not modify v5_post_block. Not Dataset B.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from src.domain_grammar import correct_domain_text, score_domain_command
from src.speaker import FunASRSpeakerVerifier
from tools.r2g3_funasr_nano_track_smoke import _track_wav
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G3_ROWS,
    TRACE,
    eval_pred,
    is_junk_track_text,
    nonempty,
    orig_score,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_hard_reject_12s_step_ab import command_prototypes, load_campp_map, load_manifests, wake_bin, wake_units
from tools.r2g3_keep_trying_replay import BASE_PRED, OUT, load_pred, decide, CHAMPION_ERR, write_pred
from tools.r2g3_wake_window_retry import (
    BINS,
    BACKEND,
    OUT as WAKE_OUT,
    embed_wav,
    load_separator,
    max_cosine,
    ola,
    pad_window,
    window_starts,
)

SCORE_PATH = OUT / "empty_orig036_u1_scores.jsonl"
GRAY_SCORE_PATH = OUT / "empty_gray_u1_scores.jsonl"
PRED_BEST = OUT / "gated_u1_orig036_cover055_predictions.jsonl"


def cover(text: str) -> bool:
    return nonempty(text) and not is_junk_track_text(text) and float(score_domain_command(text).score) >= 0.55


def load_cached_fr() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in (
        "hard29_firered/raw.jsonl",
        "hard40_rest_firered/raw.jsonl",
        "watch11_firered/raw.jsonl",
        "empty_neg_firered/raw.jsonl",
        "empty_gray_firered/raw.jsonl",
    ):
        path = OUT / rel
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            out[row["row_id"]] = row.get("text") or ""
    return out


def existing_u1() -> dict[str, float]:
    scores: dict[str, float] = {}
    for name in ("S02_L_scores.jsonl", "S02_M_scores.jsonl"):
        path = WAKE_OUT / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("score_best") is not None:
                scores[row["row_id"]] = float(row["score_best"])
    for path in (SCORE_PATH, GRAY_SCORE_PATH):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("score_best") is not None:
                scores[row["row_id"]] = float(row["score_best"])
    return scores


def worklist(band: str = "orig036") -> list[dict]:
    g3 = _load_rows(G3_ROWS)
    traces = _load_jsonl(TRACE)
    manifests = load_manifests()
    base = load_pred(BASE_PRED)
    rows = []
    for row_id, text in base.items():
        if nonempty(text):
            continue
        old = orig_score(traces[row_id])
        if old is None:
            continue
        if band == "orig036":
            if old >= 0.36:
                continue
        elif band == "gray":
            if not (0.36 <= old < 0.45):
                continue
        else:
            raise ValueError(band)
        sample_id = traces[row_id]["sample_id"]
        man = manifests[sample_id]
        wake_text = man.get("wake_text") or ""
        rows.append(
            {
                "row_id": row_id,
                "sample_id": sample_id,
                "class": g3[row_id]["class"],
                "orig_score": old,
                "wake_bin": wake_bin(wake_units(wake_text)),
                "wake_audio_path": man["wake_audio_path"],
            }
        )
    rows.sort(key=lambda item: item["row_id"])
    return rows


def score_missing(rows: list[dict], score_path: Path) -> None:
    have = existing_u1()
    missing = [row for row in rows if row["row_id"] not in have]
    print(f"u1 have={len(have)} missing={len(missing)}", flush=True)
    if not missing:
        return
    os.environ.setdefault("MODELSCOPE_CACHE", str(Path(r"D:/XH-202615_submission_models_r2g3") / "models"))
    sample_ids = {row["sample_id"] for row in missing}
    banks = command_prototypes(sample_ids, load_campp_map())
    separator = load_separator()
    verifier = FunASRSpeakerVerifier(model="cam++", device="cuda")
    t0 = time.time()
    score_path.parent.mkdir(parents=True, exist_ok=True)
    with score_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(missing, start=1):
            logical, hop = BINS[row["wake_bin"]]
            audio, _sr = sf.read(row["wake_audio_path"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = np.asarray(audio, dtype=np.float32)
            starts = window_starts(len(audio), logical, hop)
            chunks = []
            for start in starts:
                logical_chunk = pad_window(audio, start, logical)
                padded = np.zeros(BACKEND, dtype=np.float32)
                padded[:logical] = logical_chunk
                chunks.append(padded)
            batch = np.stack(chunks).astype(np.float32)
            separated = separator.separate(batch)[:, :, :logical]
            energies = np.sqrt(np.mean(separated * separated, axis=2) + 1e-12)
            chosen = [int(np.argmax(energies[i])) for i in range(len(starts))]
            recon = ola(separated, starts, chosen, len(audio))
            other = ola(separated, starts, [1 - k for k in chosen], len(audio))
            bank = banks.get(row["sample_id"]) or []
            best = None
            nums = [
                max_cosine(embed_wav(verifier, recon), bank),
                max_cosine(embed_wav(verifier, other), bank),
            ]
            nums = [value for value in nums if value is not None]
            if nums:
                best = float(max(nums))
            rec = {
                **row,
                "score_best": best,
                "index": index,
                "remaining_total": len(missing),
                "elapsed_s": round(time.time() - t0, 1),
            }
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(missing):
                print(f"u1 {index}/{len(missing)} {row['row_id']} {row['class']} best={best}", flush=True)


def transcribe_needed(pass_ids: list[str], raw_dir: Path) -> dict[str, str]:
    cached = load_cached_fr()
    need = [row_id for row_id in pass_ids if row_id not in cached]
    print(f"firered cached={len(cached)} need={len(need)}", flush=True)
    if not need:
        return cached
    from tools.r2g3_tsasr_smoke import _load_firered

    feats = _load_jsonl(FEAT)
    firered = _load_firered()
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / "raw.jsonl").open("a", encoding="utf-8") as handle:
        for index, row_id in enumerate(need, start=1):
            wav = _track_wav(feats[row_id])
            record = {"row_id": row_id, "wav": wav, "status": "ok"}
            try:
                text = firered.transcribe(Path(wav)) if wav and Path(wav).is_file() else ""
                record["text"] = text or ""
                cached[row_id] = record["text"]
            except Exception as exc:
                record["status"] = "error"
                record["error"] = str(exc)
                cached[row_id] = ""
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"fr {index}/{len(need)} {row_id} {(cached.get(row_id) or '')[:36]}", flush=True)
    return cached


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--band", choices=("orig036", "gray"), default="orig036")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    rows = worklist(args.band)
    print(
        f"band={args.band} worklist {len(rows)} pos={sum(1 for r in rows if r['class']=='positive')} "
        f"neg={sum(1 for r in rows if r['class']=='negative')}",
        flush=True,
    )
    score_path = SCORE_PATH if args.band == "orig036" else GRAY_SCORE_PATH
    score_missing(rows, score_path)
    u1 = existing_u1()
    pass_rows = [row for row in rows if (u1.get(row["row_id"]) or 0) >= 0.45]
    print(
        f"U1>=0.45 n={len(pass_rows)} pos={sum(1 for r in pass_rows if r['class']=='positive')} "
        f"neg={sum(1 for r in pass_rows if r['class']=='negative')}",
        flush=True,
    )
    raw_dir = OUT / ("empty_neg_firered" if args.band == "orig036" else "empty_gray_firered")
    fr = transcribe_needed([row["row_id"] for row in pass_rows], raw_dir)
    start = OUT / "empty_u1_cover_no_actemp_no_xiangting_predictions.jsonl"
    base = load_pred(start if start.exists() else BASE_PRED)
    pred = dict(base)
    filled_pos = filled_neg = 0
    for row in pass_rows:
        text = fr.get(row["row_id"]) or ""
        if not cover(text):
            continue
        pred[row["row_id"]] = correct_domain_text(text).text
        if row["class"] == "positive":
            filled_pos += 1
        else:
            filled_neg += 1
    metrics = eval_pred(g3, pred)
    name = f"empty_{args.band}_u1_cover"
    body = {
        "name": name,
        "band": args.band,
        "worklist": len(rows),
        "u1_ge_045": len(pass_rows),
        "filled_pos": filled_pos,
        "filled_neg": filled_neg,
        "decision": decide(metrics),
        "delta_error_chars": CHAMPION_ERR - int(metrics["error_chars"]),
        **metrics,
    }
    write_pred(name, pred)
    (OUT / f"{name}_EVAL.json").write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(body, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
