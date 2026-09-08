"""Step A CPU census + Step B energy-centered 1.2s CAM++ smoke.

Does not modify v5_post_block. Writes under a new 20260828 diagnostic root.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from src.domain_grammar import score_domain_command
from src.metrics import normalize_text
from src.multitrack_a_domain_r1_command_match import _cosine, _prototype
from src.speaker import FunASRSpeakerVerifier
import tools.r2g3_gray_firered_replay as m

OUT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_wake_12s_enroll_20260828")
ASSOC = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/association_r1/A_DOMAIN_R1_GLOBAL_TRACK_MANIFEST.jsonl")
ENROLL = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl")
CAMPP_RECEIPT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/acoustic_tracks_r1/embeddings/campp/EMBEDDING_RECEIPT.json")
MANIFESTS = [
    Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"),
    Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"),
]
CROP_SAMPLES = 19200
SR = 16000


def wake_units(text: str) -> int:
    han = re.findall(r"[\u4e00-\u9fff]", text or "")
    latin = re.findall(r"[A-Za-z]+", text or "")
    return len(han) + sum(max(1, round(len(token) / 3)) for token in latin)


def wake_bin(n: int) -> str:
    if n <= 2:
        return "S"
    if n == 3:
        return "M"
    return "L"


def nonempty(text: str | None) -> bool:
    return bool(normalize_text(text or ""))


def load_jsonl_map(path: Path, key: str) -> dict:
    out = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            out[obj[key]] = obj
    return out


def load_manifests() -> dict[str, dict]:
    out = {}
    for path in MANIFESTS:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                obj = json.loads(line)
                out[obj["sample_id"]] = obj
    return out


def energy_center_crop(audio: np.ndarray, crop: int = CROP_SAMPLES) -> tuple[np.ndarray, int]:
    if audio.size <= crop:
        pad = np.zeros(crop, dtype=np.float32)
        pad[: audio.size] = audio.astype(np.float32)
        return pad, 0
    win = 400
    sq = np.convolve(audio.astype(np.float64) ** 2, np.ones(win) / win, mode="same")
    peak = int(np.argmax(sq))
    start = max(0, min(audio.size - crop, peak - crop // 2))
    return audio[start : start + crop].astype(np.float32), start


def first_2s(audio: np.ndarray) -> np.ndarray:
    n = min(audio.size, 32000)
    out = np.zeros(32000, dtype=np.float32)
    out[:n] = audio[:n].astype(np.float32)
    return out


def summarize(rows: list[dict], prefix: str) -> dict:
    scores = [row["orig_score"] for row in rows if row["orig_score"] is not None]
    w2 = [row["w2_score"] for row in rows if row["w2_score"] is not None]
    return {
        "n": len(rows),
        "carrier_gt0": sum(1 for row in rows if (row["carrier_count"] or 0) > 0),
        "g1_nonempty": sum(1 for row in rows if row["g1_nonempty"]),
        "orig_ge_045": sum(1 for row in rows if row["orig_score"] is not None and row["orig_score"] >= 0.45),
        "w2_ge_045": sum(1 for row in rows if row["w2_score"] is not None and row["w2_score"] >= 0.45),
        "orig_median": None if not scores else float(np.median(scores)),
        "w2_median": None if not w2 else float(np.median(w2)),
        "bins": dict(Counter(row["wake_bin"] for row in rows)),
        "prefix": prefix,
    }


def step_a() -> dict:
    g3 = m._load_rows(m.G3_ROWS)
    g1 = m._load_rows(m.G1_ROWS)
    traces = m._load_jsonl(m.TRACE)
    feats = m._load_jsonl(m.FEAT)
    hyps = m._load_jsonl(m.HYP)
    w2 = m._load_jsonl(m.W2_TRACE)
    pred = m.build_pred(g3, g1, traces, feats, hyps, w2)
    enroll = load_jsonl_map(ENROLL, "sample_id")
    manifests = load_manifests()
    rows = []
    for row_id, row in g3.items():
        sample_id = traces[row_id]["sample_id"]
        text = pred[row_id]
        empty = not nonempty(text)
        wake_text = manifests[sample_id].get("wake_text") or ""
        n_units = wake_units(wake_text)
        g1_text = g1[row_id]["prediction_text"]
        rec = {
            "row_id": row_id,
            "sample_id": sample_id,
            "class": row["class"],
            "currently_empty": empty,
            "orig_score": m.orig_score(traces[row_id]),
            "w2_score": m.w2_score(w2[row_id]),
            "adj": m.adjacent(feats[row_id]),
            "g1_nonempty": nonempty(g1_text),
            "g1_domain": None if not nonempty(g1_text) else float(score_domain_command(g1_text).score),
            "carrier_count": int((enroll.get(sample_id) or {}).get("carrier_bank_size") or 0),
            "wake_units": n_units,
            "wake_bin": wake_bin(n_units),
            "wake_audio_path": manifests[sample_id]["wake_audio_path"],
        }
        rows.append(rec)

    leftover_pos = [row for row in rows if row["class"] == "positive" and row["currently_empty"]]
    hard = [row for row in leftover_pos if not row["g1_nonempty"]]
    empty_neg = [row for row in rows if row["class"] != "positive" and row["currently_empty"]]
    sensitive_neg = [
        row
        for row in empty_neg
        if row["orig_score"] is not None and row["orig_score"] >= 0.36
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    table_path = OUT / "step_a_contrast_table.jsonl"
    with table_path.open("w", encoding="utf-8") as handle:
        for row in leftover_pos + sensitive_neg:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "artifact_type": "XH202615_R2G3_12S_STEP_A_CENSUS",
        "leftover_pos": summarize(leftover_pos, "leftover_pos"),
        "hard_no_g1": summarize(hard, "hard"),
        "empty_neg": summarize(empty_neg, "empty_neg"),
        "sensitive_neg_score_ge_036": summarize(sensitive_neg, "sensitive_neg"),
        "table_path": str(table_path),
        "note": "CPU only. New window must raise hard carrier_count and not push sensitive_neg over 0.45 in batches.",
    }
    (OUT / "step_a_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": summary, "leftover_pos": leftover_pos, "hard": hard, "sensitive_neg": sensitive_neg}


def load_campp_map() -> dict[str, np.ndarray]:
    receipt = json.loads(CAMPP_RECEIPT.read_text(encoding="utf-8"))
    result: dict[str, np.ndarray] = {}
    for shard in receipt["shards"]:
        with np.load(shard["path"], allow_pickle=False) as payload:
            ids = payload["ids"].astype(str).tolist()
            matrix = payload["embeddings"].astype(np.float32)
        for track_id, vector in zip(ids, matrix, strict=True):
            result[track_id] = vector
    return result


def command_prototypes(sample_ids: set[str], campp: dict[str, np.ndarray]) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {sample_id: [] for sample_id in sample_ids}
    with ASSOC.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            sample_id = obj["sample_id"]
            if sample_id not in out or obj.get("stream") != "command":
                continue
            track_ids = [str(item) for item in obj["track_ids"]]
            proto, _ = _prototype([campp[track_id] for track_id in track_ids])
            out[sample_id].append(np.asarray(proto, dtype=np.float32))
    return out


def max_cosine(emb: np.ndarray, bank: list[np.ndarray]) -> float | None:
    if not bank:
        return None
    return float(max(_cosine(emb, item) for item in bank))


def embed_wav(verifier: FunASRSpeakerVerifier, wav: np.ndarray) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        sf.write(tmp, wav, SR, subtype="PCM_16")
        tensor = verifier._embedding(tmp)
        return tensor.detach().cpu().numpy().astype(np.float32)
    finally:
        tmp.unlink(missing_ok=True)


def step_b(hard: list[dict], sensitive_neg: list[dict]) -> dict:
    targets = hard + sensitive_neg
    sample_ids = {row["sample_id"] for row in targets}
    campp_map = load_campp_map()
    banks = command_prototypes(sample_ids, campp_map)
    verifier = FunASRSpeakerVerifier(model="cam++", device="cuda")
    scored = []
    for row in targets:
        audio, _sr = sf.read(row["wake_audio_path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        crop, start = energy_center_crop(audio)
        raw2 = first_2s(audio)
        crop_emb = embed_wav(verifier, crop)
        raw_emb = embed_wav(verifier, raw2)
        bank = banks.get(row["sample_id"]) or []
        rec = {
            **{key: row[key] for key in ("row_id", "sample_id", "class", "orig_score", "w2_score", "carrier_count", "wake_bin")},
            "crop_start_sec": start / SR,
            "raw2_campp": max_cosine(raw_emb, bank),
            "crop12_campp": max_cosine(crop_emb, bank),
            "orig_campp": None,
        }
        scored.append(rec)
    feats = m._load_jsonl(m.FEAT)
    for rec in scored:
        paths = ((feats[rec["row_id"]].get("recipes") or {}).get("coverage_top1_mean") or {}).get("top_paths") or [{}]
        rec["orig_campp"] = (paths[0] or {}).get("campp_similarity")

    def cohort(name: str, cls: str) -> dict:
        items = [row for row in scored if row["class"] == cls]
        def delta(a: str, b: str) -> list[float]:
            out = []
            for row in items:
                if row[a] is None or row[b] is None:
                    continue
                out.append(float(row[a]) - float(row[b]))
            return out
        d_vs_raw = delta("crop12_campp", "raw2_campp")
        d_vs_orig = delta("crop12_campp", "orig_campp")
        ge045 = sum(1 for row in items if row["crop12_campp"] is not None and row["crop12_campp"] >= 0.45)
        orig045 = sum(1 for row in items if row["orig_score"] is not None and row["orig_score"] >= 0.45)
        return {
            "n": len(items),
            "crop_ge_045": ge045,
            "orig_g3_ge_045": orig045,
            "median_crop_minus_raw2": None if not d_vs_raw else float(np.median(d_vs_raw)),
            "median_crop_minus_orig_campp": None if not d_vs_orig else float(np.median(d_vs_orig)),
            "mean_crop_minus_raw2": None if not d_vs_raw else float(np.mean(d_vs_raw)),
            "pos_delta_vs_raw2": sum(1 for value in d_vs_raw if value > 0),
        }

    pos = cohort("hard_pos", "positive")
    neg = cohort("sensitive_neg", "negative")
    live = (
        pos["median_crop_minus_raw2"] is not None
        and pos["median_crop_minus_raw2"] > 0.01
        and (neg["median_crop_minus_raw2"] or 0) < pos["median_crop_minus_raw2"]
        and neg["crop_ge_045"] <= 8
    )
    decision = "GO_STEP_C" if live else "STOP_OR_WEAK_SKIP_MOSSFORMER_IF_NEG_ALSO_RISING"
    if pos["median_crop_minus_raw2"] is not None and pos["median_crop_minus_raw2"] <= 0:
        decision = "STOP_SHORT_WINDOW_HYPOTHESIS_DEAD"
    receipt = {
        "artifact_type": "XH202615_R2G3_12S_STEP_B_SMOKE",
        "evidence_class": "A_ADAPTED_DIAGNOSTIC_ONLY",
        "hard_pos": pos,
        "sensitive_neg": neg,
        "decision": decision,
        "note": "Raw wake crop, no MossFormer. CAM++ vs frozen R1 command-track prototypes.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "step_b_smoke_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "step_b_SMOKE_RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-b", action="store_true")
    args = parser.parse_args()
    a = step_a()
    print(json.dumps(a["summary"], ensure_ascii=False, indent=2))
    if args.skip_b:
        return
    b = step_b(a["hard"], a["sensitive_neg"])
    print(json.dumps(b, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
