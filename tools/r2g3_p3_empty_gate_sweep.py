# -*- coding: utf-8 -*-
"""Tighten empty-fill gates and mix with W2 / phonetic / domain. Parent=P3."""
from __future__ import annotations

import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import normalize_text
from submission.r2g4_track.runtime.text_postprocess import phonetic_coverage
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G3_ROWS,
    HYP,
    TRACE,
    W2_TRACE,
    adjacent,
    eval_pred,
    is_junk_track_text,
    nonempty,
    orig_score,
    pick_track_firered,
    track_pool,
    w2_score,
    _load_jsonl,
    _load_rows,
)

PARENT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_enroll_rescue_only_20260831/P3_rescue_predictions.jsonl"
)
OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_p3_surgical_select_20260904"
)
MANIFESTS = [
    Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"),
    Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"),
]
ENROLL = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl"
)


def load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        out[str(row["row_id"])] = row.get("prediction_text") or ""
    return out


def load_wake() -> dict[str, str]:
    wake: dict[str, str] = {}
    for path in MANIFESTS:
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            rid = str(row.get("row_id") or "")
            text = row.get("wake_text") or row.get("唤醒文本") or ""
            if rid:
                wake[rid] = str(text)
    return wake


def load_enroll_hyp() -> dict[str, list[str]]:
    """Wake-track ASR hypotheses from enrollment trace, if present."""
    out: dict[str, list[str]] = {}
    if not ENROLL.exists():
        return out
    for line in ENROLL.open(encoding="utf-8"):
        row = json.loads(line)
        rid = str(row.get("row_id") or "")
        hyps = []
        for key in ("wake_asr_texts", "enrollment_asr", "track_texts", "hypotheses"):
            val = row.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        hyps.append(item.strip())
                    elif isinstance(item, dict):
                        t = item.get("text") or item.get("asr_text")
                        if t:
                            hyps.append(str(t))
        # common nested
        for track in row.get("wake_tracks") or row.get("tracks") or []:
            if isinstance(track, dict):
                t = track.get("asr_text") or track.get("text")
                if t:
                    hyps.append(str(t))
        if rid and hyps:
            out[rid] = hyps
    return out


def engines(hyp: dict) -> tuple[str, str, str]:
    pool = track_pool(hyp)
    fr = pick_track_firered(pool)
    sv = pf = ""
    for cluster in pool.get("clusters") or []:
        text = cluster.get("text") or ""
        for origin in [str(x) for x in (cluster.get("origins") or [])]:
            if origin == "track_sensevoice_top1" and nonempty(text):
                sv = text
            if origin == "track_paraformer_top1" and nonempty(text):
                pf = text
    return fr, sv, pf


def dom(text: str) -> float:
    return float(score_domain_command(text or "").score)


def fr_agree_cand(hyp: dict, *, need_dom: float = 0.55, both: bool = False) -> str:
    fr, sv, pf = engines(hyp)
    if not nonempty(fr) or is_junk_track_text(fr) or dom(fr) < need_dom:
        return ""
    if both:
        ok = nonempty(sv) and nonempty(pf) and normalize_text(fr) == normalize_text(sv) == normalize_text(pf)
    else:
        ok = (nonempty(sv) and normalize_text(fr) == normalize_text(sv)) or (
            nonempty(pf) and normalize_text(fr) == normalize_text(pf)
        )
    return fr if ok else ""


def mf_cand(hyp: dict, *, need_dom: float = 0.55, min_family: int = 2) -> str:
    best = ""
    best_s = -1.0
    for cluster in track_pool(hyp).get("clusters") or []:
        fam = int(cluster.get("family_support") or 0)
        text = cluster.get("text") or ""
        if fam < min_family or not nonempty(text) or is_junk_track_text(text):
            continue
        s = dom(text)
        if s >= need_dom and s > best_s:
            best_s = s
            best = text
    return best


def run(name, fn, parent, g3, hyps, feats, traces, w2s, wake, enroll) -> dict:
    pred = {}
    sw = 0
    for rid, text in parent.items():
        new_text, _ = fn(
            text,
            hyps[rid],
            feats.get(rid) or {},
            traces.get(rid),
            w2s.get(rid),
            wake.get(rid) or "",
            enroll.get(rid) or [],
        )
        pred[rid] = new_text
        if new_text != text:
            sw += 1
    base = eval_pred(g3, parent)
    new_m = eval_pred(g3, pred)
    d_err = int(base["error_chars"]) - int(new_m["error_chars"])
    d_fa = int(new_m["false_accepts"]) - int(base["false_accepts"])
    path = OUT / f"{name}_predictions.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for rid in sorted(pred):
            handle.write(
                json.dumps({"row_id": rid, "prediction_text": pred[rid]}, ensure_ascii=False) + "\n"
            )
    return {
        "name": name,
        "q": float(new_m["quality"]),
        "err": int(new_m["error_chars"]),
        "fa": int(new_m["false_accepts"]),
        "fr": int(new_m["positive_rejects"]),
        "d_err": d_err,
        "d_fa": d_fa,
        "sw": sw,
        "hit_875": float(new_m["quality"]) >= 0.875 - 1e-12,
        "path": str(path),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parent = load_pred(PARENT)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)
    w2s = _load_jsonl(W2_TRACE)
    wake = load_wake()
    enroll = load_enroll_hyp()
    print(json.dumps({"wake_n": len(wake), "enroll_n": len(enroll)}, ensure_ascii=False))

    def gated(cur, hyp, feat, tr, w2, wake_text, enroll_hyps, *, mode: str):
        if nonempty(cur):
            return cur, "x"
        o = orig_score(tr) if tr else None
        w = w2_score(w2) if w2 else None
        adj = adjacent(feat) if feat else 99

        cand = ""
        if mode.startswith("fr_"):
            both = "both" in mode
            need = 0.70 if "d70" in mode else (0.60 if "d60" in mode else 0.55)
            cand = fr_agree_cand(hyp, need_dom=need, both=both)
        elif mode.startswith("mf_"):
            need = 0.70 if "d70" in mode else (0.60 if "d60" in mode else 0.55)
            fam = 3 if "f3" in mode else 2
            cand = mf_cand(hyp, need_dom=need, min_family=fam)
        if not cand:
            return cur, "x"

        if "w2_045" in mode and (w is None or w < 0.45):
            return cur, "x"
        if "w2_050" in mode and (w is None or w < 0.50):
            return cur, "x"
        if "gap10" in mode:
            if o is None or w is None or (w - o) < 0.10:
                return cur, "x"
        if "orig_lt42" in mode and (o is None or o >= 0.42):
            return cur, "x"
        if "orig_lt36" in mode and (o is None or o >= 0.36):
            return cur, "x"
        if "no_longadj" in mode and w is not None and w < 0.48 and adj >= 4:
            return cur, "x"
        if "longadj_block" in mode and ((w if w is not None else o) or 0) < 0.48 and adj >= 4:
            return cur, "x"
        if "py_wake" in mode and wake_text:
            # best phonetic among enroll hyps; if none, skip
            scores = [phonetic_coverage(wake_text, h) for h in enroll_hyps] or [0.0]
            if max(scores) < 0.35:
                return cur, "x"
        return correct_domain_text(cand).text, "sw"

    modes = [
        "fr_d55_w2_045_longadj_block",
        "fr_d55_w2_050_longadj_block",
        "fr_d60_w2_045_longadj_block",
        "fr_d70_w2_045_longadj_block",
        "fr_d55_w2_045_gap10_longadj_block",
        "fr_both_d55_w2_045_longadj_block",
        "fr_both_d55_longadj_block",
        "fr_d55_orig_lt42_longadj_block",
        "fr_d55_orig_lt36_longadj_block",
        "mf_d55_w2_045_longadj_block",
        "mf_d70_w2_045_longadj_block",
        "mf_f3_d55_w2_045_longadj_block",
        "fr_d55_w2_045_py_wake_longadj_block",
        "fr_d60_w2_050_gap10_longadj_block",
        # combine: take FR agree if gated else mf
    ]

    results = []
    for mode in modes:
        fn = lambda cur, hyp, feat, tr, w2, wt, eh, m=mode: gated(
            cur, hyp, feat, tr, w2, wt, eh, mode=m
        )
        results.append(run(mode, fn, parent, g3, hyps, feats, traces, w2s, wake, enroll))

    # combo: nonempty wronglooking already weak; focus empty + previous best w2 mf (+23)
    def combo_best(cur, hyp, feat, tr, w2, wt, eh):
        if nonempty(cur):
            return cur, "x"
        # try tight FR first
        t, r = gated(cur, hyp, feat, tr, w2, wt, eh, mode="fr_d60_w2_050_gap10_longadj_block")
        if r == "sw":
            return t, r
        t, r = gated(cur, hyp, feat, tr, w2, wt, eh, mode="mf_d70_w2_045_longadj_block")
        if r == "sw":
            return t, r
        # fallback previous best: mf d55 w2>=0.45
        t, r = gated(cur, hyp, feat, tr, w2, wt, eh, mode="mf_d55_w2_045_longadj_block")
        return t, r

    results.append(
        run("combo_tight_then_mf", combo_best, parent, g3, hyps, feats, traces, w2s, wake, enroll)
    )

    # Also try: fill empty when FR agrees AND orig in [0.36,0.45) gray leftover
    def gray_leftover_fr(cur, hyp, feat, tr, w2, wt, eh):
        if nonempty(cur):
            return cur, "x"
        o = orig_score(tr) if tr else None
        if o is None or not (0.36 <= o < 0.45):
            return cur, "x"
        if adjacent(feat) > 2:
            return cur, "x"
        cand = fr_agree_cand(hyp, need_dom=0.55) or mf_cand(hyp, need_dom=0.55)
        if not cand:
            return cur, "x"
        return correct_domain_text(cand).text, "sw"

    results.append(
        run("gray_leftover_fr_mf", gray_leftover_fr, parent, g3, hyps, feats, traces, w2s, wake, enroll)
    )

    results.sort(key=lambda r: (-r["hit_875"], -r["q"], -r["d_err"], r["d_fa"]))
    receipt = {
        "artifact_type": "XH202615_R2G3_P3_EMPTY_GATE_SWEEP_20260904",
        "wake_n": len(wake),
        "enroll_n": len(enroll),
        "results": results,
        "best": results[0],
        "status": "GO_HIT_875" if results[0]["hit_875"] else "NO_HIT_875",
    }
    (OUT / "EMPTY_GATE_SWEEP_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": receipt["status"], "best": results[0], "top": results[:10]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
