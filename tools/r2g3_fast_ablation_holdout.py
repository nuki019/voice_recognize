# -*- coding: utf-8 -*-
"""Fast cache ablation: stack postprocess layers, full + holdout.

No GPU. Not B. Prefer holdout Q for B-risk reading.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import normalize_text
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G3_ROWS,
    HYP,
    TRACE,
    adjacent,
    is_junk_track_text,
    nonempty,
    orig_score,
    pick_track_firered,
    track_pool,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_q875_w2fill_junkclear_seal import split_metrics
from submission.r2g4_track.runtime.text_postprocess import latin_ratio
from tmp_q88_digit_sweep import eval_map, q

DIAG = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics")
OUT = DIAG / "R2G3_B_PREP_20260904" / "ABLATION_FAST_20260904.json"

R2G3_ROWS = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/evaluation_r2/"
    r"candidates/R2G3_track_fixed/evaluation_rows.csv"
)
LONG = DIAG / "R2G3_long_adj_reject_20260830" / "empty_u1_long_adj_reject_predictions.jsonl"
P3 = DIAG / "R2G3_enroll_rescue_only_20260831" / "P3_rescue_predictions.jsonl"


def load_jsonl_pred(path: Path) -> dict[str, str]:
    out = {}
    for line in path.open(encoding="utf-8"):
        o = json.loads(line)
        out[str(o["row_id"])] = o.get("prediction_text") or ""
    return out


def load_r2g3_from_rows(path: Path) -> dict[str, str]:
    import csv

    out = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[str(row["row_id"])] = row.get("prediction_text") or ""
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


def apply_junk(pred, feats, traces) -> dict:
    out = dict(pred)
    for rid, text in list(out.items()):
        if not normalize_text(text) or not is_junk_track_text(text):
            continue
        if len(normalize_text(text)) < 11 or adjacent(feats[rid]) < 2:
            continue
        sc = orig_score(traces[rid])
        if sc is None or float(sc) >= 0.62:
            continue
        if float(score_domain_command(text).score) >= 0.55:
            continue
        out[rid] = ""
    return out


def apply_latin(pred) -> dict:
    out = dict(pred)
    for rid, text in list(out.items()):
        if normalize_text(text) and latin_ratio(text) >= 0.5 and len(normalize_text(text)) >= 20:
            out[rid] = ""
    return out


def apply_triple(pred, hyps, traces) -> dict:
    out = dict(pred)
    for rid, text in list(out.items()):
        if normalize_text(text):
            continue
        sc = orig_score(traces[rid])
        if sc is None or float(sc) >= 0.50:
            continue
        fr, sv, pf = engines(hyps[rid])
        if not (nonempty(fr) and nonempty(sv) and nonempty(pf)):
            continue
        if not (normalize_text(fr) == normalize_text(sv) == normalize_text(pf)):
            continue
        if is_junk_track_text(fr) or float(score_domain_command(fr).score) < 0.55:
            continue
        out[rid] = correct_domain_text(fr).text
    return out


def summarize(name: str, pred: dict, rows: dict) -> dict:
    e, fa, fr = eval_map(pred, rows)
    sp = split_metrics(rows, pred)
    return {
        "name": name,
        "full": {
            "err": e,
            "fa": fa,
            "fr": fr,
            "cer": round(e / 9512, 6),
            "rr": round((474 - fa) / 474, 6),
            "q": round(q(e, fa), 6),
        },
        "holdout": {
            "q": round(float(sp["holdout"]["quality"]), 6),
            "err": sp["holdout"]["error_chars"],
            "fa": sp["holdout"]["false_accepts"],
            "cer": round(float(sp["holdout"]["cer"]), 6),
            "rr": round(float(sp["holdout"]["rr"]), 6),
        },
        "dev": {
            "q": round(float(sp["dev"]["quality"]), 6),
            "err": sp["dev"]["error_chars"],
            "fa": sp["dev"]["false_accepts"],
        },
        "gap_full_hold": round(q(e, fa) - float(sp["holdout"]["quality"]), 6),
    }


def main() -> None:
    rows = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)

    r2g3 = load_r2g3_from_rows(R2G3_ROWS)
    longp = load_jsonl_pred(LONG)
    p3 = load_jsonl_pred(P3)

    variants: list[tuple[str, dict]] = [
        ("A0_R2G3_track_fixed", r2g3),
        ("A1_long_adj_empty_u1", longp),
        ("A2_P3_phonetic", p3),
        ("A3_P3+junk", apply_junk(p3, feats, traces)),
        ("A4_P3+latin", apply_latin(p3)),
        ("A5_P3+junk+latin", apply_latin(apply_junk(p3, feats, traces))),
        ("A6_P3+triple", apply_triple(p3, hyps, traces)),
        ("A7_P3+triple+junk", apply_junk(apply_triple(p3, hyps, traces), feats, traces)),
        ("A8_P3+junk+latin+triple", apply_triple(apply_latin(apply_junk(p3, feats, traces)), hyps, traces)),
        # leave-one-out from current favorite A5
        ("L_A5_minus_junk", apply_latin(p3)),  # same A4
        ("L_A5_minus_latin", apply_junk(p3, feats, traces)),  # same A3
    ]

    # also: long_adj + junk+latin without P3 (does phonetic matter?)
    variants.append(("B_long+junk+latin", apply_latin(apply_junk(longp, feats, traces))))
    variants.append(("B_long+junk", apply_junk(longp, feats, traces)))

    results = []
    seen = set()
    for name, pred in variants:
        if name in seen:
            continue
        seen.add(name)
        s = summarize(name, pred, rows)
        results.append(s)
        print(
            f"{name:28s} fullQ={s['full']['q']:.4f} err={s['full']['err']:4d} FA={s['full']['fa']:2d} | "
            f"holdQ={s['holdout']['q']:.4f} err={s['holdout']['err']:3d} FA={s['holdout']['fa']:2d} | gap={s['gap_full_hold']:+.4f}"
        )

    by_hold = sorted(results, key=lambda r: (-r["holdout"]["q"], -r["full"]["q"]))
    by_full = sorted(results, key=lambda r: (-r["full"]["q"], -r["holdout"]["q"]))

    # deltas vs A2 P3
    p3s = next(r for r in results if r["name"] == "A2_P3_phonetic")
    deltas = []
    for r in results:
        deltas.append(
            {
                "name": r["name"],
                "d_hold_vs_P3": round(r["holdout"]["q"] - p3s["holdout"]["q"], 6),
                "d_full_vs_P3": round(r["full"]["q"] - p3s["full"]["q"], 6),
            }
        )

    report = {
        "schema_version": 1,
        "artifact_type": "FAST_CACHE_ABLATION_20260904",
        "method": "cache_replay_only_no_gpu",
        "partition": "pair-hash dev/holdout; NOT speaker-disjoint",
        "b_score_claimed": False,
        "results": results,
        "ranked_by_holdout_q": [r["name"] for r in by_hold],
        "ranked_by_full_q": [r["name"] for r in by_full],
        "deltas_vs_P3": deltas,
        "recommendation": {
            "best_holdout": by_hold[0]["name"],
            "best_full": by_full[0]["name"],
            "submit_hint": None,
        },
    }

    # submit hint
    best_h = by_hold[0]
    cur = next(r for r in results if r["name"] == "A5_P3+junk+latin")
    trip = next(r for r in results if r["name"] == "A7_P3+triple+junk")
    hints = [
        f"best_holdout={best_h['name']} holdQ={best_h['holdout']['q']} fullQ={best_h['full']['q']}",
        f"current_pkg_A5 holdQ={cur['holdout']['q']} fullQ={cur['full']['q']}",
        f"old_triple_A7 holdQ={trip['holdout']['q']} fullQ={trip['full']['q']}",
    ]
    if best_h["name"] == cur["name"]:
        hints.append("KEEP current 20260904_junkclear_latin")
    elif best_h["holdout"]["q"] > cur["holdout"]["q"] + 1e-6:
        hints.append(f"CONSIDER switch submit to {best_h['name']}")
    else:
        hints.append("KEEP A5 unless another constraint")
    # phonetic value
    long_j = next(r for r in results if r["name"] == "B_long+junk+latin")
    hints.append(
        f"P3 vs long+junk+latin: hold {cur['holdout']['q']:.4f} vs {long_j['holdout']['q']:.4f} "
        f"(phonetic delta hold {cur['holdout']['q']-long_j['holdout']['q']:+.4f})"
    )
    report["recommendation"]["submit_hint"] = hints

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nBEST_HOLD", by_hold[0]["name"], by_hold[0]["holdout"])
    print("BEST_FULL", by_full[0]["name"], by_full[0]["full"])
    print("HINTS:")
    for h in hints:
        print(" -", h)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
