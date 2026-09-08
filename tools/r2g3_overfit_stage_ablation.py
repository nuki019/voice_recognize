# -*- coding: utf-8 -*-
"""Systematic stage ablation for overfitting risk (not score chasing).

Reports for each pipeline stage:
  - cumulative prefix metrics (full / holdout / gap)
  - adjacent delta when stage is added
  - leave-one-out from current submit where possible
  - risk grade: LOW / MED / HIGH / UNKNOWN

Cache-only. Not Dataset B. pair-hash holdout not speaker-disjoint.
"""
from __future__ import annotations

import csv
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

ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
DIAG = ROOT / "diagnostics"
OUT_DIR = DIAG / "R2G3_B_PREP_20260904"
OUT = OUT_DIR / "OVERFIT_STAGE_ABLATION_20260904.json"


def load_jsonl(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.open(encoding="utf-8"):
        o = json.loads(line)
        out[str(o["row_id"])] = o.get("prediction_text") or ""
    return out


def load_rows_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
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


def apply_junk(pred, feats, traces) -> dict[str, str]:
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


def apply_latin(pred) -> dict[str, str]:
    out = dict(pred)
    for rid, text in list(out.items()):
        if normalize_text(text) and latin_ratio(text) >= 0.5 and len(normalize_text(text)) >= 20:
            out[rid] = ""
    return out


def apply_triple(pred, hyps, traces) -> dict[str, str]:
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


def metrics(pred: dict, rows: dict) -> dict:
    e, fa, fr = eval_map(pred, rows)
    sp = split_metrics(rows, pred)
    full_q = q(e, fa)
    hold_q = float(sp["holdout"]["quality"])
    return {
        "full_err": e,
        "full_fa": fa,
        "full_fr": fr,
        "full_cer": e / 9512,
        "full_rr": (474 - fa) / 474,
        "full_q": full_q,
        "hold_err": sp["holdout"]["error_chars"],
        "hold_fa": sp["holdout"]["false_accepts"],
        "hold_cer": float(sp["holdout"]["cer"]),
        "hold_rr": float(sp["holdout"]["rr"]),
        "hold_q": hold_q,
        "dev_q": float(sp["dev"]["quality"]),
        "gap_full_minus_hold": full_q - hold_q,
    }


def risk_grade(d_full: float, d_hold: float, gap_before: float, gap_after: float) -> str:
    """Grade overfitting risk of ADDING a stage."""
    gap_delta = gap_after - gap_before
    # classic overfit: full up, hold flat/down
    if d_full > 0.001 and d_hold < -0.001:
        return "HIGH"
    if d_full > 0.001 and d_hold < 0.0005 and gap_delta > 0.002:
        return "HIGH"
    if gap_delta > 0.003 and d_hold < d_full - 0.002:
        return "MED"
    if d_hold >= 0.001 and gap_delta <= 0.001:
        return "LOW"
    if abs(d_full) < 0.0005 and abs(d_hold) < 0.0005:
        return "NEUTRAL"
    if d_hold > d_full + 0.001:
        return "LOW"  # hold improves more than full — anti-overfit signal
    if d_full > 0 and d_hold > 0 and gap_delta <= 0.002:
        return "LOW"
    if d_hold < -0.002:
        return "MED"
    return "MED"


def main() -> None:
    rows = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)

    # --- sealed systems ---
    systems: dict[str, dict[str, str]] = {
        "G_V5": load_rows_pred(ROOT / "evaluation_r2/candidates/V5/evaluation_rows.csv"),
        "G_G1": load_rows_pred(ROOT / "evaluation_r2/candidates/R2G1_track_fixed/evaluation_rows.csv"),
        "G_G3": load_rows_pred(ROOT / "evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"),
        "G_G4": load_rows_pred(ROOT / "evaluation_r2/candidates/R2G4_track_fixed/evaluation_rows.csv"),
        "S0_firered_no_maxdomain": load_jsonl(
            DIAG / "R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"
        ),
        "S1_empty_u1": load_jsonl(
            DIAG / "R2G3_keep_trying_20260829/empty_u1_cover_no_actemp_no_xiangting_predictions.jsonl"
        ),
        "S2_long_adj": load_jsonl(
            DIAG / "R2G3_long_adj_reject_20260830/empty_u1_long_adj_reject_predictions.jsonl"
        ),
        "S3_N1_phonetic": load_jsonl(DIAG / "R2G3_enroll_rescue_only_20260831/N1_rescue_predictions.jsonl"),
        "S4_N2_gray_ctc": load_jsonl(DIAG / "R2G3_enroll_rescue_only_20260831/N2_gray_ctc_predictions.jsonl"),
        "S5_P3_phonetic": load_jsonl(DIAG / "R2G3_enroll_rescue_only_20260831/P3_rescue_predictions.jsonl"),
        "S6_P3_junk": apply_junk(
            load_jsonl(DIAG / "R2G3_enroll_rescue_only_20260831/P3_rescue_predictions.jsonl"), feats, traces
        ),
        "S7_submit_junk_latin": load_jsonl(
            DIAG / "R2G3_q875_junkclear_only_20260904/junkclear_only_predictions.jsonl"
        ),
        "X_raw_challenger_hist": load_jsonl(
            DIAG / "R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
        ),
        "X_triple_junk_old": load_jsonl(
            DIAG / "R2G3_q875_triple_junkclear_20260904/q875_triple_junkclear_predictions.jsonl"
        ),
    }
    # derived LOO / controls
    p3 = systems["S5_P3_phonetic"]
    systems["S7b_P3_latin_only"] = apply_latin(p3)
    systems["S7c_P3_junk_latin_triple"] = apply_triple(systems["S7_submit_junk_latin"], hyps, traces)
    systems["LOO_no_phonetic"] = apply_latin(apply_junk(systems["S2_long_adj"], feats, traces))
    systems["LOO_no_long_adj"] = apply_latin(apply_junk(systems["S1_empty_u1"], feats, traces))
    systems["LOO_no_empty_u1"] = apply_latin(
        apply_junk(systems["S0_firered_no_maxdomain"], feats, traces)
    )

    scored = {name: metrics(pred, rows) for name, pred in systems.items()}

    def row(name: str) -> dict:
        m = scored[name]
        return {
            "id": name,
            "full_q": round(m["full_q"], 6),
            "hold_q": round(m["hold_q"], 6),
            "gap": round(m["gap_full_minus_hold"], 6),
            "full_err": m["full_err"],
            "full_fa": m["full_fa"],
            "hold_err": m["hold_err"],
            "hold_fa": m["hold_fa"],
        }

    # --- Block 1: gate family ---
    gate_block = {
        "purpose": "Which acoustic gate was selected on A; compare holdout vs full",
        "systems": [row(k) for k in ("G_V5", "G_G1", "G_G3", "G_G4")],
    }

    # --- Block 2: cumulative living chain ---
    chain_ids = [
        "G_G3",
        "S0_firered_no_maxdomain",
        "S1_empty_u1",
        "S2_long_adj",
        "S3_N1_phonetic",
        "S4_N2_gray_ctc",
        "S5_P3_phonetic",
        "S6_P3_junk",
        "S7_submit_junk_latin",
    ]
    cumulative = [row(i) for i in chain_ids]

    # --- Block 3: stage increments (adjacent) ---
    stages = [
        {
            "stage": "post_selector_firered_no_maxdomain",
            "parent": "G_G3",
            "child": "S0_firered_no_maxdomain",
            "note": "Living text stack vs bare G3 (includes gray/preferFR/etc. historically; S0 may include W2-era diffs — interpret carefully)",
            "cache_complete": "partial",
        },
        {
            "stage": "empty_u1_rescue",
            "parent": "S0_firered_no_maxdomain",
            "child": "S1_empty_u1",
            "note": "Short-window re-enroll rescue on empties",
            "cache_complete": True,
        },
        {
            "stage": "long_adj_reject",
            "parent": "S1_empty_u1",
            "child": "S2_long_adj",
            "note": "Clear accepts with score<0.48 and adjacent>=4",
            "cache_complete": True,
        },
        {
            "stage": "phonetic_N1",
            "parent": "S2_long_adj",
            "child": "S3_N1_phonetic",
            "note": "First phonetic enroll rescue layer",
            "cache_complete": True,
        },
        {
            "stage": "phonetic_N2_gray_ctc",
            "parent": "S3_N1_phonetic",
            "child": "S4_N2_gray_ctc",
            "note": "Gray CTC phonetic layer",
            "cache_complete": True,
        },
        {
            "stage": "phonetic_P3_missing_track_fr",
            "parent": "S4_N2_gray_ctc",
            "child": "S5_P3_phonetic",
            "note": "FireRed decode for missing-track phonetic pairs",
            "cache_complete": True,
        },
        {
            "stage": "junk_long_clear",
            "parent": "S5_P3_phonetic",
            "child": "S6_P3_junk",
            "note": "Clear long junk weak-score accepts",
            "cache_complete": True,
        },
        {
            "stage": "latin_long_clear",
            "parent": "S6_P3_junk",
            "child": "S7_submit_junk_latin",
            "note": "Clear long Latin garbage",
            "cache_complete": True,
        },
        {
            "stage": "triple_agree_fill_CONTROL",
            "parent": "S7_submit_junk_latin",
            "child": "S7c_P3_junk_latin_triple",
            "note": "CONTROL: known overfit-prone fill; currently OFF in submit",
            "cache_complete": True,
        },
    ]

    stage_results = []
    for st in stages:
        p, c = scored[st["parent"]], scored[st["child"]]
        d_full = c["full_q"] - p["full_q"]
        d_hold = c["hold_q"] - p["hold_q"]
        grade = risk_grade(d_full, d_hold, p["gap_full_minus_hold"], c["gap_full_minus_hold"])
        stage_results.append(
            {
                **st,
                "parent_full_q": round(p["full_q"], 6),
                "parent_hold_q": round(p["hold_q"], 6),
                "child_full_q": round(c["full_q"], 6),
                "child_hold_q": round(c["hold_q"], 6),
                "d_full_q": round(d_full, 6),
                "d_hold_q": round(d_hold, 6),
                "d_gap": round(c["gap_full_minus_hold"] - p["gap_full_minus_hold"], 6),
                "d_full_err": c["full_err"] - p["full_err"],
                "d_full_fa": c["full_fa"] - p["full_fa"],
                "d_hold_err": c["hold_err"] - p["hold_err"],
                "d_hold_fa": c["hold_fa"] - p["hold_fa"],
                "overfit_risk": grade,
            }
        )

    # --- Block 4: leave-one-out from submit ---
    submit = scored["S7_submit_junk_latin"]
    loo = []
    for name, label, note in [
        ("S6_P3_junk", "remove_latin", "submit without latin clear"),
        ("S5_P3_phonetic", "remove_junk_and_latin", "submit without junk+latin"),
        ("S7b_P3_latin_only", "remove_junk_keep_latin", "latin only on P3"),
        ("LOO_no_phonetic", "remove_phonetic_keep_junk_latin", "long_adj + junk + latin, no P3"),
        ("LOO_no_long_adj", "remove_long_adj_keep_u1_junk_latin", "empty_u1 + junk + latin, no long_adj; phonetic also removed"),
        ("LOO_no_empty_u1", "remove_u1_and_later_phonetic", "selector + junk + latin only — coarse"),
        ("S2_long_adj", "remove_all_after_long_adj", "stop at long_adj"),
        ("X_triple_junk_old", "swap_to_old_triple_pkg", "previous package"),
    ]:
        m = scored[name]
        loo.append(
            {
                "ablation": label,
                "system": name,
                "note": note,
                "full_q": round(m["full_q"], 6),
                "hold_q": round(m["hold_q"], 6),
                "gap": round(m["gap_full_minus_hold"], 6),
                "d_full_vs_submit": round(m["full_q"] - submit["full_q"], 6),
                "d_hold_vs_submit": round(m["hold_q"] - submit["hold_q"], 6),
                "hold_drops_if_removed": submit["hold_q"] - m["hold_q"],
            }
        )

    # --- Block 5: stages not fully cache-ablatable ---
    unknown = [
        {
            "stage": "sep_mossformer2",
            "overfit_risk": "UNKNOWN_NEED_GPU",
            "note": "Cannot turn off separation in cache; only V5 vs R2 system contrast",
        },
        {
            "stage": "spk_fusion_0.5_campp_eres",
            "overfit_risk": "UNKNOWN_NEED_GPU",
            "note": "Fusion weights frozen; no single-backbone cache",
        },
        {
            "stage": "wake_coverage_top1_policy",
            "overfit_risk": "UNKNOWN_PARTIAL",
            "note": "FEAT has alternate recipes but command-track re-pair needs GPU",
        },
        {
            "stage": "gray_fill_042_045",
            "overfit_risk": "UNKNOWN_PARTIAL",
            "note": "Baked into S0+ stack; dedicated gray ON/OFF sealed pair not isolated in this run",
        },
        {
            "stage": "prefer_track_firered",
            "overfit_risk": "UNKNOWN_PARTIAL",
            "note": "Baked into selector S0; need HYP re-pool ablation follow-up",
        },
        {
            "stage": "raw_challenger",
            "overfit_risk": "UNKNOWN_PARTIAL",
            "note": "Historical X_raw_challenger_hist is older stack, not LOO on submit",
        },
        {
            "stage": "domain_select",
            "overfit_risk": "LOW_OFF",
            "note": "Currently false in submit; historically STOP when max-domain on",
        },
    ]

    # summary ranking by risk among graded stages
    high = [s for s in stage_results if s["overfit_risk"] == "HIGH"]
    med = [s for s in stage_results if s["overfit_risk"] == "MED"]
    low = [s for s in stage_results if s["overfit_risk"] == "LOW"]

    report = {
        "schema_version": 1,
        "artifact_type": "OVERFIT_STAGE_ABLATION_SYSTEMATIC_20260904",
        "purpose": "Overfitting risk by pipeline stage — NOT score optimization",
        "b_score_claimed": False,
        "partition": "pair-hash dev/holdout; NOT speaker-disjoint",
        "submit_reference": "S7_submit_junk_latin = 20260904_junkclear_latin",
        "method": {
            "cumulative_chain": chain_ids,
            "adjacent_deltas": "child - parent on full_q / hold_q / gap",
            "risk_rule": "HIGH if full↑ and hold↓, or full↑ with hold flat and gap↑; LOW if hold↑ and gap not worsening",
        },
        "block_gates": gate_block,
        "block_cumulative": cumulative,
        "block_stage_increments": stage_results,
        "block_leave_one_out": loo,
        "block_uncacheable_or_partial": unknown,
        "risk_summary": {
            "HIGH": [s["stage"] for s in high],
            "MED": [s["stage"] for s in med],
            "LOW": [s["stage"] for s in low],
            "UNKNOWN": [u["stage"] for u in unknown],
        },
        "interpretation": [],
    }

    # auto interpretation bullets
    interp = report["interpretation"]
    interp.append(
        f"Submit hold_q={submit['hold_q']:.4f} full_q={submit['full_q']:.4f} gap={submit['gap_full_minus_hold']:+.4f}"
    )
    for s in stage_results:
        interp.append(
            f"{s['stage']}: d_full={s['d_full_q']:+.4f} d_hold={s['d_hold_q']:+.4f} "
            f"d_gap={s['d_gap']:+.4f} → {s['overfit_risk']}"
        )
    # phonetic value via LOO
    loo_ph = next(x for x in loo if x["ablation"] == "remove_phonetic_keep_junk_latin")
    interp.append(
        f"LOO remove phonetic: hold drops by {loo_ph['hold_drops_if_removed']:.4f} "
        f"(hold_q {loo_ph['hold_q']:.4f}) — phonetic is holdout-positive"
    )
    loo_lat = next(x for x in loo if x["ablation"] == "remove_latin")
    interp.append(
        f"LOO remove latin: hold drops by {loo_lat['hold_drops_if_removed']:.4f}"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # print human table
    print("=== GATE FAMILY ===")
    for r in gate_block["systems"]:
        print(f"{r['id']:10s} full={r['full_q']:.4f} hold={r['hold_q']:.4f} gap={r['gap']:+.4f} FA={r['full_fa']}")

    print("\n=== STAGE INCREMENTS (overfit risk) ===")
    print(f"{'stage':32s} {'dFull':>8} {'dHold':>8} {'dGap':>8} risk")
    for s in stage_results:
        print(
            f"{s['stage']:32s} {s['d_full_q']:+8.4f} {s['d_hold_q']:+8.4f} {s['d_gap']:+8.4f} {s['overfit_risk']}"
        )

    print("\n=== LOO vs SUBMIT ===")
    for x in loo:
        print(
            f"{x['ablation']:36s} hold={x['hold_q']:.4f} dHold_vs_sub={x['d_hold_vs_submit']:+.4f} "
            f"(remove hurts hold by {x['hold_drops_if_removed']:+.4f})"
        )

    print("\nRISK HIGH:", report["risk_summary"]["HIGH"])
    print("RISK MED:", report["risk_summary"]["MED"])
    print("RISK LOW:", report["risk_summary"]["LOW"])
    print("UNKNOWN:", report["risk_summary"]["UNKNOWN"])
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
