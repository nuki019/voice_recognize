# -*- coding: utf-8 -*-
"""Fill UNKNOWN stages: gray / prefer_FR / raw / domain on G3 base (cache).

Overfit-risk oriented. Not score chasing. Not B.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import normalize_text
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G1_ROWS,
    G3_ROWS,
    HYP,
    TRACE,
    adjacent,
    is_junk_track_text,
    maybe_raw_challenger,
    nonempty,
    orig_score,
    pick_max_domain,
    pick_track_firered,
    track_pool,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_overfit_stage_ablation import metrics, risk_grade
from tools.r2g3_q875_w2fill_junkclear_seal import split_metrics
from tmp_q88_digit_sweep import eval_map, q

OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_B_PREP_20260904/OVERFIT_STAGE_ABLATION_TEXTSELECT_20260904.json"
)
MAIN = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_B_PREP_20260904/OVERFIT_STAGE_ABLATION_20260904.json"
)


def base_g3(g3) -> dict[str, str]:
    return {rid: row["prediction_text"] or "" for rid, row in g3.items()}


def apply_gray(pred, g1, traces, feats) -> dict[str, str]:
    out = dict(pred)
    for rid, text in list(out.items()):
        if nonempty(text):
            continue
        score = orig_score(traces[rid])
        adj = adjacent(feats[rid])
        if score is not None and 0.42 <= float(score) < 0.45 and adj <= 2:
            out[rid] = g1[rid]["prediction_text"] or ""
    return out


def apply_prefer_fr(pred, hyps) -> dict[str, str]:
    out = dict(pred)
    for rid, text in list(out.items()):
        if not nonempty(text):
            continue
        fr = pick_track_firered(track_pool(hyps[rid]))
        if nonempty(fr):
            out[rid] = fr
    return out


def apply_family_then_fr(pred, hyps) -> dict[str, str]:
    """Alternative to prefer-FR-only: family agreement then FR."""
    out = dict(pred)
    for rid, text in list(out.items()):
        pool = track_pool(hyps[rid])
        ranked = []
        for cluster in pool.get("clusters") or []:
            t = cluster.get("text") or ""
            if not nonempty(t) or is_junk_track_text(t):
                continue
            fam = int(cluster.get("family_support") or 0)
            fire = sum(1 for o in (cluster.get("origins") or []) if "firered" in str(o) and "track" in str(o))
            ranked.append((fam, fire, float(score_domain_command(t).score), t))
        if ranked:
            ranked.sort(reverse=True)
            out[rid] = correct_domain_text(ranked[0][3]).text
        else:
            fr = pick_track_firered(pool)
            if nonempty(fr):
                out[rid] = fr
    return out


def apply_domain_select(pred, hyps) -> dict[str, str]:
    out = dict(pred)
    for rid, text in list(out.items()):
        out[rid] = pick_max_domain(track_pool(hyps[rid]), text)
    return out


def apply_raw(pred, hyps) -> dict[str, str]:
    return {rid: maybe_raw_challenger(hyps[rid], text) for rid, text in pred.items()}


def apply_g1_domain_fill(pred, g1) -> dict[str, str]:
    out = dict(pred)
    for rid, text in list(out.items()):
        if nonempty(text):
            continue
        g1t = g1[rid]["prediction_text"] or ""
        if nonempty(g1t) and float(score_domain_command(g1t).score) >= 0.7:
            out[rid] = g1t
    return out


def summarize(name, pred, rows, parent_m=None):
    m = metrics(pred, rows)
    item = {
        "id": name,
        "full_q": round(m["full_q"], 6),
        "hold_q": round(m["hold_q"], 6),
        "gap": round(m["gap_full_minus_hold"], 6),
        "full_err": m["full_err"],
        "full_fa": m["full_fa"],
        "hold_err": m["hold_err"],
        "hold_fa": m["hold_fa"],
    }
    if parent_m is not None:
        d_full = m["full_q"] - parent_m["full_q"]
        d_hold = m["hold_q"] - parent_m["hold_q"]
        item.update(
            {
                "d_full_q": round(d_full, 6),
                "d_hold_q": round(d_hold, 6),
                "d_gap": round(m["gap_full_minus_hold"] - parent_m["gap_full_minus_hold"], 6),
                "overfit_risk": risk_grade(
                    d_full, d_hold, parent_m["gap_full_minus_hold"], m["gap_full_minus_hold"]
                ),
            }
        )
    return item, m


def main() -> None:
    rows = _load_rows(G3_ROWS)
    g3 = rows
    g1 = _load_rows(G1_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)

    base = base_g3(g3)
    parent_item, parent_m = summarize("G3_bare", base, rows)

    variants = []
    # single-add on bare G3
    for name, pred in [
        ("+gray_fill", apply_gray(base, g1, traces, feats)),
        ("+prefer_track_firered", apply_prefer_fr(base, hyps)),
        ("+family_then_firered", apply_family_then_fr(base, hyps)),
        ("+domain_select", apply_domain_select(base, hyps)),
        ("+raw_challenger", apply_raw(base, hyps)),
        ("+g1_domain_fill", apply_g1_domain_fill(base, g1)),
    ]:
        item, _ = summarize(name, pred, rows, parent_m)
        item["stage"] = name
        variants.append(item)

    # stacked like living text core without U1/phonetic
    gray = apply_gray(base, g1, traces, feats)
    prefer = apply_prefer_fr(gray, hyps)
    raw = apply_raw(prefer, hyps)
    stack_item, stack_m = summarize("stack_gray+preferFR+raw", raw, rows, parent_m)
    stack_item["stage"] = "stack_gray+preferFR+raw"
    variants.append(stack_item)

    # LOO inside that stack
    loo = []
    full_stack = raw
    for name, pred in [
        ("stack_minus_gray", apply_raw(apply_prefer_fr(base, hyps), hyps)),
        ("stack_minus_preferFR", apply_raw(gray, hyps)),
        ("stack_minus_raw", prefer),
        ("stack_plus_domain", apply_domain_select(full_stack, hyps)),
    ]:
        item, m = summarize(name, pred, rows)
        item["d_hold_vs_stack"] = round(m["hold_q"] - stack_m["hold_q"], 6)
        item["d_full_vs_stack"] = round(m["full_q"] - stack_m["full_q"], 6)
        loo.append(item)

    report = {
        "schema_version": 1,
        "artifact_type": "OVERFIT_TEXTSELECT_ABLATION_20260904",
        "purpose": "Complete UNKNOWN text-select stages for overfit risk",
        "b_score_claimed": False,
        "base": parent_item,
        "single_add_on_G3_bare": variants,
        "loo_in_gray_prefer_raw_stack": loo,
        "risk_summary": {
            "HIGH": [v["stage"] for v in variants if v.get("overfit_risk") == "HIGH"],
            "MED": [v["stage"] for v in variants if v.get("overfit_risk") == "MED"],
            "LOW": [v["stage"] for v in variants if v.get("overfit_risk") == "LOW"],
        },
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # merge into main report
    if MAIN.exists():
        main_rep = json.loads(MAIN.read_text(encoding="utf-8"))
        main_rep["block_textselect_completeness"] = report
        # update UNKNOWN list
        main_rep["block_uncacheable_or_partial"] = [
            u
            for u in main_rep.get("block_uncacheable_or_partial", [])
            if u["stage"]
            not in {
                "gray_fill_042_045",
                "prefer_track_firered",
                "raw_challenger",
                "domain_select",
            }
        ]
        main_rep["block_uncacheable_or_partial"].extend(
            [
                {
                    "stage": "sep_mossformer2",
                    "overfit_risk": "UNKNOWN_NEED_GPU",
                    "note": "Cannot disable sep in cache",
                },
                {
                    "stage": "spk_fusion_0.5_campp_eres",
                    "overfit_risk": "UNKNOWN_NEED_GPU",
                    "note": "No single-backbone cache",
                },
                {
                    "stage": "wake_coverage_top1_policy",
                    "overfit_risk": "UNKNOWN_PARTIAL",
                    "note": "Alternate FEAT recipes exist; re-pair needs GPU",
                },
            ]
        )
        # dedupe by stage
        seen = set()
        uniq = []
        for u in main_rep["block_uncacheable_or_partial"]:
            if u["stage"] in seen:
                continue
            seen.add(u["stage"])
            uniq.append(u)
        main_rep["block_uncacheable_or_partial"] = uniq
        for v in variants:
            if "overfit_risk" in v:
                main_rep["block_stage_increments"].append(
                    {
                        "stage": f"textselect_{v['stage']}",
                        "parent": "G3_bare",
                        "child": v["stage"],
                        "note": "Isolated text-select add on bare G3 rows",
                        "cache_complete": True,
                        "d_full_q": v["d_full_q"],
                        "d_hold_q": v["d_hold_q"],
                        "d_gap": v["d_gap"],
                        "overfit_risk": v["overfit_risk"],
                        "child_full_q": v["full_q"],
                        "child_hold_q": v["hold_q"],
                    }
                )
        main_rep["risk_summary"]["HIGH"] = sorted(
            set(main_rep["risk_summary"].get("HIGH", []) + report["risk_summary"]["HIGH"])
        )
        main_rep["risk_summary"]["MED"] = sorted(
            set(main_rep["risk_summary"].get("MED", []) + report["risk_summary"]["MED"])
        )
        main_rep["risk_summary"]["LOW"] = sorted(
            set(main_rep["risk_summary"].get("LOW", []) + report["risk_summary"]["LOW"])
        )
        main_rep["risk_summary"]["UNKNOWN"] = [u["stage"] for u in uniq]
        MAIN.write_text(json.dumps(main_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print("BASE", parent_item)
    print("\nSINGLE ADD ON G3")
    for v in variants:
        print(
            f"{v['stage']:28s} dFull={v.get('d_full_q',0):+.4f} dHold={v.get('d_hold_q',0):+.4f} "
            f"dGap={v.get('d_gap',0):+.4f} {v.get('overfit_risk')} | hold={v['hold_q']:.4f} FA={v['full_fa']}"
        )
    print("\nLOO IN STACK")
    for x in loo:
        print(
            f"{x['id']:24s} hold={x['hold_q']:.4f} dHold_vs_stack={x['d_hold_vs_stack']:+.4f} "
            f"dFull={x['d_full_vs_stack']:+.4f}"
        )
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
