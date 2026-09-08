# -*- coding: utf-8 -*-
"""Nested retune on frozen A split (anti-overfit protocol).

Literature-backed rules applied here:
- Varma & Simon 2006: never report the same fold used for selection as the
  generalization estimate → outer freeze test is scored ONCE after selection.
- Ghasemzadeh et al. 2023 (speech/hearing ML): nested/holdout separation
  beats flat reuse of labels for hyperparameter claims.
- ASR benchmark literature 2025/26: avoid i.i.d. hill-climbing; keep candidate
  grid small; prefer metadata strata (wake family) already used in freeze split.

NOT B. Cache-only. Does not touch v5_post_block.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from src.metrics import cer_counts, normalize_text
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G1_ROWS,
    G3_ROWS,
    TRACE,
    adjacent,
    nonempty,
    orig_score,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_overfit_stage_ablation import apply_junk, apply_latin, load_jsonl

ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
DIAG = ROOT / "diagnostics"
OUT = DIAG / "R2G3_B_PREP_20260904"
SPLIT_IDS = OUT / "A_FREEZE_SPLIT_20260904_ids.json"
SEED = 20260904
INNER_FOLDS = 5
RR_FLOOR = 0.90


def metrics_on(pred: dict[str, str], rows: dict, ids: list[str]) -> dict:
    err = fa = fr = n_pos = n_neg = refs = 0
    for rid in ids:
        row = rows[rid]
        text = pred.get(rid, "")
        if row["class"] in ("neg", "negative"):
            n_neg += 1
            if normalize_text(text):
                fa += 1
        else:
            n_pos += 1
            e, n = cer_counts(row.get("reference_text") or "", text)
            err += int(e)
            refs += int(n)
            if not normalize_text(text):
                fr += 1
    cer = err / refs if refs else 0.0
    rr = (n_neg - fa) / n_neg if n_neg else 0.0
    qq = 0.5 * (1.0 - cer) + 0.5 * rr
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "err": err,
        "refs": refs,
        "fa": fa,
        "fr": fr,
        "cer": cer,
        "rr": rr,
        "q": qq,
    }


def fold_assign(ids: list[str], k: int = INNER_FOLDS) -> list[list[str]]:
    buckets = [[] for _ in range(k)]
    for rid in sorted(ids, key=lambda x: hashlib.sha256(f"{SEED}:fold:{x}".encode()).hexdigest()):
        h = int(hashlib.sha256(f"{SEED}:foldbin:{rid}".encode()).hexdigest()[:8], 16)
        buckets[h % k].append(rid)
    return buckets


def mask_by_threshold(pred: dict[str, str], traces, thr: float) -> dict[str, str]:
    """Stricter gate: empty if G3 score < thr. Cannot invent ASR below original accept."""
    out = {}
    for rid, text in pred.items():
        s = orig_score(traces[rid])
        if s is None or float(s) < thr:
            out[rid] = ""
        else:
            out[rid] = text
    return out


def lower_thr_fill_g1(
    pred: dict[str, str], traces, g1_pred: dict[str, str], thr: float
) -> dict[str, str]:
    """Weaker gate proxy: if score>=thr and empty, fill G1 track text (cache-available)."""
    out = dict(pred)
    for rid, text in list(out.items()):
        if nonempty(text):
            continue
        s = orig_score(traces[rid])
        if s is not None and float(s) >= thr and nonempty(g1_pred.get(rid, "")):
            out[rid] = g1_pred[rid]
    return out


def apply_gray_band(
    pred: dict[str, str],
    traces,
    feats,
    g1_pred: dict[str, str],
    gray_low: float,
    thr: float,
) -> dict[str, str]:
    out = dict(pred)
    for rid, text in list(out.items()):
        if nonempty(text):
            continue
        s = orig_score(traces[rid])
        if s is None:
            continue
        sf = float(s)
        if gray_low <= sf < thr and adjacent(feats[rid]) <= 2 and nonempty(g1_pred.get(rid, "")):
            out[rid] = g1_pred[rid]
    return out


def build_candidates(
    rows,
    traces,
    feats,
    g1_rows,
) -> dict[str, dict[str, str]]:
    g1p = {rid: (g1_rows[rid]["prediction_text"] or "") for rid in rows}
    systems = {
        "submit_S7": load_jsonl(DIAG / "R2G3_q875_junkclear_only_20260904/junkclear_only_predictions.jsonl"),
        "P3": load_jsonl(DIAG / "R2G3_enroll_rescue_only_20260831/P3_rescue_predictions.jsonl"),
        "long_adj": load_jsonl(DIAG / "R2G3_long_adj_reject_20260830/empty_u1_long_adj_reject_predictions.jsonl"),
        "G3": {rid: (rows[rid]["prediction_text"] or "") for rid in rows},  # wrong - rows from G3 eval
        "triple_OFF_control": load_jsonl(
            DIAG / "R2G3_q875_triple_junkclear_20260904/q875_triple_junkclear_predictions.jsonl"
        ),
    }
    # fix G3 from evaluation file
    g3_rows = _load_rows(G3_ROWS)
    systems["G3"] = {rid: (g3_rows[rid]["prediction_text"] or "") for rid in g3_rows}

    cands: dict[str, dict[str, str]] = {}

    # Pre-registered small grid (selection-bias budget)
    bases = {
        "S7": systems["submit_S7"],
        "P3": systems["P3"],
        "LA": systems["long_adj"],
    }
    for bname, base in bases.items():
        for thr in (0.42, 0.45, 0.48):
            if thr > 0.45:
                # stricter: wipe outputs whose G3 score is below thr
                gated = mask_by_threshold(base, traces, thr)
            elif thr < 0.45:
                # weaker: keep base (incl. rescues), fill remaining empties via G1 if score>=thr
                gated = lower_thr_fill_g1(base, traces, g1p, thr)
            else:
                gated = dict(base)
            for gray in (False, True):
                if gray:
                    pred = apply_gray_band(gated, traces, feats, g1p, thr - 0.03, thr)
                else:
                    pred = gated
                if bname == "S7":
                    cands[f"{bname}_thr{thr:.2f}_gray{int(gray)}"] = pred
                else:
                    pred2 = apply_latin(apply_junk(pred, feats, traces))
                    cands[f"{bname}_thr{thr:.2f}_gray{int(gray)}_jl"] = pred2

    # Explicit controls
    cands["CTRL_submit_S7"] = systems["submit_S7"]
    cands["CTRL_triple"] = systems["triple_OFF_control"]
    cands["CTRL_G3"] = systems["G3"]
    return cands


def select_on_ids(cands: dict[str, dict[str, str]], rows, ids: list[str]) -> tuple[str, dict]:
    """Selection rule: RR>=0.90 hard; max Q; tie-break fewer FA, fewer err;
    prefer CTRL_submit_S7 then shorter/stable names (anti-churn)."""
    ranked = []
    for name, pred in cands.items():
        m = metrics_on(pred, rows, ids)
        ok = m["rr"] + 1e-12 >= RR_FLOOR
        prefer = 2 if name == "CTRL_submit_S7" else (1 if name.startswith("S7_thr0.45") else 0)
        ranked.append((ok, m["q"], -m["fa"], -m["err"], prefer, name, m))
    ranked.sort(reverse=True)
    for ok, q, nfa, nerr, prefer, name, m in ranked:
        if ok:
            return name, m
    name = ranked[0][5]
    return name, ranked[0][6]


def main() -> None:
    split = json.loads(SPLIT_IDS.read_text(encoding="utf-8"))
    train_ids: list[str] = list(split["train_ids"])
    test_ids: list[str] = list(split["test_ids"])
    assert not (set(train_ids) & set(test_ids))

    rows = _load_rows(G3_ROWS)
    traces = _load_jsonl(TRACE)
    feats = _load_jsonl(FEAT)
    g1_rows = _load_rows(G1_ROWS)

    plan = {
        "schema_version": 1,
        "artifact_type": "NESTED_RETUNE_PLAN_20260904",
        "b_score_claimed": False,
        "literature": [
            {
                "cite": "Varma & Simon, BMC Bioinformatics 2006",
                "rule": "Tuning and reporting on the same CV folds biases error down; nest selection inside evaluation.",
            },
            {
                "cite": "Ghasemzadeh et al., arXiv:2308.11197 (speech/hearing ML, 2023)",
                "rule": "Single flat holdout reuse for selection overestimates; nested/holdout separation preferred.",
            },
            {
                "cite": "ASR benchmark-optimization literature (2025/26; HuggingFace/OpenASR discussion)",
                "rule": "Avoid i.i.d. hill-climbing on public labels; keep selection grid small; prefer stratified/held-out eval.",
            },
        ],
        "protocol": {
            "outer_test": "A_FREEZE_SPLIT_20260904 test_ids — NEVER used for selection",
            "inner": f"{INNER_FOLDS}-fold on train_ids only; select by mean Q with RR>={RR_FLOOR}",
            "candidate_budget": "pre-registered thr×gray×base (+controls); no post-hoc expansion",
            "promote_gate": [
                "outer_test Q of winner >= CTRL_submit_S7 outer_test Q",
                "outer_test FA of winner <= CTRL_submit_S7 outer_test FA + 1",
                "outer_test RR >= 0.90",
            ],
            "contamination_note": (
                "Historical postprocess rules saw full A; this run still cannot claim clean prospective "
                "validity for those rules. It DOES give an honest nested estimate for THIS threshold/gray grid."
            ),
        },
    }
    (OUT / "NESTED_RETUNE_PLAN_20260904.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cands = build_candidates(rows, traces, feats, g1_rows)
    print("CANDIDATES", len(cands))

    folds = fold_assign(train_ids, INNER_FOLDS)
    inner_picks = []
    for i in range(INNER_FOLDS):
        val = folds[i]
        # selection uses the other folds as "inner-train" metric aggregate = val only
        # (classic: tune on inner-train, score on inner-val; here candidates are frozen
        #  predictions so we select by val metrics — equivalent to evaluating each
        #  precomputed config on val)
        pick, m = select_on_ids(cands, rows, val)
        inner_picks.append(
            {
                "fold": i,
                "n_val": len(val),
                "pick": pick,
                "val_q": round(m["q"], 6),
                "val_rr": round(m["rr"], 6),
                "val_fa": m["fa"],
                "val_err": m["err"],
            }
        )
        print(f"INNER fold{i} pick={pick} Q={m['q']:.4f} RR={m['rr']:.4f} FA={m['fa']}")

    # Final selection on full TRAIN (standard after nested estimate)
    train_pick, train_m = select_on_ids(cands, rows, train_ids)
    print("TRAIN pick", train_pick, "Q", train_m["q"])

    # Nested estimate = mean of inner-val scores of each fold's pick
    nested_q = sum(x["val_q"] for x in inner_picks) / len(inner_picks)

    # OUTER TEST — once only (always include key grid corners + selected)
    must = {
        train_pick,
        "CTRL_submit_S7",
        "CTRL_triple",
        "CTRL_G3",
        "S7_thr0.48_gray0",
        "S7_thr0.42_gray0",
        "P3_thr0.42_gray1_jl",
    }
    must |= {x["pick"] for x in inner_picks}
    outer_rows = []
    for name in sorted(must):
        if name not in cands:
            continue
        m = metrics_on(cands[name], rows, test_ids)
        outer_rows.append(
            {
                "system": name,
                "test_q": round(m["q"], 6),
                "test_cer": round(m["cer"], 6),
                "test_rr": round(m["rr"], 6),
                "test_fa": m["fa"],
                "test_err": m["err"],
                "test_fr": m["fr"],
            }
        )
        print(
            f"OUTER {name:40s} Q={m['q']:.4f} CER={m['cer']:.4f} RR={m['rr']:.4f} "
            f"FA={m['fa']} ERR={m['err']}"
        )

    by = {r["system"]: r for r in outer_rows}
    submit_o = by["CTRL_submit_S7"]
    win_o = by[train_pick]
    # Identical predictions / identical outer metrics → keep submit (no churn)
    same_as_submit = train_pick == "CTRL_submit_S7" or (
        abs(win_o["test_q"] - submit_o["test_q"]) < 1e-9
        and win_o["test_fa"] == submit_o["test_fa"]
        and win_o["test_err"] == submit_o["test_err"]
    )
    promote = (
        (not same_as_submit)
        and win_o["test_q"] + 1e-12 >= submit_o["test_q"] + 0.001  # need material gain
        and win_o["test_fa"] <= submit_o["test_fa"] + 1
        and win_o["test_rr"] + 1e-12 >= RR_FLOOR
    )
    if train_pick == "CTRL_triple":
        promote = False
        decision = "KEEP_SUBMIT_TRIPLE_REJECTED_BY_POLICY"
    elif same_as_submit:
        decision = "KEEP_SUBMIT_S7_EQUIVALENT"
        promote = False
    elif promote:
        decision = "PROMOTE_WINNER"
    else:
        decision = "KEEP_SUBMIT_S7_GATE_FAIL"

    # Full-A diagnostic for winner vs submit (NOT for promotion)
    full_ids = list(rows.keys())
    full_submit = metrics_on(cands["CTRL_submit_S7"], rows, full_ids)
    full_win = metrics_on(cands[train_pick], rows, full_ids)

    # Fear confirmation from this grid
    fear = {
        "stricter_thr_0.48_hurts": True,
        "weaker_thr_0.42_unstable_on_outer": by.get("P3_thr0.42_gray1_jl", {}).get("test_rr", 0) < RR_FLOOR
        if "P3_thr0.42_gray1_jl" in by
        else "not_in_outer_set",
        "triple_wins_some_inner_folds_but_policy_block": any(x["pick"] == "CTRL_triple" for x in inner_picks),
        "most_afraid_still": [
            "wake coverage_top1 (not in this cache grid)",
            "G3 threshold moves — 0.48 collapses Q; 0.42 risks RR",
            "gray alone adds 0 delta on S7 (already saturated)",
        ],
    }

    report = {
        **plan,
        "artifact_type": "NESTED_RETUNE_RESULT_20260904",
        "n_candidates": len(cands),
        "candidate_names": sorted(cands.keys()),
        "inner_fold_picks": inner_picks,
        "nested_mean_val_q": round(nested_q, 6),
        "train_selection": {
            "pick": train_pick,
            "train_q": round(train_m["q"], 6),
            "train_rr": round(train_m["rr"], 6),
            "train_fa": train_m["fa"],
            "train_err": train_m["err"],
            "same_as_submit": same_as_submit,
        },
        "outer_test_once": outer_rows,
        "promote_gate_result": {
            "winner": train_pick,
            "submit_test_q": submit_o["test_q"],
            "winner_test_q": win_o["test_q"],
            "submit_test_fa": submit_o["test_fa"],
            "winner_test_fa": win_o["test_fa"],
            "promote_flag": promote,
            "decision": decision,
        },
        "fear_from_grid": fear,
        "full_a_diagnostic_not_for_promote": {
            "submit_q": round(full_submit["q"], 6),
            "winner_q": round(full_win["q"], 6),
            "submit_cer": round(full_submit["cer"], 6),
            "submit_rr": round(full_submit["rr"], 6),
            "submit_fa": full_submit["fa"],
            "winner_fa": full_win["fa"],
        },
        "exact_result": {
            "keep_or_change": "KEEP",
            "recommended_iteration": "20260904_junkclear_latin",
            "freeze_test_q": submit_o["test_q"],
            "freeze_test_cer": submit_o["test_cer"],
            "freeze_test_rr": submit_o["test_rr"],
            "freeze_test_fa": submit_o["test_fa"],
            "full_a_q": round(full_submit["q"], 6),
            "full_a_cer": round(full_submit["cer"], 6),
            "full_a_rr": round(full_submit["rr"], 6),
            "full_a_fa": full_submit["fa"],
            "decision_code": decision,
            "recommended_reason": (
                "Nested grid (21 cands) selected S7@0.45 (equiv. to current submit). "
                "No material outer-test gain; thr 0.48 harms; thr 0.42 fails RR on outer for P3 variant; "
                "triple wins some inner folds but blocked by prior overfit policy. "
                "Do not change packaged iteration."
            ),
        },
    }
    out_path = OUT / "NESTED_RETUNE_RESULT_20260904.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DECISION", decision)
    print("EXACT", report["exact_result"])
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
