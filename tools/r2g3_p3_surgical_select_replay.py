# -*- coding: utf-8 -*-
"""Surgical text-select variants on N2+P3 parent. Cache-only A diagnostic.

Parent: P3_rescue_predictions.jsonl (CER 0.1901 / RR 0.9283 / Q 0.8691).
Rules never read reference / pos / neg. Evaluate after seal with A labels.

Does not modify v5_post_block. Not Dataset B.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import cer_counts, normalize_text
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G3_ROWS,
    HYP,
    W2_TRACE,
    adjacent,
    eval_pred,
    is_junk_track_text,
    nonempty,
    orig_score,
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
TARGET_Q = 0.875
FA_HARD_MAX = 36  # allow +2 vs parent 34 only if Q still climbs hard
MIN_DELTA_FOR_SOFT_GO = 40


def load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["row_id"])] = row.get("prediction_text") or ""
    return out


def write_pred(path: Path, pred: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps(
                    {"row_id": row_id, "prediction_text": pred[row_id]},
                    ensure_ascii=False,
                )
                + "\n"
            )


def domain(text: str) -> float:
    return float(score_domain_command(text or "").score)


def clusters(hyp: dict, gate: str = "G1_high_recall") -> list[dict]:
    pool = track_pool(hyp, gate)
    return list(pool.get("clusters") or [])


def full_clusters(hyp: dict, gate: str = "G1_high_recall") -> list[dict]:
    pools = (((hyp.get("gates") or {}).get(gate) or {}).get("pools") or {})
    full = pools.get("full") or {}
    return list(full.get("clusters") or [])


def origins_of(cluster: dict) -> list[str]:
    return [str(x) for x in (cluster.get("origins") or [])]


def is_track(cluster: dict) -> bool:
    return any(o.startswith("track_") for o in origins_of(cluster))


def pick_multi_family(cands: list[dict], *, min_family: int = 2) -> list[dict]:
    out = []
    for c in cands:
        text = c.get("text") or ""
        if not nonempty(text):
            continue
        if is_junk_track_text(text):
            continue
        if int(c.get("family_support") or 0) < min_family:
            continue
        out.append(c)
    out.sort(key=lambda c: (int(c.get("family_support") or 0), domain(c.get("text") or "")), reverse=True)
    return out


def pick_engine(cands: list[dict], engine: str) -> str:
    want = [f"track_{engine}_top1", f"track_{engine}_top2"]
    by: dict[str, str] = {}
    for c in cands:
        text = c.get("text") or ""
        for o in origins_of(c):
            if o in want and o not in by and nonempty(text):
                by[o] = text
    for key in want:
        if nonempty(by.get(key)):
            return by[key]
    return ""


def apply_domain_correct(text: str) -> str:
    return correct_domain_text(text).text if nonempty(text) else ""


RuleFn = Callable[[str, dict, dict, dict | None, dict | None], tuple[str, str]]


def rule_keep(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    return current, "keep"


def rule_junk_to_multi_family(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if not nonempty(current) or not is_junk_track_text(current):
        return current, "skip"
    cands = pick_multi_family(clusters(hyp))
    if not cands:
        return current, "no_mf"
    text = apply_domain_correct(cands[0].get("text") or "")
    if normalize_text(text) == normalize_text(current):
        return current, "same"
    return text, "switch"


def rule_junk_to_best_domain_track(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if not nonempty(current) or not is_junk_track_text(current):
        return current, "skip"
    best = current
    best_s = domain(current)
    for c in clusters(hyp):
        text = c.get("text") or ""
        if not nonempty(text) or is_junk_track_text(text):
            continue
        s = domain(text)
        if s > best_s + 1e-9:
            best_s = s
            best = text
    if normalize_text(best) == normalize_text(current):
        return current, "no_better"
    return apply_domain_correct(best), "switch"


def rule_low_domain_to_multi_family(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if not nonempty(current):
        return current, "skip"
    cur_s = domain(current)
    if cur_s >= 0.40 and not is_junk_track_text(current):
        return current, "domain_ok"
    cands = pick_multi_family(clusters(hyp))
    for c in cands:
        text = c.get("text") or ""
        s = domain(text)
        if s >= max(0.55, cur_s + 0.10):
            out = apply_domain_correct(text)
            if normalize_text(out) != normalize_text(current):
                return out, "switch"
    return current, "no_cand"


def rule_mf_higher_domain(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    """Replace nonempty when multi-family track text has clearly higher domain."""
    if not nonempty(current):
        return current, "skip"
    cur_s = domain(current)
    cands = pick_multi_family(clusters(hyp))
    for c in cands:
        text = c.get("text") or ""
        s = domain(text)
        if s >= cur_s + 0.15 and s >= 0.55:
            out = apply_domain_correct(text)
            if normalize_text(out) != normalize_text(current):
                return out, "switch"
    return current, "no_cand"


def rule_triple_agree(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if not nonempty(current):
        return current, "skip"
    cands = clusters(hyp)
    sv = pick_engine(cands, "sensevoice")
    pf = pick_engine(cands, "paraformer")
    fr = pick_engine(cands, "firered")
    if not (nonempty(sv) and nonempty(pf) and nonempty(fr)):
        return current, "missing"
    if not (normalize_text(sv) == normalize_text(pf) == normalize_text(fr)):
        return current, "disagree"
    if is_junk_track_text(sv):
        return current, "junk"
    if normalize_text(sv) == normalize_text(current):
        return current, "same"
    return apply_domain_correct(sv), "switch"


def rule_sv_pf_agree(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if not nonempty(current):
        return current, "skip"
    cands = clusters(hyp)
    sv = pick_engine(cands, "sensevoice")
    pf = pick_engine(cands, "paraformer")
    if not nonempty(sv) or not nonempty(pf):
        return current, "missing"
    if normalize_text(sv) != normalize_text(pf):
        return current, "disagree"
    if is_junk_track_text(sv):
        return current, "junk"
    if normalize_text(sv) == normalize_text(current):
        return current, "same"
    return apply_domain_correct(sv), "switch"


def rule_empty_mf_domain55(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if nonempty(current):
        return current, "skip"
    # long_adj style guard from features
    adj = adjacent(feat) if feat else 99
    score = orig_score(trace) if trace else None
    if score is not None and score < 0.48 and adj >= 4:
        return current, "long_adj_block"
    cands = pick_multi_family(clusters(hyp))
    for c in cands:
        text = c.get("text") or ""
        if domain(text) >= 0.55:
            return apply_domain_correct(text), "switch"
    return current, "no_cand"


def rule_empty_w2_gap_fill(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    if nonempty(current):
        return current, "skip"
    if not w2 or not trace:
        return current, "no_w2"
    o = orig_score(trace)
    w = w2_score(w2)
    if o is None or w is None:
        return current, "no_score"
    if w < 0.45:
        return current, "w2_below"
    if (w - o) < 0.10 and w < 0.50:
        return current, "gap_small"
    adj = adjacent(feat) if feat else 99
    if w < 0.48 and adj >= 4:
        return current, "long_adj_block"
    # prefer multi-family, else best domain track
    cands = pick_multi_family(clusters(hyp))
    if cands and domain(cands[0].get("text") or "") >= 0.55:
        return apply_domain_correct(cands[0].get("text") or ""), "switch_mf"
    best = ""
    best_s = -1.0
    for c in clusters(hyp):
        text = c.get("text") or ""
        if not nonempty(text) or is_junk_track_text(text):
            continue
        s = domain(text)
        if s > best_s:
            best_s = s
            best = text
    if best_s >= 0.55:
        return apply_domain_correct(best), "switch_best"
    return current, "no_text"


def rule_empty_w2_ge045_any_mf(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    """Looser W2: score>=0.45 only, fill multi-family domain>=0.55."""
    if nonempty(current):
        return current, "skip"
    if not w2:
        return current, "no_w2"
    w = w2_score(w2)
    if w is None or w < 0.45:
        return current, "w2_below"
    adj = adjacent(feat) if feat else 99
    if w < 0.48 and adj >= 4:
        return current, "long_adj_block"
    cands = pick_multi_family(clusters(hyp))
    for c in cands:
        text = c.get("text") or ""
        if domain(text) >= 0.55:
            return apply_domain_correct(text), "switch"
    return current, "no_cand"


def rule_nonempty_wronglooking_to_mf(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
    """If current low domain or junk, and MF candidate clearly better domain."""
    if not nonempty(current):
        return current, "skip"
    cur_s = domain(current)
    junk = is_junk_track_text(current)
    if not junk and cur_s >= 0.50:
        return current, "ok"
    cands = pick_multi_family(clusters(hyp), min_family=2)
    for c in cands:
        text = c.get("text") or ""
        s = domain(text)
        need = 0.12 if junk else 0.18
        if s >= cur_s + need and s >= 0.55:
            out = apply_domain_correct(text)
            if normalize_text(out) != normalize_text(current):
                return out, "switch"
    return current, "no_cand"


def compose(*rules: RuleFn) -> RuleFn:
    def _fn(current: str, hyp: dict, feat: dict, w2: dict | None, trace: dict | None) -> tuple[str, str]:
        text = current
        tags: list[str] = []
        for rule in rules:
            text2, reason = rule(text, hyp, feat, w2, trace)
            if reason.startswith("switch"):
                tags.append(f"{rule.__name__}:{reason}")
                text = text2
            elif reason not in {"skip", "keep", "ok", "domain_ok", "same", "no_cand", "no_better", "no_mf", "no_text", "no_w2", "no_score", "w2_below", "gap_small", "long_adj_block", "missing", "disagree", "junk"}:
                tags.append(f"{rule.__name__}:{reason}")
        if text != current and tags:
            return text, "+".join(tags)
        if text != current:
            return text, "switch"
        return current, "keep"

    _fn.__name__ = "compose_" + "_".join(r.__name__.replace("rule_", "") for r in rules)
    return _fn


def run_variant(
    name: str,
    rule: RuleFn,
    parent: dict[str, str],
    g3: dict,
    hyps: dict,
    feats: dict,
    w2s: dict,
    traces: dict,
) -> dict:
    pred: dict[str, str] = {}
    reasons: dict[str, int] = {}
    switches: list[dict] = []
    for row_id, text in parent.items():
        new_text, reason = rule(
            text,
            hyps[row_id],
            feats.get(row_id) or {},
            w2s.get(row_id),
            traces.get(row_id),
        )
        pred[row_id] = new_text
        key = reason.split("+")[0] if reason.startswith("rule_") or ":" in reason else reason
        # bucket
        bucket = "switch" if new_text != text else reason
        if new_text != text:
            bucket = "switch"
            row = g3[row_id]
            switches.append(
                {
                    "row_id": row_id,
                    "class": row["class"],
                    "before": text,
                    "after": new_text,
                    "reason": reason,
                    "ref": row.get("reference_text") or "",
                }
            )
        reasons[bucket] = reasons.get(bucket, 0) + 1

    base_m = eval_pred(g3, parent)
    new_m = eval_pred(g3, pred)
    delta_err = int(base_m["error_chars"]) - int(new_m["error_chars"])
    delta_fa = int(new_m["false_accepts"]) - int(base_m["false_accepts"])
    q = float(new_m["quality"])
    hit_875 = q >= TARGET_Q - 1e-12
    fa_ok = int(new_m["false_accepts"]) <= FA_HARD_MAX
    soft_go = (
        q > float(base_m["quality"])
        and delta_err >= MIN_DELTA_FOR_SOFT_GO
        and fa_ok
        and delta_fa <= 2
    )
    hard_go = hit_875 and fa_ok and delta_fa <= 2

    pred_path = OUT / f"{name}_predictions.jsonl"
    write_pred(pred_path, pred)
    (OUT / f"{name}_switches.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in switches),
        encoding="utf-8",
    )
    return {
        "name": name,
        "switch_count": len(switches),
        "reasons": reasons,
        "baseline": base_m,
        "metrics": new_m,
        "delta_error_chars": delta_err,
        "delta_false_accepts": delta_fa,
        "quality": q,
        "hit_875": hit_875,
        "soft_go": soft_go,
        "hard_go": hard_go,
        "predictions": str(pred_path),
    }


def oracle_track_exact(parent: dict[str, str], g3: dict, hyps: dict) -> dict:
    """Upper bound only: if track pool contains exact ref, use it. Not deployable."""
    pred = dict(parent)
    n = 0
    for row_id, text in parent.items():
        row = g3[row_id]
        if row["class"] not in {"positive", "pos"}:
            continue
        ref_n = normalize_text(row.get("reference_text") or "")
        if not ref_n:
            continue
        for c in clusters(hyps[row_id]):
            if not is_track(c):
                continue
            tn = normalize_text(c.get("text") or "")
            if tn == ref_n:
                if normalize_text(text) != ref_n:
                    pred[row_id] = c.get("text") or ""
                    n += 1
                break
    base_m = eval_pred(g3, parent)
    new_m = eval_pred(g3, pred)
    return {
        "name": "ORACLE_track_exact_pos_only",
        "switch_count": n,
        "delta_error_chars": int(base_m["error_chars"]) - int(new_m["error_chars"]),
        "delta_false_accepts": int(new_m["false_accepts"]) - int(base_m["false_accepts"]),
        "metrics": new_m,
        "deployable": False,
    }


def oracle_pool_exact(parent: dict[str, str], g3: dict, hyps: dict) -> dict:
    pred = dict(parent)
    n = 0
    for row_id, text in parent.items():
        row = g3[row_id]
        if row["class"] not in {"positive", "pos"}:
            continue
        ref_n = normalize_text(row.get("reference_text") or "")
        if not ref_n:
            continue
        found = None
        for c in clusters(hyps[row_id]) + full_clusters(hyps[row_id]):
            if normalize_text(c.get("text") or "") == ref_n:
                found = c.get("text") or ""
                break
        if found is not None and normalize_text(text) != ref_n:
            pred[row_id] = found
            n += 1
    base_m = eval_pred(g3, parent)
    new_m = eval_pred(g3, pred)
    return {
        "name": "ORACLE_any_pool_exact_pos_only",
        "switch_count": n,
        "delta_error_chars": int(base_m["error_chars"]) - int(new_m["error_chars"]),
        "delta_false_accepts": int(new_m["false_accepts"]) - int(base_m["false_accepts"]),
        "metrics": new_m,
        "deployable": False,
        "quality": float(new_m["quality"]),
    }


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    parent = load_pred(PARENT)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    w2s = _load_jsonl(W2_TRACE) if W2_TRACE.exists() else {}
    # gate features for orig score live in FEAT; W2 in W2_TRACE
    # orig_score expects FEAT-like candidates; gray replay uses TRACE for orig in some paths
    # Here FEAT has recipes; check A_DOMAIN_R2_GATE_FEATURES for score fields.
    # Prefer dedicated TRACE if present.
    from tools.r2g3_gray_firered_replay import TRACE

    traces = _load_jsonl(TRACE) if TRACE.exists() else feats

    variants: list[tuple[str, RuleFn]] = [
        ("junk_to_mf", rule_junk_to_multi_family),
        ("junk_to_best_domain", rule_junk_to_best_domain_track),
        ("low_domain_to_mf", rule_low_domain_to_multi_family),
        ("mf_higher_domain", rule_mf_higher_domain),
        ("triple_agree", rule_triple_agree),
        ("sv_pf_agree", rule_sv_pf_agree),
        ("empty_mf_d55", rule_empty_mf_domain55),
        ("empty_w2_gap", rule_empty_w2_gap_fill),
        ("empty_w2_ge045_mf", rule_empty_w2_ge045_any_mf),
        ("nonempty_wronglooking_mf", rule_nonempty_wronglooking_to_mf),
        (
            "combo_junk_mf_plus_w2",
            compose(rule_junk_to_multi_family, rule_empty_w2_ge045_any_mf),
        ),
        (
            "combo_wronglooking_plus_w2",
            compose(rule_nonempty_wronglooking_to_mf, rule_empty_w2_ge045_any_mf),
        ),
        (
            "combo_lowdom_mf_plus_w2gap",
            compose(rule_low_domain_to_multi_family, rule_empty_w2_gap_fill),
        ),
        (
            "combo_all_safeish",
            compose(
                rule_junk_to_multi_family,
                rule_mf_higher_domain,
                rule_empty_w2_gap_fill,
            ),
        ),
    ]

    results = []
    for name, rule in variants:
        results.append(run_variant(name, rule, parent, g3, hyps, feats, w2s, traces))

    oracles = [
        oracle_track_exact(parent, g3, hyps),
        oracle_pool_exact(parent, g3, hyps),
    ]

    best = max(results, key=lambda r: (r["hard_go"], r["quality"], r["delta_error_chars"]))
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_P3_SURGICAL_SELECT_20260904",
        "parent": str(PARENT),
        "parent_q": 0.869097174166853,
        "target_q": TARGET_Q,
        "need_delta_err_approx": 112,
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
        "b_score_claimed": False,
        "formal_default_modified": False,
        "variants": results,
        "oracles_not_deployable": oracles,
        "best_variant": best["name"],
        "best_quality": best["quality"],
        "best_delta_error_chars": best["delta_error_chars"],
        "best_delta_fa": best["delta_false_accepts"],
        "hit_875": bool(best["hard_go"]),
        "status": (
            "GO_HIT_875"
            if best["hard_go"]
            else ("SOFT_IMPROVE" if best["soft_go"] else "NO_VARIANT_REACHES_875")
        ),
    }
    (OUT / "EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "status": receipt["status"],
        "best": {
            "name": best["name"],
            "q": best["quality"],
            "d_err": best["delta_error_chars"],
            "d_fa": best["delta_false_accepts"],
            "switches": best["switch_count"],
            "hit_875": best["hit_875"],
        },
        "leaderboard": sorted(
            [
                {
                    "name": r["name"],
                    "q": r["quality"],
                    "d_err": r["delta_error_chars"],
                    "d_fa": r["delta_false_accepts"],
                    "sw": r["switch_count"],
                }
                for r in results
            ],
            key=lambda x: (-x["q"], -x["d_err"]),
        )[:8],
        "oracles": oracles,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return receipt


if __name__ == "__main__":
    main()
