# -*- coding: utf-8 -*-
"""Extra FR-agree variants on P3 parent. Appends to surgical OUT."""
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


def load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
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


def dom(text: str) -> float:
    return float(score_domain_command(text or "").score)


def run(name: str, fn, parent, g3, hyps, feats, traces, w2s) -> dict:
    pred: dict[str, str] = {}
    switches = 0
    for row_id, text in parent.items():
        new_text, _reason = fn(
            text,
            hyps[row_id],
            feats.get(row_id) or {},
            traces.get(row_id),
            w2s.get(row_id),
        )
        pred[row_id] = new_text
        if new_text != text:
            switches += 1
    base = eval_pred(g3, parent)
    new_m = eval_pred(g3, pred)
    d_err = int(base["error_chars"]) - int(new_m["error_chars"])
    d_fa = int(new_m["false_accepts"]) - int(base["false_accepts"])
    path = OUT / f"{name}_predictions.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps(
                    {"row_id": row_id, "prediction_text": pred[row_id]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {
        "name": name,
        "quality": float(new_m["quality"]),
        "error_chars": int(new_m["error_chars"]),
        "false_accepts": int(new_m["false_accepts"]),
        "positive_rejects": int(new_m["positive_rejects"]),
        "cer": float(new_m["cer"]),
        "rr": float(new_m["rr"]),
        "delta_error_chars": d_err,
        "delta_false_accepts": d_fa,
        "switches": switches,
        "hit_875": float(new_m["quality"]) >= 0.875 - 1e-12,
        "predictions": str(path),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parent = load_pred(PARENT)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)
    w2s = _load_jsonl(W2_TRACE)

    def fr_agree_sv_or_pf_any(cur, hyp, feat, tr, w2):
        fr, sv, pf = engines(hyp)
        if not nonempty(fr) or is_junk_track_text(fr):
            return cur, "x"
        agree = (nonempty(sv) and normalize_text(fr) == normalize_text(sv)) or (
            nonempty(pf) and normalize_text(fr) == normalize_text(pf)
        )
        if not agree or normalize_text(fr) == normalize_text(cur):
            return cur, "x"
        return correct_domain_text(fr).text, "sw"

    def fr_agree_sv_or_pf_d55(cur, hyp, feat, tr, w2):
        fr, sv, pf = engines(hyp)
        if not nonempty(fr) or is_junk_track_text(fr) or dom(fr) < 0.55:
            return cur, "x"
        agree = (nonempty(sv) and normalize_text(fr) == normalize_text(sv)) or (
            nonempty(pf) and normalize_text(fr) == normalize_text(pf)
        )
        if not agree or normalize_text(fr) == normalize_text(cur):
            return cur, "x"
        return correct_domain_text(fr).text, "sw"

    def fr_agree_both(cur, hyp, feat, tr, w2):
        fr, sv, pf = engines(hyp)
        if not (nonempty(fr) and nonempty(sv) and nonempty(pf)):
            return cur, "x"
        if is_junk_track_text(fr):
            return cur, "x"
        if not (normalize_text(fr) == normalize_text(sv) == normalize_text(pf)):
            return cur, "x"
        if normalize_text(fr) == normalize_text(cur):
            return cur, "x"
        return correct_domain_text(fr).text, "sw"

    def fr_agree_empty_only(cur, hyp, feat, tr, w2):
        if nonempty(cur):
            return cur, "x"
        return fr_agree_sv_or_pf_d55(cur, hyp, feat, tr, w2)

    def fr_agree_nonempty_only(cur, hyp, feat, tr, w2):
        if not nonempty(cur):
            return cur, "x"
        return fr_agree_sv_or_pf_d55(cur, hyp, feat, tr, w2)

    def fr_agree_or_w2_empty(cur, hyp, feat, tr, w2):
        text, reason = fr_agree_sv_or_pf_d55(cur, hyp, feat, tr, w2)
        if reason == "sw":
            return text, reason
        if nonempty(cur) or not w2 or not tr:
            return cur, "x"
        w = w2_score(w2)
        if w is None or w < 0.45:
            return cur, "x"
        if w < 0.48 and adjacent(feat) >= 4:
            return cur, "x"
        fr, _sv, _pf = engines(hyp)
        if nonempty(fr) and not is_junk_track_text(fr) and dom(fr) >= 0.55:
            return correct_domain_text(fr).text, "sw"
        return cur, "x"

    def pf_short_with_fr(cur, hyp, feat, tr, w2):
        fr, _sv, pf = engines(hyp)
        if not nonempty(pf) or is_junk_track_text(pf) or dom(pf) < 0.55:
            return cur, "x"
        if nonempty(fr) and normalize_text(fr) != normalize_text(pf):
            return cur, "x"
        if normalize_text(pf) == normalize_text(cur):
            return cur, "x"
        cur_n = normalize_text(cur)
        pf_n = normalize_text(pf)
        if cur_n and not is_junk_track_text(cur) and not (len(cur_n) >= len(pf_n) + 3):
            return cur, "x"
        return correct_domain_text(pf).text, "sw"

    def fr_agree_d55_plus_w2_mf(cur, hyp, feat, tr, w2):
        text, reason = fr_agree_sv_or_pf_d55(cur, hyp, feat, tr, w2)
        if reason == "sw":
            return text, reason
        if nonempty(cur) or not w2:
            return cur, "x"
        w = w2_score(w2)
        if w is None or w < 0.45:
            return cur, "x"
        if w < 0.48 and adjacent(feat) >= 4:
            return cur, "x"
        # multi-family fill
        best = ""
        best_s = -1.0
        for cluster in track_pool(hyp).get("clusters") or []:
            fam = int(cluster.get("family_support") or 0)
            t = cluster.get("text") or ""
            if fam < 2 or not nonempty(t) or is_junk_track_text(t):
                continue
            s = dom(t)
            if s > best_s:
                best_s = s
                best = t
        if best_s >= 0.55:
            return correct_domain_text(best).text, "sw"
        return cur, "x"

    def fr_or_pf_agree_sv(cur, hyp, feat, tr, w2):
        """If SV agrees with FR or PF, take that agreed text when better domain / empty / junk."""
        fr, sv, pf = engines(hyp)
        cand = ""
        if nonempty(sv) and nonempty(fr) and normalize_text(sv) == normalize_text(fr):
            cand = fr
        elif nonempty(sv) and nonempty(pf) and normalize_text(sv) == normalize_text(pf):
            cand = sv
        elif nonempty(pf) and nonempty(fr) and normalize_text(pf) == normalize_text(fr):
            cand = fr
        if not nonempty(cand) or is_junk_track_text(cand) or dom(cand) < 0.55:
            return cur, "x"
        if normalize_text(cand) == normalize_text(cur):
            return cur, "x"
        if nonempty(cur) and not is_junk_track_text(cur) and dom(cur) >= dom(cand):
            return cur, "x"
        return correct_domain_text(cand).text, "sw"

    variants = [
        ("fr_agree_svpf_any", fr_agree_sv_or_pf_any),
        ("fr_agree_svpf_d55", fr_agree_sv_or_pf_d55),
        ("fr_agree_both", fr_agree_both),
        ("fr_agree_empty_only", fr_agree_empty_only),
        ("fr_agree_nonempty_only", fr_agree_nonempty_only),
        ("fr_agree_or_w2_empty", fr_agree_or_w2_empty),
        ("pf_short_with_fr", pf_short_with_fr),
        ("fr_agree_d55_plus_w2_mf", fr_agree_d55_plus_w2_mf),
        ("fr_or_pf_agree_sv", fr_or_pf_agree_sv),
    ]

    results = [run(name, fn, parent, g3, hyps, feats, traces, w2s) for name, fn in variants]
    results.sort(key=lambda r: (-r["hit_875"], -r["quality"], -r["delta_error_chars"]))
    receipt = {
        "artifact_type": "XH202615_R2G3_P3_FR_AGREE_SWEEP_20260904",
        "parent_q": 0.869097174166853,
        "target_q": 0.875,
        "results": results,
        "best": results[0],
        "status": "GO_HIT_875" if results[0]["hit_875"] else "NO_HIT_875",
    }
    (OUT / "FR_AGREE_SWEEP_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": receipt["status"], "best": results[0], "top": results[:6]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
