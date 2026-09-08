"""Diagnose same-gender different-timbre false accepts on sealed R2 features."""

from __future__ import annotations

import json
from pathlib import Path

from src.metrics import cer_counts, normalize_text
from tools.r2g3_gray_firered_replay import G3_ROWS, TRACE, W2_TRACE, FEAT, _load_jsonl, _load_rows, orig_score, w2_score, adjacent, nonempty

R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
PRED = R2 / "diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
OUT = R2 / "diagnostics/R2G3_fa_timbre_20260828"


def top_pair(feat: dict) -> tuple[float | None, float | None, float | None, int]:
    paths = ((feat.get("recipes") or {}).get("coverage_top1_mean") or {}).get("top_paths") or []
    if not paths:
        return None, None, None, 99
    path = paths[0] or {}
    campp = path.get("campp_similarity")
    eres = path.get("eres2netv2_similarity")
    score = path.get("score")
    adj = path.get("longest_adjacent_windows")
    return (
        None if campp is None else float(campp),
        None if eres is None else float(eres),
        None if score is None else float(score),
        99 if adj is None else int(adj),
    )


def how_filled(row_id: str, g3_text: str, cur: str, score, dual, adj, g1_nonempty: bool) -> str:
    if nonempty(g3_text):
        return "声学门本来就放过"
    if nonempty(cur):
        if score is not None and 0.42 <= score < 0.45 and adj <= 2:
            return "灰区填空写出来的"
        if dual is not None and score is not None and dual >= 0.45 and (dual - score) >= 0.10:
            return "双尺度唤醒抬分后写出来的"
        return "领域句填空写出来的"
    return "空"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    traces = _load_jsonl(TRACE)
    feats = _load_jsonl(FEAT)
    w2 = _load_jsonl(W2_TRACE)
    pred = {}
    with PRED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            pred[row["row_id"]] = row.get("prediction_text") or ""

    fa_rows = []
    for row_id, row in g3.items():
        if row["class"] == "positive":
            continue
        cur = pred[row_id]
        if not nonempty(cur):
            continue
        campp, eres, path_score, adj_path = top_pair(feats[row_id])
        score = orig_score(traces[row_id])
        dual = w2_score(w2[row_id])
        adj = adjacent(feats[row_id])
        fa_rows.append(
            {
                "row_id": row_id,
                "source": how_filled(row_id, row["prediction_text"], cur, score, dual, adj, True),
                "orig_score": score,
                "w2_score": dual,
                "campp": campp,
                "eres": eres,
                "min_backbone": None if campp is None or eres is None else min(campp, eres),
                "gap": None if campp is None or eres is None else abs(campp - eres),
                "text": cur,
            }
        )

    def stats(rows: list[dict], key: str) -> dict:
        xs = [row[key] for row in rows if row.get(key) is not None]
        xs.sort()
        if not xs:
            return {"n": 0}
        return {"n": len(xs), "median": xs[len(xs) // 2], "p10": xs[max(0, int(0.1 * len(xs)))], "max": xs[-1], "min": xs[0]}

    # Correct rejects for comparison
    cr = []
    for row_id, row in g3.items():
        if row["class"] == "positive" or nonempty(pred[row_id]):
            continue
        campp, eres, _, _ = top_pair(feats[row_id])
        cr.append({"campp": campp, "eres": eres, "orig": orig_score(traces[row_id]), "min_backbone": None if campp is None or eres is None else min(campp, eres)})

    # Simulate extra reject: current nonempty but min(campp,eres) < thr
    # Only empty those that current system outputs; measure extra pos rejects too
    def sim(thr: float, also_gap: float | None = None) -> dict:
        extra_fa_killed = 0
        extra_pos_killed = 0
        pos_err_add = 0
        for row_id, row in g3.items():
            cur = pred[row_id]
            if not nonempty(cur):
                continue
            campp, eres, _, _ = top_pair(feats[row_id])
            if campp is None or eres is None:
                continue
            hit = min(campp, eres) < thr
            if also_gap is not None:
                hit = hit or abs(campp - eres) >= also_gap
            if not hit:
                continue
            if row["class"] != "positive":
                extra_fa_killed += 1
            else:
                extra_pos_killed += 1
                e0, n = cer_counts(row["reference_text"], cur)
                e1, _ = cer_counts(row["reference_text"], "")
                pos_err_add += e1 - e0
        fa_now = 44
        fa_new = fa_now - extra_fa_killed
        rr = (474 - fa_new) / 474
        err_now = 1974
        err_new = err_now + pos_err_add
        cer = err_new / 9512
        q = 0.5 * (1 - cer) + 0.5 * rr
        return {
            "thr": thr,
            "gap": also_gap,
            "fa_killed": extra_fa_killed,
            "fa_left": fa_new,
            "pos_killed": extra_pos_killed,
            "extra_error_chars": pos_err_add,
            "cer": cer,
            "rr": rr,
            "quality": q,
        }

    source_counts: dict[str, int] = {}
    for row in fa_rows:
        source_counts[row["source"]] = source_counts.get(row["source"], 0) + 1

    sims = [sim(t) for t in (0.36, 0.38, 0.40, 0.42, 0.45)]
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_FA_TIMBRE_DIAGNOSTIC",
        "b_clean_claim": False,
        "n_false_accept": len(fa_rows),
        "how_they_got_out": source_counts,
        "fa_campp": stats(fa_rows, "campp"),
        "fa_eres": stats(fa_rows, "eres"),
        "fa_min_backbone": stats(fa_rows, "min_backbone"),
        "fa_gap": stats(fa_rows, "gap"),
        "correct_reject_min_backbone": stats(cr, "min_backbone"),
        "require_both_backbones_min": sims,
        "note": "Same-gender different-timbre: CAM++/ERes2NetV2 still score the winning path high. Extra min-backbone gate is A diagnostic only.",
    }
    (OUT / "RECEIPT.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "false_accepts.jsonl").open("w", encoding="utf-8") as handle:
        for row in sorted(fa_rows, key=lambda item: (item.get("min_backbone") is None, -(item.get("min_backbone") or 0))):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
