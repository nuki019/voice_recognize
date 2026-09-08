"""Full-A cache rule ablations for failover slots S11–S12.

Does not modify v5_post_block. Not Dataset B.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from tools.r2g3_gray_firered_replay import (
    FEAT,
    G1_ROWS,
    G3_ROWS,
    HYP,
    TRACE,
    W2_TRACE,
    adjacent,
    eval_pred,
    full_pool,
    is_junk_track_text,
    nonempty,
    orig_score,
    pick_clean_track,
    pick_raw_firered,
    pick_track_firered,
    track_pool,
    w2_score,
    _load_jsonl,
    _load_rows,
)

OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_failover_campaign_20260828/rule_replay"
)


def maybe_raw(hyp: dict, text: str, domain_min: float) -> str:
    if not nonempty(text) or not is_junk_track_text(text):
        return text
    raw = pick_raw_firered(full_pool(hyp, "G1_high_recall"))
    if nonempty(raw) and float(score_domain_command(raw).score) >= domain_min:
        return correct_domain_text(raw).text
    clean = pick_clean_track(track_pool(hyp, "G1_high_recall"))
    if nonempty(clean):
        return correct_domain_text(clean).text
    return text


def gate_fill(g3, g1, traces, feats, hyps, w2, gray_adj: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for row_id, row in g3.items():
        text = row["prediction_text"]
        score = orig_score(traces[row_id])
        adj = adjacent(feats[row_id])
        dual = w2_score(w2[row_id])
        base = score if score is not None else 0.0
        if not nonempty(text) and score is not None and 0.42 <= score < 0.45 and adj <= gray_adj:
            text = g1[row_id]["prediction_text"]
        if not nonempty(text) and dual is not None and dual >= 0.45 and (dual - base) >= 0.10:
            text = g1[row_id]["prediction_text"]
        g1_text = g1[row_id]["prediction_text"]
        if not nonempty(text) and nonempty(g1_text) and score_domain_command(g1_text).score >= 0.7:
            text = pick_track_firered(track_pool(hyps[row_id], "G1_high_recall")) or g1_text
        if nonempty(text):
            fired = pick_track_firered(track_pool(hyps[row_id], "G1_high_recall"))
            if fired:
                text = fired
        out[row_id] = text
    return out


def run_variant(name: str, gray_adj: int, raw_min: float) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    g1 = _load_rows(G1_ROWS)
    traces = _load_jsonl(TRACE)
    feats = _load_jsonl(FEAT)
    hyps = _load_jsonl(HYP)
    w2 = _load_jsonl(W2_TRACE)
    gated = gate_fill(g3, g1, traces, feats, hyps, w2, gray_adj)
    pred = {row_id: maybe_raw(hyps[row_id], text, raw_min) for row_id, text in gated.items()}
    metrics = eval_pred(g3, pred)
    path = OUT / f"{name}_predictions.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False) + "\n")
    receipt = {"name": name, "gray_adj": gray_adj, "raw_min": raw_min, "predictions": str(path), **metrics}
    (OUT / f"{name}_EVAL.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s11", action="store_true")
    parser.add_argument("--s12", action="store_true")
    args = parser.parse_args()
    if args.s11:
        run_variant("s11_raw_min_060", gray_adj=2, raw_min=0.60)
    if args.s12:
        run_variant("s12_gray_adj_1", gray_adj=1, raw_min=0.55)
    if not (args.s11 or args.s12):
        parser.error("need --s11 and/or --s12")


if __name__ == "__main__":
    main()
