"""Cache-only selector ablations on the living R2G3 challenger.

Does not modify v5_post_block. Does not claim Dataset B.
Selector rules are input-only: no reference text, no A lexicon.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import cer_counts, normalize_text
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
    maybe_raw_challenger,
    nonempty,
    orig_score,
    pick_max_domain,
    pick_track_firered,
    track_pool,
    w2_score,
    _load_jsonl,
    _load_rows,
)

OUT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_selector_replay_20260828")
PRED_CHALLENGER = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
)
FA_BUDGET = 47


def _gate_fill(g3, g1, traces, feats, hyps, w2) -> dict[str, str]:
    out: dict[str, str] = {}
    for row_id, row in g3.items():
        text = row["prediction_text"]
        score = orig_score(traces[row_id])
        adj = adjacent(feats[row_id])
        dual = w2_score(w2[row_id])
        base = score if score is not None else 0.0
        if not nonempty(text) and score is not None and 0.42 <= score < 0.45 and adj <= 2:
            text = g1[row_id]["prediction_text"]
        if not nonempty(text) and dual is not None and dual >= 0.45 and (dual - base) >= 0.10:
            text = g1[row_id]["prediction_text"]
        g1_text = g1[row_id]["prediction_text"]
        if not nonempty(text) and nonempty(g1_text) and score_domain_command(g1_text).score >= 0.7:
            text = pick_track_firered(track_pool(hyps[row_id], "G1_high_recall")) or g1_text
        out[row_id] = text
    return out


def _clusters(hyp: dict) -> list[dict]:
    return list(track_pool(hyp, "G1_high_recall").get("clusters") or [])


def _firered_hits(cluster: dict) -> int:
    return sum(
        1
        for origin in (cluster.get("origins") or [])
        if "firered" in str(origin) and "track" in str(origin)
    )


def pick_family_then_firered(hyp: dict, current: str) -> str:
    """Prefer multi-ASR agreement on the target track, then FireRed, then current."""

    ranked: list[tuple[int, int, float, int, str]] = []
    for cluster in _clusters(hyp):
        text = cluster.get("text") or ""
        if not nonempty(text) or is_junk_track_text(text):
            continue
        family = int(cluster.get("family_support") or 0)
        fire = _firered_hits(cluster)
        domain = float(score_domain_command(text).score)
        ranked.append((family, fire, domain, -len(normalize_text(text)), text))
    if not ranked:
        fired = pick_track_firered(track_pool(hyp, "G1_high_recall"))
        return fired or current
    ranked.sort(reverse=True)
    return correct_domain_text(ranked[0][4]).text


def pick_max_domain_if_junk(hyp: dict, current: str) -> str:
    if nonempty(current) and not is_junk_track_text(current):
        return current
    return pick_max_domain(track_pool(hyp, "G1_high_recall"), current)


def exact_in_pool_stats(g3, hyps, pred) -> dict:
    n = waste = track_top = 0
    for row_id, row in g3.items():
        if row["class"] != "positive":
            continue
        ref = normalize_text(row["reference_text"])
        cur = normalize_text(pred.get(row_id, ""))
        if not ref or cur == ref:
            continue
        texts = []
        for pool in (track_pool(hyps[row_id]), full_pool(hyps[row_id])):
            for cluster in pool.get("clusters") or []:
                texts.append(cluster.get("text") or "")
            texts.append((pool.get("fixed") or {}).get("content") or "")
        if any(normalize_text(text) == ref for text in texts):
            n += 1
            waste += cer_counts(row["reference_text"], pred.get(row_id, ""))[0]
            track_texts = [cluster.get("text") or "" for cluster in _clusters(hyps[row_id])]
            if any(normalize_text(text) == ref for text in track_texts):
                track_top += 1
    return {"exact_in_pool_but_wrong": n, "waste_chars": waste, "exact_on_track": track_top}


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    g1 = _load_rows(G1_ROWS)
    traces = _load_jsonl(TRACE)
    feats = _load_jsonl(FEAT)
    hyps = _load_jsonl(HYP)
    w2 = _load_jsonl(W2_TRACE)
    gated = _gate_fill(g3, g1, traces, feats, hyps, w2)
    challenger = {}
    with PRED_CHALLENGER.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            challenger[row["row_id"]] = row.get("prediction_text") or ""

    fired = {}
    for row_id, text in gated.items():
        if nonempty(text):
            track_fire = pick_track_firered(track_pool(hyps[row_id], "G1_high_recall"))
            if track_fire:
                text = track_fire
        fired[row_id] = text

    variants = {
        "living_challenger": challenger,
        "firered_no_max_domain": {
            row_id: maybe_raw_challenger(hyps[row_id], text) for row_id, text in fired.items()
        },
        "max_domain_only_if_junk": {
            row_id: maybe_raw_challenger(
                hyps[row_id], pick_max_domain_if_junk(hyps[row_id], text)
            )
            for row_id, text in fired.items()
        },
        "family_then_firered": {
            row_id: maybe_raw_challenger(
                hyps[row_id],
                pick_family_then_firered(hyps[row_id], text) if nonempty(text) else text,
            )
            for row_id, text in gated.items()
        },
    }

    scored = {}
    for name, pred in variants.items():
        metrics = eval_pred(g3, pred)
        metrics["exact_miss"] = exact_in_pool_stats(g3, hyps, pred)
        scored[name] = metrics
        path = OUT / f"{name}_predictions.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row_id in sorted(pred):
                handle.write(
                    json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False)
                    + "\n"
                )

    base = scored["living_challenger"]
    legal = []
    for name, metrics in scored.items():
        if name == "living_challenger":
            continue
        fa_ok = metrics["false_accepts"] <= FA_BUDGET
        better = metrics["quality"] > base["quality"] and metrics["error_chars"] < base["error_chars"]
        if fa_ok and better:
            legal.append(name)
    winner = None
    if legal:
        winner = max(legal, key=lambda name: (scored[name]["quality"], -scored[name]["false_accepts"]))
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_SELECTOR_REPLAY",
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": True,
        "runtime_iteration_id": "20260828_firered_no_maxdomain",
        "fa_budget": FA_BUDGET,
        "variants": scored,
        "winner": winner,
        "decision": "PORT_WINNER_TO_RUNTIME" if winner else "KEEP_LIVING_CHALLENGER",
        "rules_frozen_before_eval": {
            "firered_no_max_domain": "keep track FireRed; skip max domain; junk still raw-challenger",
            "max_domain_only_if_junk": "max domain only when current is junk",
            "family_then_firered": "non-junk track cluster with max family_support then FireRed hits then domain",
        },
        "note": "Cache replay. No new GPU. Selector cannot empty an accepted line.",
    }
    (OUT / "EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"decision": receipt["decision"], "winner": winner, "variants": scored}, ensure_ascii=False, indent=2))
    return receipt


if __name__ == "__main__":
    main()
