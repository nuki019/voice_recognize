"""Cache-only SV+PF consensus on the frozen firered_no_maxdomain predictions.

Switch only when the current line is nonempty, SenseVoice and Paraformer
track-top1 normalize to the same non-junk text, and that text differs from
the current output. Empty rejects stay empty. No reference text in the rule.

Does not modify v5_post_block or the B-pack default.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.metrics import normalize_text
from tools.r2g3_gray_firered_replay import (
    G3_ROWS,
    HYP,
    eval_pred,
    is_junk_track_text,
    nonempty,
    track_pool,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_selector_replay import exact_in_pool_stats

BASE_PRED = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"
)
OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_sv_pf_consensus_20260828"
)
FA_BUDGET = 47
MIN_DELTA_CHARS = 30


def _origins(cluster: dict) -> list[str]:
    return [str(item) for item in (cluster.get("origins") or [])]


def pick_engine_track_text(pool: dict, engine: str) -> str:
    want = [f"track_{engine}_top1", f"track_{engine}_top2"]
    by_name: dict[str, str] = {}
    for cluster in pool.get("clusters") or []:
        text = cluster.get("text") or ""
        for origin in _origins(cluster):
            if origin in want and origin not in by_name:
                by_name[origin] = text
    for key in want:
        if nonempty(by_name.get(key)):
            return by_name[key]
    return ""


def maybe_sv_pf_consensus(hyp: dict, current: str) -> tuple[str, str]:
    if not nonempty(current):
        return current, "keep_empty"
    pool = track_pool(hyp, "G1_high_recall")
    sense = pick_engine_track_text(pool, "sensevoice")
    para = pick_engine_track_text(pool, "paraformer")
    if not nonempty(sense) or not nonempty(para):
        return current, "missing_engine"
    if normalize_text(sense) != normalize_text(para):
        return current, "sv_pf_disagree"
    if normalize_text(sense) == normalize_text(current):
        return current, "already_same"
    if is_junk_track_text(sense):
        return current, "agree_but_junk"
    return sense, "switch"


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    baseline: dict[str, str] = {}
    with BASE_PRED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            baseline[str(row["row_id"])] = row.get("prediction_text") or ""

    pred: dict[str, str] = {}
    reasons: dict[str, int] = {}
    switched: list[str] = []
    for row_id, text in baseline.items():
        new_text, reason = maybe_sv_pf_consensus(hyps[row_id], text)
        pred[row_id] = new_text
        reasons[reason] = reasons.get(reason, 0) + 1
        if reason == "switch":
            switched.append(row_id)

    base_metrics = eval_pred(g3, baseline)
    new_metrics = eval_pred(g3, pred)
    base_metrics["exact_miss"] = exact_in_pool_stats(g3, hyps, baseline)
    new_metrics["exact_miss"] = exact_in_pool_stats(g3, hyps, pred)
    delta_chars = int(base_metrics["error_chars"]) - int(new_metrics["error_chars"])
    delta_fa = int(new_metrics["false_accepts"]) - int(base_metrics["false_accepts"])
    q_up = float(new_metrics["quality"]) > float(base_metrics["quality"])
    fa_ok = int(new_metrics["false_accepts"]) <= FA_BUDGET
    go = bool(q_up and delta_chars >= MIN_DELTA_CHARS and fa_ok and delta_fa <= 0)

    pred_path = OUT / "sv_pf_consensus_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False)
                + "\n"
            )

    switch_rows = []
    for row_id in switched:
        row = g3[row_id]
        switch_rows.append(
            {
                "row_id": row_id,
                "class": row["class"],
                "before": baseline[row_id],
                "after": pred[row_id],
            }
        )
    (OUT / "switches.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in switch_rows),
        encoding="utf-8",
    )

    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_SV_PF_CONSENSUS_REPLAY",
        "status": "GO_PORT_TO_RUNTIME" if go else "STOP_KEEP_FIRERED_NO_MAXDOMAIN",
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "new_inference": False,
        "baseline": "firered_no_max_domain",
        "rule": "nonempty current; track SenseVoice top1/2 and Paraformer top1/2 same after normalize; not junk; replace current",
        "switch_count": len(switched),
        "reasons": reasons,
        "baseline_metrics": base_metrics,
        "consensus_metrics": new_metrics,
        "delta_error_chars": delta_chars,
        "delta_false_accepts": delta_fa,
        "fa_budget": FA_BUDGET,
        "go_gate": {
            "quality_up": q_up,
            "delta_chars_ge_30": delta_chars >= MIN_DELTA_CHARS,
            "fa_le_47": fa_ok,
            "fa_not_up": delta_fa <= 0,
        },
        "paths": {
            "predictions": str(pred_path),
            "switches": str(OUT / "switches.jsonl"),
        },
        "next_if_stop": "Fun-ASR-Nano-2512 on target-track subset (pool ceiling + hard reject), not mixture",
    }
    (OUT / "EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: receipt[k] for k in ("status", "switch_count", "delta_error_chars", "delta_false_accepts", "baseline_metrics", "consensus_metrics", "reasons")}, ensure_ascii=False, indent=2))
    return receipt


if __name__ == "__main__":
    main()
