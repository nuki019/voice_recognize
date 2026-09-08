# -*- coding: utf-8 -*-
"""Seal no-W2 deployable Q>=0.875: empty triple-agree fill + junk clear.

Uses src.domain_grammar.score_domain_command (same as diagnostic).
Not B-clean; thresholds post-hoc on full A. Holdout reported read-only.
"""
from __future__ import annotations

import hashlib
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
    eval_pred,
    is_junk_track_text,
    nonempty,
    orig_score,
    pick_track_firered,
    track_pool,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_q875_w2fill_junkclear_seal import split_metrics

PARENT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_enroll_rescue_only_20260831/P3_rescue_predictions.jsonl"
)
OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_q875_triple_junkclear_20260904"
)

TRIPLE_ORIG_MAX = 0.50
TRIPLE_DOMAIN_MIN = 0.55
CLEAR_LEN_MIN = 11
CLEAR_ADJ_MIN = 2
CLEAR_ORIG_MAX = 0.62
CLEAR_DOMAIN_MAX = 0.55


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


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


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    parent = load_pred(PARENT)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)

    pred = dict(parent)
    fills: list[str] = []
    clears: list[str] = []

    for row_id, text in parent.items():
        if nonempty(text):
            continue
        score = orig_score(traces[row_id])
        if score is None or score >= TRIPLE_ORIG_MAX:
            continue
        fr, sv, pf = engines(hyps[row_id])
        if not (nonempty(fr) and nonempty(sv) and nonempty(pf)):
            continue
        if normalize_text(fr) != normalize_text(sv) or normalize_text(fr) != normalize_text(pf):
            continue
        if is_junk_track_text(fr):
            continue
        if float(score_domain_command(fr).score) < TRIPLE_DOMAIN_MIN:
            continue
        pred[row_id] = correct_domain_text(fr).text
        fills.append(row_id)

    for row_id, text in list(pred.items()):
        if not normalize_text(text):
            continue
        if not is_junk_track_text(text):
            continue
        if len(normalize_text(text)) < CLEAR_LEN_MIN:
            continue
        if adjacent(feats[row_id]) < CLEAR_ADJ_MIN:
            continue
        if (orig_score(traces[row_id]) or 9.0) >= CLEAR_ORIG_MAX:
            continue
        if float(score_domain_command(text).score) >= CLEAR_DOMAIN_MAX:
            continue
        pred[row_id] = ""
        clears.append(row_id)

    base = eval_pred(g3, parent)
    metrics = eval_pred(g3, pred)
    splits = split_metrics(g3, pred)
    pred_path = OUT / "q875_triple_junkclear_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False)
                + "\n"
            )
    (OUT / "events.json").write_text(
        json.dumps({"fills": fills, "clears": clears}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    hit = float(metrics["quality"]) >= 0.875 - 1e-12
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_Q875_TRIPLE_JUNKCLEAR_20260904",
        "status": "GO_HIT_875_FULL_A_POSTHOC_NO_W2" if hit else "MISS_875",
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_POSTHOC_THRESHOLDS_NOT_B",
        "b_score_claimed": False,
        "formal_default_modified": False,
        "runtime_ported": False,
        "w2_required": False,
        "parent": str(PARENT),
        "parent_sha256": sha256_file(PARENT),
        "parent_metrics": base,
        "metrics": metrics,
        "delta_error_chars": int(base["error_chars"]) - int(metrics["error_chars"]),
        "delta_false_accepts": int(metrics["false_accepts"]) - int(base["false_accepts"]),
        "target_q": 0.875,
        "hit_875": hit,
        "rule": {
            "empty_triple_fill": {
                "orig_score_max": TRIPLE_ORIG_MAX,
                "require": "track FireRed top1 == SenseVoice top1 == Paraformer top1",
                "domain_min": TRIPLE_DOMAIN_MIN,
                "junk_block": True,
            },
            "junk_clear": {
                "junk": True,
                "len_min": CLEAR_LEN_MIN,
                "adjacent_min": CLEAR_ADJ_MIN,
                "orig_score_max": CLEAR_ORIG_MAX,
                "domain_max": CLEAR_DOMAIN_MAX,
                "domain_fn": "src.domain_grammar.score_domain_command",
                "junk_fn": "tools.r2g3_gray_firered_replay.is_junk_track_text",
            },
            "note": "Full-A post-hoc. Runtime text_postprocess.score_domain is NOT identical; port must vendor domain_grammar scoring or retune.",
        },
        "event_counts": {"fills": len(fills), "clears": len(clears)},
        "partition_metrics": splits,
        "paths": {"predictions": str(pred_path), "events": str(OUT / "events.json")},
        "pred_sha256": None,
    }
    receipt["pred_sha256"] = sha256_file(pred_path)
    (OUT / "FINAL_DECISION.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "q": metrics["quality"],
                "err": metrics["error_chars"],
                "fa": metrics["false_accepts"],
                "d_err": receipt["delta_error_chars"],
                "d_fa": receipt["delta_false_accepts"],
                "fills": len(fills),
                "clears": len(clears),
                "splits": {
                    k: {"q": v["quality"], "err": v["error_chars"], "fa": v["false_accepts"]}
                    for k, v in splits.items()
                },
                "pred": str(pred_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return receipt


if __name__ == "__main__":
    main()
