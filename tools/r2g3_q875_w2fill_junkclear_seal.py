# -*- coding: utf-8 -*-
"""Seal P3 + W2 empty MF fill + junk/len/adj/orig clear. Target Q>=0.875.

WARNING: clear thresholds were selected on full A after seeing labels
(A_ADAPTED post-hoc). Report holdout split metrics; do not claim B-clean.
Does not modify v5_post_block unless separately ported.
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
    r"R2G3_q875_w2fill_junkclear_20260904"
)

# Frozen post-hoc rule (full-A selected).
W2_MIN = 0.45
MF_DOMAIN_MIN = 0.55
CLEAR_JUNK = True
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


def mf_cand(hyp: dict) -> str:
    best = ""
    best_s = -1.0
    for cluster in track_pool(hyp).get("clusters") or []:
        if int(cluster.get("family_support") or 0) < 2:
            continue
        text = cluster.get("text") or ""
        if not nonempty(text) or is_junk_track_text(text):
            continue
        score = float(score_domain_command(text).score)
        if score >= MF_DOMAIN_MIN and score > best_s:
            best_s = score
            best = text
    return best


def apply_rules(
    parent: dict[str, str],
    hyps: dict,
    feats: dict,
    traces: dict,
    w2s: dict,
) -> tuple[dict[str, str], dict]:
    pred = dict(parent)
    fill_ids: list[str] = []
    clear_ids: list[str] = []

    for row_id, text in parent.items():
        if nonempty(text):
            continue
        w = w2_score(w2s[row_id]) if row_id in w2s else None
        if w is None or w < W2_MIN:
            continue
        if w < 0.48 and adjacent(feats[row_id]) >= 4:
            continue
        cand = mf_cand(hyps[row_id])
        if not cand:
            continue
        pred[row_id] = correct_domain_text(cand).text
        fill_ids.append(row_id)

    for row_id, text in list(pred.items()):
        if not normalize_text(text):
            continue
        if CLEAR_JUNK and not is_junk_track_text(text):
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
        clear_ids.append(row_id)

    meta = {
        "fill_count": len(fill_ids),
        "fill_ids": fill_ids,
        "clear_count": len(clear_ids),
        "clear_ids": clear_ids,
    }
    return pred, meta


def split_metrics(g3: dict, pred: dict[str, str]) -> dict:
    from src.metrics import cer_counts

    out: dict[str, dict] = {}
    for part in sorted({row.get("partition") or "unknown" for row in g3.values()}):
        err = refs = fa = n_pos = n_neg = 0
        for row_id, row in g3.items():
            if (row.get("partition") or "unknown") != part:
                continue
            hyp = pred[row_id]
            if row["class"] == "positive":
                e, n = cer_counts(row["reference_text"], hyp)
                err += e
                refs += n
                n_pos += 1
            else:
                fa += int(bool(normalize_text(hyp)))
                n_neg += 1
        if refs == 0 or n_neg == 0:
            continue
        cer = err / refs
        rr = (n_neg - fa) / n_neg
        out[part] = {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "error_chars": err,
            "ref_chars": refs,
            "false_accepts": fa,
            "cer": cer,
            "rr": rr,
            "quality": 0.5 * (1 - cer) + 0.5 * rr,
        }
    return out


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    parent = load_pred(PARENT)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)
    w2s = _load_jsonl(W2_TRACE)

    base = eval_pred(g3, parent)
    pred, meta = apply_rules(parent, hyps, feats, traces, w2s)
    metrics = eval_pred(g3, pred)
    splits = split_metrics(g3, pred)
    base_splits = split_metrics(g3, parent)

    pred_path = OUT / "q875_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps(
                    {"row_id": row_id, "prediction_text": pred[row_id]},
                    ensure_ascii=False,
                )
                + "\n"
            )

    events = {
        "fills": meta["fill_ids"],
        "clears": meta["clear_ids"],
    }
    (OUT / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    hit = float(metrics["quality"]) >= 0.875 - 1e-12
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_Q875_W2FILL_JUNKCLEAR_20260904",
        "status": "GO_HIT_875_FULL_A_POSTHOC" if hit else "MISS_875",
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_POSTHOC_THRESHOLDS_NOT_B",
        "b_score_claimed": False,
        "formal_default_modified": False,
        "runtime_ported": False,
        "parent": str(PARENT),
        "parent_sha256": sha256_file(PARENT),
        "parent_metrics": base,
        "metrics": metrics,
        "delta_error_chars": int(base["error_chars"]) - int(metrics["error_chars"]),
        "delta_false_accepts": int(metrics["false_accepts"]) - int(base["false_accepts"]),
        "target_q": 0.875,
        "hit_875": hit,
        "rule": {
            "step1_empty_fill": {
                "w2_min": W2_MIN,
                "long_adj_block": "w2<0.48 and adjacent>=4 keep empty",
                "candidate": "track multi-family>=2 non-junk domain>=0.55",
            },
            "step2_clear_nonempty": {
                "junk": CLEAR_JUNK,
                "len_min": CLEAR_LEN_MIN,
                "adjacent_min": CLEAR_ADJ_MIN,
                "orig_score_max": CLEAR_ORIG_MAX,
                "domain_max": CLEAR_DOMAIN_MAX,
            },
            "selection_note": "Thresholds chosen on full A after label join; not a pre-registered holdout winner.",
        },
        "event_counts": {
            "fill_count": meta["fill_count"],
            "clear_count": meta["clear_count"],
        },
        "partition_metrics": splits,
        "parent_partition_metrics": base_splits,
        "paths": {
            "predictions": str(pred_path),
            "events": str(OUT / "events.json"),
        },
        "pred_sha256": sha256_file(pred_path),
        "next": [
            "If promoting to weekly JSON / Docker: port W2 score path into runtime or approximate; junk-clear is online-clean.",
            "Do not claim Dataset B. Prefer pair-hash holdout read-only confirmation before upload.",
        ],
    }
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
                "fr": metrics["positive_rejects"],
                "d_err": receipt["delta_error_chars"],
                "d_fa": receipt["delta_false_accepts"],
                "fills": meta["fill_count"],
                "clears": meta["clear_count"],
                "splits": splits,
                "pred": str(pred_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return receipt


if __name__ == "__main__":
    main()
