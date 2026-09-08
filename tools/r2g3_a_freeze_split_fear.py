# -*- coding: utf-8 -*-
"""Freeze a NEW A test split and score stages once (no retune yet).

Purpose: second lens for overfitting fear. Not speaker-disjoint.
Rules already saw full A historically — this does NOT undo contamination,
but freezes a test for FUTURE retunes and ranks which stages hurt new-test most.

Protocol:
  1) Build stratified split by (class, wake_text_bucket), seed=20260904
  2) Evaluate sealed stage predictions on NEW test only (read-only)
  3) Rank fear by: new_test_q drop vs train_q, and gap train-test
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from src.metrics import normalize_text
from tools.r2g3_gray_firered_replay import G3_ROWS, _load_rows
from tools.r2g3_overfit_stage_ablation import load_jsonl, load_rows_pred, metrics, apply_junk, apply_latin
from tools.r2g3_gray_firered_replay import FEAT, HYP, TRACE, _load_jsonl

ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
DIAG = ROOT / "diagnostics"
OUT = DIAG / "R2G3_B_PREP_20260904"
SEED = 20260904
TEST_FRAC = 0.30  # ~30% frozen test


def wake_text_map(feats: dict) -> dict[str, str]:
    """Map row_id -> wake_text via sample_id from R1 neutral manifests (not datasetA numeric id)."""
    sid_to_wake: dict[str, str] = {}
    r1 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION")
    for p in (
        r1 / "dev" / "A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl",
        r1 / "holdout" / "A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl",
    ):
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            o = json.loads(line)
            sid_to_wake[str(o["sample_id"])] = str(o.get("wake_text") or "")
    out: dict[str, str] = {}
    for rid, feat in feats.items():
        sid = str(feat.get("sample_id") or "")
        out[rid] = sid_to_wake.get(sid, "")
    return out


def bucket_wake(text: str) -> str:
    t = normalize_text(text).lower()
    if not t:
        return "empty"
    if "colmo" in t or "科慕" in t or "科姆" in t:
        return "colmo"
    if any(x in t for x in ("小美", "小爱", "小度", "天猫", "小艺", "同学")):
        return "cn_assistant"
    if "你好" in t or "hey" in t or "hi " in t or t.startswith("hi"):
        return "generic_hi"
    if all(ord(c) < 128 for c in t):
        return "latin"
    return "other_zh"


def make_split(rows: dict, wakes: dict[str, str]) -> dict:
    """Deterministic stratified assignment."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    for rid, row in rows.items():
        cls = row["class"]
        b = bucket_wake(wakes.get(rid, ""))
        groups[(cls, b)].append(rid)
    train, test = [], []
    for key, ids in sorted(groups.items()):
        ids = sorted(ids, key=lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).hexdigest())
        n_test = max(1, int(round(len(ids) * TEST_FRAC))) if len(ids) >= 4 else max(0, len(ids) // 3)
        test.extend(ids[:n_test])
        train.extend(ids[n_test:])
    return {
        "seed": SEED,
        "test_frac": TEST_FRAC,
        "n_train": len(train),
        "n_test": len(test),
        "train_ids": train,
        "test_ids": test,
        "strata": {f"{a}|{b}": len(v) for (a, b), v in sorted(groups.items())},
        "note": "NOT speaker-disjoint; wake-text strata only. Contaminated historically by full-A rule search.",
    }


def metrics_on(pred: dict, rows: dict, ids: list[str]) -> dict:
    sub_rows = {i: rows[i] for i in ids}
    sub_pred = {i: pred.get(i, "") for i in ids}
    # reuse metrics but need custom n_ref — use eval_map style via split_metrics hack
    from src.metrics import cer_counts

    err = fa = fr = n_pos = n_neg = refs = 0
    for rid, row in sub_rows.items():
        text = sub_pred[rid]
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
    qq = 0.5 * (1 - cer) + 0.5 * rr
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


def main() -> None:
    rows = _load_rows(G3_ROWS)
    feats = _load_jsonl(FEAT)
    traces = _load_jsonl(TRACE)
    wakes = wake_text_map(feats)
    n_nonempty = sum(1 for v in wakes.values() if v)
    print("wake_map", len(wakes), "nonempty", n_nonempty, "rows", len(rows))
    split = make_split(rows, wakes)
    (OUT / "A_FREEZE_SPLIT_20260904.json").write_text(
        json.dumps({k: v for k, v in split.items() if k not in ("train_ids", "test_ids")}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    # write ids separately
    (OUT / "A_FREEZE_SPLIT_20260904_ids.json").write_text(
        json.dumps({"train_ids": split["train_ids"], "test_ids": split["test_ids"], "seed": SEED}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    systems = {
        "V5": load_rows_pred(ROOT / "evaluation_r2/candidates/V5/evaluation_rows.csv"),
        "G1": load_rows_pred(ROOT / "evaluation_r2/candidates/R2G1_track_fixed/evaluation_rows.csv"),
        "G3": load_rows_pred(ROOT / "evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"),
        "G4": load_rows_pred(ROOT / "evaluation_r2/candidates/R2G4_track_fixed/evaluation_rows.csv"),
        "S0_selector": load_jsonl(DIAG / "R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"),
        "S1_u1": load_jsonl(DIAG / "R2G3_keep_trying_20260829/empty_u1_cover_no_actemp_no_xiangting_predictions.jsonl"),
        "S2_long_adj": load_jsonl(DIAG / "R2G3_long_adj_reject_20260830/empty_u1_long_adj_reject_predictions.jsonl"),
        "S5_P3": load_jsonl(DIAG / "R2G3_enroll_rescue_only_20260831/P3_rescue_predictions.jsonl"),
        "S7_submit": load_jsonl(DIAG / "R2G3_q875_junkclear_only_20260904/junkclear_only_predictions.jsonl"),
        "X_triple": load_jsonl(DIAG / "R2G3_q875_triple_junkclear_20260904/q875_triple_junkclear_predictions.jsonl"),
    }
    # stage-ish derived
    systems["S6_P3_junk"] = apply_junk(systems["S5_P3"], feats, traces)
    systems["S5_P3_latin"] = apply_latin(systems["S5_P3"])

    train_ids, test_ids = split["train_ids"], split["test_ids"]
    table = []
    for name, pred in systems.items():
        tr = metrics_on(pred, rows, train_ids)
        te = metrics_on(pred, rows, test_ids)
        table.append(
            {
                "system": name,
                "train_q": round(tr["q"], 6),
                "test_q": round(te["q"], 6),
                "gap_train_minus_test": round(tr["q"] - te["q"], 6),
                "train_fa": tr["fa"],
                "test_fa": te["fa"],
                "train_err": tr["err"],
                "test_err": te["err"],
                "test_cer": round(te["cer"], 6),
                "test_rr": round(te["rr"], 6),
            }
        )

    # adjacent fear on NEW test
    chain = ["G3", "S0_selector", "S1_u1", "S2_long_adj", "S5_P3", "S6_P3_junk", "S7_submit"]
    by = {t["system"]: t for t in table}
    increments = []
    for a, b in zip(chain, chain[1:]):
        d_tr = by[b]["train_q"] - by[a]["train_q"]
        d_te = by[b]["test_q"] - by[a]["test_q"]
        fear = "HIGH" if (d_tr > 0.001 and d_te < -0.001) else (
            "MED" if (d_tr > d_te + 0.003) else ("LOW" if d_te >= 0 else "MED")
        )
        increments.append(
            {
                "stage": f"{a}->{b}",
                "d_train_q": round(d_tr, 6),
                "d_test_q": round(d_te, 6),
                "fear": fear,
            }
        )

    # fear ranking narrative keys
    fear_rank = [
        {
            "rank": 1,
            "part": "wake_coverage_top1 + enrollment policy",
            "why": "Never cache-ablated; tied to A wake-word distribution; B wake words can shift carrier choice and everything downstream",
            "evidence": "UNKNOWN_PARTIAL in stage ablation; no speaker-disjoint proof",
            "retune_on_new_split": "YES — compare coverage_top1 vs energy_top1 on TRAIN only, freeze, score TEST once",
            "needs_gpu": True,
        },
        {
            "rank": 2,
            "part": "G3=0.45 speaker gate",
            "why": "Single switch controlling accept/reject; chosen on A among G1/G3/G4",
            "evidence": "Gate family: G3 best gap among gates but still A-selected; G4 higher full with worse FA",
            "retune_on_new_split": "YES — threshold grid {0.42,0.45,0.48} on TRAIN only",
            "needs_gpu": False,
        },
        {
            "rank": 3,
            "part": "gray_fill [0.42,0.45)",
            "why": "On bare G3, full rose more than holdout and gap widened (MED)",
            "evidence": "textselect ablation: d_full=+0.0095 d_hold=+0.0053 d_gap=+0.0042",
            "retune_on_new_split": "YES — ON/OFF + gray_low on TRAIN",
            "needs_gpu": False,
        },
        {
            "rank": 4,
            "part": "spk embedding fusion / MossFormer2",
            "why": "Cannot falsify with cache; if B acoustics differ, scores shift under same 0.45",
            "evidence": "UNKNOWN_NEED_GPU",
            "retune_on_new_split": "ONLY if GPU time — else keep frozen",
            "needs_gpu": True,
        },
        {
            "rank": 5,
            "part": "junk/domain thresholds",
            "why": "Fitted on A false-accept shapes; old holdout looked LOW but still A-residual rules",
            "evidence": "LOW on pair-hash; re-check on NEW freeze test",
            "retune_on_new_split": "Optional ON/OFF only; avoid fine grid",
            "needs_gpu": False,
        },
        {
            "rank": 6,
            "part": "phonetic enroll rescue",
            "why": "Holdout-positive historically, but wake-G2P / Chinese wake specific",
            "evidence": "LOW adjacent deltas; LOO remove phonetic hurts hold",
            "retune_on_new_split": "ON/OFF only, do not expand rules",
            "needs_gpu": "partial",
        },
        {
            "rank": 7,
            "part": "triple_agree_fill",
            "why": "Already proven HIGH overfit; keep OFF",
            "evidence": "d_full=+0.0014 d_hold=-0.0019",
            "retune_on_new_split": "NO — leave OFF",
            "needs_gpu": False,
        },
    ]

    report = {
        "schema_version": 1,
        "artifact_type": "A_FREEZE_SPLIT_FEAR_RANK_20260904",
        "b_score_claimed": False,
        "contamination_warning": (
            "Postprocess thresholds were historically chosen with full-A visibility. "
            "This new split is for FUTURE retunes and a second read-only stress lens; "
            "it is NOT a clean prospective holdout for past decisions."
        ),
        "split": {k: split[k] for k in ("seed", "test_frac", "n_train", "n_test", "strata", "note")},
        "systems_on_new_split": table,
        "increments_on_new_test": increments,
        "fear_ranking": fear_rank,
        "next_retune_plan": [
            "1. LOCK test_ids — never open for threshold search",
            "2. On TRAIN only: G3 threshold flatness + gray ON/OFF",
            "3. If GPU: coverage_top1 vs energy_top1 enrollment on TRAIN subset",
            "4. Freeze winners, score TEST once, compare to current submit",
            "5. Promote only if TEST Q/FA not worse than submit; else keep submit",
        ],
    }
    (OUT / "A_FREEZE_SPLIT_FEAR_RANK_20260904.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("SPLIT train", split["n_train"], "test", split["n_test"], "strata", split["strata"])
    print("\n=== SYSTEMS ON NEW FREEZE TEST ===")
    for t in sorted(table, key=lambda x: -x["test_q"]):
        print(
            f"{t['system']:16s} trainQ={t['train_q']:.4f} testQ={t['test_q']:.4f} "
            f"gap={t['gap_train_minus_test']:+.4f} testFA={t['test_fa']} testErr={t['test_err']}"
        )
    print("\n=== INCREMENTS FEAR ON NEW TEST ===")
    for x in increments:
        print(f"{x['stage']:28s} dTrain={x['d_train_q']:+.4f} dTest={x['d_test_q']:+.4f} {x['fear']}")
    print("\nFEAR RANK:")
    for f in fear_rank:
        print(f"  #{f['rank']} {f['part']} — {f['why'][:60]}...")
    print("WROTE", OUT / "A_FREEZE_SPLIT_FEAR_RANK_20260904.json")


if __name__ == "__main__":
    main()
