"""Replay R2G3 + gray adjacent-window fill + track FireRed + W2 score-gap.

Cache-only. Does not modify v5_post_block or r2g4_runtime.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from src.metrics import cer_counts, normalize_text

R2_ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
G3_ROWS = R2_ROOT / "evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"
G1_ROWS = R2_ROOT / "evaluation_r2/candidates/R2G1_track_fixed/evaluation_rows.csv"
TRACE = R2_ROOT / "A_DOMAIN_R2_GATE_TRACE_SEALED.jsonl"
FEAT = R2_ROOT / "A_DOMAIN_R2_GATE_FEATURES.jsonl"
HYP = R2_ROOT / "text_pool_r2/A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl"
W2_TRACE = R2_ROOT / "diagnostics/R2G1_wake_replay_20260826/W2_dualscale_2s_1s_SCORE_TRACE.jsonl"
OUT_DIR = R2_ROOT / "diagnostics/R2G3_wake_text_window_20260827"


def _load_rows(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {row["row_id"]: row for row in csv.DictReader(handle)}


def _load_jsonl(path: Path, key: str = "row_id") -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            out[obj[key]] = obj
    return out


def orig_score(row: dict) -> float | None:
    score = row["candidates"]["G3_utility40"].get("score")
    if score is None:
        score = row["candidates"]["G1_high_recall"].get("score")
    return None if score is None else float(score)


def w2_score(row: dict) -> float | None:
    score = ((row.get("candidates") or {}).get("G3_utility40") or {}).get("score")
    return None if score is None else float(score)


def adjacent(feat: dict) -> int:
    paths = ((feat.get("recipes") or {}).get("coverage_top1_mean") or {}).get("top_paths") or [{}]
    value = (paths[0] or {}).get("longest_adjacent_windows")
    return 99 if value is None else int(value)


def track_pool(hyp: dict, gate: str = "G1_high_recall") -> dict:
    return (((hyp.get("gates") or {}).get(gate) or {}).get("pools") or {}).get("track") or {}


def nonempty(text: str | None) -> bool:
    return bool(normalize_text(text or ""))


def pick_track_firered(pool: dict) -> str:
    ranked: list[tuple[int, int, str]] = []
    for cluster in pool.get("clusters") or []:
        origins = cluster.get("origins") or []
        fire = sum(1 for origin in origins if "firered" in str(origin) and "track" in str(origin))
        if fire:
            ranked.append((fire, int(cluster.get("family_support") or 0), cluster.get("text") or ""))
    if ranked:
        ranked.sort(reverse=True)
        return ranked[0][2]
    return (pool.get("fixed") or {}).get("content") or ""


def full_pool(hyp: dict, gate: str = "G1_high_recall") -> dict:
    return (((hyp.get("gates") or {}).get(gate) or {}).get("pools") or {}).get("full") or {}


def latin_ratio(text: str) -> float:
    letters = sum(ch.isascii() and ch.isalpha() for ch in text or "")
    hans = sum("\u4e00" <= ch <= "\u9fff" for ch in text or "")
    total = letters + hans
    return letters / total if total else 0.0


def is_loop_text(text: str) -> bool:
    normalized = normalize_text(text)
    if len(normalized) < 8:
        return False
    for size in (1, 2, 3, 4):
        for start in range(0, max(1, len(normalized) - size * 3)):
            unit = normalized[start : start + size]
            if unit and normalized.count(unit) >= 6:
                return True
    return False


def is_junk_track_text(text: str) -> bool:
    if not nonempty(text):
        return True
    normalized = normalize_text(text)
    if latin_ratio(text) >= 0.5:
        return True
    if is_loop_text(text):
        return True
    if len(normalized) >= 18:
        return True
    if float(score_domain_command(text).score) < 0.35:
        return True
    return False


def pick_raw_firered(pool: dict) -> str:
    ranked: list[tuple[int, int, str]] = []
    for cluster in pool.get("clusters") or []:
        origins = [str(item) for item in (cluster.get("origins") or [])]
        if "raw_firered" not in origins:
            continue
        track_hit = sum("track_" in origin for origin in origins)
        ranked.append((-track_hit, int(cluster.get("family_support") or 0), cluster.get("text") or ""))
    if not ranked:
        return ""
    ranked.sort(reverse=True)
    return ranked[0][2]


def pick_clean_track(pool: dict) -> str:
    scored: list[tuple[float, int, str]] = []
    for cluster in pool.get("clusters") or []:
        text = cluster.get("text") or ""
        if not nonempty(text) or is_junk_track_text(text):
            continue
        scored.append((float(score_domain_command(text).score), -len(normalize_text(text)), text))
    if not scored:
        return ""
    scored.sort(reverse=True)
    return scored[0][2]


def maybe_raw_challenger(hyp: dict, text: str) -> str:
    """If current accepted text looks broken, take raw FireRed or a clean track cluster."""

    if not nonempty(text) or not is_junk_track_text(text):
        return text
    raw = pick_raw_firered(full_pool(hyp, "G1_high_recall"))
    if nonempty(raw) and float(score_domain_command(raw).score) >= 0.55 and not is_junk_track_text(raw):
        return correct_domain_text(raw).text
    if nonempty(raw) and float(score_domain_command(raw).score) >= 0.55:
        return correct_domain_text(raw).text
    clean = pick_clean_track(track_pool(hyp, "G1_high_recall"))
    if nonempty(clean):
        return correct_domain_text(clean).text
    return text


def pick_max_domain(pool: dict, current: str) -> str:
    candidates = [current]
    for cluster in pool.get("clusters") or []:
        text = cluster.get("text") or ""
        if nonempty(text):
            candidates.append(text)
    best = current
    best_score = -1.0
    for text in candidates:
        score = float(score_domain_command(text).score)
        if score > best_score:
            best_score = score
            best = text
    return correct_domain_text(best).text


def eval_pred(g3: dict[str, dict], pred: dict[str, str]) -> dict:
    err = refs = fa = rej = 0
    for row_id, row in g3.items():
        hyp = pred[row_id]
        if row["class"] == "positive":
            e, n = cer_counts(row["reference_text"], hyp)
            err += e
            refs += n
            if not normalize_text(hyp):
                rej += 1
        else:
            fa += int(bool(normalize_text(hyp)))
    cer = err / refs
    rr = (474 - fa) / 474
    quality = 0.5 * (1 - cer) + 0.5 * rr
    return {
        "cer": cer,
        "rr": rr,
        "quality": quality,
        "error_chars": err,
        "false_accepts": fa,
        "positive_rejects": rej,
        "gap_to_0.9": 0.9 - quality,
    }


def build_pred(g3, g1, traces, feats, hyps, w2) -> dict[str, str]:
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
        if nonempty(text):
            fired = pick_track_firered(track_pool(hyps[row_id], "G1_high_recall"))
            if fired:
                text = fired
            text = pick_max_domain(track_pool(hyps[row_id], "G1_high_recall"), text)
        out[row_id] = text
    return out


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("domain_g1fill", "raw_challenger"),
        default="raw_challenger",
    )
    args = parser.parse_args()
    g3 = _load_rows(G3_ROWS)
    g1 = _load_rows(G1_ROWS)
    traces = _load_jsonl(TRACE)
    feats = _load_jsonl(FEAT)
    hyps = _load_jsonl(HYP)
    w2 = _load_jsonl(W2_TRACE)
    baseline = {row_id: row["prediction_text"] for row_id, row in g3.items()}
    parent = build_pred(g3, g1, traces, feats, hyps, w2)
    if args.mode == "raw_challenger":
        pred = {row_id: maybe_raw_challenger(hyps[row_id], text) for row_id, text in parent.items()}
        switched = sum(1 for row_id in pred if pred[row_id] != parent[row_id])
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_R2G3_RAW_FIRERED_CHALLENGER_DIAGNOSTIC",
            "evidence_class": "A_ADAPTED_DIAGNOSTIC_ONLY",
            "b_clean_claim": False,
            "formal_default_modified": False,
            "parent_domain_g1fill": eval_pred(g3, parent),
            "baseline_r2g3": eval_pred(g3, baseline),
            "candidate": eval_pred(g3, pred),
            "switched_rows": switched,
            "rules": {
                "keep_g3_0.45": True,
                "inherit": "domain_g1fill",
                "junk": "latin_ratio>=0.5 or loop or norm_len>=18 or domain_score<0.35",
                "raw_challenger": "nonempty junk text -> raw_firered if domain_score>=0.55, else clean track cluster",
                "no_empty_fill": True,
            },
            "note": "Cache replay. Does not fill empty rejects. Does not change v5_post_block.",
        }
        pred_path = OUT_DIR / "r2g3_raw_fr_challenger_predictions.jsonl"
        receipt_path = OUT_DIR / "r2g3_raw_fr_challenger_RECEIPT.json"
        leftover_path = OUT_DIR / "r2g3_raw_fr_challenger_leftover_rejects.jsonl"
    else:
        pred = parent
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_R2G3_GRAY_FIRERED_DOMAIN_G1FILL_DIAGNOSTIC",
            "evidence_class": "A_ADAPTED_DIAGNOSTIC_ONLY",
            "b_clean_claim": False,
            "formal_default_modified": False,
            "baseline_r2g3": eval_pred(g3, baseline),
            "candidate": eval_pred(g3, pred),
            "rules": {
                "keep_g3_0.45": True,
                "gray_fill": "empty and 0.42<=orig_score<0.45 and longest_adjacent_windows<=2 -> G1 track text",
                "w2_gap_fill": "empty and W2_G3_score>=0.45 and (W2-orig)>=0.10 -> G1 track text",
                "g1_domain_fill": "empty and G1 text domain_score>=0.7 -> G1/FireRed text",
                "selector": "FireRed-origin cluster, then max domain_grammar score, then lexicon correct",
            },
            "note": "Cache replay only. V5 leftover syntax fill was tried (Q~0.840) but RR sits on 0.90; not included.",
        }
        pred_path = OUT_DIR / "r2g3_domain_g1fill_predictions.jsonl"
        receipt_path = OUT_DIR / "r2g3_domain_g1fill_RECEIPT.json"
        leftover_path = OUT_DIR / "r2g3_domain_g1fill_leftover_rejects.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pred_path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False) + "\n")
    leftover_n = 0
    with leftover_path.open("w", encoding="utf-8") as handle:
        for row_id, row in g3.items():
            if row["class"] != "positive" or nonempty(pred[row_id]):
                continue
            leftover_n += 1
            handle.write(
                json.dumps(
                    {
                        "row_id": row_id,
                        "orig_score": orig_score(traces[row_id]),
                        "adj": adjacent(feats[row_id]),
                        "g1_nonempty": nonempty(g1[row_id]["prediction_text"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    receipt["prediction_path"] = str(pred_path)
    receipt["leftover_reject_path"] = str(leftover_path)
    receipt["leftover_positive_rejects"] = leftover_n
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt["candidate"], ensure_ascii=False, indent=2))
    print("wrote", receipt_path)
    return receipt


if __name__ == "__main__":
    main()
