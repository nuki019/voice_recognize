# -*- coding: utf-8 -*-
"""P1–P6 phonetic enrollment cache replay.

Does not modify v5_post_block. A diagnostic only, not Dataset B.
Fixes vs plan 4.1 (caught before scoring):
- Do not call normalize_text before G2P (it deletes spaces and glues English words).
- Syllable-list ED after English G2P is too fragmented; primary score is compact roman ED.
- g2p_en/CMUdict unavailable (NLTK SSL); English uses frozen grapheme+function-word rules.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pypinyin import Style, lazy_pinyin

from src.metrics import cer_counts, normalize_text
from src.multitrack_a_domain_r1_command_match import _cosine, _embedding_map
from src.multitrack_a_domain_r2_gate_recall import _make_track_rows
from src.multitrack_semantic_r2 import _normalized_similarity
from src.multitrack_semantic_r3_gate_audit import load_json, read_jsonl
from tools.r2g3_gray_firered_replay import nonempty

REPO = Path(r"C:/Users/wfy/Desktop/voice_recognize")
R1 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION")
R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT = R2 / "diagnostics/R2G3_phonetic_enroll_20260831"
PARENT = R2 / "diagnostics/R2G3_long_adj_reject_20260830/empty_u1_long_adj_reject_predictions.jsonl"
G3_ROWS = R2 / "evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"
G1_ROWS = R2 / "evaluation_r2/candidates/R2G1_track_fixed/evaluation_rows.csv"
FEAT = R2 / "A_DOMAIN_R2_GATE_FEATURES.jsonl"
ENROLL = R1 / "enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl"
R2_SPEC = REPO / "configs/multitrack_a_domain_r2_gate_recall.json"

MIN_ACTIVE = 0.15
PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|’`]")
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z]+")

# Frozen English particles (not A brand aliases).
EN_FUNCTION = {
    "hi": ["h", "ai"],
    "hey": ["h", "ei"],
    "hello": ["h", "e", "lou"],
    "ok": ["ou", "k"],
    "go": ["g", "ou"],
    "on": ["an"],
}

NREF = 9512
NNEG = 474


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def light_norm(text: str) -> str:
    value = PUNCT_RE.sub(" ", str(text or "").strip().lower())
    return re.sub(r"\s+", " ", value).strip()


def latin_grapheme_phones(word: str) -> list[str]:
    if word in EN_FUNCTION:
        return list(EN_FUNCTION[word])
    chars = list(word)
    out: list[str] = []
    i = 0
    while i < len(chars):
        pair = "".join(chars[i : i + 2])
        if pair in {"ch", "sh", "zh", "th", "ph", "ng"}:
            out.append({"th": "t", "ph": "f"}.get(pair, pair))
            i += 2
            continue
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch == "c" and nxt in "eiy":
            out.append("s")
        elif ch == "c":
            out.append("k")
        elif ch == "q":
            out.append("k")
        elif ch == "x":
            out.append("ks")
        elif ch == "y":
            out.append("i")
        else:
            out.append(ch)
        i += 1
    return out


def phones(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(light_norm(text))
    seq: list[str] = []
    for token in tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            seq.extend(lazy_pinyin(token, style=Style.NORMAL))
        else:
            seq.extend(latin_grapheme_phones(token))
    return seq


def compact(seq: list[str]) -> str:
    return "".join(seq)


def edit_distance_seq(left: list[str], right: list[str]) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, lc in enumerate(left, start=1):
        current = [i]
        for j, rc in enumerate(right, start=1):
            cost = 0 if lc == rc else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def cov_from_seq(wake: list[str], hyp: list[str]) -> float:
    if not wake or not hyp:
        return 0.0
    errors = edit_distance_seq(wake, hyp)
    return max(0.0, 1.0 - errors / max(len(wake), len(hyp), 1))


def cov_py(wake_text: str, hyp_text: str) -> float:
    """Primary: compact roman character ED."""
    return cov_from_seq(list(compact(phones(wake_text))), list(compact(phones(hyp_text))))


def cov_py_syllable(wake_text: str, hyp_text: str) -> float:
    return cov_from_seq(phones(wake_text), phones(hyp_text))


def lcs_len(left: str, right: str) -> int:
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    best = 0
    for ch in left:
        cur = [0]
        for j, rh in enumerate(right, start=1):
            cur.append(prev[j - 1] + 1 if ch == rh else 0)
            if cur[-1] > best:
                best = cur[-1]
        prev = cur
    return best


def unit_tests() -> dict[str, Any]:
    cases = []
    a = cov_py("hi colmo", "嗨科姆")
    b = cov_py("hi colmo", "let's go")
    c = _normalized_similarity("hi colmo", "嗨科姆")
    cases.append({
        "name": "hi_colmo_vs_hai_ke_mu",
        "cov_py_match": a,
        "cov_py_letsgo": b,
        "char_cov_match": c,
        "phones_wake": phones("hi colmo"),
        "phones_hyp": phones("嗨科姆"),
        "compact_wake": compact(phones("hi colmo")),
        "compact_hyp": compact(phones("嗨科姆")),
        "pass": a > b and a > 0.3 and c == 0.0,
    })
    d = cov_py("小美小美", "小美小美")
    cases.append({"name": "exact_zh", "cov_py": d, "pass": d >= 0.999})
    e = cov_py("小天同学", "")
    cases.append({"name": "empty_hyp", "cov_py": e, "pass": e == 0.0})
    return {"all_pass": all(item["pass"] for item in cases), "cases": cases}


def eligible(row: dict[str, Any]) -> bool:
    return (
        str(row.get("asr_status") or "") == "ok"
        and bool(str(row.get("asr_text") or "").strip())
        and float(row.get("active_seconds") or 0.0) >= MIN_ACTIVE
    )


def rank_tracks(wake_text: str, cands: list[dict[str, Any]], score_key: str) -> list[dict[str, Any]]:
    scored = []
    for cand in cands:
        item = dict(cand)
        item["cov_char"] = float(cand.get("wake_phrase_coverage") or 0.0)
        item["cov_py"] = cov_py(wake_text, str(cand.get("asr_text") or ""))
        item["cov_py_syllable"] = cov_py_syllable(wake_text, str(cand.get("asr_text") or ""))
        scored.append(item)
    pool = [row for row in scored if eligible(row)]
    if score_key == "char":
        pool.sort(key=lambda row: (-row["cov_char"], -float(row.get("energy_mean") or 0.0), str(row["global_track_uid"])))
    else:
        pool.sort(key=lambda row: (-row["cov_py"], -float(row.get("energy_mean") or 0.0), str(row["global_track_uid"])))
    return pool


def dual_keep(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(ranked) <= 1:
        return ranked[:1]
    c0 = float(ranked[0]["cov_py"])
    c1 = float(ranked[1]["cov_py"])
    if c0 >= 0.35 and (c0 - c1) >= 0.12:
        return ranked[:1]
    return ranked[:2]


def pair_best(wakes: list[dict[str, Any]], commands: list[dict[str, Any]]) -> dict[str, Any]:
    per_command: list[dict[str, Any]] = []
    for command in commands:
        if not bool(command.get("support_ok")):
            continue
        pairs = []
        for wake in wakes:
            campp = _cosine(np.asarray(wake["campp"]), np.asarray(command["campp"]))
            eres = _cosine(np.asarray(wake["eres"]), np.asarray(command["eres"]))
            pairs.append({
                "score": 0.5 * (campp + eres),
                "campp_similarity": campp,
                "eres2netv2_similarity": eres,
                "wake_track_uid": str(wake["global_track_uid"]),
                "command_track_uid": str(command["global_track_uid"]),
                "longest_adjacent_windows": int(command["longest_adjacent_windows"]),
            })
        if not pairs:
            continue
        pairs.sort(key=lambda row: (-float(row["score"]), str(row["wake_track_uid"])))
        per_command.append(pairs[0])
    per_command.sort(key=lambda row: (-float(row["score"]), str(row["command_track_uid"])))
    if not per_command:
        return {"score": None, "adj": None, "wake_uid": None, "command_uid": None}
    top = per_command[0]
    return {
        "score": float(top["score"]),
        "adj": int(top["longest_adjacent_windows"]),
        "wake_uid": top["wake_track_uid"],
        "command_uid": top["command_track_uid"],
    }


def finalize(new_score: float | None, adj: int | None, old_score: float | None, parent: str, g3_text: str, g1_text: str, gray: bool) -> str:
    if new_score is not None and new_score >= 0.45:
        if new_score < 0.48 and adj is not None and int(adj) >= 4:
            return ""
        if nonempty(parent):
            return parent
        return g3_text if nonempty(g3_text) else (g1_text if nonempty(g1_text) else "")
    if gray and new_score is not None and 0.42 <= new_score < 0.45 and adj is not None and int(adj) <= 2:
        return g1_text if nonempty(g1_text) else ""
    if new_score is not None and new_score < 0.36 and old_score is not None and old_score < 0.36 and nonempty(parent):
        return parent
    return ""


def eval_map(pred: dict[str, str], g3: dict[str, dict]) -> dict[str, Any]:
    err = fa = fr = exact = 0
    for rid, base in g3.items():
        text = pred.get(rid) or ""
        if base["class"] == "positive":
            e, _ = cer_counts(base.get("reference_text") or "", text)
            err += e
            if not nonempty(text):
                fr += 1
            elif normalize_text(text) == normalize_text(base.get("reference_text") or ""):
                exact += 1
        elif nonempty(text):
            fa += 1
    cer = err / NREF
    rr = 1 - fa / NNEG
    return {
        "error_chars": err,
        "false_accepts": fa,
        "positive_rejects": fr,
        "pos_exact": exact,
        "cer": cer,
        "rr": rr,
        "quality": 0.5 * (1 - cer) + 0.5 * rr,
    }


def write_pred(path: Path, pred: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for rid in sorted(pred):
            handle.write(json.dumps({"row_id": rid, "prediction_text": pred[rid]}, ensure_ascii=False) + "\n")


def load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["row_id"])] = row.get("prediction_text") or ""
    return out


def go_gate(parent_m: dict, child_m: dict) -> dict[str, Any]:
    d_err = parent_m["error_chars"] - child_m["error_chars"]
    d_fa = child_m["false_accepts"] - parent_m["false_accepts"]
    need = max(30, 40 * max(0, d_fa))
    ok = child_m["false_accepts"] <= 47 and d_fa <= 2 and d_err >= need
    stop = child_m["false_accepts"] >= 48 or (d_fa >= 3 and d_err < need)
    return {"delta_err": d_err, "delta_fa": d_fa, "need_err": need, "go": ok, "stop": stop}


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    units = unit_tests()
    (OUT / "UNIT_TEST.json").write_text(json.dumps(units, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not units["all_pass"]:
        raise SystemExit("phonetic unit tests failed; refusing to score Full A")

    wakes: dict[str, str] = {}
    for rel in ("dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl", "holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"):
        for row in read_jsonl(R1 / rel):
            wakes[str(row["sample_id"])] = str(row.get("wake_text") or "")
    enrolls = {str(row["sample_id"]): row for row in read_jsonl(ENROLL)}
    hyps = {str(row["row_id"]): row for row in read_jsonl(R2 / "text_pool_r2/A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl")}
    sample_to_row = {str(row["sample_id"]): str(row["row_id"]) for row in hyps.values()}
    g3 = {row["row_id"]: row for row in csv.DictReader(G3_ROWS.open(encoding="utf-8"))}
    g1 = {row["row_id"]: row for row in csv.DictReader(G1_ROWS.open(encoding="utf-8"))}
    parent = load_pred(PARENT)
    feats: dict[str, dict] = {}
    with FEAT.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            feats[str(obj["row_id"])] = obj

    cov0_ids: list[str] = []
    census_rows: list[dict[str, Any]] = []
    n_flip = n_cov0 = n_cov0_tie = n_cov0_sep = 0
    for sample_id, wake_text in wakes.items():
        rid = sample_to_row[sample_id]
        cands = list((enrolls.get(sample_id) or {}).get("candidates") or [])
        char_rank = rank_tracks(wake_text, cands, "char")
        py_rank = rank_tracks(wake_text, cands, "py")
        char_uid = char_rank[0]["global_track_uid"] if char_rank else None
        py_uid = py_rank[0]["global_track_uid"] if py_rank else None
        max_char = max((float(c.get("wake_phrase_coverage") or 0.0) for c in cands), default=0.0)
        max_py = float(py_rank[0]["cov_py"]) if py_rank else 0.0
        py_c1 = float(py_rank[1]["cov_py"]) if len(py_rank) > 1 else 0.0
        flip = bool(char_uid and py_uid and char_uid != py_uid)
        if max_char <= 1e-12:
            n_cov0 += 1
            cov0_ids.append(rid)
            if len(py_rank) < 2 or abs(max_py - py_c1) < 0.12:
                n_cov0_tie += 1
            else:
                n_cov0_sep += 1
        if flip:
            n_flip += 1
        census_rows.append({
            "row_id": rid,
            "sample_id": sample_id,
            "wake_text": wake_text,
            "max_char": max_char,
            "max_py": max_py,
            "py_margin": (max_py - py_c1) if py_rank else 0.0,
            "char_uid": char_uid,
            "py_uid": py_uid,
            "flip": flip,
            "n_eligible": len(py_rank),
            "tracks": [
                {
                    "uid": c.get("global_track_uid"),
                    "asr_text": c.get("asr_text"),
                    "cov_char": float(c.get("wake_phrase_coverage") or 0.0),
                    "cov_py": cov_py(wake_text, str(c.get("asr_text") or "")),
                    "energy_mean": c.get("energy_mean"),
                    "active_seconds": c.get("active_seconds"),
                    "eligible": eligible(c),
                }
                for c in cands
            ],
        })

    with (OUT / "phonetic_coverage.jsonl").open("w", encoding="utf-8") as handle:
        for row in census_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "cov0_row_ids.json").write_text(json.dumps(cov0_ids, indent=2) + "\n", encoding="utf-8")

    start_receipt = {
        "artifact_type": "XH202615_R2G3_PHONETIC_ENROLL_PLAN_START",
        "status": "STEP0_1_CENSUS_DONE",
        "git_commit": git_head(),
        "parent_pred": str(PARENT),
        "parent_sha256": sha256_file(PARENT),
        "pypinyin": "0.55.0",
        "g2p_en": "UNAVAILABLE_NLTK_SSL_FALLBACK_GRAPHEME",
        "unit_test": units,
        "n_flip": n_flip,
        "n_cov0": n_cov0,
        "n_cov0_tie_margin_lt_0_12": n_cov0_tie,
        "n_cov0_separated": n_cov0_sep,
        "cov0_tie_rate": n_cov0_tie / n_cov0 if n_cov0 else None,
        "plan_fix": [
            "no_normalize_text_before_g2p",
            "primary_compact_roman_ed",
            "english_grapheme_fallback",
        ],
        "b_score_claimed": False,
        "new_cer_rr": False,
    }
    (OUT / "PLAN_START_RECEIPT.json").write_text(json.dumps(start_receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    spec = load_json(R2_SPEC)
    inputs = spec["inputs"]
    values = {
        "acoustic": read_jsonl(inputs["acoustic_track_manifest"]["path"]),
        "global_wav": read_jsonl(inputs["global_track_wav_manifest"]["path"]),
        "association": read_jsonl(inputs["association_global_manifest"]["path"]),
        "enrollment": read_jsonl(inputs["enrollment_trace"]["path"]),
        "campp": _embedding_map(inputs["campp_embedding_receipt"]),
        "eres": _embedding_map(inputs["eres2netv2_embedding_receipt"]),
    }
    wake_by, command_by = _make_track_rows(values)

    census_by_sample = {row["sample_id"]: row for row in census_rows}
    pred_p1: dict[str, str] = {}
    pred_p1b: dict[str, str] = {}
    pred_p4: dict[str, str] = {}
    pred_p5: dict[str, str] = {}
    pred_p6a: dict[str, str] = {}
    score_trace: list[dict[str, Any]] = []

    for sample_id, wake_text in wakes.items():
        rid = sample_to_row[sample_id]
        census = census_by_sample[sample_id]
        wake_rows = wake_by.get(sample_id) or []
        command_rows = command_by.get(sample_id) or []
        py_rank = rank_tracks(wake_text, wake_rows, "py")
        top1 = py_rank[:1]
        dual = dual_keep(py_rank)
        p1 = pair_best(top1, command_rows)
        p4 = pair_best(dual, command_rows)
        old_feat = ((feats.get(rid) or {}).get("recipes") or {}).get("coverage_top1_mean") or {}
        old_score = old_feat.get("score")
        old_score_f = None if old_score is None else float(old_score)
        par = parent.get(rid) or ""
        g3t = (g3.get(rid) or {}).get("prediction_text") or ""
        g1t = (g1.get(rid) or {}).get("prediction_text") or ""
        c0 = float(py_rank[0]["cov_py"]) if py_rank else 0.0
        gray_ok = not (len(dual) >= 2 and c0 < 0.15)
        # Non-flip must copy parent: living texts include gray/U1/domain fills
        # that a raw 0.45 rebuild would wipe (caught on first run: +465 chars).
        if not census["flip"]:
            pred_p1[rid] = par
        else:
            pred_p1[rid] = finalize(p1["score"], p1["adj"], old_score_f, par, g3t, g1t, True)
        # Dual max-pair can raise score; never wipe living fills just because
        # the raw 0.45 rebuild does not know gray/U1/domain.
        if len(dual) <= 1:
            pred_p4[rid] = pred_p1[rid]
        else:
            raised = p4["score"] is not None and (old_score_f is None or float(p4["score"]) > old_score_f + 1e-9)
            if raised and p4["score"] >= 0.45:
                pred_p4[rid] = finalize(p4["score"], p4["adj"], old_score_f, pred_p1[rid], g3t, g1t, True)
            else:
                pred_p4[rid] = pred_p1[rid]
        if gray_ok:
            pred_p5[rid] = pred_p4[rid]
        else:
            score = p4["score"]
            adj = p4["adj"]
            if score is not None and 0.42 <= float(score) < 0.45:
                pred_p5[rid] = ""
            else:
                pred_p5[rid] = pred_p4[rid]
        pred_p1b[rid] = par
        if census["max_char"] <= 1e-12 and census["py_margin"] >= 0.12 and census["flip"]:
            pred_p1b[rid] = finalize(p1["score"], p1["adj"], old_score_f, par, g3t, g1t, True)
        pred_p6a[rid] = pred_p1[rid]
        score_trace.append({
            "row_id": rid,
            "flip": census["flip"],
            "max_char": census["max_char"],
            "max_py": census["max_py"],
            "dual_n": len(dual),
            "p1": p1,
            "p4": p4,
            "old_score": old_score_f,
            "gray_ok": gray_ok,
        })

    write_pred(OUT / "P1_top1_predictions.jsonl", pred_p1)
    write_pred(OUT / "P1b_cov0_only_predictions.jsonl", pred_p1b)
    write_pred(OUT / "P4_dual_predictions.jsonl", pred_p4)
    write_pred(OUT / "P5_gray_predictions.jsonl", pred_p5)
    write_pred(OUT / "P6a_top1_predictions.jsonl", pred_p6a)
    with (OUT / "score_trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in score_trace:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    parent_m = eval_map(parent, g3)
    metrics = {
        "parent": parent_m,
        "P1_top1": eval_map(pred_p1, g3),
        "P1b_cov0_only": eval_map(pred_p1b, g3),
        "P4_dual": eval_map(pred_p4, g3),
        "P5_gray": eval_map(pred_p5, g3),
        "P6a": eval_map(pred_p6a, g3),
    }
    p6a_mismatch = sum(1 for rid in pred_p1 if pred_p1[rid] != pred_p6a[rid])
    gates = {name: go_gate(parent_m, metrics[name]) for name in ("P1_top1", "P1b_cov0_only", "P4_dual", "P5_gray")}

    cov0_set = set(cov0_ids)

    def subset_stats(pred: dict[str, str]) -> dict[str, Any]:
        err = fa = fr = npos = nneg = 0
        for rid in cov0_set:
            base = g3[rid]
            text = pred.get(rid) or ""
            if base["class"] == "positive":
                npos += 1
                e, _ = cer_counts(base.get("reference_text") or "", text)
                err += e
                if not nonempty(text):
                    fr += 1
            else:
                nneg += 1
                if nonempty(text):
                    fa += 1
        return {"n": len(cov0_set), "pos": npos, "neg": nneg, "err": err, "fa": fa, "fr": fr}

    cov0_metrics = {
        "parent": subset_stats(parent),
        "P1_top1": subset_stats(pred_p1),
        "P1b_cov0_only": subset_stats(pred_p1b),
        "P4_dual": subset_stats(pred_p4),
        "P5_gray": subset_stats(pred_p5),
    }

    p2_needed = (n_cov0_tie / n_cov0) >= 0.80 if n_cov0 else False
    eval_receipt = {
        "artifact_type": "XH202615_R2G3_PHONETIC_ENROLL_EVAL",
        "status": "CACHE_REPLAY_EVALUATED_A_DIAGNOSTIC",
        "evidence_class": "A_ADAPTED_NOT_B_CLEAN",
        "b_score_claimed": False,
        "runtime_seconds": time.perf_counter() - started,
        "census": {
            "n_flip": n_flip,
            "n_cov0": n_cov0,
            "n_cov0_tie": n_cov0_tie,
            "n_cov0_separated": n_cov0_sep,
            "cov0_tie_rate": n_cov0_tie / n_cov0 if n_cov0 else None,
        },
        "metrics": metrics,
        "go_gate": gates,
        "cov0_subset": cov0_metrics,
        "p6a_mismatch_vs_p1": p6a_mismatch,
        "p6a_ok": p6a_mismatch == 0,
        "p2_ctc_needed": p2_needed,
        "p3_hotword_needed": False,
        "main_predeclared": "P4_dual",
        "parent": parent_m,
    }
    (OUT / "EVAL_RECEIPT.json").write_text(json.dumps(eval_receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "unit": units["all_pass"],
        "flip": n_flip,
        "cov0_tie_rate": eval_receipt["census"]["cov0_tie_rate"],
        "p2_needed": p2_needed,
        "parent": {k: parent_m[k] for k in ("error_chars", "false_accepts", "cer", "rr", "quality")},
        "P1b": {**{k: metrics["P1b_cov0_only"][k] for k in ("error_chars", "false_accepts", "cer", "rr", "quality")}, **gates["P1b_cov0_only"]},
        "P1": {**{k: metrics["P1_top1"][k] for k in ("error_chars", "false_accepts", "cer", "rr", "quality")}, **gates["P1_top1"]},
        "P4": {**{k: metrics["P4_dual"][k] for k in ("error_chars", "false_accepts", "cer", "rr", "quality")}, **gates["P4_dual"]},
        "P5": {**{k: metrics["P5_gray"][k] for k in ("error_chars", "false_accepts", "cer", "rr", "quality")}, **gates["P5_gray"]},
        "p6a_ok": p6a_mismatch == 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
