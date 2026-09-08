# -*- coding: utf-8 -*-
"""Rescue-only phonetic enroll: fill empty parent rows, never empty nonempty.

Does not modify v5_post_block. A-diagnostic cache replay, not Dataset B.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from src.metrics import cer_counts, normalize_text
from src.multitrack_semantic_r3_gate_audit import read_jsonl
from tools.r2g3_gray_firered_replay import (
    HYP,
    is_junk_track_text,
    nonempty,
    pick_track_firered,
    track_pool,
)
from tools.r2g3_phonetic_enroll_replay import (
    FEAT,
    G1_ROWS,
    G3_ROWS,
    NNEG,
    NREF,
    OUT as SIXWAY,
    PARENT,
    eval_map,
    git_head,
    load_pred,
    sha256_file,
    unit_tests,
    write_pred,
)

OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_enroll_rescue_only_20260831"
)
ASR_R1 = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/command_track_asr_r1/"
    r"A_DOMAIN_R1_COMMAND_TRACK_MULTI_ASR.jsonl"
)
ASR_R2 = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/track_asr_g1/"
    r"A_DOMAIN_R2_G1_COMMAND_TRACK_MULTI_ASR.jsonl"
)
LATIN = re.compile(r"[A-Za-z]")


def load_asr(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not path.exists():
        return out
    for row in read_jsonl(path):
        uid = str(row.get("global_track_id") or row.get("global_track_uid") or "")
        texts = row.get("texts") or {}
        if uid:
            out[uid] = {str(k): str(v or "") for k, v in texts.items()}
    return out


def py_ranked(census: dict[str, Any]) -> list[dict[str, Any]]:
    tracks = [dict(t) for t in (census.get("tracks") or []) if t.get("eligible")]
    tracks.sort(
        key=lambda t: (
            -float(t.get("cov_py") or 0.0),
            -float(t.get("energy_mean") or 0.0),
            str(t.get("uid") or ""),
        )
    )
    return tracks


def energy_veto(ranked: list[dict[str, Any]]) -> bool:
    if len(ranked) < 2:
        return False
    e0 = float(ranked[0].get("energy_mean") or 0.0)
    e1 = float(ranked[1].get("energy_mean") or 0.0)
    return e0 < 0.10 and e1 >= 0.50


def long_adj_block(score: float | None, adj: int | None) -> bool:
    if score is None or adj is None:
        return False
    return float(score) < 0.48 and int(adj) >= 4


def usable(text: str) -> bool:
    return nonempty(text) and not is_junk_track_text(text)


def pick_fill(
    command_uid: str | None,
    asr_by_uid: dict[str, dict[str, str]],
    g3_text: str,
    g1_text: str,
    hyp: dict[str, Any],
) -> tuple[str, str]:
    if command_uid:
        cached = asr_by_uid.get(str(command_uid)) or {}
        for engine in ("firered", "sensevoice", "paraformer"):
            text = cached.get(engine) or ""
            if usable(text):
                return text, f"track_{engine}"
    if usable(g3_text):
        return g3_text, "g3_prediction"
    fired = pick_track_firered(track_pool(hyp, "G1_high_recall"))
    if usable(fired):
        return fired, "g1_pool_firered"
    if usable(g1_text):
        return g1_text, "g1_prediction"
    return "", "no_usable_text"


def pair_ok(pair: dict[str, Any]) -> tuple[bool, str]:
    score = pair.get("score")
    adj = pair.get("adj")
    if score is None or float(score) < 0.45:
        return False, "below_045"
    if long_adj_block(float(score), None if adj is None else int(adj)):
        return False, "long_adj_reject"
    return True, "accepted"


def ctc_margin(row: dict[str, Any] | None) -> float:
    if not row:
        return 0.0
    tracks = [t for t in (row.get("tracks") or []) if t.get("score") is not None]
    tracks.sort(key=lambda t: -float(t["score"]))
    if len(tracks) < 2:
        return 0.0
    return float(tracks[0]["score"]) - float(tracks[1]["score"])


def go_gate(parent_m: dict, child_m: dict) -> dict[str, Any]:
    d_err = parent_m["error_chars"] - child_m["error_chars"]
    d_fa = child_m["false_accepts"] - parent_m["false_accepts"]
    need = max(20, 40 * max(0, d_fa))
    ok = child_m["false_accepts"] <= 47 and d_fa <= 2 and d_err >= need
    stop_hard = child_m["false_accepts"] >= 48 or d_fa >= 3 or d_err < 0
    soft = (not ok) and (not stop_hard) and d_fa <= 2 and 0 <= d_err < need
    q_up = child_m["quality"] > parent_m["quality"] + 1e-12
    return {
        "delta_err": d_err,
        "delta_fa": d_fa,
        "delta_q": child_m["quality"] - parent_m["quality"],
        "need_err": need,
        "go": ok,
        "stop_hard": stop_hard,
        "soft_pool_too_small": soft,
        "q_up": q_up,
    }


def apply_rescue(
    parent: dict[str, str],
    g3: dict[str, dict],
    g1: dict[str, dict],
    hyps: dict[str, dict],
    census: dict[str, dict],
    traces: dict[str, dict],
    asr_by_uid: dict[str, dict[str, str]],
    p2: dict[str, dict],
    *,
    latin_only: bool,
    use_dual: bool,
    gray_ctc: bool,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    pred = dict(parent)
    events: list[dict[str, Any]] = []
    for rid, par in parent.items():
        if nonempty(par):
            continue
        cen = census.get(rid) or {}
        tr = traces.get(rid) or {}
        wake = str(cen.get("wake_text") or "")
        if latin_only and not LATIN.search(wake):
            continue
        ranked = py_ranked(cen)
        if energy_veto(ranked):
            events.append({"row_id": rid, "action": "energy_veto", "cls": (g3.get(rid) or {}).get("class")})
            continue
        pair = dict(tr.get("p4") or {}) if use_dual else dict(tr.get("p1") or {})
        if use_dual:
            p1 = tr.get("p1") or {}
            p4 = tr.get("p4") or {}
            s1 = p1.get("score")
            s4 = p4.get("score")
            if s4 is None:
                pair = dict(p1)
            elif s1 is None or float(s4) >= float(s1) - 1e-12:
                pair = dict(p4)
            else:
                pair = dict(p1)
        ok, reason = pair_ok(pair)
        gray_used = False
        if (not ok) and gray_ctc and pair.get("score") is not None:
            score = float(pair["score"])
            if 0.42 <= score < 0.45 and ctc_margin(p2.get(rid)) >= 1.0:
                if not long_adj_block(0.45, None if pair.get("adj") is None else int(pair["adj"])):
                    ok, reason, gray_used = True, "gray_ctc_break", True
        if not ok:
            events.append({
                "row_id": rid,
                "action": "keep_empty",
                "reason": reason,
                "cls": (g3.get(rid) or {}).get("class"),
                "score": pair.get("score"),
            })
            continue
        text, src = pick_fill(
            pair.get("command_uid") or pair.get("command_track_uid"),
            asr_by_uid,
            (g3.get(rid) or {}).get("prediction_text") or "",
            (g1.get(rid) or {}).get("prediction_text") or "",
            hyps.get(rid) or {},
        )
        if not usable(text):
            events.append({
                "row_id": rid,
                "action": "junk_or_empty_text",
                "src": src,
                "cls": (g3.get(rid) or {}).get("class"),
                "score": pair.get("score"),
                "text": text,
            })
            continue
        pred[rid] = text
        events.append({
            "row_id": rid,
            "action": "fill",
            "src": src,
            "reason": reason,
            "gray_ctc": gray_used,
            "cls": (g3.get(rid) or {}).get("class"),
            "score": pair.get("score"),
            "adj": pair.get("adj"),
            "text": text,
            "wake_text": wake,
            "max_py": cen.get("max_py"),
        })
    return pred, events


def event_census(events: list[dict[str, Any]]) -> dict[str, Any]:
    fill_pos = [e for e in events if e.get("action") == "fill" and e.get("cls") == "positive"]
    fill_neg = [e for e in events if e.get("action") == "fill" and e.get("cls") != "positive"]
    junk_neg = [e for e in events if e.get("action") == "junk_or_empty_text" and e.get("cls") != "positive"]
    return {
        "n_fill": len([e for e in events if e.get("action") == "fill"]),
        "fill_pos": len(fill_pos),
        "fill_neg": len(fill_neg),
        "junk_block_neg": len(junk_neg),
        "energy_veto": sum(1 for e in events if e.get("action") == "energy_veto"),
        "fill_pos_ids": [e["row_id"] for e in fill_pos],
        "fill_neg_ids": [e["row_id"] for e in fill_neg],
    }


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    units = unit_tests()
    (OUT / "UNIT_TEST.json").write_text(
        json.dumps(units, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not units["all_pass"]:
        raise SystemExit("phonetic unit tests failed; refusing to score Full A")

    if (SIXWAY / "RESCUE_GATE_SWEEP.json").exists():
        shutil.copy2(SIXWAY / "RESCUE_GATE_SWEEP.json", OUT / "RESCUE_GATE_SWEEP.json")

    g3 = {row["row_id"]: row for row in csv.DictReader(G3_ROWS.open(encoding="utf-8"))}
    g1 = {row["row_id"]: row for row in csv.DictReader(G1_ROWS.open(encoding="utf-8"))}
    parent = load_pred(PARENT)
    hyps = {str(row["row_id"]): row for row in read_jsonl(HYP)}
    census = {}
    with (SIXWAY / "phonetic_coverage.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            census[row["row_id"]] = row
    traces = {}
    with (SIXWAY / "score_trace.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            traces[row["row_id"]] = row
    p2: dict[str, dict] = {}
    p2_path = SIXWAY / "P2_ctc_scores.jsonl"
    if p2_path.exists():
        with p2_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                p2[row["row_id"]] = row
    asr_by_uid = load_asr(ASR_R1)
    asr_by_uid.update(load_asr(ASR_R2))

    empty_pos = []
    empty_neg = []
    admit = []
    for rid, base in g3.items():
        if nonempty(parent.get(rid)):
            continue
        p1 = (traces.get(rid) or {}).get("p1") or {}
        rec = {"row_id": rid, "class": base["class"], "p1": p1.get("score")}
        if base["class"] == "positive":
            empty_pos.append(rec)
        else:
            empty_neg.append(rec)
        if p1.get("score") is not None and float(p1["score"]) >= 0.45:
            admit.append(rec)
    (OUT / "empty_pos_ids.json").write_text(
        json.dumps([r["row_id"] for r in empty_pos], indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "empty_neg_ids.json").write_text(
        json.dumps([r["row_id"] for r in empty_neg], indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "p1_ge_045_on_empty.json").write_text(
        json.dumps(admit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    parent_m = eval_map(parent, g3)
    ref_chars_admit_pos = 0
    for rec in admit:
        if rec["class"] != "positive":
            continue
        ref_chars_admit_pos += len(normalize_text((g3[rec["row_id"]].get("reference_text") or "")))
    step0 = {
        "artifact_type": "XH202615_R2G3_ENROLL_RESCUE_STEP0",
        "status": "STEP0_COPIED_NO_NEW_INFERENCE",
        "git_commit": git_head(),
        "parent_sha256": sha256_file(PARENT),
        "unit_test": units["all_pass"],
        "empty_pos": len(empty_pos),
        "empty_neg": len(empty_neg),
        "p1_ge_045_empty_pos": sum(1 for r in admit if r["class"] == "positive"),
        "p1_ge_045_empty_neg": sum(1 for r in admit if r["class"] != "positive"),
        "admit_pos_ref_chars": ref_chars_admit_pos,
        "asr_uid_count": len(asr_by_uid),
        "parent": parent_m,
        "b_score_claimed": False,
    }
    (OUT / "STEP0_RECEIPT.json").write_text(
        json.dumps(step0, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    variants = [
        ("N1_rescue", dict(latin_only=False, use_dual=True, gray_ctc=False)),
        ("N1_p1_only", dict(latin_only=False, use_dual=False, gray_ctc=False)),
        ("N1_latin", dict(latin_only=True, use_dual=True, gray_ctc=False)),
    ]
    metrics: dict[str, Any] = {"parent": parent_m}
    gates: dict[str, Any] = {}
    censuses: dict[str, Any] = {}
    best_name = "parent"
    best_q = parent_m["quality"]

    for name, kwargs in variants:
        pred, events = apply_rescue(
            parent, g3, g1, hyps, census, traces, asr_by_uid, p2, **kwargs
        )
        write_pred(OUT / f"{name}_predictions.jsonl", pred)
        (OUT / f"{name}_events.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
            encoding="utf-8",
        )
        child = eval_map(pred, g3)
        metrics[name] = child
        gates[name] = go_gate(parent_m, child)
        censuses[name] = event_census(events)
        if child["quality"] > best_q + 1e-12:
            best_q = child["quality"]
            best_name = name

    n1_gate = gates["N1_rescue"]
    n2_opened = bool(n1_gate["soft_pool_too_small"] or censuses["N1_rescue"]["fill_neg"] >= 2)
    n2_neg_preview = 0
    n2_pos_preview = 0
    if n2_opened:
        for rid, par in parent.items():
            if nonempty(par):
                continue
            if rid in {e["row_id"] for e in []}:
                pass
        n1_filled = set(censuses["N1_rescue"]["fill_pos_ids"] + censuses["N1_rescue"]["fill_neg_ids"])
        for rid, par in parent.items():
            if nonempty(par) or rid in n1_filled:
                continue
            pair = (traces.get(rid) or {}).get("p1") or {}
            score = pair.get("score")
            if score is None or not (0.42 <= float(score) < 0.45):
                continue
            if ctc_margin(p2.get(rid)) < 1.0:
                continue
            if long_adj_block(0.45, None if pair.get("adj") is None else int(pair["adj"])):
                continue
            cls = (g3.get(rid) or {}).get("class")
            if cls == "positive":
                n2_pos_preview += 1
            else:
                n2_neg_preview += 1
        n2_fill_allowed = n2_neg_preview < 2
        (OUT / "N2_GRAY_CTC_PREVIEW.json").write_text(
            json.dumps(
                {
                    "opened": True,
                    "pos_admit": n2_pos_preview,
                    "neg_admit": n2_neg_preview,
                    "fill_allowed": n2_fill_allowed,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if n2_fill_allowed:
            pred, events = apply_rescue(
                parent, g3, g1, hyps, census, traces, asr_by_uid, p2,
                latin_only=False, use_dual=True, gray_ctc=True,
            )
            write_pred(OUT / "N2_gray_ctc_predictions.jsonl", pred)
            (OUT / "N2_gray_ctc_events.jsonl").write_text(
                "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
                encoding="utf-8",
            )
            child = eval_map(pred, g3)
            metrics["N2_gray_ctc"] = child
            gates["N2_gray_ctc"] = go_gate(parent_m, child)
            censuses["N2_gray_ctc"] = event_census(events)
            if child["quality"] > best_q + 1e-12:
                best_q = child["quality"]
                best_name = "N2_gray_ctc"
        else:
            metrics["N2_gray_ctc"] = {"status": "NOT_FILLED_NEG_GE_2", "neg_admit": n2_neg_preview}
            gates["N2_gray_ctc"] = {"opened": True, "fill_allowed": False, "neg_admit": n2_neg_preview}
    else:
        (OUT / "N2_GRAY_CTC_PREVIEW.json").write_text(
            json.dumps({"opened": False, "reason": "N1 not soft-fail and fill_neg<2"}, indent=2) + "\n",
            encoding="utf-8",
        )

    q_up_any = any(g.get("q_up") for g in gates.values() if isinstance(g, dict) and "q_up" in g)
    go_any = any(g.get("go") for g in gates.values() if isinstance(g, dict))
    if go_any:
        status = "GO_Q_UP_PLAN_GATE"
    elif q_up_any:
        status = "Q_UP_BUT_BELOW_PLAN_GATE"
    else:
        status = "STOP_NO_Q_UP_RESCUE_POOL"

    decision = {
        "artifact_type": "XH202615_R2G3_ENROLL_RESCUE_DECISION",
        "status": status,
        "best_variant": best_name,
        "best_q": best_q,
        "parent_q": parent_m["quality"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "runtime_seconds": time.perf_counter() - started,
        "git_commit": git_head(),
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
        "b_score_claimed": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "parent": parent_m,
        "metrics": metrics,
        "go_gate": gates,
        "event_census": censuses,
        "n2": {
            "opened": n2_opened,
            "pos_preview": n2_pos_preview,
            "neg_preview": n2_neg_preview,
        },
        "admit_pos_ref_chars": ref_chars_admit_pos,
        "p3_hotword": {"status": "NOT_OPENED", "reason": "step1 not GO"},
    }
    (OUT / "DECISION_RECEIPT.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": status,
        "best": best_name,
        "parent": {k: parent_m[k] for k in ("error_chars", "false_accepts", "positive_rejects", "cer", "rr", "quality")},
        "variants": {
            name: {
                **{k: metrics[name][k] for k in ("error_chars", "false_accepts", "positive_rejects", "cer", "rr", "quality") if k in metrics[name]},
                **{k: gates[name][k] for k in ("delta_err", "delta_fa", "delta_q", "go", "q_up", "stop_hard", "soft_pool_too_small") if k in gates[name]},
                **{k: censuses.get(name, {}).get(k) for k in ("fill_pos", "fill_neg", "junk_block_neg")},
            }
            for name in metrics
            if name != "parent" and isinstance(metrics[name], dict) and "error_chars" in metrics[name]
        },
        "n2": decision["n2"],
        "admit_pos_ref_chars": ref_chars_admit_pos,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
