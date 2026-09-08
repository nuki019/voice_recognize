# -*- coding: utf-8 -*-
"""P3: FireRed-decode command tracks that N1 admitted but had no ASR cache.

Tiny GPU set. Does not modify v5_post_block. Not Dataset B.
Starts from N2 gray-CTC predictions (already +9 err / +0 FA).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from src.multitrack_semantic_r3_gate_audit import read_jsonl
from tools.r2g3_enroll_rescue_only import (
    OUT,
    energy_veto,
    eval_map,
    go_gate,
    long_adj_block,
    py_ranked,
    usable,
)
from tools.r2g3_gray_firered_replay import G3_ROWS, nonempty
from tools.r2g3_phonetic_enroll_replay import (
    OUT as SIXWAY,
    PARENT,
    load_pred,
    write_pred,
)
from tools.r2g3_tsasr_smoke import _load_firered

WAV_MANIFEST = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/global_tracks_r1/"
    r"A_DOMAIN_R1_GLOBAL_TRACK_WAV_MANIFEST.jsonl"
)
N2_PRED = OUT / "N2_gray_ctc_predictions.jsonl"
RAW = OUT / "P3_missing_track_firered.jsonl"


def chosen_pair(tr: dict) -> dict:
    p1 = tr.get("p1") or {}
    p4 = tr.get("p4") or {}
    s1, s4 = p1.get("score"), p4.get("score")
    if s4 is None:
        return dict(p1)
    if s1 is None or float(s4) >= float(s1) - 1e-12:
        return dict(p4)
    return dict(p1)


def wav_by_uid() -> dict[str, str]:
    out: dict[str, str] = {}
    for row in read_jsonl(WAV_MANIFEST):
        uid = str(row.get("global_track_uid") or "")
        path = str(row.get("wav_path") or "")
        if uid and path:
            out[uid] = path
    return out


def targets(parent: dict[str, str], census: dict, traces: dict) -> list[dict]:
    rows = []
    for rid, par in parent.items():
        if nonempty(par):
            continue
        ranked = py_ranked(census.get(rid) or {})
        if energy_veto(ranked):
            continue
        pair = chosen_pair(traces.get(rid) or {})
        score = pair.get("score")
        adj = pair.get("adj")
        if score is None or float(score) < 0.45:
            continue
        if long_adj_block(float(score), None if adj is None else int(adj)):
            continue
        uid = str(pair.get("command_uid") or "")
        rows.append({"row_id": rid, "command_uid": uid, "score": float(score), "adj": adj})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = {row["row_id"]: row for row in csv.DictReader(G3_ROWS.open(encoding="utf-8"))}
    parent = load_pred(PARENT)
    base = load_pred(N2_PRED) if N2_PRED.exists() else dict(parent)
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
    wavs = wav_by_uid()
    need = []
    for row in targets(parent, census, traces):
        rid = row["row_id"]
        if nonempty(base.get(rid)):
            continue
        row["wav"] = wavs.get(row["command_uid"]) or ""
        row["cls"] = (g3.get(rid) or {}).get("class")
        need.append(row)
    (OUT / "P3_DECODE_WORKLIST.json").write_text(
        json.dumps(
            {
                "n": len(need),
                "pos": sum(1 for r in need if r["cls"] == "positive"),
                "neg": sum(1 for r in need if r["cls"] != "positive"),
                "missing_wav": sum(1 for r in need if not r["wav"]),
                "rows": need,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"n": len(need), "pos": sum(1 for r in need if r["cls"] == "positive"),
                      "neg": sum(1 for r in need if r["cls"] != "positive"),
                      "missing_wav": sum(1 for r in need if not r["wav"])}, indent=2), flush=True)
    if not need:
        return

    firered = _load_firered()
    pred = dict(base)
    t0 = time.perf_counter()
    fills = []
    with RAW.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(need, start=1):
            rec = dict(row)
            rec["status"] = "ok"
            wav = row["wav"]
            started = time.perf_counter()
            try:
                if not wav or not Path(wav).is_file():
                    rec["status"] = "missing_wav"
                    rec["text"] = ""
                else:
                    rec["text"] = firered.transcribe(Path(wav)) or ""
            except Exception as exc:
                rec["status"] = "error"
                rec["error"] = str(exc)
                rec["text"] = ""
            rec["seconds"] = round(time.perf_counter() - started, 3)
            rec["usable"] = usable(rec.get("text") or "")
            if rec["usable"]:
                pred[row["row_id"]] = rec["text"]
                fills.append(rec)
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"P3 {index}/{len(need)} {row['row_id']} {row['cls']} "
                f"usable={rec['usable']} {str(rec.get('text') or '')[:40]}",
                flush=True,
            )

    parent_m = eval_map(parent, g3)
    child = eval_map(pred, g3)
    write_pred(OUT / "P3_rescue_predictions.jsonl", pred)
    gate = go_gate(parent_m, child)
    receipt = {
        "artifact_type": "XH202615_R2G3_ENROLL_RESCUE_P3",
        "status": "GO_Q_UP_PLAN_GATE" if gate["go"] else ("Q_UP_BUT_BELOW_PLAN_GATE" if gate["q_up"] else "STOP_P3_NO_Q_UP"),
        "runtime_seconds": time.perf_counter() - t0,
        "n_decode": len(need),
        "n_fill": len(fills),
        "fill_pos": sum(1 for r in fills if r["cls"] == "positive"),
        "fill_neg": sum(1 for r in fills if r["cls"] != "positive"),
        "parent": parent_m,
        "metrics": child,
        "go_gate": gate,
        "b_score_claimed": False,
        "formal_default_modified": False,
        "runtime_modified": False,
    }
    (OUT / "P3_EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": receipt["status"],
        "fill_pos": receipt["fill_pos"],
        "fill_neg": receipt["fill_neg"],
        "parent_err_fa_q": [parent_m["error_chars"], parent_m["false_accepts"], parent_m["quality"]],
        "child_err_fa_q": [child["error_chars"], child["false_accepts"], child["quality"]],
        "gate": gate,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
