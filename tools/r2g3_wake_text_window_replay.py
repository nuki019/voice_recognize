"""Replay word-length wake-window mix from sealed A-tuning predictions.

Uses only already-sealed W0/W1/W2/W5 G3 track_fixed outputs plus official
wake_text. Does not retune G3 and does not write over historical receipts.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.metrics import cer_counts, normalize_text

JOIN_DEV = Path(r"D:/XH-202615_A_TUNING_R2G1_V2_20260827_R3/A_TUNING_JOINED_DEV.jsonl")
JOIN_HOLDOUT = Path(r"D:/XH-202615_A_TUNING_R2G1_V2_20260827_R3/A_TUNING_JOINED_HOLDOUT.jsonl")
R2G3_ROWS = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"
)
R2G1_ROWS = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/evaluation_r2/candidates/R2G1_track_fixed/evaluation_rows.csv"
)
MANIFESTS = [
    Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"),
    Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"),
]
TRACE_ROOT = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G1_wake_replay_20260826")
OUT_DIR = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_wake_text_window_20260827")

G3_KEYS = {
    "W0": "W0_current_2s__G3_utility40__track_fixed",
    "W1": "W1_short_1s_only__G3_utility40__track_fixed",
    "W2": "W2_dualscale_2s_1s__G3_utility40__track_fixed",
    "W5": "W5_short_08s_sensitivity__G3_utility40__track_fixed",
}
G4_KEYS = {name: key.replace("G3_utility40", "G4_balanced") for name, key in G3_KEYS.items()}
G1_KEYS = {name: key.replace("G3_utility40", "G1_high_recall") for name, key in G3_KEYS.items()}
TRACE_FILES = {
    "W0": TRACE_ROOT / "W0_current_2s_SCORE_TRACE.jsonl",
    "W1": TRACE_ROOT / "W1_short_1s_only_SCORE_TRACE.jsonl",
    "W2": TRACE_ROOT / "W2_dualscale_2s_1s_SCORE_TRACE.jsonl",
    "W5": TRACE_ROOT / "W5_short_08s_sensitivity_SCORE_TRACE.jsonl",
}


def wake_units(text: str) -> int:
    raw = str(text or "").strip()
    han = re.findall(r"[\u4e00-\u9fff]", raw)
    latin = re.findall(r"[A-Za-z]+", raw)
    en = 0
    for token in latin:
        en += max(1, round(len(token) / 3))
    return len(han) + en


def wake_bin(n: int) -> str:
    if n <= 0:
        return "L"
    if n <= 2:
        return "S"
    if n == 3:
        return "M"
    return "L"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_traces() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for name, path in TRACE_FILES.items():
        by_row = {}
        for row in load_jsonl(path):
            by_row[str(row["row_id"])] = row
        out[name] = by_row
    return out


def g3_score(trace_row: dict | None) -> float:
    if not trace_row:
        return float("-inf")
    block = (trace_row.get("candidates") or {}).get("G3_utility40") or {}
    score = block.get("score")
    if score is None:
        return float("-inf")
    return float(score)


def evaluate(rows: list[dict], pred: dict[str, str]) -> dict:
    errors = refs = positives = negatives = false_accepts = rejected = 0
    for row in rows:
        row_id = row["row_id"]
        content = normalize_text(pred.get(row_id, ""))
        if row["class"] == "positive":
            edit, nref = cer_counts(row["reference_text"], pred.get(row_id, ""))
            errors += edit
            refs += nref
            positives += 1
            if not content:
                rejected += 1
        else:
            negatives += 1
            false_accepts += int(bool(content))
    cer = errors / refs if refs else 0.0
    rr = (negatives - false_accepts) / negatives if negatives else 1.0
    quality = 0.5 * (1.0 - cer) + 0.5 * rr
    return {
        "cer": cer,
        "rr": rr,
        "quality": quality,
        "error_characters": errors,
        "reference_characters": refs,
        "false_accepts": false_accepts,
        "positive_rejected": rejected,
        "positives": positives,
        "negatives": negatives,
        "gap_to_0_9": 0.9 - quality,
    }


def mix_pred(rows: list[dict], mapping: dict[str, str]) -> dict[str, str]:
    out = {}
    for row in rows:
        key = mapping[row["bin"]]
        out[row["row_id"]] = str((row["predictions"] or {}).get(key, ""))
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joined = load_jsonl(JOIN_DEV) + load_jsonl(JOIN_HOLDOUT)
    wake_text = {}
    for path in MANIFESTS:
        for row in load_jsonl(path):
            wake_text[row["sample_id"]] = row.get("wake_text", "")
    traces = load_traces()
    r2g3 = {}
    with R2G3_ROWS.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            r2g3[row["row_id"]] = row
    r2g1 = {}
    with R2G1_ROWS.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            r2g1[row["row_id"]] = row

    rows = []
    bins = Counter()
    for item in joined:
        n = wake_units(wake_text.get(item["sample_id"], ""))
        bucket = wake_bin(n)
        bins[bucket] += 1
        rows.append({**item, "units": n, "bin": bucket, "wake_text": wake_text.get(item["sample_id"], "")})

    systems = {}
    systems["R2G3_original"] = {rid: row["prediction_text"] for rid, row in r2g3.items()}
    systems["R2G1_original"] = {rid: row["prediction_text"] for rid, row in r2g1.items()}
    for name, key in G3_KEYS.items():
        systems[f"{name}_G3_track"] = {row["row_id"]: str((row["predictions"] or {}).get(key, "")) for row in rows}

    systems["C2_S=W5_M=W1_L=W1"] = mix_pred(rows, {"S": G3_KEYS["W5"], "M": G3_KEYS["W1"], "L": G3_KEYS["W1"]})
    systems["C2_S=W5_M=W1_L=W2"] = mix_pred(rows, {"S": G3_KEYS["W5"], "M": G3_KEYS["W1"], "L": G3_KEYS["W2"]})
    systems["C2_S=W5_M=W1_L=W0"] = mix_pred(rows, {"S": G3_KEYS["W5"], "M": G3_KEYS["W1"], "L": G3_KEYS["W0"]})

    max_score_pred = {}
    max_score_choice = Counter()
    for row in rows:
        rid = row["row_id"]
        best_name = "W0"
        best_score = float("-inf")
        for name in ("W0", "W1", "W2", "W5"):
            score = g3_score(traces[name].get(rid))
            if score > best_score:
                best_score = score
                best_name = name
        max_score_choice[best_name] += 1
        max_score_pred[rid] = str((row["predictions"] or {}).get(G3_KEYS[best_name], ""))
    systems["C2_max_G3_score_among_W0152"] = max_score_pred

    # Online-ish gray rescue: keep original R2G3 text; if empty and original G1
    # accepted, this is NOT used (label-free). Instead: if R2G3 empty, take
    # W2 G3 if W2 G3 accepted (from A-tuning). Diagnostic only.
    rescue = {}
    for row in rows:
        rid = row["row_id"]
        base = r2g3[rid]["prediction_text"]
        if normalize_text(base):
            rescue[rid] = base
            continue
        w2 = str((row["predictions"] or {}).get(G3_KEYS["W2"], ""))
        rescue[rid] = w2 if w2 else base
    systems["R2G3_empty_then_W2_G3"] = rescue

    metrics = {name: evaluate(rows, pred) for name, pred in systems.items()}

    # Subset deltas vs original R2G3 on the 238 rejects / 73 sensitive neg
    reject_ids = {rid for rid, row in r2g3.items() if row["attribution"] == "acoustic_gate_reject"}
    hard_ids = set()
    gray_ids = set()
    # reconstruct gray from earlier analysis using original traces? use r2g3 nonempty vs G1
    for rid, row in r2g3.items():
        if row["attribution"] != "acoustic_gate_reject":
            continue
        if r2g1[rid]["nonempty"] == "True":
            gray_ids.add(rid)
        else:
            hard_ids.add(rid)

    def subset_chars(pred: dict[str, str], ids: set[str]) -> tuple[int, int]:
        errors = rescued = 0
        for rid in ids:
            ref = r2g3[rid]["reference_text"]
            old_e, _ = cer_counts(ref, r2g3[rid]["prediction_text"])
            new_e, _ = cer_counts(ref, pred.get(rid, ""))
            errors += new_e
            if old_e > new_e:
                rescued += 1
        return errors, rescued

    subset = {}
    for name, pred in systems.items():
        gray_e, gray_r = subset_chars(pred, gray_ids)
        hard_e, hard_r = subset_chars(pred, hard_ids)
        subset[name] = {
            "gray_error_characters": gray_e,
            "gray_improved_rows": gray_r,
            "hard_error_characters": hard_e,
            "hard_improved_rows": hard_r,
        }

    # Label oracle among W0/W1/W2/W5 G3 (upper bound, not deployable)
    oracle = {}
    oracle_choice = Counter()
    for row in rows:
        rid = row["row_id"]
        if row["class"] == "positive":
            best_e = 10**9
            best_txt = ""
            best_name = "W0"
            for name, key in G3_KEYS.items():
                txt = str((row["predictions"] or {}).get(key, ""))
                e, _ = cer_counts(row["reference_text"], txt)
                if e < best_e:
                    best_e = e
                    best_txt = txt
                    best_name = name
            oracle[rid] = best_txt
            oracle_choice[best_name] += 1
        else:
            # prefer empty among G3 track
            picked = ""
            for name, key in G3_KEYS.items():
                txt = str((row["predictions"] or {}).get(key, ""))
                if not normalize_text(txt):
                    picked = ""
                    oracle_choice["empty"] += 1
                    break
                picked = txt
            else:
                oracle_choice["all_fa"] += 1
            oracle[rid] = picked
    systems["ORACLE_W0152_G3_track"] = oracle
    metrics["ORACLE_W0152_G3_track"] = evaluate(rows, oracle)

    payload = {
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B_CLEAN",
        "wake_bin_counts": dict(bins),
        "max_score_choice": dict(max_score_choice),
        "oracle_choice_pos": dict(oracle_choice),
        "metrics": metrics,
        "subset_vs_r2g3_rejects": subset,
        "target_quality": 0.9,
        "note": "C2 mixes sealed A-tuning G3 track_fixed texts. W0 A-tuning is not identical to historical R2G3 enrollment.",
    }
    out_path = OUT_DIR / "wake_text_window_cache_replay.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"bins": dict(bins), "metrics": {k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in metrics.items()}, "max_score_choice": dict(max_score_choice), "out": str(out_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
