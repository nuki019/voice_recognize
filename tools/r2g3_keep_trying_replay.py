"""Keep trying on cache: junk-only PF/SV rescue and gated U1 fill.

Does not modify v5_post_block. Not Dataset B. New directory only.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.domain_grammar import correct_domain_text, score_domain_command
from tools.r2g3_gray_firered_replay import (
    G1_ROWS,
    G3_ROWS,
    HYP,
    eval_pred,
    is_junk_track_text,
    is_loop_text,
    latin_ratio,
    nonempty,
    pick_max_domain,
    pick_track_firered,
    track_pool,
    _load_jsonl,
    _load_rows,
)
from tools.r2g3_sv_pf_consensus_replay import pick_engine_track_text

BASE_PRED = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"
)
U1_ROWS = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_wake_window_retry_20260828/U1_rows.jsonl"
)
OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/R2G3_keep_trying_20260829"
)
CHAMPION_Q = 0.8518728729954257
CHAMPION_ERR = 1935
CHAMPION_FA = 44
FA_BUDGET = 47


def load_pred(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["row_id"])] = row.get("prediction_text") or ""
    return out


def engine_text(hyp: dict, engine: str) -> str:
    return pick_engine_track_text(track_pool(hyp, "G1_high_recall"), engine)


def usable(text: str) -> bool:
    return nonempty(text) and not is_junk_track_text(text)


def junk_swap(current: str, candidate: str) -> str:
    if not nonempty(current) or not is_junk_track_text(current):
        return current
    if not usable(candidate):
        return current
    return correct_domain_text(candidate).text


def first_usable(current: str, candidates: list[str]) -> str:
    if not nonempty(current) or not is_junk_track_text(current):
        return current
    for cand in candidates:
        if usable(cand):
            return correct_domain_text(cand).text
    return current


def best_domain_among(current: str, candidates: list[str]) -> str:
    if not nonempty(current) or not is_junk_track_text(current):
        return current
    best = current
    best_score = float(score_domain_command(current).score)
    for cand in candidates:
        if not usable(cand):
            continue
        score = float(score_domain_command(cand).score)
        if score > best_score:
            best_score = score
            best = cand
    return correct_domain_text(best).text if best != current else current


def write_pred(name: str, pred: dict[str, str]) -> Path:
    path = OUT / f"{name}_predictions.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False)
                + "\n"
            )
    return path


def decide(metrics: dict) -> str:
    fa = int(metrics["false_accepts"])
    q = float(metrics["quality"])
    err = int(metrics["error_chars"])
    if fa > FA_BUDGET:
        return "STOP_FA_BUDGET"
    if fa > CHAMPION_FA and (CHAMPION_ERR - err) < 40 * (fa - CHAMPION_FA):
        return "STOP_FA_ECONOMY"
    if q > CHAMPION_Q and err < CHAMPION_ERR and fa <= CHAMPION_FA:
        return "CHALLENGE_CHAMPION"
    if q > CHAMPION_Q and fa <= FA_BUDGET:
        return "CHALLENGE_CHAMPION"
    return "KEEP_CHAMPION"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    g1 = _load_rows(G1_ROWS)
    hyps = _load_jsonl(HYP)
    base = load_pred(BASE_PRED)
    u1 = {}
    with U1_ROWS.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            u1[str(row["row_id"])] = row

    junk_n = sum(1 for text in base.values() if nonempty(text) and is_junk_track_text(text))
    census = {
        "champion_nonempty_junk": junk_n,
        "u1_hard_new_ge": sum(
            1
            for row in u1.values()
            if row.get("bucket") == "hard_reject" and row.get("new_ge")
        ),
    }

    def run(name: str, pred: dict[str, str], note: str) -> dict:
        metrics = eval_pred(g3, pred)
        switched = sum(1 for row_id, text in pred.items() if text != base[row_id])
        body = {
            "name": name,
            "note": note,
            "switched": switched,
            "delta_error_chars": CHAMPION_ERR - int(metrics["error_chars"]),
            "delta_false_accepts": int(metrics["false_accepts"]) - CHAMPION_FA,
            "decision": decide(metrics),
            **metrics,
        }
        write_pred(name, pred)
        (OUT / f"{name}_EVAL.json").write_text(
            json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{name} Q={body['quality']:.4f} CER={body['cer']:.4f} FA={body['false_accepts']} "
            f"err={body['error_chars']} dE={body['delta_error_chars']} dFA={body['delta_false_accepts']} "
            f"sw={switched} {body['decision']}",
            flush=True,
        )
        return body

    results = []

    pf = {
        row_id: junk_swap(text, engine_text(hyps[row_id], "paraformer"))
        for row_id, text in base.items()
    }
    results.append(run("s09_junk_paraformer", pf, "nonempty junk -> track Paraformer top1 if not junk"))

    sv = {
        row_id: junk_swap(text, engine_text(hyps[row_id], "sensevoice"))
        for row_id, text in base.items()
    }
    results.append(run("s10_junk_sensevoice", sv, "nonempty junk -> track SenseVoice top1 if not junk"))

    pf_sv = {
        row_id: first_usable(
            text,
            [engine_text(hyps[row_id], "paraformer"), engine_text(hyps[row_id], "sensevoice")],
        )
        for row_id, text in base.items()
    }
    results.append(run("junk_pf_then_sv", pf_sv, "junk -> PF else SV if usable"))

    sv_pf = {
        row_id: first_usable(
            text,
            [engine_text(hyps[row_id], "sensevoice"), engine_text(hyps[row_id], "paraformer")],
        )
        for row_id, text in base.items()
    }
    results.append(run("junk_sv_then_pf", sv_pf, "junk -> SV else PF if usable"))

    domain_pick = {
        row_id: best_domain_among(
            text,
            [
                engine_text(hyps[row_id], "paraformer"),
                engine_text(hyps[row_id], "sensevoice"),
                pick_track_firered(track_pool(hyps[row_id], "G1_high_recall")) or "",
            ],
        )
        for row_id, text in base.items()
    }
    results.append(
        run("junk_max_domain_engines", domain_pick, "junk -> highest domain among usable PF/SV/FR")
    )

    gated = dict(base)
    filled = 0
    for row_id, row in u1.items():
        if row.get("bucket") != "hard_reject" or not row.get("new_ge"):
            continue
        if nonempty(gated.get(row_id)):
            continue
        g1_text = g1[row_id]["prediction_text"]
        fired = pick_track_firered(track_pool(hyps[row_id], "G1_high_recall")) or ""
        cand = fired if usable(fired) else (g1_text if nonempty(g1_text) else "")
        if nonempty(cand):
            gated[row_id] = correct_domain_text(cand).text
            filled += 1
    results.append(
        run(
            "gated_u1_hard_fill",
            gated,
            f"only fill empty hard-reject if U1 new>=0.45; filled={filled}; never touch FA/watch",
        )
    )

    combo = {
        row_id: junk_swap(text, engine_text(hyps[row_id], "paraformer"))
        for row_id, text in gated.items()
    }
    results.append(run("gated_u1_then_junk_pf", combo, "gated U1 fill then S09 junk PF"))

    # Shorter non-junk engine: junk often len>=18
    def shorter_engine(current: str, hyp: dict) -> str:
        if not nonempty(current) or not is_junk_track_text(current):
            return current
        cur_n = len(current)
        best = current
        for engine in ("paraformer", "sensevoice"):
            cand = engine_text(hyp, engine)
            if usable(cand) and len(cand) < cur_n and len(cand) < len(best):
                best = cand
        return correct_domain_text(best).text if best != current else current

    shorter = {row_id: shorter_engine(text, hyps[row_id]) for row_id, text in base.items()}
    results.append(run("junk_shorter_engine", shorter, "junk -> usable PF/SV only if strictly shorter"))

    def latin_or_loop(text: str) -> bool:
        return nonempty(text) and (latin_ratio(text) >= 0.5 or is_loop_text(text))

    latin_pf = {}
    for row_id, text in base.items():
        if latin_or_loop(text):
            latin_pf[row_id] = junk_swap(text, engine_text(hyps[row_id], "paraformer"))
        else:
            latin_pf[row_id] = text
    results.append(run("latin_loop_junk_pf", latin_pf, "only latin/loop garbage -> PF; ignore len>=18 junk"))

    def low_domain_higher(current: str, hyp: dict) -> str:
        if not nonempty(current):
            return current
        cur_s = float(score_domain_command(current).score)
        if cur_s >= 0.35:
            return current
        best = current
        best_s = cur_s
        for engine in ("paraformer", "sensevoice"):
            cand = engine_text(hyp, engine)
            if not nonempty(cand):
                continue
            score = float(score_domain_command(cand).score)
            if score >= best_s + 0.10:
                best_s = score
                best = cand
        return correct_domain_text(best).text if best != current else current

    low = {row_id: low_domain_higher(text, hyps[row_id]) for row_id, text in base.items()}
    results.append(
        run("low_domain_plus10_engine", low, "nonempty domain<0.35 -> PF/SV if domain +0.10")
    )

    gated_max = {}
    for row_id, text in base.items():
        if nonempty(text) and float(score_domain_command(text).score) < 0.35:
            gated_max[row_id] = pick_max_domain(track_pool(hyps[row_id], "G1_high_recall"), text)
        else:
            gated_max[row_id] = text
    results.append(
        run("low_domain_max_cluster", gated_max, "domain<0.35 only: max domain in track pool (not global抢句)")
    )

    matrix = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_KEEP_TRYING_20260829",
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "census": census,
        "champion": {"cer": 0.20342724978973928, "rr": 0.9071729957805907, "quality": CHAMPION_Q, "error_chars": CHAMPION_ERR, "false_accepts": CHAMPION_FA},
        "results": results,
        "any_challenge": any(item["decision"] == "CHALLENGE_CHAMPION" for item in results),
    }
    (OUT / "MATRIX.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"any_challenge": matrix["any_challenge"], "census": census}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
