"""Closed-set Qwen ranking over already-decoded ASR strings.

Frozen rules before any label join:
- empty current stays empty (never fill, never reject-to-empty)
- output must be an existing candidate string
- current is always c0; parse/schema failure keeps current
- no reference text, no A lexicon, no keep/reject binary head

Does not modify v5_post_block or the B-pack default.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.domain_grammar import score_domain_command
from src.metrics import normalize_text
from src.multitrack_semantic_r2 import _load_qwen, _qwen_generate, parse_selector_output
from tools.r2g3_gray_firered_replay import (
    G3_ROWS,
    HYP,
    eval_pred,
    full_pool,
    is_loop_text,
    latin_ratio,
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
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_closed_qwen_select_20260828"
)
FA_BUDGET = 47
MIN_DELTA_CHARS = 30
MAX_CAND = 8
BATCH = 8
QWEN_CFG = {
    "models": {
        "qwen": {
            "model_dir": r"D:/XH-202615_LLM_models/v34_qwen_selector/Qwen3.5-2B",
            "device": "cuda:0",
            "do_sample": False,
            "enable_thinking": False,
            "max_input_tokens": 1024,
        }
    }
}
SYSTEM = (
    "你只从给定匿名 candidate_id 中选一句现成原文。"
    "禁止改写、补全、拼接、生成新句或输出空。"
    "只输出一个 JSON 对象。"
)
USER = (
    "当前句已通过目标说话人声学门。请选最像一条完整、简短、可执行的"
    "中文智能家居或语音助手指令的一项。若几项差不多，选 c0。"
    "最后一个非空行只输出 {\"winner_id\":\"c0\"} 这种形式。"
    "候选 JSON：<<CANDIDATES_JSON>>"
)


def _skip_other(text: str) -> bool:
    if not nonempty(text):
        return True
    if latin_ratio(text) >= 0.5:
        return True
    return is_loop_text(text)


def _firered_hits(cluster: dict) -> int:
    return sum(
        1
        for origin in (cluster.get("origins") or [])
        if "firered" in str(origin)
    )


def closed_candidates(hyp: dict, current: str) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        key = normalize_text(text or "")
        if not key or key in seen:
            return
        seen.add(key)
        ordered.append(text)

    add(current)
    ranked: list[tuple[int, int, float, str]] = []
    for pool in (
        track_pool(hyp, "G1_high_recall"),
        full_pool(hyp, "G1_high_recall"),
    ):
        for cluster in pool.get("clusters") or []:
            text = cluster.get("text") or ""
            if _skip_other(text):
                continue
            ranked.append(
                (
                    int(cluster.get("family_support") or 0),
                    _firered_hits(cluster),
                    float(score_domain_command(text).score),
                    text,
                )
            )
        add((pool.get("fixed") or {}).get("content") or "")
    ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    for _family, _fire, _domain, text in ranked:
        if len(ordered) >= MAX_CAND:
            break
        add(text)
    return ordered[:MAX_CAND]


def _messages(cands: list[dict[str, str]]) -> list[dict[str, str]]:
    payload = json.dumps(cands, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.replace("<<CANDIDATES_JSON>>", payload)},
    ]


def _load_baseline() -> dict[str, str]:
    out: dict[str, str] = {}
    with BASE_PRED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["row_id"])] = row.get("prediction_text") or ""
    return out


def build_jobs(hyps: dict, baseline: dict[str, str]) -> list[dict]:
    jobs: list[dict] = []
    for row_id, current in baseline.items():
        if not nonempty(current):
            continue
        texts = closed_candidates(hyps[row_id], current)
        if len(texts) < 2:
            continue
        cands = [{"candidate_id": f"c{i}", "text": text} for i, text in enumerate(texts)]
        jobs.append({"row_id": row_id, "current": current, "candidates": cands})
    return jobs


def infer(jobs: list[dict]) -> dict[str, dict]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model, tok, torch = _load_qwen(QWEN_CFG)
    raw_path = OUT / "qwen_raw.jsonl"
    chosen: dict[str, dict] = {}
    with raw_path.open("w", encoding="utf-8") as handle:
        for start in range(0, len(jobs), BATCH):
            batch = jobs[start : start + BATCH]
            msgs = [_messages(job["candidates"]) for job in batch]
            texts = _qwen_generate(QWEN_CFG, model, tok, torch, msgs, 48)
            for job, raw in zip(batch, texts):
                allowed = [item["candidate_id"] for item in job["candidates"]]
                parsed = parse_selector_output(raw, allowed)
                by_id = {item["candidate_id"]: item["text"] for item in job["candidates"]}
                winner = by_id.get(parsed.get("winner_id") or "")
                if parsed.get("parse_status") != "ok" or not nonempty(winner or ""):
                    text, reason = job["current"], "parse_keep"
                else:
                    text, reason = winner, "switch" if normalize_text(winner) != normalize_text(job["current"]) else "keep_c0"
                record = {
                    "row_id": job["row_id"],
                    "raw": raw,
                    "parse_status": parsed.get("parse_status"),
                    "winner_id": parsed.get("winner_id") or "",
                    "reason": reason,
                    "prediction_text": text,
                }
                chosen[job["row_id"]] = record
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"qwen {min(start + BATCH, len(jobs))}/{len(jobs)}", flush=True)
    return chosen


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    hyps = _load_jsonl(HYP)
    baseline = _load_baseline()
    jobs = build_jobs(hyps, baseline)
    (OUT / "jobs.jsonl").write_text(
        "".join(json.dumps(job, ensure_ascii=False) + "\n" for job in jobs),
        encoding="utf-8",
    )
    print(f"jobs={len(jobs)} nonempty_need_rank", flush=True)
    chosen = infer(jobs)

    pred: dict[str, str] = {}
    reasons: dict[str, int] = {"keep_empty": 0, "single_or_same": 0}
    switched: list[str] = []
    for row_id, current in baseline.items():
        if not nonempty(current):
            pred[row_id] = current
            reasons["keep_empty"] += 1
            continue
        rec = chosen.get(row_id)
        if rec is None:
            pred[row_id] = current
            reasons["single_or_same"] += 1
            continue
        pred[row_id] = rec["prediction_text"]
        reasons[rec["reason"]] = reasons.get(rec["reason"], 0) + 1
        if rec["reason"] == "switch":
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

    pred_path = OUT / "closed_qwen_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(
                json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False)
                + "\n"
            )
    switch_rows = [
        {
            "row_id": row_id,
            "class": g3[row_id]["class"],
            "before": baseline[row_id],
            "after": pred[row_id],
        }
        for row_id in switched
    ]
    (OUT / "switches.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in switch_rows),
        encoding="utf-8",
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G3_CLOSED_QWEN_SELECT_REPLAY",
        "status": "GO_PORT_TO_RUNTIME" if go else "STOP_KEEP_FIRERED_NO_MAXDOMAIN",
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
        "b_clean_claim": False,
        "formal_default_modified": False,
        "runtime_modified": False,
        "model": "Qwen/Qwen3.5-2B local closed-set ranker",
        "rule": "nonempty current; rank unique track+full non-latin-loop strings; c0=current; parse fail keep",
        "n_jobs": len(jobs),
        "switch_count": len(switched),
        "reasons": reasons,
        "baseline_metrics": base_metrics,
        "closed_qwen_metrics": new_metrics,
        "delta_error_chars": delta_chars,
        "delta_false_accepts": delta_fa,
        "fa_budget": FA_BUDGET,
        "go_gate": {
            "quality_up": q_up,
            "delta_chars_ge_30": delta_chars >= MIN_DELTA_CHARS,
            "fa_le_47": fa_ok,
            "fa_not_up": delta_fa <= 0,
        },
        "paths": {"predictions": str(pred_path), "jobs": str(OUT / "jobs.jsonl")},
    }
    (OUT / "EVAL_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: receipt[k]
                for k in (
                    "status",
                    "n_jobs",
                    "switch_count",
                    "delta_error_chars",
                    "delta_false_accepts",
                    "reasons",
                    "baseline_metrics",
                    "closed_qwen_metrics",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return receipt


if __name__ == "__main__":
    main()
