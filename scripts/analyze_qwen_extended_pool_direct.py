"""Append-only attribution correction for the frozen direct extended-pool run.

The frozen runner correctly sealed predictions and metrics, but its aggregate
transition counter did not copy ``initial_decision`` into shared review rows.
This evaluation-only supplement reconstructs that field from the immutable
prompt request key.  It never edits the frozen campaign artifacts.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src import qwen_extended_pool_direct as direct
from src import qwen_track_text_pipeline as base
from src.metrics import cer_counts, normalize_text


def main() -> None:
    cfg = direct.config()
    root = Path(cfg["output_root"])
    output_path = root / "ATTRIBUTION_CORRECTION_RECEIPT.json"
    markdown_path = root / "ATTRIBUTION_SUPPLEMENT.md"
    if output_path.is_file():
        print(output_path.read_text(encoding="utf-8"))
        return

    total_path = root / "QWEN_EXTENDED_POOL_DIRECT_TOTAL_EVALUATION_RECEIPT.json"
    total = base.read_json(total_path)
    if total.get("status") != "COMPLETE_TWO_REAL_CER_RR_RESULTS_FOR_FIXED_EXTENDED_POOL":
        raise RuntimeError("complete frozen evaluation receipt required")

    manifest = base.read_jsonl(root / "neutral_extended_text_manifest.jsonl")
    manifest_map = {str(row["row_id"]): row for row in manifest}
    groups = {str(row["row_id"]): direct.merge_candidates(row, cfg) for row in manifest}
    shared = base.read_jsonl(root / "shared_qwen/qwen_decisions_sealed.jsonl")
    initial = {str(row["request_key"]): row for row in shared if row.get("stage") == "binary_initial"}
    reviews = {str(row["request_key"]): row for row in shared if row.get("stage") == "binary_review"}

    transitions: Counter[str] = Counter()
    review_evidence: Counter[str] = Counter()
    review_status: Counter[str] = Counter()
    for request in direct.binary_review_requests(cfg, groups, initial):
        record = reviews[str(request["request_key"])]
        before = str(request["initial_decision"])
        after = (
            str(record.get("final_decision") or before)
            if record.get("parse_status") == "ok" else before
        )
        transitions[f"{before}->{after}"] += 1
        review_evidence[str(record.get("counterevidence") or "none")] += 1
        review_status[str(record.get("parse_status") or "missing")] += 1

    selection: dict[str, dict[str, object]] = {}
    candidate_texts: dict[str, dict[str, str]] = {}
    for candidate in direct.CANDIDATES:
        traces = base.read_jsonl(root / candidate / "decision_trace_sealed.jsonl")
        predictions = base.read_jsonl(root / candidate / "predictions_sealed.jsonl")
        candidate_texts[candidate] = {
            str(row["row_id"]): str(row["content"]) for row in predictions
        }
        selection[candidate] = {
            "primary_source_counts": dict(Counter(
                (row.get("output_source_members") or ["empty"])[0] for row in traces
            )),
            "source_membership_counts": dict(Counter(
                source for row in traces for source in row.get("output_source_members", [])
            )),
            "empty_rows": sum(not row.get("output_source_members") for row in traces),
        }

    snapshot_path = Path(cfg["evaluation"]["dataset_a_snapshot"])
    base.require_hash(
        snapshot_path, str(cfg["evaluation"]["dataset_a_snapshot_sha256"]),
        "immutable Dataset A snapshot",
    )
    keys = base.read_jsonl(snapshot_path)
    key_map = {str(row["row_id"]): row for row in keys}
    q3_spec = cfg["diagnostic_comparators"]
    q3_path = Path(q3_spec["q3_prediction"])
    base.require_hash(q3_path, str(q3_spec["q3_prediction_sha256"]), "Q3 comparator")
    q3_texts = {str(row["row_id"]): str(row["content"]) for row in base.read_jsonl(q3_path)}

    track_oracle_errors = 0
    seven_oracle_errors = 0
    seven_exact_rows = 0
    v5_better_than_track_oracle = 0
    for row_id, key in key_map.items():
        if key.get("split") != "pos":
            continue
        reference = str(key.get("reference_text") or "")
        reject_errors = len(normalize_text(reference))
        track_errors = [
            cer_counts(reference, str(manifest_map[row_id][source]))[0]
            for source in ("firered_track_top1", "firered_track_top2")
        ] + [reject_errors]
        best_track = min(track_errors)
        track_oracle_errors += best_track
        v5_better_than_track_oracle += (
            cer_counts(reference, str(manifest_map[row_id]["v5"]))[0] < best_track
        )
        extended_errors = [
            cer_counts(reference, str(manifest_map[row_id][source]))[0]
            for source in cfg["source_priority"]
        ] + [reject_errors]
        best_extended = min(extended_errors)
        seven_oracle_errors += best_extended
        seven_exact_rows += best_extended == 0

    queue = [
        row_id for row_id, key in key_map.items()
        if key.get("split") == "pos"
        and cer_counts(str(key.get("reference_text") or ""), str(manifest_map[row_id]["v5"]))[0] == 0
        and cer_counts(str(key.get("reference_text") or ""), q3_texts[row_id])[0] > 0
    ]
    queue_v5_initial: Counter[str] = Counter()
    queue_v5_reviewed: Counter[str] = Counter()
    queue_outcomes: dict[str, Counter[str]] = {candidate: Counter() for candidate in direct.CANDIDATES}
    for row_id in queue:
        v5_group = next(group for group in groups[row_id] if "v5" in group["sources"])
        initial_record = initial[f"binary:{v5_group['text_sha256']}"]
        before = str(initial_record.get("decision") or "unknown")
        queue_v5_initial[before] += 1
        after = before
        if initial_record.get("parse_status") == "ok" and before in {"keep", "reject"}:
            request = direct._review_request(cfg, v5_group, before)
            review = reviews[str(request["request_key"])]
            if review.get("parse_status") == "ok":
                after = str(review.get("final_decision") or before)
        queue_v5_reviewed[after] += 1
        reference = str(key_map[row_id].get("reference_text") or "")
        for candidate in direct.CANDIDATES:
            value = candidate_texts[candidate][row_id]
            errors = cer_counts(reference, value)[0]
            if errors == 0:
                queue_outcomes[candidate]["exact"] += 1
            elif not normalize_text(value):
                queue_outcomes[candidate]["empty"] += 1
            else:
                queue_outcomes[candidate]["wrong_nonempty"] += 1

    selector_counts = Counter(
        str(row.get("winner_id") or "") for row in shared if row.get("stage") == "selector"
    )
    winner_changes = Counter(
        "changed" if row.get("changed") else "confirmed"
        for row in shared if row.get("stage") == "winner_review"
    )
    payload = {
        "schema_version": 1,
        "artifact_type": "QWEN_EXTENDED_POOL_DIRECT_ATTRIBUTION_CORRECTION_RECEIPT",
        "status": "APPEND_ONLY_ATTRIBUTION_CORRECTED_METRICS_UNCHANGED",
        "created_at": direct.utc_now(),
        "reason": "The frozen aggregate copied no initial_decision into review records; CER, RR, predictions, traces, and per-row evaluation are unaffected.",
        "frozen_total_receipt": {
            "path": str(total_path), "sha256": base.sha256_file(total_path),
        },
        "incorrect_original_transition_field": total.get("binary_review_transition_counts"),
        "corrected_binary_review_transition_counts": dict(transitions),
        "binary_review_parse_status_counts": dict(review_status),
        "binary_review_counterevidence_counts": dict(review_evidence),
        "selector_winner_id_counts": dict(selector_counts),
        "winner_review_change_counts": dict(winner_changes),
        "selection_source_counts": selection,
        "candidate_pool_oracles": {
            "track_top1_top2_reject": {
                "error_characters": track_oracle_errors,
                "cer": track_oracle_errors / int(cfg["evaluation"]["reference_characters"]),
            },
            "seven_sources_plus_reject": {
                "error_characters": seven_oracle_errors,
                "cer": seven_oracle_errors / int(cfg["evaluation"]["reference_characters"]),
                "exact_positive_rows": seven_exact_rows,
            },
            "v5_better_than_track_oracle_rows": v5_better_than_track_oracle,
        },
        "v5_correct_q3_wrong_queue": {
            "rows": len(queue),
            "v5_initial_decision_by_row": dict(queue_v5_initial),
            "v5_reviewed_decision_by_row": dict(queue_v5_reviewed),
            "candidate_outcomes": {
                candidate: dict(values) for candidate, values in queue_outcomes.items()
            },
        },
        "metrics_unchanged": {
            candidate: {
                "cer": total["candidates"][candidate]["cer"],
                "rr": total["candidates"][candidate]["rr"],
                "equal_weight_quality": total["candidates"][candidate]["equal_weight_quality"],
            }
            for candidate in direct.CANDIDATES
        },
        "formal_default_changed": False,
        "protected_files": base.protected_hashes(cfg),
    }
    receipt_sha = base.write_json_new(output_path, payload)
    supplement = (
        "# 固定扩展文本池：追加归因更正\n\n"
        "CER/RR 与逐行结果不变。冻结总 receipt 的复核翻转汇总漏记了初判字段，"
        "本追加 receipt 从冻结 prompt request key 重建。\n\n"
        f"- 二元复核：`keep→keep {transitions['keep->keep']}`，"
        f"`keep→reject {transitions['keep->reject']}`，"
        f"`reject→reject {transitions['reject->reject']}`，"
        f"`reject→keep {transitions['reject->keep']}`。\n"
        f"- winner 复核：确认 `{winner_changes['confirmed']}`，切换 `{winner_changes['changed']}`。\n"
        f"- 七路文本 + reject 标签 oracle：`{seven_oracle_errors}/9512 = {seven_oracle_errors / 9512:.10f}`。\n"
        f"- V5 完全正确但 Q3 错的 `{len(queue)}` 行：E1 救回 "
        f"`{queue_outcomes[direct.CANDIDATES[0]]['exact']}`，E2 救回 "
        f"`{queue_outcomes[direct.CANDIDATES[1]]['exact']}`。\n\n"
        f"更正 receipt：`{output_path}`（SHA256 `{receipt_sha}`）。\n"
    )
    base.write_or_verify_text(markdown_path, supplement)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
