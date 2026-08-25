#!/usr/bin/env python3
"""Build a self-contained V42b-style review UI for the Q0-Q4 text pipeline.

This is a post-hoc diagnostic viewer.  It consumes only already-sealed
predictions/traces plus the immutable Dataset A evaluation snapshot.  It does
not participate in prediction, threshold selection, or the formal submission.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import cer_counts, normalize_text  # noqa: E402


ARTIFACT_ROOT = Path("D:/XH-202615_QWEN_TRACK_TEXT_PIPELINE_R1")
SNAPSHOT_ROOT = Path("D:/XH-202615_V43_V56/successor_v48_v56_r3/dataset_a_evaluation")
OUTPUT_HTML = ROOT / "qwen_track_text_pipeline_error_review.html"
OUTPUT_ROOT = ROOT / "outputs" / "qwen_track_text_pipeline_error_review"
OUTPUT_RECEIPT = OUTPUT_ROOT / "BUILD_RECEIPT.json"

PROTECTED_FILES = {
    "src/infer.py": "09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B",
    "run_final.ps1": "1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F",
    "configs/speaker_aware_v5_post_block.yaml": "D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B",
}

CANDIDATES = (
    "Q0_fixed_top1",
    "Q1_overlap_selector_only",
    "Q2_binary_or_fixed_final",
    "Q3_full_qwen_pipeline",
    "Q4_single_hypothesis_binary",
)
CANDIDATE_NAMES = {
    "Q0_fixed_top1": "Q0 固定 top-1",
    "Q1_overlap_selector_only": "Q1 高重叠选优",
    "Q2_binary_or_fixed_final": "Q2 二元 OR + 固定终选",
    "Q3_full_qwen_pipeline": "Q3 完整 Qwen pipeline",
    "Q4_single_hypothesis_binary": "Q4 单假设二元判断",
}

SOURCE_FILES: dict[str, Path] = {
    "freeze": ARTIFACT_ROOT / "CAMPAIGN_FREEZE_RECEIPT.json",
    "manifest": ARTIFACT_ROOT / "neutral_track_text_manifest.jsonl",
    "shared_decisions": ARTIFACT_ROOT / "shared_qwen" / "qwen_decisions_sealed.jsonl",
    "shared_receipt": ARTIFACT_ROOT / "shared_qwen" / "prediction_seal_receipt.json",
    "total_evaluation": ARTIFACT_ROOT / "QWEN_TRACK_TEXT_PIPELINE_TOTAL_EVALUATION_RECEIPT.json",
    "verify": ARTIFACT_ROOT / "VERIFY_RECEIPT.json",
    "snapshot": SNAPSHOT_ROOT / "dataset_a_join_snapshot.jsonl",
    "snapshot_receipt": SNAPSHOT_ROOT / "DATASET_A_JOIN_SNAPSHOT_RECEIPT.json",
    "dataset_pos": ROOT / "datasetA" / "pos.jsonl",
    "dataset_neg": ROOT / "datasetA" / "neg_new.jsonl",
}
for candidate in CANDIDATES:
    directory = ARTIFACT_ROOT / candidate
    SOURCE_FILES[f"{candidate}_prediction"] = directory / "predictions_sealed.jsonl"
    SOURCE_FILES[f"{candidate}_trace"] = directory / "decision_trace_sealed.jsonl"
    SOURCE_FILES[f"{candidate}_seal"] = directory / "prediction_seal_receipt.json"
    SOURCE_FILES[f"{candidate}_evaluation"] = directory / "evaluation_receipt.json"


INTENT_RE = re.compile(
    r"打开|关闭|开启|关掉|启动|停止|暂停|播放|切换|调到|调成|调低|调高|"
    r"设为|设置|增大|减小|降低|升高|帮我|请你|请帮|我要|我想|提醒|导航|"
    r"拨打|联系|查一下|查询|搜索|告诉我|能不能|可不可以|空调|灯|窗帘|电视|"
    r"音箱|冰箱|烤箱|油烟机|扫地|风量|风速|温度|模式|色温|亮度|音量|"
    r"什么|怎么|如何|多少|为什么|为何|有没有|是否|哪里|哪儿|谁|吗[？?]?$|[？?]$"
)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise RuntimeError(f"{label} hash mismatch: {actual} != {expected}")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=path.parent, newline=""
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def clean(value: Any) -> str:
    return str(value or "").strip()


def canonical_ids(count: int = 1838) -> list[str]:
    return [f"row_{index:08d}" for index in range(count)]


def index_rows(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    ids = [str(row.get("row_id") or "") for row in rows]
    if ids != canonical_ids() or len(set(ids)) != len(ids):
        raise RuntimeError(f"{label} row order/uniqueness differs from the frozen 1838-row contract")
    return {str(row["row_id"]): row for row in rows}


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        status = run("status", "--short")
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("branch", "--show-current"),
            "dirty": bool(status),
            "status_entry_count": len(status.splitlines()) if status else 0,
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "branch": None, "dirty": None, "status_entry_count": None}


def verify_sources() -> dict[str, Any]:
    missing = [str(path) for path in SOURCE_FILES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing review sources:\n" + "\n".join(missing))

    for relative_path, expected in PROTECTED_FILES.items():
        require_hash(ROOT / relative_path, expected, f"protected file {relative_path}")

    freeze = read_json(SOURCE_FILES["freeze"])
    require_hash(SOURCE_FILES["manifest"], freeze["manifest"]["sha256"], "frozen neutral manifest")
    if freeze.get("status") != "FROZEN_BEFORE_QWEN_PREDICTIONS_AND_BEFORE_DATASET_A_SNAPSHOT_READ":
        raise RuntimeError("Unexpected campaign freeze status")

    shared_receipt = read_json(SOURCE_FILES["shared_receipt"])
    require_hash(
        SOURCE_FILES["shared_decisions"], shared_receipt["decisions"]["sha256"],
        "shared Qwen decision seal",
    )
    total = read_json(SOURCE_FILES["total_evaluation"])
    if total.get("status") != "COMPLETE_A_POSTHOC_DIAGNOSTIC_FIVE_REAL_CER_RR_RESULTS":
        raise RuntimeError("Total evaluation is not complete")
    require_hash(SOURCE_FILES["snapshot"], total["dataset_a_snapshot"]["sha256"], "Dataset A snapshot")
    require_hash(
        SOURCE_FILES["snapshot_receipt"], total["dataset_a_snapshot"]["receipt_sha256"],
        "Dataset A snapshot receipt",
    )

    for candidate in CANDIDATES:
        seal = read_json(SOURCE_FILES[f"{candidate}_seal"])
        require_hash(
            SOURCE_FILES[f"{candidate}_prediction"], seal["prediction"]["sha256"],
            f"{candidate} prediction seal",
        )
        require_hash(
            SOURCE_FILES[f"{candidate}_trace"], seal["trace"]["sha256"],
            f"{candidate} decision trace seal",
        )
        expected_evaluation = total["candidates"][candidate]["evaluation_receipt_sha256"]
        require_hash(
            SOURCE_FILES[f"{candidate}_evaluation"], expected_evaluation,
            f"{candidate} evaluation receipt",
        )
    return {"freeze": freeze, "shared": shared_receipt, "total": total}


def dataset_metadata() -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for split, name in (("pos", "dataset_pos"), ("neg", "dataset_neg")):
        for row in read_jsonl(SOURCE_FILES[name]):
            result[(split, str(row["id"]))] = row
    return result


def output_error(split: str, reference: str, text: str) -> int:
    if split == "neg":
        return 1 if normalize_text(text) else 0
    return int(cer_counts(reference, text)[0])


def classify_reason(
    *, split: str, reference: str, v5: str, q3: str, errors: dict[str, int],
    pool_oracle_errors: int,
) -> tuple[str, str, str, bool]:
    if split == "neg":
        if not normalize_text(q3):
            return (
                "neg_correct_reject", "负样本正确拒识",
                "二元语义门把已有轨道文本全部拒绝，本条 RR 正确。", False,
            )
        if INTENT_RE.search(q3):
            return (
                "neg_false_accept_intent", "误放：完整命令/问题（缺身份门）",
                "输出文字本身像完整命令或问题，语义层按设计会放行；但目标说话人并不成立。"
                "这类错误不能靠继续调整文本 prompt 根治，必须由前置身份门拦截。", True,
            )
        return (
            "neg_false_accept_semantic", "误放：陈述/残句也通过",
            "输出文字没有明显交互任务，Qwen 仍判 keep。即使暂不考虑说话人身份，"
            "这也属于二元语义门自身的误放。", True,
        )

    deletion_errors = len(normalize_text(reference))
    if not normalize_text(q3):
        if errors["v5"] == 0:
            return (
                "pos_reject_v5_exact", "误拒：V5 本来完全正确",
                "V5 已与参考答案完全一致，但轨道文本语义流程仍清空输出。", True,
            )
        if pool_oracle_errors == 0:
            return (
                "pos_reject_track_exact", "误拒：正确轨道候选已存在",
                "top-1/top-2 中已有零错误文本，但独立二元判断没有保留下来。", True,
            )
        if pool_oracle_errors < deletion_errors:
            return (
                "pos_reject_better_exists", "误拒：更好轨道候选已存在",
                f"轨道池最优文本比清空少 {deletion_errors - pool_oracle_errors} 个字符错误，"
                "但二元语义门把所有代表都拒绝。", True,
            )
        return (
            "pos_reject_pool_limited", "拒识：轨道候选池本身不足",
            "现有两路轨道文本都不比空输出更接近参考答案；主要瓶颈位于上游分离/ASR。", False,
        )

    if errors["q3"] > pool_oracle_errors:
        if pool_oracle_errors == 0:
            return (
                "pos_wrong_exact_exists", "选错：正确轨道候选已存在",
                "top-1/top-2 中已有零错误答案，但 routing/二元 OR/最终选择没有输出它。", True,
            )
        return (
            "pos_wrong_suboptimal", "选错：未选轨道池内最优",
            f"Q3 比标签事后轨道池 oracle 多 {errors['q3'] - pool_oracle_errors} 个字符错误。", True,
        )
    if errors["q3"] == 0:
        return "pos_exact", "输出完全正确", "Q3 与参考答案完全一致。", False
    return (
        "pos_pool_limited", "已达轨道池最优，但 ASR 仍错",
        "Q3 已达到当前 top-1/top-2 文本池的事后最优错误数；剩余问题不是 Qwen 选择造成的。", False,
    )


def build_rows() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    verified = verify_sources()
    metadata = dataset_metadata()
    manifest = index_rows(read_jsonl(SOURCE_FILES["manifest"]), "neutral manifest")
    snapshot = index_rows(read_jsonl(SOURCE_FILES["snapshot"]), "Dataset A snapshot")
    predictions = {
        candidate: index_rows(
            read_jsonl(SOURCE_FILES[f"{candidate}_prediction"]), f"{candidate} predictions"
        )
        for candidate in CANDIDATES
    }
    traces = {
        candidate: index_rows(
            read_jsonl(SOURCE_FILES[f"{candidate}_trace"]), f"{candidate} trace"
        )
        for candidate in CANDIDATES
    }
    shared = read_jsonl(SOURCE_FILES["shared_decisions"])
    overlap_by_row = {
        clean(row["request_key"]).split(":", 1)[1]: row
        for row in shared if row.get("stage") == "overlap"
    }
    final_by_row = {
        clean(row["request_key"]).split(":", 1)[1]: row
        for row in shared if row.get("stage") == "final"
    }
    binary_by_hash = {
        clean(row["request_key"]).split(":", 1)[1]: row
        for row in shared if row.get("stage") == "binary"
    }

    rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    reason_code_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    positive_characters = 0
    pool_oracle_error_characters = 0

    for row_id in canonical_ids():
        key = snapshot[row_id]
        neutral = manifest[row_id]
        split = clean(key["split"])
        reference = clean(key.get("reference_text"))
        original_id = clean(key.get("original_id"))
        meta = metadata[(split, original_id)]
        q1_trace = traces["Q1_overlap_selector_only"][row_id]
        q2_trace = traces["Q2_binary_or_fixed_final"][row_id]
        q3_trace = traces["Q3_full_qwen_pipeline"][row_id]
        q4_trace = traces["Q4_single_hypothesis_binary"][row_id]

        text_values = {
            "v5": clean(neutral.get("v5_fallback")),
            "track_top1": clean(neutral.get("track_top1")),
            "track_top2": clean(neutral.get("track_top2")),
            "q0": clean(predictions["Q0_fixed_top1"][row_id].get("content")),
            "q1": clean(predictions["Q1_overlap_selector_only"][row_id].get("content")),
            "q2": clean(predictions["Q2_binary_or_fixed_final"][row_id].get("content")),
            "q3": clean(predictions["Q3_full_qwen_pipeline"][row_id].get("content")),
            "q4": clean(predictions["Q4_single_hypothesis_binary"][row_id].get("content")),
        }
        errors = {
            name: output_error(split, reference, text) for name, text in text_values.items()
        }
        eligible_ids = [clean(value) for value in q3_trace.get("eligible_candidate_ids", [])]
        if not eligible_ids:
            route_code, route_label = "none", "无可用轨道文本"
        elif len(eligible_ids) == 1:
            route_code, route_label = "single", "仅一个可用轨道文本"
        elif bool(q3_trace.get("exact_merge")):
            route_code, route_label = "exact", "完全同文合并"
        elif bool(q3_trace.get("high_overlap")):
            route_code, route_label = "high_overlap", "高重叠先选代表"
        elif q3_trace.get("conflict_types"):
            route_code, route_label = "conflict", "冲突文本分别判断"
        else:
            route_code, route_label = "low_overlap", "低重叠分别判断"
        route_counts[route_label] += 1

        if split == "neg":
            pool_oracle_source, pool_oracle_text, pool_oracle_errors = "reject", "", 0
        else:
            choices: list[tuple[int, int, str, str]] = []
            for priority, candidate_id in enumerate(("track_top1", "track_top2")):
                if candidate_id in eligible_ids:
                    choices.append(
                        (errors[candidate_id], priority, candidate_id, text_values[candidate_id])
                    )
            choices.append((len(normalize_text(reference)), 2, "reject", ""))
            pool_oracle_errors, _, pool_oracle_source, pool_oracle_text = min(choices)
            positive_characters += len(normalize_text(reference))
            pool_oracle_error_characters += pool_oracle_errors
        errors["pool_oracle"] = int(pool_oracle_errors)

        reason_code, reason_label, explanation, pipeline_wrong = classify_reason(
            split=split,
            reference=reference,
            v5=text_values["v5"],
            q3=text_values["q3"],
            errors=errors,
            pool_oracle_errors=pool_oracle_errors,
        )
        reason_counts[reason_label] += 1
        reason_code_counts[reason_code] += 1

        q3_decisions = {
            clean(item.get("candidate_id")): item
            for item in q3_trace.get("binary_decisions", [])
        }
        candidate_details: list[dict[str, Any]] = []
        parse_failure = False
        for candidate_id in ("track_top1", "track_top2"):
            text = text_values[candidate_id]
            decision_trace = q3_decisions.get(candidate_id)
            called = decision_trace is not None
            shared_binary = binary_by_hash.get(sha256_text(text), {}) if called else {}
            parse_status = clean(
                (decision_trace or {}).get("parse_status") or shared_binary.get("parse_status")
            ) or "not_called"
            if called and parse_status != "ok":
                parse_failure = True
            candidate_details.append(
                {
                    "candidate_id": candidate_id,
                    "name": "FireRed 目标轨 top-1" if candidate_id == "track_top1" else "FireRed 目标轨 top-2",
                    "text": text,
                    "eligible": candidate_id in eligible_ids,
                    "errors": errors[candidate_id],
                    "binary_called": called,
                    "binary_decision": clean((decision_trace or {}).get("decision")) or "not_called",
                    "binary_parse_status": parse_status,
                    "binary_raw_output": clean(shared_binary.get("raw_output")),
                    "binary_elapsed_ms": shared_binary.get("elapsed_ms_per_item"),
                    "selected_by_q3": clean(q3_trace.get("output_source")) == candidate_id,
                    "pool_oracle": pool_oracle_source == candidate_id,
                }
            )

        overlap = overlap_by_row.get(row_id, {})
        final = final_by_row.get(row_id, {})
        if overlap and clean(overlap.get("parse_status")) != "ok":
            parse_failure = True
        if final and clean(final.get("parse_status")) != "ok":
            parse_failure = True

        tags = {reason_label, route_label}
        if split == "neg" and normalize_text(text_values["q3"]):
            tags.add("Q3负样本误放")
        if split == "pos" and not normalize_text(text_values["q3"]):
            tags.add("Q3正样本拒识")
        if split == "pos":
            delta_v5 = errors["q3"] - errors["v5"]
            if delta_v5 < 0:
                tags.add("Q3改善V5")
            elif delta_v5 > 0:
                tags.add("Q3伤害V5")
            if errors["q3"] > pool_oracle_errors:
                tags.add("Q3未达轨道池oracle")
        else:
            delta_v5 = 0
            if normalize_text(text_values["v5"]) and not normalize_text(text_values["q3"]):
                tags.add("Q3纠正V5误放")
            if not normalize_text(text_values["v5"]) and normalize_text(text_values["q3"]):
                tags.add("Q3新增误放")

        or_changed = text_values["q2"] != text_values["q4"]
        or_effect = "unchanged"
        or_delta = 0
        if or_changed and split == "pos":
            or_delta = errors["q4"] - errors["q2"]
            if or_delta > 0:
                or_effect = "positive_rescue"
                tags.add("多假设OR救援")
            elif or_delta < 0:
                or_effect = "positive_harm"
                tags.add("多假设OR伤害")
            else:
                or_effect = "positive_equal"
                tags.add("多假设OR换文但等错")
        elif or_changed and split == "neg":
            q2_nonempty = bool(normalize_text(text_values["q2"]))
            q4_nonempty = bool(normalize_text(text_values["q4"]))
            if q2_nonempty and not q4_nonempty:
                or_effect = "negative_cost"
                tags.add("多假设OR新增误放")
            elif not q2_nonempty and q4_nonempty:
                or_effect = "negative_fix"
                tags.add("多假设OR修复误放")
            else:
                or_effect = "negative_equal"

        overlap_changed = text_values["q0"] != text_values["q1"]
        final_changed = text_values["q2"] != text_values["q3"]
        if overlap_changed:
            tags.add("高重叠Qwen改变输出")
        if final_changed:
            tags.add("最终Qwen选ID改变输出")
        if parse_failure:
            tags.add("Qwen格式异常")

        system_wrong = (
            bool(normalize_text(text_values["q3"])) if split == "neg" else errors["q3"] > 0
        )
        if split == "neg" and normalize_text(text_values["q3"]):
            harm_score = 1000 + len(normalize_text(text_values["q3"]))
        elif split == "pos":
            harm_score = 20 * max(0, errors["q3"] - errors["v5"]) + 5 * max(
                0, errors["q3"] - pool_oracle_errors
            )
        else:
            harm_score = 0

        rows.append(
            {
                "row_id": row_id,
                "original_id": original_id,
                "cluster_id": clean(key.get("cluster_id")),
                "split": split,
                "wake_text": clean(meta.get("唤醒文本")),
                "reference": reference,
                "audio": {
                    "wake": "datasetA/" + clean(meta.get("唤醒音频")).replace("\\", "/"),
                    "command": "datasetA/" + clean(meta.get("识别音频")).replace("\\", "/"),
                },
                "texts": {**text_values, "pool_oracle": pool_oracle_text},
                "errors": errors,
                "pool_oracle_source": pool_oracle_source,
                "route_code": route_code,
                "route_label": route_label,
                "edit_similarity": float(q3_trace.get("edit_similarity") or 0.0),
                "conflict_types": list(q3_trace.get("conflict_types") or []),
                "eligible_candidate_ids": eligible_ids,
                "representative_ids": list(q3_trace.get("representative_ids") or []),
                "keep_ids": list(q3_trace.get("keep_ids") or []),
                "output_sources": {
                    "q1": clean(q1_trace.get("output_source")),
                    "q2": clean(q2_trace.get("output_source")),
                    "q3": clean(q3_trace.get("output_source")),
                    "q4": clean(q4_trace.get("output_source")),
                },
                "fallback_reasons": {
                    "q2": clean(q2_trace.get("fallback_reason")),
                    "q3": clean(q3_trace.get("fallback_reason")),
                    "q4": clean(q4_trace.get("fallback_reason")),
                },
                "candidate_details": candidate_details,
                "overlap_selector": {
                    "called": bool(overlap),
                    "winner_id": clean(overlap.get("winner_id")),
                    "parse_status": clean(overlap.get("parse_status")) or "not_called",
                    "raw_output": clean(overlap.get("raw_output")),
                    "elapsed_ms": overlap.get("elapsed_ms_per_item"),
                },
                "final_selector": {
                    "called": bool(final),
                    "winner_id": clean(final.get("winner_id")),
                    "parse_status": clean(final.get("parse_status")) or "not_called",
                    "raw_output": clean(final.get("raw_output")),
                    "elapsed_ms": final.get("elapsed_ms_per_item"),
                },
                "reason_code": reason_code,
                "reason_label": reason_label,
                "reason_explanation": explanation,
                "pipeline_wrong": pipeline_wrong,
                "system_wrong": system_wrong,
                "parse_failure": parse_failure,
                "tags": sorted(tags),
                "delta_q3_minus_v5": delta_v5,
                "or_changed": or_changed,
                "or_effect": or_effect,
                "or_error_reduction_q2_vs_q4": or_delta,
                "overlap_changed": overlap_changed,
                "final_changed": final_changed,
                "harm_score": harm_score,
            }
        )

    total = verified["total"]
    q3_metric = total["candidates"]["Q3_full_qwen_pipeline"]
    observed_q3_errors = sum(row["errors"]["q3"] for row in rows if row["split"] == "pos")
    observed_q3_false_accepts = sum(
        row["split"] == "neg" and bool(normalize_text(row["texts"]["q3"])) for row in rows
    )
    if observed_q3_errors != int(q3_metric["error_characters"]):
        raise RuntimeError("Q3 UI error-character total differs from sealed evaluation")
    if observed_q3_false_accepts != int(q3_metric["negative_false_accepts"]):
        raise RuntimeError("Q3 UI false-accept total differs from sealed evaluation")

    or_changed_rows = [row for row in rows if row["or_changed"]]
    summary = {
        "rows": len(rows),
        "positive_rows": sum(row["split"] == "pos" for row in rows),
        "negative_rows": sum(row["split"] == "neg" for row in rows),
        "system_wrong_rows": sum(bool(row["system_wrong"]) for row in rows),
        "pipeline_wrong_rows": sum(bool(row["pipeline_wrong"]) for row in rows),
        "q3_negative_false_accepts": observed_q3_false_accepts,
        "q3_false_accept_clear_intent": sum(row["reason_code"] == "neg_false_accept_intent" for row in rows),
        "q3_false_accept_semantic": sum(row["reason_code"] == "neg_false_accept_semantic" for row in rows),
        "q3_positive_rejections": sum(
            row["split"] == "pos" and not normalize_text(row["texts"]["q3"]) for row in rows
        ),
        "q3_positive_improves_v5": sum(
            row["split"] == "pos" and row["errors"]["q3"] < row["errors"]["v5"] for row in rows
        ),
        "q3_positive_harms_v5": sum(
            row["split"] == "pos" and row["errors"]["q3"] > row["errors"]["v5"] for row in rows
        ),
        "or_changed_rows": len(or_changed_rows),
        "or_positive_rescues": sum(row["or_effect"] == "positive_rescue" for row in rows),
        "or_positive_harms": sum(row["or_effect"] == "positive_harm" for row in rows),
        "or_positive_equal": sum(row["or_effect"] == "positive_equal" for row in rows),
        "or_negative_costs": sum(row["or_effect"] == "negative_cost" for row in rows),
        "or_net_positive_error_reduction": sum(
            row["or_error_reduction_q2_vs_q4"] for row in rows if row["split"] == "pos"
        ),
        "overlap_changed_rows": sum(bool(row["overlap_changed"]) for row in rows),
        "final_changed_rows": sum(bool(row["final_changed"]) for row in rows),
        "parse_failure_rows": sum(bool(row["parse_failure"]) for row in rows),
        "reason_counts": dict(reason_counts.most_common()),
        "reason_code_counts": dict(reason_code_counts.most_common()),
        "route_counts": dict(route_counts.most_common()),
        "metrics": {
            "v5": total["baseline_v5"],
            **{candidate: total["candidates"][candidate] for candidate in CANDIDATES},
            "track_pool_oracle": {
                "cer": pool_oracle_error_characters / positive_characters,
                "error_characters": pool_oracle_error_characters,
                "reference_characters": positive_characters,
                "rr": 1.0,
                "negative_false_accepts": 0,
                "equal_weight_quality": 0.5 * (1.0 - pool_oracle_error_characters / positive_characters) + 0.5,
                "evidence": "label_oracle_post_hoc_only",
            },
        },
        "shared_request_counts": verified["shared"]["request_counts"],
        "shared_parse_status_counts": verified["shared"]["parse_status_counts"],
    }
    return rows, summary, verified


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Q0–Q4 轨道文本 + Qwen Pipeline 失败复盘</title>
<style>
:root{color-scheme:light;--bg:#f4f7fb;--panel:#fff;--text:#16202d;--muted:#647286;--line:#dce4ed;--line2:#c9d4e0;--blue:#e7f0ff;--blue2:#2e64a3;--green:#e4f5e9;--green2:#2d7a48;--yellow:#fff2c9;--yellow2:#8a6400;--red:#fde4e1;--red2:#a33d34;--purple:#f0e8ff;--shadow:0 8px 28px rgba(28,45,68,.09)}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--text);font-family:"Microsoft YaHei UI","PingFang SC",system-ui,sans-serif;font-size:14px}button,input,select,textarea{font:inherit}button{cursor:pointer}.shell{max-width:1920px;margin:0 auto;padding:18px}.hero{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.hero h1{font-size:26px;margin:0 0 7px}.hero p{margin:0;color:var(--muted);line-height:1.65}.warning{max-width:620px;padding:10px 13px;border-radius:9px;background:var(--yellow);line-height:1.55}.verdict{margin:14px 0;padding:13px 15px;background:var(--panel);border-left:5px solid var(--red2);border-radius:9px;box-shadow:var(--shadow);line-height:1.7}.verdict strong{color:var(--red2)}.stats{display:grid;grid-template-columns:repeat(5,minmax(170px,1fr));gap:10px;margin:14px 0}.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;min-height:100px}.stat b{display:block;font-size:24px;margin:5px 0 3px}.stat small{color:var(--muted);line-height:1.45}.stat.bad b{color:var(--red2)}.stat.warn b{color:var(--yellow2)}.stat.good b{color:var(--green2)}
.section-title{font-size:18px;margin:20px 0 9px}.pipeline{display:grid;grid-template-columns:repeat(5,minmax(190px,1fr));gap:10px}.stage{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;min-height:128px}.stage:not(:last-child)::after{content:"→";position:absolute;right:-11px;top:48px;z-index:2;color:var(--blue2);font-size:20px;font-weight:700}.stage .step{color:var(--blue2);font-weight:700}.stage h3{font-size:15px;margin:5px 0}.stage p{margin:0;color:var(--muted);line-height:1.55}.stage .effect{display:block;margin-top:7px;color:var(--text);font-weight:600}.stage.fail{border-top:4px solid var(--red2)}.stage.inert{border-top:4px solid var(--yellow2)}.stage.control{border-top:4px solid var(--green2)}
.metric-wrap,.table-wrap{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:auto;box-shadow:var(--shadow)}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:9px 8px;text-align:left;vertical-align:top;line-height:1.48}th{background:#edf2f8;font-size:12px;color:#435166;white-space:nowrap}.metric-table{min-width:980px}.metric-table tr.q3{background:var(--yellow)}.metric-table tr.baseline{background:var(--blue)}.metric-table tr.oracle{background:var(--green)}.metric-table td.num,.metric-table th.num{text-align:right;font-variant-numeric:tabular-nums}.metric-note{font-size:12px;color:var(--muted);margin:7px 2px 0;line-height:1.5}
.controls{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;display:flex;flex-wrap:wrap;gap:10px;align-items:end;margin:17px 0 12px;position:sticky;top:0;z-index:5;box-shadow:0 4px 16px rgba(28,45,68,.08)}.field{display:flex;flex-direction:column;gap:5px;min-width:135px}.field.search{flex:1;min-width:250px}.field label,.control-label{font-size:12px;color:var(--muted)}input,select,textarea{border:1px solid var(--line2);border-radius:7px;background:#fff;color:var(--text);padding:8px 9px;min-height:36px}.button{border:1px solid #b9c6d5;background:#fff;color:var(--text);border-radius:7px;padding:8px 11px;white-space:nowrap}.button.primary{background:var(--blue2);border-color:var(--blue2);color:#fff}.button:hover{filter:brightness(.98)}.import-status{align-self:center;color:var(--muted);font-size:12px;max-width:260px}.pagination{display:flex;justify-content:space-between;align-items:center;gap:10px;margin:10px 2px;color:var(--muted)}.pages{display:flex;gap:7px;align-items:center}.review-table{min-width:1660px}.review-table th{position:sticky;top:0;z-index:3}.review-table tbody tr:hover{background:#f4f8fc}.row-bad{box-shadow:inset 4px 0 var(--red2)}.row-good{box-shadow:inset 4px 0 var(--green2)}.id-button{border:0;background:none;color:#245b9b;padding:0;text-decoration:underline;font-weight:600}.small{display:block;font-size:12px;color:var(--muted);margin-top:3px}.text-cell{max-width:285px;min-width:150px;white-space:normal;word-break:break-word}.track-stack>div+div{border-top:1px dashed var(--line2);margin-top:6px;padding-top:6px}.empty{color:#939eab;font-style:italic}.badge,.flag{display:inline-block;border-radius:999px;padding:3px 8px;font-size:12px;white-space:nowrap;background:#edf1f5;margin:1px 3px 1px 0}.flag{border-radius:5px;padding:2px 6px;font-size:11px;background:var(--blue)}.badge.bad{background:var(--red);color:var(--red2)}.badge.good{background:var(--green);color:var(--green2)}.badge.warn{background:var(--yellow);color:var(--yellow2)}.badge.purple{background:var(--purple)}.heat-good{background:var(--green)}.heat-low{background:#f1f7df}.heat-mid{background:var(--yellow)}.heat-high{background:var(--red)}.no-results{padding:42px;text-align:center;color:var(--muted)}
dialog{width:min(1420px,96vw);max-height:93vh;border:0;border-radius:13px;padding:0;box-shadow:0 28px 85px rgba(0,0,0,.3)}dialog::backdrop{background:rgba(15,24,35,.58)}.dialog-head{position:sticky;top:0;z-index:6;background:#fff;border-bottom:1px solid var(--line);padding:14px 18px;display:flex;justify-content:space-between;gap:12px;align-items:flex-start}.dialog-head h2{font-size:21px;margin:0 0 4px}.dialog-close{border:0;background:#edf2f7;border-radius:8px;padding:8px 11px}.dialog-body{padding:16px 18px}.reason-box{border-radius:9px;padding:12px 14px;background:var(--red);margin-bottom:13px;line-height:1.65}.reason-box.good{background:var(--green)}.quick-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin-bottom:13px}.quick{border:1px solid var(--line);border-radius:8px;padding:10px;min-height:82px;word-break:break-word}.quick strong{display:block;margin-bottom:5px}.audio-row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:13px 0}.audio-box{border:1px solid var(--line);border-radius:8px;padding:9px}.audio-box audio{width:100%;height:36px;margin-top:6px}.trace-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:9px 0}.trace-card{border:1px solid var(--line);border-radius:8px;padding:10px;min-height:115px}.trace-card h4{margin:0 0 7px}.trace-card p{margin:4px 0;line-height:1.5}.detail-table{min-width:920px}.detail-table tr.selected td:first-child{box-shadow:inset 5px 0 var(--blue2)}.detail-table tr.oracle td:first-child{border-left:5px solid var(--green2)}details{margin:10px 0;border:1px solid var(--line);border-radius:8px;padding:9px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;word-break:break-word;background:#f2f4f7;border-radius:7px;padding:10px;max-height:330px;overflow:auto}.annotation{display:grid;grid-template-columns:260px 1fr 150px;gap:10px;align-items:end;margin-top:15px;padding-top:14px;border-top:1px solid var(--line)}.annotation textarea{min-height:76px;resize:vertical}.check{display:flex;align-items:center;gap:7px;min-height:36px}.check input{min-height:auto}.footer{color:var(--muted);font-size:12px;margin-top:10px;line-height:1.55}
@media(max-width:1200px){.stats{grid-template-columns:repeat(3,1fr)}.pipeline{grid-template-columns:repeat(2,1fr)}.stage:not(:last-child)::after{display:none}.trace-grid{grid-template-columns:1fr 1fr}}
@media(max-width:760px){.shell{padding:10px}.hero{display:block}.warning{max-width:none;margin-top:10px}.stats,.pipeline,.quick-grid,.trace-grid,.audio-row{grid-template-columns:1fr}.controls{position:static}.field,.field.search{width:100%;min-width:0}.pagination{align-items:flex-start;flex-direction:column}.annotation{grid-template-columns:1fr}.dialog-body{padding:11px}.dialog-head{padding:11px}.review-table{min-width:1380px}}
</style>
</head>
<body>
<main class="shell">
  <section class="hero">
    <div><h1>Q0–Q4 · 轨道文本 + Qwen Pipeline 失败复盘</h1><p>逐条还原高重叠选优、候选独立二元判断、多假设 OR 和最终 ID 选择。点击样本行可试听并查看三层 Qwen 原始回答。</p></div>
    <div class="warning"><strong>A_POSTHOC_DIAGNOSTIC：</strong>页面使用 Dataset A 标签做错误归因。轨道池 oracle 仅是事后上界，不能在线使用，也不能证明测试集 B 泛化。</div>
  </section>
  <section class="verdict" id="verdict"></section>
  <section class="stats" id="stats"></section>

  <h2 class="section-title">消融链：变化发生在哪里</h2>
  <section class="pipeline" id="pipeline"></section>

  <h2 class="section-title">完整 CER / RR 对照</h2>
  <section class="metric-wrap"><table class="metric-table" aria-label="Q0 到 Q4 指标对照"><thead><tr><th>候选</th><th class="num">CER</th><th class="num">错误字符</th><th class="num">RR</th><th class="num">负样本误接受</th><th class="num">正样本拒识</th><th class="num">等权质量</th><th class="num">相对 V5</th></tr></thead><tbody id="metricBody"></tbody></table></section>
  <p class="metric-note">CER 越低越好，RR 和等权质量越高越好。Q0/Q1、Q2/Q3 指标完全相同，说明对应 Qwen 选择层几乎没有产生有效净变化。</p>

  <section class="controls" aria-label="样本筛选">
    <div class="field search"><label for="search">搜索文字 / 行号 / 原 ID</label><input id="search" placeholder="例如：打开空调、row_00000017"></div>
    <div class="field"><label for="scope">查看范围</label><select id="scope"><option value="pipeline" selected>Pipeline 可归因错误</option><option value="system">Q3 全部错误</option><option value="all">全部 1838 条</option><option value="reviewed">已人工复核</option></select></div>
    <div class="field"><label for="preset">快捷定位</label><select id="preset"><option value="">全部现象</option><option value="neg_false_accept">Q3 负样本误放</option><option value="neg_identity">缺身份门的完整意图</option><option value="neg_semantic">语义门自身误放</option><option value="pos_reject">Q3 正样本误拒</option><option value="v5_exact_rejected">V5 正确却被拒</option><option value="track_exact_exists">正确轨道候选已存在</option><option value="better_track_exists">更好轨道候选已存在</option><option value="or_rescue">多假设 OR 救援</option><option value="or_harm">多假设 OR 伤害</option><option value="or_false_accept">OR 新增误放</option><option value="overlap_changed">高重叠 selector 改变输出</option><option value="final_changed">最终 ID selector 改变输出</option><option value="parse_failure">Qwen 格式异常</option></select></div>
    <div class="field"><label for="reason">自动归因</label><select id="reason"><option value="">全部原因</option></select></div>
    <div class="field"><label for="route">路由</label><select id="route"><option value="">全部路由</option></select></div>
    <div class="field"><label for="split">类别</label><select id="split"><option value="">正负样本</option><option value="pos">正样本</option><option value="neg">负样本</option></select></div>
    <div class="field"><label for="sort">排序</label><select id="sort"><option value="harm">伤害最大优先</option><option value="oracle_gap">距轨道池 oracle 最远</option><option value="v5_delta">相对 V5 恶化最多</option><option value="or_effect">OR 变化优先</option><option value="row">行号</option></select></div>
    <button class="button" id="reset">清空筛选</button>
    <button class="button" id="export">导出标注</button>
    <button class="button" id="import">导入标注</button><input id="importFile" type="file" accept="application/json,.json" hidden>
    <span class="import-status" id="importStatus" aria-live="polite"></span>
  </section>

  <div class="pagination"><span id="counter"></span><div class="pages"><button class="button" id="prev">上一页</button><select id="pageSize" aria-label="每页条数"><option>25</option><option selected>50</option><option>100</option></select><button class="button" id="next">下一页</button></div></div>
  <section class="table-wrap">
    <table class="review-table" aria-label="Q0 到 Q4 逐样本错误复盘">
      <thead><tr><th>样本</th><th>类别 / 路由</th><th>自动归因</th><th>参考答案</th><th>V5</th><th>轨道 top-1 / top-2</th><th>Q3 最终输出</th><th>错误差</th><th>消融变化</th><th>查看</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
    <div id="noResults" class="no-results" hidden>当前筛选没有样本。</div>
  </section>
  <div class="pagination"><span id="pageInfo"></span><div class="pages"><button class="button" id="prevBottom">上一页</button><button class="button" id="nextBottom">下一页</button></div></div>
  <div class="footer">自动归因是基于封存输出和 A 标签的诊断标签；“完整命令/问题”由固定文本规则识别，适合筛查，不替代人工试听。负样本只看是否非空，不计算 CER。</div>
</main>

<dialog id="detailDialog">
  <div class="dialog-head"><div><h2 id="detailTitle"></h2><span id="detailSub" class="small"></span></div><button class="dialog-close" id="closeDialog">关闭</button></div>
  <div class="dialog-body" id="detailBody"></div>
</dialog>

<script>
const ROWS=__ROWS__;
const BUILD=__BUILD__;
const CANDIDATE_NAMES=__CANDIDATE_NAMES__;
const STORAGE_KEY='xh202615-qwen-track-text-error-review-v1';
let annotations={};try{annotations=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}')||{}}catch(_){annotations={}}
let filtered=[];let page=0;
const $=id=>document.getElementById(id);
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const text=value=>value?esc(value):'<span class="empty">（空 / 拒识）</span>';
const badge=(label,kind='')=>`<span class="badge ${kind}">${esc(label)}</span>`;
const fmt=value=>Number(value).toFixed(4);
const pct=value=>`${(100*Number(value)).toFixed(2)}%`;
function saveAnnotations(){localStorage.setItem(STORAGE_KEY,JSON.stringify(annotations));}
function heatClass(row,errors){if(row.split==='neg')return errors?'heat-high':'heat-good';if(errors===0)return'heat-good';const rate=errors/Math.max(1,[...row.reference].length);return rate<=.25?'heat-low':rate<=.6?'heat-mid':'heat-high';}
function errorText(row,key){const value=row.errors[key];return row.split==='pos'?`${value} 字错误`:(value?'误接受':'正确拒识');}
function renderOverview(){const s=BUILD.summary,m=s.metrics,q3=m.Q3_full_qwen_pipeline,q0=m.Q0_fixed_top1,q2=m.Q2_binary_or_fixed_final,q4=m.Q4_single_hypothesis_binary,c=s.reason_code_counts;const avoidable=(c.pos_reject_v5_exact||0)+(c.pos_reject_track_exact||0)+(c.pos_reject_better_exists||0);const breakEven=s.or_negative_costs*9512/474;$('verdict').innerHTML=`<strong>核心结论：</strong>Q3 的主要失败并不是最后的 ID selector。它相对 Q2 只改了 <b>${s.final_changed_rows}</b> 行且 CER/RR 完全不变；真正的损失来自 <b>${s.q3_negative_false_accepts}</b> 条负样本误放（其中自动判为“完整命令/问题”的 ${s.q3_false_accept_clear_intent} 条暴露了身份门缺失）和 <b>${s.q3_positive_rejections}</b> 条正样本拒识。`;
  $('stats').innerHTML=`<div class="stat bad"><small>Q3 负样本误放</small><b>${s.q3_negative_false_accepts}</b><small>${s.q3_false_accept_clear_intent} 条像完整意图；${s.q3_false_accept_semantic} 条为语义门自身误放</small></div><div class="stat bad"><small>Q3 正样本拒识</small><b>${s.q3_positive_rejections}</b><small>${avoidable} 条已有 V5/轨道侧更好文本；${c.pos_reject_pool_limited||0} 条池本身不足</small></div><div class="stat warn"><small>Q3 相对 V5</small><b>${q3.net_error_reduction>0?'−':''}${Math.abs(q3.net_error_reduction)} 字 / +${q3.new_false_accepts} FA</b><small>质量 ${fmt(q3.equal_weight_quality)}，比 V5 ${fmt(q3.equal_weight_quality_delta)}</small></div><div class="stat warn"><small>多假设 OR（Q2 对 Q4）</small><b>救 ${s.or_net_positive_error_reduction} 字 / +${s.or_negative_costs} FA</b><small>等权打平至少需约 ${Math.ceil(breakEven)} 字；当前不划算</small></div><div class="stat good"><small>Qwen 输出合法性</small><b>${s.shared_parse_status_counts.ok}/${Object.values(s.shared_request_counts).reduce((a,b)=>a+b,0)}</b><small>格式仅 1 次异常；不是主要瓶颈</small></div>`;
  $('pipeline').innerHTML=`<article class="stage fail"><span class="step">Q0 · 固定 top-1</span><h3>先看轨道 ASR 上限</h3><p>CER 从 ${fmt(m.v5.cer)} 降到 ${fmt(q0.cer)}，但 RR 跌到 ${fmt(q0.rr)}。</p><span class="effect">省 ${q0.net_error_reduction} 字，同时净增 ${q0.new_false_accepts} 个误放</span></article><article class="stage inert"><span class="step">Q1 · 高重叠选优</span><h3>Selector 基本不动</h3><p>仅改变 ${s.overlap_changed_rows} 行，Q0→Q1 的 CER、RR、质量均不变。</p><span class="effect">高重叠选择没有形成可测净收益</span></article><article class="stage fail"><span class="step">Q2 · 独立二元 + OR</span><h3>语义门追回 RR</h3><p>相对 Q0 修复 ${Math.abs(q2.metrics_vs_q0.new_false_accepts)} 个误放，却增加 ${Math.abs(q2.metrics_vs_q0.net_error_reduction)} 个正样本错误字符。</p><span class="effect">仍有 ${q2.negative_false_accepts} 个误放、${q2.positive_rejected} 个正样本拒识</span></article><article class="stage inert"><span class="step">Q3 · 最终 ID selector</span><h3>最终多选一几乎无效</h3><p>仅改变 ${s.final_changed_rows} 行，Q2→Q3 指标完全相同。</p><span class="effect">主要错误发生在进入终选之前</span></article><article class="stage control"><span class="step">Q4 · 单假设对照</span><h3>OR 的真实代价</h3><p>Q2 比 Q4 多救 ${s.or_net_positive_error_reduction} 字，但新增 ${s.or_negative_costs} 个负样本误放。</p><span class="effect">Q4 质量 ${fmt(q4.equal_weight_quality)} 反而高于 Q2/Q3</span></article>`;
}
function renderMetrics(){const m=BUILD.summary.metrics;const items=[['v5','V5 正式基线','baseline'],['Q0_fixed_top1',CANDIDATE_NAMES.Q0_fixed_top1,''],['Q1_overlap_selector_only',CANDIDATE_NAMES.Q1_overlap_selector_only,''],['Q2_binary_or_fixed_final',CANDIDATE_NAMES.Q2_binary_or_fixed_final,''],['Q3_full_qwen_pipeline',CANDIDATE_NAMES.Q3_full_qwen_pipeline,'q3'],['Q4_single_hypothesis_binary',CANDIDATE_NAMES.Q4_single_hypothesis_binary,''],['track_pool_oracle','轨道池标签 oracle（事后）','oracle']];$('metricBody').innerHTML=items.map(([id,name,kind])=>{const x=m[id],delta=x.equal_weight_quality-(m.v5.equal_weight_quality);return `<tr class="${kind}"><td><strong>${esc(name)}</strong>${id==='track_pool_oracle'?'<span class="small">只用于展示候选池上界</span>':''}</td><td class="num">${fmt(x.cer)}</td><td class="num">${x.error_characters}</td><td class="num">${fmt(x.rr)}</td><td class="num">${x.negative_false_accepts}</td><td class="num">${x.positive_rejected??'—'}</td><td class="num"><strong>${fmt(x.equal_weight_quality)}</strong></td><td class="num">${id==='v5'?'—':`${delta>=0?'+':''}${fmt(delta)}`}</td></tr>`;}).join('');}
function fillOptions(){Object.entries(BUILD.summary.reason_counts).forEach(([label,count])=>$('reason').insertAdjacentHTML('beforeend',`<option value="${esc(label)}">${esc(label)}（${count}）</option>`));Object.entries(BUILD.summary.route_counts).forEach(([label,count])=>$('route').insertAdjacentHTML('beforeend',`<option value="${esc(label)}">${esc(label)}（${count}）</option>`));}
function presetMatch(row,value){if(!value)return true;const map={neg_false_accept:r=>r.split==='neg'&&Boolean(r.texts.q3),neg_identity:r=>r.reason_code==='neg_false_accept_intent',neg_semantic:r=>r.reason_code==='neg_false_accept_semantic',pos_reject:r=>r.split==='pos'&&!r.texts.q3,v5_exact_rejected:r=>r.reason_code==='pos_reject_v5_exact',track_exact_exists:r=>['pos_reject_track_exact','pos_wrong_exact_exists'].includes(r.reason_code),better_track_exists:r=>['pos_reject_better_exists','pos_wrong_suboptimal'].includes(r.reason_code),or_rescue:r=>r.or_effect==='positive_rescue',or_harm:r=>r.or_effect==='positive_harm',or_false_accept:r=>r.or_effect==='negative_cost',overlap_changed:r=>r.overlap_changed,final_changed:r=>r.final_changed,parse_failure:r=>r.parse_failure};return map[value]?map[value](row):true;}
function applyFilters(resetPage=true){if(resetPage)page=0;const query=$('search').value.trim().toLowerCase(),scope=$('scope').value,preset=$('preset').value,reason=$('reason').value,route=$('route').value,split=$('split').value;filtered=ROWS.filter(row=>{if(scope==='pipeline'&&!row.pipeline_wrong)return false;if(scope==='system'&&!row.system_wrong)return false;if(scope==='reviewed'&&!annotations[row.row_id]?.reviewed)return false;if(!presetMatch(row,preset))return false;if(reason&&row.reason_label!==reason)return false;if(route&&row.route_label!==route)return false;if(split&&row.split!==split)return false;if(query){const hay=[row.row_id,row.original_id,row.wake_text,row.reference,...Object.values(row.texts),row.reason_label,row.route_label,...row.tags].join('\n').toLowerCase();if(!hay.includes(query))return false;}return true;});const sort=$('sort').value;if(sort==='row')filtered.sort((a,b)=>a.row_id.localeCompare(b.row_id));else if(sort==='oracle_gap')filtered.sort((a,b)=>(b.errors.q3-b.errors.pool_oracle)-(a.errors.q3-a.errors.pool_oracle)||b.harm_score-a.harm_score);else if(sort==='v5_delta')filtered.sort((a,b)=>b.delta_q3_minus_v5-a.delta_q3_minus_v5||b.harm_score-a.harm_score);else if(sort==='or_effect')filtered.sort((a,b)=>Number(b.or_changed)-Number(a.or_changed)||Math.abs(b.or_error_reduction_q2_vs_q4)-Math.abs(a.or_error_reduction_q2_vs_q4));else filtered.sort((a,b)=>b.harm_score-a.harm_score||a.row_id.localeCompare(b.row_id));renderTable();}
function effectBadges(row){const out=[];if(row.or_effect==='positive_rescue')out.push(badge('OR 救援','good'));if(row.or_effect==='positive_harm')out.push(badge('OR 伤害','bad'));if(row.or_effect==='negative_cost')out.push(badge('OR 新增误放','bad'));if(row.overlap_changed)out.push(badge('overlap 改变','warn'));if(row.final_changed)out.push(badge('final 改变','warn'));if(row.parse_failure)out.push(badge('格式异常','bad'));return out.join('')||'<span class="small">无消融变化</span>';}
function renderTable(){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(page,pages-1));const begin=page*size,visible=filtered.slice(begin,begin+size);$('counter').textContent=`筛选后 ${filtered.length} 条 · 第 ${page+1}/${pages} 页`;$('pageInfo').textContent=filtered.length?`显示 ${begin+1}–${begin+visible.length} / ${filtered.length}`:'没有匹配样本';$('noResults').hidden=visible.length>0;$('tbody').innerHTML=visible.map(row=>{const kind=row.pipeline_wrong?'bad':'good',truth=row.split==='pos'?badge('正样本','good'):badge('负样本','bad'),gap=row.split==='pos'?`Q3 ${row.errors.q3} / V5 ${row.errors.v5}<span class="small">轨道池 oracle ${row.errors.pool_oracle} · Q3−V5 ${row.delta_q3_minus_v5>=0?'+':''}${row.delta_q3_minus_v5}</span>`:(row.texts.q3?'<strong>Q3 误接受</strong>':'Q3 正确拒识');return `<tr class="row-${kind}"><td><button class="id-button" data-open="${row.row_id}">${row.row_id}</button><span class="small">原 ID ${esc(row.original_id)}</span></td><td>${truth}<span class="small">${esc(row.route_label)}</span></td><td>${badge(row.reason_label,row.pipeline_wrong?'bad':row.system_wrong?'warn':'good')}<span class="small">${esc(row.reason_explanation)}</span></td><td class="text-cell">${text(row.reference)}</td><td class="text-cell ${heatClass(row,row.errors.v5)}">${text(row.texts.v5)}</td><td class="text-cell track-stack"><div><strong>top-1：</strong>${text(row.texts.track_top1)} <span class="small">${errorText(row,'track_top1')}</span></div><div><strong>top-2：</strong>${text(row.texts.track_top2)} <span class="small">${errorText(row,'track_top2')}</span></div></td><td class="text-cell ${heatClass(row,row.errors.q3)}">${text(row.texts.q3)}<span class="small">来源 ${esc(row.output_sources.q3||'reject')}</span></td><td>${gap}</td><td>${effectBadges(row)}</td><td><button class="button" data-open="${row.row_id}">详情 / 听音频</button></td></tr>`;}).join('');}
function flags(candidate){let value='';if(candidate.eligible)value+='<span class="flag">可用</span>';if(candidate.binary_called)value+='<span class="flag">已二元判断</span>';if(candidate.selected_by_q3)value+='<span class="flag">Q3 所选</span>';if(candidate.pool_oracle)value+='<span class="flag">标签 oracle</span>';return value;}
function selectorCard(title,item){return `<article class="trace-card"><h4>${esc(title)}</h4><p>调用：<strong>${item.called?'是':'否'}</strong></p><p>winner：${esc(item.winner_id||'—')}</p><p>parse：${esc(item.parse_status||'—')}</p><p>耗时：${item.elapsed_ms==null?'—':`${Number(item.elapsed_ms).toFixed(1)} ms`}</p></article>`;}
function openDetail(rowId){const row=ROWS.find(item=>item.row_id===rowId);if(!row)return;const ann=annotations[rowId]||{};$('detailTitle').textContent=`${row.row_id} · 原 ID ${row.original_id}`;$('detailSub').textContent=`${row.split==='pos'?'正样本':'负样本'} · ${row.route_label} · 唤醒文本：${row.wake_text||'—'}`;const candidateRows=row.candidate_details.map(c=>`<tr class="${c.selected_by_q3?'selected ':''}${c.pool_oracle?'oracle':''}"><td><strong>${esc(c.name)}</strong><span class="small">${esc(c.candidate_id)}</span>${flags(c)}</td><td class="text-cell ${heatClass(row,c.errors)}">${text(c.text)}</td><td>${errorText(row,c.candidate_id)}</td><td>${c.binary_called?`${esc(c.binary_decision)} · ${esc(c.binary_parse_status)}`:'未调用'}</td><td>${c.binary_elapsed_ms==null?'—':`${Number(c.binary_elapsed_ms).toFixed(1)} ms`}</td></tr>`).join('');const outputs=[['q0','Q0 固定 top-1'],['q1','Q1 overlap selector'],['q2','Q2 binary OR'],['q3','Q3 完整 pipeline'],['q4','Q4 单假设对照']].map(([key,name])=>`<tr class="${key==='q3'?'selected':''}"><td><strong>${name}</strong><span class="small">来源 ${esc(row.output_sources[key]||'固定/拒识')}</span></td><td class="text-cell ${heatClass(row,row.errors[key])}">${text(row.texts[key])}</td><td>${errorText(row,key)}</td><td>${esc(row.fallback_reasons[key]||'—')}</td></tr>`).join('');const rawBinary=row.candidate_details.map(c=>`【${c.name} · ${c.binary_decision} · ${c.binary_parse_status}】\n${c.binary_raw_output||'（未调用）'}`).join('\n\n');const reasonClass=row.pipeline_wrong?'reason-box':'reason-box good';$('detailBody').innerHTML=`<div class="${reasonClass}"><strong>${esc(row.reason_label)}</strong><br>${esc(row.reason_explanation)}</div><div class="quick-grid"><div class="quick"><strong>参考答案</strong>${text(row.reference)}<span class="small">${row.split==='pos'?`${[...row.reference].length} 个原始字符`:'负样本不计 CER'}</span></div><div class="quick"><strong>V5</strong>${text(row.texts.v5)}<span class="small">${errorText(row,'v5')}</span></div><div class="quick"><strong>轨道 top-1</strong>${text(row.texts.track_top1)}<span class="small">${errorText(row,'track_top1')}</span></div><div class="quick"><strong>轨道 top-2</strong>${text(row.texts.track_top2)}<span class="small">${errorText(row,'track_top2')}</span></div><div class="quick ${heatClass(row,row.errors.q3)}"><strong>Q3 输出</strong>${text(row.texts.q3)}<span class="small">${errorText(row,'q3')}</span></div><div class="quick heat-good"><strong>轨道池标签 oracle</strong>${text(row.texts.pool_oracle)}<span class="small">${esc(row.pool_oracle_source)} · ${errorText(row,'pool_oracle')}</span></div></div><div class="audio-row"><div class="audio-box"><strong>唤醒音频</strong><audio controls preload="none" src="${esc(row.audio.wake)}"></audio></div><div class="audio-box"><strong>命令音频</strong><audio controls preload="none" src="${esc(row.audio.command)}"></audio></div></div><h3>三层 Pipeline 决策</h3><div class="trace-grid"><article class="trace-card"><h4>0 · 路由 / 合并</h4><p>${esc(row.route_label)}</p><p>相似度：${Number(row.edit_similarity).toFixed(3)}</p><p>可用：${esc(row.eligible_candidate_ids.join(', ')||'无')}</p><p>冲突：${esc(row.conflict_types.join(', ')||'无')}</p></article>${selectorCard('1 · 高重叠 selector',row.overlap_selector)}${selectorCard('3 · 最终 ID selector',row.final_selector)}</div><h3>2 · 每条候选独立二元判断</h3><div class="table-wrap"><table class="detail-table"><thead><tr><th>候选</th><th>文本</th><th>标签后验错误</th><th>二元决定</th><th>耗时</th></tr></thead><tbody>${candidateRows}</tbody></table></div><h3>Q0–Q4 最终输出消融</h3><div class="table-wrap"><table class="detail-table"><thead><tr><th>版本</th><th>输出</th><th>标签后验错误</th><th>回退原因</th></tr></thead><tbody>${outputs}</tbody></table></div><details><summary>查看高重叠 selector 原始回答</summary><pre>${esc(row.overlap_selector.raw_output||'（未调用）')}</pre></details><details><summary>查看二元判断原始回答</summary><pre>${esc(rawBinary)}</pre></details><details><summary>查看最终 ID selector 原始回答</summary><pre>${esc(row.final_selector.raw_output||'（未调用）')}</pre></details><section class="annotation"><label class="field"><label for="manualReason">人工归因</label><select id="manualReason"><option value="">未判断</option><option>唤醒/命令目标音色不一致</option><option>身份门缺失导致完整命令误放</option><option>语义门把陈述或残句误放</option><option>语义门误拒有效命令</option><option>多假设 OR 引入误放</option><option>高重叠 selector 选错</option><option>最终 ID selector 选错</option><option>轨道分离或 ASR 候选池不足</option><option>Qwen 输出格式异常</option><option>其他</option></select></label><label class="field"><label for="manualNote">试听备注</label><textarea id="manualNote" placeholder="记录真实说话人、命令内容和失败位置……"></textarea></label><label class="check"><input id="reviewed" type="checkbox">已人工复核</label></section><div class="footer">人工标注只保存在当前浏览器 localStorage。顶部可导出或导入 JSON；不会写回封存实验。</div>`;$('manualReason').value=ann.reason||'';$('manualNote').value=ann.note||'';$('reviewed').checked=Boolean(ann.reviewed);const save=()=>{annotations[rowId]={reason:$('manualReason').value,note:$('manualNote').value,reviewed:$('reviewed').checked,updated_at:new Date().toISOString()};saveAnnotations();};$('manualReason').onchange=save;$('manualNote').oninput=save;$('reviewed').onchange=save;$('detailDialog').showModal();$('detailDialog').scrollTop=0;}
function move(delta){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(pages-1,page+delta));renderTable();window.scrollTo({top:document.querySelector('.controls').offsetTop-8,behavior:'smooth'});}
function reset(){['search','preset','reason','route','split'].forEach(id=>$(id).value='');$('scope').value='pipeline';$('sort').value='harm';applyFilters();}
function exportAnnotations(){const payload={schema_version:1,purpose:'Q0_Q4_A_posthoc_human_error_attribution',exported_at:new Date().toISOString(),build_output:BUILD.output||null,annotations};const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`qwen_track_text_annotations_${new Date().toISOString().slice(0,10)}.json`;a.click();URL.revokeObjectURL(url);$('importStatus').textContent=`已导出 ${Object.keys(annotations).length} 条标注`;}
async function importAnnotations(file){try{const payload=JSON.parse(await file.text());if(!payload||typeof payload.annotations!=='object'||Array.isArray(payload.annotations))throw new Error('缺少 annotations 对象');annotations={...annotations,...payload.annotations};saveAnnotations();$('importStatus').textContent=`已合并导入 ${Object.keys(payload.annotations).length} 条标注`;applyFilters(false);}catch(error){$('importStatus').textContent=`导入失败：${error.message}`;}finally{$('importFile').value='';}}
$('tbody').addEventListener('click',event=>{const button=event.target.closest('[data-open]');if(button)openDetail(button.dataset.open);});['scope','preset','reason','route','split','sort','pageSize'].forEach(id=>$(id).onchange=()=>applyFilters());let timer;$('search').oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>applyFilters(),140)};$('reset').onclick=reset;$('export').onclick=exportAnnotations;$('import').onclick=()=>$('importFile').click();$('importFile').onchange=event=>{if(event.target.files[0])importAnnotations(event.target.files[0])};$('prev').onclick=$('prevBottom').onclick=()=>move(-1);$('next').onclick=$('nextBottom').onclick=()=>move(1);$('closeDialog').onclick=()=>$('detailDialog').close();$('detailDialog').addEventListener('click',event=>{if(event.target===$('detailDialog'))$('detailDialog').close()});renderOverview();renderMetrics();fillOptions();applyFilters();
</script>
</body>
</html>
'''


def json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def main() -> None:
    rows, summary, verified = build_rows()
    protected = {
        relative_path: {
            "expected_sha256": expected,
            "actual_sha256": sha256_file(ROOT / relative_path),
            "unchanged": sha256_file(ROOT / relative_path) == expected,
        }
        for relative_path, expected in PROTECTED_FILES.items()
    }
    build: dict[str, Any] = {
        "schema_version": 1,
        "status": "COMPLETE_A_POSTHOC_DIAGNOSTIC_VIEWER",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "Q0_Q4_track_text_qwen_pipeline_failure_review_only",
        "evidence_scope": "A_POSTHOC_DIAGNOSTIC_NOT_B_GENERALIZATION",
        "rows_embedded": len(rows),
        "summary": summary,
        "candidate_names": CANDIDATE_NAMES,
        "git": git_state(),
        "protected_files": protected,
        "source_artifacts": {
            name: {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for name, path in SOURCE_FILES.items()
        },
        "verification": {
            "source_hashes_match_seals": True,
            "row_contract": "1838_unique_strictly_ordered",
            "q3_metrics_match_sealed_evaluation": True,
            "sealed_artifacts_modified": False,
            "dataset_a_oracle_online_usable": False,
            "campaign_status": verified["total"]["status"],
        },
    }
    html = (
        HTML_TEMPLATE.replace("__ROWS__", json_for_script(rows))
        .replace("__BUILD__", json_for_script(build))
        .replace("__CANDIDATE_NAMES__", json_for_script(CANDIDATE_NAMES))
    )
    atomic_write(OUTPUT_HTML, html)
    build["output"] = {
        "path": str(OUTPUT_HTML),
        "sha256": sha256_file(OUTPUT_HTML),
        "bytes": OUTPUT_HTML.stat().st_size,
    }
    atomic_write(OUTPUT_RECEIPT, json.dumps(build, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {"output": build["output"], "summary": summary, "receipt": str(OUTPUT_RECEIPT)},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
