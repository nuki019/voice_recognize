#!/usr/bin/env python3
"""Build a self-contained, post-hoc human review UI for frozen XH-202615 outputs."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_HTML = ROOT / "model_error_review.html"
OUTPUT_ROOT = ROOT / "outputs" / "model_error_review"
OUTPUT_RECEIPT = OUTPUT_ROOT / "BUILD_RECEIPT.json"


MODELS = [
    {"id": "v41g", "name": "V41g 外部线性声学头", "group": "线性 presence 门+FireRed", "evidence": "A No-Go"},
    {"id": "v41f", "name": "V41f 唤醒词选轨救援", "group": "内容选轨+声学门", "evidence": "A No-Go"},
    {"id": "v41d", "name": "V41d V38b 冻结救援", "group": "双骨干+Qwen 门", "evidence": "A No-Go"},
    {"id": "v41c", "name": "V41c 双轨 tracker", "group": "双轨声学追踪", "evidence": "A No-Go"},
    {"id": "v5", "name": "V5 正式基线", "group": "基线", "evidence": "正式默认"},
    {"id": "firered_raw", "name": "FireRed 原音频（无门）", "group": "ASR", "evidence": "A 后验诊断"},
    {"id": "firered_sep", "name": "FireRed MossFormer2 分离轨", "group": "分离+ASR", "evidence": "A 后验诊断"},
    {"id": "v27a", "name": "V27a FireRed guarded", "group": "ASR+旧硬门", "evidence": "No-Go"},
    {"id": "v28s", "name": "V28s presence rescue", "group": "声学门+ASR", "evidence": "No-Go"},
    {"id": "qwen36", "name": "V36 Qwen3.5-2B 候选选择", "group": "LLM 选优", "evidence": "No-Go"},
    {"id": "v37f", "name": "V37f Qwen/FireRed rescue", "group": "LLM+救援", "evidence": "No-Go"},
    {"id": "v39_prompt", "name": "V39 prompt-best", "group": "LLM 语义门", "evidence": "A 调参，不可提交"},
    {"id": "v39_full_fit", "name": "V39 full-A fit", "group": "隐藏向量线性头", "evidence": "同集拟合，不可提交"},
]


SOURCE_PATHS = {
    "base_rows": ROOT / "outputs" / "v27a_firered_evaluation" / "v27a_firered_vs_v5_rows.csv",
    "v5_audit": ROOT / "outputs" / "audit_rows_v5_post_block.csv",
    "p0l_rows": Path("D:/XH-202615_V30_p0b_waketrack/separated_asr_p0l_v1/p0l_a_evaluation_rows.csv"),
    "p0l_audio": ROOT / "outputs" / "v30_p0l_separation_listening_review" / "listening_manifest.json",
    "v28s_rows": ROOT / "outputs" / "v28s_rescue_guarded_successor_shadow" / "a_evaluation_rows.csv",
    "v28s_trace": ROOT / "outputs" / "v28s_rescue_guarded_successor_shadow" / "predictions.jsonl",
    "qwen36": ROOT / "outputs" / "v36_qwen_smart_home_selector" / "predictions.jsonl",
    "v37f": ROOT / "outputs" / "v37f_v5_qwen_firered_rescue_shadow" / "predictions.jsonl",
    "v39_prompt": ROOT / "outputs" / "v39_qwen_semantic_gate_a_tuned" / "predictions_best_quality.jsonl",
    "v39_full_fit": ROOT
    / "outputs"
    / "v39_qwen_semantic_gate_a_tuned"
    / "probe_predictions_full_A_fit_and_eval_best_quality.jsonl",
    "v41c": Path("D:/XH-202615_V41c_frozen_tracker_A_shadow/testA_predictions_v41c_sealed.jsonl"),
    "v41c_trace": Path("D:/XH-202615_V41c_frozen_tracker_A_shadow/testA_decision_trace_v41c_sealed.jsonl"),
    "v41c_eval": Path("D:/XH-202615_V41c_frozen_tracker_A_shadow/V41C_A_EVALUATION_RECEIPT.json"),
    "v41d": Path("D:/XH-202615_V41d_v38b_frozen_rescue_A_shadow/testA_predictions_v41d_sealed.jsonl"),
    "v41d_trace": Path("D:/XH-202615_V41d_v38b_frozen_rescue_A_shadow/testA_decision_trace_v41d_sealed.jsonl"),
    "v41d_eval": Path("D:/XH-202615_V41d_v38b_frozen_rescue_A_shadow/V41D_A_EVALUATION_RECEIPT.json"),
    "v41f": Path("D:/XH-202615_V41f_content_selected_rescue_A_shadow/testA_predictions_v41f_sealed.jsonl"),
    "v41f_trace": Path("D:/XH-202615_V41f_content_selected_rescue_A_shadow/testA_decision_trace_v41f_sealed.jsonl"),
    "v41f_eval": Path("D:/XH-202615_V41f_content_selected_rescue_A_shadow/V41F_A_EVALUATION_RECEIPT.json"),
    "v41g": Path("D:/XH-202615_V41g_A_shadow/testA_predictions_v41g_sealed.jsonl"),
    "v41g_trace": Path("D:/XH-202615_V41g_A_shadow/testA_decision_trace_v41g_sealed.jsonl"),
    "v41g_a_eval": Path("D:/XH-202615_V41g_A_shadow/V41G_A_EVALUATION_RECEIPT.json"),
    "v41g_external_eval": Path(
        "D:/XH-202615_V41g_external_linear_acoustic_head/fresh_test/V41G_FRESH_TEST_EVALUATION_RECEIPT.json"
    ),
    "dataset_pos": ROOT / "datasetA" / "pos.jsonl",
    "dataset_neg": ROOT / "datasetA" / "neg_new.jsonl",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def index_jsonl(path: Path, value: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
    return {str(row["row_id"]): value(row) for row in read_jsonl(path)}


def clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


PUNCTUATION = re.compile(r"[\s\u3000，。！？；：、,.!?;:'\"“”‘’（）()\[\]【】《》<>…—·]+")


def normalized_chars(text: str) -> list[str]:
    return list(PUNCTUATION.sub("", clean_text(text).lower()))


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row_index, ref_char in enumerate(reference, start=1):
        current = [row_index]
        for column_index, hyp_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (ref_char != hyp_char),
                )
            )
        previous = current
    return previous[-1]


def text_error(split: str, reference: str, hypothesis: str) -> int:
    if split == "neg":
        return 0 if not clean_text(hypothesis) else max(1, len(normalized_chars(hypothesis)))
    return edit_distance(normalized_chars(reference), normalized_chars(hypothesis))


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, newline="") as handle:
        handle.write(content)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()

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


def load_dataset_metadata() -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for split, path in (("pos", SOURCE_PATHS["dataset_pos"]), ("neg", SOURCE_PATHS["dataset_neg"])):
        for row in read_jsonl(path):
            result[(split, str(row["id"]))] = row
    return result


def build_cases() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    missing = [str(path) for path in SOURCE_PATHS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required sources:\n" + "\n".join(missing))

    dataset = load_dataset_metadata()
    base_rows = read_csv(SOURCE_PATHS["base_rows"])
    if len(base_rows) != 1838:
        raise RuntimeError(f"Expected 1838 base rows, found {len(base_rows)}")

    v5_audit: dict[tuple[str, str], dict[str, str]] = {}
    for row in read_csv(SOURCE_PATHS["v5_audit"]):
        match = re.search(r"cmd_(\d+)\.wav$", row["id"].replace("\\", "/"))
        if match:
            v5_audit[(row["split"], match.group(1))] = row

    p0l = {row["row_id"]: row for row in read_csv(SOURCE_PATHS["p0l_rows"])}
    p0l_audio = {row["row_id"]: row for row in json.loads(SOURCE_PATHS["p0l_audio"].read_text(encoding="utf-8"))}
    v28_rows = {row["row_id"]: row for row in read_csv(SOURCE_PATHS["v28s_rows"])}
    v28_trace = index_jsonl(SOURCE_PATHS["v28s_trace"], lambda row: row)
    qwen36 = index_jsonl(SOURCE_PATHS["qwen36"], lambda row: clean_text(row.get("qwen3_5_2b_smart_home_selector_text")))
    v37f = index_jsonl(SOURCE_PATHS["v37f"], lambda row: row)
    v39_prompt = index_jsonl(SOURCE_PATHS["v39_prompt"], lambda row: clean_text(row.get("selected_text")))
    v39_full = index_jsonl(SOURCE_PATHS["v39_full_fit"], lambda row: clean_text(row.get("selected_text")))
    v41c = index_jsonl(SOURCE_PATHS["v41c"], lambda row: clean_text(row.get("content")))
    v41c_trace = index_jsonl(SOURCE_PATHS["v41c_trace"], lambda row: row)
    v41d = index_jsonl(SOURCE_PATHS["v41d"], lambda row: clean_text(row.get("content")))
    v41d_trace = index_jsonl(SOURCE_PATHS["v41d_trace"], lambda row: row)
    v41f = index_jsonl(SOURCE_PATHS["v41f"], lambda row: clean_text(row.get("content")))
    v41f_trace = index_jsonl(SOURCE_PATHS["v41f_trace"], lambda row: row)
    v41g = index_jsonl(SOURCE_PATHS["v41g"], lambda row: clean_text(row.get("content")))
    v41g_trace = index_jsonl(SOURCE_PATHS["v41g_trace"], lambda row: row)

    model_ids = [model["id"] for model in MODELS]
    cases: list[dict[str, Any]] = []
    for base in base_rows:
        row_id = base["row_id"]
        split = base["split"]
        original_id = str(base["original_id"])
        meta = dataset[(split, original_id)]
        reference = clean_text(base.get("reference_text"))
        p0l_row = p0l[row_id]
        v28_row = v28_rows[row_id]
        v37_row = v37f[row_id]
        texts = {
            "v5": clean_text(base.get("v5_text")),
            "firered_raw": clean_text(base.get("firered_raw_text")),
            "v27a": clean_text(base.get("firered_final_text")),
            "firered_sep": clean_text(p0l_row.get("separated_text")),
            "v28s": clean_text(v28_row.get("candidate_text")),
            "qwen36": qwen36[row_id],
            "v37f": clean_text(v37_row.get("selected_text")),
            "v39_prompt": v39_prompt[row_id],
            "v39_full_fit": v39_full[row_id],
            "v41c": v41c[row_id],
            "v41d": v41d[row_id],
            "v41f": v41f[row_id],
            "v41g": v41g[row_id],
        }
        errors = {model_id: text_error(split, reference, texts[model_id]) for model_id in model_ids}
        reference_chars = len(normalized_chars(reference))
        audio = {
            "wake": f"datasetA/{meta['唤醒音频']}",
            "command": f"datasetA/{meta['识别音频']}",
        }
        p0l_audio_row = p0l_audio.get(row_id)
        if p0l_audio_row:
            audio.update(
                {
                    "p0l_wake": p0l_audio_row.get("wake_audio"),
                    "p0l_original": p0l_audio_row.get("original_audio"),
                    "selected_track": p0l_audio_row.get("selected_audio"),
                    "other_track": p0l_audio_row.get("other_audio"),
                }
            )

        v5_diag = v5_audit.get((split, original_id), {})
        diagnostics: dict[str, Any] = {
            "v5": {
                "reason": v5_diag.get("reason"),
                "speaker_score": v5_diag.get("speaker_score"),
                "segment_mean_score": v5_diag.get("segment_mean_score"),
                "post_asr_blocked": v5_diag.get("post_asr_blocked"),
                "raw_asr_text": v5_diag.get("raw_asr_text"),
            },
            "firered_sep": {
                "agreement_chunks": p0l_row.get("agreement_chunks"),
                "guard_reason": p0l_row.get("guard_reason"),
                "domain_score": p0l_row.get("domain_score"),
                "selected_tracks": p0l_audio_row.get("selected_tracks") if p0l_audio_row else None,
                "listening_category": p0l_audio_row.get("category") if p0l_audio_row else None,
            },
            "v28s": {
                "gate": v28_trace[row_id].get("gate"),
                "raw_max": v28_trace[row_id].get("raw_max"),
                "top2_mean": v28_trace[row_id].get("top2_mean"),
                "guard_reasons": v28_trace[row_id].get("guard_reasons"),
            },
            "v37f": {
                "branch": v37_row.get("branch"),
                "qwen_log_odds": v37_row.get("qwen_log_odds"),
                "rescue_gate": v37_row.get("rescue_gate"),
                "guard_reasons": v37_row.get("guard_reasons"),
            },
            "v41d": {
                key: v41d_trace[row_id].get(key)
                for key in ("output_source", "qwen_log_odds", "campp_raw_max", "campp_asnorm_max", "eres_raw_max")
            },
            "v41c": {
                key: v41c_trace[row_id].get(key)
                for key in ("output_source", "presence_accepted", "presence_probability", "guard_reasons")
            },
            "v41f": {
                key: v41f_trace[row_id].get(key)
                for key in (
                    "output_source",
                    "presence_accepted",
                    "longest_consecutive_windows",
                    "selected_wake_track",
                    "guard_reasons",
                )
            },
            "v41g": {
                key: v41g_trace[row_id].get(key)
                for key in (
                    "output_source",
                    "presence_accepted",
                    "presence_probability",
                    "threshold",
                    "operating_point",
                    "guard_reasons",
                )
            },
        }

        tags: set[str] = set()
        unique_outputs = {text for text in texts.values() if text}
        if len(unique_outputs) >= 3:
            tags.add("多模型分歧")
        if p0l_audio_row:
            tags.add("有分离轨可试听")
        if split == "pos":
            v5_error = errors["v5"]
            raw_error = errors["firered_raw"]
            sep_error = errors["firered_sep"]
            if not texts["v5"] and raw_error < v5_error:
                tags.add("V5误拒/FireRed可救")
            if texts["firered_sep"] and sep_error < raw_error:
                tags.add("分离轨改善")
            if texts["firered_sep"] and sep_error > raw_error:
                tags.add("分离轨恶化")
            best_base = min(v5_error, raw_error)
            if errors["qwen36"] < best_base:
                tags.add("Qwen改善")
            if errors["qwen36"] > best_base:
                tags.add("Qwen伤害")
            if errors["v41c"] < v5_error:
                tags.add("V41c救援")
            if errors["v41c"] > v5_error:
                tags.add("V41c伤害")
            if errors["v41d"] < v5_error:
                tags.add("V41d救援")
            if errors["v41d"] > v5_error:
                tags.add("V41d伤害")
            if errors["v41f"] < v5_error:
                tags.add("V41f救援")
            if errors["v41f"] > v5_error:
                tags.add("V41f伤害")
            if errors["v41g"] < v5_error:
                tags.add("V41g救援")
            if errors["v41g"] > v5_error:
                tags.add("V41g伤害")
            if diagnostics["v41g"].get("presence_accepted") and errors["v41g"] < v5_error:
                tags.add("V41g门内成功救援")
            if diagnostics["v41g"].get("presence_accepted") and errors["v41g"] > v5_error:
                tags.add("V41g门内伤害")
            if texts["v41g"] != texts["v41f"]:
                tags.add("V41g/V41f分歧")
            if len({texts["v41c"], texts["v41d"], texts["v41f"], texts["v41g"]}) >= 2:
                tags.add("V41三方案分歧")
            key_errors = [errors[key] for key in ("v5", "firered_raw", "firered_sep", "qwen36", "v41f", "v41g")]
            if all(value > 0 for value in key_errors):
                tags.add("多模型共同失败")
        else:
            tags.add("目标缺席负样本")
            false_accept_models = [model_id for model_id, text in texts.items() if text]
            if false_accept_models:
                tags.add("存在误放")
            if texts["firered_raw"] and not texts["v5"]:
                tags.add("FireRed无门误放")
            if texts["v41c"]:
                tags.add("V41c误放")
            if texts["v41d"]:
                tags.add("V41d误放")
            if texts["v41f"]:
                tags.add("V41f误放")
            if texts["v41g"]:
                tags.add("V41g误放")
            if texts["v41g"] and not texts["v5"]:
                tags.add("V41g新增误放")
            if not texts["v41g"] and texts["v5"]:
                tags.add("V41g纠正V5误放")
            if texts["v41g"] != texts["v41f"]:
                tags.add("V41g/V41f分歧")
            if any(texts[key] and not texts["v5"] for key in ("v41c", "v41d", "v41f", "v41g")):
                tags.add("V41新增误放")
            if any(not texts[key] and texts["v5"] for key in ("v41c", "v41d", "v41f", "v41g")):
                tags.add("V41纠正V5误放")

        key_ids = ("v5", "firered_raw", "firered_sep", "qwen36", "v41c", "v41f", "v41g")
        error_spread = max(errors[key] for key in key_ids) - min(errors[key] for key in key_ids)
        priority = error_spread
        tag_weights = {
            "有分离轨可试听": 18,
            "多模型分歧": 10,
            "V5误拒/FireRed可救": 24,
            "分离轨改善": 18,
            "分离轨恶化": 18,
            "Qwen改善": 14,
            "Qwen伤害": 16,
            "V41c误放": 24,
            "V41c伤害": 18,
            "V41d误放": 24,
            "V41d救援": 16,
            "V41d伤害": 18,
            "V41f误放": 26,
            "V41f救援": 16,
            "V41f伤害": 22,
            "V41g误放": 30,
            "V41g新增误放": 34,
            "V41g纠正V5误放": 20,
            "V41g救援": 18,
            "V41g伤害": 24,
            "V41g门内成功救援": 22,
            "V41g门内伤害": 28,
            "V41g/V41f分歧": 18,
            "V41三方案分歧": 18,
            "V41新增误放": 30,
            "V41纠正V5误放": 20,
            "多模型共同失败": 16,
            "存在误放": 18,
        }
        priority += sum(tag_weights.get(tag, 0) for tag in tags)
        if split == "neg":
            priority += sum(1 for text in texts.values() if text) * 3

        cases.append(
            {
                "row_id": row_id,
                "original_id": original_id,
                "split": split,
                "reference": reference,
                "wake_text": clean_text(meta.get("唤醒文本")),
                "audio": audio,
                "texts": texts,
                "errors": errors,
                "reference_chars": reference_chars,
                "diagnostics": diagnostics,
                "auto_tags": sorted(tags),
                "priority": priority,
                "error_spread": error_spread,
                "attribution_bucket": None,
                "attribution_order": None,
            }
        )

    # Freeze a deterministic, disjoint 50-row post-hoc attribution queue.
    # This queue is diagnostic only and must never become an online rule or Dataset A tuning set.
    new_false_accepts = sorted(
        (
            row
            for row in cases
            if row["split"] == "neg" and row["texts"]["v41g"] and not row["texts"]["v5"]
        ),
        key=lambda row: (
            -float(row["diagnostics"]["v41g"].get("presence_probability") or -1.0),
            row["row_id"],
        ),
    )[:25]
    gated_harms = sorted(
        (
            row
            for row in cases
            if row["split"] == "pos"
            and row["diagnostics"]["v41g"].get("presence_accepted")
            and row["errors"]["v41g"] > row["errors"]["v5"]
        ),
        key=lambda row: (
            -(row["errors"]["v41g"] - row["errors"]["v5"]),
            -float(row["diagnostics"]["v41g"].get("presence_probability") or -1.0),
            row["row_id"],
        ),
    )[:15]
    gated_rescues = sorted(
        (
            row
            for row in cases
            if row["split"] == "pos"
            and row["diagnostics"]["v41g"].get("presence_accepted")
            and row["errors"]["v41g"] < row["errors"]["v5"]
        ),
        key=lambda row: (
            -(row["errors"]["v5"] - row["errors"]["v41g"]),
            -float(row["diagnostics"]["v41g"].get("presence_probability") or -1.0),
            row["row_id"],
        ),
    )[:10]
    attribution_groups = (
        ("V41g新增误放", new_false_accepts),
        ("V41g门内伤害", gated_harms),
        ("V41g门内成功救援", gated_rescues),
    )
    attribution_order = 0
    for bucket, rows in attribution_groups:
        for row in rows:
            attribution_order += 1
            row["attribution_bucket"] = bucket
            row["attribution_order"] = attribution_order

    cases.sort(key=lambda row: (-int(row["priority"]), row["row_id"]))
    for rank, row in enumerate(cases, start=1):
        row["priority_rank"] = rank

    audio_exists = {"wake": 0, "command": 0, "selected_track": 0, "other_track": 0}
    for row in cases:
        for key in audio_exists:
            relative = row["audio"].get(key)
            if relative and (ROOT / relative).is_file():
                audio_exists[key] += 1

    v41c_receipt = json.loads(SOURCE_PATHS["v41c_eval"].read_text(encoding="utf-8"))
    v41d_receipt = json.loads(SOURCE_PATHS["v41d_eval"].read_text(encoding="utf-8"))
    v41f_receipt = json.loads(SOURCE_PATHS["v41f_eval"].read_text(encoding="utf-8"))
    v41g_a_receipt = json.loads(SOURCE_PATHS["v41g_a_eval"].read_text(encoding="utf-8"))
    v41g_external_receipt = json.loads(SOURCE_PATHS["v41g_external_eval"].read_text(encoding="utf-8"))
    v41g_external_primary = v41g_external_receipt["operating_point_results"][
        v41g_external_receipt["primary_operating_point"]
    ]["metrics"]
    summary = {
        "rows": len(cases),
        "positive_rows": sum(row["split"] == "pos" for row in cases),
        "negative_rows": sum(row["split"] == "neg" for row in cases),
        "model_count": len(MODELS),
        "p0l_audio_rows": len(p0l_audio),
        "audio_exists": audio_exists,
        "tag_counts": {
            tag: sum(tag in row["auto_tags"] for row in cases)
            for tag in sorted({tag for row in cases for tag in row["auto_tags"]})
        },
        "attribution_queue": {
            "rows": attribution_order,
            "buckets": {bucket: len(rows) for bucket, rows in attribution_groups},
            "selection": {
                "V41g新增误放": "V41g non-empty and V5 empty; descending V41g presence probability",
                "V41g门内伤害": "positive, gate accepted, V41g error > V5; descending excess errors",
                "V41g门内成功救援": "positive, gate accepted, V41g error < V5; descending reduced errors",
            },
        },
        "v41": {
            "v41c": {"status": v41c_receipt["status"], **v41c_receipt["metrics"]["v41c"]},
            "v41d": {"status": v41d_receipt["status"], **v41d_receipt["metrics"]["v41d"]},
            "v41f": {"status": v41f_receipt["status"], **v41f_receipt["metrics"]["v41f"]},
            "v41g_a": {"status": v41g_a_receipt["status"], **v41g_a_receipt["metrics"]["v41g"]},
            "v41g_external": {
                "status": v41g_external_receipt["status"],
                "target_recall": v41g_external_primary["target_recall"],
                "fpr": v41g_external_primary["fpr"],
                "fpr_cp_upper_95_one_sided": v41g_external_primary["fpr_cp_upper_95_one_sided"],
                "identity_precision": v41g_external_receipt["identity"]["selected_target_identity_precision"],
            },
        },
    }
    return cases, summary


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>XH-202615 模型问题人工评估</title>
  <style>
    :root { color-scheme:light; --bg:light-dark(#f4f6f8,#101214); --panel:light-dark(#ffffff,#181b1f); --panel2:light-dark(#f7f9fb,#20242a); --text:light-dark(#17202a,#edf1f5); --muted:light-dark(#627080,#a7b0bb); --line:light-dark(#dce2e8,#323840); --accent:light-dark(#1769aa,#68b7ff); --good:light-dark(#147d4f,#69d59c); --warn:light-dark(#a35c00,#ffba66); --bad:light-dark(#b42318,#ff837a); --shadow:0 10px 28px light-dark(#1b29370f,#00000045); }
    * { box-sizing:border-box; }
    body { margin:0; color:var(--text); background:var(--bg); font:14px/1.5 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }
    button,input,select,textarea { font:inherit; color:inherit; }
    button,select,input,textarea { border:1px solid var(--line); background:var(--panel); border-radius:8px; }
    button { cursor:pointer; padding:8px 12px; }
    button:hover { border-color:var(--accent); }
    input,select,textarea { padding:8px 10px; }
    textarea { resize:vertical; min-height:72px; width:100%; }
    audio { width:100%; min-width:0; }
    .shell { width:min(1480px,100%); margin:auto; padding:18px; }
    .top { display:flex; align-items:flex-start; justify-content:space-between; gap:16px; margin-bottom:12px; }
    h1 { margin:0; font-size:24px; font-weight:700; }
    h2 { margin:0 0 12px; font-size:17px; }
    .sub,.muted { color:var(--muted); }
    .policy { padding:10px 12px; margin:12px 0; border-left:4px solid var(--warn); background:var(--panel2); }
    .v41-snapshot { margin:12px 0; padding:12px; background:var(--panel); border:1px solid var(--line); border-radius:12px; box-shadow:var(--shadow); }
    .metric-grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; }
    .metric-card { min-width:0; padding:10px; background:var(--panel2); border-radius:9px; }
    .metric-card strong { display:block; margin-bottom:4px; }
    .metric-line { display:flex; justify-content:space-between; gap:8px; font-variant-numeric:tabular-nums; }
    .toolbar { display:grid; grid-template-columns:repeat(5,minmax(140px,1fr)); gap:10px; align-items:end; padding:12px; background:var(--panel); border:1px solid var(--line); border-radius:12px; box-shadow:var(--shadow); }
    .field { display:grid; gap:5px; min-width:0; }
    .field > span { color:var(--muted); font-size:12px; }
    .toolbar-actions { display:flex; flex-wrap:wrap; gap:8px; grid-column:1/-1; }
    .primary { color:light-dark(#fff,#07131d); background:var(--accent); border-color:transparent; }
    .legend { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:12px 0; padding:10px 12px; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
    .legend-scale { width:min(360px,100%); height:16px; border:1px solid var(--line); border-radius:99px; background:linear-gradient(90deg,#e4f7eb 0%,#fff4cc 50%,#fde4e1 100%); }
    .legend-labels { display:flex; justify-content:space-between; width:min(360px,100%); color:var(--muted); font-size:12px; }
    .performance-hint { flex:1 1 360px; padding-left:4px; font-size:13px; }
    .progress { height:6px; overflow:hidden; margin:12px 0; background:var(--line); border-radius:99px; }
    .progress > div { height:100%; background:var(--accent); transition:width .2s; }
    .case-nav { display:flex; align-items:center; justify-content:space-between; gap:10px; margin:12px 0; }
    .nav-group { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
    .counter { font-variant-numeric:tabular-nums; font-weight:650; }
    .case-meta { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
    .badge { display:inline-flex; align-items:center; padding:3px 8px; border-radius:999px; background:var(--panel2); border:1px solid var(--line); font-size:12px; }
    .badge.good { color:var(--good); border-color:color-mix(in srgb,var(--good) 45%,var(--line)); }
    .badge.warn { color:var(--warn); border-color:color-mix(in srgb,var(--warn) 45%,var(--line)); }
    .badge.bad { color:var(--bad); border-color:color-mix(in srgb,var(--bad) 45%,var(--line)); }
    .panel { margin:12px 0; padding:14px; background:var(--panel); border:1px solid var(--line); border-radius:12px; box-shadow:var(--shadow); }
    .audio-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }
    .audio-box { min-width:0; padding:10px; background:var(--panel2); border-radius:9px; }
    .audio-box strong { display:block; margin-bottom:6px; }
    .audio-box.unavailable { opacity:.55; }
    .truth { display:grid; grid-template-columns:minmax(160px,.7fr) minmax(0,2.3fr); gap:14px; }
    .truth-text { padding:10px; background:var(--panel2); border-radius:9px; font-size:16px; min-height:48px; }
    .auto-tags { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
    .model-toolbar { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:10px; }
    .model-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
    .model-card { min-width:0; padding:12px; border:1px solid color-mix(in srgb,var(--line) 75%,transparent); border-radius:10px; background:var(--heat-bg,var(--panel2)); transition:background-color .15s,border-color .15s; }
    .model-card.hidden-model { display:none; }
    .model-head { display:flex; align-items:flex-start; justify-content:space-between; gap:10px; }
    .model-name { font-weight:700; }
    .model-evidence { color:var(--muted); font-size:12px; }
    .model-output { margin:10px 0; padding:10px; min-height:48px; white-space:pre-wrap; overflow-wrap:anywhere; border-radius:8px; background:light-dark(#ffffffb8,#101214bf); }
    .empty { color:var(--muted); font-style:italic; }
    .state { flex:none; }
    .state.correct { color:var(--good); }
    .state.error { color:var(--warn); }
    .state.reject,.state.false_accept { color:var(--bad); }
    .model-review { display:grid; grid-template-columns:minmax(150px,.8fr) minmax(0,1.4fr); gap:8px; }
    details { margin-top:8px; }
    details pre { margin:6px 0 0; padding:8px; white-space:pre-wrap; overflow-wrap:anywhere; color:var(--muted); background:var(--panel); border-radius:7px; }
    .annotation-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
    .wide { grid-column:1/-1; }
    .checks { display:flex; flex-wrap:wrap; gap:8px 14px; padding:10px; background:var(--panel2); border-radius:9px; }
    .checks label { display:inline-flex; align-items:center; gap:6px; }
    .checks input { margin:0; padding:0; }
    .done-row { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-top:12px; }
    .done-label { display:inline-flex; align-items:center; gap:7px; font-weight:650; }
    .blind .truth-sensitive { filter:blur(7px); user-select:none; pointer-events:none; }
    .blind .truth-sensitive.model-name { filter:none; }
    .blind .truth-sensitive.model-name .real-name { display:none; }
    .blind .truth-sensitive.model-name .blind-name { display:inline; }
    .blind-name { display:none; }
    .blind .model-card .state,.blind .model-card details { display:none; }
    .blind .model-card { background:var(--panel2) !important; border-color:var(--line) !important; }
    .blind .legend.truth-sensitive { filter:none; user-select:auto; pointer-events:auto; }
    .blind .legend-scale,.blind .legend-labels { visibility:hidden; }
    .footer-note { margin:12px 0; color:var(--muted); }
    @media (max-width:1180px) { .toolbar { grid-template-columns:repeat(3,minmax(0,1fr)); } .metric-grid { grid-template-columns:repeat(3,minmax(0,1fr)); } }
    @media (max-width:1050px) { .audio-grid,.metric-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    @media (max-width:760px) { .shell { padding:10px; } .top,.case-nav { align-items:stretch; flex-direction:column; } .toolbar { grid-template-columns:1fr; } .toolbar-actions { grid-column:auto; } .audio-grid,.metric-grid,.model-grid,.truth,.annotation-grid,.model-review { grid-template-columns:1fr; } .wide { grid-column:auto; } }
  </style>
</head>
<body>
<div class="shell" id="app">
  <div class="top">
    <div><h1>V41g 模型问题人工归因台</h1><div class="sub">固定 50 条归因队列 · 1838 条 Dataset A · 13 个冻结输出 · 本地自动保存</div></div>
    <div class="case-meta"><span class="badge" id="reviewedCount"></span><span class="badge" id="queueCount"></span></div>
  </div>
  <div class="policy">仅用于 A 后验归因和制定下一轮外部协议；不得把人工结论、参考文本或本页筛选结果写回在线推理规则、阈值或提交词典。V39 prompt/full-A fit 为不可提交诊断项。</div>
  <section class="v41-snapshot">
    <h2>V41 冻结证据快照</h2>
    <div class="metric-grid" id="v41Metrics"></div>
    <div class="muted" style="margin-top:8px">V41c/d/f/g 的 A 指标均为后验诊断；V41g 外部指标单列展示。V41g 在 A 上虽降低 CER，但 RR 大幅下降，结论为 No-Go。当前正式默认仍是 V5。</div>
  </section>
  <div class="toolbar">
    <label class="field"><span>评估范围</span><select id="scope"><option value="v41g_attribution50">V41g 人工归因固定 50 条</option><option value="v41g_false_accept">V41g 新增误放</option><option value="v41g_harmed">V41g 门内伤害</option><option value="v41g_helped">V41g 门内成功救援</option><option value="v41g_v41f_disagree">V41g / V41f 分歧</option><option value="v41_focus">V41 重点问题 Top 100</option><option value="v41f_helped">V41f 相对 V5 改善</option><option value="v41f_harmed">V41f 相对 V5 伤害</option><option value="v41_false_accept">V41 全方案新增误放</option><option value="priority100">全模型问题 Top 100</option><option value="p0l">有分离轨可试听</option><option value="pos">全部正样本</option><option value="neg">全部负样本</option><option value="all">全部 1838 条</option></select></label>
    <label class="field"><span>自动问题类型</span><select id="tagFilter"><option value="">全部问题</option></select></label>
    <label class="field"><span>聚焦模型</span><select id="modelFilter"><option value="">所有模型</option></select></label>
    <label class="field"><span>排序</span><select id="sort"><option value="attribution">归因队列顺序</option><option value="priority">问题优先</option><option value="row">Row ID</option><option value="spread">模型分歧</option></select></label>
    <label class="field"><span>搜索 ID / 文本</span><input id="search" placeholder="例如 row_00001345"></label>
    <div class="toolbar-actions">
      <button id="toggleBlind">隐藏真值与模型名</button>
      <button id="nextUnreviewed">下一条未完成</button>
      <button id="exportJson">导出标注 JSON</button>
      <button id="importButton">导入标注</button><input id="importFile" type="file" accept="application/json" hidden>
      <button id="clearCase">清空本条标注</button>
    </div>
  </div>
  <div class="legend truth-sensitive">
    <div><strong>模型卡片色阶</strong><div class="muted">正样本按本条归一化字符错误率；负样本按是否正确拒识</div></div>
    <div><div class="legend-scale"></div><div class="legend-labels"><span>浅绿 · 更优</span><span>浅黄 · 中间</span><span>浅红 · 更差</span></div></div>
    <div class="performance-hint" id="performanceHint"></div>
  </div>
  <div class="progress"><div id="progressBar"></div></div>
  <div class="case-nav">
    <div class="nav-group"><button id="prev">← 上一条</button><button id="next" class="primary">下一条 →</button><span class="counter" id="counter"></span></div>
    <div class="case-meta" id="caseMeta"></div>
  </div>
  <section class="panel">
    <h2>试听</h2>
    <div class="audio-grid" id="audioGrid"></div>
    <div class="muted" style="margin-top:8px">快捷键：1 原始命令，2 选中分离轨，3 另一轨，0 停止；←/→ 切换样本；R 隐藏/揭示；M 标记完成。</div>
  </section>
  <section class="panel" id="truthPanel">
    <h2>真值与自动诊断</h2>
    <div class="truth">
      <div><div class="muted">类别 / 唤醒词</div><div class="truth-text truth-sensitive" id="truthClass"></div></div>
      <div><div class="muted">参考文本</div><div class="truth-text truth-sensitive" id="reference"></div></div>
    </div>
    <div class="auto-tags truth-sensitive" id="autoTags"></div>
  </section>
  <section class="panel">
    <div class="model-toolbar"><h2>各模型输出</h2><label><input type="checkbox" id="onlyProblems"> 只显示本条有问题的模型</label></div>
    <div class="model-grid" id="modelGrid"></div>
  </section>
  <section class="panel">
    <h2>人工场景与问题标注</h2>
    <div class="annotation-grid">
      <label class="field"><span>整段可听到的说话人数</span><select data-case-field="speaker_count"><option value="">未判断</option><option>1</option><option>2</option><option>3</option><option>4+</option><option>无法判断</option></select></label>
      <label class="field"><span>最大同时说话人数</span><select data-case-field="simultaneous_count"><option value="">未判断</option><option>1</option><option>2</option><option>3+</option><option>无法判断</option></select></label>
      <label class="field"><span>命令中目标人是否出现</span><select data-case-field="target_presence"><option value="">未判断</option><option>出现</option><option>未出现</option><option>部分出现</option><option>无法判断</option></select></label>
      <label class="field"><span>唤醒音频纯度</span><select data-case-field="wake_purity"><option value="">未判断</option><option>单一目标人</option><option>混入其他人</option><option>目标人不清楚</option><option>无法判断</option></select></label>
      <label class="field"><span>选中分离轨身份</span><select data-case-field="selected_track_identity"><option value="">未判断/无轨道</option><option>目标人</option><option>干扰人</option><option>多人混合</option><option>目标与另一轨均有</option><option>无法判断</option></select></label>
      <label class="field"><span>主观最佳输出</span><select data-case-field="best_model" id="bestModel"><option value="">未选择</option><option value="none">没有可用输出</option></select></label>
      <label class="field"><span>主因归类</span><select data-case-field="primary_cause"><option value="">未判断</option><option>enrollment 污染</option><option>presence 误判</option><option>tracker 跟错强干扰人</option><option>目标在场但 ASR 识别干扰人</option><option>多说话人超过双轨容量</option><option>分离伪影</option><option>文本选择错误</option><option>其他</option></select></label>
      <label class="field"><span>归因置信度</span><select data-case-field="attribution_confidence"><option value="">未判断</option><option>高</option><option>中</option><option>低</option><option>无法归因</option></select></label>
      <label class="field"><span>是否需要后续算法处理</span><select data-case-field="algorithm_followup"><option value="">未判断</option><option>需要</option><option>不需要</option><option>待复核</option></select></label>
      <div class="field wide"><span>问题标签（可多选）</span><div class="checks" id="problemChecks"></div></div>
      <label class="field wide"><span>总体备注</span><textarea data-case-field="notes" placeholder="例如：三个人同时说话；FireRed raw 识别了最强干扰人；分离轨把目标尾部削掉……"></textarea></label>
    </div>
    <div class="done-row"><label class="done-label"><input type="checkbox" data-case-field="done"> 完成本条评估</label><span class="muted" id="saveState">尚未修改</span></div>
  </section>
  <div class="footer-note">模型误差是界面统一归一化后的字符编辑距离，用于排序和人工筛选，不替代冻结 receipt 中的正式 CER/RR。</div>
</div>
<script>
const MODELS=__MODELS__;
const CASES=__CASES__;
const BUILD=__BUILD__;
const STORAGE_KEY='xh202615-model-error-review-v1';
const MODEL_ISSUES=['','正确/合理拒识','识别错干扰人','目标人在场却拒识','目标不在却误放','presence 门误判','tracker 身份漂移','唤醒内容选轨错误','内容识别错误','幻觉/重复','截断/漏尾','分离伪影导致错误','其他'];
const GLOBAL_PROBLEMS=['多人依次说话','两人同时重叠','三人以上同时重叠','多说话人超过双轨容量','目标人未出现','唤醒音频混入其他人','模型识别错说话人','V41 presence 误放','V41 tracker 跟错强干扰人','V41 内容选轨正确但命令追踪失败','分离错轨','分离轨多人混合','目标语音被削弱','金属音/断裂等分离伪影','VAD/头尾截断','音乐/电视/背景噪声','参考文本疑似有问题'];
const esc=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const app=document.getElementById('app');
let annotations=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}');
let queue=[];
let index=0;
let blind=false;

function caseAnnotation(rowId){ return annotations[rowId]||(annotations[rowId]={case:{},models:{}}); }
function isReviewed(rowId){ return Boolean(annotations[rowId]?.case?.done); }
function stateFor(c,modelId){
  const text=c.texts[modelId]||'';
  if(c.split==='neg') return text?{key:'false_accept',label:'误接受'}:{key:'correct',label:'正确拒识'};
  if(!text) return {key:'reject',label:'拒识/整句删除'};
  const error=c.errors[modelId];
  return error===0?{key:'correct',label:'完全正确'}:{key:'error',label:`字符错误 ${error}`};
}
function mixColor(a,b,t){
  const clamp=Math.max(0,Math.min(1,t));
  const rgb=a.map((value,i)=>Math.round(value+(b[i]-value)*clamp));
  return `rgb(${rgb.join(',')})`;
}
function heatColor(c,modelId){
  if(c.split==='neg')return c.texts[modelId]?'rgb(253,228,225)':'rgb(228,247,235)';
  const rate=c.errors[modelId]/Math.max(1,c.reference_chars);
  const green=[228,247,235],yellow=[255,244,204],red=[253,228,225];
  return rate<=0.5?mixColor(green,yellow,rate/0.5):mixColor(yellow,red,(Math.min(rate,1)-0.5)/0.5);
}
function modelNames(ids){return ids.map(id=>MODELS.find(model=>model.id===id)?.name||id).join('、');}
function renderPerformanceHint(c){
  const node=document.getElementById('performanceHint');
  if(blind){node.textContent='盲评模式：已关闭色阶、真值、误差状态与最佳/最差提示。';return;}
  const ids=MODELS.map(model=>model.id);
  if(c.split==='neg'){
    const best=ids.filter(id=>!c.texts[id]);
    const worst=ids.filter(id=>Boolean(c.texts[id]));
    node.innerHTML=`<strong>本条：</strong>正确拒识 ${best.length} 个；误接受 ${worst.length} 个${worst.length?`（${esc(modelNames(worst))}）`:''}`;
    return;
  }
  const values=ids.map(id=>c.errors[id]);
  const bestValue=Math.min(...values),worstValue=Math.max(...values);
  const best=ids.filter(id=>c.errors[id]===bestValue),worst=ids.filter(id=>c.errors[id]===worstValue);
  node.innerHTML=`<strong>本条最佳：</strong>${esc(modelNames(best))}（${bestValue} 字符错误） · <strong>最差：</strong>${esc(modelNames(worst))}（${worstValue} 字符错误）`;
}
function fillFilters(){
  const tags=[...new Set(CASES.flatMap(c=>c.auto_tags))].sort();
  document.getElementById('tagFilter').insertAdjacentHTML('beforeend',tags.map(tag=>`<option>${esc(tag)}</option>`).join(''));
  document.getElementById('modelFilter').insertAdjacentHTML('beforeend',MODELS.map(m=>`<option value="${m.id}">${esc(m.name)}</option>`).join(''));
  document.getElementById('bestModel').insertAdjacentHTML('afterbegin',MODELS.map(m=>`<option value="${m.id}">${esc(m.name)}</option>`).join(''));
  document.getElementById('problemChecks').innerHTML=GLOBAL_PROBLEMS.map(problem=>`<label><input type="checkbox" data-problem="${esc(problem)}">${esc(problem)}</label>`).join('');
}
function renderV41Snapshot(){
  const v=BUILD.summary.v41;
  const pct=value=>(100*Number(value)).toFixed(2)+'%';
  const aCard=(name,item)=>`<div class="metric-card"><strong>${name} · A</strong><div class="metric-line"><span>CER</span><b>${pct(item.cer)}</b></div><div class="metric-line"><span>RR</span><b>${pct(item.rr)}</b></div><div class="muted">${esc(item.status)}</div></div>`;
  document.getElementById('v41Metrics').innerHTML=aCard('V41g',v.v41g_a)+aCard('V41c',v.v41c)+aCard('V41d',v.v41d)+aCard('V41f',v.v41f)+`<div class="metric-card"><strong>V41g · 外部</strong><div class="metric-line"><span>target recall</span><b>${pct(v.v41g_external.target_recall)}</b></div><div class="metric-line"><span>FPR CP95 上界</span><b>${pct(v.v41g_external.fpr_cp_upper_95_one_sided)}</b></div><div class="metric-line"><span>identity precision</span><b>${pct(v.v41g_external.identity_precision)}</b></div><div class="muted">${esc(v.v41g_external.status)}</div></div>`;
}
function refreshQueue(keepCurrent=true){
  const previous=queue[index]?.row_id;
  const scope=document.getElementById('scope').value;
  const tag=document.getElementById('tagFilter').value;
  const model=document.getElementById('modelFilter').value;
  const search=document.getElementById('search').value.trim().toLowerCase();
  queue=CASES.filter(c=>{
    if(scope==='v41g_attribution50'&&!c.attribution_bucket)return false;
    if(scope==='v41g_false_accept'&&!c.auto_tags.includes('V41g新增误放'))return false;
    if(scope==='v41g_harmed'&&!c.auto_tags.includes('V41g门内伤害'))return false;
    if(scope==='v41g_helped'&&!c.auto_tags.includes('V41g门内成功救援'))return false;
    if(scope==='v41g_v41f_disagree'&&!c.auto_tags.includes('V41g/V41f分歧'))return false;
    if(scope==='v41_focus'&&!c.auto_tags.some(tag=>tag.startsWith('V41')))return false;
    if(scope==='v41f_helped'&&!c.auto_tags.includes('V41f救援'))return false;
    if(scope==='v41f_harmed'&&!c.auto_tags.includes('V41f伤害'))return false;
    if(scope==='v41_false_accept'&&!c.auto_tags.includes('V41新增误放'))return false;
    if(scope==='priority100'&&c.priority_rank>100)return false;
    if(scope==='p0l'&&!c.audio.selected_track)return false;
    if(scope==='pos'&&c.split!=='pos')return false;
    if(scope==='neg'&&c.split!=='neg')return false;
    if(tag&&!c.auto_tags.includes(tag))return false;
    if(model&&stateFor(c,model).key==='correct')return false;
    if(search){const hay=[c.row_id,c.original_id,c.reference,c.wake_text,...Object.values(c.texts)].join('\n').toLowerCase();if(!hay.includes(search))return false;}
    return true;
  });
  const sort=document.getElementById('sort').value;
  queue.sort(sort==='row'?(a,b)=>a.row_id.localeCompare(b.row_id):sort==='spread'?(a,b)=>b.error_spread-a.error_spread||a.row_id.localeCompare(b.row_id):sort==='attribution'?(a,b)=>(a.attribution_order??Number.MAX_SAFE_INTEGER)-(b.attribution_order??Number.MAX_SAFE_INTEGER)||b.priority-a.priority||a.row_id.localeCompare(b.row_id):(a,b)=>b.priority-a.priority||a.row_id.localeCompare(b.row_id));
  if(scope==='v41_focus')queue=queue.slice(0,100);
  index=keepCurrent&&previous?Math.max(0,queue.findIndex(c=>c.row_id===previous)):0;
  if(index<0)index=0;
  render();
}
function stopAudio(){ document.querySelectorAll('audio').forEach(a=>{a.pause();a.currentTime=0;}); }
function audioBox(label,src,key){
  if(!src)return `<div class="audio-box unavailable"><strong>${esc(label)}</strong><div class="muted">本条没有可复用轨道</div></div>`;
  return `<div class="audio-box"><strong>${esc(label)}</strong><audio controls preload="none" data-audio-key="${key}" src="${esc(src)}"></audio></div>`;
}
function diagnosticText(value){
  const entries=Object.entries(value||{}).filter(([,v])=>v!==null&&v!==''&&v!==undefined);
  return entries.length?entries.map(([k,v])=>`${k}: ${Array.isArray(v)?v.join(', '):v}`).join('\n'):'无附加诊断字段';
}
function modelCard(c,model,aliasIndex){
  const value=c.texts[model.id]||'';
  const state=stateFor(c,model.id);
  const note=caseAnnotation(c.row_id).models[model.id]||{};
  const options=MODEL_ISSUES.map(issue=>`<option ${note.issue===issue?'selected':''}>${esc(issue||'未判断')}</option>`).join('');
  return `<article class="model-card" style="--heat-bg:${heatColor(c,model.id)}" data-model-card="${model.id}" data-state="${state.key}">
    <div class="model-head"><div><div class="model-name truth-sensitive"><span class="real-name">${esc(model.name)}</span><span class="blind-name">专家 ${String.fromCharCode(65+aliasIndex)}</span></div><div class="model-evidence">${esc(model.group)} · ${esc(model.evidence)}</div></div><span class="state ${state.key} truth-sensitive">${esc(state.label)}</span></div>
    <div class="model-output ${value?'':'empty'}">${value?esc(value):'（空输出）'}</div>
    <div class="model-review"><select data-model-issue="${model.id}">${options}</select><input data-model-note="${model.id}" value="${esc(note.note||'')}" placeholder="该模型的问题备注"></div>
    <details class="truth-sensitive"><summary>查看决策诊断</summary><pre>${esc(diagnosticText(c.diagnostics[model.id]))}</pre></details>
  </article>`;
}
function bindCaseInputs(c){
  const ann=caseAnnotation(c.row_id);
  document.querySelectorAll('[data-case-field]').forEach(input=>{
    const field=input.dataset.caseField;
    if(input.type==='checkbox')input.checked=Boolean(ann.case[field]);else input.value=ann.case[field]??'';
    input.onchange=()=>{ann.case[field]=input.type==='checkbox'?input.checked:input.value;save();renderStatus();};
    if(input.tagName==='TEXTAREA')input.oninput=()=>{ann.case[field]=input.value;save();renderStatus();};
  });
  document.querySelectorAll('[data-problem]').forEach(input=>{
    input.checked=(ann.case.problems||[]).includes(input.dataset.problem);
    input.onchange=()=>{ann.case.problems=[...document.querySelectorAll('[data-problem]:checked')].map(x=>x.dataset.problem);save();renderStatus();};
  });
  document.querySelectorAll('[data-model-issue]').forEach(input=>input.onchange=()=>{const id=input.dataset.modelIssue;ann.models[id]=ann.models[id]||{};ann.models[id].issue=input.value;save();renderStatus();});
  document.querySelectorAll('[data-model-note]').forEach(input=>input.oninput=()=>{const id=input.dataset.modelNote;ann.models[id]=ann.models[id]||{};ann.models[id].note=input.value;save();renderStatus();});
}
function renderStatus(){
  const reviewed=CASES.filter(c=>isReviewed(c.row_id)).length;
  const queueReviewed=queue.filter(c=>isReviewed(c.row_id)).length;
  document.getElementById('reviewedCount').textContent=`已完成 ${reviewed} / ${CASES.length}`;
  document.getElementById('queueCount').textContent=`当前队列 ${queue.length} · 已完成 ${queueReviewed}`;
  document.getElementById('saveState').textContent=`已保存到本机 · ${new Date().toLocaleTimeString()}`;
}
function save(){ localStorage.setItem(STORAGE_KEY,JSON.stringify(annotations)); }
function render(){
  stopAudio();
  app.classList.toggle('blind',blind);
  if(!queue.length){document.getElementById('counter').textContent='当前筛选无样本';document.getElementById('caseMeta').innerHTML='';document.getElementById('audioGrid').innerHTML='';document.getElementById('modelGrid').innerHTML='';document.getElementById('progressBar').style.width='0';renderStatus();return;}
  index=Math.max(0,Math.min(queue.length-1,index));
  const c=queue[index];
  const ann=caseAnnotation(c.row_id);
  document.getElementById('counter').textContent=`${index+1} / ${queue.length}`;
  document.getElementById('progressBar').style.width=`${100*(index+1)/queue.length}%`;
  document.getElementById('caseMeta').innerHTML=`<span class="badge">${esc(c.row_id)}</span><span class="badge">原 ID ${esc(c.original_id)}</span><span class="badge ${c.split==='neg'?'bad':'good'} truth-sensitive">${c.split==='neg'?'负样本':'正样本'}</span>${c.attribution_bucket?`<span class="badge warn truth-sensitive">${esc(c.attribution_bucket)} #${c.attribution_order}</span>`:''}<span class="badge">优先级 #${c.priority_rank}</span>`;
  document.getElementById('audioGrid').innerHTML=audioBox('唤醒音频',c.audio.wake,'wake')+audioBox('原始命令音频',c.audio.command,'command')+audioBox('MossFormer2 选中轨',c.audio.selected_track,'selected')+audioBox('MossFormer2 另一轨',c.audio.other_track,'other');
  document.getElementById('truthClass').innerHTML=`${c.split==='neg'?'目标人缺席/应拒识':'目标人在场/计 CER'}<br><span class="muted">唤醒文本：${esc(c.wake_text)}</span>`;
  document.getElementById('reference').textContent=c.reference||'（负样本无参考文本）';
  document.getElementById('autoTags').innerHTML=c.auto_tags.map(tag=>`<span class="badge warn">${esc(tag)}</span>`).join('');
  renderPerformanceHint(c);
  document.getElementById('modelGrid').innerHTML=MODELS.map((model,i)=>modelCard(c,model,i)).join('');
  const only=document.getElementById('onlyProblems').checked;
  document.querySelectorAll('[data-model-card]').forEach(card=>card.classList.toggle('hidden-model',only&&card.dataset.state==='correct'));
  bindCaseInputs(c);
  document.querySelector('[data-case-field="done"]').checked=Boolean(ann.case.done);
  document.getElementById('toggleBlind').textContent=blind?'揭示真值与模型名':'隐藏真值与模型名';
  renderStatus();
}
function move(delta){ if(!queue.length)return; index=(index+delta+queue.length)%queue.length;render();scrollTo({top:0,behavior:'smooth'}); }
function playKey(key){const audio=document.querySelector(`[data-audio-key="${key}"]`);if(audio){stopAudio();audio.play().catch(()=>{});}}
function exportJson(){
  const payload={schema_version:2,created_at:new Date().toISOString(),purpose:'post_hoc_model_error_review_only',build:BUILD,annotations};
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download=`model_error_review_annotations_${new Date().toISOString().slice(0,10)}.json`;link.click();URL.revokeObjectURL(url);
}
function importJson(file){
  const reader=new FileReader();reader.onload=()=>{try{const data=JSON.parse(reader.result);annotations={...annotations,...(data.annotations||data)};save();render();alert('标注已导入并合并。');}catch(error){alert(`导入失败：${error.message}`);}};reader.readAsText(file,'utf-8');
}
renderV41Snapshot();
fillFilters();
['scope','tagFilter','modelFilter','sort'].forEach(id=>document.getElementById(id).onchange=()=>refreshQueue(false));
let searchTimer;document.getElementById('search').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>refreshQueue(false),180);};
document.getElementById('prev').onclick=()=>move(-1);document.getElementById('next').onclick=()=>move(1);
document.getElementById('onlyProblems').onchange=render;
document.getElementById('toggleBlind').onclick=()=>{blind=!blind;render();};
document.getElementById('nextUnreviewed').onclick=()=>{const found=queue.findIndex((c,i)=>i>index&&!isReviewed(c.row_id));const wrap=queue.findIndex(c=>!isReviewed(c.row_id));index=found>=0?found:wrap>=0?wrap:index;render();};
document.getElementById('exportJson').onclick=exportJson;
document.getElementById('importButton').onclick=()=>document.getElementById('importFile').click();
document.getElementById('importFile').onchange=event=>{if(event.target.files[0])importJson(event.target.files[0]);event.target.value='';};
document.getElementById('clearCase').onclick=()=>{if(!queue.length)return;if(confirm('清空本条全部人工标注？')){delete annotations[queue[index].row_id];save();render();}};
document.addEventListener('keydown',event=>{if(event.target.matches('input,select,textarea,audio'))return;if(event.key==='ArrowLeft')move(-1);else if(event.key==='ArrowRight')move(1);else if(event.key==='1')playKey('command');else if(event.key==='2')playKey('selected');else if(event.key==='3')playKey('other');else if(event.key==='0')stopAudio();else if(event.key.toLowerCase()==='r'){blind=!blind;render();}else if(event.key.toLowerCase()==='m'&&queue.length){const ann=caseAnnotation(queue[index].row_id);ann.case.done=!ann.case.done;save();render();}});
refreshQueue(false);
</script>
</body>
</html>
'''


def main() -> None:
    cases, summary = build_cases()
    sources = {
        name: {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        for name, path in SOURCE_PATHS.items()
    }
    build = {
        "schema_version": 2,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "post_hoc_model_error_review_only",
        "summary": summary,
        "git": git_state(),
        "sources": sources,
    }
    model_json = json.dumps(MODELS, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    case_json = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    build_json = json.dumps(build, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__MODELS__", model_json).replace("__CASES__", case_json).replace("__BUILD__", build_json)
    atomic_write(OUTPUT_HTML, html)
    build["output"] = {
        "path": str(OUTPUT_HTML),
        "sha256": sha256_file(OUTPUT_HTML),
        "bytes": OUTPUT_HTML.stat().st_size,
    }
    atomic_write(OUTPUT_RECEIPT, json.dumps(build, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": build["output"], "summary": summary, "receipt": str(OUTPUT_RECEIPT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
