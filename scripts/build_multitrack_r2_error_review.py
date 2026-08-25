#!/usr/bin/env python3
"""Build the sealed R2 post-hoc acoustic/semantic error review UI.

This tool reads only already-sealed R2 artifacts and the one-shot Dataset-A
evaluation rows.  Its output is diagnostic evidence; it must never feed a
threshold, prompt, candidate, or online guard back into the frozen run.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import normalize_text  # noqa: E402


R2_ROOT = Path("D:/XH-202615_MULTITRACK_SEMANTIC_R2")
P2 = "P2_answer_scaffold_binary_or"
OUTPUT_HTML = ROOT / "multitrack_r2_error_review.html"
OUTPUT_ROOT = ROOT / "outputs" / "multitrack_r2_error_review"
OUTPUT_RECEIPT = OUTPUT_ROOT / "BUILD_RECEIPT.json"
AUDIO_ROOT = OUTPUT_ROOT / "audio"

CANDIDATES = {
    "B0_v5_frozen": "V5 冻结基线",
    "B1_v52b_frozen_replay": "V52b 冻结回放",
    "B2_v53a_fixed_channel_replay": "V53a 固定通道回放",
    "A1_sliding_target_path_target_only": "A1 滑窗目标路径",
    "A2_sliding_target_path_minus_interferer": "A2 目标减干扰路径",
    "A3_sliding_variable_global_cluster": "A3 可变全局聚类",
    "A4_sliding_ambiguous_top2": "A4 歧义双路径",
    "T1_multiasr_exact_merge": "T1 多 ASR 精确合并",
    "T2_overlap_cluster_id_selector": "T2 重叠簇选择",
    "P1_direct_json_binary_or": "P1 直接 JSON 二元门",
    "P2_answer_scaffold_binary_or": "P2 回答脚手架二元门",
    "P3_answer_scaffold_single_hypothesis": "P3 单假设脚手架",
    "P4_answer_scaffold_fixed_final": "P4 固定最终选择",
    "P5_global_cluster_answer_scaffold": "P5 全局簇脚手架",
}

BASE_SOURCES = {
    "neutral_manifest": R2_ROOT / "a_neutral_manifest.jsonl",
    "all_candidates_verified": R2_ROOT / "ALL_CANDIDATES_VERIFIED_RECEIPT.json",
    "total_evaluation": R2_ROOT / "R2_TOTAL_EVALUATION_RECEIPT.json",
    "mechanism_attribution": R2_ROOT / "MECHANISM_ATTRIBUTION.json",
    "command_associations": R2_ROOT / "command_associations.jsonl",
    "wake_enrollment_trace": R2_ROOT / "wake" / "wake_enrollment_trace.jsonl",
    "target_reconstruction": R2_ROOT / "target_reconstruction" / "target_reconstruction_manifest.jsonl",
    "hypothesis_manifest": R2_ROOT / "hypotheses" / "hypothesis_manifest.jsonl",
    "p2_trace": R2_ROOT / "candidates" / P2 / "decision_trace_sealed.jsonl",
    "frozen_protocol": ROOT / "configs" / "multitrack_semantic_r2_protocol.json",
    "qwen_overlap_requests": R2_ROOT / "qwen" / "overlap" / "requests.jsonl",
    "qwen_overlap_responses": R2_ROOT / "qwen" / "overlap" / "responses.jsonl",
    "qwen_binary_requests": R2_ROOT / "qwen" / "binary" / "requests.jsonl",
    "qwen_binary_responses": R2_ROOT / "qwen" / "binary" / "responses.jsonl",
    "qwen_final_requests": R2_ROOT / "qwen" / "final" / "requests.jsonl",
    "qwen_final_responses": R2_ROOT / "qwen" / "final" / "responses.jsonl",
}

STAGE_LABELS = {
    "wake_bank_missing": "唤醒 target bank 缺失",
    "command_path_missing": "命令目标路径缺失",
    "semantic_all_rejected": "声学通过，语义全拒",
    "p2_nonempty": "P2 最终有输出",
}

REASON_LABELS = {
    "wake_no_global_tracks": "唤醒无有效全局轨",
    "wake_phrase_coverage_low": "唤醒词覆盖率低于 0.6",
    "wake_asr_failed": "唤醒轨 ASR 失败",
    "wake_stability_low": "唤醒说话人稳定度低于 0.4",
    "wake_criteria_split": "唤醒条件未在同一轨满足",
    "command_no_tracks": "命令音频无有效本地轨",
    "command_similarity_rejected": "无节点通过目标相似度/干扰人规则",
    "command_continuity_rejected": "相邻窗口连续支持不足",
    "command_path_other": "动态路径未通过",
    "semantic_no_candidates": "ASR/守卫后无语义候选",
    "semantic_parse_failure": "语义调用或解析失败",
    "semantic_qwen_rejected_all": "Qwen 二元门拒绝全部候选",
    "p2_output": "P2 已输出文本",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, newline="") as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=destination.parent) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def clean(value: Any) -> str:
    return str(value or "").strip()


def as_int(value: Any) -> int:
    return int(float(value or 0))


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def indexed(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {clean(row[key]): row for row in rows}


def project_url(path_value: str) -> str:
    path = Path(path_value).resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"Original audio is outside the project HTTP root: {path}") from exc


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


def compact_path_variant(name: str, value: dict[str, Any]) -> dict[str, Any]:
    paths = list(value.get("paths", []))
    top = paths[0] if paths else {}
    return {
        "id": name,
        "accepted": bool(value.get("accepted")),
        "ambiguous": bool(value.get("ambiguous")),
        "path_margin": as_float(value.get("path_margin")),
        "estimated_global_speaker_count": as_int(value.get("estimated_global_speaker_count")),
        "top_score": as_float(top.get("score")),
        "persistent_support_windows": as_int(top.get("persistent_support_windows")),
        "states": list(top.get("states", [])),
    }


def wake_reason(wake: dict[str, Any]) -> str:
    tracks = list(wake.get("tracks", []))
    if as_int(wake.get("global_track_count")) == 0:
        return "wake_no_global_tracks"
    ok = [row for row in tracks if clean(row.get("asr_status")) == "ok"]
    coverage = [row for row in tracks if float(row.get("wake_phrase_coverage") or 0.0) >= 0.6]
    stable = [row for row in tracks if float(row.get("speaker_stability") or 0.0) >= 0.4]
    carriers = [
        row
        for row in tracks
        if clean(row.get("asr_status")) == "ok"
        and float(row.get("wake_phrase_coverage") or 0.0) >= 0.6
        and float(row.get("speaker_stability") or 0.0) >= 0.4
    ]
    if not ok:
        return "wake_asr_failed"
    if not coverage:
        return "wake_phrase_coverage_low"
    if not stable:
        return "wake_stability_low"
    if not carriers:
        return "wake_criteria_split"
    return "wake_criteria_split"


def classify_stage(
    split: str,
    trace: dict[str, Any],
    wake: dict[str, Any],
    association: dict[str, Any],
    p2_text: str,
) -> tuple[str, str, str]:
    if as_int(trace.get("wake_bank_size")) == 0:
        stage = "wake_bank_missing"
        reason = wake_reason(wake)
    elif not bool(trace.get("acoustic_accepted")):
        stage = "command_path_missing"
        path = association.get("minus_interferer", {})
        diagnostics = list((path.get("node_diagnostics") or {}).values())
        valid = [row for row in diagnostics if bool(row.get("valid"))]
        support = as_int((list(path.get("paths", [{}])) or [{}])[0].get("persistent_support_windows"))
        if as_int(association.get("local_track_count")) == 0:
            reason = "command_no_tracks"
        elif not valid:
            reason = "command_similarity_rejected"
        elif as_int(association.get("window_count")) > 1 and support < 2:
            reason = "command_continuity_rejected"
        else:
            reason = "command_path_other"
    elif as_int(trace.get("semantic_keep_count")) == 0:
        stage = "semantic_all_rejected"
        binary = list(trace.get("binary", []))
        if not binary:
            reason = "semantic_no_candidates"
        elif any(clean(row.get("parse_status")) != "ok" for row in binary):
            reason = "semantic_parse_failure"
        else:
            reason = "semantic_qwen_rejected_all"
    else:
        stage, reason = "p2_nonempty", "p2_output"

    explanation = {
        "wake_no_global_tracks": "唤醒音频经滑窗分离与清洗后没有留下全局说话人轨，因此无法建立目标说话人注册向量。",
        "wake_phrase_coverage_low": "唤醒音频已有说话人轨，但所有轨的唤醒词 ASR 覆盖率都低于冻结阈值 0.6，目标注册被清空。",
        "wake_asr_failed": "唤醒轨存在，但唤醒 ASR 没有可用结果，冻结规则不允许建立目标注册。",
        "wake_stability_low": "唤醒轨存在，但说话人稳定度没有达到冻结阈值 0.4。",
        "wake_criteria_split": "覆盖率、稳定度和 ASR 状态没有在同一条唤醒轨上同时满足。",
        "command_no_tracks": "命令分离/清洗没有留下本地说话人轨，目标路径无节点可选。",
        "command_similarity_rejected": "命令轨存在，但没有节点同时通过目标相似度下限 0.45 与干扰人抑制规则。",
        "command_continuity_rejected": "存在可用节点，但多窗口路径没有达到至少 2 个相邻窗口的连续支持。",
        "command_path_other": "声学节点存在，但冻结动态路径规则仍未接受第一目标路径。",
        "semantic_no_candidates": "目标路径已通过，但多 ASR/文本守卫后没有留下可交给语义门的候选。",
        "semantic_parse_failure": "目标路径已通过，但语义调用或结构化解析失败并安全回退为空。",
        "semantic_qwen_rejected_all": "目标路径与 ASR 候选均存在，但 P2 的 Qwen 二元门把所有候选判为 reject。",
        "p2_output": "目标注册、命令路径、ASR 候选和语义门均通过，P2 输出了一个已有候选。",
    }[reason]
    if split == "neg" and not p2_text:
        explanation += " 本条是负样本，空输出在结果上是正确拒识；但相同上游机制同时造成大量正样本整句删除。"
    return stage, reason, explanation


def enrich_qwen_trace(trace: dict[str, Any], requests: dict[str, dict[str, Any]], responses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def enrich(event: dict[str, Any]) -> dict[str, Any]:
        value = dict(event)
        request_id = clean(value.get("request_id"))
        if request_id:
            value["request"] = requests.get(request_id, {})
            value["response"] = responses.get(request_id, {})
        return value

    return {
        "overlap": [enrich(row) for row in trace.get("overlap", [])],
        "binary": [enrich(row) for row in trace.get("binary", [])],
        "final": enrich(trace.get("final", {})),
        "fallback_reason": clean(trace.get("fallback_reason")),
    }


def mirror_reconstructions(rows: dict[str, dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    mirrored: dict[str, list[dict[str, Any]]] = {}
    unique_sources: dict[str, str] = {}
    total_bytes = 0
    for row_id, item in rows.items():
        outputs: list[dict[str, Any]] = []
        for lineage, paths in item.get("paths", {}).items():
            for rank, detail in paths.items():
                if not bool(detail.get("generated")) or not clean(detail.get("wav_path")):
                    continue
                source = Path(clean(detail["wav_path"]))
                expected = clean(detail.get("wav_sha256")).upper()
                if not source.is_file():
                    raise FileNotFoundError(f"Missing reconstruction audio: {source}")
                actual = unique_sources.get(str(source))
                if actual is None:
                    actual = sha256_file(source)
                    unique_sources[str(source)] = actual
                if expected and actual != expected:
                    raise RuntimeError(f"Reconstruction hash mismatch: {source}")
                destination = AUDIO_ROOT / clean(lineage) / source.name
                if not destination.is_file() or sha256_file(destination) != actual:
                    atomic_copy(source, destination)
                total_bytes += destination.stat().st_size
                outputs.append(
                    {
                        "lineage": clean(lineage),
                        "rank": clean(rank),
                        "url": destination.relative_to(ROOT).as_posix(),
                        "sha256": actual,
                        "samples": as_int(detail.get("samples")),
                        "path_score": as_float(detail.get("path_score")),
                        "support": as_int(detail.get("persistent_support_windows")),
                    }
                )
        mirrored[row_id] = outputs
    return mirrored, {
        "files": sum(len(value) for value in mirrored.values()),
        "unique_source_files": len(unique_sources),
        "bytes": total_bytes,
        "root": str(AUDIO_ROOT),
    }


def build_rows() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    candidate_files = {
        candidate: R2_ROOT / "candidates" / candidate / "evaluation_rows.csv" for candidate in CANDIDATES
    }
    all_sources = {**BASE_SOURCES, **{f"candidate_eval_{key}": value for key, value in candidate_files.items()}}
    missing = [str(path) for path in all_sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing R2 review sources:\n" + "\n".join(missing))

    manifest = indexed(read_jsonl(BASE_SOURCES["neutral_manifest"]), "row_id")
    associations = indexed(read_jsonl(BASE_SOURCES["command_associations"]), "row_id")
    wake_traces = indexed(read_jsonl(BASE_SOURCES["wake_enrollment_trace"]), "wake_id")
    reconstruction = indexed(read_jsonl(BASE_SOURCES["target_reconstruction"]), "row_id")
    hypotheses = indexed(read_jsonl(BASE_SOURCES["hypothesis_manifest"]), "row_id")
    p2_traces = indexed(read_jsonl(BASE_SOURCES["p2_trace"]), "row_id")
    evaluations = {candidate: indexed(read_csv(path), "row_id") for candidate, path in candidate_files.items()}
    total_evaluation = read_json(BASE_SOURCES["total_evaluation"])
    mechanism = read_json(BASE_SOURCES["mechanism_attribution"])
    protocol = read_json(BASE_SOURCES["frozen_protocol"])

    qwen_requests: dict[str, dict[str, Any]] = {}
    qwen_responses: dict[str, dict[str, Any]] = {}
    for name in ("qwen_overlap_requests", "qwen_binary_requests", "qwen_final_requests"):
        qwen_requests.update(indexed(read_jsonl(BASE_SOURCES[name]), "request_id"))
    for name in ("qwen_overlap_responses", "qwen_binary_responses", "qwen_final_responses"):
        qwen_responses.update(indexed(read_jsonl(BASE_SOURCES[name]), "request_id"))

    row_ids = sorted(manifest, key=lambda value: int(value.rsplit("_", 1)[-1]))
    required_maps = [associations, reconstruction, hypotheses, p2_traces, *evaluations.values()]
    if len(row_ids) != 1838 or any(set(mapping) != set(row_ids) for mapping in required_maps):
        raise RuntimeError("R2 review inputs do not share the same 1,838 row IDs")
    verified = read_json(BASE_SOURCES["all_candidates_verified"])
    if verified.get("status") != "ALL_14_SEALS_HASH_SCHEMA_ORDER_AND_FORBIDDEN_FIELD_VERIFIED_BEFORE_LABEL_READ":
        raise RuntimeError("R2 all-candidate verification receipt is not in the required sealed state")

    reconstruction_urls, audio_receipt = mirror_reconstructions(reconstruction)
    rows: list[dict[str, Any]] = []
    stages: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    stage_split: Counter[str] = Counter()
    for row_id in row_ids:
        neutral = manifest[row_id]
        association = associations[row_id]
        wake = wake_traces[clean(neutral.get("wake_id"))]
        hypothesis = hypotheses[row_id]
        trace = p2_traces[row_id]
        p2_eval = evaluations[P2][row_id]
        split = clean(p2_eval.get("split"))
        reference = clean(p2_eval.get("reference_text"))
        p2_text = clean(p2_eval.get("candidate_text"))
        v5_text = clean(p2_eval.get("v5_text"))
        p2_errors = as_int(p2_eval.get("candidate_errors"))
        v5_errors = as_int(p2_eval.get("v5_errors"))

        stage, reason, explanation = classify_stage(split, trace, wake, association, p2_text)
        stages[stage] += 1
        reasons[reason] += 1
        stage_split[f"{split}|{stage}"] += 1

        candidate_rows = []
        for candidate, display_name in CANDIDATES.items():
            item = evaluations[candidate][row_id]
            text = clean(item.get("candidate_text"))
            errors = as_int(item.get("candidate_errors"))
            candidate_rows.append(
                {
                    "id": candidate,
                    "name": display_name,
                    "text": text,
                    "errors": errors,
                    "delta_vs_v5": errors - v5_errors if split == "pos" else int(bool(text)) - int(bool(v5_text)),
                    "nonempty": bool(text),
                    "change_category": clean(item.get("change_category")),
                }
            )
        if split == "pos":
            best = min(candidate_rows, key=lambda value: (value["errors"], list(CANDIDATES).index(value["id"])))
        else:
            best = min(candidate_rows, key=lambda value: (int(value["nonempty"]), list(CANDIDATES).index(value["id"])))

        tracks = []
        for item in wake.get("tracks", []):
            coverage = float(item.get("wake_phrase_coverage") or 0.0)
            stability = float(item.get("speaker_stability") or 0.0)
            tracks.append(
                {
                    "global_id": clean(item.get("global_id")),
                    "asr_text": clean(item.get("asr_text")),
                    "asr_status": clean(item.get("asr_status")),
                    "coverage": coverage,
                    "stability": stability,
                    "score": as_float(item.get("score")),
                    "active_duration": as_float(item.get("active_duration")),
                    "eligible": clean(item.get("asr_status")) == "ok" and coverage >= 0.6 and stability >= 0.4,
                }
            )

        a2_path = association.get("minus_interferer", {})
        node_diagnostics = [
            {
                "node_id": node_id,
                "target_similarity": as_float(value.get("target_similarity")),
                "interferer_similarity": as_float(value.get("interferer_similarity")),
                "score": as_float(value.get("score")),
                "valid": bool(value.get("valid")),
            }
            for node_id, value in (a2_path.get("node_diagnostics") or {}).items()
        ]
        node_diagnostics.sort(key=lambda value: (-(value["target_similarity"] or -1.0), value["node_id"]))
        path_variants = [
            compact_path_variant("A1 target-only", association.get("target_only", {})),
            compact_path_variant("A2 minus-interferer", association.get("minus_interferer", {})),
            compact_path_variant("A3 variable-global", association.get("variable_global", {})),
        ]
        a2_lineage = hypothesis.get("lineages", {}).get("a2", {})
        qwen = enrich_qwen_trace(trace, qwen_requests, qwen_responses)
        max_coverage = max((value["coverage"] for value in tracks), default=0.0)
        max_target_similarity = max(
            (value["target_similarity"] for value in node_diagnostics if value["target_similarity"] is not None),
            default=None,
        )
        support = as_int((list(a2_path.get("paths", [{}])) or [{}])[0].get("persistent_support_windows"))
        delta = p2_errors - v5_errors if split == "pos" else int(bool(p2_text)) - int(bool(v5_text))
        rows.append(
            {
                "row_id": row_id,
                "original_id": clean(p2_eval.get("original_id")),
                "split": split,
                "wake_text": clean(neutral.get("wake_text")),
                "reference": reference,
                "v5_text": v5_text,
                "p2_text": p2_text,
                "v5_errors": v5_errors,
                "p2_errors": p2_errors,
                "delta_errors": delta,
                "change_category": clean(p2_eval.get("change_category")),
                "stage": stage,
                "stage_label": STAGE_LABELS[stage],
                "reason": reason,
                "reason_label": REASON_LABELS[reason],
                "reason_explanation": explanation,
                "duration": float(trace.get("audio_duration_seconds") or 0.0),
                "long_audio": float(trace.get("audio_duration_seconds") or 0.0) > 4.5,
                "wake_bank_size": as_int(trace.get("wake_bank_size")),
                "wake_global_track_count": as_int(wake.get("global_track_count")),
                "wake_max_coverage": max_coverage,
                "wake_tracks": tracks,
                "target_path_state": clean(trace.get("target_path_state")) or "absent",
                "acoustic_accepted": bool(trace.get("acoustic_accepted")),
                "path_margin": as_float(trace.get("path_margin")),
                "estimated_global_speaker_count": as_int(trace.get("estimated_global_speaker_count")),
                "local_track_count": as_int(association.get("local_track_count")),
                "window_count": as_int(association.get("window_count")),
                "path_support": support,
                "max_target_similarity": max_target_similarity,
                "semantic_keep_count": as_int(trace.get("semantic_keep_count")),
                "selected_id": clean(trace.get("selected_id")),
                "technical_failure": bool(trace.get("technical_failure")),
                "best_candidate": best["id"],
                "best_candidate_name": best["name"],
                "best_text": best["text"],
                "best_errors": best["errors"],
                "candidate_rows": candidate_rows,
                "wake_audio": project_url(clean(neutral.get("wake_audio"))),
                "command_audio": project_url(clean(neutral.get("command_audio"))),
                "reconstructions": reconstruction_urls[row_id],
                "path_variants": path_variants,
                "node_diagnostics": node_diagnostics,
                "asr_candidates": list(a2_lineage.get("candidates", [])),
                "hypothesis_clusters": list(a2_lineage.get("clusters", [])),
                "qwen": qwen,
            }
        )

    p2_metrics = total_evaluation["candidate_results"][P2]["metrics"]
    if stages != Counter(
        {"wake_bank_missing": 1596, "command_path_missing": 144, "semantic_all_rejected": 25, "p2_nonempty": 73}
    ):
        raise RuntimeError(f"Unexpected R2 funnel: {dict(stages)}")
    if reasons != Counter(
        {
            "wake_no_global_tracks": 679,
            "wake_phrase_coverage_low": 917,
            "command_no_tracks": 6,
            "command_similarity_rejected": 130,
            "command_continuity_rejected": 8,
            "semantic_qwen_rejected_all": 25,
            "p2_output": 73,
        }
    ):
        raise RuntimeError(f"Unexpected R2 reason counts: {dict(reasons)}")
    if abs(float(p2_metrics["cer"]) - 0.9556349873843566) > 1e-12 or int(p2_metrics["positive_nonempty"]) != 73:
        raise RuntimeError("P2 metrics do not match the sealed total evaluation receipt")

    summary = {
        "rows": len(rows),
        "stage_counts": dict(stages),
        "reason_counts": dict(reasons),
        "stage_split_counts": dict(stage_split),
        "positive_rows": sum(row["split"] == "pos" for row in rows),
        "negative_rows": sum(row["split"] == "neg" for row in rows),
        "positive_harmed_vs_v5": sum(row["split"] == "pos" and row["delta_errors"] > 0 for row in rows),
        "positive_improved_vs_v5": sum(row["split"] == "pos" and row["delta_errors"] < 0 for row in rows),
        "long_audio_rows": sum(row["long_audio"] for row in rows),
        "global_speaker_ge3_rows": sum(row["estimated_global_speaker_count"] >= 3 for row in rows),
        "p2_metrics": p2_metrics,
        "confident_path": mechanism["online_feature_strata"]["target_path"]["confident"],
        "technical_failures": sum(row["technical_failure"] for row in rows),
    }
    build_extras = {
        "candidate_metrics": {
            candidate: {
                **total_evaluation["candidate_results"][candidate]["metrics"],
                "name": CANDIDATES[candidate],
                "decision": total_evaluation["candidate_results"][candidate]["decision"],
            }
            for candidate in CANDIDATES
        },
        "thresholds": {
            "wake_phrase_coverage_minimum": protocol["wake_bank"]["phrase_coverage_minimum"],
            "wake_speaker_stability_minimum": protocol["wake_bank"]["speaker_stability_minimum"],
            "target_similarity_minimum": protocol["association"]["target_similarity_minimum"],
            "minimum_adjacent_support_windows": protocol["association"]["minimum_adjacent_support_windows"],
            "top1_top2_path_margin": protocol["association"]["top1_top2_path_margin"],
        },
        "online_feature_strata": mechanism["online_feature_strata"],
        "required_mechanisms": mechanism["required_mechanisms"],
        "audio_mirror": audio_receipt,
        "source_files": all_sources,
    }
    return rows, summary, build_extras


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R2 声学多轨 → 语义链路故障台</title>
<style>
:root{--bg:#eef2f6;--panel:#fff;--text:#172232;--muted:#647184;--line:#d7dee7;--blue:#e5f0fb;--blue2:#2e659f;--red:#fde8e5;--red2:#b83d36;--amber:#fff2cc;--amber2:#9b6813;--green:#e1f4e8;--green2:#287649;--purple:#eee8fa;--shadow:0 10px 30px rgba(33,48,69,.08)}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}.shell{max-width:1880px;margin:auto;padding:18px}.hero{display:flex;justify-content:space-between;gap:18px;align-items:flex-start}.hero h1{font-size:27px;margin:0 0 5px}.hero p{color:var(--muted);margin:0}.warning{max-width:610px;background:var(--amber);border:1px solid #ead58d;padding:10px 13px;border-radius:10px}.stats{display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:10px;margin:14px 0}.stat,.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}.stat{padding:12px}.stat b{display:block;font-size:25px;margin:2px 0}.stat small{color:var(--muted)}.section-title{display:flex;justify-content:space-between;align-items:flex-end;gap:10px;margin:16px 2px 8px}.section-title h2{font-size:18px;margin:0}.section-title span{color:var(--muted);font-size:12px}.diagnosis{display:grid;grid-template-columns:1.25fr 1fr;gap:12px}.funnel{padding:14px}.funnel-flow{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;align-items:stretch}.funnel-step{border:1px solid var(--line);border-radius:10px;padding:12px;text-align:left;background:#fff;position:relative}.funnel-step:not(:last-child):after{content:'→';position:absolute;right:-12px;top:32%;z-index:2;color:#738095;font-size:20px}.funnel-step b{font-size:26px;display:block}.funnel-step small{color:var(--muted)}.funnel-step.loss{background:var(--red)}.funnel-step.good{background:var(--green)}.insight{margin-top:10px;padding:10px;border-left:4px solid var(--blue2);background:#f4f8fc;border-radius:6px}.reasons{padding:14px;display:grid;grid-template-columns:repeat(2,1fr);gap:8px}.reason-card{border:1px solid var(--line);border-radius:9px;padding:9px;text-align:left;background:#fff}.reason-card b{font-size:20px;display:block}.reason-card small{color:var(--muted)}button{font:inherit;cursor:pointer}.reason-card:hover,.funnel-step:hover{border-color:#7ca3ca}.candidate-panel{padding:0;overflow:auto}.candidate-overview{border-collapse:collapse;width:100%;min-width:1250px}.candidate-overview th,.candidate-overview td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}.candidate-overview th:first-child,.candidate-overview td:first-child{text-align:left}.candidate-overview thead th{background:#edf2f7;position:sticky;top:0}.candidate-overview tr.primary{background:var(--amber)}.candidate-overview tr.baseline{background:var(--blue)}.controls{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:11px;display:flex;flex-wrap:wrap;gap:9px;align-items:end;margin:12px 0;position:sticky;top:0;z-index:5;box-shadow:0 5px 18px rgba(25,40,60,.12)}.field{display:flex;flex-direction:column;gap:4px;min-width:130px}.field.search{flex:1;min-width:240px}.field label{font-size:11px;color:var(--muted)}input,select,textarea{font:inherit;border:1px solid #c7d0dc;border-radius:7px;padding:7px 8px;background:#fff;color:var(--text);min-height:35px}.check{display:flex;align-items:center;gap:6px;min-height:35px}.check input{min-height:auto}.button{border:1px solid #b9c6d5;background:#fff;border-radius:7px;padding:7px 11px;color:var(--text)}.button.primary{background:var(--blue2);color:#fff;border-color:var(--blue2)}.pagination{display:flex;justify-content:space-between;gap:10px;align-items:center;color:var(--muted);margin:9px 2px}.pages{display:flex;align-items:center;gap:7px}.table-wrap{overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}table.main{border-collapse:collapse;width:100%;min-width:1720px}table.main th,table.main td{padding:9px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}table.main th{background:#edf2f7;position:sticky;top:0;z-index:3;font-size:12px;white-space:nowrap}table.main tbody tr:hover{background:#f5f8fb}.row-bad{box-shadow:inset 4px 0 var(--red2)}.row-good{box-shadow:inset 4px 0 var(--green2)}.id-button{border:0;background:none;padding:0;color:#245f9c;text-decoration:underline;font-weight:700}.small{display:block;color:var(--muted);font-size:12px;margin-top:2px}.text-cell{min-width:145px;max-width:260px;word-break:break-word}.empty{color:#9aa4af;font-style:italic}.badge{display:inline-block;border-radius:999px;padding:3px 8px;font-size:11px;white-space:nowrap;background:#edf1f5}.badge.red{background:var(--red);color:#8e2c28}.badge.amber{background:var(--amber);color:#7f570f}.badge.green{background:var(--green);color:#22653f}.badge.blue{background:var(--blue);color:#245785}.badge.purple{background:var(--purple);color:#62458f}.metric-bad{background:var(--red)}.metric-good{background:var(--green)}.metric-mid{background:var(--amber)}.no-results{text-align:center;padding:40px;color:var(--muted)}dialog{width:min(1450px,97vw);max-height:94vh;border:0;border-radius:14px;padding:0;box-shadow:0 28px 90px rgba(0,0,0,.3)}dialog::backdrop{background:rgba(18,27,39,.58)}.dialog-head{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:13px 16px;display:flex;justify-content:space-between;gap:12px;align-items:flex-start}.dialog-head h2{font-size:21px;margin:0}.dialog-actions{display:flex;gap:7px}.dialog-body{padding:15px 17px}.reason-box{border-radius:10px;padding:12px 14px;background:var(--red);margin-bottom:12px}.reason-box.good{background:var(--green)}.quick-grid{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-bottom:12px}.quick{border:1px solid var(--line);border-radius:9px;padding:9px;min-height:72px}.quick strong{display:block;margin-bottom:4px}.audio-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin:10px 0}.audio-box{border:1px solid var(--line);border-radius:9px;padding:9px}.audio-box audio{width:100%;height:36px;margin-top:5px}.subsection{margin-top:15px}.subsection h3{font-size:16px;margin:0 0 7px}.detail-table{border-collapse:collapse;width:100%;min-width:850px}.detail-table th,.detail-table td{padding:8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}.detail-table th{background:#edf2f7;white-space:nowrap}.detail-table tr.focus{outline:2px solid var(--blue2);outline-offset:-2px}.detail-table tr.best td:first-child{box-shadow:inset 5px 0 var(--green2)}.detail-table tr.failed{background:#fff8f7}.scroll{overflow:auto;border:1px solid var(--line);border-radius:9px}.flag{display:inline-block;margin:2px 3px 0 0;padding:2px 6px;border-radius:5px;background:var(--blue);font-size:10px}.annotation{display:grid;grid-template-columns:280px 1fr 150px;gap:9px;align-items:end;border-top:1px solid var(--line);margin-top:15px;padding-top:14px}.annotation textarea{min-height:72px;resize:vertical}details{border:1px solid var(--line);border-radius:8px;padding:8px;margin-top:8px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;word-break:break-word;background:#f3f5f7;border-radius:7px;padding:9px;max-height:360px;overflow:auto}.footer{color:var(--muted);font-size:12px;margin:10px 2px}.hidden{display:none!important}
@media(max-width:1000px){.shell{padding:10px}.hero{display:block}.warning{max-width:none;margin-top:9px}.stats{grid-template-columns:repeat(2,1fr)}.diagnosis{grid-template-columns:1fr}.funnel-flow{grid-template-columns:1fr 1fr}.funnel-step:after{display:none}.controls{position:static}.quick-grid{grid-template-columns:repeat(2,1fr)}.audio-grid{grid-template-columns:1fr}.annotation{grid-template-columns:1fr}.dialog-head{display:grid;grid-template-columns:1fr}.dialog-actions{width:100%}.dialog-actions .button{flex:1;white-space:nowrap;padding:6px}.dialog-body{padding:12px}}
</style>
</head>
<body>
<main class="shell">
  <section class="hero">
    <div><h1>R2 声学多轨 → 语义链路故障台</h1><p>逐条追踪唤醒注册、命令目标路径、三路 ASR、Qwen 门控和 14 个封存候选。点击样本可试听并查看每一级证据。</p></div>
    <div class="warning"><strong>A_POSTHOC_DIAGNOSTIC：</strong>本页在全部候选封存并完成一次 A 评估后生成，只用于理解失败；不得据此回调阈值、Prompt、候选或在线规则，也不证明测试集 B 泛化。</div>
  </section>
  <section class="stats" id="stats"></section>
  <div class="section-title"><h2>故障漏斗与根因</h2><span>点击任一阶段或原因可直接筛选样本</span></div>
  <section class="diagnosis">
    <div class="panel funnel"><div class="funnel-flow" id="funnel"></div><div class="insight" id="insight"></div></div>
    <div class="panel reasons" id="reasonCards"></div>
  </section>
  <div class="section-title"><h2>14 个预注册候选总览</h2><span>黄色为 P2，蓝色为 V5；所有指标均来自一次性 A 后验评估</span></div>
  <section class="panel candidate-panel"><table class="candidate-overview"><thead><tr><th>候选</th><th>CER</th><th>RR</th><th>正样本非空</th><th>正样本拒识</th><th>错误字符</th><th>负样本误放</th><th>等权质量</th><th>相对 V5 质量</th></tr></thead><tbody id="candidateOverview"></tbody></table></section>
  <section class="controls">
    <div class="field search"><label>搜索行号 / 原 ID / 文本</label><input id="search" placeholder="例如：row_00000009、开启睡眠模式"></div>
    <div class="field"><label>故障阶段</label><select id="stage"><option value="">全部阶段</option></select></div>
    <div class="field"><label>细分原因</label><select id="reason"><option value="">全部原因</option></select></div>
    <div class="field"><label>类别</label><select id="split"><option value="">正负样本</option><option value="pos">正样本</option><option value="neg">负样本</option></select></div>
    <div class="field"><label>P2 相对 V5</label><select id="delta"><option value="">全部变化</option><option value="harmed">变差</option><option value="improved">改善</option><option value="same">不变</option></select></div>
    <div class="field"><label>目标路径</label><select id="path"><option value="">全部状态</option><option>absent</option><option>confident</option><option>ambiguous</option></select></div>
    <div class="field"><label>音频 / 人数</label><select id="special"><option value="">全部</option><option value="long">长音频 &gt; 4.5s</option><option value="ge3">估计全局人数 ≥ 3</option></select></div>
    <div class="field"><label>排序</label><select id="sort"><option value="harm">P2 伤害最大</option><option value="stage">漏斗阶段</option><option value="similarity">目标相似度最低</option><option value="duration">音频最长</option><option value="row">行号</option></select></div>
    <label class="check"><input id="positiveOnly" type="checkbox" checked>默认只看正样本</label>
    <button class="button" id="reset">恢复默认</button><button class="button primary" id="export">导出人工标注</button><span id="exportStatus" class="small" aria-live="polite"></span>
  </section>
  <div class="pagination"><span id="counter"></span><div class="pages"><button class="button" id="prev">上一页</button><select id="pageSize"><option>25</option><option selected>50</option><option>100</option></select><button class="button" id="next">下一页</button></div></div>
  <section class="table-wrap"><table class="main" aria-label="R2 逐样本声学语义故障表"><thead><tr><th>样本</th><th>阶段 / 根因</th><th>唤醒注册</th><th>命令路径</th><th>参考文本</th><th>V5</th><th>P2</th><th>错误差</th><th>14 候选后验最优</th><th>操作</th></tr></thead><tbody id="tbody"></tbody></table><div id="noResults" class="no-results" hidden>当前筛选没有样本。</div></section>
  <div class="pagination"><span id="pageInfo"></span><div class="pages"><button class="button" id="prevBottom">上一页</button><button class="button" id="nextBottom">下一页</button></div></div>
  <div class="footer">红色侧线表示 P2 相对 V5 变差，绿色表示改善。负样本非空即误接受；正样本空输出按整句删除错误计。</div>
</main>
<dialog id="detailDialog"><div class="dialog-head"><div><h2 id="detailTitle"></h2><span class="small" id="detailSub"></span></div><div class="dialog-actions"><button class="button" id="detailPrev">上一条</button><button class="button" id="detailNext">下一条</button><button class="button" id="closeDialog">关闭</button></div></div><div class="dialog-body" id="detailBody"></div></dialog>
<script>
const ROWS=__ROWS__;
const BUILD=__BUILD__;
const CANDIDATE_NAMES=__CANDIDATE_NAMES__;
const STAGE_LABELS=__STAGE_LABELS__;
const REASON_LABELS=__REASON_LABELS__;
const STORAGE_KEY='xh202615-multitrack-r2-error-review-v1';
let annotations=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}'),filtered=[],page=0,currentRowId='';
const $=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const text=v=>v?esc(v):'<span class="empty">（空）</span>';
const pct=v=>v==null?'—':`${(Number(v)*100).toFixed(2)}%`;
const num=(v,d=3)=>v==null?'—':Number(v).toFixed(d);
const badge=(v,k='')=>`<span class="badge ${k}">${esc(v)}</span>`;
const kind=row=>row.delta_errors>0?'red':row.delta_errors<0?'green':'blue';
function renderSummary(){const s=BUILD.summary,m=s.p2_metrics,c=s.confident_path;$('stats').innerHTML=`<div class="stat"><small>P2 CER</small><b>${pct(m.cer)}</b><small>${m.error_characters} / ${m.reference_characters} 错误字符</small></div><div class="stat"><small>P2 RR</small><b>${pct(m.rr)}</b><small>负样本误放 ${m.negative_false_accepts}</small></div><div class="stat"><small>正样本最终非空</small><b>${m.positive_nonempty} / ${s.positive_rows}</b><small>${m.positive_rejected} 条整句拒识</small></div><div class="stat"><small>相对 V5 净错误</small><b>+${Math.abs(m.net_error_reduction)}</b><small>候选变差，多出字符错误</small></div><div class="stat"><small>confident 路径子集</small><b>${pct(c.cer)}</b><small>${c.positive_rows} 条 · ${c.error_characters}/${c.reference_characters}</small></div>`;
const stages=[['输入样本',s.rows,'','',null],['有 wake bank',s.rows-s.stage_counts.wake_bank_missing,'wake_bank_missing','loss',s.stage_counts.wake_bank_missing],['声学路径接受',s.stage_counts.semantic_all_rejected+s.stage_counts.p2_nonempty,'command_path_missing','loss',s.stage_counts.command_path_missing],['P2 最终非空',s.stage_counts.p2_nonempty,'p2_nonempty','good',s.stage_counts.semantic_all_rejected]];$('funnel').innerHTML=stages.map(([label,count,stage,klass,loss])=>`<button class="funnel-step ${klass}" data-stage-card="${stage}"><small>${label}</small><b>${count}</b><small>${pct(count/s.rows)} · ${loss==null?'全量':`本级损失 ${loss}`}</small></button>`).join('');$('insight').innerHTML=`<strong>结论：</strong>上游身份链路是主故障。${s.stage_counts.wake_bank_missing} 条在唤醒注册处停止，另有 ${s.stage_counts.command_path_missing} 条在命令目标路径停止；真正进入声学接受后，confident 子集 CER 已降到 ${pct(c.cer)}。语义二元门再全拒 ${s.stage_counts.semantic_all_rejected} 条，但不是 95.56% 总 CER 的首要来源。`;
const order=['wake_no_global_tracks','wake_phrase_coverage_low','command_no_tracks','command_similarity_rejected','command_continuity_rejected','semantic_qwen_rejected_all'];$('reasonCards').innerHTML=order.map(reason=>`<button class="reason-card" data-reason-card="${reason}"><small>${REASON_LABELS[reason]}</small><b>${s.reason_counts[reason]||0}</b><small>${pct((s.reason_counts[reason]||0)/s.rows)}</small></button>`).join('');document.querySelectorAll('[data-stage-card]').forEach(b=>b.onclick=()=>{$('stage').value=b.dataset.stageCard;$('positiveOnly').checked=false;applyFilters();});document.querySelectorAll('[data-reason-card]').forEach(b=>b.onclick=()=>{$('reason').value=b.dataset.reasonCard;$('positiveOnly').checked=false;applyFilters();});}
function renderCandidateOverview(){const values=Object.entries(BUILD.candidate_metrics);$('candidateOverview').innerHTML=values.map(([id,m])=>`<tr class="${id===BUILD.primary_candidate?'primary ':''}${id==='B0_v5_frozen'?'baseline':''}"><td><strong>${esc(m.name)}</strong><span class="small">${esc(id)}</span></td><td>${pct(m.cer)}</td><td>${pct(m.rr)}</td><td>${m.positive_nonempty}</td><td>${m.positive_rejected}</td><td>${m.error_characters}</td><td>${m.negative_false_accepts}</td><td>${num(m.equal_weight_quality,4)}</td><td>${m.equal_weight_quality_delta>=0?'+':''}${num(m.equal_weight_quality_delta,4)}</td></tr>`).join('');}
function fillOptions(){Object.entries(STAGE_LABELS).forEach(([id,label])=>$('stage').insertAdjacentHTML('beforeend',`<option value="${id}">${esc(label)}（${BUILD.summary.stage_counts[id]||0}）</option>`));Object.entries(REASON_LABELS).forEach(([id,label])=>{if(BUILD.summary.reason_counts[id])$('reason').insertAdjacentHTML('beforeend',`<option value="${id}">${esc(label)}（${BUILD.summary.reason_counts[id]}）</option>`);});}
function applyFilters(resetPage=true){if(resetPage)page=0;const q=$('search').value.trim().toLowerCase(),stage=$('stage').value,reason=$('reason').value,split=$('split').value,delta=$('delta').value,path=$('path').value,special=$('special').value,positiveOnly=$('positiveOnly').checked;filtered=ROWS.filter(row=>{if(positiveOnly&&row.split!=='pos')return false;if(stage&&row.stage!==stage)return false;if(reason&&row.reason!==reason)return false;if(split&&row.split!==split)return false;if(delta==='harmed'&&row.delta_errors<=0)return false;if(delta==='improved'&&row.delta_errors>=0)return false;if(delta==='same'&&row.delta_errors!==0)return false;if(path&&row.target_path_state!==path)return false;if(special==='long'&&!row.long_audio)return false;if(special==='ge3'&&row.estimated_global_speaker_count<3)return false;if(q){const hay=[row.row_id,row.original_id,row.wake_text,row.reference,row.v5_text,row.p2_text,row.best_text,...row.candidate_rows.map(x=>x.text)].join('\n').toLowerCase();if(!hay.includes(q))return false;}return true;});const sort=$('sort').value;if(sort==='row')filtered.sort((a,b)=>a.row_id.localeCompare(b.row_id));else if(sort==='duration')filtered.sort((a,b)=>b.duration-a.duration||b.delta_errors-a.delta_errors);else if(sort==='similarity')filtered.sort((a,b)=>(a.max_target_similarity??-1)-(b.max_target_similarity??-1)||b.delta_errors-a.delta_errors);else if(sort==='stage'){const rank={wake_bank_missing:0,command_path_missing:1,semantic_all_rejected:2,p2_nonempty:3};filtered.sort((a,b)=>rank[a.stage]-rank[b.stage]||b.delta_errors-a.delta_errors);}else filtered.sort((a,b)=>b.delta_errors-a.delta_errors||a.row_id.localeCompare(b.row_id));renderTable();}
function renderTable(){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(page,pages-1));const begin=page*size,visible=filtered.slice(begin,begin+size);$('counter').textContent=`筛选后 ${filtered.length} 条 · 第 ${page+1}/${pages} 页`;$('pageInfo').textContent=filtered.length?`显示 ${begin+1}–${begin+visible.length} / ${filtered.length}`:'没有匹配样本';$('noResults').hidden=visible.length>0;$('tbody').innerHTML=visible.map(row=>{const delta=row.split==='pos'?`${row.p2_errors} − ${row.v5_errors} = <strong>${row.delta_errors>=0?'+':''}${row.delta_errors}</strong>`:(row.p2_text?'P2 误接受':'P2 正确拒识');const wake=`bank ${row.wake_bank_size} · 全局轨 ${row.wake_global_track_count}<span class="small">最大覆盖 ${num(row.wake_max_coverage,3)} / 阈值 0.600</span>`;const path=`${badge(row.target_path_state,row.target_path_state==='confident'?'green':row.target_path_state==='ambiguous'?'amber':'red')}<span class="small">本地轨 ${row.local_track_count} · 窗口 ${row.window_count} · 全局人数 ${row.estimated_global_speaker_count}</span><span class="small">最大目标相似度 ${num(row.max_target_similarity,3)}</span>`;return `<tr class="row-${row.delta_errors>0?'bad':'good'}"><td><button class="id-button" data-open="${row.row_id}">${row.row_id}</button><span class="small">原 ID ${esc(row.original_id)} · ${num(row.duration,2)}s</span></td><td>${badge(row.stage_label,row.stage==='p2_nonempty'?'green':'red')}<span class="small">${esc(row.reason_label)}</span></td><td>${wake}</td><td>${path}</td><td class="text-cell">${text(row.reference)}</td><td class="text-cell">${text(row.v5_text)}<span class="small">${row.v5_errors} 字错误</span></td><td class="text-cell metric-${row.delta_errors>0?'bad':row.delta_errors<0?'good':'mid'}">${text(row.p2_text)}<span class="small">${row.p2_errors} 字错误</span></td><td>${delta}</td><td class="text-cell">${text(row.best_text)}<span class="small">${esc(row.best_candidate_name)} · ${row.best_errors} 错误</span></td><td><button class="button" data-open="${row.row_id}">详情 / 听音频</button></td></tr>`;}).join('');document.querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>openDetail(b.dataset.open));}
function audioBox(label,url,note=''){return `<div class="audio-box"><strong>${esc(label)}</strong>${note?`<span class="small">${esc(note)}</span>`:''}${url?`<audio controls preload="none" src="${esc(url)}"></audio>`:'<span class="small">未生成</span>'}</div>`;}
function metricClass(row,errors){if(row.split==='neg')return errors?'metric-bad':'metric-good';if(errors===0)return'metric-good';const n=Math.max(1,[...row.reference].length),r=errors/n;return r<=.3?'metric-good':r<=.7?'metric-mid':'metric-bad';}
function qwenEvents(row){const events=[];row.qwen.overlap.forEach(x=>events.push({stage:'重叠簇选择',id:x.request_id||'未调用',decision:x.selected_id||x.response?.decision||'',parse:x.parse_status||x.response?.parse_status||'',detail:x}));row.qwen.binary.forEach(x=>events.push({stage:'二元 keep/reject',id:x.request_id||'',decision:`${x.candidate_id}: ${x.decision}${x.effective_keep?' → keep':' → reject'}`,parse:x.parse_status||'',detail:x}));const f=row.qwen.final||{};events.push({stage:'最终选择',id:f.request_id||'未调用',decision:f.selected_id||f.response?.decision||'',parse:f.parse_status||f.response?.parse_status||'',detail:f});return events;}
function openDetail(rowId){const row=ROWS.find(x=>x.row_id===rowId);if(!row)return;currentRowId=rowId;const ann=annotations[rowId]||{};$('detailTitle').textContent=`${row.row_id} · 原 ID ${row.original_id}`;$('detailSub').textContent=`${row.split==='pos'?'正样本':'负样本'} · 唤醒词 ${row.wake_text} · ${row.duration.toFixed(2)} 秒 · ${row.stage_label}`;const recon=row.reconstructions.map(x=>audioBox(`${x.lineage.toUpperCase()} ${x.rank} 重建目标轨`,x.url,`score ${num(x.path_score,3)} · 连续支持 ${x.support}`)).join('');const candidateRows=row.candidate_rows.map(c=>{const flags=[c.id==='B0_v5_frozen'?'<span class="flag">V5</span>':'',c.id===BUILD.primary_candidate?'<span class="flag">P2</span>':'',c.id===row.best_candidate?'<span class="flag">14 候选后验最优</span>':''].join('');return `<tr class="${c.id===BUILD.primary_candidate?'focus ':''}${c.id===row.best_candidate?'best':''}"><td><strong>${esc(c.name)}</strong><span class="small">${esc(c.id)}</span>${flags}</td><td class="text-cell ${metricClass(row,c.errors)}">${text(c.text)}</td><td>${row.split==='pos'?`${c.errors} 字错误`:(c.text?'误接受':'正确为空')}</td><td>${c.delta_vs_v5>=0?'+':''}${c.delta_vs_v5}</td><td>${esc(c.change_category)}</td></tr>`;}).join('');const wakeRows=row.wake_tracks.length?row.wake_tracks.map(t=>`<tr class="${t.eligible?'':'failed'}"><td>${esc(t.global_id)}</td><td>${text(t.asr_text)}<span class="small">${esc(t.asr_status)}</span></td><td>${num(t.coverage,3)} ${t.coverage>=BUILD.thresholds.wake_phrase_coverage_minimum?badge('通过','green'):badge('未通过','red')}</td><td>${num(t.stability,3)} ${t.stability>=BUILD.thresholds.wake_speaker_stability_minimum?badge('通过','green'):badge('未通过','red')}</td><td>${num(t.score,3)}</td><td>${num(t.active_duration,2)}s</td><td>${t.eligible?badge('可注册','green'):badge('不注册','red')}</td></tr>`).join(''):'<tr><td colspan="7" class="empty">没有留下唤醒全局轨</td></tr>';const pathRows=row.path_variants.map(p=>`<tr><td><strong>${esc(p.id)}</strong></td><td>${p.accepted?badge('接受','green'):badge('拒绝','red')} ${p.ambiguous?badge('歧义','amber'):''}</td><td>${num(p.top_score,3)}</td><td>${num(p.path_margin,3)}</td><td>${p.persistent_support_windows}</td><td>${p.estimated_global_speaker_count||'—'}</td><td class="text-cell">${esc((p.states||[]).map(x=>x||'OFF').join(' → '))}</td></tr>`).join('');const nodeRows=row.node_diagnostics.length?row.node_diagnostics.map(n=>`<tr class="${n.valid?'':'failed'}"><td>${esc(n.node_id)}</td><td>${num(n.target_similarity,3)}</td><td>${num(n.interferer_similarity,3)}</td><td>${num(n.score,3)}</td><td>${n.valid?badge('有效','green'):badge('拒绝','red')}</td></tr>`).join(''):'<tr><td colspan="5" class="empty">没有命令节点</td></tr>';const asrRows=row.asr_candidates.length?row.asr_candidates.map(c=>`<tr><td>${esc(c.candidate_id)}</td><td>${text(c.text)}</td><td>${esc(c.status)}</td><td>${(c.guard_flags||[]).length?esc(c.guard_flags.join(', ')):badge('无守卫告警','green')}</td><td>${esc(c.request_id)}</td></tr>`).join(''):'<tr><td colspan="5" class="empty">目标路径未生成 ASR 候选</td></tr>';const qRows=qwenEvents(row).map(e=>`<tr><td>${esc(e.stage)}</td><td>${esc(e.id)}</td><td>${text(e.decision)}</td><td>${esc(e.parse)}</td><td><details><summary>请求/响应元数据</summary><pre>${esc(JSON.stringify(e.detail,null,2))}</pre></details></td></tr>`).join('');const reasonClass=row.stage==='p2_nonempty'?'reason-box good':'reason-box';$('detailBody').innerHTML=`<div class="${reasonClass}"><strong>${esc(row.reason_label)}</strong><br>${esc(row.reason_explanation)}</div><div class="quick-grid"><div class="quick"><strong>参考 / 类别</strong>${text(row.reference)}<span class="small">${row.split}</span></div><div class="quick"><strong>V5</strong>${text(row.v5_text)}<span class="small">${row.v5_errors} 错误</span></div><div class="quick ${metricClass(row,row.p2_errors)}"><strong>P2</strong>${text(row.p2_text)}<span class="small">${row.p2_errors} 错误 · Δ ${row.delta_errors>=0?'+':''}${row.delta_errors}</span></div><div class="quick"><strong>唤醒注册</strong>bank ${row.wake_bank_size}<span class="small">全局轨 ${row.wake_global_track_count} · 最大覆盖 ${num(row.wake_max_coverage,3)}</span></div><div class="quick"><strong>命令路径</strong>${badge(row.target_path_state,row.acoustic_accepted?'green':'red')}<span class="small">相似度 ${num(row.max_target_similarity,3)} · 支持 ${row.path_support}</span></div><div class="quick"><strong>在线复杂度</strong>${row.window_count} 窗口 · ${row.estimated_global_speaker_count} 人<span class="small">${row.long_audio?'长音频 > 4.5s':'非长音频'}</span></div></div><div class="audio-grid">${audioBox('原始唤醒音频',row.wake_audio,`唤醒词：${row.wake_text}`)}${audioBox('原始命令音频',row.command_audio,`${row.duration.toFixed(2)} 秒`)}${recon||audioBox('A2 重建目标轨','','声学路径未生成')}</div><section class="subsection"><h3>14 个封存候选逐条对照</h3><div class="scroll"><table class="detail-table"><thead><tr><th>候选</th><th>输出文字</th><th>本条结果</th><th>相对 V5</th><th>变化类别</th></tr></thead><tbody>${candidateRows}</tbody></table></div></section><section class="subsection"><h3>① 唤醒注册：为什么有/没有 target bank</h3><div class="scroll"><table class="detail-table"><thead><tr><th>全局轨</th><th>唤醒 ASR</th><th>覆盖率 / 0.6</th><th>稳定度 / 0.4</th><th>综合分</th><th>活动时长</th><th>结论</th></tr></thead><tbody>${wakeRows}</tbody></table></div></section><section class="subsection"><h3>② 命令目标路径：A1 / A2 / A3</h3><div class="scroll"><table class="detail-table"><thead><tr><th>路径</th><th>状态</th><th>Top1 分数</th><th>Top1-Top2 margin</th><th>连续窗口</th><th>全局人数</th><th>状态序列</th></tr></thead><tbody>${pathRows}</tbody></table></div><details><summary>A2 节点相似度明细</summary><div class="scroll"><table class="detail-table"><thead><tr><th>节点</th><th>目标相似度 / 0.45</th><th>干扰人相似度</th><th>扣减后分数</th><th>规则结论</th></tr></thead><tbody>${nodeRows}</tbody></table></div></details></section><section class="subsection"><h3>③ 目标轨三路 ASR 与候选簇</h3><div class="scroll"><table class="detail-table"><thead><tr><th>候选 ID</th><th>文本</th><th>状态</th><th>文本守卫</th><th>请求 ID</th></tr></thead><tbody>${asrRows}</tbody></table></div><details><summary>假设簇结构</summary><pre>${esc(JSON.stringify(row.hypothesis_clusters,null,2))}</pre></details></section><section class="subsection"><h3>④ Qwen 重叠选择、二元门与最终选择</h3><div class="scroll"><table class="detail-table"><thead><tr><th>阶段</th><th>请求 ID</th><th>决定</th><th>解析状态</th><th>证据</th></tr></thead><tbody>${qRows}</tbody></table></div></section><section class="annotation"><label class="field"><label>人工归因</label><select id="manualReason"><option value="">未判断</option><option>唤醒分离没有有效轨</option><option>唤醒词 ASR/覆盖率失败</option><option>目标注册身份可能污染</option><option>命令轨目标相似度不足</option><option>长音频连续路径断裂</option><option>干扰人抑制误杀目标</option><option>目标轨 ASR 文本错误</option><option>Qwen 二元门过度拒绝</option><option>Qwen 最终选择错误</option><option>候选池/文本守卫问题</option><option>标签或样本异常</option><option>其他</option></select></label><label class="field"><label>试听备注</label><textarea id="manualNote" placeholder="记录真正听到的目标说话人、干扰人、阶段判断……"></textarea></label><label class="check"><input id="reviewed" type="checkbox">已人工复核</label></section><details><summary>本条压缩诊断 JSON</summary><pre>${esc(JSON.stringify({stage:row.stage,reason:row.reason,wake_tracks:row.wake_tracks,path_variants:row.path_variants,node_diagnostics:row.node_diagnostics,asr_candidates:row.asr_candidates,qwen:row.qwen},null,2))}</pre></details><div class="footer">人工标注仅保存在当前浏览器 localStorage；请用页面顶部“导出人工标注”保存为 JSON。</div>`;$('manualReason').value=ann.reason||'';$('manualNote').value=ann.note||'';$('reviewed').checked=Boolean(ann.reviewed);const save=()=>{annotations[rowId]={reason:$('manualReason').value,note:$('manualNote').value,reviewed:$('reviewed').checked,updated_at:new Date().toISOString()};localStorage.setItem(STORAGE_KEY,JSON.stringify(annotations));};$('manualReason').onchange=save;$('manualNote').oninput=save;$('reviewed').onchange=save;if(!$('detailDialog').open)$('detailDialog').showModal();}
function movePage(delta){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(pages-1,page+delta));renderTable();scrollTo({top:0,behavior:'smooth'});}
function moveDetail(delta){const index=filtered.findIndex(x=>x.row_id===currentRowId);if(index<0||!filtered.length)return;openDetail(filtered[(index+delta+filtered.length)%filtered.length].row_id);}
function reset(){['search','stage','reason','split','delta','path','special'].forEach(id=>$(id).value='');$('sort').value='harm';$('positiveOnly').checked=true;applyFilters();}
function exportAnnotations(){const payload={schema_version:1,purpose:'R2_A_POSTHOC_DIAGNOSTIC_HUMAN_ATTRIBUTION_ONLY',exported_at:new Date().toISOString(),build_receipt_sha256:BUILD.receipt_source_sha256,annotations};const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=`multitrack_r2_error_annotations_${new Date().toISOString().slice(0,10)}.json`;document.body.appendChild(a);a.click();a.remove();$('exportStatus').textContent=`已生成 ${Object.keys(annotations).length} 条人工标注 JSON`;setTimeout(()=>URL.revokeObjectURL(url),2000);}
renderSummary();renderCandidateOverview();fillOptions();['stage','reason','split','delta','path','special','sort','pageSize','positiveOnly'].forEach(id=>$(id).onchange=()=>applyFilters());let timer;$('search').oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>applyFilters(),120);};$('reset').onclick=reset;$('export').onclick=exportAnnotations;$('prev').onclick=$('prevBottom').onclick=()=>movePage(-1);$('next').onclick=$('nextBottom').onclick=()=>movePage(1);$('detailPrev').onclick=()=>moveDetail(-1);$('detailNext').onclick=()=>moveDetail(1);$('closeDialog').onclick=()=>$('detailDialog').close();$('detailDialog').addEventListener('click',event=>{if(event.target===$('detailDialog'))$('detailDialog').close();});applyFilters();
</script>
</body>
</html>
'''


def main() -> None:
    rows, summary, extras = build_rows()
    source_files: dict[str, Path] = extras.pop("source_files")
    sources = {
        name: {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        for name, path in source_files.items()
    }
    build = {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "R2_A_POSTHOC_DIAGNOSTIC_ONLY_NO_ONLINE_FEEDBACK",
        "status": "BUILT_FROM_ALL_14_VERIFIED_SEALS_AND_ONE_SHOT_A_EVALUATION",
        "primary_candidate": P2,
        "formal_default": "v5_post_block",
        "formal_default_modified": False,
        "summary": summary,
        "git": git_state(),
        "sources": sources,
        "receipt_source_sha256": sources["total_evaluation"]["sha256"],
        **extras,
    }
    rows_json = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    build_json = json.dumps(build, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    names_json = json.dumps(CANDIDATES, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    stages_json = json.dumps(STAGE_LABELS, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    reasons_json = json.dumps(REASON_LABELS, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (
        HTML_TEMPLATE.replace("__ROWS__", rows_json)
        .replace("__BUILD__", build_json)
        .replace("__CANDIDATE_NAMES__", names_json)
        .replace("__STAGE_LABELS__", stages_json)
        .replace("__REASON_LABELS__", reasons_json)
    )
    atomic_write(OUTPUT_HTML, html)
    build["output"] = {"path": str(OUTPUT_HTML), "sha256": sha256_file(OUTPUT_HTML), "bytes": OUTPUT_HTML.stat().st_size}
    atomic_write(OUTPUT_RECEIPT, json.dumps(build, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": build["output"], "receipt": str(OUTPUT_RECEIPT), "summary": summary, "audio": build["audio_mirror"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
