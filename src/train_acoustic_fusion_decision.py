from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_block import unique_char_ratio
from .post_asr_router import fit_router
from .post_asr_router import to_bool
from .post_asr_router import to_float


FEATURE_NAMES = [
    "speaker_score",
    "decision_speaker_score",
    "calibrated_model_score",
    "domain_score",
    "domain_grammar_score",
    "text_len",
    "raw_text_len",
    "unique_char_ratio",
    "raw_unique_char_ratio",
    "cmd_duration_s",
    "cmd_speech_ratio",
    "cmd_snr_db",
    "segment_mean_score",
    "segment_max_score",
    "segment_top2_mean_score",
    "segment_kept_ratio",
    "post_asr_blocked_num",
    "f0_similarity",
    "hnr_similarity",
    "noise_floor_flag_num",
    "cmd_spectral_flatness_mean",
    "cmd_spectral_centroid_mean_hz",
    "cmd_zero_crossing_rate_mean",
    "cmd_f0_voiced_ratio",
    "cmd_hnr_mean_db",
    "kws_snr_db",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline V11 acoustic-fusion decision OOF evaluation on full-A V5 rows."
    )
    parser.add_argument("--features-csv", default="outputs/v11_full_a_v5_acoustic_features.csv")
    parser.add_argument("--pos-output", default="outputs/v11_acoustic_fusion_oof_pos_errors.csv")
    parser.add_argument("--neg-output", default="outputs/v11_acoustic_fusion_oof_neg_errors.csv")
    parser.add_argument("--pareto-output", default="outputs/v11_acoustic_fusion_oof_pareto.csv")
    parser.add_argument("--summary-json", default="outputs/v11_acoustic_fusion_summary.json")
    parser.add_argument("--summary-md", default="docs/v11_acoustic_fusion_results.md")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=202615)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--max-train-cer", type=float, default=0.402019)
    parser.add_argument("--min-train-rr", type=float, default=0.930380)
    parser.add_argument("--threshold-min", type=float, default=0.02)
    parser.add_argument("--threshold-max", type=float, default=0.98)
    parser.add_argument("--threshold-steps", type=int, default=97)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def is_positive(row: dict[str, str]) -> bool:
    return str(row.get("split") or "").strip().lower() == "pos"


def is_negative(row: dict[str, str]) -> bool:
    return str(row.get("split") or "").strip().lower() == "neg"


def text_len(text: str) -> float:
    return float(len(normalize_text(text)))


def candidate_text(row: dict[str, str]) -> str:
    content = row.get("content") or ""
    if normalize_text(content):
        return content
    return row.get("raw_asr_text") or ""


def feature_map(row: dict[str, str]) -> dict[str, float]:
    content = row.get("content") or ""
    raw = row.get("raw_asr_text") or content
    return {
        "speaker_score": to_float(row.get("speaker_score"), default=0.0),
        "decision_speaker_score": to_float(row.get("decision_speaker_score"), default=0.0),
        "calibrated_model_score": to_float(row.get("calibrated_model_score"), default=0.0),
        "domain_score": to_float(row.get("domain_score"), default=0.0),
        "domain_grammar_score": to_float(row.get("domain_grammar_score"), default=0.0),
        "text_len": text_len(content),
        "raw_text_len": text_len(raw),
        "unique_char_ratio": unique_char_ratio(content),
        "raw_unique_char_ratio": unique_char_ratio(raw),
        "cmd_duration_s": to_float(row.get("cmd_duration_s"), default=0.0),
        "cmd_speech_ratio": to_float(row.get("cmd_speech_ratio"), default=0.0),
        "cmd_snr_db": to_float(row.get("cmd_snr_db"), default=0.0),
        "segment_mean_score": to_float(row.get("segment_mean_score"), default=-1.0),
        "segment_max_score": to_float(row.get("segment_max_score"), default=-1.0),
        "segment_top2_mean_score": to_float(row.get("segment_top2_mean_score"), default=-1.0),
        "segment_kept_ratio": to_float(row.get("segment_kept_ratio"), default=0.0),
        "post_asr_blocked_num": 1.0 if to_bool(row.get("post_asr_blocked")) else 0.0,
        "f0_similarity": to_float(row.get("f0_similarity"), default=0.0),
        "hnr_similarity": to_float(row.get("hnr_similarity"), default=0.0),
        "noise_floor_flag_num": 1.0 if to_bool(row.get("noise_floor_flag")) else 0.0,
        "cmd_spectral_flatness_mean": to_float(row.get("cmd_spectral_flatness_mean"), default=0.0),
        "cmd_spectral_centroid_mean_hz": to_float(row.get("cmd_spectral_centroid_mean_hz"), default=0.0),
        "cmd_zero_crossing_rate_mean": to_float(row.get("cmd_zero_crossing_rate_mean"), default=0.0),
        "cmd_f0_voiced_ratio": to_float(row.get("cmd_f0_voiced_ratio"), default=0.0),
        "cmd_hnr_mean_db": to_float(row.get("cmd_hnr_mean_db"), default=0.0),
        "kws_snr_db": to_float(row.get("kws_snr_db"), default=0.0),
    }


def feature_matrix(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([[feature_map(row)[name] for name in FEATURE_NAMES] for row in rows], dtype=np.float64)


def fold_for(row_id: str, folds: int, seed: int) -> int:
    digest = hashlib.sha1(f"{seed}:{row_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def split_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    return [row for row in rows if is_positive(row)], [row for row in rows if is_negative(row)]


def total_ref_chars(rows: list[dict[str, str]]) -> int:
    total = 0
    for row in rows:
        if is_positive(row):
            _, chars = cer_counts(row.get("label") or "", "")
            total += chars
    return total


def target_and_weight(row: dict[str, str], total_ref: int, neg_rows: int) -> tuple[int, float] | None:
    accept_text = candidate_text(row)
    if not normalize_text(accept_text):
        return None
    if is_positive(row):
        label = row.get("label") or ""
        accept_edits, _ = cer_counts(label, accept_text)
        reject_edits, chars = cer_counts(label, "")
        if chars <= 0:
            return None
        target = 1 if accept_edits < reject_edits else 0
        weight = 0.4 * abs(reject_edits - accept_edits) / max(total_ref, 1)
    else:
        target = 0
        weight = 0.4 / max(neg_rows, 1)
    if weight <= 0.0:
        return None
    return target, weight


def training_arrays(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]]]:
    total_ref = total_ref_chars(rows)
    neg_rows = sum(1 for row in rows if is_negative(row))
    selected: list[dict[str, str]] = []
    targets: list[int] = []
    weights: list[float] = []
    for row in rows:
        target = target_and_weight(row, total_ref, neg_rows)
        if target is None:
            continue
        y, weight = target
        selected.append(row)
        targets.append(y)
        weights.append(weight)
    if not selected:
        return (
            np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            selected,
        )
    x = feature_matrix(selected)
    y = np.asarray(targets, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mean_weight = float(w.mean()) if w.size else 1.0
    if mean_weight > 0.0:
        w = w / mean_weight
    return x, y, w, selected


def apply_threshold(rows: list[dict[str, str]], probabilities: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row, probability in zip(rows, probabilities):
        accept = bool(float(probability) >= threshold and normalize_text(candidate_text(row)))
        text = candidate_text(row) if accept else ""
        out = dict(row)
        out["v11_candidate_text"] = candidate_text(row)
        out["v11_accept_probability"] = f"{float(probability):.8f}"
        out["v11_threshold"] = f"{threshold:.8f}"
        out["v11_decision"] = "accept_candidate" if accept else "reject_empty"
        out["v11_profile"] = "v11_acoustic_fusion_oof"
        out["pre_v11_content"] = row.get("content") or ""
        out["content"] = text
        out["rejected"] = "False" if accept else "True"
        if is_positive(row):
            edits, chars = cer_counts(row.get("label") or "", text)
            out["cer"] = f"{(edits / max(chars, 1)):.6f}"
        else:
            out["cer"] = ""
        output.append(out)
    return output


def metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    pos, neg = split_rows(rows)
    edits = 0
    ref_chars = 0
    false_rejects = 0
    for row in pos:
        edit, chars = cer_counts(row.get("label") or "", row.get("content") or "")
        edits += edit
        ref_chars += chars
        if not normalize_text(row.get("content") or ""):
            false_rejects += 1
    false_accepts = sum(1 for row in neg if normalize_text(row.get("content") or ""))
    cer_value = edits / max(ref_chars, 1)
    rr_value = 1.0 - false_accepts / max(len(neg), 1)
    return {
        "pos_rows": len(pos),
        "neg_rows": len(neg),
        "edits": edits,
        "ref_chars": ref_chars,
        "cer": cer_value,
        "rr": rr_value,
        "quality": 0.4 * (1.0 - cer_value) + 0.4 * rr_value,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
    }


def threshold_grid(args: argparse.Namespace) -> np.ndarray:
    return np.linspace(args.threshold_min, args.threshold_max, max(args.threshold_steps, 2))


def choose_threshold(
    train_rows: list[dict[str, str]],
    train_probs: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, dict[str, Any], bool]:
    best_any: tuple[float, dict[str, Any]] | None = None
    best_constrained: tuple[float, dict[str, Any]] | None = None
    for threshold in threshold_grid(args):
        candidate = apply_threshold(train_rows, train_probs, float(threshold))
        score = metrics(candidate)
        item = (float(threshold), score)
        if best_any is None or score["quality"] > best_any[1]["quality"]:
            best_any = item
        if score["cer"] <= args.max_train_cer and score["rr"] >= args.min_train_rr:
            if best_constrained is None or score["quality"] > best_constrained[1]["quality"]:
                best_constrained = item
    if best_constrained is not None:
        return best_constrained[0], best_constrained[1], True
    assert best_any is not None
    return best_any[0], best_any[1], False


def pareto_rows(rows: list[dict[str, str]], probabilities: np.ndarray, args: argparse.Namespace) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for threshold in threshold_grid(args):
        scored = metrics(apply_threshold(rows, probabilities, float(threshold)))
        output.append({"threshold": f"{float(threshold):.8f}", **{key: f"{value:.8f}" if isinstance(value, float) else value for key, value in scored.items()}})
    output.sort(key=lambda row: (-float(row["quality"]), float(row["threshold"])))
    return output


def top_weights(fold_models: list[Any], limit: int = 12) -> list[dict[str, Any]]:
    if not fold_models:
        return []
    coefs = np.asarray([model.weights[1:] for model in fold_models if getattr(model, "weights", None) is not None])
    if coefs.size == 0:
        return []
    mean_abs = np.mean(np.abs(coefs), axis=0)
    mean_signed = np.mean(coefs, axis=0)
    order = np.argsort(-mean_abs)
    return [
        {
            "feature": FEATURE_NAMES[int(index)],
            "mean_abs_weight": float(mean_abs[int(index)]),
            "mean_signed_weight": float(mean_signed[int(index)]),
        }
        for index in order[:limit]
    ]


def render_summary(path: str | Path, summary: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# XH-202615 V11 声学融合判决器离线结果")
    lines.append("")
    lines.append("本文档汇总 `python -m src.train_acoustic_fusion_decision` 的 full-A 5 折 OOF 结果。V11 目前只是离线候选，不接入 `run_final.ps1`，也不修改 `v5_post_block` 默认阈值。")
    lines.append("")
    lines.append("## 1. 输入与边界")
    lines.append("")
    lines.append(f"- 输入特征：`{summary['features_csv']}`")
    lines.append("- 候选文本：当前 V5 已接受样本使用 `content`；V5 拒识样本使用 `raw_asr_text` 作为可救援文本。")
    lines.append("- 决策任务：只决定接受候选文本或输出空串拒识。")
    lines.append("- 推理特征不使用 `label`、`cer`、`ref_chars`；这些字段只用于离线 OOF 监督和指标计算。")
    lines.append("")
    lines.append("## 2. 指标")
    lines.append("")
    lines.append("| Profile | CER | RR | 近似 A 分 | 正样本误拒 | 负样本误接受 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in ["baseline_v5", "v11_oof"]:
        item = summary[name]
        lines.append(
            f"| {name} | {item['cer']:.6f} | {item['rr']:.6f} | {item['quality']:.6f} | {item['false_rejects']} | {item['false_accepts']} |"
        )
    lines.append("")
    lines.append("## 3. Fold 阈值")
    lines.append("")
    lines.append("| Fold | Threshold | Train CER | Train RR | Train quality | Constraint met |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | --- |")
    for fold in summary["folds"]:
        train = fold["train_metric"]
        lines.append(
            f"| {fold['fold']} | {fold['threshold']:.6f} | {train['cer']:.6f} | {train['rr']:.6f} | {train['quality']:.6f} | {fold['constraint_met']} |"
        )
    lines.append("")
    lines.append("## 4. 权重提示")
    lines.append("")
    lines.append("| Feature | Mean abs weight | Mean signed weight |")
    lines.append("| --- | ---: | ---: |")
    for item in summary["top_weights"]:
        lines.append(f"| {item['feature']} | {item['mean_abs_weight']:.6f} | {item['mean_signed_weight']:.6f} |")
    lines.append("")
    lines.append("## 5. 判断")
    lines.append("")
    if summary["v11_oof"]["quality"] > summary["baseline_v5"]["quality"]:
        lines.append("- V11 OOF 质量分高于 V5，但仍需 paired 显著性和独立 stress 验证，不能直接替换默认。")
    else:
        lines.append("- V11 OOF 未超过 V5，当前只能作为分析特征，不应替换默认。")
    lines.append("- 下一步若继续推进，只能在相同 A manifest 上补 paired bootstrap/McNemar，并在 stress 集复核。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_csv(args.features_csv)
    if not rows:
        raise ValueError("features CSV is empty")
    folds = np.asarray([fold_for(row.get("id") or str(index), args.folds, args.seed) for index, row in enumerate(rows)])
    oof_prob = np.zeros(len(rows), dtype=np.float64)
    oof_threshold = np.zeros(len(rows), dtype=np.float64)
    fold_details: list[dict[str, Any]] = []
    fold_models: list[Any] = []

    for fold in range(args.folds):
        train_indices = np.where(folds != fold)[0]
        valid_indices = np.where(folds == fold)[0]
        train_rows = [rows[int(index)] for index in train_indices]
        valid_rows = [rows[int(index)] for index in valid_indices]
        x_train, y_train, w_train, selected_train = training_arrays(train_rows)
        fit = fit_router(x_train, y_train, w_train, FEATURE_NAMES, l2=args.l2)
        fold_models.append(fit.model)
        train_probs = fit.model.predict_proba(feature_matrix(train_rows))
        threshold, train_metric, constraint_met = choose_threshold(train_rows, train_probs, args)
        valid_probs = fit.model.predict_proba(feature_matrix(valid_rows))
        oof_prob[valid_indices] = valid_probs
        oof_threshold[valid_indices] = threshold
        fold_details.append(
            {
                "fold": fold,
                "train_rows": len(train_rows),
                "valid_rows": len(valid_rows),
                "selected_train_examples": len(selected_train),
                "fit_iterations": fit.iterations,
                "weighted_positive_rate": fit.weighted_positive_rate,
                "threshold": threshold,
                "train_metric": train_metric,
                "constraint_met": constraint_met,
            }
        )

    oof_rows: list[dict[str, Any]] = []
    for fold in range(args.folds):
        valid_indices = np.where(folds == fold)[0]
        valid_rows = [rows[int(index)] for index in valid_indices]
        applied = apply_threshold(valid_rows, oof_prob[valid_indices], float(oof_threshold[valid_indices][0]))
        for row in applied:
            row["v11_fold"] = str(fold)
        oof_rows.extend(applied)
    oof_rows.sort(key=lambda row: (row.get("split") != "pos", row.get("id") or ""))

    pos_rows, neg_rows = split_rows(oof_rows)
    write_csv(args.pos_output, pos_rows)
    write_csv(args.neg_output, neg_rows)
    pareto = pareto_rows(rows, oof_prob, args)
    write_csv(args.pareto_output, pareto)

    baseline = metrics(rows)
    v11 = metrics(oof_rows)
    summary = {
        "schema_version": 1,
        "features_csv": args.features_csv,
        "pos_output": args.pos_output,
        "neg_output": args.neg_output,
        "pareto_output": args.pareto_output,
        "folds": fold_details,
        "baseline_v5": baseline,
        "v11_oof": v11,
        "top_weights": top_weights(fold_models),
        "feature_names": FEATURE_NAMES,
        "constraints": {
            "max_train_cer": args.max_train_cer,
            "min_train_rr": args.min_train_rr,
        },
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_summary(args.summary_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
