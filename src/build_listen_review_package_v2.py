from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any, Iterable


DEFAULT_POS_CSV = "outputs/pos_v5_post_block_online_full_errors.csv"
DEFAULT_NEG_CSV = "outputs/neg_v5_post_block_online_full_errors.csv"
DEFAULT_DATASET_ROOT = "datasetA"
DEFAULT_OUTPUT_DIR = "outputs/listen_review_package_v2"

INVALID_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|\r\n\t]+')
WHITESPACE = re.compile(r"\s+")

CATEGORIES = {
    "v5_false_rejected_positive": {
        "action": "V5误拒正样本",
        "directory": "01_V5误拒正样本",
        "prefix": "P",
    },
    "accepted_asr_error_positive": {
        "action": "已接受但ASR错误正样本",
        "directory": "02_已接受但ASR错误正样本",
        "prefix": "A",
    },
    "true_false_accept_negative": {
        "action": "真实false_accept负样本",
        "directory": "03_真实false_accept负样本",
        "prefix": "F",
    },
    "borderline_correct_reject_negative": {
        "action": "临界正确拒识负样本",
        "directory": "04_临界正确拒识负样本",
        "prefix": "B",
    },
    "blind_control": {
        "action": "盲听对照",
        "directory": "05_盲听对照",
        "prefix": "BL",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按固定五类配额生成 XH-202615 V5 人工试听复核包。"
    )
    parser.add_argument("--pos-csv", default=DEFAULT_POS_CSV)
    parser.add_argument("--neg-csv", default=DEFAULT_NEG_CSV)
    parser.add_argument(
        "--frozen-v5-replay",
        default="",
        help="optional frozen V5 identity replay CSV used for final decision/text/CER fields",
    )
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--package-version", default="v2")
    parser.add_argument("--seed", type=int, default=202615)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def replay_key(row: dict[str, str]) -> tuple[str, str]:
    if row.get("id"):
        value = sample_id(row)
        path = Path(value)
        return (str(row.get("split") or path.parent.name).lower(), path.stem.removeprefix("cmd_"))
    return (str(row.get("split") or "").lower(), str(row.get("original_id") or ""))


def apply_frozen_v5_replay(
    rows: list[dict[str, str]], frozen_rows: list[dict[str, str]]
) -> list[dict[str, str]]:
    frozen_by_key = {replay_key(row): row for row in frozen_rows}
    if len(frozen_by_key) != len(frozen_rows):
        raise RuntimeError("冻结 V5 replay 存在重复样本 key")

    overlaid: list[dict[str, str]] = []
    for source_row in rows:
        key = replay_key(source_row)
        frozen = frozen_by_key.get(key)
        if frozen is None:
            raise RuntimeError(f"当前 V5 CSV 在冻结 replay 中缺少样本：{source_row.get('id')}")
        if not as_bool(frozen.get("same_decision")):
            raise RuntimeError(f"冻结 V5 replay identity 失败：{source_row.get('id')}")

        row = dict(source_row)
        row["rejected"] = frozen.get("baseline_rejected") or "True"
        row["content"] = frozen.get("baseline_text") or ""
        row["label"] = frozen.get("reference_text") or ""
        ref_chars = sum(1 for char in row["label"] if not char.isspace())
        row["ref_chars"] = str(ref_chars)
        if (row.get("split") or "").lower() == "pos" and ref_chars:
            errors = safe_int(frozen.get("baseline_errors"))
            row["cer"] = str(errors / ref_chars)
        else:
            row["cer"] = ""
        row["frozen_v5_errors"] = frozen.get("baseline_errors") or ""
        overlaid.append(row)
    return overlaid


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def sanitize_filename(value: str, *, fallback: str, max_len: int) -> str:
    text = INVALID_FILENAME_CHARS.sub("_", value or "")
    text = WHITESPACE.sub("_", text).strip(" ._")
    if not text:
        text = fallback
    if len(text) > max_len:
        text = text[:max_len].rstrip(" ._")
    return text or fallback


def sample_id(row: dict[str, str]) -> str:
    return (row.get("id") or row.get("sample_id") or "").replace("\\", "/")


def source_stem(row: dict[str, str]) -> str:
    value = sample_id(row)
    path = Path(value)
    split = path.parent.name or row.get("split") or "sample"
    return sanitize_filename(f"{split}_{path.stem}", fallback="sample", max_len=28)


def blind_source_stem(row: dict[str, str]) -> str:
    value = sample_id(row)
    return sanitize_filename(Path(value).stem, fallback="sample", max_len=20)


def resolve_cmd_path(row: dict[str, str], dataset_root: Path) -> Path:
    value = (row.get("asr_audio") or row.get("audio_path") or "").replace("\\", "/")
    if value:
        candidate = Path(value)
        if candidate.exists():
            return candidate
    return dataset_root / sample_id(row)


def resolve_kws_path(row: dict[str, str], dataset_root: Path) -> Path:
    value = (row.get("kws_audio_path") or "").replace("\\", "/")
    if value:
        candidate = Path(value)
        if candidate.exists():
            return candidate
    command_path = Path(sample_id(row))
    kws_name = command_path.name
    if kws_name.startswith("cmd_"):
        kws_name = "kws_" + kws_name[len("cmd_") :]
    return dataset_root / command_path.parent / kws_name


def row_error_chars(row: dict[str, str]) -> int:
    if str(row.get("frozen_v5_errors") or "").strip():
        return max(0, safe_int(row.get("frozen_v5_errors")))
    return max(0, round(as_float(row.get("cer")) * safe_int(row.get("ref_chars"))))


def row_has_raw_text(row: dict[str, str]) -> bool:
    return bool((row.get("raw_asr_text") or "").strip())


def speaker_band(row: dict[str, str]) -> str:
    score = as_float(row.get("speaker_score"))
    if score < 0.18:
        return "low"
    if score < 0.34:
        return "gray"
    return "high"


def select_false_rejected_positive(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    eligible = [row for row in rows if as_bool(row.get("rejected"))]
    quotas = [("low", 8), ("gray", 9), ("high", 8)]
    selected: list[dict[str, str]] = []
    for band, quota in quotas:
        group = [row for row in eligible if speaker_band(row) == band]
        group.sort(
            key=lambda row: (
                not row_has_raw_text(row),
                -as_float(row.get("speaker_score")),
                -as_float(row.get("segment_mean_score")),
                -as_float(row.get("cmd_snr_db")),
                -safe_int(row.get("ref_chars")),
                sample_id(row),
            )
        )
        selected.extend(group[:quota])
    if len(selected) < count:
        chosen_ids = {sample_id(row) for row in selected}
        remainder = [row for row in eligible if sample_id(row) not in chosen_ids]
        remainder.sort(
            key=lambda row: (
                not row_has_raw_text(row),
                -as_float(row.get("speaker_score")),
                -as_float(row.get("segment_mean_score")),
                -safe_int(row.get("ref_chars")),
                sample_id(row),
            )
        )
        selected.extend(remainder[: count - len(selected)])
    if len(selected) != count:
        raise RuntimeError(f"V5误拒正样本不足：需要 {count}，实际 {len(selected)}")
    return selected


def select_accepted_asr_errors(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    eligible = [
        row
        for row in rows
        if not as_bool(row.get("rejected")) and as_float(row.get("cer")) > 0
    ]
    eligible.sort(
        key=lambda row: (
            -row_error_chars(row),
            -as_float(row.get("cer")),
            -safe_int(row.get("ref_chars")),
            sample_id(row),
        )
    )
    if len(eligible) < count:
        raise RuntimeError(f"已接受但ASR错误正样本不足：需要 {count}，实际 {len(eligible)}")
    return eligible[:count]


def select_false_accept_negative(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    eligible = [row for row in rows if not as_bool(row.get("rejected"))]
    eligible.sort(
        key=lambda row: (
            -as_float(row.get("calibrated_model_score")),
            -as_float(row.get("speaker_score")),
            -as_float(row.get("segment_mean_score")),
            sample_id(row),
        )
    )
    if len(eligible) < count:
        raise RuntimeError(f"真实 false accept 负样本不足：需要 {count}，实际 {len(eligible)}")
    return eligible[:count]


def select_borderline_correct_reject_negative(
    rows: list[dict[str, str]], count: int, excluded: set[str]
) -> list[dict[str, str]]:
    eligible = [
        row
        for row in rows
        if as_bool(row.get("rejected")) and sample_id(row) not in excluded
    ]
    eligible.sort(
        key=lambda row: (
            -as_float(row.get("calibrated_model_score")),
            -as_float(row.get("speaker_score")),
            -as_float(row.get("segment_mean_score")),
            not row_has_raw_text(row),
            sample_id(row),
        )
    )
    if len(eligible) < count:
        raise RuntimeError(f"临界正确拒识负样本不足：需要 {count}，实际 {len(eligible)}")
    return eligible[:count]


def select_blind_controls(
    rows: list[dict[str, str]], count: int, excluded: set[str], seed: int
) -> list[dict[str, str]]:
    eligible = [
        row
        for row in rows
        if as_bool(row.get("rejected")) and sample_id(row) not in excluded
    ]
    # 盲听对照选低风险、正常拒识的负样本；答案不写入试听 CSV 或文件名。
    eligible.sort(
        key=lambda row: (
            as_float(row.get("calibrated_model_score")),
            as_float(row.get("speaker_score")),
            sample_id(row),
        )
    )
    pool_size = min(len(eligible), max(count * 20, 100))
    pool = eligible[:pool_size]
    rng = random.Random(seed)
    rng.shuffle(pool)
    selected: list[dict[str, str]] = []
    seen_wake: set[str] = set()
    for row in pool:
        wake = (row.get("kws_text") or "").strip()
        if wake in seen_wake and len(selected) + (pool_size - len(selected)) > count:
            continue
        selected.append(row)
        seen_wake.add(wake)
        if len(selected) == count:
            break
    if len(selected) < count:
        for row in eligible:
            if row not in selected:
                selected.append(row)
            if len(selected) == count:
                break
    if len(selected) != count:
        raise RuntimeError(f"盲听对照负样本不足：需要 {count}，实际 {len(selected)}")
    return selected


def copy_pair(
    row: dict[str, str],
    output_dir: Path,
    dataset_root: Path,
    category_key: str,
    number: int,
    *,
    blind: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    metadata = CATEGORIES[category_key]
    category_dir = output_dir / metadata["directory"]
    category_dir.mkdir(parents=True, exist_ok=True)
    sid = sample_id(row)
    expected = "空" if (row.get("split") or "").lower() == "neg" else (row.get("label") or "")
    prefix = f"{metadata['prefix']}{number:02d}"
    stem = blind_source_stem(row) if blind else source_stem(row)
    if blind:
        base = f"{prefix}-{metadata['action']}-匿名-{stem}"
    else:
        expected_short = sanitize_filename(expected, fallback="空", max_len=36)
        action_short = sanitize_filename(metadata["action"], fallback="试听", max_len=28)
        base = f"{prefix}-{action_short}-期望_{expected_short}-{stem}"
    cmd_dest = category_dir / f"{base}-cmd.wav"
    kws_dest = category_dir / f"{base}-kws.wav"
    cmd_src = resolve_cmd_path(row, dataset_root)
    kws_src = resolve_kws_path(row, dataset_root)
    missing: list[str] = []
    if cmd_src.exists():
        shutil.copy2(cmd_src, cmd_dest)
    else:
        missing.append(str(cmd_src))
    if kws_src.exists():
        shutil.copy2(kws_src, kws_dest)
    else:
        missing.append(str(kws_src))
    record = {
        "listen_id": prefix,
        "category": category_key,
        "action": metadata["action"],
        "expected_output": expected,
        "sample_id": sid,
        "split": row.get("split") or "",
        "kws_text": row.get("kws_text") or "",
        "reference_text": row.get("label") or "",
        "raw_asr_text": row.get("raw_asr_text") or "",
        "v5_final_text": row.get("content") or "",
        "cer": row.get("cer") or "",
        "estimated_error_chars": row_error_chars(row),
        "frozen_v5_errors": row.get("frozen_v5_errors") or "",
        "ref_chars": row.get("ref_chars") or "",
        "rejected": row.get("rejected") or "",
        "reason": row.get("reason") or "",
        "post_asr_blocked": row.get("post_asr_blocked") or "",
        "calibrated_model_score": row.get("calibrated_model_score") or "",
        "speaker_score": row.get("speaker_score") or "",
        "decision_speaker_score": row.get("decision_speaker_score") or "",
        "segment_mean_score": row.get("segment_mean_score") or "",
        "segment_max_score": row.get("segment_max_score") or "",
        "domain_score": row.get("domain_score") or "",
        "domain_reason": row.get("domain_reason") or "",
        "cmd_duration_s": row.get("cmd_duration_s") or "",
        "cmd_snr_db": row.get("cmd_snr_db") or "",
        "cmd_speech_ratio": row.get("cmd_speech_ratio") or "",
        "kws_duration_s": row.get("kws_duration_s") or "",
        "kws_snr_db": row.get("kws_snr_db") or "",
        "cmd_source": str(cmd_src),
        "kws_source": str(kws_src),
        "cmd_file": str(cmd_dest.relative_to(output_dir)) if cmd_dest.exists() else "",
        "kws_file": str(kws_dest.relative_to(output_dir)) if kws_dest.exists() else "",
        "missing_files": ";".join(missing),
        "recognition_status": {
            "v5_false_rejected_positive": "V5拒识正样本，最终输出为空；保留raw ASR和拒识证据供试听。",
            "accepted_asr_error_positive": "V5接受正样本，但最终文本CER大于0。",
            "true_false_accept_negative": "负样本被V5接受，构成当前真实false accept。",
            "borderline_correct_reject_negative": "负样本被V5拒识，但拒识分数处于当前负样本高端。",
            "blind_control": "匿名盲听对照；详细答案仅在blind_controls_key.csv。",
        }[category_key],
    }
    return record, missing


KNOWN_FIELDS = [
    "listen_id",
    "category",
    "action",
    "expected_output",
    "sample_id",
    "split",
    "kws_text",
    "reference_text",
    "raw_asr_text",
    "v5_final_text",
    "cer",
    "estimated_error_chars",
    "frozen_v5_errors",
    "ref_chars",
    "rejected",
    "reason",
    "post_asr_blocked",
    "calibrated_model_score",
    "speaker_score",
    "decision_speaker_score",
    "segment_mean_score",
    "segment_max_score",
    "domain_score",
    "domain_reason",
    "cmd_duration_s",
    "cmd_snr_db",
    "cmd_speech_ratio",
    "kws_duration_s",
    "kws_snr_db",
    "cmd_source",
    "kws_source",
    "cmd_file",
    "kws_file",
    "missing_files",
    "recognition_status",
]

MANUAL_NOTE_FIELDS = [
    "listen_id",
    "manual_transcript",
    "wake_intelligible",
    "target_present",
    "wake_command_same_speaker",
    "overlap",
    "target_audibility",
    "dominant_source",
    "noise_type",
    "label_consistency_after_reveal",
    "primary_failure",
    "recommended_mechanism",
    "listener_confidence_1_to_5",
    "notes",
]


def build_readme(
    output_dir: Path,
    known: list[dict[str, Any]],
    blind: list[dict[str, Any]],
    missing: list[str],
    package_version: str,
) -> None:
    counts = {key: sum(row["category"] == key for row in known) for key in CATEGORIES}
    lines = [
        f"# XH-202615 V5 试听复核清单 {package_version}",
        "",
        "本包仅用于人工试听和失败归因，不修改 `src/infer.py`、`run_final.ps1`、V5 阈值或正式提交 JSON。每条样本包含待识别音频 `cmd` 和对应唤醒音频 `kws`。",
        "",
        "公开样本文件名采用：`序号-动作-期望_输出-样本ID-cmd/kws.wav`。负样本的 `期望_空` 表示应拒识。盲听对照不在文件名和试听 CSV 中暴露期望。",
        "",
        "## 配额",
        "",
        f"- 总样本：{len(known) + len(blind)} 条；WAV：{2 * (len(known) + len(blind))} 个。",
        f"- V5 误拒正样本：{counts['v5_false_rejected_positive']} 条。",
        f"- 已接受但 ASR 错误正样本：{counts['accepted_asr_error_positive']} 条。",
        f"- 当前真实 false accept 负样本：{counts['true_false_accept_negative']} 条。",
        f"- 临界正确拒识负样本：{counts['borderline_correct_reject_negative']} 条。",
        f"- 盲听对照：{len(blind)} 条，答案见 `blind_controls_key.csv`。",
        f"- 缺失音频：{len(missing)} 个。",
        "",
        "## 选择口径",
        "",
        "1. V5 误拒正样本固定取 `rejected=True`，按 speaker score 的低/灰/高三个区间分层，减少清单只覆盖一种拒识形态。",
        "2. 已接受但 ASR 错误正样本固定取 `rejected=False AND cer>0`，按估计错误字符数降序，便于优先试听影响大的 ASR 错例。",
        "3. false accept 固定取负样本 `rejected=False` 中 calibrated model score 最高的 5 条。",
        "4. 临界正确拒识固定取负样本 `rejected=True` 中 calibrated model score 最高的 5 条。",
        "5. 盲听对照从未入选的低风险正确拒识负样本中用固定随机种子抽取；该组主要用于建立正常过滤听感，不把答案写进公开清单。",
        "",
        "## 文件说明",
        "",
        "- `recognition_cases_known.csv`：45 条公开样本的逐条识别情况、V5 决策、文本和音频特征。",
        "- `all_listen_index.csv`：完整 50 条的匿名音频索引，不包含盲听答案。",
        "- `blind_controls.csv`：5 条盲听样本，仅含匿名编号和音频文件。",
        "- `blind_controls_key.csv`：盲听答案和完整识别情况，试听第一遍前不要打开。",
        "- `manual_notes_template.csv`：逐条人工试听记录模板；先填听感，再打开答案 key 做复核。",
        "- `manifest.csv`：公开样本索引，和 `recognition_cases_known.csv` 内容一致。",
        "- `selection_summary.json`：输入清单 SHA256、抽样规则、样本 ID 和完整性检查。",
        "- `missing_files.csv`：缺失源文件记录；本次应为空。",
        "",
        "## 建议试听顺序",
        "",
        "1. 先试听 `05_盲听对照`，只记录自己听到的目标命令、是否存在目标人声和噪声类型。",
        "2. 再听 `04_临界正确拒识负样本` 与 `03_真实false_accept负样本`，对比 RR 边界。",
        "3. 最后听 `01_V5误拒正样本` 和 `02_已接受但ASR错误正样本`，区分决策误拒、VAD/说话人证据不足与 ASR 文本错误。",
        "4. 人工结论只用于归因和下一轮研究方向，不直接回写成 A 集规则或阈值。",
        "",
    ]
    lines.extend(
        [
            "",
            f"- `recognition_cases_all_key.csv`：50 条完整识别 key，仅供人工复核和后续选样，不作为盲听公开索引。",
            f"- 本次生成标识：`{package_version}`；输入 CSV 的 SHA256 已记录在 `selection_summary.json`。",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pos_path = Path(args.pos_csv)
    neg_path = Path(args.neg_csv)
    dataset_root = Path(args.dataset_root)
    pos_rows = read_csv(pos_path)
    neg_rows = read_csv(neg_path)
    frozen_replay_path = Path(args.frozen_v5_replay) if args.frozen_v5_replay else None
    if frozen_replay_path:
        frozen_rows = read_csv(frozen_replay_path)
        pos_rows = apply_frozen_v5_replay(
            pos_rows,
            [row for row in frozen_rows if (row.get("split") or "").lower() == "pos"],
        )
        neg_rows = apply_frozen_v5_replay(
            neg_rows,
            [row for row in frozen_rows if (row.get("split") or "").lower() == "neg"],
        )

    false_rejected = select_false_rejected_positive(pos_rows, 25)
    accepted_errors = select_accepted_asr_errors(pos_rows, 10)
    false_accepts = select_false_accept_negative(neg_rows, 5)
    excluded = {sample_id(row) for row in false_accepts}
    borderline = select_borderline_correct_reject_negative(neg_rows, 5, excluded)
    excluded.update(sample_id(row) for row in borderline)
    blind_rows = select_blind_controls(neg_rows, 5, excluded, args.seed)

    groups: list[tuple[str, list[dict[str, str]]]] = [
        ("v5_false_rejected_positive", false_rejected),
        ("accepted_asr_error_positive", accepted_errors),
        ("true_false_accept_negative", false_accepts),
        ("borderline_correct_reject_negative", borderline),
    ]
    known_records: list[dict[str, Any]] = []
    missing: list[str] = []
    for category_key, rows in groups:
        for number, row in enumerate(rows, start=1):
            record, row_missing = copy_pair(
                row,
                output_dir,
                dataset_root,
                category_key,
                number,
            )
            known_records.append(record)
            missing.extend(row_missing)

    blind_records: list[dict[str, Any]] = []
    blind_key_records: list[dict[str, Any]] = []
    for number, row in enumerate(blind_rows, start=1):
        record, row_missing = copy_pair(
            row,
            output_dir,
            dataset_root,
            "blind_control",
            number,
            blind=True,
        )
        blind_records.append(
            {
                "blind_id": record["listen_id"],
                "cmd_file": record["cmd_file"],
                "kws_file": record["kws_file"],
            }
        )
        blind_key_records.append(record)
        missing.extend(row_missing)

    missing = sorted(set(missing))
    write_csv(output_dir / "manifest.csv", known_records, KNOWN_FIELDS)
    write_csv(output_dir / "recognition_cases_known.csv", known_records, KNOWN_FIELDS)
    write_csv(output_dir / "blind_controls.csv", blind_records, ["blind_id", "cmd_file", "kws_file"])
    write_csv(output_dir / "blind_controls_key.csv", blind_key_records, KNOWN_FIELDS)
    all_records = known_records + blind_key_records
    write_csv(output_dir / "recognition_cases_all_key.csv", all_records, KNOWN_FIELDS)
    all_listen_index = [
        {
            "listen_id": record["listen_id"],
            "action": record["action"],
            "cmd_file": record["cmd_file"],
            "kws_file": record["kws_file"],
        }
        for record in all_records
    ]
    write_csv(
        output_dir / "all_listen_index.csv",
        all_listen_index,
        ["listen_id", "action", "cmd_file", "kws_file"],
    )
    manual_rows = [
        {
            "listen_id": record["listen_id"],
            "manual_transcript": "",
            "wake_intelligible": "",
            "target_present": "",
            "wake_command_same_speaker": "",
            "overlap": "",
            "target_audibility": "",
            "dominant_source": "",
            "noise_type": "",
            "label_consistency_after_reveal": "",
            "primary_failure": "",
            "recommended_mechanism": "",
            "listener_confidence_1_to_5": "",
            "notes": "",
        }
        for record in all_records
    ]
    write_csv(output_dir / "manual_notes_template.csv", manual_rows, MANUAL_NOTE_FIELDS)
    write_csv(
        output_dir / "missing_files.csv",
        [{"missing_file": value} for value in missing],
        ["missing_file"],
    )

    sample_ids = [record["sample_id"] for record in all_records]
    wav_files = list(output_dir.rglob("*.wav"))
    validation = {
        "expected_samples": 50,
        "known_samples": len(known_records),
        "blind_samples": len(blind_records),
        "expected_wav_files": 100,
        "wav_files": len(wav_files),
        "missing_files": len(missing),
        "duplicate_sample_ids": sorted({sid for sid in sample_ids if sample_ids.count(sid) > 1}),
        "blind_public_fields": list(blind_records[0].keys()) if blind_records else [],
        "blind_key_separate": True,
        "public_index_samples": len(all_listen_index),
        "status": "ok" if len(known_records) == 45 and len(blind_records) == 5 and len(all_listen_index) == 50 and len(wav_files) == 100 and not missing else "failed",
    }
    write_json(output_dir / "validation.json", validation)
    write_json(
        output_dir / "selection_summary.json",
        {
            "package": f"XH-202615 V5 listening review package {args.package_version}",
            "package_version": args.package_version,
            "source_pos_csv": str(pos_path),
            "source_neg_csv": str(neg_path),
            "source_pos_sha256": sha256_file(pos_path),
            "source_neg_sha256": sha256_file(neg_path),
            "frozen_v5_replay_csv": str(frozen_replay_path) if frozen_replay_path else "",
            "frozen_v5_replay_sha256": sha256_file(frozen_replay_path) if frozen_replay_path else "",
            "dataset_root": str(dataset_root),
            "seed": args.seed,
            "selection_rules": {
                "v5_false_rejected_positive": "rejected=True; speaker score low/gray/high bands quota 8/9/8",
                "accepted_asr_error_positive": "rejected=False and cer>0; descending estimated error characters",
                "true_false_accept_negative": "rejected=False; descending calibrated_model_score",
                "borderline_correct_reject_negative": "rejected=True; descending calibrated_model_score",
                "blind_control": "unselected low-risk correctly rejected negative pool; fixed seed",
            },
            "counts": {
                "v5_false_rejected_positive": len(false_rejected),
                "accepted_asr_error_positive": len(accepted_errors),
                "true_false_accept_negative": len(false_accepts),
                "borderline_correct_reject_negative": len(borderline),
                "blind_control": len(blind_rows),
            },
            "sample_ids": {
                "v5_false_rejected_positive": [sample_id(row) for row in false_rejected],
                "accepted_asr_error_positive": [sample_id(row) for row in accepted_errors],
                "true_false_accept_negative": [sample_id(row) for row in false_accepts],
                "borderline_correct_reject_negative": [sample_id(row) for row in borderline],
                "blind_control": [sample_id(row) for row in blind_rows],
            },
            "validation": validation,
        },
    )
    build_readme(output_dir, known_records, blind_key_records, missing, args.package_version)

    print(json.dumps({"output_dir": str(output_dir), **validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
