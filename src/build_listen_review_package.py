from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path
from typing import Any


CATEGORY_ACTIONS = {
    "post_block_rescue_candidate_stress_failed": "只听不入规则",
    "negative_false_accept": "必须过滤负样本",
    "negative_review": "默认过滤边界负样本",
    "positive_noise_hard_case": "噪声难例归档",
    "positive_rescue_high_value": "高价值救援候选",
    "positive_rescue_low_value": "低优先级救援候选",
}

CATEGORY_DIRS = {
    "post_block_rescue_candidate_stress_failed": "01_只听不入规则",
    "negative_false_accept": "02_必须过滤负样本",
    "negative_review": "03_默认过滤边界负样本",
    "positive_rescue_high_value": "04_高价值救援候选",
    "positive_rescue_low_value": "05_低优先级救援候选",
    "positive_noise_hard_case": "06_噪声难例归档",
    "normal_negative_control": "07_正常过滤对照",
}

INVALID_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|\r\n\t]+')
WHITESPACE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy listen-review WAV pairs into a named package for manual audit."
    )
    parser.add_argument("--action-csv", default="outputs/listen_review_action_items.csv")
    parser.add_argument("--neg-csv", default="outputs/neg_v5_post_block_online_full_errors.csv")
    parser.add_argument("--dataset-root", default="datasetA")
    parser.add_argument("--output-dir", default="outputs/listen_review_package")
    parser.add_argument("--normal-neg-count", type=int, default=10)
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before packaging.")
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


def to_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def sanitize_filename(value: str, *, fallback: str = "空", max_len: int = 42) -> str:
    text = INVALID_FILENAME_CHARS.sub("_", value or "")
    text = WHITESPACE.sub("_", text).strip(" ._")
    if not text:
        text = fallback
    if len(text) > max_len:
        text = text[:max_len].rstrip(" ._")
    return text or fallback


def short_id(sample_id: str) -> str:
    return sanitize_filename(Path(sample_id.replace("\\", "/")).stem, fallback="sample", max_len=28)


def expected_output(row: dict[str, str]) -> str:
    split = (row.get("split") or "").lower()
    if split == "neg":
        return "空"
    for key in ["label", "candidate_content", "v5_content"]:
        value = (row.get(key) or "").strip()
        if value:
            return value
    return "空"


def resolve_path(path_value: str, dataset_root: Path, sample_id: str | None = None) -> Path:
    if path_value:
        return Path(path_value)
    if not sample_id:
        return Path()
    normalized = sample_id.replace("\\", "/")
    return dataset_root / normalized


def kws_path_from_id(dataset_root: Path, sample_id: str) -> Path:
    normalized = sample_id.replace("\\", "/")
    path = Path(normalized)
    parent = path.parent
    name = path.name
    if name.startswith("cmd_"):
        name = "kws_" + name[len("cmd_") :]
    return dataset_root / parent / name


def pick_negative_controls(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    eligible = [
        row
        for row in rows
        if (row.get("split") or "").lower() == "neg"
        and to_bool(row.get("rejected"))
        and not to_bool(row.get("post_asr_blocked"))
    ]
    nonempty = [row for row in eligible if (row.get("raw_asr_text") or row.get("content") or "").strip()]
    empty = [row for row in eligible if not (row.get("raw_asr_text") or row.get("content") or "").strip()]

    picked: list[dict[str, str]] = []
    half = min(len(nonempty), count // 2)
    picked.extend(nonempty[:half])
    picked.extend(empty[: max(0, count - len(picked))])
    if len(picked) < count:
        picked.extend(row for row in eligible if row not in picked)
    return picked[:count]


def package_sample(
    *,
    row: dict[str, str],
    output_dir: Path,
    dataset_root: Path,
    rank_label: str,
    category: str,
    action: str,
    expectation: str,
    source_kind: str,
) -> dict[str, Any]:
    category_dir = output_dir / CATEGORY_DIRS.get(category, sanitize_filename(category, fallback="其他"))
    category_dir.mkdir(parents=True, exist_ok=True)

    sample_id = row.get("id") or row.get("sample_id") or ""
    cmd_src = resolve_path(row.get("audio_path") or row.get("asr_audio") or "", dataset_root, sample_id)
    kws_path_value = row.get("kws_audio_path") or ""
    if kws_path_value:
        kws_src = resolve_path(kws_path_value, dataset_root)
    else:
        kws_src = kws_path_from_id(dataset_root, sample_id)

    expectation_short = sanitize_filename(expectation, max_len=34)
    action_short = sanitize_filename(action, fallback="样本", max_len=22)
    id_short = short_id(sample_id)
    basename = f"{rank_label}-{action_short}-期望_{expectation_short}-{id_short}"

    cmd_dest = category_dir / f"{basename}-cmd.wav"
    kws_dest = category_dir / f"{basename}-kws.wav"

    missing: list[str] = []
    if cmd_src.exists():
        shutil.copy2(cmd_src, cmd_dest)
    else:
        missing.append(str(cmd_src))
    if kws_src.exists():
        shutil.copy2(kws_src, kws_dest)
    else:
        missing.append(str(kws_src))

    return {
        "package_rank": rank_label,
        "source_kind": source_kind,
        "category": category,
        "action": action,
        "expected_output": expectation,
        "sample_id": sample_id,
        "cmd_source": str(cmd_src),
        "kws_source": str(kws_src),
        "cmd_file": str(cmd_dest.relative_to(output_dir)) if cmd_dest.exists() else "",
        "kws_file": str(kws_dest.relative_to(output_dir)) if kws_dest.exists() else "",
        "missing_files": ";".join(missing),
        "split": row.get("split") or "",
        "label": row.get("label") or "",
        "v5_content": row.get("v5_content") or row.get("content") or "",
        "candidate_content": row.get("candidate_content") or "",
        "raw_asr_text": row.get("raw_asr_text") or "",
        "rejected": row.get("rejected") or "",
        "reason": row.get("reason") or "",
        "speaker_score": row.get("speaker_score") or "",
        "segment_mean_score": row.get("segment_mean_score") or "",
        "cmd_snr_db": row.get("cmd_snr_db") or "",
        "recommended_action": row.get("recommended_action") or "",
        "rationale": row.get("rationale") or "",
    }


def write_readme(output_dir: Path, manifest_rows: list[dict[str, Any]]) -> None:
    wav_count = len(list(output_dir.rglob("*.wav")))
    missing_count = sum(1 for row in manifest_rows if row.get("missing_files"))
    category_counts: dict[str, int] = {}
    for row in manifest_rows:
        category_counts[row["action"]] = category_counts.get(row["action"], 0) + 1

    lines = [
        "# A集试听复核包",
        "",
        "本目录用于人工试听，不改变当前推理策略。每条样本同时提供待识别音频 `cmd` 和唤醒音频 `kws`，文件名格式为：",
        "",
        "`序号-动作-期望_输出-样本ID-cmd/kws.wav`",
        "",
        "其中 `期望_空` 表示负样本应被拒识，不应输出命令。",
        "",
        "## 内容统计",
        "",
        f"- 样本条数：{len(manifest_rows)}",
        f"- WAV 文件数：{wav_count}",
        f"- 缺失源文件样本数：{missing_count}",
        "",
        "## 动作分布",
        "",
    ]
    for action, count in sorted(category_counts.items()):
        lines.append(f"- {action}: {count}")
    lines.extend(
        [
            "",
            "## 建议试听顺序",
            "",
            "1. 先听 `07_正常过滤对照`，建立负样本应被过滤的听感基线。",
            "2. 再听 `02_必须过滤负样本` 和 `03_默认过滤边界负样本`，判断 V5 仍容易误放行的噪声/干扰类型。",
            "3. 最后听正样本救援候选目录，判断漏识是否来自目标人弱、重叠语音、噪声、还是唤醒音频与识别音频说话人不一致。",
            "",
            "详细字段见 `manifest.csv`。",
            "",
            "人工试听记录可追加为 `manual_notes_*.csv`；当前第一轮记录为 `manual_notes_round1.csv`。",
            "",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    dataset_root = Path(args.dataset_root)

    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    action_rows = read_csv(args.action_csv)
    neg_rows = read_csv(args.neg_csv)

    manifest_rows: list[dict[str, Any]] = []
    for row in action_rows:
        rank = int(row.get("rank") or len(manifest_rows) + 1)
        category = row.get("category") or "unknown"
        action = CATEGORY_ACTIONS.get(category, category)
        manifest_rows.append(
            package_sample(
                row=row,
                output_dir=output_dir,
                dataset_root=dataset_root,
                rank_label=f"{rank:02d}",
                category=category,
                action=action,
                expectation=expected_output(row),
                source_kind="listen_review_action_item",
            )
        )

    controls = pick_negative_controls(neg_rows, args.normal_neg_count)
    for idx, row in enumerate(controls, start=1):
        manifest_rows.append(
            package_sample(
                row=row,
                output_dir=output_dir,
                dataset_root=dataset_root,
                rank_label=f"C{idx:02d}",
                category="normal_negative_control",
                action="正常过滤对照",
                expectation="空",
                source_kind="normal_negative_control",
            )
        )

    write_csv(output_dir / "manifest.csv", manifest_rows)
    write_readme(output_dir, manifest_rows)

    missing_rows = [row for row in manifest_rows if row.get("missing_files")]
    wav_count = len(list(output_dir.rglob("*.wav")))
    print(f"output_dir={output_dir}")
    print(f"samples={len(manifest_rows)}")
    print(f"wav_files={wav_count}")
    print(f"missing_rows={len(missing_rows)}")
    if missing_rows:
        for row in missing_rows[:10]:
            print(f"missing {row['sample_id']}: {row['missing_files']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
