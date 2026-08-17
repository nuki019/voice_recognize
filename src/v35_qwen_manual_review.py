"""Build a post-hoc, label-revealed listening package for the V35 NO-GO result.

This tool is deliberately downstream of the sealed V35 evaluation.  It selects
examples for human failure attribution only and never changes V35 prompts,
candidate ordering, thresholds, or the protected V5 path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
V35_ROOT = ROOT / "outputs/v35_qwen_constrained_selector"
DEFAULT_OUTPUT = V35_ROOT / "listening_review_v2"
Q4 = "qwen3_4b_constrained_selector"
Q35 = "qwen3_5_2b_constrained_selector"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_int(value: str | int | float | None) -> int:
    return int(str(value or "0"))


def write_json_once(path: Path, payload: dict[str, Any]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return sha256(path)


def write_csv_once(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    temporary = path.with_name(f".{path.name}.partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return sha256(path)


def load_sources() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    details = {row["row_id"]: row for row in read_csv(V35_ROOT / "a_evaluation_rows.csv")}
    selections_q4 = {row["row_id"]: row for row in read_jsonl(V35_ROOT / Q4 / "selection.jsonl")}
    selections_q35 = {row["row_id"]: row for row in read_jsonl(V35_ROOT / Q35 / "selection.jsonl")}
    manifest = {row["row_id"]: row for row in read_jsonl(ROOT / "work/v28_blind/paired_manifest.jsonl")}
    if not (len(details) == len(selections_q4) == len(selections_q35) == len(manifest) == 1838):
        raise RuntimeError("V35 review inputs do not contain the frozen 1,838-row set")
    if not (set(details) == set(selections_q4) == set(selections_q35) == set(manifest)):
        raise RuntimeError("V35 review input row IDs do not align")
    return details, selections_q4, selections_q35, manifest


def choose_cases(details: dict[str, dict[str, str]], q4: dict[str, dict[str, Any]], q35: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row_id, row in details.items():
        if row["split"] != "pos":
            continue
        row = dict(row)
        row["q4_delta"] = as_int(row[f"{Q4}_delta_errors"])
        row["q35_delta"] = as_int(row[f"{Q35}_delta_errors"])
        row["q4_source"] = str(q4[row_id]["selected_source"])
        row["q35_source"] = str(q35[row_id]["selected_source"])
        row["q4_status"] = str(q4[row_id]["selection_status"])
        row["q35_status"] = str(q35[row_id]["selection_status"])
        rows.append(row)

    seen: set[str] = set()
    selected: list[dict[str, Any]] = []

    def take(category: str, description: str, count: int, predicate: Callable[[dict[str, Any]], bool], key: Callable[[dict[str, Any]], Any]) -> None:
        pool = [row for row in rows if row["row_id"] not in seen and predicate(row)]
        pool.sort(key=key)
        if len(pool) < count:
            raise RuntimeError(f"review category {category} needs {count} cases, only {len(pool)} remain")
        for row in pool[:count]:
            row = dict(row)
            row["category"] = category
            row["category_description"] = description
            selected.append(row)
            seen.add(row["row_id"])

    take(
        "4B_only_severe_harm",
        "4B 改写而 3.5 保留 V5；优先听这组以识别 4B 的文本表面偏好。",
        10,
        lambda row: row["q4_delta"] >= 4 and row["q4_source"] != "v5" and row["q35_source"] == "v5",
        lambda row: (-row["q4_delta"], -as_int(row[f"{Q4}_errors"]), row["row_id"]),
    )
    take(
        "3_5B_severe_harm",
        "3.5 也改写且变差；用于确认不是单纯的 4B 过度自信。",
        8,
        lambda row: row["q35_delta"] >= 3 and row["q35_source"] != "v5",
        lambda row: (-row["q35_delta"], -row["q4_delta"], row["row_id"]),
    )
    take(
        "both_models_harm",
        "两个 selector 都从 V5 跳向错误候选；用于检查纯文本是否存在系统性歧义。",
        6,
        lambda row: row["q4_delta"] >= 2 and row["q35_delta"] >= 2 and row["q4_source"] != "v5" and row["q35_source"] != "v5",
        lambda row: (-(row["q4_delta"] + row["q35_delta"]), row["row_id"]),
    )
    take(
        "3_5B_helped",
        "3.5 的少数真实改善例；与变差例对照，不可单独当成上线依据。",
        4,
        lambda row: row["q35_delta"] <= -1 and row["q35_source"] != "v5",
        lambda row: (row["q35_delta"], row["q4_delta"], row["row_id"]),
    )
    take(
        "4B_helped",
        "4B 的少数真实改善例；检查是否能形成独立且可外部验证的机制。",
        4,
        lambda row: row["q4_delta"] <= -1 and row["q4_source"] != "v5",
        lambda row: (row["q4_delta"], row["q35_delta"], row["row_id"]),
    )
    return selected


def build_html(cases: list[dict[str, Any]], manifest: dict[str, dict[str, Any]], output: Path) -> None:
    cards: list[str] = []
    for number, case in enumerate(cases, start=1):
        row_id = case["row_id"]
        pair = manifest[row_id]
        command = ROOT / "work/v28_blind" / str(pair["command_audio_path"])
        wake = ROOT / "work/v28_blind" / str(pair["wake_audio_path"])
        if not command.is_file() or not wake.is_file():
            raise FileNotFoundError(f"missing review audio for {row_id}")
        # ``listening_review_v2`` is nested under outputs/v35_qwen_constrained_selector.
        # Three parents reach the repository root; keep links portable within this checkout.
        command_rel = "../../../work/v28_blind/" + str(pair["command_audio_path"])
        wake_rel = "../../../work/v28_blind/" + str(pair["wake_audio_path"])
        def field(label: str, value: str) -> str:
            return f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td></tr>"
        visible = "".join([
            field("V5", case["v5_text"] or "（空）"),
            field("Qwen3-4B", f"{case[f'{Q4}_text'] or '（空）'}  ｜来源：{case['q4_source']} ｜Δ错误：{case['q4_delta']:+d}"),
            field("Qwen3.5-2B", f"{case[f'{Q35}_text'] or '（空）'}  ｜来源：{case['q35_source']} ｜Δ错误：{case['q35_delta']:+d}"),
        ])
        candidate_rows = "".join([
            field("参考文本", case["reference_text"]),
            field("V5 错误字符", case["v5_errors"]),
            field("4B 错误字符", case[f"{Q4}_errors"]),
            field("3.5 错误字符", case[f"{Q35}_errors"]),
        ])
        cards.append(
            f"<section class='card'><h2>{number:02d}. {html.escape(case['category'])} · {html.escape(row_id)}</h2>"
            f"<p>{html.escape(case['category_description'])}</p>"
            f"<div class='audio'><div><b>待识别命令</b><audio controls preload='none' src='{html.escape(command_rel)}'></audio></div>"
            f"<div><b>唤醒音频</b><audio controls preload='none' src='{html.escape(wake_rel)}'></audio></div></div>"
            f"<table>{visible}</table><details><summary>听完后展开：标签与错误计数</summary><table>{candidate_rows}</table></details></section>"
        )
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>V35 Qwen 后处理试听复核</title>
<style>body{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1100px;margin:24px auto;background:#f7f8fa;color:#172033}h1{margin-bottom:4px}.note{color:#4b5563}.card{background:#fff;border:1px solid #d8dee9;border-radius:10px;padding:16px;margin:14px 0}h2{font-size:18px;margin:0 0 8px}.audio{display:flex;gap:24px;flex-wrap:wrap;margin:12px 0}.audio div{min-width:340px}audio{display:block;width:340px;margin-top:5px}table{border-collapse:collapse;width:100%;margin:10px 0}th,td{border:1px solid #d8dee9;padding:8px;text-align:left;vertical-align:top}th{width:140px;background:#f1f5f9}details{margin-top:10px}summary{cursor:pointer;font-weight:600}</style>
<body><h1>V35 Qwen 后处理试听复核（32 条）</h1><p class='note'>先听命令音频并独立判断，再看三种文本；最后才展开标签。该包仅用于解释已封存的 NO-GO 结果，禁止据此回改 V35 或 V5。</p>""" + "\n".join(cards) + "</body></html>"
    path = output / "review.html"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"review output already exists: {output}")
    evaluation = V35_ROOT / "evaluation_receipt.json"
    marker = V35_ROOT / "V35_QWEN_SELECTOR_NO_GO.json"
    if not evaluation.is_file() or not marker.is_file():
        raise RuntimeError("V35 evaluation and NO-GO marker are required before post-hoc review")
    output.mkdir(parents=True, exist_ok=False)
    details, q4, q35, manifest = load_sources()
    cases = choose_cases(details, q4, q35)
    for index, case in enumerate(cases, start=1):
        case["review_index"] = index
        pair = manifest[case["row_id"]]
        case["command_audio"] = str(ROOT / "work/v28_blind" / str(pair["command_audio_path"]))
        case["wake_audio"] = str(ROOT / "work/v28_blind" / str(pair["wake_audio_path"]))
        case["command_duration_s"] = pair["command_duration_s"]
        case["wake_duration_s"] = pair["wake_duration_s"]
    fields = list(cases[0].keys())
    csv_sha = write_csv_once(output / "review_cases.csv", cases, fields)
    notes = [{"review_index": item["review_index"], "row_id": item["row_id"], "manual_transcript": "", "target_present": "", "same_speaker_as_wake": "", "dominant_interference": "", "which_text_best": "", "notes": ""} for item in cases]
    note_sha = write_csv_once(output / "manual_notes_template.csv", notes, list(notes[0].keys()))
    build_html(cases, manifest, output)
    receipt_sha = write_json_once(output / "review_receipt.json", {
        "artifact_type": "v35_post_hoc_label_revealed_manual_review_package",
        "created_at": utc_now(),
        "purpose": "Human failure attribution after V35 NO-GO; not selector training, prompt selection, threshold tuning, or submission modification.",
        "boundary": {"evaluation_already_sealed": True, "new_dataset_a_label_join": False, "v5_or_v35_replay": False, "protected_submission_files_modified": False},
        "inputs": {
            "evaluation_receipt": {"path": str(evaluation), "sha256": sha256(evaluation)},
            "no_go_marker": {"path": str(marker), "sha256": sha256(marker)},
            "evaluation_rows": {"path": str(V35_ROOT / 'a_evaluation_rows.csv'), "sha256": sha256(V35_ROOT / 'a_evaluation_rows.csv')},
            "qwen3_4b_selection": {"path": str(V35_ROOT / Q4 / 'selection.jsonl'), "sha256": sha256(V35_ROOT / Q4 / 'selection.jsonl')},
            "qwen3_5_2b_selection": {"path": str(V35_ROOT / Q35 / 'selection.jsonl'), "sha256": sha256(V35_ROOT / Q35 / 'selection.jsonl')},
        },
        "selection": {"total_cases": len(cases), "unique_row_ids": len({case['row_id'] for case in cases}), "categories": {name: sum(case['category'] == name for case in cases) for name in sorted({case['category'] for case in cases})}, "row_ids": [case["row_id"] for case in cases]},
        "artifacts": {"review_cases_csv_sha256": csv_sha, "manual_notes_template_sha256": note_sha, "review_html_sha256": sha256(output / 'review.html')},
    })
    print(json.dumps({"output": str(output), "review_receipt_sha256": receipt_sha, "cases": len(cases)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
