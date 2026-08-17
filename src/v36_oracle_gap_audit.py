"""Post-hoc V36 expert-output and oracle-gap audit.

This script reuses already label-revealed V30/V36 artifacts.  It does not open
the Dataset A key, rerun inference, tune V36, or change the protected V5 path.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .metrics import cer_counts, normalize_text
from .v35_qwen_constrained_selector import guard_text


ROOT = Path(__file__).resolve().parents[1]
V36 = ROOT / "outputs/v36_qwen_smart_home_selector"
OUTPUT = V36 / "oracle_gap_audit_v3"
P0M_ROOT = Path(r"D:\XH-202615_V30_p0b_waketrack\three_way_oracle_p0m_v1")
P0M_ROWS = P0M_ROOT / "three_way_oracle_rows.csv"
P0M_RECEIPT = P0M_ROOT / "V30_P0M_THREE_WAY_ORACLE_RECEIPT.json"
V5_PATH = ROOT / "work/v28_blind/v5_neutral.jsonl"
FIRE_PATH = ROOT / "outputs/v27a_firered_shadow/raw.jsonl"
SENSE_PATH = ROOT / "outputs/v25a/raw/sensevoice_small/raw.jsonl"
PARA_PATH = ROOT / "outputs/v25a/raw/paraformer_large/raw.jsonl"
V32_PATH = Path(r"D:\XH-202615_V32_bsrnn_tse\a_shadow_all_models_v1\v32d_all_models_predictions_sealed.jsonl")
MANIFEST_PATH = ROOT / "work/v28_blind/paired_manifest.jsonl"
Q4 = "qwen3_4b_smart_home_selector"
Q35 = "qwen3_5_2b_smart_home_selector"
EXPECTED = {
    V5_PATH: "3D78F8C471A5114F8C76187142AF33104257F9CE52A2EF01E85F5E145C40C8AD",
    FIRE_PATH: "2628E820B2B593C5A69CB2AA2A2C5281BDE7095B6C044201117367699F8688E5",
    SENSE_PATH: "E639EDEE7597E99930BF3B620D7CD8722174EC18F2618FFBA6BC47F6BABED2DF",
    PARA_PATH: "75E72F8288921BD301D81AA2532AE84B6BC565ACF95730E202E55C3797655B31",
    V32_PATH: "196F5B32EBF2405C248FA79CE3981A7374710858ACBDD94E2A5012D70B404A46",
    P0M_ROWS: "7D10F410F37147DC8293F177893DABBF2E4CE20D8C7716AD266EA4856854EA39",
}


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


def atomic_text(path: Path, text: str) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return sha256(path)


def atomic_json(path: Path, payload: dict[str, Any]) -> str:
    return atomic_text(path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def atomic_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    temporary = path.with_name(f".{path.name}.partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return sha256(path)


def clean(value: Any) -> str:
    text, reasons = guard_text(value)
    return "" if reasons else text


def error(reference: str, text: str) -> int:
    return cer_counts(reference, text)[0]


def choose(reference: str, candidates: list[tuple[str, str]]) -> tuple[str, str, int]:
    scored = [(error(reference, text), index, source, text) for index, (source, text) in enumerate(candidates)]
    errors, _, source, text = min(scored)
    return source, text, errors


def build_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for path, expected in EXPECTED.items():
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"frozen audit input mismatch: {path}")
    p0m_receipt = json.loads(P0M_RECEIPT.read_text(encoding="utf-8"))
    if p0m_receipt.get("status") != "LABEL_ORACLE_COMPLETE_NOT_AN_INFERENCE_CANDIDATE":
        raise RuntimeError("V30 P0m oracle receipt is not frozen-complete")
    v36_receipt = json.loads((V36 / "evaluation_receipt.json").read_text(encoding="utf-8"))
    if v36_receipt.get("status") != "V36_SMART_HOME_SELECTOR_NO_GO_KEEP_V5":
        raise RuntimeError("V36 evaluation is not the frozen NO-GO result")
    if sha256(V36 / "a_evaluation_rows.csv") != str(v36_receipt["detail_rows"]["sha256"]).upper():
        raise RuntimeError("V36 evaluated-row hash mismatch")

    v5 = {row["row_id"]: row for row in read_jsonl(V5_PATH)}
    fire = {row["row_id"]: row for row in read_jsonl(FIRE_PATH)}
    sense = {row["row_id"]: row for row in read_jsonl(SENSE_PATH)}
    para = {row["row_id"]: row for row in read_jsonl(PARA_PATH)}
    v32 = {row["row_id"]: row for row in read_jsonl(V32_PATH)}
    p0m = {row["row_id"]: row for row in read_csv(P0M_ROWS)}
    v36_rows = {row["row_id"]: row for row in read_csv(V36 / "a_evaluation_rows.csv")}
    q4_selection = {row["row_id"]: row for row in read_jsonl(V36 / Q4 / "selection.jsonl")}
    q35_selection = {row["row_id"]: row for row in read_jsonl(V36 / Q35 / "selection.jsonl")}
    manifest = {row["row_id"]: row for row in read_jsonl(MANIFEST_PATH)}
    maps = [v5, fire, sense, para, v32, p0m, v36_rows, q4_selection, q35_selection, manifest]
    if any(len(mapping) != 1838 for mapping in maps) or any(set(mapping) != set(v5) for mapping in maps):
        raise RuntimeError("oracle-gap input rows are not the aligned 1,838-row set")

    rows: list[dict[str, Any]] = []
    source_fields = {
        "firered": lambda i: clean(fire[i].get("text", "")),
        "sensevoice": lambda i: clean(sense[i].get("text", "")),
        "paraformer": lambda i: clean(para[i].get("text", "")),
        "v32_v1_best": lambda i: clean(v32[i].get("v32_v1_best__text", "")),
        "v32b_epoch20": lambda i: clean(v32[i].get("v32b_epoch20__text", "")),
        "v32c_epoch07": lambda i: clean(v32[i].get("v32c_epoch07__text", "")),
        "v32c_epoch08": lambda i: clean(v32[i].get("v32c_epoch08__text", "")),
    }
    for row_id in sorted(v5):
        evaluated = v36_rows[row_id]
        split = str(evaluated["split"])
        reference = str(evaluated.get("reference_text") or "")
        v5_text = str(v5[row_id].get("v5_text") or "")
        rejected = bool(v5[row_id]["v5_rejected"])
        expert_texts = {name: getter(row_id) for name, getter in source_fields.items()}
        fire_text = expert_texts["firered"]
        fire_candidate = fire_text if fire_text else v5_text
        if split == "pos":
            if rejected:
                locked_source, locked_text, locked_errors = "v5_hard_reject", "", error(reference, "")
            else:
                locked_source, locked_text, locked_errors = choose(reference, [("v5", v5_text), ("firered", fire_candidate)])
            full_source, full_text, full_errors = choose(reference, [("v5", v5_text), ("firered", fire_text)])
            raw_source, raw_text, raw_errors = choose(reference, [("v5", v5_text), ("firered_raw", str(p0m[row_id]["firered_raw_text"]))])
            separated_available = str(p0m[row_id]["separated_available"]).lower() == "true"
            separated_text = str(p0m[row_id].get("separated_text") or "") if separated_available else ""
            oracle3_source = str(p0m[row_id]["oracle_source"])
            oracle3_text = str(p0m[row_id]["oracle_text"])
            oracle3_errors = int(p0m[row_id]["oracle_errors"])
        else:
            locked_source, locked_text, locked_errors = ("v5", v5_text, "") if v5_text else ("v5_hard_reject", "", "")
            full_source, full_text, full_errors = ("v5", v5_text, "") if v5_text else ("v5", "", "")
            raw_source, raw_text, raw_errors = full_source, full_text, ""
            separated_available = str(p0m[row_id]["separated_available"]).lower() == "true"
            separated_text = str(p0m[row_id].get("separated_text") or "") if separated_available else ""
            oracle3_source, oracle3_text, oracle3_errors = str(p0m[row_id]["oracle_source"]), str(p0m[row_id]["oracle_text"]), ""
        item: dict[str, Any] = {
            "row_id": row_id,
            "split": split,
            "original_id": evaluated.get("original_id", ""),
            "reference_text": reference,
            "v5_rejected": rejected,
            "v5_text": v5_text,
            "v5_errors": error(reference, v5_text) if split == "pos" else "",
            "firered_raw_text": str(p0m[row_id]["firered_raw_text"]),
            "firered_raw_errors": error(reference, str(p0m[row_id]["firered_raw_text"])) if split == "pos" else "",
        }
        for name, text in expert_texts.items():
            item[f"{name}_text"] = text
            item[f"{name}_errors"] = error(reference, text) if split == "pos" else ""
        item.update({
            "separated_available": separated_available,
            "separated_text": separated_text,
            "separated_errors": error(reference, separated_text) if split == "pos" and separated_available else "",
            "qwen3_4b_source": q4_selection[row_id]["selected_source"],
            "qwen3_4b_text": evaluated[f"{Q4}_text"],
            "qwen3_4b_errors": evaluated[f"{Q4}_errors"],
            "qwen3_5_2b_source": q35_selection[row_id]["selected_source"],
            "qwen3_5_2b_text": evaluated[f"{Q35}_text"],
            "qwen3_5_2b_errors": evaluated[f"{Q35}_errors"],
            "oracle2_locked_source": locked_source,
            "oracle2_locked_text": locked_text,
            "oracle2_locked_errors": locked_errors,
            "oracle2_full_source": full_source,
            "oracle2_full_text": full_text,
            "oracle2_full_errors": full_errors,
            "oracle2_raw_source": raw_source,
            "oracle2_raw_text": raw_text,
            "oracle2_raw_errors": raw_errors,
            "oracle3_full_source": oracle3_source,
            "oracle3_full_text": oracle3_text,
            "oracle3_full_errors": oracle3_errors,
            "q35_selector_gap": int(evaluated[f"{Q35}_errors"] or 0) - int(locked_errors or 0) if split == "pos" else "",
            "hard_gate_gap": int(locked_errors or 0) - int(full_errors or 0) if split == "pos" else "",
            "firered_guard_gap": int(full_errors or 0) - int(raw_errors or 0) if split == "pos" else "",
            "extra_separation_gap": int(raw_errors or 0) - int(oracle3_errors or 0) if split == "pos" else "",
            "command_audio": str(ROOT / "work/v28_blind" / manifest[row_id]["command_audio_path"]),
            "wake_audio": str(ROOT / "work/v28_blind" / manifest[row_id]["wake_audio_path"]),
        })
        rows.append(item)
    return rows, {"v36_receipt": v36_receipt, "p0m_receipt": p0m_receipt}


def system_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positives = [row for row in rows if row["split"] == "pos"]
    negatives = [row for row in rows if row["split"] == "neg"]
    chars = sum(cer_counts(row["reference_text"], "")[1] for row in positives)

    systems: list[tuple[str, str, Callable[[dict[str, Any]], str], str]] = [
        ("V5", "frozen_hard_gate", lambda row: row["v5_text"], "formal baseline"),
        ("FireRed raw", "raw_unlocked", lambda row: row["firered_raw_text"], "V30 raw contract; no target-speaker rejection"),
        ("FireRed guarded", "guarded_unlocked", lambda row: row["firered_text"], "V36 intrinsic text guard; no target-speaker rejection"),
        ("SenseVoice cleaned", "guarded_unlocked", lambda row: row["sensevoice_text"], "control tokens removed; no target-speaker rejection"),
        ("Paraformer cleaned", "guarded_unlocked", lambda row: row["paraformer_text"], "intrinsic text guard; no target-speaker rejection"),
        ("V32 v1 best guarded", "guarded_unlocked", lambda row: row["v32_v1_best_text"], "TSE checkpoint text"),
        ("V32b epoch20 guarded", "guarded_unlocked", lambda row: row["v32b_epoch20_text"], "TSE checkpoint text"),
        ("V32c epoch07 guarded", "guarded_unlocked", lambda row: row["v32c_epoch07_text"], "TSE checkpoint text"),
        ("V32c epoch08 guarded", "guarded_unlocked", lambda row: row["v32c_epoch08_text"], "TSE checkpoint text"),
        ("Qwen3-4B smart-home", "v5_hard_gate", lambda row: row["qwen3_4b_text"], "V5/FireRed selector"),
        ("Qwen3.5-2B smart-home", "v5_hard_gate", lambda row: row["qwen3_5_2b_text"], "V5/FireRed selector"),
        ("V5/FireRed oracle, hard-gated", "label_oracle", lambda row: row["oracle2_locked_text"], "same candidates and same hard gate as V36"),
        ("V5/FireRed oracle, gate removed", "label_oracle", lambda row: row["oracle2_full_text"], "diagnostic only"),
        ("V5/FireRed raw oracle, gate removed", "label_oracle", lambda row: row["oracle2_raw_text"], "V30 raw FireRed contract"),
        ("V5/FireRed/separated oracle", "label_oracle", lambda row: row["oracle3_full_text"], "V30 P0m, diagnostic only"),
    ]
    result: list[dict[str, Any]] = []
    for name, scope, getter, note in systems:
        errors = sum(error(row["reference_text"], getter(row)) for row in positives)
        false_accepts = sum(bool(normalize_text(getter(row))) for row in negatives)
        rr = 1.0 - false_accepts / len(negatives)
        result.append({"system": name, "scope": scope, "errors": errors, "cer": errors / chars, "rr": rr, "false_accepts": false_accepts, "quality_equal": 0.5 * (1.0 - errors / chars) + 0.5 * rr, "note": note})
    return result


def select_review(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positives = [row for row in rows if row["split"] == "pos"]
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def take(name: str, description: str, count: int, predicate: Callable[[dict[str, Any]], bool], score: Callable[[dict[str, Any]], Any]) -> None:
        pool = [row for row in positives if row["row_id"] not in seen and predicate(row)]
        pool.sort(key=score)
        if len(pool) < count:
            raise RuntimeError(f"insufficient review cases for {name}: {len(pool)} < {count}")
        for row in pool[:count]:
            current = dict(row)
            current["review_category"] = name
            current["review_description"] = description
            selected.append(current)
            seen.add(row["row_id"])

    take("hard_gate_blocks_rescue", "V5 硬拒识使 Qwen 完全没有选择机会；对比 full oracle 的救援文本。", 12, lambda row: row["hard_gate_gap"] > 0, lambda row: (-row["hard_gate_gap"], row["row_id"]))
    take("q35_misses_two_way_oracle", "候选和硬门相同，但 Qwen3.5 选错 V5/FireRed。", 12, lambda row: row["q35_selector_gap"] > 0 and not row["v5_rejected"], lambda row: (-row["q35_selector_gap"], row["row_id"]))
    take("q35_hits_two_way_oracle", "Qwen3.5 正确利用互补候选，作为正向对照。", 6, lambda row: row["q35_selector_gap"] == 0 and int(row["v5_errors"]) > int(row["qwen3_5_2b_errors"]), lambda row: (int(row["qwen3_5_2b_errors"]) - int(row["v5_errors"]), row["row_id"]))
    take("separated_track_adds_oracle_gain", "即使开放 V5/FireRed，分离轨仍提供更低错误文本。", 6, lambda row: row["extra_separation_gap"] > 0, lambda row: (-row["extra_separation_gap"], row["row_id"]))
    take("q35_harms_vs_v5", "Qwen3.5 主动选择了比 V5 更差的候选。", 4, lambda row: int(row["qwen3_5_2b_errors"]) > int(row["v5_errors"]), lambda row: (int(row["v5_errors"]) - int(row["qwen3_5_2b_errors"]), row["row_id"]))
    return selected


def build_html(cases: list[dict[str, Any]], path: Path) -> str:
    def table_row(label: str, text: str, suffix: str = "") -> str:
        return f"<tr><th>{html.escape(label)}</th><td>{html.escape(text or '（空）')}</td><td>{html.escape(suffix)}</td></tr>"

    cards: list[str] = []
    for index, row in enumerate(cases, start=1):
        command = "../../../work/v28_blind/command_audio/" + row["row_id"] + ".wav"
        wake = "../../../work/v28_blind/wake_audio/" + row["row_id"] + ".wav"
        outputs = [
            table_row("V5", row["v5_text"]),
            table_row("FireRed raw", row["firered_raw_text"]),
            table_row("FireRed guarded", row["firered_text"]),
            table_row("SenseVoice", row["sensevoice_text"]),
            table_row("Paraformer", row["paraformer_text"]),
            table_row("V32 v1", row["v32_v1_best_text"]),
            table_row("V32b e20", row["v32b_epoch20_text"]),
            table_row("V32c e07", row["v32c_epoch07_text"]),
            table_row("V32c e08", row["v32c_epoch08_text"]),
            table_row("分离轨", row["separated_text"] if row["separated_available"] else "（不可用）"),
            table_row("Qwen3-4B", row["qwen3_4b_text"], "选择=" + str(row["qwen3_4b_source"])),
            table_row("Qwen3.5-2B", row["qwen3_5_2b_text"], "选择=" + str(row["qwen3_5_2b_source"])),
        ]
        reveal = [
            table_row("参考文本", row["reference_text"]),
            table_row("同硬门两路 oracle", row["oracle2_locked_text"], f"来源={row['oracle2_locked_source']}；错误={row['oracle2_locked_errors']}"),
            table_row("解除硬门两路 oracle", row["oracle2_full_text"], f"来源={row['oracle2_full_source']}；错误={row['oracle2_full_errors']}"),
            table_row("解除硬门两路 raw oracle", row["oracle2_raw_text"], f"来源={row['oracle2_raw_source']}；错误={row['oracle2_raw_errors']}"),
            table_row("三路 oracle", row["oracle3_full_text"], f"来源={row['oracle3_full_source']}；错误={row['oracle3_full_errors']}"),
            table_row("差距分解", "", f"selector={row['q35_selector_gap']}；hard_gate={row['hard_gate_gap']}；guard={row['firered_guard_gap']}；separation={row['extra_separation_gap']}"),
        ]
        cards.append(
            f"<section class='card'><h2>{index:02d}. {html.escape(row['review_category'])} · {html.escape(row['row_id'])}</h2>"
            f"<p>{html.escape(row['review_description'])}</p><div class='audio'><div><b>待识别音频</b><audio controls preload='none' src='{command}'></audio></div>"
            f"<div><b>唤醒音频</b><audio controls preload='none' src='{wake}'></audio></div></div>"
            f"<table>{''.join(outputs)}</table><details><summary>听完后展开：参考文本、oracle 与差距</summary><table>{''.join(reveal)}</table></details></section>"
        )
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>V36 各专家输出与 Oracle 差距</title>
<style>body{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1180px;margin:24px auto;background:#f5f7fa;color:#172033}.note{color:#4b5563}.card{background:#fff;border:1px solid #d8dee9;border-radius:10px;padding:16px;margin:14px 0}h2{font-size:18px;margin:0}.audio{display:flex;gap:24px;flex-wrap:wrap;margin:12px 0}.audio div{min-width:340px}audio{display:block;width:340px;margin-top:5px}table{border-collapse:collapse;width:100%;margin:10px 0}th,td{border:1px solid #d8dee9;padding:7px;text-align:left;vertical-align:top}th{width:145px;background:#f1f5f9}td:last-child{width:230px}details{margin-top:10px}summary{cursor:pointer;font-weight:600}</style>
<body><h1>V36 各专家输出 + 两个 Qwen 候选 + Oracle（40 条）</h1><p class='note'>先听音频并比较各输出，最后展开参考文本。Oracle 使用标签，只是事后上界，不能用于推理。</p>""" + "\n".join(cards) + "</body></html>"
    return atomic_text(path, page)


def build_report(metrics: list[dict[str, Any]], decomposition: dict[str, int], receipt: dict[str, Any]) -> str:
    table = ["| 系统 | 范围 | 错误字符 | CER | RR |", "| --- | --- | ---: | ---: | ---: |"]
    for row in metrics:
        table.append(f"| {row['system']} | {row['scope']} | {row['errors']} | {row['cer']:.6f} | {row['rr']:.6f} |")
    text = [
        "# V36 各专家输出与 Oracle 差距审计",
        "",
        "本审计复用已经解封的 V30 P0m 与 V36 评估产物，没有重新读取 Dataset A key，也没有修改或重跑 V36。",
        "",
        *table,
        "",
        "## 为什么 Qwen3.5 没有接近三路 Oracle",
        "",
        f"Qwen3.5 为 {decomposition['q35_errors']} 个错误，三路 Oracle 为 {decomposition['oracle3_errors']} 个，差距共 {decomposition['total_gap']} 个字符：",
        "",
        f"- 选择器损失：{decomposition['selector_gap']}。在相同 V5/FireRed 候选、相同 V5 硬门下，标签 Oracle 还能从 {decomposition['q35_errors']} 降到 {decomposition['oracle2_locked_errors']}。",
        f"- 硬门损失：{decomposition['hard_gate_gap']}。V36 不处理 V5 拒识的 312 条正样本；解除硬门后两路 Oracle 从 {decomposition['oracle2_locked_errors']} 降到 {decomposition['oracle2_full_errors']}。",
        f"- FireRed 守卫口径：{decomposition['firered_guard_gap']}。V36 的固有文本守卫与 V30 raw oracle 不同；去掉守卫后从 {decomposition['oracle2_full_errors']} 降到 {decomposition['oracle2_raw_errors']}。",
        f"- 候选集损失：{decomposition['separation_gap']}。加入 P0l 分离轨后，Oracle 从 {decomposition['oracle2_raw_errors']} 降到 {decomposition['oracle3_errors']}。",
        "",
        "因此主要差距不是语言流畅度，也不只是 prompt：最大项是为了 RR 而保留的 V5 硬拒识。纯文本 Qwen 只能优化已接受样本中的 424 个 V5/FireRed 分歧，无法获得 oracle 在误拒样本上的救援收益。",
        "",
        f"V30 三路 Oracle 的来源计数为：`{json.dumps(receipt['p0m_receipt']['selection_counts'], ensure_ascii=False, sort_keys=True)}`。它逐条读取参考文本选最小 CER，不能视为可部署 selector。",
        "",
    ]
    return "\n".join(text)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"oracle-gap audit output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    rows, receipts = build_rows()
    metrics = system_metrics(rows)
    metric_by_name = {row["system"]: row for row in metrics}
    q35_errors = int(metric_by_name["Qwen3.5-2B smart-home"]["errors"])
    oracle2_locked = int(metric_by_name["V5/FireRed oracle, hard-gated"]["errors"])
    oracle2_full = int(metric_by_name["V5/FireRed oracle, gate removed"]["errors"])
    oracle2_raw = int(metric_by_name["V5/FireRed raw oracle, gate removed"]["errors"])
    oracle3 = int(metric_by_name["V5/FireRed/separated oracle"]["errors"])
    decomposition = {
        "q35_errors": q35_errors,
        "oracle2_locked_errors": oracle2_locked,
        "oracle2_full_errors": oracle2_full,
        "oracle2_raw_errors": oracle2_raw,
        "oracle3_errors": oracle3,
        "selector_gap": q35_errors - oracle2_locked,
        "hard_gate_gap": oracle2_locked - oracle2_full,
        "firered_guard_gap": oracle2_full - oracle2_raw,
        "separation_gap": oracle2_raw - oracle3,
        "total_gap": q35_errors - oracle3,
    }
    if decomposition["total_gap"] != decomposition["selector_gap"] + decomposition["hard_gate_gap"] + decomposition["firered_guard_gap"] + decomposition["separation_gap"]:
        raise RuntimeError("oracle-gap decomposition is not additive")
    outputs_hash = atomic_csv(OUTPUT / "all_model_outputs.csv", rows, list(rows[0]))
    summary_hash = atomic_csv(OUTPUT / "system_summary.csv", metrics, list(metrics[0]))
    cases = select_review(rows)
    for index, row in enumerate(cases, start=1):
        row["review_index"] = index
    cases_hash = atomic_csv(OUTPUT / "review_cases.csv", cases, list(cases[0]))
    notes = [{"review_index": row["review_index"], "row_id": row["row_id"], "manual_transcript": "", "target_present": "", "same_speaker_as_wake": "", "best_expert_output": "", "qwen_choice_reasonable": "", "notes": ""} for row in cases]
    notes_hash = atomic_csv(OUTPUT / "manual_notes_template.csv", notes, list(notes[0]))
    html_hash = build_html(cases, OUTPUT / "review.html")
    report_hash = atomic_text(OUTPUT / "REPORT.md", build_report(metrics, decomposition, receipts))
    protected = {name: sha256(ROOT / name) for name in ["src/infer.py", "run_final.ps1", "configs/speaker_aware_v5_post_block.yaml"]}
    audit = {
        "artifact_type": "v36_posthoc_all_expert_oracle_gap_audit",
        "created_at": utc_now(),
        "status": "DESCRIPTIVE_POSTHOC_AUDIT_ONLY",
        "dataset_a_key_opened": False,
        "labels_reused_from_already_evaluated_artifacts": True,
        "v36_modified_or_rerun": False,
        "decomposition": decomposition,
        "review": {"cases": len(cases), "categories": dict(sorted(Counter(row["review_category"] for row in cases).items()))},
        "inputs": {str(path): sha256(path) for path in [V36 / "evaluation_receipt.json", V36 / "a_evaluation_rows.csv", V36 / Q4 / "selection.jsonl", V36 / Q35 / "selection.jsonl", P0M_RECEIPT, P0M_ROWS, V5_PATH, FIRE_PATH, SENSE_PATH, PARA_PATH, V32_PATH, MANIFEST_PATH]},
        "artifacts": {"all_model_outputs_sha256": outputs_hash, "system_summary_sha256": summary_hash, "review_cases_sha256": cases_hash, "manual_notes_sha256": notes_hash, "review_html_sha256": html_hash, "report_sha256": report_hash},
        "protected_files": protected,
    }
    receipt_hash = atomic_json(OUTPUT / "AUDIT_RECEIPT.json", audit)
    print(json.dumps({"output": str(OUTPUT), "receipt_sha256": receipt_hash, "decomposition": decomposition, "review_cases": len(cases)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
