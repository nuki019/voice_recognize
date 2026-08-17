from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "cross_version_listening_review"
HTML_PATH = ROOT / "cross_version_listening_review.html"
MANIFEST_PATH = OUTPUT_DIR / "cross_version_listening_manifest.csv"

SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|]")
SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def normalize_text(value: object) -> str:
    text = SPECIAL_TOKEN_RE.sub("", str(value or "").strip())
    text = SPACE_RE.sub("", text)
    return PUNCT_RE.sub("", text).lower()


def edit_distance(ref: str, hyp: str) -> int:
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        current = [i]
        for j, hc in enumerate(hyp, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[-1] + 1,
                    previous[j - 1] + (0 if rc == hc else 1),
                )
            )
        previous = current
    return previous[-1]


def error_count(reference: object, hypothesis: object) -> int:
    return edit_distance(normalize_text(reference), normalize_text(hypothesis))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def bool_value(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def raw_status_note(row: dict, model_name: str) -> str:
    status = str(row.get("status") or "unknown")
    error = str(row.get("error_type") or row.get("error") or "").strip()
    if status == "ok":
        return f"{model_name} 推理正常完成，但 ASR 返回了空文本。"
    return f"{model_name} 推理失败：{error or status}。"


def v5_empty_note(row: dict) -> str:
    reason = str(row.get("reason") or "")
    raw_text = str(row.get("raw_asr_text") or "").strip()
    explanations = {
        "post_asr_block": "输出守卫拒识：ASR 有结果，但命中了长文本低分拦截规则。",
        "calibrated_model_keep_reject_dynamic_low_reject_below_rescue_min": "说话人门拒识：目标说话人证据低于救援下限。",
        "calibrated_model_keep_reject_dynamic_gray_reject_low_domain_score": "灰区拒识：说话人证据不足且领域分较低。",
        "calibrated_model_keep_reject_dynamic_low_reject_low_domain_score": "说话人低分且领域分较低，因此拒识。",
    }
    message = explanations.get(reason, f"V5 已拒识；记录原因：{reason or '未知'}。")
    if raw_text:
        message += f" 清空前 ASR：{raw_text}"
    return message


def file_uri(path_value: object) -> str:
    path = Path(str(path_value)).resolve()
    relative = path.relative_to(ROOT).as_posix()
    return quote(relative, safe="/_")


def build_rows() -> list[dict]:
    key_rows = read_jsonl(ROOT / "work" / "v25a_blind" / "evaluation_key.jsonl")
    v27_rows = read_csv(ROOT / "outputs" / "v27a_firered_evaluation" / "v27a_firered_vs_v5_rows.csv")
    firered_rows = read_jsonl(ROOT / "outputs" / "v27a_firered_shadow" / "raw.jsonl")
    sense_rows = read_jsonl(ROOT / "outputs" / "v25a" / "raw" / "sensevoice_small" / "raw.jsonl")
    para_rows = read_jsonl(ROOT / "outputs" / "v25a" / "raw" / "paraformer_large" / "raw.jsonl")
    v28_rows = read_csv(ROOT / "outputs" / "v28s_rescue_guarded_successor_shadow" / "a_evaluation_rows.csv")
    v28_prediction_rows = read_jsonl(ROOT / "outputs" / "v28s_rescue_guarded_successor_shadow" / "predictions.jsonl")
    v5_audit_rows = read_csv(ROOT / "outputs" / "audit_rows_v5_post_block.csv")
    common_rows = read_csv(ROOT / "outputs" / "v25a" / "evaluation" / "all_models_common_errors.csv")

    by_id = {row["row_id"]: row for row in key_rows}
    v27_by_id = {row["row_id"]: row for row in v27_rows}
    firered_by_id = {row["row_id"]: row for row in firered_rows}
    sense_by_id = {row["row_id"]: row for row in sense_rows}
    para_by_id = {row["row_id"]: row for row in para_rows}
    v28_by_id = {row["row_id"]: row for row in v28_rows}
    v28_prediction_by_id = {row["row_id"]: row for row in v28_prediction_rows}
    v5_audit_by_id = {row["id"].replace("\\", "/"): row for row in v5_audit_rows}
    common_ids = {row["row_id"] for row in common_rows}

    combined: list[dict] = []
    for row_id, key in by_id.items():
        v27 = v27_by_id[row_id]
        v28 = v28_by_id[row_id]
        v28_prediction = v28_prediction_by_id[row_id]
        firered = firered_by_id[row_id]
        sense = sense_by_id[row_id]
        para = para_by_id[row_id]
        v5_audit = v5_audit_by_id[f"{key['split']}/cmd_{key['original_id']}.wav"]
        reference = key.get("reference_text") or ""
        models = {
            "v5": v27.get("v5_text") or "",
            "firered_raw": v27.get("firered_raw_text") or "",
            "firered_guarded": v27.get("firered_final_text") or "",
            "sensevoice": sense.get("text") or "",
            "paraformer": para.get("text") or "",
            "v28s": v28.get("candidate_text") or "",
        }
        empty_notes = {}
        if not normalize_text(models["v5"]):
            empty_notes["v5"] = v5_empty_note(v5_audit)
        if not normalize_text(models["firered_raw"]):
            empty_notes["firered_raw"] = raw_status_note(firered, "FireRed")
        if not normalize_text(models["firered_guarded"]):
            if bool_value(v27.get("v5_rejected")):
                raw = str(models["firered_raw"] or "").strip()
                empty_notes["firered_guarded"] = "继承 V5 拒识掩码，未采用 FireRed 结果。" + (f" FireRed 原始识别：{raw}" if raw else "")
            else:
                empty_notes["firered_guarded"] = raw_status_note(firered, "FireRed")
        if not normalize_text(models["sensevoice"]):
            empty_notes["sensevoice"] = raw_status_note(sense, "SenseVoice")
        if not normalize_text(models["paraformer"]):
            empty_notes["paraformer"] = raw_status_note(para, "Paraformer")
        if not normalize_text(models["v28s"]):
            reasons = list(v28_prediction.get("guard_reasons") or [])
            raw = str(models["firered_raw"] or "").strip()
            if reasons:
                reason_text = "、".join({"empty": "空文本", "repeated": "重复文本", "invalid_characters": "非法字符"}.get(value, value) for value in reasons)
                empty_notes["v28s"] = f"输出守卫拦截：{reason_text}；已回退到 V5 空输出。" + (f" FireRed 原始识别：{raw}" if raw else "")
            elif bool_value(v27.get("v5_rejected")) and not bool(v28_prediction.get("gate")):
                empty_notes["v28s"] = f"未通过目标说话人 presence gate，保持 V5 拒识（top2={float(v28_prediction['top2_mean']):.2f}，raw={float(v28_prediction['raw_max']):.2f}）。" + (f" FireRed 原始识别：{raw}" if raw else "")
            else:
                empty_notes["v28s"] = "候选最终为空；现有记录无法进一步区分原因。"
        errors = {
            name: error_count(reference, text) if key["split"] == "pos" else None
            for name, text in models.items()
        }
        finite_errors = [value for value in errors.values() if value is not None]
        combined.append(
            {
                "row_id": row_id,
                "original_id": key["original_id"],
                "split": key["split"],
                "reference": reference,
                "wake_text": key.get("wake_text") or "",
                "command_audio": file_uri(key["command_source"]),
                "wake_audio": file_uri(key["wake_source"]),
                "command_path": str(key["command_source"]),
                "wake_path": str(key["wake_source"]),
                "v5_rejected": bool_value(v27.get("v5_rejected")),
                "v28_gate": bool_value(v28.get("gate")),
                "common_failure": row_id in common_ids,
                "firered_unsafe": any(
                    [
                        bool_value(v27.get("empty")),
                        bool_value(v27.get("repeated")),
                        int(v27.get("invalid_characters") or 0) > 0,
                        bool_value(v27.get("length_outlier")),
                    ]
                ),
                "models": models,
                "empty_notes": empty_notes,
                "errors": errors,
                "error_spread": (max(finite_errors) - min(finite_errors)) if finite_errors else 0,
                "firered_gain_vs_v5": (errors["v5"] - errors["firered_raw"]) if key["split"] == "pos" else 0,
            }
        )
    return combined


def select_cases(rows: list[dict]) -> list[dict]:
    selected: list[dict] = []
    used: set[str] = set()

    def add(category: str, label: str, count: int, candidates: list[dict], reason_fn) -> None:
        added = 0
        for row in candidates:
            if row["row_id"] in used:
                continue
            item = dict(row)
            item["category"] = category
            item["category_label"] = label
            item["selection_reason"] = reason_fn(row)
            selected.append(item)
            used.add(row["row_id"])
            added += 1
            if added == count:
                break
        if added != count:
            raise RuntimeError(f"Category {category} expected {count}, selected {added}")

    rescue = sorted(
        [r for r in rows if r["split"] == "pos" and r["v5_rejected"] and r["firered_gain_vs_v5"] > 0],
        key=lambda r: (-r["firered_gain_vs_v5"], r["errors"]["firered_raw"], r["row_id"]),
    )
    add(
        "A",
        "V5误拒，FireRed可救",
        12,
        rescue,
        lambda r: f"FireRed raw 相对 V5 少 {r['firered_gain_vs_v5']} 个字符错误",
    )

    accepted_better = sorted(
        [r for r in rows if r["split"] == "pos" and not r["v5_rejected"] and r["firered_gain_vs_v5"] > 0],
        key=lambda r: (-r["firered_gain_vs_v5"], r["errors"]["firered_raw"], r["row_id"]),
    )
    add(
        "B",
        "V5已接受，FireRed纠错",
        10,
        accepted_better,
        lambda r: f"已接受样本中 FireRed raw 少 {r['firered_gain_vs_v5']} 个字符错误",
    )

    protect = sorted(
        [
            r
            for r in rows
            if r["split"] == "pos"
            and (r["firered_unsafe"] or r["errors"]["firered_raw"] > r["errors"]["v5"])
        ],
        key=lambda r: (
            not r["firered_unsafe"],
            -(r["errors"]["firered_raw"] - r["errors"]["v5"]),
            r["row_id"],
        ),
    )
    add(
        "C",
        "V5保护 / FireRed风险",
        6,
        protect,
        lambda r: "FireRed 输出安全异常" if r["firered_unsafe"] else f"FireRed 多 {r['errors']['firered_raw'] - r['errors']['v5']} 个字符错误",
    )

    common = sorted(
        [
            r
            for r in rows
            if r["split"] == "pos"
            and r["common_failure"]
            and all((r["errors"][name] or 0) > 0 for name in ["v5", "firered_raw", "sensevoice", "paraformer"])
        ],
        key=lambda r: (-min(r["errors"][name] for name in ["v5", "firered_raw", "sensevoice", "paraformer"]), -r["error_spread"], r["row_id"]),
    )
    add(
        "D",
        "多模型共同失败",
        8,
        common,
        lambda r: "V5、FireRed、SenseVoice、Paraformer 均存在字符错误",
    )

    rr_risk = sorted(
        [
            r
            for r in rows
            if r["split"] == "neg"
            and (normalize_text(r["models"]["v5"]) or (not normalize_text(r["models"]["v5"]) and normalize_text(r["models"]["v28s"])))
        ],
        key=lambda r: (
            0 if (not normalize_text(r["models"]["v5"]) and normalize_text(r["models"]["v28s"])) else 1,
            -len(normalize_text(r["models"]["v28s"] or r["models"]["v5"])),
            r["row_id"],
        ),
    )
    add(
        "E",
        "RR风险样本",
        8,
        rr_risk,
        lambda r: "V28s 新增误接受" if not normalize_text(r["models"]["v5"]) else "V5 已误接受",
    )

    conflict = sorted(
        [
            r
            for r in rows
            if r["split"] == "pos"
            and min(r["errors"].values()) == 0
            and max(r["errors"].values()) >= 3
        ],
        key=lambda r: (-r["error_spread"], r["row_id"]),
    )
    add(
        "F",
        "模型强分歧",
        6,
        conflict,
        lambda r: f"最佳模型 0 错误，最差模型 {max(r['errors'].values())} 个错误",
    )

    for index, item in enumerate(selected, start=1):
        item["review_index"] = index
        item["total_cases"] = len(selected)
    return selected


def write_manifest(cases: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "review_index",
        "category",
        "category_label",
        "row_id",
        "original_id",
        "split",
        "selection_reason",
        "command_path",
        "wake_path",
        "reference",
        "v5_text",
        "firered_raw_text",
        "sensevoice_text",
        "paraformer_text",
        "v28s_text",
    ]
    with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in cases:
            writer.writerow(
                {
                    "review_index": item["review_index"],
                    "category": item["category"],
                    "category_label": item["category_label"],
                    "row_id": item["row_id"],
                    "original_id": item["original_id"],
                    "split": item["split"],
                    "selection_reason": item["selection_reason"],
                    "command_path": item["command_path"],
                    "wake_path": item["wake_path"],
                    "reference": item["reference"],
                    "v5_text": item["models"]["v5"],
                    "firered_raw_text": item["models"]["firered_raw"],
                    "sensevoice_text": item["models"]["sensevoice"],
                    "paraformer_text": item["models"]["paraformer"],
                    "v28s_text": item["models"]["v28s"],
                }
            )


def html_document(cases: list[dict]) -> str:
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("</script>", "<\\/script>")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>XH-202615 交叉版本盲听复核</title>
  <style>
    :root {{ color-scheme: light dark; --bg:#f3f5f8; --panel:#fff; --text:#18202a; --muted:#667085; --line:#d9dee7; --accent:#2764d8; --soft:#eaf1ff; --danger:#b42318; --ok:#067647; }}
    @media (prefers-color-scheme:dark) {{ :root {{ --bg:#11151b; --panel:#1a2029; --text:#edf1f7; --muted:#a6afbd; --line:#36404d; --accent:#78a8ff; --soft:#202e46; --danger:#ff8b81; --ok:#67d7a3; }} }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--text); font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif; }}
    button,input,select,textarea {{ font:inherit; }}
    button {{ cursor:pointer; }}
    .shell {{ width:min(1040px,100%); margin:auto; padding:20px; }}
    header {{ display:flex; gap:16px; justify-content:space-between; align-items:flex-start; margin-bottom:14px; }}
    h1 {{ margin:0; font-size:24px; font-weight:650; }}
    .sub {{ margin:4px 0 0; color:var(--muted); }}
    .toolbar {{ display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; }}
    .btn {{ border:1px solid var(--line); background:var(--panel); color:var(--text); border-radius:9px; padding:8px 12px; }}
    .btn.primary {{ background:var(--accent); color:white; border-color:var(--accent); }}
    .progress-row {{ display:grid; grid-template-columns:auto 1fr auto; gap:12px; align-items:center; margin:10px 0; }}
    progress {{ width:100%; height:10px; accent-color:var(--accent); }}
    .card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px; margin:12px 0; }}
    .case-head {{ display:flex; flex-wrap:wrap; gap:8px 14px; justify-content:space-between; align-items:center; }}
    .badge {{ display:inline-block; border-radius:999px; padding:3px 9px; background:var(--soft); color:var(--accent); font-size:13px; }}
    .muted {{ color:var(--muted); }}
    .help {{ margin:6px 0 0; color:var(--muted); font-size:13px; }}
    .help details {{ margin-top:5px; }}
    .help summary {{ cursor:pointer; color:var(--accent); }}
    .help ul {{ margin:6px 0 0; padding-left:20px; }}
    .audio-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:14px; }}
    .audio-box {{ border-top:1px solid var(--line); padding-top:12px; }}
    audio {{ width:100%; margin-top:7px; }}
    h2 {{ margin:0; font-size:19px; }}
    h3 {{ margin:0 0 10px; font-size:16px; }}
    .form-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }}
    label.field {{ display:grid; gap:6px; }}
    label.field > span {{ font-weight:600; }}
    select,input[type="text"],textarea {{ width:100%; border:1px solid var(--line); background:var(--panel); color:var(--text); border-radius:8px; padding:9px 10px; }}
    textarea {{ min-height:90px; resize:vertical; }}
    .checks {{ display:flex; flex-wrap:wrap; gap:8px 14px; }}
    .checks label {{ display:flex; gap:5px; align-items:center; }}
    .wide {{ grid-column:1/-1; }}
    .reveal {{ display:none; }}
    .reveal.open {{ display:block; }}
    .truth {{ display:grid; grid-template-columns:1fr 2fr; gap:12px; padding:12px; background:var(--soft); border-radius:9px; margin-bottom:12px; }}
    .models {{ display:grid; gap:8px; }}
    .model {{ display:grid; grid-template-columns:150px 1fr auto; gap:10px; align-items:start; padding:10px 0; border-bottom:1px solid var(--line); }}
    .model:last-child {{ border-bottom:0; }}
    .model-name {{ font-weight:650; }}
    .err {{ color:var(--muted); white-space:nowrap; }}
    .empty-note {{ grid-column:2/-1; color:var(--danger); font-size:13px; }}
    .model-review {{ grid-column:2/-1; display:grid; grid-template-columns:180px minmax(0,1fr); gap:8px; }}
    .model-review select,.model-review input {{ margin:0; }}
    .nav {{ display:grid; grid-template-columns:1fr auto 1fr; gap:10px; align-items:center; position:sticky; bottom:0; background:color-mix(in srgb,var(--bg) 92%,transparent); padding:12px 0; backdrop-filter:blur(8px); }}
    .nav .next {{ justify-self:end; }}
    .saved {{ color:var(--ok); text-align:center; min-width:110px; }}
    .hidden {{ display:none!important; }}
    .filter-row {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }}
    @media (max-width:720px) {{ .shell {{ padding:12px; }} header {{ display:block; }} .toolbar {{ justify-content:flex-start; margin-top:10px; }} .audio-grid,.form-grid {{ grid-template-columns:1fr; }} .wide {{ grid-column:auto; }} .truth {{ grid-template-columns:1fr; }} .model {{ grid-template-columns:1fr; }} .empty-note,.model-review {{ grid-column:auto; }} .model-review {{ grid-template-columns:1fr; }} .err {{ white-space:normal; }} }}
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div><h1>交叉版本盲听复核</h1><p class="sub">50 条分层样本 · 先听后揭示 · 标注只用于归因与下一轮外部协议</p></div>
      <div class="toolbar">
        <button class="btn" id="exportJson">导出 JSON</button>
        <button class="btn" id="exportCsv">导出 CSV</button>
        <label class="btn">导入 JSON<input class="hidden" id="importJson" type="file" accept="application/json"></label>
      </div>
    </header>

    <div class="progress-row"><strong id="counter"></strong><progress id="progress" max="50"></progress><span id="doneCount" class="muted"></span></div>
    <div class="filter-row" id="filters"></div>

    <section class="card">
      <div class="case-head"><div><span class="badge" id="category"></span> <span class="muted" id="rowId"></span></div><span id="reason" class="muted"></span></div>
      <div class="audio-grid">
        <div class="audio-box"><strong>待识别音频</strong><audio id="commandAudio" controls preload="metadata"></audio></div>
        <div class="audio-box"><strong>唤醒音频</strong><audio id="wakeAudio" controls preload="metadata"></audio><div class="muted">唤醒文本在揭示后显示</div></div>
      </div>
    </section>

    <section class="card">
      <h2>第一阶段：盲听判断</h2>
      <div class="form-grid" style="margin-top:14px">
        <label class="field"><span>你听到的目标内容</span><input type="text" data-field="heard_text" placeholder="先按听感转写，不看模型答案"></label>
        <label class="field"><span>目标说话人是否出现</span><select data-field="target_presence"><option value="">未判断</option><option>明确出现</option><option>可能出现</option><option>没有出现</option><option>无法判断</option></select></label>
        <label class="field"><span>目标内容可懂度</span><select data-field="intelligibility"><option value="">未判断</option><option value="5">5 完全清楚</option><option value="4">4 大部分清楚</option><option value="3">3 部分可懂</option><option value="2">2 极少可懂</option><option value="1">1 完全不可懂</option></select></label>
        <label class="field"><span>唤醒与命令是否同一说话人</span><select data-field="same_speaker"><option value="">未判断</option><option>很确定相同</option><option>可能相同</option><option>不确定</option><option>可能不同</option><option>很确定不同</option></select></label>
        <label class="field"><span>重叠情况</span><select data-field="overlap"><option value="">未判断</option><option>无重叠</option><option>轻微重叠</option><option>部分重叠</option><option>严重重叠</option><option>全程被覆盖</option></select></label>
        <label class="field"><span>主导声音</span><select data-field="dominant"><option value="">未判断</option><option>目标说话人</option><option>非目标说话人</option><option>两者相当</option><option>纯噪声/无语音</option><option>无法判断</option></select></label>
        <div class="field wide"><span>声学问题（可多选）</span><div class="checks" data-check-group="acoustic"><label><input type="checkbox" value="背景人声">背景人声</label><label><input type="checkbox" value="稳态噪声">稳态噪声</label><label><input type="checkbox" value="瞬态噪声">瞬态噪声</label><label><input type="checkbox" value="音乐/电视">音乐/电视</label><label><input type="checkbox" value="混响">混响</label><label><input type="checkbox" value="低音量">低音量</label><label><input type="checkbox" value="削波失真">削波失真</label><label><input type="checkbox" value="疑似VAD截断">疑似VAD截断</label><label><input type="checkbox" value="无明显问题">无明显问题</label></div></div>
        <label class="field wide"><span>盲听备注</span><textarea data-field="blind_comment" placeholder="口音、断句、噪声位置、目标被覆盖的时间段等"></textarea></label>
      </div>
      <button class="btn primary" id="revealBtn" style="margin-top:14px">揭示参考与模型结果</button>
    </section>

    <section class="card reveal" id="revealPanel">
      <h2>第二阶段：对照归因</h2>
      <div class="truth"><div><strong>真实类别</strong><div id="truthSplit"></div><div class="muted" id="wakeText"></div></div><div><strong>参考文本</strong><div id="reference"></div></div></div>
      <div class="help">说明：这些版本不负责转写唤醒词；“空输出”可能是 ASR 空文本，也可能是说话人门、presence gate 或输出守卫拒识，具体原因显示在对应模型下方。</div>
      <div class="models" id="models"></div>
      <div class="form-grid" style="margin-top:16px">
        <label class="field"><span>主观最佳输出</span><select data-field="best_model"><option value="">未选择</option><option>V5/V14</option><option>FireRed raw</option><option>V27a guarded</option><option>SenseVoice</option><option>Paraformer</option><option>V28s</option><option>没有可用输出</option></select></label>
        <label class="field"><span>参考标注可信度</span><select data-field="label_consistency"><option value="">未判断</option><option>可信</option><option>基本可信</option><option>存在歧义</option><option>疑似错误</option><option>无法判断</option></select></label>
        <div class="field wide"><span>失败归因（可多选）</span><div class="checks" data-check-group="attribution"><label><input type="checkbox" value="说话人决策">说话人决策</label><label><input type="checkbox" value="ASR声学错误">ASR声学错误</label><label><input type="checkbox" value="语言/上下文错误">语言/上下文错误</label><label><input type="checkbox" value="VAD截断">VAD截断</label><label><input type="checkbox" value="目标被覆盖">目标被覆盖</label><label><input type="checkbox" value="输出守卫">输出守卫</label><label><input type="checkbox" value="标签争议">标签争议</label><label><input type="checkbox" value="无明显错误">无明显错误</label></div><div class="help">说话人决策＝错拒/错放；ASR声学＝字音听错；语言/上下文＝同音词或语义选错；VAD＝头尾被切；目标被覆盖＝干扰人压住目标；输出守卫＝异常文本未拦或误拦；标签争议＝参考可能有误。</div></div>
        <label class="field"><span>建议研究路线</span><select data-field="next_route"><option value="">未选择</option><option>保守 presence rescue</option><option>V5/FireRed ASR selector</option><option>多ASR MBR/ROVER</option><option>VAD/断句修复</option><option>目标说话人 TSE/PSE</option><option>文本自身输出守卫</option><option>标签噪声审计</option><option>无需处理</option></select><div class="help"><details><summary>路线简释</summary><ul><li>presence rescue：只救目标人在场的高置信误拒。</li><li>ASR selector：逐条选择 V5 或 FireRed。</li><li>MBR/ROVER：多个 ASR 投票融合。</li><li>VAD：修复语音头尾和断句。</li><li>TSE/PSE：先提取目标说话人再识别。</li><li>输出守卫：拦截空、重复或异常文本。</li><li>标签审计：检查参考文本是否可靠。</li></ul></details></div></label>
        <label class="field"><span>判断置信度</span><select data-field="confidence"><option value="">未选择</option><option value="5">5 很高</option><option value="4">4 较高</option><option value="3">3 一般</option><option value="2">2 较低</option><option value="1">1 很低</option></select><div class="help">5＝非常确定；3＝有倾向但有歧义；1＝基本无法判断。</div></label>
        <label class="field wide"><span>揭示后详细评论</span><textarea data-field="revealed_comment" placeholder="哪个模型为什么更好、错误发生在哪个词、是否值得救援、潜在 RR 风险等"></textarea></label>
      </div>
    </section>

    <nav class="nav"><button class="btn" id="prevBtn">← 上一条</button><span class="saved" id="saveState">已自动保存</span><button class="btn next" id="nextBtn">下一条 →</button></nav>
  </main>
  <script>
    const CASES={payload};
    const STORAGE_KEY="xh202615-cross-version-listening-v1";
    const MODEL_LABELS={{v5:"V5 / V14 冻结输出",firered_raw:"FireRed raw",firered_guarded:"V27a guarded（继承V5掩码）",sensevoice:"SenseVoice raw",paraformer:"Paraformer raw",v28s:"V28s rescue_guarded"}};
    let state=JSON.parse(localStorage.getItem(STORAGE_KEY)||"{{}}");
    let index=0;
    let activeCategory="ALL";
    const $=id=>document.getElementById(id);
    function current(){{return CASES[index]}}
    function note(){{const id=current().row_id;state[id]??={{revealed:false,updated_at:""}};return state[id]}}
    function persist(){{note().updated_at=new Date().toISOString();localStorage.setItem(STORAGE_KEY,JSON.stringify(state));$("saveState").textContent="已自动保存";updateDone()}}
    function cleanModelText(value){{return String(value||"").replace(new RegExp("<"+String.fromCharCode(92)+"|[^|>]+"+String.fromCharCode(92)+"|>","g"),"")||"（空输出）"}}
    function updateDone(){{const done=CASES.filter(c=>{{const n=state[c.row_id]||{{}},reviews=Object.values(n.model_reviews||{{}});return Boolean(n.heard_text||n.blind_comment||n.revealed_comment||n.target_presence||reviews.some(r=>r.rating||r.comment))}}).length;$("doneCount").textContent=`已标注 ${{done}} / ${{CASES.length}}`;$("progress").value=done}}
    function categoryIndices(){{return CASES.map((c,i)=>[c,i]).filter(([c])=>activeCategory==="ALL"||c.category===activeCategory).map(([,i])=>i)}}
    function move(step){{const list=categoryIndices();let pos=list.indexOf(index);pos=(pos+step+list.length)%list.length;index=list[pos];render();window.scrollTo({{top:0,behavior:"smooth"}})}}
    function renderFilters(){{const cats=[...["ALL"],...new Set(CASES.map(c=>c.category))];$("filters").innerHTML=cats.map(cat=>`<button class="btn ${{cat===activeCategory?"primary":""}}" data-filter="${{cat}}">${{cat==="ALL"?"全部":cat+"类"}}</button>`).join("");document.querySelectorAll("[data-filter]").forEach(b=>b.onclick=()=>{{activeCategory=b.dataset.filter;const first=categoryIndices()[0];if(!categoryIndices().includes(index))index=first;renderFilters();render()}})}}
    function render(){{const c=current(),n=note();$("counter").textContent=`${{index+1}} / ${{CASES.length}}`;$("category").textContent=`${{c.category}} · ${{c.category_label}}`;$("rowId").textContent=c.row_id;$("reason").textContent=c.selection_reason;$("commandAudio").src=c.command_audio;$("wakeAudio").src=c.wake_audio;$("truthSplit").textContent=c.split==="pos"?"正样本":"负样本";$("wakeText").textContent=`唤醒文本：${{c.wake_text||"（无）"}}`;$("reference").textContent=c.reference||"（负样本无参考文本）";
      document.querySelectorAll("[data-field]").forEach(el=>el.value=n[el.dataset.field]||"");document.querySelectorAll("[data-check-group]").forEach(group=>{{const values=n[group.dataset.checkGroup]||[];group.querySelectorAll("input").forEach(box=>box.checked=values.includes(box.value))}});
      $("revealPanel").classList.toggle("open",Boolean(n.revealed));$("revealBtn").textContent=n.revealed?"已揭示（可继续修改标注）":"揭示参考与模型结果";
      n.model_reviews??={{}};
      $("models").innerHTML=Object.entries(MODEL_LABELS).map(([key,label])=>{{const err=c.errors[key],review=n.model_reviews[key]||{{}},rating=review.rating||"",isEmpty=cleanModelText(c.models[key])==="（空输出）";const metric=c.split==="pos"?`字符错误：${{err}}`:(isEmpty?"空输出":"非空文本");const options=["很好","可用","一般","较差","错误","不适用"].map(value=>`<option ${{rating===value?"selected":""}}>${{value}}</option>`).join("");const note=isEmpty&&c.empty_notes?.[key]?`<div class="empty-note">${{escapeHtml(c.empty_notes[key])}}</div>`:"";return `<div class="model"><div class="model-name">${{label}}</div><div>${{escapeHtml(cleanModelText(c.models[key]))}}</div><div class="err">${{metric}}</div>${{note}}<div class="model-review"><select aria-label="${{escapeHtml(label)}}表现评价" data-model-rating="${{key}}"><option value="">未评价</option>${{options}}</select><input type="text" aria-label="${{escapeHtml(label)}}评论" data-model-comment="${{key}}" value="${{escapeHtml(review.comment||"")}}" placeholder="对该模型的评论（可选）"></div></div>`}}).join("");
      bindModelReviews();
      $("prevBtn").disabled=categoryIndices().length<2;$("nextBtn").disabled=categoryIndices().length<2;updateDone()}}
    function escapeHtml(s){{return String(s).replace(/[&<>"']/g,ch=>ch==="&"?"&amp;":ch==="<"?"&lt;":ch===">"?"&gt;":ch.charCodeAt(0)===34?"&quot;":"&#39;")}}
    function bindModelReviews(){{document.querySelectorAll("[data-model-rating],[data-model-comment]").forEach(el=>el.addEventListener(el.matches("select")?"change":"input",()=>{{const key=el.dataset.modelRating||el.dataset.modelComment,n=note();n.model_reviews??={{}};n.model_reviews[key]??={{rating:"",comment:""}};n.model_reviews[key][el.dataset.modelRating?"rating":"comment"]=el.value;$("saveState").textContent="保存中…";persist()}}))}}
    document.querySelectorAll("[data-field]").forEach(el=>el.addEventListener("input",()=>{{note()[el.dataset.field]=el.value;$("saveState").textContent="保存中…";persist()}}));
    document.querySelectorAll("[data-check-group]").forEach(group=>group.addEventListener("change",()=>{{note()[group.dataset.checkGroup]=[...group.querySelectorAll("input:checked")].map(x=>x.value);persist()}}));
    $("revealBtn").onclick=()=>{{note().revealed=true;persist();render()}};$("prevBtn").onclick=()=>move(-1);$("nextBtn").onclick=()=>move(1);
    document.addEventListener("keydown",e=>{{if(["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName))return;if(e.key==="ArrowLeft")move(-1);if(e.key==="ArrowRight")move(1);if(e.key.toLowerCase()==="r")$("revealBtn").click();if(e.key===" "){{e.preventDefault();const a=$("commandAudio");a.paused?a.play():a.pause()}}}});
    function download(name,text,type){{const blob=new Blob([text],{{type}}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}}
    $("exportJson").onclick=()=>download("xh202615_cross_version_listening_annotations.json",JSON.stringify({{schema_version:1,exported_at:new Date().toISOString(),annotations:state}},null,2),"application/json");
    $("exportCsv").onclick=()=>{{const fields=["review_index","category","row_id","target_presence","intelligibility","same_speaker","overlap","dominant","acoustic","heard_text","blind_comment","best_model","model_ratings","model_comments","label_consistency","attribution","next_route","confidence","revealed_comment","updated_at"],q=v=>`"${{String(v??"").replaceAll('"','""')}}"`,modelSummary=(n,field)=>Object.keys(MODEL_LABELS).map(key=>{{const value=n.model_reviews?.[key]?.[field];return value?`${{key}}=${{value}}`:""}}).filter(Boolean).join("|");const lines=[fields.join(","),...CASES.map(c=>{{const n=state[c.row_id]||{{}};return fields.map(f=>q(f==="model_ratings"?modelSummary(n,"rating"):f==="model_comments"?modelSummary(n,"comment"):f in c?c[f]:Array.isArray(n[f])?n[f].join("|"):n[f])).join(",")}})];download("xh202615_cross_version_listening_annotations.csv",String.fromCharCode(65279)+lines.join(String.fromCharCode(10)),"text/csv")}};
    $("importJson").onchange=async e=>{{const file=e.target.files[0];if(!file)return;const parsed=JSON.parse(await file.text());state=parsed.annotations||parsed;localStorage.setItem(STORAGE_KEY,JSON.stringify(state));render();e.target.value=""}};
    renderFilters();render();
  </script>
</body>
</html>"""


def main() -> None:
    rows = build_rows()
    cases = select_cases(rows)
    write_manifest(cases)
    HTML_PATH.write_text(html_document(cases), encoding="utf-8")
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    print(json.dumps({"html": str(HTML_PATH), "manifest": str(MANIFEST_PATH), "rows": len(cases), "categories": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
