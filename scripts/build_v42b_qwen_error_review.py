#!/usr/bin/env python3
"""Build a self-contained table UI for post-hoc V42b Qwen error attribution."""

from __future__ import annotations

import csv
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


ARTIFACT_ROOT = Path("D:/XH-202615_V42b_qwen35_all_expert_adjudicator")
SOURCE_FILES = {
    "manifest": ARTIFACT_ROOT / "neutral_all_expert_manifest.jsonl",
    "adjudications": ARTIFACT_ROOT / "qwen35_adjudications_sealed.jsonl",
    "evaluation": ARTIFACT_ROOT / "v42b_a_evaluation_rows.csv",
    "evaluation_key": ROOT / "work" / "v25a_blind" / "evaluation_key.jsonl",
    "prediction_seal": ARTIFACT_ROOT / "V42B_PREDICTION_SEAL_RECEIPT.json",
    "evaluation_receipt": ARTIFACT_ROOT / "V42B_EVALUATION_RECEIPT.json",
}
OUTPUT_HTML = ROOT / "v42b_qwen_error_review.html"
OUTPUT_ROOT = ROOT / "outputs" / "v42b_qwen_error_review"
OUTPUT_RECEIPT = OUTPUT_ROOT / "BUILD_RECEIPT.json"

SOURCES = [
    "v5",
    "firered_raw",
    "sensevoice_small",
    "paraformer_large",
    "v32_v1_best",
    "v32b_epoch20",
    "v32c_epoch07",
    "v32c_epoch08",
    "separated_firered",
    "v41g",
]
SOURCE_NAMES = {
    "v5": "V5",
    "firered_raw": "FireRed raw",
    "sensevoice_small": "SenseVoice",
    "paraformer_large": "Paraformer",
    "v32_v1_best": "V32-v1",
    "v32b_epoch20": "V32b-e20",
    "v32c_epoch07": "V32c-e07",
    "v32c_epoch08": "V32c-e08",
    "separated_firered": "分离轨 FireRed",
    "v41g": "V41g",
    "reject": "拒识（空）",
}
LABELS = tuple("ABCDEFGHIJ")
SEED = "20260818"

INTENT_RE = re.compile(
    r"打开|关闭|开启|关掉|启动|停止|暂停|播放|切换|调到|调成|调低|调高|"
    r"设为|设置|增大|减小|降低|升高|帮我|请你|请帮|我要|我想|提醒|导航|"
    r"拨打|联系|查一下|告诉我|能不能|可不可以|空调|灯|窗帘|电视|音箱|"
    r"冰箱|烤箱|油烟机|扫地|风量|风速|温度|模式|色温|亮度|音量|"
    r"什么|怎么|如何|多少|为什么|为何|有没有|是否|哪里|哪儿|谁|吗[？?]?$|[？?]$"
)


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


def clean(value: Any) -> str:
    return str(value or "").strip()


def shuffled_sources(row_id: str) -> list[str]:
    return sorted(SOURCES, key=lambda source: hashlib.sha256(f"{SEED}|{row_id}|{source}".encode()).hexdigest())


def parse_choice(raw_output: str) -> str:
    start, end = raw_output.find("{"), raw_output.rfind("}")
    if start < 0 or end < start:
        return ""
    try:
        payload = json.loads(raw_output[start : end + 1])
    except json.JSONDecodeError:
        return ""
    return clean(payload.get("choice")).upper()


def support_counts(candidates: dict[str, str]) -> dict[str, int]:
    counts = Counter(normalize_text(text) for text in candidates.values() if normalize_text(text))
    return dict(counts)


def classify(
    split: str,
    reference: str,
    v5_text: str,
    qwen_text: str,
    action: str,
    parse_status: str,
    qwen_errors: int,
    oracle_errors: int,
    selected_support: int,
    maximum_support: int,
) -> tuple[str, str, str, bool]:
    if split == "neg":
        if not qwen_text:
            if parse_status != "ok":
                return (
                    "neg_safe_parse_fallback",
                    "负样本安全回退",
                    "Qwen 格式或 choice 无效，规则回退为空；结果碰巧是正确拒识。",
                    False,
                )
            return "neg_correct_reject", "负样本正确拒识", "Qwen 选择 reject，未误触发。", False
        if INTENT_RE.search(qwen_text):
            return (
                "neg_false_accept_intent",
                "误放：完整命令/问题",
                "文字本身像可执行命令或完整问题，但它来自负样本。纯文本 Qwen 看不到目标说话人身份。",
                True,
            )
        return (
            "neg_false_accept_background",
            "误放：新闻/对白/陈述",
            "文字不像明确的智能家居请求，Qwen 仍然放行，说明语义拒识规则执行不稳定。",
            True,
        )

    gap = qwen_errors - oracle_errors
    if action == "reject":
        if gap <= 0:
            return "pos_reject_tied", "拒识与池内最优并列", "候选池本身没有比空输出更好的文字。", False
        if parse_status != "ok":
            return (
                "pos_reject_parse",
                "误拒：格式/空候选",
                "Qwen 的 JSON、choice 或所选候选无效，固定安全规则把本条清空。",
                True,
            )
        if normalize_text(v5_text) and normalize_text(v5_text) == normalize_text(reference):
            return (
                "pos_reject_v5_exact",
                "误拒：V5 本来正确",
                "V5 已与参考答案完全一致，但 Qwen 仍选择 reject，属于明显的过度保守。",
                True,
            )
        if oracle_errors == 0:
            return (
                "pos_reject_oracle_exact",
                "误拒：正确候选已存在",
                "十路候选中已有零错误答案，Qwen 却把全部候选清空。",
                True,
            )
        return (
            "pos_reject_better_exists",
            "误拒：可用候选已存在",
            f"池内最优候选比空输出少 {gap} 个字符错误，Qwen 仍然拒识。",
            True,
        )

    if gap > 0:
        if selected_support == maximum_support and selected_support >= 2:
            return (
                "pos_wrong_majority",
                "选错：多数共识误导",
                "Qwen 选择了重复次数最多的文本，但多个相关 ASR 可能共同识别了同一错误说话人或同一错字。",
                True,
            )
        if oracle_errors == 0:
            return (
                "pos_wrong_exact_exists",
                "选错：正确候选已存在",
                "候选中已有零错误答案，但 Qwen 选择了另一条文字。",
                True,
            )
        return (
            "pos_wrong_suboptimal",
            "选错：未选池内最优",
            f"Qwen 所选文本比池内最优候选多 {gap} 个字符错误。",
            True,
        )
    if qwen_errors == 0:
        return "pos_exact", "选择正确", "Qwen 输出与参考答案完全一致。", False
    return "pos_tied_best", "已选池内并列最优", "输出仍有错误，但已达到当前候选池能够提供的最好水平。", False


def build_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    missing = [str(path) for path in SOURCE_FILES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing V42b sources:\n" + "\n".join(missing))

    manifest = {str(row["row_id"]): row for row in read_jsonl(SOURCE_FILES["manifest"])}
    adjudications = {str(row["row_id"]): row for row in read_jsonl(SOURCE_FILES["adjudications"])}
    evaluation = {str(row["row_id"]): row for row in read_csv(SOURCE_FILES["evaluation"])}
    keys = {str(row["row_id"]): row for row in read_jsonl(SOURCE_FILES["evaluation_key"])}
    row_ids = sorted(manifest, key=lambda value: int(value.rsplit("_", 1)[-1]))
    if len(row_ids) != 1838 or any(set(mapping) != set(row_ids) for mapping in (adjudications, evaluation, keys)):
        raise RuntimeError("V42b review sources do not contain the same 1838 row IDs")

    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for row_id in row_ids:
        item = evaluation[row_id]
        key = keys[row_id]
        adjudication = adjudications[row_id]
        candidates = {source: clean(manifest[row_id]["candidates"].get(source)) for source in SOURCES}
        split = clean(item["split"])
        reference = clean(item["reference_text"])
        qwen_text = clean(item["qwen_text"])
        oracle_text = clean(item["oracle_text"])
        qwen_errors = int(item["qwen_errors"])
        oracle_errors = int(item["oracle_errors"])
        parse_status = clean(adjudication.get("parse_status"))
        selected_source = clean(item["qwen_selected_source"])

        supports = support_counts(candidates)
        selected_support = supports.get(normalize_text(qwen_text), 0) if qwen_text else 0
        oracle_support = supports.get(normalize_text(oracle_text), 0) if oracle_text else sum(not text for text in candidates.values())
        maximum_support = max(supports.values(), default=0)
        empty_votes = sum(not normalize_text(text) for text in candidates.values())
        unique_nonempty = len(supports)
        reason_code, reason_label, reason_explanation, qwen_wrong = classify(
            split=split,
            reference=reference,
            v5_text=clean(item["v5_text"]),
            qwen_text=qwen_text,
            action=clean(item["qwen_action"]),
            parse_status=parse_status,
            qwen_errors=qwen_errors,
            oracle_errors=oracle_errors,
            selected_support=selected_support,
            maximum_support=maximum_support,
        )
        reasons[reason_label] += 1

        order = shuffled_sources(row_id)
        label_by_source = {source: LABELS[index] for index, source in enumerate(order)}
        candidate_rows: list[dict[str, Any]] = []
        for source in SOURCES:
            text = candidates[source]
            errors = cer_counts(reference, text)[0] if split == "pos" else (1 if text else 0)
            candidate_rows.append(
                {
                    "source": source,
                    "name": SOURCE_NAMES[source],
                    "label": label_by_source[source],
                    "text": text,
                    "errors": int(errors),
                    "support": supports.get(normalize_text(text), 0) if text else empty_votes,
                    "selected": source == selected_source,
                    "oracle": source == clean(item["oracle_source"]),
                }
            )

        harm_gap = (100 + len(normalize_text(qwen_text))) if split == "neg" and qwen_text else max(0, qwen_errors - oracle_errors)
        rows.append(
            {
                "row_id": row_id,
                "original_id": clean(key.get("original_id")),
                "split": split,
                "wake_text": clean(key.get("wake_text")),
                "reference": reference,
                "v5_text": clean(item["v5_text"]),
                "qwen_text": qwen_text,
                "qwen_action": clean(item["qwen_action"]),
                "selected_source": selected_source,
                "selected_source_name": SOURCE_NAMES.get(selected_source, selected_source or "—"),
                "qwen_errors": qwen_errors,
                "oracle_text": oracle_text,
                "oracle_source": clean(item["oracle_source"]),
                "oracle_source_name": SOURCE_NAMES.get(clean(item["oracle_source"]), clean(item["oracle_source"])),
                "oracle_errors": oracle_errors,
                "error_gap": qwen_errors - oracle_errors if split == "pos" else (1 if qwen_text else 0),
                "harm_gap": harm_gap,
                "parse_status": parse_status,
                "raw_output": clean(adjudication.get("raw_output")),
                "raw_choice": parse_choice(clean(adjudication.get("raw_output"))),
                "reason_code": reason_code,
                "reason_label": reason_label,
                "reason_explanation": reason_explanation,
                "qwen_wrong": qwen_wrong,
                "empty_votes": empty_votes,
                "selected_support": selected_support,
                "oracle_support": oracle_support,
                "maximum_support": maximum_support,
                "unique_nonempty": unique_nonempty,
                "candidate_rows": candidate_rows,
                "command_audio": f"datasetA/{split}/cmd_{clean(key.get('original_id'))}.wav",
                "wake_audio": f"datasetA/{split}/kws_{clean(key.get('original_id'))}.wav",
            }
        )

    summary = {
        "rows": len(rows),
        "wrong_rows": sum(bool(row["qwen_wrong"]) for row in rows),
        "negative_false_accepts": sum(row["split"] == "neg" and bool(row["qwen_text"]) for row in rows),
        "positive_false_rejects": sum(row["split"] == "pos" and row["qwen_action"] == "reject" for row in rows),
        "positive_suboptimal_selects": sum(
            row["split"] == "pos" and row["qwen_action"] != "reject" and row["qwen_errors"] > row["oracle_errors"]
            for row in rows
        ),
        "parse_failures": sum(row["parse_status"] != "ok" for row in rows),
        "reason_counts": dict(reasons.most_common()),
    }
    return rows, summary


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


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>V42b Qwen 全候选选错归因表</title>
<style>
:root{color-scheme:light;--bg:#f5f7fa;--panel:#fff;--text:#17202a;--muted:#657284;--line:#dfe5ec;--green:#e5f6eb;--green-strong:#bfe6cc;--yellow:#fff4ce;--red:#fde4e1;--red-strong:#f5bbb5;--blue:#e7f0ff;--shadow:0 8px 28px rgba(22,34,51,.09)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:"Microsoft YaHei UI","PingFang SC",system-ui,sans-serif;font-size:14px}button,input,select,textarea{font:inherit}button{cursor:pointer}.shell{max-width:1880px;margin:0 auto;padding:18px}.hero{display:flex;justify-content:space-between;gap:18px;align-items:flex-start;margin-bottom:14px}.hero h1{font-size:25px;margin:0 0 7px}.hero p{margin:0;color:var(--muted);line-height:1.65}.warning{background:var(--yellow);padding:9px 12px;border-radius:8px;max-width:560px;line-height:1.5}.stats{display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:10px;margin:14px 0}.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}.stat b{font-size:24px;font-weight:600;display:block;margin-top:4px}.stat small{color:var(--muted)}.controls{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;display:flex;flex-wrap:wrap;gap:10px;align-items:end;margin-bottom:12px;position:sticky;top:0;z-index:4;box-shadow:0 3px 12px rgba(22,34,51,.05)}.field{display:flex;flex-direction:column;gap:5px;min-width:130px}.field.search{flex:1;min-width:220px}.field label{font-size:12px;color:var(--muted)}input,select,textarea{border:1px solid #cbd4df;border-radius:7px;background:#fff;color:var(--text);padding:8px 9px;min-height:36px}.check{display:flex;align-items:center;gap:7px;min-height:36px}.check input{min-height:auto}.button{border:1px solid #bdc8d5;background:#fff;border-radius:7px;padding:8px 12px;color:var(--text)}.button.primary{background:#315f9d;color:#fff;border-color:#315f9d}.table-wrap{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:auto;box-shadow:var(--shadow)}table{border-collapse:collapse;width:100%;min-width:1500px}th,td{border-bottom:1px solid var(--line);padding:9px 8px;text-align:left;vertical-align:top;line-height:1.48}th{position:sticky;top:0;z-index:3;background:#edf2f7;font-size:12px;color:#455365;white-space:nowrap}tbody tr:hover{background:#f4f8fc}.row-bad{box-shadow:inset 4px 0 var(--red-strong)}.row-good{box-shadow:inset 4px 0 var(--green-strong)}.id-button{border:0;background:none;color:#245b9b;padding:0;text-decoration:underline;font-weight:600}.small{display:block;font-size:12px;color:var(--muted);margin-top:3px}.text-cell{max-width:280px;min-width:150px;white-space:normal;word-break:break-word}.empty{color:#9aa4af;font-style:italic}.badge{display:inline-block;border-radius:999px;padding:3px 8px;font-size:12px;white-space:nowrap;background:#edf1f5}.badge.bad{background:var(--red)}.badge.good{background:var(--green)}.badge.warn{background:var(--yellow)}.decision{font-weight:600}.heat-good{background:var(--green)}.heat-low{background:#f2f7df}.heat-mid{background:var(--yellow)}.heat-high{background:var(--red)}.pagination{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:12px 2px;color:var(--muted)}.pages{display:flex;gap:7px;align-items:center}dialog{width:min(1280px,96vw);max-height:92vh;border:0;border-radius:13px;padding:0;box-shadow:0 26px 80px rgba(0,0,0,.28)}dialog::backdrop{background:rgba(20,28,38,.55)}.dialog-head{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);padding:14px 18px;display:flex;justify-content:space-between;align-items:flex-start;z-index:2}.dialog-head h2{margin:0 0 4px;font-size:21px}.dialog-body{padding:16px 18px}.reason-box{border-radius:9px;padding:12px 14px;background:var(--red);margin-bottom:13px;line-height:1.6}.reason-box.good{background:var(--green)}.quick-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin-bottom:13px}.quick{border:1px solid var(--line);border-radius:8px;padding:10px;min-height:74px}.quick strong{display:block;margin-bottom:5px}.audio-row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}.audio-box{border:1px solid var(--line);border-radius:8px;padding:9px}.audio-box audio{width:100%;height:36px;margin-top:6px}.candidate-table{min-width:900px}.candidate-table tr.selected{outline:2px solid #3f73b5;outline-offset:-2px}.candidate-table tr.oracle td:first-child{box-shadow:inset 5px 0 #43a568}.flag{display:inline-block;margin:2px 4px 0 0;padding:2px 6px;border-radius:5px;font-size:11px;background:var(--blue)}pre{white-space:pre-wrap;word-break:break-word;background:#f2f4f7;border-radius:8px;padding:10px}.annotation{display:grid;grid-template-columns:260px 1fr 150px;gap:10px;align-items:end;margin-top:14px;padding-top:14px;border-top:1px solid var(--line)}.annotation textarea{min-height:72px;resize:vertical}.dialog-close{border:0;background:#eef2f6;border-radius:8px;padding:7px 11px}.footer{color:var(--muted);font-size:12px;margin-top:10px}.no-results{padding:40px;text-align:center;color:var(--muted)}
@media(max-width:900px){.shell{padding:10px}.hero{display:block}.warning{margin-top:10px;max-width:none}.stats{grid-template-columns:repeat(2,1fr)}.controls{position:static}.quick-grid{grid-template-columns:1fr 1fr}.audio-row{grid-template-columns:1fr}.annotation{grid-template-columns:1fr}th{top:0}}
</style>
</head>
<body>
<main class="shell">
  <section class="hero">
    <div><h1>V42b · Qwen 全候选选错归因表</h1><p>逐条对比十路候选、Qwen 决策和标签 oracle。点击行号可查看匿名 A–J 映射、完整候选、原始 JSON 和音频。</p></div>
    <div class="warning"><strong>后验分析界面：</strong>自动归因用于理解失败，不能拿来继续修改本轮 Prompt 或重算 A 成绩。</div>
  </section>
  <section class="stats" id="stats"></section>
  <section class="controls">
    <div class="field search"><label for="search">搜索文字 / 行号 / 原 ID</label><input id="search" placeholder="例如：打开智能灯、row_00000017"></div>
    <div class="field"><label for="reason">自动归因</label><select id="reason"><option value="">全部原因</option></select></div>
    <div class="field"><label for="split">类别</label><select id="split"><option value="">正负样本</option><option value="pos">正样本</option><option value="neg">负样本</option></select></div>
    <div class="field"><label for="action">Qwen 动作</label><select id="action"><option value="">全部动作</option><option>select</option><option>reject</option><option>correct</option></select></div>
    <div class="field"><label for="source">所选来源</label><select id="source"><option value="">全部来源</option></select></div>
    <div class="field"><label for="sort">排序</label><select id="sort"><option value="harm">伤害最大优先</option><option value="row">行号</option><option value="disagreement">候选分歧最大</option><option value="support">所选支持票最多</option></select></div>
    <label class="check"><input id="wrongOnly" type="checkbox" checked>只看 Qwen 选错</label>
    <button class="button" id="reset">清空筛选</button>
    <button class="button" id="export">导出人工标注</button>
  </section>
  <div class="pagination"><span id="counter"></span><div class="pages"><button class="button" id="prev">上一页</button><select id="pageSize"><option>25</option><option selected>50</option><option>100</option></select><button class="button" id="next">下一页</button></div></div>
  <section class="table-wrap">
    <table aria-label="V42b Qwen 逐样本错误归因">
      <thead><tr><th>样本</th><th>类别</th><th>自动归因</th><th>参考答案</th><th>Qwen 决定</th><th>Qwen 输出</th><th>标签 oracle</th><th>错误差</th><th>候选证据</th><th>查看</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
    <div id="noResults" class="no-results" hidden>当前筛选没有样本。</div>
  </section>
  <div class="pagination"><span id="pageInfo"></span><div class="pages"><button class="button" id="prevBottom">上一页</button><button class="button" id="nextBottom">下一页</button></div></div>
  <div class="footer">浅绿表示正确或池内最优，浅红表示误接受、误拒或选择了更差候选。负样本不计算 CER，非空输出统一视为误接受。</div>
</main>

<dialog id="detailDialog">
  <div class="dialog-head"><div><h2 id="detailTitle"></h2><span id="detailSub" class="small"></span></div><button class="dialog-close" id="closeDialog">关闭</button></div>
  <div class="dialog-body" id="detailBody"></div>
</dialog>

<script>
const ROWS=__ROWS__;
const BUILD=__BUILD__;
const SOURCE_NAMES=__SOURCE_NAMES__;
const STORAGE_KEY='xh202615-v42b-qwen-error-review-v1';
let annotations=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}');
let filtered=[];
let page=0;
const $=id=>document.getElementById(id);
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const text=value=>value?esc(value):'<span class="empty">（空）</span>';
const badge=(label,kind='')=>`<span class="badge ${kind}">${esc(label)}</span>`;
function heatClass(row,errors){if(row.split==='neg')return errors?'heat-high':'heat-good';if(errors===0)return'heat-good';const rate=errors/Math.max(1,[...row.reference].length);return rate<=.25?'heat-low':rate<=.6?'heat-mid':'heat-high';}
function saveAnnotations(){localStorage.setItem(STORAGE_KEY,JSON.stringify(annotations));}
function stats(){const s=BUILD.summary;$('stats').innerHTML=`<div class="stat"><small>Qwen 选错样本</small><b>${s.wrong_rows}</b><small>相对标签 oracle 或 RR</small></div><div class="stat"><small>负样本误放</small><b>${s.negative_false_accepts}</b><small>474 条负样本</small></div><div class="stat"><small>正样本误拒</small><b>${s.positive_false_rejects}</b><small>action = reject</small></div><div class="stat"><small>正样本选了次优</small><b>${s.positive_suboptimal_selects}</b><small>select 但差于 oracle</small></div><div class="stat"><small>格式 / 空 choice</small><b>${s.parse_failures}</b><small>按规则回退 reject</small></div>`;}
function fillOptions(){Object.entries(BUILD.summary.reason_counts).forEach(([label,count])=>$('reason').insertAdjacentHTML('beforeend',`<option value="${esc(label)}">${esc(label)}（${count}）</option>`));Object.entries(SOURCE_NAMES).filter(([id])=>id!=='reject').forEach(([id,name])=>$('source').insertAdjacentHTML('beforeend',`<option value="${esc(id)}">${esc(name)}</option>`));}
function applyFilters(resetPage=true){if(resetPage)page=0;const query=$('search').value.trim().toLowerCase(),reason=$('reason').value,split=$('split').value,action=$('action').value,source=$('source').value,wrongOnly=$('wrongOnly').checked;filtered=ROWS.filter(row=>{if(wrongOnly&&!row.qwen_wrong)return false;if(reason&&row.reason_label!==reason)return false;if(split&&row.split!==split)return false;if(action&&row.qwen_action!==action)return false;if(source&&row.selected_source!==source)return false;if(query){const hay=[row.row_id,row.original_id,row.reference,row.v5_text,row.qwen_text,row.oracle_text,...row.candidate_rows.map(c=>c.text)].join('\n').toLowerCase();if(!hay.includes(query))return false;}return true;});const sort=$('sort').value;if(sort==='row')filtered.sort((a,b)=>a.row_id.localeCompare(b.row_id));else if(sort==='disagreement')filtered.sort((a,b)=>b.unique_nonempty-a.unique_nonempty||b.harm_gap-a.harm_gap);else if(sort==='support')filtered.sort((a,b)=>b.selected_support-a.selected_support||b.harm_gap-a.harm_gap);else filtered.sort((a,b)=>b.harm_gap-a.harm_gap||a.row_id.localeCompare(b.row_id));renderTable();}
function renderTable(){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(page,pages-1));const begin=page*size,visible=filtered.slice(begin,begin+size);$('counter').textContent=`筛选后 ${filtered.length} 条 · 第 ${page+1}/${pages} 页`;$('pageInfo').textContent=filtered.length?`显示 ${begin+1}–${begin+visible.length} / ${filtered.length}`:'没有匹配样本';$('noResults').hidden=visible.length>0;$('tbody').innerHTML=visible.map(row=>{const kind=row.qwen_wrong?'bad':'good',truth=row.split==='pos'?badge('正样本','good'):badge('负样本','bad'),decision=`<span class="decision">${esc(row.qwen_action)}</span><span class="small">${esc(row.selected_source_name)} · ${esc(row.parse_status)}</span>`,gap=row.split==='pos'?`Qwen ${row.qwen_errors} / oracle ${row.oracle_errors}<span class="small">多 ${Math.max(0,row.error_gap)} 字</span>`:(row.qwen_text?'<strong>误接受</strong>':'正确拒识'),evidence=`空票 ${row.empty_votes}/10<span class="small">所选同文 ${row.selected_support} 票 · 非空版本 ${row.unique_nonempty}</span>`;return `<tr class="row-${kind}"><td><button class="id-button" data-open="${row.row_id}">${row.row_id}</button><span class="small">原 ID ${esc(row.original_id)}</span></td><td>${truth}</td><td>${badge(row.reason_label,row.qwen_wrong?'bad':'good')}</td><td class="text-cell">${text(row.reference)}</td><td>${decision}</td><td class="text-cell ${row.qwen_wrong?'heat-high':'heat-good'}">${text(row.qwen_text)}</td><td class="text-cell heat-good">${text(row.oracle_text)}<span class="small">${esc(row.oracle_source_name)}</span></td><td>${gap}</td><td>${evidence}</td><td><button class="button" data-open="${row.row_id}">详情 / 听音频</button></td></tr>`;}).join('');document.querySelectorAll('[data-open]').forEach(button=>button.onclick=()=>openDetail(button.dataset.open));}
function candidateFlags(candidate){let flags='';if(candidate.selected)flags+='<span class="flag">Qwen 所选</span>';if(candidate.oracle)flags+='<span class="flag">标签 oracle</span>';if(candidate.source==='v5')flags+='<span class="flag">V5</span>';return flags;}
function openDetail(rowId){const row=ROWS.find(item=>item.row_id===rowId);if(!row)return;const ann=annotations[rowId]||{};$('detailTitle').textContent=`${row.row_id} · 原 ID ${row.original_id}`;$('detailSub').textContent=`${row.split==='pos'?'正样本':'负样本'} · 唤醒词：${row.wake_text} · Qwen ${row.qwen_action}`;const candidates=row.candidate_rows.slice().sort((a,b)=>a.label.localeCompare(b.label)).map(c=>`<tr class="${c.selected?'selected ':''}${c.oracle?'oracle':''}"><td><strong>候选 ${c.label}</strong><span class="small">${esc(c.name)}</span>${candidateFlags(c)}</td><td class="text-cell ${heatClass(row,c.errors)}">${text(c.text)}</td><td>${row.split==='pos'?`${c.errors} 字错误`:(c.text?'误放':'空票')}</td><td>${c.support} 个专家同文</td></tr>`).join('');const reasonClass=row.qwen_wrong?'reason-box':'reason-box good';$('detailBody').innerHTML=`<div class="${reasonClass}"><strong>${esc(row.reason_label)}</strong><br>${esc(row.reason_explanation)}</div><div class="quick-grid"><div class="quick"><strong>参考答案</strong>${text(row.reference)}</div><div class="quick"><strong>V5</strong>${text(row.v5_text)}</div><div class="quick ${row.qwen_wrong?'heat-high':'heat-good'}"><strong>Qwen 最终输出</strong>${text(row.qwen_text)}</div><div class="quick heat-good"><strong>标签 oracle</strong>${text(row.oracle_text)}</div></div><div class="audio-row"><div class="audio-box"><strong>唤醒音频</strong><audio controls preload="none" src="${esc(row.wake_audio)}"></audio></div><div class="audio-box"><strong>命令音频</strong><audio controls preload="none" src="${esc(row.command_audio)}"></audio></div></div><h3>Qwen 实际看到的十路匿名候选</h3><div class="table-wrap"><table class="candidate-table"><thead><tr><th>匿名标签 / 真实来源</th><th>候选文字</th><th>${row.split==='pos'?'字符错误':'负样本状态'}</th><th>重复支持</th></tr></thead><tbody>${candidates}</tbody></table></div><h3>原始 Qwen 决定</h3><pre>${esc(row.raw_output)}\nparse_status: ${esc(row.parse_status)}\nchoice: ${esc(row.raw_choice||'—')}\nselected_source: ${esc(row.selected_source||'—')}</pre><section class="annotation"><label class="field"><label>人工归因</label><select id="manualReason"><option value="">未判断</option><option>目标说话人信息缺失</option><option>多数 ASR 共同识别干扰人</option><option>新闻/对白语义门失效</option><option>短命令被过度拒绝</option><option>没有选中正确候选</option><option>输出格式错误</option><option>候选池本身不足</option><option>其他</option></select></label><label class="field"><label>备注</label><textarea id="manualNote" placeholder="试听后记录真正原因……"></textarea></label><label class="check"><input id="reviewed" type="checkbox">已人工复核</label></section><div class="footer">人工标注只保存在当前浏览器 localStorage，可用页面顶部按钮导出 JSON。</div>`;$('manualReason').value=ann.reason||'';$('manualNote').value=ann.note||'';$('reviewed').checked=Boolean(ann.reviewed);const save=()=>{annotations[rowId]={reason:$('manualReason').value,note:$('manualNote').value,reviewed:$('reviewed').checked,updated_at:new Date().toISOString()};saveAnnotations();};$('manualReason').onchange=save;$('manualNote').oninput=save;$('reviewed').onchange=save;$('detailDialog').showModal();}
function move(delta){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(pages-1,page+delta));renderTable();scrollTo({top:0,behavior:'smooth'});}
function reset(){['search','reason','split','action','source'].forEach(id=>$(id).value='');$('sort').value='harm';$('wrongOnly').checked=true;applyFilters();}
function exportAnnotations(){const payload={schema_version:1,purpose:'V42b_post_hoc_human_error_attribution',exported_at:new Date().toISOString(),build:BUILD,annotations};const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`v42b_qwen_error_annotations_${new Date().toISOString().slice(0,10)}.json`;a.click();URL.revokeObjectURL(url);}
stats();fillOptions();['reason','split','action','source','sort','pageSize','wrongOnly'].forEach(id=>$(id).onchange=()=>applyFilters());let timer;$('search').oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>applyFilters(),150);};$('reset').onclick=reset;$('export').onclick=exportAnnotations;$('prev').onclick=$('prevBottom').onclick=()=>move(-1);$('next').onclick=$('nextBottom').onclick=()=>move(1);$('closeDialog').onclick=()=>$('detailDialog').close();$('detailDialog').addEventListener('click',event=>{if(event.target===$('detailDialog'))$('detailDialog').close();});applyFilters();
</script>
</body>
</html>
'''


def main() -> None:
    rows, summary = build_rows()
    build = {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "post_hoc_v42b_qwen_error_attribution_only",
        "summary": summary,
        "git": git_state(),
        "sources": {
            name: {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for name, path in SOURCE_FILES.items()
        },
    }
    rows_json = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    build_json = json.dumps(build, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    names_json = json.dumps(SOURCE_NAMES, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__ROWS__", rows_json).replace("__BUILD__", build_json).replace("__SOURCE_NAMES__", names_json)
    atomic_write(OUTPUT_HTML, html)
    build["output"] = {"path": str(OUTPUT_HTML), "sha256": sha256_file(OUTPUT_HTML), "bytes": OUTPUT_HTML.stat().st_size}
    atomic_write(OUTPUT_RECEIPT, json.dumps(build, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": build["output"], "summary": summary, "receipt": str(OUTPUT_RECEIPT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
