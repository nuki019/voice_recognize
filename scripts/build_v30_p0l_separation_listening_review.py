"""Build a post-hoc listening page for diagnosing P0l separation failures.

This package is for human analysis only.  It deliberately joins Dataset A
labels after the already-frozen P0l raw seal, and must never be consumed by a
training, threshold-selection, or submission-time path.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.metrics import cer_counts


P0L_ROOT = Path(r"D:\XH-202615_V30_p0b_waketrack\separated_asr_p0l_v1")
P0K_ROOT = Path(r"D:\XH-202615_V30_p0b_waketrack\risk_budgeted_rescue_p0k2_v1\a")
OUT_ROOT = REPO / "outputs" / "v30_p0l_separation_listening_review"
ASSET_ROOT = OUT_ROOT / "audio"
HTML_PATH = REPO / "v30_p0l_separation_listening_review.html"
MANIFEST_PATH = OUT_ROOT / "listening_manifest.json"
SAMPLE_RATE = 16000
CHUNK_STARTS = [0, 20000, 40000]
CANONICAL_SAMPLES = 72000


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def crossfade_window(index: int, count: int, chunk_samples: int, hop: int) -> np.ndarray:
    overlap = max(0, chunk_samples - hop)
    phase = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=True, dtype=np.float32)
    fade_in = np.sin(phase) ** 2
    fade_out = np.cos(phase) ** 2
    window = np.ones(chunk_samples, dtype=np.float32)
    if index > 0:
        window[:overlap] = fade_in
    if index + 1 < count:
        window[-overlap:] = fade_out
    return window


def reconstruct_track(tracks: np.ndarray, selected: np.ndarray) -> np.ndarray:
    chunk_samples = int(tracks.shape[-1])
    hop = CHUNK_STARTS[1] - CHUNK_STARTS[0]
    output = np.zeros(CANONICAL_SAMPLES, dtype=np.float32)
    weight = np.zeros(CANONICAL_SAMPLES, dtype=np.float32)
    for chunk, start in enumerate(CHUNK_STARTS):
        end = min(CANONICAL_SAMPLES, start + chunk_samples)
        current = tracks[chunk, int(selected[chunk]), : end - start].astype(np.float32)
        window = crossfade_window(chunk, len(CHUNK_STARTS), chunk_samples, hop)[: end - start]
        output[start:end] += current * window
        weight[start:end] += window
    valid = weight > 1e-6
    output[valid] /= weight[valid]
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 0.95:
        output *= 0.95 / peak
    return np.nan_to_num(output, copy=False).astype(np.float32)


def copy_audio(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def relative_url(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def score_rows() -> list[dict[str, Any]]:
    keys = {str(row["row_id"]): row for row in read_jsonl(REPO / "work" / "v25a_blind" / "evaluation_key.jsonl")}
    v5 = {str(row["row_id"]): str(row.get("v5_text") or "") for row in read_jsonl(REPO / "work" / "v28_blind" / "v5_neutral.jsonl")}
    fire = {str(row["row_id"]): str(row.get("text") or "") for row in read_jsonl(REPO / "outputs" / "v27a_firered_shadow" / "raw.jsonl")}
    recon = {str(row["row_id"]): row for row in read_jsonl(P0L_ROOT / "reconstruction_manifest.jsonl")}
    rows: list[dict[str, Any]] = []
    for raw in read_csv(P0L_ROOT / "p0l_a_evaluation_rows.csv"):
        row_id = str(raw["row_id"])
        if row_id not in recon:
            continue
        key = keys[row_id]
        reference = str(key.get("reference_text") or "")
        separated = str(raw.get("separated_text") or "")
        firered = fire[row_id]
        split = str(key["split"])
        if split == "pos":
            raw_errors, ref_chars = cer_counts(reference, firered)
            sep_errors, _ = cer_counts(reference, separated)
        else:
            raw_errors = len(firered)
            sep_errors = len(separated)
            ref_chars = 0
        audio_info = sf.info(str(key["command_source"]))
        item = {
            "row_id": row_id,
            "original_id": str(key["original_id"]),
            "split": split,
            "wake_text": str(key.get("wake_text") or ""),
            "reference_text": reference,
            "v5_text": v5[row_id],
            "firered_raw_text": firered,
            "separated_text": separated,
            "raw_errors": raw_errors,
            "sep_errors": sep_errors,
            "ref_chars": ref_chars,
            "error_gain_raw_minus_sep": raw_errors - sep_errors,
            "command_duration_s": round(float(audio_info.duration), 3),
            "agreement_chunks": int(recon[row_id]["agreement_chunks"]),
            "selected_tracks": [int(value) for value in recon[row_id]["selected_tracks"]],
            "eres_max_median": round(float(recon[row_id]["eres_max_median"]), 6),
            "eres_margin_median": round(float(recon[row_id]["eres_margin_median"]), 6),
            "campp_max_median": round(float(recon[row_id]["campp_max_median"]), 6),
            "campp_margin_median": round(float(recon[row_id]["campp_margin_median"]), 6),
            "command_source": str(key["command_source"]),
            "wake_source": str(key["wake_source"]),
            "selected_source": str(recon[row_id]["audio_path"]),
        }
        rows.append(item)
    return rows


def select_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def take(category: str, candidates: list[dict[str, Any]], count: int = 5) -> None:
        added = 0
        for row in candidates:
            if row["row_id"] in seen:
                continue
            clone = dict(row)
            clone["category"] = category
            selected.append(clone)
            seen.add(row["row_id"])
            added += 1
            if added >= count:
                break

    positives = [row for row in rows if row["split"] == "pos"]
    negatives = [row for row in rows if row["split"] == "neg" and row["separated_text"]]
    take(
        "分离轨救对：原音频错、分离轨全对",
        sorted(
            [row for row in positives if row["sep_errors"] == 0 and row["raw_errors"] > 0],
            key=lambda row: (-row["raw_errors"], -row["agreement_chunks"]),
        ),
    )
    take(
        "分离轨救坏：原音频全对、分离轨变错",
        sorted(
            [row for row in positives if row["raw_errors"] == 0 and row["sep_errors"] > 0],
            key=lambda row: (-row["sep_errors"], -row["agreement_chunks"]),
        ),
    )
    take(
        "分离明显改善但仍未全对",
        sorted(
            [row for row in positives if row["error_gain_raw_minus_sep"] >= 2 and row["sep_errors"] > 0],
            key=lambda row: (-row["error_gain_raw_minus_sep"], -row["agreement_chunks"]),
        ),
    )
    take(
        "高置信选轨却明显恶化",
        sorted(
            [
                row
                for row in positives
                if row["error_gain_raw_minus_sep"] <= -2
                and row["agreement_chunks"] == 3
                and row["eres_margin_median"] >= 0.10
            ],
            key=lambda row: (row["error_gain_raw_minus_sep"], -row["eres_margin_median"]),
        ),
    )
    take(
        "跨窗换轨或音色证据不稳定",
        sorted(
            [
                row
                for row in positives
                if len(set(row["selected_tracks"])) > 1 or row["agreement_chunks"] < 2
            ],
            key=lambda row: (row["error_gain_raw_minus_sep"], row["agreement_chunks"]),
        ),
    )
    take(
        "目标缺席仍产生文本（RR 风险）",
        sorted(
            negatives,
            key=lambda row: (-len(row["separated_text"]), -row["eres_margin_median"]),
        ),
    )
    take(
        "疑似 4.5 秒重建截断",
        sorted(
            [
                row
                for row in positives
                if row["command_duration_s"] > 4.5 and row["sep_errors"] > row["raw_errors"]
            ],
            key=lambda row: (-row["command_duration_s"], row["error_gain_raw_minus_sep"]),
        ),
    )
    return selected


def materialize_audio(cases: list[dict[str, Any]]) -> None:
    wanted = {row["row_id"]: row for row in cases}
    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    for row in cases:
        row_root = ASSET_ROOT / row["row_id"]
        copy_audio(Path(row["wake_source"]), row_root / "wake.wav")
        copy_audio(Path(row["command_source"]), row_root / "original.wav")
        copy_audio(Path(row["selected_source"]), row_root / "selected.wav")
        row["wake_audio"] = relative_url(row_root / "wake.wav")
        row["original_audio"] = relative_url(row_root / "original.wav")
        row["selected_audio"] = relative_url(row_root / "selected.wav")
    for shard_path in sorted((P0K_ROOT / "separation_shards").glob("*.npz")):
        with np.load(shard_path, allow_pickle=False) as shard:
            row_ids = shard["row_ids"].astype(str)
            tracks = shard["tracks"].astype(np.float32)
            for local, row_id in enumerate(row_ids):
                if row_id not in wanted:
                    continue
                selected = np.asarray(wanted[row_id]["selected_tracks"], dtype=np.int64)
                other = reconstruct_track(tracks[local], 1 - selected)
                destination = ASSET_ROOT / row_id / "other.wav"
                sf.write(destination, other, SAMPLE_RATE, subtype="PCM_16")
                wanted[row_id]["other_audio"] = relative_url(destination)


def render_html(cases: list[dict[str, Any]]) -> str:
    payload = json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V30 P0l 分离轨失真诊断试听</title>
<style>
:root{{--bg:#f4f7fb;--card:#fff;--ink:#172033;--muted:#667085;--line:#dfe5ef;--blue:#2563eb;--bad:#b42318;--good:#067647}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}}
.app{{max-width:1040px;margin:auto;padding:22px}} .top,.card{{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:0 8px 28px #1d29390c}}
.top{{padding:18px 22px;margin-bottom:16px}} h1{{font-size:22px;margin:0 0 6px}} .muted{{color:var(--muted)}} .bar{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}}
button{{border:1px solid var(--line);background:#fff;border-radius:10px;padding:8px 14px;cursor:pointer}} button.primary{{background:var(--blue);color:#fff;border-color:var(--blue)}}
.progress{{height:7px;background:#e8edf5;border-radius:9px;overflow:hidden;flex:1;min-width:160px}} .progress i{{display:block;height:100%;background:var(--blue)}}
.card{{padding:22px}} .badge{{display:inline-block;background:#eef4ff;color:#3538cd;border-radius:999px;padding:4px 10px;font-size:13px}} .grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:16px 0}}
.audio{{border:1px solid var(--line);border-radius:12px;padding:12px;background:#fafcff}} .audio b{{display:block;margin-bottom:7px}} audio{{width:100%}}
.texts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}} .text{{border:1px solid var(--line);border-radius:10px;padding:10px;min-height:70px}} .text small{{display:block;color:var(--muted)}}
.metrics{{display:flex;gap:10px;flex-wrap:wrap;margin:13px 0}} .metric{{background:#f2f4f7;border-radius:8px;padding:5px 9px;font-size:13px}} .good{{color:var(--good)}} .bad{{color:var(--bad)}}
label{{display:block;margin-top:12px;font-weight:650}} select,textarea{{width:100%;border:1px solid var(--line);border-radius:10px;padding:9px;background:#fff;font:inherit}} textarea{{min-height:92px;resize:vertical}}
.checks{{display:flex;gap:8px;flex-wrap:wrap;margin-top:7px}} .checks label{{font-weight:400;margin:0;border:1px solid var(--line);padding:6px 9px;border-radius:9px}} .checks input{{margin-right:5px}}
@media(max-width:720px){{.grid,.texts{{grid-template-columns:1fr}}.app{{padding:10px}}}}
</style></head>
<body><div class="app"><section class="top"><h1>V30 P0l 分离轨失真诊断试听</h1><div class="muted">每页一条。建议顺序：唤醒音频 → 原命令 → 目标选中轨 → 另一轨。标注仅用于事后诊断，禁止用于 A 集训练、阈值搜索或提交在线特征。</div><div class="bar"><button id="prev">← 上一条</button><button id="next" class="primary">下一条 →</button><span id="counter"></span><div class="progress"><i id="progress"></i></div><button id="export">导出标注 JSON</button></div></section><main id="card" class="card"></main></div>
<script>
const cases={payload}; const key='v30-p0l-listening-annotations-v1'; let idx=Number(localStorage.getItem(key+'-index')||0); let notes=JSON.parse(localStorage.getItem(key)||'{{}}');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
function save(){{localStorage.setItem(key,JSON.stringify(notes));localStorage.setItem(key+'-index',idx)}}
function render(){{idx=Math.max(0,Math.min(cases.length-1,idx));const c=cases[idx],n=notes[c.row_id]||{{}};document.getElementById('counter').textContent=`${{idx+1}} / ${{cases.length}}`;document.getElementById('progress').style.width=`${{100*(idx+1)/cases.length}}%`;const gain=c.error_gain_raw_minus_sep,cls=gain>0?'good':gain<0?'bad':'';
document.getElementById('card').innerHTML=`<span class="badge">${{esc(c.category)}}</span><h2>${{esc(c.row_id)}} · 原 ID ${{esc(c.original_id)}} · ${{c.split==='pos'?'正样本':'负样本'}}</h2>
<div class="grid"><div class="audio"><b>1. 唤醒音频（音色锚点：${{esc(c.wake_text)}}）</b><audio controls preload="none" src="${{esc(c.wake_audio)}}"></audio></div><div class="audio"><b>2. 原始命令混音</b><audio controls preload="none" src="${{esc(c.original_audio)}}"></audio></div><div class="audio"><b>3. ERes 选中的“目标轨”</b><audio controls preload="none" src="${{esc(c.selected_audio)}}"></audio></div><div class="audio"><b>4. 每窗未选中的另一轨</b><audio controls preload="none" src="${{esc(c.other_audio)}}"></audio></div></div>
<div class="texts"><div class="text"><small>参考文本</small>${{esc(c.reference_text)||'（负样本无参考文本）'}}</div><div class="text"><small>V5</small>${{esc(c.v5_text)||'（空输出）'}}</div><div class="text"><small>FireRed 原音频</small>${{esc(c.firered_raw_text)||'（空输出）'}}</div><div class="text"><small>FireRed 分离轨</small>${{esc(c.separated_text)||'（空输出）'}}</div></div>
<div class="metrics"><span class="metric">原音频错误 ${{c.raw_errors}}</span><span class="metric">分离轨错误 ${{c.sep_errors}}</span><span class="metric ${{cls}}">净变化 ${{gain>0?'+':''}}${{gain}}（正数=分离更好）</span><span class="metric">选轨 ${{c.selected_tracks.join('→')}}</span><span class="metric">ERes margin ${{c.eres_margin_median}}</span><span class="metric">CAM++ margin ${{c.campp_margin_median}}</span><span class="metric">原音频 ${{c.command_duration_s}}s</span></div>
<label>选中的轨道，听起来是谁？</label><select data-k="selected_identity"><option value="">请选择</option>${{['主要是目标人','目标人为主但有串音','目标人被明显削弱','主要是干扰人/错轨','几乎不可辨认'].map(x=>`<option ${{n.selected_identity===x?'selected':''}}>${{x}}</option>`).join('')}}</select>
<label>分离后相对原音频的可懂度</label><select data-k="intelligibility"><option value="">请选择</option>${{['明显更好','略好','相近','略差','明显更差'].map(x=>`<option ${{n.intelligibility===x?'selected':''}}>${{x}}</option>`).join('')}}</select>
<label>可能的问题（可多选）</label><div class="checks">${{['错轨/换轨','目标语音被削弱','干扰人残留','音乐/噪声残留','金属音/断裂等分离伪影','4.5秒截断','FireRed自身识别错','目标本来就不在场'].map(x=>`<label><input type="checkbox" data-problem="${{x}}" ${{(n.problems||[]).includes(x)?'checked':''}}>${{x}}</label>`).join('')}}</div>
<label>详细评论</label><textarea data-k="comment" placeholder="例如：第 2 秒开始换到另一人；目标人的尾字被吃掉；分离音质差但仍比原混音清楚……">${{esc(n.comment||'')}}</textarea>`;
document.querySelectorAll('[data-k]').forEach(el=>el.onchange=()=>{{notes[c.row_id]=notes[c.row_id]||{{}};notes[c.row_id][el.dataset.k]=el.value;save()}});document.querySelectorAll('[data-problem]').forEach(el=>el.onchange=()=>{{notes[c.row_id]=notes[c.row_id]||{{}};notes[c.row_id].problems=[...document.querySelectorAll('[data-problem]:checked')].map(x=>x.dataset.problem);save()}})}}
function move(d){{idx=(idx+d+cases.length)%cases.length;save();render();scrollTo(0,0)}}document.getElementById('prev').onclick=()=>move(-1);document.getElementById('next').onclick=()=>move(1);document.addEventListener('keydown',e=>{{if(e.target.matches('textarea,input,select'))return;if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1)}});document.getElementById('export').onclick=()=>{{const out={{schema_version:1,created_at:new Date().toISOString(),purpose:'post_hoc_separation_diagnosis_only',cases:cases.map(c=>({{...c,annotation:notes[c.row_id]||{{}}}}))}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{{type:'application/json'}}));a.download='v30_p0l_separation_listening_annotations.json';a.click();URL.revokeObjectURL(a.href)}};render();
</script></body></html>"""


def main() -> None:
    if HTML_PATH.exists() or MANIFEST_PATH.exists():
        raise RuntimeError("refusing to overwrite an existing listening-review artifact")
    rows = score_rows()
    cases = select_cases(rows)
    materialize_audio(cases)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    HTML_PATH.write_text(render_html(cases), encoding="utf-8")
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    print(json.dumps({"cases": len(cases), "categories": counts, "html": str(HTML_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
