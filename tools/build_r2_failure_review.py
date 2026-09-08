from __future__ import annotations

import csv
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE\evaluation_r2")
TOTAL = ROOT / "A_DOMAIN_R2_TOTAL_EVALUATION_RECEIPT.json"
OUTPUT = Path(r"C:\Users\wfy\Desktop\voice_recognize\xh202615_r2_failure_diagnosis_2026-08-25.html")
SYSTEMS = [
    "V5",
    "R2G1_track_fixed", "R2G1_full_fixed", "R2G1_full_scaffold",
    "R2G2_track_fixed", "R2G2_full_fixed", "R2G2_full_scaffold",
    "R2G3_track_fixed", "R2G3_full_fixed", "R2G3_full_scaffold",
    "R2G4_track_fixed", "R2G4_full_fixed", "R2G4_full_scaffold",
]
CAUSE_META = {
    "acoustic_gate_reject": ("声学门误拒/拒绝", "目标轨未通过门，正样本直接清空", "提高 presence recall；检查 carrier 缺失、短目标段和双骨干聚合"),
    "all_pool_hypotheses_wrong": ("候选池全部 ASR 错", "轨道与 raw 候选都没有正确文本", "改进分离重建、轨道连续性和 ASR 家族；Qwen 无法从池外救回"),
    "selection_regret_within_pool": ("池内有更好候选但选错", "存在更低 CER 候选，固定规则或 selector 未选中", "优化候选排序、重叠聚类与置信度；只做候选 ID 选择"),
    "oracle_available_but_selection_wrong": ("正确候选存在但选错", "候选池含完全正确文本，却未被选择", "优先攻克 selector/家族共识，是最直接可回收的错误"),
    "semantic_zero_keep": ("Qwen 全拒", "声学门已通过，但所有文本被二元语义判断拒绝", "减少明确命令/省略命令误拒；保留声学前置，不让语义层判断身份"),
    "text_pool_empty_after_acoustic_accept": ("通过声学门但文本池为空", "ASR 空输出或全部被文本守卫剔除", "检查空轨、ASR 失败、非法字符与过严文本守卫"),
    "negative_acoustic_false_accept": ("负样本声学误放", "负样本通过声学门并输出非空文本", "降低 gate FPR；重点看跨人唤醒/命令和错误轨道绑定"),
    "negative_semantic_false_keep": ("负样本语义误放", "负样本通过声学门，Qwen 仍认为文本需要响应", "强化无交互陈述拒识，但先确认身份门是否本就误放"),
    "correct": ("正确识别", "正样本完全正确", "作为保真对照，避免后续优化破坏"),
    "correct_reject": ("正确拒识", "负样本输出为空", "作为 RR 保真对照"),
    "baseline": ("V5 基线", "正式冻结基线", "只作比较"),
}

GATE_META = {
    "G1_high_recall": ("高召回声学门", "开发集满足 recall >= 0.95 的最低 FPR 点，优先少漏目标说话人。"),
    "G2_fpr20": ("FPR 约束声学门", "开发集 FPR <= 0.20 时 recall 最大的点，强化负样本拦截。"),
    "G3_utility40": ("效用 40 声学门", "以每个新增误接受惩罚 40.14 个 CER 字符选择代理代价最低点。"),
    "G4_balanced": ("平衡准确率声学门", "选择开发集 balanced accuracy 最大的工作点。"),
}

MODULE_TABLE = [
    {"id":"acoustic_gate","name":"声学门工作点","g1":"高召回（recall≥0.95）","g2":"FPR≤0.20 下最大 recall","g3":"40.14 字符效用代价","g4":"balanced accuracy 最大","value":"R2G3 holdout 最佳平衡；G1/G2/G4 是不同风险偏好的对照"},
    {"id":"track_pool","name":"目标轨道 ASR 池","g1":"保留","g2":"保留","g3":"保留","g4":"保留","value":"必要的声学归属前置；但仍有‘候选池全错’残差"},
    {"id":"full_pool","name":"raw/V5 扩展候选池","g1":"新增于 full","g2":"新增于 full","g3":"新增于 full","g4":"新增于 full","value":"可回收轨道 ASR 错误；代价是选择空间扩大"},
    {"id":"fixed_select","name":"确定性文本合并/代表选择","g1":"track/full fixed","g2":"track/full fixed","g3":"track/full fixed","g4":"track/full fixed","value":"稳定、可审计；仍存在池内 selection regret"},
    {"id":"qwen","name":"受限 Qwen 语义层","g1":"full scaffold","g2":"full scaffold","g3":"full scaffold","g4":"full scaffold","value":"只允许 keep/reject 或候选 ID；需警惕 semantic_zero_keep 与负样本误放"},
]


def route_for(system: str, lineage: dict) -> dict:
    if system == "V5":
        return {"title": "冻结 V5 正式基线", "purpose": "正式 CER/RR 与逐样本对照，R2 不修改它。", "steps": ["原始命令音频", "V5 既有 SenseVoice、CAM++ 串联及后处理", "固定拒识逻辑", "输出原文本或空串"], "difference": "不使用 R2 多轨、增量轨道 ASR、R2 声学门或 Qwen。"}
    gate, pool, stage = lineage["gate"], lineage["pool"], lineage["stage"]
    gate_title, gate_detail = GATE_META[gate]
    pool_text = ("轨道池：目标轨 top-1/top-2 的 FireRed、SenseVoice、Paraformer 假设" if pool == "track" else "全池：轨道池再加入 V5、raw FireRed、raw SenseVoice、raw Paraformer")
    if stage == "fixed":
        selector = "同文合并；相似度 >= 0.80 的候选聚类；按完整性和冻结来源优先级确定代表，不调用 Qwen"
        purpose = "隔离检验声学门和候选池，不引入大模型判断。"
    else:
        selector = "低重叠代表逐个经 Qwen3.5-2B 二元 keep/reject；多个 keep 时只选择匿名候选 ID"
        purpose = "检验受限 Qwen 的意图拒识与冲突选择；解析失败回退对应 full_fixed。"
    return {"title": f"{gate_title} + {'轨道池' if pool == 'track' else '全候选池'} + {'固定选择' if stage == 'fixed' else '受限 Qwen'}", "purpose": purpose, "steps": ["唤醒/命令多轨与目标音色相似度", f"{gate_title}：{gate_detail}", pool_text, selector, "门拒绝则为空；放行后只复制池内已有文本"], "difference": f"冻结组合：gate={gate}，pool={pool}，stage={stage}。"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compact_sample(row: dict) -> dict:
    return {
        "row_id": row["row_id"],
        "partition": row["partition"],
        "class": row["class"],
        "cause": row["attribution"],
        "reference": row["reference_text"],
        "prediction": row["prediction_text"],
        "v5": row["v5_text"],
        "errors": int(row["errors"]),
        "v5_errors": int(row["v5_errors"]),
        "delta": int(row["error_delta_vs_v5"]),
        "oracle_error": None if row["pool_oracle_error"] == "" else int(row["pool_oracle_error"]),
    }


def build_data() -> dict:
    total = read_json(TOTAL)
    systems = {}
    causes = set()
    for system in SYSTEMS:
        receipt_path = ROOT / "candidates" / system / "evaluation_receipt.json"
        receipt = read_json(receipt_path)
        rows = read_rows(ROOT / "candidates" / system / "evaluation_rows.csv")
        all_metrics = total["metrics"]["all"][system]
        holdout_metrics = total["metrics"]["holdout"][system]
        counts = Counter(row["attribution"] for row in rows)
        error_chars = Counter()
        deltas = Counter()
        for row in rows:
            cause = row["attribution"]
            error_chars[cause] += int(row["errors"])
            deltas[cause] += int(row["error_delta_vs_v5"])
            causes.add(cause)
        samples = defaultdict(list)
        ranked = sorted(rows, key=lambda row: (int(row["errors"]), int(row["error_delta_vs_v5"])), reverse=True)
        for row in ranked:
            cause = row["attribution"]
            if len(samples[cause]) < 40:
                samples[cause].append(compact_sample(row))
        systems[system] = {
            "lineage": receipt["lineage"],
            "route": route_for(system, receipt["lineage"]),
            "metrics": {
                "all": {key: all_metrics[key] for key in ("cer", "rr", "negative_false_accepts", "error_characters", "equal_weight_quality", "equal_weight_quality_delta")},
                "holdout": {key: holdout_metrics[key] for key in ("cer", "rr", "negative_false_accepts", "error_characters", "equal_weight_quality", "equal_weight_quality_delta")},
            },
            "counts": dict(counts),
            "error_chars": dict(error_chars),
            "deltas": dict(deltas),
            "samples": dict(samples),
        }
    cause_meta = {
        cause: {"label": CAUSE_META.get(cause, (cause, "", ""))[0], "meaning": CAUSE_META.get(cause, (cause, "", ""))[1], "next": CAUSE_META.get(cause, (cause, "", ""))[2]}
        for cause in sorted(causes)
    }
    return {
        "generated": "2026-08-25",
        "receipt_sha256": hashlib.sha256(TOTAL.read_bytes()).hexdigest().upper(),
        "cluster_warning": total["cluster_claim"],
        "systems": systems,
        "cause_meta": cause_meta,
        "module_table": MODULE_TABLE,
    }


def main() -> None:
    data = json.dumps(build_data(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>XH-202615 R2 失败诊断</title>
<style>
:root{color-scheme:light dark;--bg:#f4f6fb;--panel:#fff;--text:#182033;--muted:#667085;--line:#d8deea;--blue:#3568d4;--cyan:#2a9d8f;--orange:#e89035;--red:#d64c4c;--green:#3b8f61;--purple:#7a5cc7;--shadow:0 10px 30px rgba(26,38,71,.08)}
@media(prefers-color-scheme:dark){:root{--bg:#0f1420;--panel:#171e2d;--text:#eef2fa;--muted:#a9b2c3;--line:#323c51;--blue:#79a4ff;--cyan:#66cdbf;--orange:#ffb666;--red:#ff8585;--green:#72c895;--purple:#b29af0;--shadow:none}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif}.shell{max-width:1480px;margin:auto;padding:24px}.hero{display:flex;justify-content:space-between;gap:20px;align-items:flex-end;margin-bottom:18px}.hero h1{font-size:26px;margin:0 0 5px}.hero p{margin:0;color:var(--muted)}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:end}.field label{display:block;color:var(--muted);font-size:12px;margin-bottom:4px}select,input{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-width:180px}.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:14px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);padding:16px}.metrics{grid-column:span 12;display:grid;grid-template-columns:repeat(6,1fr);gap:10px}.metric{padding:10px 12px;border-left:3px solid var(--blue);background:color-mix(in srgb,var(--panel) 88%,var(--blue) 12%)}.metric span{display:block;color:var(--muted);font-size:12px}.metric strong{font-size:20px;font-weight:600}.metric em{font-style:normal;font-size:12px;margin-left:5px}.up{color:var(--green)}.down{color:var(--red)}.pipeline{grid-column:span 7}.guide{grid-column:span 5}.samples{grid-column:span 12}.panel h2{font-size:16px;margin:0 0 12px}.stage{display:grid;grid-template-columns:220px 1fr 90px;gap:10px;align-items:center;margin:9px 0}.bar{height:18px;background:color-mix(in srgb,var(--line) 45%,transparent);border-radius:5px;overflow:hidden}.fill{height:100%;background:var(--blue)}.stage[data-kind="gate"] .fill{background:var(--orange)}.stage[data-kind="asr"] .fill{background:var(--red)}.stage[data-kind="select"] .fill{background:var(--purple)}.stage[data-kind="semantic"] .fill{background:var(--cyan)}.stage[data-kind="negative"] .fill{background:var(--orange)}.stage button{all:unset;cursor:pointer;color:var(--text)}.stage button:hover{text-decoration:underline}.guideBox{border-left:4px solid var(--orange);padding-left:12px}.guideBox h3{margin:0 0 4px;font-size:16px}.guideBox p{margin:5px 0;color:var(--muted)}.guideBox .next{color:var(--text)}table{width:100%;border-collapse:collapse}th,td{padding:8px 9px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:500;position:sticky;top:0;background:var(--panel)}td.num{text-align:right;font-variant-numeric:tabular-nums}.scroll{max-height:560px;overflow:auto}.text{max-width:350px;word-break:break-word}.tag{display:inline-block;border-radius:999px;padding:2px 8px;background:color-mix(in srgb,var(--blue) 14%,transparent);color:var(--blue);white-space:nowrap}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin-top:12px}.note{color:var(--muted);font-size:12px;margin-top:16px}.empty{padding:30px;text-align:center;color:var(--muted)}
.route{grid-column:span 12}.routeHead{display:flex;justify-content:space-between;gap:18px;align-items:start}.routeHead h3{margin:0 0 4px}.routeHead p,.routeDiff{margin:0;color:var(--muted)}.routeFlow{display:flex;gap:8px;align-items:stretch;overflow-x:auto;margin-top:12px;padding-bottom:4px}.routeStep{min-width:170px;flex:1;padding:10px;border:1px solid var(--line);border-radius:9px;background:color-mix(in srgb,var(--panel) 91%,var(--blue) 9%)}.routeArrow{align-self:center;color:var(--muted);font-size:20px}.routeDiff{margin-top:10px}.matrix{grid-column:span 12;overflow:auto}.matrix table{min-width:980px}.useful{color:var(--green);font-weight:600}
@media(max-width:900px){.hero{display:block}.controls{margin-top:12px}.pipeline,.guide{grid-column:span 12}.metrics{grid-template-columns:repeat(3,1fr)}.routeHead{display:block}}@media(max-width:580px){.shell{padding:12px}.metrics{grid-template-columns:repeat(2,1fr)}.stage{grid-template-columns:145px 1fr 58px}.text{max-width:180px}}
</style></head><body><main class="shell">
<section class="hero"><div><h1>R2 失败链路诊断</h1><p>从声学门 → 轨道/文本池 → 候选选择 → Qwen → CER/RR，定位可继续优化的环节</p></div><div class="controls"><div class="field"><label for="system">候选系统</label><select id="system"></select></div><div class="field"><label for="partition">指标分区</label><select id="partition"><option value="holdout">holdout（主诊断）</option><option value="all">all</option></select></div><div class="field"><label for="search">样本检索</label><input id="search" placeholder="row_id / 参考 / 输出"></div></div></section>
<section class="grid"><div class="panel metrics" id="metrics"></div><section class="panel route"><h2>当前候选系统的技术路线</h2><div id="route"></div></section><section class="panel pipeline"><h2>失败原因：行数与正样本错误字符</h2><div id="stages"></div><div class="legend"><span>条形长度按当前系统最大错误字符归一</span><span>点击原因可筛选样本</span></div></section><aside class="panel guide"><h2>当前选中原因</h2><div id="guide" class="guideBox"></div><div class="note" id="lineage"></div></aside><section class="panel samples"><h2>代表性失败样本 <span id="sampleTitle" class="tag"></span></h2><div class="scroll"><table><thead><tr><th>row_id</th><th>分区/类别</th><th>失败原因</th><th>参考文本</th><th>当前输出</th><th>V5 输出</th><th class="num">错误</th><th class="num">相对 V5</th><th class="num">池 oracle</th></tr></thead><tbody id="rows"></tbody></table><div id="empty" class="empty" hidden>没有匹配样本</div></div></section></section>
<p class="note">诊断证据：R2 总 receipt <code id="hash"></code>。本页为 A-adapted 事后诊断；不会修改门限、prompt 或正式 <code>v5_post_block</code>。cluster 统计为 assignment bootstrap，不等同真实 speaker bootstrap。</p>
</main><script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent);const $=id=>document.getElementById(id);const sys=$('system'),part=$('partition'),search=$('search');
const order=['acoustic_gate_reject','text_pool_empty_after_acoustic_accept','all_pool_hypotheses_wrong','oracle_available_but_selection_wrong','selection_regret_within_pool','semantic_zero_keep','negative_acoustic_false_accept','negative_semantic_false_keep','correct','correct_reject','baseline'];let selected='all';
Object.keys(D.systems).forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=k;sys.appendChild(o)});sys.value='R2G3_track_fixed';$('hash').textContent=D.receipt_sha256.slice(0,16)+'…';
const pct=v=>(v*100).toFixed(2)+'%';const sign=v=>(v>=0?'+':'')+(v*100).toFixed(2)+'%';const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function metrics(){const m=D.systems[sys.value].metrics[part.value],v=D.systems.V5.metrics[part.value];const items=[['CER',pct(m.cer),sign(v.cer-m.cer),m.cer<=v.cer],['RR',pct(m.rr),sign(m.rr-v.rr),m.rr>=v.rr],['错误字符',m.error_characters,(m.error_characters-v.error_characters).toString(),m.error_characters<=v.error_characters],['负样本误接受',m.negative_false_accepts,(m.negative_false_accepts-v.negative_false_accepts).toString(),m.negative_false_accepts<=v.negative_false_accepts],['等权质量',pct(m.equal_weight_quality),sign(m.equal_weight_quality_delta),m.equal_weight_quality_delta>=0],['候选血缘',D.systems[sys.value].lineage.stage,'A-adapted',true]];$('metrics').innerHTML=items.map(x=>`<div class="metric"><span>${x[0]}</span><strong>${x[1]}</strong><em class="${x[3]?'up':'down'}">${x[2]}</em></div>`).join('')}
function route(){const r=D.systems[sys.value].route,cells=D.module_table.map(x=>`<tr><td><b>${esc(x.name)}</b></td><td>${esc(x.g1)}</td><td>${esc(x.g2)}</td><td>${esc(x.g3)}</td><td>${esc(x.g4)}</td><td class="useful">${esc(x.value)}</td></tr>`).join('');$('route').innerHTML=`<div class="routeHead"><div><h3>${esc(r.title)}</h3><p>${esc(r.purpose)}</p></div><span class="tag">${esc(sys.value)}</span></div><div class="routeFlow">${r.steps.map((x,i)=>`${i?'<span class="routeArrow">→</span>':''}<div class="routeStep"><b>步骤 ${i+1}</b><br>${esc(x)}</div>`).join('')}</div><p class="routeDiff"><b>与其他候选的区别：</b>${esc(r.difference)}</p><h2 style="margin-top:20px">R2Gn 模块增删对照与当前证据</h2><div class="matrix"><table><thead><tr><th>模块</th><th>G1：高召回</th><th>G2：FPR≤20%</th><th>G3：效用40</th><th>G4：平衡</th><th>当前判断</th></tr></thead><tbody>${cells}</tbody></table><p class="note">full 相对 track 增加 raw/V5 候选；scaffold 相对 fixed 再增加受限 Qwen。结论只属于 A-adapted 诊断。</p></div>`}
function stages(){const s=D.systems[sys.value],causes=order.filter(k=>(s.counts[k]||s.error_chars[k])&&k!=='baseline'),max=Math.max(1,...causes.map(k=>s.error_chars[k]||0));$('stages').innerHTML=causes.map(k=>{const meta=D.cause_meta[k]||{label:k};let kind=k.includes('acoustic')?'gate':k.includes('semantic')?'semantic':k.includes('selection')||k.includes('oracle')?'select':k.includes('negative')?'negative':'asr';return `<div class="stage" data-kind="${kind}"><button data-cause="${k}">${esc(meta.label)}</button><div class="bar"><div class="fill" style="width:${100*(s.error_chars[k]||0)/max}%"></div></div><div>${s.counts[k]||0} 行<br><small>${s.error_chars[k]||0} 字符</small></div></div>`}).join('');document.querySelectorAll('[data-cause]').forEach(b=>b.onclick=()=>{selected=b.dataset.cause;renderGuide();renderRows()})}
function renderGuide(){const key=selected==='all'?bestCause():selected,meta=D.cause_meta[key]||{label:key,meaning:'',next:''},s=D.systems[sys.value];$('guide').innerHTML=`<h3>${esc(meta.label)}</h3><p>${esc(meta.meaning)}</p><p><b>当前：</b>${s.counts[key]||0} 行，贡献 ${s.error_chars[key]||0} 个正样本错误字符，净相对 V5 ${s.deltas[key]>=0?'+':''}${s.deltas[key]||0} 字符。</p><p class="next"><b>可继续优化：</b>${esc(meta.next)}</p>`;$('sampleTitle').textContent=selected==='all'?'全部失败类型':meta.label;const l=s.lineage;$('lineage').innerHTML=`当前链路：gate=<code>${esc(l.gate||l.mode||'—')}</code>，pool=<code>${esc(l.pool||'—')}</code>，stage=<code>${esc(l.stage)}</code>`}
function bestCause(){const s=D.systems[sys.value];return order.filter(k=>!['correct','correct_reject','baseline'].includes(k)).sort((a,b)=>(s.error_chars[b]||0)-(s.error_chars[a]||0))[0]||'baseline'}
function renderRows(){const s=D.systems[sys.value],keys=selected==='all'?Object.keys(s.samples).filter(k=>!['correct','correct_reject','baseline'].includes(k)):[selected];let rows=keys.flatMap(k=>s.samples[k]||[]);const q=search.value.trim().toLowerCase();if(q)rows=rows.filter(r=>[r.row_id,r.reference,r.prediction,r.v5].some(v=>String(v).toLowerCase().includes(q)));rows.sort((a,b)=>b.errors-a.errors||b.delta-a.delta);rows=rows.slice(0,160);$('rows').innerHTML=rows.map(r=>`<tr><td><code>${esc(r.row_id)}</code></td><td>${esc(r.partition)}<br>${esc(r.class)}</td><td><span class="tag">${esc((D.cause_meta[r.cause]||{}).label||r.cause)}</span></td><td class="text">${esc(r.reference)||'∅'}</td><td class="text">${esc(r.prediction)||'∅'}</td><td class="text">${esc(r.v5)||'∅'}</td><td class="num">${r.errors}</td><td class="num ${r.delta>0?'down':r.delta<0?'up':''}">${r.delta>0?'+':''}${r.delta}</td><td class="num">${r.oracle_error??'—'}</td></tr>`).join('');$('empty').hidden=rows.length>0}
function render(){selected='all';metrics();route();stages();renderGuide();renderRows()}sys.onchange=render;part.onchange=metrics;search.oninput=renderRows;render();
</script></body></html>'''
    OUTPUT.write_text(template.replace("__DATA__", data), encoding="utf-8")
    print(json.dumps({"path": str(OUTPUT), "bytes": OUTPUT.stat().st_size, "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest().upper()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
