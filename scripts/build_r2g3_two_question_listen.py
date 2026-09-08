"""两套独立试听：问1=分轨是否把音弄糊；问2=选轨是否把人跟错。

诊断页，不是成绩。不改 v5_post_block。
"""
from __future__ import annotations

import csv
import importlib.util
import json
import random
from pathlib import Path

from src.metrics import cer_counts, normalize_text

ROOT = Path(__file__).resolve().parents[1]
R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
R1 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION")
PRED = R2 / "diagnostics/R2G3_keep_trying_20260829/empty_u1_cover_no_actemp_no_xiangting_predictions.jsonl"
G3_ROWS = R2 / "evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"
FEAT = R2 / "A_DOMAIN_R2_GATE_FEATURES.jsonl"
HYP = R2 / "text_pool_r2/A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl"
TRACE = R2 / "A_DOMAIN_R2_GATE_TRACE_SEALED.jsonl"
ENROLL = R1 / "enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl"
JOIN = Path(r"D:/XH-202615_V43_V56/successor_v48_v56_r3/dataset_a_evaluation/dataset_a_join_snapshot.jsonl")
NEUTRAL_DEV = R1 / "dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"
NEUTRAL_HOLD = R1 / "holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"
BLIND = ROOT / "work" / "v28_blind"
HTML_PATH = ROOT / "r2g3_two_question_listen.html"
SEED = 20260830
N_EACH = 12


def load_mod():
    spec = importlib.util.spec_from_file_location(
        "step_listen", ROOT / "scripts" / "build_r2g3_step_listening_review.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nonempty(text: str | None) -> bool:
    return bool(normalize_text(text or ""))


def load_jsonl(path: Path, key: str = "row_id") -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            out[obj[key]] = obj
    return out


def pick(rng: random.Random, pool: list, n: int) -> list:
    if len(pool) <= n:
        return list(pool)
    return rng.sample(pool, n)


def main() -> None:
    step = load_mod()
    preds = load_jsonl(PRED)
    feats = load_jsonl(FEAT)
    hyps = load_jsonl(HYP)
    traces = load_jsonl(TRACE)
    enrolls = load_jsonl(ENROLL, "sample_id") if ENROLL.is_file() else {}
    joins = load_jsonl(JOIN) if JOIN.is_file() else {}
    with G3_ROWS.open(encoding="utf-8") as handle:
        rows = {row["row_id"]: row for row in csv.DictReader(handle)}
    wake_text: dict[str, str] = {}
    for path in (NEUTRAL_DEV, NEUTRAL_HOLD):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                obj = json.loads(line)
                wake_text[obj["sample_id"]] = obj.get("wake_text") or ""

    records: list[dict] = []
    for row_id, base in rows.items():
        hyp_text = (preds.get(row_id) or {}).get("prediction_text") or ""
        is_pos = base["class"] == "positive"
        ref = base.get("reference_text") or ""
        hyp_obj = hyps.get(row_id) or {}
        sample_id = hyp_obj.get("sample_id") or (traces.get(row_id) or {}).get("sample_id") or ""
        feat = ((feats.get(row_id) or {}).get("recipes") or {}).get("coverage_top1_mean") or {}
        paths = feat.get("top_paths") or []
        top1 = paths[0] if paths else {}
        top2 = paths[1] if len(paths) > 1 else {}
        selected_cmd = str(top1.get("command_track_uid") or "")
        selected_wake = str(top1.get("wake_track_uid") or "")
        n_cmd = int((feats.get(row_id) or {}).get("command_global_track_count") or 0)
        n_wake = int((feats.get(row_id) or {}).get("wake_global_track_count") or 0)
        score = ((traces.get(row_id) or {}).get("candidates") or {}).get("G3_utility40") or {}
        score_f = None if score.get("score") is None else float(score["score"])
        top2_score = None if top2.get("score") is None else float(top2["score"])
        score_gap = None if score_f is None or top2_score is None else abs(score_f - top2_score)
        coverages: list[tuple[str, float]] = []
        wake_extra: dict[str, dict] = {}
        for cand in (enrolls.get(sample_id) or {}).get("candidates") or []:
            uid = str(cand.get("global_track_uid") or "")
            cov = float(cand.get("wake_phrase_coverage") or 0.0)
            coverages.append((uid, cov))
            wake_extra[uid] = {
                "coverage": cov,
                "asr": str(cand.get("asr_text") or ""),
                "hint": "这条唤醒分轨听写 vs 官方唤醒词",
            }
        cov_vals = sorted((c for _u, c in coverages), reverse=True)
        sel_cov = next((c for uid, c in coverages if uid == selected_wake), None)
        max_cov = cov_vals[0] if cov_vals else None
        second_cov = cov_vals[1] if len(cov_vals) > 1 else None
        cov_gap = None if sel_cov is None or max_cov is None else abs(max_cov - sel_cov)
        exact = is_pos and nonempty(hyp_text) and normalize_text(hyp_text) == normalize_text(ref)
        err = nref = None
        if is_pos:
            err, nref = cer_counts(ref, hyp_text)
        cmd_extra: dict[str, dict] = {}
        if selected_cmd:
            cmd_extra[selected_cmd] = {"score": top1.get("score"), "hint": "现网送去识别"}
        if top2.get("command_track_uid"):
            cmd_extra[str(top2["command_track_uid"])] = {
                "score": top2.get("score"),
                "hint": "第 2 命令轨，现网通常不识别",
            }
        records.append(
            {
                "row_id": row_id,
                "sample_id": sample_id,
                "original_id": (joins.get(row_id) or {}).get("original_id") or "",
                "is_pos": is_pos,
                "exact": exact,
                "wake_text": wake_text.get(sample_id, ""),
                "reference": ref if is_pos else "",
                "current": hyp_text,
                "errors": err,
                "nref": nref,
                "score": score_f,
                "campp": top1.get("campp_similarity"),
                "eres": top1.get("eres2netv2_similarity"),
                "top2_score": top2_score,
                "score_gap": score_gap,
                "n_cmd": n_cmd,
                "n_wake": n_wake,
                "sel_cov": sel_cov,
                "max_cov": max_cov,
                "second_cov": second_cov,
                "cov_gap": cov_gap,
                "selected_cmd": selected_cmd,
                "selected_wake": selected_wake,
                "wake_extra": wake_extra,
                "cmd_extra": cmd_extra,
            }
        )

    rng = random.Random(SEED)
    # 问1：enrollment 有信息、人选看起来不是 coverage 瞎点，仍写错。听混音 vs ★命令轨清不清。
    q1_pool = [
        r
        for r in records
        if r["is_pos"]
        and not r["exact"]
        and (r["nref"] or 0) >= 4
        and r["sel_cov"] is not None
        and r["sel_cov"] >= 0.50
        and r["max_cov"] is not None
        and r["sel_cov"] + 0.05 >= r["max_cov"]
        and r["score"] is not None
        and r["score"] >= 0.45
        and nonempty(r["current"])
    ]
    near = [r for r in q1_pool if (r["errors"] or 0) / max(r["nref"] or 1, 1) < 0.40]
    far = [r for r in q1_pool if (r["errors"] or 0) / max(r["nref"] or 1, 1) >= 0.70]
    q1 = pick(rng, near, N_EACH // 2) + pick(rng, far, N_EACH // 2)
    # 问2a：两条唤醒都有覆盖度，分差不大 → 问选没选对人（不要用两边都是 0）
    q2_wake_close = [
        r
        for r in records
        if r["is_pos"]
        and not r["exact"]
        and r["n_wake"] >= 2
        and r["second_cov"] is not None
        and r["second_cov"] >= 0.25
        and r["max_cov"] is not None
        and (r["max_cov"] - r["second_cov"]) <= 0.20
    ]
    q2_wake_one = [
        r
        for r in records
        if r["is_pos"]
        and not r["exact"]
        and r["n_wake"] >= 2
        and r["max_cov"] is not None
        and r["max_cov"] >= 0.40
        and (r["second_cov"] or 0) < 0.15
        and r["row_id"] not in {x["row_id"] for x in q2_wake_close}
    ]
    q2_cmd_pool = [
        r
        for r in records
        if r["is_pos"]
        and not r["exact"]
        and r["n_cmd"] >= 2
        and r["score_gap"] is not None
        and r["score_gap"] < 0.08
        and r["score"] is not None
        and r["score"] >= 0.35
        and r["row_id"] not in {x["row_id"] for x in q2_wake_close}
        and r["row_id"] not in {x["row_id"] for x in q2_wake_one}
    ]
    q2_wake = list(q2_wake_close) + pick(rng, q2_wake_one, max(0, N_EACH // 2 - len(q2_wake_close)))
    q2_cmd = pick(rng, q2_cmd_pool, N_EACH // 2)
    q2 = q2_wake + q2_cmd
    q2_wake_pool = q2_wake_close

    def to_case(rec: dict, pack: str, why: str, question: str) -> dict:
        return {
            "pack": pack,
            "why": why,
            "question": question,
            "row_id": rec["row_id"],
            "sample_id": rec["sample_id"],
            "original_id": rec["original_id"],
            "is_pos": rec["is_pos"],
            "wake_text": rec["wake_text"],
            "reference": rec["reference"],
            "current": rec["current"],
            "errors": rec["errors"],
            "score": rec["score"],
            "campp": rec["campp"],
            "eres": rec["eres"],
            "sel_cov": rec["sel_cov"],
            "max_cov": rec["max_cov"],
            "second_cov": rec["second_cov"],
            "score_gap": rec["score_gap"],
            "n_cmd": rec["n_cmd"],
            "n_wake": rec["n_wake"],
            "mix_cmd": step.audio_src(BLIND / "command_audio" / f"{rec['row_id']}.wav"),
            "mix_wake": step.audio_src(BLIND / "wake_audio" / f"{rec['row_id']}.wav"),
            "cmd_tracks": step.list_track_wavs("command", rec["sample_id"], rec["selected_cmd"], rec["cmd_extra"]),
            "wake_tracks": step.list_track_wavs("wake", rec["sample_id"], rec["selected_wake"], rec["wake_extra"]),
        }

    cases = []
    for rec in q1:
        cer = (rec["errors"] or 0) / max(rec["nref"] or 1, 1)
        why = "近错、覆盖度有信息" if cer < 0.4 else "跑题/垃圾、覆盖度有信息"
        cases.append(
            to_case(
                rec,
                "问1_分离是否弄糊",
                why,
                "先听命令混音，再听★命令轨。只判断：★轨是不是比混音更糊、更碎，以致听不清指令。不要用唤醒覆盖度当答案。",
            )
        )
    n_wake_drawn = len(q2_wake)
    for rec in q2[:n_wake_drawn]:
        close = rec["second_cov"] is not None and rec["second_cov"] >= 0.25
        cases.append(
            to_case(
                rec,
                "问2_选轨是否跟错人",
                "两条唤醒都像唤醒词（真竞争）" if close else "一路覆盖度≥0.40、另一路<0.15（规则有赢家）",
                "先听官方唤醒词对应的混音/分轨。只判断：★唤醒轨是不是正在说唤醒词的那个人。再听★命令轨是不是同一个人在下指令。",
            )
        )
    for rec in q2[n_wake_drawn:]:
        cases.append(
            to_case(
                rec,
                "问2_选轨是否跟错人",
                "两条命令轨说话人分差<0.08",
                "听两条命令分轨。只判断：★是不是目标人在说标签那句；没有★的那条是不是才像。",
            )
        )

    stats = {
        "q1_pool": len(q1_pool),
        "q1_near": len(near),
        "q1_far": len(far),
        "q1_drawn": len(q1),
        "q2_wake_true_competition": len(q2_wake_close),
        "q2_wake_one_winner_pool": len(q2_wake_one),
        "q2_wake_drawn": len(q2_wake),
        "q2_cmd_pool": len(q2_cmd_pool),
        "q2_drawn": len(q2),
        "old_a_was": "max_cov≈0 的错误条（覆盖度无信息，会把「听写对不上唤醒词」误当成选轨/分音）",
        "old_b_was": "听写很长且覆盖度低（同样是覆盖度失效，不是选轨竞争）",
    }
    payload = json.dumps(
        {"seed": SEED, "stats": stats, "cases": cases, "n_each": N_EACH},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    HTML_PATH.write_text(TEMPLATE.replace("%%PAYLOAD%%", payload), encoding="utf-8")
    (ROOT / "tmp" / "two_question_listen_ids.json").write_text(
        json.dumps(
            {
                "stats": stats,
                "q1": [r["row_id"] for r in q1],
                "q2": [r["row_id"] for r in q2],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"html": str(HTML_PATH), "stats": stats, "bytes": HTML_PATH.stat().st_size}, ensure_ascii=False))


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>两问试听 · 分糊 vs 选轨</title>
  <style>
    :root { color-scheme: light dark; --bg:#eef2f6; --panel:#fff; --text:#1b2430; --muted:#5f6b7a; --line:#d5dde8; --accent:#2b6de0; --soft:#eaf1ff; --ok:#0d7a4f; --bad:#b42318; }
    @media (prefers-color-scheme: dark) {
      :root { --bg:#10151b; --panel:#1b232d; --text:#eef2f7; --muted:#9aa6b4; --line:#3a4452; --accent:#7eabff; --soft:#24344d; }
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 system-ui, "Microsoft YaHei", sans-serif; }
    button, input, select, textarea { font: inherit; }
    button { cursor: pointer; }
    .shell { width: min(980px, 100%); margin: auto; padding: 16px 16px 96px; }
    h1 { margin: 0; font-size: 22px; }
    .sub { color: var(--muted); margin: 6px 0 0; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; align-items: center; }
    .btn { border: 1px solid var(--line); background: var(--panel); color: var(--text); border-radius: 8px; padding: 8px 12px; }
    .btn.on, .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 14px; margin: 10px 0; }
    .callout { background: var(--soft); border-radius: 10px; padding: 10px 12px; }
    .audio-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    audio { width: 100%; margin-top: 4px; }
    .params { display: grid; grid-template-columns: 150px 1fr; gap: 3px 10px; font-size: 13px; }
    .params b { color: var(--muted); }
    textarea { width: 100%; min-height: 56px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); color: var(--text); padding: 8px; }
    .choices { display: grid; gap: 6px; margin-top: 8px; }
    .choices label { display: flex; gap: 8px; align-items: flex-start; border: 1px solid var(--line); border-radius: 8px; padding: 8px; }
    .nav { position: sticky; bottom: 0; display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; padding: 10px 0; background: color-mix(in srgb, var(--bg) 88%, transparent); }
    .nav .next { justify-self: end; }
    input[type=search] { flex: 1; min-width: 160px; border: 1px solid var(--line); border-radius: 8px; padding: 7px 10px; background: var(--panel); color: var(--text); }
  </style>
</head>
<body>
  <main class="shell">
    <h1>两问试听（和上一页 A/B 不是同一批）</h1>
    <p class="sub">练习集缓存，不是比赛成绩。上一页用「覆盖度≈0」抽样，会把唤醒听写失败当成选错轨。本页把两问拆开。请点「导出标注」把 JSON 交给我——备注只在本机浏览器，我这边读不到。</p>
    <div class="row" id="packs"></div>
    <div class="row">
      <input id="search" type="search" placeholder="搜 row_id">
      <button class="btn" id="export">导出标注 JSON</button>
      <button class="btn" id="export_old">尝试导出上一页备注</button>
      <span class="sub" id="counter"></span>
    </div>
    <section class="card">
      <p class="callout" id="question"></p>
      <p class="sub" id="why"></p>
      <div class="params" id="meta"></div>
    </section>
    <section class="card">
      <div class="params" id="texts"></div>
      <div class="audio-grid" style="margin-top:10px">
        <div><strong>命令混音</strong> <span class="sub">空格</span><audio id="mix_cmd" controls preload="metadata"></audio></div>
        <div><strong>唤醒混音</strong><audio id="mix_wake" controls preload="metadata"></audio></div>
      </div>
    </section>
    <section class="card">
      <b>命令分轨</b>
      <div class="audio-grid" id="cmd_tracks"></div>
    </section>
    <section class="card">
      <b>唤醒分轨</b>
      <div class="audio-grid" id="wake_tracks"></div>
    </section>
    <section class="card">
      <b>本条判断</b>
      <div class="choices" id="choices"></div>
      <p class="sub" style="margin-top:8px">可选补充</p>
      <textarea id="note" placeholder="听感补充……"></textarea>
    </section>
    <nav class="nav">
      <button class="btn" id="prev">上一句</button>
      <span class="sub" id="saved">左右翻页</span>
      <button class="btn next primary" id="next">下一句</button>
    </nav>
  </main>
  <script>
    const DATA = %%PAYLOAD%%;
    const CASES = DATA.cases;
    const KEY = "r2g3-two-question-v1";
    const notes = JSON.parse(localStorage.getItem(KEY) || "{}");
    let pack = "问1_分离是否弄糊";
    let index = 0;
    const $ = id => document.getElementById(id);
    const Q1 = [
      ["star_muddy", "★命令轨比混音明显更糊/更碎，听不清指令（像分离损伤）"],
      ["mix_also_bad", "混音本身就听不清，分轨没有明显再弄坏"],
      ["track_clear_asr_wrong", "★轨听得清，是 ASR 写错 / 说的就不是那句"],
      ["cannot_tell", "听不准"]
    ];
    const Q2 = [
      ["star_wrong_person", "★跟错人（说唤醒词的人 / 说标签指令的人不在★上）"],
      ["star_right_person", "★跟对人，问题在别处"],
      ["cannot_tell", "听不准"]
    ];
    function list() {
      const q = $("search").value.trim().toLowerCase();
      return CASES.map((c,i) => [c,i]).filter(([c]) => {
        if (c.pack !== pack) return false;
        if (!q) return true;
        return [c.row_id, c.sample_id, c.original_id, c.current, c.reference].join(" ").toLowerCase().includes(q);
      }).map(([,i]) => i);
    }
    function move(d) {
      const xs = list();
      if (!xs.length) return;
      let p = xs.indexOf(index);
      if (p < 0) { index = xs[0]; render(); return; }
      index = xs[(p + d + xs.length) % xs.length];
      render();
      window.scrollTo({top:0, behavior:"smooth"});
    }
    function txt(v) { return v ? v : "（空）"; }
    function num(v) {
      if (v === null || v === undefined || v === "") return "—";
      return Number(v).toFixed(3);
    }
    function audios(items, boxId) {
      const box = $(boxId);
      if (!items || !items.length) { box.innerHTML = "<p class='sub'>没有分轨文件</p>"; return; }
      box.innerHTML = items.map((t,i) => `<div><strong>${t.label}</strong><div class="sub">${t.hint||""}</div><audio controls preload="metadata" src="${t.src||""}"></audio></div>`).join("");
    }
    function save() {
      localStorage.setItem(KEY, JSON.stringify(notes));
      $("saved").textContent = "已保存在本机；请再点导出";
    }
    function renderPacks() {
      const names = [...new Set(CASES.map(c => c.pack))];
      $("packs").innerHTML = names.map(n => {
        const done = CASES.filter(c => c.pack===n && notes[c.row_id] && notes[c.row_id].choice).length;
        const tot = CASES.filter(c => c.pack===n).length;
        return `<button class="btn ${pack===n?"on":""}" data-p="${n}">${n}<br><span class="sub">${done}/${tot} 已选</span></button>`;
      }).join("");
      $("packs").querySelectorAll("[data-p]").forEach(b => b.onclick = () => {
        pack = b.dataset.p;
        const xs = list();
        index = xs[0] ?? 0;
        renderPacks(); render();
      });
    }
    function render() {
      const xs = list();
      $("counter").textContent = xs.length ? `${xs.indexOf(index)+1} / ${xs.length}` : "无";
      if (!xs.length) return;
      if (!xs.includes(index)) index = xs[0];
      const c = CASES[index];
      const rec = notes[c.row_id] || {};
      $("question").textContent = c.question;
      $("why").textContent = "抽样：" + c.why + "　" + c.row_id + "　" + (c.sample_id||"");
      $("meta").innerHTML = [
        ["选定覆盖度", num(c.sel_cov)],
        ["最高 / 第二覆盖度", num(c.max_cov) + " / " + num(c.second_cov)],
        ["说话人平均分", num(c.score)],
        ["CAM++ / ERes", num(c.campp) + " / " + num(c.eres)],
        ["命令轨数 / 分差", (c.n_cmd||"—") + " / " + num(c.score_gap)],
        ["错字", c.errors==null ? "—" : String(c.errors)],
      ].map(p => `<b>${p[0]}</b><div>${p[1]}</div>`).join("");
      $("texts").innerHTML = [
        `<b>唤醒词</b><div>${txt(c.wake_text)}</div>`,
        `<b>标准答案</b><div>${txt(c.reference)}</div>`,
        `<b>现网输出</b><div>${txt(c.current)}</div>`,
      ].join("");
      $("mix_cmd").src = c.mix_cmd || "";
      $("mix_wake").src = c.mix_wake || "";
      audios(c.cmd_tracks, "cmd_tracks");
      audios(c.wake_tracks, "wake_tracks");
      const opts = c.pack.startsWith("问1") ? Q1 : Q2;
      $("choices").innerHTML = opts.map(([id, lab]) =>
        `<label><input type="radio" name="ch" value="${id}" ${rec.choice===id?"checked":""}><span>${lab}</span></label>`
      ).join("");
      $("choices").querySelectorAll("input").forEach(inp => inp.onchange = () => {
        notes[c.row_id] = Object.assign({pack: c.pack, row_id: c.row_id}, notes[c.row_id]||{}, {choice: inp.value});
        save(); renderPacks();
      });
      $("note").value = rec.note || "";
    }
    $("note").oninput = () => {
      const c = CASES[index];
      notes[c.row_id] = Object.assign({pack: c.pack, row_id: c.row_id}, notes[c.row_id]||{}, {note: $("note").value});
      save();
    };
    function download(name, obj) {
      const blob = new Blob([JSON.stringify(obj, null, 2)], {type:"application/json"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = name;
      a.click();
    }
    $("export").onclick = () => download("r2g3_two_question_notes.json", {key: KEY, notes, cases: CASES.map(c => c.row_id)});
    $("export_old").onclick = () => {
      let old = {};
      try { old = JSON.parse(localStorage.getItem("r2g3-step-listening-v4") || "{}"); } catch (e) {}
      const nonempty = {};
      Object.keys(old).forEach(k => { if (String(old[k]||"").trim()) nonempty[k] = old[k]; });
      download("r2g3_step_listening_v4_notes.json", {key:"r2g3-step-listening-v4", n_nonempty: Object.keys(nonempty).length, notes: nonempty});
      $("saved").textContent = "上一页非空备注 " + Object.keys(nonempty).length + " 条，已下载。把文件丢回对话里我就能读。";
    };
    $("prev").onclick = () => move(-1);
    $("next").onclick = () => move(1);
    $("search").oninput = () => { const xs = list(); if (xs.length && !xs.includes(index)) index = xs[0]; render(); };
    document.addEventListener("keydown", e => {
      if (["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
      if (e.key === "ArrowLeft") move(-1);
      if (e.key === "ArrowRight") move(1);
      if (e.key === " ") {
        e.preventDefault();
        const a = $("mix_cmd");
        a.paused ? a.play() : a.pause();
      }
    });
    renderPacks();
    render();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
