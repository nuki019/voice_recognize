"""Build a Chinese listening page for leftover 0.85 errors and two smokes.

Diagnostic only. Does not change v5_post_block or submission runtime.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import quote

from src.metrics import cer_counts, normalize_text
from tools.r2g3_gray_firered_replay import G1_ROWS, G3_ROWS, FEAT, _load_jsonl, _load_rows

ROOT = Path(__file__).resolve().parents[1]
R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
SMOKE = R2 / "diagnostics/R2G3_sats_smoke_20260828"
ENROLL = R2 / "diagnostics/R2G3_cmd_exclusive_enroll_20260828"
PRED = R2 / "diagnostics/R2G3_wake_text_window_20260827/r2g3_raw_fr_challenger_predictions.jsonl"
CONTRAST = R2 / "diagnostics/R2G3_wake_12s_enroll_20260828/step_a_contrast_table.jsonl"
JOIN = Path(r"D:/XH-202615_V43_V56/successor_v48_v56_r3/dataset_a_evaluation/dataset_a_join_snapshot.jsonl")
NEUTRAL_DEV = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl")
NEUTRAL_HOLD = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION/holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl")
BLIND = ROOT / "work" / "v28_blind"
HTML_PATH = ROOT / "r2g3_residual_listening_review.html"


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _jsonl_map(path: Path, key: str = "row_id") -> dict[str, dict]:
    return {row[key]: row for row in _jsonl(path)}


def _ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rel_audio(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_uri()
    return quote(relative, safe="/")


def _plain(value: object) -> str:
    text = normalize_text(str(value or ""))
    return str(value or "").strip() if text else ""


def main() -> None:
    g3 = _load_rows(G3_ROWS)
    g1 = _load_rows(G1_ROWS)
    feats = _load_jsonl(FEAT)
    pred = {row["row_id"]: row.get("prediction_text") or "" for row in _jsonl(PRED)}
    contrast = _jsonl_map(CONTRAST)
    join = _jsonl_map(JOIN)
    moss = _jsonl_map(SMOKE / "moss_raw.jsonl")
    enroll = _jsonl_map(ENROLL / "rows.jsonl") if (ENROLL / "rows.jsonl").is_file() else {}
    wake_text: dict[str, str] = {}
    for path in (NEUTRAL_DEV, NEUTRAL_HOLD):
        for row in _jsonl(path):
            wake_text[row["sample_id"]] = row.get("wake_text") or ""

    hard = set(_ids(SMOKE / "hard_reject_69.ids"))
    miss = set(_ids(SMOKE / "pool_miss_207.ids"))
    selected: set[str] = set()
    selected.update(hard)
    selected.update(miss)
    for row_id, row in g3.items():
        hyp = pred.get(row_id, "")
        if row["class"] == "positive" and not normalize_text(hyp):
            selected.add(row_id)
        if row["class"] != "positive" and normalize_text(hyp):
            selected.add(row_id)
    selected.update(moss)
    selected.update(enroll)

    cases = []
    for row_id in sorted(selected):
        row = g3[row_id]
        hyp = pred.get(row_id, "")
        ref = row.get("reference_text") or ""
        is_pos = row["class"] == "positive"
        empty = not bool(normalize_text(hyp))
        tags: list[str] = []
        if is_pos and empty and row_id in hard:
            tags.append("正样本·轨上没字被清空")
        elif is_pos and empty:
            tags.append("正样本·有字仍被清空")
        elif is_pos and row_id in miss:
            tags.append("正样本·写错且没有对的现成句子")
        elif is_pos and not empty:
            tags.append("正样本·写错")
        elif (not is_pos) and not empty:
            tags.append("负样本·不该写却写了")
            if normalize_text(row.get("prediction_text") or ""):
                tags.append("负样本·声纹认为是同一个人")
            else:
                tags.append("负样本·后面填空写出来的")
        else:
            tags.append("负样本·现在拒绝是对的")
        if row_id in moss:
            tags.append("做过MOSS试听")
        if row_id in enroll:
            tags.append("做过命令音自举")
        errors = None
        if is_pos:
            errors, _ = cer_counts(ref, hyp)
        meta = contrast.get(row_id) or {}
        sample_id = meta.get("sample_id") or ""
        moss_row = moss.get(row_id) or {}
        enroll_row = enroll.get(row_id) or {}
        wake = BLIND / "wake_audio" / f"{row_id}.wav"
        command = BLIND / "command_audio" / f"{row_id}.wav"
        path = (((feats.get(row_id) or {}).get("recipes") or {}).get("coverage_top1_mean") or {}).get("top_paths") or [{}]
        top = path[0] or {}
        cases.append(
            {
                "row_id": row_id,
                "original_id": (join.get(row_id) or {}).get("original_id") or "",
                "sample_id": sample_id,
                "is_pos": is_pos,
                "tags": tags,
                "wake_text": wake_text.get(sample_id, ""),
                "reference": ref if is_pos else "",
                "current": hyp,
                "g1": g1[row_id].get("prediction_text") or "",
                "v5": row.get("v5_text") or "",
                "errors": errors,
                "orig_score": meta.get("orig_score"),
                "w2_score": meta.get("w2_score"),
                "carrier": meta.get("carrier_count"),
                "campp": top.get("campp_similarity"),
                "eres": top.get("eres2netv2_similarity"),
                "wake_audio": _rel_audio(wake),
                "command_audio": _rel_audio(command),
                "moss_text": moss_row.get("aligned_text") or "",
                "moss_raw": moss_row.get("raw_text") or "",
                "moss_campp": moss_row.get("aligned_campp"),
                "moss_cover": moss_row.get("cover"),
                "enroll_score": enroll_row.get("enroll_vs_wake"),
                "enroll_pass": enroll_row.get("pass_g3"),
            }
        )

    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("%%PAYLOAD%%", payload)
    HTML_PATH.write_text(html, encoding="utf-8")
    print(json.dumps({"html": str(HTML_PATH), "rows": len(cases), "bytes": HTML_PATH.stat().st_size}, ensure_ascii=False, indent=2))


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>当前系统剩余问题 · 逐条试听</title>
  <style>
    :root { color-scheme: light dark; --bg:#f4f6f9; --panel:#fff; --text:#1b2430; --muted:#5f6b7a; --line:#d8dee8; --accent:#2b6de0; --soft:#eaf1ff; --ok:#0d7a4f; --bad:#b42318; }
    @media (prefers-color-scheme: dark) {
      :root { --bg:#12161c; --panel:#1c232d; --text:#eef2f7; --muted:#9aa6b4; --line:#3a4452; --accent:#7eabff; --soft:#24344d; --ok:#6ed6a6; --bad:#ff8d84; }
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.55 system-ui, "Microsoft YaHei", sans-serif; }
    button, input, select, textarea { font: inherit; }
    button { cursor: pointer; }
    .shell { width: min(980px, 100%); margin: auto; padding: 18px; }
    h1 { margin: 0; font-size: 22px; }
    .sub { color: var(--muted); margin: 6px 0 0; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; align-items: center; }
    .btn { border: 1px solid var(--line); background: var(--panel); color: var(--text); border-radius: 8px; padding: 7px 11px; }
    .btn.on, .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px; margin: 12px 0; }
    .badge { display: inline-block; margin: 0 6px 6px 0; padding: 2px 8px; border-radius: 999px; background: var(--soft); color: var(--accent); font-size: 12px; }
    .audio { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    audio { width: 100%; margin-top: 6px; }
    .kv { display: grid; grid-template-columns: 120px 1fr; gap: 6px 10px; }
    .kv b { color: var(--muted); font-weight: 600; }
    .empty { color: var(--bad); }
    .ok { color: var(--ok); }
    .nav { position: sticky; bottom: 0; display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; padding: 12px 0; background: color-mix(in srgb, var(--bg) 90%, transparent); }
    .nav .next { justify-self: end; }
    textarea { width: 100%; min-height: 70px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); color: var(--text); padding: 8px; }
    input[type=search] { flex: 1; min-width: 180px; border: 1px solid var(--line); border-radius: 8px; padding: 7px 10px; background: var(--panel); color: var(--text); }
    @media (max-width: 720px) { .audio, .kv { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main class="shell">
    <h1>当前系统还剩哪些问题</h1>
    <p class="sub">练习集试听页，不是比赛正式成绩。空格播放命令音，左右键翻页。标注只存在你这台电脑的浏览器里。</p>
    <div class="row" id="filters"></div>
    <div class="row">
      <input id="search" type="search" placeholder="搜编号，例如 row_00000074">
      <span class="sub" id="counter"></span>
    </div>
    <section class="card">
      <div id="tags"></div>
      <div class="sub" id="ids"></div>
      <div class="audio" style="margin-top:12px">
        <div><strong>要识别的那句（命令音）</strong><audio id="cmd" controls preload="metadata"></audio></div>
        <div><strong>唤醒音</strong><audio id="wake" controls preload="metadata"></audio></div>
      </div>
    </section>
    <section class="card">
      <div class="kv" id="info"></div>
    </section>
    <section class="card">
      <b>你的备注</b>
      <textarea id="note" placeholder="听完可以写：叠音严重、唤醒不是同一个人、标签可疑……"></textarea>
    </section>
    <nav class="nav">
      <button class="btn" id="prev">上一句</button>
      <span class="sub" id="saved">翻页会自动记住备注</span>
      <button class="btn next primary" id="next">下一句</button>
    </nav>
  </main>
  <script>
    const CASES = %%PAYLOAD%%;
    const KEY = "r2g3-residual-listening-v1";
    const notes = JSON.parse(localStorage.getItem(KEY) || "{}");
    let tag = "全部";
    let index = 0;
    const $ = id => document.getElementById(id);
    const tags = ["全部", ...[...new Set(CASES.flatMap(c => c.tags))]];
    function list() {
      const q = $("search").value.trim();
      return CASES.map((c,i) => [c,i]).filter(([c]) => {
        if (tag !== "全部" && !c.tags.includes(tag)) return false;
        if (q && !c.row_id.includes(q) && !String(c.original_id).includes(q)) return false;
        return true;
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
    function num(v, digits) {
      if (v === null || v === undefined || v === "") return "没有记录";
      return Number(v).toFixed(digits);
    }
    function renderFilters() {
      $("filters").innerHTML = tags.map(t => `<button class="btn ${t===tag?"on":""}" data-tag="${t}">${t}</button>`).join("");
      document.querySelectorAll("[data-tag]").forEach(b => b.onclick = () => {
        tag = b.dataset.tag;
        const xs = list();
        if (!xs.includes(index)) index = xs[0] ?? 0;
        renderFilters(); render();
      });
    }
    function cell(k, v, cls) { return `<b>${k}</b><div class="${cls||""}">${v}</div>`; }
    function render() {
      const xs = list();
      $("counter").textContent = xs.length ? `${xs.indexOf(index)+1} / ${xs.length}　总库 ${CASES.length} 条` : "这一类没有样本";
      if (!xs.length) return;
      if (!xs.includes(index)) index = xs[0];
      const c = CASES[index];
      $("tags").innerHTML = c.tags.map(t => `<span class="badge">${t}</span>`).join("");
      $("ids").textContent = `${c.row_id}　清单编号 ${c.original_id || "—"}　${c.is_pos ? "正样本（应该说出指令）" : "负样本（应该保持沉默）"}`;
      $("cmd").src = c.command_audio || "";
      $("wake").src = c.wake_audio || "";
      const empty = !c.current;
      const lines = [
        cell("唤醒词", txt(c.wake_text)),
        cell("标准答案", c.is_pos ? txt(c.reference) : "负样本没有标准答案"),
        cell("当前系统输出", txt(c.current), empty ? "empty" : ""),
        cell("错了几个字", c.errors === null || c.errors === undefined ? "—" : String(c.errors)),
        cell("宽松门控时的输出", txt(c.g1)),
        cell("旧版 V5 输出", txt(c.v5)),
        cell("原来的说话人分", num(c.orig_score, 3)),
        cell("声纹模型甲（CAM++）", num(c.campp, 3)),
        cell("声纹模型乙（ERes2Net）", num(c.eres, 3)),
        cell("双尺度唤醒分", num(c.w2_score, 3)),
        cell("唤醒是否对上轨", c.carrier === 0 ? "没对上（硬伤）" : (c.carrier == null ? "没有记录" : "对上了 " + c.carrier + " 段")),
        cell("MOSS 选中的那句", c.moss_text ? c.moss_text : "这条没跑 MOSS"),
        cell("MOSS 是否像合格指令", c.moss_cover === true ? "当时规则认为像" : (c.moss_cover === false ? "当时规则认为不像" : "—")),
        cell("MOSS 和唤醒像不像同一个人", num(c.moss_campp, 3)),
        cell("MOSS 原文", c.moss_raw ? c.moss_raw : "—"),
        cell("命令音自举分", num(c.enroll_score, 3)),
        cell("自举能否过 0.45 门槛", c.enroll_pass === true ? "能" : (c.enroll_pass === false ? "不能" : "这条没跑自举")),
      ];
      $("info").innerHTML = lines.join("");
      $("note").value = notes[c.row_id] || "";
    }
    $("note").oninput = () => {
      notes[CASES[index].row_id] = $("note").value;
      localStorage.setItem(KEY, JSON.stringify(notes));
      $("saved").textContent = "备注已保存";
    };
    $("prev").onclick = () => move(-1);
    $("next").onclick = () => move(1);
    $("search").oninput = () => { const xs = list(); if (xs.length && !xs.includes(index)) index = xs[0]; render(); };
    document.addEventListener("keydown", e => {
      if (["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
      if (e.key === "ArrowLeft") move(-1);
      if (e.key === "ArrowRight") move(1);
      if (e.key === " ") { e.preventDefault(); const a = $("cmd"); a.paused ? a.play() : a.pause(); }
    });
    renderFilters();
    render();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
