# -*- coding: utf-8 -*-
"""HTML/CSS 路线图。供浏览器查看，并由 Chrome 导出为 PDF 图插入 XeTeX。"""
from __future__ import annotations

CSS = r"""
:root {
  --navy: #1B365D; --navy2: #2E5A88; --teal: #1F7A6A; --orange: #C56A1A;
  --red: #A33B3B; --purple: #5C4A8A; --ink: #1F2A37; --muted: #5B6775;
  --line: #D5DDE5; --bg: #F4F7FA; --paper: #fff; --live: #0f766e;
  --live-bg: #e7f4ee; --stop-bg: #f8ecec; --warn-bg: #f8f0e6; --purple-bg: #f1ecf8;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
  color: var(--ink); background: #fff; width: 980px; padding: 14px 16px 12px;
}
.fig-title { font-size: 14px; font-weight: 700; color: var(--navy); margin: 0 0 10px; display: none; }
.pipe { display: flex; align-items: stretch; gap: 0; }
.col { display: flex; align-items: stretch; flex: 1 1 0; min-width: 0; }
.stage {
  flex: 1 1 0; min-width: 0; padding: 8px 8px 10px; border-radius: 10px;
  background: var(--bg); border: 1px solid var(--line);
}
.stage.live { background: var(--live-bg); border-color: var(--teal); }
.stage.stop { background: var(--stop-bg); border-color: #e2c4c4; }
.stage.warn { background: var(--warn-bg); border-color: #e6d0b0; }
.stage.purple { background: var(--purple-bg); border-color: #d4cce4; }
.stage-n { font-size: 11px; color: var(--muted); margin-bottom: 2px; }
.stage strong { display: block; font-size: 13px; color: var(--navy); margin-bottom: 4px; }
.sub { font-size: 11.5px; color: var(--muted); line-height: 1.35; }
.join {
  width: 28px; flex: 0 0 28px; display: flex; align-items: center; justify-content: center;
  color: var(--navy2); font-weight: 700; font-size: 16px;
}
.grid { display: grid; gap: 8px; }
.grid.c2 { grid-template-columns: 1fr 1fr; }
.grid.c3 { grid-template-columns: 1fr 1fr 1fr; }
.grid.c5 { grid-template-columns: repeat(5, 1fr); }
.card {
  border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; background: var(--bg);
}
.card h4 { margin: 0 0 6px; font-size: 13px; color: var(--navy); }
.card p { margin: 0; font-size: 12px; color: var(--muted); line-height: 1.4; }
.card .foot { margin-top: 6px; font-size: 11.5px; color: var(--navy2); font-weight: 650; }
.card.teal { background: var(--live-bg); border-color: var(--teal); }
.card.red { background: var(--stop-bg); border-color: #e2c4c4; }
.card.warn { background: var(--warn-bg); border-color: #e6d0b0; }
.card.purple { background: var(--purple-bg); border-color: #d4cce4; }
.chip {
  margin-top: 5px; padding: 4px 6px; border-radius: 6px; border: 1px solid var(--line);
  background: #fff; font-size: 11.5px; line-height: 1.3;
}
.chip.on { border-color: var(--live); font-weight: 650; }
.chip.dim { opacity: 0.7; }
.mark { display: block; font-size: 10.5px; color: var(--muted); font-weight: 400; }
.cap { margin: 8px 0 0; font-size: 11.5px; color: var(--muted); line-height: 1.35; }
.bar {
  margin-top: 8px; border-radius: 8px; padding: 8px 10px; font-size: 12px; line-height: 1.4;
  background: var(--stop-bg); border: 1px solid #e2c4c4; color: var(--ink);
}
.bar strong { color: var(--red); }
.hdr {
  display: flex; gap: 8px; margin-bottom: 8px;
}
.hdr span {
  flex: 1; text-align: center; background: var(--navy2); color: #fff;
  border-radius: 6px; font-size: 12px; font-weight: 700; padding: 4px 0;
}
svg text { font-family: "Microsoft YaHei", sans-serif; }
"""


def wrap(inner: str, page_h_mm: float) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<style>
{CSS}
@page {{ size: 260mm {page_h_mm:.1f}mm; margin: 0; }}
html, body {{ width: 260mm; }}
</style>
</head>
<body>
{inner}
</body>
</html>
"""


def pipe(items: list[dict], joins: list[str] | None = None) -> str:
    parts = []
    n = len(items)
    for i, it in enumerate(items):
        klass = "stage " + it.get("cls", "")
        chips = "".join(
            f'<div class="chip {c.get("cls","")}">{c["t"]}<span class="mark">{c.get("m","")}</span></div>'
            for c in it.get("chips", [])
        )
        sub = f'<div class="sub">{it["sub"]}</div>' if it.get("sub") else ""
        parts.append(
            f'<div class="col"><div class="{klass}">'
            f'<div class="stage-n">{it.get("n","")}</div><strong>{it["title"]}</strong>'
            f"{sub}{chips}</div>"
        )
        if i < n - 1:
            j = (joins[i] if joins else "→")
            parts.append(f'<div class="join">{j}</div></div>')
        else:
            parts.append("</div>")
    return '<div class="pipe">' + "".join(parts) + "</div>"


def cards(items: list[dict], cols: int = 3) -> str:
    bits = []
    for it in items:
        bits.append(
            f'<div class="card {it.get("cls","")}"><h4>{it["title"]}</h4>'
            f'<p>{it["body"]}</p>'
            + (f'<div class="foot">{it["foot"]}</div>' if it.get("foot") else "")
            + "</div>"
        )
    return f'<div class="grid c{cols}">{"".join(bits)}</div>'


FIGURES: list[tuple[str, float, str]] = []


def add(name: str, h: float, inner: str) -> None:
    FIGURES.append((name, h, wrap(inner, h)))


add("fig01_task", 78, """
<div class="fig-title">图 1　任务拆成两件事：认人，再认字</div>
""" + cards([
    {"title": "认人：该不该听", "body": "用唤醒音频记住目标音色。命令里若没有这个人，输出必须是空。认错人时，字写得越清楚，正确拒绝率越差。", "cls": "teal"},
    {"title": "认字：听成了什么", "body": "确认目标人在场后，把短指令写成中文。正样本若被拒识，整句按删光计错，过于保守同样伤字符错误率。", "cls": "red"},
], 2) + '<p class="cap">官方质量权重里，两件事各占 40%，不能互相替代。效率另占 20%，必须按逐条推理测量。</p>')

add("fig02_input", 88, """
<div class="fig-title">图 2　每条样本官方只给三样输入，系统只交一句或空</div>
""" + pipe([
    {"n": "输入 1", "title": "唤醒音频", "sub": "例如「小美小美」。不要求识别成字，只用来注册「听谁」。"},
    {"n": "输入 2", "title": "唤醒文本", "sub": "已知唤醒词。用来看哪条分离轨更覆盖这几个字。"},
    {"n": "输入 3", "title": "待识别音频", "sub": "命令混音。评估时唯一有标签的字段。"},
    {"n": "输出", "title": "一句中文，或空", "sub": "空表示拒绝执行。隐藏测试集没有正负标记。", "cls": "live"},
]))

add("fig03_hard", 128, """
<div class="fig-title">图 3　难点不在「把字听得更溜」，而在这六件事</div>
""" + cards([
    {"title": "唤醒可能不纯", "body": "用来注册的短音频里也可能混进家里其他人。锚点从一开始就偏。", "foot": "切入点：看谁说出了已知唤醒词"},
    {"title": "命令里人会重叠", "body": "整段声纹会被更响、更近的人拉走。", "foot": "切入点：短窗证据，不要整段平均"},
    {"title": "分开不等于指定人", "body": "双轨分离只给出轨甲、轨乙，并不知道哪条是唤醒人。", "foot": "切入点：注册条件提取，或内容选轨"},
    {"title": "负样本也会说完整命令", "body": "干扰人同样可能说「把空调调到二十三度」。", "foot": "切入点：身份门，而不是文本像不像"},
    {"title": "正样本被拒按整句删光", "body": "目标人说了，系统却输出空，整句参考字全部算删除。", "foot": "约束：不能靠一律沉默刷拒绝率"},
    {"title": "隐藏测试集无正负先验", "body": "不能读标签、目录名、文件名前缀。开发集调参过猛会过拟合。", "foot": "约束：开发集数字不是最终成绩"},
], 3))

add("fig04_tradeoff", 88, """
<div class="fig-title">图 4　字符错误率与正确拒绝率互相拉扯</div>
""" + pipe([
    {"n": "拧松", "title": "什么都识别", "sub": "正样本少被拒，字符错误率可能下降。", "cls": "warn"},
    {"title": "干扰人也被写出", "sub": "负样本非空，正确拒绝率下降。", "cls": "stop"},
    {"n": "拧紧", "title": "稍有怀疑就拒绝", "sub": "负样本更安全，正确拒绝率可能上升。", "cls": "warn"},
    {"title": "真命令也被清空", "sub": "整句按删除计错，字符错误率上升。", "cls": "stop"},
], ["→", "　　", "→"]))

add("fig05_scatter", 118, """
<div class="fig-title">图 5　质量平面：左上更好。只降字符错误率不够</div>
<svg viewBox="0 0 980 300" width="980" height="300">
  <rect x="70" y="18" width="820" height="250" fill="#fafbfd" stroke="#d5dde5"/>
  <rect x="70" y="18" width="210" height="78" fill="#eaf6f1" stroke="none"/>
  <text x="78" y="36" font-size="11" fill="#1F7A6A">又准又敢拒</text>
  <line x1="70" y1="205" x2="890" y2="205" stroke="#d5dde5" stroke-dasharray="3 3"/>
  <line x1="70" y1="110" x2="890" y2="110" stroke="#d5dde5" stroke-dasharray="3 3"/>
  <line x1="286" y1="18" x2="286" y2="268" stroke="#d5dde5" stroke-dasharray="3 3"/>
  <line x1="501" y1="18" x2="501" y2="268" stroke="#d5dde5" stroke-dasharray="3 3"/>
  <line x1="717" y1="18" x2="717" y2="268" stroke="#d5dde5" stroke-dasharray="3 3"/>
  <text x="480" y="294" font-size="12" fill="#5B6775" text-anchor="middle">字符错误率（向左更好）</text>
  <text x="18" y="150" font-size="12" fill="#5B6775" transform="rotate(-90 18 150)">正确拒绝率（向上更好）</text>
  <text x="62" y="22" font-size="10" fill="#5B6775" text-anchor="end">0.96</text>
  <text x="62" y="114" font-size="10" fill="#5B6775" text-anchor="end">0.90</text>
  <text x="62" y="209" font-size="10" fill="#5B6775" text-anchor="end">0.80</text>
  <text x="62" y="268" font-size="10" fill="#5B6775" text-anchor="end">0.74</text>
  <text x="70" y="282" font-size="10" fill="#5B6775">0.12</text>
  <text x="286" y="282" font-size="10" fill="#5B6775" text-anchor="middle">0.22</text>
  <text x="501" y="282" font-size="10" fill="#5B6775" text-anchor="middle">0.32</text>
  <text x="717" y="282" font-size="10" fill="#5B6775" text-anchor="middle">0.42</text>
  <g font-size="11" fill="#1F2A37">
    <circle cx="848" cy="148" r="5" fill="#5B6775"/><text x="856" y="144">V1</text>
    <circle cx="722" cy="146" r="5" fill="#2E5A88"/><text x="730" y="142">V2</text>
    <circle cx="705" cy="94" r="5" fill="#1F7A6A"/><text x="713" y="90">V5 正式</text>
    <circle cx="672" cy="94" r="5" fill="#5C4A8A"/><text x="680" y="108">V27a</text>
    <circle cx="527" cy="84" r="5" fill="#C56A1A"/><text x="535" y="80">裸第三档门</text>
    <circle cx="537" cy="252" r="5" fill="#A33B3B"/><text x="545" y="262">V41g 接到 A</text>
    <circle cx="324" cy="222" r="5" fill="#B45309"/><text x="332" y="218">过宽的第一档门</text>
    <circle cx="279" cy="110" r="5" fill="#1B365D"/><text x="287" y="106">08-29 缓存</text>
    <circle cx="127" cy="48" r="5" fill="#64748B"/><text x="135" y="44">榜单对照（非我方）</text>
  </g>
</svg>
<p class="cap">横轴按 0.12 到 0.46 摆放。V41g 与过宽的门在开发集上字更对，但正确拒绝率掉出可提交区。榜单对照不是本仓库成绩。</p>
""")

add("fig06_stages", 112, """
<div class="fig-title">图 6　从 V1 到现网：五段技术路线（版本号不是成绩排名）</div>
""" + cards([
    {"title": "V1–V5 做出能交付的系统", "body": "SenseVoice 识字，CAM++ 认人，后置硬门提高拒绝率。", "foot": "留下正式安全基线 V5", "cls": ""},
    {"title": "V6–V23 规则、后处理、效率", "body": "路由、槽位、降噪、缓存、批处理、合规盲测。", "foot": "规则解决不了认错人", "cls": "warn"},
    {"title": "V24–V32 换认字器，补身份门", "body": "FireRed 能听字；公开目标人提取多数卡在许可与误放。", "foot": "听写会写字，不会认人", "cls": "teal"},
    {"title": "V33–V39 文字投票与大模型", "body": "多句投票、候选选优。看得到句子，看不到音色。", "foot": "选优有效，不能当拒识器", "cls": "purple"},
    {"title": "V40–现网 选轨、追踪、提交链", "body": "唤醒词锁定人，双轨门控选句。外部强，域差仍在。", "foot": "提交包可迭代，正式回退仍是 V5", "cls": "red"},
], 5))

add("fig07_v1", 86, """
<div class="fig-title">图 7　V1：整段声纹、固定门槛</div>
""" + pipe([
    {"n": "第 1 步", "title": "唤醒音频", "sub": "提一个说话人向量", "chips": [{"t": "CAM++", "cls": "on", "m": "选用"}]},
    {"n": "第 2 步", "title": "命令音频", "sub": "再提一个向量，整段比一次"},
    {"n": "第 3 步", "title": "固定门槛约 0.28", "sub": "低于则拒绝", "cls": "warn"},
    {"n": "第 4 步", "title": "通过才听写", "chips": [{"t": "SenseVoice", "cls": "on", "m": "选用"}]},
]) + '<p class="cap">结果 0.4606 / 0.8966。整段平均太粗糙，369 条正样本被误拒。</p>')

add("fig08_v2", 86, """
<div class="fig-title">图 8　V2：动态灰区与安全回退</div>
""" + pipe([
    {"title": "高分直接接受", "sub": "很像目标人", "cls": "live"},
    {"title": "低分直接拒绝", "sub": "很不像", "cls": "stop"},
    {"title": "中间灰区", "sub": "分数说不清，结合领域分与回退", "cls": "warn"},
    {"title": "保守输出", "sub": "吃不准就走安全策略"},
]) + '<p class="cap">灰区＝分数暧昧、需要附加证据的区间。结果 0.4020 / 0.8987。主伤是误拒，不是完全听不清。</p>')

add("fig09_v3", 82, """
<div class="fig-title">图 9　V3：把命令切成短段再比声纹</div>
""" + pipe([
    {"title": "命令切短窗", "sub": "不要整段平均"},
    {"title": "每段比唤醒", "sub": "看局部像不像"},
    {"title": "汇总均值与峰值", "sub": "低分窗也留下"},
    {"title": "再决定听或拒", "sub": "拒绝率优先点更安全", "cls": "live"},
]) + '<p class="cap">代表点 V3.1：0.4060 / 0.9072。分段提高安全性，也会多拒绝一些正样本。</p>')

add("fig10_v4", 86, """
<div class="fig-title">图 10　V4：用轻量模型组合多种在线特征</div>
""" + pipe([
    {"title": "声纹分", "sub": "推理时能算"},
    {"title": "领域分、文本长度", "sub": "不读参考答案"},
    {"title": "质量与分段证据", "sub": "只用官方输入能算出的量"},
    {"title": "逻辑回归校准", "sub": "学组合，不偷看标签", "cls": "purple"},
]) + '<p class="cap">V4 约 0.3910 / 0.8987。第二套说话人模型只在灰区触发。多特征优于死门槛，人是谁仍靠同一骨干。</p>')

add("fig11_v5", 92, """
<div class="fig-title">图 11　V5：后置硬拦截，成为正式安全基线</div>
""" + pipe([
    {"title": "前面的校准决策", "sub": "先决定听不听"},
    {"title": "听写得到句子", "sub": "文本长度可见"},
    {"title": "硬规则拦截", "sub": "字多且分段声纹弱则清空", "cls": "stop"},
    {"title": "并入文字整理", "sub": "V12–V14 进入冻结口径", "cls": "live"},
]) + '<p class="cap">规则：长度不少于 11 字，且分段声纹均值不高于 0.28，则清空。冻结 3748/9512＝0.3940，441/474＝0.9304。312 条误拒里约 287 条在这条硬门之前已被挡掉。</p>')

add("fig12_rules", 108, """
<div class="fig-title">图 12　V6 / V9 / V11：还在重组已有特征，没有新增「这是谁」</div>
""" + cards([
    {"title": "V6 期望效用路由", "body": "在 V5 已接受样本上再学保留或拒绝，把两类代价写入目标。", "foot": "0.4232 / 0.9262　学会了多拒绝。不上线。", "cls": "red"},
    {"title": "V9 槽位完整度", "body": "检查设备、动作、数值是否像一条完整家居指令，像拼接就清空。", "foot": "0.4015 / 0.9367　像指令不等于是谁说的。", "cls": "warn"},
    {"title": "V11 声学统计融合", "body": "能量、频谱、语速代理与声纹一起送进逻辑回归。", "foot": "0.4090 / 0.9283　低层统计不会自动变成身份。", "cls": "red"},
], 3))

add("fig13_text", 82, """
<div class="fig-title">图 13　V12–V14：不碰身份门的文字整理（并入冻结 V5）</div>
""" + pipe([
    {"title": "V12 格式清理", "sub": "只动已接受文本", "cls": "live"},
    {"title": "V13 数字写法统一", "sub": "阿拉伯数字与中文数字", "cls": "live"},
    {"title": "V14 设备与动作纠正", "sub": "保守、局部", "cls": "live"},
    {"title": "并入 V5 冻结口径", "sub": "正确拒绝率不变", "cls": "live"},
]) + '<p class="cap">字符错误率收到 0.3940，正确拒绝率保持 0.9304。救不回被拒绝的真命令，也挡不住像真指令的干扰人。</p>')

add("fig14_v23", 82, """
<div class="fig-title">图 14　V23：合规盲测，假装看不到类别</div>
""" + pipe([
    {"title": "打乱、混合清单", "sub": "文件夹改成无意义名"},
    {"title": "不读目录类别", "sub": "与隐藏测试集一致", "cls": "live"},
    {"title": "每次听写重置随机", "sub": "输出可复现"},
    {"title": "1838 条对齐检查", "sub": "编号不错位", "cls": "live"},
]) + '<p class="cap">结果 0.3928 / 0.9283，内容错位 0 条。这是合规工程，不是新门槛。</p>')

add("fig15_v25", 88, """
<div class="fig-title">图 15　V25：换听写，以及「个人语音活动检测」</div>
""" + cards([
    {"title": "换听写后端", "body": "并行识别原音频正样本约 0.400。放回 V5 旧门后反而到 0.422。旧门和新文本分布不匹配。", "cls": "warn"},
    {"title": "个人语音活动检测", "body": "本意学「命令里有没有注册的那个人」。1% 误放时召回只有约 0.21。对的注册和错的注册，分数几乎一样。", "foot": "学会了有人在说话，没学会是谁。不上线。", "cls": "red"},
], 2))

add("fig16_v27a", 92, """
<div class="fig-title">图 16　V27a：认字突破，被旧拒识名单锁死</div>
""" + pipe([
    {"title": "全部正样本原音频", "sub": "FireRed 错字 2887，约 0.3035", "cls": "live"},
    {"title": "相对 V5 绝对改善", "sub": "约 9.05 个点"},
    {"title": "只用在已接受的 1052 条", "sub": "312 条误拒仍强制为空", "cls": "stop"},
    {"title": "最终约 0.3789 / 0.9304", "sub": "拒绝率不变，字符错误率只动一截", "cls": "warn"},
]) + '<p class="cap">FireRed＝中文识别引擎。不加身份门时几乎给所有负样本也写字，正确拒绝率会掉到约 0.002，不能单独提交。</p>')

add("fig17_v27fail", 108, """
<div class="fig-title">图 17　V27b 至 V27v：23 条候选四类失败，全部不上线</div>
""" + cards([
    {"title": "认字替换", "body": "V27a 听写变强，旧拒绝名单不动。", "foot": "效率与损益门未过", "cls": "warn"},
    {"title": "盲拆再选轨", "body": "固定双轨再按声纹选。目标人单独说话时错字反而变差。", "foot": "分开不等于更好认", "cls": "red"},
    {"title": "身份统计门", "body": "滑窗、队列归一、隐马尔可夫。人在场能分开，人缺席误放压不到 1%。", "cls": "warn"},
    {"title": "目标人提取", "body": "十余个公开系统。许可、权重、麦克风数、要视频、要正负两条注册，对不上赛题。", "cls": "red"},
], 2))

add("fig18_v28", 92, """
<div class="fig-title">图 18　V28：三种把 FireRed 接进系统的方法</div>
""" + pipe([
    {"n": "对照", "title": "守门", "sub": "V5 接受才用 FireRed，拒绝仍为空"},
    {"n": "救援", "title": "有条件才救", "sub": "身份门通过才救 V5 拒绝", "cls": "warn"},
    {"n": "高收益也最危险", "title": "全部门控", "sub": "不继承 V5 名单，门通过才输出", "cls": "stop"},
    {"title": "外部复杂召回不足", "sub": "约 0.77，低于 0.90 目标", "cls": "stop"},
]) + '<p class="cap">开发集上一个接法新增 22 个误接受，只少 77 个错字。只靠一条声纹聚合分，罩不住复杂目标和极低误放。</p>')

add("fig19_v30", 118, """
<div class="fig-title">图 19　V29–V32：对齐唤醒词、相对选轨、波形变好不等于分变好</div>
""" + cards([
    {"title": "V29 先对齐唤醒词再注册", "body": "避免整段唤醒被别人污染。复杂场景召回约 0.23。对误拒负样本 15/15 都非空。", "foot": "听写不是瓶颈。", "cls": "warn"},
    {"title": "V30 分开后再按音色选轨", "body": "相对选轨可行。全部救援把正确拒绝率打到 0.19。事后看答案选句能到约 0.185，只表示池子上限。", "cls": "red"},
    {"title": "V31 只谨慎救援拒绝分支", "body": "几个联合开发点均未过替换门。研究范围收缩到「救拒绝」。", "cls": "warn"},
    {"title": "V32 干净房间目标人提取", "body": "分离指标提升约 2.6 分贝，缺席误放约 0.11。开发集听写没有净益。", "foot": "波形好不等于两项指标好。", "cls": "red"},
], 2))

add("fig20_vote", 88, """
<div class="fig-title">图 20　V33：多候选文字投票</div>
""" + cards([
    {"title": "最小平均编辑距离", "body": "在多句里选「跟其他句平均差别最小」的一句。全候选约 0.4065 / 0.9304。", "cls": "purple"},
    {"title": "逐字对齐投票", "body": "把多句对齐后每个位置投票。全候选约 0.3955 / 0.9304。核心候选相关时，投票退化成 V5。", "cls": "purple"},
], 2) + '<p class="cap">多个模型常在同一身份错误上一起错。文字只能在已有句子之间折中，补不回缺失的目标人。</p>')

add("fig21_qwen", 92, """
<div class="fig-title">图 21　V35–V37：大模型只看句子、不看声音</div>
""" + pipe([
    {"title": "V35 过严提示", "sub": "只在 V5 门内二选一，语言偏好改坏原句。约 0.4217 / 0.9304", "cls": "stop"},
    {"title": "V36 匿名两候选", "sub": "说明是家居场景，不透露哪句来自谁。约 0.3767 / 0.9304", "cls": "live"},
    {"title": "V37 语义加声学救援", "sub": "像指令且声学较高才救。少 10 个错字、多 4 次误放", "cls": "warn"},
    {"title": "共同上限", "sub": "V5 的 312 条空输出。大模型看不见人是谁", "cls": "stop"},
]) + '<p class="cap">负样本同样会被听成「打开智能灯」。两句都像命令时，模型没有音色可以投靠。</p>')

add("fig22_v40", 86, """
<div class="fig-title">图 22　V40–V41：唤醒选轨与跨窗追踪（设计回到认人）</div>
""" + pipe([
    {"title": "唤醒也先分离", "sub": "避免锚点污染"},
    {"title": "谁说出了唤醒词", "sub": "锁定目标轨", "cls": "live"},
    {"title": "命令短窗双轨", "sub": "逐窗提取音色"},
    {"title": "跨窗跟住目标人", "sub": "重建或判缺席后再听写", "cls": "live"},
]) + '<p class="cap">V41g 外部召回 0.9975、误放 0/1200；接到开发集 0.3164 / 0.7363。外部造的「目标缺席」太干净，家里那种强语义负样本对不上。</p>')

add("fig23_current", 148, """
<div class="fig-title">图 23　现网提交链（隔离包，声学门第三档 0.45）</div>
<div class="hdr"><span>1 官方输入</span><span>2 分离</span><span>3 认人与门控</span><span>4 认字文本池</span><span>5 选句与救援</span></div>
""" + pipe([
    {"title": "三样官方输入", "chips": [
        {"t": "唤醒音频：只用来注册", "cls": "on", "m": "选用"},
        {"t": "唤醒文本：覆盖选轨", "cls": "on", "m": "选用"},
        {"t": "待识别音频：唯一标签", "cls": "on", "m": "选用"},
    ]},
    {"title": "固定双人分离", "chips": [
        {"t": "MossFormer2 每窗两路", "cls": "on", "m": "选用"},
        {"t": "不看唤醒是谁（盲拆）", "m": "结构上限"},
        {"t": "按注册人抽取", "cls": "dim", "m": "还没做成系统"},
    ]},
    {"title": "音色门", "cls": "live", "chips": [
        {"t": "覆盖最高轨做锚点", "cls": "on", "m": "选用"},
        {"t": "CAM++ 与第二套声纹同时跑", "cls": "on", "m": "同时跑"},
        {"t": "第三档门 0.45；灰区可填", "cls": "on", "m": "选用"},
    ]},
    {"title": "多引擎听写", "chips": [
        {"t": "目标轨优先 FireRed", "cls": "on", "m": "选用"},
        {"t": "SenseVoice / 并行识别", "cls": "on", "m": "同时跑"},
        {"t": "垃圾句才用混音 FireRed", "cls": "on", "m": "选用"},
    ]},
    {"title": "选句与回退", "cls": "live", "chips": [
        {"t": "关领域抢句", "cls": "on", "m": "选用"},
        {"t": "灰区填空 + 空拒救援", "cls": "on", "m": "选用"},
        {"t": "失败回退正式 V5", "cls": "on", "m": "必须保留"},
    ]},
]) + """
<div class="bar"><strong>失败必须回退。</strong>单条异常、超时、显存耗尽、模型加载失败：该条改走无开发集词典的正式 V5。整套候选不可用：整批切回仓库正式脚本，禁止半行结果或编号错位。</div>
<p class="cap">第三档门＝声纹相似度 0.45。灰区＝[0.42, 0.45)。缓存回放含双尺度唤醒对照；在线运行时尚未写入。开发集数字不是隐藏测试集成绩。</p>
""")

add("fig24_rescue", 90, """
<div class="fig-title">图 24　08-29 空拒救援：只换注册，命令轨冻结</div>
""" + pipe([
    {"title": "原门控分为空", "sub": "低于 0.36 的硬伤空", "cls": "stop"},
    {"title": "短窗能量重做注册", "sub": "命令轨保持不变", "cls": "live"},
    {"title": "新注册分至少 0.45", "sub": "且领域分至少 0.55"},
    {"title": "挡住危险模板", "sub": "空调温度；「我想听」却无「播放」", "cls": "warn"},
]) + '<p class="cap">填了 10 条正样本空输出，少 68 个错字，误接受仍 44。若不过滤模板，误接受会到 53。</p>')

add("fig25_next", 108, """
<div class="fig-title">图 25　下一步切入点：灰区才触发的指定人提取，失败退回现网</div>
""" + cards([
    {"title": "不要再做的", "body": "全量再换一套盲拆骨干；用开发集标签搜门槛；把大模型当拒识器；无过滤地用混音听写挑战已接受句。", "foot": "这些都已有停止证据。", "cls": "red"},
    {"title": "值得做的切入点", "body": "只在灰区或重叠时，触发许可清楚、单条唤醒注册的目标人提取；失败则退回现网 FireRed。", "foot": "覆盖硬伤空和池顶错句，而不是改 0.45。", "cls": "teal"},
    {"title": "必须守住的底", "body": "正确拒绝率不低于 0.90（误接受不超过 47）；单条失败回退 V5；不改仓库正式默认脚本。", "foot": "开发集过关仍不是隐藏测试集。", "cls": "warn"},
], 3))


def gallery_html() -> str:
    blocks = []
    for name, _h, html in FIGURES:
        # extract body inner from wrapped html
        start = html.find("<body>") + 6
        end = html.find("</body>")
        inner = html[start:end]
        blocks.append(f'<section id="{name}" class="sheet">{inner}</section>')
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>XH-202615 技术路线图（汇报附图）</title>
<style>
{CSS}
body {{ width: auto; max-width: 1020px; margin: 0 auto; padding: 24px 16px 48px; background: #f6f4ef; }}
h1 {{ font-size: 22px; color: var(--navy); margin: 0 0 8px; }}
.meta {{ color: var(--muted); margin-bottom: 18px; font-size: 13px; }}
.sheet {{
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  padding: 8px; margin: 0 0 16px; width: 980px; max-width: 100%;
}}
.sheet .fig-title {{ display: block; }}
footer {{ font-size: 12px; color: var(--muted); margin-top: 12px; }}
</style>
</head>
<body>
<h1>XH-202615 汇报附图</h1>
<p class="meta">2026-08-29 · 单文件、无外链脚本 · 与 XeTeX 汇报 PDF 配套。开发集数字不是隐藏测试集成绩。</p>
{''.join(blocks)}
<footer>第三档门＝声纹相似度 0.45。灰区＝分数暧昧区间。镜像压缩包＝交付镜像归档。失败则换下一方案＝一条路失败就切已登记的下一方案。</footer>
</body>
</html>
"""
