from __future__ import annotations

import hashlib
import html
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
TOTAL_PATH = Path("D:/XH-202615_V43_V56/V43_V56_TOTAL_EVALUATION_CORRECTED_RECEIPT.json")
V56_BATCH1_PATH = Path(
    "D:/XH-202615_V43_V56/successor_v48_v56_r6/efficiency/fresh_test/"
    "V56a_skip_equal_qwen/efficiency_receipt.json"
)
OUTPUT_PATH = ROOT / "docs/v43_v56_technology_results_roadmap.svg"

WIDTH = 6000
HEIGHT = 4000

INK = "#172033"
MUTED = "#5D6878"
GRID = "#DCE2EA"
PANEL = "#FFFFFF"
CANVAS = "#F4F7FA"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
MAGENTA = "#CC79A7"
NAVY = "#1B4965"
GREY = "#7A8493"
LIGHT_BLUE = "#EAF4FA"
LIGHT_TEAL = "#E8F5EF"
LIGHT_ORANGE = "#FFF5DD"
LIGHT_RED = "#FCEEEA"
LIGHT_GREY = "#EFF2F5"
LIGHT_PURPLE = "#F7EDF5"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON object required: {path}")
    return value


class Svg:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, value: str) -> None:
        self.parts.append(value)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "none",
        stroke: str = "none",
        sw: float = 1,
        rx: float = 0,
        opacity: float = 1,
    ) -> None:
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = GRID,
        sw: float = 2,
        dash: str | None = None,
        marker: bool = False,
        opacity: float = 1,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if marker:
            extra += ' marker-end="url(#arrow)"'
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
            f'stroke-width="{sw}" opacity="{opacity}"{extra}/>'
        )

    def path(
        self,
        d: str,
        *,
        stroke: str = GRID,
        sw: float = 2,
        fill: str = "none",
        dash: str | None = None,
        marker: bool = False,
        opacity: float = 1,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if marker:
            extra += ' marker-end="url(#arrow)"'
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}"{extra}/>'
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str,
        stroke: str = "none",
        sw: float = 1,
        opacity: float = 1,
    ) -> None:
        self.add(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" opacity="{opacity}"/>'
        )

    def polygon(
        self,
        points: Iterable[tuple[float, float]],
        *,
        fill: str,
        stroke: str = "none",
        sw: float = 1,
    ) -> None:
        joined = " ".join(f"{x},{y}" for x, y in points)
        self.add(f'<polygon points="{joined}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(
        self,
        x: float,
        y: float,
        value: object,
        *,
        size: float = 24,
        fill: str = INK,
        weight: int | str = 400,
        anchor: str = "start",
        family: str | None = None,
        opacity: float = 1,
        rotate: float | None = None,
        letter_spacing: float | None = None,
    ) -> None:
        family = family or "Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif"
        transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
        spacing = f' letter-spacing="{letter_spacing}"' if letter_spacing is not None else ""
        self.add(
            f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" opacity="{opacity}"'
            f'{transform}{spacing}>{esc(value)}</text>'
        )

    def multiline(
        self,
        x: float,
        y: float,
        lines: Iterable[object],
        *,
        size: float = 22,
        line_height: float | None = None,
        fill: str = INK,
        weight: int | str = 400,
        anchor: str = "start",
    ) -> None:
        line_height = line_height or size * 1.35
        self.add(
            f'<text x="{x}" y="{y}" font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        )
        for index, line in enumerate(lines):
            dy = 0 if index == 0 else line_height
            self.add(f'<tspan x="{x}" dy="{dy}">{esc(line)}</tspan>')
        self.add("</text>")

    def render(self) -> str:
        return "".join(self.parts)


def pill(
    svg: Svg,
    x: float,
    y: float,
    label: str,
    *,
    fill: str,
    color: str,
    width: float | None = None,
    h: float = 38,
    size: float = 19,
) -> float:
    width = width or max(90, 20 + len(label) * size * 0.66)
    svg.rect(x, y, width, h, fill=fill, stroke=color, sw=1.5, rx=h / 2)
    svg.text(x + width / 2, y + h * 0.68, label, size=size, fill=color, weight=700, anchor="middle")
    return width


def arrow(
    svg: Svg,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str | None = None,
    color: str = NAVY,
    dash: str | None = None,
) -> None:
    svg.line(x1, y1, x2, y2, stroke=color, sw=4, dash=dash, marker=True, opacity=0.88)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2 - 12
        svg.rect(mx - 78, my - 21, 156, 32, fill=CANVAS, rx=8)
        svg.text(mx, my + 2, label, size=18, fill=color, weight=700, anchor="middle")


def status_style(label: str) -> tuple[str, str]:
    if label == "HIST✓":
        return LIGHT_ORANGE, "#9A6500"
    if label in {"EXT✓ A×", "近失"}:
        return LIGHT_BLUE, BLUE
    if label == "BLOCK":
        return LIGHT_GREY, GREY
    if label == "TECH×":
        return LIGHT_PURPLE, "#99527F"
    return LIGHT_RED, VERMILION


def tech_node(
    svg: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    version: str,
    title: str,
    tech: list[str],
    result: list[str],
    failure: list[str],
    accent: str,
    header_fill: str,
    status: str,
) -> None:
    status_fill, status_color = status_style(status)
    svg.rect(x, y, w, h, fill=PANEL, stroke=status_color, sw=2.5, rx=20)
    svg.rect(x, y, w, 68, fill=header_fill, rx=20)
    svg.rect(x, y + 46, w, 22, fill=header_fill)
    svg.text(x + 24, y + 45, version, size=34, fill=accent, weight=800)
    svg.text(x + 118, y + 44, title, size=27, fill=INK, weight=700)
    pill(svg, x + w - 132, y + 14, status, fill=status_fill, color=status_color, width=108, h=36, size=17)

    section_y = y + 103
    svg.text(x + 24, section_y, "技术", size=19, fill=accent, weight=800)
    svg.multiline(x + 84, section_y, tech, size=21, line_height=29, fill=INK, weight=500)

    result_y = y + 200
    svg.text(x + 24, result_y, "结果", size=19, fill=TEAL, weight=800)
    svg.multiline(x + 84, result_y, result, size=21, line_height=29, fill=INK, weight=600)

    fail_y = y + 294
    svg.text(x + 24, fail_y, "失败", size=19, fill=VERMILION, weight=800)
    svg.multiline(x + 84, fail_y, failure, size=20, line_height=27, fill=VERMILION, weight=600)


def candidate_gate(candidate: str, item: dict[str, Any] | None) -> str:
    if item is None:
        return "BLOCK"
    if candidate == "V47_history":
        return "HIST✓"
    if candidate.startswith(("V43a_", "V43b_", "V43c_", "V46a_", "V46b_", "V46c_")):
        return "TECH×"
    if str(item.get("external_gate_status")) == "PASS":
        return "EXT✓ A×"
    return "A×"


VERSION_TECH = {
    "V43": "结构化语用",
    "V44": "精确同文投票",
    "V45": "家族去相关投票",
    "V46": "投票 + 语用",
    "V47": "分支组合",
    "V48": "成本效用 Ridge",
    "V49": "低维 GBDT",
    "V50": "目标−干扰音色",
    "V51": "三状态 DP",
    "V52": "多假设 enrollment",
    "V53": "全局多轨追踪",
    "V54": "轨道重建 + ASR",
    "V55": "声学/投票/语用组合",
    "V56": "按需执行",
}

VERSION_FILL = {
    **{f"V{v}": LIGHT_BLUE for v in range(43, 48)},
    **{f"V{v}": LIGHT_ORANGE for v in range(48, 52)},
    **{f"V{v}": LIGHT_TEAL for v in range(52, 57)},
}


def version_of(candidate: str) -> str:
    match = re.match(r"^(V\d+)", candidate)
    if match is None:
        raise ValueError(f"Cannot infer version from candidate: {candidate}")
    return match.group(1)


def short_pct(value: float) -> str:
    return f"{100.0 * value:.2f}"


def draw_table_column(
    svg: Svg,
    x: float,
    y: float,
    w: float,
    versions: list[str],
    candidates: dict[str, dict[str, Any]],
    blocked: dict[str, Any],
) -> float:
    cols = {
        "name": x + 10,
        "cer": x + w - 430,
        "rr": x + w - 338,
        "q": x + w - 246,
        "fa": x + w - 158,
        "gate": x + w - 84,
    }
    svg.rect(x, y, w, 42, fill=NAVY, rx=8)
    svg.text(cols["name"], y + 29, "候选", size=19, fill="#FFFFFF", weight=700)
    for key, label in (("cer", "CER"), ("rr", "RR"), ("q", "Q"), ("fa", "FA"), ("gate", "门")):
        svg.text(cols[key], y + 29, label, size=18, fill="#FFFFFF", weight=700, anchor="middle")
    cursor = y + 48
    row_index = 0
    for version in versions:
        svg.rect(x, cursor, w, 36, fill=VERSION_FILL[version], rx=6)
        svg.text(x + 10, cursor + 26, version, size=21, fill=INK, weight=800)
        svg.text(x + 72, cursor + 25, VERSION_TECH[version], size=18, fill=MUTED, weight=600)
        cursor += 40
        names = [name for name in candidates if version_of(name) == version]
        names += [name for name in blocked if version_of(name) == version]
        for candidate in names:
            item = candidates.get(candidate)
            gate = candidate_gate(candidate, item)
            if candidate == "V47_history":
                fill = LIGHT_ORANGE
            elif candidate == "V52b_best_wake_track":
                fill = LIGHT_BLUE
            elif item is None:
                fill = LIGHT_GREY
            else:
                fill = "#FFFFFF" if row_index % 2 == 0 else "#F8FAFC"
            svg.rect(x, cursor, w, 40, fill=fill)
            svg.line(x, cursor + 40, x + w, cursor + 40, stroke=GRID, sw=1)
            name_size = 17 if len(candidate) > 32 else 18
            svg.text(cols["name"], cursor + 27, candidate, size=name_size, fill=INK, weight=600)
            if item is None:
                for key in ("cer", "rr", "q", "fa"):
                    svg.text(cols[key], cursor + 27, "—", size=18, fill=GREY, anchor="middle")
            else:
                metric = item["metrics"]
                svg.text(cols["cer"], cursor + 27, short_pct(float(metric["cer"])), size=18, fill=INK, anchor="middle")
                svg.text(cols["rr"], cursor + 27, short_pct(float(metric["rr"])), size=18, fill=INK, anchor="middle")
                svg.text(cols["q"], cursor + 27, short_pct(float(metric["equal_weight_quality"])), size=18, fill=INK, weight=700, anchor="middle")
                svg.text(cols["fa"], cursor + 27, metric["negative_false_accepts"], size=18, fill=INK, anchor="middle")
            gate_fill, gate_color = status_style(gate)
            pill(svg, cols["gate"] - 55, cursor + 7, gate, fill=gate_fill, color=gate_color, width=110, h=27, size=14)
            cursor += 40
            row_index += 1
    return cursor


def scatter_shape(svg: Svg, x: float, y: float, kind: str, color: str, size: float = 9) -> None:
    if kind == "diamond":
        svg.polygon([(x, y - size), (x + size, y), (x, y + size), (x - size, y)], fill=color, stroke="#FFFFFF", sw=2)
    elif kind == "square":
        svg.rect(x - size, y - size, 2 * size, 2 * size, fill=color, stroke="#FFFFFF", sw=2, rx=2)
    elif kind == "x":
        svg.line(x - size, y - size, x + size, y + size, stroke=color, sw=4)
        svg.line(x - size, y + size, x + size, y - size, stroke=color, sw=4)
    elif kind == "star":
        points: list[tuple[float, float]] = []
        for index in range(10):
            radius = size if index % 2 == 0 else size * 0.45
            angle = -math.pi / 2 + index * math.pi / 5
            points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
        svg.polygon(points, fill=color, stroke="#FFFFFF", sw=2)
    else:
        svg.circle(x, y, size, fill=color, stroke="#FFFFFF", sw=1.5)


def draw_scatter(svg: Svg, total: dict[str, Any], x: float, y: float, w: float, h: float) -> None:
    svg.rect(x, y, w, h, fill=PANEL, stroke=GRID, sw=2, rx=20)
    svg.text(x + 34, y + 54, "CER–RR 全候选分布：真正瓶颈是身份门与过拒之间的摆动", size=30, fill=INK, weight=800)
    svg.text(x + 34, y + 90, "坐标均为 0–100% 全范围；浅绿色框为建议 A 门（CER≤36.40%，RR≥92%）。", size=20, fill=MUTED)

    px = x + 145
    py = y + 168
    pw = w - 220
    ph = h - 300

    def sx(cer: float) -> float:
        return px + cer * pw

    def sy(rr: float) -> float:
        return py + (1.0 - rr) * ph

    svg.rect(sx(0), sy(1.0), sx(0.3640285955) - sx(0), sy(0.92) - sy(1.0), fill=LIGHT_TEAL, opacity=0.9)
    for tick in range(0, 11, 2):
        value = tick / 10
        xx, yy = sx(value), sy(value)
        svg.line(xx, py, xx, py + ph, stroke=GRID, sw=1)
        svg.line(px, yy, px + pw, yy, stroke=GRID, sw=1)
        svg.text(xx, py + ph + 32, f"{tick * 10}", size=17, fill=MUTED, anchor="middle")
        svg.text(px - 24, yy + 7, f"{tick * 10}", size=17, fill=MUTED, anchor="end")
    svg.line(px, py + ph, px + pw, py + ph, stroke=INK, sw=2)
    svg.line(px, py, px, py + ph, stroke=INK, sw=2)
    svg.text(px + pw / 2, py + ph + 72, "CER (%)  ← 越低越好", size=22, fill=INK, weight=700, anchor="middle")
    svg.text(px - 92, py + ph / 2, "RR (%)  越高越好 →", size=22, fill=INK, weight=700, anchor="middle", rotate=-90)

    gate_x = sx(0.3640285954583684)
    gate_y = sy(0.92)
    svg.line(gate_x, py, gate_x, py + ph, stroke=TEAL, sw=2, dash="10 8")
    svg.line(px, gate_y, px + pw, gate_y, stroke=TEAL, sw=2, dash="10 8")

    baseline_q = float(total["v5"]["equal_weight_quality"])
    q_points: list[tuple[float, float]] = []
    for cer in [i / 100 for i in range(101)]:
        rr = 2 * baseline_q - 1 + cer
        if 0 <= rr <= 1:
            q_points.append((sx(cer), sy(rr)))
    if q_points:
        d = "M " + " L ".join(f"{xx:.2f},{yy:.2f}" for xx, yy in q_points)
        svg.path(d, stroke=ORANGE, sw=2, dash="8 7", opacity=0.9)
        svg.text(sx(0.64), sy(0.98), "高于虚线才超过 V5 等权质量", size=17, fill="#9A6500", weight=700)

    pareto = set(total["pareto_front_including_v5"])
    all_points: dict[str, tuple[float, float]] = {}
    for candidate, item in total["candidates"].items():
        metric = item["metrics"]
        cx, cy = sx(float(metric["cer"])), sy(float(metric["rr"]))
        all_points[candidate] = (cx, cy)
        if candidate.startswith("V56"):
            scatter_shape(svg, cx, cy, "x", VERMILION, 8)
        elif candidate in pareto:
            scatter_shape(svg, cx, cy, "diamond", TEAL, 8)
        else:
            scatter_shape(svg, cx, cy, "circle", "#AAB2BD", 6)

    v5x, v5y = sx(float(total["v5"]["cer"])), sy(float(total["v5"]["rr"]))
    scatter_shape(svg, v5x, v5y, "diamond", NAVY, 14)
    hx, hy = all_points["V47_history"]
    scatter_shape(svg, hx, hy, "star", ORANGE, 17)
    nx, ny = all_points["V52b_best_wake_track"]
    scatter_shape(svg, nx, ny, "square", BLUE, 12)

    labels = {
        "V5": (v5x, v5y, 18, 34, NAVY),
        "V47_history": (hx, hy, -12, -20, "#9A6500"),
        "V52b": (nx, ny, 16, -12, BLUE),
        "V49b/c": (all_points["V49c_add_text_features"][0], all_points["V49c_add_text_features"][1], 12, 26, TEAL),
        "V50c/V51c": (all_points["V50c_margin_plus_V49"][0], all_points["V50c_margin_plus_V49"][1], 12, -18, TEAL),
        "V54d": (all_points["V54d_raw_vs_top1_vs_top2_selector"][0], all_points["V54d_raw_vs_top1_vs_top2_selector"][1], 12, -10, TEAL),
        "V55c": (all_points["V55c_acoustic_plus_vote_plus_pragmatics"][0], all_points["V55c_acoustic_plus_vote_plus_pragmatics"][1], -78, 28, TEAL),
        "V56": (all_points["V56d_conflict_only_expensive_path"][0], all_points["V56d_conflict_only_expensive_path"][1], -70, -18, VERMILION),
    }
    for label, (cx, cy, dx, dy, color) in labels.items():
        svg.text(cx + dx, cy + dy, label, size=18, fill=color, weight=800)

    legend_y = y + h - 68
    scatter_shape(svg, x + 40, legend_y, "diamond", NAVY, 10)
    svg.text(x + 58, legend_y + 7, "正式 V5", size=18, fill=MUTED)
    scatter_shape(svg, x + 190, legend_y, "star", ORANGE, 11)
    svg.text(x + 210, legend_y + 7, "历史诊断 PASS", size=18, fill=MUTED)
    scatter_shape(svg, x + 415, legend_y, "diamond", TEAL, 8)
    svg.text(x + 432, legend_y + 7, "Pareto 点", size=18, fill=MUTED)
    scatter_shape(svg, x + 565, legend_y, "square", BLUE, 8)
    svg.text(x + 582, legend_y + 7, "clean 近失 V52b", size=18, fill=MUTED)
    scatter_shape(svg, x + 790, legend_y, "x", VERMILION, 7)
    svg.text(x + 810, legend_y + 7, "V56 NO-GO", size=18, fill=MUTED)
    svg.text(x + w - 36, legend_y + 7, "Q=0.5×(1−CER)+0.5×RR；FA=负样本误接受数", size=17, fill=MUTED, anchor="end")


def failure_card(
    svg: Svg,
    x: float,
    y: float,
    w: float,
    number: int,
    title: str,
    lines: list[str],
    color: str,
    fill: str,
) -> None:
    svg.rect(x, y, w, 142, fill=fill, stroke=color, sw=1.8, rx=16)
    svg.circle(x + 42, y + 43, 25, fill=color)
    svg.text(x + 42, y + 51, number, size=21, fill="#FFFFFF", weight=800, anchor="middle")
    svg.text(x + 82, y + 43, title, size=25, fill=color, weight=800)
    svg.multiline(x + 82, y + 78, lines, size=19, line_height=26, fill=INK, weight=500)


def build() -> str:
    total = read_json(TOTAL_PATH)
    batch1 = read_json(V56_BATCH1_PATH)
    if len(total.get("candidates", {})) != 47 or len(total.get("blocked_candidates", {})) != 3:
        raise RuntimeError("corrected campaign accounting must be 47 evaluated + 3 blocked")
    v5 = total["v5"]
    if int(v5["error_characters"]) != 3748 or int(v5["negative_false_accepts"]) != 33:
        raise RuntimeError("formal V5 invariant failed; refusing to draw stale results")
    candidates: dict[str, dict[str, Any]] = total["candidates"]
    blocked: dict[str, Any] = total["blocked_candidates"]

    svg = Svg()
    svg.add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">'
    )
    svg.add(
        "<title id=\"title\">XH-202615 V43–V56 技术演进、全部结果与失败原因</title>"
        "<desc id=\"desc\">47 个已评估候选和 3 个阻断候选的技术路线、CER、RR、质量分、演进依赖和失败机制。</desc>"
    )
    svg.add(
        "<defs>"
        '<marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto" markerUnits="strokeWidth">'
        f'<path d="M0,0 L12,6 L0,12 z" fill="{NAVY}"/></marker>'
        "</defs>"
    )
    svg.rect(0, 0, WIDTH, HEIGHT, fill=CANVAS)

    # Header
    svg.rect(0, 0, WIDTH, 295, fill=NAVY)
    svg.text(80, 90, "XH-202615 · V43–V56 技术演进与失败诊断", size=58, fill="#FFFFFF", weight=800)
    svg.text(
        82,
        145,
        "核心结论：每条路线最终都卡在 CER–RR 权衡、数据血缘或后端完整性；唯一 A PASS 是不可提交的 V47_history。",
        size=28,
        fill="#D9EDF6",
        weight=600,
    )
    badges = [
        ("47", "真实 CER/RR 候选", SKY),
        ("3", "V53 明确阻断", GREY),
        ("1×", "Dataset A 标签连接", TEAL),
        ("0", "clean 提交候选", VERMILION),
    ]
    bx = 80
    for value, label, color in badges:
        svg.rect(bx, 184, 325, 72, fill="#FFFFFF", stroke=color, sw=2, rx=14)
        svg.text(bx + 22, 232, value, size=34, fill=color, weight=900)
        svg.text(bx + 92, 228, label, size=20, fill=INK, weight=700)
        bx += 348
    svg.rect(4750, 184, 1165, 72, fill="#FFFFFF", stroke=ORANGE, sw=2, rx=14)
    svg.text(4780, 214, "正式 V5", size=18, fill="#9A6500", weight=800)
    svg.text(
        4780,
        244,
        f"CER {100*float(v5['cer']):.2f}%  ·  RR {100*float(v5['rr']):.2f}%  ·  Q {100*float(v5['equal_weight_quality']):.2f}%",
        size=23,
        fill=INK,
        weight=800,
    )

    # Main panels
    svg.rect(80, 320, 3500, 2120, fill=PANEL, stroke=GRID, sw=2, rx=22)
    svg.text(120, 378, "A. 三条技术发展链：文字判断 → 决策路由 → 声学追踪与效率", size=32, fill=INK, weight=800)
    svg.text(120, 415, "节点内结果均为修正后的 Dataset A；格式为 CER / RR / 等权质量 Q。", size=20, fill=MUTED)

    lane1_y, lane2_y, lane3_y = 515, 1080, 1650
    svg.text(120, lane1_y - 24, "① 文本、投票与语用", size=23, fill=BLUE, weight=800)
    svg.text(120, lane2_y - 24, "② 成本敏感路由与身份特征", size=23, fill="#A86F00", weight=800)
    svg.text(120, lane3_y - 24, "③ enrollment、多轨、重建、组合与按需执行", size=23, fill=TEAL, weight=800)

    lane1_x = [150, 830, 1510, 2190, 2870]
    lane1_nodes = [
        ("V43", "结构化语用", ["Qwen 固定 JSON：speech_act / obligation", "禁止改写，只做 keep / reject"], ["原版 Q=72.41% 其实是 KeyError 回退", "修复 r1 最佳 Q=66.55%"], ["r1 过拒：CER=64.57%", "旧 V43/V46 共 2571 条 KeyError 异常"], "TECH×"),
        ("V44", "精确同文投票", ["10 路归一化后完全同文聚类", "空文本竞争 / 不竞争两种规则"], ["最佳 V44b：33.55 / 6.75 / 36.60", "空文本竞争仍误接受 442 条"], ["投票没有目标说话人判断", "RR 直接崩塌"], "A×"),
        ("V45", "家族去相关投票", ["共享 ASR / 分离器只算一个家族意见", "等权或 external-frozen 权重"], ["最佳 V45a：30.57 / 0.21 / 34.82", "负样本误接受 473 / 474"], ["去相关减少重复证词", "但仍无法回答“谁在说”"], "A×"),
        ("V46", "投票 + 语用", ["V45 代表文本 → V43 keep/reject", "集中家族票 fastpath"], ["修复 r1 最佳：60.10 / 76.16 / 58.03", "仍有 113 条负样本误接受"], ["语用不能修复身份归属", "fastpath 更导致 366 条误接受"], "A×"),
        ("V47", "分支组合", ["accepted / rejected 两支逐条合并", "history 与 clean 血缘分开"], ["history：34.52 / 93.04 / 79.26（PASS）", "clean：40.94 / 90.51 / 74.78"], ["唯一 PASS 带历史 / A 派生血缘", "clean 反而不及正式 V5"], "HIST✓"),
    ]
    for x0, node in zip(lane1_x, lane1_nodes, strict=True):
        version, title, tech, result, failure, status = node
        tech_node(svg, x0, lane1_y, 610, 390, version=version, title=title, tech=tech, result=result, failure=failure, accent=BLUE, header_fill=LIGHT_BLUE, status=status)
    arrow(svg, lane1_x[1] + 610, lane1_y + 195, lane1_x[2], lane1_y + 195)
    arrow(svg, lane1_x[2] + 610, lane1_y + 195, lane1_x[3], lane1_y + 195)
    arrow(svg, lane1_x[3] + 610, lane1_y + 195, lane1_x[4], lane1_y + 195)
    svg.path(
        f"M {lane1_x[0]+305},{lane1_y+390} C {lane1_x[0]+305},{lane1_y+450} {lane1_x[3]+305},{lane1_y+450} {lane1_x[3]+305},{lane1_y+390}",
        stroke=BLUE,
        sw=3,
        dash="9 7",
        marker=True,
    )
    svg.text(1525, lane1_y + 446, "V43 语用字段进入 V46", size=18, fill=BLUE, weight=700, anchor="middle")

    lane2_x = [300, 1085, 1870, 2655]
    lane2_nodes = [
        ("V48", "成本敏感效用", ["Ridge / 规则效用；动作 A0–A4", "固定代价 20.07 / 40.14 / 80.28"], ["最佳 CER-priority：56.79 / 93.04 / 68.12", "external 可运行，A 上大量误拒"], ["低维线性模型过度清空", "CER 比 V5 高 17.39 pp"], "EXT✓ A×"),
        ("V49", "低维强正则 GBDT", ["声学统计 + 同文/家族票 + 文本统计", "HistGradientBoosting，外部 dev 冻结"], ["V49c：24.00 / 79.11 / 77.56", "99 条负样本误接受"], ["CER 大降，但 RR 代价过大", "每次误接受没有换回安全收益"], "EXT✓ A×"),
        ("V50", "目标−干扰音色", ["target similarity − β×interferer similarity", "top-k、连续命中、双骨干 margin"], ["V50c：26.52 / 84.18 / 78.83", "external PASS；A 仍误接受 75 条"], ["外部身份 margin 未稳健迁移到 A", "身份门在 A 上偏松"], "EXT✓ A×"),
        ("V51", "三状态动态规划", ["OFF / TARGET_TRACK_0 / TARGET_TRACK_1", "路径 margin、切换、连续命中"], ["V51c：26.64 / 83.54 / 78.45", "external PASS；A 误接受 78 条"], ["时间连续性不是身份真实性", "DP 放大了稳定干扰轨"], "EXT✓ A×"),
    ]
    for x0, node in zip(lane2_x, lane2_nodes, strict=True):
        version, title, tech, result, failure, status = node
        tech_node(svg, x0, lane2_y, 650, 390, version=version, title=title, tech=tech, result=result, failure=failure, accent="#A86F00", header_fill=LIGHT_ORANGE, status=status)
    for left, right in zip(lane2_x, lane2_x[1:]):
        arrow(svg, left + 650, lane2_y + 195, right, lane2_y + 195)

    lane3_x = [150, 830, 1510, 2190, 2870]
    lane3_nodes = [
        ("V52", "多假设 enrollment", ["whole / best-track / top-2 target bank", "目标 + 干扰原型并存"], ["V52b：38.07 / 94.09 / 78.01", "external PASS；28 条误接受"], ["最接近 clean 的方案", "CER 改善仅 1.34 pp，低于 3 pp 门"], "近失"),
        ("V53", "全局多轨追踪", ["OFF / UNKNOWN / TARGET_TRACK_j", "双轨全局聚类与置换不变"], ["V53a：27.28 / 24.26 / 48.49", "A 误接受 359 条"], ["b/c/d 因无 K=3、递归残差、", "原生三说话人后端而阻断"], "BLOCK"),
        ("V54", "目标轨重建 + ASR", ["全局路径 overlap-add / crossfade", "raw、top-1、top-2 多 ASR"], ["V54b：27.28 / 24.26 / 48.49", "V54d CER=17.63%，但 RR=0"], ["转写更准不等于说话人正确", "selector 对 474 个负样本全误放"], "A×"),
        ("V55", "声学/投票/语用组合", ["声学 gate → 多 ASR → 家族票", "→ 语用 → 冲突时 Qwen ID"], ["最佳 V55b：89.34 / 99.58 / 55.12", "仅 2 个误接受，但正样本被大量清空"], ["组合门串联后过拒累积", "CER 接近整句删除上限"], "A×"),
        ("V56", "按需执行与效率", ["跳 Qwen / track ASR / 分离", "仅冲突触发昂贵路径"], ["最佳 V56d：89.23 / 99.58 / 55.17", "V56a batch=1：4.98 h / 3600 条"], ["external recall=78.17% 未过门", "质量失败，效率优化无提交意义"], "A×"),
    ]
    for x0, node in zip(lane3_x, lane3_nodes, strict=True):
        version, title, tech, result, failure, status = node
        tech_node(svg, x0, lane3_y, 610, 390, version=version, title=title, tech=tech, result=result, failure=failure, accent=TEAL, header_fill=LIGHT_TEAL, status=status)
    for left, right in zip(lane3_x, lane3_x[1:]):
        arrow(svg, left + 610, lane3_y + 195, right, lane3_y + 195)

    # Cross-family inputs to V55.
    svg.path(
        f"M {lane1_x[3]+305},{lane1_y+390} C {lane1_x[3]+305},{lane1_y+720} {lane3_x[3]+305},{lane3_y-250} {lane3_x[3]+305},{lane3_y}",
        stroke=MAGENTA,
        sw=3,
        dash="10 8",
        marker=True,
        opacity=0.9,
    )
    svg.text(2520, 1515, "V43/V45/V46 的语用与家族票", size=17, fill="#99527F", weight=700, anchor="middle")
    svg.path(
        f"M {lane2_x[3]+325},{lane2_y+390} C {lane2_x[3]+325},{lane2_y+500} {lane3_x[3]+470},{lane3_y-90} {lane3_x[3]+470},{lane3_y}",
        stroke="#A86F00",
        sw=3,
        dash="10 8",
        marker=True,
    )
    svg.text(3200, 1580, "V49–V51 路由/路径特征", size=17, fill="#A86F00", weight=700, anchor="middle")
    svg.text(120, 2385, "实线＝主版本继承；虚线＝跨路线特征输入。V55 是前述模块的总汇，V56 只改变执行触发，不应改变质量逻辑。", size=19, fill=MUTED)

    # Full result table.
    svg.rect(3620, 320, 2300, 2120, fill=PANEL, stroke=GRID, sw=2, rx=22)
    svg.text(3660, 378, "B. 全部候选结果矩阵", size=32, fill=INK, weight=800)
    svg.text(3660, 415, "CER / RR / Q / FA 均来自修正总 receipt；数值为百分比，FA 为 474 个负样本中的误接受数。", size=19, fill=MUTED)
    svg.rect(3660, 438, 2220, 58, fill="#F1F5F9", stroke=GRID, sw=1.5, rx=12)
    svg.text(3680, 475, "V5", size=23, fill=NAVY, weight=900)
    svg.text(3750, 475, f"CER {100*float(v5['cer']):.2f}   RR {100*float(v5['rr']):.2f}   Q {100*float(v5['equal_weight_quality']):.2f}   FA 33", size=21, fill=INK, weight=700)
    svg.text(5848, 475, "正式默认", size=19, fill=NAVY, weight=800, anchor="end")
    col_w = 1082
    left_end = draw_table_column(svg, 3660, 520, col_w, ["V43", "V44", "V45", "V46", "V47", "V48", "V49"], candidates, blocked)
    right_end = draw_table_column(svg, 4798, 520, col_w, ["V50", "V51", "V52", "V53", "V54", "V55", "V56"], candidates, blocked)
    legend_y = max(left_end, right_end) + 22
    legend_items = [("HIST✓", "历史诊断通过，不能 clean 提交"), ("EXT✓ A×", "外部门过、A 门失败"), ("TECH×", "技术异常回退诊断"), ("BLOCK", "未伪造指标")]
    lx = 3668
    for label, explanation in legend_items:
        fill, color = status_style(label)
        width = pill(svg, lx, legend_y, label, fill=fill, color=color, width=112, h=30, size=15)
        svg.text(lx + width + 8, legend_y + 22, explanation, size=16, fill=MUTED)
        lx += 530

    # Scatter and diagnosis.
    draw_scatter(svg, total, 80, 2470, 2480, 1440)
    svg.rect(2600, 2470, 3320, 1440, fill=PANEL, stroke=GRID, sw=2, rx=20)
    svg.text(2640, 2528, "C. 为什么不行：五种可复用的失败机制", size=32, fill=INK, weight=800)
    svg.text(2640, 2565, "不是“某一版没调好”，而是连续暴露出五类结构性边界。", size=20, fill=MUTED)
    card_x, card_w = 2640, 2050
    failure_card(svg, card_x, 2600, card_w, 1, "身份门缺失 → RR 崩塌", ["V44/V45 只有文本共识；V54 只有更强 ASR。", "结果：442–474 个负样本误接受，CER 再低也不能提交。"], VERMILION, LIGHT_RED)
    failure_card(svg, card_x, 2754, card_w, 2, "门控串联过严 → CER 崩塌", ["V43r1、V55、V56 把不确定性转成空输出。", "RR≈100%，但 CER≈89–95%，正样本近似整句删除。"], MAGENTA, LIGHT_PURPLE)
    failure_card(svg, card_x, 2908, card_w, 3, "成本模型偏松 → CER 好、RR 不够", ["V49b/c、V50c、V51c 将 CER 压到 24–27%。", "代价是 75–107 个误接受；没有满足 40.14 字符安全交换线。"], ORANGE, LIGHT_ORANGE)
    failure_card(svg, card_x, 3062, card_w, 4, "最好分数没有 clean 血缘", ["V47_history 是唯一 A PASS：Q=79.26%，比 V5 高 2.44 pp。", "但包含历史/A 派生分支，只能作上限诊断，不能宣称 B-clean。"], "#805A00", LIGHT_ORANGE)
    failure_card(svg, card_x, 3216, card_w, 5, "多说话人后端不完整", ["V53b/c/d 分别缺 K=3、冻结递归残差、原生三说话人后端。", "按协议写 BLOCK/UNRUN，不用半成品缓存伪造 CER/RR。"], GREY, LIGHT_GREY)

    # Final verdict box.
    verdict_x, verdict_y, verdict_w = 4730, 2600, 1150
    svg.rect(verdict_x, verdict_y, verdict_w, 770, fill="#F8FAFC", stroke=NAVY, sw=2.5, rx=20)
    svg.text(verdict_x + 32, verdict_y + 54, "最终判断", size=30, fill=NAVY, weight=900)
    svg.rect(verdict_x + 32, verdict_y + 82, verdict_w - 64, 112, fill=LIGHT_RED, stroke=VERMILION, sw=2, rx=14)
    svg.text(verdict_x + 58, verdict_y + 124, "没有 clean 提交候选", size=28, fill=VERMILION, weight=900)
    svg.text(verdict_x + 58, verdict_y + 163, "正式默认继续 V5", size=22, fill=INK, weight=800)

    svg.text(verdict_x + 32, verdict_y + 242, "最接近 clean：V52b", size=23, fill=BLUE, weight=800)
    svg.multiline(verdict_x + 32, verdict_y + 278, ["CER 38.07% / RR 94.09%", "Q 78.01%，但 CER 改善仅 1.34 pp", "未达到 ≥3 pp + 完整统计门"], size=19, line_height=28, fill=INK, weight=500)

    runtime = batch1["runtime"]
    svg.text(verdict_x + 32, verdict_y + 402, "V56a 真实 batch=1", size=23, fill=TEAL, weight=800)
    svg.multiline(
        verdict_x + 32,
        verdict_y + 438,
        [
            f"3600 条：{float(runtime['end_to_end_seconds'])/3600:.2f} h",
            f"P50 {float(runtime['row_latency_ms_p50'])/1000:.2f}s / P95 {float(runtime['row_latency_ms_p95'])/1000:.2f}s",
            f"VRAM reserved {float(runtime['peak_vram_reserved_mb'])/1024:.2f} GiB",
            "但 external target recall=78.17%",
            "质量 NO-GO，故不再为其余 V56 长跑",
        ],
        size=19,
        line_height=28,
        fill=INK,
        weight=500,
    )
    svg.rect(verdict_x + 32, verdict_y + 625, verdict_w - 64, 112, fill=LIGHT_TEAL, stroke=TEAL, sw=1.8, rx=14)
    svg.text(verdict_x + 54, verdict_y + 665, "下一步应做什么？", size=22, fill=TEAL, weight=900)
    svg.multiline(verdict_x + 54, verdict_y + 699, ["不要继续 A 阈值搜索；回到 external speaker-disjoint", "数据，提升身份 recall/FPR，再开新的预注册版本。"], size=18, line_height=25, fill=INK, weight=600)

    # Evidence footer.
    svg.rect(2640, 3388, 3240, 470, fill="#F8FAFC", stroke=GRID, sw=1.5, rx=16)
    svg.text(2670, 3430, "证据边界与读图说明", size=24, fill=INK, weight=800)
    notes = [
        "• 指标源：V43_V56_TOTAL_EVALUATION_CORRECTED_RECEIPT.json；47 个候选预测字节均未在修正评估中改变。",
        "• 原总表因误用 competition-clean V5 文本作正式基线、且二次执行文本守卫，已由独立 invalidation receipt 作废。",
        "• 正式 V5：3748/9512 CER 字符错误，33/474 负样本误接受；Dataset A 标签只连接 1 次。",
        "• cluster 文件 97.97% 为单例，因此图中统计证据称 cluster-assignment bootstrap，不称真实 speaker bootstrap。",
        "• Pareto 只表示 CER/RR 不被同时支配，不代表 clean、显著或可提交；V47_history 的 PASS 也不代表 B 泛化。",
        "• 受保护文件 infer.py、run_final.ps1、speaker_aware_v5_post_block.yaml 未修改；正式默认仍为 v5_post_block。",
    ]
    svg.multiline(2670, 3470, notes, size=18, line_height=44, fill=MUTED, weight=500)

    svg.text(
        5880,
        3885,
        f"Corrected receipt SHA256 {sha256(TOTAL_PATH)[:16]}…  ·  generated from immutable receipts",
        size=16,
        fill=GREY,
        anchor="end",
    )
    svg.add("</svg>")
    return svg.render()


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    value = build()
    OUTPUT_PATH.write_text(value, encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "status": "SVG_WRITTEN",
                "path": str(OUTPUT_PATH),
                "bytes": OUTPUT_PATH.stat().st_size,
                "sha256": sha256(OUTPUT_PATH),
                "source_total_sha256": sha256(TOTAL_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
