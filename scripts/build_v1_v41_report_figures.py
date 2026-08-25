from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf"
OUT.mkdir(parents=True, exist_ok=True)

FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size=size)


COLORS = {
    "ink": "#223044",
    "muted": "#627083",
    "grid": "#DCE3EA",
    "paper": "#FFFFFF",
    "blue": "#2563EB",
    "teal": "#0F9D8A",
    "orange": "#EA8C2D",
    "red": "#D4534C",
    "purple": "#7B52AB",
    "green_bg": "#E9F7EF",
    "blue_bg": "#EAF2FF",
    "orange_bg": "#FFF3E4",
    "red_bg": "#FDECEC",
    "purple_bg": "#F1ECFA",
}


def rounded(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], radius: int, fill: str, outline: str | None = None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def multiline_center(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, fnt: ImageFont.FreeTypeFont, fill: str, spacing: int = 8) -> None:
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=fnt, spacing=spacing, align="center")
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    draw.multiline_text(((left + right - width) / 2, (top + bottom - height) / 2), text, font=fnt, fill=fill, spacing=spacing, align="center")


def draw_roadmap() -> Path:
    img = Image.new("RGB", (2600, 1320), COLORS["paper"])
    d = ImageDraw.Draw(img)
    d.text((120, 70), "XH-202615：V1 到 V41 的五段迭代主线", font=font(58, True), fill=COLORS["ink"])
    d.text((122, 150), "版本号不是成绩排名，而是一连串问题定位实验", font=font(30), fill=COLORS["muted"])

    stages = [
        ("V1-V5", "先做出能交付的系统", "SenseVoice 识字\nCAM++ 认人\n硬门提高 RR", "留下 V5 安全基线", COLORS["blue_bg"], COLORS["blue"]),
        ("V6-V23", "规则、后处理与效率", "路由、槽位、降噪\n缓存、批处理、合规", "规则没有解决错说话人", COLORS["orange_bg"], COLORS["orange"]),
        ("V24-V32", "换强 ASR，补身份门", "FireRed 降 CER\nPresence / TSE / 分离", "ASR 会听字，但不会认人", COLORS["green_bg"], COLORS["teal"]),
        ("V33-V39", "文本投票与 Qwen", "MBR / ROVER\nQwen 候选选优", "文本能选优，不能判音色", COLORS["purple_bg"], COLORS["purple"]),
        ("V40-V41", "回到音色锚定与追踪", "唤醒词选轨\n双骨干、多窗口追踪", "外部信号强，A 上域差仍大", COLORS["red_bg"], COLORS["red"]),
    ]
    x0, gap, w, h, y = 115, 35, 445, 650, 280
    for i, (ver, title, body, conclusion, bg, accent) in enumerate(stages):
        x = x0 + i * (w + gap)
        rounded(d, (x, y, x + w, y + h), 34, bg, accent, 4)
        rounded(d, (x + 28, y + 28, x + 166, y + 92), 24, accent)
        multiline_center(d, (x + 28, y + 28, x + 166, y + 92), ver, font(28, True), "#FFFFFF")
        multiline_center(d, (x + 34, y + 120, x + w - 34, y + 220), title, font(34, True), COLORS["ink"])
        d.line((x + 54, y + 246, x + w - 54, y + 246), fill=accent, width=3)
        multiline_center(d, (x + 42, y + 270, x + w - 42, y + 455), body, font(30), COLORS["ink"], spacing=14)
        rounded(d, (x + 32, y + h - 150, x + w - 32, y + h - 42), 22, "#FFFFFF")
        multiline_center(d, (x + 52, y + h - 142, x + w - 52, y + h - 50), conclusion, font(25, True), accent, spacing=8)
        if i < len(stages) - 1:
            ax = x + w + 7
            ay = y + h // 2
            d.line((ax, ay, ax + 22, ay), fill=COLORS["muted"], width=5)
            d.polygon([(ax + 22, ay), (ax + 10, ay - 10), (ax + 10, ay + 10)], fill=COLORS["muted"])

    rounded(d, (250, 1015, 2350, 1210), 34, "#F7F9FC", COLORS["grid"], 3)
    d.text((320, 1058), "最后得到的核心判断", font=font(34, True), fill=COLORS["ink"])
    d.text((320, 1120), "当前瓶颈不是“句子通不通顺”，而是“系统有没有持续跟对唤醒的那个人”。", font=font(42, True), fill=COLORS["red"])

    path = OUT / "xh202615_v1_v41_roadmap.png"
    img.save(path, dpi=(220, 220))
    return path


@dataclass(frozen=True)
class Point:
    name: str
    cer: float
    rr: float
    kind: str
    dx: int = 12
    dy: int = -26


def marker(draw: ImageDraw.ImageDraw, x: float, y: float, kind: str, size: int = 11) -> None:
    color = {
        "formal": COLORS["blue"],
        "a": COLORS["teal"],
        "cv": COLORS["orange"],
        "nogo": COLORS["red"],
        "upper": COLORS["purple"],
    }[kind]
    if kind == "formal":
        draw.polygon([(x, y - size - 4), (x + size + 4, y), (x, y + size + 4), (x - size - 4, y)], fill=color, outline="#FFFFFF")
    elif kind == "cv":
        draw.polygon([(x, y - size - 3), (x + size + 3, y + size + 3), (x - size - 3, y + size + 3)], fill=color, outline="#FFFFFF")
    elif kind == "upper":
        draw.rectangle((x - size, y - size, x + size, y + size), fill=color, outline="#FFFFFF", width=2)
    elif kind == "nogo":
        draw.ellipse((x - size, y - size, x + size, y + size), fill="#FFFFFF", outline=color, width=5)
    else:
        draw.ellipse((x - size, y - size, x + size, y + size), fill=color, outline="#FFFFFF", width=2)


def draw_scatter() -> Path:
    img = Image.new("RGB", (2600, 1700), COLORS["paper"])
    d = ImageDraw.Draw(img)
    d.text((130, 70), "关键版本的 CER-RR 位置", font=font(58, True), fill=COLORS["ink"])
    d.text((132, 148), "越靠左，字符错误越少；越靠上，干扰人越不容易被误接受。理想方向是左上角。", font=font(30), fill=COLORS["muted"])

    left, top, right, bottom = 250, 300, 2390, 1460
    xmin, xmax = 0.17, 0.49
    ymin, ymax = 0.70, 1.01

    def sx(cer: float) -> float:
        return left + (cer - xmin) / (xmax - xmin) * (right - left)

    def sy(rr: float) -> float:
        return bottom - (rr - ymin) / (ymax - ymin) * (bottom - top)

    for cer_tick in [0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.48]:
        x = sx(cer_tick)
        d.line((x, top, x, bottom), fill=COLORS["grid"], width=2)
        txt = f"{cer_tick:.2f}"
        d.text((x - 35, bottom + 20), txt, font=font(24), fill=COLORS["muted"])
    for rr_tick in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        y = sy(rr_tick)
        d.line((left, y, right, y), fill=COLORS["grid"], width=2)
        d.text((120, y - 17), f"{rr_tick:.2f}", font=font(24), fill=COLORS["muted"])
    d.line((left, top, left, bottom), fill=COLORS["ink"], width=4)
    d.line((left, bottom, right, bottom), fill=COLORS["ink"], width=4)
    d.text(((left + right) // 2 - 150, 1550), "CER（越低越好）", font=font(32, True), fill=COLORS["ink"])
    d.text((44, 800), "RR", font=font(34, True), fill=COLORS["ink"])

    # V5 reference crosshair.
    v5_cer, v5_rr = 0.3940285955, 0.9303797468
    d.line((sx(v5_cer), top, sx(v5_cer), bottom), fill="#A9BFEF", width=3)
    d.line((left, sy(v5_rr), right, sy(v5_rr)), fill="#A9BFEF", width=3)

    points: list[Point] = [
        Point("V1", 0.460576, 0.896624, "a", 14, -35),
        Point("V2", 0.402019, 0.898734, "a", 16, 12),
        Point("V5 正式基线", v5_cer, v5_rr, "formal", 16, -52),
        Point("V9", 0.401493, 0.936709, "nogo", 18, -30),
        Point("V27a", 0.3788898234, 0.9303797468, "nogo", -105, -45),
        Point("V28s", 0.3859335576, 0.8839662447, "nogo", 18, 10),
        Point("P0l 保守门", 0.3641715728, 0.8902953586, "nogo", -155, 12),
        Point("V31a A-CV", 0.372161, 0.921238, "cv", -180, -28),
        Point("V33 全候选 MBR", 0.406539, 0.9303797468, "nogo", 20, 30),
        Point("V35 Qwen3.5", 0.4216778806, 0.9303797468, "nogo", 18, -35),
        Point("V36 Qwen3.5", 0.3766820858, 0.9303797468, "a", -175, 28),
        Point("V37f", 0.3756307822, 0.9219409283, "nogo", 15, 10),
        Point("V39 prompt", 0.360282, 0.926160, "nogo", -160, -35),
        Point("V39 5-fold OOF", 0.372582, 0.892405, "cv", 18, 20),
        Point("V41c", 0.3120269134, 0.7510548523, "nogo", 18, -35),
        Point("V41d", 0.3862489487, 0.9156118143, "nogo", 18, 15),
        Point("V41f", 0.3590201850, 0.9050632911, "nogo", -105, 20),
        Point("V41g(A)", 0.3164423886, 0.7362869198, "nogo", 18, 12),
        Point("V39 同集拟合", 0.1914423886, 1.0, "upper", 16, 15),
        Point("候选池 oracle", 0.1851345669, 1.0, "upper", 16, -48),
    ]
    for p in points:
        x, y = sx(p.cer), sy(p.rr)
        marker(d, x, y, p.kind)
        d.text((x + p.dx, y + p.dy), p.name, font=font(23, p.kind in {"formal", "upper"}), fill=COLORS["ink"])

    legend = [
        ("formal", "正式冻结基线"),
        ("a", "A 集历史/影子结果"),
        ("cv", "A 交叉验证"),
        ("nogo", "探索或 No-Go"),
        ("upper", "oracle / 同集拟合上限"),
    ]
    lx, ly = 1320, 220
    rounded(d, (lx - 30, ly - 35, 2380, ly + 60), 20, "#F7F9FC", COLORS["grid"], 2)
    for kind, label in legend:
        marker(d, lx, ly, kind, 9)
        d.text((lx + 25, ly - 17), label, font=font(22), fill=COLORS["ink"])
        lx += 210 if kind != "upper" else 280

    rounded(d, (260, 1540, 1070, 1640), 20, COLORS["red_bg"])
    d.text((300, 1570), "FireRed raw：CER 0.3035，但 RR 约 0.002，不在本图显示范围内。", font=font(23, True), fill=COLORS["red"])

    path = OUT / "xh202615_cer_rr_landscape.png"
    img.save(path, dpi=(220, 220))
    return path


def draw_timeline() -> Path:
    img = Image.new("RGB", (2800, 1900), COLORS["paper"])
    d = ImageDraw.Draw(img)
    d.text((120, 65), "主要可比结果随版本演化", font=font(58, True), fill=COLORS["ink"])
    d.text((122, 145), "上图看 CER，下图看 RR；红色空心点表示该版本最终没有进入正式提交链。", font=font(29), fill=COLORS["muted"])

    data = [
        ("V1", 0.460576, 0.896624, "a"), ("V2", 0.402019, 0.898734, "a"),
        ("V3.1", 0.406013, 0.907173, "a"), ("V4", 0.390980, 0.898734, "a"),
        ("V4.1R", 0.398129, 0.915612, "a"), ("V5", 0.3940286, 0.9303797, "formal"),
        ("V9", 0.401493, 0.936709, "nogo"), ("V15", 0.392452, 0.930380, "nogo"),
        ("V23", 0.392767, 0.928270, "a"), ("V27a", 0.378890, 0.930380, "nogo"),
        ("V28s", 0.385934, 0.883966, "nogo"), ("V30 P0l", 0.364172, 0.890295, "nogo"),
        ("V31a", 0.372161, 0.921238, "cv"), ("V31b", 0.385723, 0.929536, "cv"),
        ("V31c", 0.381245, 0.926160, "cv"), ("V33 MBR", 0.406539, 0.930380, "nogo"),
        ("V33 ROVER", 0.395500, 0.930380, "nogo"), ("V35 Q3.5", 0.421678, 0.930380, "nogo"),
        ("V36 Q3.5", 0.376682, 0.930380, "a"), ("V37f", 0.375631, 0.921941, "nogo"),
        ("V38b", 0.394659, 0.930380, "nogo"), ("V39 prompt", 0.360282, 0.926160, "nogo"),
        ("V39 OOF", 0.372582, 0.892405, "cv"), ("V41c", 0.312027, 0.751055, "nogo"),
        ("V41d", 0.386249, 0.915612, "nogo"), ("V41f", 0.359020, 0.905063, "nogo"),
        ("V41g A", 0.316442, 0.736287, "nogo"),
    ]
    left, right = 170, 2680
    panels = [
        (280, 830, 0.29, 0.48, "CER（越低越好）", 0.3940286),
        (980, 1530, 0.70, 0.95, "RR（越高越好）", 0.9303797),
    ]
    for panel_idx, (top, bottom, ymin, ymax, title, ref) in enumerate(panels):
        d.text((170, top - 60), title, font=font(34, True), fill=COLORS["ink"])
        for k in range(6):
            val = ymin + (ymax - ymin) * k / 5
            y = bottom - (val - ymin) / (ymax - ymin) * (bottom - top)
            d.line((left, y, right, y), fill=COLORS["grid"], width=2)
            d.text((70, y - 16), f"{val:.2f}", font=font(22), fill=COLORS["muted"])
        yref = bottom - (ref - ymin) / (ymax - ymin) * (bottom - top)
        d.line((left, yref, right, yref), fill="#A9BFEF", width=4)
        d.text((right - 250, yref - 34), "V5 参考线", font=font(22, True), fill=COLORS["blue"])
        xs: list[float] = []
        ys: list[float] = []
        for i, (_, cer, rr, _) in enumerate(data):
            x = left + i * (right - left) / (len(data) - 1)
            value = cer if panel_idx == 0 else rr
            y = bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
            xs.append(x); ys.append(y)
        d.line(list(zip(xs, ys)), fill="#AEB7C4", width=4)
        for i, (name, cer, rr, kind) in enumerate(data):
            x = xs[i]; y = ys[i]
            marker(d, x, y, kind, 9)
    # Numbered ticks plus a readable three-column index.
    d.rectangle((left, 1535, right, 1880), fill="#FFFFFF")
    for i, (name, _, _, _) in enumerate(data):
        x = left + i * (right - left) / (len(data) - 1)
        d.text((x - 8, 1548), str(i + 1), font=font(18), fill=COLORS["muted"])
    columns = [data[0:9], data[9:18], data[18:27]]
    starts = [left, 1010, 1850]
    for col_idx, items in enumerate(columns):
        for row_idx, (name, _, _, _) in enumerate(items):
            global_idx = col_idx * 9 + row_idx + 1
            d.text((starts[col_idx], 1595 + row_idx * 31), f"{global_idx:>2}  {name}", font=font(19), fill=COLORS["muted"])

    path = OUT / "xh202615_metric_timeline.png"
    img.save(path, dpi=(220, 220))
    return path


def main() -> None:
    paths: Iterable[Path] = (draw_roadmap(), draw_scatter(), draw_timeline())
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
