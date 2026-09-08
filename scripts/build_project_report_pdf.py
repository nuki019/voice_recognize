# -*- coding: utf-8 -*-
"""XH-202615 内部技术汇报 PDF。数字来自已冻结证据；A 诊断不是 B 成绩。"""
from __future__ import annotations

import math
from pathlib import Path

from reportlab.lib.colors import Color, HexColor, white, black
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Flowable,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pdf"
PDF_PATH = OUT_DIR / "xh202615_project_report_2026-08-29.pdf"
PREVIEW_DIR = ROOT / "tmp" / "pdfs" / "report_pages"

FONT_REG = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")

NAVY = HexColor("#1B365D")
NAVY2 = HexColor("#2E5A88")
TEAL = HexColor("#1F7A6A")
ORANGE = HexColor("#C56A1A")
RED = HexColor("#A33B3B")
PURPLE = HexColor("#5C4A8A")
INK = HexColor("#1F2A37")
MUTED = HexColor("#5B6775")
LINE = HexColor("#D5DDE5")
PAPER = HexColor("#F4F7FA")
BOX_BG = HexColor("#EEF3F8")
GREEN_BG = HexColor("#E7F4EE")
RED_BG = HexColor("#F8ECEC")
ORANGE_BG = HexColor("#F8F0E6")
PURPLE_BG = HexColor("#F1ECF8")
GOLD_BG = HexColor("#F7F3E4")


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def zh(text: str) -> str:
    """Insert zero-width spaces so reportlab wraps Chinese."""
    if not text:
        return text
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        if i + 1 >= len(text):
            continue
        nxt = text[i + 1]
        if ch in "\n\r\t" or nxt in "\n\r\t":
            continue
        if _is_cjk(ch) or _is_cjk(nxt):
            out.append("\u200b")
    return "".join(out)


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("MSYH", str(FONT_REG), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("MSYH-Bold", str(FONT_BOLD), subfontIndex=0))


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}
    s["cover_kicker"] = ParagraphStyle(
        "cover_kicker", parent=base["Normal"], fontName="MSYH", fontSize=11,
        textColor=HexColor("#C9D6E5"), leading=16, alignment=TA_LEFT,
    )
    s["cover_title"] = ParagraphStyle(
        "cover_title", parent=base["Normal"], fontName="MSYH-Bold", fontSize=26,
        textColor=white, leading=36, alignment=TA_LEFT, spaceAfter=6,
    )
    s["cover_sub"] = ParagraphStyle(
        "cover_sub", parent=base["Normal"], fontName="MSYH", fontSize=13,
        textColor=HexColor("#E4ECF5"), leading=20,
    )
    s["h1"] = ParagraphStyle(
        "h1", parent=base["Normal"], fontName="MSYH-Bold", fontSize=16,
        textColor=NAVY, leading=24, spaceBefore=2, spaceAfter=8,
    )
    s["h2"] = ParagraphStyle(
        "h2", parent=base["Normal"], fontName="MSYH-Bold", fontSize=12.5,
        textColor=NAVY2, leading=18, spaceBefore=8, spaceAfter=5,
    )
    s["h3"] = ParagraphStyle(
        "h3", parent=base["Normal"], fontName="MSYH-Bold", fontSize=11,
        textColor=INK, leading=16, spaceBefore=6, spaceAfter=3,
    )
    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName="MSYH", fontSize=9.5,
        textColor=INK, leading=15.2, alignment=TA_JUSTIFY, spaceAfter=5,
    )
    s["body_left"] = ParagraphStyle(
        "body_left", parent=s["body"], alignment=TA_LEFT,
    )
    s["caption"] = ParagraphStyle(
        "caption", parent=base["Normal"], fontName="MSYH", fontSize=8,
        textColor=MUTED, leading=12, alignment=TA_LEFT, spaceBefore=2, spaceAfter=8,
    )
    s["note"] = ParagraphStyle(
        "note", parent=base["Normal"], fontName="MSYH", fontSize=8,
        textColor=MUTED, leading=12, alignment=TA_LEFT, spaceAfter=4,
    )
    s["metric"] = ParagraphStyle(
        "metric", parent=base["Normal"], fontName="MSYH-Bold", fontSize=10,
        textColor=NAVY, leading=14, alignment=TA_CENTER,
    )
    s["th"] = ParagraphStyle(
        "th", parent=base["Normal"], fontName="MSYH-Bold", fontSize=8,
        textColor=white, leading=11.5, alignment=TA_CENTER,
    )
    s["td"] = ParagraphStyle(
        "td", parent=base["Normal"], fontName="MSYH", fontSize=8,
        textColor=INK, leading=11.5, alignment=TA_LEFT,
    )
    s["tdc"] = ParagraphStyle(
        "tdc", parent=base["Normal"], fontName="MSYH", fontSize=8,
        textColor=INK, leading=11.5, alignment=TA_CENTER,
    )
    s["toc"] = ParagraphStyle(
        "toc", parent=base["Normal"], fontName="MSYH", fontSize=10,
        textColor=INK, leading=16, leftIndent=4,
    )
    s["box_title"] = ParagraphStyle(
        "box_title", parent=base["Normal"], fontName="MSYH-Bold", fontSize=8.5,
        textColor=NAVY, leading=11.5, alignment=TA_CENTER,
    )
    s["box_sub"] = ParagraphStyle(
        "box_sub", parent=base["Normal"], fontName="MSYH", fontSize=7.2,
        textColor=MUTED, leading=10, alignment=TA_CENTER,
    )
    s["footer"] = ParagraphStyle(
        "footer", parent=base["Normal"], fontName="MSYH", fontSize=7.2,
        textColor=MUTED, leading=10, alignment=TA_LEFT,
    )
    s["callout"] = ParagraphStyle(
        "callout", parent=base["Normal"], fontName="MSYH", fontSize=9,
        textColor=INK, leading=14, alignment=TA_LEFT,
    )
    return s


S: dict[str, ParagraphStyle] = {}


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(zh(text), S[style])


def cell(text: str, center: bool = False) -> Paragraph:
    return Paragraph(zh(text), S["tdc"] if center else S["td"])


def th(text: str) -> Paragraph:
    return Paragraph(zh(text), S["th"])


class HRule(Flowable):
    def __init__(self, width: float, color: Color = LINE, stroke: float = 0.6) -> None:
        super().__init__()
        self.width = width
        self.height = 4
        self.color = color
        self.stroke = stroke

    def draw(self) -> None:
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.stroke)
        self.canv.line(0, 2, self.width, 2)


class Callout(Flowable):
    def __init__(self, text: str, width: float, fill: Color = GOLD_BG, border: Color = ORANGE) -> None:
        super().__init__()
        self.width = width
        self.fill = fill
        self.border = border
        self.para = Paragraph(zh(text), S["callout"])
        w, h = self.para.wrap(width - 16, 400)
        self.height = h + 14

    def wrap(self, aw: float, ah: float):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        c.setFillColor(self.fill)
        c.setStrokeColor(self.border)
        c.setLineWidth(1)
        c.roundRect(0, 0, self.width, self.height, 5, fill=1, stroke=1)
        c.setFillColor(self.border)
        c.rect(0, 0, 4, self.height, fill=1, stroke=0)
        self.para.drawOn(c, 12, 7)


class ArrowRow(Flowable):
    """Horizontal pipeline boxes with arrows."""

    def __init__(
        self,
        items: list[tuple[str, str]],
        width: float,
        height: float = 62,
        fill: Color = BOX_BG,
        stroke: Color = NAVY2,
        title_color: Color | None = None,
    ) -> None:
        super().__init__()
        self.items = items
        self.width = width
        self.height = height
        self.fill = fill
        self.stroke = stroke
        self.title_color = title_color or NAVY
        self.n = len(items)

    def wrap(self, aw: float, ah: float):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        n = self.n
        gap = 14
        arrow = 10
        usable = self.width - (n - 1) * (gap + arrow)
        bw = usable / n
        y = 2
        h = self.height - 4
        for i, (title, sub) in enumerate(self.items):
            x = i * (bw + gap + arrow)
            c.setFillColor(self.fill)
            c.setStrokeColor(self.stroke)
            c.setLineWidth(1)
            c.roundRect(x, y, bw, h, 5, fill=1, stroke=1)
            t = Paragraph(zh(title), ParagraphStyle(
                "ar_t", fontName="MSYH-Bold", fontSize=8, leading=11,
                textColor=self.title_color, alignment=TA_CENTER,
            ))
            tw, th = t.wrap(bw - 8, h)
            if sub:
                u = Paragraph(zh(sub), ParagraphStyle(
                    "ar_s", fontName="MSYH", fontSize=6.8, leading=9,
                    textColor=MUTED, alignment=TA_CENTER,
                ))
                uw, uh = u.wrap(bw - 8, h)
                total = th + uh + 2
                ty = y + (h - total) / 2 + uh + 2
                t.drawOn(c, x + 4, ty)
                u.drawOn(c, x + 4, y + (h - total) / 2)
            else:
                t.drawOn(c, x + 4, y + (h - th) / 2)
            if i < n - 1:
                ax0 = x + bw + 2
                ax1 = ax0 + gap + arrow - 4
                mid = y + h / 2
                c.setStrokeColor(self.stroke)
                c.setFillColor(self.stroke)
                c.setLineWidth(1.2)
                c.line(ax0, mid, ax1 - 5, mid)
                c.polygon([(ax1, mid), (ax1 - 6, mid + 3.5), (ax1 - 6, mid - 3.5)], fill=1, stroke=0)


class TwoColBoxes(Flowable):
    def __init__(self, left: tuple[str, str], right: tuple[str, str], width: float, height: float = 78) -> None:
        super().__init__()
        self.left = left
        self.right = right
        self.width = width
        self.height = height

    def wrap(self, aw, ah):
        return self.width, self.height

    def _box(self, c, x, w, title, body, fill, stroke) -> None:
        c.setFillColor(fill)
        c.setStrokeColor(stroke)
        c.setLineWidth(1)
        c.roundRect(x, 0, w, self.height, 6, fill=1, stroke=1)
        t = Paragraph(zh(title), ParagraphStyle(
            "tb_t", fontName="MSYH-Bold", fontSize=9.5, leading=13,
            textColor=stroke, alignment=TA_LEFT,
        ))
        b = Paragraph(zh(body), ParagraphStyle(
            "tb_b", fontName="MSYH", fontSize=8, leading=12,
            textColor=INK, alignment=TA_LEFT,
        ))
        tw, th = t.wrap(w - 16, 40)
        bw, bh = b.wrap(w - 16, self.height - 28)
        t.drawOn(c, x + 8, self.height - th - 8)
        b.drawOn(c, x + 8, 8)

    def draw(self) -> None:
        gap = 10
        w = (self.width - gap) / 2
        self._box(self.canv, 0, w, self.left[0], self.left[1], GREEN_BG, TEAL)
        self._box(self.canv, w + gap, w, self.right[0], self.right[1], RED_BG, RED)


class StageStrip(Flowable):
    def __init__(self, stages: list[tuple[str, str, str, Color, Color]], width: float, height: float = 118) -> None:
        super().__init__()
        self.stages = stages
        self.width = width
        self.height = height

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        n = len(self.stages)
        gap = 8
        bw = (self.width - gap * (n - 1)) / n
        for i, (ver, title, foot, bg, accent) in enumerate(self.stages):
            x = i * (bw + gap)
            c.setFillColor(bg)
            c.setStrokeColor(accent)
            c.setLineWidth(1.1)
            c.roundRect(x, 0, bw, self.height, 6, fill=1, stroke=1)
            c.setFillColor(accent)
            c.roundRect(x + 8, self.height - 22, min(58, bw - 16), 14, 3, fill=1, stroke=0)
            lab = Paragraph(zh(ver), ParagraphStyle(
                "ss_v", fontName="MSYH-Bold", fontSize=7, leading=9,
                textColor=white, alignment=TA_CENTER,
            ))
            lw, lh = lab.wrap(min(58, bw - 16), 14)
            lab.drawOn(c, x + 8, self.height - 22 + (14 - lh) / 2)
            t = Paragraph(zh(title), ParagraphStyle(
                "ss_t", fontName="MSYH-Bold", fontSize=8, leading=11,
                textColor=INK, alignment=TA_CENTER,
            ))
            tw, th = t.wrap(bw - 12, 40)
            t.drawOn(c, x + 6, self.height - 28 - th)
            f = Paragraph(zh(foot), ParagraphStyle(
                "ss_f", fontName="MSYH", fontSize=7, leading=9.5,
                textColor=MUTED, alignment=TA_CENTER,
            ))
            fw, fh = f.wrap(bw - 12, 50)
            f.drawOn(c, x + 6, 8)
            if i < n - 1:
                ax = x + bw + 1
                mid = self.height / 2
                c.setFillColor(MUTED)
                c.polygon([(ax + 6, mid), (ax, mid + 4), (ax, mid - 4)], fill=1, stroke=0)


class GridCards(Flowable):
    def __init__(
        self,
        cards: list[tuple[str, str, str]],
        width: float,
        cols: int = 3,
        row_h: float = 78,
        fills: list[Color] | None = None,
        strokes: list[Color] | None = None,
    ) -> None:
        super().__init__()
        self.cards = cards
        self.width = width
        self.cols = cols
        self.row_h = row_h
        self.fills = fills
        self.strokes = strokes
        rows = math.ceil(len(cards) / cols)
        self.height = rows * row_h + max(0, rows - 1) * 8

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        cols = self.cols
        gap = 8
        bw = (self.width - gap * (cols - 1)) / cols
        default_fills = [BOX_BG, GREEN_BG, ORANGE_BG, PURPLE_BG, RED_BG, GOLD_BG]
        default_strokes = [NAVY2, TEAL, ORANGE, PURPLE, RED, ORANGE]
        for i, (title, body, foot) in enumerate(self.cards):
            r, col = divmod(i, cols)
            x = col * (bw + gap)
            y = self.height - (r + 1) * self.row_h - r * gap
            fill = (self.fills[i] if self.fills else default_fills[i % len(default_fills)])
            stroke = (self.strokes[i] if self.strokes else default_strokes[i % len(default_strokes)])
            c.setFillColor(fill)
            c.setStrokeColor(stroke)
            c.setLineWidth(0.9)
            c.roundRect(x, y, bw, self.row_h, 5, fill=1, stroke=1)
            t = Paragraph(zh(title), ParagraphStyle(
                "gc_t", fontName="MSYH-Bold", fontSize=8, leading=11,
                textColor=stroke, alignment=TA_LEFT,
            ))
            b = Paragraph(zh(body), ParagraphStyle(
                "gc_b", fontName="MSYH", fontSize=7.2, leading=10,
                textColor=INK, alignment=TA_LEFT,
            ))
            f = Paragraph(zh(foot), ParagraphStyle(
                "gc_f", fontName="MSYH", fontSize=7, leading=9.5,
                textColor=MUTED, alignment=TA_LEFT,
            ))
            tw, th = t.wrap(bw - 12, 24)
            bw_, bh = b.wrap(bw - 12, 40)
            fw, fh = f.wrap(bw - 12, 24)
            t.drawOn(c, x + 6, y + self.row_h - th - 6)
            b.drawOn(c, x + 6, y + 8 + fh)
            f.drawOn(c, x + 6, y + 6)


class ScatterPlot(Flowable):
    def __init__(self, points: list[tuple[str, float, float, Color]], width: float, height: float = 210) -> None:
        super().__init__()
        self.points = points
        self.width = width
        self.height = height

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        left, right, bottom, top = 42, self.width - 8, 28, self.height - 10
        # CER 0.10-0.48 left to right; RR 0.72-0.98 bottom to top
        cer0, cer1 = 0.10, 0.48
        rr0, rr1 = 0.72, 0.98

        def xy(cer: float, rr: float) -> tuple[float, float]:
            x = left + (cer - cer0) / (cer1 - cer0) * (right - left)
            y = bottom + (rr - rr0) / (rr1 - rr0) * (top - bottom)
            return x, y

        c.setFillColor(HexColor("#FAFBFD"))
        c.setStrokeColor(LINE)
        c.rect(left, bottom, right - left, top - bottom, fill=1, stroke=1)
        c.setStrokeColor(LINE)
        c.setDash(2, 2)
        for cer in (0.20, 0.30, 0.40):
            x, _ = xy(cer, rr0)
            c.line(x, bottom, x, top)
        for rr in (0.80, 0.90, 0.95):
            _, y = xy(cer0, rr)
            c.line(left, y, right, y)
        c.setDash()
        # better-is-up-left annotation
        c.setFillColor(HexColor("#EAF6F1"))
        x1, y1 = xy(0.10, 0.90)
        x2, y2 = xy(0.22, 0.98)
        c.setStrokeColor(TEAL)
        c.setFillColor(HexColor("#EAF6F1"))
        c.rect(left + 1, xy(0.10, 0.90)[1], xy(0.22, 0.98)[0] - left - 1, top - xy(0.10, 0.90)[1] - 1, fill=1, stroke=0)

        c.setFillColor(INK)
        c.setFont("MSYH", 7)
        c.drawString(left, 8, "CER 越低越好（向左）")
        c.saveState()
        c.translate(12, (bottom + top) / 2)
        c.rotate(90)
        c.drawCentredString(0, 0, "RR 越高越好（向上）")
        c.restoreState()
        for label, cer in (("0.12", 0.12), ("0.20", 0.20), ("0.30", 0.30), ("0.40", 0.40), ("0.46", 0.46)):
            x, _ = xy(cer, rr0)
            c.setFillColor(MUTED)
            c.setFont("MSYH", 6.5)
            c.drawCentredString(x, bottom - 12, label)
        for label, rr in (("0.75", 0.75), ("0.85", 0.85), ("0.90", 0.90), ("0.96", 0.96)):
            _, y = xy(cer0, rr)
            c.setFillColor(MUTED)
            c.setFont("MSYH", 6.5)
            c.drawRightString(left - 4, y - 2, label)

        for name, cer, rr, color in self.points:
            x, y = xy(cer, rr)
            c.setFillColor(color)
            c.circle(x, y, 4.2, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont("MSYH", 6.5)
            # offset labels to reduce overlap
            dx, dy = 6, 5
            if name in ("V1",):
                dx, dy = 6, -10
            if name in ("V41g A",):
                dx, dy = 6, -10
            if name in ("R2G1",):
                dx, dy = 6, 6
            if name in ("08-29 缓存",):
                dx, dy = 6, 8
            if name in ("榜单对照",):
                dx, dy = 6, -11
            c.drawString(x + dx, y + dy, name)


class CurrentPipeline(Flowable):
    """Five-stage current B-package pipeline."""

    def __init__(self, width: float) -> None:
        super().__init__()
        self.width = width
        self.height = 248

    def wrap(self, aw, ah):
        return self.width, self.height

    def _box(self, c, x, y, w, h, title, lines, fill, stroke, header=False) -> None:
        c.setFillColor(fill)
        c.setStrokeColor(stroke)
        c.setLineWidth(0.9)
        c.roundRect(x, y, w, h, 4, fill=1, stroke=1)
        if header:
            c.setFillColor(stroke)
            c.roundRect(x, y + h - 16, w, 16, 4, fill=1, stroke=0)
            c.rect(x, y + h - 16, w, 8, fill=1, stroke=0)
            c.setFillColor(white)
            c.setFont("MSYH-Bold", 7.2)
            c.drawCentredString(x + w / 2, y + h - 12, title)
            ty = y + h - 30
        else:
            c.setFillColor(NAVY)
            c.setFont("MSYH-Bold", 7.2)
            c.drawCentredString(x + w / 2, y + h - 13, title)
            ty = y + h - 26
        c.setFillColor(INK)
        c.setFont("MSYH", 6.4)
        for line in lines:
            c.drawCentredString(x + w / 2, ty, line)
            ty -= 10

    def draw(self) -> None:
        c = self.canv
        w = self.width
        cols = 5
        gap = 8
        bw = (w - gap * (cols - 1)) / cols
        headers = ["1 官方输入", "2 分离", "3 认人与门控", "4 认字文本池", "5 选句与救援"]
        colors = [NAVY2, TEAL, ORANGE, PURPLE, RED]
        for i, (lab, col) in enumerate(zip(headers, colors)):
            x = i * (bw + gap)
            self._box(c, x, self.height - 20, bw, 18, lab, [], col, col, header=True)
        bodies = [
            (["唤醒音频：只用来注册", "唤醒文本：覆盖选轨", "待识别音频：唯一标签"], BOX_BG),
            (["MossFormer2 固定双轨", "唤醒切窗、命令切窗", "2 秒接口，禁止分轨归一"], BOX_BG),
            (["覆盖最高轨做音色锚点", "命令窗余弦分", "第三档门 0.45；灰区可填"], GREEN_BG),
            (["目标轨优先 FireRed", "SenseVoice / 并行识别", "垃圾句才用混音 FireRed"], BOX_BG),
            (["关领域抢句", "灰区填空 + 空拒救援", "失败回退正式 V5"], GREEN_BG),
        ]
        yb = 86
        bh = self.height - 28 - yb
        for i, ((lines, fill), col) in enumerate(zip(bodies, colors)):
            x = i * (bw + gap)
            self._box(c, x, yb, bw, bh, "", lines, fill, col)
            if i < 4:
                ax = x + bw + 1
                mid = yb + bh / 2
                c.setFillColor(col)
                c.polygon([(ax + 6, mid), (ax, mid + 3.5), (ax, mid - 3.5)], fill=1, stroke=0)
        # fallback bar
        c.setFillColor(RED_BG)
        c.setStrokeColor(RED)
        c.roundRect(0, 0, w, 78, 5, fill=1, stroke=1)
        c.setFillColor(RED)
        c.setFont("MSYH-Bold", 8)
        c.drawString(10, 62, "失败必须回退（工程硬约束）")
        c.setFillColor(INK)
        c.setFont("MSYH", 7.2)
        c.drawString(10, 46, "单条异常、超时、显存耗尽、模型加载失败：该条改走无开发集词典的正式 V5。")
        c.drawString(10, 32, "整套候选不可用：整批切回仓库正式脚本，禁止半行结果或编号错位。")
        c.setFillColor(MUTED)
        c.setFont("MSYH", 6.8)
        c.drawString(10, 14, "第三档门=声纹相似度 0.45。灰区=[0.42, 0.45)。FireRed=中文识别引擎。V5=仓库正式回退方案。")


def metric_row(items: list[tuple[str, str]], width: float) -> Table:
    n = len(items)
    col_w = width / n
    data = [[
        Paragraph(zh(f"<b>{v}</b><br/>{k}"), S["metric"])
        for k, v in items
    ]]
    t = Table(data, colWidths=[col_w] * n)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BOX_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, NAVY2),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def simple_table(headers: list[str], rows: list[list[str]], width: float, col_ratios: list[float] | None = None) -> Table:
    n = len(headers)
    if col_ratios is None:
        col_ratios = [1] * n
    s = sum(col_ratios)
    col_w = [width * r / s for r in col_ratios]
    data = [[th(h) for h in headers]]
    for row in rows:
        data.append([cell(v, center=(i == 0 or i >= n - 2)) if True else cell(v) for i, v in enumerate(row)])
        # first col left if long
        data[-1][0] = cell(row[0], center=False)
        for i in range(1, n):
            data[-1][i] = cell(row[i], center=True)
    t = Table(data, colWidths=col_w, repeatRows=1)
    cmd = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "MSYH-Bold"),
        ("BACKGROUND", (0, 1), (-1, -1), white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(cmd))
    return t


PAGE_NOTES: dict[int, str] = {}
SECTION_TITLE = {"title": "XH-202615 技术汇报"}


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    if doc.page == 1:
        canvas.restoreState()
        return
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 12 * mm, w, 12 * mm, fill=1, stroke=0)
    canvas.setFillColor(white)
    canvas.setFont("MSYH", 8)
    canvas.drawString(18 * mm, h - 7.6 * mm, "XH-202615 复杂交互场景抗干扰语音指令识别  |  内部技术汇报")
    canvas.setFont("MSYH", 8)
    canvas.drawRightString(w - 18 * mm, h - 7.6 * mm, f"{doc.page}")
    canvas.setFillColor(HexColor("#EEF2F6"))
    canvas.rect(0, 0, w, 14 * mm, fill=1, stroke=0)
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.4)
    canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
    note = PAGE_NOTES.get(doc.page, "")
    canvas.setFillColor(MUTED)
    canvas.setFont("MSYH", 6.6)
    footer = note or "Dataset A 诊断不等于隐藏测试集 B。正式回退入口未改。"
    # wrap footer manually
    max_w = w - 36 * mm
    if canvas.stringWidth(footer, "MSYH", 6.6) > max_w:
        # split at Chinese comma or period
        cut = footer
        while canvas.stringWidth(cut, "MSYH", 6.6) > max_w and len(cut) > 8:
            cut = cut[:-1]
        canvas.drawString(18 * mm, 8.2 * mm, cut)
        canvas.drawString(18 * mm, 4.2 * mm, footer[len(cut):])
    else:
        canvas.drawString(18 * mm, 6.4 * mm, footer)
    canvas.restoreState()


def _cover_page(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, w, h, fill=1, stroke=0)
    canvas.setFillColor(NAVY2)
    canvas.rect(0, h - 92 * mm, w, 92 * mm, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, h - 94 * mm, w, 3 * mm, fill=1, stroke=0)
    canvas.restoreState()


def build_story(page_width: float) -> list:
    W = page_width
    story: list = []

    # ---- Cover content (drawn on navy via flow in white/light frame) ----
    # Cover uses a dedicated template with navy background; flowables need white text.
    story.append(NextPageTemplate("cover"))
    story.append(Spacer(1, 28 * mm))
    story.append(P("赛题编号 XH-202615", "cover_kicker"))
    story.append(Spacer(1, 4 * mm))
    story.append(P("复杂交互场景的抗干扰<br/>语音指令识别", "cover_title"))
    story.append(Spacer(1, 3 * mm))
    story.append(P("从字符错误率、正确拒绝率的根本约束，到 V1 以来各技术路线的图解与归因", "cover_sub"))
    story.append(Spacer(1, 18 * mm))
    cover_meta = [
        ["汇报用途", "内部技术进展汇报，便于非语音方向同事读懂约束与取舍"],
        ["整理日期", "2026 年 8 月 29 日"],
        ["正式回退入口", "仓库脚本默认方案 V5（不可静默替换）"],
        ["测试集 B 工作入口", "隔离提交包（目录名沿用登记路径，声学门为第三档 0.45）"],
        ["当前 A 缓存诊断", "字符错误率 0.1963 / 正确拒绝率 0.9072 / 等权质量分 0.8554"],
        ["证据性质", "开发集 A 诊断。不是隐藏测试集 B，也不是榜单成绩"],
    ]
    meta_data = []
    for k, v in cover_meta:
        meta_data.append([
            Paragraph(zh(k), ParagraphStyle("cmk", fontName="MSYH-Bold", fontSize=9, textColor=HexColor("#C9D6E5"), leading=13)),
            Paragraph(zh(v), ParagraphStyle("cmv", fontName="MSYH", fontSize=9, textColor=white, leading=13)),
        ])
    mt = Table(meta_data, colWidths=[38 * mm, W - 38 * mm])
    mt.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(mt)
    story.append(Spacer(1, 22 * mm))
    story.append(P("阅读约定：下文用「不上线」表示证据未过提交门；用「切入点」表示下一步改动位置；用「镜像压缩包」表示交付镜像归档。开发集数字不能写成隐藏测试集成绩。", "cover_sub"))

    story.append(NextPageTemplate("body"))
    story.append(PageBreak())

    # ---- TOC ----
    story.append(P("目录", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    toc = [
        "01  一页结论：现在做到哪里",
        "02  赛题内容：给了什么、要输出什么、难在哪里",
        "03  字符错误率与正确拒绝率：含义、互扯、账本约束",
        "04  怎样读数字：正式冻结、开发集诊断、外部测试",
        "05  五段技术路线总览",
        "06  第一段 V1-V5：先做出能交付、能拒识的系统",
        "07  第二段 V6-V23：规则、后处理、效率与合规",
        "08  第三段 V24-V32：换认字器、补身份门、目标人提取",
        "09  第四段 V33-V39：文字投票与大模型选句",
        "10  第五段 V40-V41：唤醒选轨与音色追踪",
        "11  现网提交链：双轨分离、第三档门、选句与空拒救援",
        "12  已停路线归因总表与下一步切入点",
        "13  术语对照（页内英文缩写的中文说法）",
    ]
    for line in toc:
        story.append(P(line, "toc"))
    story.append(Spacer(1, 4 * mm))
    story.append(Callout(
        "先记住三句话。第一，这不是普通听写：干扰人把命令说清楚，系统仍应保持沉默。"
        "第二，字符错误率和正确拒绝率互相拉扯，只报其中一个没有意义。"
        "第三，仓库正式回退仍是 V5；更好的开发集数字在隔离提交包里，尚未被隐藏测试集验证。",
        W,
    ))

    # ---- 1 一页结论 ----
    story.append(PageBreak())
    story.append(P("1  一页结论：现在做到哪里", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "这个赛题表面上是语音识别，实质上是两件事串在一起：先判断命令是不是由唤醒设备的那个人说的；"
        "只有确认目标人出现后，才把他的命令写成字。前一件叫认人，后一件叫认字。",
        "body",
    ))
    story.append(TwoColBoxes(
        ("认人（该不该听）", "唤醒音频建立目标音色。命令里若没有这个人，输出必须为空。认错人时，文字越清楚，正确拒绝率越差。"),
        ("认字（听成了什么）", "确认目标人在场后，把短指令写成中文。正样本被拒识会按整句删光计错，过于保守同样伤字符错误率。"),
        W, 86,
    ))
    story.append(P("图 1  任务被拆成认人与认字。二者权重在官方分里各占 40%，不能互相替代。", "caption"))
    story.append(P("当前三条入口不要混读", "h2"))
    story.append(simple_table(
        ["入口", "角色", "开发集代表数字", "能不能当隐藏测试集"],
        [
            ["仓库正式脚本 V5", "可一键回退的安全基线", "0.3940 / 0.9304", "不能。是本地冻结"],
            ["隔离提交包（第三档门）", "测试集 B 的可迭代入口", "缓存约 0.1963 / 0.9072", "不能。A 诊断"],
            ["研究实验与外部测试", "定位问题、否决路线", "随实验而异", "不能直接改写成 B"],
        ],
        W, [1.35, 1.35, 1.35, 1.1],
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(metric_row([
        ("V5 错字 / 参考字", "3748 / 9512"),
        ("V5 误接受 / 负样本", "33 / 474"),
        ("缓存最好等权质量分", "0.8554"),
        ("榜单对照等权（非我方）", "约 0.918"),
    ], W))
    story.append(P(
        "图下数字：等权质量分 = 0.5×(1-字符错误率)+0.5×正确拒绝率，只比较质量部分，不含官方效率 20%。"
        "榜单第一名字符错误率约 0.126、正确拒绝率约 0.962，不是本仓库成绩。",
        "caption",
    ))
    story.append(P(
        "一句话现状：认字后端（尤其 FireRed）早已证明能把正样本原音频错字从约 0.39 降到约 0.30；"
        "真正卡住总分的是「目标人到底在不在、在哪一条轨道」。"
        "把门拧松，字符错误率会下降、正确拒绝率会崩；把门拧紧则相反。"
        "08-29 在缓存上回放的空拒救援，只填了 10 条好救的正样本空输出，误接受仍是 44 条。",
        "body",
    ))

    # ---- 2 赛题 ----
    story.append(PageBreak())
    story.append(P("2  赛题内容：给了什么、要输出什么、难在哪里", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P("2.1  每条样本的输入与输出", "h2"))
    story.append(ArrowRow([
        ("唤醒音频", "例如「小美小美」\n不要求识别成字"),
        ("唤醒文本", "已知唤醒词\n用来覆盖选轨"),
        ("待识别音频", "命令混音\n唯一有标签的字段"),
        ("系统输出", "一句中文或空\n空表示拒绝执行"),
    ], W, 70))
    story.append(P(
        "图 2  官方输入只有三样。唤醒音频的作用是告诉系统「应该听谁」，不是答案本身。"
        "隐藏测试集不提供正负样本标记，也不能用文件夹名猜测类别。",
        "caption",
    ))
    story.append(P("2.2  为什么它不是普通听写", "h2"))
    story.append(P(
        "普通语音识别只问：这段声音说了什么？本赛题还要先问：这句话是不是唤醒设备的那个人说的？"
        "如果旁边的人清楚地说「打开空调」，普通听写很可能四个字全对，但赛题正确答案仍应是空。"
        "因此「换一个更强的听写模型」本身不能保证总分变好。",
        "body",
    ))
    story.append(P(
        "赛题按同一时刻最多两名说话人设计，所以固定双轨分离与主分布一致。"
        "三人同时重叠可以当压力测试，但不应当成必须先解决任意人数分离。",
        "body",
    ))
    story.append(P("2.3  难点拆开说", "h2"))
    story.append(GridCards([
        ("唤醒可能不纯", "用来注册的短音频里，也可能混进家里其他人。锚点从一开始就偏，后面窗窗都会跟错。", "切入点：按谁说出了已知唤醒词来选轨"),
        ("命令里人会重叠", "目标人与干扰人同时说话时，整段声纹会被更响、更近的人拉走。", "切入点：短窗证据，而不是整段平均"),
        ("分开不等于指定人", "双轨分离只给出轨甲、轨乙，并不知道哪条是唤醒人。", "切入点：注册条件提取，或内容选轨"),
        ("负样本也会说完整命令", "干扰人同样可能说「把空调调到二十三度」。像不像指令，不能判断是谁说的。", "切入点：身份门，而不是文本像不像"),
        ("正样本被拒按整句删光", "目标人确实说了，系统却输出空，整句字符全部算删除错误。", "约束：不能靠一律沉默刷正确拒绝率"),
        ("隐藏测试集无正负先验", "不能读标签、目录名、文件名前缀。开发集调参过猛会过拟合。", "约束：开发集数字不是最终成绩"),
    ], W, cols=3, row_h=88))
    story.append(P("图 3  六类难点。后面四十多个版本，本质上是在这些点上换切入点，而不是换一个更大的听写模型就能结束。", "caption"))
    story.append(P("2.4  数据集怎么用", "h2"))
    story.append(simple_table(
        ["集合", "规模与角色", "能做什么", "不能做什么"],
        [
            ["开发集 A", "正 1364、负 474、共 1838；参考字 9512", "开发、解释错误、封存后评估", "不能写成隐藏测试集成绩"],
            ["隐藏测试集 B", "格式与 A 相同，无正负标记", "最终入围依据", "不能用目录名猜类别"],
            ["外部数据", "说话人互斥、文件互斥", "冻结身份门、验证泛化", "不能直接改写成 A/B 分数"],
        ],
        W, [0.9, 1.6, 1.3, 1.3],
    ))

    # ---- 3 CER RR ----
    story.append(PageBreak())
    story.append(P("3  字符错误率与正确拒绝率：含义、互扯、账本约束", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P("3.1  字符错误率：目标人说话时，字错了多少", "h2"))
    story.append(P(
        "字符错误率 =（替换字数 + 删除字数 + 插入字数）÷ 参考文本总字数。越低越好，0 表示完全正确。"
        "例如参考是「打开客厅空调」，系统写成「打开大厅空调」，「客」被换成「大」，计 1 个替换。",
        "body",
    ))
    story.append(Callout(
        "关键规则：若目标人确实下了命令，系统却输出空，整句话按删除错误计入字符错误率。"
        "1364 条正样本里，V5 误拒了 312 条。这些空输出会把整句参考字全部算进错字，所以「多拒绝」并不便宜。",
        W, ORANGE_BG, ORANGE,
    ))
    story.append(P("3.2  正确拒绝率：不该听从时，能不能保持沉默", "h2"))
    story.append(P(
        "正确拒绝率 = 正确输出空文本的负样本数 ÷ 负样本总数。越高越好。"
        "只要负样本吐出任何非空文字，无论听写多么准确，都算一次误接受。"
        "V5 为 441/474 = 0.9304，即 474 条负样本里有 33 条误输出了字。",
        "body",
    ))
    story.append(P("3.3  为什么两者会互相拉扯", "h2"))
    story.append(ArrowRow([
        ("什么都识别", "正样本少被拒\n字符错误率可能下降"),
        ("干扰人也被写出", "负样本非空\n正确拒绝率下降"),
        ("稍有怀疑就拒绝", "负样本更安全\n正确拒绝率可能上升"),
        ("真命令也被清空", "整句按删除计错\n字符错误率上升"),
    ], W, 68, ORANGE_BG, ORANGE))
    story.append(P(
        "图 4  阈值拧松或拧紧，只是在这条绳的两端滑动。要同时变好，必须新增「这是不是目标人」的证据，而不是把同一条声纹分数再切一次。",
        "caption",
    ))
    story.append(P("3.4  官方权重与内部质量分", "h2"))
    story.append(P(
        "官方：字符错误率 40%，正确拒绝率 40%，推理时间 10%，内存 10%。效率必须按真实逐条推理测量，不能用大批量研究吞吐冒充。"
        "在效率尚未统一测完时，内部用等权质量分比较前 80% 质量：0.5×(1-字符错误率)+0.5×正确拒绝率。",
        "body",
    ))
    story.append(P("3.5  规模账本：每一个误接受有多贵", "h2"))
    story.append(simple_table(
        ["账本项", "数字", "含义"],
        [
            ["正样本 / 负样本 / 合计", "1364 / 474 / 1838", "开发集规模"],
            ["参考字符总数", "9512", "字符错误率的分母"],
            ["正确拒绝率 0.90 硬底线", "误接受至多 47 条", "现缓存误接受 44，全库最多再放 3 条"],
            ["理论上打平 1 次误接受", "约 9512÷474 = 20.07 个错字", "每多放一条负样本，至少少这么多错字才不亏"],
            ["工程安全线", "约 40 个错字", "考虑隐藏测试集风险，按双倍计"],
            ["V5 误拒代价", "312 条正样本为空", "这些空输出按整句删除计入字符错误率"],
        ],
        W, [1.4, 1.5, 2.2],
    ))
    story.append(Spacer(1, 2 * mm))
    story.append(P(
        "读任何「字符错误率又降了」的版本，必须同时问三句：新增多少误接受？每个误接受换回多少错字？综合质量是否真的提高？"
        "V41g 在开发集上少了 738 个错字，却新增 92 个误接受，每个误接受只换回约 8 个字，远低于 40 字安全线，所以不上线。",
        "body",
    ))

    # ---- 4 读数字 ----
    story.append(PageBreak())
    story.append(P("4  怎样读本文中的数字", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(simple_table(
        ["标签", "含义", "能否当最终成绩"],
        [
            ["正式冻结", "可回退、可复算的默认链 V5", "可作为当前基线，不是隐藏测试集"],
            ["开发集封存评估", "预测先封存，再读一次标签", "可判断值不值得继续，不能单独证明 B"],
            ["外部说话人互斥测试", "训练/开发/测试说话人互不重叠", "可证明外部条件，不能直接写成 A/B"],
            ["冒烟试跑 / 工程验证", "代码能跑、模型能加载", "不是质量成绩"],
            ["来源门 / 计划", "许可证、权重、设计审计", "没有字符错误率与正确拒绝率"],
            ["事后神谕选句", "看过参考答案再挑最好候选", "只表示池子上限，不能部署"],
            ["同集拟合", "在 A 上训练又在同一个 A 上测", "只表示容量，绝不能当泛化"],
        ],
        W, [1.2, 1.8, 1.6],
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(P(
        "「不上线」不是白做。它表示：已经有足够证据，知道继续在这条路上堆时间不值得。"
        "计划、冒烟试跑、中断缓存、部分推理，本文一律不当成绩。",
        "body",
    ))
    story.append(P("4.1  质量平面：只降字符错误率不够", "h2"))
    story.append(ScatterPlot([
        ("V1", 0.4606, 0.8966, MUTED),
        ("V2", 0.4020, 0.8987, NAVY2),
        ("V5 正式", 0.3940, 0.9304, TEAL),
        ("V27a", 0.3789, 0.9304, PURPLE),
        ("裸第三档门", 0.3116, 0.9367, ORANGE),
        ("V41g A", 0.3164, 0.7363, RED),
        ("R2G1", 0.2173, 0.7827, HexColor("#B45309")),
        ("08-29 缓存", 0.1963, 0.9072, NAVY),
        ("榜单对照", 0.1261, 0.9620, HexColor("#64748B")),
    ], W, 205))
    story.append(P(
        "图 5  横轴字符错误率（左更好），纵轴正确拒绝率（上更好）。左上角浅绿区是「又准又敢拒」。"
        "V41g 与第一档门在开发集上字符错误率很好，但正确拒绝率掉出可提交区。"
        "榜单对照点不是本仓库成绩，只标出差距量级。",
        "caption",
    ))

    # ---- 5 overview ----
    story.append(PageBreak())
    story.append(P("5  五段技术路线总览", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "版本号不是成绩排名，而是一连串「这个问题是不是根因」的定位实验。"
        "下面五段覆盖 V1 到现网提交链。每一段后文都配路线图、普通话解释和归因。",
        "body",
    ))
    story.append(StageStrip([
        ("V1-V5", "做出能交付的系统", "留下正式安全基线\nSenseVoice 识字\nCAM++ 认人", HexColor("#EAF2FF"), NAVY2),
        ("V6-V23", "规则、后处理、效率", "路由、槽位、降噪\n缓存、批处理、合规\n规则解决不了认错人", ORANGE_BG, ORANGE),
        ("V24-V32", "换认字器，补身份门", "FireRed 能听字\n公开目标人提取\n多数卡在许可与误放", GREEN_BG, TEAL),
        ("V33-V39", "文字投票与大模型", "投票、候选选优\n看得到句子\n看不到音色", PURPLE_BG, PURPLE),
        ("V40-现网", "选轨、追踪、提交链", "唤醒词锁定人\n双轨门控选句\n外部强、域差仍在", RED_BG, RED),
    ], W, 124))
    story.append(P("图 6  五段主线。颜色只用于分段，不表示优劣。正式回退始终停在第一段的 V5。", "caption"))
    story.append(P(
        "贯穿始终的教训有四条：第一，更强听写不能替代认人；第二，分开两个人不等于抽出指定的人；"
        "第三，大模型能在已有句子里选更通顺的一句，但不能判断是谁在说；"
        "第四，外部合成测试过关，不等于比赛负样本过关。",
        "body",
    ))

    # ---- 6 V1-V5 ----
    story.append(PageBreak())
    story.append(P("6  第一段 V1-V5：先做出能交付、能拒识的系统", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "这一段的目标很朴素：把听写和声纹拒识接起来，避免对所有声音都响应。它留下了今天仍在使用的正式回退。",
        "body",
    ))

    story.append(P("6.1  V1  整段声纹、固定门槛", "h2"))
    story.append(ArrowRow([
        ("唤醒音频", "提一个说话人向量"),
        ("命令音频", "再提一个向量"),
        ("固定门槛约 0.28", "低于则拒绝"),
        ("SenseVoice 听写", "通过才写字"),
    ], W, 64))
    story.append(P(
        "图 7  V1 路线。CAM++ 是中文说话人确认模型，把整段声音压成一条向量再比相似度。",
        "caption",
    ))
    story.append(P(
        "为什么做：最直接。结果：字符错误率 0.4606，正确拒绝率 0.8966。归因：整段平均太粗糙。"
        "噪声、静音、干扰人会拉低分数，369/1364 条正样本被误拒。它证明「单一门槛可以基本拒识」，但不够稳。",
        "body",
    ))

    story.append(P("6.2  V2  动态灰区与安全回退", "h2"))
    story.append(ArrowRow([
        ("高分直接接受", "像目标人"),
        ("低分直接拒绝", "不像"),
        ("中间灰区", "结合领域分与回退"),
        ("保守输出", "吃不准就回退安全策略"),
    ], W, 64, GREEN_BG, TEAL))
    story.append(P("图 8  V2 不把一个边界分数当成绝对真相。灰区=分数说不清、需要附加证据的区间。", "caption"))
    story.append(P(
        "结果：字符错误率 0.4020，正确拒绝率 0.8987。字符错误率明显下降，正确拒绝率基本不变。"
        "归因：V1 的主伤是误拒目标人，而不是听写完全失败。灰区是对的，但身份信息仍来自同一条整段向量。",
        "body",
    ))

    story.append(P("6.3  V3  把命令切成短段再比声纹", "h2"))
    story.append(ArrowRow([
        ("命令切短窗", "不要整段平均"),
        ("每段比唤醒", "局部相似度"),
        ("汇总均值/峰值", "低分窗也留下"),
        ("再做接受或拒绝", "RR 优先点更安全"),
    ], W, 64, BOX_BG, NAVY2))
    story.append(P("图 9  V3。代表点 V3.1：字符错误率 0.4060，正确拒绝率 0.9072。", "caption"))
    story.append(P(
        "归因：分段确实提高拒识安全性，也会多拒绝一些正样本。它为后来的多窗口「人在不在」检测指对了方向，但还不是追踪。",
        "body",
    ))

    story.append(P("6.4  V4  用轻量模型组合多种在线特征", "h2"))
    story.append(ArrowRow([
        ("声纹分", "在线可得"),
        ("领域分、文本长度", "不读参考答案"),
        ("音频质量、分段证据", "同样只能用推理可见量"),
        ("逻辑回归校准", "学组合，不学偷看标签"),
    ], W, 64, PURPLE_BG, PURPLE))
    story.append(P("图 10  V4。在线特征=推理时官方输入里能算出的量，禁止把参考文本、对错、正负标记喂进去。", "caption"))
    story.append(P(
        "V4 在线约 0.3910 / 0.8987。V4.1 只在灰区触发第二套说话人模型（ERes2NetV2，触发约 29%）："
        "一种略降字符错误率但不显著，一种偏正确拒绝率却伤字符错误率。"
        "V4.2 只在已经接受后做设备名等局部纠正，0.3894 / 0.8987，救不回被拒绝的真命令。"
        "归因：多特征校准优于一条死门槛，但人是谁，仍然主要靠同一个骨干。",
        "body",
    ))

    story.append(P("6.5  V5  后置硬拦截，成为正式安全基线", "h2"))
    story.append(ArrowRow([
        ("V4 校准决策", "先决定听不听"),
        ("听写得到长句", "文本长度可见"),
        ("硬规则拦截", "字多且分段声纹弱则清空"),
        ("并入保守文本整理", "V12-V14 进入冻结口径"),
    ], W, 64, RED_BG, RED))
    story.append(P(
        "图 11  V5 核心规则：文本长度不少于 11 个字，且分段声纹均值不高于 0.28，则清空。"
        "直觉是：又长又不像目标人的句子，经常来自干扰人或听写胡编。",
        "caption",
    ))
    story.append(metric_row([
        ("冻结字符错误率", "3748/9512 = 0.3940"),
        ("冻结正确拒绝率", "441/474 = 0.9304"),
        ("正样本接受 / 误拒", "1052 / 312"),
        ("负样本误接受", "33"),
    ], W))
    story.append(Spacer(1, 2 * mm))
    story.append(P(
        "归因：V5 牺牲一部分正样本，换来明显更高的正确拒绝率，成为仓库正式默认。"
        "后来核对：312 条误拒里约 287 条在最后这条文本硬门之前就已经被声纹/领域决策挡掉。"
        "因此「打开 V5 最后一道硬门」只能救很少；真正的问题仍是目标人身份判断。正式入口至今未改。",
        "body",
    ))

    # ---- 7 V6-V23 ----
    story.append(PageBreak())
    story.append(P("7  第二段 V6-V23：规则、后处理、效率与合规", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "这一段问：不换架构，只靠更聪明的规则、文本整理和运行优化，能不能继续提高？"
        "答案是能拿到小改进，但解决不了认错人。",
        "body",
    ))
    story.append(P("7.1  决策规则类：V6、V9、V11", "h2"))
    story.append(GridCards([
        ("V6 期望效用路由", "在 V5 已接受样本上再学保留或拒绝，把两类代价写入目标。", "0.4232 / 0.9262  学会了多拒绝，没学会保护正样本。不上线。"),
        ("V9 槽位完整度", "检查设备、动作、数值是否像一条完整家居指令，像拼接或胡编就清空。", "0.4015 / 0.9367  负样本也会说完整命令。像不像指令不等于是谁说的。"),
        ("V11 声学统计融合", "能量、频谱、语速代理与声纹一起送进逻辑回归。", "0.4090 / 0.9283  低层统计不会自动变成身份。折外结果差于 V5。"),
    ], W, cols=3, row_h=96, fills=[RED_BG, ORANGE_BG, RED_BG], strokes=[RED, ORANGE, RED]))
    story.append(P("图 12  三条规则路线。共同归因：还在重组已有特征，没有新增「这是谁」的观测。", "caption"))

    story.append(P("7.2  文本后处理：V12-V14（并入冻结 V5）", "h2"))
    story.append(ArrowRow([
        ("V12 格式清理", "只动已接受文本"),
        ("V13 数字写法统一", "阿拉伯数字与中文数字"),
        ("V14 设备与动作纠正", "保守、局部"),
        ("并入 V5 冻结口径", "正确拒绝率不变"),
    ], W, 62, GREEN_BG, TEAL))
    story.append(P(
        "图 13  不碰身份门的文字整理。字符错误率从约 0.3956 降到冻结的 0.3940，正确拒绝率保持 0.9304。"
        "归因：低风险、可解释，值得保留；它救不回被拒绝的真命令，也挡不住「像真指令」的干扰人。",
        "caption",
    ))

    story.append(P("7.3  增强、滑窗预检与效率：V7、V8、V10、V15-V22", "h2"))
    story.append(simple_table(
        ["版本", "想解决什么", "结果", "归因"],
        [
            ["V7 滑窗目标证据", "0.8 秒窗看人在不在", "仅冒烟试跑，无成绩", "正负分数都饱和，不能写成检测已有效"],
            ["V8 目标人提取预检", "按注册人抽声音，不是盲拆", "当时无许可清楚的离线权重", "分开两人与抽出指定人是两件事"],
            ["V10 运行审计", "统一计时与显存口径", "无新质量模型", "为以后诚实比效率"],
            ["V15 条件降噪", "只对少数高风险条增强", "0.3925 / 0.9304，只触发 6 条", "覆盖太低，不是身份方案"],
            ["V16 特征缓存", "缓存时长与质量特征", "指标不变", "端到端仍卡在听写和声纹"],
            ["V17 难度分桶", "标难易，不改输出", "分析工具", "不是提交版本"],
            ["V18 少算短窗", "按难度减计算", "理论节省约 0.19%", "不值得改正式链"],
            ["V19 困难增强", "难例用更强增强", "音色保留率仅 0.39", "增强可能把目标音色改坏"],
            ["V20 简单样本快走", "跳过高成本模块", "理论全局节省约 1.3%", "覆盖太低"],
            ["V21 集成前三门", "想拼成完整方案", "依赖均未过门", "正确停止，未做假完整方案"],
            ["V22 合并计算", "减少重复加载", "研究加速 2%-9%", "不能冒充官方逐条推理"],
        ],
        W, [1.15, 1.4, 1.5, 1.7],
    ))
    story.append(P("表 1  效率与增强路线。它们有工程价值，但质量平面几乎不动。", "caption"))

    story.append(P("7.4  V23  合规：假装看不到类别", "h2"))
    story.append(ArrowRow([
        ("打乱、混合清单", "文件夹改成无意义名"),
        ("不读目录类别", "与隐藏测试集一致"),
        ("每次听写重置随机", "输出可复现"),
        ("1838 条对齐检查", "编号不错位"),
    ], W, 62, BOX_BG, NAVY2))
    story.append(P(
        "图 14  V23。结果 0.3928 / 0.9283，内容错位 0 条。这是合规工程成绩，不是新门槛。"
        "它证明系统不会靠文件名、目录或顺序偷看正负样本。",
        "caption",
    ))

    # ---- 8 V24-V32 ----
    story.append(PageBreak())
    story.append(P("8  第三段 V24-V32：换认字器、补身份门、目标人提取", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "这一段终于碰到「听写上限」和「身份门统计」两件硬事。FireRed 证明认字有明显潜力；"
        "公开的目标说话人提取，则大多卡在许可证、输入契约或误放。",
        "body",
    ))
    story.append(P("8.1  V25  换听写，以及「个人语音活动检测」", "h2"))
    story.append(TwoColBoxes(
        ("换听写后端", "并行识别原音频正样本约 0.400，SenseVoice 约 0.410。放回 V5 旧门后并行识别反而到 0.422。旧门和新文本分布不匹配。"),
        ("个人语音活动检测", "本意学「命令里有没有注册的那个人」。最好点召回在 1% 误放时只有约 0.21。对的注册和错的注册，分数几乎一样。"),
        W, 92,
    ))
    story.append(P("图 15  V25。归因：模型学会了「有人在说话」，几乎没学会「是不是目标人」。不上线。", "caption"))

    story.append(P("8.2  V27a  FireRed：认字突破，被旧拒识掩码锁死", "h2"))
    story.append(ArrowRow([
        ("全部正样本原音频", "FireRed 错字 2887"),
        ("相对 V5 绝对改善", "约 9.05 个点"),
        ("但只用在 V5 已接受的 1052 条", "312 条误拒仍强制为空"),
        ("最终约 0.3789 / 0.9304", "RR 不变，CER 只动一截"),
    ], W, 68, GREEN_BG, TEAL))
    story.append(P(
        "图 16  V27a。FireRed 是中文识别引擎。若不加身份门、几乎给所有负样本也写字，正确拒绝率会掉到约 0.002，不能单独提交。",
        "caption",
    ))
    story.append(P(
        "关键归因：大约十小时推理后收益仍有限，不是 FireRed 不够强，而是 V5 的拒绝名单把候选空间锁死了。"
        "后面凡是「保留 V5 硬门、只在已接受分支换模型」的版本，都撞上同一块天花板。",
        "body",
    ))

    story.append(P("8.3  V27b 至 V27v：23 条候选为何全部不上线", "h2"))
    story.append(GridCards([
        ("认字替换", "V27a FireRed", "听写变强，旧拒绝名单不动。效率与损益门未过。"),
        ("盲拆再选轨", "V27b 双轨 + 声纹选轨", "目标人单独说话时错字反而变差。分开不等于更好认。"),
        ("身份统计门", "滑窗、队列归一、隐马尔可夫", "人在场时能分开，人缺席时误放压不到 1%。"),
        ("目标人提取", "十余个公开系统", "许可、权重、麦克风数、要视频、要正负两条注册，对不上赛题。"),
    ], W, cols=2, row_h=72))
    story.append(P("图 17  23 条候选的四类失败。权威结论：公开候选搜索用尽，保持 V5。", "caption"))
    story.append(simple_table(
        ["卡住的类型", "代表", "人话解释"],
        [
            ["身份证据不够稳", "滑窗、队列归一、隐马尔可夫", "能感觉到「有点像」，但缺席时误放的统计上界过不了 1%"],
            ["盲拆不是指定人", "MossFormer2、音视频分离", "能出两路声音，不能用一条唤醒音频指定听谁；有的还要嘴唇视频"],
            ["输入契约不对", "正负双注册、六麦克风、关键词音素", "赛题只有单通道、一条唤醒音频"],
            ["来源封不住", "无许可、网盘权重、无固定版本哈希", "机制再好听也不能进正式比赛包"],
        ],
        W, [1.2, 1.5, 2.4],
    ))
    story.append(P(
        "代表性的外部校准点：独立测试上目标在场约 31/32，目标缺席误放 1/64。只因经验误放高于 1% 被否；"
        "64 条本身也不足以稳定证明 1%。问题从「有没有模型」变成「误放的统计证据够不够」。",
        "body",
    ))

    story.append(PageBreak())
    story.append(P("8.4  V28  三种把 FireRed 接进系统的方法", "h2"))
    story.append(ArrowRow([
        ("守门对照", "V5 接受才用 FireRed\n拒绝仍为空"),
        ("有条件救援", "身份门通过才救 V5 拒绝"),
        ("全部门控", "不继承 V5 名单\n门通过才输出"),
        ("外部复杂场景召回不足", "约 0.77，低于 0.90 目标"),
    ], W, 72, ORANGE_BG, ORANGE))
    story.append(P("图 18  V28 预注册的三条接法。全部门控才是拿走约 9 个点听写潜力的高收益路，也最危险。", "caption"))
    story.append(P(
        "外部用窗口最大分做门：干净目标召回约 0.97，复杂目标约 0.77，缺席误放 3/640，误放上界约 0.012。"
        "开发集上一个接法新增 22 个误接受，只少 77 个错字，综合质量变差。"
        "归因：只靠一条声纹聚合分，无法同时罩住复杂目标和极低误放。V28 扩展门后来正式不上线。",
        "body",
    ))
    story.append(P("8.5  V29-V32  对齐唤醒词、相对选轨、波形变好不等于分变好", "h2"))
    story.append(GridCards([
        ("V29 先对齐唤醒词再注册", "避免整段唤醒被别人污染。复杂场景召回约 0.23。FireRed 对误拒正样本有价值，但对误拒负样本 15/15 都非空。", "听写不是瓶颈，可靠「人在不在」才是。"),
        ("V30 分开后再按音色选轨", "相对选轨可行，开放集误放仍高。全部救援把正确拒绝率打到 0.19。事后神谕选句能到约 0.185 / 0.930，只表示池子上限。", "分离轨有时比原音频更难认，因为有伪影。"),
        ("V31 只谨慎救援拒绝分支", "几个联合开发点均未过替换门。研究范围收缩到「救拒绝」，而不是推翻整条链。", "保留 V5 已接受分支是理性的。"),
        ("V32 干净房间目标人提取", "分离指标提升约 2.6 分贝，归属准确约 0.84，缺席误放约 0.11。开发集听写没有净益。", "波形变好不等于字符错误率与正确拒绝率变好。"),
    ], W, cols=2, row_h=100))
    story.append(P("图 19  V29-V32。共同结论：候选池里有好句子，系统仍不知道何时该选、何时该空。", "caption"))

    # ---- 9 V33-V39 ----
    story.append(PageBreak())
    story.append(P("9  第四段 V33-V39：文字投票与大模型选句", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "这一段假设：多个听写结果投票，或让大模型挑一句更像家居指令的，也许能接近池子上限。"
        "结果证明：文字层看不到音色。",
        "body",
    ))
    story.append(P("9.1  V33  多候选投票", "h2"))
    story.append(TwoColBoxes(
        ("最小平均编辑距离", "在多句里选「跟其他句平均差别最小」的一句。直觉是共识更可靠。全候选约 0.4065 / 0.9304。"),
        ("逐字对齐投票", "把多句对齐后每个位置投票。全候选约 0.3955 / 0.9304。核心候选高度相关时，投票退化成 V5。"),
        W, 88,
    ))
    story.append(P("图 20  投票。归因：多个模型常在同一身份错误上一起错。文字只能在已有句子之间折中，补不回缺失的目标人。", "caption"))

    story.append(P("9.2  V35-V37  大模型只看句子、不看声音", "h2"))
    story.append(ArrowRow([
        ("V35 过严提示", "只在 V5 门内二选一\n语言偏好改坏了原句\n约 0.4217 / 0.9304"),
        ("V36 匿名两候选", "说明是家居场景\n不透露哪句来自谁\n约 0.3767 / 0.9304"),
        ("V37 语义+声学救援", "像指令且声学较高才救\n少 10 个错字、多 4 次误放"),
        ("共同上限", "V5 的 312 条空输出\n大模型看不见人是谁"),
    ], W, 78, PURPLE_BG, PURPLE))
    story.append(P(
        "图 21  大模型选句。V36 证明它能改善「哪句更像家居指令」；V37 证明「像指令」救不了认人。"
        "负样本同样会被听成「打开智能灯」。两句都像命令时，模型没有音色可以投靠。",
        "caption",
    ))
    story.append(P("9.3  V38-V39  连续窗过严，同集拟合不能当成绩", "h2"))
    story.append(P(
        "V38 要求两套说话人模型连续三窗都同意人在场，外部覆盖只有约 3.5%，过严。"
        "放宽到两窗后，开发集只触发 1 条，还把正确参考改成无关句。不上线。",
        "body",
    ))
    story.append(P(
        "V39 在开发集上搜提示词，最好约 0.3603 / 0.9262，已属看过开发集再选规则。"
        "再用大模型隐藏向量在开发集上训练一个小分类头：五折约 0.3726 / 0.8924；"
        "同一份开发集训练又测试可到约 0.1914 / 1.0，接近事后神谕 0.185 / 1.0。"
        "归因：容量足够，泛化没证明。同集拟合绝对不能当隐藏测试集预期。",
        "body",
    ))

    # ---- 10 V40-V41 ----
    story.append(PageBreak())
    story.append(P("10  第五段 V40-V41：唤醒选轨与音色追踪", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "到这里，任务被重新写清楚：声学系统负责「是谁」，语言模型只在过门之后挑句子。"
        "V40 是设计，没有成绩。V41 把设计做成了追踪器。",
        "body",
    ))
    story.append(P("10.1  V40  完整链路应该长什么样", "h2"))
    story.append(ArrowRow([
        ("唤醒也先分离", "避免锚点污染"),
        ("谁说出了唤醒词", "锁定目标轨"),
        ("命令短窗双轨", "逐窗提取音色"),
        ("跨窗跟住目标人", "重建或判缺席后再听写"),
    ], W, 66, BOX_BG, NAVY2))
    story.append(P("图 22  V40 设计。大模型被放回「只选文字编号，不翻转拒识」。", "caption"))

    story.append(P("10.2  V41  外部很强，开发集负样本对不上", "h2"))
    story.append(simple_table(
        ["子版本", "做法", "代表结果", "判断"],
        [
            ["初版", "多窗统计学生在不在", "A：0.3864 / 0.9198", "综合质量未超 V5"],
            ["V41b", "中文外部双骨干追踪", "召回 0.9958，误放 0.0025", "很强，但还不是 CER/RR"],
            ["V41c", "较宽的双轨门接入 A", "0.3120 / 0.7511", "正负一起放行"],
            ["V41d", "退回保守救援", "0.3862 / 0.9156", "安全但收益太小"],
            ["V41e", "只用说出唤醒词的轨做注册", "外部召回 0.978，误放 0.004", "内容选轨比整段唤醒更合理"],
            ["V41f", "内容选轨门接入 A", "0.3590 / 0.9051", "每误放只换 27.8 字，低于安全线"],
            ["V41g", "71 维外部线性声学头", "外部 2394/2400 召回、0/1200 误放；A：0.3164 / 0.7363", "外部过关，域差不上线"],
        ],
        W, [0.7, 1.5, 1.9, 1.2],
    ))
    story.append(Spacer(1, 2 * mm))
    story.append(Callout(
        "V41g 是当前最强的外部信号，也是最清楚的域差反例。48 名全新说话人、3600 条外部样本上几乎不误放；"
        "同一套门接到开发集，正确拒绝率掉到 0.736，每个新误接受只换回约 8 个错字。"
        "开发集被 V5 拒绝的负样本，模型仍给出很高的「人在」概率。说明外部「目标缺席」造得太干净，没有覆盖家里那种强语义、角色模糊的负样本。",
        W, RED_BG, RED,
    ))

    # ---- 11 current pipeline ----
    story.append(PageBreak())
    story.append(P("11  现网提交链：双轨分离、第三档门、选句与空拒救援", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "测试集 B 走隔离提交包。目录名沿用登记路径，当前声学门是第三档、阈值 0.45。"
        "仓库正式脚本仍是 V5，用作一键回退。下面这张图是 08-29 工作入口，不是隐藏测试集成绩。",
        "body",
    ))
    story.append(CurrentPipeline(W))
    story.append(P(
        "图 23  现网五段。MossFormer2=固定双人分离（2024）。CAM++ / ERes2NetV2=两套中文声纹。"
        "第三档门=余弦相似度 0.45。缓存回放含双尺度唤醒对照；在线运行时尚未写入该对照。",
        "caption",
    ))
    story.append(P("11.1  从裸门到缓存选句，数字怎么走过来", "h2"))
    story.append(simple_table(
        ["口径", "字符错误率", "正确拒绝率", "误接受", "错字", "等权质量分"],
        [
            ["正式 V5", "0.3940", "0.9304", "33", "3748", "0.7682"],
            ["裸第三档门", "0.3116", "0.9367", "30", "2964", "0.8126"],
            ["第一档门（过宽）", "0.2173", "0.7827", "103", "-", "不可提交"],
            ["第四档门", "0.2653", "0.8987", "48", "-", "正确拒绝率低于 0.90"],
            ["08-28 缓存冻结", "0.2034", "0.9072", "44", "1935", "0.8519"],
            ["08-29 空拒救援缓存", "0.1963", "0.9072", "44", "1867", "0.8554"],
        ],
        W, [1.4, 0.9, 0.9, 0.7, 0.7, 0.9],
    ))
    story.append(P(
        "表 2  全部是开发集 A。裸第三档门被选作提交声学门，因为正确拒绝率过了 0.90，而更宽的门没有。"
        "之后的提升来自选句与填空，不是把 0.45 再拧一圈。",
        "caption",
    ))
    story.append(P("11.2  08-29 空拒救援：只换注册、命令轨冻结", "h2"))
    story.append(ArrowRow([
        ("原门控分为空", "低于 0.36 的硬伤空"),
        ("短窗能量重做注册", "命令轨保持不变"),
        ("新注册分至少 0.45", "且领域分至少 0.55"),
        ("挡住空调温度模板", "以及「我想听」却无「播放」"),
    ], W, 68, GREEN_BG, TEAL))
    story.append(P(
        "图 24  空拒救援。填了 10 条正样本空输出，少 68 个错字，误接受仍 44。"
        "若不过滤模板，误接受会到 53。双尺度唤醒对照仍未进入在线运行时，线上字符错误率可能略差于缓存。",
        "caption",
    ))
    story.append(P(
        "在线全量开发集逐条推理曾停在 15/1838，未封存，不能当完成成绩。"
        "缓存用的是已封存原型库；在线是当场聚类加短窗能量选轨，两者会有差别。",
        "body",
    ))
    story.append(P("11.3  08-28 起已经停过、不要当没做过的切入点", "h2"))
    story.append(simple_table(
        ["切入点", "现象", "决定"],
        [
            ["声纹切段后再听写", "覆盖范围内错字 913 升到 934", "停止"],
            ["会议式目标听写（自制掩码）", "中文探针乱码", "停止"],
            ["混音大模型听写、转写兼分离", "质量不升或不可用", "停止"],
            ["换另一套声纹骨干", "综合质量下降", "停止"],
            ["用语义把已接受句清空以抬拒绝率", "误拒暴涨", "停止"],
            ["关掉灰区填空来抬拒绝率", "误拒暴涨，质量下降", "停止"],
            ["1.2 秒唤醒注册加长", "后续步骤已停", "停止"],
        ],
        W, [1.6, 1.8, 0.7],
    ))

    # ---- 12 next ----
    story.append(PageBreak())
    story.append(P("12  已停路线归因总表与下一步切入点", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P("12.1  用一句话回收全部版本", "h2"))
    story.append(simple_table(
        ["路线族", "版本", "它们共同证明了什么"],
        [
            ["静态/动态声纹门", "V1-V5", "能交付，能拒识；硬门提高拒绝率，救不了认错人"],
            ["规则与文本整理", "V6-V14", "整理已接受句子有小收益；「像指令」不能当身份"],
            ["增强与效率", "V15-V22", "覆盖低或会伤音色；研究加速不等于官方逐条效率"],
            ["合规盲测", "V23", "不靠目录名偷看，必须保持"],
            ["换听写", "V25a、V27a", "FireRed 有约 9 个点潜力，被旧拒绝名单锁死"],
            ["公开目标人提取", "V26-V27、V32", "许可、契约、误放，三条里总有一条卡住"],
            ["聚合身份门", "V28、V38", "窗口最大分过不了复杂召回与极低误放"],
            ["文字投票与大模型", "V33-V39", "能选更通顺的字，不能判是谁在说"],
            ["外部追踪器", "V40-V41", "外部可以极强，比赛负样本分布不同"],
            ["双轨提交链", "第三档门+选句", "开发集质量分到约 0.855；池顶错句和硬伤空仍在"],
        ],
        W, [1.2, 1.1, 2.8],
    ))
    story.append(P("12.2  现在还差什么（对照，不是承诺）", "h2"))
    story.append(P(
        "若把榜上约 0.13 / 0.96 理解成等权质量分约 0.90，当前缓存 0.855 大约还差 0.045。"
        "粗算：在误接受不增加的前提下，还需要把池子里听错的大约 150 条听对（约 439 字），并继续消化硬伤空输出。"
        "再拧门或再选一次句，到不了这一档。",
        "body",
    ))
    story.append(GridCards([
        ("不要再做的", "全量再换一套盲拆骨干；用开发集标签搜门槛；把大模型当拒识器；无过滤地用混音听写挑战已接受句。", "这些都已有停止证据。"),
        ("值得做的切入点", "只在灰区或重叠时，触发许可清楚、单条唤醒注册的目标人提取；失败则退回现网 FireRed。", "覆盖硬伤空和池顶错句，而不是改 0.45。"),
        ("必须守住的底", "正确拒绝率不低于 0.90（误接受不超过 47）；单条失败回退 V5；不改仓库正式默认脚本。", "开发集过关仍不是隐藏测试集。"),
    ], W, cols=3, row_h=108, fills=[RED_BG, GREEN_BG, GOLD_BG], strokes=[RED, TEAL, ORANGE]))
    story.append(P("图 25  下一步切入点放在「指定人提取」，不是再挖文本池。公开音视频提取模型不能拿来当纯音频注册用。", "caption"))
    story.append(P(
        "2023 年以来公开系统把「听指定的人」分成四类：盲拆后选轨（现网已做）；注册音频进入分离网的目标人提取（许可干净的开箱权重几乎没有）；"
        "帧级掩码进入听写的目标人识别（自制掩码中文乱码，已停）；端到端个性化听写（无可进包的微调）。"
        "因此下一处改动应是灰区才触发的注册条件提取，并且失败必须退回现网，而不是替换整条链。",
        "body",
    ))

    # ---- 13 glossary ----
    story.append(PageBreak())
    story.append(P("13  术语对照", "h1"))
    story.append(HRule(W, NAVY2, 1.2))
    story.append(P(
        "正文尽量用中文。下表给出必须保留的缩写及其含义，便于对照文献和代码。",
        "body",
    ))
    story.append(simple_table(
        ["说法", "代码或文献里可能见到", "一句话"],
        [
            ["字符错误率", "CER", "正样本错了多少字；空输出按整句删除"],
            ["正确拒绝率", "RR", "负样本保持空的比例；任意非空即误接受"],
            ["等权质量分", "Q / Overall 的质量部分", "0.5×(1-CER)+0.5×RR，不含效率"],
            ["正式方案 V5", "v5_post_block", "仓库默认可回退入口，不得静默替换"],
            ["第三档声纹门", "G3=0.45", "提交包当前声学门槛"],
            ["第一/第四档门", "G1 / G4", "更宽或另一档；开发集上拒绝率不合适"],
            ["灰区", "gray zone", "0.42 到 0.45，分数暧昧时允许填空"],
            ["双尺度唤醒对照", "W2", "2 秒与 1 秒窗对照；缓存有，在线未写入"],
            ["只换注册的空拒救援", "empty U1 rescue", "命令轨冻结，重做短窗注册"],
            ["说话人确认模型", "CAM++ / ERes2NetV2", "把声音压成向量再比像不像"],
            ["中文识别引擎", "FireRed / SenseVoice / Paraformer", "把音频写成字；FireRed 潜力最大"],
            ["固定双人分离", "MossFormer2", "输出轨甲轨乙，不读唤醒是谁"],
            ["目标人提取", "TSE", "按注册人从混音里抽那个人"],
            ["目标人听写", "TS-ASR", "听写时就条件在目标人上"],
            ["注册音色", "enrollment", "用唤醒音频建立「听谁」的锚点"],
            ["不上线", "NO_GO / STOP", "证据未过门，不是白做"],
            ["证据收据", "receipt", "防覆盖的目录索引，不是成绩本身"],
            ["镜像压缩包", "tar 归档", "交付镜像的打包文件"],
            ["失败则换下一方案", "failover 编排", "一条路失败就切已登记的下一方案，不是现场改门槛"],
            ["事后神谕选句", "oracle", "看过答案再挑，只表示上限"],
            ["冒烟试跑", "smoke", "证明能跑，不证明分数"],
            ["开发集 / 隐藏测试集", "Dataset A / B", "A 可开发；B 才是入围依据"],
        ],
        W, [1.35, 1.35, 2.4],
    ))
    story.append(Spacer(1, 4 * mm))
    story.append(P("附录  关键数字再列一次（开发集 A，除非标明外部）", "h2"))
    story.append(simple_table(
        ["项目", "数字", "性质"],
        [
            ["V5 正式冻结", "CER 0.3940，RR 0.9304，误接受 33，误拒 312", "可回退基线"],
            ["FireRed 全部正样本原音频", "CER 0.3035（2887/9512）", "认字潜力，不是可提交系统"],
            ["裸第三档门", "CER 0.3116，RR 0.9367，误接受 30", "提交包声学门的 A 证据"],
            ["08-29 缓存", "CER 0.1963，RR 0.9072，错字 1867，误接受 44，Q 0.8554", "含选句与空拒救援；W2 未进在线"],
            ["V41g 外部", "召回 0.9975，误放 0/1200", "外部 Go"],
            ["V41g 接到 A", "CER 0.3164，RR 0.7363", "域差，不上线"],
            ["榜单对照第一名", "CER 约 0.126，RR 约 0.962", "不是本仓库成绩"],
        ],
        W, [1.3, 2.4, 1.4],
    ))
    story.append(Spacer(1, 4 * mm))
    story.append(Callout(
        "结束语：赛题的根本约束是「认人」与「认字」必须同时成立，而且空输出在正样本上极贵、非空输出在负样本上不可挽回。"
        "V1 到现网的每条路线，都在回答同一个问题的不同切入点。现在已经知道：规则、投票、大模型和再拧门槛，都到了边际。"
        "下一步应把力气放在许可清楚的指定人提取，并继续用正式 V5 托底。",
        W,
    ))
    story.append(P(
        "本文无新推理成绩。数字回溯已封存评估与 08-28/29 活口径。整理日期 2026-08-29。",
        "note",
    ))
    return story


def main() -> None:
    register_fonts()
    global S
    S = styles()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    page_w, page_h = A4
    left = 16 * mm
    right = 16 * mm
    content_w = page_w - left - right

    doc = BaseDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        title="XH-202615 复杂交互场景抗干扰语音指令识别 技术汇报",
        author="voice_recognize 内部整理",
        subject="从 CER/RR 约束到 V1 以来技术路线",
    )
    cover_frame = Frame(left, 18 * mm, content_w, page_h - 36 * mm, id="cover", showBoundary=0)
    body_frame = Frame(left, 16 * mm, content_w, page_h - 30 * mm, id="body", showBoundary=0)
    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[cover_frame], onPage=_cover_page),
        PageTemplate(id="body", frames=[body_frame], onPage=_header_footer),
    ])
    story = build_story(content_w)
    doc.build(story)
    print("PDF", PDF_PATH, "pages", doc.page)


if __name__ == "__main__":
    main()
