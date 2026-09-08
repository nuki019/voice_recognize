# -*- coding: utf-8 -*-
"""Generate a judge-facing, paper-style 参赛方案说明 PDF. A diagnostics are not Dataset B."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib.colors import Color, HexColor, white, black
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Flowable,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pdf"
PDF_PATH = OUT_DIR / "xh202615_method_statement_2026-09-04.pdf"
SUBMIT_PDF = ROOT / "submission" / "r2g4_track" / "doc" / "参赛方案说明.pdf"
MANIFEST = ROOT / "submission" / "r2g4_track" / "doc" / "doc_manifest.json"
FIG_DIR = OUT_DIR / "figures"
ASSETS_FALLBACK = Path(
    r"C:\Users\wfy\.cursor\projects\c-Users-wfy-Desktop-voice-recognize\assets"
)

FONT_HEI = Path(r"C:\Windows\Fonts\simhei.ttf")
FONT_SONG = Path(r"C:\Windows\Fonts\STZHONGS.TTF")  # 华文中宋，比华文宋体更黑，接近印刷宋体
FONT_SONG_FALLBACK = Path(r"C:\Windows\Fonts\simsun.ttc")
FONT_TIMES = Path(r"C:\Windows\Fonts\times.ttf")
FONT_TIMES_BD = Path(r"C:\Windows\Fonts\timesbd.ttf")

# 正文黑色；装饰用海军蓝 / 青绿 / 琥珀
INK = black
MUTED = HexColor("#3D4A5C")
NAVY = HexColor("#1B365D")
NAVY2 = HexColor("#2E5A88")
TEAL = HexColor("#1F7A6A")
ORANGE = HexColor("#C56A1A")
LINE = HexColor("#C5D0DC")
PAPER = HexColor("#F7F4EF")
BOX_BG = HexColor("#EEF3F8")
ABS_BG = HexColor("#F3F7FB")
GREEN_BG = HexColor("#E8F4EE")
GOLD_BG = HexColor("#F8F3E6")
RED = HexColor("#A33B3B")


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("Hei", str(FONT_HEI)))
    song = FONT_SONG if FONT_SONG.is_file() else FONT_SONG_FALLBACK
    if song.suffix.lower() == ".ttc":
        pdfmetrics.registerFont(TTFont("Song", str(song), subfontIndex=0))
    else:
        pdfmetrics.registerFont(TTFont("Song", str(song)))
    pdfmetrics.registerFont(TTFont("TimesNew", str(FONT_TIMES)))
    if FONT_TIMES_BD.is_file():
        pdfmetrics.registerFont(TTFont("TimesNew-Bold", str(FONT_TIMES_BD)))
    pdfmetrics.registerFontFamily(
        "Song",
        normal="Song",
        bold="Hei",
        italic="Song",
        boldItalic="Hei",
    )
    _patch_cjk_kinsoku()


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}
    s["kicker"] = ParagraphStyle(
        "kicker", parent=base["Normal"], fontName="Hei", fontSize=9,
        textColor=NAVY2, leading=14, alignment=TA_CENTER, wordWrap="CJK",
    )
    s["title"] = ParagraphStyle(
        "title", parent=base["Normal"], fontName="Hei", fontSize=22,
        textColor=NAVY, leading=32, alignment=TA_CENTER, spaceBefore=4,
        spaceAfter=6, wordWrap="CJK",
    )
    s["subtitle"] = ParagraphStyle(
        "subtitle", parent=base["Normal"], fontName="Hei", fontSize=14,
        textColor=NAVY2, leading=22, alignment=TA_CENTER, spaceAfter=2, wordWrap="CJK",
    )
    s["meta"] = ParagraphStyle(
        "meta", parent=base["Normal"], fontName="Song", fontSize=10.5,
        textColor=MUTED, leading=18, alignment=TA_CENTER, spaceAfter=8, wordWrap="CJK",
    )
    s["abs_lab"] = ParagraphStyle(
        "abs_lab", parent=base["Normal"], fontName="Hei", fontSize=14,
        textColor=NAVY, leading=22, alignment=TA_CENTER, spaceAfter=6, wordWrap="CJK",
    )
    s["abstract"] = ParagraphStyle(
        "abstract", parent=base["Normal"], fontName="Song", fontSize=12,
        textColor=black, leading=20, alignment=TA_JUSTIFY, firstLineIndent=24,
        wordWrap="CJK",
    )
    s["kw"] = ParagraphStyle(
        "kw", parent=base["Normal"], fontName="Song", fontSize=12,
        textColor=black, leading=20, alignment=TA_JUSTIFY, spaceBefore=6,
        firstLineIndent=24, wordWrap="CJK",
    )
    s["h1"] = ParagraphStyle(
        "h1", parent=base["Normal"], fontName="Hei", fontSize=14,
        textColor=NAVY, leading=24, spaceBefore=0, spaceAfter=0, wordWrap="CJK",
        borderPadding=0,
    )
    s["h2"] = ParagraphStyle(
        "h2", parent=base["Normal"], fontName="Hei", fontSize=12,
        textColor=NAVY2, leading=20, spaceBefore=0, spaceAfter=0, wordWrap="CJK",
    )
    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName="Song", fontSize=12,
        textColor=black, leading=20, alignment=TA_JUSTIFY, firstLineIndent=24,
        spaceAfter=0, wordWrap="CJK",
    )
    s["body0"] = ParagraphStyle(
        "body0", parent=base["Normal"], fontName="Song", fontSize=12,
        textColor=black, leading=20, alignment=TA_JUSTIFY, firstLineIndent=24,
        spaceAfter=0, wordWrap="CJK",
    )
    s["caption"] = ParagraphStyle(
        "caption", parent=base["Normal"], fontName="Song", fontSize=10.5,
        textColor=MUTED, leading=18, alignment=TA_JUSTIFY, firstLineIndent=0,
        spaceBefore=4, spaceAfter=10, wordWrap="CJK",
    )
    s["th"] = ParagraphStyle(
        "th", parent=base["Normal"], fontName="Hei", fontSize=10.5,
        textColor=white, leading=16, alignment=TA_CENTER, wordWrap="CJK",
    )
    s["td"] = ParagraphStyle(
        "td", parent=base["Normal"], fontName="Song", fontSize=10.5,
        textColor=black, leading=16, alignment=TA_LEFT, wordWrap="CJK",
    )
    s["tdc"] = ParagraphStyle(
        "tdc", parent=base["Normal"], fontName="Song", fontSize=10.5,
        textColor=black, leading=16, alignment=TA_CENTER, wordWrap="CJK",
    )
    s["ref"] = ParagraphStyle(
        "ref", parent=base["Normal"], fontName="Song", fontSize=10.5,
        textColor=black, leading=18, alignment=TA_JUSTIFY, firstLineIndent=-21,
        leftIndent=21, spaceAfter=2, wordWrap="CJK",
    )
    s["callout"] = ParagraphStyle(
        "callout", parent=base["Normal"], fontName="Song", fontSize=10.5,
        textColor=black, leading=18, alignment=TA_JUSTIFY, firstLineIndent=0,
        wordWrap="CJK",
    )
    s["footer"] = ParagraphStyle(
        "footer", parent=base["Normal"], fontName="Song", fontSize=9,
        textColor=MUTED, leading=12, alignment=TA_CENTER,
    )
    return s


S: dict[str, ParagraphStyle] = {}


def _patch_cjk_kinsoku() -> None:
    """Extend reportlab kinsoku so Chinese closers cannot start a line."""
    extra_start = "，。、；：？！）】》」』’”…·—－,.;:!?)】]}%"
    extra_end = "（【《「『“‘([{"
    import reportlab.lib.textsplit as ts
    import reportlab.platypus.paragraph as para
    if "，" not in ts.ALL_CANNOT_START:
        ts.ALL_CANNOT_START = ts.ALL_CANNOT_START + extra_start
        ts.ALL_CANNOT_END = ts.ALL_CANNOT_END + extra_end
        para.ALL_CANNOT_START = ts.ALL_CANNOT_START


def mix_latin(text: str) -> str:
    """ASCII 词与数字改 Times New Roman，符合中英混排国标。"""
    latin = re.compile(r"[A-Za-z][A-Za-z0-9+\-./_]*|[0-9]+(?:\.[0-9]+)?")
    parts = re.split(r"(<[^>]+>)", str(text))
    out = []
    for part in parts:
        if part.startswith("<"):
            out.append(part)
        else:
            out.append(latin.sub(lambda m: f'<font name="TimesNew">{m.group(0)}</font>', part))
    return "".join(out)


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(mix_latin(str(text).replace("\n", "<br/>")), S[style])


def sup(*nums: int) -> str:
    inner = ",".join(str(n) for n in nums)
    return f'<font name="TimesNew" size="8"><super>[{inner}]</super></font>'


def cell(text: str, center: bool = False) -> Paragraph:
    return Paragraph(mix_latin(str(text)), S["tdc"] if center else S["td"])


def th(text: str) -> Paragraph:
    return Paragraph(mix_latin(str(text)), S["th"])


def fig_path(name: str) -> Path:
    for folder in (FIG_DIR, ASSETS_FALLBACK):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"missing figure {name}")


class HRule(Flowable):
    def __init__(self, width: float, color: Color = NAVY, weight: float = 1.1) -> None:
        super().__init__()
        self.width = width
        self.height = 4
        self.color = color
        self.weight = weight

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self) -> None:
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.weight)
        self.canv.line(0, 2, self.width, 2)


class DualRule(Flowable):
    """海军粗线 + 青绿细线，用于题下与节间分隔。"""

    def __init__(self, width: float) -> None:
        super().__init__()
        self.width = width
        self.height = 8

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        c.setStrokeColor(NAVY)
        c.setLineWidth(1.7)
        c.line(0, 5.2, self.width, 5.2)
        c.setStrokeColor(TEAL)
        c.setLineWidth(0.75)
        c.line(0, 2.2, self.width, 2.2)


class HeadingBar(Flowable):
    """一级/二级标题左侧双色竖条。"""

    def __init__(
        self,
        text: str,
        style: str,
        width: float,
        bar: Color = NAVY,
        accent: Color = TEAL,
        space_before: float = 10,
        space_after: float = 6,
    ) -> None:
        super().__init__()
        self._p = Paragraph(mix_latin(text), S[style])
        self.req_w = width
        self.bar = bar
        self.accent = accent
        self.space_before = space_before
        self.space_after = space_after
        self.width = width
        self._ph = 0.0

    def wrap(self, aw, ah):
        _, h = self._p.wrap(self.req_w - 14, 80)
        self._ph = h
        self.height = self.space_before + h + 4 + self.space_after
        self.width = self.req_w
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        y0 = self.space_after
        bar_h = self._ph + 4
        c.setFillColor(self.bar)
        c.rect(0, y0, 3.6, bar_h, fill=1, stroke=0)
        c.setFillColor(self.accent)
        c.rect(3.6, y0, 2.2, bar_h, fill=1, stroke=0)
        self._p.drawOn(c, 12, y0 + 2)


class AbstractBox(Flowable):
    def __init__(self, body: str, keywords: str, width: float) -> None:
        super().__init__()
        self.width = width
        self.body = Paragraph(mix_latin(body), S["abstract"])
        self.lab = Paragraph("摘　　要", S["abs_lab"])
        self.kw = Paragraph(mix_latin(keywords), S["kw"])
        self.height = 40

    def wrap(self, aw, ah):
        inner = self.width - 30
        _, h0 = self.lab.wrap(inner, 40)
        _, h1 = self.body.wrap(inner, 800)
        _, h2 = self.kw.wrap(inner, 80)
        self.height = 16 + h0 + 4 + h1 + 6 + h2 + 12
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        c.setFillColor(ABS_BG)
        c.setStrokeColor(NAVY)
        c.setLineWidth(0.65)
        c.roundRect(0, 0, self.width, self.height, 3.5, fill=1, stroke=1)
        c.setFillColor(NAVY)
        c.rect(0, 0, 4.2, self.height, fill=1, stroke=0)
        c.setFillColor(TEAL)
        c.rect(4.2, 0, 1.6, self.height, fill=1, stroke=0)
        inner = self.width - 30
        x = 14
        y = self.height - 12
        _, h0 = self.lab.wrap(inner, 40)
        y -= h0
        self.lab.drawOn(c, x, y)
        y -= 4
        _, h1 = self.body.wrap(inner, 800)
        y -= h1
        self.body.drawOn(c, x, y)
        y -= 6
        _, h2 = self.kw.wrap(inner, 80)
        y -= h2
        self.kw.drawOn(c, x, y)


class Callout(Flowable):
    def __init__(self, text: str, width: float, fill: Color = GOLD_BG, border: Color = ORANGE) -> None:
        super().__init__()
        self.text = text
        self.width = width
        self.fill = fill
        self.border = border
        self._p = Paragraph(mix_latin(str(text)), S["callout"])
        self.height = 28

    def wrap(self, aw, ah):
        _, h = self._p.wrap(self.width - 24, 400)
        self.height = h + 16
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        c.setFillColor(self.fill)
        c.setStrokeColor(self.border)
        c.setLineWidth(0.55)
        c.roundRect(0, 0, self.width, self.height, 3.5, fill=1, stroke=1)
        c.setFillColor(self.border)
        c.rect(0, 0, 4.2, self.height, fill=1, stroke=0)
        self._p.drawOn(c, 13, 8)


class PaperFigure(Flowable):
    """Raster figure with a light paper frame; keeps native aspect ratio."""

    def __init__(self, name: str, width: float, max_height: float) -> None:
        super().__init__()
        self.path = fig_path(name)
        with PILImage.open(self.path) as im:
            iw, ih = im.size
        self.nat_w, self.nat_h = iw, ih
        self.req_w = width
        self.max_h = max_height
        self.draw_w = width
        self.draw_h = width * ih / iw
        if self.draw_h > max_height:
            self.draw_h = max_height
            self.draw_w = max_height * iw / ih
        self.width = width
        self.height = self.draw_h + 5

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        x = (self.width - self.draw_w) / 2
        y = 2.5
        c.setFillColor(PAPER)
        c.setStrokeColor(NAVY)
        c.setLineWidth(0.7)
        c.roundRect(x - 1.5, y - 1.5, self.draw_w + 3, self.draw_h + 3, 3, fill=1, stroke=1)
        c.setStrokeColor(TEAL)
        c.setLineWidth(0.45)
        c.roundRect(x - 0.2, y - 0.2, self.draw_w + 0.4, self.draw_h + 0.4, 1.5, fill=0, stroke=1)
        c.drawImage(
            ImageReader(str(self.path)),
            x, y, self.draw_w, self.draw_h,
            preserveAspectRatio=True, mask="auto",
        )


def paper_table(headers: list[str], rows: list[list[str]], width: float, ratios: list[float]) -> Table:
    col_w = [width * r / sum(ratios) for r in ratios]
    data = [[th(h) for h in headers]]
    for row in rows:
        data.append([cell(v, center=(i > 0)) for i, v in enumerate(row)])
    t = Table(data, colWidths=col_w, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("LINEBELOW", (0, 0), (-1, 0), 1.1, TEAL),
        ("LINEBELOW", (0, -1), (-1, -1), 1.15, NAVY),
        ("BACKGROUND", (0, 1), (-1, -1), white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F3F7FB")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]))
    return t


def figure_block(name: str, caption: str, width: float, max_h: float) -> KeepTogether:
    return KeepTogether([
        PaperFigure(name, width, max_h),
        P(caption, "caption"),
    ])


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    if doc.page == 1:
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 6.2 * mm, w, 6.2 * mm, fill=1, stroke=0)
        canvas.setFillColor(TEAL)
        canvas.rect(0, h - 7.4 * mm, w, 1.2 * mm, fill=1, stroke=0)
        canvas.setFillColor(NAVY)
        canvas.rect(0, 0, w, 3.4 * mm, fill=1, stroke=0)
        canvas.setFillColor(TEAL)
        canvas.rect(0, 3.4 * mm, w, 0.95 * mm, fill=1, stroke=0)
    else:
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 11.2 * mm, w, 11.2 * mm, fill=1, stroke=0)
        canvas.setFillColor(TEAL)
        canvas.rect(0, h - 12.3 * mm, w, 1.1 * mm, fill=1, stroke=0)
        canvas.setFillColor(white)
        canvas.setFont("Hei", 9)
        canvas.drawString(20 * mm, h - 7.4 * mm, "XH-202615 参赛方案说明")
        canvas.setFont("TimesNew", 10)
        canvas.drawRightString(w - 20 * mm, h - 7.4 * mm, str(doc.page))
        canvas.setFillColor(NAVY)
        canvas.rect(0, 0, w, 3.4 * mm, fill=1, stroke=0)
        canvas.setFillColor(TEAL)
        canvas.rect(0, 3.4 * mm, w, 0.95 * mm, fill=1, stroke=0)
    canvas.restoreState()


def build_story(W: float) -> list:
    story: list = []

    def h1(text: str) -> HeadingBar:
        return HeadingBar(text, "h1", W, NAVY, TEAL, 12, 8)

    def h2(text: str) -> HeadingBar:
        return HeadingBar(text, "h2", W, NAVY2, TEAL, 8, 6)

    story.append(Spacer(1, 7 * mm))
    story.append(P("揭榜挂帅　·　赛题编号 XH-202615", "kicker"))
    story.append(Spacer(1, 3.5 * mm))
    story.append(P("复杂交互场景的抗干扰语音指令识别技术", "title"))
    story.append(P("参赛方案说明", "subtitle"))
    story.append(P("提交镜像方法设计　·　2026 年 9 月 4 日", "meta"))
    story.append(DualRule(W))
    story.append(Spacer(1, 5 * mm))

    story.append(AbstractBox(
        "智能家居指令识别面对的不是干净的单人听写，而是目标人、干扰人与环境噪声叠在同一条待识别音频里。"
        "赛题约束同时最多两人，但干扰人不必贯穿全段：前窗是甲、后窗可能换成乙。系统必须只把目标人的指令写成字，否则保持空串。"
        "漏写按整句删除计入 CER，多写任意非空文本计入误接受。"
        "本方案把近年目标说话人提取与确认、工业级中文识别收成一条可离线运行的级联："
        "重叠滑窗上的 MossFormer2 分轨、唤醒文本引导的 CAM++ / ERes2NetV2 注册、冻结阈值 0.45 的说话人门控，以及目标轨 FireRed 识别。"
        "针对中英混写唤醒导致的空拒，仅在父假设为空时做拼音再注册；并对过长垃圾串与高拉丁占比输出做清空。"
        "识别侧以 FireRed 为主，仅当输出为空或判定为无效文本时再升采样 SenseVoice / Paraformer，以降低 batch=1 时延且不改门控。"
        "开发集缓存回放诊断为 CER 0.1911、RR 0.9430、等权 Q 0.8760；该数字不是测试集 B。"
        "推理阶段只读取官方输入字段，不读取参考文本与正负类别。",
        "<b>关键词：</b>目标说话人提取；滑窗分轨；说话人确认；中文指令识别；空拒救援；ASR 级联",
        W,
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(Callout(
        "请评委先把本文当作方法说明书，而不是成绩单。文中数字全部来自开发集 A 的缓存回放诊断，"
        "用于说明规则为何如此设计；入围仍以测试集 B 与脚本核查为准。",
        W, GOLD_BG, ORANGE,
    ))

    story.append(h1("1　引言"))
    story.append(P(
        "家居语音助手必须在主人说话的同时，容忍另一人插话和空调噪声。若把整段混音交给通用听写，干扰人的话语会被写成合法指令；"
        "若把门控设得过严，主人的短指令会被整句删除。赛题把这一需求写成可复核的识别任务：每条样本给出唤醒音频、唤醒文本和待识别音频，"
        "系统输出一句中文或空串。唤醒音频用于适配目标人的信道与音色，不要求把唤醒词写成字。正样本只计 CER，"
        "错误拒识按整句删除；负样本只计 RR，任意非空输出即误接受。官方入围权重为 CER 与 RR 各 40%，效率 20%。"
        "同时说话人数上限为两人，但干扰人可以随时间更换，因此分离前端需要为「多干扰人、局部至多两人」预留结构，而不是假设整段只有固定两路。",
        "body0",
    ))
    story.append(P(
        "因此，问题的本质不是把声音听得更准，而是先回答「此刻是不是目标人在说」，再决定写字还是保持静默。"
        f"目标说话人提取把唤醒段当作线索，从混叠中取出主人的声音{sup(1)}。"
        f"时域分离可用 MossFormer{sup(2)} 及其后继 MossFormer2{sup(3)}；"
        f"短时说话人确认可用 CAM++{sup(4)} 与 ERes2NetV2{sup(5)}；"
        f"中文指令可用 FireRedASR{sup(6)}、SenseVoice{sup(7)} 与 Paraformer{sup(8)}，并依托 FunASR 一类工业工具链部署{sup(9)}。"
        "本方案把这些模块收成可离线复现的级联，并用重叠滑窗处理干扰人更替，用只填空的拼音救援处理中英混写唤醒。"
    ))
    story.append(P(
        "图 1 给出任务示意。左侧是官方三输入；中央是目标人与干扰人同时指向同一设备，背景为环境噪声；"
        "右侧对照两种合法输出：写目标指令，或对非目标保持空引号。后文方法均围绕这一画面展开。"
    ))
    story.append(figure_block(
        "fig1_task_setting.png",
        "图 1　任务设定。系统必须从重叠语音中只写出目标人的家居指令，对干扰人与噪声保持静默。"
        "任一时刻最多两人；干扰人可在后续滑窗中被替换，故分离不能只做一次整段两路。",
        W, 70 * mm,
    ))
    story.append(P(
        "本文其余部分如下。第 2 节给出总体架构与四个技术模块；第 3 节说明实现约束与在线信息边界；"
        "第 4 节报告开发集诊断并明确其不是测试集 B；第 5 节收束。"
    ))

    story.append(h1("2　方法"))
    story.append(h2("2.1　总体架构"))
    story.append(P(
        "图 2 是方法总图。信息自左向右变换：官方三输入 → 重叠滑窗 → 窗级分轨与全局聚类 → 目标人注册 → 多引擎识别 → 门控与空拒救援。"
        "设计原则有三。第一，门控阈值在开发阶段冻结，测试集 B 无标签，不得再搜阈值。"
        "第二，父假设一旦非空即冻结，后续救援只填空、不改已写句子。"
        "第三，单条分离、声纹或识别失败时，该条仍须给出可提交的空串或预置回退，禁止半行 JSON 与编号错位。",
        "body0",
    ))
    story.append(figure_block(
        "fig2_system_overview.png",
        "图 2　在线推理总览。第二列用 2 s 窗、1 s 跳的重叠滑窗承接「同时至多两人、干扰人可替换」："
        "窗①目标人与干扰人甲重叠，窗②目标人与干扰人乙重叠，窗③仅目标人。"
        "MossFormer2 在每窗上分出两轨，再跨窗聚类为全局目标轨与干扰轨。其后为注册、识别与阈值 0.45 的决策。",
        W, 82 * mm,
    ))

    story.append(h2("2.2　目标说话人提取与确认"))
    story.append(P(
        f"唤醒与命令音频均按 2 秒窗、1 秒跳切段。这样切，是因为整段里可能先后出现多名干扰人，而任一窗内仍至多两人。"
        f"每个滑窗经 ClearVoice 封装的 MossFormer2{sup(3)}（16 kHz）得到固定两轨；接口长度不足时右端补零，禁止对两轨各自做幅度归一化，以免破坏相对能量。"
        "窗级轨迹再按嵌入相似度聚类为全局轨，并要求邻窗支撑，以抑制只在单窗出现的幽灵轨。跨窗聚类之后，目标人保持一条轨，不同时段的干扰人可以落在不同的干扰轨上。",
        "body0",
    ))
    story.append(P(
        f"注册不依赖「谁是正样本」这一标签。对每条唤醒全局轨做 FireRed{sup(6)} / SenseVoice{sup(7)} / Paraformer{sup(8)} 听写，"
        "用听写与官方唤醒文本的字符覆盖度排序，取覆盖最高且活动时长不少于 0.15 秒的轨作为注册载体。"
        f"该载体的 CAM++{sup(4)} 与 ERes2NetV2{sup(5)} 嵌入均值作为目标音色原型{sup(10)}。覆盖度只比较官方唤醒文本与系统自己的听写，不使用参考指令。"
        "命令侧同样聚类；每条命令轨与注册原型计算两路余弦，取平均得到相似度 s，并以邻窗连续出现次数作为持续支撑。"
    ))

    story.append(h2("2.3　拒识门控与指令识别"))
    story.append(P(
        "图 3 给出在线决策。主门冻结为 s ≥ 0.45。过门后若 s < 0.48 且最长邻窗不少于 4，视为长干扰段，输出空（长邻窗加拒）。"
        "灰区 [0.42, 0.45) 且邻窗不超过 2 时允许填空。过门文本优先目标轨 FireRed；"
        "仅当主识别为空或轨文本被判定为无效（过长循环、拉丁占比过高或领域分过低）时，才升采样 SenseVoice / Paraformer 对照，"
        "并在必要时允许混音 FireRed 挑战（领域分须达到 0.55）。"
        "该「FireRed 优先、按需升采样」调度不改变门控阈值，只减少批大小为 1 时的冗余 ASR 调用。"
        "领域词表是设备与动作的固定先验，不是由开发集标签导出的命令清单。"
        "另对过长垃圾串与高拉丁占比输出做清空，以压低负样本误接受。",
        "body0",
    ))
    story.append(figure_block(
        "fig3_decision_flow.png",
        "图 3　门控与解码流程。菱形为在线规则；青色路径进入 FireRed 写字并在非空后冻结；"
        "珊瑚色路径拒识。主门未过时依次尝试灰区填空、短窗再注册与图 4 的拼音救援。",
        W, 80 * mm,
    ))
    story.append(P(
        "短窗再注册针对原分低于 0.36 的空拒：用更短的有效唤醒窗重新分离注册，"
        "若新分升至 0.45 以上且文本通过命令形态过滤，则填空。它与下一小节的拼音救援串联，但拼音救援只在父输出仍为空时触发。"
    ))

    story.append(h2("2.4　空拒拼音救援"))
    story.append(P(
        "字符覆盖度在中英混写唤醒上会退化。典型例子是官方唤醒文本写 hi colmo，分离轨听写却是「嗨科姆」。"
        "若用拼音覆盖度替换全库注册排序，开发集上已经写对的句子会被误换轨，错字上升——该路线已停止，不再作为排序器写入运行时。",
        "body0",
    ))
    story.append(P(
        "因此采用只升不降的救援，如图 4。父输出非空则加锁，一律不改；仅空拒样本把唤醒轨听写压成紧凑罗马串，"
        "与唤醒文本做编辑相似度后重排。能量过低的第一名若明显弱于第二名则否决。"
        "新配对仍须通过 0.45 的声纹门；灰区可用 SenseVoice CTC 强制对齐分差（阈值 1.0）打破平局。"
        "新命令轨用 FireRed 解码，无效文本不填。这样，救援只触及原本的空输出，不扰动已接受的句子。"
    ))
    story.append(figure_block(
        "fig4_phonetic_rescue.png",
        "图 4　空拒拼音救援。A：只触发空假设；B：拼音重选注册并否决低能轨；"
        "C：CAM++ / ERes2NetV2 再配对且须过 0.45；D：FireRed 解码并过滤无效文本。底栏重申：永不替换非空父假设。",
        W, 70 * mm,
    ))

    story.append(h1("3　实现约束与数据边界"))
    story.append(P(
        "提交形态为隔离 Docker 镜像，iteration 标识为 20260904_eff_asr_cascade。"
        "入口为 demo_run_test.sh 调用 load_model(model_path, device) 与 infer_model(model, device, sample)，"
        "输出仅含样本编号与文本。评测按 batch=1，运行阶段离线，CUDA 不超过 12.4。"
        "本地 3090 子集烟测：加载约 15 秒量级，单条均值时延约 1.14 秒，峰值显存约 8.6 GB，"
        "相对同质量规则下「三引擎齐开」的调度约节省一成时延且子集文本一致；该数字不是官方效率分，也尚未在指定评测卡上复测。"
        "随机种子 20260825。依赖预装于镜像。",
        "body0",
    ))
    story.append(P(
        "赛题允许用开发集 A 做模型开发与优化。本队用 A 理解错误类型、冻结门控与救援规则，并在第 4 节报告诊断。"
        "图 5 给出在线信息边界：可读的只有样本编号、唤醒音频、唤醒文本、待识别音频，以及设备/动作的固定领域先验；"
        "禁止读取参考文本、正负类别、划分与字错率、由 A 标签派生的命令词典，也禁止在无标签的测试集 B 上扫描阈值或运行时联网下载权重。"
    ))
    story.append(figure_block(
        "fig5_inference_boundary.png",
        "图 5　推理阶段信息边界。左侧为官方输入与固定先验；右侧为协议禁止项。"
        "开发集 A 可用于离线开发，但其标签不得进入在线特征或输出守卫。",
        W, 68 * mm,
    ))
    story.append(P(
        "异常、超时或显存失败时，该条输出空串或走预置回退，避免崩溃、半行 JSON 或编号错位。"
    ))

    story.append(h1("4　开发集诊断"))
    story.append(P(
        "表 1 报告本方案在开发集 A 上的诊断口径。正样本 1364 条、负样本 474 条、参考字符 9512。"
        "数字来自与提交规则一致的缓存回放（拼音空拒救援 + 长垃圾串/高拉丁占比清空；关闭易过拟合的三引擎一致填空；无双尺度唤醒）。"
        "在线分离轨与缓存轨不必逐条相同；开发机上在线全量长跑亦曾因唤醒载体失败触发大量单条回退，故表 1 不以该次在线全量计分。"
        "因此这不是在线全量 GPU 成绩，更不是测试集 B。"
        "pair-hash holdout 上同口径等权 Q 约 0.878，仅作过拟合抽查，不是第二套官方成绩，且未证明说话人互斥。",
        "body0",
    ))
    story.append(Spacer(1, 2 * mm))
    story.append(paper_table(
        ["指标", "数值", "说明"],
        [
            ["CER", "1818 / 9512 = 0.1911", "正样本字错率，空拒按整句删除"],
            ["RR", "447 / 474 = 0.9430", "负样本拒识率"],
            ["误接受", "27 / 474", "负样本写出任意非空文本"],
            ["等权 Q", "0.8760", "全开发集 A：0.5×(1−CER)+0.5×RR"],
        ],
        W,
        [1.2, 2.2, 2.8],
    ))
    story.append(P(
        "表 1　本方案在开发集 A 上的诊断（全库 1838 条）。供评委理解当前镜像规则的量级，不得当作测试集 B 或榜单成绩。"
        "另在 pair-hash holdout 子集上同规则 Q 约 0.878，仅作过拟合抽查，不是第二套成绩。",
        "caption",
    ))

    story.append(h1("5　结语"))
    story.append(P(
        "家居指令识别的难点不在「听得更全」，而在「写对的人、保持静默的人」要分得开。"
        "同时至多两人，并不等于整段只有两路：干扰人会换，目标人要贯穿。本方案用重叠滑窗在每个局部混叠上分轨，再跨窗聚成全局说话人轨；"
        "用唤醒文本完成目标人注册；用冻结阈值决定落字还是留空；用只填空的拼音救援与输出清空处理空拒与垃圾串；"
        "用 FireRed 优先的识别调度降低冗余计算。"
        "救援不加锁已写对的句子，门控也不在无标签的测试集上重搜。",
        "body0",
    ))
    story.append(P(
        "评委若核对接线，请以图 2 的六段流程为准；若核对应答边界，请以图 5 为准；若核对数字，请看表 1，并把它读成开发集诊断。"
    ))

    refs = [
        "[1]　Žmolíková K, Delcroix M, Ochiai T, et al. Neural Target Speech Extraction: An Overview. IEEE Signal Processing Magazine, 2023, 40(3): 8-29.",
        "[2]　Zhao S, Ma B. MossFormer: Pushing the Performance Limit of Monaural Speech Separation Using Gated Single-Head Transformer with Convolution-Augmented Joint Self-Attentions. ICASSP, 2023.",
        "[3]　Zhao S, Ma B, Watcharasupat K N, et al. MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation. Interspeech, 2023.",
        "[4]　Wang H, Zheng S, Chen Y, et al. CAM++: A Fast and Efficient Network for Speaker Verification Using Context-Aware Masking. Interspeech, 2023.",
        "[5]　Chen Y, Zheng S, Wang H, et al. ERes2NetV2: Boosting Short-Duration Speaker Verification Performance with Computational Efficiency. 2024.",
        "[6]　Xu K-T, Xie E, Tang K, et al. FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models. arXiv:2501.14350, 2025.",
        "[7]　FunAudioLLM / Tongyi Lab. SenseVoice: Multilingual ASR and Speech Understanding. 2024.",
        "[8]　Gao Z, Zhang S, McLoughlin I, et al. Paraformer: Fast and Accurate Parallel Transformer for Non-Autoregressive End-to-End Speech Recognition. Interspeech, 2022.",
        "[9]　Gao Z, Li Z, Wang J, et al. FunASR: A Fundamental End-to-End Speech Recognition Toolkit. Interspeech, 2023.",
        "[10]　Wang H, Liang C, Wang S, et al. Wespeaker: A Research and Production Oriented Speaker Embedding Learning Toolkit. ICASSP, 2023.",
    ]
    ref_block: list = [h1("参考文献")]
    for line in refs:
        ref_block.append(P(line, "ref"))
    story.append(KeepTogether(ref_block))
    return story


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    register_fonts()
    global S
    S = styles()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SUBMIT_PDF.parent.mkdir(parents=True, exist_ok=True)
    W, H = A4
    left = right = 20 * mm
    top, bottom = 18 * mm, 18 * mm
    doc = BaseDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=left,
        rightMargin=right,
        topMargin=top,
        bottomMargin=bottom,
        title="复杂交互场景的抗干扰语音指令识别技术——参赛方案说明",
        author="参赛团队",
        subject="XH-202615 方法说明",
    )
    frame = Frame(left, 16 * mm, W - left - right, H - 18 * mm - 16 * mm, id="normal")
    cover_frame = Frame(left, 16 * mm, W - left - right, H - 12 * mm - 16 * mm, id="cover")
    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[cover_frame], onPage=_header_footer),
        PageTemplate(id="body", frames=[frame], onPage=_header_footer),
    ])
    story = [NextPageTemplate("body")]
    story.extend(build_story(W - left - right))
    doc.build(story)
    shutil.copy2(PDF_PATH, SUBMIT_PDF)
    digest = sha256_file(SUBMIT_PDF)
    try:
        from pypdf import PdfReader
        pages = len(PdfReader(str(SUBMIT_PDF)).pages)
    except Exception:
        pages = -1
    MANIFEST.write_text(
        json.dumps({
            "schema_version": 1,
            "file": "参赛方案说明.pdf",
            "sha256": digest,
            "format": "PDF",
            "checked_at": "2026-09-04",
            "pages": pages,
            "page_size": "A4",
            "encrypted": False,
            "source_script": "scripts/build_submission_method_pdf.py",
            "figures": [
                "fig1_task_setting.png",
                "fig2_system_overview.png",
                "fig3_decision_flow.png",
                "fig4_phonetic_rescue.png",
                "fig5_inference_boundary.png",
            ],
            "note": "论文体方法说明。镜像 iteration 20260904_eff_asr_cascade。A 诊断（缓存回放）不是 B。",
        }, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "pdf": str(SUBMIT_PDF),
        "pages": pages,
        "sha256": digest,
        "bytes": SUBMIT_PDF.stat().st_size,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
