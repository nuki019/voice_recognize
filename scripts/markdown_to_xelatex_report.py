from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "xh202615_v1_v41_complete_iteration_history_2026-08-18.md"
OUTPUT = ROOT / "output" / "pdf" / "xh202615_v1_v41_complete_iteration_history.tex"


SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def escape_tex(text: str) -> str:
    return "".join(SPECIAL.get(ch, ch) for ch in text)


INLINE_RE = re.compile(r"(`[^`]*`|\*\*[^*]+\*\*)")


def inline_md(text: str) -> str:
    out: list[str] = []
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            out.append(r"\texttt{" + escape_tex(part[1:-1]) + "}")
        elif part.startswith("**") and part.endswith("**"):
            out.append(r"\textbf{" + escape_tex(part[2:-2]) + "}")
        else:
            out.append(escape_tex(part))
    return "".join(out)


def table_columns(count: int) -> list[float]:
    presets = {
        2: [0.23, 0.70],
        3: [0.16, 0.50, 0.27],
        4: [0.13, 0.31, 0.25, 0.24],
        5: [0.07, 0.37, 0.17, 0.14, 0.18],
    }
    return presets.get(count, [0.93 / count] * count)


def parse_table(lines: list[str], start: int) -> tuple[str, int]:
    raw_rows: list[list[str]] = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        raw_rows.append([cell.strip() for cell in lines[i].strip().strip("|").split("|")])
        i += 1
    if len(raw_rows) < 2:
        return inline_md(lines[start]), start + 1
    rows = [raw_rows[0]] + raw_rows[2:]
    ncols = len(rows[0])
    widths = table_columns(ncols)
    spec = "@{}" + "".join(
        rf">{{\raggedright\arraybackslash}}p{{{w:.3f}\textwidth}}" for w in widths
    ) + "@{}"
    header = " & ".join(r"\textbf{" + inline_md(cell) + "}" for cell in rows[0]) + r" \\"
    out = [
        r"\begingroup",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        rf"\begin{{longtable}}{{{spec}}}",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{ncols}}}{{r}}{{\small\color{{Muted}}接下页}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in rows[1:]:
        row = row + [""] * (ncols - len(row))
        out.append(" & ".join(inline_md(cell) for cell in row[:ncols]) + r" \\")
    out.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(out), i


def flush_paragraph(buffer: list[str], out: list[str]) -> None:
    if not buffer:
        return
    text = " ".join(item.strip() for item in buffer)
    out.append(inline_md(text) + "\n")
    buffer.clear()


def markdown_to_tex(markdown: str) -> str:
    lines = markdown.splitlines()
    body: list[str] = []
    paragraph: list[str] = []
    list_env: str | None = None
    in_code = False
    code_lines: list[str] = []
    title_headings_to_skip = 2
    i = 0

    def close_list() -> None:
        nonlocal list_env
        if list_env is not None:
            body.append(rf"\end{{{list_env}}}" + "\n")
            list_env = None

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph(paragraph, body)
            close_list()
            if in_code:
                body.append(r"\begin{ReportCode}")
                for code_line in code_lines:
                    body.append(escape_tex(code_line) + r"\par")
                body.append(r"\end{ReportCode}" + "\n")
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not stripped:
            flush_paragraph(paragraph, body)
            close_list()
            i += 1
            continue

        if stripped == "---":
            flush_paragraph(paragraph, body)
            close_list()
            i += 1
            continue

        image_match = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph(paragraph, body)
            close_list()
            caption, rel_path = image_match.groups()
            filename = Path(rel_path).name
            body.extend([
                r"\begin{figure}[H]",
                r"\centering",
                rf"\includegraphics[width=\textwidth,height=0.50\textheight,keepaspectratio]{{{filename}}}",
                rf"\caption{{{inline_md(caption)}}}",
                r"\end{figure}",
                "",
            ])
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-+", lines[i + 1]):
            flush_paragraph(paragraph, body)
            close_list()
            rendered, i = parse_table(lines, i)
            body.append(rendered)
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            flush_paragraph(paragraph, body)
            close_list()
            level, text = len(heading.group(1)), heading.group(2)
            if title_headings_to_skip > 0:
                title_headings_to_skip -= 1
                i += 1
                continue
            command = {1: "chapter", 2: "section", 3: "subsection", 4: "subsubsection"}[level]
            body.append(rf"\{command}{{{inline_md(text)}}}" + "\n")
            i += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph(paragraph, body)
            close_list()
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip()[1:].strip())
                i += 1
            body.append(r"\begin{InsightBox}")
            body.append(inline_md(" ".join(quote_lines)))
            body.append(r"\end{InsightBox}" + "\n")
            continue

        bullet = re.match(r"^-\s+(.*)$", stripped)
        numbered = re.match(r"^\d+\.\s+(.*)$", stripped)
        if bullet or numbered:
            flush_paragraph(paragraph, body)
            env = "itemize" if bullet else "enumerate"
            if list_env != env:
                close_list()
                body.append(rf"\begin{{{env}}}[leftmargin=2em,itemsep=0.28em,topsep=0.25em]")
                list_env = env
            item_text = (bullet or numbered).group(1)
            body.append(r"\item " + inline_md(item_text))
            i += 1
            continue

        paragraph.append(line)
        i += 1

    flush_paragraph(paragraph, body)
    close_list()

    preamble = r'''% !TEX program = xelatex
\documentclass[11pt,a4paper,openany]{report}
\usepackage[a4paper,top=2.1cm,bottom=2.1cm,left=2.15cm,right=2.15cm,headheight=22pt]{geometry}
\usepackage{fontspec}
\usepackage{xeCJK}
\IfFontExistsTF{Calibri}{\setmainfont{Calibri}}{\setmainfont{TeX Gyre Heros}}
\IfFontExistsTF{Microsoft YaHei}{\setCJKmainfont{Microsoft YaHei}}{\setCJKmainfont{SimSun}}
\IfFontExistsTF{Consolas}{\setmonofont{Consolas}}{\setmonofont{Courier New}}
\setCJKmonofont{Microsoft YaHei}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{bookmark}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{tcolorbox}
\tcbuselibrary{breakable,skins}
\usepackage{setspace}
\usepackage{caption}
\usepackage{float}
\usepackage{microtype}
\graphicspath{{./}}

\definecolor{Navy}{HTML}{223044}
\definecolor{Blue}{HTML}{2563EB}
\definecolor{Teal}{HTML}{0F9D8A}
\definecolor{Red}{HTML}{D4534C}
\definecolor{Muted}{HTML}{627083}
\definecolor{Grid}{HTML}{DCE3EA}
\definecolor{SoftBlue}{HTML}{EEF4FF}
\definecolor{SoftGray}{HTML}{F6F8FB}

\hypersetup{colorlinks=true,linkcolor=Blue,urlcolor=Teal,citecolor=Blue,pdfauthor={XH-202615 项目组},pdftitle={XH-202615 V1-V41 完整迭代历史}}
\setlength{\parindent}{2em}
\setlength{\parskip}{0.35em}
\setstretch{1.27}
\setcounter{tocdepth}{2}
\setcounter{secnumdepth}{-1}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.2}
\captionsetup{font=small,labelfont=bf,labelsep=quad}

\titleformat{\chapter}[display]{\color{Navy}\bfseries\Huge}{\chaptertitlename}{0pt}{\Huge}[\vspace{0.4em}\color{Blue}\titlerule]
\titlespacing*{\chapter}{0pt}{-24pt}{22pt}
\titleformat{\section}{\color{Navy}\bfseries\Large}{\thesection}{0.6em}{}
\titleformat{\subsection}{\color{Teal}\bfseries\large}{\thesubsection}{0.6em}{}
\titleformat{\subsubsection}{\color{Navy}\bfseries\normalsize}{\thesubsubsection}{0.6em}{}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{Muted}XH-202615 复杂交互场景语音识别}
\fancyhead[R]{\small\color{Muted}V1-V41 完整迭代历史}
\fancyfoot[C]{\small\color{Muted}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{Grid}\leaders\hrule height \headrulewidth\hfill}}

\newtcolorbox{InsightBox}{breakable,enhanced,colback=SoftBlue,colframe=Blue,boxrule=0.8pt,arc=2mm,left=4mm,right=4mm,top=3mm,bottom=3mm,fontupper=\large}
\newtcolorbox{ReportCode}{breakable,enhanced,colback=SoftGray,colframe=Grid,boxrule=0.5pt,arc=1.5mm,left=4mm,right=4mm,top=2.5mm,bottom=2.5mm,fontupper=\ttfamily\small}

\begin{document}
\begin{titlepage}
\pagecolor{SoftGray}
\vspace*{1.6cm}
{\color{Blue}\rule{3.2cm}{6pt}}\\[1.2cm]
{\Huge\bfseries\color{Navy}XH-202615\\[0.35cm]复杂交互场景语音识别\par}
\vspace{0.9cm}
{\LARGE\color{Teal}从赛题解读到 V1-V41\par}
\vspace{0.25cm}
{\Large\color{Muted}完整迭代历史、结果与问题归因\par}
\vfill
\begin{tcolorbox}[colback=white,colframe=Grid,boxrule=0.7pt,arc=2mm,left=6mm,right=6mm,top=5mm,bottom=5mm]
\large
汇报对象：非语音识别方向指导教师\\[0.35em]
整理日期：2026-08-18\\[0.35em]
当前正式默认：\texttt{run\_final.ps1 -Profile v5\_post\_block}\\[0.35em]
当前冻结基线：CER 0.394029，RR 0.930380
\end{tcolorbox}
\vspace{1cm}
{\small\color{Muted}说明：本文严格区分正式结果、A 集诊断、外部测试、smoke、oracle 与同集拟合。\par}
\end{titlepage}
\nopagecolor

\pagenumbering{roman}
\chapter*{目录}
\begin{minipage}[t]{0.48\textwidth}
\raggedright\small
\textbf{一页摘要：目前做到哪里了}\\[0.7em]
\textbf{1. 赛题到底要求什么}\\[0.7em]
\textbf{2. CER、RR 和总分怎么理解}\\[0.7em]
\textbf{3. 怎样读本文中的实验数字}\\[0.7em]
\textbf{4. 第一阶段：V1-V5}\\[0.7em]
\textbf{5. 第二阶段：V6-V23}\\[0.7em]
\textbf{6. 第三阶段：V24-V32}\\[0.7em]
\textbf{7. 第四阶段：V33-V39}\\[0.7em]
\textbf{8. 第五阶段：V40-V41}
\end{minipage}\hfill
\begin{minipage}[t]{0.48\textwidth}
\raggedright\small
\textbf{9. 为什么离 oracle 仍然很远}\\[0.7em]
\textbf{10. 当前完整链完成到哪一步}\\[0.7em]
\textbf{11. CER-RR 结果图}\\[0.7em]
\textbf{12. V1-V41 完整版本台账}\\[0.7em]
\textbf{13. 新指标和术语}\\[0.7em]
\textbf{14. 希望导师重点思考的问题}\\[0.7em]
\textbf{15. 下一轮最小闭环}\\[0.7em]
\textbf{16. 最终结论}\\[0.7em]
\textbf{附录 A：主要本地证据来源}
\end{minipage}
\clearpage
\pagenumbering{arabic}
'''
    ending = "\n\\end{document}\n"
    return preamble + "\n".join(body) + ending


def main() -> None:
    markdown = SOURCE.read_text(encoding="utf-8")
    tex = markdown_to_tex(markdown)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(tex, encoding="utf-8", newline="\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
