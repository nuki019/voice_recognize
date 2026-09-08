# -*- coding: utf-8 -*-
"""导出 HTML 路线图为 PDF 图，再用 XeLaTeX 编译汇报。"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from html_report_figures import FIGURES, gallery_html  # noqa: E402

FIG_DIR = ROOT / "output" / "pdf" / "figures"
HTML_GALLERY = ROOT / "docs" / "xh202615_project_report_figures_2026-08-29.html"
TEX_SRC = ROOT / "docs" / "xh202615_project_report_2026-08-29.tex"
OUT_DIR = ROOT / "output" / "pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
XELATEX = Path(r"C:\Program Files\MiKTeX\miktex\bin\x64\xelatex.exe")


def chrome_print(html: Path, pdf: Path) -> None:
    pdf.parent.mkdir(parents=True, exist_ok=True)
    if pdf.exists():
        pdf.unlink()
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--disable-extensions",
        "--no-first-run",
        "--no-pdf-header-footer",
        "--hide-scrollbars",
        f"--print-to-pdf={pdf}",
        html.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    # Chrome sometimes returns before the file is flushed.
    for _ in range(20):
        if pdf.exists() and pdf.stat().st_size > 1000:
            return
        time.sleep(0.2)
    raise RuntimeError(f"Chrome 未写出 {pdf}")


def crop_pdf(pdf: Path, margin_pt: float = 6.0) -> None:
    import pymupdf

    doc = pymupdf.open(pdf)
    page = doc[0]
    rects: list = []
    for block in page.get_text("blocks"):
        rects.append(pymupdf.Rect(block[:4]))
    for d in page.get_drawings():
        rects.append(d["rect"])
    for img in page.get_images(full=True):
        try:
            rects.append(page.get_image_bbox(img))
        except Exception:
            pass
    if not rects:
        doc.close()
        return
    box = rects[0]
    for r in rects[1:]:
        box |= r
    box.x0 = max(0, box.x0 - margin_pt)
    box.y0 = max(0, box.y0 - margin_pt)
    box.x1 = min(page.rect.x1, box.x1 + margin_pt)
    box.y1 = min(page.rect.y1, box.y1 + margin_pt)
    page.set_cropbox(box)
    tmp = pdf.with_suffix(".crop.pdf")
    doc.save(tmp, deflate=True)
    doc.close()
    tmp.replace(pdf)


def export_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    HTML_GALLERY.parent.mkdir(parents=True, exist_ok=True)
    HTML_GALLERY.write_text(gallery_html(), encoding="utf-8")
    for name, _h, html in FIGURES:
        html_path = FIG_DIR / f"{name}.html"
        pdf_path = FIG_DIR / f"{name}.pdf"
        html_path.write_text(html, encoding="utf-8")
        chrome_print(html_path, pdf_path)
        crop_pdf(pdf_path)
        print("figure", name, pdf_path.stat().st_size)


def compile_tex() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(XELATEX),
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={OUT_DIR}",
        str(TEX_SRC),
    ]
    for i in range(2):
        print("xelatex pass", i + 1)
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = OUT_DIR / "xh202615_project_report_2026-08-29.log"
        if r.returncode != 0:
            print(r.stdout[-4000:] if r.stdout else "")
            print(r.stderr[-2000:] if r.stderr else "")
            if log.exists():
                print(log.read_text(encoding="utf-8", errors="replace")[-4000:])
            raise SystemExit(r.returncode)


def main() -> None:
    export_figures()
    compile_tex()
    pdf = OUT_DIR / "xh202615_project_report_2026-08-29.pdf"
    print("PDF", pdf, "size", pdf.stat().st_size if pdf.exists() else 0)


if __name__ == "__main__":
    main()
