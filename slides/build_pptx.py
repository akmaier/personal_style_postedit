#!/usr/bin/env python3
"""Render the beamer PDF deck into a PowerPoint, one slide per PDF page.

Each page is rasterised at 200 DPI and placed full-bleed on a 16:9 slide, the
same approach as /Users/maier/Documents/code/AIMedMaier/build_pptx/build_pptx.py.
Neither of the ICPR 2026 decks contains animated GIFs, so no overlay step is
needed here -- the PPTX is a faithful, editable-container copy of the PDF for
venues that will only take PowerPoint (or for a co-author who has to present
from the conference machine).

    python3 slides/build_pptx.py

Writes <deck>.pptx next to main.pdf. Requires pymupdf, Pillow, python-pptx.
"""
from __future__ import annotations

import sys
from pathlib import Path

import fitz
from pptx import Presentation
from pptx.util import Emu

DPI = 200
HERE = Path(__file__).resolve().parent
PDF = HERE / "main.pdf"
OUT = HERE / (sys.argv[1] if len(sys.argv) > 1 else "slides.pptx")
PAGES = HERE / "_pptx_pages"


def main() -> int:
    if not PDF.is_file():
        print(f"no {PDF} -- build the deck first (make)", file=sys.stderr)
        return 1
    PAGES.mkdir(exist_ok=True)

    doc = fitz.open(PDF)
    prs = Presentation()
    # 16:9 at the beamer aspect ratio the FAU theme is set to.
    prs.slide_width = Emu(int(13.333 * 914400))
    prs.slide_height = Emu(int(7.5 * 914400))
    blank = prs.slide_layouts[6]

    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=DPI)
        png = PAGES / f"page_{i:03d}.png"
        pix.save(png)
        slide = prs.slides.add_slide(blank)
        slide.shapes.add_picture(str(png), 0, 0,
                                 width=prs.slide_width, height=prs.slide_height)

    prs.save(OUT)
    print(f"{OUT.name}: {len(doc)} slides from {PDF.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
