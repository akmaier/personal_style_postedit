# Slides — *Beating the Style Detector*

Conference deck for the RRPR 2026 talk on this repository's paper
(`../paper/main.tex`, `../main_arxiv.pdf`).

| | |
|---|---|
| **Talk** | *Beating the Style Detector: Three Hours of Agentic Research on the AI-Text Arms Race* |
| **Authors** | Andreas K. Maier¹, Moritz Zaiss²·¹, Siming Bayer¹ — ¹ Pattern Recognition Lab, FAU Erlangen-Nürnberg; ² Institute of Neuroradiology, University Hospital Erlangen, FAU |
| **Venue** | RRPR 2026 — 6th Workshop on Reproducible Research in Pattern Recognition, in conjunction with ICPR 2026 |
| **When** | Friday, 21 August 2026, 10:30–10:50 (Oral Session 1, talk T1 #1 — the opening talk) |
| **Where** | Room B6, Bâtiment Louis Néel, INSA Lyon, Villeurbanne, France |
| **Format** | 15 min talk + 5 min questions |

## Build

```sh
make            # or: latexmk -pdf main.tex
```

Produces `main.pdf`: **15 slides** (title … thank-you) plus **2 backup
slides** for Q&A, 17 PDF pages in total. There are no beamer overlays, so
one frame is exactly one page and the page count is the slide count.

**Audience.** RRPR is a reproducibility workshop, not a statistics or NLP
venue. The deck states what each result *shows*, not which test produced
it: no unglossed test names or acronyms, and where a term has to stay
(LUAR is a named model; AUC on the detection slide) it carries its gloss
on the slide itself. All numbers are unchanged — de-jargoning touches only
the labels around them.

Regenerate the QR code (points at
`https://github.com/akmaier/personal_style_postedit`) with:

```sh
make qr         # needs the python `qrcode` package
```

## Contents of this directory

- `main.tex` — the deck. All numbers come from `../paper/main.tex`,
  `../REPRODUCTION_REPORT.md` and `../FINAL_ASSESSMENT.md`.
- `styles/`, `template-art/` — the FAU beamer house style, vendored from
  the `AIMedMaier` deck so this directory builds standalone.
- `figures/` — copies of the paper figures used on the slides
  (`fig3_before_after`, `fig8_rmcorr`, `fig9_llm_mimic_vs_human`,
  `fig10_final_assessment`, `fig11_detection`, `fig12b_embedding_tsne`,
  `fig13_adversarial`), the paper's TikZ pipeline diagram
  (`fig1_pipeline_inline.tex`) and the generated `qr_github.png`.
- `generate_qr.py` — QR generator (`qrcode`, `ERROR_CORRECT_M`, pure black
  on white).
