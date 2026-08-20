# RRPR 2026 talk deck -- "Beating the Style Detector".
#
#   make          build main.pdf
#   make qr       regenerate figures/qr_github.png (needs python `qrcode`)
#   make clean    remove latexmk build products (keeps main.pdf)
#   make distclean  also remove main.pdf

LATEXMK ?= latexmk
PYTHON  ?= python3

.PHONY: all qr clean distclean

all: main.pdf

main.pdf: main.tex $(wildcard figures/*)
	$(LATEXMK) -pdf -interaction=nonstopmode main.tex

qr:
	$(PYTHON) generate_qr.py

clean:
	$(LATEXMK) -c main.tex

distclean:
	$(LATEXMK) -C main.tex
