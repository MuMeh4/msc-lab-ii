SVG_DIR := figs/svg
PDF_DIR := figs
OUT_DIR := ../out
MAIN := template
INKSCAPE ?= inkscape
LATEXMK ?= latexmk

SVGS := $(wildcard $(SVG_DIR)/*.svg)
PDFS := $(patsubst $(SVG_DIR)/%.svg,$(PDF_DIR)/%.pdf,$(SVGS))

all: $(PDFS) $(OUT_DIR)/$(MAIN).pdf

$(PDF_DIR)/%.pdf: $(SVG_DIR)/%.svg
	mkdir -p $(PDF_DIR)
	$(INKSCAPE) "$<" --export-type=pdf --export-filename="$@"

$(OUT_DIR)/$(MAIN).pdf: $(MAIN).tex $(PDFS) onlabmacros.tex references.bib
	mkdir -p $(OUT_DIR)
	$(LATEXMK) -pdf -outdir=$(OUT_DIR) -interaction=nonstopmode -halt-on-error $(MAIN).tex

clean:
	$(LATEXMK) -C -outdir=$(OUT_DIR) $(MAIN).tex
	rm -f $(PDFS)

.PHONY: all clean