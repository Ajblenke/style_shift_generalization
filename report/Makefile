# Builds main.pdf. latexmk is not installed, so the pdflatex and bibtex passes are spelled out.
main.pdf: main.tex refs.bib table_id_ood.tex $(wildcard ../results/figures/*.pdf)
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

.PHONY: clean
clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf
