# MATRIQ IEEE Manuscript (`paper/`)

- `matriq_ieee.tex`: Auto-generated IEEEtran conference paper whose every metric is interpolated directly from `results/` JSON files via `python -m matriq.reporting.build_docs`.
- `references.bib`: Verified BibTeX bibliography.
- `figures/`: Self-contained PNG figures (9 files).

Compile with:
```bash
pdflatex matriq_ieee && bibtex matriq_ieee && pdflatex matriq_ieee && pdflatex matriq_ieee
```
