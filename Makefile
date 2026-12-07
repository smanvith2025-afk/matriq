PYTHON := .venv\Scripts\python.exe

.PHONY: acquire parse merge audit test phase0 all

acquire:
	$(PYTHON) -m matriq.data.acquire

parse:
	$(PYTHON) -m matriq.data.parse_sources

merge:
	$(PYTHON) -m matriq.data.merge_creep_datasets \
		--base data/processed/liu2020_clean.csv \
		--base-map data/processed/liu2020_map.json \
		--extra data/processed/taylor2023_sc_creep_clean.csv \
		--extra-map data/processed/taylor2023_map.json \
		--out data/processed/merged_creep.csv \
		--report data/processed/duplicates_report.csv \
		--internal-report data/processed/internal_matches_report.csv \
		--summary-json results/phase0/merge_summary.json \
		--changelog data/processed/changelog.json

audit:
	$(PYTHON) -m matriq.data.audit_raw
	$(PYTHON) -m matriq.data.prepare_headline

test:
	$(PYTHON) -m pytest -v

phase0: parse merge audit test

# Full reproduction pipeline (expanded in Phases 1-5)
all: phase0
