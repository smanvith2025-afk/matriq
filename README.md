# MATRIQ

**Metallurgy-Audited Machine Learning & Reduced-Order Virtual Creep-Test Lab for Nickel Single-Crystal Superalloys**

> **Current Phase:** Phase 0 — Data Acquisition, Forensic Audit, Merge, and Leakage Analysis.
> Modeling, SHAP auditing, reduced-order physics twin, web application, and external CMSX-6 validation follow in Phases 1–5.

## Repository Layout
```text
matriq/
├── data/
│   ├── raw/            # Downloaded public datasets (git-ignored; see MANIFEST.json)
│   └── processed/      # Standardized tables, merge maps, duplicates report, changelog
├── docs/               # Audit methodology, physics simplifications, decisions log
├── results/            # All generated metrics, figures, and reports (never hand-coded)
├── rules/              # YAML metallurgy rule packs (Phase 2)
├── src/matriq/         # Modular Python package (data, splits, models, audit, fix, uncertainty, physics, cli)
├── tests/              # Automated verification tests
├── app/                # React + Vite + Three.js virtual twin (Phase 4)
├── paper/              # IEEE-format manuscript source (Phase 5)
├── DATA_CARD.md        # Dataset provenance, audit findings, feature justification, risks
├── MODEL_CARD.md       # Model card (populated in Phase 1+)
├── Makefile            # Reproducible build targets (`make phase0`, `make all`)
└── pyproject.toml      # Python packaging and pinned dependencies
```

## Quick Start (Phase 0)
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
python -m matriq.data.acquire
python -m matriq.data.parse_sources
python -m matriq.data.merge_creep_datasets ...
python -m matriq.data.audit_raw
pytest -v
```
See [DATA_CARD.md](DATA_CARD.md) and [docs/DECISIONS.md](docs/DECISIONS.md) for Phase 0 findings.
