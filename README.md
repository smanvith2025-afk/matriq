# MATRIQ

[![CI](https://github.com/matriq-project/matriq/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg) ![Frontend: React + Three.js](https://img.shields.io/badge/Frontend-React%20%2B%20Three.js-0284c7.svg) ![Release: v1.0](https://img.shields.io/badge/Release-v1.0-16a34a.svg)

**Metallurgy-Audited Machine Learning & Reduced-Order Virtual Creep-Test Lab for Ni-Based Single-Crystal Superalloys**

MATRIQ predicts isothermal creep rupture life (`log10(life_h)`) of Ni-based single-crystal (SX) superalloys without alloy leakage, explains predictions with exact TreeSHAP, audits learned feature responses against cited metallurgy rules (`rules/nickel_creep.yaml`), repairs non-physical inversions via monotone XGBoost constraints, wraps predictions in cross-conformal intervals and kNN-3 Out-of-Distribution (OOD) detection, and visualizes what those predictions mean mechanically inside a reduced-order 3D turbine-blade virtual creep lab.

> **Honesty & Physics Scope:** MATRIQ's 1D blade and 3-stage Kachanov–Rabotnov creep-curve layer is a **reduced-order, physics-based model (NOT finite-element analysis; blade stretching is illustrative)**. Damage parameters are calibrated to match the ML model's predicted rupture life, so the twin illustrates mechanical implications rather than independently validating ML accuracy.

![MATRIQ Virtual Creep-Test Lab](docs/images/twin_demo_view1.png)

---

## Headline Auto-Generated Results (Verified Directly from `results/`)

All numbers below are populated programmatically by `python -m matriq.reporting.build_docs` from Phases 0–5 JSON artifacts. Unverified slide/Kaggle claims are excluded.

| Benchmark / Audit Check | Measured Result | Key Scientific Takeaway |
| :--- | :---: | :--- |
| **Clean Headline Corpus** | `377` tests / `139` distinct alloys | Deduplicated Liu (2020) + Taylor & Conduit (2023) `sc`; excludes 14 temp anomalies (`1800 F`, `204/315`), 6 bad comp sums, 23 commercial curve rows |
| **Random-Split Leakage (`5x10` CV)** | **84.2%** | Test rows sharing an alloy with training; random CV `R² = 0.763` drops by **`-0.116`** to `0.647` on unseen alloys |
| **Generation-Grouped LOGO (`Gen 1`, `n=105` / `33` alloys)** | `R² = -0.275` (`95% CI [-0.645, -0.054]`) | Standard alloy-grouped CV still understates cross-generation extrapolation (`Gen 3 R² = -0.196`) |
| **Best Alloy-Grouped Models (`5x10` CV)** | `GaussianProcess R² = 0.667` (`RMSE=0.306`) · `MATRIQ Fixed XGB R² = 0.665` (`RMSE=0.310`) | Outperforms `RandomForest (0.572)`, `LarsonMiller_Comp (0.635)`, `Ridge (0.386)`, `LarsonMiller_Pure (0.347)` |
| **Metallurgy Audit (`nickel_creep_v1`)** | `5/6 -> 6/6` rules PASS | Unconstrained XGBoost learns inverted `Mo` (`SHAP = -0.817`, `32.4%` sweep violations) |
| **Monotone Fix (`xgb_fixed_all_rules`, default)** | `0.0%` sweep violations (`SHAP >= +0.93` on all 6) | Small accuracy gain (`R² 0.647 -> 0.665`), **not significant** (`p = 0.443`, Nadeau–Bengio `df=49`): zero accuracy penalty for physical consistency |
| **Cross-Conformal Coverage (`80%` / `90%`)** | **81.8%** (`±2.36×`) / **90.8%** (`±3.54×`) | Validated marginal coverage across held-out alloys (not per-alloy guaranteed; e.g. `Liu2020_Row_88` @ `90.8 h` falls outside 90% interval) |
| **kNN-3 OOD Detection (`p95` threshold `4.06`)** | In-Dist `RMSE = 0.310` vs OOD `RMSE = 0.379` | Flags `4.8%` of evaluations; genuinely separates harder alloys (`R² 0.684 -> 0.513`) |
| **FD Physics Audit (`n` / `Q_app`)** | Fixed XGB median `n=0.92`, `Q=105.3 kJ/mol` | **All 4 ML models flagged outside cited literature bounds** (`n in [5.5, 16.0]`, `Q in [460, 690]`); `LarsonMiller_Comp` closest (`n=4.46`, `Q=384.9`) |
| **Top-3 Error Budget Drivers (`1σ log10 h`)** | `#1` Epistemic `0.3099` · `#2` HT+Repeat `0.2791` · `#3` Repeat `0.1941` | Unmodeled model + heat-treatment uncertainty (`1.90×–2.04×`) dwarfs input measurement errors (`0.035–0.087`) |
| **Blind External Validation (BAM CMSX-6, `n=9+3`, 0 overlap)** | Fixed `R²=-1.521`, `RMSE=0.529` (`6/9` 90% cov) · Unconst `R²=-0.238`, `RMSE=0.371` | All models underpredict this Gen-1 `W=0, Re=0` alloy (`bias=-0.465` fixed) and fail `140 MPa > 1000 h` run-out (`pred=163.0 h`), confirming Gen-1 LOGO & FD slope warnings |

---

## System Architecture

```mermaid
flowchart LR
    D["Public Datasets<br/>Liu 2020 + Taylor 2023"] --> P0["Phase 0: Forensic Merge<br/>& Leakage Audit (377/139)"]
    P0 --> P1["Phase 1: 4 Split Strategies<br/>5x10 Nested CV & Models"]
    P1 --> AU["Phase 2: YAML Rule Pack<br/>TreeSHAP & Sweep Audit"]
    AU --> FX["Monotone XGBoost Fix<br/>+ Cross-Conformal & kNN-3 OOD"]
    FX --> PH["Phase 3: Reduced-Order Physics<br/>Kachanov-Rabotnov, 1D Blade & FD Audit"]
    PH --> TW["Phase 4: React + Three.js Twin<br/>Static Default + Optional FastAPI"]
    FX --> V5["Phase 5: Blind BAM CMSX-6<br/>External Validation (Zero Retrain)"]
```

---

## Quick Start

### 1. Run the Virtual Creep-Test Lab Offline (Default Static Mode — Zero API Needed)
```bash
cd app
npm install
npm run build
npx vite preview --port 4173
```
Open `http://localhost:4173` in any modern browser. **Static Demo (Default)** loads `app/public/data/twin_bundle.json` directly with zero backend dependency.

### 2. Optional Live FastAPI Mode (Custom Alloy & Blade Sliders)
```powershell
# Terminal 1 (from repo root)
.\.venv\Scripts\python.exe -m uvicorn matriq.api.server:app --host 127.0.0.1 --port 8000

# Terminal 2
cd app && npm run dev
```
Switch **Live API Sliders** in the top bar of `http://localhost:5173` to run on-demand predictions, TreeSHAP, conformal/OOD checks, 3-stage curves, and ASTM E139/ISO 204 test protocol exports.

### 3. CLI Usage & Full One-Command Reproduction
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
make all   # Runs Phases 0-5 (parse, merge, CV/SHAP, trust report, physics, static bundle, Vite build, CMSX-6, docs, pytest)

# Audit or fix any CSV with a YAML rule pack:
.\.venv\Scripts\python.exe -m matriq.cli audit --rules rules/nickel_creep.yaml --from-precomputed results/phase1 --out-dir results/phase2
```

---

## Limitations & Honest Scientific Findings

1. **Generation Extrapolation Fails Under LOGO:** Leaving out an entire superalloy generation exposes severe regime shift (**Gen 1 `R² = -0.275`**, `95% CI [-0.645, -0.054]`; **Gen 3 `R² = -0.196`**). Standard alloy-grouped CV (`R² = 0.647`) still overestimates out-of-family extrapolation.
2. **Universal Finite-Difference Physics Audit Flag:** When perturbed in `(T, sigma)`, **all 4 evaluated ML models** fall below cited single-alloy isothermal Norton exponents (`n in [5.5, 16.0]`, Kamaraj 2003 / Bürger 2020) and activation energies (`Q_app in [460, 690] kJ/mol`, Li 2011 / Bürger 2020 / Kamaraj 2003). `xgb_fixed_all_rules` yields median `n = 0.92` and `Q_app = 105.3 kJ/mol` (`3.2%` flat stress steps vs `16.7%` unconstrained).
3. **Blind BAM CMSX-6 Failure Confirmation:** Evaluated strictly with zero retraining on 12 independent tests (`PMC12856624`, `n_true = 6.20`, `kNN-3 = 3.76 <= 4.06`), all models underpredict (`xgb_fixed_all_rules R² = -1.521`, `RMSE = 0.529`, `6/9` 90% coverage; `xgb_unconstrained R² = -0.238`, `RMSE = 0.371`) and miss the `140 MPa > 1000 h` run-out censoring bound (`163.0 h` fixed, `200.9 h` unconstrained). Tree slope compression (`n_imp = 1.53` vs `6.20`) and Gen-1 bias directly match our Phase 1 & Phase 3 diagnostics.
4. **Audit Flags Are Model Diagnostics, Not Per-Row Error Alarms:** Global sweep violations fire on `100.0%` of rows and SHAP-sign opposition achieves only `25.8%` precision vs `25.2%` base rate. Trust signals rely on **cross-conformal intervals** (marginal `~90%` in aggregate, not guaranteed per alloy — e.g. `Liu2020_Row_88` at `90.8 h` falls outside) and **kNN-3 OOD distance**.
5. **Reduced-Order Physics Non-Validation:** The 1D blade (`emergent life = 180.3 h` on demo `Liu2020_Row_116`) is a tapered radial rod (**NOT FEA**) calibrated directly to ML `t_r`.
6. **v1 Scope Exclusions (Openly Documented):** The unverified Kaggle CSV comparison is **omitted/not pursued** for v1 (see `DATA_CARD.md`), and the secondary-material NIMS Creep Data Sheets demo is **skipped for v1 as future work** (the YAML rule-pack engine is material-agnostic by design, demonstrated here on Ni-SX superalloys).

---

## Data Sources & Key References

- **Liu et al. (2020)** — *Acta Materialia* 195, 454–467, DOI `10.1016/j.actamat.2020.05.001` (primary Table S1).
- **Taylor & Conduit (2023)** — *Computational Materials Science* 227, 112265, DOI `10.1016/j.commatsci.2023.112265` / Apollo DOI `10.17863/CAM.92063` (CC BY 4.0).
- **Ávila Calderón et al. (2026)** — *Data in Brief*, DOI `10.1016/j.dib.2025.112436`, `PMC12856624`, Zenodo `10.5281/zenodo.13937986` (BAM CMSX-6 reference creep data, CC BY 4.0).
- **Metallurgy Rule Citations (`rules/nickel_creep.yaml`):** Reed (2006, Sec. 1.3.1 pp. 14–18 primary & Sec. 3.3.1 pp. 171–187 secondary), Giamei & Anton (1985, `10.1007/BF02662400`), Pollock & Tin (2006, `10.2514/1.18239`), Nathal & Ebert (1985), Zhang et al. (2010, `10.1016/j.msea.2010.01.045`).
- **Physics Benchmarks:** Kamaraj et al. (2003, `10.1002/mawe.200390095`), Bürger et al. (2020, `10.1016/j.msea.2020.139961`), Li et al. (2011, `10.1007/s12598-011-0325-2`).

See [`DATA_CARD.md`](DATA_CARD.md), [`MODEL_CARD.md`](MODEL_CARD.md), [`docs/AUDIT.md`](docs/AUDIT.md), [`docs/PHYSICS.md`](docs/PHYSICS.md), and [`paper/matriq_ieee.tex`](paper/matriq_ieee.tex).
