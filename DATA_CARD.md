# DATA CARD — MATRIQ (Phase 0 Audit)

> **Integrity Statement:** Every count, range, checksum, and leakage metric below was computed directly by code from the acquired public datasets and saved to [`results/phase0/audit_summary.json`](results/phase0/audit_summary.json) and [`data/raw/MANIFEST.json`](data/raw/MANIFEST.json). Raw files in `data/raw/` are never modified.

---

## 1. Data Sources, Provenance & Licences

| Dataset | Role in MATRIQ | Citation / DOI / Handle | Public Retrieval URL | Retrieval UTC | Licence & Redistribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dataset 1: Liu et al. (2020)** | Primary base table (`266` rows) | Liu et al., *Acta Materialia* 195, 454–467 (2020), DOI: `10.1016/j.actamat.2020.05.001` | `https://github.com/wujunming1/mla-shu` (commit `123acdbf5e6fd9a85398e3366fafa6a4aba4d01f`, `creeplife_superalloy.xlsx`) | `2026-12-07T06:59:00Z` | Licence unspecified on GitHub (`wujunming1/mla-shu`); **raw files are git-ignored** (users run `python -m matriq.data.acquire`). |
| **Dataset 2: Taylor & Conduit (2023)** | Extension & superset (`1,337` alloys; `720` creep entries; `414` `sc` entries) | Taylor & Conduit, *Comput. Mater. Sci.* 227, 112265 (2023), DOI: `10.1016/j.commatsci.2023.112265`; Dataset DOI: `10.17863/CAM.92063` (Apollo `1810/344679`, `1810/350299`) | `https://api.repository.cam.ac.uk/server/api/core/bitstreams/5cf35ed6-2bfc-4cdd-8c5d-d15e365b71a5/content` (`alloy_spreadsheet_v3.1.csv` extracted via HTTP Range, CRC32 `150b726b`); Preprint `https://arxiv.org/pdf/2212.06755` | `2026-12-07T06:59:00Z` | **CC BY 4.0** (attribution required; raw CSVs git-ignored to avoid large-file bloat, fetched via `acquire`). |
| **Dataset 3: CMSX-6 BAM Reference** | Phase 5 external validation (ZERO overlap with training; never used in training) | Ávila Calderón et al., *Data in Brief* (2026), DOI: `10.1016/j.dib.2025.112436`, `PMC12856624`, Zenodo DOI: `10.5281/zenodo.13937986` | `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=12856624&retmode=xml` (`980 °C`, `140–230 MPa`, `[001]`, 12 tests) | Verified in [`data/raw/MANIFEST.json`](data/raw/MANIFEST.json) | **CC BY 4.0** (parsed copy saved to `data/processed/cmsx6_external_validation.csv`) |
| **Unverified Kaggle CSV** | Optional overlap check (explicitly **omitted / not pursued for v1**) | Unverified community CSV | — | Omitted by scope decision | Intentionally omitted for v1 so all results rest strictly on citable public sources; never used in training or headline claims. |
| **NIMS Creep Data Sheets** | Secondary-material rule-pack demo (**skipped for v1 — future work**) | `https://cds.nims.go.jp/` | — | Deferred to future work | MATRIQ's YAML rule-pack engine is material-agnostic by design, demonstrated in v1 on Ni-SX superalloys only. |

Full SHA-256, MD5, byte sizes, and CRC32 checksums are recorded in [`data/raw/MANIFEST.json`](data/raw/MANIFEST.json).

---

## 2. Per-Dataset Forensic Audit Summary

| Metric | Dataset 1: Liu et al. (2020) | Dataset 2: Taylor & Conduit (`sc` subset) | Merged Deduplicated (`merged_creep.csv`) |
| :--- | :---: | :---: | :---: |
| **Rows (tests)** | **266** | **414** *(of 720 total creep; 294 `cc`, 12 `ds` excluded)* | **414** *(266 base + 148 new; 266 duplicates removed)* |
| **Distinct Alloys (`TOL_COMP_WT = 0.15 wt%`)** | **111** *(113 exact 3 d.p. compositions)* | **154** *(158 exact 3 d.p.; 329 tags; 319 names)* | **154** *(exact connected-component match = `True`)* |
| **Tests per Alloy (`min / median / mean / max`)** | `1 / 2.0 / 2.40 / 6` | `1 / 2.0 / 2.69 / 11` | `1 / 2.0 / 2.69 / 11` |
| **Single-test vs Multi-test Alloys** | `47` single / `64` multi | `54` single / `100` multi | `54` single / `100` multi |
| **Active Elements (non-zero wt%)** | 14 (`Ni, Re, Co, Al, Ti, W, Mo, Cr, Ta, C, B, Y, Nb, Hf`) | 19 (`+ Ru, V, Ir, Zr, Si`; `Fe, Mn` col present = 0) | 19 non-zero (21 union cols; `Fe, Mn` = 0) |
| **Units (standardized)** | `wt%` (`0–100`), `°C` *(raw)*, `MPa`, `hours` | Raw `wt fraction (0–1)` scaled `×100` to `wt%`, `°C`, `MPa`, `hours` | `wt%` (`0–100`), `°C` *(raw)*, `MPa`, `hours` |
| **Missing Core Cells (`T, stress, life, elems`)** | **0** | **0** *(1 missing stress in excluded `cc`/`ds`)* | **0** |
| **Composition Sum (`min / median / max wt%`)** | `100.00 / 100.00 / 100.00` | `67.20 / 100.00 / 103.20` | `67.20 / 100.00 / 103.20` |
| **Comp. Sum Outside `[97, 103] wt%`** | **0** | **6** (`CMSX-2_0` = `67.20`, `PWA 1484_0` ×5 = `103.20`) | **6** |
| **Temperature (`min / median / max`)** | `204.0 / 982.0 / 1800.0` | `204.0 / 982.0 / 1800.0` | `204.0 / 982.0 / 1800.0` |
| **Anomalous Temp (`>1300` / `<600`)** | `10` (`1800`) / `4` (`204`, `315`) | `10` (`1800`) / `4` (`204`, `315`) | `10` (`1800`) / `4` (`204`, `315`) |
| **Stress (`min / median / max MPa`)** | `70.0 / 203.5 / 759.0` | `70.0 / 240.0 / 842.0` | `70.0 / 240.0 / 842.0` |
| **Rupture Life (`log10(h) min / median / max`)** | `1.48 / 2.33 / 3.83` (`30–6,815 h`) | `0.75 / 2.38 / 3.83` (`5.6–6,815 h`) | `0.75 / 2.38 / 3.83` (`5.6–6,815 h`) |
| **Non-positive Stress/Life or Negative Comp.** | **0** | **0** | **0** |
| **Random-Split Leakage (`5-fold × 10`, seed 0)** | **78.6%** | **82.9%** | **83.4%** *(clean preview: **85.5%**)* |

### Generation Breakdown (Merged Dataset, 414 rows / 154 alloys)
Classified by nominal composition: Gen 1 (`Re = 0, Ru = 0`), Gen 2 (`0 < Re <= 4 wt%, Ru = 0`), Gen 3 (`Re > 4 wt%, Ru = 0`), Gen 4+ (`Ru > 0`):
- **Gen 1:** `122` rows (`37` alloys)
- **Gen 2:** `172` rows (`82` alloys)
- **Gen 3:** `84` rows (`24` alloys)
- **Gen 4+:** `36` rows (`11` alloys)

---

## 3. Units, Anomalies, and Forensic Findings

### 3.1 Liu et al. (2020) Multi-File Reconciliation
- The repository `wujunming1/mla-shu` hosts `creeplife_superalloy.xlsx` (`多尺度数据集`, 266 rows — canonical Table S1), `宏观数据集` (267 rows, +1 extra row `Alloy 267`), `代码/data_files/multiscale_creep_revision.xlsx` (266 rows with Chinese patent/literature column `来源（专利、文献）`), and `8-new validated instance_revision.xlsx` (8 validation rows).
- **Finding:** `creeplife_superalloy.xlsx` (`多尺度数据集`) matches all 266 `'Liu et al 2020'` rows inside Taylor & Conduit (2023), whereas `multiscale_creep_revision.xlsx` differs on 8 rows (4 of which were replaced in the published Table S1 by rows from the 8-row validation file). Matching on `(14 elements, T, stress, life)` recovers exact US patent provenance for `258/266` rows across 10 US patents (`US5100484`: 107, `US5925198`: 46, `US6051083`: 32, `US5888451`: 21, `US4885216`: 12, `US4719080`: 10, `US5399313`: 9, `US5077004`: 9, `US4908183`: 6, `US4707192`: 6), leaving 8 rows marked `"unmatched_in_revision"`.

### 3.2 Critical Temperature & Composition Anomalies Found
Raw values are **preserved verbatim** in `data/processed/merged_creep.csv` with explicit flags:
1. **`temp_anomaly_flag = "impossible_above_melting_possible_F"` (10 rows):**
   - Rows from `US4719080` (Liu indices `107, 125, 135, 151, 152, 153, 155, 161, 165, 178`) have `temperature = 1800` at `stress = 248.4 MPa` (`36 ksi`). Since pure Ni melts at `1455 °C`, `1800 °C` is physically impossible; `1800 °F = 982.22 °C`, which matches the standard `1800 °F / 36 ksi` creep test condition in US patent `US4719080` (and Taylor & Conduit copied `1800` verbatim!).
2. **`temp_anomaly_flag = "anomalous_low_T_creep"` (4 rows):**
   - `204` (3 rows at `759 MPa`, `US4885216` / unmatched) and `315` (1 row at `448.5 MPa`). Notably `204.4 °C = 400 °F` and `315.6 °C = 600 °F` (`759 MPa = 110 ksi`, `448.5 MPa = 65 ksi`), far below the typical `650–1150 °C` single-crystal creep regime (diffusion-controlled creep is negligible at `204 °C`).
3. **`comp_anomaly_flag = "comp_sum_outside_97_103"` (6 rows from Taylor commercial datasheets):**
   - `CMSX-2_0` (1 row, `871 °C / 345 MPa / 1000 h`): `Ni = 33.0 wt%`, `comp_sum = 67.20 wt%` (severe transcription error; nominal CMSX-2 is `~66.2 wt% Ni`).
   - `PWA 1484_0` (5 rows): `comp_sum = 103.20 wt%` (minor `Ni` rounding to `63.0 wt%`).
4. **Commercial `100 h / 1000 h` interpolated stresses (23 rows in Taylor `commercial_datasheet`):**
   - `CMSX-2_0`, `PWA 1480_0`, `PWA 1484_0`, `RENE  N4_0`, `RENE N5_0` store stress-for-100h / 1000h rupture curves (`life_h` = `100` or `1000` exactly) rather than individual raw specimen rupture tests.

> **Approved Headline Dataset & Sensitivity Runs (computed in [`results/phase0/headline_summary.json`](results/phase0/headline_summary.json)):**
> - **Headline Dataset ([`data/processed/headline_creep.csv`](data/processed/headline_creep.csv)):** **`377` rows**, **`139` distinct alloys** (`252` Liu + `125` Taylor `sc`, including all `26` experimental `commercial_flag == 0` rows), random-split leakage = **`84.2%`**. Excludes: `14` temperature anomalies (`10` at `1800`, `4` at `204/315`), `6` rows with `comp_sum` outside `97–103 wt%` (`CMSX-2_0` at `67.20%`, `PWA 1484_0` ×5 at `103.20%`), and all `23` `commercial_datasheet` `100 h / 1000 h` interpolated rows.
>   - **Headline generation counts:** Gen 1: `105` rows (`33` alloys) | Gen 2: `153` rows (`72` alloys) | Gen 3: `83` rows (`23` alloys) | Gen 4+: `36` rows (`11` alloys). **Note on small-$N$:** Gen 4+ has only `11` distinct alloys (`Gen 3` has `23`), so all generation-grouped metrics require 95% confidence intervals.
>   - **Active core features (`20` features):** `18` active non-zero elements (`Al, B, C, Co, Cr, Hf, Ir, Mo, Nb, Ni, Re, Ru, Si, Ta, Ti, W, Y, Zr`) + `temperature_C` + `stress_MPa` (`Fe, Mn, V` are strictly zero in headline and excluded from predictors).
> - **Sensitivity Run A ([`data/processed/sensitivity_us4719080_creep.csv`](data/processed/sensitivity_us4719080_creep.csv)):** **`387` rows**, **`149` distinct alloys** (adds the `10` `US4719080` rows converted `1800 °F -> 982.22 °C`, verified from US Patent `4,719,080` [Duhl & Cetel, United Technologies, PWA 1484: `1800 °F / 36 ksi` = `982 °C / 248 MPa`]; `204/315` remain excluded).
> - **Sensitivity Run B ([`data/processed/sensitivity_commercial_creep.csv`](data/processed/sensitivity_commercial_creep.csv)):** **`394` rows**, **`142` distinct alloys** (adds the `17` commercial `100 h / 1000 h` datasheet rows whose `comp_sum` lies in `97–103 wt%`).
> - **Irreducible Experimental Scatter Floor (headline `377` rows):**
>   - *Genuine repeat tests (identical comp + T + stress + heat treatment):* `3` groups (`6` rows), pooled within-group SD = `0.1941` $\log_{10}\text{h}$ (`1.56×` factor), dataset RMSE floor = `0.0173`, theoretical $R^2$ ceiling = `0.9990`.
>   - *All identical core-input ties (including heat-treatment variants & `<=0.15 wt%` minor variants):* `21` groups (`47` rows), pooled within-group SD = `0.2791` $\log_{10}\text{h}$ (`1.90×` factor), dataset **RMSE floor = `0.0733` $\log_{10}\text{h}$**, **MAE floor = `0.0182`**, theoretical **$R^2$ ceiling = `0.9824`**.

---

## 4. Merge, Deduplication, Conflicts & Leakage Policy

### 4.1 Merge & Deduplication (`merge_creep_datasets.py`)
- Tolerances used: `TOL_TEMP_C = 1.0 °C`, `TOL_STRESS_REL = 0.01 (1%)`, `TOL_COMP_WT = 0.15 wt%`, `TOL_LIFE_REL = 0.05 (5%)`.
- **Cross-dataset:** `266` Liu rows in Taylor (`sc`) matched `base` identically and were removed (`267` duplicate pairs in `duplicates_report.csv`, `266` unique `extra` rows dropped). `15` cross-dataset pairs had `life_rel_diff > 5%`, **all 15** caused by internal repeat/HT pairs already present inside `base` (each `extra` row already matched its own duplicate in `base`, so `cross_conflicts_flagged = 0`).
- **Within-dataset (internal) matches (`33` non-redundant pairs total):**
  - **28 pairs — Different Heat Treatments:** e.g., Liu `US5077004`/`US4885216` (`1276 °C` vs `1288 °C` solution temp), Taylor `Horst et al 2020` (`ERBO/1-C` vs `ERBO/1-A`, `315 h` vs `27 h`), `Khan & Caron 86` (`CMSX-2-HG-T1` vs `T2`), `Diologent & Caron 2004` (`AM1-R1/R2/R3`, `MC544-R1/R2/R3`), `Caron et al. 84` (`MXON` 0.5h vs 1h vs 6h solution time).
  - **2 pairs — Distinct Minor Chemistry Variants (`max_comp_diff <= 0.15 wt%`):** `US6051083` (`0.040` and `0.091 wt%` difference).
  - **3 pairs — Genuine Repeat-Test / Specimen Scatter:** `Liu (71,74)` (`76.8 vs 81.5 h`, `6.1%`), `Liu (80,87)` (`86.4 vs 90.8 h`, `5.1%`), and `SRR99 (62,63)` (`105 vs 313 h`, `198%`).
- **Proposed Conflict Policy:** **Keep all internal conflicts** in the dataset (never average away distinct heat-treatment conditions or suppress real experimental creep scatter), **group them under the same `alloy_id`** so grouped CV never splits repeat tests or heat-treatment variants of the same alloy across train and test, and report repeat-test scatter explicitly in the Phase 3 error budget!

### 4.2 Leakage Diagnosis
- Random 5-fold × 10-repeat CV leaks **`83.4%`** of test rows (same `alloy_id` appears in training) on the `414`-row merged set (`78.6%` on Liu alone; `85.5%` on the `399`-row clean preview).
- Therefore, **random-split metrics are invalid for generalization claims**; Phase 1 MUST use alloy-grouped CV as its primary benchmark.

---

## 5. Feature Set Selection & Justification

1. **Core Feature Set (Main Models — 21 features):**
   - **19 non-zero alloying elements (wt%):** `Ni, Cr, Co, Re, Ru, Al, Ta, W, Ti, Mo, V, Ir, Y, C, B, Zr, Si, Nb, Hf` (plus `Fe, Mn` zero-valued in `sc` union schema; or pruned to active elements in Phase 1).
   - **Test conditions:** `temperature_C`, `stress_MPa`.
   - **Target:** $\log_{10}(\text{life\_h})$.
   - **Why:** Composition + $T$ + $\sigma$ are universally known at alloy design time for any unseen alloy (including CMSX-6 in Phase 5) without requiring proprietary CALPHAD software or post-test measurements.
2. **Ablation Feature Sets (Clearly Labelled Secondary Experiments Only):**
   - **Heat-Treatment Ablation (`ht_*`):** `ht_solution_temp_C`, `ht_solution_time_h`, `ht_aging1_temp_C`, `ht_aging1_time_h`, etc. Justified as an ablation because heat-treatment differences explain `28/33` internal conflicts, though missingness is high in literature compilations.
   - **CALPHAD / Microstructure Ablation (`calphad_*`):** `τ, DL, G, L, Ni3Al_fraction` (available only on Liu's `266` rows). **Excluded from the main model** because computed/measured microstructure features are unavailable for general unseen alloys, leak phase-equilibrium assumptions computed downstream of composition/heat-treatment, and cannot be audited independently as primary compositional metallurgy rules.
   - **Excluded Post-Test Columns:** `aux_time_1pct_creep_h`, `aux_elongation_pct` are outcomes measured *during/after* the creep test and MUST NEVER be used as predictors.

---

## 6. External Validation Dataset & v1 Scope Exclusions (Phase 5)
- **BAM CMSX-6 (`PMC12856624`, DOI `10.1016/j.dib.2025.112436`):**
  - Actual composition (Table 4, wt%): `Cr=9.8, Co=5.0, Al=4.82, Ti=4.69, Mo=3.0, Ta=2.0, C=0.002 (20 ppm), Hf=0.05, W=0.0 (<0.1), Re=0.0, Ru=0.0, Ni=70.438 (balance)`.
  - Zero-overlap check against BOTH `headline_creep.csv` (377 rows) and `merged_creep.csv` (414 rows): `0` name hits (`CMSX-6`/`CMSX6`), `0` rows within `0.15 wt%`, minimum $L_\infty$ distance = `4.00 wt%` (`Liu2020_Row_3`).
  - Complete 12-test structure (`980 °C`, `[001]`, DIN EN ISO 204:2019-04): `9` ruptured tests (`170 MPa`: `484, 491, 492 h`; `200 MPa`: `161, 170, 180 h`; `230 MPa`: `72.4, 74.5, 78.7 h`) plus `3` right-censored run-out tests at `140 MPa` interrupted after `~1000 h`. All 12 tests are retained and reported honestly in `results/phase5/cmsx6_validation.json`.
- **Omitted / Deferred Items for v1 (Explicit Decision):**
  - **Unverified Kaggle CSV:** Explicitly omitted / not pursued for v1 (`src/matriq/data/kaggle_overlap.py` remains in repo if supplied later).
  - **NIMS Creep Data Sheets (secondary material demo):** Skipped for v1 and documented as future work; v1 demonstrates the YAML rule-pack system solely on Ni-based SX superalloys.
