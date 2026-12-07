# Engineering & Scientific Decisions Log (`docs/DECISIONS.md`)

Every engineering choice, data cleaning rule, or extension beyond the base prompt is documented here with **what** changed, **why**, and **its exact effect on the data/results**.

---

## Phase 0 — Data Acquisition, Standardization, and Merge

### D0.1 — Windows Smart App Control Wheel Pinning
- **What:** Pinned `pandas==2.3.3` and `scipy==1.16.3` in `pyproject.toml` instead of `pandas==3.1.2` and `scipy==1.18.1`.
- **Why:** On Windows 11 with Smart App Control enabled (`SmartAppControlState: On`), newly published `.pyd` binaries (`pandas 3.1.2` `timezones.cp314-win_amd64.pyd` and `scipy 1.18.1` extension modules) were blocked by Windows Application Control policy. Established PyPI releases (`pandas 2.3.3`, `scipy 1.16.3`) loaded cleanly without bypassing any OS security control.
- **Effect:** Full scientific stack (`numpy 2.5.5`, `pandas 2.3.3`, `scipy 1.16.3`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `shap 0.54.1`) runs reproducibly in `.venv`.

### D0.2 — Targeted HTTP Range Extraction from Cambridge Apollo + arXiv Fallback for Paper PDF
- **What:** Extracted only `alloy_spreadsheet_v3.1.csv`, `alloy_spreadsheet_v3.1_input.csv`, and `README.txt` from `alloy_database.zip` (308.7 MB) via bounded HTTP Range requests verified against ZIP central-directory `CRC32` checksums, and fetched the preprint PDF (`arXiv:2212.06755`, CC BY 4.0) when Apollo timed out on `published.pdf`.
- **Why:** Avoids downloading 478 unrelated SEM/TEM micrograph PNGs (~306 MB) while preserving cryptographic integrity (`CRC32`, `MD5`, `SHA-256` in `data/raw/MANIFEST.json`).
- **Effect:** Reproducible acquisition (`python -m matriq.data.acquire`) with zero modification to raw files.

### D0.3 — Canonical Liu et al. (2020) Table Selection & Patent Provenance Mapping
- **What:** Selected `creeplife_superalloy.xlsx` (sheet `多尺度数据集`, 266 rows) from `wujunming1/mla-shu` as the canonical Liu et al. (2020) dataset, and mapped US patent provenance (`来源（专利、文献）`) from `代码/data_files/多尺度样本_creep_revision.xlsx` (`Sheet1`) only where all 14 elements, temperature, stress, and creep life match within `1e-4`.
- **Why:** Cross-checking against Taylor & Conduit's `'Liu et al 2020'` subset (266 rows) proved that all 8 rows differing between `creeplife_superalloy.xlsx` and `multiscale_creep_revision.xlsx` match `creeplife_superalloy.xlsx` (the published Table S1). The revision file represents a pre-submission draft where 4 rows differed (replaced by 4 validation rows in final Table S1). Meanwhile `宏观数据集` (267 rows) has 1 extra row (`Alloy 267`) and `8-new validated instance_revision.xlsx` has 8 held-out rows; both are excluded from the 266-row base table and documented.
- **Effect:** 258/266 rows receive exact US patent IDs (`US5100484`, `US5925198`, `US6051083`, `US5888451`, `US4885216`, `US4719080`, `US5399313`, `US5077004`, `US4908183`, `US4707192`); 8 unmatched/swapped rows are explicitly labelled `"unmatched_in_revision"`.

### D0.4 — Taylor & Conduit (2023) Unit Scaling (`wt fraction -> wt%`) & Single-Crystal (`sc`) Filtering
- **What:** Multiplied Taylor & Conduit's `Composition | wt. %` columns (cols 77–97) by `100.0`, treated `"-"` as `0.0` for elements per `README.txt`, unpivoted all 14 `Creep strength` slots (720 total rupture-life rows across `sc=414`, `cc=294`, `ds=12`), and filtered to `casting_type == "sc"` (414 rows across 329 `Tag` entries) for merging with Liu's single-crystal dataset.
- **Why:** Raw Taylor `wt. %` columns are stored as weight fractions (`0..1`, e.g., `0.6405` for Ni). Only `casting_type == "sc"` matches MATRIQ's single-crystal scope (excluding `cc` Co-base/polycrystalline and `ds` rows). In `alloy_spreadsheet_v3.1.csv`, `388` `sc` rows have `commercial_flag == 1` (matching the 388 count in Taylor & Conduit 2023 Section 2.5) plus `26` experimental `sc` rows (`commercial_flag == 0`), totaling `414`.
- **Effect:** All 266 `'Liu et al 2020'` rows in Taylor's `sc` subset align cleanly (`266` cross-dataset duplicates removed), yielding `148` genuinely new `sc` entries (`414` total merged rows).

### D0.5 — Flagging (Not Silently Editing) Temperature & Composition Anomalies
- **What:** Preserved all raw numerical values in `data/processed/merged_creep.csv` and added `temp_anomaly_flag` and `comp_anomaly_flag`:
  - `impossible_above_melting_possible_F`: 10 rows from `US4719080` stored with `temperature = 1800` (above Ni melting point 1455 °C; `1800 °F = 982.2 °C` at `248.4 MPa = 36 ksi`).
  - `anomalous_low_T_creep`: 4 rows (`204 °C` at `759 MPa`, `315 °C` at `448.5 MPa`, matching `400 °F` and `600 °F` in `US4885216` / `8_new_validated`).
  - `comp_sum_outside_97_103`: 6 commercial datasheet rows — `CMSX-2_0` (1 row, `Ni = 33.0 wt%`, `comp_sum = 67.20 wt%`, obvious transcription error) and `PWA 1484_0` (5 rows, `comp_sum = 103.20 wt%`, minor rounding).
- **Why:** Never silently alter or drop upstream data without explicit user sign-off (`DATA_CARD.md` presents these for Phase 1 policy confirmation).
- **Effect:** `merged_creep.csv` keeps all `414` deduplicated rows with explicit flags; a clean preview excluding the 14 temperature anomalies and 1 `CMSX-2_0` row yields `399` rows across `143` distinct alloys.

### D0.6 — Extending `merge_creep_datasets.py` (`--element-mode union`, Internal Matches, CC Check)
- **What:** Extended `merge_creep_datasets.py` (while preserving all original CLI options and tolerances) to default to `--element-mode union`, record internal within-dataset duplicates/conflicts (`find_internal_matches`), verify `assign_alloy_ids` against graph connected components (`verify_connected_components`), and emit machine-readable JSON summaries and changelogs.
- **Why:** `intersection` mode would silently drop `Ru` (4th-generation single-crystal alloys, 36 rows in Taylor) plus `Fe, V, Ir, Mn, Zr, Si`! Also, greedy `assign_alloy_ids` could theoretically depend on row ordering if compositions chained within `0.15 wt%`; verifying against exact connected components proves whether chaining occurred.
- **Effect:** All 21 union elements (`19` non-zero across `merged_creep.csv`) are preserved; `greedy_distinct_alloys == connected_components_distinct_alloys == 154` (`exact_partition_match = True`).

### D0.7 — Approved Headline Dataset Filter, US4719080 Patent Verification, & Scatter Floor
- **What:** Applied the user-approved pre-declared headline filter on `merged_creep.csv` via `src/matriq/data/prepare_headline.py`:
  1. `600 <= temperature_C <= 1300` (excludes 10 `1800` rows + 4 `204/315` rows).
  2. `97.0 <= comp_sum <= 103.0` (excludes `CMSX-2_0` [1 row, 67.20%] and `PWA 1484_0` [5 rows, 103.20%]).
  3. `source_citation != "commercial_datasheet"` (excludes 23 commercial 100h/1000h interpolated rows; keeps all 26 experimental `commercial_flag == 0` rows).
  4. Verified US Patent `4,719,080` (Duhl & Cetel, United Technologies, PWA 1484) specifies creep rupture testing at `1800 °F / 36 ksi` (`982.22 °C / 248.4 MPa`), and generated `sensitivity_us4719080_creep.csv` (`387` rows) + `sensitivity_commercial_creep.csv` (`394` rows).
  5. Computed the experimental scatter floor across identical-core-input groups (`headline_summary.json`).
- **Why:** Prevents unit errors, corrupted compositions, and interpolated datasheet curves from distorting headline ML metrics, while quantifying the irreducible scatter limit imposed by repeat tests and unmodeled heat-treatment variations.
- **Effect:** Headline dataset has **`377` rows across `139` distinct alloys** (`18` active non-zero elements + `T` + `stress`), with an irreducible core-input RMSE floor of `0.0733` $\log_{10}\text{h}$ ($R^2_{\max} = 0.9824$) when heat-treatment variants share identical core inputs.

---

## Phase 1 — Core Science Decisions

### D1.1 — Active Core Feature Set (`20` features) & Unregularized OLS vs Ridge
- **What:** Used the `18` active non-zero elements in `headline_creep.csv` + `temperature_C` + `stress_MPa` (`Fe, Mn, V` are strictly zero in headline and omitted), and evaluated both unregularized `LinearRegression` and `Ridge` (inner-CV tuned `alpha`).
- **Why:** Zero-variance columns carry no signal, and exact composition sum closure ($\sum \text{wt}\% = 100\%$) plus rare trace elements (`Zr, Ir, Si, Y`) caused unregularized OLS `LinearRegression` to blow up under alloy-grouped CV ($R^2 = -202.8$, `RMSE = 2.840`).
- **Effect:** `Ridge` stabilizes linear baseline generalization to $R^2 = 0.386$ (`RMSE = 0.407`, `63.3%` within 2×), while OLS instability is documented transparently.

### D1.2 — Connected `(source_citation, alloy_id)` Supergroups for Source-Grouped CV
- **What:** Built connected components linking `alloy_id` and `source_citation` (`23` supergroups across `27` sources and `139` alloys, since `8` alloys span multiple citations) before running 5-fold × 10-repeat source-grouped CV.
- **Why:** Splitting purely on `source_citation` without merging multi-source alloys would leak those `8` alloys across train and test.
- **Effect:** Guaranteed zero alloy AND zero source leakage on every source-grouped fold.

### D1.3 — `tree_method="exact"`, Compact Nested Grid, & Fold Hyperparameter Reuse
- **What:** Used `tree_method="exact"` with `n_jobs=4` and a 6-config inner 3-fold `GroupKFold` grid (`max_depth in {3,4,5}`, `n_estimators in {150,250}`, `lr=0.05`, `min_child_weight=3`) for XGBoost, and a 4-config grid (`max_depth in {8, None}`, `min_samples_leaf in {1, 3}`) for Random Forest, reusing per-fold tuned XGBoost hyperparameters in `shap_audit.py` and `conformal.py`.
- **Why:** On ~300 training rows, `exact` + `n_jobs=4` was ~5× faster than `hist` + `n_jobs=1`, keeping full 5×10 nested CV + SHAP + conformal calibration under ~10 minutes without compromising nested-CV hygiene.
- **Effect:** Deterministic, zero-leakage nested CV across all 50 folds.

### D1.4 — Both `failed_only` (`Mo`) and `all_rules` (6 rules) Monotone Fixes + Nadeau–Bengio Test
- **What:** Evaluated both constraining only the SHAP-failed rule (`Mo: +1`) and constraining all 6 audited rules (`T:-1, stress:-1, Re:+1, W:+1, Ta:+1, Mo:+1`), compared via Nadeau & Bengio (2003) corrected resampled $t$-tests ($df=49$).
- **Why:** Although only `Mo` failed observational SHAP consistency (`-0.817`), the other 5 unconstrained features still exhibited `12.6%–23.4%` wrong-direction ceteris-paribus perturbation moves.
- **Effect:** `xgb_fixed_all_rules` eliminates all ceteris-paribus violations (`0.0%` across all 6 rules) and improves mean alloy-grouped accuracy ($R^2: 0.647 \to 0.665$, `RMSE: 0.317 -> 0.310`, statistically indistinguishable from unconstrained at $p = 0.443$, i.e. zero accuracy penalty for physical consistency).

---

## Phase 2 — Reusable Tool (YAML Rule Packs, CLI, Trust Report, & Reframing)

### D2.1 — Default Model & Honest Statistical Framing
- **What:** Designated `xgb_fixed_all_rules` as MATRIQ's default model (keeping `xgb_fixed_failed_only` as a comparison ablation) and framed the monotone fix strictly as eliminating all audit violations at no accuracy cost ($p = 0.443$, not claimed statistically superior). Promoted Generation-Grouped LOGO (`Gen 1 R² = -0.275`) as a headline fair-testing finding.
- **Why:** Prevents overclaiming statistical significance on $R^2$ while highlighting that cross-generation extrapolation remains far harder than alloy-grouped interpolation.
- **Effect:** Aligns `MODEL_CARD.md`, Trust Reports, and Phase 4 twin framing with verified Phase 1 statistics.

### D2.2 — Verified Rule Citations & YAML Rule Pack Schema (`rules/nickel_creep.yaml`)
- **What:** Verified each rule's primary literature source against CrossRef/OpenAlex metadata and NASA/AIAA abstracts, replacing `Caron 2000` (which focused on Re+Ru in MC-NG) on `Ta` with `Nathal & Ebert (1985)` and `Pollock & Tin (2006)`, and encoding exact empirical ranges from `headline_creep.csv` into `rules/nickel_creep.yaml`.
- **Why:** Every metallurgical rule in a scientific audit tool must trace directly to a verified claim in the cited reference without fabricating page quotes from paywalled texts.
- **Effect:** `src/matriq/audit/rule_pack.py` validates YAML rule packs and drives `shap_audit.py` and the CLI dynamically.

### D2.3 — Reframing Per-Row Audit Flags vs. OOD & Conformal Trust Signals
- **What:** Documented explicitly in `docs/AUDIT.md`, `MODEL_CARD.md`, and the Trust Report that global sweep-violation flags (`~100%` FPR) and SHAP-sign flags (`25.8%` vs `25.2%` base rate) are **model-level diagnostics**, whereas **OOD kNN-3 alloy distance** and **cross-conformal intervals** are the two validated per-prediction trust signals.
- **Why:** Empirically honest evaluation showed per-row sweep/SHAP-sign flags do not selectively detect large errors.
- **Effect:** Trust Report separates model-level audit checks from per-prediction trust signals, and Phase 4's digital twin verdict will be designed around ground truth, conformal intervals, and OOD flags.

---

## Phase 3 — Reduced-Order Physics, Physics Audit, Error Budget, & Protocol

### D3.1 — Coupled Kachanov–Rabotnov Calibration & Non-Validation Framing
- **What:** Implemented a 3-stage creep ODE (`simulate_creep_curve` via `solve_ivp` RK45) whose Monkman–Grant minimum rate $\dot{\varepsilon}_{\min}$ is calibrated analytically to hit $\omega \to 1$ at the ML model's predicted rupture life $t_r$, and placed an explicit non-validation disclaimer before equations/results in `docs/PHYSICS.md` and JSON outputs.
- **Why:** Ensures finite rupture strain ($\varepsilon_f = 15\%$, $\lambda = 2.75$ with $n_{\text{Norton}} = 6.5$, $\nu_{\text{damage}} = 3.5$, $\phi_{\text{damage}} = 4.5$ for well-conditioned `float64` near-rupture integration) and makes clear that calibrated curves illustrate mechanical implications rather than independently validating ML predictions.
- **Effect:** Relative calibration error $< 10^{-8}$ (`110.11 h` simulated vs `110.11 h` target on demo alloy).

### D3.2 — Primary Literature Benchmarks & Honest Flagging in Physics Audit
- **What:** Benchmarked finite-difference $n_{\text{ML}}$ and $Q_{\text{app,ML}}$ against verified OpenAlex/CrossRef abstracts: Kamaraj et al. (2003, `10.1002/mawe.200390095`, `n = 5.5–9.7`, `Q_app = 549–690 kJ/mol`), Bürger et al. (2020, `10.1016/j.msea.2020.139961`, `n = 14–16`, `Q_app = 460–620 kJ/mol`), and Li et al. (2011, `10.1007/s12598-011-0325-2`, `Q_app ≈ 465 kJ/mol`).
- **Why:** Avoids guessing textbook values and exposes tree-model step-function flatness + cross-alloy $T/\sigma$ confounding honestly.
- **Effect:** All 4 evaluated ML models are explicitly flagged `outside_cited_range_flag: True` (`xgb_fixed_all_rules`: `n = 0.92`, `Q_app = 105.3 kJ/mol`; `LarsonMiller_Comp`: `n = 4.46`, `Q_app = 384.9 kJ/mol`).

### D3.3 — Dual ML + Physics-Proxy Sensitivity in Error Budget
- **What:** Reported both ML-perturbed SD and reduced-order physics-proxy SD ($n=8.0$, $Q=500\text{ kJ/mol}$) for $\pm 3\text{ °C}$ and $\pm 1\%$ stress errors, plus an explicit reduced-order $\cos(\theta)^{-2}$ misalignment proxy.
- **Why:** Piecewise-constant XGBoost splits dampen small $\pm 1\%$ stress perturbations (`0.0122` ML SD vs `0.0349` physics SD), so reporting only ML perturbations would understate load sensitivity.
- **Effect:** Ranked budget clearly shows epistemic (`0.3099`), unmodeled HT (`0.2791`), and repeat scatter (`0.1941`) dominate measurement errors (`0.035–0.087`).

### D3.4 — Physical-Book Verification of Reed (2006) Citation
- **What:** Updated `temperature_C` and `stress_MPa` rule citations in `rules/nickel_creep.yaml` and `docs/AUDIT.md` from Sec. 3.3.1 (now kept as secondary reference for CMSX-4 single-crystal deformation regimes, pp. 171–187) to **Primary: Sec. 1.3.1** (pp. 14–18, Monkman–Grant Eq. 1.8 and Larson–Miller Eq. 1.11, Fig. 1.16), and removed the pending-confirmation flag.
- **Why:** Direct verification from the physical copy of Reed (2006) showed Sec. 3.3.1 only discusses CMSX-4 deformation regimes, whereas Sec. 1.3.1 directly formulates the temperature/stress rupture-life relationship.
- **Effect:** Resolves the pending citation audit item and updates regenerated Trust Report outputs (`results/phase2/trust_report.{json,html}`).





---

## Phase 4 — Virtual Creep-Test Lab (Static-First Twin + Optional FastAPI)

### D4.1 — Static Precomputed Default + Optional Local FastAPI Architecture
- **What:** Built `src/matriq/api/export_static.py` to compile all Phases 0–3 outputs into `results/phase4/twin_bundle.json` (mirrored to `app/public/data/twin_bundle.json`), making static precomputed demo mode the **default** on page load, alongside an optional local FastAPI backend (`src/matriq/api/server.py`) for live slider inference.
- **Why:** Guarantees zero dependency on a running Python server during offline demos, viva presentations, and static hosting (`npm run build`), while preserving live interactive experimentation when desired.
- **Effect:** Production bundle works 100% offline with zero hardcoded UI metrics.

### D4.2 — Pre-Declared Deterministic Demo Alloy Selection Rule
- **What:** Selected View 1's four showcase alloys programmatically by sorting all 377 held-out `xgb_fixed_all_rules` OOF rows by `(|err_after|, row_idx)` and extracting `q05` (`best_case_q05`: `Liu2020_Row_32`), `q50` (`near_median_q50`: `TMS-138NbRu`), `q95` (`worst_case_q95`: `Liu2020_Row_88`), plus the maximum leave-one-alloy-out kNN-3 standardized OOD distance row (`highest_ood_distance`: `IN939`).
- **Why:** Prevents cherry-picking and naturally surfaces both a clean success, a near-median improvement, a genuine tail failure (`outside 90% conformal`), and an explicit OOD alert (`IN939`).
- **Effect:** Every demo alloy badge displays its selection rule and held-out error verbatim.

### D4.3 — Strict UI Separation of Per-Prediction Trust vs. Model-Level Audit + Visible Disclaimers
- **What:** Separated View 1's evidence cards into **Per-Prediction Reliability Signal** (held-out ground truth, 80%/90% cross-conformal intervals, kNN-3 OOD novelty distance) and **Model-Level Physics & Metallurgy Audit** (TreeSHAP contributions, global 6/6 monotone rule pass, finite-difference $n/Q_{\text{app}}$ flags), and pinned the NOT-FEA and calibration-circularity banners directly above the 3D blade & creep view.
- **Why:** Reflects Phase 1's flag-validation finding that SHAP-sign/sweep flags are model diagnostics rather than reliable per-row error detectors, and makes physics calibration circularity transparent at point of use.
- **Effect:** Prevents conflating model-level plausibility with instance-level prediction confidence.

---

## Phase 5 — Independent CMSX-6 Validation, Scope Finalization & v1.0 Release

### D5.1 — Blind External Validation on BAM CMSX-6 (`PMC12856624`) Without Retraining
- **What:** Acquired `PMC12856624` XML (`10.1016/j.dib.2025.112436`, Zenodo `10.5281/zenodo.13937986`), verified zero overlap with both `headline_creep.csv` and `merged_creep.csv` (`0` name hits, `min_max_element_diff = 4.00 wt%`), and evaluated all 12 tests (`9` ruptured at `170–230 MPa` + `3` right-censored run-outs `>1000 h` at `140 MPa`) using models fitted strictly on `headline_creep.csv`.
- **Why:** Provides an out-of-study accredited-lab test (`DIN EN ISO 204:2019-04`) across a clean isothermal stress sweep where `n_true = 6.20`.
- **Effect:** Models underpredict CMSX-6 (`xgb_unconstrained R² = -0.238`, `RMSE = 0.371`, `6/9` 90% conformal coverage; `xgb_fixed_all_rules R² = -1.521`, `RMSE = 0.529`, `6/9` 90% coverage; `LarsonMiller_Comp R² = -1.076`, `RMSE = 0.480`) and miss the `140 MPa > 1000 h` censoring bound, directly corroborating the Phase 1 Gen-1 LOGO failure (`R² = -0.275`) and Phase 3 FD slope-compression audit (`n_imp = 1.18–1.53` vs `6.20`).

### D5.2 — Explicit v1 Scope Decisions (Kaggle CSV Omitted; NIMS Deferred to Future Work)
- **What:** Recorded openly in `DATA_CARD.md`, `README.md`, and `paper/matriq_ieee.tex` that the unverified Kaggle CSV is omitted for v1 and the NIMS Creep Data Sheets secondary-material demo is skipped for v1 (deferred to future work).
- **Why:** Keeps v1 strictly grounded in citable public sources and focuses release rigor on Ni-SX superalloys and external CMSX-6 verification.
- **Effect:** Clean, honest v1.0 scope without silent omissions.

### D5.3 — Programmatic Generation of `README.md` and `paper/matriq_ieee.tex` from `results/`
- **What:** Implemented `src/matriq/reporting/build_docs.py` (`python -m matriq.reporting.build_docs`) to populate every metric, CI, $p$-value, error-budget entry, and CMSX-6 number in `README.md` and `paper/matriq_ieee.tex` directly from `results/` JSON files, alongside `tests/test_phase5_release.py` drift guards.
- **Why:** Enforces Non-Negotiable Rule #1 (zero hand-typed numbers in reports or manuscript).
- **Effect:** `README.md` and `paper/matriq_ieee.tex` stay bit-exact with `results/`.

### D5.4 — Optional Procedural Three.js Intro Sequence (Presentational Only)
- **What:** Added an optional 6-stage (~18.5 s) procedural Three.js intro (`app/src/components/IntroSequence.tsx`, `introLogic.ts`) preceding the dashboard: twin-engine jet takeoff -> starboard turbofan intake fly-through -> single-crystal turbine blade close-up reusing `BladeScene3D.tsx`'s `heatColor` colormap -> `MATRIQ` title -> README-grounded turbine-blade problem statement -> `Enter the Lab` button.
- **Why:** Provides an intuitive visual story connecting jet-engine hot-section turbine blades to MATRIQ's digital twin for live viva demos without affecting loading, reproducibility, or metrics.
- **Controls & Accessibility:** Visible `Skip Intro` button from frame 0 (`Escape` shortcut), `Don't show intro again` checkbox (`localStorage`), URL bypass (`?skipIntro=1`), automatic bypass on `prefers-reduced-motion: reduce`, non-blocking background fetch of `twin_bundle.json`, and a topbar `Replay Intro` button.
- **Effect on Results:** **None** — purely presentational; introduces zero new numbers, models, or claims.

### D5.5 — Continuous Intake Fly-Through, PBR Intro Blade & Automatic FPS Degradation
- **What:** Upgraded `IntroSequence.tsx` to a single unbroken `CatmullRomCurve3` camera path (`takeoff -> starboard intake plunge -> hot-section combustor glow -> hero 25-slice PBR blade close-up`) with progressive cool-to-amber interior lighting, subtle 3D airflow speed streaks + 5-tap intake radial motion blur, dynamic-focus `BokehPass` depth-of-field, `UnrealBloomPass` bloom, `RoomEnvironment` PMREM reflections, and procedural canvas-generated cast-metal `roughnessMap`/`metalnessMap`/`normalMap` (`introMaterials.ts`) blended with emissive glow via `BladeScene3D.tsx`'s `heatColor`. The dashboard's `BladeScene3D.tsx` itself remains untouched and visually simplified to preserve its NOT-FEA honesty framing.
- **Why:** Delivers a smooth, tactile outside-to-inside metallurgical fly-through without third-party engine CAD assets or copyrightable manufacturer geometry.
- **Graceful Degradation Trigger:** `detectInitialQualityTier()` checks the WebGL renderer string at init (switching software renderers like SwiftShader/llvmpipe straight to `minimal`), and a 24-frame rolling FPS monitor (`evaluateQualityTier()`) automatically downgrades `high` $\to$ `reduced` (disables `BokehPass` DOF & caps DPR=1 when mean `< 28 FPS`) and `reduced` $\to$ `minimal` (bypasses `EffectComposer` to direct WebGL render when mean `< 22 FPS`).
- **Effect on Results:** **None** — purely presentational; zero effect on datasets, ML metrics, or physics outputs.
