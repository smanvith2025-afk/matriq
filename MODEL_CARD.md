# MODEL CARD — MATRIQ (Phase 1–2)

> **Integrity Statement:** Every metric, interval, p-value, and audit score below was generated directly by code on [`data/processed/headline_creep.csv`](data/processed/headline_creep.csv) (`377` tests, `139` distinct alloys, `84.2%` random-split alloy leakage) and saved under `results/phase1/` and `results/phase2/`. No PPT or Kaggle numbers are used.

---

## 1. Default Model & Scope
- **Default MATRIQ Model:** **`xgb_fixed_all_rules`** (XGBoost with monotone constraints on all 6 audited rules: `temperature_C: -1`, `stress_MPa: -1`, `Re: +1`, `W: +1`, `Ta: +1`, `Mo: +1`).
- **Comparison Ablation:** `xgb_fixed_failed_only` (constraining only `Mo: +1`, the rule that failed observational SHAP consistency) is reported alongside as an ablation.
- **Target & Core Features (`20`):** $\log_{10}(\text{life\_h})$ from `18` active non-zero elements (`Al, B, C, Co, Cr, Hf, Ir, Mo, Nb, Ni, Re, Ru, Si, Ta, Ti, W, Y, Zr`) in wt% + `temperature_C` + `stress_MPa`.
- **Irreducible experimental scatter floor (Phase 0):** `RMSE >= 0.0733` ($R^2 \le 0.9824$) across all identical-core-input pairs (`21` groups, `47` rows including heat-treatment variants); `RMSE >= 0.0173` ($R^2 \le 0.9990$) on pure same-HT repeat tests.

---

## 2. Headline Fair-Testing Findings

> **Key Extrapolation Warning (Generation-Grouped LOGO):** Even standard alloy-grouped CV (`XGBoost R² = 0.647`) **understates true cross-generation extrapolation difficulty**. When an entire superalloy generation is held out via Leave-One-Generation-Out (LOGO), unconstrained XGBoost drops to **`Gen 1 R² = -0.275`** (95% alloy-clustered bootstrap CI `[-0.645, -0.054]`, `RMSE = 0.570`, `within-2x = 40.0%`) and **`Gen 3 R² = -0.196`** (`[-0.782, 0.169]`). Because `Gen 4+` contains only `11` distinct alloys (`36` rows), generation-grouped estimates carry wide uncertainty and must always be read with their 95% CIs.

### 2.1 Generalization Benchmark (`random` vs `alloy_grouped` vs `source_grouped`, 5-fold × 10 repeats)

| Model | Random $R^2$ (RMSE) | **Alloy-Grouped $R^2$ (RMSE)** | MAE | Within 2× | Within 3× | Source-Grouped $R^2$ (RMSE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GaussianProcess** (`Matérn 1.5`) | `0.757` (`0.270`) | **`0.667` (`0.306`)** | **`0.215`** | **`77.3%`** | **`89.7%`** | `-1.154` (`0.504`) |
| **XGBoost (`xgb_fixed_all_rules`, default)** | — | **`0.665` (`0.310`)** | `0.222` | `74.2%` | — | — |
| **XGBoost (`xgb_fixed_failed_only`, ablation)** | — | `0.651` (`0.316`) | `0.226` | `73.3%` | — | — |
| **XGBoost (Unconstrained)** | **`0.763` (`0.265`)** | `0.647` (`0.317`) | `0.227` | `74.4%` | `87.6%` | `-1.419` (`0.553`) |
| **LarsonMiller_Comp** (`1/T_K` + comp) | `0.701` (`0.298`) | `0.635` (`0.321`) | `0.241` | `71.2%` | `86.8%` | **`-0.257` (`0.423`)** |
| **RandomForest** | `0.728` (`0.285`) | `0.572` (`0.351`) | `0.247` | `71.9%` | `84.6%` | `-1.558` (`0.593`) |
| **Ridge** (L2-regularized linear) | `0.626` (`0.335`) | `0.386` (`0.407`) | `0.299` | `63.3%` | `81.5%` | `-2.496` (`0.593`) |
| **LarsonMiller_Pure** (no composition) | `0.371` (`0.433`) | `0.347` (`0.436`) | `0.344` | `53.5%` | `74.4%` | `-0.647` (`0.485`) |
| **LinearRegression** (unregularized OLS) | `0.533` (`0.362`) | `-202.768` (`2.840`) | `0.709` | `64.5%` | `82.0%` | `-3947.0` (`7.311`) |

- **Random vs. Alloy-Grouped Drop (XGBoost):** $\Delta R^2 = -0.116$ (`0.763 -> 0.647`), $\Delta \text{RMSE} = +0.052$ (`0.265 -> 0.317`).
- **Why OLS LinearRegression diverges:** Exact composition closure ($\sum \text{wt}\% = 100\%$) plus rare trace elements (`Zr, Ir, Si, Y`) destabilizes unregularized OLS when whole alloys are held out (`Ridge` stabilizes it to $R^2 = 0.386$).

### 2.2 Generation-Grouped LOGO (1,000-resample alloy-clustered 95% CIs)

| Held-out Generation | $n$ tests ($N$ alloys) | XGBoost $R^2$ [95% CI] / RMSE | GaussianProcess $R^2$ [95% CI] / RMSE | LarsonMiller_Comp $R^2$ [95% CI] / RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Gen 1** (`Re=0, Ru=0`) | `105` (`33`) | **`-0.275`** `[-0.645, -0.054]` / `0.570` | `0.253` `[0.005, 0.422]` / `0.437` | `0.022` `[-0.874, 0.499]` / `0.499` |
| **Gen 2** (`0<Re<=4, Ru=0`) | `153` (`72`) | `0.345` `[0.215, 0.450]` / `0.464` | `0.473` `[0.347, 0.546]` / `0.416` | `0.758` `[0.617, 0.823]` / `0.282` |
| **Gen 3** (`Re>4, Ru=0`) | `83` (`23`) | `-0.196` `[-0.782, 0.169]` / `0.631` | `0.653` `[0.520, 0.735]` / `0.340` | `0.720` `[0.479, 0.828]` / `0.305` |
| **Gen 4+** (`Ru>0`) | `36` (`11`) | `0.181` `[-0.397, 0.438]` / `0.361` | `0.242` `[-0.316, 0.505]` / `0.347` | `-6.233` `[-16.43, -3.09]` / `1.072` |

### 2.3 Sensitivity & Ablation Runs (XGBoost, Alloy-Grouped 5×10)
- **Sensitivity A (`US4719080` `1800 °F -> 982.22 °C`, 387 rows / 149 alloys):** $R^2 = 0.658$, $\text{RMSE} = 0.307$, within-2× = `74.7%`.
- **Sensitivity B (+17 valid-comp commercial datasheet rows, 394 rows / 142 alloys):** $R^2 = 0.638$, $\text{RMSE} = 0.320$, within-2× = `73.9%`.
- **Ablation C1 (Heat-Treatment `ht_sol_T, ht_sol_h, ht_age1_T, ht_age1_h` on 356 rows / 135 alloys):** core-only $R^2 = 0.644$ (`RMSE = 0.322`, within-2× = `74.3%`) $\to$ core+HT **$R^2 = 0.711$ (`RMSE = 0.290`, within-2× = `78.4%`)**.
- **Ablation C2 (Secondary CALPHAD features on 252 Liu clean rows / 101 alloys):** core-only $R^2 = 0.748$ (`RMSE = 0.274`) $\to$ core+CALPHAD $R^2 = 0.733$ (`RMSE = 0.285`).

---

## 3. Metallurgy Audit & Monotone Fix (`results/phase1/audit_before.json`, `audit_after.json`, `fix_comparison.json`)

| Rule (`dir`, tier) | Before SHAP Score (active $>0$) | Before CP Wrong Steps (%) | After `xgb_fixed_all_rules` SHAP | After `xgb_fixed_all_rules` CP Wrong Steps (%) |
| :--- | :---: | :---: | :---: | :---: |
| `temperature_C` (`-1`, hard) | `+0.930` (`+0.930`) **PASS** | `19.8%` | `+0.957` **PASS** | **`0.0%`** |
| `stress_MPa` (`-1`, hard) | `+0.788` (`+0.788`) **PASS** | `23.4%` | `+0.935` **PASS** | **`0.0%`** |
| `Re` (`+1`, soft) | `+0.778` (`+0.897`) **PASS** | `12.6%` | `+0.961` **PASS** | **`0.0%`** |
| `W` (`+1`, soft) | `+0.846` (`+0.840`) **PASS** | `22.6%` | `+0.966` **PASS** | **`0.0%`** |
| `Ta` (`+1`, soft) | `+0.899` (`+0.886`) **PASS** | `23.2%` | `+0.956` **PASS** | **`0.0%`** |
| `Mo` (`+1`, soft) | **`-0.817` (`-0.732`) FAIL** | **`32.4%`** | **`+0.952` PASS** | **`0.0%`** |

- **Why `Mo` failed before fixing:** In this dataset `Mo` correlates negatively with high-life Gen 2/3 alloys (`Spearman rho(Mo, log10_life) = -0.251`, `rho(Mo, Ta) = -0.226`, `rho(Mo, W) = -0.198`, `rho(Mo, Re) = -0.163`, `rho(Mo, Al) = +0.358`, `rho(Mo, Ru) = +0.230`; partial $\rho = -0.115$ controlling for `T, stress, Re, W, Cr`). Unconstrained trees exploit `Mo` as a compositional proxy (`SHAP consistency = -0.813` at `Re=0`, `-0.852` at `Re>0`).
- **Monotone Fix Result (Nadeau–Bengio corrected resampled $t$-test, $df=49$):**
  - **`xgb_fixed_all_rules` (default):** **Eliminates all ceteris-paribus audit violations (`0.0%` wrong-direction steps across all 6 rules) at no accuracy cost**, with a small ($\Delta R^2 = +0.0178$, `0.647 -> 0.665`; $\Delta \text{RMSE} = -0.0073$, `0.3172 -> 0.3099`), **not statistically significant** ($p = 0.443$ for $R^2$, $p = 0.468$ for RMSE) difference; per-alloy closer/worse/tied = `65 / 71 / 3`. It is **not** claimed as statistically proven more accurate than unconstrained XGBoost — its value is physical consistency with zero accuracy penalty.
  - **`xgb_fixed_failed_only` (`Mo:+1` ablation):** $\Delta R^2 = +0.0036$ ($p = 0.844$), $\Delta \text{RMSE} = -0.0017$ ($p = 0.842$), per-alloy closer/worse/tied = `61 / 76 / 2` (other 5 unconstrained features retain `12.6%–21.8%` sweep violations).

---

## 4. Model-Level Diagnostics vs. Per-Prediction Trust Signals
- **Limitation of per-row audit flags (`results/phase1/flag_validation.json`):** The global sweep-violation flag fires on `377/377` rows (`~100%` false-positive rate), and the SHAP-sign opposition flag (`precision = 25.8%` vs `25.2%` base rate for `>2x` error, `FPR = 64.2%`) is only marginally above chance. Therefore, sweep and SHAP-sign checks are **model-level diagnostics**, not reliable per-prediction error flags.
- **Validated Per-Prediction Trust Signal 1 — Cross-conformal intervals (`results/phase1/uncertainty_ood.json`):**
  - `xgb_fixed_all_rules`: **80% nominal $\to$ `81.8%` empirical** (`mean half-width = 2.36×`); **90% nominal $\to$ `90.8%` empirical** (`mean half-width = 3.54×`). Per-generation 90% coverage: Gen 1 `81.8%`, Gen 2 `94.1%`, Gen 3 `96.9%`, Gen 4+ `88.6%`. (Raw Quantile XGBoost under-covered at `65.7%` / `82.2%`.)
  - *Marginal coverage note:* Conformal coverage is calibrated in aggregate (~`90%` of held-out evaluations), not guaranteed for every individual alloy — for example, the `q95` worst-case held-out row `Liu2020_Row_88` (lab truth `90.8 h`) falls outside its 90% conformal interval (`122.3–1533.9 h`).

- **Validated Per-Prediction Trust Signal 2 — Out-of-Domain detector (`k=3` nearest training alloys, 95th percentile LOO threshold):** Flags **`4.8%`** of test evaluations and genuinely separates harder cases (**In-Domain RMSE = `0.310`**, $R^2 = 0.684$, `74.4%` within 2× vs **OOD-flagged RMSE = `0.379`**, $R^2 = 0.513$, `68.9%` within 2×).

---

## 5. Independent External Validation: BAM CMSX-6 (`PMC12856624`, Zero Retraining)

Evaluated on all `12` BAM reference tests (`980 °C`, `[001]`, `140–230 MPa`, CC BY 4.0) with **zero CMSX-6 data in training** (`min_max_element_diff = 4.00 wt%` vs both `headline_creep.csv` and `merged_creep.csv`). Full results saved to [`results/phase5/cmsx6_validation.json`](results/phase5/cmsx6_validation.json).

- **kNN-3 OOD Distance:** `3.76` (below `p95` training threshold `4.06` $\to$ `is_ood = False`, though close to the boundary because CMSX-6 is a `Re=0, W=0, Mo=3.0, Ti=4.69` Gen-1 blade alloy).
- **Ruptured Tests (`n = 9` at `170, 200, 230 MPa`, empirical Norton $n = 6.20$):**

| Model (Zero Retraining) | $R^2$ | RMSE (`log10 h`) | MAE | Within 2× | Mean Bias (`log10 h`) | Implied $n_{170\text{–}230}$ | 80% / 90% Conformal Cov | `140 MPa` Pred (`>1000 h` Run-Out) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgb_unconstrained`** | `-0.238` | `0.371` | `0.298` | `66.7%` | `-0.254` | `1.18` | `6/9 (66.7%)` / `6/9 (66.7%)` | `200.9 h` (`< 1000 h`, Fails Bound) |
| **`xgb_fixed_all_rules` (default)** | `-1.521` | `0.529` | `0.465` | `33.3%` | `-0.465` | `1.53` | `3/9 (33.3%)` / `6/9 (66.7%)` | `163.0 h` (`< 1000 h`, Fails Bound) |
| **`LarsonMiller_Comp`** | `-1.076` | `0.480` | `0.470` | `0.0%` | `-0.470` | `4.39` | — | `277.0 h` (`< 1000 h`, Fails Bound) |

- **Honest Failure Analysis:** All three models underpredict CMSX-6 (`170 MPa` true `489 h` vs `83.6 h` fixed / `124.5 h` unconstrained / `122.9 h` LM) and fail the `140 MPa > 1000 h` run-out bound (`90%` upper conformal bound at `140 MPa` reaches `577.1 h` fixed / `740.8 h` unconstrained). This directly confirms two Phase 1 & Phase 3 warnings: (1) systematic Gen-1 generalization difficulty (`Gen 1 LOGO R² = -0.275`), and (2) severe stress-exponent compression in tree models (`n_imp = 1.18–1.53` vs BAM's `6.20`, already flagged by the Phase 3 finite-difference physics audit). Constraining `W >= 0` & `Re >= 0` slightly increased downward bias on this `W=0, Re=0` Gen-1 chemistry (`-0.465` vs `-0.254`).
