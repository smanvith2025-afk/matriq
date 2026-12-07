# MODEL CARD — MATRIQ (Phase 1 Core Science)

> **Integrity Statement:** Every metric, interval, p-value, and audit score below was generated directly by code on [`data/processed/headline_creep.csv`](data/processed/headline_creep.csv) (`377` tests, `139` distinct alloys, `84.2%` random-split alloy leakage) and saved under `results/phase1/`. No PPT or Kaggle numbers are used.

---

## 1. Model Scope & Core Features
- **Target:** $\log_{10}(\text{creep rupture life in hours})$.
- **Core features (20):** `18` active non-zero elements (`Al, B, C, Co, Cr, Hf, Ir, Mo, Nb, Ni, Re, Ru, Si, Ta, Ti, W, Y, Zr`) in wt% + `temperature_C` + `stress_MPa`.
- **Irreducible experimental scatter floor (Phase 0):** `RMSE >= 0.0733` ($R^2 \le 0.9824$) across all identical-core-input pairs (`21` groups, `47` rows including heat-treatment variants); `RMSE >= 0.0173` ($R^2 \le 0.9990$) on pure same-HT repeat tests.

---

## 2. Generalization Benchmark (`random` vs `alloy_grouped` vs `source_grouped`)

All repeated CV results use **5 folds × 10 repeats** (`50` folds, fixed seed `42`, nested 3-fold inner `GroupKFold` / `KFold` hyperparameter tuning):

| Model | Random CV $R^2$ | Random RMSE | **Alloy-Grouped $R^2$** | **Alloy-Grouped RMSE** | **Alloy-Grouped MAE** | **Within 2×** | **Within 3×** | Source-Grouped $R^2$ / RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GaussianProcess** (`Matern nu=1.5`) | `0.757` | `0.270` | **`0.667`** | **`0.306`** | **`0.215`** | **`77.3%`** | **`89.7%`** | `-1.154` / `0.504` |
| **XGBoost (Fixed, All 6 Rules)** | — | — | **`0.665`** | **`0.310`** | **`0.222`** | `74.2%` | — | — |
| **XGBoost (Fixed, Failed `Mo` Only)** | — | — | `0.651` | `0.316` | `0.226` | `73.3%` | — | — |
| **XGBoost (Unconstrained)** | **`0.763`** | **`0.265`** | `0.647` | `0.317` | `0.227` | `74.4%` | `87.6%` | `-1.419` / `0.553` |
| **LarsonMiller_Comp** (`1/T_K` + comp) | `0.701` | `0.298` | `0.635` | `0.321` | `0.241` | `71.2%` | `86.8%` | **`-0.257` / `0.423`** |
| **RandomForest** | `0.728` | `0.285` | `0.572` | `0.351` | `0.247` | `71.9%` | `84.6%` | `-1.558` / `0.593` |
| **Ridge** (L2-regularized linear) | `0.626` | `0.335` | `0.386` | `0.407` | `0.299` | `63.3%` | `81.5%` | `-2.496` / `0.593` |
| **LarsonMiller_Pure** (no composition) | `0.371` | `0.433` | `0.347` | `0.436` | `0.344` | `53.5%` | `74.4%` | `-0.647` / `0.485` |
| **LinearRegression** (unregularized OLS) | `0.533` | `0.362` | `-202.768` | `2.840` | `0.709` | `64.5%` | `82.0%` | `-3947.0` / `7.311` |

- **Random vs. Alloy-Grouped Drop (XGBoost):** $\Delta R^2 = -0.116$ (`0.763 -> 0.647`), $\Delta \text{RMSE} = +0.052$ (`0.265 -> 0.317`).
- **Why OLS LinearRegression diverges:** Exact composition closure ($\sum \text{wt}\% = 100\%$) plus rare trace elements (`Zr, Ir, Si, Y`) destabilizes unregularized OLS when whole alloys are held out (`Ridge` stabilizes it to $R^2 = 0.386$).
- **Why Source-Grouped CV is negative:** Holding out entire patents/papers (`23` connected `(source_citation, alloy_id)` supergroups across `27` sources) tests cross-domain extrapolation across disjoint test regimes and heat treatments; `LarsonMiller_Comp` degrades the least (`RMSE = 0.423`, `52.4%` within 2×).

### Generation-Grouped Leave-One-Generation-Out (with 1,000-resample alloy-clustered 95% CIs)
Because Gen 3 (`23` alloys) and Gen 4+ (`11` alloys) are small-$N$, confidence intervals are wide:

| Held-out Generation | $n$ tests ($N$ alloys) | XGBoost $R^2$ [95% CI] / RMSE | GaussianProcess $R^2$ [95% CI] / RMSE | LarsonMiller_Comp $R^2$ [95% CI] / RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Gen 1** (`Re=0, Ru=0`) | `105` (`33`) | `-0.275` `[-0.645, -0.054]` / `0.570` | `0.253` `[0.005, 0.422]` / `0.437` | `0.022` `[-0.874, 0.499]` / `0.499` |
| **Gen 2** (`0<Re<=4, Ru=0`) | `153` (`72`) | `0.345` `[0.215, 0.450]` / `0.464` | `0.473` `[0.347, 0.546]` / `0.416` | `0.758` `[0.617, 0.823]` / `0.282` |
| **Gen 3** (`Re>4, Ru=0`) | `83` (`23`) | `-0.196` `[-0.782, 0.169]` / `0.631` | `0.653` `[0.520, 0.735]` / `0.340` | `0.720` `[0.479, 0.828]` / `0.305` |
| **Gen 4+** (`Ru>0`) | `36` (`11`) | `0.181` `[-0.397, 0.438]` / `0.361` | `0.242` `[-0.316, 0.505]` / `0.347` | `-6.233` `[-16.43, -3.09]` / `1.072` |

### Sensitivity & Ablation Runs (XGBoost, Alloy-Grouped 5×10)
- **Sensitivity A (`US4719080` `1800 °F -> 982.22 °C`, 387 rows / 149 alloys):** $R^2 = 0.658$, $\text{RMSE} = 0.307$, within-2× = `74.7%`.
- **Sensitivity B (+17 valid-comp commercial datasheet rows, 394 rows / 142 alloys):** $R^2 = 0.638$, $\text{RMSE} = 0.320$, within-2× = `73.9%`.
- **Ablation C1 (Heat-Treatment `ht_sol_T, ht_sol_h, ht_age1_T, ht_age1_h` on 356 rows / 135 alloys):** core-only $R^2 = 0.644$ (`RMSE = 0.322`, within-2× = `74.3%`) $\to$ core+HT **$R^2 = 0.711$ (`RMSE = 0.290`, within-2× = `78.4%`)**.
- **Ablation C2 (Secondary CALPHAD features on 252 Liu clean rows / 101 alloys):** core-only $R^2 = 0.748$ (`RMSE = 0.274`) $\to$ core+CALPHAD $R^2 = 0.733$ (`RMSE = 0.285`, slight degradation).

---

## 3. Metallurgy Audit & Monotone Fix (`results/phase1/audit_before.json`, `audit_after.json`, `fix_comparison.json`)

| Rule (`dir`, tier) | Before SHAP Score (active $>0$) | Before CP Wrong Steps (%) | After All-6 Fix SHAP Score | After All-6 Fix CP Wrong Steps (%) |
| :--- | :---: | :---: | :---: | :---: |
| `temperature_C` (`-1`, hard) | `+0.930` (`+0.930`) **PASS** | `19.8%` | `+0.957` **PASS** | **`0.0%`** |
| `stress_MPa` (`-1`, hard) | `+0.788` (`+0.788`) **PASS** | `23.4%` | `+0.935` **PASS** | **`0.0%`** |
| `Re` (`+1`, soft) | `+0.778` (`+0.897`) **PASS** | `12.6%` | `+0.961` **PASS** | **`0.0%`** |
| `W` (`+1`, soft) | `+0.846` (`+0.840`) **PASS** | `22.6%` | `+0.966` **PASS** | **`0.0%`** |
| `Ta` (`+1`, soft) | `+0.899` (`+0.886`) **PASS** | `23.2%` | `+0.956` **PASS** | **`0.0%`** |
| `Mo` (`+1`, soft) | **`-0.817` (`-0.732`) FAIL** | **`32.4%`** | **`+0.952` PASS** | **`0.0%`** |

- **Why `Mo` failed before fixing:** In this dataset `Mo` is negatively correlated with high-life Gen 2/3 alloys (`Spearman rho(Mo, log10_life) = -0.251`, `rho(Mo, Ta) = -0.226`, `rho(Mo, W) = -0.198`, `rho(Mo, Re) = -0.163`, `rho(Mo, Al) = +0.358`, `rho(Mo, Ru) = +0.230`), and remains negatively correlated even after linear control for `T, stress, Re, W, Cr` (`partial rho = -0.115`). Unconstrained trees exploit `Mo` as a compositional proxy for alloy generation (`SHAP consistency = -0.813` at `Re=0`, `-0.852` at `Re>0`).
- **Statistical comparison (Nadeau–Bengio corrected resampled $t$-test, $df=49$):**
  - `xgb_fixed_failed_only` (`Mo:+1`): $\Delta R^2 = +0.0036$ ($p = 0.844$), $\Delta \text{RMSE} = -0.0017$ ($p = 0.842$), per-alloy closer/worse/tied = `61 / 76 / 2`. (Note: the other 5 unconstrained rules still retain `12.6%–21.8%` ceteris-paribus violations.)
  - `xgb_fixed_all_rules` (all 6 rules constrained): $\Delta R^2 = +0.0178$ (`0.647 -> 0.665`, $p = 0.443$), $\Delta \text{RMSE} = -0.0073$ (`0.3172 -> 0.3099`, $p = 0.468$), per-alloy closer/worse/tied = `65 / 71 / 3` (`median delta MAE = 0.000`, `0.0%` ceteris-paribus violations across all 6 rules!).

---

## 4. Flag Validation, Conformal Intervals, & OOD Detection
- **Flag validation (`results/phase1/flag_validation.json`):** Because unconstrained XGBoost exhibits non-monotone wiggles somewhere along `[q05, q95]` on `99.9–100%` of test rows, a global-sweep perturbation flag fires on `377/377` rows (`FPR = 100%`, zero discrimination). `shap_sign_opposition` flags `244/377` rows (`precision = 25.8%` vs `25.2%` base rate for `>2x` error, `recall = 66.3%`, `FPR = 64.2%`). Thus per-row flags are informative for *local physical sanity* rather than selective error prediction.
- **Cross-conformal intervals (`results/phase1/uncertainty_ood.json`):**
  - `xgb_fixed_all_rules`: **80% nominal $\to$ `81.8%` empirical** (`mean half-width = 2.36×`); **90% nominal $\to$ `90.8%` empirical** (`mean half-width = 3.54×`). Per-generation 90% coverage: Gen 1 `81.8%`, Gen 2 `94.1%`, Gen 3 `96.9%`, Gen 4+ `88.6%`.
  - Quantile XGBoost (`reg:quantileerror`) under-covered (`65.7%` / `82.2%`), confirming conformal calibration is essential.
- **Out-of-Domain detector (`k=3` nearest training alloys, 95th percentile LOO threshold):** Flags **`4.8%`** of test evaluations; **In-Domain RMSE = `0.310` ($R^2 = 0.684$, `74.4%` within 2×)** vs **OOD-flagged RMSE = `0.379` ($R^2 = 0.513$, `68.9%` within 2×)**.
