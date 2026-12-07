# Metallurgy Audit Protocol (`docs/AUDIT.md`)

MATRIQ audits machine-learning creep rupture predictors against established single-crystal nickel-base superalloy metallurgy.

---

## 1. Audited Metallurgical Rules

All empirical valid ranges below are measured directly on [`data/processed/headline_creep.csv`](../data/processed/headline_creep.csv) (`n = 377` tests, `139` distinct alloys).

| Feature | Expected Direction ($d_f$) | Tier | Valid Empirical Range | Primary Literature Reference & Evidence |
| :--- | :---: | :---: | :---: | :--- |
| `temperature_C` | **$-1$** (higher $T \to$ shorter life) | **Hard** | `750.0–1200.0 °C` | **Reed (2006)**, *The Superalloys: Fundamentals and Applications*, Cambridge Univ. Press, DOI `10.1017/CBO9780511541285`, **Primary: Sec. 1.3.1** (*"Larson-Miller approach for the ranking of creep performance"*, pp. 14–18, Monkman–Grant Eq. 1.8 $t_r \dot{\varepsilon}_{ss} = B$ and Larson–Miller Eq. 1.11 $T[E + \log_{10}(t_r)] = P$, Fig. 1.16 — verified directly from physical copy by project author); **Secondary: Sec. 3.3.1** (pp. 171–187, CMSX-4 single-crystal creep deformation regimes: tertiary, primary, rafting). Thermally activated dislocation climb, $\gamma'$ coarsening, and Arrhenius diffusivity $\propto \exp(-Q/RT)$ accelerate creep rate and shorten rupture life with increasing temperature. |
| `stress_MPa` | **$-1$** (higher $\sigma \to$ shorter life) | **Hard** | `70.0–840.0 MPa` | **Reed (2006)**, DOI `10.1017/CBO9780511541285`, **Primary: Sec. 1.3.1** (pp. 14–18, Eqs. 1.8 & 1.11, Fig. 1.16 — verified directly from physical copy by project author); **Secondary: Sec. 3.3.1** (pp. 171–187, CMSX-4 creep deformation regimes). Higher applied stress increases steady-state creep rate and reduces rupture life via Monkman–Grant / Larson–Miller scaling. |
| `Re` (wt%) | **$+1$** (more Re $\to$ longer life) | **Soft** | `0.0–7.5 wt%` (`q95 = 6.50`) | **Giamei & Anton (1985)**, *"Rhenium additions to a Ni-base superalloy: Effects on microstructure"*, *Metallurgical Transactions A* 16(11), pp. 1997–2005, DOI `10.1007/BF02662400` (independently confirmed by project author); **Reed (2006)**, Ch. 3 (pp. 121–216). Re partitions strongly to $\gamma$ and retards diffusion-controlled coarsening/climb. **Soft rule:** excess Re above solubility promotes brittle TCP phases. |
| `W` (wt%) | **$+1$** (more W $\to$ longer life) | **Soft** | `0.0–18.6 wt%` (`q95 = 9.50`) | **Pollock & Tin (2006)**, *"Nickel-Based Superalloys for Advanced Turbine Engines: Chemistry, Microstructure and Properties"*, *J. Propulsion and Power* 22(2), pp. 361–374, DOI `10.2514/1.18239` (reviews slow-diffusing refractory solutes W and Re retarding dislocation climb and enhancing creep resistance); **Nathal & Ebert (1985)**, *Metall. Trans. A* 16A(10), pp. 1863–1870 (NASA Lewis MAR-M247 SX variations: substituting W for Ta improved creep life at low stress, though reducing life at high stress); **Reed (2006)**, Ch. 3. **Soft rule:** excess W raises density and TCP instability. |
| `Ta` (wt%) | **$+1$** (more Ta $\to$ longer life) | **Soft** | `0.0–12.01 wt%` (`q95 = 9.50`) | **Nathal & Ebert (1985)**, *"The Influence of Cobalt, Tantalum, and Tungsten on the Elevated Temperature Mechanical Properties of Single Crystal Nickel-Base Superalloys"*, *Metall. Trans. A* 16A(10), pp. 1863–1870 (NASA summary: lowering Ta by replacing it with Ni caused sharp drops in tensile strength and creep resistance); **Pollock & Tin (2006)**, DOI `10.2514/1.18239` (Ta partitions to $\gamma'$ strengthening precipitates); **Reed (2006)**, Ch. 3. *(Note: Caron 2000, Superalloys 2000 pp. 737–746, DOI `10.7449/2000/Superalloys_2000_737_746`, focused on Re+Ru in MC-NG and was intentionally excluded from Ta/W.)* |
| `Mo` (wt%) | **$+1$** (more Mo $\to$ longer life) | **Soft** | `0.0–7.45 wt%` (`q95 = 3.13`) | **Zhang et al. (2010)**, *"Effect of Mo concentration on creep properties of a single crystal nickel-base superalloy"*, *Materials Science and Engineering: A* 527(13–14), pp. 3051–3056, DOI `10.1016/j.msea.2010.01.045` (independently confirmed by project author); **Reed (2006)**, Ch. 3. Mo provides $\gamma$ solid-solution strengthening and negative lattice misfit, **up to** TCP-formation limits. |

> **Why element rules are `soft`:** Unlike temperature and applied stress (thermodynamically hard across the creep regime), refractory additions (`Re, W, Ta, Mo`) improve creep life up to phase-stability limits, above which brittle Topologically Close-Packed (TCP) precipitates can degrade rupture life. Rules are audited strictly within the empirical data range.

---

## 2. Quantitative Audit Metrics

### 2.1 SHAP Consistency Score (`TreeSHAP`)
For each held-out test prediction $i = 1, \dots, N$ (aggregated across all 50 alloy-grouped out-of-fold evaluations using exact `shap.TreeExplainer` values $\phi_f(x_i)$):

$$S_{\text{SHAP}}(f) = d_f \cdot \rho_{\text{Spearman}}\big(x_f, \phi_f(x)\big)$$

where $d_f \in \{+1, -1\}$ is the expected metallurgical sign and $\rho_{\text{Spearman}}$ is Spearman's rank correlation between feature value $x_f$ and its SHAP attribution $\phi_f(x)$.
- **Pass threshold:** $S_{\text{SHAP}}(f) \ge 0.50$.
- **Sparse alloying elements:** Reported **both** over all held-out rows and over active rows ($x_f > 0$), plus 95% CI across the 10 CV repeats.

### 2.2 Direct Perturbation Test (Input Sweep)
For each held-out test row $x_i$ and each audited feature $f$:
1. Sweep $x_f$ across 25 linearly spaced values spanning $[q_{0.05}, q_{0.95}]$ of the training fold (or $[0, q_{0.95}]$ if $q_{0.05} = 0$).
2. Evaluate $\hat{y}(x_i^{(f \leftarrow g_k)})$ under both **ceteris paribus** (all other inputs held fixed) and **Ni-balanced** ($\Delta\text{Ni} = -\Delta x_f$ for alloying elements).
3. Count adjacent steps moving in the wrong direction: $d_f \cdot (\hat{y}_{k+1} - \hat{y}_k) < -10^{-6}$.

---

## 3. Audit Scope & Empirical Limitation (Model-Level Diagnostics vs. Per-Prediction Trust)

Phase 1 flag validation ([`results/phase1/flag_validation.json`](../results/phase1/flag_validation.json)) demonstrated an important boundary on what these audit checks can and cannot do:
- **Global sweep-violation flag:** Unconstrained XGBoost exhibits non-monotone wiggles somewhere along $[q_{0.05}, q_{0.95}]$ on **`377/377` (`100%`)** of held-out rows (`FPR = 100.0%`, `precision = 25.2%` = base error rate for `>2x` error).
- **SHAP-sign opposition flag:** Flags `244/377` rows (`precision = 25.8%` vs `25.2%` base rate for `>2x` error, `FPR = 64.2%`; for `>3x` error, `precision = 9.4%` vs `11.1%` base rate).
- **Conclusion:** Sweep-violation and SHAP-sign checks are **model-level physical diagnostics** (exposing global proxy inversion like `Mo: -0.817` and motivating monotone constraints), **NOT** selective per-prediction error flags.
- **Validated Per-Prediction Trust Signals:** The two empirically validated per-prediction reliability signals are:
  1. **Out-of-Domain (OOD) detector** (`k=3` nearest training alloys in standardized space, 95th percentile LOO threshold): genuinely separates harder cases (**In-Domain RMSE = `0.310`**, $R^2 = 0.684$ vs **OOD RMSE = `0.379`**, $R^2 = 0.513$).
  2. **Cross-conformal prediction intervals**: achieves calibrated empirical coverage (**`81.8%`** at 80% nominal, **`90.8%`** at 90% nominal).
- Accordingly, the Phase 4 digital twin's verdict card centers on **ground truth (when available), conformal prediction interval, and OOD status** rather than sweep/SHAP-sign error flags.
