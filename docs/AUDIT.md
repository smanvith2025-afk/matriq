# Metallurgy Audit Protocol (`docs/AUDIT.md`)

MATRIQ audits machine-learning creep rupture predictors against established single-crystal nickel-base superalloy metallurgy before trusting any model on unseen alloys.

---

## 1. Audited Metallurgical Rules

| Feature | Expected Direction ($d_f$) | Tier | Valid Scope | Physical Basis & Literature Citation | Confirmation Status |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `temperature_C` | **$-1$** (higher $T \to$ shorter life) | **Hard** | `600–1300 °C` | Thermally activated dislocation climb, $\gamma'$ coarsening, and Arrhenius diffusivity $\propto \exp(-Q/RT)$ (Reed 2006, *The Superalloys: Fundamentals and Applications*, Ch. 2 & 4). | Confirm with advisor |
| `stress_MPa` | **$-1$** (higher $\sigma \to$ shorter life) | **Hard** | `> 0 MPa` | Norton power-law creep rate $\dot{\varepsilon} \propto \sigma^n$ accelerates damage accumulation and rupture (Reed 2006, Ch. 4). | Confirm with advisor |
| `Re` (wt%) | **$+1$** (more Re $\to$ longer life) | **Soft** | Within data range (`0–6.6 wt%`) | "Rhenium effect": partitions strongly to $\gamma$ matrix and slows diffusion-controlled $\gamma'$ coarsening and dislocation climb. **Soft rule:** excess Re above solubility promotes brittle TCP phases ($\sigma, P, \mu$) (Giamei & Anton 1985; Reed 2006, Ch. 2 & 4). | Confirm with advisor |
| `W` (wt%) | **$+1$** (more W $\to$ longer life) | **Soft** | Within data range (`0–12.0 wt%`) | Heavy refractory solid-solution strengthener in $\gamma$ (and $\gamma'$), lowering diffusivity and raising creep resistance. **Soft rule:** excessive W increases density and TCP instability (Reed 2006, Ch. 2). | Confirm with advisor |
| `Ta` (wt%) | **$+1$** (more Ta $\to$ longer life) | **Soft** | Within data range (`0–11.9 wt%`) | Partitions to $\gamma'$ ($\text{Ni}_3(\text{Al,Ta})$), raising $\gamma'$ volume fraction, APB energy, and $\gamma'$ solvus without severe TCP tendency (Caron 2000; Reed 2006, Ch. 2). | Confirm with advisor |
| `Mo` (wt%) | **$+1$** (more Mo $\to$ longer life) | **Soft** | Within data range (`0–6.0 wt%`) | Solid-solution $\gamma$ strengthener and negative lattice-misfit promoter (promoting protective rafted $\gamma/\gamma'$ interfaces). **Soft rule:** excess Mo promotes TCP formation (Zhang et al. 2010, *MSEA* 527; Reed 2006). | Confirm with advisor |

> **Why element rules are `soft`:** Unlike temperature and applied stress (thermodynamically hard across the creep regime), refractory additions (`Re, W, Ta, Mo`) improve creep life up to phase-stability limits, above which brittle Topologically Close-Packed (TCP) precipitates can degrade rupture life. Rules are therefore audited strictly within the observed empirical range.

---

## 2. Quantitative Audit Metrics

### 2.1 SHAP Consistency Score (`TreeSHAP`)
For each held-out test prediction $i = 1, \dots, N$ (aggregated across all 50 alloy-grouped out-of-fold evaluations using exact `shap.TreeExplainer` values $\phi_f(x_i)$):

$$S_{\text{SHAP}}(f) = d_f \cdot \rho_{\text{Spearman}}\big(x_{f}, \phi_f(x)\big)$$

where $d_f \in \{+1, -1\}$ is the expected metallurgical sign and $\rho_{\text{Spearman}}$ is Spearman's rank correlation between feature value $x_f$ and its SHAP attribution $\phi_f(x)$.
- **Pass threshold:** $S_{\text{SHAP}}(f) \ge 0.50$.
- **Sparse alloying elements:** Because many alloys contain `0 wt%` of a given refractory element (e.g., Gen 1 has `Re = 0`), we report $S_{\text{SHAP}}(f)$ **both** over all held-out samples and conditioned on active rows ($x_f > 0$), plus 95% confidence intervals across the 10 CV repeats.
- **Limitation of observational SHAP:** TreeSHAP depends on the empirical correlation structure of the training data (e.g., if `Mo` is negatively correlated with `Re` across alloy generations, an unconstrained tree can assign negative SHAP slope to `Mo` as a proxy!). That is why we pair SHAP with a direct interventional perturbation test.

### 2.2 Direct Perturbation Test (Input Sweep)
For each held-out test row $x_i$ and each audited feature $f$:
1. Construct a 25-point linearly spaced grid $g_1 < g_2 < \dots < g_{25}$ spanning $[q_{0.05}, q_{0.95}]$ of the training fold (or $[0, q_{0.95}]$ if $q_{0.05} = 0$).
2. Evaluate $\hat{y}(x_i^{(f \leftarrow g_k)})$ across $k = 1, \dots, 25$ under two modes:
   - **Ceteris paribus sweep:** hold all other features fixed (directly tests tree-model monotonicity constraints).
   - **Ni-balanced sweep (elements only):** adjust Ni by $\Delta\text{Ni} = -(g_k - x_{i,f})$ so total alloy mass remains $100\text{ wt}\%$ (skipped if $\text{Ni}$ would become negative).
3. Count adjacent steps moving in the wrong metallurgical direction:
   $$\text{violation}_{i,k} = \mathbb{I}\!\left[d_f \cdot \big(\hat{y}(x_i^{(f \leftarrow g_{k+1})}) - \hat{y}(x_i^{(f \leftarrow g_k)})\big) < -10^{-6}\right]$$
4. Report the **wrong-direction step rate (%)** across all `(row, step)` transitions and the **fraction of test rows with $\ge 1$ violation**.

---

## 3. Per-Prediction Audit Flag (Flag Validation Protocol)
To test whether local metallurgical rule violations predict large prediction errors on unseen alloys, each unconstrained held-out prediction $x_i$ is flagged under two pre-declared criteria:
1. **Local perturbation violation flag:** sweeping any audited feature within $\pm 1\text{ SD}$ (or local neighborhood) around $x_i$ produces a wrong-direction step ($d_f \Delta\hat{y} < -10^{-6}$).
2. **SHAP sign-opposition flag:** for at least one audited feature $f$, $(x_{i,f} - \text{median}(x_f)) \cdot d_f \cdot \phi_f(x_i) < -0.02$ (attributing the opposite effect to an active/extreme feature).

We measure **precision**, **recall**, **F1**, and **false-alarm rate (FPR)** against large errors ($|\hat{y}_i - y_i| > \log_{10}(2)$ and $> \log_{10}(3)$) in `results/phase1/flag_validation.json`.
