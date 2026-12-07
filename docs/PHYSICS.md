# Reduced-Order Physics Layer & Physics Audit (`docs/PHYSICS.md`)

> **IMPORTANT NON-VALIDATION DISCLAIMER (READ FIRST):**
> This physics layer is a **reduced-order, physics-based creep model — NOT finite-element analysis (FEA); blade stretching is illustrative only**.
> Because the Kachanov–Rabotnov creep-curve damage constant is **calibrated to match the ML model's own predicted rupture life ($t_r$)**, this layer illustrates what an ML prediction implies mechanically (creep stages, damage trajectory, and 1D critical blade section). **It CANNOT independently validate the ML model.** Never describe any output of this module as "pure physics" or independent physical proof.

---

## 1. Three-Stage Reduced-Order Creep Curve (`src/matriq/physics/creep_curve.py`)

Given an ML-predicted rupture life $t_r$ (h), temperature $T$ ($^\circ\text{C}$, $T_K = T + 273.15$), and applied stress $\sigma$ ($\text{MPa}$), we integrate a coupled primary + secondary + tertiary creep model via `scipy.integrate.solve_ivp` (`RK45`):

1. **Primary creep (saturating transient):**
   $$\varepsilon_p(t) = \varepsilon_{p0}\left(1 - e^{-t / \tau_p}\right), \qquad \varepsilon_{p0} = 0.012\;(1.2\%),\quad \tau_p = 0.08\, t_r$$
2. **Secondary + Tertiary creep (Norton–Arrhenius rate + Kachanov–Rabotnov damage):**
   $$\frac{d\varepsilon_c}{dt} = \dot{\varepsilon}_{\min}(1 - \omega)^{-\nu}, \qquad \frac{d\omega}{dt} = \frac{1}{(\phi + 1)\, t_r\, (1 - \omega)^{\phi}}$$
   with illustrative reference Norton stress exponent $n = 6.5$ and damage exponents $\nu = 3.5$, $\phi = 4.5$ ($\lambda = \frac{\phi+1}{\phi+1-\nu} = 2.75$, ensuring well-conditioned float64 ODE integration near rupture), and Monkman–Grant minimum creep rate calibrated so $\omega \to 1$ and $\varepsilon(t_r) \to \varepsilon_f = 0.15\;(15\%)$ at exact $t = t_r$:
   $$\dot{\varepsilon}_{\min} = \frac{\varepsilon_f - \varepsilon_{p0}}{\lambda\, t_r}, \qquad B = \dot{\varepsilon}_{\min}\,\sigma^{-n}\exp\!\left(\frac{Q_c}{R T_K}\right)$$
   *(where $Q_c = 500\text{ kJ/mol}$ is stored as an indicative Arrhenius scale).*

- **Demo verification ([`results/phase3/creep_curve_demo.json`](../results/phase3/creep_curve_demo.json)):** On held-out Gen-2 alloy `Liu2020_Row_116` (`alloy_id=42`, $982\text{ }^\circ\text{C}$, $276\text{ MPa}$, lab truth $= 119.8\text{ h}$, held-out `xgb_fixed_all_rules` prediction $= 110.11\text{ h}$), numerical integration terminates at the $\omega = 0.995$ rupture event at **`110.11 h`** (relative calibration error `8.0e-9`, final strain `15.00%`).

---

## 2. 1D Rotating Turbine Blade Model (`src/matriq/physics/blade_1d.py`)

### Explicit Simplifications
1. **1D radial rod geometry (NOT 3D FEA):** Span $L = 0.08\text{ m}$ ($R_{\text{hub}} = 0.25\text{ m}$ to $R_{\text{tip}} = 0.33\text{ m}$, $25$ sections), linear taper $A(z)/A_0 = 1 - 0.55(z/L)$, uniform density $\rho = 8700\text{ kg/m}^3$, $\Omega = 12,000\text{ RPM}$. Ignores airfoil twist, hollow cooling channels, bending/gas-pressure loads, thermal-gradient stresses, and crystal anisotropy.
2. **Exact 1D centrifugal stress:** $\sigma_{\text{cf}}(z) = \frac{1}{A(z)}\int_z^L \rho \Omega^2 (R_{\text{hub}} + \xi) A(\xi)\, d\xi$ (decreases monotonically from `227.1 MPa` at root to `0 MPa` at tip).
3. **Assumed smooth metal temperature profile $T(z)$:** `820 °C` (cooled root) rising to `1050 °C` peak at `68%` span and `980 °C` at tip.
4. **Low-stress tip handling:** Near the free tip where $\sigma_{\text{cf}} < 70\text{ MPa}$ (below the training data minimum), local ML life is queried at the `70 MPa` boundary and scaled analytically by $(70 / \sigma)^n$ so the unloaded tip does not spuriously fail.
5. **Illustrative elongation:** Axial tip stretch $\Delta L(t) = \int_0^L \varepsilon(z, t)\, dz$ assumes decoupled 1D section creep.

- **Emergent blade result ([`results/phase3/blade_1d_demo.json`](../results/phase3/blade_1d_demo.json)):** For `Liu2020_Row_116`, failure emerges organically at **`37.5%` span (`30.0 mm` from root)** where `T = 977.2 °C` and `sigma = 162.9 MPa`, yielding blade life **`180.3 h`** and illustrative tip elongation **`4.65 mm`**.

---

## 3. Finite-Difference Physics Audit of ML Models (`results/phase3/physics_audit.json`)

Using centered finite differences ($\Delta\sigma/\sigma = \pm 15\%$, $\Delta T = \pm 25\text{ K}$) across all `377` headline rows and Monkman–Grant proportionality ($t_r \propto \dot{\varepsilon}_{\min}^{-1}$):
$$n_{\text{ML}} = -\frac{\ln t_r(\sigma^+) - \ln t_r(\sigma^-)}{\ln \sigma^+ - \ln \sigma^-}, \qquad Q_{\text{app,ML}} = \frac{R}{1000} \cdot \frac{\ln t_r(T_K^+) - \ln t_r(T_K^-)}{(1/T_K^+) - (1/T_K^-)}$$

### Cited Literature Benchmarks (Verified from Primary Abstracts)
- **Stress exponent $n \in [5.5, 16.0]$:**
  - **Kamaraj et al. (2003)**, *Materialwissenschaft und Werkstofftechnik*, DOI `10.1002/mawe.200390095` (CMSX-4 double-shear creep, `950–1100 °C`, `80–155 MPa`): *"Norton plots yield power law stress exponents ranging from 5.5 to 9.7."*
  - **Bürger et al. (2020)**, *MSEA*, DOI `10.1016/j.msea.2020.139961` (Ni-SX low-$T$/high-stress creep, `750 °C`, `300 MPa`): *"stress exponents ... were identified as 16 (MCSS [01-1](111)) and 14 (MCSS [11-2](111))."*
- **Apparent activation energy $Q_{\text{app}} \in [460, 690]\text{ kJ/mol}$:**
  - **Li et al. (2011)**, *Rare Metals*, DOI `10.1007/s12598-011-0325-2` (9%W Ni-SX uniaxial creep, `1040 °C`): *"the apparent creep activation energy is measured to be about 465 kJ/mol."*
  - **Bürger et al. (2020)**, DOI `10.1016/j.msea.2020.139961`: *"apparent activation energies were identified as ... 620 kJ/mol and ... 460 kJ/mol."*
  - **Kamaraj et al. (2003)**, DOI `10.1002/mawe.200390095`: *"apparent activation energies between 549 and 690 kJ/mol were found."*

### Measured Audit Results (Every Model Flagged Outside Literature Range)

| Model | Median $n_{\text{ML}}$ | % $n$ in `[5.5, 16.0]` | % Flat ($n \le 0$) | Median $Q_{\text{app,ML}}$ (kJ/mol) | % $Q_{\text{app}}$ in `[460, 690]` | Outside-Range Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `xgb_unconstrained` | `0.47` | `0.0%` | `16.7%` | `90.8` | `0.0%` | **FLAGGED (`True`)** |
| `xgb_fixed_all_rules` (default) | `0.92` | `0.0%` | `3.2%` | `105.3` | `0.0%` | **FLAGGED (`True`)** |
| `GaussianProcess` | `2.63` | `5.8%` | `0.0%` | `271.8` | `0.0%` | **FLAGGED (`True`)** |
| `LarsonMiller_Comp` | `4.46` | `24.1%` | `0.0%` | `384.9` | `0.0%` | **FLAGGED (`True`)** |

**Why all ML models fall below single-alloy isothermal $n$ and $Q_{\text{app}}$:** (1) Tree models (`XGBoost`) form piecewise-constant plateaus (`16.7%` zero-slope stress steps in unconstrained XGBoost at $\pm 15\%$, `44.6%` at $\pm 5\%$); (2) across observational multi-alloy compilations, stronger Gen 2/3 alloys are systematically tested at *higher* temperatures and *lower* stresses, compressing the apparent marginal $T/\sigma$ slopes learned by pure regression. Only `LarsonMiller_Comp` ($1/T_K$ inductive bias) approaches the lower literature edge (`n = 4.46`, `Q_app = 384.9 kJ/mol`).

---

## 4. Monte Carlo & Empirical Error Budget (`results/phase3/error_budget.json`)

Ranked $1\sigma$ impact on $\log_{10}(\text{life\_h})$ ($N_{\text{MC}} = 2,000$, seed `42`):

| Rank | Uncertainty Source | $\sigma_{\log_{10} t_r}$ | Multiplicative $1\sigma$ Factor | Basis / Notes |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Model epistemic error (unseen alloy RMSE) | **`0.3099`** | **`2.04×`** | Phase 1 alloy-grouped 5×10 RMSE (`xgb_fixed_all_rules`) |
| **2** | Unmodeled heat-treatment + repeat scatter | **`0.2791`** | **`1.90×`** | Phase 0 pooled SD across 21 identical-core-input groups |
| **3** | Pure specimen repeat-test scatter (same HT) | **`0.1941`** | **`1.56×`** | Phase 0 pooled SD across 3 pure repeat groups |
| **4** | Composition error ($\pm 0.10\text{ wt}\%$ per active element) | `0.0869` | `1.22×` | Monte Carlo (`N=2000`) balanced onto Ni |
| **5** | Test temperature error ($\pm 3.0\text{ °C}$) | `0.0579` | `1.14×` | ML-perturbed (`0.0579`); physics proxy $Q=500\text{ kJ/mol}$ gives `0.0497` |
| **6** | Crystal misalignment ($\pm 5^\circ$ off `[001]`) | `0.0352` | `1.08×` | Assumed reduced-order $\cos(\theta)^{-2}$ proxy ($n=8.0$; not ML-learned) |
| **7** | Applied load / stress error ($\pm 1.0\%$) | `0.0349` | `1.08×` | Physics proxy ($n=8.0$: `0.0349`) vs ML tree step (`0.0122`) |

---

## 5. Draft Test Protocol Blind Spots (`results/phase3/sample_test_protocol.md`)
Draft test plans reference **ASTM E139** (*Standard Test Methods for Conducting Creep, Creep-Rupture, and Stress-Rupture Tests of Metallic Materials*) and **ISO 204** (*Metallic materials — Uniaxial creep testing in tension — Method of test*) with an explicit warning to verify latest active editions with the testing lab. Key blind spots flagged for experimental verification: casting porosity, heat-treatment solution/aging schedules, crystal orientation beyond $\pm 5^\circ$, oxidation/thin-wall thickness debit, and long-term TCP phase instability.
