# Draft Uniaxial Creep-Rupture Test Protocol — Liu2020_Row_116

> **DRAFT ONLY: Confirm the latest active editions of ASTM E139 and ISO 204, specimen geometry, thermocouple calibration tolerances, and extensometry setup with your accredited testing laboratory before execution.**

## 1. Applicable Standards
- ASTM E139 — Standard Test Methods for Conducting Creep, Creep-Rupture, and Stress-Rupture Tests of Metallic Materials
- ISO 204 — Metallic materials — Uniaxial creep testing in tension — Method of test

## 2. Target Alloy & OOD Screening
- **Alloy:** `Liu2020_Row_116`
- **OOD Distance (kNN-3 standardized):** `1.1281` (95th-pct threshold `4.0683`; **In-Domain**)
- **Nominal Composition (wt%):** Al=6.5, B=0.004, C=0.05, Co=10.0, Cr=5.0, Hf=0.15, Mo=1.5, Ni=61.781, Re=4.0, Ta=7.0, W=4.0, Y=0.015

## 3. Simulation-Derived Test Matrix
- **Primary Furnace Window (90% Cross-Conformal):** `50.9 h` to `638.6 h` (point prediction `180.3 h` at `977.2 C`, `162.9 MPa`).

| Condition | Temp (°C) | Stress (MPa) | Predicted Life (h) | 90% Conformal Window (h) | Replicates | Rationale |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `C1_blade_critical` | 977.2 | 162.9 | 180.3 | 50.9–638.6 | 2 | Emergent critical section from 1D rotating-blade reduced-order profile. |
| `C2_high_stress_accelerated` | 977.2 | 195.5 | — | Exploratory | 2 | +20% stress check to measure local Norton stress exponent n and validate power-law slope. |
| `C3_elevated_temp_screen` | 1007.2 | 162.9 | — | Exploratory | 2 | +30 C check to estimate apparent activation energy Q_app and gamma-prime rafting stability. |

## 4. Known Model Blind Spots (Verify Experimentally)
- Casting microporosity and interdendritic shrinkage voids (model trained on nominal composition only).
- Solution & multi-step aging heat-treatment schedule (Phase 1 ablation showed HT adds +0.067 R2; unmodeled HT variants exhibit 1.90x pooled scatter).
- Crystal misorientation off [001] beyond +/-5 deg and secondary [010]/[110] orientation effects.
- High-temperature oxidation, hot corrosion, and thin-wall thickness debit in hollow turbine airfoils.
- Long-term (>5,000 h) microstructural instability and brittle TCP phase precipitation.
