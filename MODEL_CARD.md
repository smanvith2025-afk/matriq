# MODEL CARD — MATRIQ

> **Status:** Phase 0 (Data Audit) in progress. No ML models have been trained yet.
> This model card will be populated from `results/` artifacts in Phase 1 and finalized in Phase 5.

## Planned Scope
- **Task:** Predicting creep rupture life ($\log_{10}(\text{life\_h})$) of Ni-based single-crystal superalloys from chemical composition (wt%), temperature ($^\circ\text{C}$), and applied stress ($\text{MPa}$).
- **Models:** XGBoost (main + monotone-constrained fix), Random Forest, Linear Regression, Larson–Miller baseline.
- **Audit & Physics:** TreeSHAP monotonicity/consistency audit against YAML metallurgy rules (`rules/nickel_creep.yaml`) and reduced-order physics-based creep curve integration (NOT finite-element analysis).
