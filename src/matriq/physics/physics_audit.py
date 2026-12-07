"""Finite-difference physics audit of ML models: implied stress exponent (n) and apparent activation energy (Q_app)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from matriq.audit.rule_pack import load_rule_pack, to_monotone_constraints
from matriq.models.baselines import (
    CORE_FEATURES,
    LarsonMillerRegressor,
    fit_gp,
    fit_xgb_with_params,
)

R_GAS_KJ_MOL_K = 8.314462618e-3

# Verified primary literature ranges from OpenAlex/CrossRef abstracts (never guessed from memory)
LITERATURE_RANGES = {
    "n_stress_exponent": {
        "range": [5.5, 16.0],
        "sources": [
            {
                "citation": "Kamaraj, Serin, Kolbe & Neuking (2003), Materialwissenschaft und Werkstofftechnik, DOI 10.1002/mawe.200390095",
                "reported_range": [5.5, 9.7],
                "conditions": "CMSX-4 double-shear creep, 950-1100 C, 80-155 MPa: 'Norton plots yield power law stress exponents ranging from 5.5 to 9.7.'",
            },
            {
                "citation": "Burger, Dlouhy, Yoshimi & Eggeler (2020), Materials Science and Engineering A, DOI 10.1016/j.msea.2020.139961",
                "reported_range": [14.0, 16.0],
                "conditions": "Ni-base single crystal low-T/high-stress shear creep (750 C, 300 MPa): 'stress exponents ... were identified as 16 (MCSS [01-1](111)) and 14 (MCSS [11-2](111)).'",
            },
        ],
    },
    "q_app_kj_mol": {
        "range": [460.0, 690.0],
        "sources": [
            {
                "citation": "Li, Tian, Fushun & Li (2011), Rare Metals, DOI 10.1007/s12598-011-0325-2",
                "reported_range": [465.0, 465.0],
                "conditions": "9%W single-crystal Ni-base superalloy uniaxial creep (1040 C): 'the apparent creep activation energy is measured to be about 465 kJ/mol.'",
            },
            {
                "citation": "Burger, Dlouhy, Yoshimi & Eggeler (2020), Materials Science and Engineering A, DOI 10.1016/j.msea.2020.139961",
                "reported_range": [460.0, 620.0],
                "conditions": "Ni-base single crystal shear creep (750 C, 300 MPa): 'apparent activation energies were identified as ... 620 kJ/mol and ... 460 kJ/mol.'",
            },
            {
                "citation": "Kamaraj, Serin, Kolbe & Neuking (2003), Materialwissenschaft und Werkstofftechnik, DOI 10.1002/mawe.200390095",
                "reported_range": [549.0, 690.0],
                "conditions": "CMSX-4 creep (950-1100 C): 'apparent activation energies between 549 and 690 kJ/mol were found.'",
            },
        ],
    },
}


def compute_implied_n_and_qapp(
    model,
    X: np.ndarray,
    feature_names: list[str] = CORE_FEATURES,
    rel_stress_step: float = 0.15,
    temp_step_K: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered finite-difference stress exponent n and activation energy Q_app (kJ/mol).

    Using Monkman-Grant (t_r proportional to 1 / eps_dot_min):
      n     = -(ln t_r(s+) - ln t_r(s-)) / (ln s+ - ln s-)
      Q_app = R * (ln t_r(T+) - ln t_r(T-)) / (1/T+ - 1/T-)
    """
    t_idx = feature_names.index("temperature_C")
    s_idx = feature_names.index("stress_MPa")

    # Stress perturbations
    X_s_hi = X.copy()
    X_s_lo = X.copy()
    s_hi = X[:, s_idx] * (1.0 + rel_stress_step)
    s_lo = np.maximum(X[:, s_idx] * (1.0 - rel_stress_step), 1.0)
    X_s_hi[:, s_idx] = s_hi
    X_s_lo[:, s_idx] = s_lo

    ln10 = np.log(10.0)
    ln_t_shi = model.predict(X_s_hi) * ln10
    ln_t_slo = model.predict(X_s_lo) * ln10
    n_vals = -(ln_t_shi - ln_t_slo) / (np.log(s_hi) - np.log(s_lo))

    # Temperature perturbations
    X_t_hi = X.copy()
    X_t_lo = X.copy()
    X_t_hi[:, t_idx] = X[:, t_idx] + temp_step_K
    X_t_lo[:, t_idx] = X[:, t_idx] - temp_step_K
    T_hi_K = X_t_hi[:, t_idx] + 273.15
    T_lo_K = X_t_lo[:, t_idx] + 273.15

    ln_t_thi = model.predict(X_t_hi) * ln10
    ln_t_tlo = model.predict(X_t_lo) * ln10
    q_vals = R_GAS_KJ_MOL_K * (ln_t_thi - ln_t_tlo) / ((1.0 / T_hi_K) - (1.0 / T_lo_K))
    return n_vals, q_vals


def _summarize_param(vals: np.ndarray, lit_range: list[float]) -> dict:
    lo, hi = lit_range
    med = float(np.median(vals))
    return {
        "median": med,
        "mean": float(np.mean(vals)),
        "q25": float(np.percentile(vals, 25)),
        "q75": float(np.percentile(vals, 75)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "pct_within_cited_range": float(np.mean((vals >= lo) & (vals <= hi))),
        "pct_below_cited_range": float(np.mean(vals < lo)),
        "pct_above_cited_range": float(np.mean(vals > hi)),
        "pct_non_positive_or_flat": float(np.mean(vals <= 1e-6)),
        "outside_cited_range_flag": bool(med < lo or med > hi),
    }


def run_physics_audit(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    X = df[CORE_FEATURES].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))

    pack = load_rule_pack(project_root / "rules" / "nickel_creep.yaml")
    all_constr = to_monotone_constraints(pack, CORE_FEATURES)
    xgb_params = {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 200, "min_child_weight": 3}

    models = {
        "xgb_unconstrained": fit_xgb_with_params(X, y, xgb_params, monotone_constraints=None, seed=42),
        "xgb_fixed_all_rules": fit_xgb_with_params(X, y, xgb_params, monotone_constraints=all_constr, seed=42),
        "LarsonMiller_Comp": LarsonMillerRegressor(use_composition=True, alpha=1.0, feature_names=CORE_FEATURES).fit(X, y),
        "GaussianProcess": fit_gp(X, y, seed=42),
    }

    n_range = LITERATURE_RANGES["n_stress_exponent"]["range"]
    q_range = LITERATURE_RANGES["q_app_kj_mol"]["range"]

    audit_models = {}
    step_sensitivity = {}
    for m_name, model in models.items():
        n_vals, q_vals = compute_implied_n_and_qapp(model, X, CORE_FEATURES, rel_stress_step=0.15, temp_step_K=25.0)
        audit_models[m_name] = {
            "n_stress_exponent": _summarize_param(n_vals, n_range),
            "q_app_kj_mol": _summarize_param(q_vals, q_range),
        }
        # Step-size sensitivity check (important to expose tree step-function flatness!)
        sens = {}
        for s_step, t_step in [(0.05, 10.0), (0.15, 25.0), (0.25, 50.0)]:
            ns, qs = compute_implied_n_and_qapp(model, X, CORE_FEATURES, rel_stress_step=s_step, temp_step_K=t_step)
            sens[f"dS_{int(s_step*100)}pct_dT_{int(t_step)}K"] = {
                "n_median": float(np.median(ns)),
                "n_pct_flat": float(np.mean(ns <= 1e-6)),
                "q_median_kj_mol": float(np.median(qs)),
                "q_pct_flat": float(np.mean(qs <= 1e-6)),
            }
        step_sensitivity[m_name] = sens

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_step_sizes": {"rel_stress_step": 0.15, "temp_step_K": 25.0},
        "literature_ranges": LITERATURE_RANGES,
        "models": audit_models,
        "step_size_sensitivity": step_sensitivity,
    }
    (out_dir / "physics_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[physics-audit] Implied n [5.5-16.0] & Q_app [460-690 kJ/mol]:")
    for m_name, d in audit_models.items():
        ns, qs = d["n_stress_exponent"], d["q_app_kj_mol"]
        print(
            f"  {m_name:20s} | n med={ns['median']:.2f} (in-range={ns['pct_within_cited_range']:.1%}, flat={ns['pct_non_positive_or_flat']:.1%}, flag={ns['outside_cited_range_flag']}) | "
            f"Q med={qs['median']:.1f} (in-range={qs['pct_within_cited_range']:.1%}, flat={qs['pct_non_positive_or_flat']:.1%}, flag={qs['outside_cited_range_flag']})"
        )
    return report


if __name__ == "__main__":
    run_physics_audit()
