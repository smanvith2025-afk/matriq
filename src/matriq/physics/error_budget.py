"""Monte Carlo error budget quantifying sensitivity of log10(life) to test & model uncertainties."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from matriq.audit.rule_pack import load_rule_pack, to_monotone_constraints
from matriq.models.baselines import CORE_ELEMENTS_ACTIVE, CORE_FEATURES, fit_xgb_with_params


def run_error_budget(
    project_root: Path | None = None,
    n_mc: int = 2000,
    seed: int = 42,
) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    p0_dir = project_root / "results" / "phase0"
    p1_dir = project_root / "results" / "phase1"
    out_dir = project_root / "results" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    hl_sum = json.loads((p0_dir / "headline_summary.json").read_text(encoding="utf-8"))
    fix_comp = json.loads((p1_dir / "fix_comparison.json").read_text(encoding="utf-8"))

    X = df[CORE_FEATURES].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))
    pack = load_rule_pack(project_root / "rules" / "nickel_creep.yaml")
    all_constr = to_monotone_constraints(pack, CORE_FEATURES)
    model = fit_xgb_with_params(
        X, y, {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 200, "min_child_weight": 3},
        monotone_constraints=all_constr, seed=42,
    )

    # Select 30 stratified evaluation rows across the headline dataset for representative MC perturbation
    rng = np.random.default_rng(seed)
    idx_sorted = np.argsort(y)
    sample_idx = idx_sorted[np.linspace(0, len(df) - 1, 30, dtype=int)]
    X_ref = X[sample_idx]
    y_base = model.predict(X_ref)

    t_idx = CORE_FEATURES.index("temperature_C")
    s_idx = CORE_FEATURES.index("stress_MPa")
    ni_idx = CORE_FEATURES.index("Ni")
    minor_elems = [e for e in CORE_ELEMENTS_ACTIVE if e != "Ni" and (df[e] > 0.05).sum() >= 10]
    minor_idx = [CORE_FEATURES.index(e) for e in minor_elems]

    # Physics reference scales for comparison (Kamaraj/Burger/Li midpoints: n=8.0, Q=500 kJ/mol)
    n_phys_ref = 8.0
    q_phys_kj = 500.0
    R_kj = 8.314462618e-3

    # 1. Temperature measurement/control uncertainty (sigma_T = 3.0 deg C, typical ASTM E139/ISO 204 band)
    dT = rng.normal(0.0, 3.0, size=(n_mc, len(sample_idx)))
    X_t = np.repeat(X_ref[None, :, :], n_mc, axis=0)
    X_t[:, :, t_idx] += dT
    pred_t = model.predict(X_t.reshape(-1, len(CORE_FEATURES))).reshape(n_mc, len(sample_idx))
    sd_temp_ml = float(np.sqrt(np.mean((pred_t - y_base[None, :]) ** 2)))
    T_K_ref = X_ref[:, t_idx] + 273.15
    dlog_t_phys = -(q_phys_kj / (R_kj * np.log(10.0))) * ((1.0 / (T_K_ref[None, :] + dT)) - (1.0 / T_K_ref[None, :]))
    sd_temp_phys = float(np.std(dlog_t_phys))

    # 2. Load / cross-section stress uncertainty (sigma_stress / stress = 1.0%)
    rel_ds = rng.normal(0.0, 0.01, size=(n_mc, len(sample_idx)))
    X_s = np.repeat(X_ref[None, :, :], n_mc, axis=0)
    X_s[:, :, s_idx] *= (1.0 + rel_ds)
    pred_s = model.predict(X_s.reshape(-1, len(CORE_FEATURES))).reshape(n_mc, len(sample_idx))
    sd_stress_ml = float(np.sqrt(np.mean((pred_s - y_base[None, :]) ** 2)))
    dlog_s_phys = -n_phys_ref * np.log10(np.clip(1.0 + rel_ds, 0.5, 1.5))
    sd_stress_phys = float(np.std(dlog_s_phys))

    # 3. Composition uncertainty (sigma = 0.10 wt% on active major/refractory elements, balanced onto Ni)
    X_c = np.repeat(X_ref[None, :, :], n_mc, axis=0)
    for m_i in minor_idx:
        active_col = X_c[:, :, m_i] > 0.05
        noise = rng.normal(0.0, 0.10, size=(n_mc, len(sample_idx))) * active_col
        new_val = np.maximum(X_c[:, :, m_i] + noise, 0.0)
        delta = new_val - X_c[:, :, m_i]
        X_c[:, :, m_i] = new_val
        X_c[:, :, ni_idx] = np.maximum(X_c[:, :, ni_idx] - delta, 0.0)
    pred_c = model.predict(X_c.reshape(-1, len(CORE_FEATURES))).reshape(n_mc, len(sample_idx))
    sd_comp_ml = float(np.sqrt(np.mean((pred_c - y_base[None, :]) ** 2)))

    # 4. Crystal orientation misalignment (sigma_theta = 5 deg off [001]): reduced-order Schmid/elastic proxy
    # Proxy: off-axis tilt theta introduces ~0.5*(1 - cos(theta))..sin^2(theta) resolved-shear & modulus mismatch;
    # documented explicitly as an assumed reduced-order sensitivity proxy (not directly learned by composition ML).
    theta_rad = np.deg2rad(np.abs(rng.normal(0.0, 5.0, size=n_mc)))
    # Reduced-order effective stress multiplier ~ (1 / cos(theta))^2 for load-axis area projection + slip-system factor
    eff_stress_mult = 1.0 / (np.cos(theta_rad) ** 2)
    sd_misalign_proxy = float(np.std(-n_phys_ref * np.log10(eff_stress_mult)))

    # 5-7. Empirical scatter & model epistemic errors from Phase 0 & Phase 1
    scatter_same_ht = hl_sum["headline"]["scatter_floor"]["genuine_repeat_tests_same_ht"]["pooled_within_group_sd_log10"]
    scatter_incl_ht = hl_sum["headline"]["scatter_floor"]["all_identical_core_inputs_incl_ht_variants"]["pooled_within_group_sd_log10"]
    epistemic_rmse = fix_comp["xgb_fixed_all_rules"]["paired_fold_tests_nadeau_bengio"]["rmse"]["after_mean"]

    budget_items = [
        {
            "source": "Model epistemic uncertainty (unseen alloy RMSE, Phase 1)",
            "kind": "model_epistemic",
            "assumption": "Alloy-grouped 5x10 CV RMSE of xgb_fixed_all_rules",
            "sigma_log10_life": float(epistemic_rmse),
            "factor_1sigma": float(10.0 ** epistemic_rmse),
            "physics_proxy_sigma_log10": None,
        },
        {
            "source": "Unmodeled heat-treatment + repeat-test scatter (Phase 0)",
            "kind": "experimental_and_process",
            "assumption": "Pooled within-group SD across 21 identical-core-input groups (47 rows)",
            "sigma_log10_life": float(scatter_incl_ht),
            "factor_1sigma": float(10.0 ** scatter_incl_ht),
            "physics_proxy_sigma_log10": None,
        },
        {
            "source": "Pure specimen repeat-test scatter (same HT, Phase 0)",
            "kind": "experimental_repeat",
            "assumption": "Pooled within-group SD across 3 pure repeat groups (6 rows)",
            "sigma_log10_life": float(scatter_same_ht),
            "factor_1sigma": float(10.0 ** scatter_same_ht),
            "physics_proxy_sigma_log10": None,
        },
        {
            "source": "Composition measurement error (+/-0.10 wt% per active element)",
            "kind": "input_mc_ml",
            "assumption": "Gaussian sigma=0.10 wt% on active minor elements balanced on Ni (N_MC=2000)",
            "sigma_log10_life": sd_comp_ml,
            "factor_1sigma": float(10.0 ** sd_comp_ml),
            "physics_proxy_sigma_log10": None,
        },
        {
            "source": "Applied load / stress error (+/-1.0%)",
            "kind": "input_mc_ml_and_physics",
            "assumption": "Gaussian sigma_stress/stress=1.0%; physics proxy uses n=8.0",
            "sigma_log10_life": float(max(sd_stress_ml, sd_stress_phys)),
            "ml_perturbed_sigma_log10": sd_stress_ml,
            "physics_proxy_sigma_log10": sd_stress_phys,
            "factor_1sigma": float(10.0 ** max(sd_stress_ml, sd_stress_phys)),
        },
        {
            "source": "Test temperature error (+/-3.0 deg C)",
            "kind": "input_mc_ml_and_physics",
            "assumption": "Gaussian sigma_T=3.0 C; physics proxy uses Q_app=500 kJ/mol",
            "sigma_log10_life": float(max(sd_temp_ml, sd_temp_phys)),
            "ml_perturbed_sigma_log10": sd_temp_ml,
            "physics_proxy_sigma_log10": sd_temp_phys,
            "factor_1sigma": float(10.0 ** max(sd_temp_ml, sd_temp_phys)),
        },
        {
            "source": "Crystal misalignment (+/-5 deg off [001], reduced-order proxy)",
            "kind": "assumed_physics_proxy",
            "assumption": "Assumed geometric cos(theta)^-2 stress amplification with n=8.0 (not ML-derived)",
            "sigma_log10_life": sd_misalign_proxy,
            "factor_1sigma": float(10.0 ** sd_misalign_proxy),
            "physics_proxy_sigma_log10": sd_misalign_proxy,
        },
    ]
    budget_items.sort(key=lambda d: d["sigma_log10_life"], reverse=True)
    for rank, item in enumerate(budget_items, start=1):
        item["rank"] = rank

    # Combined root-sum-square experimental + input error (excluding epistemic) vs total
    input_rss = float(np.sqrt(sd_temp_phys**2 + sd_stress_phys**2 + sd_comp_ml**2 + sd_misalign_proxy**2))
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_mc": int(n_mc),
        "seed": int(seed),
        "n_reference_conditions": int(len(sample_idx)),
        "note": (
            "Tree models (XGBoost) are piecewise-constant on small +/-3 C or +/-1% steps, so ML-perturbed SD "
            "can underestimate continuous physical sensitivity; therefore both ML-perturbed and reduced-order "
            "physics-proxy sensitivities (n=8.0, Q=500 kJ/mol) are reported for T and stress."
        ),
        "input_measurement_rss_log10": input_rss,
        "ranked_budget": budget_items,
    }
    (out_dir / "error_budget.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[error-budget] Ranked uncertainty sources (sigma log10 h):")
    for it in budget_items:
        print(f"  #{it['rank']} {it['source']:58s}: {it['sigma_log10_life']:.4f} ({it['factor_1sigma']:.2f}x)")
    return out


if __name__ == "__main__":
    run_error_budget()
