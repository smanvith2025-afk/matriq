"""Deterministic static JSON exporter for MATRIQ Virtual Creep-Test Lab (Phase 4)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from matriq.api.inference import (
    DEFAULT_XGB_PARAMS,
    build_conformal_and_ood_payload,
    compute_leave_one_alloy_out_knn_distances,
)
from matriq.audit.rule_pack import load_rule_pack
from matriq.models.baselines import CORE_ELEMENTS_ACTIVE, CORE_FEATURES, fit_xgb_with_params
from matriq.physics.blade_1d import simulate_blade_1d
from matriq.physics.creep_curve import CALIBRATION_DISCLAIMER, simulate_creep_curve
from matriq.physics.protocol_generator import generate_test_protocol, render_protocol_markdown
from matriq.uncertainty.conformal import _train_ood_threshold


def select_deterministic_demo_rows(
    df: pd.DataFrame,
    shap_after: pd.DataFrame,
    ood_dists: np.ndarray,
) -> list[dict[str, Any]]:
    """Select 4 demo alloys strictly by pre-declared error quantiles and max OOD distance."""
    err_after = np.abs(shap_after["y_true_log10"].to_numpy(float) - shap_after["y_pred_mean_log10"].to_numpy(float))
    order = np.lexsort((np.arange(len(df)), err_after))
    n = len(order)

    specs = [
        ("best_case_q05", "Best-Case (q05 Err)", 0.05, "5th-percentile held-out absolute error across all 377 OOF rows sorted by (|err_after|, row_idx)."),
        ("near_median_q50", "Near-Median (q50 Err)", 0.50, "50th-percentile (median) held-out absolute error across all 377 OOF rows sorted by (|err_after|, row_idx)."),
        ("worst_case_q95", "Worst-Case (q95 Err)", 0.95, "95th-percentile held-out absolute error across all 377 OOF rows sorted by (|err_after|, row_idx)."),
    ]
    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    for code, badge, q, desc in specs:
        rank_pos = min(int(round(q * (n - 1))), n - 1)
        row_idx = int(order[rank_pos])
        used_indices.add(row_idx)
        selected.append({
            "row_idx": row_idx,
            "code": code,
            "badge": badge,
            "description": desc,
        })

    ood_order = np.argsort(-ood_dists)
    max_ood_idx = next(int(i) for i in ood_order if int(i) not in used_indices)
    selected.append({
        "row_idx": max_ood_idx,
        "code": "highest_ood_distance",
        "badge": "Highest OOD Distance",
        "description": "Row with maximum leave-one-alloy-out kNN-3 standardized distance across all 377 headline rows.",
    })
    return selected


def export_static_twin_bundle(project_root: Path | None = None) -> dict[str, Any]:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]

    proc_dir = project_root / "data" / "processed"
    p0_dir = project_root / "results" / "phase0"
    p1_dir = project_root / "results" / "phase1"
    p2_dir = project_root / "results" / "phase2"
    p3_dir = project_root / "results" / "phase3"
    p4_dir = project_root / "results" / "phase4"
    app_data_dir = project_root / "app" / "public" / "data"
    p4_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    shap_before = pd.read_csv(p1_dir / "oof_shap_before.csv")
    shap_after = pd.read_csv(p1_dir / "oof_shap_after_all_rules.csv")

    head_summary = json.loads((p0_dir / "headline_summary.json").read_text(encoding="utf-8"))
    cv_raw = json.loads((p1_dir / "cv_results.json").read_text(encoding="utf-8"))
    fix_comp = json.loads((p1_dir / "fix_comparison.json").read_text(encoding="utf-8"))
    uncertainty = json.loads((p1_dir / "uncertainty_ood.json").read_text(encoding="utf-8"))
    flag_val = json.loads((p1_dir / "flag_validation.json").read_text(encoding="utf-8"))
    trust_report = json.loads((p2_dir / "trust_report.json").read_text(encoding="utf-8"))
    physics_audit = json.loads((p3_dir / "physics_audit.json").read_text(encoding="utf-8"))
    error_budget = json.loads((p3_dir / "error_budget.json").read_text(encoding="utf-8"))

    rule_pack = load_rule_pack(project_root / "rules" / "nickel_creep.yaml")
    constraints_map = {r.feature: r.direction for r in rule_pack.rules}
    constraints = tuple(constraints_map.get(f, 0) for f in CORE_FEATURES)

    X = df[CORE_FEATURES].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))
    alloys = df["alloy_id"].to_numpy()

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    ood_threshold = _train_ood_threshold(X_scaled, alloys, k=3, pct=95.0)
    ood_dists = compute_leave_one_alloy_out_knn_distances(X_scaled, alloys, k=3)

    # Fit fixed model strictly for radial 1D blade section queries (T(z), sigma(z));
    # point predictions come directly from held-out Phase 1 OOF CSVs.
    fixed_model_blade = fit_xgb_with_params(X, y, DEFAULT_XGB_PARAMS, monotone_constraints=constraints, seed=42)

    hw80 = float(uncertainty["conformal"]["xgb_fixed_all_rules"]["nominal_80pct"]["mean_half_width_log10"])
    hw90 = float(uncertainty["conformal"]["xgb_fixed_all_rules"]["nominal_90pct"]["mean_half_width_log10"])
    repeat_sd = float(
        head_summary["headline"]["scatter_floor"]["genuine_repeat_tests_same_ht"]["pooled_within_group_sd_log10"]
    )

    selections = select_deterministic_demo_rows(df, shap_after, ood_dists)
    demo_alloys: list[dict[str, Any]] = []

    for sel in selections:
        ridx = sel["row_idx"]
        row = df.iloc[ridx]
        sb_row = shap_before.iloc[ridx]
        sa_row = shap_after.iloc[ridx]

        y_true_log10 = float(sa_row["y_true_log10"])
        pred_before_log10 = float(sb_row["y_pred_mean_log10"])
        pred_after_log10 = float(sa_row["y_pred_mean_log10"])
        lab_h = float(10.0 ** y_true_log10)
        before_h = float(10.0 ** pred_before_log10)
        after_h = float(10.0 ** pred_after_log10)

        trust_payload = build_conformal_and_ood_payload(
            pred_log10=pred_after_log10,
            hw80=hw80,
            hw90=hw90,
            knn_dist=float(ood_dists[ridx]),
            threshold_p95=ood_threshold,
            uncertainty_summary=uncertainty,
            y_true_log10=y_true_log10,
        )

        shap_rows = []
        for rule in rule_pack.rules:
            f = rule.feature
            shap_rows.append({
                "feature": f,
                "value": float(row[f]),
                "units": rule.units,
                "tier": rule.tier,
                "expected_direction": int(rule.direction),
                "shap_before": float(sb_row[f"shap_{f}"]),
                "shap_after": float(sa_row[f"shap_{f}"]),
                "cp_viol_frac_before": float(sb_row[f"cp_viol_frac_{f}"]),
                "cp_viol_frac_after": float(sa_row[f"cp_viol_frac_{f}"]),
            })

        temp_c = float(row["temperature_C"])
        stress_mpa = float(row["stress_MPa"])
        composition = {el: float(row[el]) for el in CORE_ELEMENTS_ACTIVE}
        alloy_dict = {f: float(row[f]) for f in CORE_FEATURES}

        curve_true = simulate_creep_curve(lab_h, temp_c, stress_mpa, n_points=100)
        curve_before = simulate_creep_curve(before_h, temp_c, stress_mpa, n_points=100)
        curve_after = simulate_creep_curve(after_h, temp_c, stress_mpa, n_points=100)
        blade = simulate_blade_1d(alloy_row=alloy_dict, model=fixed_model_blade)

        proto = generate_test_protocol(
            alloy_name=f"{row['alloy_name']} (alloy_id={int(row['alloy_id'])})",
            composition_wt=composition,
            critical_temp_C=blade["summary"]["critical_temperature_C"],
            critical_stress_MPa=blade["summary"]["critical_stress_MPa"],
            predicted_life_h=blade["summary"]["emergent_blade_life_h"],
            conformal_90_half_width_log10=hw90,
            ood_flagged=trust_payload["ood"]["is_ood"],
            ood_distance=float(ood_dists[ridx]),
            ood_threshold=ood_threshold,
            repeat_scatter_sd_log10=repeat_sd,
        )

        demo_alloys.append({
            "mode": "static_precomputed",
            "id": sel["code"],
            "row_idx": int(ridx),
            "alloy_id": int(row["alloy_id"]),
            "alloy_name": str(row["alloy_name"]),
            "generation": str(row["generation"]),
            "source_citation": str(row["source_citation"]),
            "selection_rule": {
                "code": sel["code"],
                "badge": sel["badge"],
                "description": sel["description"],
            },
            "conditions": {
                "temperature_C": temp_c,
                "stress_MPa": stress_mpa,
                "composition": composition,
            },
            "predictions": {
                "lab_truth_h": lab_h,
                "lab_truth_log10": y_true_log10,
                "first_model_h": before_h,
                "first_model_log10": pred_before_log10,
                "matriq_fixed_h": after_h,
                "matriq_fixed_log10": pred_after_log10,
                "abs_err_before_log10": float(abs(y_true_log10 - pred_before_log10)),
                "abs_err_after_log10": float(abs(y_true_log10 - pred_after_log10)),
            },
            "per_prediction_trust": trust_payload,
            "shap_comparison": shap_rows,
            "creep_curves": {
                "lab_truth": curve_true,
                "first_model": curve_before,
                "matriq_fixed": curve_after,
            },
            "blade_1d": blade,
            "test_protocol": {
                "data": proto,
                "markdown": render_protocol_markdown(proto),
            },
        })

    # Compact empirical feature bounds for sliders and UI display
    feature_ranges = {}
    for f in CORE_FEATURES:
        col = df[f].to_numpy(dtype=float)
        feature_ranges[f] = {
            "min": float(np.min(col)),
            "p05": float(np.percentile(col, 5)),
            "median": float(np.median(col)),
            "p95": float(np.percentile(col, 95)),
            "max": float(np.max(col)),
        }

    # Compact CV leaderboard across all splits from Phase 1
    cv_leaderboard = {
        "alloy_grouped_cv": {
            m: vals["summary"] for m, vals in cv_raw["alloy_grouped_cv"].items()
        },
        "random_cv": {
            m: vals["summary"] for m, vals in cv_raw["random_cv"].items()
        },
        "source_grouped_cv": {
            m: vals["summary"] for m, vals in cv_raw["source_grouped_cv"]["models"].items()
        },
        "generation_grouped_logo": {
            m: {
                "summary": vals["summary"],
                "folds": vals.get("folds", []),
            }
            for m, vals in cv_raw["generation_grouped_logo"].items()
        },
        "random_vs_grouped_drop": cv_raw["random_vs_grouped_drop"],
        "fix_comparison_summary": {
            "xgb_fixed_all_rules": {
                "paired_tests": fix_comp["xgb_fixed_all_rules"]["paired_fold_tests_nadeau_bengio"],
                "per_alloy": fix_comp["xgb_fixed_all_rules"]["per_alloy_comparison"],
            },
            "xgb_fixed_failed_only": {
                "paired_tests": fix_comp["xgb_fixed_failed_only"]["paired_fold_tests_nadeau_bengio"],
                "per_alloy": fix_comp["xgb_fixed_failed_only"]["per_alloy_comparison"],
            },
        },
    }

    rules_catalog = [
        {
            "feature": r.feature,
            "direction": r.direction,
            "tier": r.tier,
            "units": r.units,
            "valid_range": list(r.valid_range),
            "shap_threshold": r.shap_threshold,
            "mechanism": r.mechanism,
            "caveat": r.caveat,
            "reference": r.reference,
        }
        for r in rule_pack.rules
    ]

    bundle = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": "1.0.0",
        "disclaimers": {
            "non_fea": "Reduced-order 1D rotating rod model (NOT finite-element analysis; blade stretching is illustrative).",
            "calibration_circularity": CALIBRATION_DISCLAIMER,
            "evidence_separation": (
                "Per-prediction reliability signals (held-out ground truth, cross-conformal 80%/90% intervals, "
                "and kNN-3 OOD distance) are strictly separated from model-level physics & metallurgy diagnostics "
                "(TreeSHAP direction, ceteris-paribus sweeps, and finite-difference n/Q_app checks). "
                "Phase 1 flag validation showed global sweep/SHAP-sign flags are NOT reliable per-row error detectors."
            ),
        },
        "selection_policy": (
            "All 4 demo alloys are selected deterministically by sorting the 377 held-out OOF rows "
            "(xgb_fixed_all_rules) by (abs_err_log10, row_idx) and taking q05 (best-case), q50 (near-median), "
            "q95 (worst-case), plus the maximum leave-one-alloy-out kNN-3 standardized OOD distance row."
        ),
        "feature_ranges": feature_ranges,
        "rules_catalog": rules_catalog,
        "demo_alloys": demo_alloys,
        "trust_report": trust_report,
        "cv_leaderboard": cv_leaderboard,
        "physics_audit": physics_audit,
        "error_budget": error_budget,
        "uncertainty_ood": uncertainty,
        "flag_validation": flag_val,
    }

    text = json.dumps(bundle, indent=2)
    (p4_dir / "twin_bundle.json").write_text(text, encoding="utf-8")
    (app_data_dir / "twin_bundle.json").write_text(text, encoding="utf-8")
    return bundle


if __name__ == "__main__":
    out = export_static_twin_bundle()
    names = [f"{a['selection_rule']['code']}:{a['alloy_name']}" for a in out["demo_alloys"]]
    print(f"[phase4] Exported twin_bundle.json with {len(names)} deterministic demo alloys: {names}")
