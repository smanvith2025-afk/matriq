"""Shared prediction, OOD, conformal, TreeSHAP, 3-stage curve, blade, and protocol engine."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

from matriq.audit.rule_pack import load_rule_pack
from matriq.models.baselines import CORE_ELEMENTS_ACTIVE, CORE_FEATURES, fit_xgb_with_params
from matriq.physics.blade_1d import simulate_blade_1d
from matriq.physics.creep_curve import CALIBRATION_DISCLAIMER, simulate_creep_curve
from matriq.physics.protocol_generator import generate_test_protocol, render_protocol_markdown
from matriq.uncertainty.conformal import _compute_alloy_knn_distance, _train_ood_threshold

DEFAULT_XGB_PARAMS = {
    "n_estimators": 250,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 3,
}


def compute_leave_one_alloy_out_knn_distances(
    X_scaled: np.ndarray,
    alloys: np.ndarray,
    k: int = 3,
) -> np.ndarray:
    """Compute exact leave-one-alloy-out kNN-k distance per row in standardized space."""
    uniq_alloys = np.unique(alloys)
    dists_all = np.linalg.norm(X_scaled[:, None, :] - X_scaled[None, :, :], axis=2)
    loo_dists = np.zeros(len(X_scaled), dtype=float)
    for a in uniq_alloys:
        m_a = alloys == a
        other_alloys = [oa for oa in uniq_alloys if oa != a]
        dists_other = np.column_stack(
            [dists_all[np.ix_(m_a, alloys == oa)].min(axis=1) for oa in other_alloys]
        )
        k_eff = min(k, dists_other.shape[1])
        loo_dists[m_a] = np.partition(dists_other, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
    return loo_dists


def build_conformal_and_ood_payload(
    pred_log10: float,
    hw80: float,
    hw90: float,
    knn_dist: float,
    threshold_p95: float,
    uncertainty_summary: dict[str, Any],
    y_true_log10: float | None = None,
) -> dict[str, Any]:
    """Assemble Per-Prediction Reliability Signal dictionary from Phase 1 conformal + OOD outputs."""
    lo80, hi80 = float(10.0 ** (pred_log10 - hw80)), float(10.0 ** (pred_log10 + hw80))
    lo90, hi90 = float(10.0 ** (pred_log10 - hw90)), float(10.0 ** (pred_log10 + hw90))
    cov80 = bool((pred_log10 - hw80) <= y_true_log10 <= (pred_log10 + hw80)) if y_true_log10 is not None else None
    cov90 = bool((pred_log10 - hw90) <= y_true_log10 <= (pred_log10 + hw90)) if y_true_log10 is not None else None

    ood_block = uncertainty_summary["ood_detection_knn3_p95"]
    return {
        "conformal_80": {
            "half_width_log10": float(hw80),
            "factor_half_width": float(10.0 ** hw80),
            "low_h": lo80,
            "high_h": hi80,
            "low_log10": float(pred_log10 - hw80),
            "high_log10": float(pred_log10 + hw80),
            "covers_truth": cov80,
            "empirical_coverage": float(
                uncertainty_summary["conformal"]["xgb_fixed_all_rules"]["nominal_80pct"]["empirical_coverage"]
            ),
        },
        "conformal_90": {
            "half_width_log10": float(hw90),
            "factor_half_width": float(10.0 ** hw90),
            "low_h": lo90,
            "high_h": hi90,
            "low_log10": float(pred_log10 - hw90),
            "high_log10": float(pred_log10 + hw90),
            "covers_truth": cov90,
            "empirical_coverage": float(
                uncertainty_summary["conformal"]["xgb_fixed_all_rules"]["nominal_90pct"]["empirical_coverage"]
            ),
        },
        "ood": {
            "knn3_distance": float(knn_dist),
            "threshold_p95": float(threshold_p95),
            "is_ood": bool(knn_dist > threshold_p95),
            "in_domain_rmse": float(ood_block["in_domain_metrics_fixed_xgb"]["rmse"]),
            "ood_rmse": float(ood_block["ood_metrics_fixed_xgb"]["rmse"]),
            "in_domain_r2": float(ood_block["in_domain_metrics_fixed_xgb"]["r2"]),
            "ood_r2": float(ood_block["ood_metrics_fixed_xgb"]["r2"]),
        },
    }


class MatriqInferenceEngine:
    """Lazy-loaded inference engine for live Digital Twin slider predictions."""

    def __init__(self, project_root: Path | None = None):
        if project_root is None:
            project_root = Path(__file__).resolve().parents[3]
        self.project_root = project_root

        df = pd.read_csv(project_root / "data" / "processed" / "headline_creep.csv")
        rule_pack = load_rule_pack(project_root / "rules" / "nickel_creep.yaml")
        self.rules = list(rule_pack.rules)
        constraints_map = {r.feature: r.direction for r in self.rules}
        constraints = tuple(constraints_map.get(f, 0) for f in CORE_FEATURES)

        X = df[CORE_FEATURES].to_numpy(dtype=float)
        y = np.log10(df["life_h"].to_numpy(dtype=float))
        alloys = df["alloy_id"].to_numpy()

        self.scaler = StandardScaler().fit(X)
        self.X_scaled = self.scaler.transform(X)
        self.alloys = alloys
        self.ood_threshold_p95 = _train_ood_threshold(self.X_scaled, alloys, k=3, pct=95.0)

        self.model_before = fit_xgb_with_params(X, y, DEFAULT_XGB_PARAMS, monotone_constraints=None, seed=42)
        self.model_fixed = fit_xgb_with_params(X, y, DEFAULT_XGB_PARAMS, monotone_constraints=constraints, seed=42)

        self.explainer_before = shap.TreeExplainer(self.model_before)
        self.explainer_fixed = shap.TreeExplainer(self.model_fixed)

        self.uncertainty = json.loads(
            (project_root / "results" / "phase1" / "uncertainty_ood.json").read_text(encoding="utf-8")
        )
        self.hw80 = float(self.uncertainty["conformal"]["xgb_fixed_all_rules"]["nominal_80pct"]["mean_half_width_log10"])
        self.hw90 = float(self.uncertainty["conformal"]["xgb_fixed_all_rules"]["nominal_90pct"]["mean_half_width_log10"])

        head_summary = json.loads(
            (project_root / "results" / "phase0" / "headline_summary.json").read_text(encoding="utf-8")
        )
        self.repeat_scatter_sd = float(
            head_summary["headline"]["scatter_floor"]["genuine_repeat_tests_same_ht"]["pooled_within_group_sd_log10"]
        )

    def predict_custom(
        self,
        features: dict[str, float],
        rpm: float = 12000.0,
        t_peak_C: float = 1050.0,
        alloy_name: str = "Custom Design Alloy",
    ) -> dict[str, Any]:
        """Run full live prediction + conformal + OOD + TreeSHAP + physics + test protocol."""
        row_vec = np.array([[float(features.get(f, 0.0)) for f in CORE_FEATURES]], dtype=float)
        pred_before_log10 = float(self.model_before.predict(row_vec)[0])
        pred_fixed_log10 = float(self.model_fixed.predict(row_vec)[0])
        pred_before_h = float(10.0 ** pred_before_log10)
        pred_fixed_h = float(10.0 ** pred_fixed_log10)

        q_scaled = self.scaler.transform(row_vec)
        knn_dist = float(_compute_alloy_knn_distance(self.X_scaled, self.alloys, q_scaled, k=3)[0])

        per_pred_trust = build_conformal_and_ood_payload(
            pred_log10=pred_fixed_log10,
            hw80=self.hw80,
            hw90=self.hw90,
            knn_dist=knn_dist,
            threshold_p95=self.ood_threshold_p95,
            uncertainty_summary=self.uncertainty,
            y_true_log10=None,
        )

        shap_b = np.asarray(self.explainer_before.shap_values(row_vec))[0]
        shap_a = np.asarray(self.explainer_fixed.shap_values(row_vec))[0]
        shap_comparison = []
        for rule in self.rules:
            idx = CORE_FEATURES.index(rule.feature)
            shap_comparison.append({
                "feature": rule.feature,
                "value": float(row_vec[0, idx]),
                "units": rule.units,
                "tier": rule.tier,
                "expected_direction": int(rule.direction),
                "shap_before": float(shap_b[idx]),
                "shap_after": float(shap_a[idx]),
                "cp_viol_frac_before": None,
                "cp_viol_frac_after": None,
            })

        temp_c = float(features.get("temperature_C", 980.0))
        stress_mpa = float(features.get("stress_MPa", 220.0))
        composition = {el: float(features.get(el, 0.0)) for el in CORE_ELEMENTS_ACTIVE}
        alloy_row = {f: float(features.get(f, 0.0)) for f in CORE_FEATURES}

        curve_before = simulate_creep_curve(pred_before_h, temp_c, stress_mpa, n_points=100)
        curve_fixed = simulate_creep_curve(pred_fixed_h, temp_c, stress_mpa, n_points=100)
        blade = simulate_blade_1d(
            alloy_row=alloy_row,
            model=self.model_fixed,
            rpm=float(rpm),
            t_peak_C=float(t_peak_C),
        )

        proto = generate_test_protocol(
            alloy_name=alloy_name,
            composition_wt=composition,
            critical_temp_C=blade["summary"]["critical_temperature_C"],
            critical_stress_MPa=blade["summary"]["critical_stress_MPa"],
            predicted_life_h=blade["summary"]["emergent_blade_life_h"],
            conformal_90_half_width_log10=self.hw90,
            ood_flagged=per_pred_trust["ood"]["is_ood"],
            ood_distance=knn_dist,
            ood_threshold=self.ood_threshold_p95,
            repeat_scatter_sd_log10=self.repeat_scatter_sd,
        )

        return {
            "mode": "live_inference",
            "id": "custom_live",
            "row_idx": None,
            "alloy_id": None,
            "alloy_name": alloy_name,
            "generation": "Custom / Live Input",
            "source_citation": "Live user input evaluated against headline_creep.csv",
            "selection_rule": {
                "code": "live_custom_slider",
                "badge": "Live Inference",
                "description": "User-specified alloy composition and test conditions predicted on demand.",
            },
            "conditions": {
                "temperature_C": temp_c,
                "stress_MPa": stress_mpa,
                "composition": composition,
            },
            "predictions": {
                "lab_truth_h": None,
                "lab_truth_log10": None,
                "first_model_h": pred_before_h,
                "first_model_log10": pred_before_log10,
                "matriq_fixed_h": pred_fixed_h,
                "matriq_fixed_log10": pred_fixed_log10,
                "abs_err_before_log10": None,
                "abs_err_after_log10": None,
            },
            "per_prediction_trust": per_pred_trust,
            "shap_comparison": shap_comparison,
            "creep_curves": {
                "lab_truth": None,
                "first_model": curve_before,
                "matriq_fixed": curve_fixed,
            },
            "blade_1d": blade,
            "test_protocol": {
                "data": proto,
                "markdown": render_protocol_markdown(proto),
            },
            "disclaimers": {
                "non_fea": blade["honesty_label"],
                "calibration_circularity": CALIBRATION_DISCLAIMER,
            },
        }


@lru_cache(maxsize=1)
def get_engine() -> MatriqInferenceEngine:
    return MatriqInferenceEngine()
