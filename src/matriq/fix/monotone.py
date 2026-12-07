"""Monotone-constraint fix, Nadeau-Bengio corrected resampled t-test, and per-alloy comparison."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from matriq.audit.shap_audit import AUDITED_RULES, evaluate_models_audit
from matriq.models.baselines import CORE_FEATURES, compute_metrics, tune_and_fit_xgb
from matriq.splits.cv import get_alloy_grouped_splits


def nadeau_bengio_ttest(diffs: np.ndarray, n_train: float, n_test: float) -> dict:
    """Corrected resampled t-test (Nadeau & Bengio 2003, MLJ 52:239-281) across K folds."""
    diffs = np.asarray(diffs, dtype=float)
    K = len(diffs)
    mean_d = float(np.mean(diffs))
    var_d = float(np.var(diffs, ddof=1))
    corr_factor = (1.0 / K) + (n_test / n_train)
    se_corr = float(np.sqrt(corr_factor * var_d))
    df = K - 1
    if se_corr <= 1e-15:
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat = mean_d / se_corr
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    t_crit = float(student_t.ppf(0.975, df=df))
    return {
        "k_folds": int(K),
        "df": int(df),
        "mean_diff": mean_d,
        "std_diff": float(np.sqrt(var_d)),
        "corrected_se": se_corr,
        "ci95_corrected": [mean_d - t_crit * se_corr, mean_d + t_crit * se_corr],
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def _evaluate_paired_folds(
    df: pd.DataFrame,
    splits: list[dict],
    constraints_map: dict[str, int],
    label: str,
) -> tuple[dict, pd.DataFrame, dict]:
    constr_tuple = tuple(constraints_map.get(f, 0) for f in CORE_FEATURES)
    audit_summary, oof_df, _, fold_metrics = evaluate_models_audit(
        df, splits, CORE_FEATURES, monotone_constraints=constr_tuple, seed=42, label=label
    )
    return audit_summary, oof_df, {"constraints": constraints_map, "folds": fold_metrics}


def _per_alloy_comparison(df: pd.DataFrame, oof_before: pd.DataFrame, oof_after: pd.DataFrame) -> dict:
    err_b = np.abs(oof_before["y_pred_mean_log10"] - oof_before["y_true_log10"])
    err_a = np.abs(oof_after["y_pred_mean_log10"] - oof_after["y_true_log10"])
    tmp = pd.DataFrame({
        "alloy_id": df["alloy_id"],
        "alloy_name": df["alloy_name"],
        "abs_err_before": err_b,
        "abs_err_after": err_a,
    })
    per_alloy = tmp.groupby("alloy_id").agg(
        alloy_name=("alloy_name", "first"),
        n_tests=("abs_err_before", "count"),
        mae_before=("abs_err_before", "mean"),
        mae_after=("abs_err_after", "mean"),
    ).reset_index()
    per_alloy["delta_mae"] = per_alloy["mae_after"] - per_alloy["mae_before"]
    closer = int((per_alloy["delta_mae"] < -1e-4).sum())
    worse = int((per_alloy["delta_mae"] > 1e-4).sum())
    tied = int(len(per_alloy) - closer - worse)
    return {
        "distinct_alloys": int(len(per_alloy)),
        "closer_count": closer,
        "worse_count": worse,
        "tied_count": tied,
        "closer_fraction": float(closer / len(per_alloy)),
        "worse_fraction": float(worse / len(per_alloy)),
        "median_delta_mae": float(per_alloy["delta_mae"].median()),
        "top_5_improved_alloys": per_alloy.sort_values("delta_mae").head(5).to_dict(orient="records"),
        "top_5_degraded_alloys": per_alloy.sort_values("delta_mae", ascending=False).head(5).to_dict(orient="records"),
    }


def _plot_before_after(audit_before: dict, audit_after_all: dict, fig_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    rules_b = {r["feature"]: r for r in audit_before["rules"]}
    rules_a = {r["feature"]: r for r in audit_after_all["rules"]}
    feats = [r["feature"] for r in audit_before["rules"]]
    y_pos = np.arange(len(feats))

    shap_b = [rules_b[f]["shap_consistency_all"] for f in feats]
    shap_a = [rules_a[f]["shap_consistency_all"] for f in feats]
    axes[0].barh(y_pos - 0.18, shap_b, height=0.35, label="Unconstrained XGB", color="#ef4444", alpha=0.85)
    axes[0].barh(y_pos + 0.18, shap_a, height=0.35, label="Monotone-Fixed XGB (all 6 rules)", color="#16a34a", alpha=0.9)
    axes[0].axvline(0.5, color="#0f172a", linestyle="--", linewidth=1.1, label="Pass (0.50)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(feats)
    axes[0].set_xlim(-0.7, 1.05)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("SHAP Consistency Score")
    axes[0].set_title("SHAP Consistency: Before vs. After Monotone Constraints")
    axes[0].legend(fontsize=8)

    pert_b = [100.0 * rules_b[f]["perturbation_cp_wrong_step_rate"] for f in feats]
    pert_a = [100.0 * rules_a[f]["perturbation_cp_wrong_step_rate"] for f in feats]
    axes[1].barh(y_pos - 0.18, pert_b, height=0.35, label="Unconstrained XGB", color="#ef4444", alpha=0.85)
    axes[1].barh(y_pos + 0.18, pert_a, height=0.35, label="Monotone-Fixed XGB", color="#16a34a", alpha=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(feats)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Wrong-Direction Perturbation Steps (%)")
    axes[1].set_title("Direct Input Sweep Violations: Before vs. After")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def run_monotone_fix(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase1"

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    splits = get_alloy_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)

    cv_results = json.loads((out_dir / "cv_results.json").read_text(encoding="utf-8"))
    audit_before = json.loads((out_dir / "audit_before.json").read_text(encoding="utf-8"))
    oof_before = pd.read_csv(out_dir / "oof_shap_before.csv")

    unconstrained_folds = cv_results["alloy_grouped_cv"]["XGBoost"]["folds"]

    # Variant 1: constrain only rules that failed SHAP audit
    failed_constraints = {
        r["feature"]: r["expected_direction"]
        for r in audit_before["rules"]
        if not r["shap_pass"]
    }
    # Variant 2: constrain all 6 audited metallurgy rules
    all_constraints = {r["feature"]: r["direction"] for r in AUDITED_RULES}

    print(f"[fix] Failed-only constraints: {failed_constraints}", flush=True)
    audit_failed_only, oof_failed_only, folds_failed_only = _evaluate_paired_folds(
        df, splits, failed_constraints, "xgb_fixed_failed_only"
    )
    print(f"[fix] All-6-rules constraints: {all_constraints}", flush=True)
    audit_all_rules, oof_all_rules, folds_all_rules = _evaluate_paired_folds(
        df, splits, all_constraints, "xgb_fixed_all_rules"
    )

    oof_failed_only.to_csv(out_dir / "oof_shap_after_failed_only.csv", index=False)
    oof_all_rules.to_csv(out_dir / "oof_shap_after_all_rules.csv", index=False)

    def _compare_variant(var_folds: list[dict], var_oof: pd.DataFrame) -> dict:
        n_tr_mean = float(np.mean([f["n_train"] for f in var_folds]))
        n_te_mean = float(np.mean([f["n_test"] for f in var_folds]))
        paired = {}
        for metric in ("r2", "rmse", "mae", "within_2x", "within_3x"):
            b = np.array([f[metric] for f in unconstrained_folds], dtype=float)
            a = np.array([f[metric] for f in var_folds], dtype=float)
            diff = a - b
            paired[metric] = {
                "before_mean": float(np.mean(b)),
                "after_mean": float(np.mean(a)),
                **nadeau_bengio_ttest(diff, n_tr_mean, n_te_mean),
            }
        return {
            "paired_fold_tests_nadeau_bengio": paired,
            "per_alloy_comparison": _per_alloy_comparison(df, oof_before, var_oof),
            "fold_best_params": [f["best_params"] for f in var_folds],
        }

    comparison = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "xgb_fixed_failed_only": {
            "constraints": failed_constraints,
            **_compare_variant(folds_failed_only["folds"], oof_failed_only),
        },
        "xgb_fixed_all_rules": {
            "constraints": all_constraints,
            **_compare_variant(folds_all_rules["folds"], oof_all_rules),
        },
    }

    audit_after_bundle = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "xgb_fixed_failed_only": audit_failed_only,
        "xgb_fixed_all_rules": audit_all_rules,
    }
    (out_dir / "audit_after.json").write_text(json.dumps(audit_after_bundle, indent=2), encoding="utf-8")
    (out_dir / "fix_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    _plot_before_after(audit_before, audit_all_rules, out_dir / "figures" / "before_after_fix.png")

    for vname in ("xgb_fixed_failed_only", "xgb_fixed_all_rules"):
        p = comparison[vname]["paired_fold_tests_nadeau_bengio"]
        pa = comparison[vname]["per_alloy_comparison"]
        print(
            f"[fix:{vname}] R2: {p['r2']['before_mean']:.3f} -> {p['r2']['after_mean']:.3f} "
            f"(d={p['r2']['mean_diff']:+.4f}, p={p['r2']['p_value']:.3f}) | "
            f"RMSE: {p['rmse']['before_mean']:.4f} -> {p['rmse']['after_mean']:.4f} "
            f"(d={p['rmse']['mean_diff']:+.4f}, p={p['rmse']['p_value']:.3f}) | "
            f"Alloys closer/worse/tied: {pa['closer_count']}/{pa['worse_count']}/{pa['tied_count']}"
        )
    return comparison


if __name__ == "__main__":
    run_monotone_fix()
