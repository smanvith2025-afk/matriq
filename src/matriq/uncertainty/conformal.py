"""Conformal prediction intervals, quantile regression, and OOD distance detection."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from matriq.audit.shap_audit import AUDITED_RULES
from matriq.data.audit_raw import classify_generation
from matriq.models.baselines import CORE_FEATURES, compute_metrics, fit_xgb_with_params, tune_and_fit_xgb
from matriq.splits.cv import get_alloy_grouped_splits


def _conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    n = len(residuals)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(residuals, q_level, method="higher"))


def _compute_alloy_knn_distance(
    X_train_scaled: np.ndarray,
    alloys_train: np.ndarray,
    X_query_scaled: np.ndarray,
    k: int = 3,
) -> np.ndarray:
    """Mean Euclidean distance from each query row to the k nearest distinct training alloys."""
    uniq_alloys = np.unique(alloys_train)
    alloy_masks = [alloys_train == a for a in uniq_alloys]
    # Distance matrix (n_query, n_train)
    dists_all = np.linalg.norm(X_query_scaled[:, None, :] - X_train_scaled[None, :, :], axis=2)
    # Min distance to each distinct training alloy
    dists_per_alloy = np.column_stack([dists_all[:, m].min(axis=1) for m in alloy_masks])
    k_eff = min(k, dists_per_alloy.shape[1])
    nearest_k = np.partition(dists_per_alloy, k_eff - 1, axis=1)[:, :k_eff]
    return nearest_k.mean(axis=1)


def _train_ood_threshold(X_train_scaled: np.ndarray, alloys_train: np.ndarray, k: int = 3, pct: float = 95.0) -> float:
    """Leave-one-alloy-out 95th percentile distance inside training set."""
    uniq_alloys = np.unique(alloys_train)
    dists_all = np.linalg.norm(X_train_scaled[:, None, :] - X_train_scaled[None, :, :], axis=2)
    loo_dists = np.zeros(len(X_train_scaled), dtype=float)
    for a in uniq_alloys:
        m_a = alloys_train == a
        other_alloys = [oa for oa in uniq_alloys if oa != a]
        dists_other = np.column_stack([dists_all[np.ix_(m_a, alloys_train == oa)].min(axis=1) for oa in other_alloys])
        k_eff = min(k, dists_other.shape[1])
        loo_dists[m_a] = np.partition(dists_other, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
    return float(np.percentile(loo_dists, pct))


def run_uncertainty_and_ood(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase1"

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    df["generation"] = classify_generation(df)
    X = df[CORE_FEATURES].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))
    alloys = df["alloy_id"].to_numpy()
    gens = df["generation"].to_numpy()

    splits = get_alloy_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)
    all_constraints = tuple({r["feature"]: r["direction"] for r in AUDITED_RULES}.get(f, 0) for f in CORE_FEATURES)

    cv_path = out_dir / "cv_results.json"
    fix_path = out_dir / "fix_comparison.json"
    unconst_params = (
        [f["best_params"] for f in json.loads(cv_path.read_text(encoding="utf-8"))["alloy_grouped_cv"]["XGBoost"]["folds"]]
        if cv_path.exists() else None
    )
    fixed_params = (
        json.loads(fix_path.read_text(encoding="utf-8"))["xgb_fixed_all_rules"].get("fold_best_params")
        if fix_path.exists() else None
    )

    conformal_logs = {
        "xgb_unconstrained": {80: [], 90: []},
        "xgb_fixed_all_rules": {80: [], 90: []},
    }
    quantile_logs = {80: [], 90: []}
    ood_rows = []

    for f_idx, sp in enumerate(splits):
        tr, te = sp["train_idx"], sp["test_idx"]

        # 1. Cross-conformal intervals for Unconstrained & Fixed XGB
        for m_name, constr, p_list in [
            ("xgb_unconstrained", None, unconst_params),
            ("xgb_fixed_all_rules", all_constraints, fixed_params),
        ]:
            if p_list is not None:
                best_p = p_list[f_idx]
                model = fit_xgb_with_params(X[tr], y[tr], best_p, monotone_constraints=constr, seed=42)
            else:
                model, best_p = tune_and_fit_xgb(X[tr], y[tr], alloys[tr], monotone_constraints=constr, seed=42)
            # Inner 5-fold alloy-grouped OOF residuals for conformal calibration
            gkf = GroupKFold(n_splits=5)
            inner_res = np.zeros(len(tr), dtype=float)
            for itr, iva in gkf.split(X[tr], groups=alloys[tr]):
                im = fit_xgb_with_params(X[tr][itr], y[tr][itr], best_p, monotone_constraints=constr, seed=42)
                inner_res[iva] = np.abs(y[tr][iva] - im.predict(X[tr][iva]))

            pred_te = model.predict(X[te])
            for nom in (80, 90):
                alpha = 1.0 - nom / 100.0
                q = _conformal_quantile(inner_res, alpha)
                lo = pred_te - q
                hi = pred_te + q
                cov = (y[te] >= lo) & (y[te] <= hi)
                for idx_pos, row_idx in enumerate(te):
                    conformal_logs[m_name][nom].append({
                        "row_idx": int(row_idx),
                        "generation": str(gens[row_idx]),
                        "covered": bool(cov[idx_pos]),
                        "width_log10": float(2.0 * q),
                        "half_width_log10": float(q),
                    })

        # 2. Quantile XGBoost (80% = [0.10, 0.90], 90% = [0.05, 0.95])
        for nom, ql, qh in [(80, 0.10, 0.90), (90, 0.05, 0.95)]:
            m_lo = XGBRegressor(
                objective="reg:quantileerror", quantile_alpha=ql,
                max_depth=4, learning_rate=0.05, n_estimators=200, min_child_weight=3,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, tree_method="exact",
            ).fit(X[tr], y[tr])
            m_hi = XGBRegressor(
                objective="reg:quantileerror", quantile_alpha=qh,
                max_depth=4, learning_rate=0.05, n_estimators=200, min_child_weight=3,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, tree_method="exact",
            ).fit(X[tr], y[tr])
            p_lo = m_lo.predict(X[te])
            p_hi = np.maximum(m_hi.predict(X[te]), p_lo)
            cov = (y[te] >= p_lo) & (y[te] <= p_hi)
            for idx_pos, row_idx in enumerate(te):
                quantile_logs[nom].append({
                    "row_idx": int(row_idx),
                    "generation": str(gens[row_idx]),
                    "covered": bool(cov[idx_pos]),
                    "width_log10": float(p_hi[idx_pos] - p_lo[idx_pos]),
                    "half_width_log10": float(0.5 * (p_hi[idx_pos] - p_lo[idx_pos])),
                })

        # 3. OOD distance detector (k=3 nearest training alloys in standardized feature space)
        scaler = StandardScaler().fit(X[tr])
        X_tr_s = scaler.transform(X[tr])
        X_te_s = scaler.transform(X[te])
        thresh = _train_ood_threshold(X_tr_s, alloys[tr], k=3, pct=95.0)
        d_te = _compute_alloy_knn_distance(X_tr_s, alloys[tr], X_te_s, k=3)
        # Use fixed model prediction for In-Domain vs OOD accuracy check
        if fixed_params is not None:
            fixed_m = fit_xgb_with_params(X[tr], y[tr], fixed_params[f_idx], monotone_constraints=all_constraints, seed=42)
        else:
            fixed_m, _ = tune_and_fit_xgb(X[tr], y[tr], alloys[tr], monotone_constraints=all_constraints, seed=42)
        p_fixed = fixed_m.predict(X[te])
        for idx_pos, row_idx in enumerate(te):
            ood_rows.append({
                "row_idx": int(row_idx),
                "alloy_id": int(alloys[row_idx]),
                "generation": str(gens[row_idx]),
                "knn_dist": float(d_te[idx_pos]),
                "threshold": float(thresh),
                "is_ood": bool(d_te[idx_pos] > thresh),
                "y_true": float(y[row_idx]),
                "y_pred_fixed": float(p_fixed[idx_pos]),
            })

    def _summarize_intervals(rows: list[dict]) -> dict:
        rdf = pd.DataFrame(rows)
        per_gen = {}
        for g, grp in rdf.groupby("generation"):
            per_gen[str(g)] = {
                "n_evals": int(len(grp)),
                "coverage": float(grp["covered"].mean()),
                "mean_width_log10": float(grp["width_log10"].mean()),
            }
        mean_hw = float(rdf["half_width_log10"].mean())
        return {
            "empirical_coverage": float(rdf["covered"].mean()),
            "mean_width_log10": float(rdf["width_log10"].mean()),
            "mean_half_width_log10": mean_hw,
            "mean_factor_half_width": float(10.0 ** mean_hw),
            "per_generation": per_gen,
        }

    ood_df = pd.DataFrame(ood_rows)
    in_dom = ood_df[~ood_df["is_ood"]]
    out_dom = ood_df[ood_df["is_ood"]]

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "conformal": {
            m_name: {f"nominal_{nom}pct": _summarize_intervals(rows) for nom, rows in noms.items()}
            for m_name, noms in conformal_logs.items()
        },
        "quantile_xgb": {
            f"nominal_{nom}pct": _summarize_intervals(rows) for nom, rows in quantile_logs.items()
        },
        "ood_detection_knn3_p95": {
            "n_evals": int(len(ood_df)),
            "ood_flagged_evals": int(len(out_dom)),
            "ood_flagged_rate": float(ood_df["is_ood"].mean()),
            "ood_rate_by_generation": {str(g): float(grp["is_ood"].mean()) for g, grp in ood_df.groupby("generation")},
            "in_domain_metrics_fixed_xgb": compute_metrics(in_dom["y_true"].to_numpy(), in_dom["y_pred_fixed"].to_numpy()) if len(in_dom) else {},
            "ood_metrics_fixed_xgb": compute_metrics(out_dom["y_true"].to_numpy(), out_dom["y_pred_fixed"].to_numpy()) if len(out_dom) else {},
        },
    }
    (out_dir / "uncertainty_ood.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[uncertainty] Conformal 80% / 90% coverage (fixed XGB):",
          f"{result['conformal']['xgb_fixed_all_rules']['nominal_80pct']['empirical_coverage']:.1%} /",
          f"{result['conformal']['xgb_fixed_all_rules']['nominal_90pct']['empirical_coverage']:.1%}")
    print("[ood] OOD rate:", f"{result['ood_detection_knn3_p95']['ood_flagged_rate']:.1%}",
          "| In-Domain RMSE:", f"{result['ood_detection_knn3_p95']['in_domain_metrics_fixed_xgb']['rmse']:.3f}",
          "| OOD RMSE:", f"{result['ood_detection_knn3_p95']['ood_metrics_fixed_xgb'].get('rmse', float('nan')):.3f}")
    return result


if __name__ == "__main__":
    run_uncertainty_and_ood()
