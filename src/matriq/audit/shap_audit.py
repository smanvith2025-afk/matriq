"""TreeSHAP + Direct Perturbation Metallurgy Audit and Root-Cause Investigation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from matriq.models.baselines import CORE_FEATURES, compute_metrics, fit_xgb_with_params, tune_and_fit_xgb
from matriq.splits.cv import get_alloy_grouped_splits

AUDITED_RULES = [
    {"feature": "temperature_C", "direction": -1, "tier": "hard", "pass_threshold": 0.5},
    {"feature": "stress_MPa", "direction": -1, "tier": "hard", "pass_threshold": 0.5},
    {"feature": "Re", "direction": 1, "tier": "soft", "pass_threshold": 0.5},
    {"feature": "W", "direction": 1, "tier": "soft", "pass_threshold": 0.5},
    {"feature": "Ta", "direction": 1, "tier": "soft", "pass_threshold": 0.5},
    {"feature": "Mo", "direction": 1, "tier": "soft", "pass_threshold": 0.5},
]

TOL_STEP = 1e-6


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rho, _ = spearmanr(x, y)
    return float(rho) if np.isfinite(rho) else float("nan")


def run_perturbation_sweep(
    model,
    X_te: np.ndarray,
    X_tr: np.ndarray,
    feature_names: list[str],
    rules: list[dict],
    n_grid: int = 25,
) -> tuple[dict, np.ndarray]:
    """Sweep each audited feature across [q05, q95] of X_tr and count wrong-direction moves.

    Returns:
      - per_rule_counts: dict keyed by feature with step/row counts for ceteris_paribus and ni_balanced
      - row_cp_violation: boolean matrix (len(X_te), len(rules)) indicating >=1 CP violation on that row
    """
    ni_idx = feature_names.index("Ni") if "Ni" in feature_names else None
    n_te = len(X_te)
    row_cp_violation = np.zeros((n_te, len(rules)), dtype=bool)
    counts = {}

    for r_i, rule in enumerate(rules):
        feat = rule["feature"]
        d_exp = rule["direction"]
        f_idx = feature_names.index(feat)
        q05 = float(np.quantile(X_tr[:, f_idx], 0.05))
        q95 = float(np.quantile(X_tr[:, f_idx], 0.95))
        lo = 0.0 if q05 == 0.0 else q05
        if q95 <= lo:
            q95 = float(np.max(X_tr[:, f_idx]))
        grid = np.linspace(lo, q95, n_grid)

        # Ceteris paribus vectorized batch: (n_te * n_grid, n_features)
        X_batch = np.repeat(X_te, n_grid, axis=0)
        X_batch[:, f_idx] = np.tile(grid, n_te)
        preds = model.predict(X_batch).reshape(n_te, n_grid)
        diffs = np.diff(preds, axis=1)  # shape (n_te, n_grid - 1)
        wrong_cp = (d_exp * diffs) < -TOL_STEP
        row_cp_violation[:, r_i] = wrong_cp.any(axis=1)

        cp_wrong_steps = int(wrong_cp.sum())
        cp_total_steps = int(wrong_cp.size)
        cp_rows_viol = int(row_cp_violation[:, r_i].sum())

        # Ni-balanced sweep for alloying elements
        ni_wrong_steps = 0
        ni_total_steps = 0
        ni_rows_viol = 0
        if ni_idx is not None and feat not in ("temperature_C", "stress_MPa", "Ni"):
            X_ni = np.repeat(X_te, n_grid, axis=0)
            orig_f = np.repeat(X_te[:, f_idx], n_grid)
            new_f = np.tile(grid, n_te)
            new_ni = np.repeat(X_te[:, ni_idx], n_grid) - (new_f - orig_f)
            X_ni[:, f_idx] = new_f
            X_ni[:, ni_idx] = new_ni
            preds_ni = model.predict(X_ni).reshape(n_te, n_grid)
            valid_mask = new_ni.reshape(n_te, n_grid) >= 0.0
            valid_pairs = valid_mask[:, 1:] & valid_mask[:, :-1]
            diffs_ni = np.diff(preds_ni, axis=1)
            wrong_ni = ((d_exp * diffs_ni) < -TOL_STEP) & valid_pairs
            ni_wrong_steps = int(wrong_ni.sum())
            ni_total_steps = int(valid_pairs.sum())
            ni_rows_viol = int(wrong_ni.any(axis=1).sum())

        counts[feat] = {
            "cp_wrong_steps": cp_wrong_steps,
            "cp_total_steps": cp_total_steps,
            "cp_rows_violated": cp_rows_viol,
            "cp_rows_total": n_te,
            "ni_wrong_steps": ni_wrong_steps,
            "ni_total_steps": ni_total_steps,
            "ni_rows_violated": ni_rows_viol,
        }
    return counts, row_cp_violation


def evaluate_models_audit(
    df: pd.DataFrame,
    splits: list[dict],
    feature_names: list[str] = CORE_FEATURES,
    monotone_constraints: tuple[int, ...] | None = None,
    seed: int = 42,
    label: str = "xgb_unconstrained",
    fold_params_list: list[dict] | None = None,
    rules: list[dict] | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, list[dict]]:
    """Fit XGBoost across alloy-grouped 5x10 folds and run SHAP + perturbation audits."""
    active_rules = rules if rules is not None else AUDITED_RULES
    X = df[feature_names].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))
    groups = df["alloy_id"].to_numpy()
    n = len(df)
    n_repeats = max(sp["repeat"] for sp in splits) + 1

    # Accumulators per repeat for SHAP consistency CIs and perturbation totals
    shap_per_repeat = np.zeros((n_repeats, n, len(feature_names)), dtype=float)
    pred_per_repeat = np.zeros((n_repeats, n), dtype=float)
    cp_viol_per_repeat = np.zeros((n_repeats, n, len(active_rules)), dtype=bool)
    pert_totals = {
        r["feature"]: {
            "cp_wrong_steps": 0, "cp_total_steps": 0, "cp_rows_violated": 0, "cp_rows_total": 0,
            "ni_wrong_steps": 0, "ni_total_steps": 0, "ni_rows_violated": 0,
        }
        for r in active_rules
    }
    fold_records = []

    for f_idx, sp in enumerate(splits):
        tr, te = sp["train_idx"], sp["test_idx"]
        rep = sp["repeat"]
        if fold_params_list is not None:
            best_p = fold_params_list[f_idx]
            model = fit_xgb_with_params(X[tr], y[tr], best_p, monotone_constraints=monotone_constraints, seed=seed)
        else:
            model, best_p = tune_and_fit_xgb(
                X[tr], y[tr], groups[tr], monotone_constraints=monotone_constraints, seed=seed
            )
        y_hat_te = model.predict(X[te])
        pred_per_repeat[rep, te] = y_hat_te
        m = compute_metrics(y[te], y_hat_te)
        fold_records.append({
            "repeat": sp["repeat"],
            "fold": sp["fold"],
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "best_params": best_p,
            **m,
        })
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X[te])
        shap_per_repeat[rep, te, :] = sv

        fold_counts, row_viol = run_perturbation_sweep(model, X[te], X[tr], feature_names, active_rules)
        cp_viol_per_repeat[rep, te, :] = row_viol
        for feat, d in fold_counts.items():
            for k, v in d.items():
                pert_totals[feat][k] += v

    # Aggregate mean OOF SHAP & predictions across repeats
    mean_shap = shap_per_repeat.mean(axis=0)
    mean_pred = pred_per_repeat.mean(axis=0)
    cp_viol_any_rate = cp_viol_per_repeat.mean(axis=0)  # fraction of repeats where row violated rule

    # Score each rule
    rules_report = []
    for r_i, rule in enumerate(active_rules):
        feat = rule["feature"]
        d_exp = rule["direction"]
        f_idx = feature_names.index(feat)
        x_col = X[:, f_idx]
        active_mask = x_col > 0.0

        rep_scores_all = [
            d_exp * _safe_spearman(x_col, shap_per_repeat[r, :, f_idx]) for r in range(n_repeats)
        ]
        rep_scores_act = [
            d_exp * _safe_spearman(x_col[active_mask], shap_per_repeat[r, active_mask, f_idx])
            for r in range(n_repeats)
        ]
        mean_score_all = float(d_exp * _safe_spearman(x_col, mean_shap[:, f_idx]))
        mean_score_act = float(d_exp * _safe_spearman(x_col[active_mask], mean_shap[active_mask, f_idx]))

        pt = pert_totals[feat]
        cp_wrong_rate = pt["cp_wrong_steps"] / max(pt["cp_total_steps"], 1)
        cp_row_rate = pt["cp_rows_violated"] / max(pt["cp_rows_total"], 1)
        ni_wrong_rate = pt["ni_wrong_steps"] / max(pt["ni_total_steps"], 1) if pt["ni_total_steps"] > 0 else None

        rules_report.append({
            "feature": feat,
            "expected_direction": d_exp,
            "tier": rule["tier"],
            "pass_threshold": rule["pass_threshold"],
            "shap_consistency_all": mean_score_all,
            "shap_consistency_all_repeat_mean": float(np.nanmean(rep_scores_all)),
            "shap_consistency_all_repeat_ci95": [
                float(np.nanmean(rep_scores_all) - 1.96 * np.nanstd(rep_scores_all, ddof=1) / np.sqrt(n_repeats))
                if n_repeats > 1 else mean_score_all,
                float(np.nanmean(rep_scores_all) + 1.96 * np.nanstd(rep_scores_all, ddof=1) / np.sqrt(n_repeats))
                if n_repeats > 1 else mean_score_all,
            ],
            "shap_consistency_active_gt0": mean_score_act,
            "active_row_count": int(active_mask.sum()),
            "shap_pass": bool(np.isfinite(mean_score_all) and mean_score_all >= rule["pass_threshold"]),
            "perturbation_cp_wrong_step_rate": float(cp_wrong_rate),
            "perturbation_cp_rows_violated_rate": float(cp_row_rate),
            "perturbation_ni_balanced_wrong_step_rate": float(ni_wrong_rate) if ni_wrong_rate is not None else None,
            "perturbation_counts": pt,
        })

    oof_df = pd.DataFrame({
        "row_idx": np.arange(n),
        "alloy_id": df["alloy_id"].to_numpy(),
        "y_true_log10": y,
        "y_pred_mean_log10": mean_pred,
    })
    for r_i, rule in enumerate(active_rules):
        f = rule["feature"]
        oof_df[f"shap_{f}"] = mean_shap[:, feature_names.index(f)]
        oof_df[f"cp_viol_frac_{f}"] = cp_viol_any_rate[:, r_i]

    shap_df = pd.DataFrame(mean_shap, columns=[f"shap_{f}" for f in feature_names])
    summary = {
        "label": label,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(n),
        "n_alloys": int(df["alloy_id"].nunique()),
        "n_repeats": int(n_repeats),
        "rules_passed_count": int(sum(1 for r in rules_report if r["shap_pass"])),
        "rules_total_count": int(len(rules_report)),
        "rules": rules_report,
    }
    return summary, oof_df, shap_df, fold_records


def investigate_failures(df: pd.DataFrame, oof_df: pd.DataFrame, rules_report: list[dict], target_col: str = "life_h") -> dict:
    """Investigate why any audited rule failed via correlations & partial correlation."""
    candidate_cols = ["temperature_C", "stress_MPa", "Re", "W", "Ta", "Mo", "Cr", "Co", "Al", "Ti", "Ru", "Ni"]
    key_cols = [c for c in candidate_cols if c in df.columns]
    for r in rules_report:
        if r["feature"] in df.columns and r["feature"] not in key_cols:
            key_cols.append(r["feature"])
    sub = df[key_cols].copy()
    sub["log10_life_h"] = np.log10(df[target_col].to_numpy(dtype=float))
    spear = sub.corr(method="spearman")
    pear = sub.corr(method="pearson")

    failed_feats = [r["feature"] for r in rules_report if not r["shap_pass"]]
    investigations = {}
    for feat in failed_feats:
        corrs = spear[feat].drop(labels=[feat]).sort_values(key=lambda s: s.abs(), ascending=False)
        ctrl_cols = [c for c in ["temperature_C", "stress_MPa", "Re", "W", "Cr"] if c in df.columns and c != feat]
        if ctrl_cols:
            C = sub[ctrl_cols].to_numpy(dtype=float)
            C_aug = np.column_stack([np.ones(len(sub)), C])
            x_f = sub[feat].to_numpy(dtype=float)
            y_l = sub["log10_life_h"].to_numpy(dtype=float)
            rx = x_f - C_aug @ np.linalg.lstsq(C_aug, x_f, rcond=None)[0]
            ry = y_l - C_aug @ np.linalg.lstsq(C_aug, y_l, rcond=None)[0]
            partial_rho = _safe_spearman(rx, ry)
        else:
            partial_rho = float("nan")

        entry = {
            "raw_spearman_with_log10_life": float(spear.loc[feat, "log10_life_h"]),
            "partial_spearman_controlling_confounders": float(partial_rho),
            "top_spearman_confounders": {str(k): float(v) for k, v in corrs.head(6).items()},
        }
        if "Re" in df.columns and f"shap_{feat}" in oof_df.columns:
            re_zero = df["Re"] == 0
            entry["shap_consistency_when_Re_eq_0"] = float(
                _safe_spearman(df.loc[re_zero, feat].to_numpy(), oof_df.loc[re_zero, f"shap_{feat}"].to_numpy())
            )
            entry["shap_consistency_when_Re_gt_0"] = float(
                _safe_spearman(df.loc[~re_zero, feat].to_numpy(), oof_df.loc[~re_zero, f"shap_{feat}"].to_numpy())
            )
        investigations[feat] = entry
    return {
        "failed_features": failed_feats,
        "spearman_matrix_key_cols": {k: {c: float(v) for c, v in row.items()} for k, row in spear.to_dict().items()},
        "pearson_matrix_key_cols": {k: {c: float(v) for c, v in row.items()} for k, row in pear.to_dict().items()},
        "root_cause_details": investigations,
    }


def make_phase1_figures(
    df: pd.DataFrame,
    cv_results: dict,
    audit_before: dict,
    oof_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Random vs Alloy-Grouped bar chart
    models = ["XGBoost", "RandomForest", "GaussianProcess", "LarsonMiller_Comp", "Ridge", "LinearRegression", "LarsonMiller_Pure"]
    rand_r2 = [cv_results["random_cv"][m]["summary"]["r2"]["mean"] for m in models]
    grp_r2 = [cv_results["alloy_grouped_cv"][m]["summary"]["r2"]["mean"] for m in models]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 0.18, rand_r2, width=0.35, label="Random 5x10 CV (84.2% alloy leakage)", color="#94a3b8")
    ax.bar(x + 0.18, grp_r2, width=0.35, label="Alloy-Grouped 5x10 CV (0% leakage)", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("R² on log10(rupture life [h])")
    ax.set_title("Random vs. Alloy-Grouped Generalization Drop (n=377 tests, 139 alloys)")
    ax.axhline(0, color="#334155", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "random_vs_grouped_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Correlation heatmap explaining confounding
    cols = ["temperature_C", "stress_MPa", "Re", "W", "Ta", "Mo", "Cr", "Co", "Al", "Ti", "Ru"]
    corr = df[cols].assign(log10_life=np.log10(df["life_h"])).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr.columns, fontsize=8.5)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    ax.set_title("Feature & Target Spearman Correlation Matrix (Confounding Audit)")
    fig.tight_layout()
    fig.savefig(fig_dir / "correlation_heatmap.png", dpi=180)
    plt.close(fig)

    # 3. SHAP Audit Scorecard + Mo vs Re confounding scatter
    rules = audit_before["rules"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    names = [r["feature"] for r in rules]
    scores = [r["shap_consistency_all"] for r in rules]
    colors = ["#16a34a" if r["shap_pass"] else "#dc2626" for r in rules]
    axes[0].barh(names, scores, color=colors)
    axes[0].axvline(0.5, color="#0f172a", linestyle="--", linewidth=1.2, label="Pass threshold (0.50)")
    axes[0].axvline(0.0, color="#64748b", linewidth=0.8)
    axes[0].set_xlim(-0.8, 1.05)
    axes[0].set_xlabel("SHAP Consistency Score (expected_dir * Spearman rho)")
    axes[0].set_title("Unconstrained XGBoost Metallurgy Audit")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right panel: SHAP dependence of most-failing rule (or Mo) colored by Re
    fail_feat = audit_before["investigation"]["failed_features"][0] if audit_before["investigation"]["failed_features"] else "Mo"
    sc = axes[1].scatter(
        df[fail_feat], oof_df[f"shap_{fail_feat}"], c=df["Re"], cmap="viridis", alpha=0.8, edgecolors="k", linewidths=0.3
    )
    axes[1].axhline(0, color="#64748b", linestyle=":", linewidth=0.9)
    axes[1].set_xlabel(f"{fail_feat} (wt%)")
    axes[1].set_ylabel(f"Mean OOF TreeSHAP({fail_feat})")
    axes[1].set_title(f"Why {fail_feat} Fails Audit: SHAP({fail_feat}) Colored by Re (wt%)")
    fig.colorbar(sc, ax=axes[1], label="Re (wt%)")
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_audit_before.png", dpi=180)
    plt.close(fig)


def run_before_audit(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    splits = get_alloy_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)
    cv_path = out_dir / "cv_results.json"
    cv_results = json.loads(cv_path.read_text(encoding="utf-8")) if cv_path.exists() else None
    fold_params_list = None
    if cv_results is not None:
        folds = cv_results["alloy_grouped_cv"]["XGBoost"]["folds"]
        if folds and "best_params" in folds[0]:
            fold_params_list = [f["best_params"] for f in folds]

    audit, oof_df, shap_df, _ = evaluate_models_audit(
        df, splits, CORE_FEATURES, None, seed=42, label="xgb_unconstrained", fold_params_list=fold_params_list
    )
    audit["investigation"] = investigate_failures(df, oof_df, audit["rules"])

    oof_df.to_csv(out_dir / "oof_shap_before.csv", index=False)
    shap_df.to_csv(out_dir / "oof_shap_all_features_before.csv", index=False)
    (out_dir / "audit_before.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    if cv_results is not None:
        make_phase1_figures(df, cv_results, audit, oof_df, out_dir / "figures")

    print(f"[audit-before] Passed {audit['rules_passed_count']}/{audit['rules_total_count']} rules:")
    for r in audit["rules"]:
        print(
            f"  {r['feature']:14s} dir={r['expected_direction']:+d} | "
            f"SHAP_all={r['shap_consistency_all']:+.3f} (active={r['shap_consistency_active_gt0']:+.3f}) "
            f"[{'PASS' if r['shap_pass'] else 'FAIL'}] | "
            f"CP_wrong_steps={r['perturbation_cp_wrong_step_rate']:.1%} "
            f"(rows_viol={r['perturbation_cp_rows_violated_rate']:.1%})"
        )
    return audit


if __name__ == "__main__":
    run_before_audit()
