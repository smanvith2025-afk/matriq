"""Evaluate MATRIQ models across random, alloy-grouped, generation-grouped, and source-grouped splits,
plus pre-declared sensitivity runs and heat-treatment/CALPHAD ablations.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from matriq.data.audit_raw import classify_generation
from matriq.models.baselines import (
    CORE_FEATURES,
    LarsonMillerRegressor,
    compute_metrics,
    fit_gp,
    fit_linear,
    tune_and_fit_rf,
    tune_and_fit_ridge,
    tune_and_fit_xgb,
)
from matriq.splits.cv import (
    get_alloy_grouped_splits,
    get_generation_grouped_splits,
    get_random_splits,
    get_source_grouped_splits,
)


def _aggregate_fold_metrics(fold_rows: list[dict], metric_keys: list[str]) -> dict:
    summary = {}
    for k in metric_keys:
        vals = np.array([r[k] for r in fold_rows], dtype=float)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        se = sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        summary[k] = {
            "mean": mean,
            "std": sd,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se],
        }
    return summary


def _alloy_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alloys: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Clustered bootstrap by alloy_id for generation-grouped small-N confidence intervals."""
    rng = np.random.default_rng(seed)
    uniq_alloys = np.unique(alloys)
    alloy_to_idx = {a: np.where(alloys == a)[0] for a in uniq_alloys}
    n_alloys = len(uniq_alloys)
    boot_metrics: dict[str, list[float]] = {k: [] for k in ("r2", "rmse", "mae", "within_2x", "within_3x")}
    for _ in range(n_boot):
        sampled = rng.choice(uniq_alloys, size=n_alloys, replace=True)
        idx = np.concatenate([alloy_to_idx[a] for a in sampled])
        m = compute_metrics(y_true[idx], y_pred[idx])
        for k, v in m.items():
            boot_metrics[k].append(v)
    ci = {}
    for k, vals in boot_metrics.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr):
            ci[k] = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        else:
            ci[k] = [float("nan"), float("nan")]
    return ci


def _run_cv_suite(
    df: pd.DataFrame,
    splits: list[dict],
    feature_cols: list[str],
    group_col_for_inner: str | None,
    models_to_run: list[str],
    seed: int = 42,
    save_oof_name: str | None = None,
) -> tuple[dict, pd.DataFrame | None]:
    X = df[feature_cols].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))
    groups = df[group_col_for_inner].to_numpy() if group_col_for_inner else None

    fold_records: dict[str, list[dict]] = {m: [] for m in models_to_run}
    oof_rows = []

    for sp in splits:
        tr, te = sp["train_idx"], sp["test_idx"]
        g_tr = groups[tr] if groups is not None else None
        preds_fold = {}

        if "XGBoost" in models_to_run:
            xgb_m, xgb_p = tune_and_fit_xgb(X[tr], y[tr], g_tr, seed=seed)
            preds_fold["XGBoost"] = xgb_m.predict(X[te])
        else:
            xgb_p = None
        if "RandomForest" in models_to_run:
            rf_m, rf_p = tune_and_fit_rf(X[tr], y[tr], g_tr, seed=seed)
            preds_fold["RandomForest"] = rf_m.predict(X[te])
        if "LinearRegression" in models_to_run:
            lr_m = fit_linear(X[tr], y[tr])
            preds_fold["LinearRegression"] = lr_m.predict(X[te])
        if "Ridge" in models_to_run:
            rd_m, _ = tune_and_fit_ridge(X[tr], y[tr], g_tr, seed=seed)
            preds_fold["Ridge"] = rd_m.predict(X[te])
        if "LarsonMiller_Pure" in models_to_run:
            lm_m = LarsonMillerRegressor(use_composition=False, feature_names=feature_cols).fit(X[tr], y[tr])
            preds_fold["LarsonMiller_Pure"] = lm_m.predict(X[te])
        if "LarsonMiller_Comp" in models_to_run:
            lmc_m = LarsonMillerRegressor(use_composition=True, alpha=1.0, feature_names=feature_cols).fit(X[tr], y[tr])
            preds_fold["LarsonMiller_Comp"] = lmc_m.predict(X[te])
        if "GaussianProcess" in models_to_run:
            gp_m = fit_gp(X[tr], y[tr], seed=seed)
            preds_fold["GaussianProcess"] = gp_m.predict(X[te])

        for m_name, y_hat in preds_fold.items():
            metrics = compute_metrics(y[te], y_hat)
            f_rec = {
                "repeat": sp["repeat"],
                "fold": sp["fold"],
                "name": sp["name"],
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                **metrics,
            }
            if m_name == "XGBoost" and xgb_p is not None:
                f_rec["best_params"] = xgb_p
            fold_records[m_name].append(f_rec)

        if save_oof_name is not None:
            for pos, row_idx in enumerate(te):
                rec = {
                    "row_idx": int(row_idx),
                    "alloy_id": int(df["alloy_id"].iloc[row_idx]),
                    "repeat": int(sp["repeat"]),
                    "fold": int(sp["fold"]),
                    "y_true_log10": float(y[row_idx]),
                }
                for m_name, y_hat in preds_fold.items():
                    rec[f"pred_{m_name}"] = float(y_hat[pos])
                oof_rows.append(rec)

    metric_keys = ["r2", "rmse", "mae", "within_2x", "within_3x"]
    summary = {}
    for m_name, frows in fold_records.items():
        summary[m_name] = {
            "summary": _aggregate_fold_metrics(frows, metric_keys),
            "folds": frows,
        }
    oof_df = pd.DataFrame(oof_rows) if oof_rows else None
    return summary, oof_df


def run_phase1_cv(project_root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    df["generation"] = classify_generation(df)

    models_all = [
        "XGBoost",
        "RandomForest",
        "LinearRegression",
        "Ridge",
        "LarsonMiller_Pure",
        "LarsonMiller_Comp",
        "GaussianProcess",
    ]

    print("[phase1-cv] 1/4 Random 5x10 CV...", flush=True)
    rand_splits = get_random_splits(df, n_splits=5, n_repeats=10, seed=42)
    rand_res, _ = _run_cv_suite(df, rand_splits, CORE_FEATURES, None, models_all, seed=42)

    print("[phase1-cv] 2/4 Alloy-grouped 5x10 CV...", flush=True)
    alloy_splits = get_alloy_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)
    alloy_res, oof_alloy = _run_cv_suite(
        df, alloy_splits, CORE_FEATURES, "alloy_id", models_all, seed=42, save_oof_name="alloy_grouped"
    )
    oof_alloy.to_csv(out_dir / "oof_alloy_grouped_all_models.csv", index=False)

    print("[phase1-cv] 3/4 Generation-grouped LOGO CV (with alloy-clustered 95% CIs)...", flush=True)
    gen_splits = get_generation_grouped_splits(df)
    gen_res, oof_gen = _run_cv_suite(
        df, gen_splits, CORE_FEATURES, "alloy_id", models_all, seed=42, save_oof_name="generation_grouped"
    )
    # Add per-generation alloy counts & clustered bootstrap 95% CIs
    for m_name in models_all:
        for f_idx, sp in enumerate(gen_splits):
            te = sp["test_idx"]
            sub_oof = oof_gen[oof_gen["row_idx"].isin(te)].sort_values("row_idx")
            y_t = sub_oof["y_true_log10"].to_numpy()
            y_p = sub_oof[f"pred_{m_name}"].to_numpy()
            al = sub_oof["alloy_id"].to_numpy()
            gen_res[m_name]["folds"][f_idx]["n_distinct_alloys_test"] = int(len(np.unique(al)))
            gen_res[m_name]["folds"][f_idx]["bootstrap_95_ci"] = _alloy_bootstrap_ci(y_t, y_p, al, n_boot=1000, seed=42)

    print("[phase1-cv] 4/4 Source-grouped 5x10 CV...", flush=True)
    src_splits, src_info = get_source_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)
    src_res, _ = _run_cv_suite(df, src_splits, CORE_FEATURES, "alloy_id", models_all, seed=42)

    # Random vs Alloy-Grouped accuracy drop
    drop_table = {}
    for m_name in models_all:
        r_sum = rand_res[m_name]["summary"]
        g_sum = alloy_res[m_name]["summary"]
        drop_table[m_name] = {
            "random_r2": r_sum["r2"]["mean"],
            "grouped_r2": g_sum["r2"]["mean"],
            "delta_r2_grouped_minus_random": g_sum["r2"]["mean"] - r_sum["r2"]["mean"],
            "random_rmse": r_sum["rmse"]["mean"],
            "grouped_rmse": g_sum["rmse"]["mean"],
            "delta_rmse_grouped_minus_random": g_sum["rmse"]["mean"] - r_sum["rmse"]["mean"],
            "random_within_2x": r_sum["within_2x"]["mean"],
            "grouped_within_2x": g_sum["within_2x"]["mean"],
            "delta_within_2x": g_sum["within_2x"]["mean"] - r_sum["within_2x"]["mean"],
        }

    # Sensitivity & Ablation runs (XGBoost, alloy-grouped 5x10)
    print("[phase1-cv] Running sensitivity & ablation runs (XGBoost alloy-grouped 5x10)...", flush=True)
    sens_us_df = pd.read_csv(proc_dir / "sensitivity_us4719080_creep.csv")
    sens_us_res, _ = _run_cv_suite(
        sens_us_df, get_alloy_grouped_splits(sens_us_df, 5, 10, 42), CORE_FEATURES, "alloy_id", ["XGBoost"], seed=42
    )

    sens_comm_df = pd.read_csv(proc_dir / "sensitivity_commercial_creep.csv")
    sens_comm_res, _ = _run_cv_suite(
        sens_comm_df, get_alloy_grouped_splits(sens_comm_df, 5, 10, 42), CORE_FEATURES, "alloy_id", ["XGBoost"], seed=42
    )

    # Heat-treatment ablation on headline subset where 6 unified HT cols exist (Liu + Taylor sol1/age1)
    ht_df = df.copy()
    # Unify solution temp/time & aging1 temp/time across Liu & Taylor
    ht_df["ht_sol_T"] = ht_df["ht_solution_temp_C"].fillna(ht_df["ht_solution_temp1_C"])
    ht_df["ht_sol_h"] = ht_df["ht_solution_time_h"].fillna(ht_df["ht_solution_time1_h"])
    ht_df["ht_age1_T"] = ht_df["ht_aging1_temp_C"]
    ht_df["ht_age1_h"] = ht_df["ht_aging1_time_h"]
    ht_cols = ["ht_sol_T", "ht_sol_h", "ht_age1_T", "ht_age1_h"]
    ht_sub = ht_df.dropna(subset=ht_cols).reset_index(drop=True)
    ht_splits = get_alloy_grouped_splits(ht_sub, 5, 10, 42)
    ht_core_res, _ = _run_cv_suite(ht_sub, ht_splits, CORE_FEATURES, "alloy_id", ["XGBoost"], seed=42)
    ht_plus_res, _ = _run_cv_suite(ht_sub, ht_splits, CORE_FEATURES + ht_cols, "alloy_id", ["XGBoost"], seed=42)

    # CALPHAD/microstructure ablation on Liu-only clean rows (secondary ablation)
    calphad_cols = ["calphad_tau", "calphad_DL", "calphad_G", "calphad_L", "calphad_Ni3Al_fraction"]
    liu_sub = df[df["source"] == "base"].dropna(subset=calphad_cols).reset_index(drop=True)
    liu_elems = [c for c in CORE_FEATURES if (liu_sub[c] > 0).any() or c in ("temperature_C", "stress_MPa")]
    liu_splits = get_alloy_grouped_splits(liu_sub, 5, 10, 42)
    liu_core_res, _ = _run_cv_suite(liu_sub, liu_splits, liu_elems, "alloy_id", ["XGBoost"], seed=42)
    liu_calphad_res, _ = _run_cv_suite(liu_sub, liu_splits, liu_elems + calphad_cols, "alloy_id", ["XGBoost"], seed=42)

    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": float(time.perf_counter() - t0),
        "dataset": {"path": "data/processed/headline_creep.csv", "rows": int(len(df)), "distinct_alloys": int(df["alloy_id"].nunique())},
        "core_features": CORE_FEATURES,
        "random_cv": rand_res,
        "alloy_grouped_cv": alloy_res,
        "generation_grouped_logo": gen_res,
        "source_grouped_cv": {"supergroup_info": src_info, "models": src_res},
        "random_vs_grouped_drop": drop_table,
        "sensitivity_and_ablations_xgb_alloy_grouped": {
            "sensitivity_us4719080_1800F_to_982C": {
                "rows": int(len(sens_us_df)), "alloys": int(sens_us_df["alloy_id"].nunique()),
                "XGBoost": sens_us_res["XGBoost"]["summary"],
            },
            "sensitivity_include_valid_commercial": {
                "rows": int(len(sens_comm_df)), "alloys": int(sens_comm_df["alloy_id"].nunique()),
                "XGBoost": sens_comm_res["XGBoost"]["summary"],
            },
            "ablation_heat_treatment": {
                "rows": int(len(ht_sub)), "alloys": int(ht_sub["alloy_id"].nunique()),
                "ht_features": ht_cols,
                "core_only_on_same_subset": ht_core_res["XGBoost"]["summary"],
                "core_plus_ht": ht_plus_res["XGBoost"]["summary"],
            },
            "ablation_calphad_liu_only_secondary": {
                "rows": int(len(liu_sub)), "alloys": int(liu_sub["alloy_id"].nunique()),
                "calphad_features": calphad_cols,
                "core_only_on_liu_subset": liu_core_res["XGBoost"]["summary"],
                "core_plus_calphad": liu_calphad_res["XGBoost"]["summary"],
            },
        },
    }

    (out_dir / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[phase1-cv] Finished in {results['runtime_seconds']:.1f}s -> results/phase1/cv_results.json")
    for m_name, d in drop_table.items():
        print(
            f"  {m_name:18s}: Rand R2={d['random_r2']:.3f} (RMSE={d['random_rmse']:.3f}) -> "
            f"AlloyGrp R2={d['grouped_r2']:.3f} (RMSE={d['grouped_rmse']:.3f}), "
            f"within-2x={d['grouped_within_2x']:.1%}"
        )
    return results


if __name__ == "__main__":
    run_phase1_cv()
