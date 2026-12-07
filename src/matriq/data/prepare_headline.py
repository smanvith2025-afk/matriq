"""Apply user-approved Phase 0 filtering rules and compute the experimental scatter floor.

Outputs:
  - data/processed/headline_creep.csv (headline modeling dataset)
  - data/processed/sensitivity_us4719080_creep.csv (US4719080 1800 F -> 982.22 C sensitivity)
  - data/processed/sensitivity_commercial_creep.csv (commercial valid-comp sensitivity)
  - results/phase0/headline_summary.json (exact counts, generations, scatter floor)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from matriq.data.audit_raw import classify_generation
from matriq.data.merge_creep_datasets import (
    ATOMIC_MASS,
    TOL_COMP_WT,
    TOL_STRESS_REL,
    TOL_TEMP_C,
    leakage_score,
)


def _compute_scatter_stats(df: pd.DataFrame, elems: list[str], require_same_ht: bool) -> dict:
    """Group rows with identical core inputs (T, stress, composition) and compute irreducible scatter."""
    X = df[elems].to_numpy(dtype=float)
    T = df["temperature_C"].to_numpy(dtype=float)
    S = df["stress_MPa"].to_numpy(dtype=float)
    y = np.log10(df["life_h"].to_numpy(dtype=float))
    n = len(df)

    ht_cols = [
        c for c in [
            "ht_solution_temp_C", "ht_solution_time_h",
            "ht_aging1_temp_C", "ht_aging1_time_h",
            "ht_aging2_temp_C", "ht_aging2_time_h",
            "ht_solution_temp1_C", "ht_solution_time1_h",
        ]
        if c in df.columns
    ]

    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        adj[i, i] = 1
        dT = np.abs(T - T[i]) <= TOL_TEMP_C
        dS = (np.abs(S - S[i]) / S[i]) <= TOL_STRESS_REL
        dC = np.abs(X - X[i]).max(axis=1) <= TOL_COMP_WT
        match = dT & dS & dC
        if require_same_ht and ht_cols:
            # Also require exact heat-treatment equality and zero composition diff for true repeats
            dC_exact = np.abs(X - X[i]).max(axis=1) <= 1e-4
            same_ht = np.ones(n, dtype=bool)
            for c in ht_cols:
                vi = df[c].iloc[i]
                vj = df[c]
                if pd.isna(vi):
                    same_ht &= vj.isna().to_numpy()
                else:
                    same_ht &= (np.abs(vj.fillna(-9999).to_numpy(dtype=float) - float(vi)) <= 1e-3)
            match &= dC_exact & same_ht
        adj[i, match] = 1
        adj[match, i] = 1

    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    multi_groups = []
    sse = 0.0
    sae = 0.0
    dof = 0
    rows_in_groups = 0
    for g in range(n_comp):
        idx = np.where(labels == g)[0]
        if len(idx) >= 2:
            yg = y[idx]
            sse += float(np.sum((yg - yg.mean()) ** 2))
            sae += float(np.sum(np.abs(yg - np.median(yg))))
            dof += len(idx) - 1
            rows_in_groups += len(idx)
            multi_groups.append({
                "n_rows": int(len(idx)),
                "alloys": sorted(set(df["alloy_name"].iloc[idx].astype(str))),
                "temp_C": float(T[idx[0]]),
                "stress_MPa": float(S[idx[0]]),
                "life_min_h": float(df["life_h"].iloc[idx].min()),
                "life_max_h": float(df["life_h"].iloc[idx].max()),
                "log10_sd": float(np.std(yg, ddof=1)),
            })

    sst = float(np.sum((y - y.mean()) ** 2))
    pooled_sd = float(np.sqrt(sse / dof)) if dof > 0 else 0.0
    rmse_floor = float(np.sqrt(sse / n))
    mae_floor = float(sae / n)
    r2_ceiling = float(1.0 - sse / sst) if sst > 0 else 1.0

    return {
        "n_repeated_groups": int(len(multi_groups)),
        "rows_in_repeated_groups": int(rows_in_groups),
        "degrees_of_freedom": int(dof),
        "pooled_within_group_sd_log10": pooled_sd,
        "pooled_factor_spread": float(10.0 ** pooled_sd),
        "dataset_rmse_floor_log10": rmse_floor,
        "dataset_mae_floor_log10": mae_floor,
        "dataset_r2_ceiling": r2_ceiling,
        "groups": multi_groups,
    }


def prepare_headline_datasets(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_csv(proc_dir / "merged_creep.csv")
    elems = [c for c in merged.columns if c in ATOMIC_MASS]
    merged["generation"] = classify_generation(merged)

    is_temp_valid = (merged["temperature_C"] >= 600.0) & (merged["temperature_C"] <= 1300.0)
    is_comp_valid = (merged["comp_sum"] >= 97.0) & (merged["comp_sum"] <= 103.0)
    is_not_commercial = merged["source_citation"] != "commercial_datasheet"
    is_us4719080_f = (merged["source_citation"] == "US4719080") & (merged["temperature_C"] == 1800.0)

    # 1. Headline dataset
    headline = merged[is_temp_valid & is_comp_valid & is_not_commercial].reset_index(drop=True)
    headline.to_csv(proc_dir / "headline_creep.csv", index=False)

    # 2. Sensitivity A: US4719080 1800 F -> 982.2222 C
    us_rows = merged[is_us4719080_f & is_comp_valid & is_not_commercial].copy()
    us_rows["temperature_C"] = (us_rows["temperature_C"] - 32.0) * (5.0 / 9.0)
    us_rows["temp_anomaly_flag"] = "converted_1800F_to_982.22C_US4719080"
    sens_us = pd.concat([headline, us_rows], ignore_index=True)
    sens_us.to_csv(proc_dir / "sensitivity_us4719080_creep.csv", index=False)

    # 3. Sensitivity B: include commercial datasheet rows with valid comp_sum in [97, 103]
    comm_rows = merged[is_temp_valid & is_comp_valid & (~is_not_commercial)].copy()
    sens_comm = pd.concat([headline, comm_rows], ignore_index=True)
    sens_comm.to_csv(proc_dir / "sensitivity_commercial_creep.csv", index=False)

    # Active elements in headline
    active_elems = [e for e in elems if (headline[e] > 0).any()]
    zero_elems = [e for e in elems if not (headline[e] > 0).any()]

    # Scatter floor on headline
    scatter_repeat_only = _compute_scatter_stats(headline, elems, require_same_ht=True)
    scatter_all_core_ties = _compute_scatter_stats(headline, elems, require_same_ht=False)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_merged_rows": int(len(merged)),
        "input_merged_alloys": int(merged["alloy_id"].nunique()),
        "exclusions": {
            "temp_anomaly_total": int((~is_temp_valid).sum()),
            "temp_1800F_US4719080": int(is_us4719080_f.sum()),
            "temp_low_204_315": int(((merged["temperature_C"] < 600.0)).sum()),
            "comp_sum_outside_97_103": int((~is_comp_valid).sum()),
            "commercial_datasheet_total": int((~is_not_commercial).sum()),
            "commercial_datasheet_valid_comp": int(len(comm_rows)),
        },
        "headline": {
            "rows": int(len(headline)),
            "distinct_alloys": int(headline["alloy_id"].nunique()),
            "source_breakdown": {str(k): int(v) for k, v in headline["source"].value_counts().items()},
            "experimental_commercial_flag_0_kept": int((headline["commercial_flag"] == 0).sum()),
            "active_elements": active_elems,
            "zero_variance_elements_excluded_from_features": zero_elems,
            "rows_per_generation": {str(k): int(v) for k, v in headline["generation"].value_counts().items()},
            "alloys_per_generation": {
                str(k): int(v) for k, v in headline.groupby("generation")["alloy_id"].nunique().items()
            },
            "random_split_leakage_5x10": float(leakage_score(headline, folds=5, repeats=10, seed=0)),
            "scatter_floor": {
                "genuine_repeat_tests_same_ht": scatter_repeat_only,
                "all_identical_core_inputs_incl_ht_variants": scatter_all_core_ties,
            },
        },
        "sensitivity_us4719080": {
            "rows": int(len(sens_us)),
            "distinct_alloys": int(sens_us["alloy_id"].nunique()),
            "added_us4719080_rows": int(len(us_rows)),
        },
        "sensitivity_commercial": {
            "rows": int(len(sens_comm)),
            "distinct_alloys": int(sens_comm["alloy_id"].nunique()),
            "added_commercial_rows": int(len(comm_rows)),
        },
    }
    (out_dir / "headline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[prepare] headline: {len(headline)} rows, {headline['alloy_id'].nunique()} alloys | "
        f"sens_us4719080: {len(sens_us)} | sens_comm: {len(sens_comm)}"
    )
    print(
        f"[prepare] scatter floor (same HT repeats): RMSE>={scatter_repeat_only['dataset_rmse_floor_log10']:.4f}, "
        f"R2<={scatter_repeat_only['dataset_r2_ceiling']:.4f} | "
        f"(all core-input ties incl HT variants): RMSE>={scatter_all_core_ties['dataset_rmse_floor_log10']:.4f}, "
        f"R2<={scatter_all_core_ties['dataset_r2_ceiling']:.4f}"
    )
    return summary


if __name__ == "__main__":
    prepare_headline_datasets()
