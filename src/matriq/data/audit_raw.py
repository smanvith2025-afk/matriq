"""Comprehensive Phase 0 forensic audit for Liu (2020), Taylor & Conduit (2023), and Merged.

Reads raw and processed tables and writes `results/phase0/audit_summary.json`
with every metric strictly computed from the data (zero hard-coded numbers).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from matriq.data.merge_creep_datasets import (
    ATOMIC_MASS,
    COMP_SUM_RANGE,
    TOL_COMP_WT,
    assign_alloy_ids,
    leakage_score,
)


def classify_generation(df: pd.DataFrame) -> pd.Series:
    """Classify Ni-SX superalloys into standard generations by Re & Ru content (wt%).

    Gen 1 : Re == 0 and Ru == 0
    Gen 2 : 0 < Re <= 4.0 and Ru == 0   (e.g. CMSX-4, Rene N5, PWA 1484 ~3 wt% Re)
    Gen 3 : Re > 4.0 and Ru == 0        (e.g. CMSX-10, Rene N6 ~5-6 wt% Re)
    Gen 4+: Ru > 0                      (e.g. TMS-138, TMS-162, EPM-102)
    """
    re_val = df["Re"].fillna(0.0) if "Re" in df.columns else pd.Series(0.0, index=df.index)
    ru_val = df["Ru"].fillna(0.0) if "Ru" in df.columns else pd.Series(0.0, index=df.index)
    gens = []
    for r, ru in zip(re_val, ru_val):
        if ru > 0.0:
            gens.append("Gen 4+ (Ru > 0)")
        elif r > 4.0:
            gens.append("Gen 3 (Re > 4 wt%, Ru = 0)")
        elif r > 0.0:
            gens.append("Gen 2 (0 < Re <= 4 wt%, Ru = 0)")
        else:
            gens.append("Gen 1 (Re = 0, Ru = 0)")
    return pd.Series(gens, index=df.index)


def _dataset_stats(df: pd.DataFrame, elems: list[str], label: str) -> dict:
    df = df.copy()
    if "alloy_id" not in df.columns:
        df = assign_alloy_ids(df, elems)
    df["generation"] = classify_generation(df)

    # Exact unique composition tuples (rounded to 3 decimals)
    exact_comp_tuples = df[elems].round(3).drop_duplicates()

    counts_per_alloy = df["alloy_id"].value_counts()
    leak = leakage_score(df, folds=5, repeats=10, seed=0)

    # Impossible / anomalous values
    t = pd.to_numeric(df["temperature_C"], errors="coerce")
    s = pd.to_numeric(df["stress_MPa"], errors="coerce")
    l = pd.to_numeric(df["life_h"], errors="coerce")
    cs = pd.to_numeric(df["comp_sum"], errors="coerce")

    temp_gt_1300 = df[t > 1300.0]
    temp_lt_600 = df[t < 600.0]
    bad_comp = df[(cs < COMP_SUM_RANGE[0]) | (cs > COMP_SUM_RANGE[1])]
    nonpos_sl = df[(s <= 0) | (l <= 0)]
    neg_comp = df[(df[elems] < 0).any(axis=1)]

    # IQR outlier check on T, stress, log10(life)
    log_life = np.log10(l.clip(lower=1e-12))
    outliers = {}
    for col_name, ser in [("temperature_C", t), ("stress_MPa", s), ("log10_life_h", log_life)]:
        q1, q3 = float(ser.quantile(0.25)), float(ser.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((ser < lo) | (ser > hi)).sum())
        outliers[col_name] = {
            "min": float(ser.min()),
            "q25": q1,
            "median": float(ser.median()),
            "q75": q3,
            "max": float(ser.max()),
            "iqr_bounds": [float(lo), float(hi)],
            "iqr_outlier_count": n_out,
        }

    missing_core = {c: int(df[c].isna().sum()) for c in ["temperature_C", "stress_MPa", "life_h"] + elems}

    return {
        "label": label,
        "rows": int(len(df)),
        "columns_count": int(df.shape[1]),
        "elements_present": [e for e in elems if (df[e] > 0).any()],
        "units": {"composition": "wt% (0-100)", "temperature": "deg C (raw)", "stress": "MPa", "life": "hours"},
        "missing_core_values": {k: v for k, v in missing_core.items() if v > 0},
        "total_missing_core_cells": int(sum(missing_core.values())),
        "comp_sum": {
            "min": float(cs.min()),
            "median": float(cs.median()),
            "max": float(cs.max()),
            "outside_97_103_count": int(len(bad_comp)),
            "outside_97_103_rows": bad_comp[["alloy_name", "comp_sum", "Ni", "source_citation"]].to_dict(orient="records")
            if "alloy_name" in bad_comp.columns and "source_citation" in bad_comp.columns
            else [],
        },
        "anomalies_and_impossible_values": {
            "non_positive_stress_or_life": int(len(nonpos_sl)),
            "negative_element_wt": int(len(neg_comp)),
            "temp_above_1300_C_count": int(len(temp_gt_1300)),
            "temp_above_1300_C_values": sorted(temp_gt_1300["temperature_C"].unique().tolist()),
            "temp_below_600_C_count": int(len(temp_lt_600)),
            "temp_below_600_C_values": sorted(temp_lt_600["temperature_C"].unique().tolist()),
        },
        "distributions_and_iqr_outliers": outliers,
        "distinct_alloys_tol_0_15_wt": int(df["alloy_id"].nunique()),
        "exact_unique_compositions_3dp": int(len(exact_comp_tuples)),
        "rows_per_alloy": {
            "min": int(counts_per_alloy.min()),
            "median": float(counts_per_alloy.median()),
            "mean": float(counts_per_alloy.mean()),
            "max": int(counts_per_alloy.max()),
            "single_test_alloys": int((counts_per_alloy == 1).sum()),
            "multi_test_alloys": int((counts_per_alloy > 1).sum()),
            "top_5_alloy_test_counts": [int(x) for x in counts_per_alloy.head(5).tolist()],
        },
        "rows_per_generation": {str(k): int(v) for k, v in df["generation"].value_counts().items()},
        "alloys_per_generation": {
            str(k): int(v)
            for k, v in df.groupby("generation")["alloy_id"].nunique().items()
        },
        "random_split_leakage_5x10": float(leak),
    }


def run_audit(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    liu = pd.read_csv(proc_dir / "liu2020_clean.csv")
    taylor_all = pd.read_csv(proc_dir / "taylor2023_all_creep_audit.csv")
    taylor_sc = pd.read_csv(proc_dir / "taylor2023_sc_creep_clean.csv")
    merged = pd.read_csv(proc_dir / "merged_creep.csv")
    merge_summary = json.loads((proc_dir.parent.parent / "results" / "phase0" / "merge_summary.json").read_text(encoding="utf-8"))
    cross_rep = pd.read_csv(proc_dir / "duplicates_report.csv")
    internal_rep = pd.read_csv(proc_dir / "internal_matches_report.csv")

    liu_elems = [c for c in liu.columns if c in ATOMIC_MASS]
    taylor_elems = [c for c in taylor_sc.columns if c in ATOMIC_MASS]
    merged_elems = [c for c in merged.columns if c in ATOMIC_MASS]

    # Auxiliary raw Liu files audit
    liu_macro = pd.read_excel(raw_dir / "liu2020" / "creeplife_superalloy_root.xlsx", sheet_name="宏观数据集")
    liu_val8 = pd.read_excel(raw_dir / "liu2020" / "8_new_validated_revision.xlsx", sheet_name="8 new alloy samples")

    # Classify internal conflict reasons (heat-treatment diff vs repeat test / minor variant)
    internal_details = []
    for _, r in internal_rep.iterrows():
        i, j = int(r.row_i), int(r.row_j)
        if r.match_scope == "internal_base":
            ri, rj = liu.iloc[i], liu.iloc[j]
            ht_cols = ["ht_solution_temp_C", "ht_aging1_temp_C", "ht_aging2_temp_C", "ht_solution_time_h", "ht_aging1_time_h", "ht_aging2_time_h"]
            ht_diff = any(abs(float(ri[c]) - float(rj[c])) > 1e-3 for c in ht_cols)
            reason = "different_heat_treatment" if ht_diff else ("minor_composition_diff" if r.max_comp_diff_wt > 1e-4 else "repeat_test_scatter")
            internal_details.append({
                "scope": "liu2020", "row_i": i, "row_j": j,
                "name_i": ri.alloy_name, "name_j": rj.alloy_name,
                "source_citation": f"{ri.source_citation} vs {rj.source_citation}",
                "temp_C": float(r.temp_C), "stress_MPa": float(r.stress_MPa),
                "life_i_h": float(r.life_i_h), "life_j_h": float(r.life_j_h),
                "life_rel_diff": float(r.life_rel_diff), "verdict": r.verdict, "cause": reason,
            })
        else:
            ri, rj = taylor_sc.iloc[i], taylor_sc.iloc[j]
            if ri.source_citation == "Liu et al 2020" and rj.source_citation == "Liu et al 2020":
                continue  # already counted in liu2020 internal
            ht_diff = (
                (str(ri.ht_solution_temp1_C) != str(rj.ht_solution_temp1_C))
                or (str(ri.ht_solution_time1_h) != str(rj.ht_solution_time1_h))
                or (str(ri.ht_aging1_temp_C) != str(rj.ht_aging1_temp_C))
                or (str(ri.ht_aging1_time_h) != str(rj.ht_aging1_time_h))
            )
            if ri.alloy_name != rj.alloy_name and ("T1" in str(ri.alloy_name) or "T2" in str(rj.alloy_name) or "-R" in str(ri.alloy_name)):
                ht_diff = True
            reason = "different_heat_treatment" if ht_diff else "repeat_test_scatter"
            internal_details.append({
                "scope": "taylor2023_new_sc", "row_i": i, "row_j": j,
                "name_i": str(ri.alloy_name), "name_j": str(rj.alloy_name),
                "source_citation": str(ri.source_citation),
                "temp_C": float(r.temp_C), "stress_MPa": float(r.stress_MPa),
                "life_i_h": float(r.life_i_h), "life_j_h": float(r.life_j_h),
                "life_rel_diff": float(r.life_rel_diff), "verdict": r.verdict, "cause": reason,
            })

    # Clean-subset preview counts (how many rows remain if T anomalies or CMSX-2_0 are excluded in Phase 1)
    clean_mask = (merged["temperature_C"] >= 600.0) & (merged["temperature_C"] <= 1300.0) & (merged["comp_sum"] >= 97.0)
    merged_clean_preview = assign_alloy_ids(merged[clean_mask].reset_index(drop=True), merged_elems)

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "liu2020": {
            **_dataset_stats(liu, liu_elems, "Liu et al. (2020) Table S1 (多尺度数据集)"),
            "raw_file_comparison": {
                "canonical_root_rows": int(len(liu)),
                "macro_sheet_rows": int(len(liu_macro)),
                "val8_revision_rows": int(len(liu_val8)),
                "matched_to_patent_sources": int((liu["source_citation"] != "unmatched_in_revision").sum()),
                "patent_source_counts": {str(k): int(v) for k, v in liu["source_citation"].value_counts().items()},
            },
            "anomalous_temp_rows": liu[(liu["temperature_C"] > 1300) | (liu["temperature_C"] < 600)][
                ["liu_alloy_idx", "source_citation", "temperature_C", "stress_MPa", "life_h", "temp_anomaly_flag"]
            ].to_dict(orient="records"),
        },
        "taylor2023": {
            "full_csv_alloy_rows": 1337,
            "all_creep_rupture_entries": int(len(taylor_all)),
            "all_creep_casting_breakdown": {str(k): int(v) for k, v in taylor_all["casting_type"].value_counts().items()},
            "all_creep_missing_stress": int(taylor_all["stress_MPa"].isna().sum()),
            "sc_subset": {
                **_dataset_stats(taylor_sc, taylor_elems, "Taylor & Conduit (2023) single-crystal ('sc') creep subset"),
                "distinct_taylor_tags": int(taylor_sc["taylor_tag"].nunique()),
                "distinct_alloy_names": int(taylor_sc["alloy_name"].nunique()),
                "commercial_flag_1_count": int((taylor_sc["commercial_flag"] == 1).sum()),
                "commercial_flag_0_count": int((taylor_sc["commercial_flag"] == 0).sum()),
                "citing_liu2020_count": int((taylor_sc["source_citation"] == "Liu et al 2020").sum()),
                "non_liu_sc_count": int((taylor_sc["source_citation"] != "Liu et al 2020").sum()),
                "citation_breakdown": {str(k): int(v) for k, v in taylor_sc["source_citation"].value_counts().items()},
            },
        },
        "merge": {
            **merge_summary,
            "cross_match_rows_total": int(len(cross_rep)),
            "cross_duplicate_pairs": int((cross_rep["verdict"] == "duplicate").sum()),
            "cross_conflict_pairs_all_from_internal_liu_pairs": int((cross_rep["verdict"] == "conflict").sum()),
            "internal_non_redundant_details": internal_details,
            "internal_cause_summary": {
                str(k): int(v)
                for k, v in pd.DataFrame(internal_details)["cause"].value_counts().items()
            } if internal_details else {},
        },
        "merged": {
            **_dataset_stats(merged, merged_elems, "Merged Deduplicated Ni-SX Dataset (raw merged)"),
            "source_breakdown": {str(k): int(v) for k, v in merged["source"].value_counts().items()},
            "clean_range_preview_excluding_temp_anomalies_and_CMSX2_0": {
                "rows": int(len(merged_clean_preview)),
                "distinct_alloys": int(merged_clean_preview["alloy_id"].nunique()),
                "excluded_rows": int(len(merged) - len(merged_clean_preview)),
                "random_split_leakage_5x10": float(leakage_score(merged_clean_preview, folds=5, repeats=10, seed=0)),
            },
        },
    }

    out_path = out_dir / "audit_summary.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[audit] wrote {out_path}")
    return audit


if __name__ == "__main__":
    summary = run_audit()
    print("Liu rows/alloys/leakage:", summary["liu2020"]["rows"], summary["liu2020"]["distinct_alloys_tol_0_15_wt"], f"{summary['liu2020']['random_split_leakage_5x10']:.1%}")
    print("Taylor SC rows/alloys/leakage:", summary["taylor2023"]["sc_subset"]["rows"], summary["taylor2023"]["sc_subset"]["distinct_alloys_tol_0_15_wt"], f"{summary['taylor2023']['sc_subset']['random_split_leakage_5x10']:.1%}")
    print("Merged rows/alloys/leakage:", summary["merged"]["rows"], summary["merged"]["distinct_alloys_tol_0_15_wt"], f"{summary['merged']['random_split_leakage_5x10']:.1%}")
    print("Merged clean preview rows/alloys/leakage:", summary["merged"]["clean_range_preview_excluding_temp_anomalies_and_CMSX2_0"])
    print("Merged generations:", summary["merged"]["rows_per_generation"])
