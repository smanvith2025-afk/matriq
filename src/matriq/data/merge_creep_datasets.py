#!/usr/bin/env python3
"""
merge_creep_datasets.py
Merge two creep-rupture tables (e.g. Liu et al. 2020 + Taylor & Conduit 2023)
safely: same units, duplicates removed, conflicts reported, alloy IDs assigned,
and a leakage score printed.

Original CLI & tolerances are preserved; MATRIQ extensions add:
  - `--element-mode {union,intersection}` (default `union` so Ru and minor elements
    present in only one table are preserved rather than silently dropped)
  - internal duplicate/conflict auditing within each source (`--internal-report`)
  - optional metadata/ablation column passthrough (`--keep-meta` / `meta_columns`)
  - connected-component vs greedy `alloy_id` stability verification
  - `--summary-json` and `--changelog` outputs for reproducible provenance

Nothing here invents data: rows are only kept, merged, flagged or dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# Atomic masses (g/mol) for at% -> wt% conversion.
ATOMIC_MASS = {
    "Ni": 58.693, "Cr": 51.996, "Co": 58.933, "Mo": 95.95, "W": 183.84,
    "Ta": 180.948, "Re": 186.207, "Al": 26.982, "Ti": 47.867, "Nb": 92.906,
    "Hf": 178.49, "Ru": 101.07, "C": 12.011, "B": 10.81, "Si": 28.086,
    "Y": 88.906, "Zr": 91.224, "Fe": 55.845, "Mn": 54.938, "V": 50.942,
    "Pt": 195.084, "Ir": 192.217, "La": 138.905, "Ce": 140.116, "Mg": 24.305,
}
REQUIRED = ["temperature_C", "stress_MPa", "life_h"]

# Tolerances for calling two rows "the same test"
TOL_TEMP_C = 1.0          # degrees C
TOL_STRESS_REL = 0.01     # 1 %
TOL_COMP_WT = 0.15        # wt% per element
TOL_LIFE_REL = 0.05       # 5 % -> duplicate; larger -> conflict
COMP_SUM_RANGE = (97.0, 103.0)


def load_table(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def standardise(df: pd.DataFrame, cfg: dict, source: str) -> tuple[pd.DataFrame, list[str]]:
    df = df.rename(columns=cfg["columns"]).copy()
    elems = [c for c in df.columns if c in ATOMIC_MASS]
    meta_cols = [c for c in cfg.get("meta_columns", []) if c in df.columns and c not in REQUIRED + elems]
    keep_num = [c for c in REQUIRED + elems if c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"[{source}] missing required columns after renaming: {missing}")

    num_df = df[keep_num].apply(pd.to_numeric, errors="coerce")
    meta_df = df[meta_cols].copy() if meta_cols else pd.DataFrame(index=df.index)
    df = pd.concat([num_df, meta_df], axis=1)

    if cfg.get("temp_unit", "C").upper() == "K":
        df["temperature_C"] = df["temperature_C"] - 273.15
    if cfg.get("life_is_log10", False):
        df["life_h"] = 10.0 ** df["life_h"]

    if cfg.get("units", "wt").lower() == "at":
        w = pd.DataFrame({e: df[e] * ATOMIC_MASS[e] for e in elems})
        df[elems] = 100.0 * w.div(w.sum(axis=1), axis=0)

    # Nickel is usually the balance element
    if "Ni" not in df.columns:
        others = [e for e in elems if e != "Ni"]
        df["Ni"] = 100.0 - df[others].sum(axis=1)
        print(f"[{source}] no Ni column: filled Ni as the balance (100 - sum of others)")
        elems = elems + ["Ni"]

    df[elems] = df[elems].fillna(0.0)
    df["comp_sum"] = df[elems].sum(axis=1)
    df["source"] = source
    df["source_row"] = np.arange(len(df))
    n0 = len(df)
    df = df.dropna(subset=REQUIRED)
    df = df[(df.life_h > 0) & (df.stress_MPa > 0)]
    print(f"[{source}] rows: {n0} -> {len(df)} after dropping rows missing T/stress/life")
    bad = df[(df.comp_sum < COMP_SUM_RANGE[0]) | (df.comp_sum > COMP_SUM_RANGE[1])]
    if len(bad):
        print(
            f"[{source}] WARNING: {len(bad)} rows have composition sum outside "
            f"{COMP_SUM_RANGE} - check units (wt vs at) and missing elements"
        )
    return df.reset_index(drop=True), elems


def find_matches(base: pd.DataFrame, extra: pd.DataFrame, elems: list[str]) -> pd.DataFrame:
    """For every row in `extra`, find rows in `base` that are the same test."""
    rows = []
    B = base[elems].to_numpy(dtype=float)
    b_T = base.temperature_C.to_numpy(dtype=float)
    b_S = base.stress_MPa.to_numpy(dtype=float)
    for i, r in extra.iterrows():
        dT = np.abs(b_T - float(r.temperature_C))
        dS = np.abs(b_S - float(r.stress_MPa)) / float(r.stress_MPa)
        dC = np.abs(B - r[elems].to_numpy(dtype=float)).max(axis=1)
        hit = np.where((dT <= TOL_TEMP_C) & (dS <= TOL_STRESS_REL) & (dC <= TOL_COMP_WT))[0]
        for j in hit:
            rel = abs(float(base.life_h[j]) - float(r.life_h)) / float(base.life_h[j])
            rows.append({
                "match_scope": "cross_extra_vs_base",
                "extra_index": int(i),
                "base_index": int(j),
                "extra_source_row": int(r.source_row),
                "base_source_row": int(base.source_row[j]),
                "temp_base_C": float(base.temperature_C[j]),
                "temp_extra_C": float(r.temperature_C),
                "stress_base_MPa": float(base.stress_MPa[j]),
                "stress_extra_MPa": float(r.stress_MPa),
                "max_comp_diff_wt": float(dC[j]),
                "life_base_h": float(base.life_h[j]),
                "life_extra_h": float(r.life_h),
                "life_rel_diff": float(rel),
                "verdict": "duplicate" if rel <= TOL_LIFE_REL else "conflict",
            })
    return pd.DataFrame(rows)


def find_internal_matches(df: pd.DataFrame, elems: list[str], source_label: str) -> pd.DataFrame:
    """Detect within-dataset duplicate or conflicting tests (same alloy + T + stress)."""
    rows = []
    X = df[elems].to_numpy(dtype=float)
    T = df.temperature_C.to_numpy(dtype=float)
    S = df.stress_MPa.to_numpy(dtype=float)
    L = df.life_h.to_numpy(dtype=float)
    for i in range(len(df)):
        if i + 1 >= len(df):
            break
        dT = np.abs(T[i + 1 :] - T[i])
        dS = np.abs(S[i + 1 :] - S[i]) / S[i]
        dC = np.abs(X[i + 1 :] - X[i]).max(axis=1)
        hits = np.where((dT <= TOL_TEMP_C) & (dS <= TOL_STRESS_REL) & (dC <= TOL_COMP_WT))[0]
        for h in hits:
            j = i + 1 + int(h)
            rel = abs(L[i] - L[j]) / min(L[i], L[j])
            rows.append({
                "match_scope": f"internal_{source_label}",
                "row_i": int(i),
                "row_j": int(j),
                "source_row_i": int(df.source_row.iloc[i]),
                "source_row_j": int(df.source_row.iloc[j]),
                "temp_C": float(T[i]),
                "stress_MPa": float(S[i]),
                "max_comp_diff_wt": float(dC[h]),
                "life_i_h": float(L[i]),
                "life_j_h": float(L[j]),
                "life_rel_diff": float(rel),
                "verdict": "duplicate" if rel <= TOL_LIFE_REL else "conflict",
            })
    return pd.DataFrame(rows)


def assign_alloy_ids(df: pd.DataFrame, elems: list[str]) -> pd.DataFrame:
    """Group rows whose compositions agree within TOL_COMP_WT -> same alloy."""
    X = df[elems].to_numpy(dtype=float)
    ids = -np.ones(len(df), dtype=int)
    centres = []
    for k in range(len(df)):
        for cid, c in enumerate(centres):
            if np.abs(X[k] - X[c]).max() <= TOL_COMP_WT:
                ids[k] = cid
                break
        else:
            centres.append(k)
            ids[k] = len(centres) - 1
    df["alloy_id"] = ids
    return df


def verify_connected_components(df: pd.DataFrame, elems: list[str]) -> dict:
    """Compare greedy `assign_alloy_ids` with graph connected components at TOL_COMP_WT."""
    X = df[elems].to_numpy(dtype=float)
    n = len(X)
    # Pairwise Chebyshev distance <= TOL_COMP_WT
    diff = np.abs(X[:, None, :] - X[None, :, :]).max(axis=2)
    adj = (diff <= TOL_COMP_WT).astype(int)
    n_cc, cc_labels = connected_components(csr_matrix(adj), directed=False)
    n_greedy = int(df["alloy_id"].nunique())
    return {
        "greedy_distinct_alloys": n_greedy,
        "connected_components_distinct_alloys": int(n_cc),
        "exact_partition_match": bool(
            n_greedy == n_cc
            and len(set(zip(df["alloy_id"].tolist(), cc_labels.tolist()))) == n_cc
        ),
    }


def leakage_score(df: pd.DataFrame, folds: int = 5, repeats: int = 10, seed: int = 0) -> float:
    """Share of a random test split whose alloy also appears in training."""
    rng = np.random.default_rng(seed)
    n, shares = len(df), []
    alloy = df.alloy_id.to_numpy()
    for _ in range(repeats):
        perm = rng.permutation(n)
        for f in np.array_split(perm, folds):
            if len(f) == 0:
                continue
            train_mask = np.ones(n, bool)
            train_mask[f] = False
            seen = set(alloy[train_mask])
            shares.append(np.mean([a in seen for a in alloy[f]]))
    return float(np.mean(shares))


def merge_datasets(
    base_df: pd.DataFrame,
    base_cfg: dict,
    extra_df: pd.DataFrame,
    extra_cfg: dict,
    element_mode: str = "union",
    keep_meta: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Programmatic merge pipeline returning (merged, cross_matches, internal_matches, summary)."""
    base, e1 = standardise(base_df, base_cfg, "base")
    extra, e2 = standardise(extra_df, extra_cfg, "extra")

    only_base = sorted(set(e1) - set(e2))
    only_extra = sorted(set(e2) - set(e1))
    if element_mode == "union":
        elems = sorted(set(e1) | set(e2))
        for el in elems:
            if el not in base.columns:
                base[el] = 0.0
            if el not in extra.columns:
                extra[el] = 0.0
    elif element_mode == "intersection":
        elems = sorted(set(e1) & set(e2))
        if only_base or only_extra:
            print(f"NOTE: elements present in only one file (dropped from merge): {sorted(set(e1) ^ set(e2))}")
    else:
        raise ValueError(f"Unsupported element_mode: {element_mode}")

    meta_cols = keep_meta or sorted(
        (set(base_cfg.get("meta_columns", [])) | set(extra_cfg.get("meta_columns", [])))
        & (set(base.columns) | set(extra.columns))
    )
    for col in meta_cols:
        if col not in base.columns:
            base[col] = np.nan
        if col not in extra.columns:
            extra[col] = np.nan

    core_cols = REQUIRED + elems + ["comp_sum", "source", "source_row"] + meta_cols
    base = base[core_cols].copy()
    extra = extra[core_cols].copy()

    internal_base = find_internal_matches(base, elems, "base")
    internal_extra = find_internal_matches(extra, elems, "extra")
    internal_all = pd.concat([internal_base, internal_extra], ignore_index=True)

    m = find_matches(base, extra, elems)
    dup_idx = set(m[m.verdict == "duplicate"].extra_index) if len(m) else set()
    conf_idx = set(m[m.verdict == "conflict"].extra_index) - dup_idx if len(m) else set()
    extra["flag"] = ""
    if conf_idx:
        extra.loc[list(conf_idx), "flag"] = "conflict_with_base"
    new_rows = extra.drop(index=list(dup_idx))
    base["flag"] = ""

    merged = pd.concat([base, new_rows], ignore_index=True)
    merged = assign_alloy_ids(merged, elems)
    cc_check = verify_connected_components(merged, elems)
    leak = leakage_score(merged)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "element_mode": element_mode,
        "elements_used": elems,
        "elements_only_in_base": only_base,
        "elements_only_in_extra": only_extra,
        "tolerances": {
            "TOL_TEMP_C": TOL_TEMP_C,
            "TOL_STRESS_REL": TOL_STRESS_REL,
            "TOL_COMP_WT": TOL_COMP_WT,
            "TOL_LIFE_REL": TOL_LIFE_REL,
        },
        "base_rows": int(len(base)),
        "extra_rows": int(len(extra)),
        "cross_duplicates_removed": int(len(dup_idx)),
        "cross_conflicts_flagged": int(len(conf_idx)),
        "internal_base_matches": int(len(internal_base)),
        "internal_extra_matches": int(len(internal_extra)),
        "merged_rows": int(len(merged)),
        "distinct_alloys": int(merged.alloy_id.nunique()),
        "alloy_id_clustering_check": cc_check,
        "random_split_leakage_5x10": leak,
    }
    return merged, m, internal_all, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-map", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--extra-map", required=True)
    ap.add_argument("--out", default="merged_creep.csv")
    ap.add_argument("--report", default="duplicates_report.csv")
    ap.add_argument("--internal-report", default=None)
    ap.add_argument("--summary-json", default=None)
    ap.add_argument("--changelog", default=None)
    ap.add_argument("--element-mode", choices=["union", "intersection"], default="union")
    ap.add_argument("--keep-meta", default=None, help="Comma-separated metadata/ablation columns to carry through")
    a = ap.parse_args()

    with open(a.base_map, encoding="utf-8") as f:
        base_cfg = json.load(f)
    with open(a.extra_map, encoding="utf-8") as f:
        extra_cfg = json.load(f)

    keep_meta = [c.strip() for c in a.keep_meta.split(",") if c.strip()] if a.keep_meta else None
    merged, m, internal_all, summary = merge_datasets(
        load_table(a.base),
        base_cfg,
        load_table(a.extra),
        extra_cfg,
        element_mode=a.element_mode,
        keep_meta=keep_meta,
    )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(a.out, index=False)
    m.to_csv(a.report, index=False)
    if a.internal_report:
        internal_all.to_csv(a.internal_report, index=False)
    if a.summary_json:
        Path(a.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if a.changelog:
        changelog = {
            "generated_utc": summary["generated_utc"],
            "base_file": a.base,
            "extra_file": a.extra,
            "output_file": a.out,
            "operations": [
                f"Standardized base ({summary['base_rows']} rows) and extra ({summary['extra_rows']} rows) to wt%, C, hours.",
                f"Element schema mode='{a.element_mode}': {len(summary['elements_used'])} elements (extra-only={summary['elements_only_in_extra']}).",
                f"Removed {summary['cross_duplicates_removed']} cross-dataset duplicates (life diff <= {TOL_LIFE_REL*100:.0f}%).",
                f"Kept and flagged {summary['cross_conflicts_flagged']} cross-dataset conflicts (life diff > {TOL_LIFE_REL*100:.0f}%) with flag='conflict_with_base'.",
                f"Detected {summary['internal_base_matches']} internal base matches and {summary['internal_extra_matches']} internal extra matches (retained for audit).",
                f"Assigned alloy_id across {summary['merged_rows']} merged rows -> {summary['distinct_alloys']} distinct alloys (connected-component match={summary['alloy_id_clustering_check']['exact_partition_match']}).",
            ],
        }
        Path(a.changelog).parent.mkdir(parents=True, exist_ok=True)
        Path(a.changelog).write_text(json.dumps(changelog, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"base rows            : {summary['base_rows']}")
    print(f"extra rows           : {summary['extra_rows']}")
    print(f"duplicates removed   : {summary['cross_duplicates_removed']}")
    print(f"conflicts (kept, flagged 'conflict_with_base'): {summary['cross_conflicts_flagged']}")
    print(f"internal matches     : base={summary['internal_base_matches']}, extra={summary['internal_extra_matches']}")
    print(f"merged rows          : {summary['merged_rows']}")
    print(f"distinct alloys      : {summary['distinct_alloys']} (CC match={summary['alloy_id_clustering_check']['exact_partition_match']})")
    print(f"random-split leakage : {summary['random_split_leakage_5x10']:.1%} of test rows share an alloy with training")
    print(f"wrote {a.out} and {a.report}")
    print("Review the report by hand before trusting the merge.")


if __name__ == "__main__":
    main()
