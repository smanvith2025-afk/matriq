"""Parse and standardize raw Liu et al. (2020) and Taylor & Conduit (2023) datasets.

Preserves all raw numerical values (never silently edits temperatures or compositions),
applies documented unit conversions (Taylor wt fraction -> wt%), assigns explicit
anomaly flags (`temp_anomaly_flag`, `comp_anomaly_flag`), preserves provenance and
clearly prefixed ablation columns (`ht_*`, `calphad_*`), and outputs standardized
interim tables under `data/processed/`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

LIU_ELEMS = [
    "Ni", "Re", "Co", "Al", "Ti", "W", "Mo", "Cr", "Ta", "C", "B", "Y", "Nb", "Hf"
]

TAYLOR_ELEMS = [
    "Ni", "Cr", "Co", "Re", "Ru", "Al", "Ta", "W", "Ti", "Mo",
    "Fe", "V", "Ir", "Mn", "Y", "C", "B", "Zr", "Si", "Nb", "Hf",
]


def _temp_flag(temp_c: float) -> str:
    if pd.isna(temp_c):
        return "missing_temp"
    if temp_c > 1300.0:
        return "impossible_above_melting_possible_F"
    if temp_c < 600.0:
        return "anomalous_low_T_creep"
    return ""


def _comp_flag(comp_sum: float) -> str:
    if pd.isna(comp_sum):
        return "missing_comp"
    if comp_sum < 97.0 or comp_sum > 103.0:
        return "comp_sum_outside_97_103"
    return ""


def parse_liu2020(raw_dir: Path, proc_dir: Path) -> dict:
    """Parse canonical Liu et al. (2020) Table S1 (`多尺度数据集`) + patent provenance."""
    root_path = raw_dir / "liu2020" / "creeplife_superalloy_root.xlsx"
    rev_path = raw_dir / "liu2020" / "multiscale_creep_revision.xlsx"

    root = pd.read_excel(root_path, sheet_name="多尺度数据集")
    rev = pd.read_excel(rev_path, sheet_name="Sheet1")

    # Build lookup from rounded (elems + T + stress + life) in revision file to recover patent source
    match_cols_raw = [f"{e}_wt" for e in LIU_ELEMS] + ["temperature", "applied_Stress", "creep_life"]
    rev_lookup: dict[tuple, str] = {}
    for _, r in rev.iterrows():
        key = tuple(np.round([float(r[c]) for c in match_cols_raw], 4))
        rev_lookup[key] = str(r["来源（专利、文献）"]).strip()

    out = pd.DataFrame()
    out["liu_alloy_idx"] = root["Alloy"].astype(int)
    out["alloy_name"] = [f"Liu2020_Row_{int(a)}" for a in root["Alloy"]]
    out["casting_type"] = "sc"

    # Match patent provenance
    sources = []
    matched_count = 0
    for _, r in root.iterrows():
        key = tuple(np.round([float(r[c]) for c in match_cols_raw], 4))
        src = rev_lookup.get(key, "unmatched_in_revision")
        if src != "unmatched_in_revision":
            matched_count += 1
        sources.append(src)
    out["source_citation"] = sources
    out["source_doi"] = "10.1016/j.actamat.2020.05.001"
    out["source_year"] = 2020

    # Core features: temperature, stress, life, 14 elements (already wt%)
    out["temperature_C"] = pd.to_numeric(root["temperature"], errors="coerce")
    out["stress_MPa"] = pd.to_numeric(root["applied_Stress"], errors="coerce")
    out["life_h"] = pd.to_numeric(root["creep_life"], errors="coerce")
    for e in LIU_ELEMS:
        out[e] = pd.to_numeric(root[f"{e}_wt"], errors="coerce").fillna(0.0)
    out["comp_sum"] = out[LIU_ELEMS].sum(axis=1)

    # Anomaly flags (do NOT alter raw temperature or composition values)
    out["temp_anomaly_flag"] = out["temperature_C"].apply(_temp_flag)
    out["comp_anomaly_flag"] = out["comp_sum"].apply(_comp_flag)

    # Ablation columns: heat treatment and CALPHAD/microstructure descriptors
    out["ht_solution_time_h"] = pd.to_numeric(root["solution_treatment_time"], errors="coerce")
    out["ht_aging1_time_h"] = pd.to_numeric(root["1st_step_aging_treatment_time"], errors="coerce")
    out["ht_aging2_time_h"] = pd.to_numeric(root["2nd_step_aging_treatment_time"], errors="coerce")
    out["ht_solution_temp_C"] = pd.to_numeric(root["solution_treatment_temperature"], errors="coerce")
    out["ht_aging1_temp_C"] = pd.to_numeric(root["1st_step_aging_treatment_temperature"], errors="coerce")
    out["ht_aging2_temp_C"] = pd.to_numeric(root["2nd_step_aging_treatment_temperature"], errors="coerce")

    out["calphad_tau"] = pd.to_numeric(root["τ"], errors="coerce")
    out["calphad_DL"] = pd.to_numeric(root["DL"], errors="coerce")
    out["calphad_G"] = pd.to_numeric(root["G"], errors="coerce")
    out["calphad_L"] = pd.to_numeric(root["L"], errors="coerce")
    out["calphad_Ni3Al_fraction"] = pd.to_numeric(root["Ni3Al_fraction"], errors="coerce")

    dest = proc_dir / "liu2020_clean.csv"
    out.to_csv(dest, index=False)
    print(f"[parse] wrote {dest} ({len(out)} rows, {matched_count}/266 matched to patent source)")
    return {
        "rows": int(len(out)),
        "patent_matched_rows": int(matched_count),
        "patent_unmatched_rows": int(len(out) - matched_count),
        "output_csv": str(dest),
    }


def _to_float_or_nan(val: str, zero_on_dash: bool = False) -> float:
    s = val.strip()
    if s == "-":
        return 0.0 if zero_on_dash else np.nan
    if s == "":
        return np.nan
    return float(s)


def parse_taylor2023(raw_dir: Path, proc_dir: Path) -> dict:
    """Parse Taylor & Conduit (2023) `alloy_spreadsheet_v3.1.csv` multi-row header table."""
    csv_path = raw_dir / "taylor2023" / "alloy_spreadsheet_v3.1.csv"
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    # Verify element columns 77..97 match TAYLOR_ELEMS under Composition | wt. %
    header_elems = [rows[2][77 + k].strip() for k in range(len(TAYLOR_ELEMS))]
    if header_elems != TAYLOR_ELEMS:
        raise RuntimeError(f"Unexpected Taylor element columns: {header_elems}")

    all_records = []
    for r_idx, r in enumerate(rows[4:], start=4):
        tag = r[0].strip()
        alloy_name = r[1].strip()
        cite = r[2].strip()
        doi = r[3].strip()
        year = r[10].strip()
        multiphase = r[11].strip()
        commercial = r[49].strip()
        phase_name = r[51].strip()
        casting = r[53].strip().lower()

        # Heat-treatment stage 1 & 2 summaries (cols 56..76)
        sol_t1 = _to_float_or_nan(r[56])
        sol_h1 = _to_float_or_nan(r[57])
        ppt_t1 = _to_float_or_nan(r[65])
        ppt_h1 = _to_float_or_nan(r[66])

        # Composition in wt% (raw stores wt fraction 0..1)
        comp = {}
        missing_comp_cells = 0
        for k, el in enumerate(TAYLOR_ELEMS):
            raw_cell = r[77 + k].strip()
            if raw_cell == "":
                missing_comp_cells += 1
                comp[el] = 0.0
            elif raw_cell == "-":
                comp[el] = 0.0
            else:
                comp[el] = float(raw_cell) * 100.0
        comp_sum = float(sum(comp.values()))

        # Unpivot 14 Creep strength test slots (cols 254..393, stride 10)
        for slot in range(14):
            b = 254 + slot * 10
            rl_str = r[b + 5].strip()
            if rl_str in ("", "-"):
                continue
            temp_c = _to_float_or_nan(r[b])
            stress_mpa = _to_float_or_nan(r[b + 1])
            life_h = _to_float_or_nan(r[b + 5])
            time_1pct_h = _to_float_or_nan(r[b + 4])
            elong_pct = _to_float_or_nan(r[b + 8])

            rec = {
                "taylor_csv_row": r_idx,
                "taylor_tag": tag,
                "alloy_name": alloy_name,
                "source_citation": cite if cite else ("commercial_datasheet" if commercial == "1" else "uncited"),
                "source_doi": doi,
                "source_year": year,
                "commercial_flag": commercial,
                "multiphase_flag": multiphase,
                "phase_name": phase_name,
                "casting_type": casting if casting else "unknown",
                "creep_slot": slot + 1,
                "temperature_C": temp_c,
                "stress_MPa": stress_mpa,
                "life_h": life_h,
                "comp_sum": comp_sum,
                "missing_comp_cells": missing_comp_cells,
                "temp_anomaly_flag": _temp_flag(temp_c),
                "comp_anomaly_flag": _comp_flag(comp_sum),
                "ht_solution_temp1_C": sol_t1,
                "ht_solution_time1_h": sol_h1,
                "ht_aging1_temp_C": ppt_t1,
                "ht_aging1_time_h": ppt_h1,
                "aux_time_1pct_creep_h": time_1pct_h,
                "aux_elongation_pct": elong_pct,
            }
            for el in TAYLOR_ELEMS:
                rec[el] = comp[el]
            all_records.append(rec)

    df_all = pd.DataFrame(all_records)
    all_dest = proc_dir / "taylor2023_all_creep_audit.csv"
    df_all.to_csv(all_dest, index=False)

    df_sc = df_all[df_all["casting_type"] == "sc"].reset_index(drop=True)
    sc_dest = proc_dir / "taylor2023_sc_creep_clean.csv"
    df_sc.to_csv(sc_dest, index=False)

    print(
        f"[parse] wrote {all_dest} ({len(df_all)} total creep entries) and "
        f"{sc_dest} ({len(df_sc)} single-crystal 'sc' entries across {df_sc['taylor_tag'].nunique()} tags)"
    )
    return {
        "total_alloy_rows_in_csv": len(rows) - 4,
        "total_creep_entries_all_castings": int(len(df_all)),
        "casting_breakdown": {str(k): int(v) for k, v in df_all["casting_type"].value_counts().items()},
        "sc_creep_entries": int(len(df_sc)),
        "sc_distinct_tags": int(df_sc["taylor_tag"].nunique()),
        "all_output_csv": str(all_dest),
        "sc_output_csv": str(sc_dest),
    }


def parse_all(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "liu2020": parse_liu2020(raw_dir, proc_dir),
        "taylor2023": parse_taylor2023(raw_dir, proc_dir),
    }
    return summary


if __name__ == "__main__":
    info = parse_all()
    print(json.dumps(info, indent=2))
