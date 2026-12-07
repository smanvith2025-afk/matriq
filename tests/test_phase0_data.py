"""Phase 0 verification tests for MATRIQ data standardization, merge, leakage, and audit integrity.

All synthetic fixtures are explicitly labelled SYNTHETIC per project rules.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from matriq.data.merge_creep_datasets import (
    ATOMIC_MASS,
    assign_alloy_ids,
    leakage_score,
    merge_datasets,
    standardise,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# SYNTHETIC unit tests proving merge_creep_datasets.py correctness
# ---------------------------------------------------------------------------

def test_synthetic_standardise_conversions():
    """SYNTHETIC: verify at% -> wt%, K -> deg C, log10(h) -> h, and Ni balance."""
    # SYNTHETIC alloy: 90 at% Ni, 10 at% Al at 1273.15 K, log10(life)=2.0 (100 h)
    synth_df = pd.DataFrame([
        {"T_K": 1273.15, "S": 200.0, "logL": 2.0, "Al": 10.0, "Ni": 90.0}
    ])
    cfg = {
        "columns": {"T_K": "temperature_C", "S": "stress_MPa", "logL": "life_h", "Al": "Al", "Ni": "Ni"},
        "units": "at",
        "temp_unit": "K",
        "life_is_log10": True,
    }
    out, elems = standardise(synth_df, cfg, "SYNTHETIC")
    assert set(elems) == {"Al", "Ni"}
    assert out.loc[0, "temperature_C"] == pytest.approx(1000.0, abs=1e-6)
    assert out.loc[0, "life_h"] == pytest.approx(100.0, rel=1e-6)
    expected_al_wt = 100.0 * (10.0 * ATOMIC_MASS["Al"]) / (10.0 * ATOMIC_MASS["Al"] + 90.0 * ATOMIC_MASS["Ni"])
    assert out.loc[0, "Al"] == pytest.approx(expected_al_wt, rel=1e-5)
    assert out.loc[0, "comp_sum"] == pytest.approx(100.0, abs=1e-5)


def test_synthetic_merge_removes_duplicate_and_flags_conflict():
    """SYNTHETIC: verify exact duplicate removal (<=5% life diff) and conflict flagging (>5%)."""
    base_df = pd.DataFrame([
        {"T": 1000.0, "S": 200.0, "L": 100.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0},
        {"T": 1050.0, "S": 150.0, "L": 200.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0},
    ])
    extra_df = pd.DataFrame([
        # SYNTHETIC duplicate of row 0 (life 102 vs 100 = 2% <= 5%) -> must be removed
        {"T": 1000.0, "S": 200.0, "L": 102.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0, "Re": 0.0},
        # SYNTHETIC conflict with row 1 (life 300 vs 200 = 50% > 5%) -> kept & flagged
        {"T": 1050.0, "S": 150.0, "L": 300.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0, "Re": 0.0},
        # SYNTHETIC genuinely new alloy with Re=3.0
        {"T": 1050.0, "S": 150.0, "L": 500.0, "Ni": 67.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0, "Re": 3.0},
    ])
    base_cfg = {"columns": {"T": "temperature_C", "S": "stress_MPa", "L": "life_h", "Ni": "Ni", "Cr": "Cr", "Al": "Al", "W": "W", "Ta": "Ta"}}
    extra_cfg = {"columns": {**base_cfg["columns"], "Re": "Re"}}

    merged, cross_rep, _, summary = merge_datasets(base_df, base_cfg, extra_df, extra_cfg, element_mode="union")
    assert summary["cross_duplicates_removed"] == 1
    assert summary["cross_conflicts_flagged"] == 1
    assert summary["merged_rows"] == 4
    assert summary["distinct_alloys"] == 2
    assert "Re" in merged.columns
    assert (merged["flag"] == "conflict_with_base").sum() == 1


def test_synthetic_leakage_bounds():
    """SYNTHETIC: leakage_score is 0.0 when all alloys are unique and 1.0 when all rows share one alloy."""
    df_unique = pd.DataFrame({"alloy_id": np.arange(50)})
    assert leakage_score(df_unique, folds=5, repeats=5, seed=0) == 0.0

    df_same = pd.DataFrame({"alloy_id": np.zeros(50, dtype=int)})
    assert leakage_score(df_same, folds=5, repeats=5, seed=0) == 1.0


# ---------------------------------------------------------------------------
# Real Phase 0 processed artifact integrity tests
# ---------------------------------------------------------------------------

def test_processed_merged_dataset_and_audit_consistency():
    merged_path = PROJECT_ROOT / "data" / "processed" / "merged_creep.csv"
    audit_path = PROJECT_ROOT / "results" / "phase0" / "audit_summary.json"
    manifest_path = PROJECT_ROOT / "data" / "raw" / "MANIFEST.json"

    assert merged_path.exists(), "merged_creep.csv missing"
    assert audit_path.exists(), "audit_summary.json missing"
    assert manifest_path.exists(), "MANIFEST.json missing"

    df = pd.read_csv(merged_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # Core integrity checks
    assert len(df) == audit["merged"]["rows"] == 414
    assert df["alloy_id"].nunique() == audit["merged"]["distinct_alloys_tol_0_15_wt"] == 154
    assert df["alloy_id"].isna().sum() == 0
    assert (df["stress_MPa"] > 0).all()
    assert (df["life_h"] > 0).all()
    assert df[["temperature_C", "stress_MPa", "life_h"]].isna().sum().sum() == 0

    # Verify merge removed all 266 Liu duplicates from Taylor sc
    assert audit["merge"]["cross_duplicates_removed"] == 266
    assert audit["merge"]["alloy_id_clustering_check"]["exact_partition_match"] is True
    assert audit["liu2020"]["rows"] == 266
    assert audit["taylor2023"]["sc_subset"]["rows"] == 414

    # Verify headline dataset and scatter floor summary
    hl_path = PROJECT_ROOT / "data" / "processed" / "headline_creep.csv"
    hl_summary_path = PROJECT_ROOT / "results" / "phase0" / "headline_summary.json"
    assert hl_path.exists() and hl_summary_path.exists()
    hl = pd.read_csv(hl_path)
    hl_sum = json.loads(hl_summary_path.read_text(encoding="utf-8"))
    assert len(hl) == hl_sum["headline"]["rows"] == 377
    assert hl["alloy_id"].nunique() == hl_sum["headline"]["distinct_alloys"] == 139
    assert ((hl["temperature_C"] >= 600.0) & (hl["temperature_C"] <= 1300.0)).all()
    assert ((hl["comp_sum"] >= 97.0) & (hl["comp_sum"] <= 103.0)).all()
    assert (hl["source_citation"] != "commercial_datasheet").all()
