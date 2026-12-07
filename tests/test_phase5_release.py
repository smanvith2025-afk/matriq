"""Phase 5 verification tests: CMSX-6 zero-overlap validation, generated README/IEEE paper consistency, CI & v1.0 release."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cmsx6_zero_overlap_and_complete_12_test_evaluation():
    c6_json = PROJECT_ROOT / "results" / "phase5" / "cmsx6_validation.json"
    c6_csv = PROJECT_ROOT / "data" / "processed" / "cmsx6_external_validation.csv"
    c6_fig = PROJECT_ROOT / "results" / "phase5" / "figures" / "cmsx6_external_validation.png"
    assert c6_json.exists()
    assert c6_csv.exists()
    assert c6_fig.exists()

    df = pd.read_csv(c6_csv)
    assert len(df) == 12
    assert int((~df["is_right_censored"]).sum()) == 9
    assert int(df["is_right_censored"].sum()) == 3

    res = json.loads(c6_json.read_text(encoding="utf-8"))
    for ds_name in ("headline_creep.csv", "merged_creep.csv"):
        ov = res["zero_training_overlap_checks"][ds_name]
        assert ov["name_hits_cmsx6"] == 0
        assert ov["within_0p15_wt_tolerance_count"] == 0
        assert ov["zero_overlap_confirmed"] is True
        assert ov["min_max_element_diff_wt_pct"] > 1.0

    assert set(res["models"].keys()) == {"xgb_unconstrained", "xgb_fixed_all_rules", "LarsonMiller_Comp"}
    for m_name in ("xgb_unconstrained", "xgb_fixed_all_rules"):
        assert res["models"][m_name]["conformal_coverage"] is not None
        assert res["models"][m_name]["right_censored_140MPa"]["stress_MPa"] == 140.0


def test_readme_and_paper_generated_from_results_without_drift():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    tex = (PROJECT_ROOT / "paper" / "matriq_ieee.tex").read_text(encoding="utf-8")

    # Zero unresolved template placeholders
    assert not re.findall(r"__[A-Z0-9_]+__", tex)

    tr = json.loads((PROJECT_ROOT / "results" / "phase2" / "trust_report.json").read_text(encoding="utf-8"))
    pa = json.loads((PROJECT_ROOT / "results" / "phase3" / "physics_audit.json").read_text(encoding="utf-8"))
    c6 = json.loads((PROJECT_ROOT / "results" / "phase5" / "cmsx6_validation.json").read_text(encoding="utf-8"))

    gen1_r2 = f"{tr['fair_testing_summary']['generation_logo_headline']['folds'][0]['r2']:.3f}"
    fix_r2_after = f"{tr['monotone_fix_summary']['xgb_fixed_all_rules']['r2_after']:.3f}"
    fix_n = f"{pa['models']['xgb_fixed_all_rules']['n_stress_exponent']['median']:.2f}"
    c6_fix_r2 = f"{c6['models']['xgb_fixed_all_rules']['ruptured_metrics']['r2']:.3f}"
    c6_fix_rmse = f"{c6['models']['xgb_fixed_all_rules']['ruptured_metrics']['rmse']:.3f}"

    for tok in (gen1_r2, fix_r2_after, fix_n, c6_fix_r2, c6_fix_rmse):
        assert tok in readme, f"Expected {tok} in README.md"
        assert tok in tex, f"Expected {tok} in paper/matriq_ieee.tex"

    # Required honesty disclosures
    assert "NIMS" in readme and "future work" in readme.lower()
    assert "Kaggle" in readme and "omitted" in readme.lower()
    assert "Liu2020_Row_88" in readme and "Liu2020\\_Row\\_88" in tex


def test_release_metadata_and_ci_present():
    for rel_path in (
        ".github/workflows/ci.yml",
        "CITATION.cff",
        "LICENSE",
        "DATA_CARD.md",
        "MODEL_CARD.md",
        "docs/images/twin_demo_view1.png",
        "paper/references.bib",
        "paper/README.md",
        "paper/figures/cmsx6_external_validation.png",
    ):
        assert (PROJECT_ROOT / rel_path).exists(), f"Missing release file {rel_path}"

    cff = (PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: 1.0.0" in cff
    data_card = (PROJECT_ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    assert "omitted" in data_card.lower() and "NIMS" in data_card
