"""Phase 1 scientific verification tests for MATRIQ.

All synthetic fixtures are explicitly labelled SYNTHETIC per project rules.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from matriq.audit.shap_audit import AUDITED_RULES, run_perturbation_sweep
from matriq.data.audit_raw import classify_generation
from matriq.fix.monotone import nadeau_bengio_ttest
from matriq.models.baselines import CORE_FEATURES
from matriq.splits.cv import (
    get_alloy_grouped_splits,
    get_generation_grouped_splits,
    get_source_grouped_splits,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_no_alloy_overlap_in_grouped_splits():
    """Prove zero alloy_id leakage in alloy_grouped, generation_grouped, and source_grouped splits."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "headline_creep.csv")
    df["generation"] = classify_generation(df)
    alloys = df["alloy_id"].to_numpy()
    sources = df["source_citation"].fillna("unknown").astype(str).to_numpy()

    alloy_splits = get_alloy_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)
    assert len(alloy_splits) == 50
    for sp in alloy_splits:
        assert set(alloys[sp["train_idx"]]).isdisjoint(set(alloys[sp["test_idx"]]))

    gen_splits = get_generation_grouped_splits(df)
    assert len(gen_splits) == 4
    for sp in gen_splits:
        assert set(alloys[sp["train_idx"]]).isdisjoint(set(alloys[sp["test_idx"]]))

    src_splits, _ = get_source_grouped_splits(df, n_splits=5, n_repeats=10, seed=42)
    assert len(src_splits) == 50
    for sp in src_splits:
        assert set(alloys[sp["train_idx"]]).isdisjoint(set(alloys[sp["test_idx"]]))
        assert set(sources[sp["train_idx"]]).isdisjoint(set(sources[sp["test_idx"]]))


def test_synthetic_monotone_constraints_zero_violations():
    """SYNTHETIC: monotone-constrained XGBoost exhibits 0 ceteris-paribus violations on input sweeps."""
    rng = np.random.default_rng(7)
    n = 120
    X = rng.uniform(0.0, 10.0, size=(n, len(CORE_FEATURES)))
    X[:, CORE_FEATURES.index("Ni")] = 65.0
    X[:, CORE_FEATURES.index("temperature_C")] = rng.uniform(800.0, 1100.0, size=n)
    X[:, CORE_FEATURES.index("stress_MPa")] = rng.uniform(100.0, 500.0, size=n)
    # SYNTHETIC noisy target with positive Re/W/Ta/Mo and negative T/stress
    y = (
        5.0
        - 0.003 * X[:, CORE_FEATURES.index("temperature_C")]
        - 0.002 * X[:, CORE_FEATURES.index("stress_MPa")]
        + 0.1 * X[:, CORE_FEATURES.index("Re")]
        + 0.05 * X[:, CORE_FEATURES.index("Mo")]
        + rng.normal(0.0, 0.3, size=n)
    )
    constr = tuple({r["feature"]: r["direction"] for r in AUDITED_RULES}.get(f, 0) for f in CORE_FEATURES)
    model = XGBRegressor(
        max_depth=4, n_estimators=80, learning_rate=0.05,
        monotone_constraints=constr, random_state=42, n_jobs=1, tree_method="exact",
    ).fit(X, y)

    counts, row_viol = run_perturbation_sweep(model, X[:20], X, CORE_FEATURES, AUDITED_RULES, n_grid=20)
    assert not row_viol.any()
    for r in AUDITED_RULES:
        assert counts[r["feature"]]["cp_wrong_steps"] == 0


def test_synthetic_nadeau_bengio_formula():
    """SYNTHETIC: verify Nadeau & Bengio (2003) corrected resampled t-test against exact formula."""
    diffs = np.array([0.1, 0.2, 0.1, 0.2, 0.15], dtype=float)
    res = nadeau_bengio_ttest(diffs, n_train=80.0, n_test=20.0)
    expected_se = np.sqrt((1.0 / 5.0 + 20.0 / 80.0) * np.var(diffs, ddof=1))
    assert res["mean_diff"] == pytest.approx(0.15, abs=1e-12)
    assert res["corrected_se"] == pytest.approx(expected_se, rel=1e-10)
    assert res["t_stat"] == pytest.approx(0.15 / expected_se, rel=1e-10)
    assert res["df"] == 4


def test_phase1_artifacts_present_and_consistent():
    p1 = PROJECT_ROOT / "results" / "phase1"
    for fname in [
        "cv_results.json",
        "audit_before.json",
        "audit_after.json",
        "fix_comparison.json",
        "flag_validation.json",
        "uncertainty_ood.json",
    ]:
        assert (p1 / fname).exists(), f"Missing {fname}"

    for fig in [
        "random_vs_grouped_comparison.png",
        "correlation_heatmap.png",
        "shap_audit_before.png",
        "before_after_fix.png",
    ]:
        assert (p1 / "figures" / fig).exists(), f"Missing figure {fig}"

    audit_after = json.loads((p1 / "audit_after.json").read_text(encoding="utf-8"))
    for r in audit_after["xgb_fixed_all_rules"]["rules"]:
        assert r["perturbation_cp_wrong_step_rate"] == 0.0, f"{r['feature']} broke monotonicity after fix!"
