"""Phase 2 proof tests for YAML rule packs, CLI, Trust Report, and merge/audit invariants.

All synthetic fixtures are explicitly labelled SYNTHETIC per project rules.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from matriq.audit.rule_pack import load_rule_pack, to_audit_rules, to_monotone_constraints
from matriq.audit.shap_audit import evaluate_models_audit, run_perturbation_sweep
from matriq.models.baselines import CORE_FEATURES
from matriq.splits.cv import get_alloy_grouped_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_rule_pack_loads_and_validates(tmp_path: Path):
    """Verify nickel_creep.yaml loads cleanly with valid citations, and malformed YAML is rejected."""
    pack = load_rule_pack(PROJECT_ROOT / "rules" / "nickel_creep.yaml")
    assert pack.pack_id == "nickel_creep_v1"
    assert len(pack.rules) == 6
    feats = {r.feature for r in pack.rules}
    assert feats == {"temperature_C", "stress_MPa", "Re", "W", "Ta", "Mo"}
    for r in pack.rules:
        assert r.direction in (-1, 1)
        assert r.tier in ("hard", "soft")
        assert r.valid_range[0] < r.valid_range[1]
        assert r.reference.get("doi")

    # SYNTHETIC malformed rule pack (invalid direction=2) must fail validation
    bad_yaml = tmp_path / "bad_rules.yaml"
    bad_yaml.write_text(
        "pack_id: bad\nname: bad\nmaterial_system: synth\ntarget: life_h\n"
        "rules:\n  - feature: Re\n    direction: 2\n    tier: soft\n    valid_range: [0, 5]\n    reference: {a: b}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_rule_pack(bad_yaml)


def test_no_alloy_overlap_grouped_splits_and_cli_splits_report(tmp_path: Path):
    """Prove no alloy appears in both train & test in grouped splits, and CLI splits-report matches."""
    out_json = tmp_path / "splits.json"
    proc = subprocess.run(
        [
            sys.executable, "-m", "matriq.cli", "splits-report",
            "--data", str(PROJECT_ROOT / "data" / "processed" / "headline_creep.csv"),
            "--out-json", str(out_json),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.exists()
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["rows"] == 377
    assert rep["distinct_groups"] == 139
    assert rep["grouped_splits_verified_zero_overlap"] is True
    from matriq.data.merge_creep_datasets import leakage_score
    hl_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "headline_creep.csv")
    assert rep["random_split_leakage"] == pytest.approx(leakage_score(hl_df, folds=5, repeats=10, seed=42), abs=1e-12)
    assert leakage_score(hl_df, folds=5, repeats=10, seed=0) == pytest.approx(0.84190877, abs=1e-4)
    assert "Grouped zero-overlap : True" in proc.stdout


def test_monotone_constraints_from_yaml_hold_under_sweeps():
    """SYNTHETIC: constraints built from rules/nickel_creep.yaml guarantee 0 wrong-direction moves."""
    pack = load_rule_pack(PROJECT_ROOT / "rules" / "nickel_creep.yaml")
    audit_rules = to_audit_rules(pack, available_features=CORE_FEATURES)
    constr = to_monotone_constraints(pack, CORE_FEATURES)

    rng = np.random.default_rng(123)
    n = 120
    X = rng.uniform(0.0, 8.0, size=(n, len(CORE_FEATURES)))
    X[:, CORE_FEATURES.index("Ni")] = 65.0
    X[:, CORE_FEATURES.index("temperature_C")] = rng.uniform(750.0, 1150.0, size=n)
    X[:, CORE_FEATURES.index("stress_MPa")] = rng.uniform(100.0, 600.0, size=n)
    y = (
        5.0
        - 0.003 * X[:, CORE_FEATURES.index("temperature_C")]
        - 0.002 * X[:, CORE_FEATURES.index("stress_MPa")]
        + 0.12 * X[:, CORE_FEATURES.index("Re")]
        + 0.08 * X[:, CORE_FEATURES.index("Mo")]
        + rng.normal(0.0, 0.25, size=n)
    )
    model = XGBRegressor(
        max_depth=4, n_estimators=80, learning_rate=0.05,
        monotone_constraints=constr, random_state=42, n_jobs=1, tree_method="exact",
    ).fit(X, y)

    counts, row_viol = run_perturbation_sweep(model, X[:25], X, CORE_FEATURES, audit_rules, n_grid=20)
    assert not row_viol.any()
    for r in audit_rules:
        assert counts[r["feature"]]["cp_wrong_steps"] == 0


def test_deliberately_bad_model_fails_audit():
    """SYNTHETIC: a deliberately inverted creep model MUST fail MATRIQ's SHAP + perturbation audit."""
    pack = load_rule_pack(PROJECT_ROOT / "rules" / "nickel_creep.yaml")
    rng = np.random.default_rng(99)
    n = 90
    # Create 30 SYNTHETIC alloys with 3 tests each
    rows = []
    for a in range(30):
        re_v = float(rng.uniform(0.0, 6.0))
        w_v = float(rng.uniform(2.0, 10.0))
        ta_v = float(rng.uniform(2.0, 9.0))
        mo_v = float(rng.uniform(0.0, 4.0))
        ni_v = 100.0 - (re_v + w_v + ta_v + mo_v + 15.0)
        for _ in range(3):
            t_v = float(rng.uniform(800.0, 1100.0))
            s_v = float(rng.uniform(120.0, 500.0))
            # Deliberately INVERTED physics: higher T, higher stress -> LONGER life; higher Re/W/Ta/Mo -> SHORTER life!
            log_life = (
                1.0
                + 0.004 * (t_v - 800.0)
                + 0.003 * (s_v - 120.0)
                - 0.20 * re_v
                - 0.12 * w_v
                - 0.12 * ta_v
                - 0.15 * mo_v
            )
            rows.append({
                "alloy_id": a, "Ni": ni_v, "Cr": 10.0, "Al": 5.0,
                "Re": re_v, "W": w_v, "Ta": ta_v, "Mo": mo_v,
                "temperature_C": t_v, "stress_MPa": s_v,
                "life_h": float(10.0 ** log_life),
            })
    synth_df = pd.DataFrame(rows)
    feat_cols = ["Ni", "Cr", "Al", "Re", "W", "Ta", "Mo", "temperature_C", "stress_MPa"]
    rules = to_audit_rules(pack, available_features=feat_cols)
    splits = get_alloy_grouped_splits(synth_df, n_splits=3, n_repeats=1, seed=7)

    audit, _, _, _ = evaluate_models_audit(
        synth_df, splits, feature_names=feat_cols, monotone_constraints=None, seed=7, label="SYNTHETIC_BAD", rules=rules
    )
    assert audit["rules_passed_count"] == 0
    for r in audit["rules"]:
        assert r["shap_pass"] is False
        assert r["shap_consistency_all"] < 0.0
        assert r["perturbation_cp_wrong_step_rate"] > 0.2


def test_merge_script_removes_synthetic_duplicate_cli(tmp_path: Path):
    """SYNTHETIC: invoke merge_creep_datasets.py CLI on synthetic tables and verify duplicate removal."""
    base_csv = tmp_path / "synth_base.csv"
    extra_csv = tmp_path / "synth_extra.csv"
    base_map = tmp_path / "synth_base_map.json"
    extra_map = tmp_path / "synth_extra_map.json"
    out_csv = tmp_path / "synth_merged.csv"
    rep_csv = tmp_path / "synth_dups.csv"

    pd.DataFrame([
        {"T": 980.0, "S": 200.0, "L": 150.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0},
    ]).to_csv(base_csv, index=False)
    pd.DataFrame([
        # SYNTHETIC duplicate (152 vs 150 = 1.3% <= 5%) -> removed
        {"T": 980.0, "S": 200.0, "L": 152.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0},
        # SYNTHETIC new test at different temperature -> kept
        {"T": 1050.0, "S": 150.0, "L": 90.0, "Ni": 70.0, "Cr": 10.0, "Al": 6.0, "W": 8.0, "Ta": 6.0},
    ]).to_csv(extra_csv, index=False)

    cfg = {
        "columns": {"T": "temperature_C", "S": "stress_MPa", "L": "life_h", "Ni": "Ni", "Cr": "Cr", "Al": "Al", "W": "W", "Ta": "Ta"},
        "units": "wt", "temp_unit": "C", "life_is_log10": False,
    }
    base_map.write_text(json.dumps(cfg), encoding="utf-8")
    extra_map.write_text(json.dumps(cfg), encoding="utf-8")

    subprocess.run(
        [
            sys.executable, "-m", "matriq.data.merge_creep_datasets",
            "--base", str(base_csv), "--base-map", str(base_map),
            "--extra", str(extra_csv), "--extra-map", str(extra_map),
            "--out", str(out_csv), "--report", str(rep_csv),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    merged = pd.read_csv(out_csv)
    assert len(merged) == 2
    dups = pd.read_csv(rep_csv)
    assert (dups["verdict"] == "duplicate").sum() == 1


def test_cli_generates_trust_report_json_and_html():
    """Verify Phase 2 official Trust Report JSON & HTML exist and contain consistent audit counts."""
    p2 = PROJECT_ROOT / "results" / "phase2"
    json_path = p2 / "trust_report.json"
    html_path = p2 / "trust_report.html"
    sp_path = p2 / "splits_report.json"
    assert json_path.exists() and html_path.exists() and sp_path.exists()

    rep = json.loads(json_path.read_text(encoding="utf-8"))
    assert rep["meta"]["default_model"] == "xgb_fixed_all_rules"
    assert rep["audit_summary"]["before_rules_passed"] == 5
    assert rep["audit_summary"]["after_all_rules_passed"] == 6
    assert rep["data_and_leakage"]["rows"] == 377
    html_txt = html_path.read_text(encoding="utf-8")
    assert "MATRIQ Trust Report" in html_txt
    assert "nickel_creep_v1" in html_txt
    assert "Gen 1" in html_txt


def test_cli_live_fix_on_synthetic_dataset(tmp_path: Path):
    """SYNTHETIC: verify `python -m matriq.cli fix` runs live end-to-end on a synthetic CSV."""
    rng = np.random.default_rng(11)
    rows = []
    for a in range(18):
        re_v = float(rng.uniform(0.0, 6.0))
        w_v = float(rng.uniform(2.0, 10.0))
        ta_v = float(rng.uniform(2.0, 9.0))
        mo_v = float(rng.uniform(0.0, 4.0))
        ni_v = 100.0 - (re_v + w_v + ta_v + mo_v + 15.0)
        for _ in range(3):
            t_v = float(rng.uniform(800.0, 1100.0))
            s_v = float(rng.uniform(120.0, 500.0))
            log_life = 4.5 - 0.003 * (t_v - 800.0) - 0.002 * (s_v - 120.0) + 0.1 * re_v + 0.05 * mo_v
            rows.append({
                "alloy_id": a, "Ni": ni_v, "Cr": 10.0, "Al": 5.0,
                "Re": re_v, "W": w_v, "Ta": ta_v, "Mo": mo_v,
                "temperature_C": t_v, "stress_MPa": s_v,
                "life_h": float(10.0 ** log_life),
            })
    synth_csv = tmp_path / "synth_live.csv"
    pd.DataFrame(rows).to_csv(synth_csv, index=False)
    out_dir = tmp_path / "live_out"
    subprocess.run(
        [
            sys.executable, "-m", "matriq.cli", "fix",
            "--data", str(synth_csv),
            "--rules", str(PROJECT_ROOT / "rules" / "nickel_creep.yaml"),
            "--folds", "3", "--repeats", "1", "--seed", "11",
            "--out-dir", str(out_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    assert (out_dir / "trust_report.json").exists()
    assert (out_dir / "trust_report.html").exists()
    rep = json.loads((out_dir / "trust_report.json").read_text(encoding="utf-8"))
    assert rep["meta"]["mode"] == "live"
    assert rep["audit_summary"]["after_all_rules_passed"] == 6
