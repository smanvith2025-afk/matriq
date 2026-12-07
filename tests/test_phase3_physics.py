"""Phase 3 tests for reduced-order creep curve, 1D blade, finite-difference physics audit, error budget, and protocol."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matriq.models.baselines import CORE_FEATURES
from matriq.physics.blade_1d import simulate_blade_1d
from matriq.physics.creep_curve import simulate_creep_curve
from matriq.physics.physics_audit import R_GAS_KJ_MOL_K, compute_implied_n_and_qapp

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_creep_curve_calibration_and_monotonic_strain():
    """Verify 3-stage ODE hits target life within <1%, strain increases monotonically, and disclaimer exists."""
    c = simulate_creep_curve(life_h=250.0, temperature_C=980.0, stress_MPa=220.0)
    assert "cannot independently validate" in c["calibration_disclaimer"].lower()
    assert c["summary"]["relative_calibration_error"] < 0.01
    eps = np.asarray(c["strain_total"])
    assert np.all(np.diff(eps) >= -1e-12)
    assert c["damage_omega"][-1] >= 0.99


def test_blade_1d_monotonic_centrifugal_stress_and_emergent_failure():
    """SYNTHETIC constant-life proxy model: stress decreases root-to-tip and failure emerges internally."""
    class _DummyArheniusModel:
        def predict(self, X):
            # SYNTHETIC smooth Norton-Arrhenius log10(life)
            t_c = X[:, CORE_FEATURES.index("temperature_C")]
            sig = X[:, CORE_FEATURES.index("stress_MPa")]
            return 2.0 - 7.0 * np.log10(sig / 200.0) + (500.0 / (R_GAS_KJ_MOL_K * np.log(10.0))) * (
                1.0 / (t_c + 273.15) - 1.0 / 1273.15
            )

    blade = simulate_blade_1d(alloy_row={"Ni": 65.0, "Re": 3.0}, model=_DummyArheniusModel())
    assert "not finite-element analysis" in blade["honesty_label"].lower()
    stresses = [s["stress_MPa"] for s in blade["sections"]]
    assert stresses[0] > 150.0
    assert stresses[-1] == pytest.approx(0.0, abs=1e-6)
    assert all(stresses[i] >= stresses[i + 1] - 1e-9 for i in range(len(stresses) - 1))
    zc = blade["summary"]["critical_z_norm"]
    assert 0.0 < zc < 1.0


def test_synthetic_physics_audit_exact_n_and_qapp():
    """SYNTHETIC: verify finite-difference n and Q_app formulas recover exact analytical values."""
    n_true = 8.5
    q_true = 520.0

    class _ExactNortonModel:
        def predict(self, X):
            t_c = X[:, CORE_FEATURES.index("temperature_C")]
            sig = X[:, CORE_FEATURES.index("stress_MPa")]
            T_K = t_c + 273.15
            ln10 = np.log(10.0)
            return (-n_true * np.log(sig) + (q_true / R_GAS_KJ_MOL_K) * (1.0 / T_K)) / ln10

    X = np.zeros((10, len(CORE_FEATURES)))
    X[:, CORE_FEATURES.index("temperature_C")] = np.linspace(850.0, 1100.0, 10)
    X[:, CORE_FEATURES.index("stress_MPa")] = np.linspace(120.0, 400.0, 10)

    n_est, q_est = compute_implied_n_and_qapp(_ExactNortonModel(), X, CORE_FEATURES, rel_stress_step=0.10, temp_step_K=20.0)
    assert np.allclose(n_est, n_true, rtol=1e-6)
    assert np.allclose(q_est, q_true, rtol=1e-6)


def test_phase3_artifacts_and_disclaimers():
    p3 = PROJECT_ROOT / "results" / "phase3"
    for fname in [
        "creep_curve_demo.json",
        "blade_1d_demo.json",
        "physics_audit.json",
        "error_budget.json",
        "sample_test_protocol.json",
        "sample_test_protocol.md",
    ]:
        assert (p3 / fname).exists(), f"Missing {fname}"
    for fig in [
        "creep_curve_stages.png",
        "blade_1d_profile.png",
        "physics_audit_n_Qapp.png",
        "error_budget_ranked.png",
    ]:
        assert (p3 / "figures" / fig).exists(), f"Missing figure {fig}"

    budget = json.loads((p3 / "error_budget.json").read_text(encoding="utf-8"))
    sigmas = [it["sigma_log10_life"] for it in budget["ranked_budget"]]
    assert sigmas == sorted(sigmas, reverse=True)

    proto_md = (p3 / "sample_test_protocol.md").read_text(encoding="utf-8")
    assert "ASTM E139" in proto_md and "ISO 204" in proto_md
    assert "latest active editions" in proto_md
    assert "Blind Spots" in proto_md

    phys_doc = (PROJECT_ROOT / "docs" / "PHYSICS.md").read_text(encoding="utf-8")
    assert "NOT finite-element analysis" in phys_doc
    assert "CANNOT independently validate the ML model" in phys_doc
