"""Phase 4 tests for static twin bundle export, deterministic alloy selection, FastAPI endpoints, and Vite build."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from matriq.api.server import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_static_bundle_deterministic_selection_and_phase_consistency():
    p4_bundle_path = PROJECT_ROOT / "results" / "phase4" / "twin_bundle.json"
    app_bundle_path = PROJECT_ROOT / "app" / "public" / "data" / "twin_bundle.json"
    assert p4_bundle_path.exists()
    assert app_bundle_path.exists()

    b_res = json.loads(p4_bundle_path.read_text(encoding="utf-8"))
    b_app = json.loads(app_bundle_path.read_text(encoding="utf-8"))
    assert b_res == b_app

    assert "not finite-element analysis" in b_res["disclaimers"]["non_fea"].lower()
    assert "cannot independently validate" in b_res["disclaimers"]["calibration_circularity"].lower()

    shap_before = pd.read_csv(PROJECT_ROOT / "results" / "phase1" / "oof_shap_before.csv")
    shap_after = pd.read_csv(PROJECT_ROOT / "results" / "phase1" / "oof_shap_after_all_rules.csv")

    err_after = np.abs(shap_after["y_true_log10"].to_numpy(float) - shap_after["y_pred_mean_log10"].to_numpy(float))
    order = np.lexsort((np.arange(len(shap_after)), err_after))
    n = len(order)
    expected_q = {
        "best_case_q05": int(order[int(round(0.05 * (n - 1)))]),
        "near_median_q50": int(order[int(round(0.50 * (n - 1)))]),
        "worst_case_q95": int(order[int(round(0.95 * (n - 1)))]),
    }

    assert len(b_res["demo_alloys"]) == 4
    codes = [a["selection_rule"]["code"] for a in b_res["demo_alloys"]]
    assert codes == ["best_case_q05", "near_median_q50", "worst_case_q95", "highest_ood_distance"]

    for a in b_res["demo_alloys"]:
        ridx = a["row_idx"]
        code = a["selection_rule"]["code"]
        if code in expected_q:
            assert ridx == expected_q[code]
        sb = shap_before.iloc[ridx]
        sa = shap_after.iloc[ridx]
        assert a["predictions"]["lab_truth_log10"] == np.float64(sa["y_true_log10"]).item() or abs(
            a["predictions"]["lab_truth_log10"] - float(sa["y_true_log10"])
        ) < 1e-9
        assert abs(a["predictions"]["first_model_log10"] - float(sb["y_pred_mean_log10"])) < 1e-9
        assert abs(a["predictions"]["matriq_fixed_log10"] - float(sa["y_pred_mean_log10"])) < 1e-9
        assert len(a["blade_1d"]["sections"]) == 25
        assert "ASTM E139" in a["test_protocol"]["markdown"]


def test_fastapi_endpoints_health_bundle_predict_and_protocol():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_bundle = client.get("/api/bundle")
    assert r_bundle.status_code == 200
    assert len(r_bundle.json()["demo_alloys"]) == 4

    req = {"alloy_name": "Test Custom SX", "temperature_C": 980.0, "stress_MPa": 220.0}
    r_pred = client.post("/api/predict", json=req)
    assert r_pred.status_code == 200
    data = r_pred.json()
    assert data["mode"] == "live_inference"
    assert data["predictions"]["matriq_fixed_h"] > 0
    assert data["per_prediction_trust"]["conformal_90"]["low_h"] < data["predictions"]["matriq_fixed_h"]
    assert len(data["shap_comparison"]) == 6
    assert len(data["blade_1d"]["sections"]) == 25
    assert "not finite-element analysis" in data["disclaimers"]["non_fea"].lower()

    r_proto = client.post("/api/protocol", json=req)
    assert r_proto.status_code == 200
    assert "ISO 204" in r_proto.json()["markdown"]


def test_frontend_production_dist_built():
    dist_dir = PROJECT_ROOT / "app" / "dist"
    assert (dist_dir / "index.html").exists(), "Run `npm --prefix app run build` first"
    assert (dist_dir / "data" / "twin_bundle.json").exists()
