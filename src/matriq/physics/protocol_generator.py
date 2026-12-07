"""Draft creep-rupture test protocol generator referencing ASTM E139 and ISO 204."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def generate_test_protocol(
    alloy_name: str,
    composition_wt: dict[str, float],
    critical_temp_C: float,
    critical_stress_MPa: float,
    predicted_life_h: float,
    conformal_90_half_width_log10: float,
    ood_flagged: bool,
    ood_distance: float,
    ood_threshold: float,
    repeat_scatter_sd_log10: float,
) -> dict:
    """Create a structured draft creep-rupture test protocol with ASTM E139 / ISO 204 references."""
    lower_90_h = float(predicted_life_h / (10.0 ** conformal_90_half_width_log10))
    upper_90_h = float(predicted_life_h * (10.0 ** conformal_90_half_width_log10))

    # Build 3-point bracketing test matrix around emergent blade critical condition
    conditions = [
        {
            "condition_id": "C1_blade_critical",
            "temperature_C": round(float(critical_temp_C), 1),
            "stress_MPa": round(float(critical_stress_MPa), 1),
            "predicted_life_h": round(float(predicted_life_h), 1),
            "conformal_90pct_window_h": [round(lower_90_h, 1), round(upper_90_h, 1)],
            "recommended_replicates": 3 if ood_flagged else 2,
            "rationale": "Emergent critical section from 1D rotating-blade reduced-order profile.",
        },
        {
            "condition_id": "C2_high_stress_accelerated",
            "temperature_C": round(float(critical_temp_C), 1),
            "stress_MPa": round(float(min(critical_stress_MPa * 1.20, 840.0)), 1),
            "predicted_life_h": None,
            "conformal_90pct_window_h": None,
            "recommended_replicates": 2,
            "rationale": "+20% stress check to measure local Norton stress exponent n and validate power-law slope.",
        },
        {
            "condition_id": "C3_elevated_temp_screen",
            "temperature_C": round(float(min(critical_temp_C + 30.0, 1200.0)), 1),
            "stress_MPa": round(float(critical_stress_MPa), 1),
            "predicted_life_h": None,
            "conformal_90pct_window_h": None,
            "recommended_replicates": 2,
            "rationale": "+30 C check to estimate apparent activation energy Q_app and gamma-prime rafting stability.",
        },
    ]

    blind_spots = [
        "Casting microporosity and interdendritic shrinkage voids (model trained on nominal composition only).",
        "Solution & multi-step aging heat-treatment schedule (Phase 1 ablation showed HT adds +0.067 R2; unmodeled HT variants exhibit 1.90x pooled scatter).",
        "Crystal misorientation off [001] beyond +/-5 deg and secondary [010]/[110] orientation effects.",
        "High-temperature oxidation, hot corrosion, and thin-wall thickness debit in hollow turbine airfoils.",
        "Long-term (>5,000 h) microstructural instability and brittle TCP phase precipitation.",
    ]

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "standard_references": [
            "ASTM E139 — Standard Test Methods for Conducting Creep, Creep-Rupture, and Stress-Rupture Tests of Metallic Materials",
            "ISO 204 — Metallic materials — Uniaxial creep testing in tension — Method of test",
        ],
        "lab_verification_warning": (
            "DRAFT ONLY: Confirm the latest active editions of ASTM E139 and ISO 204, specimen geometry, "
            "thermocouple calibration tolerances, and extensometry setup with your accredited testing laboratory before execution."
        ),
        "alloy": {
            "name": alloy_name,
            "composition_wt": {k: round(float(v), 4) for k, v in composition_wt.items() if v > 0},
            "ood_status": {
                "is_ood": bool(ood_flagged),
                "knn3_distance": round(float(ood_distance), 4),
                "threshold_p95": round(float(ood_threshold), 4),
            },
        },
        "design_basis": {
            "repeat_scatter_sd_log10": round(float(repeat_scatter_sd_log10), 4),
            "conformal_90pct_factor": round(float(10.0 ** conformal_90_half_width_log10), 2),
        },
        "test_matrix": conditions,
        "model_blind_spots": blind_spots,
    }


def render_protocol_markdown(proto: dict) -> str:
    al = proto["alloy"]
    c1 = proto["test_matrix"][0]
    lines = [
        f"# Draft Uniaxial Creep-Rupture Test Protocol — {al['name']}",
        "",
        f"> **{proto['lab_verification_warning']}**",
        "",
        "## 1. Applicable Standards",
        *[f"- {s}" for s in proto["standard_references"]],
        "",
        "## 2. Target Alloy & OOD Screening",
        f"- **Alloy:** `{al['name']}`",
        f"- **OOD Distance (kNN-3 standardized):** `{al['ood_status']['knn3_distance']}` "
        f"(95th-pct threshold `{al['ood_status']['threshold_p95']}`; "
        f"**{'OOD FLAGGED — increase replicates' if al['ood_status']['is_ood'] else 'In-Domain'}**)",
        "- **Nominal Composition (wt%):** " + ", ".join(f"{k}={v}" for k, v in al["composition_wt"].items()),
        "",
        "## 3. Simulation-Derived Test Matrix",
        f"- **Primary Furnace Window (90% Cross-Conformal):** `{c1['conformal_90pct_window_h'][0]} h` to `{c1['conformal_90pct_window_h'][1]} h` "
        f"(point prediction `{c1['predicted_life_h']} h` at `{c1['temperature_C']} C`, `{c1['stress_MPa']} MPa`).",
        "",
        "| Condition | Temp (°C) | Stress (MPa) | Predicted Life (h) | 90% Conformal Window (h) | Replicates | Rationale |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in proto["test_matrix"]:
        win = f"{c['conformal_90pct_window_h'][0]}–{c['conformal_90pct_window_h'][1]}" if c["conformal_90pct_window_h"] else "Exploratory"
        pred = f"{c['predicted_life_h']}" if c["predicted_life_h"] is not None else "—"
        lines.append(
            f"| `{c['condition_id']}` | {c['temperature_C']} | {c['stress_MPa']} | {pred} | {win} | {c['recommended_replicates']} | {c['rationale']} |"
        )
    lines.extend([
        "",
        "## 4. Known Model Blind Spots (Verify Experimentally)",
        *[f"- {b}" for b in proto["model_blind_spots"]],
    ])
    return "\n".join(lines) + "\n"
