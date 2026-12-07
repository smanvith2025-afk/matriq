"""Reduced-order 1D rotating turbine blade model (root to tip).

HONESTY LABEL:
This is a 1D radial rod approximation (NOT 3D finite-element analysis; blade stretching
is illustrative). Local section rupture lives come from the ML model calibrated into
a Kachanov-Rabotnov damage curve, so failure location emerges from the combined
centrifugal stress and assumed radial temperature profile.
"""
from __future__ import annotations

import numpy as np

from matriq.models.baselines import CORE_FEATURES
from matriq.physics.creep_curve import CALIBRATION_DISCLAIMER


def simulate_blade_1d(
    alloy_row: dict[str, float],
    model,
    feature_names: list[str] = CORE_FEATURES,
    rpm: float = 12000.0,
    r_hub_m: float = 0.25,
    span_m: float = 0.08,
    taper_tip_ratio: float = 0.45,
    density_kg_m3: float = 8700.0,
    t_root_C: float = 820.0,
    t_peak_C: float = 1050.0,
    t_tip_C: float = 980.0,
    peak_span_frac: float = 0.68,
    n_sections: int = 25,
    n_norton: float = 6.5,
    nu_damage: float = 3.5,
    phi_damage: float = 4.5,
    eps_rupture_total: float = 0.15,
) -> dict:
    """Simulate 1D radial blade sections from root (z=0) to tip (z=L)."""
    z_norm = np.linspace(0.0, 1.0, n_sections)
    z_m = z_norm * span_m
    r_m = r_hub_m + z_m
    r_tip_m = r_hub_m + span_m

    # Linear area taper A(z)/A_0 = 1 - (1 - taper_tip_ratio) * (z / L)
    k_taper = 1.0 - taper_tip_ratio
    A_norm = 1.0 - k_taper * z_norm

    # Analytical centrifugal stress along tapered 1D rotating rod:
    # sigma(z) = (rho * omega^2 / A(z)) * int_{z}^{L} (r_hub + xi) * A(xi) dxi
    omega_rad_s = rpm * 2.0 * np.pi / 60.0
    sigma_MPa = np.zeros(n_sections, dtype=float)
    # Evaluate integral numerically on fine grid for exact generality
    fine_z = np.linspace(0.0, 1.0, 1001)
    fine_r = r_hub_m + fine_z * span_m
    fine_A = 1.0 - k_taper * fine_z
    integrand = density_kg_m3 * (omega_rad_s ** 2) * fine_r * fine_A * span_m
    # Cumulative integral from z to L
    cum_from_tip = np.zeros_like(fine_z)
    dz_fine = fine_z[1] - fine_z[0]
    for i in range(len(fine_z) - 2, -1, -1):
        cum_from_tip[i] = cum_from_tip[i + 1] + 0.5 * (integrand[i] + integrand[i + 1]) * dz_fine
    for k in range(n_sections):
        val = np.interp(z_norm[k], fine_z, cum_from_tip)
        sigma_MPa[k] = float((val / A_norm[k]) / 1e6)

    # Assumed smooth radial metal temperature profile peaking around peak_span_frac (~68% span)
    temp_C = np.zeros(n_sections, dtype=float)
    for k, zn in enumerate(z_norm):
        if zn <= peak_span_frac:
            u = zn / peak_span_frac
            temp_C[k] = t_root_C + (t_peak_C - t_root_C) * np.sin(0.5 * np.pi * u) ** 1.4
        else:
            u = (zn - peak_span_frac) / (1.0 - peak_span_frac)
            temp_C[k] = t_peak_C - (t_peak_C - t_tip_C) * (u ** 1.5)

    # Predict local rupture life at every section (clamp stress to >= 70 MPa dataset floor for ML query,
    # and scale analytical Norton extension below 70 MPa near unloaded tip so tip never spuriously breaks)
    X_sec = np.zeros((n_sections, len(feature_names)), dtype=float)
    for j, fname in enumerate(feature_names):
        if fname == "temperature_C":
            X_sec[:, j] = temp_C
        elif fname == "stress_MPa":
            X_sec[:, j] = np.maximum(sigma_MPa, 70.0)
        else:
            X_sec[:, j] = float(alloy_row.get(fname, 0.0))

    log_life_ml = model.predict(X_sec)
    life_h = 10.0 ** log_life_ml
    for k in range(n_sections):
        if sigma_MPa[k] < 70.0:
            # Physically, stress -> 0 near free tip means life -> very large (Norton scaling)
            eff_sig = max(sigma_MPa[k], 1.0)
            life_h[k] = float(life_h[k] * ((70.0 / eff_sig) ** n_norton))

    crit_idx = int(np.argmin(life_h))
    t_fail_h = float(life_h[crit_idx])

    # Evaluate damage & strain across all sections at t = 0 .. t_fail_h (50 time steps)
    # Using exact closed-form Kachanov-Rabotnov solution per section:
    # omega_k(t) = 1 - (1 - t / t_r,k)^(1 / (phi + 1))
    # eps_c,k(t) = eps_c_target * [1 - (1 - t / t_r,k)^(1 / lambda)]
    lam = (phi_damage + 1.0) / (phi_damage + 1.0 - nu_damage)
    eps_p0 = 0.012
    eps_c_target = eps_rupture_total - eps_p0

    t_steps = np.linspace(0.0, 0.999 * t_fail_h, 50)
    delta_L_mm = np.zeros_like(t_steps)
    sec_damage_at_fail = np.zeros(n_sections, dtype=float)
    sec_strain_at_fail = np.zeros(n_sections, dtype=float)

    for ti, t_val in enumerate(t_steps):
        frac = np.minimum(t_val / life_h, 0.9999)
        omega_sec = 1.0 - (1.0 - frac) ** (1.0 / (phi_damage + 1.0))
        eps_c_sec = eps_c_target * (1.0 - (1.0 - frac) ** (1.0 / lam))
        eps_p_sec = eps_p0 * (1.0 - np.exp(-t_val / (0.08 * life_h)))
        eps_tot_sec = eps_p_sec + eps_c_sec
        # Illustrative axial integration along span
        delta_L_mm[ti] = float(np.trapezoid(eps_tot_sec, z_m) * 1000.0)
        if ti == len(t_steps) - 1:
            sec_damage_at_fail = omega_sec
            sec_strain_at_fail = eps_tot_sec

    sections = []
    for k in range(n_sections):
        sections.append({
            "section": int(k),
            "z_norm": float(z_norm[k]),
            "z_mm": float(z_m[k] * 1000.0),
            "radius_mm": float(r_m[k] * 1000.0),
            "area_ratio": float(A_norm[k]),
            "stress_MPa": float(sigma_MPa[k]),
            "temperature_C": float(temp_C[k]),
            "predicted_life_h": float(life_h[k]),
            "damage_at_failure": float(sec_damage_at_fail[k]),
            "strain_at_failure_pct": float(100.0 * sec_strain_at_fail[k]),
            "is_critical": bool(k == crit_idx),
        })

    return {
        "honesty_label": "Reduced-order 1D rotating rod model (NOT finite-element analysis; blade stretching is illustrative).",
        "calibration_disclaimer": CALIBRATION_DISCLAIMER,
        "operating_conditions": {
            "rpm": float(rpm),
            "r_hub_m": float(r_hub_m),
            "span_m": float(span_m),
            "taper_tip_ratio": float(taper_tip_ratio),
            "density_kg_m3": float(density_kg_m3),
            "t_root_C": float(t_root_C),
            "t_peak_C": float(t_peak_C),
            "t_tip_C": float(t_tip_C),
            "peak_span_frac": float(peak_span_frac),
        },
        "summary": {
            "root_stress_MPa": float(sigma_MPa[0]),
            "critical_section_idx": crit_idx,
            "critical_z_norm": float(z_norm[crit_idx]),
            "critical_z_mm": float(z_m[crit_idx] * 1000.0),
            "critical_stress_MPa": float(sigma_MPa[crit_idx]),
            "critical_temperature_C": float(temp_C[crit_idx]),
            "emergent_blade_life_h": float(t_fail_h),
            "illustrative_tip_elongation_mm_at_failure": float(delta_L_mm[-1]),
        },
        "time_h": [float(x) for x in t_steps],
        "illustrative_elongation_mm": [float(x) for x in delta_L_mm],
        "sections": sections,
    }
