"""Reduced-order 3-stage creep curve integrator (Norton-Arrhenius + Kachanov-Rabotnov damage).

CALIBRATION DISCLAIMER:
This is a reduced-order, physics-based creep model (NOT finite-element analysis).
The damage constant is calibrated so that omega -> 1 at the ML model's own predicted
rupture life `t_r`. Therefore, this physics layer illustrates what an ML prediction
implies mechanically rather than independently validating the ML model.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

R_GAS_J_MOL_K = 8.314462618

CALIBRATION_DISCLAIMER = (
    "Reduced-order physics model (NOT FEA): damage evolution is calibrated to match "
    "the ML model's own predicted rupture life; this illustrates mechanical implications "
    "and cannot independently validate the ML model."
)


def simulate_creep_curve(
    life_h: float,
    temperature_C: float,
    stress_MPa: float,
    n_norton: float = 6.5,
    nu_damage: float = 3.5,
    phi_damage: float = 4.5,
    q_arrhenius_kj_mol: float = 500.0,
    eps_primary: float = 0.012,
    eps_rupture_total: float = 0.15,
    n_points: int = 160,
) -> dict:
    """Integrate primary + secondary + tertiary creep strain & damage until rupture.

    Uses coupled Kachanov-Rabotnov ODEs:
      d(eps_c)/dt = eps_dot_min * (1 - omega)^(-nu_damage)
      d(omega)/dt = 1 / ((phi + 1) * t_r * (1 - omega)^phi)
    with analytical Monkman-Grant calibration eps_dot_min = (eps_f - eps_p0) / (lambda * t_r),
    where lambda = (phi + 1) / (phi + 1 - nu_damage) > 1 ensures finite rupture strain eps_f at t = t_r,
    while preserving Norton stress exponent n_norton in the Arrhenius prefactor B.
    """
    t_r = float(max(life_h, 1e-3))
    if phi_damage + 1.0 <= nu_damage:
        raise ValueError("Require phi_damage + 1 > nu_damage for finite Monkman-Grant rupture strain.")

    lam = (phi_damage + 1.0) / (phi_damage + 1.0 - nu_damage)
    eps_creep_target = max(eps_rupture_total - eps_primary, 0.01)
    eps_dot_min = eps_creep_target / (lam * t_r)
    T_K = float(temperature_C) + 273.15
    sig = float(max(stress_MPa, 1.0))
    B_arrhenius = float(eps_dot_min * (sig ** (-n_norton)) * np.exp((q_arrhenius_kj_mol * 1000.0) / (R_GAS_J_MOL_K * T_K)))
    tau_p = 0.08 * t_r

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        _, omega = state
        one_m_w = max(1.0 - omega, 1e-6)
        deps_c = eps_dot_min * (one_m_w ** (-nu_damage))
        domega = 1.0 / ((phi_damage + 1.0) * t_r * (one_m_w ** phi_damage))
        return np.array([deps_c, domega], dtype=float)

    def hit_rupture(_t: float, state: np.ndarray) -> float:
        return 0.995 - state[1]

    hit_rupture.terminal = True
    hit_rupture.direction = -1.0

    sol = solve_ivp(
        rhs,
        t_span=(0.0, 1.05 * t_r),
        y0=np.array([0.0, 0.0], dtype=float),
        method="RK45",
        events=hit_rupture,
        rtol=1e-7,
        atol=1e-9,
        max_step=max(t_r / 200.0, 1e-4),
    )

    t_end = float(sol.t_events[0][0]) if len(sol.t_events[0]) > 0 else float(sol.t[-1])
    t_grid = np.linspace(0.0, t_end, n_points)
    eps_c_grid = np.interp(t_grid, sol.t, sol.y[0])
    omega_grid = np.clip(np.interp(t_grid, sol.t, sol.y[1]), 0.0, 0.999)
    eps_p_grid = eps_primary * (1.0 - np.exp(-t_grid / tau_p))
    eps_total_grid = eps_p_grid + eps_c_grid
    # Ensure exact monotonic non-decreasing strain
    eps_total_grid = np.maximum.accumulate(eps_total_grid)

    strain_rate_grid = (
        (eps_primary / tau_p) * np.exp(-t_grid / tau_p)
        + eps_dot_min * ((1.0 - omega_grid) ** (-nu_damage))
    )

    # Stage boundary markers (approximate physical transitions)
    t_secondary_start_h = float(min(0.15 * t_end, 2.0 * tau_p))
    t_tertiary_start_h = float(t_grid[int(np.argmax(omega_grid >= 0.05))]) if np.any(omega_grid >= 0.05) else float(0.65 * t_end)

    return {
        "calibration_disclaimer": CALIBRATION_DISCLAIMER,
        "inputs": {
            "target_life_h": float(t_r),
            "temperature_C": float(temperature_C),
            "stress_MPa": float(stress_MPa),
        },
        "parameters": {
            "n_norton": float(n_norton),
            "nu_damage": float(nu_damage),
            "phi_damage": float(phi_damage),
            "monkman_grant_lambda": float(lam),
            "q_arrhenius_kj_mol": float(q_arrhenius_kj_mol),
            "eps_primary_limit": float(eps_primary),
            "eps_rupture_target": float(eps_rupture_total),
            "eps_dot_min_per_h": float(eps_dot_min),
            "norton_arrhenius_B": float(B_arrhenius),
        },
        "summary": {
            "simulated_rupture_time_h": float(t_end),
            "relative_calibration_error": float(abs(t_end - t_r) / t_r),
            "final_strain_pct": float(100.0 * eps_total_grid[-1]),
            "t_secondary_start_h": t_secondary_start_h,
            "t_tertiary_start_h": t_tertiary_start_h,
        },
        "time_h": [float(x) for x in t_grid],
        "strain_total": [float(x) for x in eps_total_grid],
        "strain_primary": [float(x) for x in eps_p_grid],
        "strain_creep_sec_tert": [float(x) for x in eps_c_grid],
        "strain_rate_per_h": [float(x) for x in strain_rate_grid],
        "damage_omega": [float(x) for x in omega_grid],
    }
