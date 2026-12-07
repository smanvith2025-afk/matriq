"""Run all Phase 3 reduced-order physics, physics audit, error budget, and protocol pipelines."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from matriq.audit.rule_pack import load_rule_pack, to_monotone_constraints
from matriq.models.baselines import CORE_FEATURES, fit_xgb_with_params
from matriq.physics.blade_1d import simulate_blade_1d
from matriq.physics.creep_curve import simulate_creep_curve
from matriq.physics.error_budget import run_error_budget
from matriq.physics.physics_audit import run_physics_audit
from matriq.physics.protocol_generator import generate_test_protocol, render_protocol_markdown
from matriq.uncertainty.conformal import _compute_alloy_knn_distance, _train_ood_threshold


def _make_figures(
    curve: dict,
    blade: dict,
    phys_audit: dict,
    budget: dict,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Three-stage creep curve + damage omega(t)
    fig, ax1 = plt.subplots(figsize=(8.2, 4.5))
    t = np.asarray(curve["time_h"])
    eps_pct = 100.0 * np.asarray(curve["strain_total"])
    omega = np.asarray(curve["damage_omega"])
    ax1.plot(t, eps_pct, color="#2563eb", linewidth=2.2, label="Total creep strain (%)")
    ax1.axvline(curve["summary"]["t_secondary_start_h"], color="#64748b", linestyle=":", label="Primary -> Secondary")
    ax1.axvline(curve["summary"]["t_tertiary_start_h"], color="#f59e0b", linestyle="--", label="Secondary -> Tertiary (omega>=0.05)")
    ax1.set_xlabel("Time (h)")
    ax1.set_ylabel("Creep Strain (%)", color="#2563eb")
    ax2 = ax1.twinx()
    ax2.plot(t, omega, color="#dc2626", linestyle="-.", linewidth=1.6, label="Damage omega")
    ax2.set_ylabel("Kachanov-Rabotnov Damage (omega)", color="#dc2626")
    ax1.set_title(
        f"Reduced-Order 3-Stage Creep Curve (Calibrated to ML Life = {curve['inputs']['target_life_h']:.1f} h)\n"
        "NOT FEA — calibrated to ML prediction; cannot independently validate ML"
    )
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "creep_curve_stages.png", dpi=180)
    plt.close(fig)

    # 2. 1D rotating blade profile (stress, T, emergent local life)
    secs = blade["sections"]
    z_pct = [100.0 * s["z_norm"] for s in secs]
    sig = [s["stress_MPa"] for s in secs]
    temp = [s["temperature_C"] for s in secs]
    life = [s["predicted_life_h"] for s in secs]
    zc = 100.0 * blade["summary"]["critical_z_norm"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    axes[0].plot(z_pct, sig, color="#0284c7", linewidth=2, label="Centrifugal stress (MPa)")
    axes[0].set_xlabel("Blade Span (% root to tip)")
    axes[0].set_ylabel("Centrifugal Stress (MPa)", color="#0284c7")
    ax0r = axes[0].twinx()
    ax0r.plot(z_pct, temp, color="#ea580c", linewidth=2, linestyle="--", label="Assumed metal T (C)")
    ax0r.set_ylabel("Metal Temperature (C)", color="#ea580c")
    axes[0].axvline(zc, color="#dc2626", linestyle=":", linewidth=1.4)
    axes[0].set_title("1D Blade Load & Assumed Temperature Profile")

    axes[1].semilogy(z_pct, life, color="#16a34a", linewidth=2.2)
    axes[1].axvline(zc, color="#dc2626", linestyle="--", label=f"Emergent failure @ {zc:.0f}% span ({blade['summary']['emergent_blade_life_h']:.1f} h)")
    axes[1].set_xlabel("Blade Span (% root to tip)")
    axes[1].set_ylabel("Predicted Section Rupture Life (h, log)")
    axes[1].set_title("Emergent Rupture Location (NOT FEA — 1D Rod Model)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "blade_1d_profile.png", dpi=180)
    plt.close(fig)

    # 3. Physics audit comparison (n & Q_app vs cited literature bands)
    models = list(phys_audit["models"].keys())
    n_meds = [phys_audit["models"][m]["n_stress_exponent"]["median"] for m in models]
    q_meds = [phys_audit["models"][m]["q_app_kj_mol"]["median"] for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    axes[0].axhspan(5.5, 16.0, color="#bbf7d0", alpha=0.55, label="Cited range [5.5, 16.0] (Kamaraj 03; Burger 20)")
    axes[0].bar(models, n_meds, color="#2563eb", width=0.5)
    axes[0].set_ylabel("Median Implied Stress Exponent n")
    axes[0].set_title("Physics Audit: Implied Stress Exponent n")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].legend(fontsize=8)

    axes[1].axhspan(460.0, 690.0, color="#bbf7d0", alpha=0.55, label="Cited range [460, 690] kJ/mol (Li 11; Burger 20; Kamaraj 03)")
    axes[1].bar(models, q_meds, color="#7c3aed", width=0.5)
    axes[1].set_ylabel("Median Implied Q_app (kJ/mol)")
    axes[1].set_title("Physics Audit: Apparent Activation Energy Q_app")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "physics_audit_n_Qapp.png", dpi=180)
    plt.close(fig)

    # 4. Ranked error budget bar chart
    items = budget["ranked_budget"]
    labels = [it["source"].split(" (")[0] for it in items][::-1]
    vals = [it["sigma_log10_life"] for it in items][::-1]
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    ax.barh(labels, vals, color="#0f766e")
    ax.set_xlabel("1-sigma Impact on log10(rupture life [h])")
    ax.set_title("MATRIQ Monte Carlo & Empirical Error Budget (Ranked)")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f} ({10**v:.2f}x)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.24)
    fig.tight_layout()
    fig.savefig(fig_dir / "error_budget_ranked.png", dpi=180)
    plt.close(fig)


def run_all_phase3(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    p0_hl = json.loads((project_root / "results" / "phase0" / "headline_summary.json").read_text(encoding="utf-8"))
    p1_uo = json.loads((project_root / "results" / "phase1" / "uncertainty_ood.json").read_text(encoding="utf-8"))

    # Pick a representative Gen-2 held-out demo alloy (median life among Re>0 & Ru==0 alloys)
    gen2 = df[(df["Re"] > 0) & (df["Re"] <= 4.0) & (df["Ru"] == 0)]
    med_life = float(gen2["life_h"].median())
    demo_row = gen2.iloc[(gen2["life_h"] - med_life).abs().argsort().iloc[0]]
    demo_alloy_id = int(demo_row["alloy_id"])

    # Train default xgb_fixed_all_rules strictly excluding demo_alloy_id (honest held-out prediction)
    train_df = df[df["alloy_id"] != demo_alloy_id]
    X_tr = train_df[CORE_FEATURES].to_numpy(dtype=float)
    y_tr = np.log10(train_df["life_h"].to_numpy(dtype=float))
    X_demo = demo_row[CORE_FEATURES].to_numpy(dtype=float).reshape(1, -1)

    pack = load_rule_pack(project_root / "rules" / "nickel_creep.yaml")
    all_constr = to_monotone_constraints(pack, CORE_FEATURES)
    model = fit_xgb_with_params(
        X_tr, y_tr, {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 200, "min_child_weight": 3},
        monotone_constraints=all_constr, seed=42,
    )
    pred_life_h = float(10.0 ** model.predict(X_demo)[0])

    # OOD status for demo row
    scaler = StandardScaler().fit(X_tr)
    ood_thresh = _train_ood_threshold(scaler.transform(X_tr), train_df["alloy_id"].to_numpy(), k=3, pct=95.0)
    ood_dist = float(_compute_alloy_knn_distance(scaler.transform(X_tr), train_df["alloy_id"].to_numpy(), scaler.transform(X_demo), k=3)[0])
    is_ood = ood_dist > ood_thresh

    # 1. Creep curve calibrated to held-out prediction
    curve = simulate_creep_curve(
        life_h=pred_life_h,
        temperature_C=float(demo_row["temperature_C"]),
        stress_MPa=float(demo_row["stress_MPa"]),
    )
    (out_dir / "creep_curve_demo.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")

    # 2. 1D rotating blade simulation on held-out alloy composition
    alloy_comp = {c: float(demo_row[c]) for c in CORE_FEATURES if c not in ("temperature_C", "stress_MPa")}
    blade = simulate_blade_1d(alloy_row=alloy_comp, model=model)
    blade["demo_alloy"] = {
        "alloy_id": demo_alloy_id,
        "alloy_name": str(demo_row["alloy_name"]),
        "lab_test_T_C": float(demo_row["temperature_C"]),
        "lab_test_stress_MPa": float(demo_row["stress_MPa"]),
        "lab_true_life_h": float(demo_row["life_h"]),
        "held_out_predicted_life_h": pred_life_h,
    }
    (out_dir / "blade_1d_demo.json").write_text(json.dumps(blade, indent=2), encoding="utf-8")

    # 3. Finite-difference physics audit
    phys_audit = run_physics_audit(project_root)

    # 4. Monte Carlo & empirical error budget
    budget = run_error_budget(project_root)

    # 5. Draft test protocol for emergent critical blade condition
    hw_90 = p1_uo["conformal"]["xgb_fixed_all_rules"]["nominal_90pct"]["mean_half_width_log10"]
    repeat_sd = p0_hl["headline"]["scatter_floor"]["genuine_repeat_tests_same_ht"]["pooled_within_group_sd_log10"]
    proto = generate_test_protocol(
        alloy_name=str(demo_row["alloy_name"]),
        composition_wt=alloy_comp,
        critical_temp_C=blade["summary"]["critical_temperature_C"],
        critical_stress_MPa=blade["summary"]["critical_stress_MPa"],
        predicted_life_h=blade["summary"]["emergent_blade_life_h"],
        conformal_90_half_width_log10=hw_90,
        ood_flagged=is_ood,
        ood_distance=ood_dist,
        ood_threshold=ood_thresh,
        repeat_scatter_sd_log10=repeat_sd,
    )
    (out_dir / "sample_test_protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    (out_dir / "sample_test_protocol.md").write_text(render_protocol_markdown(proto), encoding="utf-8")

    # 6. Figures
    _make_figures(curve, blade, phys_audit, budget, out_dir / "figures")
    print(
        f"[phase3] Demo alloy={demo_row['alloy_name']} (id={demo_alloy_id}) | "
        f"Curve sim={curve['summary']['simulated_rupture_time_h']:.2f}h (target={pred_life_h:.2f}h) | "
        f"Blade crit @ {100*blade['summary']['critical_z_norm']:.0f}% span "
        f"({blade['summary']['critical_temperature_C']:.1f} C, {blade['summary']['critical_stress_MPa']:.1f} MPa, "
        f"life={blade['summary']['emergent_blade_life_h']:.1f} h)"
    )
    return {"curve": curve, "blade": blade, "physics_audit": phys_audit, "error_budget": budget, "protocol": proto}


if __name__ == "__main__":
    run_all_phase3()
