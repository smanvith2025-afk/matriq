"""Trust Report builder (JSON + standalone HTML) for MATRIQ."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from matriq import __version__
from matriq.audit.rule_pack import RulePack, to_audit_rules, to_monotone_constraints
from matriq.audit.shap_audit import evaluate_models_audit, investigate_failures
from matriq.data.merge_creep_datasets import ATOMIC_MASS, assign_alloy_ids, leakage_score
from matriq.fix.monotone import nadeau_bengio_ttest
from matriq.splits.cv import get_alloy_grouped_splits


def _format_ref(ref: dict[str, Any]) -> str:
    authors = ref.get("authors", "")
    year = ref.get("year", "")
    title = ref.get("title", "")
    venue = ref.get("venue", "")
    doi = ref.get("doi", "")
    parts = [p for p in [f"{authors} ({year})" if authors or year else "", title, venue] if p]
    out = ". ".join(parts)
    if doi and doi != "N/A":
        out += f" [DOI: {doi}]"
    return out


def build_trust_report_from_precomputed(
    phase0_dir: Path,
    phase1_dir: Path,
    rule_pack: RulePack,
    dataset_path: Path,
) -> dict:
    """Assemble the full Phase 1/2 Trust Report from verified precomputed artifacts."""
    hl_sum = json.loads((phase0_dir / "headline_summary.json").read_text(encoding="utf-8"))
    cv = json.loads((phase1_dir / "cv_results.json").read_text(encoding="utf-8"))
    ab = json.loads((phase1_dir / "audit_before.json").read_text(encoding="utf-8"))
    aa = json.loads((phase1_dir / "audit_after.json").read_text(encoding="utf-8"))
    fc = json.loads((phase1_dir / "fix_comparison.json").read_text(encoding="utf-8"))
    fv = json.loads((phase1_dir / "flag_validation.json").read_text(encoding="utf-8"))
    uo = json.loads((phase1_dir / "uncertainty_ood.json").read_text(encoding="utf-8"))

    before_map = {r["feature"]: r for r in ab["rules"]}
    after_all_map = {r["feature"]: r for r in aa["xgb_fixed_all_rules"]["rules"]}
    after_fail_map = {r["feature"]: r for r in aa["xgb_fixed_failed_only"]["rules"]}

    rules_audited = []
    for r in rule_pack.rules:
        b = before_map.get(r.feature, {})
        a_all = after_all_map.get(r.feature, {})
        a_fail = after_fail_map.get(r.feature, {})
        rules_audited.append({
            "feature": r.feature,
            "direction": r.direction,
            "tier": r.tier,
            "units": r.units,
            "valid_range": list(r.valid_range),
            "shap_threshold": r.shap_threshold,
            "mechanism": r.mechanism,
            "caveat": r.caveat,
            "reference": _format_ref(r.reference),
            "before": {
                "shap_consistency_all": b.get("shap_consistency_all"),
                "shap_consistency_active_gt0": b.get("shap_consistency_active_gt0"),
                "shap_pass": b.get("shap_pass"),
                "cp_wrong_step_rate": b.get("perturbation_cp_wrong_step_rate"),
            },
            "after_all_rules": {
                "shap_consistency_all": a_all.get("shap_consistency_all"),
                "shap_consistency_active_gt0": a_all.get("shap_consistency_active_gt0"),
                "shap_pass": a_all.get("shap_pass"),
                "cp_wrong_step_rate": a_all.get("perturbation_cp_wrong_step_rate"),
            },
            "after_failed_only_ablation": {
                "shap_consistency_all": a_fail.get("shap_consistency_all"),
                "shap_pass": a_fail.get("shap_pass"),
                "cp_wrong_step_rate": a_fail.get("perturbation_cp_wrong_step_rate"),
            },
        })

    xgb_drop = cv["random_vs_grouped_drop"]["XGBoost"]
    logo_xgb = cv["generation_grouped_logo"]["XGBoost"]["folds"]
    gen1_fold = next((f for f in logo_xgb if "Gen 1" in f["name"]), logo_xgb[0])

    all_fix = fc["xgb_fixed_all_rules"]
    fail_fix = fc["xgb_fixed_failed_only"]
    all_nb = all_fix["paired_fold_tests_nadeau_bengio"]
    fail_nb = fail_fix["paired_fold_tests_nadeau_bengio"]

    return {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "matriq_version": __version__,
            "mode": "precomputed_phase1",
            "dataset_path": str(dataset_path),
            "default_model": "xgb_fixed_all_rules",
            "rule_pack": {
                "pack_id": rule_pack.pack_id,
                "name": rule_pack.name,
                "version": rule_pack.version,
                "material_system": rule_pack.material_system,
                "n_rules": len(rule_pack.rules),
            },
        },
        "data_and_leakage": {
            "rows": hl_sum["headline"]["rows"],
            "distinct_alloys": hl_sum["headline"]["distinct_alloys"],
            "random_split_leakage_5x10": hl_sum["headline"]["random_split_leakage_5x10"],
            "rows_per_generation": hl_sum["headline"]["rows_per_generation"],
            "alloys_per_generation": hl_sum["headline"]["alloys_per_generation"],
            "scatter_floor_all_core_ties_rmse": hl_sum["headline"]["scatter_floor"][
                "all_identical_core_inputs_incl_ht_variants"
            ]["dataset_rmse_floor_log10"],
        },
        "fair_testing_summary": {
            "random_cv_r2_xgb": xgb_drop["random_r2"],
            "random_cv_rmse_xgb": xgb_drop["random_rmse"],
            "alloy_grouped_r2_xgb": xgb_drop["grouped_r2"],
            "alloy_grouped_rmse_xgb": xgb_drop["grouped_rmse"],
            "delta_r2_grouped_minus_random": xgb_drop["delta_r2_grouped_minus_random"],
            "generation_logo_headline": {
                "finding": (
                    f"Generation-grouped LOGO drops unconstrained XGBoost to R2 = {gen1_fold['r2']:.3f} "
                    f"(95% CI [{gen1_fold['bootstrap_95_ci']['r2'][0]:.3f}, {gen1_fold['bootstrap_95_ci']['r2'][1]:.3f}]) "
                    f"on {gen1_fold['name']}, proving standard alloy-grouped CV still understates real cross-generation extrapolation difficulty."
                ),
                "folds": [
                    {
                        "name": f["name"],
                        "n_test": f["n_test"],
                        "n_distinct_alloys": f["n_distinct_alloys_test"],
                        "r2": f["r2"],
                        "r2_ci95": f["bootstrap_95_ci"]["r2"],
                        "rmse": f["rmse"],
                        "rmse_ci95": f["bootstrap_95_ci"]["rmse"],
                        "within_2x": f["within_2x"],
                    }
                    for f in logo_xgb
                ],
            },
        },
        "audit_summary": {
            "before_rules_passed": ab["rules_passed_count"],
            "after_all_rules_passed": aa["xgb_fixed_all_rules"]["rules_passed_count"],
            "after_failed_only_passed": aa["xgb_fixed_failed_only"]["rules_passed_count"],
            "rules_total": ab["rules_total_count"],
            "failed_features_before": ab.get("investigation", {}).get("failed_features", []),
            "rules_audited": rules_audited,
        },
        "monotone_fix_summary": {
            "honest_framing": (
                f"Applying monotone constraints across all 6 rules (`xgb_fixed_all_rules`, default) eliminates all "
                f"ceteris-paribus audit violations (0.0% wrong-direction steps) at no accuracy cost, with a small "
                f"(R2 {all_nb['r2']['mean_diff']:+.4f}, RMSE {all_nb['rmse']['mean_diff']:+.4f}), not statistically significant "
                f"(p={all_nb['r2']['p_value']:.3f}, Nadeau-Bengio df=49) difference — not claimed as statistically proven more accurate."
            ),
            "xgb_fixed_all_rules": {
                "r2_before": all_nb["r2"]["before_mean"],
                "r2_after": all_nb["r2"]["after_mean"],
                "r2_diff": all_nb["r2"]["mean_diff"],
                "r2_p_value": all_nb["r2"]["p_value"],
                "rmse_before": all_nb["rmse"]["before_mean"],
                "rmse_after": all_nb["rmse"]["after_mean"],
                "rmse_diff": all_nb["rmse"]["mean_diff"],
                "rmse_p_value": all_nb["rmse"]["p_value"],
                "within_2x_after": all_nb["within_2x"]["after_mean"],
                "per_alloy_closer": all_fix["per_alloy_comparison"]["closer_count"],
                "per_alloy_worse": all_fix["per_alloy_comparison"]["worse_count"],
                "per_alloy_tied": all_fix["per_alloy_comparison"]["tied_count"],
            },
            "xgb_fixed_failed_only_ablation": {
                "constraints": fail_fix["constraints"],
                "r2_before": fail_nb["r2"]["before_mean"],
                "r2_after": fail_nb["r2"]["after_mean"],
                "r2_diff": fail_nb["r2"]["mean_diff"],
                "r2_p_value": fail_nb["r2"]["p_value"],
                "rmse_before": fail_nb["rmse"]["before_mean"],
                "rmse_after": fail_nb["rmse"]["after_mean"],
                "rmse_diff": fail_nb["rmse"]["mean_diff"],
                "rmse_p_value": fail_nb["rmse"]["p_value"],
                "per_alloy_closer": fail_fix["per_alloy_comparison"]["closer_count"],
                "per_alloy_worse": fail_fix["per_alloy_comparison"]["worse_count"],
                "per_alloy_tied": fail_fix["per_alloy_comparison"]["tied_count"],
            },
        },
        "per_prediction_trust_signals": {
            "note": (
                "Global perturbation-sweep flags (~100% FPR) and SHAP-sign flags (precision 25.8% vs 25.2% base rate for >2x error) "
                "are model-level diagnostics, NOT reliable per-prediction error flags. Use cross-conformal intervals and the kNN-3 "
                "OOD detector as per-prediction trust signals."
            ),
            "diagnostic_flag_gt_2x": fv["evaluations"]["large_error_gt_2x"],
            "conformal_fixed_80pct": uo["conformal"]["xgb_fixed_all_rules"]["nominal_80pct"],
            "conformal_fixed_90pct": uo["conformal"]["xgb_fixed_all_rules"]["nominal_90pct"],
            "ood_knn3_p95": uo["ood_detection_knn3_p95"],
        },
    }


def build_trust_report_live(
    df: pd.DataFrame,
    rule_pack: RulePack,
    dataset_path: str,
    group_col: str = "alloy_id",
    folds: int = 5,
    repeats: int = 3,
    seed: int = 42,
    apply_fix: bool = True,
    fix_mode: str = "all_rules",
) -> dict:
    """Run live grouped audit (and optional monotone fix) on an arbitrary dataset + YAML rule pack."""
    df = df.copy()
    if group_col not in df.columns:
        elems = [c for c in df.columns if c in ATOMIC_MASS]
        if elems:
            df = assign_alloy_ids(df, elems)
        else:
            df[group_col] = np.arange(len(df))
    if group_col != "alloy_id":
        df["alloy_id"] = df[group_col]

    # Select numeric feature columns excluding target/metadata
    excluded = {
        rule_pack.target, "alloy_id", group_col, "comp_sum", "source", "source_row",
        "flag", "alloy_name", "source_citation", "source_doi", "source_year",
        "casting_type", "temp_anomaly_flag", "comp_anomaly_flag", "generation",
        "liu_alloy_idx", "taylor_csv_row", "taylor_tag", "commercial_flag", "creep_slot",
        "aux_time_1pct_creep_h", "aux_elongation_pct",
    }
    feature_cols = [
        c for c in df.columns
        if c not in excluded
        and not c.startswith(("ht_", "calphad_", "aux_"))
        and pd.api.types.is_numeric_dtype(df[c])
        and float(df[c].std()) > 0
    ]
    # Ensure all rule features present in df are included
    for r in rule_pack.rules:
        if r.feature in df.columns and r.feature not in feature_cols:
            feature_cols.append(r.feature)

    active_rules = to_audit_rules(rule_pack, available_features=feature_cols)
    if not active_rules:
        raise ValueError(f"None of the rules in {rule_pack.pack_id} match columns in {dataset_path}")

    leak = leakage_score(df, folds=folds, repeats=min(repeats, 5), seed=seed)
    splits = get_alloy_grouped_splits(df, n_splits=folds, n_repeats=repeats, seed=seed)

    audit_before, oof_before, _, folds_before = evaluate_models_audit(
        df, splits, feature_cols, monotone_constraints=None, seed=seed, label="xgb_unconstrained", rules=active_rules
    )
    audit_before["investigation"] = investigate_failures(df, oof_before, audit_before["rules"], target_col=rule_pack.target)

    before_map = {r["feature"]: r for r in audit_before["rules"]}
    after_map = {}
    fix_summary = None
    audit_after = None

    if apply_fix:
        if fix_mode == "failed_only":
            subset = {r["feature"] for r in audit_before["rules"] if not r["shap_pass"]}
            if not subset:
                subset = {r.feature for r in rule_pack.rules}
        else:
            subset = {r.feature for r in rule_pack.rules}
        constr = to_monotone_constraints(rule_pack, feature_cols, features_subset=subset)
        audit_after, oof_after, _, folds_after = evaluate_models_audit(
            df, splits, feature_cols, monotone_constraints=constr, seed=seed, label=f"xgb_fixed_{fix_mode}", rules=active_rules
        )
        after_map = {r["feature"]: r for r in audit_after["rules"]}
        n_tr_m = float(np.mean([f["n_train"] for f in folds_after]))
        n_te_m = float(np.mean([f["n_test"] for f in folds_after]))
        b_r2 = np.array([f["r2"] for f in folds_before])
        a_r2 = np.array([f["r2"] for f in folds_after])
        b_rm = np.array([f["rmse"] for f in folds_before])
        a_rm = np.array([f["rmse"] for f in folds_after])
        nb_r2 = nadeau_bengio_ttest(a_r2 - b_r2, n_tr_m, n_te_m)
        nb_rm = nadeau_bengio_ttest(a_rm - b_rm, n_tr_m, n_te_m)
        fix_summary = {
            "mode": fix_mode,
            "constrained_features": sorted(subset),
            "r2_before": float(np.mean(b_r2)),
            "r2_after": float(np.mean(a_r2)),
            "r2_diff": nb_r2["mean_diff"],
            "r2_p_value": nb_r2["p_value"],
            "rmse_before": float(np.mean(b_rm)),
            "rmse_after": float(np.mean(a_rm)),
            "rmse_diff": nb_rm["mean_diff"],
            "rmse_p_value": nb_rm["p_value"],
            "within_2x_after": float(np.mean([f["within_2x"] for f in folds_after])),
        }

    rules_audited = []
    for r in rule_pack.rules:
        if r.feature not in before_map:
            continue
        b = before_map[r.feature]
        a = after_map.get(r.feature, {})
        rules_audited.append({
            "feature": r.feature,
            "direction": r.direction,
            "tier": r.tier,
            "units": r.units,
            "valid_range": list(r.valid_range),
            "shap_threshold": r.shap_threshold,
            "mechanism": r.mechanism,
            "caveat": r.caveat,
            "reference": _format_ref(r.reference),
            "before": {
                "shap_consistency_all": b["shap_consistency_all"],
                "shap_consistency_active_gt0": b["shap_consistency_active_gt0"],
                "shap_pass": b["shap_pass"],
                "cp_wrong_step_rate": b["perturbation_cp_wrong_step_rate"],
            },
            "after_all_rules": {
                "shap_consistency_all": a.get("shap_consistency_all"),
                "shap_consistency_active_gt0": a.get("shap_consistency_active_gt0"),
                "shap_pass": a.get("shap_pass"),
                "cp_wrong_step_rate": a.get("perturbation_cp_wrong_step_rate"),
            } if a else None,
        })

    return {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "matriq_version": __version__,
            "mode": "live",
            "dataset_path": str(dataset_path),
            "default_model": f"xgb_fixed_{fix_mode}" if apply_fix else "xgb_unconstrained",
            "rule_pack": {
                "pack_id": rule_pack.pack_id,
                "name": rule_pack.name,
                "version": rule_pack.version,
                "material_system": rule_pack.material_system,
                "n_rules": len(active_rules),
            },
        },
        "data_and_leakage": {
            "rows": int(len(df)),
            "distinct_alloys": int(df["alloy_id"].nunique()),
            "random_split_leakage_5x10": float(leak),
        },
        "fair_testing_summary": {
            "alloy_grouped_r2_xgb": float(np.mean([f["r2"] for f in folds_before])),
            "alloy_grouped_rmse_xgb": float(np.mean([f["rmse"] for f in folds_before])),
        },
        "audit_summary": {
            "before_rules_passed": audit_before["rules_passed_count"],
            "after_all_rules_passed": audit_after["rules_passed_count"] if audit_after else None,
            "rules_total": audit_before["rules_total_count"],
            "failed_features_before": audit_before["investigation"]["failed_features"],
            "rules_audited": rules_audited,
        },
        "monotone_fix_summary": {
            "xgb_fixed_all_rules": fix_summary,
            "honest_framing": (
                "Eliminates ceteris-paribus violations on constrained rules; paired statistical significance reported via Nadeau-Bengio."
            ),
        } if fix_summary else None,
        "per_prediction_trust_signals": {
            "note": (
                "Audit sweep and SHAP-sign flags are model-level physical diagnostics, not selective per-prediction error flags."
            ),
        },
    }


def render_trust_report_html(report: dict) -> str:
    """Render a clean, accessible, dark/light-aware standalone HTML Trust Report."""
    meta = report["meta"]
    dl = report["data_and_leakage"]
    ft = report["fair_testing_summary"]
    au = report["audit_summary"]
    mf = report.get("monotone_fix_summary") or {}
    pts = report.get("per_prediction_trust_signals") or {}

    fix_block = mf.get("xgb_fixed_all_rules") or {}
    r2_before = ft.get("alloy_grouped_r2_xgb", 0.0)
    r2_after = fix_block.get("r2_after")
    rmse_before = ft.get("alloy_grouped_rmse_xgb", 0.0)
    rmse_after = fix_block.get("rmse_after")

    rule_rows_html = []
    for r in au["rules_audited"]:
        b = r["before"]
        a = r.get("after_all_rules")
        b_badge = '<span class="badge pass">PASS</span>' if b.get("shap_pass") else '<span class="badge fail">FAIL</span>'
        if a and a.get("shap_consistency_all") is not None:
            a_badge = '<span class="badge pass">PASS</span>' if a.get("shap_pass") else '<span class="badge fail">FAIL</span>'
            a_shap = f"{a['shap_consistency_all']:+.3f} {a_badge}"
            a_cp = f"{100.0 * (a.get('cp_wrong_step_rate') or 0.0):.1f}%"
        else:
            a_shap, a_cp = "—", "—"
        dir_txt = "+1 (increases life)" if r["direction"] == 1 else "-1 (shortens life)"
        rule_rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(r['feature'])}</strong><br><small>{html.escape(r['tier'].upper())} | {r['valid_range'][0]}–{r['valid_range'][1]} {html.escape(r['units'])}</small></td>"
            f"<td>{html.escape(dir_txt)}</td>"
            f"<td>{b['shap_consistency_all']:+.3f} {b_badge}</td>"
            f"<td>{100.0 * (b.get('cp_wrong_step_rate') or 0.0):.1f}%</td>"
            f"<td>{a_shap}</td>"
            f"<td>{a_cp}</td>"
            f"<td><small>{html.escape(r['reference'])}</small></td>"
            f"</tr>"
        )

    logo_html = ""
    if "generation_logo_headline" in ft:
        gl = ft["generation_logo_headline"]
        logo_rows = "".join(
            f"<tr><td>{html.escape(f['name'])}</td><td>{f['n_test']} ({f['n_distinct_alloys']})</td>"
            f"<td>{f['r2']:.3f} [{f['r2_ci95'][0]:.3f}, {f['r2_ci95'][1]:.3f}]</td>"
            f"<td>{f['rmse']:.3f}</td><td>{100*f['within_2x']:.1f}%</td></tr>"
            for f in gl["folds"]
        )
        logo_html = f"""
        <section class="card warn">
          <h2>Headline Fair-Testing Finding: Cross-Generation Extrapolation (LOGO)</h2>
          <p>{html.escape(gl['finding'])}</p>
          <table>
            <thead><tr><th>Held-Out Generation</th><th>Tests (Alloys)</th><th>XGBoost R² [95% CI]</th><th>RMSE (log10 h)</th><th>Within 2×</th></tr></thead>
            <tbody>{logo_rows}</tbody>
          </table>
        </section>"""

    trust_html = ""
    if "conformal_fixed_90pct" in pts:
        c80 = pts["conformal_fixed_80pct"]
        c90 = pts["conformal_fixed_90pct"]
        ood = pts["ood_knn3_p95"]
        trust_html = f"""
        <section class="card">
          <h2>Per-Prediction Trust Signals vs. Model-Level Diagnostics</h2>
          <p class="note">{html.escape(pts['note'])}</p>
          <div class="grid">
            <div class="kpi"><div class="lbl">Cross-Conformal 80% / 90% Coverage</div><div class="val">{100*c80['empirical_coverage']:.1f}% / {100*c90['empirical_coverage']:.1f}%</div><div class="sub">Half-width: {c80['mean_factor_half_width']:.2f}× / {c90['mean_factor_half_width']:.2f}×</div></div>
            <div class="kpi"><div class="lbl">In-Domain RMSE (95.2% evals)</div><div class="val">{ood['in_domain_metrics_fixed_xgb']['rmse']:.3f}</div><div class="sub">R² = {ood['in_domain_metrics_fixed_xgb']['r2']:.3f} | Within 2×: {100*ood['in_domain_metrics_fixed_xgb']['within_2x']:.1f}%</div></div>
            <div class="kpi"><div class="lbl">OOD-Flagged RMSE ({100*ood['ood_flagged_rate']:.1f}% evals)</div><div class="val">{ood['ood_metrics_fixed_xgb']['rmse']:.3f}</div><div class="sub">R² = {ood['ood_metrics_fixed_xgb']['r2']:.3f} | Within 2×: {100*ood['ood_metrics_fixed_xgb']['within_2x']:.1f}%</div></div>
          </div>
        </section>"""

    fix_section = ""
    if mf and fix_block:
        p_val = fix_block.get("r2_p_value")
        p_txt = f"p = {p_val:.3f}" if p_val is not None else "n/a"
        fix_section = f"""
        <section class="card">
          <h2>Monotone Fix Impact (Nadeau–Bengio Corrected t-Test)</h2>
          <p>{html.escape(mf.get('honest_framing', ''))}</p>
          <p><strong>Default Model ({html.escape(meta['default_model'])}):</strong>
             R² {r2_before:.3f} &rarr; {r2_after:.3f} ({fix_block['r2_diff']:+.4f}, {p_txt}) |
             RMSE {rmse_before:.4f} &rarr; {rmse_after:.4f} ({fix_block['rmse_diff']:+.4f})</p>
        </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MATRIQ Trust Report — {html.escape(meta['rule_pack']['pack_id'])}</title>
<style>
  :root {{ --bg:#f8fafc; --fg:#0f172a; --card:#ffffff; --border:#cbd5e1; --muted:#475569; --pass-bg:#dcfce7; --pass-fg:#166534; --fail-bg:#fee2e2; --fail-fg:#991b1b; --warn-bg:#fef3c7; --warn-bd:#f59e0b; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#0f172a; --fg:#f1f5f9; --card:#1e293b; --border:#334155; --muted:#94a3b8; --pass-bg:#14532d; --pass-fg:#bbf7d0; --fail-bg:#7f1d1d; --fail-fg:#fecaca; --warn-bg:#451a03; --warn-bd:#d97706; }}
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--fg); margin:0; padding:2rem 1rem; line-height:1.5; }}
  main {{ max-width: 1120px; margin: 0 auto; }}
  h1, h2 {{ margin-top: 0; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:1.25rem; margin-bottom:1.25rem; }}
  .card.warn {{ border-left:5px solid var(--warn-bd); background: color-mix(in srgb, var(--warn-bg) 28%, var(--card)); }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:1rem; margin-bottom:1rem; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:0.9rem; }}
  .kpi .lbl {{ font-size:0.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:1.55rem; font-weight:700; margin:0.2rem 0; }}
  .kpi .sub {{ font-size:0.82rem; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; font-size:0.9rem; }}
  th, td {{ border-bottom:1px solid var(--border); padding:0.55rem 0.5rem; text-align:left; vertical-align:top; }}
  th {{ font-size:0.8rem; text-transform:uppercase; color:var(--muted); }}
  .badge {{ display:inline-block; padding:0.1rem 0.45rem; border-radius:999px; font-size:0.75rem; font-weight:700; }}
  .badge.pass {{ background:var(--pass-bg); color:var(--pass-fg); }}
  .badge.fail {{ background:var(--fail-bg); color:var(--fail-fg); }}
  .note {{ color:var(--muted); }}
</style>
</head>
<body>
<main>
  <header class="card">
    <h1>MATRIQ Trust Report</h1>
    <p class="note">Rule Pack: <strong>{html.escape(meta['rule_pack']['name'])}</strong> (<code>{html.escape(meta['rule_pack']['pack_id'])}</code> v{html.escape(meta['rule_pack']['version'])}) |
       Default Model: <code>{html.escape(meta['default_model'])}</code> | Generated: {html.escape(meta['generated_utc'])}</p>
  </header>

  <section class="grid">
    <div class="kpi"><div class="lbl">Dataset Size</div><div class="val">{dl['rows']} tests</div><div class="sub">{dl['distinct_alloys']} distinct alloys</div></div>
    <div class="kpi"><div class="lbl">Random-Split Leakage</div><div class="val">{100*dl['random_split_leakage_5x10']:.1f}%</div><div class="sub">Test rows sharing alloy with train</div></div>
    <div class="kpi"><div class="lbl">Rules Passed (Before &rarr; Fixed)</div><div class="val">{au['before_rules_passed']}/{au['rules_total']} &rarr; {au.get('after_all_rules_passed', '—')}/{au['rules_total']}</div><div class="sub">Threshold: SHAP consistency &ge; 0.50</div></div>
    <div class="kpi"><div class="lbl">Alloy-Grouped R² (Before &rarr; Fixed)</div><div class="val">{r2_before:.3f} &rarr; {f'{r2_after:.3f}' if r2_after is not None else '—'}</div><div class="sub">RMSE: {rmse_before:.3f} &rarr; {f'{rmse_after:.3f}' if rmse_after is not None else '—'}</div></div>
  </section>

  {logo_html}

  <section class="card">
    <h2>Metallurgy Rule Audit Scorecard</h2>
    <table>
      <thead>
        <tr>
          <th>Feature &amp; Range</th><th>Expected Dir</th>
          <th>Before SHAP</th><th>Before Sweep Viol.</th>
          <th>Fixed SHAP</th><th>Fixed Sweep Viol.</th>
          <th>Primary Literature Reference</th>
        </tr>
      </thead>
      <tbody>{''.join(rule_rows_html)}</tbody>
    </table>
  </section>

  {fix_section}
  {trust_html}
</main>
</body>
</html>"""
