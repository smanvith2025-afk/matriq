"""Independent external validation on BAM CMSX-6 creep reference dataset (PMC12856624).

NEVER used in training, tuning, or conformal calibration. Evaluates all 12 tests
(9 ruptured at 170-230 MPa + 3 right-censored interrupted >1000 h at 140 MPa)
strictly with zero retraining and reports all metrics honestly.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from matriq.api.inference import DEFAULT_XGB_PARAMS
from matriq.audit.rule_pack import load_rule_pack, to_monotone_constraints
from matriq.models.baselines import CORE_ELEMENTS_ACTIVE, CORE_FEATURES, LarsonMillerRegressor, compute_metrics, fit_xgb_with_params
from matriq.uncertainty.conformal import _compute_alloy_knn_distance, _train_ood_threshold

PMC_XML_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=12856624&retmode=xml"
ARTICLE_DOI = "10.1016/j.dib.2025.112436"
ZENODO_DOI = "10.5281/zenodo.13937986"


def _file_hashes(path: Path) -> tuple[str, str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), hashlib.md5(data).hexdigest(), len(data)


def acquire_pmc12856624_xml(project_root: Path) -> tuple[Path, dict[str, Any]]:
    """Fetch PMC12856624 full-text XML if not cached locally and register in MANIFEST.json."""
    raw_dir = project_root / "data" / "raw" / "cmsx6_bam"
    raw_dir.mkdir(parents=True, exist_ok=True)
    xml_path = raw_dir / "pmc12856624.xml"

    if not xml_path.exists():
        req = urllib.request.Request(PMC_XML_URL, headers={"User-Agent": "MATRIQ-Research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_bytes = resp.read()
        xml_path.write_bytes(xml_bytes)

    sha256, md5, size_bytes = _file_hashes(xml_path)
    meta_entry = {
        "dataset": "BAM CMSX-6 Creep Reference Data (PMC12856624)",
        "doi": ARTICLE_DOI,
        "zenodo_doi": ZENODO_DOI,
        "local_path": "cmsx6_bam/pmc12856624.xml",
        "source_url": PMC_XML_URL,
        "licence": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "md5": md5,
    }

    manifest_path = project_root / "data" / "raw" / "MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = [f for f in manifest.get("files", []) if f.get("local_path") != meta_entry["local_path"]]
        files.append(meta_entry)
        manifest["files"] = files
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return xml_path, meta_entry


def parse_cmsx6_xml(xml_path: Path) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float]]:
    """Parse exact bibliographic metadata, Table 3 tests (12 rows), and Table 4 chemistry from PMC12856624 XML."""
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    meta = root.find(".//front/article-meta")

    title = " ".join("".join(meta.find(".//article-title").itertext()).split()) if meta is not None else "CMSX-6"
    journal_el = root.find(".//front/journal-meta//journal-title")
    journal = " ".join("".join(journal_el.itertext()).split()) if journal_el is not None else "Data in Brief"
    authors = []
    if meta is not None:
        for c in meta.findall("./contrib-group/contrib[@contrib-type='author']"):
            sn = "".join(c.find(".//surname").itertext()).strip() if c.find(".//surname") is not None else ""
            gn = "".join(c.find(".//given-names").itertext()).strip() if c.find(".//given-names") is not None else ""
            if sn:
                authors.append({"surname": sn, "given_names": gn})

    pub_year_el = meta.find(".//pub-date[@pub-type='epub']/year") if meta is not None else None
    if pub_year_el is None and meta is not None:
        pub_year_el = meta.find(".//pub-date/year")
    pub_year = int(pub_year_el.text.strip()) if pub_year_el is not None and pub_year_el.text else 2026

    # Parse Table 4 (actual CMSX-6 chemistry) and Table 3 (12 creep tests at 980 C)
    comp: dict[str, float] = {el: 0.0 for el in CORE_ELEMENTS_ACTIVE}
    test_rows: list[dict[str, Any]] = []

    for tw in root.findall(".//table-wrap"):
        cap = " ".join("".join(tw.find("caption").itertext()).split()).lower() if tw.find("caption") is not None else ""
        if "actual chemical composition" in cap:
            rows = tw.findall(".//tr")
            if len(rows) >= 2:
                headers = [" ".join("".join(c.itertext()).split()) for c in list(rows[0])]
                vals = [" ".join("".join(c.itertext()).split()) for c in list(rows[1])]
                for h, v in zip(headers, vals):
                    if h in comp:
                        vl = v.lower().strip()
                        if "balance" in vl or "<" in vl:
                            comp[h] = 0.0
                        elif "ppm" in vl:
                            num = float(vl.replace("ppm", "").strip())
                            comp[h] = num / 10000.0
                        else:
                            comp[h] = float(v)
        elif "creep rupture times" in cap:
            for tr in tw.findall(".//tbody/tr"):
                cells = [" ".join("".join(c.itertext()).split()) for c in list(tr)]
                if len(cells) < 3 or not cells[0].replace(".", "", 1).isdigit():
                    continue
                stress_mpa = float(cells[0])
                alpha_deg = float(cells[1])
                tu_raw = cells[2].strip()
                is_censored = tu_raw.upper() == "N/A"
                life_h = None if is_censored else float(tu_raw)
                elong_val = None
                for c in cells[3:]:
                    # Au column is integer ~26-28% when present
                    if c.replace(".", "", 1).isdigit() and float(c) >= 15.0:
                        elong_val = float(c)
                test_rows.append({
                    "alloy_name": "CMSX-6 (BAM Reference)",
                    "orientation": "[001]",
                    "alpha_deg": alpha_deg,
                    "temperature_C": 980.0,
                    "stress_MPa": stress_mpa,
                    "life_h": life_h,
                    "is_right_censored": is_censored,
                    "censoring_min_h": 1000.0 if is_censored else None,
                    "elongation_pct": elong_val,
                })

    # Rebalance Ni so composition sums cleanly to 100 wt%
    other_sum = sum(v for k, v in comp.items() if k != "Ni")
    comp["Ni"] = round(100.0 - other_sum, 4)

    for row in test_rows:
        for el in CORE_ELEMENTS_ACTIVE:
            row[el] = float(comp[el])

    df_cmsx6 = pd.DataFrame(test_rows)
    bib = {
        "title": title,
        "journal": journal,
        "year": pub_year,
        "doi": ARTICLE_DOI,
        "zenodo_doi": ZENODO_DOI,
        "pmcid": "PMC12856624",
        "authors": authors,
        "standard": "DIN EN ISO 204:2019-04 (ISO 17025 accredited BAM laboratory)",
    }
    return bib, df_cmsx6, comp


def verify_zero_training_overlap(project_root: Path, comp: dict[str, float]) -> dict[str, Any]:
    """Confirm CMSX-6 has zero overlap with both headline_creep.csv and merged_creep.csv."""
    q_vec = np.array([comp.get(el, 0.0) for el in CORE_ELEMENTS_ACTIVE], dtype=float)
    checks = {}
    for fname in ("headline_creep.csv", "merged_creep.csv"):
        df = pd.read_csv(project_root / "data" / "processed" / fname)
        name_hits = int(df["alloy_name"].astype(str).str.contains("CMSX-6|CMSX6", case=False, na=False).sum())
        X_el = df[CORE_ELEMENTS_ACTIVE].to_numpy(dtype=float)
        l_inf = np.max(np.abs(X_el - q_vec[None, :]), axis=1)
        min_idx = int(np.argmin(l_inf))
        within_tol = int((l_inf <= 0.15).sum())
        checks[fname] = {
            "rows_checked": int(len(df)),
            "name_hits_cmsx6": name_hits,
            "within_0p15_wt_tolerance_count": within_tol,
            "min_max_element_diff_wt_pct": float(l_inf[min_idx]),
            "closest_alloy_name": str(df.iloc[min_idx]["alloy_name"]),
            "closest_alloy_id": int(df.iloc[min_idx]["alloy_id"]),
            "zero_overlap_confirmed": bool(name_hits == 0 and within_tol == 0),
        }
    return checks


def run_cmsx6_validation(project_root: Path | None = None) -> dict[str, Any]:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]

    xml_path, manifest_entry = acquire_pmc12856624_xml(project_root)
    bib, df_cmsx6, comp = parse_cmsx6_xml(xml_path)

    proc_csv = project_root / "data" / "processed" / "cmsx6_external_validation.csv"
    df_cmsx6.to_csv(proc_csv, index=False)

    overlap_checks = verify_zero_training_overlap(project_root, comp)

    # Fit models strictly on headline_creep.csv (zero retraining on CMSX-6)
    df_train = pd.read_csv(project_root / "data" / "processed" / "headline_creep.csv")
    X_tr = df_train[CORE_FEATURES].to_numpy(dtype=float)
    y_tr = np.log10(df_train["life_h"].to_numpy(dtype=float))
    alloys_tr = df_train["alloy_id"].to_numpy()

    rule_pack = load_rule_pack(project_root / "rules" / "nickel_creep.yaml")
    monotone_constr = to_monotone_constraints(rule_pack, CORE_FEATURES)

    models = {
        "xgb_unconstrained": fit_xgb_with_params(X_tr, y_tr, DEFAULT_XGB_PARAMS, monotone_constraints=None, seed=42),
        "xgb_fixed_all_rules": fit_xgb_with_params(X_tr, y_tr, DEFAULT_XGB_PARAMS, monotone_constraints=monotone_constr, seed=42),
        "LarsonMiller_Comp": LarsonMillerRegressor(use_composition=True, feature_names=CORE_FEATURES).fit(X_tr, y_tr),
    }

    uncertainty = json.loads((project_root / "results" / "phase1" / "uncertainty_ood.json").read_text(encoding="utf-8"))
    hw80_fixed = float(uncertainty["conformal"]["xgb_fixed_all_rules"]["nominal_80pct"]["mean_half_width_log10"])
    hw90_fixed = float(uncertainty["conformal"]["xgb_fixed_all_rules"]["nominal_90pct"]["mean_half_width_log10"])
    hw80_unconst = float(uncertainty["conformal"]["xgb_unconstrained"]["nominal_80pct"]["mean_half_width_log10"])
    hw90_unconst = float(uncertainty["conformal"]["xgb_unconstrained"]["nominal_90pct"]["mean_half_width_log10"])

    # Exact standardized kNN-3 OOD distances against headline training alloys
    scaler = StandardScaler().fit(X_tr)
    X_tr_scaled = scaler.transform(X_tr)
    ood_thresh_p95 = _train_ood_threshold(X_tr_scaled, alloys_tr, k=3, pct=95.0)

    X_ext = df_cmsx6[CORE_FEATURES].to_numpy(dtype=float)
    X_ext_scaled = scaler.transform(X_ext)
    ood_dists = _compute_alloy_knn_distance(X_tr_scaled, alloys_tr, X_ext_scaled, k=3)
    df_cmsx6["knn3_distance"] = ood_dists
    df_cmsx6["is_ood"] = ood_dists > ood_thresh_p95

    rupt_mask = ~df_cmsx6["is_right_censored"].to_numpy(bool)
    cens_mask = df_cmsx6["is_right_censored"].to_numpy(bool)
    y_rupt = np.log10(df_cmsx6.loc[rupt_mask, "life_h"].to_numpy(float))

    # Empirical Norton stress exponent across 170-230 MPa (9 ruptured tests)
    sig_rupt = df_cmsx6.loc[rupt_mask, "stress_MPa"].to_numpy(float)
    emp_slope, _ = np.polyfit(np.log(sig_rupt), np.log(10.0 ** y_rupt), 1)
    empirical_n_170_230 = float(-emp_slope)

    model_results: dict[str, Any] = {}
    for m_name, model in models.items():
        preds_log10 = model.predict(X_ext)
        preds_h = 10.0 ** preds_log10
        df_cmsx6[f"pred_{m_name}_h"] = preds_h

        metrics_rupt = compute_metrics(y_rupt, preds_log10[rupt_mask])
        signed_err = preds_log10[rupt_mask] - y_rupt
        metrics_rupt["mean_signed_bias_log10"] = float(np.mean(signed_err))
        metrics_rupt["median_ratio_pred_over_true"] = float(np.median(10.0 ** signed_err))

        # Implied Norton slope across 170-230 MPa
        m_slope, _ = np.polyfit(np.log(sig_rupt), np.log(preds_h[rupt_mask]), 1)
        implied_n = float(-m_slope)

        # Conformal evaluation on 9 ruptured tests & 3 censored tests
        if m_name in ("xgb_fixed_all_rules", "xgb_unconstrained"):
            hw80 = hw80_fixed if m_name == "xgb_fixed_all_rules" else hw80_unconst
            hw90 = hw90_fixed if m_name == "xgb_fixed_all_rules" else hw90_unconst
        else:
            # LarsonMiller_Comp uses fixed-model calibrated conformal bands only for reference; note clearly
            hw80, hw90 = None, None

        conf_eval = None
        cens_eval = []
        if hw80 is not None and hw90 is not None:
            lo80, hi80 = preds_log10 - hw80, preds_log10 + hw80
            lo90, hi90 = preds_log10 - hw90, preds_log10 + hw90
            cov80 = (y_rupt >= lo80[rupt_mask]) & (y_rupt <= hi80[rupt_mask])
            cov90 = (y_rupt >= lo90[rupt_mask]) & (y_rupt <= hi90[rupt_mask])
            conf_eval = {
                "half_width_80_log10": hw80,
                "half_width_90_log10": hw90,
                "ruptured_80pct_covered": int(cov80.sum()),
                "ruptured_80pct_rate": float(cov80.mean()),
                "ruptured_90pct_covered": int(cov90.sum()),
                "ruptured_90pct_rate": float(cov90.mean()),
            }
            for idx_pos in np.where(cens_mask)[0]:
                cens_eval.append({
                    "stress_MPa": float(df_cmsx6.iloc[idx_pos]["stress_MPa"]),
                    "alpha_deg": float(df_cmsx6.iloc[idx_pos]["alpha_deg"]),
                    "censoring_min_h": 1000.0,
                    "pred_h": float(preds_h[idx_pos]),
                    "conformal_90_window_h": [float(10.0 ** lo90[idx_pos]), float(10.0 ** hi90[idx_pos])],
                    "satisfies_point_gt_1000h": bool(preds_h[idx_pos] > 1000.0),
                    "satisfies_90pct_hi_gt_1000h": bool((10.0 ** hi90[idx_pos]) > 1000.0),
                })
        else:
            for idx_pos in np.where(cens_mask)[0]:
                cens_eval.append({
                    "stress_MPa": float(df_cmsx6.iloc[idx_pos]["stress_MPa"]),
                    "alpha_deg": float(df_cmsx6.iloc[idx_pos]["alpha_deg"]),
                    "censoring_min_h": 1000.0,
                    "pred_h": float(preds_h[idx_pos]),
                    "satisfies_point_gt_1000h": bool(preds_h[idx_pos] > 1000.0),
                })

        by_stress = []
        for s_val in (140.0, 170.0, 200.0, 230.0):
            sm = df_cmsx6["stress_MPa"].to_numpy(float) == s_val
            true_vals = df_cmsx6.loc[sm, "life_h"].dropna().to_numpy(float)
            p_mean_h = float(np.mean(preds_h[sm]))
            entry = {
                "stress_MPa": float(s_val),
                "n_tests": int(sm.sum()),
                "is_right_censored": bool(s_val == 140.0),
                "true_mean_h": float(np.mean(true_vals)) if len(true_vals) else None,
                "true_range_h": [float(np.min(true_vals)), float(np.max(true_vals))] if len(true_vals) else None,
                "pred_h": p_mean_h,
                "ood_knn3_distance": float(np.mean(ood_dists[sm])),
                "is_ood": bool(np.all(ood_dists[sm] > ood_thresh_p95)),
            }
            if hw90 is not None:
                entry["conformal_90_window_h"] = [float(p_mean_h / (10.0 ** hw90)), float(p_mean_h * (10.0 ** hw90))]
            by_stress.append(entry)

        model_results[m_name] = {
            "n_ruptured_evaluated": int(rupt_mask.sum()),
            "n_right_censored_evaluated": int(cens_mask.sum()),
            "ruptured_metrics": metrics_rupt,
            "implied_n_170_230": implied_n,
            "conformal_coverage": conf_eval,
            "right_censored_140MPa": cens_eval[0] if cens_eval else None,
            "by_stress_level": by_stress,
        }

    # Trace W sensitivity check (< 0.1 wt% reported in Table 4 -> test W=0.05 vs W=0.0)
    w_idx = CORE_FEATURES.index("W")
    X_w05 = X_ext.copy()
    X_w05[:, w_idx] = 0.05
    w_shift_fixed = float(np.max(np.abs(models["xgb_fixed_all_rules"].predict(X_w05) - models["xgb_fixed_all_rules"].predict(X_ext))))

    # Save figure
    fig_dir = project_root / "results" / "phase5" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "cmsx6_external_validation.png"
    _plot_cmsx6_figure(df_cmsx6, models, hw90_fixed, ood_dists, ood_thresh_p95, fig_path)

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "bibliographic": bib,
        "manifest_entry": manifest_entry,
        "actual_composition_wt_pct": comp,
        "zero_training_overlap_checks": overlap_checks,
        "dataset_summary": {
            "total_tests": int(len(df_cmsx6)),
            "ruptured_tests": int(rupt_mask.sum()),
            "right_censored_tests": int(cens_mask.sum()),
            "temperature_C": 980.0,
            "stress_levels_MPa": [140.0, 170.0, 200.0, 230.0],
            "empirical_n_170_230": empirical_n_170_230,
        },
        "ood_status": {
            "threshold_p95": float(ood_thresh_p95),
            "per_stress_knn3": [
                {"stress_MPa": float(s), "knn3_distance": float(d), "is_ood": bool(d > ood_thresh_p95)}
                for s, d in zip(df_cmsx6["stress_MPa"], ood_dists)
            ],
            "any_ood_flagged": bool(np.any(ood_dists > ood_thresh_p95)),
            "all_ood_flagged": bool(np.all(ood_dists > ood_thresh_p95)),
            "mean_knn3_distance": float(np.mean(ood_dists)),
        },
        "trace_w_0p05_max_log10_shift_fixed": w_shift_fixed,
        "models": model_results,
    }

    p5_dir = project_root / "results" / "phase5"
    p5_dir.mkdir(parents=True, exist_ok=True)
    (p5_dir / "cmsx6_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _plot_cmsx6_figure(
    df_cmsx6: pd.DataFrame,
    models: dict[str, Any],
    hw90_fixed: float,
    ood_dists: np.ndarray,
    ood_thresh_p95: float,
    fig_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    # Smooth stress curve for model lines across 135-240 MPa using median alpha
    sig_grid = np.linspace(135.0, 240.0, 40)
    base_row = df_cmsx6.iloc[0]
    X_grid = np.zeros((len(sig_grid), len(CORE_FEATURES)), dtype=float)
    for j, f in enumerate(CORE_FEATURES):
        X_grid[:, j] = sig_grid if f == "stress_MPa" else float(base_row[f])

    p_fixed = 10.0 ** models["xgb_fixed_all_rules"].predict(X_grid)
    p_before = 10.0 ** models["xgb_unconstrained"].predict(X_grid)
    p_lm = 10.0 ** models["LarsonMiller_Comp"].predict(X_grid)

    ax.fill_between(
        sig_grid,
        p_fixed / (10.0 ** hw90_fixed),
        p_fixed * (10.0 ** hw90_fixed),
        color="#0284c7",
        alpha=0.14,
        label="MATRIQ Fixed 90% Conformal Band",
    )
    ax.plot(sig_grid, p_fixed, color="#0284c7", linewidth=2.4, label="MATRIQ Fixed XGB (monotone)")
    ax.plot(sig_grid, p_before, color="#f59e0b", linewidth=1.8, linestyle="--", label="XGBoost (unconstrained)")
    ax.plot(sig_grid, p_lm, color="#8b5cf6", linewidth=1.8, linestyle="-.", label="LarsonMiller_Comp")

    rupt = df_cmsx6[~df_cmsx6["is_right_censored"]]
    cens = df_cmsx6[df_cmsx6["is_right_censored"]]
    ax.scatter(rupt["stress_MPa"], rupt["life_h"], color="#16a34a", s=65, zorder=5, edgecolor="black", label="BAM CMSX-6 Ruptured (n=9)")
    ax.scatter(cens["stress_MPa"], [1000.0] * len(cens), marker="^", color="#dc2626", s=80, zorder=5, edgecolor="black", label="BAM 140 MPa Interrupted (>1000 h, n=3)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(130, 245)
    ax.set_ylim(20, 4000)
    ax.set_xlabel("Applied Stress (MPa, 980 °C, [001])")
    ax.set_ylabel("Creep Rupture Life (hours, log scale)")
    ax.set_title(
        f"Independent External Validation: BAM CMSX-6 (PMC12856624, Zero Retraining)\n"
        f"kNN-3 OOD Distance = {ood_dists.mean():.2f} (p95 threshold = {ood_thresh_p95:.2f})"
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    res = run_cmsx6_validation()
    print("[phase5-cmsx6] Zero overlap checks:")
    for k, v in res["zero_training_overlap_checks"].items():
        print(f"  {k}: name_hits={v['name_hits_cmsx6']}, min_elem_diff={v['min_max_element_diff_wt_pct']:.2f} wt% (closest={v['closest_alloy_name']}), confirmed={v['zero_overlap_confirmed']}")
    print(f"[phase5-cmsx6] Empirical n (170-230 MPa) = {res['dataset_summary']['empirical_n_170_230']:.2f} | OOD mean kNN-3 = {res['ood_status']['mean_knn3_distance']:.2f} (thresh={res['ood_status']['threshold_p95']:.2f}, all_ood={res['ood_status']['all_ood_flagged']})")
    for m_name, m_val in res["models"].items():
        rm = m_val["ruptured_metrics"]
        cc = m_val["conformal_coverage"]
        c_str = f" | cov80={cc['ruptured_80pct_covered']}/9 cov90={cc['ruptured_90pct_covered']}/9" if cc else ""
        c140 = m_val["right_censored_140MPa"]
        print(f"  {m_name:20s}: R2={rm['r2']:.3f} RMSE={rm['rmse']:.3f} MAE={rm['mae']:.3f} w2x={rm['within_2x']*100:.1f}% bias={rm['mean_signed_bias_log10']:+.3f} n_imp={m_val['implied_n_170_230']:.2f}{c_str} | 140MPa pred={c140['pred_h']:.1f}h (>1000={c140['satisfies_point_gt_1000h']})")
