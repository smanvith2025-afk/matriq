"""Validate whether per-row metallurgy audit flags identify large prediction errors."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from matriq.audit.shap_audit import AUDITED_RULES


def _confusion_metrics(flagged: np.ndarray, large_err: np.ndarray) -> dict:
    tp = int(np.sum(flagged & large_err))
    fp = int(np.sum(flagged & ~large_err))
    fn = int(np.sum(~flagged & large_err))
    tn = int(np.sum(~flagged & ~large_err))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    base_rate = float(np.mean(large_err))
    return {
        "n_total": int(len(flagged)),
        "n_flagged": int(np.sum(flagged)),
        "flag_rate": float(np.mean(flagged)),
        "n_large_error": int(np.sum(large_err)),
        "base_error_rate": base_rate,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "false_alarm_rate_fpr": fpr,
        "lift_over_base_rate": float(prec / base_rate) if base_rate > 0 else 0.0,
    }


def run_flag_validation(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    proc_dir = project_root / "data" / "processed"
    out_dir = project_root / "results" / "phase1"

    df = pd.read_csv(proc_dir / "headline_creep.csv")
    oof = pd.read_csv(out_dir / "oof_shap_before.csv")
    abs_err = np.abs(oof["y_pred_mean_log10"].to_numpy() - oof["y_true_log10"].to_numpy())

    # 1. Perturbation-based flags across repeats (row violated rule in >= 50% of repeats)
    hard_feats = [r["feature"] for r in AUDITED_RULES if r["tier"] == "hard"]
    soft_feats = [r["feature"] for r in AUDITED_RULES if r["tier"] == "soft"]

    flag_pert_any = (oof[[f"cp_viol_frac_{r['feature']}" for r in AUDITED_RULES]].max(axis=1) >= 0.5).to_numpy()
    flag_pert_hard = (oof[[f"cp_viol_frac_{f}" for f in hard_feats]].max(axis=1) >= 0.5).to_numpy()
    flag_pert_soft = (oof[[f"cp_viol_frac_{f}" for f in soft_feats]].max(axis=1) >= 0.5).to_numpy()

    # 2. SHAP sign-opposition flag: active/extreme feature attributed opposite to expected metallurgy sign
    shap_opp = np.zeros(len(df), dtype=bool)
    for r in AUDITED_RULES:
        f = r["feature"]
        d_exp = r["direction"]
        x_f = df[f].to_numpy(dtype=float)
        med_f = float(np.median(x_f))
        s_f = oof[f"shap_{f}"].to_numpy(dtype=float)
        # Opposite contribution relative to median (> 0.02 log10h magnitude)
        shap_opp |= ((x_f - med_f) * d_exp * s_f) < -0.02

    flag_combined = flag_pert_any | shap_opp

    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "gt_2x_error_log10": float(np.log10(2.0)),
            "gt_3x_error_log10": float(np.log10(3.0)),
        },
        "evaluations": {},
    }
    flag_defs = {
        "perturbation_any_rule": flag_pert_any,
        "perturbation_hard_rules_T_stress": flag_pert_hard,
        "perturbation_soft_element_rules": flag_pert_soft,
        "shap_sign_opposition": shap_opp,
        "combined_perturbation_or_shap": flag_combined,
    }
    for err_name, err_mask in [
        ("large_error_gt_2x", abs_err > np.log10(2.0)),
        ("large_error_gt_3x", abs_err > np.log10(3.0)),
    ]:
        results["evaluations"][err_name] = {
            fname: _confusion_metrics(fmask, err_mask) for fname, fmask in flag_defs.items()
        }

    (out_dir / "flag_validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[flag-validation] Large error (>2x) summary:")
    for fname, m in results["evaluations"]["large_error_gt_2x"].items():
        print(
            f"  {fname:34s}: flagged={m['n_flagged']:3d}/{m['n_total']} | "
            f"prec={m['precision']:.1%} (base={m['base_error_rate']:.1%}), "
            f"rec={m['recall']:.1%}, FPR={m['false_alarm_rate_fpr']:.1%}"
        )
    return results


if __name__ == "__main__":
    run_flag_validation()
