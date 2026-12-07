import React from "react";
import type { TwinBundle } from "../types";

interface Props {
  bundle: TwinBundle;
}

export const ErrorBudgetView: React.FC<Props> = ({ bundle }) => {
  const { error_budget: budget, uncertainty_ood: uo, flag_validation: fv } = bundle;
  const maxSigma = Math.max(...budget.ranked_budget.map((b) => b.sigma_log10_life), 0.35);

  const confFixed80 = uo.conformal["xgb_fixed_all_rules"]["nominal_80pct"];
  const confFixed90 = uo.conformal["xgb_fixed_all_rules"]["nominal_90pct"];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <section className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">Ranked 1σ Error & Uncertainty Budget (log10 rupture life)</h3>
            <p className="panel-subtitle">
              Monte Carlo perturbations (N = {budget.n_mc}, seed {budget.seed}) + empirical Phase 0/1 variance components
            </p>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
          {budget.ranked_budget.map((item) => {
            const pct = (item.sigma_log10_life / maxSigma) * 100;
            const barColor =
              item.rank === 1 ? "var(--bad)" : item.rank <= 3 ? "var(--warn)" : "var(--accent)";
            return (
              <div
                key={item.rank}
                style={{
                  display: "grid",
                  gridTemplateColumns: "minmax(210px, 1.4fr) minmax(140px, 2fr) 150px",
                  alignItems: "center",
                  gap: "0.75rem",
                  fontSize: "0.8rem",
                }}
              >
                <div>
                  <strong>
                    #{item.rank} {item.source}
                  </strong>
                  <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>{item.assumption}</div>
                </div>
                <div className="bar-track" style={{ height: 14 }}>
                  <div className="bar-fill" style={{ width: `${pct}%`, background: barColor }} />
                </div>
                <div style={{ textAlign: "right", fontFamily: "monospace" }}>
                  <strong>σ = {item.sigma_log10_life.toFixed(4)}</strong> ({item.factor_1sigma.toFixed(2)}×)
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <div className="grid-equal">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">Cross-Conformal Coverage by Superalloy Generation</h3>
              <p className="panel-subtitle">
                Overall MATRIQ Fixed: 80% achieves {(confFixed80.empirical_coverage * 100).toFixed(1)}% (±
                {confFixed80.mean_factor_half_width.toFixed(2)}×); 90% achieves{" "}
                {(confFixed90.empirical_coverage * 100).toFixed(1)}% (±{confFixed90.mean_factor_half_width.toFixed(2)}×)
              </p>
            </div>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Generation</th>
                <th>N Evals</th>
                <th>80% Empirical Coverage</th>
                <th>90% Empirical Coverage</th>
                <th>OOD Rate (kNN-3 &gt; p95)</th>
              </tr>
            </thead>
            <tbody>
              {Object.keys(confFixed80.per_generation).map((gen) => {
                const c80 = confFixed80.per_generation[gen];
                const c90 = confFixed90.per_generation[gen];
                const oodRate = uo.ood_detection_knn3_p95.ood_rate_by_generation[gen] ?? 0;
                return (
                  <tr key={gen}>
                    <td><strong>{gen}</strong></td>
                    <td>{c80.n_evals}</td>
                    <td>{(c80.coverage * 100).toFixed(1)}%</td>
                    <td>{(c90.coverage * 100).toFixed(1)}%</td>
                    <td>{(oodRate * 100).toFixed(1)}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">Why Conformal + OOD Replaced Heuristic Audit Flags</h3>
              <p className="panel-subtitle">Phase 1 held-out validation of candidate error detectors (&gt;2× error base rate = {(fv.evaluations.large_error_gt_2x.shap_sign_opposition.base_error_rate * 100).toFixed(1)}%)</p>
            </div>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Signal Evaluated</th>
                <th>Precision (&gt;2× Err)</th>
                <th>False Positive Rate</th>
                <th>Lift Over Base Rate</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Global Ceteris-Paribus Sweep Flag</td>
                <td>{(fv.evaluations.large_error_gt_2x.perturbation_any_rule.precision * 100).toFixed(1)}%</td>
                <td style={{ color: "var(--bad)" }}><strong>{(fv.evaluations.large_error_gt_2x.perturbation_any_rule.false_alarm_rate_fpr * 100).toFixed(1)}%</strong></td>
                <td>{fv.evaluations.large_error_gt_2x.perturbation_any_rule.lift_over_base_rate.toFixed(2)}×</td>
              </tr>
              <tr>
                <td>Row SHAP-Sign Opposition Flag</td>
                <td>{(fv.evaluations.large_error_gt_2x.shap_sign_opposition.precision * 100).toFixed(1)}%</td>
                <td>{(fv.evaluations.large_error_gt_2x.shap_sign_opposition.false_alarm_rate_fpr * 100).toFixed(1)}%</td>
                <td>{fv.evaluations.large_error_gt_2x.shap_sign_opposition.lift_over_base_rate.toFixed(2)}×</td>
              </tr>
              <tr style={{ background: "var(--ok-bg)" }}>
                <td><strong>kNN-3 Alloy OOD Distance (&gt; p95)</strong></td>
                <td colSpan={3}>
                  RMSE jumps <strong>{uo.ood_detection_knn3_p95.in_domain_metrics_fixed_xgb.rmse.toFixed(3)}</strong> (in-dist, R²{" "}
                  {uo.ood_detection_knn3_p95.in_domain_metrics_fixed_xgb.r2.toFixed(3)}) →{" "}
                  <strong>{uo.ood_detection_knn3_p95.ood_metrics_fixed_xgb.rmse.toFixed(3)}</strong> (OOD, R²{" "}
                  {uo.ood_detection_knn3_p95.ood_metrics_fixed_xgb.r2.toFixed(3)})
                </td>
              </tr>
            </tbody>
          </table>
        </section>
      </div>
    </div>
  );
};
