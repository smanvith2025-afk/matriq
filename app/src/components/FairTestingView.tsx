import React from "react";
import type { TwinBundle } from "../types";

interface Props {
  bundle: TwinBundle;
}

export const FairTestingView: React.FC<Props> = ({ bundle }) => {
  const { trust_report: tr, cv_leaderboard: cv, physics_audit: pa, rules_catalog } = bundle;
  const logoFolds = tr.fair_testing_summary.generation_logo_headline.folds;

  const modelOrder = [
    "XGBoost",
    "RandomForest",
    "GaussianProcess",
    "LarsonMiller_Comp",
    "LarsonMiller_Pure",
    "Ridge",
    "LinearRegression",
  ];

  // Generation-grouped LOGO bar chart coordinates
  const w = 540;
  const h = 210;
  const padL = 46;
  const padR = 18;
  const padT = 18;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const yMin = -0.8;
  const yMax = 0.6;
  const toY = (v: number) => padT + plotH - ((Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin)) * plotH;
  const zeroY = toY(0);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      {/* Headline Leakage & Monotone Summary KPIs */}
      <div className="grid-3col">
        <div className="panel">
          <div className="kpi-label">Random-Split Leakage (5×10 CV)</div>
          <div className="kpi-value" style={{ color: "var(--bad)", fontSize: "1.45rem" }}>
            {(tr.data_and_leakage.random_split_leakage_5x10 * 100).toFixed(1)}%
          </div>
          <div className="kpi-sub">
            Of test rows belong to an alloy also in train ({tr.data_and_leakage.rows} rows / {tr.data_and_leakage.distinct_alloys} distinct alloys).
            Random R² = {tr.fair_testing_summary.random_cv_r2_xgb.toFixed(3)} → Alloy-Grouped R² ={" "}
            {tr.fair_testing_summary.alloy_grouped_r2_xgb.toFixed(3)} (ΔR² ={" "}
            {tr.fair_testing_summary.delta_r2_grouped_minus_random.toFixed(3)}).
          </div>
        </div>

        <div className="panel">
          <div className="kpi-label">Generation-Grouped Extrapolation (Headline)</div>
          <div className="kpi-value" style={{ color: "var(--warn)", fontSize: "1.45rem" }}>
            Gen 1 R² = {logoFolds[0]?.r2.toFixed(3)}
          </div>
          <div className="kpi-sub">
            {tr.fair_testing_summary.generation_logo_headline.finding}
          </div>
        </div>

        <div className="panel">
          <div className="kpi-label">Monotone Fix Result (p = {tr.monotone_fix_summary.xgb_fixed_all_rules.r2_p_value.toFixed(3)})</div>
          <div className="kpi-value" style={{ color: "var(--ok)", fontSize: "1.45rem" }}>
            {tr.audit_summary.before_rules_passed}/{tr.audit_summary.rules_total} →{" "}
            {tr.audit_summary.after_all_rules_passed}/{tr.audit_summary.rules_total} Rules Pass
          </div>
          <div className="kpi-sub">
            Eliminates 100% of ceteris-paribus violations at no accuracy cost (R²{" "}
            {tr.monotone_fix_summary.xgb_fixed_all_rules.r2_before.toFixed(3)} → {tr.monotone_fix_summary.xgb_fixed_all_rules.r2_after.toFixed(3)}, Δ ={" "}
            +{tr.monotone_fix_summary.xgb_fixed_all_rules.r2_diff.toFixed(4)}, not significant).
          </div>
        </div>
      </div>

      {/* Generation-Grouped LOGO + Model Leaderboard */}
      <div className="grid-equal">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">Generation-Grouped Leave-One-Generation-Out (LOGO) R²</h3>
              <p className="panel-subtitle">With 95% alloy-bootstrap confidence intervals — shows true cross-generation difficulty</p>
            </div>
          </div>
          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }} role="img" aria-label="Generation-grouped LOGO R2 with 95% confidence intervals">
            {[-0.5, 0.0, 0.25, 0.5].map((tick) => (
              <g key={tick}>
                <line x1={padL} x2={w - padR} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity={tick === 0 ? 0.45 : 0.12} />
                <text x={padL - 6} y={toY(tick) + 4} textAnchor="end" fontSize={10} fill="currentColor" opacity={0.75}>
                  {tick.toFixed(2)}
                </text>
              </g>
            ))}
            {logoFolds.map((f, idx) => {
              const slotW = plotW / logoFolds.length;
              const barW = slotW * 0.46;
              const cx = padL + (idx + 0.5) * slotW;
              const yVal = toY(f.r2);
              const barTop = Math.min(yVal, zeroY);
              const barH = Math.max(2, Math.abs(yVal - zeroY));
              const ciLo = toY(f.r2_ci95[0]);
              const ciHi = toY(f.r2_ci95[1]);
              const shortName = f.name.split(" (")[0];
              return (
                <g key={f.name}>
                  <rect
                    x={cx - barW / 2}
                    y={barTop}
                    width={barW}
                    height={barH}
                    rx={4}
                    fill={f.r2 >= 0 ? "#38bdf8" : "#ef4444"}
                    fillOpacity={0.82}
                  />
                  <line x1={cx} x2={cx} y1={ciLo} y2={ciHi} stroke="currentColor" strokeWidth={1.6} />
                  <line x1={cx - 6} x2={cx + 6} y1={ciLo} y2={ciLo} stroke="currentColor" strokeWidth={1.6} />
                  <line x1={cx - 6} x2={cx + 6} y1={ciHi} y2={ciHi} stroke="currentColor" strokeWidth={1.6} />
                  <text x={cx} y={h - 20} textAnchor="middle" fontSize={10.5} fontWeight="bold" fill="currentColor">
                    {shortName}
                  </text>
                  <text x={cx} y={h - 7} textAnchor="middle" fontSize={9.5} fill="currentColor" opacity={0.7}>
                    {f.n_distinct_alloys} alloys / {f.n_test} tests
                  </text>
                </g>
              );
            })}
          </svg>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">5×10 Cross-Validation Leaderboard (Unseen Alloys vs Random)</h3>
              <p className="panel-subtitle">
                Metrics on log10(life_h); default MATRIQ Fixed XGB reaches R² = {tr.monotone_fix_summary.xgb_fixed_all_rules.r2_after.toFixed(3)}, RMSE = {tr.monotone_fix_summary.xgb_fixed_all_rules.rmse_after.toFixed(3)}
              </p>
            </div>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Random R²</th>
                  <th>Alloy-Grouped R²</th>
                  <th>Drop (ΔR²)</th>
                  <th>Grouped RMSE</th>
                  <th>Within 2×</th>
                </tr>
              </thead>
              <tbody>
                <tr style={{ background: "var(--ok-bg)" }}>
                  <td><strong>MATRIQ Fixed XGB (Default)</strong></td>
                  <td>—</td>
                  <td><strong>{tr.monotone_fix_summary.xgb_fixed_all_rules.r2_after.toFixed(3)}</strong></td>
                  <td>—</td>
                  <td><strong>{tr.monotone_fix_summary.xgb_fixed_all_rules.rmse_after.toFixed(3)}</strong></td>
                  <td><strong>{(tr.monotone_fix_summary.xgb_fixed_all_rules.within_2x_after * 100).toFixed(1)}%</strong></td>
                </tr>
                {modelOrder.map((m) => {
                  const ag = cv.alloy_grouped_cv[m];
                  const rc = cv.random_cv[m];
                  const drop = cv.random_vs_grouped_drop[m];
                  if (!ag || !rc) return null;
                  return (
                    <tr key={m}>
                      <td>{m}</td>
                      <td>{rc.r2.mean.toFixed(3)}</td>
                      <td>{ag.r2.mean.toFixed(3)}</td>
                      <td style={{ color: drop.delta_r2_grouped_minus_random < -0.1 ? "var(--bad)" : "inherit" }}>
                        {drop.delta_r2_grouped_minus_random.toFixed(3)}
                      </td>
                      <td>{ag.rmse.mean.toFixed(3)}</td>
                      <td>{(ag.within_2x.mean * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Metallurgy Rules Table + Finite-Difference Physics Audit */}
      <div className="grid-equal">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">Audited Metallurgy Rule Pack (<code>nickel_creep_v1</code>)</h3>
              <p className="panel-subtitle">Verified primary citations (including physical-book Reed 2006 Sec. 1.3.1 update)</p>
            </div>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Dir / Tier</th>
                  <th>SHAP (Before → Fixed)</th>
                  <th>Sweep Viol (Before → Fixed)</th>
                  <th>Primary Citation</th>
                </tr>
              </thead>
              <tbody>
                {tr.audit_summary.rules_audited.map((r) => {
                  const cat = rules_catalog.find((c) => c.feature === r.feature);
                  return (
                    <tr key={r.feature}>
                      <td><strong>{r.feature}</strong></td>
                      <td>
                        {r.direction > 0 ? "+1" : "−1"}{" "}
                        <span className="badge badge-neutral">{r.tier}</span>
                      </td>
                      <td>
                        <span className={`badge ${r.before.shap_pass ? "badge-ok" : "badge-bad"}`}>
                          {r.before.shap_consistency_all.toFixed(3)}
                        </span>{" "}
                        →{" "}
                        <span className="badge badge-ok">{r.after_all_rules.shap_consistency_all.toFixed(3)}</span>
                      </td>
                      <td>
                        {(r.before.cp_wrong_step_rate * 100).toFixed(1)}% →{" "}
                        <strong>{(r.after_all_rules.cp_wrong_step_rate * 100).toFixed(1)}%</strong>
                      </td>
                      <td style={{ fontSize: "0.74rem" }}>
                        {cat ? `${cat.reference.authors.split(";")[0]} (${cat.reference.year}), ${cat.reference.pages}` : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">Finite-Difference Physics Audit (Implied n & Q<sub>app</sub>)</h3>
              <p className="panel-subtitle">
                Cited literature bands: <em>n</em> ∈ [{pa.literature_ranges.n_stress_exponent.range[0]}, {pa.literature_ranges.n_stress_exponent.range[1]}] &{" "}
                <em>Q</em><sub>app</sub> ∈ [{pa.literature_ranges.q_app_kj_mol.range[0]}, {pa.literature_ranges.q_app_kj_mol.range[1]}] kJ/mol
              </p>
            </div>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Median n</th>
                  <th>% Flat (n ≤ 0)</th>
                  <th>Median Q<sub>app</sub> (kJ/mol)</th>
                  <th>Outside Range Flag</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(pa.models).map(([mName, mVal]) => {
                  const flagged = Boolean(
                    mVal.n_stress_exponent.outside_cited_range_flag ||
                      mVal.q_app_kj_mol.outside_cited_range_flag
                  );
                  return (
                    <tr key={mName}>
                      <td><strong>{mName}</strong></td>
                      <td>{mVal.n_stress_exponent.median.toFixed(2)}</td>
                      <td>{(mVal.n_stress_exponent.pct_non_positive_or_flat * 100).toFixed(1)}%</td>
                      <td>{mVal.q_app_kj_mol.median.toFixed(1)}</td>
                      <td>
                        <span className={`badge ${flagged ? "badge-warn" : "badge-ok"}`}>
                          {flagged ? "FLAGGED (Below Lit)" : "OK"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
