import React from "react";
import { ShieldAlert, ShieldCheck, Activity, AlertTriangle } from "lucide-react";
import type { AlloyCasePayload, PhysicsAuditModel } from "../types";

interface Props {
  alloy: AlloyCasePayload;
  physicsModels: Record<string, PhysicsAuditModel>;
  evidenceNote: string;
}

export const EvidencePanels: React.FC<Props> = ({ alloy, physicsModels, evidenceNote }) => {
  const { predictions, per_prediction_trust: trust, shap_comparison } = alloy;
  const fixedPhys = physicsModels["xgb_fixed_all_rules"];
  const beforePhys = physicsModels["xgb_unconstrained"];

  const oodRatio = Math.min(100, (trust.ood.knn3_distance / Math.max(trust.ood.threshold_p95 * 2.2, 1)) * 100);
  const threshPct = Math.min(100, (trust.ood.threshold_p95 / Math.max(trust.ood.threshold_p95 * 2.2, 1)) * 100);

  const maxAbsShap = Math.max(
    0.15,
    ...shap_comparison.flatMap((s) => [Math.abs(s.shap_before), Math.abs(s.shap_after)])
  );

  return (
    <div className="grid-equal">
      {/* LEFT CARD: PER-PREDICTION RELIABILITY SIGNAL */}
      <section className="panel" aria-labelledby="trust-signal-heading">
        <div className="panel-header evidence-divider">
          <div>
            <h3 id="trust-signal-heading" className="panel-title">
              {trust.ood.is_ood ? <ShieldAlert size={17} color="var(--bad)" /> : <ShieldCheck size={17} color="var(--ok)" />}
              Per-Prediction Reliability Signal
            </h3>
            <p className="panel-subtitle">
              Instance-level uncertainty & novelty (ground truth + conformal + kNN-3 OOD)
            </p>
          </div>
          <span className={`badge ${trust.ood.is_ood ? "badge-bad" : "badge-ok"}`}>
            {trust.ood.is_ood ? "OUT-OF-DISTRIBUTION" : "IN-DISTRIBUTION"}
          </span>
        </div>

        <div className="kpi-row">
          <div className="kpi-box">
            <div className="kpi-label">Lab Ground Truth</div>
            <div className="kpi-value">
              {predictions.lab_truth_h !== null ? `${predictions.lab_truth_h.toFixed(1)} h` : "Unknown (Live)"}
            </div>
            <div className="kpi-sub">
              {predictions.lab_truth_log10 !== null ? `log10 = ${predictions.lab_truth_log10.toFixed(3)}` : "Unseen custom input"}
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">First Model (Unconstrained)</div>
            <div className="kpi-value">{predictions.first_model_h.toFixed(1)} h</div>
            <div className="kpi-sub">
              {predictions.abs_err_before_log10 !== null
                ? `|err| = ${predictions.abs_err_before_log10.toFixed(3)} log10`
                : `log10 = ${predictions.first_model_log10.toFixed(3)}`}
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">MATRIQ Fixed (Default)</div>
            <div className="kpi-value" style={{ color: "var(--accent)" }}>
              {predictions.matriq_fixed_h.toFixed(1)} h
            </div>
            <div className="kpi-sub">
              {predictions.abs_err_after_log10 !== null
                ? `|err| = ${predictions.abs_err_after_log10.toFixed(3)} log10`
                : `log10 = ${predictions.matriq_fixed_log10.toFixed(3)}`}
            </div>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem", fontSize: "0.8rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <strong>80% Cross-Conformal Interval:</strong>
            <span>
              <strong>{trust.conformal_80.low_h.toFixed(1)} – {trust.conformal_80.high_h.toFixed(1)} h</strong>{" "}
              (±{trust.conformal_80.half_width_log10.toFixed(3)} log10)
              {trust.conformal_80.covers_truth !== null && (
                <span className={`badge ${trust.conformal_80.covers_truth ? "badge-ok" : "badge-warn"}`} style={{ marginLeft: "0.4rem" }}>
                  {trust.conformal_80.covers_truth ? "Truth Inside" : "Outside 80%"}
                </span>
              )}
            </span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <strong>90% Cross-Conformal Interval:</strong>
            <span>
              <strong>{trust.conformal_90.low_h.toFixed(1)} – {trust.conformal_90.high_h.toFixed(1)} h</strong>{" "}
              (±{trust.conformal_90.half_width_log10.toFixed(3)} log10)
              {trust.conformal_90.covers_truth !== null && (
                <span className={`badge ${trust.conformal_90.covers_truth ? "badge-ok" : "badge-bad"}`} style={{ marginLeft: "0.4rem" }}>
                  {trust.conformal_90.covers_truth ? "Truth Inside" : "Outside 90%"}
                </span>
              )}
            </span>
          </div>
          <p className="panel-subtitle" style={{ marginTop: "0.1rem" }}>
            Note: Conformal coverage is calibrated in aggregate (~90% across held-out cases), not guaranteed for every individual alloy — e.g. worst-case held-out alloy Liu2020_Row_88 (90.8 h) falls outside its 90% interval.
          </p>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem", fontSize: "0.8rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <strong>kNN-3 Alloy Novelty Distance (Standardized):</strong>
            <span>
              <strong>{trust.ood.knn3_distance.toFixed(2)}</strong> vs p95 threshold{" "}
              <strong>{trust.ood.threshold_p95.toFixed(2)}</strong>
            </span>
          </div>
          <div className="bar-track" style={{ height: 12 }}>
            <div
              className="bar-fill"
              style={{
                width: `${oodRatio}%`,
                background: trust.ood.is_ood ? "var(--bad)" : "var(--ok)",
              }}
            />
            <div
              title="p95 training OOD threshold"
              style={{
                position: "absolute",
                left: `${threshPct}%`,
                top: 0,
                bottom: 0,
                width: "2px",
                background: "var(--text)",
              }}
            />
          </div>
          <p className="panel-subtitle">
            Empirical unseen-alloy RMSE degrades from <strong>{trust.ood.in_domain_rmse.toFixed(3)}</strong> (in-distribution) to{" "}
            <strong>{trust.ood.ood_rmse.toFixed(3)}</strong> when kNN-3 &gt; p95.
          </p>
        </div>
      </section>

      {/* RIGHT CARD: MODEL-LEVEL PHYSICS & METALLURGY AUDIT */}
      <section className="panel" aria-labelledby="model-audit-heading">
        <div className="panel-header evidence-divider-audit">
          <div>
            <h3 id="model-audit-heading" className="panel-title">
              <Activity size={17} color="var(--purple)" />
              Model-Level Physics & Metallurgy Audit
            </h3>
            <p className="panel-subtitle">
              Global model diagnostics (NOT a per-prediction error detector)
            </p>
          </div>
          <span className="badge badge-ok">6/6 Rules Pass After Fix</span>
        </div>

        <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", background: "var(--bg-subtle)", padding: "0.45rem 0.6rem", borderRadius: "8px", border: "1px solid var(--border)" }}>
          <AlertTriangle size={13} style={{ verticalAlign: "-2px", marginRight: "0.35rem", color: "var(--warn)" }} />
          {evidenceNote}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.38rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", color: "var(--text-muted)", fontWeight: 700 }}>
            <span>Audited Rule (Row Value)</span>
            <span>TreeSHAP: Before → MATRIQ Fixed</span>
          </div>
          {shap_comparison.map((s) => {
            const pctAfter = Math.min(100, (Math.abs(s.shap_after) / maxAbsShap) * 100);
            const agreesDir =
              s.shap_after === 0 || (s.shap_after > 0 ? s.expected_direction > 0 : s.expected_direction < 0);
            return (
              <div key={s.feature} className="bar-row">
                <div>
                  <strong>{s.feature}</strong>{" "}
                  <span style={{ color: "var(--text-muted)", fontSize: "0.72rem" }}>
                    ({s.value.toFixed(1)} {s.units})
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${pctAfter}%`,
                      background: agreesDir ? "var(--accent)" : "var(--warn)",
                    }}
                  />
                </div>
                <div style={{ textAlign: "right", fontFamily: "monospace", fontSize: "0.74rem" }}>
                  {s.shap_before >= 0 ? "+" : ""}
                  {s.shap_before.toFixed(2)} → <strong>{s.shap_after >= 0 ? "+" : ""}{s.shap_after.toFixed(2)}</strong>
                </div>
              </div>
            );
          })}
        </div>

        {fixedPhys && beforePhys && (
          <div
            style={{
              borderTop: "1px solid var(--border)",
              paddingTop: "0.5rem",
              display: "flex",
              flexWrap: "wrap",
              justifyContent: "space-between",
              gap: "0.4rem",
              fontSize: "0.77rem",
            }}
          >
            <span>
              <strong>FD Physics Audit:</strong> Fixed XGB median <em>n</em> ={" "}
              <strong>{fixedPhys.n_stress_exponent.median.toFixed(2)}</strong> (lit 5.5–16.0), <em>Q</em><sub>app</sub> ={" "}
              <strong>{fixedPhys.q_app_kj_mol.median.toFixed(1)}</strong> kJ/mol (lit 460–690)
            </span>
            <span className="badge badge-warn">
              Outside Literature Range:{" "}
              {String(
                Boolean(
                  fixedPhys.n_stress_exponent.outside_cited_range_flag ||
                    fixedPhys.q_app_kj_mol.outside_cited_range_flag
                )
              ).toUpperCase()}
            </span>
          </div>
        )}
      </section>
    </div>
  );
};
