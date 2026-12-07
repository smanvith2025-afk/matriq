import React, { useState } from "react";
import type { AlloyCasePayload, CreepCurveData } from "../types";

interface Props {
  alloy: AlloyCasePayload;
  timeHours: number;
  maxTimeHours: number;
}

export const CreepCurveChart: React.FC<Props> = ({ alloy, timeHours, maxTimeHours }) => {
  const [subTab, setSubTab] = useState<"creep" | "blade1d">("creep");

  const series: Array<{ key: string; label: string; color: string; dash?: string; curve: CreepCurveData }> = [];
  if (alloy.creep_curves.lab_truth) {
    series.push({
      key: "lab_truth",
      label: `Lab Truth (${alloy.predictions.lab_truth_h?.toFixed(1)} h)`,
      color: "#22c55e",
      curve: alloy.creep_curves.lab_truth,
    });
  }
  series.push({
    key: "first_model",
    label: `First Model (${alloy.predictions.first_model_h.toFixed(1)} h)`,
    color: "#f59e0b",
    dash: "6 4",
    curve: alloy.creep_curves.first_model,
  });
  series.push({
    key: "matriq_fixed",
    label: `MATRIQ Fixed (${alloy.predictions.matriq_fixed_h.toFixed(1)} h)`,
    color: "#38bdf8",
    curve: alloy.creep_curves.matriq_fixed,
  });

  const w = 520;
  const h = 235;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const xMax = Math.max(maxTimeHours, 1);

  const toX = (t: number) => padL + (Math.min(Math.max(t, 0), xMax) / xMax) * plotW;
  const toY = (epsPct: number) => padT + plotH - (Math.min(Math.max(epsPct, 0), 16.0) / 16.0) * plotH;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
      <div className="panel-header">
        <div>
          <h3 className="panel-title">
            {subTab === "creep" ? "3-Stage Reduced-Order Creep Curve" : "1D Radial Blade Profile (Stress & Temperature)"}
          </h3>
          <p className="panel-subtitle">
            {subTab === "creep"
              ? "Primary transient + calibrated Kachanov–Rabotnov damage until rupture (ε_f = 15%)"
              : `12,000 RPM tapered rod · Failure emerges at ${alloy.blade_1d.summary.critical_z_mm.toFixed(1)} mm (${(alloy.blade_1d.summary.critical_z_norm * 100).toFixed(1)}% span)`}
          </p>
        </div>
        <div className="mode-toggle">
          <button type="button" className={subTab === "creep" ? "active" : ""} onClick={() => setSubTab("creep")}>
            Creep Curve
          </button>
          <button type="button" className={subTab === "blade1d" ? "active" : ""} onClick={() => setSubTab("blade1d")}>
            1D Blade Profile
          </button>
        </div>
      </div>

      {subTab === "creep" ? (
        <>
          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }} role="img" aria-label="Three-stage creep strain versus time curves">
            {[0, 4, 8, 12, 15].map((yv) => (
              <g key={yv}>
                <line x1={padL} x2={w - padR} y1={toY(yv)} y2={toY(yv)} stroke="currentColor" strokeOpacity={0.12} />
                <text x={padL - 6} y={toY(yv) + 4} textAnchor="end" fontSize={10} fill="currentColor" opacity={0.7}>
                  {yv}%
                </text>
              </g>
            ))}
            {[0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
              const tv = frac * xMax;
              return (
                <g key={frac}>
                  <line x1={toX(tv)} x2={toX(tv)} y1={padT} y2={h - padB} stroke="currentColor" strokeOpacity={0.1} />
                  <text x={toX(tv)} y={h - 12} textAnchor="middle" fontSize={10} fill="currentColor" opacity={0.7}>
                    {tv.toFixed(0)}h
                  </text>
                </g>
              );
            })}

            {series.map((s) => {
              const pts = s.curve.time_h
                .map((tv, idx) => `${toX(tv).toFixed(1)},${toY(s.curve.strain_total[idx] * 100).toFixed(1)}`)
                .join(" ");
              const lastIdx = s.curve.time_h.length - 1;
              return (
                <g key={s.key}>
                  <polyline fill="none" stroke={s.color} strokeWidth={2.2} strokeDasharray={s.dash} points={pts} />
                  <circle
                    cx={toX(s.curve.time_h[lastIdx])}
                    cy={toY(s.curve.strain_total[lastIdx] * 100)}
                    r={4}
                    fill={s.color}
                  />
                </g>
              );
            })}

            {/* Synchronized timeline cursor */}
            <line
              x1={toX(timeHours)}
              x2={toX(timeHours)}
              y1={padT}
              y2={h - padB}
              stroke="#e11d48"
              strokeWidth={1.6}
              strokeDasharray="3 3"
            />
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", fontSize: "0.76rem" }}>
            {series.map((s) => (
              <span key={s.key} style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <span style={{ width: 12, height: 3, background: s.color, display: "inline-block" }} />
                {s.label}
              </span>
            ))}
          </div>
        </>
      ) : (
        <>
          {(() => {
            const secs = alloy.blade_1d.sections;
            const maxSig = Math.max(...secs.map((s) => s.stress_MPa), 250);
            const minT = Math.min(...secs.map((s) => s.temperature_C));
            const maxT = Math.max(...secs.map((s) => s.temperature_C), minT + 50);
            const bx = (z: number) => padL + z * plotW;
            const bySig = (sig: number) => padT + plotH - (sig / maxSig) * plotH;
            const byT = (tc: number) => padT + plotH - ((tc - minT) / (maxT - minT)) * plotH;
            const sigPts = secs.map((s) => `${bx(s.z_norm).toFixed(1)},${bySig(s.stress_MPa).toFixed(1)}`).join(" ");
            const tPts = secs.map((s) => `${bx(s.z_norm).toFixed(1)},${byT(s.temperature_C).toFixed(1)}`).join(" ");
            const critX = bx(alloy.blade_1d.summary.critical_z_norm);

            return (
              <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }} role="img" aria-label="1D radial blade stress and temperature profile">
                <line x1={padL} x2={w - padR} y1={h - padB} y2={h - padB} stroke="currentColor" strokeOpacity={0.25} />
                <line x1={critX} x2={critX} y1={padT} y2={h - padB} stroke="#ef4444" strokeWidth={2} strokeDasharray="4 3" />
                <text x={critX + 4} y={padT + 12} fontSize={10} fontWeight="bold" fill="#ef4444">
                  Critical ({alloy.blade_1d.summary.emergent_blade_life_h.toFixed(1)} h)
                </text>
                <polyline fill="none" stroke="#38bdf8" strokeWidth={2.2} points={sigPts} />
                <polyline fill="none" stroke="#f97316" strokeWidth={2.2} strokeDasharray="5 3" points={tPts} />
                {[0, 25, 50, 75, 100].map((pct) => (
                  <text key={pct} x={bx(pct / 100)} y={h - 12} textAnchor="middle" fontSize={10} fill="currentColor" opacity={0.7}>
                    {pct}% span
                  </text>
                ))}
              </svg>
            );
          })()}
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.9rem", fontSize: "0.76rem" }}>
            <span><strong style={{ color: "#38bdf8" }}>━━</strong> Centrifugal Stress (root {alloy.blade_1d.summary.root_stress_MPa.toFixed(1)} MPa → 0 MPa)</span>
            <span><strong style={{ color: "#f97316" }}>╌╌</strong> Metal Temp ({alloy.blade_1d.operating_conditions.t_root_C.toFixed(0)} → {alloy.blade_1d.operating_conditions.t_peak_C.toFixed(0)} °C)</span>
            <span><strong style={{ color: "#ef4444" }}>│</strong> Emergent Failure</span>
          </div>
        </>
      )}
    </div>
  );
};
