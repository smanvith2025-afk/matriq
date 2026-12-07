import React, { useState } from "react";
import { Sliders, Send } from "lucide-react";
import type { TwinBundle } from "../types";

interface Props {
  featureRanges: TwinBundle["feature_ranges"];
  initialValues: {
    alloy_name: string;
    temperature_C: number;
    stress_MPa: number;
    composition: Record<string, number>;
  };
  loading: boolean;
  errorMsg: string | null;
  onPredict: (payload: Record<string, number | string>) => void;
}

const SLIDER_ELEMENTS = ["Re", "W", "Ta", "Mo", "Cr", "Co", "Al", "Ti", "Ru", "Hf"] as const;

export const LiveSliderPanel: React.FC<Props> = ({ featureRanges, initialValues, loading, errorMsg, onPredict }) => {
  const [alloyName, setAlloyName] = useState(initialValues.alloy_name || "Custom SX Alloy");
  const [tempC, setTempC] = useState(initialValues.temperature_C);
  const [stressMpa, setStressMpa] = useState(initialValues.stress_MPa);
  const [rpm, setRpm] = useState(12000);
  const [tPeak, setTPeak] = useState(1050);
  const [comp, setComp] = useState<Record<string, number>>(() => ({ ...initialValues.composition }));

  const nonNiSum = Object.entries(comp)
    .filter(([k]) => k !== "Ni")
    .reduce((acc, [, v]) => acc + v, 0);
  const niBalance = Math.max(0, 100 - nonNiSum);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onPredict({
      alloy_name: alloyName,
      temperature_C: tempC,
      stress_MPa: stressMpa,
      rpm,
      t_peak_C: tPeak,
      ...comp,
      Ni: Number(niBalance.toFixed(3)),
    });
  };

  return (
    <form className="panel" onSubmit={handleSubmit}>
      <div className="panel-header">
        <div>
          <h3 className="panel-title">
            <Sliders size={16} color="var(--accent)" />
            Live FastAPI Custom Alloy Inference (Optional Mode)
          </h3>
          <p className="panel-subtitle">
            Requires local server: <code>.venv\Scripts\python.exe -m matriq.api.server</code> (Ni auto-balanced: <strong>{niBalance.toFixed(2)} wt%</strong>)
          </p>
        </div>
        <button type="submit" className="tab-btn active" disabled={loading}>
          <Send size={14} />
          {loading ? "Running Live Inference..." : "Run Live Prediction"}
        </button>
      </div>

      {errorMsg && (
        <div className="disclaimer-banner" style={{ borderColor: "var(--bad)", background: "var(--bad-bg)" }}>
          <div>
            <strong>Local FastAPI backend unreachable:</strong> {errorMsg}. Switch back to{" "}
            <strong>Static Demo (Default)</strong> above for 100% offline precomputed results, or start the server on port 8000.
          </div>
        </div>
      )}

      <div className="slider-grid">
        <label className="slider-field">
          <div><strong>Alloy Label</strong></div>
          <input
            type="text"
            value={alloyName}
            onChange={(e) => setAlloyName(e.target.value)}
            style={{ width: "100%", marginTop: "0.25rem", background: "var(--bg-card)", border: "1px solid var(--border)", borderRadius: "6px", padding: "0.25rem 0.45rem" }}
          />
        </label>

        <label className="slider-field">
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <strong>Temp (°C)</strong>
            <span>{tempC.toFixed(0)} °C</span>
          </div>
          <input type="range" min={750} max={1200} step={5} value={tempC} onChange={(e) => setTempC(parseFloat(e.target.value))} />
        </label>

        <label className="slider-field">
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <strong>Stress (MPa)</strong>
            <span>{stressMpa.toFixed(0)} MPa</span>
          </div>
          <input type="range" min={70} max={840} step={5} value={stressMpa} onChange={(e) => setStressMpa(parseFloat(e.target.value))} />
        </label>

        <label className="slider-field">
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <strong>Blade RPM / T_peak</strong>
            <span>{rpm} / {tPeak}°C</span>
          </div>
          <div style={{ display: "flex", gap: "0.35rem" }}>
            <input type="range" min={8000} max={16000} step={500} value={rpm} onChange={(e) => setRpm(parseFloat(e.target.value))} />
            <input type="range" min={920} max={1150} step={10} value={tPeak} onChange={(e) => setTPeak(parseFloat(e.target.value))} />
          </div>
        </label>

        {SLIDER_ELEMENTS.map((el) => {
          const r = featureRanges[el] || { min: 0, max: 15, p05: 0, p95: 10 };
          const val = comp[el] ?? 0;
          return (
            <label key={el} className="slider-field">
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <strong>{el} (wt%)</strong>
                <span>{val.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={r.min}
                max={r.max}
                step={0.1}
                value={val}
                onChange={(e) => setComp((prev) => ({ ...prev, [el]: parseFloat(e.target.value) }))}
              />
              <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>
                p05–p95: {r.p05.toFixed(1)}–{r.p95.toFixed(1)}
              </div>
            </label>
          );
        })}
      </div>
    </form>
  );
};
