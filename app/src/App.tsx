import React, { useEffect, useState } from "react";
import { AlertTriangle, Sun, Moon, Layers, BarChart3, ShieldCheck, FileText, Film } from "lucide-react";
import type { AlloyCasePayload, TwinBundle } from "./types";
import { BladeScene3D } from "./components/BladeScene3D";
import { CreepCurveChart } from "./components/CreepCurveChart";
import { EvidencePanels } from "./components/EvidencePanels";
import { LiveSliderPanel } from "./components/LiveSliderPanel";
import { FairTestingView } from "./components/FairTestingView";
import { ErrorBudgetView } from "./components/ErrorBudgetView";
import { ProtocolView } from "./components/ProtocolView";
import { IntroSequence } from "./components/IntroSequence";
import { INTRO_STORAGE_KEY, shouldShowIntro } from "./components/introLogic";

type TabId = "twin" | "fair" | "budget" | "protocol";
type ModeId = "static" | "live";

function getInitialDontShowIntro(): boolean {
  try {
    return window.localStorage.getItem(INTRO_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

function getInitialShowIntro(): boolean {
  try {
    const reduced =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const stored = window.localStorage.getItem(INTRO_STORAGE_KEY);
    return shouldShowIntro({
      reducedMotion: reduced,
      search: window.location.search,
      storedSkip: stored,
    });
  } catch {
    return false;
  }
}

export function App() {
  const [bundle, setBundle] = useState<TwinBundle | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [tab, setTab] = useState<TabId>("twin");
  const [mode, setMode] = useState<ModeId>("static");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [selectedIdx, setSelectedIdx] = useState(1); // default to near-median q50 alloy
  const [liveAlloy, setLiveAlloy] = useState<AlloyCasePayload | null>(null);
  const [liveLoading, setLiveLoading] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [showIntro, setShowIntro] = useState<boolean>(getInitialShowIntro);
  const [dontShowIntro, setDontShowIntro] = useState<boolean>(getInitialDontShowIntro);

  const [timeHours, setTimeHours] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  const handleToggleDontShowIntro = (skip: boolean) => {
    setDontShowIntro(skip);
    try {
      window.localStorage.setItem(INTRO_STORAGE_KEY, skip ? "true" : "false");
    } catch {
      // ignore storage errors in restricted contexts
    }
  };

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    fetch("./data/twin_bundle.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: TwinBundle) => {
        setBundle(data);
        setSelectedIdx(Math.min(1, data.demo_alloys.length - 1));
      })
      .catch((err) => {
        setLoadError(String(err));
      });
  }, []);

  const activeAlloy: AlloyCasePayload | null =
    mode === "live" && liveAlloy
      ? liveAlloy
      : bundle
      ? bundle.demo_alloys[selectedIdx] ?? bundle.demo_alloys[0]
      : null;

  const maxTimeHours = activeAlloy
    ? Math.max(
        activeAlloy.predictions.lab_truth_h ?? 0,
        activeAlloy.predictions.first_model_h,
        activeAlloy.predictions.matriq_fixed_h,
        1
      )
    : 100;

  useEffect(() => {
    setTimeHours(0);
    setIsPlaying(false);
  }, [selectedIdx, mode, liveAlloy]);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setTimeHours((prev) => {
        const next = prev + maxTimeHours / 80;
        if (next >= maxTimeHours) {
          setIsPlaying(false);
          return maxTimeHours;
        }
        return next;
      });
    }, 50);
    return () => window.clearInterval(id);
  }, [isPlaying, maxTimeHours]);

  const handleLivePredict = async (payload: Record<string, number | string>) => {
    setLiveLoading(true);
    setLiveError(null);
    try {
      const apiBase = window.location.port === "5173" ? "" : "http://127.0.0.1:8000";
      const res = await fetch(`${apiBase}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`API returned HTTP ${res.status}`);
      const data: AlloyCasePayload = await res.json();
      setLiveAlloy(data);
    } catch (err) {
      setLiveError(err instanceof Error ? err.message : String(err));
    } finally {
      setLiveLoading(false);
    }
  };

  if (showIntro) {
    return (
      <IntroSequence
        onComplete={() => setShowIntro(false)}
        initialDontShowAgain={dontShowIntro}
        onToggleDontShowAgain={handleToggleDontShowIntro}
        dataReady={Boolean(bundle && activeAlloy)}
      />
    );
  }

  if (loadError) {
    return (
      <main className="main-container">
        <div className="panel">
          <h2>Failed to load static MATRIQ bundle</h2>
          <p>{loadError}</p>
        </div>
      </main>
    );
  }

  if (!bundle || !activeAlloy) {
    return (
      <main className="main-container">
        <div className="panel">Loading MATRIQ Virtual Creep-Test Lab...</div>
      </main>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">MQ</div>
          <div>
            <div className="brand-title">MATRIQ — Virtual Creep-Test Lab</div>
            <div className="brand-sub">
              Metallurgy-Audited ML & Reduced-Order Ni-SX Superalloy Digital Twin
            </div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary dashboard views">
          <button type="button" className={`tab-btn ${tab === "twin" ? "active" : ""}`} onClick={() => setTab("twin")}>
            <Layers size={15} /> Twin & Explainability
          </button>
          <button type="button" className={`tab-btn ${tab === "fair" ? "active" : ""}`} onClick={() => setTab("fair")}>
            <BarChart3 size={15} /> Fair Testing & Audit
          </button>
          <button type="button" className={`tab-btn ${tab === "budget" ? "active" : ""}`} onClick={() => setTab("budget")}>
            <ShieldCheck size={15} /> Error Budget & Trust
          </button>
          <button type="button" className={`tab-btn ${tab === "protocol" ? "active" : ""}`} onClick={() => setTab("protocol")}>
            <FileText size={15} /> Test Protocol
          </button>
        </nav>

        <div className="topbar-controls">
          <div className="mode-toggle" role="group" aria-label="Inference mode">
            <button
              type="button"
              className={mode === "static" ? "active" : ""}
              onClick={() => setMode("static")}
            >
              Static Demo (Default)
            </button>
            <button
              type="button"
              className={mode === "live" ? "active" : ""}
              onClick={() => setMode("live")}
            >
              Live API Sliders
            </button>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setShowIntro(true)}
            aria-label="Replay cinematic intro"
          >
            <Film size={14} /> Replay Intro
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            {theme === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      <main className="main-container">
        {tab === "twin" && (
          <>
            {/* MANDATORY VISIBLE DISCLAIMERS DIRECTLY ON THE BLADE & CREEP VIEW */}
            <div className="disclaimer-banner" role="note" aria-label="Reduced-order physics and calibration disclaimers">
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px", color: "var(--warn)" }} />
              <div style={{ display: "flex", flexDirection: "column", gap: "0.2rem" }}>
                <div>
                  <strong>Physics Honesty Label:</strong> {bundle.disclaimers.non_fea}
                </div>
                <div>
                  <strong>Calibration Circularity Notice:</strong> {bundle.disclaimers.calibration_circularity}
                </div>
              </div>
            </div>

            {mode === "static" ? (
              <section aria-label="Deterministic demo alloy selector">
                <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginBottom: "0.4rem" }}>
                  <strong>Pre-declared deterministic selection rule:</strong> {bundle.selection_policy}
                </div>
                <div className="alloy-selector-strip">
                  {bundle.demo_alloys.map((a, idx) => {
                    const isSelected = idx === selectedIdx;
                    return (
                      <button
                        key={a.id}
                        type="button"
                        className={`alloy-card-btn ${isSelected ? "selected" : ""}`}
                        onClick={() => setSelectedIdx(idx)}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.25rem" }}>
                          <span className={`badge ${a.per_prediction_trust.ood.is_ood ? "badge-bad" : "badge-accent"}`}>
                            {a.selection_rule.badge}
                          </span>
                          <span style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                            row #{a.row_idx}
                          </span>
                        </div>
                        <div style={{ fontWeight: 700, fontSize: "0.9rem" }}>{a.alloy_name}</div>
                        <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                          {a.generation.split(" (")[0]} · {a.conditions.temperature_C.toFixed(0)} °C / {a.conditions.stress_MPa.toFixed(0)} MPa
                        </div>
                        <div style={{ fontSize: "0.75rem", marginTop: "0.2rem" }}>
                          Truth: <strong>{a.predictions.lab_truth_h?.toFixed(1)} h</strong> · Fixed:{" "}
                          <strong style={{ color: "var(--accent)" }}>{a.predictions.matriq_fixed_h.toFixed(1)} h</strong>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </section>
            ) : (
              <LiveSliderPanel
                featureRanges={bundle.feature_ranges}
                initialValues={{
                  alloy_name: activeAlloy.alloy_name,
                  temperature_C: activeAlloy.conditions.temperature_C,
                  stress_MPa: activeAlloy.conditions.stress_MPa,
                  composition: activeAlloy.conditions.composition,
                }}
                loading={liveLoading}
                errorMsg={liveError}
                onPredict={handleLivePredict}
              />
            )}

            <div className="grid-2col">
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h2 className="panel-title">
                      3D Turbine Blade Creep Twin ({activeAlloy.alloy_name})
                    </h2>
                    <p className="panel-subtitle">
                      Rule: <strong>{activeAlloy.selection_rule.badge}</strong> · {activeAlloy.conditions.temperature_C.toFixed(0)} °C,{" "}
                      {activeAlloy.conditions.stress_MPa.toFixed(0)} MPa · Blade stretch is illustrative; drag to orbit, scroll to zoom
                    </p>
                  </div>
                </div>
                <BladeScene3D
                  alloy={activeAlloy}
                  timeHours={timeHours}
                  maxTimeHours={maxTimeHours}
                  isPlaying={isPlaying}
                  onTimeChange={setTimeHours}
                  onTogglePlay={() => setIsPlaying((p) => !p)}
                  theme={theme}
                />
              </section>

              <section className="panel">
                <CreepCurveChart alloy={activeAlloy} timeHours={timeHours} maxTimeHours={maxTimeHours} />
                <div style={{ borderTop: "1px solid var(--border)", paddingTop: "0.55rem", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                  <strong>Active Composition (wt%):</strong>{" "}
                  {Object.entries(activeAlloy.conditions.composition)
                    .filter(([, v]) => v > 0)
                    .sort((a, b) => b[1] - a[1])
                    .map(([k, v]) => `${k} ${v.toFixed(2)}`)
                    .join(" · ")}
                </div>
              </section>
            </div>

            <EvidencePanels
              alloy={activeAlloy}
              physicsModels={bundle.physics_audit.models}
              evidenceNote={bundle.disclaimers.evidence_separation}
            />
          </>
        )}

        {tab === "fair" && <FairTestingView bundle={bundle} />}
        {tab === "budget" && <ErrorBudgetView bundle={bundle} />}
        {tab === "protocol" && <ProtocolView alloy={activeAlloy} />}
      </main>

      <footer className="footer">
        <span>
          MATRIQ v{bundle.schema_version} · Headline corpus: {bundle.trust_report.data_and_leakage.rows} tests /{" "}
          {bundle.trust_report.data_and_leakage.distinct_alloys} distinct Ni-SX alloys (Liu 2020 + Taylor & Conduit 2023)
        </span>
        <span>
          Mode: <strong>{mode === "static" ? "Static Precomputed Bundle (Offline-Ready)" : "Live FastAPI Backend"}</strong>
        </span>
      </footer>
    </div>
  );
}

export default App;
