import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { Play, Pause, RotateCcw } from "lucide-react";
import type { AlloyCasePayload, CreepCurveData } from "../types";

interface Props {
  alloy: AlloyCasePayload;
  timeHours: number;
  maxTimeHours: number;
  isPlaying: boolean;
  onTimeChange: (t: number) => void;
  onTogglePlay: () => void;
  theme: "dark" | "light";
}

function interpCurve(curve: CreepCurveData | null, t: number): { strain: number; damage: number; ruptured: boolean } {
  if (!curve) return { strain: 0, damage: 0, ruptured: false };
  const ts = curve.time_h;
  const n = ts.length;
  if (n === 0) return { strain: 0, damage: 0, ruptured: false };
  const tEnd = ts[n - 1];
  if (t >= tEnd) {
    return {
      strain: curve.strain_total[n - 1],
      damage: curve.damage_omega[n - 1],
      ruptured: true,
    };
  }
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] <= t) lo = mid;
    else hi = mid;
  }
  const span = Math.max(ts[hi] - ts[lo], 1e-9);
  const w = Math.min(1, Math.max(0, (t - ts[lo]) / span));
  return {
    strain: curve.strain_total[lo] * (1 - w) + curve.strain_total[hi] * w,
    damage: curve.damage_omega[lo] * (1 - w) + curve.damage_omega[hi] * w,
    ruptured: false,
  };
}

export function heatColor(normT: number, damage: number, isCritical: boolean, ruptured: boolean): THREE.Color {
  if (ruptured && isCritical) return new THREE.Color("#ef4444");
  const base = new THREE.Color().setHSL(0.58 - normT * 0.56, 0.78, 0.45 + 0.12 * damage);
  if (isCritical) {
    base.lerp(new THREE.Color("#f97316"), 0.35 + 0.55 * damage);
  }
  return base;
}

export const BladeScene3D: React.FC<Props> = ({
  alloy,
  timeHours,
  maxTimeHours,
  isPlaying,
  onTimeChange,
  onTogglePlay,
  theme,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [webglFailed, setWebglFailed] = useState(false);

  const specs = React.useMemo(() => {
    const list: Array<{ key: string; label: string; targetH: number; curve: CreepCurveData }> = [];
    if (alloy.creep_curves.lab_truth && alloy.predictions.lab_truth_h !== null) {
      list.push({
        key: "lab_truth",
        label: "Lab Truth",
        targetH: alloy.predictions.lab_truth_h,
        curve: alloy.creep_curves.lab_truth,
      });
    }
    list.push({
      key: "first_model",
      label: "First Model (Unconstrained)",
      targetH: alloy.predictions.first_model_h,
      curve: alloy.creep_curves.first_model,
    });
    list.push({
      key: "matriq_fixed",
      label: "MATRIQ Fixed (Default)",
      targetH: alloy.predictions.matriq_fixed_h,
      curve: alloy.creep_curves.matriq_fixed,
    });
    return list;
  }, [alloy]);

  const cameraCtrlRef = useRef<{ theta: number; phi: number; dist: number; reset: () => void }>({
    theta: 0.32,
    phi: 1.25,
    dist: 6.8,
    reset: () => {},
  });

  const bladesRef = useRef<
    Array<{
      group: THREE.Group;
      slices: Array<{ mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; isCrit: boolean; normT: number; zNorm: number }>;
      critIdx: number;
    }>
  >([]);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);

  // Build scene on alloy or theme change
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      setWebglFailed(true);
      return;
    }

    setWebglFailed(false);
    const width = container.clientWidth || 640;
    const height = container.clientHeight || 360;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(theme === "dark" ? "#080d17" : "#e7eef7");
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    cameraRef.current = camera;

    const ambient = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(5, 8, 6);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
    rimLight.position.set(-5, 3, -4);
    scene.add(rimLight);

    const grid = new THREE.GridHelper(10, 20, theme === "dark" ? 0x2a3757 : 0xb8c6da, theme === "dark" ? 0x172033 : 0xd5dfec);
    grid.position.y = -1.65;
    scene.add(grid);

    const sections = alloy.blade_1d.sections;
    const temps = sections.map((s) => s.temperature_C);
    const minT = Math.min(...temps);
    const maxT = Math.max(...temps, minT + 1);
    const critIdx = alloy.blade_1d.summary.critical_section_idx;
    const nSec = sections.length;

    const spacing = specs.length === 3 ? 2.15 : 2.3;
    const startX = -0.5 * (specs.length - 1) * spacing;
    const totalHeight = 3.0;
    const sliceH = totalHeight / nSec;

    const builtBlades: typeof bladesRef.current = [];

    specs.forEach((sp, bIdx) => {
      const group = new THREE.Group();
      group.position.set(startX + bIdx * spacing, -1.5, 0);

      // Root dovetail pedestal
      const rootGeo = new THREE.BoxGeometry(0.95, 0.24, 0.42);
      const rootMat = new THREE.MeshStandardMaterial({
        color: theme === "dark" ? 0x334155 : 0x64748b,
        metalness: 0.55,
        roughness: 0.45,
      });
      const rootMesh = new THREE.Mesh(rootGeo, rootMat);
      rootMesh.position.y = -0.12;
      group.add(rootMesh);

      const slices: (typeof builtBlades)[number]["slices"] = [];
      for (let k = 0; k < nSec; k++) {
        const sec = sections[k];
        const chord = 0.72 * Math.sqrt(sec.area_ratio);
        const thick = 0.22 * (0.65 + 0.35 * sec.area_ratio);
        const geo = new THREE.BoxGeometry(chord, sliceH * 0.94, thick);
        const normT = (sec.temperature_C - minT) / (maxT - minT);
        const mat = new THREE.MeshStandardMaterial({
          color: heatColor(normT, 0, sec.is_critical, false),
          metalness: 0.35,
          roughness: 0.38,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.y = (k + 0.5) * sliceH;
        // Slight airfoil twist along span for 3D clarity
        mesh.rotation.y = 0.24 * sec.z_norm;
        group.add(mesh);
        slices.push({ mesh, mat, isCrit: sec.is_critical, normT, zNorm: sec.z_norm });
      }

      scene.add(group);
      builtBlades.push({ group, slices, critIdx });
    });
    bladesRef.current = builtBlades;

    const updateCamera = () => {
      const { theta, phi, dist } = cameraCtrlRef.current;
      camera.position.set(
        dist * Math.sin(phi) * Math.sin(theta),
        dist * Math.cos(phi) + 0.1,
        dist * Math.sin(phi) * Math.cos(theta)
      );
      camera.lookAt(0, 0, 0);
    };
    cameraCtrlRef.current.reset = () => {
      cameraCtrlRef.current.theta = 0.32;
      cameraCtrlRef.current.phi = 1.25;
      cameraCtrlRef.current.dist = 6.8;
      updateCamera();
      renderer.render(scene, camera);
    };
    updateCamera();
    renderer.render(scene, camera);

    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const dom = renderer.domElement;

    const onDown = (e: PointerEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      dom.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      cameraCtrlRef.current.theta -= dx * 0.008;
      cameraCtrlRef.current.phi = Math.max(0.35, Math.min(2.5, cameraCtrlRef.current.phi - dy * 0.008));
      updateCamera();
      renderer.render(scene, camera);
    };
    const onUp = () => {
      dragging = false;
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      cameraCtrlRef.current.dist = Math.max(3.6, Math.min(12.0, cameraCtrlRef.current.dist + e.deltaY * 0.004));
      updateCamera();
      renderer.render(scene, camera);
    };

    dom.addEventListener("pointerdown", onDown);
    dom.addEventListener("pointermove", onMove);
    dom.addEventListener("pointerup", onUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 360;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      renderer.render(scene, camera);
    };
    window.addEventListener("resize", onResize);

    return () => {
      window.removeEventListener("resize", onResize);
      dom.removeEventListener("pointerdown", onDown);
      dom.removeEventListener("pointermove", onMove);
      dom.removeEventListener("pointerup", onUp);
      dom.removeEventListener("wheel", onWheel);
      renderer.dispose();
    };
  }, [alloy, specs, theme]);

  // Update blade elongation, damage color & rupture separation on timeHours scrub
  useEffect(() => {
    const renderer = rendererRef.current;
    const scene = sceneRef.current;
    const camera = cameraRef.current;
    if (!renderer || !scene || !camera) return;

    const totalHeight = 3.0;
    const nSec = alloy.blade_1d.sections.length;
    const sliceH = totalHeight / nSec;

    specs.forEach((sp, bIdx) => {
      const blade = bladesRef.current[bIdx];
      if (!blade) return;
      const st = interpCurve(sp.curve, timeHours);
      // Illustrative exaggerated stretch (max +22% visual stretch at 15% creep strain)
      const stretchScale = 1.0 + st.strain * 1.45;
      blade.slices.forEach((sl, k) => {
        const gap = st.ruptured && k >= blade.critIdx ? 0.34 : 0.0;
        const tilt = st.ruptured && k >= blade.critIdx ? 0.18 : 0.0;
        sl.mesh.position.y = (k + 0.5) * sliceH * stretchScale + gap;
        sl.mesh.scale.y = stretchScale;
        sl.mesh.position.x = st.ruptured && k >= blade.critIdx ? 0.08 * (k - blade.critIdx + 1) * 0.08 : 0.0;
        sl.mesh.rotation.z = -tilt;
        sl.mat.color.copy(heatColor(sl.normT, st.damage, sl.isCrit, st.ruptured));
        sl.mat.emissive.setHex(sl.isCrit && (st.damage > 0.2 || st.ruptured) ? 0x551100 : 0x000000);
      });
    });

    renderer.render(scene, camera);
  }, [alloy, specs, timeHours]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
      <div className="blade-viewport">
        {webglFailed ? (
          <div style={{ padding: "1.5rem", textAlign: "center", fontSize: "0.84rem" }}>
            WebGL context unavailable in this browser; see quantitative 2D creep curves and 1D radial profile beside this panel.
          </div>
        ) : (
          <div ref={mountRef} style={{ width: "100%", height: "100%", cursor: "grab" }} aria-label="Interactive 3D turbine blade creep comparison" />
        )}
        <div
          style={{
            position: "absolute",
            left: "0.6rem",
            right: "0.6rem",
            bottom: "0.55rem",
            display: "grid",
            gridTemplateColumns: `repeat(${specs.length}, 1fr)`,
            gap: "0.4rem",
            pointerEvents: "none",
          }}
        >
          {specs.map((sp) => {
            const st = interpCurve(sp.curve, timeHours);
            return (
              <div
                key={sp.key}
                style={{
                  background: "rgba(11, 16, 27, 0.82)",
                  color: "#eef3fb",
                  border: `1px solid ${st.ruptured ? "#ef4444" : "#334155"}`,
                  borderRadius: "7px",
                  padding: "0.3rem 0.45rem",
                  fontSize: "0.71rem",
                  textAlign: "center",
                }}
              >
                <div style={{ fontWeight: 700 }}>{sp.label}</div>
                <div>
                  Life: <strong>{sp.targetH.toFixed(1)} h</strong> ·{" "}
                  <span style={{ color: st.ruptured ? "#f87171" : "#38bdf8" }}>
                    {st.ruptured ? "RUPTURED" : `ω=${st.damage.toFixed(2)}`}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="timeline-bar">
        <button type="button" className="icon-btn" onClick={onTogglePlay} aria-label={isPlaying ? "Pause creep timeline" : "Play creep timeline"}>
          {isPlaying ? <Pause size={14} /> : <Play size={14} />}
          {isPlaying ? "Pause" : "Simulate Creep"}
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(maxTimeHours, 1)}
          step={Math.max(maxTimeHours / 200, 0.1)}
          value={timeHours}
          onChange={(e) => onTimeChange(parseFloat(e.target.value))}
          aria-label="Creep test elapsed time in hours"
        />
        <span style={{ fontSize: "0.8rem", fontWeight: 600, minWidth: "110px", textAlign: "right" }}>
          t = {timeHours.toFixed(1)} / {maxTimeHours.toFixed(1)} h
        </span>
        <button
          type="button"
          className="icon-btn"
          onClick={() => cameraCtrlRef.current.reset()}
          aria-label="Reset 3D camera"
        >
          <RotateCcw size={13} /> Reset View
        </button>
      </div>
    </div>
  );
};
