import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { ArrowRight, SkipForward } from "lucide-react";
import { heatColor } from "./BladeScene3D";
import { getIntroStage, INTRO_TOTAL_DURATION_S, type IntroStageState } from "./introLogic";

interface Props {
  onComplete: () => void;
  initialDontShowAgain: boolean;
  onToggleDontShowAgain: (skip: boolean) => void;
  dataReady: boolean;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * (3 - 2 * t);
}

function lerpVec(a: THREE.Vector3, b: THREE.Vector3, t: number, out: THREE.Vector3): THREE.Vector3 {
  return out.set(
    a.x + (b.x - a.x) * t,
    a.y + (b.y - a.y) * t,
    a.z + (b.z - a.z) * t
  );
}

export const IntroSequence: React.FC<Props> = ({
  onComplete,
  initialDontShowAgain,
  onToggleDontShowAgain,
  dataReady,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [dontShowAgain, setDontShowAgain] = useState(initialDontShowAgain);
  const [webglFailed, setWebglFailed] = useState(false);
  const [stageState, setStageState] = useState<IntroStageState>(() => getIntroStage(0));
  const [elapsedSec, setElapsedSec] = useState(0);

  // Escape key skips immediately from any frame
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onComplete();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onComplete]);

  // Procedural Three.js scene + requestAnimationFrame timeline (~18.5 s)
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const disposableGeos: THREE.BufferGeometry[] = [];
    const disposableMats: THREE.Material[] = [];
    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      disposableGeos.push(g);
      return g;
    };
    const trackMat = <T extends THREE.Material>(m: T): T => {
      disposableMats.push(m);
      return m;
    };

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      setWebglFailed(true);
    }

    let rafId = 0;
    const startMs = performance.now();

    if (!renderer) {
      // Headless / no-WebGL fallback still progresses through stages cleanly
      const tickFallback = (now: number) => {
        const sec = (now - startMs) / 1000.0;
        setElapsedSec(sec);
        setStageState(getIntroStage(sec));
        if (sec < INTRO_TOTAL_DURATION_S + 0.25) {
          rafId = window.requestAnimationFrame(tickFallback);
        }
      };
      rafId = window.requestAnimationFrame(tickFallback);
      return () => window.cancelAnimationFrame(rafId);
    }

    setWebglFailed(false);
    const width = container.clientWidth || window.innerWidth || 1280;
    const height = container.clientHeight || window.innerHeight || 720;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#060b14");
    scene.fog = new THREE.FogExp2("#060b14", 0.015);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.05, 160);

    // Lighting
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.55));
    const sunLight = new THREE.DirectionalLight(0xffffff, 1.35);
    sunLight.position.set(12, 18, 10);
    scene.add(sunLight);
    const hotLight = new THREE.PointLight(0xf97316, 2.4, 8);
    scene.add(hotLight);
    const coolRim = new THREE.DirectionalLight(0x38bdf8, 0.75);
    coolRim.position.set(-8, 4, -6);
    scene.add(coolRim);

    // --- 1. Runway environment (low-poly tarmac & center dashes) ---
    const runwayGroup = new THREE.Group();
    const runwayMesh = new THREE.Mesh(
      trackGeo(new THREE.PlaneGeometry(14, 160)),
      trackMat(new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.9, metalness: 0.1 }))
    );
    runwayMesh.rotation.x = -Math.PI / 2;
    runwayMesh.position.set(0, -1.25, -45);
    runwayGroup.add(runwayMesh);

    const dashGeo = trackGeo(new THREE.BoxGeometry(0.28, 0.03, 2.2));
    const dashMat = trackMat(new THREE.MeshBasicMaterial({ color: 0x94a3b8 }));
    for (let z = 12; z >= -110; z -= 6.5) {
      const dash = new THREE.Mesh(dashGeo, dashMat);
      dash.position.set(0, -1.23, z);
      runwayGroup.add(dash);
    }
    const edgeMat = trackMat(new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
    const edgeGeo = trackGeo(new THREE.BoxGeometry(0.16, 0.12, 0.16));
    for (let z = 12; z >= -110; z -= 8) {
      for (const sx of [-5.2, 5.2]) {
        const marker = new THREE.Mesh(edgeGeo, edgeMat);
        marker.position.set(sx, -1.19, z);
        runwayGroup.add(marker);
      }
    }
    scene.add(runwayGroup);

    // --- 2. Procedural Twin-Engine Jet Aircraft (strictly low-poly primitives) ---
    const jetGroup = new THREE.Group();
    const hullMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.65, roughness: 0.32 }));
    const darkTrimMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.5, roughness: 0.45 }));
    const accentMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x0284c7, metalness: 0.4, roughness: 0.4 }));

    // Fuselage
    const fuselage = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.45, 0.42, 6.2, 16)), hullMat);
    fuselage.rotation.x = Math.PI / 2;
    jetGroup.add(fuselage);

    // Nose cone & cockpit canopy
    const nose = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.45, 1.4, 16)), hullMat);
    nose.rotation.x = -Math.PI / 2;
    nose.position.z = -3.8;
    jetGroup.add(nose);

    const canopy = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.48, 0.28, 1.1)), darkTrimMat);
    canopy.position.set(0, 0.38, -2.55);
    jetGroup.add(canopy);

    // Swept main wings
    const wingGeo = trackGeo(new THREE.BoxGeometry(3.2, 0.08, 1.15));
    const leftWing = new THREE.Mesh(wingGeo, hullMat);
    leftWing.position.set(-1.75, -0.08, 0.35);
    leftWing.rotation.y = 0.28;
    jetGroup.add(leftWing);

    const rightWing = new THREE.Mesh(wingGeo, hullMat);
    rightWing.position.set(1.75, -0.08, 0.35);
    rightWing.rotation.y = -0.28;
    jetGroup.add(rightWing);

    // Vertical tail & horizontal stabilizers
    const vStab = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.08, 1.15, 0.85)), accentMat);
    vStab.position.set(0, 0.62, 2.55);
    vStab.rotation.x = -0.25;
    jetGroup.add(vStab);

    const hStab = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.2, 0.06, 0.6)), hullMat);
    hStab.position.set(0, 0.1, 2.7);
    jetGroup.add(hStab);

    // Twin underwing turbofan nacelles (starboard nacelle at x = +1.35 hosts the fly-through hot section)
    const fanRotors: THREE.Group[] = [];
    const turbineStageGroup = new THREE.Group();
    const combustorRingMat = trackMat(
      new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.65, side: THREE.DoubleSide })
    );

    const starboardNacelleLocal = new THREE.Vector3(1.35, -0.32, -0.05);
    [-1.35, 1.35].forEach((nx, idx) => {
      const nac = new THREE.Group();
      nac.position.set(nx, -0.32, -0.05);

      // Outer cowling (open-ended cylinder so camera can fly cleanly inside)
      const cowl = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.32, 0.30, 1.65, 18, 1, true)),
        darkTrimMat
      );
      cowl.material.side = THREE.DoubleSide;
      cowl.rotation.x = Math.PI / 2;
      nac.add(cowl);

      // Intake lip ring
      const lip = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.32, 0.03, 10, 22)), hullMat);
      lip.position.z = -0.82;
      nac.add(lip);

      // Front fan rotor
      const fanGrp = new THREE.Group();
      fanGrp.position.z = -0.62;
      const fanHub = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.08, 0.22, 10)), hullMat);
      fanHub.rotation.x = -Math.PI / 2;
      fanGrp.add(fanHub);
      const bladeGeo = trackGeo(new THREE.BoxGeometry(0.04, 0.26, 0.015));
      for (let b = 0; b < 10; b++) {
        const ang = (b / 10) * Math.PI * 2;
        const bl = new THREE.Mesh(bladeGeo, hullMat);
        bl.position.set(Math.cos(ang) * 0.16, Math.sin(ang) * 0.16, 0);
        bl.rotation.z = ang + Math.PI / 2;
        bl.rotation.y = 0.35;
        fanGrp.add(bl);
      }
      nac.add(fanGrp);
      fanRotors.push(fanGrp);

      // Starboard engine interior: combustor glow ring + HPT blade ring (fly-through target)
      if (idx === 1) {
        const combRing = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.19, 0.045, 10, 24)), combustorRingMat);
        combRing.position.z = 0.18;
        nac.add(combRing);

        turbineStageGroup.position.set(0, 0, 0.48);
        const hptHub = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.09, 0.09, 0.18, 12)), darkTrimMat);
        hptHub.rotation.x = Math.PI / 2;
        turbineStageGroup.add(hptHub);

        const hptBladeGeo = trackGeo(new THREE.BoxGeometry(0.032, 0.16, 0.018));
        const hptBladeMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xfb923c, emissive: 0x7c2d12, metalness: 0.4, roughness: 0.3 }));
        for (let b = 0; b < 16; b++) {
          const ang = (b / 16) * Math.PI * 2;
          const bl = new THREE.Mesh(hptBladeGeo, hptBladeMat);
          bl.position.set(Math.cos(ang) * 0.16, Math.sin(ang) * 0.16, 0);
          bl.rotation.z = ang + Math.PI / 2;
          bl.rotation.y = -0.35;
          turbineStageGroup.add(bl);
        }
        nac.add(turbineStageGroup);
      }

      jetGroup.add(nac);
    });
    scene.add(jetGroup);

    // --- 3. Hero Single-Crystal Turbine Blade (25 slices reusing BladeScene3D.heatColor) ---
    const heroBladeGroup = new THREE.Group();
    const heroRoot = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.95, 0.24, 0.42)), darkTrimMat);
    heroRoot.position.y = -1.12;
    heroBladeGroup.add(heroRoot);

    const nSlices = 25;
    const totalH = 2.4;
    const sliceH = totalH / nSlices;
    const heroSlices: Array<{ mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; zNorm: number; isCrit: boolean }> = [];
    for (let k = 0; k < nSlices; k++) {
      const zNorm = k / (nSlices - 1);
      const areaRatio = 1.0 - 0.55 * zNorm;
      const chord = 0.68 * Math.sqrt(areaRatio);
      const thick = 0.21 * (0.65 + 0.35 * areaRatio);
      const normT = zNorm <= 0.68 ? Math.sin(0.5 * Math.PI * (zNorm / 0.68)) ** 1.4 : 1.0 - 0.26 * ((zNorm - 0.68) / 0.32);
      const isCrit = k === 9; // matches 37.5% span critical section geometry
      const mat = trackMat(
        new THREE.MeshStandardMaterial({
          color: heatColor(normT, 0, isCrit, false),
          metalness: 0.35,
          roughness: 0.35,
        })
      );
      const mesh = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(chord, sliceH * 0.94, thick)), mat);
      mesh.position.y = -1.0 + (k + 0.5) * sliceH;
      mesh.rotation.y = 0.24 * zNorm;
      heroBladeGroup.add(mesh);
      heroSlices.push({ mesh, mat, zNorm, isCrit });
    }
    heroBladeGroup.visible = false;
    scene.add(heroBladeGroup);

    // Camera targets
    const camPos = new THREE.Vector3();
    const lookAt = new THREE.Vector3();
    const tmpA = new THREE.Vector3();
    const tmpB = new THREE.Vector3();
    const tmpLookA = new THREE.Vector3();
    const tmpLookB = new THREE.Vector3();

    const animate = (nowMs: number) => {
      const sec = (nowMs - startMs) / 1000.0;
      setElapsedSec(sec);
      const currentStage = getIntroStage(sec);
      setStageState(currentStage);

      // Spool speed ramps smoothly during takeoff
      const spool = 0.25 + 0.75 * smoothstep(0.0, 3.2, sec);
      const spinAngle = sec * (8.0 + 18.0 * spool);
      fanRotors.forEach((f) => {
        f.rotation.z = spinAngle;
      });
      turbineStageGroup.rotation.z = -spinAngle * 0.8;

      if (sec < 9.5) {
        // Stages 1 & 2: Jet aircraft visible, runway receding, fly-through into starboard turbine
        jetGroup.visible = true;
        runwayGroup.visible = sec < 7.2;
        heroBladeGroup.visible = false;

        const climbT = smoothstep(1.8, 5.2, sec);
        const forwardDist = 4.0 * sec + 2.2 * sec * climbT;
        jetGroup.position.set(0, climbT * 6.5, -forwardDist);
        jetGroup.rotation.x = 0.20 * climbT * (1 - 0.55 * smoothstep(5.5, 9.0, sec));

        // World position of starboard nacelle
        const nacWorld = starboardNacelleLocal.clone().applyMatrix4(jetGroup.matrixWorld);
        hotLight.position.copy(nacWorld);

        if (sec < 5.0) {
          // Stage 1: Follow aircraft takeoff & climb from starboard-rear quarter
          const trackT = smoothstep(0.0, 5.0, sec);
          camPos.set(
            jetGroup.position.x + 5.8 - 2.6 * trackT,
            jetGroup.position.y + 1.6 + 1.1 * climbT,
            jetGroup.position.z + 7.2 - 3.0 * trackT
          );
          lookAt.copy(jetGroup.position);
        } else {
          // Stage 2: Smooth dive into starboard turbofan inlet toward HPT rotor
          const flyT = smoothstep(5.0, 9.3, sec);
          tmpA.set(jetGroup.position.x + 3.2, jetGroup.position.y + 2.5, jetGroup.position.z + 4.2);
          tmpB.copy(nacWorld).add(new THREE.Vector3(0.0, 0.0, 0.26));
          lerpVec(tmpA, tmpB, flyT, camPos);

          tmpLookA.copy(jetGroup.position);
          tmpLookB.copy(nacWorld).add(new THREE.Vector3(0.0, 0.0, 0.65));
          lerpVec(tmpLookA, tmpLookB, flyT, lookAt);
        }
      } else {
        // Stages 3-6: Hero single-crystal blade close-up with BladeScene3D heatColor sweep
        jetGroup.visible = false;
        runwayGroup.visible = false;
        heroBladeGroup.visible = true;
        heroBladeGroup.position.set(0, 0, 0);

        const heatSweep = smoothstep(9.5, 13.5, sec);
        const orbitAngle = 0.35 + (sec - 9.5) * 0.22;
        const radius = sec < 13.5 ? 3.8 - 0.4 * smoothstep(9.5, 12.5, sec) : 3.5;

        camPos.set(Math.sin(orbitAngle) * radius, 0.45, Math.cos(orbitAngle) * radius);
        lookAt.set(0, 0.15, 0);
        hotLight.position.set(1.2, 0.3, 1.5);

        heroSlices.forEach((sl) => {
          const localNormT = clamp01(
            sl.zNorm <= 0.68
              ? Math.sin(0.5 * Math.PI * (sl.zNorm / 0.68)) ** 1.4
              : 1.0 - 0.26 * ((sl.zNorm - 0.68) / 0.32)
          );
          const damage = heatSweep * 0.78;
          sl.mat.color.copy(heatColor(localNormT * heatSweep, damage, sl.isCrit, false));
          sl.mat.emissive.setHex(sl.isCrit && damage > 0.25 ? 0x551100 : 0x000000);
        });
      }

      camera.position.copy(camPos);
      camera.lookAt(lookAt);
      renderer!.render(scene, camera);

      rafId = window.requestAnimationFrame(animate);
    };

    rafId = window.requestAnimationFrame(animate);

    const onResize = () => {
      if (!container || !renderer) return;
      const w = container.clientWidth || window.innerWidth || 1280;
      const h = container.clientHeight || window.innerHeight || 720;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      disposableGeos.forEach((g) => g.dispose());
      disposableMats.forEach((m) => m.dispose());
      renderer?.dispose();
    };
  }, []);

  const handleCheckbox = (checked: boolean) => {
    setDontShowAgain(checked);
    onToggleDontShowAgain(checked);
  };

  return (
    <div className="intro-overlay" role="dialog" aria-modal="true" aria-label="MATRIQ Visual Introduction">
      <div className="intro-canvas-wrap">
        {webglFailed ? (
          <div className="intro-webgl-fallback">
            <span>MATRIQ Procedural Turbine Stage Preview (WebGL unavailable in this environment)</span>
          </div>
        ) : (
          <div ref={mountRef} style={{ width: "100%", height: "100%" }} />
        )}
      </div>

      {/* Top HUD: Always visible from the very first frame */}
      <div className="intro-hud-top">
        <label className="intro-checkbox-label">
          <input
            type="checkbox"
            data-testid="intro-dont-show-checkbox"
            checked={dontShowAgain}
            onChange={(e) => handleCheckbox(e.target.checked)}
          />
          <span>Don&apos;t show intro again</span>
        </label>

        <button
          type="button"
          className="intro-skip-btn"
          data-testid="intro-skip-btn"
          onClick={onComplete}
          aria-label="Skip intro sequence"
        >
          <SkipForward size={15} /> Skip Intro
        </button>
      </div>

      {/* Center Storyboard Overlays (Title at ~13.5s, Problem Statement at ~15.8s, Enter button at ~18.0s) */}
      <div className="intro-center-stage">
        {stageState.showTitle && (
          <div className="intro-text-card">
            <h1 className="intro-title">MATRIQ</h1>
            <p className="intro-tagline">
              Metallurgy-Audited Machine Learning &amp; Reduced-Order Virtual Creep-Test Lab for Ni-Based Single-Crystal Superalloys
            </p>
            {stageState.showProblem && (
              <p className="intro-problem">
                Reliable creep rupture prediction is central to screening single-crystal nickel superalloy turbine blades — auditing ML models against metallurgy and calibrated uncertainty reveals where predictions can and cannot be trusted.
              </p>
            )}
            {stageState.showEnterButton && (
              <div style={{ marginTop: "0.75rem" }}>
                <button
                  type="button"
                  className="intro-enter-btn"
                  data-testid="intro-enter-btn"
                  onClick={onComplete}
                >
                  Enter the Lab <ArrowRight size={16} />
                </button>
                {!dataReady && (
                  <div className="intro-bg-note">Loading precomputed dashboard data in background...</div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom Stage Indicator & Progress Bar */}
      <div className="intro-hud-bottom">
        <div className="intro-stage-meta">
          <span>{stageState.label}</span>
          <span>
            {Math.min(elapsedSec, INTRO_TOTAL_DURATION_S).toFixed(1)}s / {INTRO_TOTAL_DURATION_S.toFixed(1)}s
          </span>
        </div>
        <div className="intro-progress-track">
          <div className="intro-progress-fill" style={{ width: `${(stageState.progress * 100).toFixed(1)}%` }} />
        </div>
      </div>
    </div>
  );
};
