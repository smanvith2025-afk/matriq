import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { BokehPass } from "three/examples/jsm/postprocessing/BokehPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { ArrowRight, SkipForward } from "lucide-react";
import { heatColor } from "./BladeScene3D";
import { createCastMetalTextures } from "./introMaterials";
import {
  detectInitialQualityTier,
  evaluateQualityTier,
  getIntroStage,
  INTRO_TOTAL_DURATION_S,
  type IntroStageState,
  type QualityTier,
} from "./introLogic";

interface Props {
  onComplete: () => void;
  initialDontShowAgain: boolean;
  onToggleDontShowAgain: (skip: boolean) => void;
  dataReady: boolean;
}

const EntryMotionShader = {
  uniforms: {
    tDiffuse: { value: null },
    uBlur: { value: 0.0 },
    uVignette: { value: 0.28 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uBlur;
    uniform float uVignette;
    varying vec2 vUv;
    void main() {
      vec2 dir = vUv - vec2(0.5);
      vec4 col = texture2D(tDiffuse, vUv);
      if (uBlur > 0.001) {
        vec4 acc = col * 0.32;
        acc += texture2D(tDiffuse, vUv - dir * uBlur * 0.35) * 0.22;
        acc += texture2D(tDiffuse, vUv - dir * uBlur * 0.70) * 0.16;
        acc += texture2D(tDiffuse, vUv + dir * uBlur * 0.35) * 0.18;
        acc += texture2D(tDiffuse, vUv + dir * uBlur * 0.70) * 0.12;
        col = acc;
      }
      float r = length(dir) * 1.4142;
      float vig = 1.0 - uVignette * smoothstep(0.45, 1.15, r);
      gl_FragColor = vec4(col.rgb * vig, col.a);
    }
  `,
};

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * (3 - 2 * t);
}

function smootherstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * t * (t * (t * 6 - 15) + 10);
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
  const [qualityTier, setQualityTier] = useState<QualityTier>("high");
  const [perfSummary, setPerfSummary] = useState<{
    rendererName: string;
    initialTier: QualityTier;
    currentTier: QualityTier;
    fallbackEvents: number;
    frameCount: number;
    meanFps: number;
    p50Ms: number;
    p95Ms: number;
  } | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onComplete();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onComplete]);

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
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    } catch {
      setWebglFailed(true);
    }

    let rafId = 0;
    const startMs = performance.now();

    if (!renderer) {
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

    // Inspect GPU renderer string for upfront software-WebGL detection
    let rendererName = "unknown";
    try {
      const gl = renderer.getContext();
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      if (dbg) {
        rendererName = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "unknown");
      } else {
        rendererName = String(gl.getParameter(gl.RENDERER) || "unknown");
      }
    } catch {
      rendererName = "unknown";
    }

    let currentTier: QualityTier = detectInitialQualityTier(rendererName);
    setQualityTier(currentTier);

    const maxDpr = currentTier === "high" ? Math.min(window.devicePixelRatio || 1, 1.75) : 1;
    renderer.setSize(width, height);
    renderer.setPixelRatio(maxDpr);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#050912");
    scene.fog = new THREE.FogExp2("#050912", 0.012);

    // PBR Environment lighting for realistic metallic blade specular highlights
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envRT.texture;
    roomEnv.dispose();

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.04, 180);

    // Scene lighting: cool exterior sky/rim + progressive warm amber/orange hot-section lighting
    const ambientLight = new THREE.AmbientLight(0xcbd5e1, 0.42);
    scene.add(ambientLight);
    const keyLight = new THREE.DirectionalLight(0xe2e8f0, 1.35);
    keyLight.position.set(10, 16, 12);
    scene.add(keyLight);
    const coolIntakeLight = new THREE.PointLight(0x38bdf8, 1.6, 9);
    coolIntakeLight.position.set(1.65, -0.35, -2.1);
    scene.add(coolIntakeLight);
    const combustorLight = new THREE.PointLight(0xff7a1a, 0.4, 7.5);
    combustorLight.position.set(1.65, -0.25, 0.55);
    scene.add(combustorLight);
    const bladeRimLight = new THREE.PointLight(0xffedd5, 0.0, 5.5);
    bladeRimLight.position.set(2.35, 0.45, 1.55);
    scene.add(bladeRimLight);

    // --- 1. Continuous Scrolling Runway Environment (jet climbs smoothly out of tarmac) ---
    const runwayGroup = new THREE.Group();
    const tarmac = new THREE.Mesh(
      trackGeo(new THREE.PlaneGeometry(24, 240)),
      trackMat(new THREE.MeshStandardMaterial({ color: 0x0e1523, roughness: 0.88, metalness: 0.12 }))
    );
    tarmac.rotation.x = -Math.PI / 2;
    tarmac.position.set(0, -1.55, -20);
    runwayGroup.add(tarmac);

    const dashGeo = trackGeo(new THREE.BoxGeometry(0.28, 0.03, 2.4));
    const dashMat = trackMat(new THREE.MeshBasicMaterial({ color: 0x94a3b8 }));
    const edgeGeo = trackGeo(new THREE.BoxGeometry(0.18, 0.12, 0.18));
    const edgeMat = trackMat(new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
    for (let z = 30; z >= -130; z -= 6.5) {
      const dash = new THREE.Mesh(dashGeo, dashMat);
      dash.position.set(0, -1.53, z);
      runwayGroup.add(dash);
      for (const sx of [-6.0, 6.0]) {
        const mk = new THREE.Mesh(edgeGeo, edgeMat);
        mk.position.set(sx, -1.49, z);
        runwayGroup.add(mk);
      }
    }
    scene.add(runwayGroup);

    // --- 2. Generic Stylized Twin-Engine Jet (purely procedural primitives) ---
    const jetGroup = new THREE.Group();
    const hullMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.72, roughness: 0.30 }));
    const trimMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.55, roughness: 0.45 }));
    const tailMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x0284c7, metalness: 0.45, roughness: 0.35 }));

    const fuselage = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.46, 0.42, 6.4, 18)), hullMat);
    fuselage.rotation.x = Math.PI / 2;
    jetGroup.add(fuselage);

    const nose = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.46, 1.45, 18)), hullMat);
    nose.rotation.x = -Math.PI / 2;
    nose.position.z = -3.9;
    jetGroup.add(nose);

    const canopy = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.50, 0.26, 1.15)), trimMat);
    canopy.position.set(0, 0.38, -2.55);
    jetGroup.add(canopy);

    const wingGeo = trackGeo(new THREE.BoxGeometry(3.4, 0.08, 1.2));
    const lWing = new THREE.Mesh(wingGeo, hullMat);
    lWing.position.set(-1.85, -0.08, 0.30);
    lWing.rotation.y = 0.26;
    jetGroup.add(lWing);

    const rWing = new THREE.Mesh(wingGeo, hullMat);
    rWing.position.set(1.85, -0.08, 0.30);
    rWing.rotation.y = -0.26;
    jetGroup.add(rWing);

    const vStab = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.08, 1.2, 0.9)), tailMat);
    vStab.position.set(0, 0.65, 2.65);
    vStab.rotation.x = -0.24;
    jetGroup.add(vStab);

    const hStab = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.3, 0.06, 0.62)), hullMat);
    hStab.position.set(0, 0.12, 2.75);
    jetGroup.add(hStab);

    // Starboard nacelle centered at (1.65, -0.35, 0) with open fly-through duct + hot section
    const starboardCowlMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x263348,
        metalness: 0.72,
        roughness: 0.35,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 1.0,
      })
    );
    const innerLinerMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        emissive: 0x000000,
        metalness: 0.65,
        roughness: 0.5,
        side: THREE.BackSide,
        transparent: true,
        opacity: 0.95,
      })
    );
    const combustorRingMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x7c2d12,
        emissive: 0xff6b00,
        emissiveIntensity: 0.25,
        roughness: 0.35,
        metalness: 0.5,
      })
    );

    const fanRotors: THREE.Group[] = [];
    const hptRotorGroup = new THREE.Group();
    const peripheralBladeMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x94a3b8,
        emissive: 0x7c2d12,
        emissiveIntensity: 0.25,
        metalness: 0.75,
        roughness: 0.32,
        transparent: true,
        opacity: 1.0,
      })
    );

    // Procedural PBR cast-metal textures (intro blade ONLY; dashboard BladeScene3D untouched)
    const castMetal = createCastMetalTextures(256);

    // Hero 25-slice tapered single-crystal turbine blade positioned inside the HPT stage at x=1.65, y=-0.35, z=+1.15
    const heroBladeGroup = new THREE.Group();
    heroBladeGroup.position.set(1.65, -0.35, 1.15);

    const heroRootMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughnessMap: castMetal.roughnessMap,
        metalnessMap: castMetal.metalnessMap,
        normalMap: castMetal.normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        metalness: 0.92,
        roughness: 0.55,
      })
    );
    const heroRoot = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.24, 0.08, 0.14)), heroRootMat);
    heroRoot.position.y = 0.09;
    heroBladeGroup.add(heroRoot);

    const nSlices = 25;
    const heroBladeHeight = 0.42;
    const heroSliceH = heroBladeHeight / nSlices;
    const heroSlices: Array<{
      mat: THREE.MeshStandardMaterial;
      zNorm: number;
      normT: number;
      isCrit: boolean;
    }> = [];
    const metalBaseColor = new THREE.Color(0x9aa6b8);

    for (let k = 0; k < nSlices; k++) {
      const zNorm = k / (nSlices - 1);
      const areaRatio = 1.0 - 0.55 * zNorm;
      const chord = 0.14 * Math.sqrt(areaRatio);
      const thick = 0.044 * (0.65 + 0.35 * areaRatio);
      const normT =
        zNorm <= 0.68
          ? Math.sin(0.5 * Math.PI * (zNorm / 0.68)) ** 1.4
          : 1.0 - 0.26 * ((zNorm - 0.68) / 0.32);
      const isCrit = k === 9;
      const mat = trackMat(
        new THREE.MeshStandardMaterial({
          color: metalBaseColor.clone(),
          roughnessMap: castMetal.roughnessMap,
          metalnessMap: castMetal.metalnessMap,
          normalMap: castMetal.normalMap,
          normalScale: new THREE.Vector2(0.9, 0.9),
          metalness: 0.94,
          roughness: 0.58,
          emissive: new THREE.Color(0x000000),
          emissiveIntensity: 0.0,
          envMapIntensity: 1.25,
        })
      );
      const sliceMesh = new THREE.Mesh(
        trackGeo(new THREE.BoxGeometry(chord, heroSliceH * 0.95, thick)),
        mat
      );
      sliceMesh.position.y = 0.13 + (k + 0.5) * heroSliceH;
      sliceMesh.rotation.y = 0.24 * zNorm;
      heroBladeGroup.add(sliceMesh);
      heroSlices.push({ mat, zNorm, normT, isCrit });
    }
    jetGroup.add(heroBladeGroup);

    // Build Port (-1.65) and Starboard (+1.65) generic nacelles
    [-1.65, 1.65].forEach((nx, idx) => {
      const nac = new THREE.Group();
      nac.position.set(nx, -0.35, 0.0);
      const isStarboard = idx === 1;

      const cowlGeo = trackGeo(new THREE.CylinderGeometry(0.56, 0.50, 3.6, 24, 1, true));
      const cowl = new THREE.Mesh(cowlGeo, isStarboard ? starboardCowlMat : trimMat);
      cowl.rotation.x = Math.PI / 2;
      nac.add(cowl);

      if (isStarboard) {
        const liner = new THREE.Mesh(
          trackGeo(new THREE.CylinderGeometry(0.53, 0.47, 3.55, 22, 1, true)),
          innerLinerMat
        );
        liner.rotation.x = Math.PI / 2;
        nac.add(liner);
      }

      const lip = new THREE.Mesh(
        trackGeo(new THREE.TorusGeometry(0.56, 0.045, 12, 26)),
        isStarboard ? starboardCowlMat : hullMat
      );
      lip.position.z = -1.80;
      nac.add(lip);

      // Front fan rotor at z = -1.45
      const fanGrp = new THREE.Group();
      fanGrp.position.z = -1.45;
      const spinner = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.11, 0.30, 14)), hullMat);
      spinner.rotation.x = -Math.PI / 2;
      spinner.position.z = -0.10;
      fanGrp.add(spinner);

      const fanBladeGeo = trackGeo(new THREE.BoxGeometry(0.055, 0.42, 0.014));
      for (let b = 0; b < 12; b++) {
        const ang = (b / 12) * Math.PI * 2;
        const bl = new THREE.Mesh(fanBladeGeo, hullMat);
        bl.position.set(Math.cos(ang) * 0.28, Math.sin(ang) * 0.28, 0);
        bl.rotation.z = ang + Math.PI / 2;
        bl.rotation.y = 0.36;
        fanGrp.add(bl);
      }
      nac.add(fanGrp);
      fanRotors.push(fanGrp);

      // Internal stages inside starboard fly-through engine
      if (isStarboard) {
        // Two compressor stator vane rings
        [-0.70, -0.08].forEach((cz) => {
          const ring = new THREE.Mesh(
            trackGeo(new THREE.TorusGeometry(0.45, 0.025, 8, 22)),
            peripheralBladeMat
          );
          ring.position.z = cz;
          nac.add(ring);
        });

        // Glowing annular combustor ring
        const combRing = new THREE.Mesh(
          trackGeo(new THREE.TorusGeometry(0.36, 0.055, 12, 28)),
          combustorRingMat
        );
        combRing.position.z = 0.55;
        nac.add(combRing);

        // HPT rotor hub + 15 peripheral blades (Hero blade stands upright at k=0 slot)
        hptRotorGroup.position.set(0, 0, 1.15);
        const hptHub = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.13, 0.13, 0.22, 16)), trimMat);
        hptHub.rotation.x = Math.PI / 2;
        hptRotorGroup.add(hptHub);

        const pBladeGeo = trackGeo(new THREE.BoxGeometry(0.04, 0.30, 0.02));
        for (let b = 1; b < 16; b++) {
          const ang = (b / 16) * Math.PI * 2 + Math.PI / 2;
          const bl = new THREE.Mesh(pBladeGeo, peripheralBladeMat);
          bl.position.set(Math.cos(ang) * 0.28, Math.sin(ang) * 0.28, 0);
          bl.rotation.z = ang + Math.PI / 2;
          bl.rotation.y = -0.35;
          hptRotorGroup.add(bl);
        }
        nac.add(hptRotorGroup);
      }

      jetGroup.add(nac);
    });
    scene.add(jetGroup);

    // --- 3. Subtle 3D Airflow Speed Streaks inside Starboard Intake Tunnel ---
    const streakCount = 48;
    const streakPositions = new Float32Array(streakCount * 6);
    const streakSeeds: Array<{ ang: number; r: number; z0: number; speed: number; len: number }> = [];
    for (let i = 0; i < streakCount; i++) {
      const ang = (i / streakCount) * Math.PI * 2 + (i % 3) * 0.4;
      const r = 0.18 + ((i * 37) % 100) / 100 * 0.26;
      const z0 = -2.2 + ((i * 53) % 100) / 100 * 3.6;
      streakSeeds.push({ ang, r, z0, speed: 6.0 + (i % 5) * 1.4, len: 0.28 + (i % 3) * 0.12 });
    }
    const streakGeo = trackGeo(new THREE.BufferGeometry());
    streakGeo.setAttribute("position", new THREE.BufferAttribute(streakPositions, 3));
    const streakMat = trackMat(
      new THREE.LineBasicMaterial({ color: 0xfdba74, transparent: true, opacity: 0.0 })
    );
    const speedLines = new THREE.LineSegments(streakGeo, streakMat);
    jetGroup.add(speedLines);

    // --- 4. Continuous Eased Camera Spline & Focal Target Spline (ZERO cuts) ---
    const camSpline = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(-3.8, 1.35, 6.4),   // u=0.00: wide exterior runway launch
        new THREE.Vector3(3.8, 1.35, 4.9),    // u=0.14: sweeping starboard chase during climb
        new THREE.Vector3(3.0, 0.35, -3.7),   // u=0.30: sweeping ahead of starboard intake
        new THREE.Vector3(1.70, -0.18, -2.35),// u=0.42: locked onto intake opening
        new THREE.Vector3(1.65, -0.18, -0.45),// u=0.55: plunging past fan & compressor
        new THREE.Vector3(1.65, -0.05, 0.58), // u=0.66: hot section combustor entry
        new THREE.Vector3(2.22, 0.22, 0.86),  // u=0.77: close-up pivot onto hero PBR blade
        new THREE.Vector3(2.02, 0.38, 1.72),  // u=0.89: orbiting glowing cast-metal blade
        new THREE.Vector3(1.16, 0.30, 1.72),  // u=1.00: title / problem / Enter settle
      ],
      false,
      "centripetal",
      0.5
    );

    const lookSpline = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(0.0, 0.0, -0.4),    // u=0.00: full aircraft
        new THREE.Vector3(0.4, -0.05, -0.5),  // u=0.14: aircraft climbing
        new THREE.Vector3(1.65, -0.35, -1.45),// u=0.30: starboard intake fan
        new THREE.Vector3(1.65, -0.25, -0.15),// u=0.42: inside intake duct
        new THREE.Vector3(1.65, -0.10, 0.85), // u=0.55: combustor -> HPT stage
        new THREE.Vector3(1.65, 0.32, 1.15),  // u=0.66: hero turbine blade
        new THREE.Vector3(1.65, 0.33, 1.15),  // u=0.77: hero blade mid-span
        new THREE.Vector3(1.65, 0.33, 1.15),  // u=0.89: hero blade close-up
        new THREE.Vector3(1.65, 0.33, 1.15),  // u=1.00: hero blade settle
      ],
      false,
      "centripetal",
      0.5
    );

    // --- 5. Post-Processing Pipeline (Render + Dynamic Bokeh DOF + Bloom + Entry Motion Blur) ---
    const composer = new EffectComposer(renderer);
    const renderPass = new RenderPass(scene, camera);
    composer.addPass(renderPass);

    const bokehPass = new BokehPass(scene, camera, {
      focus: 6.0,
      aperture: 0.00018,
      maxblur: 0.007,
    });
    bokehPass.enabled = currentTier === "high";
    const bokehUniforms = bokehPass.uniforms as Record<string, THREE.IUniform>;
    composer.addPass(bokehPass);

    const bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.22, 0.48, 0.68);
    composer.addPass(bloomPass);

    const motionPass = new ShaderPass(EntryMotionShader);
    composer.addPass(motionPass);

    const outputPass = new OutputPass();
    composer.addPass(outputPass);

    const camPos = new THREE.Vector3();
    const lookAt = new THREE.Vector3();
    const tmpHeat = new THREE.Color();

    // Rolling FPS monitor state for graceful degradation
    const allDeltasMs: number[] = [];
    const windowDeltasMs: number[] = [];
    let lastFrameMs = performance.now();
    let lastEvalMs = performance.now();
    let fallbackEvents = 0;

    const animate = (nowMs: number) => {
      const sec = (nowMs - startMs) / 1000.0;
      const dtMs = Math.max(0.5, nowMs - lastFrameMs);
      lastFrameMs = nowMs;

      allDeltasMs.push(dtMs);
      windowDeltasMs.push(dtMs);
      if (windowDeltasMs.length > 24) windowDeltasMs.shift();

      if (sec > 0.8 && nowMs - lastEvalMs > 600) {
        lastEvalMs = nowMs;
        const nextTier = evaluateQualityTier(windowDeltasMs, currentTier);
        if (nextTier !== currentTier) {
          currentTier = nextTier;
          fallbackEvents += 1;
          setQualityTier(nextTier);
          if (nextTier === "reduced") {
            bokehPass.enabled = false;
            renderer!.setPixelRatio(1);
            composer.setPixelRatio(1);
          } else if (nextTier === "minimal") {
            bokehPass.enabled = false;
            renderer!.setPixelRatio(1);
          }
          windowDeltasMs.length = 0;
        }
      }

      setElapsedSec(sec);
      setStageState(getIntroStage(sec));

      // Monotone smooth timeline mapping t(0..18.5) -> spline parameter u(0..1)
      // Segment anchors chosen so takeoff ~5s, fly-through ~4.5s, close-up & reveal ~9s
      let u = 0;
      if (sec < 5.0) {
        u = 0.30 * smootherstep(0.0, 5.0, sec);
      } else if (sec < 9.5) {
        u = 0.30 + 0.38 * smoothstep(5.0, 9.5, sec);
      } else if (sec < 13.5) {
        u = 0.68 + 0.21 * smootherstep(9.5, 13.5, sec);
      } else {
        u = 0.89 + 0.11 * smootherstep(13.5, INTRO_TOTAL_DURATION_S, sec);
      }
      u = clamp01(u);

      camSpline.getPointAt(u, camPos);
      lookSpline.getPointAt(u, lookAt);

      // Aircraft subtle pitch climb + continuous scrolling runway below during Stages 1-2
      const climbFrac = smootherstep(1.6, 5.4, sec);
      jetGroup.rotation.x = 0.17 * climbFrac * (1 - 0.65 * smoothstep(5.2, 8.8, sec));
      const runwayRollZ = (sec * 16.0) % 13.0;
      runwayGroup.position.set(0, -climbFrac * 18.0, runwayRollZ);
      runwayGroup.visible = sec < 6.4;

      // Fan spin & rotor alignment before close-up
      const spool = 0.25 + 0.75 * smoothstep(0.0, 3.0, sec);
      const fanSpin = sec * (8.0 + 18.0 * spool);
      fanRotors.forEach((f) => {
        f.rotation.z = fanSpin;
      });
      hptRotorGroup.rotation.z = -fanSpin * 0.7;

      // Progressive interior warming (cool intake -> amber combustor -> bright glowing hot section)
      const heatRamp = smoothstep(5.2, 9.8, sec);
      const bladeFadeFrac = smoothstep(9.2, 10.6, sec);
      coolIntakeLight.intensity = 1.8 * (1 - 0.85 * heatRamp);
      combustorLight.intensity = 0.4 + 4.8 * heatRamp;
      bladeRimLight.intensity = 2.6 * bladeFadeFrac;
      combustorRingMat.emissiveIntensity = 0.3 + 2.4 * heatRamp;
      innerLinerMat.emissive.setRGB(0.28 * heatRamp, 0.08 * heatRamp, 0.01 * heatRamp);
      innerLinerMat.emissiveIntensity = 0.8 * heatRamp;

      // Outer starboard casing and peripheral blades fade softly once camera enters close-up so blade view is unobstructed
      starboardCowlMat.opacity = 1.0 - 0.92 * bladeFadeFrac;
      innerLinerMat.opacity = 0.95 * (1.0 - 0.92 * bladeFadeFrac);
      peripheralBladeMat.opacity = 1.0 - 0.82 * bladeFadeFrac;

      // Entry motion blur + speed streaks pulse during intake plunge (t = 6.0..9.0 s)
      const plungePulse = Math.sin(clamp01((sec - 5.8) / 3.2) * Math.PI);
      const entryIntensity = sec >= 5.8 && sec <= 9.0 ? plungePulse : 0.0;
      motionPass.uniforms["uBlur"].value = entryIntensity * 0.032;
      streakMat.opacity = entryIntensity * 0.58;
      if (entryIntensity > 0.01) {
        const posAttr = streakGeo.getAttribute("position") as THREE.BufferAttribute;
        for (let i = 0; i < streakCount; i++) {
          const s = streakSeeds[i];
          const zHead = ((s.z0 + sec * s.speed + 2.2) % 3.8) - 2.2;
          const x = 1.65 + Math.cos(s.ang) * s.r;
          const y = -0.35 + Math.sin(s.ang) * s.r;
          const idx = i * 6;
          streakPositions[idx] = x;
          streakPositions[idx + 1] = y;
          streakPositions[idx + 2] = zHead;
          streakPositions[idx + 3] = x;
          streakPositions[idx + 4] = y;
          streakPositions[idx + 5] = zHead + s.len;
        }
        posAttr.needsUpdate = true;
      }

      // Dynamic camera FOV swell on intake entry + subtle close-up tightening
      const targetFov = 46 + 8 * entryIntensity - 6 * bladeFadeFrac;
      if (Math.abs(camera.fov - targetFov) > 0.05) {
        camera.fov = targetFov;
        camera.updateProjectionMatrix();
      }

      // Hero PBR cast-metal blade thermal sweep (Stages 3-6, reusing BladeScene3D.heatColor + emissive incandescence)
      const thermalSweep = smoothstep(9.6, 13.4, sec);
      bloomPass.strength = 0.18 + 0.30 * heatRamp + 0.34 * thermalSweep;
      heroSlices.forEach((sl) => {
        if (thermalSweep <= 0.001) {
          sl.mat.color.copy(metalBaseColor);
          sl.mat.emissive.setRGB(0, 0, 0);
          sl.mat.emissiveIntensity = 0.0;
        } else {
          const damage = thermalSweep * 0.80;
          tmpHeat.copy(heatColor(sl.normT * thermalSweep, damage, sl.isCrit, false));
          sl.mat.color.copy(metalBaseColor).lerp(tmpHeat, 0.72 * thermalSweep);
          sl.mat.emissive.copy(tmpHeat);
          sl.mat.emissiveIntensity = (0.35 + 1.05 * sl.normT) * thermalSweep;
        }
      });

      camera.position.copy(camPos);
      camera.lookAt(lookAt);

      // Update dynamic Bokeh focus distance directly onto focal point
      if (bokehPass.enabled) {
        const focalDist = Math.max(0.35, camera.position.distanceTo(lookAt));
        bokehUniforms["focus"].value = focalDist;
        bokehUniforms["aperture"].value = sec >= 9.0 ? 0.00024 : 0.00014;
      }

      if (currentTier === "minimal") {
        renderer!.render(scene, camera);
      } else {
        composer.render();
      }

      // Export runtime FPS diagnostics on window and update compact bottom HUD every ~0.5 s
      if (allDeltasMs.length >= 4) {
        const sorted = [...allDeltasMs].sort((a, b) => a - b);
        const sum = allDeltasMs.reduce((acc, v) => acc + v, 0);
        const meanMs = sum / allDeltasMs.length;
        const perfObj = {
          rendererName,
          initialTier: detectInitialQualityTier(rendererName),
          currentTier,
          fallbackEvents,
          frameCount: allDeltasMs.length,
          meanFps: Number((1000 / Math.max(meanMs, 0.1)).toFixed(1)),
          p50Ms: Number(sorted[Math.floor(sorted.length * 0.5)].toFixed(2)),
          p95Ms: Number(sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))].toFixed(2)),
        };
        (window as unknown as Record<string, unknown>).__MATRIQ_INTRO_PERF__ = perfObj;
        if (allDeltasMs.length % 15 === 0) {
          setPerfSummary(perfObj);
        }
      }

      rafId = window.requestAnimationFrame(animate);
    };

    rafId = window.requestAnimationFrame(animate);

    const onResize = () => {
      if (!container || !renderer) return;
      const w = container.clientWidth || window.innerWidth || 1280;
      const h = container.clientHeight || window.innerHeight || 720;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      bokehUniforms["aspect"].value = camera.aspect;
      renderer.setSize(w, h);
      composer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      castMetal.dispose();
      envRT.dispose();
      pmrem.dispose();
      composer.dispose();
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
          <span
            data-testid="intro-perf-hud"
            data-perf={perfSummary ? JSON.stringify(perfSummary) : ""}
          >
            {stageState.label} · GFX: {qualityTier}
            {perfSummary ? ` (${perfSummary.meanFps} FPS · p50 ${perfSummary.p50Ms}ms · p95 ${perfSummary.p95Ms}ms)` : ""}
          </span>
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
