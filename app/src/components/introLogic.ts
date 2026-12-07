export const INTRO_TOTAL_DURATION_S = 18.5;
export const INTRO_STORAGE_KEY = "matriq_skip_intro";

export type IntroStageId =
  | "takeoff"
  | "flythrough"
  | "blade_closeup"
  | "title"
  | "problem"
  | "ready";

export interface IntroStageState {
  id: IntroStageId;
  label: string;
  progress: number;
  showTitle: boolean;
  showProblem: boolean;
  showEnterButton: boolean;
}

export interface IntroVisibilityInput {
  reducedMotion: boolean;
  search: string;
  storedSkip: string | null;
}

/** Determine whether the optional intro sequence should be shown on initial load. */
export function shouldShowIntro(opts: IntroVisibilityInput): boolean {
  if (opts.reducedMotion) {
    return false;
  }
  const params = new URLSearchParams(opts.search);
  const skipParam = params.get("skipIntro");
  const noIntroParam = params.get("noIntro");
  const introParam = params.get("intro");
  if (skipParam === "1" || skipParam === "true" || noIntroParam === "1" || introParam === "0") {
    return false;
  }
  if (introParam === "1") {
    return true;
  }
  if (opts.storedSkip === "true") {
    return false;
  }
  return true;
}

/** Map elapsed intro seconds (0..18.5+) to stage metadata and overlay visibility. */
export function getIntroStage(elapsedSec: number): IntroStageState {
  const t = Math.max(0, elapsedSec);
  const progress = Math.min(1, t / INTRO_TOTAL_DURATION_S);

  if (t < 5.0) {
    return {
      id: "takeoff",
      label: "1 / 5 · Twin-Engine Jet Takeoff",
      progress,
      showTitle: false,
      showProblem: false,
      showEnterButton: false,
    };
  }
  if (t < 9.5) {
    return {
      id: "flythrough",
      label: "2 / 5 · High-Pressure Turbine Stage Fly-Through",
      progress,
      showTitle: false,
      showProblem: false,
      showEnterButton: false,
    };
  }
  if (t < 13.5) {
    return {
      id: "blade_closeup",
      label: "3 / 5 · Single-Crystal Blade Thermal Sweep",
      progress,
      showTitle: false,
      showProblem: false,
      showEnterButton: false,
    };
  }
  if (t < 15.8) {
    return {
      id: "title",
      label: "4 / 5 · MATRIQ",
      progress,
      showTitle: true,
      showProblem: false,
      showEnterButton: false,
    };
  }
  if (t < 18.0) {
    return {
      id: "problem",
      label: "5 / 5 · Why Audited ML Trust Matters",
      progress,
      showTitle: true,
      showProblem: true,
      showEnterButton: false,
    };
  }
  return {
    id: "ready",
    label: "Ready · Virtual Creep-Test Lab",
    progress: 1,
    showTitle: true,
    showProblem: true,
    showEnterButton: true,
  };
}
