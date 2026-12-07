"""Tests verifying the optional procedural Three.js intro sequence and its non-blocking rules."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_intro_sequence_presentational_rules_and_colormap_reuse():
    intro_tsx = (PROJECT_ROOT / "app" / "src" / "components" / "IntroSequence.tsx").read_text(encoding="utf-8")
    intro_logic = (PROJECT_ROOT / "app" / "src" / "components" / "introLogic.ts").read_text(encoding="utf-8")
    intro_mat = (PROJECT_ROOT / "app" / "src" / "components" / "introMaterials.ts").read_text(encoding="utf-8")
    blade_tsx = (PROJECT_ROOT / "app" / "src" / "components" / "BladeScene3D.tsx").read_text(encoding="utf-8")
    app_tsx = (PROJECT_ROOT / "app" / "src" / "App.tsx").read_text(encoding="utf-8")
    decisions = (PROJECT_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")

    # Dashboard BladeScene3D.tsx stays simplified / illustrative (no postprocessing or PBR intro maps)
    assert "export function heatColor(" in blade_tsx
    assert "EffectComposer" not in blade_tsx
    assert "BokehPass" not in blade_tsx
    assert "createCastMetalTextures" not in blade_tsx

    # IntroSequence reuses BladeScene3D heatColor + continuous path + PBR + DOF/Bloom + FPS fallback
    assert 'from "./BladeScene3D"' in intro_tsx and "heatColor" in intro_tsx
    assert "CatmullRomCurve3" in intro_tsx
    assert "EffectComposer" in intro_tsx
    assert "BokehPass" in intro_tsx
    assert "UnrealBloomPass" in intro_tsx
    assert "RoomEnvironment" in intro_tsx
    assert "createCastMetalTextures" in intro_tsx
    assert "evaluateQualityTier" in intro_tsx
    assert "roughnessMap" in intro_mat and "metalnessMap" in intro_mat and "normalMap" in intro_mat
    assert "FPS_DOWNGRADE_TO_REDUCED" in intro_logic and "FPS_DOWNGRADE_TO_MINIMAL" in intro_logic

    # Required controls & accessibility
    assert "Skip Intro" in intro_tsx
    assert "Enter the Lab" in intro_tsx
    assert "Don&apos;t show intro again" in intro_tsx or "Don't show intro again" in intro_tsx
    assert "prefers-reduced-motion" in app_tsx
    assert "matriq_skip_intro" in intro_logic
    assert "skipIntro" in intro_logic
    assert "Replay Intro" in app_tsx

    # Non-blocking background fetch remains unconditional on mount
    assert 'fetch("./data/twin_bundle.json")' in app_tsx

    # Strictly generic procedural jet; no rocket copy or copyrighted manufacturer engine names
    low = intro_tsx.lower()
    for forbidden in ("rocket", "cfm56", "ge90", "genx", "trent", "pw1100"):
        assert forbidden not in low
    assert "turbine" in low

    # Documented in DECISIONS.md as presentational with no effect on results
    assert "D5.4" in decisions and "D5.5" in decisions and "presentational" in decisions.lower()
