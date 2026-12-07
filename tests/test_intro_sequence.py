"""Tests verifying the optional procedural Three.js intro sequence and its non-blocking rules."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_intro_sequence_presentational_rules_and_colormap_reuse():
    intro_tsx = (PROJECT_ROOT / "app" / "src" / "components" / "IntroSequence.tsx").read_text(encoding="utf-8")
    intro_logic = (PROJECT_ROOT / "app" / "src" / "components" / "introLogic.ts").read_text(encoding="utf-8")
    blade_tsx = (PROJECT_ROOT / "app" / "src" / "components" / "BladeScene3D.tsx").read_text(encoding="utf-8")
    app_tsx = (PROJECT_ROOT / "app" / "src" / "App.tsx").read_text(encoding="utf-8")
    decisions = (PROJECT_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")

    # Reuses BladeScene3D's exported heatColor directly (no duplicate colormap)
    assert "export function heatColor(" in blade_tsx
    assert 'from "./BladeScene3D"' in intro_tsx and "heatColor" in intro_tsx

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

    # No rocket copy / ungrounded claims
    assert "rocket" not in intro_tsx.lower()
    assert "turbine" in intro_tsx.lower()

    # Documented in DECISIONS.md as presentational with no effect on results
    assert "D5.4" in decisions and "presentational" in decisions.lower()
