"""YAML metallurgy rule-pack loader and schema validator."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Rule:
    feature: str
    direction: int
    tier: str
    valid_range: tuple[float, float]
    units: str = ""
    shap_threshold: float = 0.5
    mechanism: str = ""
    caveat: str = ""
    reference: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RulePack:
    pack_id: str
    name: str
    material_system: str
    target: str
    target_transform: str
    version: str
    description: str
    rules: tuple[Rule, ...]


def load_rule_pack(path: str | Path) -> RulePack:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Rule pack YAML not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Rule pack {p} must be a YAML mapping")

    for req_key in ("pack_id", "name", "material_system", "target", "rules"):
        if req_key not in raw or not raw[req_key]:
            raise ValueError(f"Rule pack {p} missing required field '{req_key}'")

    if not isinstance(raw["rules"], list) or len(raw["rules"]) == 0:
        raise ValueError(f"Rule pack {p} must define a non-empty 'rules' list")

    parsed_rules: list[Rule] = []
    seen_features: set[str] = set()
    for idx, item in enumerate(raw["rules"]):
        if not isinstance(item, dict):
            raise ValueError(f"Rule #{idx} in {p} must be a mapping")
        for f_req in ("feature", "direction", "tier", "valid_range", "reference"):
            if f_req not in item:
                raise ValueError(f"Rule #{idx} in {p} missing required field '{f_req}'")

        feat = str(item["feature"]).strip()
        if not feat or feat in seen_features:
            raise ValueError(f"Invalid or duplicate feature '{feat}' in {p}")
        seen_features.add(feat)

        direction = int(item["direction"])
        if direction not in (-1, 1):
            raise ValueError(f"Rule '{feat}' direction must be -1 or +1, got {direction}")

        tier = str(item["tier"]).strip().lower()
        if tier not in ("hard", "soft"):
            raise ValueError(f"Rule '{feat}' tier must be 'hard' or 'soft', got {tier!r}")

        vr = item["valid_range"]
        if not isinstance(vr, (list, tuple)) or len(vr) != 2:
            raise ValueError(f"Rule '{feat}' valid_range must be [min, max], got {vr!r}")
        lo, hi = float(vr[0]), float(vr[1])
        if lo >= hi:
            raise ValueError(f"Rule '{feat}' valid_range must satisfy min < max, got [{lo}, {hi}]")

        ref = item["reference"]
        if not isinstance(ref, dict) or not ref:
            raise ValueError(f"Rule '{feat}' must include a non-empty 'reference' mapping")

        parsed_rules.append(
            Rule(
                feature=feat,
                direction=direction,
                tier=tier,
                valid_range=(lo, hi),
                units=str(item.get("units", "")),
                shap_threshold=float(item.get("shap_threshold", 0.5)),
                mechanism=str(item.get("mechanism", "")),
                caveat=str(item.get("caveat", "")),
                reference=dict(ref),
            )
        )

    return RulePack(
        pack_id=str(raw["pack_id"]),
        name=str(raw["name"]),
        material_system=str(raw["material_system"]),
        target=str(raw["target"]),
        target_transform=str(raw.get("target_transform", "log10")),
        version=str(raw.get("version", "1.0.0")),
        description=str(raw.get("description", "")),
        rules=tuple(parsed_rules),
    )


def to_audit_rules(pack: RulePack, available_features: list[str] | None = None) -> list[dict]:
    """Convert a RulePack into the dict list consumed by `shap_audit.evaluate_models_audit`."""
    avail = set(available_features) if available_features is not None else None
    out = []
    for r in pack.rules:
        if avail is not None and r.feature not in avail:
            continue
        out.append({
            "feature": r.feature,
            "direction": r.direction,
            "tier": r.tier,
            "pass_threshold": r.shap_threshold,
            "valid_range": list(r.valid_range),
            "units": r.units,
            "reference": r.reference,
        })
    return out


def to_monotone_constraints(
    pack: RulePack,
    feature_names: list[str],
    features_subset: set[str] | None = None,
) -> tuple[int, ...]:
    """Build XGBoost `monotone_constraints` tuple aligned with `feature_names`."""
    dir_map = {
        r.feature: r.direction
        for r in pack.rules
        if features_subset is None or r.feature in features_subset
    }
    return tuple(dir_map.get(f, 0) for f in feature_names)
