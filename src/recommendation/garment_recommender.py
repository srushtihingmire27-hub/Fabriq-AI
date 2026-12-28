"""Garment ranking from fabric profile + optional user preferences.

Score model (fully transparent, deterministic):

    fabric_fit = 0.35*surface_fit + 0.25*pattern_fit
               + 0.20*lightness_fit + 0.20*sheen_fit          (values 0-1)

    preference_fit = weighted average of the active preferences:
        0.40 * (garment type match ? 1 : 0)
        0.25 * occasion_fit / 5
        0.20 * aesthetic_fit
        0.15 * (fit preference supported ? 1 : 0)

    score = 100 * fabric_fit                              (no preferences)
    score = 100 * (0.55*fabric_fit + 0.45*preference_fit) (with preferences)

All fit values live in ``data/garments.json`` and were curated from garment
construction / styling heuristics; they are not learned from sales data.
Scores are heuristic match values (0-100), **not probabilities**.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from src.fabric_analysis.analyzer import FabricProfile

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "garments.json"

OCCASIONS = ("casual", "work", "festive", "evening", "brunch")
AESTHETICS = ("minimal", "classic", "romantic", "bohemian", "statement")
FIT_PREFERENCES = ("tailored", "relaxed", "draped")

FABRIC_WEIGHTS = {
    "surface_fit": 0.35,
    "pattern_fit": 0.25,
    "lightness_fit": 0.20,
    "sheen_fit": 0.20,
}
PREFERENCE_WEIGHTS = {
    "garment_match": 0.40,
    "occasion_fit": 0.25,
    "aesthetic_fit": 0.20,
    "fit_match": 0.15,
}
FABRIC_SHARE = 0.55
PREFERENCE_SHARE = 0.45

_SURFACE_PHRASES = {
    "smooth": "a smooth, low-relief surface",
    "fine-detailed": "a fine-detailed surface",
    "coarse-textured": "a more pronounced texture",
    "moderately textured": "a medium-relief texture",
}
_PATTERN_PHRASES = {
    "solid or tonal": "a near-solid / tonal colour story",
    "subtle texture": "a subtle self-coloured texture",
    "periodic / geometric": "a periodic / geometric layout",
    "multi-tone": "more than one distinct colour family",
}


@dataclass(frozen=True)
class UserPreferences:
    """Optional styling brief. All fields default to "no preference"."""

    garment_type: str | None = None  # garment id from the catalog
    occasion: str | None = None  # one of OCCASIONS
    aesthetic: str | None = None  # one of AESTHETICS
    fit_preference: str | None = None  # one of FIT_PREFERENCES
    preferred_colors: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.garment_type is not None and self.garment_type not in garment_catalog_ids():
            raise ValueError(f"Unknown garment_type: {self.garment_type!r}")
        if self.occasion is not None and self.occasion not in OCCASIONS:
            raise ValueError(f"Unknown occasion: {self.occasion!r}")
        if self.aesthetic is not None and self.aesthetic not in AESTHETICS:
            raise ValueError(f"Unknown aesthetic: {self.aesthetic!r}")
        if self.fit_preference is not None and self.fit_preference not in FIT_PREFERENCES:
            raise ValueError(f"Unknown fit_preference: {self.fit_preference!r}")
        object.__setattr__(self, "preferred_colors", tuple(self.preferred_colors))

    @property
    def is_empty(self) -> bool:
        return not any(
            [
                self.garment_type,
                self.occasion,
                self.aesthetic,
                self.fit_preference,
                self.preferred_colors,
            ]
        )

    def to_dict(self) -> dict:
        return {
            "garment_type": self.garment_type,
            "occasion": self.occasion,
            "aesthetic": self.aesthetic,
            "fit_preference": self.fit_preference,
            "preferred_colors": list(self.preferred_colors),
        }


@dataclass(frozen=True)
class GarmentRecommendation:
    """One ranked garment suggestion with transparent reasons."""

    garment_id: str
    name: str
    role: str
    silhouette: str
    description: str
    score: float  # 0-100 heuristic match value
    breakdown: dict
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "garment_id": self.garment_id,
            "name": self.name,
            "role": self.role,
            "silhouette": self.silhouette,
            "description": self.description,
            "score": round(self.score, 1),
            "breakdown": self.breakdown,
            "reasons": list(self.reasons),
        }


@lru_cache(maxsize=1)
def load_garments() -> tuple[dict, ...]:
    """Load the garment knowledge base (cached)."""
    with CATALOG_PATH.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    return tuple(raw)


@lru_cache(maxsize=1)
def garments_by_id() -> dict[str, dict]:
    return {item["id"]: item for item in load_garments()}


@lru_cache(maxsize=1)
def garment_catalog_ids() -> tuple[str, ...]:
    return tuple(item["id"] for item in load_garments())


def garment_display_names() -> dict[str, str]:
    """Mapping ``garment_id -> display name`` for UI selectors."""
    return {item["id"]: item["name"] for item in load_garments()}


def best_occasion(garment: dict) -> str:
    """Occasion with the highest curated fit for a garment."""
    fits = garment["occasion_fit"]
    return max(OCCASIONS, key=lambda occasion: (fits[occasion], -OCCASIONS.index(occasion)))


def score_garment(
    garment: dict,
    profile: FabricProfile,
    preferences: UserPreferences,
) -> tuple[float, dict, list[str]]:
    """Return ``(score_0_to_100, breakdown, reasons)`` for one garment."""
    surface_fit = float(garment["surface_fit"].get(profile.surface, 0.5))
    pattern_fit = float(garment["pattern_fit"].get(profile.pattern, 0.5))
    lightness_fit = float(garment["lightness_fit"].get(profile.lightness, 0.5))
    sheen_fit = float(garment["sheen_fit"].get(profile.sheen, 0.5))

    components = {
        "surface_fit": surface_fit,
        "pattern_fit": pattern_fit,
        "lightness_fit": lightness_fit,
        "sheen_fit": sheen_fit,
    }
    fabric_fit = sum(FABRIC_WEIGHTS[key] * value for key, value in components.items())
    fabric_fit = max(0.0, min(1.0, fabric_fit))

    # ---- Active preference components -----------------------------------
    pref_parts: dict[str, tuple[float, float]] = {}  # key -> (weight, value)
    if preferences.garment_type is not None:
        pref_parts["garment_match"] = (
            PREFERENCE_WEIGHTS["garment_match"],
            1.0 if garment["id"] == preferences.garment_type else 0.0,
        )
    if preferences.occasion is not None:
        occasion_fit = float(garment["occasion_fit"][preferences.occasion])
        pref_parts["occasion_fit"] = (
            PREFERENCE_WEIGHTS["occasion_fit"],
            occasion_fit / 5.0,
        )
    if preferences.aesthetic is not None:
        pref_parts["aesthetic_fit"] = (
            PREFERENCE_WEIGHTS["aesthetic_fit"],
            float(garment["aesthetic_fit"][preferences.aesthetic]),
        )
    if preferences.fit_preference is not None:
        pref_parts["fit_match"] = (
            PREFERENCE_WEIGHTS["fit_match"],
            1.0 if preferences.fit_preference in garment["fit_tags"] else 0.0,
        )

    if pref_parts:
        pref_fit = sum(weight * value for weight, value in pref_parts.values()) / sum(
            weight for weight, _ in pref_parts.values()
        )
        combined = FABRIC_SHARE * fabric_fit + PREFERENCE_SHARE * pref_fit
    else:
        pref_fit = None
        combined = fabric_fit

    score = 100.0 * max(0.0, min(1.0, combined))

    breakdown = {
        "surface_fit": round(surface_fit, 3),
        "pattern_fit": round(pattern_fit, 3),
        "lightness_fit": round(lightness_fit, 3),
        "sheen_fit": round(sheen_fit, 3),
        "fabric_fit": round(fabric_fit, 3),
        "preference_fit": round(pref_fit, 3) if pref_fit is not None else None,
        "combined": round(combined, 3),
        "fabric_weight": FABRIC_SHARE if pref_parts else 1.0,
        "preference_weight": PREFERENCE_SHARE if pref_parts else 0.0,
        "garment_match": pref_parts.get("garment_match", (0.0, None))[1],
        "occasion_fit": (
            round(pref_parts["occasion_fit"][1], 3) if "occasion_fit" in pref_parts else None
        ),
        "aesthetic_fit": (
            round(pref_parts["aesthetic_fit"][1], 3) if "aesthetic_fit" in pref_parts else None
        ),
        "fit_match": pref_parts.get("fit_match", (0.0, None))[1],
    }

    # ---- Human-readable reasons tied to the actual factors ---------------
    reasons: list[str] = [
        f"Fabric fit {fabric_fit * 100:.0f}/100: the {garment['silhouette']} shape suits "
        f"{_SURFACE_PHRASES.get(profile.surface, profile.surface)} and "
        f"{_PATTERN_PHRASES.get(profile.pattern, profile.pattern)}, with a "
        f"{profile.lightness} tone and {profile.sheen} lightness variation."
    ]
    if not pref_parts:
        reasons.append(
            "No garment, occasion, aesthetic or fit preferences were provided, so ranking "
            "uses fabric characteristics only."
        )
    else:
        if "garment_match" in pref_parts and pref_parts["garment_match"][1] == 1.0:
            reasons.append("This is the garment type you selected, so it receives the preference boost.")
        if "occasion_fit" in pref_parts:
            occasion_fit = float(garment["occasion_fit"][preferences.occasion])
            reasons.append(
                f"'{preferences.occasion.title()}' occasion fit: {occasion_fit:.0f}/5 in the styling knowledge base."
            )
        if "aesthetic_fit" in pref_parts:
            aesthetic_fit = float(garment["aesthetic_fit"][preferences.aesthetic])
            reasons.append(
                f"{preferences.aesthetic.title()} aesthetic alignment: {aesthetic_fit * 5:.1f}/5."
            )
        if "fit_match" in pref_parts:
            if pref_parts["fit_match"][1] == 1.0:
                reasons.append(f"Offered in a {preferences.fit_preference} fit, matching your fit preference.")
            else:
                reasons.append(f"Not naturally a {preferences.fit_preference} cut, which lowers its preference fit.")
    return score, breakdown, reasons


def rank_garments(
    profile: FabricProfile,
    preferences: UserPreferences | None = None,
    *,
    top_n: int = 5,
) -> list[GarmentRecommendation]:
    """Score every catalog garment and return the best ``top_n``."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    prefs = preferences or UserPreferences()
    results: list[GarmentRecommendation] = []
    for order, garment in enumerate(load_garments()):
        score, breakdown, reasons = score_garment(garment, profile, prefs)
        results.append(
            (
                score,
                order,
                GarmentRecommendation(
                    garment_id=garment["id"],
                    name=garment["name"],
                    role=garment["role"],
                    silhouette=garment["silhouette"],
                    description=garment["description"],
                    score=score,
                    breakdown=breakdown,
                    reasons=tuple(reasons),
                ),
            )
        )
    results.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in results[:top_n]]
