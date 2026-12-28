"""Colour-harmony rules and companion-colour suggestions.

CIE LCh hue angle is used as a colour-wheel coordinate:

* neutral pairing      - either colour has low chroma (C* < 10)
* tonal harmony        - near-identical colour or hue difference < 20°
* analogous harmony    - hue difference 20°-60°
* contrasting harmony  - hue difference 60°-110°
* triadic harmony      - hue difference 110°-150°
* complementary harmony- hue difference 150°-180°

Each relationship gets a base score which is nudged by lightness contrast
(prefer a readable gap, not a flat match) and chroma balance (a neon accent
scores lower against a muted fabric).  Scores are transparent heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.color_analysis.color_matcher import ColorMatcher, NamedColor
from src.color_analysis.color_spaces import (
    delta_e_ciede2000,
    rgb_to_lch,
)
from src.utils.helpers import clamp, rgb_to_hex

RELATIONSHIP_BASE_SCORE = {
    "neutral pairing": 0.84,
    "complementary harmony": 0.88,
    "triadic harmony": 0.86,
    "analogous harmony": 0.80,
    "contrasting harmony": 0.78,
    "tonal harmony": 0.72,
    "near-duplicate": 0.30,
}


@dataclass(frozen=True)
class ColorSuggestion:
    """One suggested companion colour with its harmony explanation."""

    name: str
    rgb: tuple[int, int, int]
    hex: str
    relationship: str
    score: float
    delta_e_to_anchor: float
    reason: str
    is_preferred: bool = False

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rgb": list(self.rgb),
            "hex": self.hex,
            "relationship": self.relationship,
            "score": round(self.score, 3),
            "delta_e_to_anchor": round(self.delta_e_to_anchor, 2),
            "reason": self.reason,
            "is_preferred": self.is_preferred,
        }


def _hue_difference(h1: float, h2: float) -> float:
    delta = abs(h1 - h2) % 360.0
    return min(delta, 360.0 - delta)


def classify_relationship(rgb_a: Sequence[int], rgb_b: Sequence[int]) -> str:
    """Classify the colour-harmony relationship between two RGB colours."""
    _, chroma_a, hue_a = rgb_to_lch(rgb_a)
    _, chroma_b, hue_b = rgb_to_lch(rgb_b)
    distance = delta_e_ciede2000(rgb_a, rgb_b)
    hue_diff = _hue_difference(hue_a, hue_b)

    near_neutral_a = chroma_a < 10.0
    near_neutral_b = chroma_b < 10.0
    if near_neutral_a or near_neutral_b:
        return "near-duplicate" if distance < 5.0 else "neutral pairing"
    if distance < 10.0 or hue_diff < 20.0:
        return "near-duplicate" if distance < 5.0 else "tonal harmony"
    if hue_diff < 60.0:
        return "analogous harmony"
    if hue_diff < 110.0:
        return "contrasting harmony"
    if hue_diff < 150.0:
        return "triadic harmony"
    return "complementary harmony"


def harmony_match(anchor_rgb: Sequence[int], candidate_rgb: Sequence[int]) -> tuple[float, str, float, float]:
    """Score how well ``candidate_rgb`` harmonises with ``anchor_rgb``.

    Returns ``(score, relationship, delta_e, lightness_gap)`` with score in
    ``[0, 1]``.
    """
    lightness_a, _, _ = rgb_to_lch(anchor_rgb)
    lightness_c, chroma_c, _ = rgb_to_lch(candidate_rgb)
    distance = delta_e_ciede2000(anchor_rgb, candidate_rgb)
    lightness_gap = abs(lightness_a - lightness_c)

    relationship = classify_relationship(anchor_rgb, candidate_rgb)
    score = RELATIONSHIP_BASE_SCORE[relationship]

    if relationship in ("neutral pairing", "complementary harmony", "triadic harmony"):
        score += 0.08 * min(lightness_gap, 30.0) / 30.0
    elif relationship in ("analogous harmony", "tonal harmony"):
        score += 0.04 * min(lightness_gap, 30.0) / 30.0
        if lightness_gap < 6.0:
            score -= 0.06  # too flat: no separation between the two colours
    if relationship not in ("tonal harmony", "near-duplicate") and lightness_gap < 6.0:
        score -= 0.04

    # Chroma balance: vivid accents can overwhelm muted fabrics, while soft
    # neutrals are especially reliable partners for a muted anchor.
    _, chroma_a, _ = rgb_to_lch(anchor_rgb)
    if chroma_a < 25.0 and chroma_c > 65.0:
        score -= 0.10
    if chroma_a < 22.0:
        if relationship == "neutral pairing":
            score += 0.05
        elif chroma_c > 35.0:
            score -= 0.08
    if relationship == "near-duplicate":
        score = 0.30
    return float(clamp(score, 0.05, 0.99)), relationship, distance, lightness_gap


def _too_similar(candidate_rgb: tuple[int, int, int], chosen_rgb: tuple[int, int, int]) -> bool:
    """True when two companion colours occupy the same visual slot.

    Companions that are near-identical (ΔE00 < 6), both neutral, or both
    chromatic within 35° of hue would feel repetitive, so the greedy selector
    skips them unless the user explicitly asked for them as preferred colours.
    """
    if delta_e_ciede2000(candidate_rgb, chosen_rgb) < 6.0:
        return True
    _, chroma_a, hue_a = rgb_to_lch(candidate_rgb)
    _, chroma_b, hue_b = rgb_to_lch(chosen_rgb)
    if chroma_a < 10.0 and chroma_b < 10.0:
        return True
    if chroma_a >= 10.0 and chroma_b >= 10.0 and _hue_difference(hue_a, hue_b) < 35.0:
        return True
    return False


def _select_anchor(palette: Sequence[NamedColor]) -> NamedColor:
    """Pick the most characteristic chromatic palette colour as harmony anchor."""
    ordered = sorted(palette, key=lambda c: -c.percentage)
    for color in ordered:
        _, chroma, _ = rgb_to_lch(color.rgb)
        if chroma >= 10.0 and color.percentage >= 10.0:
            return color
    return ordered[0]


def suggest_complementary_colors(
    palette: Sequence[NamedColor],
    *,
    matcher: ColorMatcher,
    preferred_names: Sequence[str] = (),
    top_n: int = 4,
) -> list[ColorSuggestion]:
    """Suggest companion colours for the palette from the naming dataset.

    Every dataset colour (except colours already present in the fabric) is
    scored with :func:`harmony_match` against the palette anchor.  Preferred
    colours named by the user receive a large boost so their preferences are
    visibly respected and explained.
    """
    if not palette:
        raise ValueError("palette must contain at least one named colour.")
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    anchor = _select_anchor(palette)
    palette_rgbs = [color.rgb for color in palette]

    valid_preferences: list[str] = []
    for name in preferred_names:
        try:
            matcher.rgb_for_name(name)
        except KeyError:
            continue
        if name not in valid_preferences:
            valid_preferences.append(name)
    preferred_set = {name.lower() for name in valid_preferences}

    scored: list[dict] = []
    for name in matcher.names:
        candidate_rgb = matcher.rgb_for_name(name)
        # Never suggest a colour the fabric already contains.
        if any(delta_e_ciede2000(candidate_rgb, existing) < 5.0 for existing in palette_rgbs):
            continue
        score, relationship, distance, lightness_gap = harmony_match(anchor.rgb, candidate_rgb)
        is_preferred = name.lower() in preferred_set
        if is_preferred:
            score = float(clamp(score + 0.35, 0.0, 1.25))
        scored.append(
            {
                "name": name,
                "rgb": candidate_rgb,
                "score": score,
                "relationship": relationship,
                "distance": distance,
                "lightness_gap": lightness_gap,
                "is_preferred": is_preferred,
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["distance"], item["name"]))

    target = min(8, max(int(top_n), len(valid_preferences) + 1))
    selected: list[dict] = []
    for item in scored:
        if len(selected) >= target:
            break
        if item["is_preferred"]:
            # Preferred colours are always kept (unless literally identical to
            # an already chosen suggestion); diversity only filters extras.
            if any(delta_e_ciede2000(item["rgb"], chosen["rgb"]) < 5.0 for chosen in selected):
                continue
        elif any(_too_similar(item["rgb"], chosen["rgb"]) for chosen in selected):
            continue
        selected.append(item)

    suggestions: list[ColorSuggestion] = []
    for item in selected:
        sentence = (
            f"{item['name']} forms a {item['relationship']} with {anchor.name} "
            f"(ΔE00 ≈ {item['distance']:.0f}, lightness gap ≈ {item['lightness_gap']:.0f})."
        )
        if item["relationship"] == "neutral pairing":
            sentence += " A neutral partner adds contrast without competing for attention."
        elif item["relationship"] == "complementary harmony":
            sentence += " Opposite hues on the colour wheel give the strongest intentional contrast."
        elif item["relationship"] == "triadic harmony":
            sentence += " A triadic hue gives a lively accent while keeping the main colour dominant."
        elif item["relationship"] == "analogous harmony":
            sentence += " Neighbouring hues keep the look soft and tonal."
        elif item["relationship"] == "contrasting harmony":
            sentence += " A contrasting hue adds energy without becoming a direct opposite."
        elif item["relationship"] == "tonal harmony":
            sentence += " A related hue keeps the pairing subtle; separate the pieces by texture."
        if item["is_preferred"]:
            sentence += f" Boosted because '{item['name']}' is one of your preferred colours."
        suggestions.append(
            ColorSuggestion(
                name=item["name"],
                rgb=tuple(int(v) for v in item["rgb"]),
                hex=rgb_to_hex(item["rgb"]),
                relationship=item["relationship"],
                score=float(item["score"]),
                delta_e_to_anchor=float(item["distance"]),
                reason=sentence,
                is_preferred=bool(item["is_preferred"]),
            )
        )
    return suggestions
