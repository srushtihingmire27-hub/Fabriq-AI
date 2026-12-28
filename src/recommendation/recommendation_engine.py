"""End-to-end styling recommendation engine.

Combines garment ranking, colour harmony, colour-blocked separates, one-piece
looks and occasion edits.  Every output carries reasons derived from the
actual palette, fabric profile and preferences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.color_analysis.color_matcher import ColorMatcher, NamedColor, default_matcher
from src.color_analysis.color_spaces import delta_e_ciede2000
from src.fabric_analysis.analyzer import FabricProfile
from src.recommendation.color_harmony import ColorSuggestion, suggest_complementary_colors
from src.recommendation.garment_recommender import (
    OCCASIONS,
    GarmentRecommendation,
    UserPreferences,
    best_occasion,
    garment_catalog_ids,
    garments_by_id,
    rank_garments,
)

SCORE_DISCLAIMER = (
    "Match scores are transparent heuristic values (0-100) from curated fabric-garment fits "
    "and your preferences; they are not statistical probabilities."
)
SECONDARY_MIN_SHARE = 12.0
SECONDARY_MIN_DELTA_E = 15.0


@dataclass(frozen=True)
class StylingCombination:
    """A concrete outfit formula in terms of garments and colours."""

    title: str
    kind: str  # "one_piece" | "separates" | "colour_block" | "co_ord"
    pieces: tuple[dict, ...]
    reason: str
    occasion: str | None

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "kind": self.kind,
            "pieces": [dict(piece) for piece in self.pieces],
            "reason": self.reason,
            "occasion": self.occasion,
        }


@dataclass(frozen=True)
class OccasionSuggestion:
    """Occasion-tuned garment + colour pairing."""

    occasion: str
    title: str
    garment_id: str
    garment_name: str
    color_name: str
    color_hex: str
    accent_name: str | None
    accent_hex: str | None
    reason: str

    def to_dict(self) -> dict:
        return {
            "occasion": self.occasion,
            "title": self.title,
            "garment_id": self.garment_id,
            "garment_name": self.garment_name,
            "color_name": self.color_name,
            "color_hex": self.color_hex,
            "accent_name": self.accent_name,
            "accent_hex": self.accent_hex,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RecommendationResult:
    """Complete recommendation output for one fabric image."""

    preferences: dict
    garment_recommendations: tuple[GarmentRecommendation, ...]
    complementary_colors: tuple[ColorSuggestion, ...]
    styling_combinations: tuple[StylingCombination, ...]
    occasion_suggestions: tuple[OccasionSuggestion, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "preferences": self.preferences,
            "garment_recommendations": [g.to_dict() for g in self.garment_recommendations],
            "complementary_colors": [c.to_dict() for c in self.complementary_colors],
            "styling_combinations": [c.to_dict() for c in self.styling_combinations],
            "occasion_suggestions": [o.to_dict() for o in self.occasion_suggestions],
            "notes": list(self.notes),
        }


def _piece(rec: GarmentRecommendation, color_name: str, color_hex: str) -> dict:
    return {
        "garment_id": rec.garment_id,
        "garment": rec.name,
        "role": rec.role,
        "color_name": color_name,
        "color_hex": color_hex,
        "match": round(rec.score, 1),
    }


def _pick_by_role(
    ranked: Sequence[GarmentRecommendation], roles: Sequence[str]
) -> GarmentRecommendation | None:
    return next((rec for rec in ranked if rec.role in roles), None)


def _build_combinations(
    palette: Sequence[NamedColor],
    ranked: Sequence[GarmentRecommendation],
    complements: Sequence[ColorSuggestion],
    preferences: UserPreferences,
) -> list[StylingCombination]:
    ordered = sorted(palette, key=lambda c: -c.percentage)
    primary = ordered[0]
    accent = complements[0] if complements else None
    secondary = next(
        (
            color
            for color in ordered[1:]
            if color.percentage >= SECONDARY_MIN_SHARE
            and delta_e_ciede2000(color.rgb, primary.rgb) >= SECONDARY_MIN_DELTA_E
        ),
        None,
    )

    catalog = garments_by_id()

    def combo_occasion(rec: GarmentRecommendation) -> str:
        return preferences.occasion or best_occasion(catalog[rec.garment_id])

    combos: list[StylingCombination] = []
    seen_titles: set[str] = set()

    def add(title: str, kind: str, pieces: list[dict], reason: str, occasion: str | None) -> None:
        key = title.strip().lower()
        if key in seen_titles or len(combos) >= 4:
            return
        seen_titles.add(key)
        combos.append(
            StylingCombination(
                title=title,
                kind=kind,
                pieces=tuple(pieces),
                reason=reason,
                occasion=occasion,
            )
        )

    one_piece = _pick_by_role(ranked, ("one_piece", "set"))
    top = _pick_by_role(ranked, ("top",))
    bottom = _pick_by_role(ranked, ("bottom",))
    co_ord = next((rec for rec in ranked if rec.garment_id == "co_ord_set"), None)

    # 1. One-piece / set look in the dominant colour.
    if one_piece is not None:
        reason = (
            f"Your dominant colour {primary.name} ({primary.percentage:.1f}%) carries the whole look "
            f"in a {one_piece.name.lower()} (match {one_piece.score:.0f}/100)."
        )
        if accent is not None:
            reason += (
                f" Finish with {accent.name} footwear or accessories - a {accent.relationship} "
                f"with {primary.name} (ΔE00 ≈ {accent.delta_e_to_anchor:.0f})."
            )
        add(
            title=f"{primary.name} {one_piece.name}",
            kind="one_piece",
            pieces=[_piece(one_piece, primary.name, primary.hex)],
            reason=reason,
            occasion=combo_occasion(one_piece),
        )

    # 2. Separates: accent colour on top, fabric's dominant colour on the bottom.
    if top is not None and bottom is not None and accent is not None:
        reason = (
            f"{accent.name} is a {accent.relationship} for {primary.name} "
            f"(ΔE00 ≈ {accent.delta_e_to_anchor:.0f}); placing the accent on the "
            f"{top.name.lower()} and {primary.name} on the {bottom.name.lower()} keeps the outfit "
            f"balanced. Garment matches: {top.score:.0f} and {bottom.score:.0f}/100."
        )
        add(
            title=f"{accent.name} {top.name} with {primary.name} {bottom.name}",
            kind="separates",
            pieces=[
                _piece(top, accent.name, accent.hex),
                _piece(bottom, primary.name, primary.hex),
            ],
            reason=reason,
            occasion=preferences.occasion or best_occasion(catalog[bottom.garment_id]),
        )

    # 3. Colour-block using the two strongest distinct tones in the image.
    if (
        secondary is not None
        and top is not None
        and bottom is not None
        and secondary.name.lower() != primary.name.lower()
    ):
        contrast = delta_e_ciede2000(primary.rgb, secondary.rgb)
        reason = (
            f"Colour-block the two strongest distinct tones in the image: {primary.name} "
            f"({primary.percentage:.1f}%) and {secondary.name} ({secondary.percentage:.1f}%, "
            f"ΔE00 ≈ {contrast:.0f}). Both tones already coexist in your fabric, so the pairing is coherent."
        )
        add(
            title=f"{primary.name} {top.name} with {secondary.name} {bottom.name}",
            kind="colour_block",
            pieces=[
                _piece(top, primary.name, primary.hex),
                _piece(bottom, secondary.name, secondary.hex),
            ],
            reason=reason,
            occasion=preferences.occasion or best_occasion(catalog[top.garment_id]),
        )

    # 4. Co-ord set alternative in the dominant colour.
    if co_ord is not None and accent is not None and (
        one_piece is None or one_piece.garment_id != "co_ord_set"
    ):
        reason = (
            f"A {primary.name} co-ord set (match {co_ord.score:.0f}/100) gives two matching pieces "
            f"from the same cloth; {accent.name} accessories ({accent.relationship} with {primary.name}) "
            "keep it from looking flat."
        )
        add(
            title=f"{primary.name} Co-ord Set with {accent.name} accents",
            kind="co_ord",
            pieces=[_piece(co_ord, primary.name, primary.hex)],
            reason=reason,
            occasion=combo_occasion(co_ord),
        )

    return combos


def _build_occasion_suggestions(
    palette: Sequence[NamedColor],
    ranked: Sequence[GarmentRecommendation],
    complements: Sequence[ColorSuggestion],
    preferences: UserPreferences,
) -> list[OccasionSuggestion]:
    ordered = sorted(palette, key=lambda c: -c.percentage)
    primary = ordered[0]
    accent = complements[0] if complements else None
    catalog = garments_by_id()

    def mean_occasion_fit(occasion: str, count: int = 3) -> float:
        window = ranked[:count]
        return sum(float(catalog[rec.garment_id]["occasion_fit"][occasion]) for rec in window) / max(1, len(window))

    if preferences.occasion is not None:
        others = sorted(
            (occ for occ in OCCASIONS if occ != preferences.occasion),
            key=lambda occ: (-mean_occasion_fit(occ), OCCASIONS.index(occ)),
        )
        occasion_list = [preferences.occasion, others[0]]
    else:
        occasion_list = sorted(
            OCCASIONS, key=lambda occ: (-mean_occasion_fit(occ), OCCASIONS.index(occ))
        )[:2]

    suggestions: list[OccasionSuggestion] = []
    for occasion in occasion_list:
        def occasion_utility(rec: GarmentRecommendation) -> tuple[float, int]:
            fit = float(catalog[rec.garment_id]["occasion_fit"][occasion]) / 5.0
            return 0.65 * (rec.score / 100.0) + 0.35 * fit, -ranked.index(rec)

        best = max(ranked, key=occasion_utility)
        occasion_fit = float(catalog[best.garment_id]["occasion_fit"][occasion])
        accent_part = (
            f" Pair it with {accent.name} accents ({accent.relationship} with {primary.name}) to finish the look."
            if accent is not None
            else ""
        )
        title = f"{primary.name} {best.name}" + (f" with {accent.name} accents" if accent else "")
        reason = (
            f"{best.name} scores {occasion_fit:.0f}/5 for {occasion} in the styling knowledge base and "
            f"{best.score:.0f}/100 on fabric + preference fit; {primary.name} carries the main piece."
            + accent_part
        )
        suggestions.append(
            OccasionSuggestion(
                occasion=occasion,
                title=title,
                garment_id=best.garment_id,
                garment_name=best.name,
                color_name=primary.name,
                color_hex=primary.hex,
                accent_name=accent.name if accent else None,
                accent_hex=accent.hex if accent else None,
                reason=reason,
            )
        )
    return suggestions


def generate_recommendations(
    palette: Sequence[NamedColor],
    profile: FabricProfile,
    preferences: UserPreferences | None = None,
    *,
    matcher: ColorMatcher | None = None,
    top_n: int = 5,
) -> RecommendationResult:
    """Generate garment, colour, styling and occasion recommendations.

    Works with empty preferences (fabric-driven ranking only) and with any
    subset of preferences enabled.
    """
    if not palette:
        raise ValueError("palette must contain at least one named colour.")
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    matcher = matcher or default_matcher()
    prefs = preferences or UserPreferences()

    ranked_all = rank_garments(
        profile, prefs, top_n=len(garment_catalog_ids())
    )
    top_garments = ranked_all[:top_n]

    complements = suggest_complementary_colors(
        palette,
        matcher=matcher,
        preferred_names=prefs.preferred_colors,
        top_n=max(4, len(prefs.preferred_colors) + 2),
    )
    combinations = _build_combinations(palette, ranked_all, complements, prefs)
    occasions = _build_occasion_suggestions(palette, ranked_all, complements, prefs)

    notes: list[str] = [SCORE_DISCLAIMER]
    if profile.surface_confidence == "low" or profile.pattern_confidence == "low":
        notes.append(
            "Some fabric cues are low-confidence visual estimates; treat close rankings as interchangeable."
        )
    if profile.pattern == "multi-tone":
        notes.append(
            "More than one colour family was detected; styling uses the two strongest distinct tones in the palette."
        )
    unknown_preferences = []
    for name in prefs.preferred_colors:
        try:
            matcher.rgb_for_name(name)
        except KeyError:
            unknown_preferences.append(name)
    if unknown_preferences:
        notes.append(
            "Ignored preferred colour(s) not found in the naming dataset: "
            + ", ".join(unknown_preferences)
            + "."
        )

    return RecommendationResult(
        preferences=prefs.to_dict(),
        garment_recommendations=tuple(top_garments),
        complementary_colors=tuple(complements),
        styling_combinations=tuple(combinations),
        occasion_suggestions=tuple(occasions),
        notes=tuple(notes),
    )
