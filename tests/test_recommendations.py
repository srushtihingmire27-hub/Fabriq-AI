"""Tests for colour harmony, garment ranking and the styling engine."""

from __future__ import annotations

import json

import pytest

from src.color_analysis.color_matcher import NamedColor, default_matcher
from src.color_analysis.color_spaces import rgb_to_lch
from src.fabric_analysis.analyzer import FabricProfile
from src.recommendation.color_harmony import (
    classify_relationship,
    harmony_match,
    suggest_complementary_colors,
)
from src.recommendation.garment_recommender import (
    AESTHETICS,
    FABRIC_WEIGHTS,
    OCCASIONS,
    PREFERENCE_WEIGHTS,
    UserPreferences,
    garment_catalog_ids,
    garments_by_id,
    load_garments,
    rank_garments,
    score_garment,
)
from src.recommendation.recommendation_engine import (
    SCORE_DISCLAIMER,
    generate_recommendations,
)
from src.utils.helpers import rgb_to_hex


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
def make_profile(
    surface: str = "smooth",
    pattern: str = "solid or tonal",
    lightness: str = "medium",
    sheen: str = "moderate",
) -> FabricProfile:
    return FabricProfile(
        surface=surface,
        surface_confidence="medium",
        pattern=pattern,
        pattern_confidence="medium",
        lightness=lightness,
        sheen=sheen,
    )


NAMED = [
    ("Dusty Rose", 183, 110, 121, 55.0),
    ("Ivory", 255, 255, 240, 30.0),
    ("Burgundy", 128, 0, 32, 15.0),
]


@pytest.fixture(scope="module")
def palette() -> list[NamedColor]:
    matcher = default_matcher()
    result = []
    for name, r, g, b, percentage in NAMED:
        match = matcher.match((r, g, b))
        result.append(
            NamedColor(
                rgb=(r, g, b),
                hex=rgb_to_hex((r, g, b)),
                percentage=percentage,
                name=match.name,
                delta_e=match.delta_e,
                confidence=match.confidence,
                metric=match.metric,
                alternative_name=match.alternative_name,
                alternative_delta_e=match.alternative_delta_e,
            )
        )
    return result


# --------------------------------------------------------------------------- #
# Garment knowledge base
# --------------------------------------------------------------------------- #
def test_garment_catalog_is_complete_and_consistent():
    garments = load_garments()
    ids = [g["id"] for g in garments]
    assert len(garments) == 9
    assert len(set(ids)) == 9
    assert set(ids) == {
        "crop_top",
        "a_line_skirt",
        "maxi_skirt",
        "wrap_dress",
        "shift_dress",
        "kurta",
        "shirt",
        "trousers",
        "co_ord_set",
    }
    valid_roles = {"top", "bottom", "one_piece", "set"}
    for garment in garments:
        assert garment["role"] in valid_roles
        assert garment["name"] and garment["silhouette"] and garment["description"]
        assert set(garment["occasion_fit"]) == set(OCCASIONS)
        assert all(2 <= v <= 5 for v in garment["occasion_fit"].values())
        assert set(garment["aesthetic_fit"]) == set(AESTHETICS)
        assert all(0.0 <= v <= 1.0 for v in garment["aesthetic_fit"].values())
        assert set(garment["fit_tags"]) <= {"tailored", "relaxed", "draped"}
        for key in ("surface_fit", "pattern_fit", "lightness_fit", "sheen_fit"):
            assert all(0.0 <= v <= 1.0 for v in garment[key].values())
    assert sum(FABRIC_WEIGHTS.values()) == pytest.approx(1.0)
    assert sum(PREFERENCE_WEIGHTS.values()) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# UserPreferences validation
# --------------------------------------------------------------------------- #
def test_preferences_validation_and_emptiness():
    empty = UserPreferences()
    assert empty.is_empty is True
    assert empty.to_dict()["preferred_colors"] == []

    full = UserPreferences(
        garment_type="kurta",
        occasion="festive",
        aesthetic="bohemian",
        fit_preference="relaxed",
        preferred_colors=["Ivory", "Sage Green"],
    )
    assert full.is_empty is False
    assert full.preferred_colors == ("Ivory", "Sage Green")
    assert full.to_dict()["garment_type"] == "kurta"

    assert UserPreferences(preferred_colors=("Ivory",)).is_empty is False
    with pytest.raises(ValueError):
        UserPreferences(garment_type="ballgown")
    with pytest.raises(ValueError):
        UserPreferences(occasion="gala")
    with pytest.raises(ValueError):
        UserPreferences(aesthetic="grunge")
    with pytest.raises(ValueError):
        UserPreferences(fit_preference="oversized")


# --------------------------------------------------------------------------- #
# Garment scoring
# --------------------------------------------------------------------------- #
def test_score_garment_without_preferences_is_pure_fabric_fit():
    profile = make_profile()
    garment = garments_by_id()["a_line_skirt"]
    score, breakdown, reasons = score_garment(garment, profile, UserPreferences())
    expected_fabric = sum(
        FABRIC_WEIGHTS[key] * garment[key][field]
        for key, field in (
            ("surface_fit", "smooth"),
            ("pattern_fit", "solid or tonal"),
            ("lightness_fit", "medium"),
            ("sheen_fit", "moderate"),
        )
    )
    assert breakdown["fabric_fit"] == pytest.approx(expected_fabric, abs=1e-3)
    assert breakdown["preference_fit"] is None
    assert breakdown["fabric_weight"] == 1.0
    assert breakdown["preference_weight"] == 0.0
    assert breakdown["combined"] == pytest.approx(expected_fabric, abs=1e-3)
    assert score == pytest.approx(100 * expected_fabric, abs=0.05)
    assert 0.0 <= score <= 100.0
    assert any("No garment, occasion" in reason for reason in reasons)


def test_score_garment_with_preferences_combines_55_45():
    profile = make_profile(surface="coarse-textured", pattern="multi-tone", lightness="dark", sheen="low")
    prefs = UserPreferences(
        garment_type="trousers",
        occasion="work",
        aesthetic="minimal",
        fit_preference="tailored",
    )
    garment = garments_by_id()["trousers"]
    score, breakdown, reasons = score_garment(garment, profile, prefs)
    fabric_fit = breakdown["fabric_fit"]
    pref_fit = (0.40 * 1.0 + 0.25 * 1.0 + 0.20 * 0.9 + 0.15 * 1.0)
    assert breakdown["preference_fit"] == pytest.approx(pref_fit, abs=1e-3)
    assert breakdown["garment_match"] == 1.0
    assert breakdown["occasion_fit"] == 1.0
    assert breakdown["aesthetic_fit"] == pytest.approx(0.9)
    assert breakdown["fit_match"] == 1.0
    expected = 100 * (0.55 * fabric_fit + 0.45 * pref_fit)
    assert score == pytest.approx(expected, abs=0.1)
    assert breakdown["combined"] == pytest.approx(expected / 100, abs=1e-3)
    assert len(reasons) >= 4
    # Misaligned preferences lower the preference fit for a different garment.
    other = garments_by_id()["maxi_skirt"]
    _, other_breakdown, other_reasons = score_garment(other, profile, prefs)
    assert other_breakdown["garment_match"] == 0.0
    assert other_breakdown["fit_match"] == 0.0
    assert other_breakdown["preference_fit"] < pref_fit
    assert any("Not naturally a tailored cut" in r for r in other_reasons)


def test_partial_preferences_are_renormalised():
    profile = make_profile()
    prefs = UserPreferences(occasion="festive")
    garment = garments_by_id()["kurta"]
    _, breakdown, _ = score_garment(garment, profile, prefs)
    assert breakdown["garment_match"] is None
    assert breakdown["aesthetic_fit"] is None
    assert breakdown["occasion_fit"] == pytest.approx(1.0)
    assert breakdown["preference_fit"] == pytest.approx(1.0)


def test_ranking_is_deterministic_sorted_and_limited():
    profile = make_profile()
    first = rank_garments(profile, top_n=5)
    second = rank_garments(profile, top_n=5)
    assert [r.garment_id for r in first] == [r.garment_id for r in second]
    assert len(first) == 5
    assert [r.score for r in first] == sorted((r.score for r in first), reverse=True)
    assert rank_garments(profile, top_n=20)[0].garment_id == first[0].garment_id
    assert len(rank_garments(profile, top_n=20)) == 9
    with pytest.raises(ValueError):
        rank_garments(profile, top_n=0)


def test_garment_preference_promotes_selected_garment():
    profile = make_profile(surface="fine-detailed", pattern="multi-tone", lightness="medium", sheen="high")
    baseline = rank_garments(profile, top_n=9)
    baseline_scores = {r.garment_id: r.score for r in baseline}
    for garment_id in garment_catalog_ids():
        prefs = UserPreferences(garment_type=garment_id)
        ranked = rank_garments(profile, prefs, top_n=9)
        assert ranked[0].garment_id == garment_id
        for rec in ranked:
            if rec.garment_id == garment_id:
                assert rec.score > baseline_scores[garment_id]
            else:
                assert rec.score < baseline_scores[rec.garment_id]


def test_occasion_preference_promotes_suitable_garments():
    profile = make_profile()
    ranked = rank_garments(profile, UserPreferences(occasion="festive"), top_n=9)
    catalog = garments_by_id()
    assert catalog[ranked[0].garment_id]["occasion_fit"]["festive"] >= 4


def test_ranking_respects_aesthetic_and_fit_preferences():
    profile = make_profile()
    romantic = rank_garments(profile, UserPreferences(aesthetic="romantic"), top_n=9)
    catalog = garments_by_id()
    assert catalog[romantic[0].garment_id]["aesthetic_fit"]["romantic"] >= 0.8
    draped = rank_garments(profile, UserPreferences(fit_preference="draped"), top_n=9)
    assert "draped" in catalog[draped[0].garment_id]["fit_tags"]


# --------------------------------------------------------------------------- #
# Colour harmony
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("rgb_a", "rgb_b", "expected"),
    [
        ((255, 0, 0), (255, 0, 0), "near-duplicate"),
        ((128, 128, 128), (200, 30, 30), "neutral pairing"),
        ((183, 110, 121), (128, 0, 32), "tonal harmony"),
        ((183, 110, 121), (181, 126, 220), "analogous harmony"),
        ((183, 110, 121), (210, 180, 140), "contrasting harmony"),
        ((183, 110, 121), (156, 175, 136), "triadic harmony"),
        ((255, 0, 0), (0, 255, 255), "complementary harmony"),
    ],
)
def test_classify_relationship(rgb_a, rgb_b, expected):
    assert classify_relationship(rgb_a, rgb_b) == expected


def test_harmony_match_scores_are_bounded_and_explained():
    score, relationship, distance, lightness_gap = harmony_match((183, 110, 121), (156, 175, 136))
    assert 0.05 <= score <= 0.99
    assert relationship == "triadic harmony"
    assert distance > 0
    assert lightness_gap >= 0
    # A near-duplicate scores far lower than a true harmony partner.
    dup_score, dup_rel, _, _ = harmony_match((255, 0, 0), (255, 0, 0))
    assert dup_rel == "near-duplicate" and dup_score == pytest.approx(0.30, abs=0.06)
    # Against a muted anchor (chroma < 22) a soft neutral partner outscores a vivid accent.
    muted_anchor = (183, 150, 155)
    neutral_score, neutral_rel, _, _ = harmony_match(muted_anchor, (220, 220, 220))
    vivid_score, vivid_rel, _, _ = harmony_match(muted_anchor, (0, 255, 255))
    assert neutral_rel == "neutral pairing" and vivid_rel == "complementary harmony"
    assert neutral_score > vivid_score


def test_companion_colour_suggestions(palette):
    matcher = default_matcher()
    suggestions = suggest_complementary_colors(palette, matcher=matcher, top_n=4)
    assert len(suggestions) == 4
    names = [s.name for s in suggestions]
    assert len(set(names)) == 4
    assert all(name in set(matcher.names) for name in names)
    assert all(0.0 <= s.score <= 1.25 for s in suggestions)
    assert all(s.reason and s.hex.startswith("#") for s in suggestions)
    # No suggestion duplicates a colour already in the fabric palette.
    from src.color_analysis.color_spaces import delta_e_ciede2000

    for item in suggestions:
        for existing in palette:
            assert delta_e_ciede2000(item.rgb, existing.rgb) >= 5.0
    # Deterministic.
    again = suggest_complementary_colors(palette, matcher=matcher, top_n=4)
    assert [s.to_dict() for s in suggestions] == [s.to_dict() for s in again]
    # Chromatic, non-preferred suggestions are hue-diverse (no two within 35°).
    chromatic = [s for s in suggestions if rgb_to_lch(s.rgb)[1] >= 10.0]
    for i in range(len(chromatic)):
        for j in range(i + 1, len(chromatic)):
            h1 = rgb_to_lch(chromatic[i].rgb)[2]
            h2 = rgb_to_lch(chromatic[j].rgb)[2]
            diff = abs(h1 - h2) % 360.0
            assert min(diff, 360.0 - diff) >= 35.0


def test_preferred_colours_are_boosted_and_retained(palette):
    matcher = default_matcher()
    plain = suggest_complementary_colors(palette, matcher=matcher, top_n=4)
    preferred = suggest_complementary_colors(
        palette, matcher=matcher, preferred_names=("Sage Green", "Camel"), top_n=4
    )
    assert [s.name for s in preferred[:2]] == ["Sage Green", "Camel"]
    assert all(s.is_preferred for s in preferred[:2])
    assert all(not s.is_preferred for s in preferred[2:])
    assert "preferred colours" in preferred[0].reason
    # The preferred colours were not in the default list, or if they were they are boosted.
    plain_scores = {s.name: s.score for s in plain}
    for item in preferred[:2]:
        if item.name in plain_scores:
            assert item.score >= plain_scores[item.name]
        else:
            assert item.score > 0.9
    # Preferred colours already in the fabric palette are still excluded.
    assert all(s.name not in {"Dusty Rose", "Ivory", "Burgundy"} for s in preferred)
    # Unknown preferred name is ignored, not crashing.
    with_unknown = suggest_complementary_colors(
        palette, matcher=matcher, preferred_names=("Not A Real Colour",), top_n=4
    )
    assert len(with_unknown) >= 4


def test_companion_suggestion_validation(palette):
    matcher = default_matcher()
    with pytest.raises(ValueError):
        suggest_complementary_colors([], matcher=matcher)
    with pytest.raises(ValueError):
        suggest_complementary_colors(palette, matcher=matcher, top_n=0)


# --------------------------------------------------------------------------- #
# Full recommendation engine
# --------------------------------------------------------------------------- #
def test_generate_recommendations_without_preferences(palette):
    profile = make_profile()
    result = generate_recommendations(palette, profile)
    assert len(result.garment_recommendations) == 5
    assert result.preferences["garment_type"] is None
    assert len(result.complementary_colors) >= 4
    assert 1 <= len(result.styling_combinations) <= 4
    assert len(result.occasion_suggestions) == 2
    assert result.notes[0] == SCORE_DISCLAIMER
    for combo in result.styling_combinations:
        assert combo.title and combo.reason and combo.pieces
        assert combo.kind in {"one_piece", "separates", "colour_block", "co_ord"}
        assert combo.occasion in OCCASIONS
    for occasion in result.occasion_suggestions:
        assert occasion.occasion in OCCASIONS
        assert occasion.title.startswith(palette[0].name)
        assert occasion.reason
    # Colour-block combination should use the Ivory secondary tone (30%).
    colour_blocks = [c for c in result.styling_combinations if c.kind == "colour_block"]
    assert colour_blocks
    piece_colours = {piece["color_name"] for piece in colour_blocks[0].pieces}
    assert piece_colours == {"Dusty Rose", "Ivory"}


def test_generate_recommendations_with_full_preferences(palette):
    profile = make_profile()
    prefs = UserPreferences(
        garment_type="kurta",
        occasion="festive",
        aesthetic="bohemian",
        fit_preference="relaxed",
        preferred_colors=("Sage Green", "Camel", "Imaginary Colour"),
    )
    result = generate_recommendations(palette, profile, prefs)
    assert result.garment_recommendations[0].garment_id == "kurta"
    assert result.preferences["garment_type"] == "kurta"
    first = result.garment_recommendations[0]
    assert first.breakdown["garment_match"] == 1.0
    assert first.breakdown["combined"] == pytest.approx(first.score / 100, abs=1e-3)
    companions = [c.name for c in result.complementary_colors]
    assert "Sage Green" in companions and "Camel" in companions
    assert any(c.is_preferred for c in result.complementary_colors)
    assert any("Imaginary Colour" in note for note in result.notes)
    # First occasion edit is the requested occasion.
    assert result.occasion_suggestions[0].occasion == "festive"
    assert result.occasion_suggestions[0].garment_id == "kurta"


def test_recommendations_are_deterministic_and_serialisable(palette):
    profile = make_profile()
    prefs = UserPreferences(occasion="work", preferred_colors=("Sage Green",))
    first = generate_recommendations(palette, profile, prefs)
    second = generate_recommendations(palette, profile, prefs)
    assert first.to_dict() == second.to_dict()
    payload = json.dumps(first.to_dict())
    assert json.loads(payload)["garment_recommendations"][0]["score"] >= 0


def test_generate_recommendations_validation(palette):
    profile = make_profile()
    with pytest.raises(ValueError):
        generate_recommendations([], profile)
    with pytest.raises(ValueError):
        generate_recommendations(palette, profile, top_n=0)
