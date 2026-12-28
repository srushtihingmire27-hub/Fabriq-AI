"""End-to-end pipeline tests (visual analysis + recommendations)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.pipeline import (
    FabriqResult,
    PipelineOptions,
    analyze_fabric_image,
    analyze_visuals,
    recommend_from_visuals,
)
from src.preprocessing.image_loader import ImageNotFoundError, ImageValidationError
from src.recommendation.garment_recommender import UserPreferences
from src.utils.visualization import annotate_bounding_box, mask_overlay, palette_strip

from conftest import BURGUNDY, ROSE, encode_image, solid, white_backdrop_subject


@pytest.fixture(scope="module")
def sample_result(sample_path) -> FabriqResult:
    return analyze_fabric_image(sample_path)


def test_sample_pipeline_result_structure(sample_result):
    result = sample_result
    image = result.visual.image
    assert (image["width"], image["height"]) == (940, 1320)
    assert image["format"] == "PNG"
    assert image["had_alpha"] is True
    assert max(image["analysis_width"], image["analysis_height"]) <= 512
    assert image["resized_for_analysis"] is True

    palette = result.visual.palette
    assert 1 <= len(palette) <= 5
    assert round(sum(c.percentage for c in palette), 6) == 100.0
    assert [c.percentage for c in palette] == sorted((c.percentage for c in palette), reverse=True)
    assert all(c.name and c.hex.startswith("#") for c in palette)

    profile = result.visual.fabric.profile
    assert profile.surface in {"smooth", "fine-detailed", "coarse-textured", "moderately textured"}
    assert profile.pattern in {"solid or tonal", "subtle texture", "periodic / geometric", "multi-tone"}
    assert profile.lightness in {"light", "medium", "dark"}
    assert profile.sheen in {"low", "moderate", "high"}

    recs = result.recommendations
    assert len(recs.garment_recommendations) == 5
    assert len(recs.complementary_colors) >= 4
    assert len(recs.styling_combinations) >= 1
    assert len(recs.occasion_suggestions) == 2

    for key in (
        "load_ms",
        "preprocess_ms",
        "segmentation_ms",
        "palette_ms",
        "fabric_analysis_ms",
        "visual_total_ms",
        "recommendation_ms",
        "total_ms",
    ):
        assert key in result.timings_ms
        assert result.timings_ms[key] >= 0
    assert result.timings_ms["total_ms"] >= result.timings_ms["visual_total_ms"] > 0


def test_result_is_json_serialisable(sample_result):
    payload = sample_result.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert set(decoded) == {"visual", "recommendations", "timings_ms"}
    assert set(decoded["visual"]) == {"image", "options", "palette", "fabric", "timings_ms"}
    assert len(decoded["recommendations"]["garment_recommendations"]) == 5
    assert decoded["visual"]["fabric"]["profile"]["surface"] == sample_result.visual.fabric.profile.surface


def test_pipeline_is_deterministic(sample_path, sample_result):
    again = analyze_fabric_image(sample_path)
    assert again.visual.to_dict()["palette"] == sample_result.visual.to_dict()["palette"]
    assert again.recommendations.to_dict() == sample_result.recommendations.to_dict()
    assert again.to_dict()["visual"]["fabric"] == sample_result.to_dict()["visual"]["fabric"]


def test_preferences_change_recommendations_not_visuals(sample_path):
    visuals = analyze_visuals(sample_path)
    no_prefs = recommend_from_visuals(visuals)
    prefs = UserPreferences(
        garment_type="kurta",
        occasion="festive",
        aesthetic="bohemian",
        fit_preference="relaxed",
        preferred_colors=("Ivory", "Sage Green"),
    )
    with_prefs = recommend_from_visuals(visuals, prefs)
    assert no_prefs.to_dict() != with_prefs.to_dict()
    assert with_prefs.garment_recommendations[0].garment_id == "kurta"
    assert with_prefs.preferences["garment_type"] == "kurta"
    assert any(c.is_preferred for c in with_prefs.complementary_colors)
    # The visual side is unchanged because preferences never touch image analysis.
    visuals_again = analyze_visuals(sample_path)
    assert visuals_again.to_dict()["palette"] == visuals.to_dict()["palette"]
    assert visuals_again.to_dict()["fabric"] == visuals.to_dict()["fabric"]


def test_options_are_honoured(sample_bytes):
    visuals = analyze_visuals(
        sample_bytes,
        PipelineOptions(k=3, color_space="rgb", seed=7, segmentation_mode="whole", matcher_metric="lab76"),
    )
    assert len(visuals.palette) <= 3
    assert visuals.options["k"] == 3
    assert visuals.options["color_space"] == "rgb"
    assert visuals.options["matcher_metric"] == "lab76"
    assert visuals.fabric.segmentation["mode_used"] == "whole"
    assert all(c.metric == "lab76" for c in visuals.palette)


def test_plain_backdrop_image_uses_grabcut_in_pipeline():
    image = white_backdrop_subject(BURGUNDY, size=256, margin=64)
    result = analyze_fabric_image(encode_image(image, "PNG"), options=PipelineOptions(k=3))
    assert result.visual.fabric.segmentation["mode_used"] == "grabcut"
    assert result.visual.mask is not None
    assert result.visual.mask.shape == result.visual.analysis_image.shape[:2]
    # Dominant palette colour should be burgundy-ish (subject), not white backdrop.
    dominant = result.visual.palette[0].rgb
    assert dominant[0] > dominant[1] and dominant[0] > dominant[2]
    assert to_lightness(dominant) < 60


def to_lightness(rgb):
    from src.color_analysis.color_spaces import rgb_to_lch

    return rgb_to_lch(rgb)[0]


def test_k_three_on_sample_still_sums_to_100(sample_path):
    visuals = analyze_visuals(sample_path, PipelineOptions(k=3))
    assert 1 <= len(visuals.palette) <= 3
    assert round(sum(c.percentage for c in visuals.palette), 6) == 100.0


def test_invalid_inputs_raise_validation_errors(tmp_path):
    with pytest.raises(ImageNotFoundError):
        analyze_fabric_image(tmp_path / "missing.png")
    with pytest.raises(ImageValidationError):
        analyze_fabric_image(b"not an image at all")
    with pytest.raises(ImageValidationError):
        analyze_visuals(b"")


def test_invalid_options_raise():
    with pytest.raises(ValueError):
        analyze_visuals(encode_image(solid(ROSE, 40, 40)), PipelineOptions(k=0))
    with pytest.raises(ValueError):
        analyze_visuals(encode_image(solid(ROSE, 40, 40)), PipelineOptions(color_space="hsv"))
    with pytest.raises(ValueError):
        analyze_visuals(encode_image(solid(ROSE, 40, 40)), PipelineOptions(segmentation_mode="bad"))
    with pytest.raises(ValueError):
        analyze_visuals(encode_image(solid(ROSE, 40, 40)), PipelineOptions(matcher_metric="bad"))


# --------------------------------------------------------------------------- #
# Visualisation helpers
# --------------------------------------------------------------------------- #
def test_palette_strip_proportions(sample_result):
    strip = palette_strip(sample_result.visual.palette, width=500, height=80)
    assert strip.shape == (80, 500, 3)
    assert strip.dtype == np.uint8
    # First colour occupies leftmost pixels with its exact RGB value.
    assert tuple(strip[0, 0]) == sample_result.visual.palette[0].rgb
    # Last colour occupies the right edge.
    assert tuple(strip[0, -1]) == sample_result.visual.palette[-1].rgb
    with pytest.raises(ValueError):
        palette_strip([], width=10, height=10)


def test_mask_overlay_and_bbox_annotation():
    image = solid(ROSE, 60, 80)
    mask = np.zeros((60, 80), dtype=bool)
    mask[20:40, 30:50] = True
    overlay = mask_overlay(image, mask)
    assert overlay.shape == image.shape
    assert tuple(overlay[25, 35]) == ROSE  # inside mask is untouched
    assert overlay[0, 0].mean() < ROSE[0]  # outside is desaturated + dimmed
    assert np.array_equal(mask_overlay(image, None), image)
    with pytest.raises(ValueError):
        mask_overlay(image, np.zeros((10, 10), dtype=bool))

    boxed = annotate_bounding_box(image, (10, 10, 30, 20))
    assert boxed.shape == image.shape
    assert not np.array_equal(boxed, image)
    assert np.array_equal(annotate_bounding_box(image, None), image)
