"""Tests for texture, pattern, segmentation, shape and fabric analysis."""

from __future__ import annotations

import numpy as np
import pytest

from src.color_analysis.dominant_colors import extract_dominant_colors
from src.fabric_analysis.analyzer import (
    FabricProfile,
    analyze_fabric,
    classify_lightness,
    classify_sheen,
    weighted_lightness,
)
from src.fabric_analysis.pattern_analysis import (
    PATTERN_LABELS,
    analyze_pattern,
    merge_palette_tones,
    repetition_score,
)
from src.fabric_analysis.segmentation import (
    SEGMENTATION_MODES,
    _backdrop_diagnostics,
    segment_foreground,
)
from src.fabric_analysis.shape_analysis import analyze_shape
from src.fabric_analysis.texture_analysis import (
    SURFACE_LABELS,
    analyze_texture,
    classify_surface,
)
from src.preprocessing.image_processor import to_grayscale

from conftest import (
    BEIGE,
    BURGUNDY,
    LAVENDER,
    ROSE,
    WHITE,
    add_noise,
    checker,
    gradient,
    solid,
    stripes,
    two_tone_blocks,
    white_backdrop_subject,
)


# --------------------------------------------------------------------------- #
# Texture
# --------------------------------------------------------------------------- #
def test_solid_and_smooth_gradient_are_smooth(rose_image):
    flat = analyze_texture(solid(ROSE, 200, 280))
    assert flat.surface == "smooth"
    assert flat.edge_density < 0.03
    assert flat.glcm_contrast < 2.0
    assert flat.surface in SURFACE_LABELS

    shaded = analyze_texture(gradient((214, 168, 172), (120, 66, 74)))
    assert shaded.surface == "smooth"


def test_noisy_texture_is_not_smooth():
    heavy = analyze_texture(add_noise(ROSE, 30.0))
    assert heavy.surface != "smooth"
    assert heavy.laplacian_variance > 50
    assert heavy.edge_density > 0.05


def test_texture_feature_ranges_and_serialisation():
    features = analyze_texture(stripes(ROSE, BURGUNDY, period=40, height=240, width=320))
    assert 0.0 <= features.edge_density <= 1.0
    assert 0.0 <= features.glcm_homogeneity <= 1.0
    assert 0.0 <= features.glcm_energy <= 1.0
    assert 0.0 <= features.lbp_entropy <= np.log2(10) + 1e-6
    assert features.lightness_std >= 0
    data = features.to_dict()
    assert data["surface"] == features.surface
    assert "surface_confidence" in data


def test_classify_surface_rule_boundaries():
    label, confidence = classify_surface(edge_density=0.0, glcm_contrast=0.0, glcm_homogeneity=1.0, lbp_entropy=0.0)
    assert (label, confidence) == ("smooth", "medium")
    label, _ = classify_surface(edge_density=0.2, glcm_contrast=5.0, glcm_homogeneity=0.6, lbp_entropy=2.8)
    assert label == "fine-detailed"
    label, confidence = classify_surface(edge_density=0.18, glcm_contrast=18.0, glcm_homogeneity=0.5, lbp_entropy=1.0)
    assert (label, confidence) == ("coarse-textured", "medium")
    label, confidence = classify_surface(edge_density=0.05, glcm_contrast=5.0, glcm_homogeneity=0.7, lbp_entropy=1.0)
    assert (label, confidence) == ("moderately textured", "low")


# --------------------------------------------------------------------------- #
# Pattern
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "image,expected",
    [
        (solid(ROSE, 240, 320), "solid or tonal"),
        (gradient((214, 168, 172), (120, 66, 74), 240, 320), "solid or tonal"),
        (stripes(ROSE, BURGUNDY, period=20, height=240, width=320), "periodic / geometric"),
        (stripes(ROSE, BURGUNDY, period=60, height=240, width=320), "periodic / geometric"),
        (checker(ROSE, BEIGE, cell=24, height=240, width=320), "periodic / geometric"),
        (two_tone_blocks(ROSE, BEIGE, height=240, width=320), "multi-tone"),
        (two_tone_blocks(ROSE, LAVENDER, height=240, width=320), "multi-tone"),
    ],
)
def test_pattern_labels_on_synthetic_images(image, expected):
    palette = extract_dominant_colors(image, k=5, seed=42)
    features = analyze_pattern(image, palette)
    assert features.pattern == expected
    assert features.pattern in PATTERN_LABELS
    assert features.pattern_confidence in {"medium", "low"}


def test_two_tone_blocks_are_not_flagged_periodic():
    for image in (
        gradient((214, 168, 172), (120, 66, 74), 240, 320),
        two_tone_blocks(ROSE, BEIGE, height=240, width=320),
        add_noise(ROSE, 30.0),
    ):
        assert repetition_score(to_grayscale(image)) < 0.4
    periodic = stripes(ROSE, BURGUNDY, period=20, height=240, width=320)
    assert repetition_score(to_grayscale(periodic)) >= 0.55
    checker_image = checker(ROSE, BEIGE, cell=24, height=240, width=320)
    assert repetition_score(to_grayscale(checker_image)) >= 0.55


def test_repetition_score_is_bounded_and_zero_for_solid(rose_image):
    assert repetition_score(to_grayscale(rose_image)) == 0.0
    score = repetition_score(to_grayscale(stripes(ROSE, BURGUNDY, period=10, height=240, width=320)))
    assert 0.0 <= score <= 1.0


def test_tone_merging_groups_shading_of_one_colour(rose_image):
    palette = extract_dominant_colors(rose_image, k=5, seed=42)
    tones = merge_palette_tones(palette)
    assert len(tones) == 1
    assert tones[0]["percentage"] == pytest.approx(100.0, abs=0.05)


def test_pattern_on_real_sample_is_labelled_and_explained(sample_analysis_image):
    palette = extract_dominant_colors(sample_analysis_image, k=5, seed=42)
    features = analyze_pattern(sample_analysis_image, palette)
    assert features.pattern in PATTERN_LABELS
    assert features.color_family_count >= 1
    assert features.top_family_share + features.second_family_share <= 100.01
    data = features.to_dict()
    assert data["repetition_score"] == pytest.approx(features.repetition_score, abs=1e-3)


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def test_auto_mode_keeps_whole_frame_for_closeup_fabric():
    closeup = stripes(ROSE, BURGUNDY, period=20, height=200, width=260)
    result = segment_foreground(closeup, mode="auto")
    assert result.mode_used == "whole"
    assert result.coverage == 1.0
    assert result.mask.shape == closeup.shape[:2]
    assert result.mask.all()


def test_whole_mode_and_invalid_mode(rose_image):
    result = segment_foreground(rose_image, mode="whole")
    assert result.mode_used == "whole"
    assert result.mask.all()
    assert set(SEGMENTATION_MODES) == {"auto", "whole", "grabcut"}
    with pytest.raises(ValueError):
        segment_foreground(rose_image, mode="magic")


def test_auto_mode_segments_plain_backdrop_subject():
    image = white_backdrop_subject(BURGUNDY, size=256, margin=64)
    spread, centre_delta = _backdrop_diagnostics(image)
    assert spread < 1.0
    assert centre_delta > 20.0

    result = segment_foreground(image, mode="auto")
    assert result.mode_used == "grabcut"
    assert 0.05 <= result.coverage <= 0.92
    assert result.mask[128, 128]  # centre belongs to the subject
    assert not result.mask[5, 5]  # border is backdrop
    # Expected square area = 128*128 / 256*256 = 0.25.
    assert result.coverage == pytest.approx(0.25, abs=0.06)


def test_grabcut_falls_back_to_whole_when_no_subject():
    blank = solid(WHITE, 160, 200)
    result = segment_foreground(blank, mode="grabcut")
    assert result.mode_used == "whole"
    assert result.coverage == 1.0
    assert "full frame" in result.notes[0]


def test_forced_grabcut_on_plain_subject():
    image = white_backdrop_subject(ROSE, size=256, margin=64)
    result = segment_foreground(image, mode="grabcut")
    assert result.mode_used == "grabcut"
    assert not result.mask[2, 2]
    assert result.mask[128, 128]
    assert result.summary()["mode_used"] == "grabcut"


# --------------------------------------------------------------------------- #
# Shape
# --------------------------------------------------------------------------- #
def test_shape_on_solid_image_has_no_contours(rose_image):
    shape = analyze_shape(rose_image)
    assert shape.contour_count == 0
    assert shape.bounding_box is None
    assert shape.aspect_ratio is None
    assert shape.source == "canny"
    assert shape.notes


def test_shape_from_mask_describes_subject_box():
    image = white_backdrop_subject(BURGUNDY, size=240, margin=60)  # 120x120 square
    seg = segment_foreground(image, mode="auto")
    shape = analyze_shape(image, mask=seg.mask)
    assert shape.source == "mask"
    assert shape.contour_count == 1
    assert shape.bounding_box is not None
    x, y, w, h = shape.bounding_box
    assert (x, y, w, h) == pytest.approx((60, 60, 120, 120), abs=4)
    assert shape.aspect_ratio == pytest.approx(1.0, abs=0.08)
    assert shape.aspect_label == "near-square"
    assert shape.largest_contour_area_fraction == pytest.approx(0.25, abs=0.04)


def test_shape_wide_mask_is_landscape_and_detects_edges():
    image = white_backdrop_subject(BURGUNDY, size=240, margin=60)
    mask = np.zeros((240, 240), dtype=bool)
    mask[100:140, 40:200] = True  # 40 x 160 rectangle
    shape = analyze_shape(image, mask=mask)
    assert shape.aspect_ratio == pytest.approx(4.0, abs=0.05)
    assert shape.aspect_label == "landscape / wide"
    with pytest.raises(ValueError):
        analyze_shape(image, mask=np.zeros((10, 10), dtype=bool))


# --------------------------------------------------------------------------- #
# Fabric analyzer
# --------------------------------------------------------------------------- #
def test_lightness_and_sheen_classifiers(rose_image):
    palette = extract_dominant_colors(solid((255, 255, 240), 60, 60), k=3)
    assert classify_lightness(palette)[0] == "light"
    assert classify_lightness(palette)[1] > 65

    dark = extract_dominant_colors(solid((40, 20, 30), 60, 60), k=3)
    assert classify_lightness(dark)[0] == "dark"
    assert weighted_lightness(dark) < 20

    mid = extract_dominant_colors(rose_image, k=3)
    assert classify_lightness(mid)[0] == "medium"

    with pytest.raises(ValueError):
        weighted_lightness([])
    assert classify_sheen(5.0) == "low"
    assert classify_sheen(25.0) == "moderate"
    assert classify_sheen(60.0) == "high"


def test_analyze_fabric_end_to_end_on_sample(sample_analysis_image):
    analysis = analyze_fabric(sample_analysis_image)
    assert analysis.profile.surface in SURFACE_LABELS
    assert analysis.profile.pattern in PATTERN_LABELS
    assert analysis.profile.lightness in {"light", "medium", "dark"}
    assert analysis.profile.sheen in {"low", "moderate", "high"}
    assert analysis.observations  # non-empty
    joined = " ".join(analysis.observations).lower()
    assert "not material identifications" in joined
    assert "silk" not in joined.replace("(silk/cotton/linen)", "")
    data = analysis.to_dict()
    for key in ("segmentation", "texture", "pattern", "shape", "profile", "mean_lightness", "observations"):
        assert key in data
    assert data["profile"] == analysis.profile.to_dict()
    assert analysis.mean_lightness == pytest.approx(
        weighted_lightness(extract_dominant_colors(sample_analysis_image, k=5, seed=42)), abs=0.01
    )


def test_analyze_fabric_respects_grabcut_mask_for_palette():
    image = white_backdrop_subject(BURGUNDY, size=240, margin=60)
    analysis = analyze_fabric(image)
    assert analysis.segmentation["mode_used"] == "grabcut"
    assert analysis.shape.source == "mask"
    # Observations mention the plain-backdrop GrabCut region rather than the white backdrop.
    assert any("GrabCut" in note for note in analysis.observations)
    # The profile must be driven by the reddish subject (dark-ish burgundy), not white backdrop.
    assert analysis.profile.lightness in {"dark", "medium"}


def test_fabric_profile_to_dict_roundtrip():
    profile = FabricProfile(
        surface="smooth",
        surface_confidence="medium",
        pattern="solid or tonal",
        pattern_confidence="medium",
        lightness="medium",
        sheen="low",
    )
    data = profile.to_dict()
    assert data == {
        "surface": "smooth",
        "surface_confidence": "medium",
        "pattern": "solid or tonal",
        "pattern_confidence": "medium",
        "lightness": "medium",
        "sheen": "low",
    }
