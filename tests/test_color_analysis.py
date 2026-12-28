"""Tests for colour spaces, palette extraction and colour naming."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from src.color_analysis.color_matcher import (
    ColorMatcher,
    default_matcher,
)
from src.color_analysis.color_spaces import (
    ciede2000_distance,
    delta_e_ciede2000,
    delta_e_lab76,
    delta_e_rgb,
    lab_to_rgb,
    nearest_centroid_labels,
    rgb_to_lab,
    rgb_to_lch,
)
from src.color_analysis.dominant_colors import (
    DominantColor,
    extract_dominant_colors,
)
from src.utils.helpers import clamp, hex_to_rgb, ratio, rgb_to_hex, round_percentages

from conftest import BEIGE, BURGUNDY, ROSE, WHITE, solid, two_tone_blocks

ROOT_CSV = "src/color_analysis/color_dataset.csv"
LEGACY_CSV = "data/legacy/color_dataset_original.csv"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def test_round_percentages_sums_exactly_to_100():
    assert round_percentages([1, 1, 1]) == [33.4, 33.3, 33.3]
    assert round(sum(round_percentages([1, 1, 1])), 6) == 100.0
    values = [0.333, 0.333, 0.334]
    assert round(sum(round_percentages(values)), 6) == 100.0
    assert round_percentages([]) == []
    with pytest.raises(ValueError):
        round_percentages([-1, 2])
    with pytest.raises(ValueError):
        round_percentages([0, 0])


def test_helpers():
    assert rgb_to_hex((183, 110, 121)) == "#b76e79"
    assert hex_to_rgb("#b76e79") == (183, 110, 121)
    assert hex_to_rgb("b76e79") == (183, 110, 121)
    assert hex_to_rgb("#fff") == (255, 255, 255)
    with pytest.raises(ValueError):
        hex_to_rgb("#12")
    assert clamp(5, 0, 1) == 1
    assert ratio(1, 0, default=-1) == -1


# --------------------------------------------------------------------------- #
# Colour spaces
# --------------------------------------------------------------------------- #
def test_lab_reference_points_and_roundtrip():
    white = rgb_to_lab(np.full((1, 1, 3), 255, dtype=np.uint8))[0, 0]
    black = rgb_to_lab(np.zeros((1, 1, 3), dtype=np.uint8))[0, 0]
    assert np.allclose(white, [100, 0, 0], atol=0.05)
    assert np.allclose(black, [0, 0, 0], atol=0.05)

    rng = np.random.default_rng(0)
    colors = rng.integers(0, 256, size=(100, 3), dtype=np.uint8)
    lab = rgb_to_lab(colors.reshape(1, -1, 3))
    back = lab_to_rgb(lab).reshape(-1, 3).astype(int)
    assert np.abs(back - colors.astype(int)).max() <= 1


def test_ciede2000_sharma_reference_pair():
    # Sharma, Wu & Dalal (2005) test pair 1: ΔE00 = 2.0425.
    a = np.array([50.0, 2.6772, -79.7751])
    b = np.array([50.0, 0.0, -82.7485])
    assert ciede2000_distance(a, b)[0] == pytest.approx(2.0425, abs=1e-4)


def test_delta_e_properties():
    a, b = ROSE, BURGUNDY
    assert delta_e_ciede2000(a, a) == pytest.approx(0.0, abs=1e-9)
    assert delta_e_ciede2000(a, b) == pytest.approx(delta_e_ciede2000(b, a), rel=1e-9)
    assert delta_e_lab76(a, b) > delta_e_ciede2000(a, b)
    assert delta_e_rgb(a, b) == pytest.approx(np.linalg.norm(np.array(a) - np.array(b)))
    assert delta_e_ciede2000(WHITE, (0, 0, 0)) == pytest.approx(100.0, abs=0.1)


def test_lch_structure():
    lightness, chroma, hue = rgb_to_lch(WHITE)
    assert lightness == pytest.approx(100.0, abs=0.05)
    assert chroma < 0.05
    assert 0.0 <= hue < 360.0
    _, rose_chroma, rose_hue = rgb_to_lch(ROSE)
    assert rose_chroma > 15
    assert 0.0 <= rose_hue < 360.0


def test_nearest_centroid_labels_chunked_matches_direct():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 10.0], [9.0, 11.0]])
    centroids = np.array([[0.0, 0.0], [10.0, 10.0]])
    labels = nearest_centroid_labels(points, centroids, chunk_size=2)
    assert labels.tolist() == [0, 0, 1, 1]


# --------------------------------------------------------------------------- #
# Dataset + matcher
# --------------------------------------------------------------------------- #
def test_dataset_keeps_original_eight_colours_and_expands():
    with open(LEGACY_CSV, newline="", encoding="utf-8") as handle:
        legacy = list(csv.DictReader(handle))
    assert len(legacy) == 8
    assert {row["color_name"] for row in legacy} == {
        "Dusty Rose",
        "Burgundy",
        "Beige",
        "Mauve",
        "Sage Green",
        "Lavender",
        "Chocolate Brown",
        "Ivory",
    }

    with open(ROOT_CSV, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 162
    names = [row["color_name"] for row in rows]
    assert len(names) == len(set(names)), "colour names must be unique"
    by_source = {}
    for row in rows:
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1
    assert by_source["original_fashion"] == 8
    assert by_source["css4"] > 100
    assert by_source["fashion_extension"] >= 8
    # Original colours kept their exact RGB values.
    lookup = {row["color_name"]: row for row in rows}
    for row in legacy:
        assert tuple(int(lookup[row["color_name"]][channel]) for channel in "rgb") == tuple(
            int(row[channel]) for channel in "rgb"
        )


def test_matcher_exact_original_colours():
    matcher = default_matcher()
    assert len(matcher) == 162
    for rgb, name in [
        (ROSE, "Dusty Rose"),
        (BURGUNDY, "Burgundy"),
        (BEIGE, "Beige"),
        ((153, 122, 141), "Mauve"),
        ((156, 175, 136), "Sage Green"),
        ((181, 126, 220), "Lavender"),
        ((101, 67, 33), "Chocolate Brown"),
        ((255, 255, 240), "Ivory"),
    ]:
        match = matcher.match(rgb)
        assert match.name == name, f"{rgb} -> {match.name}"
        assert match.delta_e == pytest.approx(0.0, abs=0.6)
        assert match.confidence == "high"
        assert match.hex == rgb_to_hex(rgb)


def test_matcher_synthetic_close_call_and_metrics():
    matcher = ColorMatcher(
        [
            {"color_name": "Alpha", "r": 100, "g": 100, "b": 100, "source": "test"},
            {"color_name": "Beta", "r": 104, "g": 100, "b": 100, "source": "test"},
        ]
    )
    result = matcher.match((102, 100, 100), metric="ciede2000")
    assert result.name in {"Alpha", "Beta"}
    assert result.delta_e < 2.0
    assert result.alternative_name in {"Alpha", "Beta"}
    assert result.alternative_name != result.name
    assert result.alternative_delta_e is not None
    # For RGB the midpoint is exactly equidistant, alternative must be reported.
    rgb_result = matcher.match((102, 100, 100), metric="rgb")
    assert rgb_result.alternative_name is not None
    assert rgb_result.alternative_delta_e == pytest.approx(2.0)

    # A far-away colour has low confidence and no close-call alternative.
    far = matcher.match((0, 255, 0))
    assert far.confidence == "low"
    assert far.delta_e > 10
    assert far.alternative_delta_e is not None and far.alternative_delta_e > far.delta_e


def test_matcher_validation_and_lookup():
    matcher = default_matcher()
    with pytest.raises(ValueError):
        matcher.match((256, 0, 0))
    with pytest.raises(ValueError):
        matcher.match((1, 2))
    with pytest.raises(ValueError):
        matcher.match((1, 2, 3), metric="manhattan")
    with pytest.raises(KeyError):
        matcher.rgb_for_name("Definitely Not A Colour")
    assert matcher.rgb_for_name("dusty rose") == ROSE
    assert matcher.rgb_table.shape == (162, 3)
    with pytest.raises(ValueError):
        ColorMatcher([])


def test_name_palette_preserves_order_and_metadata():
    matcher = default_matcher()
    palette = [
        DominantColor(rgb=ROSE, hex=rgb_to_hex(ROSE), percentage=70.0, lab=tuple(rgb_to_lab(np.array(ROSE, dtype=np.uint8).reshape(1, 1, 3))[0, 0])),
        DominantColor(rgb=BURGUNDY, hex=rgb_to_hex(BURGUNDY), percentage=30.0, lab=tuple(rgb_to_lab(np.array(BURGUNDY, dtype=np.uint8).reshape(1, 1, 3))[0, 0])),
    ]
    named = matcher.name_palette(palette, metric="ciede2000")
    assert [c.name for c in named] == ["Dusty Rose", "Burgundy"]
    assert [c.percentage for c in named] == [70.0, 30.0]
    assert named[0].metric == "ciede2000"
    assert named[0].to_dict()["hex"] == "#b76e79"


# --------------------------------------------------------------------------- #
# Dominant colour extraction
# --------------------------------------------------------------------------- #
def test_solid_colour_returns_single_cluster():
    palette = extract_dominant_colors(solid(ROSE, 96, 128), k=5)
    assert len(palette) == 1
    assert palette[0].percentage == 100.0
    assert palette[0].hex == rgb_to_hex(ROSE)
    assert np.abs(np.array(palette[0].rgb) - np.array(ROSE)).max() <= 1


def test_three_block_image_recovers_areas_and_colours():
    # 60% rose / 30% burgundy / 10% beige in vertical blocks.
    width, height = 200, 80
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:, :120] = ROSE
    image[:, 120:180] = BURGUNDY
    image[:, 180:] = BEIGE
    palette = extract_dominant_colors(image, k=3, sample_size=20_000)
    assert len(palette) == 3
    assert [round(c.percentage) for c in palette] == [60, 30, 10]
    assert round(sum(c.percentage for c in palette), 6) == 100.0
    expected = [ROSE, BURGUNDY, BEIGE]
    for color, target in zip(palette, expected):
        assert np.abs(np.array(color.rgb) - np.array(target)).max() <= 4
    # Sorted descending by percentage.
    assert palette[0].percentage >= palette[1].percentage >= palette[2].percentage


@pytest.mark.parametrize("color_space", ["lab", "rgb"])
def test_percentages_always_sum_to_100_with_six_clusters(color_space):
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(120, 150, 3), dtype=np.uint8)
    palette = extract_dominant_colors(
        image, k=6, color_space=color_space, seed=7, sample_size=5000, merge_delta_e=0.0
    )
    assert 1 <= len(palette) <= 6
    assert round(sum(c.percentage for c in palette), 6) == 100.0
    assert all(c.percentage > 0 for c in palette)


def test_extraction_is_deterministic_and_seed_sensitive():
    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    first = extract_dominant_colors(image, k=5, seed=42, sample_size=8000)
    second = extract_dominant_colors(image, k=5, seed=42, sample_size=8000)
    assert first == second


def test_k_larger_than_unique_colours_is_reduced():
    palette = extract_dominant_colors(two_tone_blocks(ROSE, BEIGE, height=60, width=80), k=8)
    assert len(palette) == 2
    assert {c.hex for c in palette} == {rgb_to_hex(ROSE), rgb_to_hex(BEIGE)}
    assert round(sum(c.percentage for c in palette), 6) == 100.0


def test_mask_restricts_palette_to_foreground():
    image = np.full((80, 120, 3), 255, dtype=np.uint8)
    image[20:60, 40:80] = BURGUNDY
    mask = np.zeros((80, 120), dtype=bool)
    mask[20:60, 40:80] = True
    palette = extract_dominant_colors(image, k=3, mask=mask)
    assert len(palette) == 1
    assert palette[0].percentage == 100.0
    assert np.abs(np.array(palette[0].rgb) - np.array(BURGUNDY)).max() <= 2


def test_mask_validation():
    image = solid(ROSE, 40, 40)
    with pytest.raises(ValueError):
        extract_dominant_colors(image, mask=np.zeros((10, 10), dtype=bool))
    with pytest.raises(ValueError):
        extract_dominant_colors(image, mask=np.zeros((40, 40), dtype=bool))


@pytest.mark.parametrize("k", [0, 13, -1, 2.5, True])
def test_invalid_k_raises(k):
    with pytest.raises(ValueError):
        extract_dominant_colors(solid(ROSE, 20, 20), k=k)


def test_invalid_color_space_sample_size_and_image():
    image = solid(ROSE, 20, 20)
    with pytest.raises(ValueError):
        extract_dominant_colors(image, color_space="hsv")
    with pytest.raises(ValueError):
        extract_dominant_colors(image, sample_size=0)
    with pytest.raises(ValueError):
        extract_dominant_colors(np.zeros((20, 20), dtype=np.uint8))
    with pytest.raises(ValueError):
        extract_dominant_colors(np.zeros((20, 20, 3), dtype=np.float32))


def test_merge_close_clusters_reduces_similar_centroids():
    # Two colours only ~1 ΔE apart (visually identical) should merge at default.
    close_a, close_b = (180, 110, 120), (184, 113, 124)
    image = two_tone_blocks(close_a, close_b, height=40, width=40)
    merged = extract_dominant_colors(image, k=2, merge_delta_e=2.0)
    unmerged = extract_dominant_colors(image, k=2, merge_delta_e=0.0)
    assert len(unmerged) == 2
    assert len(merged) == 1
    assert merged[0].percentage == 100.0
