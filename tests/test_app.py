"""UI-level tests for the Streamlit app (rendering helpers + AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

from src.color_analysis.dominant_colors import extract_dominant_colors
from src.color_analysis.color_matcher import default_matcher
from src.fabric_analysis.analyzer import FabricProfile
from src.pipeline import analyze_visuals
from src.recommendation.garment_recommender import UserPreferences
from src.recommendation.recommendation_engine import generate_recommendations

from conftest import ROSE, solid


# --------------------------------------------------------------------------- #
# Pure HTML helpers (fast, no Streamlit runtime needed)
# --------------------------------------------------------------------------- #
def test_html_helpers_escape_untrusted_text():
    import app

    assert app._esc("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert "&quot;" in app._esc('a"b')
    assert app._esc("plain & simple") == "plain &amp; simple"


def test_palette_cards_render_names_hex_percentages_and_alternative():
    import app

    palette = default_matcher().name_palette(extract_dominant_colors(solid(ROSE, 60, 60), k=2))
    html = app.palette_cards_html(palette)
    assert palette[0].name in html
    assert palette[0].hex in html
    assert "100.0%" in html
    assert 'class="fq-swatch-block"' in html


def test_garment_and_companion_cards_include_reasons_and_breakdown():
    import app

    matcher = default_matcher()
    palette = matcher.name_palette(extract_dominant_colors(solid(ROSE, 60, 60), k=2))
    profile = FabricProfile("smooth", "medium", "solid or tonal", "medium", "medium", "low")
    recs = generate_recommendations(palette, profile, UserPreferences(garment_type="shirt"))
    html = app.garment_cards_html(recs.garment_recommendations, recs.preferences)
    assert "<h3>Shirt</h3>" in html
    assert "Score breakdown" in html
    assert "Combined (55% fabric" in html
    assert app._esc(recs.garment_recommendations[0].reasons[0]) in html

    companion_html = app.companion_cards_html(recs.complementary_colors)
    for item in recs.complementary_colors:
        assert item.name in companion_html
        assert item.hex in companion_html
    combo_html = app.combination_cards_html(recs.styling_combinations)
    assert "fq-pieces" in combo_html
    occasion_html = app.occasion_cards_html(recs.occasion_suggestions)
    assert recs.occasion_suggestions[0].occasion.title() in occasion_html


# --------------------------------------------------------------------------- #
# Streamlit AppTest
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app_test():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    return at


def test_landing_page_renders_without_exceptions(app_test):
    assert not app_test.exception
    rendered = " ".join(m.value for m in app_test.markdown)
    assert "Fabriq" in rendered
    assert "Fabric intelligence studio" in rendered
    labels = [s.label for s in app_test.selectbox]
    assert labels == [
        "Preferred garment",
        "Occasion",
        "Aesthetic",
        "Fit preference",
        "Clustering colour space",
        "Region mode",
        "Colour-naming metric",
    ]
    assert [b.label for b in app_test.button] == ["Try the sample fabric", "Clear styling brief"]
    assert len(app_test.slider) == 1


def test_sample_flow_renders_full_analysis(app_test):
    sample_button = next(b for b in app_test.button if b.key == "sample_btn")
    sample_button.click().run()
    assert not app_test.exception
    rendered = " ".join(m.value for m in app_test.markdown)
    assert "Dominant palette" in rendered
    assert "What the analysis sees" in rendered
    assert "Garment recommendations" in rendered or "What this fabric could become" in rendered
    assert "Companion colours" in rendered
    assert "Styling combinations" in rendered
    assert "Occasion edit" in rendered
    assert "Rosybrown" in rendered or "Mauve" in rendered


def test_preferences_rerank_and_clear(app_test):
    # Apply a garment preference in the sidebar and rerun.
    garment_select = next(s for s in app_test.selectbox if s.label == "Preferred garment")
    garment_select.set_value("kurta").run()
    assert not app_test.exception
    rendered = " ".join(m.value for m in app_test.markdown)
    assert "Garment: Kurta" in rendered
    assert "01 · One-piece" in rendered
    # Kurta must be the first garment card (rank 01) after preference boost.
    first_card_index = next(i for i, m in enumerate(app_test.markdown) if 'class="fq-card"' in m.value and "01 ·" in m.value)
    assert "<h3>Kurta</h3>" in app_test.markdown[first_card_index].value

    clear_button = next(b for b in app_test.button if b.label == "Clear styling brief")
    clear_button.click().run()
    assert not app_test.exception
    garment_select = next(s for s in app_test.selectbox if s.label == "Preferred garment")
    assert garment_select.value is None
    rendered = " ".join(m.value for m in app_test.markdown)
    assert "Garment: Kurta" not in rendered


def test_analysis_settings_change_palette_size(app_test):
    import streamlit as st  # noqa: F401  (AppTest drives the session state)

    slider = app_test.slider[0]
    slider.set_value(3).run()
    assert not app_test.exception
    rendered = " ".join(m.value for m in app_test.markdown)
    assert "k=3" in rendered
