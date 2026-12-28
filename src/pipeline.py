"""End-to-end Fabriq AI pipeline.

``analyze_visuals`` handles the expensive image work (load -> preprocess ->
segment -> palette -> fabric analysis) and is cached by the UI.
``recommend_from_visuals`` turns the visual result + preferences into
recommendations.  ``analyze_fabric_image`` chains both for scripts/tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.color_analysis.color_matcher import ColorMatcher, NamedColor, default_matcher
from src.color_analysis.dominant_colors import extract_dominant_colors
from src.fabric_analysis.analyzer import FabricAnalysis, analyze_fabric
from src.fabric_analysis.segmentation import segment_foreground
from src.preprocessing.image_loader import ImageSource, load_image
from src.preprocessing.image_processor import DEFAULT_MAX_SIDE, resize_for_analysis
from src.recommendation.recommendation_engine import (
    RecommendationResult,
    generate_recommendations,
)
from src.recommendation.garment_recommender import UserPreferences


@dataclass(frozen=True)
class PipelineOptions:
    """Tunable parameters for reproducible analysis."""

    k: int = 5
    color_space: str = "lab"
    seed: int = 42
    segmentation_mode: str = "auto"
    matcher_metric: str = "ciede2000"
    max_side: int = DEFAULT_MAX_SIDE

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "color_space": self.color_space,
            "seed": self.seed,
            "segmentation_mode": self.segmentation_mode,
            "matcher_metric": self.matcher_metric,
            "max_side": self.max_side,
        }


@dataclass(frozen=True)
class VisualAnalysisResult:
    """Everything derived from the image alone (independent of preferences)."""

    image: dict
    options: dict
    palette: tuple[NamedColor, ...]
    fabric: FabricAnalysis
    timings_ms: dict
    analysis_image: np.ndarray = field(repr=False, compare=False)
    mask: np.ndarray | None = field(repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "image": self.image,
            "options": self.options,
            "palette": [color.to_dict() for color in self.palette],
            "fabric": self.fabric.to_dict(),
            "timings_ms": self.timings_ms,
        }


@dataclass(frozen=True)
class FabriqResult:
    """Full result: visuals + recommendations + timings."""

    visual: VisualAnalysisResult
    recommendations: RecommendationResult
    timings_ms: dict

    def to_dict(self) -> dict:
        return {
            "visual": self.visual.to_dict(),
            "recommendations": self.recommendations.to_dict(),
            "timings_ms": self.timings_ms,
        }


def analyze_visuals(
    source: ImageSource,
    options: PipelineOptions | None = None,
    *,
    matcher: ColorMatcher | None = None,
) -> VisualAnalysisResult:
    """Run image loading, segmentation, palette extraction and fabric analysis."""
    opts = options or PipelineOptions()
    matcher = matcher or default_matcher()

    wall_start = time.perf_counter()

    t0 = time.perf_counter()
    loaded = load_image(source)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    analysis_rgb = resize_for_analysis(loaded.rgb, opts.max_side)
    preprocess_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    segmentation = segment_foreground(analysis_rgb, mode=opts.segmentation_mode)
    segmentation_ms = (time.perf_counter() - t0) * 1000.0
    mask = segmentation.mask if segmentation.mode_used == "grabcut" else None

    t0 = time.perf_counter()
    palette_raw = extract_dominant_colors(
        analysis_rgb,
        k=opts.k,
        color_space=opts.color_space,
        seed=opts.seed,
        mask=mask,
    )
    palette = matcher.name_palette(palette_raw, metric=opts.matcher_metric)
    palette_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    fabric = analyze_fabric(
        analysis_rgb,
        palette_raw,
        segmentation=segmentation,
        seed=opts.seed,
    )
    fabric_ms = (time.perf_counter() - t0) * 1000.0

    visual_total_ms = (time.perf_counter() - wall_start) * 1000.0

    image_info = loaded.info.to_dict()
    image_info.update(
        {
            "analysis_width": int(analysis_rgb.shape[1]),
            "analysis_height": int(analysis_rgb.shape[0]),
            "resized_for_analysis": bool(
                (analysis_rgb.shape[0], analysis_rgb.shape[1])
                != (loaded.rgb.shape[0], loaded.rgb.shape[1])
            ),
        }
    )

    timings = {
        "load_ms": round(load_ms, 2),
        "preprocess_ms": round(preprocess_ms, 2),
        "segmentation_ms": round(segmentation_ms, 2),
        "palette_ms": round(palette_ms, 2),
        "fabric_analysis_ms": round(fabric_ms, 2),
        "visual_total_ms": round(visual_total_ms, 2),
    }

    return VisualAnalysisResult(
        image=image_info,
        options=opts.to_dict(),
        palette=tuple(palette),
        fabric=fabric,
        timings_ms=timings,
        analysis_image=analysis_rgb,
        mask=mask,
    )


def recommend_from_visuals(
    visuals: VisualAnalysisResult,
    preferences: UserPreferences | None = None,
    *,
    matcher: ColorMatcher | None = None,
    top_n: int = 5,
) -> RecommendationResult:
    """Generate recommendations for an existing visual analysis."""
    return generate_recommendations(
        visuals.palette,
        visuals.fabric.profile,
        preferences,
        matcher=matcher or default_matcher(),
        top_n=top_n,
    )


def analyze_fabric_image(
    source: ImageSource | Path,
    preferences: UserPreferences | None = None,
    options: PipelineOptions | None = None,
    *,
    matcher: ColorMatcher | None = None,
) -> FabriqResult:
    """Full pipeline: image -> visuals -> recommendations."""
    visuals = analyze_visuals(source, options, matcher=matcher)
    t0 = time.perf_counter()
    recommendations = recommend_from_visuals(visuals, preferences, matcher=matcher)
    recommendation_ms = (time.perf_counter() - t0) * 1000.0

    timings = dict(visuals.timings_ms)
    timings["recommendation_ms"] = round(recommendation_ms, 2)
    timings["total_ms"] = round(visuals.timings_ms["visual_total_ms"] + recommendation_ms, 2)
    return FabriqResult(visual=visuals, recommendations=recommendations, timings_ms=timings)
