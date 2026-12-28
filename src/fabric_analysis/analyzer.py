"""Orchestrate the fabric visual analysis: segmentation -> texture/pattern/shape.

Outputs honest, clearly-labelled observations.  Nothing here claims to
identify a material (silk/cotton/linen) or a garment category.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.color_analysis.dominant_colors import DominantColor, extract_dominant_colors
from src.fabric_analysis.pattern_analysis import PatternFeatures, analyze_pattern
from src.fabric_analysis.segmentation import (
    SegmentationResult,
    segment_foreground,
)
from src.fabric_analysis.shape_analysis import ShapeFeatures, analyze_shape
from src.fabric_analysis.texture_analysis import TextureFeatures, analyze_texture
from src.preprocessing.image_processor import ensure_single_image

# Weighted mean CIELAB lightness thresholds.
_LIGHT_L = 65.0
_DARK_L = 38.0
# 5-95 percentile lightness-range thresholds for the sheen/relief cue.
_SHEEN_HIGH = 45.0
_SHEEN_MODERATE = 20.0


@dataclass(frozen=True)
class FabricProfile:
    """Compact categorical summary consumed by the recommendation engine."""

    surface: str  # "smooth" | "fine-detailed" | "coarse-textured" | "moderately textured"
    surface_confidence: str
    pattern: str  # "solid or tonal" | "subtle texture" | "periodic / geometric" | "multi-tone"
    pattern_confidence: str
    lightness: str  # "light" | "medium" | "dark"
    sheen: str  # "high" | "moderate" | "low" (lightness-variation cue, not material)

    def to_dict(self) -> dict:
        return {
            "surface": self.surface,
            "surface_confidence": self.surface_confidence,
            "pattern": self.pattern,
            "pattern_confidence": self.pattern_confidence,
            "lightness": self.lightness,
            "sheen": self.sheen,
        }


@dataclass(frozen=True)
class FabricAnalysis:
    """Full fabric-analysis result (JSON-serialisable via :meth:`to_dict`)."""

    segmentation: dict
    texture: TextureFeatures
    pattern: PatternFeatures
    shape: ShapeFeatures
    profile: FabricProfile
    mean_lightness: float
    observations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "segmentation": self.segmentation,
            "texture": self.texture.to_dict(),
            "pattern": self.pattern.to_dict(),
            "shape": self.shape.to_dict(),
            "profile": self.profile.to_dict(),
            "mean_lightness": round(self.mean_lightness, 2),
            "observations": list(self.observations),
        }


def weighted_lightness(palette: Sequence[DominantColor]) -> float:
    """Percentage-weighted mean CIELAB L* of a palette."""
    if not palette:
        raise ValueError("palette must contain at least one colour.")
    total = sum(c.percentage for c in palette)
    if total <= 0:
        raise ValueError("palette percentages must sum to a positive value.")
    return float(sum(c.lab[0] * c.percentage for c in palette) / total)


def classify_lightness(palette: Sequence[DominantColor]) -> tuple[str, float]:
    """Classify the overall palette tone as light / medium / dark."""
    lightness = weighted_lightness(palette)
    if lightness >= _LIGHT_L:
        return "light", lightness
    if lightness <= _DARK_L:
        return "dark", lightness
    return "medium", lightness


def classify_sheen(lightness_range: float) -> str:
    """Coarse lightness-variation cue (high = pronounced sheen/folds/highlights)."""
    if lightness_range >= _SHEEN_HIGH:
        return "high"
    if lightness_range >= _SHEEN_MODERATE:
        return "moderate"
    return "low"


def _build_observations(
    texture: TextureFeatures,
    pattern: PatternFeatures,
    shape: ShapeFeatures,
    profile: FabricProfile,
    segmentation: SegmentationResult,
    mean_lightness: float,
) -> tuple[str, ...]:
    notes: list[str] = []

    notes.append(
        f"Surface detail reads as {texture.surface.replace('-', ' ')} "
        f"({texture.surface_confidence} confidence, heuristic): Canny edge density "
        f"{texture.edge_density:.3f}, GLCM contrast {texture.glcm_contrast:.1f}, "
        f"LBP entropy {texture.lbp_entropy:.2f} bits."
    )

    notes.append(
        f"Tone reads as {profile.lightness} with {profile.sheen} lightness variation "
        f"(weighted L* ≈ {mean_lightness:.0f}; 5-95 range ≈ {texture.lightness_range:.0f}). "
        "This reflects sheen, folds or lighting rather than a material identity."
    )

    if pattern.pattern == "periodic / geometric":
        notes.append(
            "Repetition detected (autocorrelation score "
            f"{pattern.repetition_score:.2f}): the layout looks periodic — possible stripes, "
            "checks, or a regular weave/print."
        )
    elif pattern.pattern == "multi-tone":
        notes.append(
            f"{pattern.color_family_count} distinct colour families are present "
            f"(top family ≈ {pattern.top_family_share:.0f}%, next ≈ {pattern.second_family_share:.0f}%): "
            "could be a print, colour-block, or more than one fabric in frame."
        )
    elif pattern.pattern == "subtle texture":
        notes.append(
            "Colour structure stays within one colour family but shows fine spatial detail "
            "(subtle self-coloured texture or tone-on-tone pattern)."
        )
    else:
        notes.append(
            "Colour structure reads as solid or tonal: shading and folds stay within one "
            f"colour family (top family ≈ {pattern.top_family_share:.0f}%)."
        )

    notes.extend(segmentation.notes)

    if shape.bounding_box is not None and shape.aspect_ratio is not None:
        x, y, w, h = shape.bounding_box
        notes.append(
            f"Largest visible region spans {w}x{h} px (aspect {shape.aspect_ratio:.2f}, "
            f"{shape.aspect_label}). Edge/contour geometry is not a garment-category classifier."
        )
    else:
        notes.append("No contours were found for edge/shape geometry.")

    notes.append(
        "These are heuristic visual observations from classical image processing, not "
        "material identifications (silk/cotton/linen) or garment-category predictions."
    )
    return tuple(notes)


def analyze_fabric(
    image_rgb: np.ndarray,
    palette: Sequence[DominantColor] | None = None,
    *,
    segmentation_mode: str = "auto",
    segmentation: SegmentationResult | None = None,
    seed: int = 42,
) -> FabricAnalysis:
    """Run segmentation, texture, pattern and shape analysis on one image.

    If ``palette`` is not supplied it is extracted on the fly (k=5 in Lab)
    using the foreground mask when segmentation found one.
    """
    image = ensure_single_image(image_rgb)
    seg = segmentation or segment_foreground(image, mode=segmentation_mode)
    mask = seg.mask if seg.mode_used == "grabcut" else None
    if not palette:
        palette = extract_dominant_colors(image, k=5, color_space="lab", seed=seed, mask=mask)

    # For product-style images (GrabCut), restrict texture/pattern to the
    # bounding box of the segmented subject so the backdrop does not dominate.
    working = image
    if seg.mode_used == "grabcut":
        ys, xs = seg.mask.nonzero()
        if len(xs) > 0 and len(ys) > 0:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            working = image[y0:y1, x0:x1]

    texture = analyze_texture(working)
    pattern = analyze_pattern(working, palette, seed=seed)
    shape = analyze_shape(image, mask=mask)

    lightness, mean_l = classify_lightness(palette)
    sheen = classify_sheen(texture.lightness_range)

    profile = FabricProfile(
        surface=texture.surface,
        surface_confidence=texture.surface_confidence,
        pattern=pattern.pattern,
        pattern_confidence=pattern.pattern_confidence,
        lightness=lightness,
        sheen=sheen,
    )
    observations = _build_observations(
        texture, pattern, shape, profile, seg, mean_l
    )
    return FabricAnalysis(
        segmentation=seg.summary(),
        texture=texture,
        pattern=pattern,
        shape=shape,
        profile=profile,
        mean_lightness=mean_l,
        observations=observations,
    )
