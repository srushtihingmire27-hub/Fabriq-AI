"""Foreground / background separation.

Two honest regimes are supported because a single algorithm cannot serve both:

* **Close-up fabric photo** - the whole frame is the sample; the mask is
  everything (``whole`` mode).
* **Garment / product photo on a plain backdrop** - classical **GrabCut**
  (iterative graph-cut with colour GMMs) separates the subject.  GrabCut is
  good when the backdrop is fairly uniform and fails on busy backgrounds,
  which is why ``auto`` mode first tests backdrop uniformity and falls back
  to ``whole`` when the scene doesn't look like a product shot.

No neural segmentation model is required; ``rembg``/U2-Net could be added
behind the same interface for messy real-world photos.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000

from src.color_analysis.color_spaces import rgb_to_lab
from src.preprocessing.image_processor import (
    ensure_single_image,
    resize_for_analysis,
    rgb_to_bgr,
)

SEGMENTATION_MODES = ("auto", "whole", "grabcut")
_GRABCUT_MAX_SIDE = 384
_PLAUSIBLE_COVERAGE = (0.05, 0.92)


@dataclass(frozen=True)
class SegmentationResult:
    """Foreground mask at the resolution of the image that was passed in."""

    mask: np.ndarray  # bool (H, W); True = analysed region
    mode_used: str  # "whole" or "grabcut"
    coverage: float  # fraction of pixels where mask is True
    notes: tuple[str, ...]

    def summary(self) -> dict:
        return {
            "mode_used": self.mode_used,
            "coverage": round(self.coverage, 4),
            "notes": list(self.notes),
        }


def whole_frame_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Return an all-True mask matching the image shape."""
    image = ensure_single_image(image_rgb)
    return np.ones(image.shape[:2], dtype=bool)


def _backdrop_diagnostics(image_rgb: np.ndarray) -> tuple[float, float]:
    """Measure how backdrop-like the frame border is.

    Returns ``(border_spread, centre_delta)`` in CIEDE2000 units, computed on
    a small 128 px copy.  A plain backdrop gives low spread along the border
    and a large colour difference between border and centre.
    """
    small = resize_for_analysis(image_rgb, 128)
    lab = rgb_to_lab(small).astype(np.float64)  # (h, w, 3)
    border = np.concatenate(
        [lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0
    )
    border_mean = border.mean(axis=0)
    spread = float(
        deltaE_ciede2000(
            border_mean.reshape(1, 1, 3), border.reshape(1, -1, 3)
        ).mean()
    )
    h, w = lab.shape[:2]
    centre = lab[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4), :]
    centre_mean = centre.reshape(-1, 3).mean(axis=0)
    centre_delta = float(
        deltaE_ciede2000(centre_mean.reshape(1, 1, 3), border_mean.reshape(1, 1, 3))[0, 0]
    )
    return spread, centre_delta


def _grabcut_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Run GrabCut with a rectangular foreground prior; return a bool mask."""
    height, width = image_rgb.shape[:2]
    small = resize_for_analysis(image_rgb, _GRABCUT_MAX_SIDE)
    sh, sw = small.shape[:2]
    bgr = rgb_to_bgr(small)

    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    margin = max(2, int(round(0.02 * min(sh, sw))))
    rect = (margin, margin, sw - 2 * margin, sh - 2 * margin)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

    foreground = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)

    # Drop tiny islands (noise) but keep multiple real components.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (foreground > 0).astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(foreground)
    min_area = 0.02 * sh * sw
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label] = 255

    if (sh, sw) != (height, width):
        cleaned = cv2.resize(cleaned, (width, height), interpolation=cv2.INTER_NEAREST)
    return cleaned > 0


def segment_foreground(
    image_rgb: np.ndarray,
    *,
    mode: str = "auto",
) -> SegmentationResult:
    """Compute the region of the image to analyse.

    Parameters
    ----------
    image_rgb:
        RGB uint8 image (typically the resized analysis image).
    mode:
        ``"whole"`` - analyse every pixel (close-up fabric photos).
        ``"grabcut"`` - always attempt GrabCut background removal.
        ``"auto"`` - try GrabCut only when the border looks like a plain
        backdrop, and automatically fall back to ``whole`` if the result is
        implausible (too little or too much coverage).
    """
    image = ensure_single_image(image_rgb)
    if mode not in SEGMENTATION_MODES:
        raise ValueError(f"mode must be one of {SEGMENTATION_MODES}, got {mode!r}.")

    whole = whole_frame_mask(image)
    if mode == "whole":
        return SegmentationResult(
            mask=whole,
            mode_used="whole",
            coverage=1.0,
            notes=("Close-up fabric mode: the entire frame is analysed.",),
        )

    if mode == "auto":
        spread, centre_delta = _backdrop_diagnostics(image)
        if not (spread <= 5.0 and centre_delta >= 8.0):
            return SegmentationResult(
                mask=whole,
                mode_used="whole",
                coverage=1.0,
                notes=(
                    "Frame border does not look like a uniform backdrop "
                    f"(border variation ΔE00 ≈ {spread:.1f}); the full frame is analysed as fabric.",
                ),
            )

    try:
        mask = _grabcut_mask(image)
    except cv2.error as exc:  # pragma: no cover - OpenCV internal failure
        return SegmentationResult(
            mask=whole,
            mode_used="whole",
            coverage=1.0,
            notes=(f"GrabCut could not run ({exc}); the full frame is analysed.",),
        )

    coverage = float(mask.mean())
    low, high = _PLAUSIBLE_COVERAGE
    if not (low <= coverage <= high):
        reason = (
            "did not find a clear foreground subject"
            if mode == "auto"
            else "produced an implausible region"
        )
        return SegmentationResult(
            mask=whole,
            mode_used="whole",
            coverage=1.0,
            notes=(
                f"GrabCut {reason} (coverage {coverage * 100:.0f}%); the full frame is analysed instead.",
            ),
        )

    note = (
        "Plain backdrop detected: foreground separated with GrabCut "
        f"({coverage * 100:.0f}% of the frame kept). Palette and shape use this region."
    )
    return SegmentationResult(mask=mask, mode_used="grabcut", coverage=coverage, notes=(note,))
