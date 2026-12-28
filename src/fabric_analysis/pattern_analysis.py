"""Pattern heuristics from palette structure, spatial mixing and repetition.

Question answered: does the image *read* as a near-solid / tonal cloth, a
subtle self-coloured texture, a periodic design (stripes / checks / visible
regular weave), or a multi-tone piece (print, colour-block, or more than one
fabric in frame)?

Signals (no training data needed)
---------------------------------
* **Colour families** - palette clusters are grouped into families: clusters
  within 12 ΔE00, two near-neutrals, or two chromatic clusters sharing a
  similar hue (< 25° apart) belong together.  Shading of one colour (e.g. a
  satin gradient) therefore counts as *one* family, while dusty rose + ivory
  counts as two.
* **Spatial mixing** - pixels are labelled by merged tone; the fraction of
  pixels that disagree with their 5x5 local majority tone is high for fine
  prints and low for large flat areas.
* **Repetition score** - 2D autocorrelation of the high-pass luminance
  (luminance minus a Gaussian blur, which removes smooth lighting and fold
  shading).  Periodic structures such as stripes or checks align with a
  shifted copy of themselves, creating an interior local maximum in the
  autocorrelation.  The autocorrelation value at the most prominent interior
  local maximum is the repetition score (≈0 for noise/shading, ≈1 for a
  perfectly repeating pattern).
* **Strong-edge ratio** - fraction of pixels with Sobel magnitude > 150.

``pattern`` is a documented heuristic with a confidence label.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from skimage.color import deltaE_ciede2000

from src.color_analysis.color_spaces import nearest_centroid_labels, rgb_to_lab
from src.color_analysis.dominant_colors import DominantColor, extract_dominant_colors
from src.preprocessing.image_processor import (
    ensure_single_image,
    resize_for_analysis,
    to_grayscale,
)

PATTERN_LABELS = (
    "solid or tonal",
    "subtle texture",
    "periodic / geometric",
    "multi-tone",
)

# Thresholds calibrated on synthetic + real fabric images.
_TONE_MERGE_DELTA_E = 12.0
_FAMILY_DELTA_E = 12.0
_FAMILY_HUE_DEGREES = 25.0
_NEUTRAL_CHROMA = 10.0
_CHROMATIC_CHROMA = 10.0
_SPATIAL_SIDE = 160
_REPETITION_SIDE = 256
_REPETITION_SIGMA = 5.0
_REPETITION_MIN_RESIDUAL_STD = 1.5
_PERIODIC_SCORE = 0.55
_MULTI_SECOND_SHARE = 12.0
_SUBTLE_MIXING = 0.18
_SUBTLE_STRONG_EDGES = 0.03
_STRONG_EDGE_THRESHOLD = 150.0


@dataclass(frozen=True)
class PatternFeatures:
    """Spatial/colour-structure measurements plus a heuristic label."""

    dominant_share: float
    secondary_share: float
    max_palette_delta_e: float
    color_family_count: int
    top_family_share: float
    second_family_share: float
    tone_color_count: int
    spatial_mixing: float
    repetition_score: float
    strong_edge_ratio: float
    pattern: str
    pattern_confidence: str

    def to_dict(self) -> dict:
        return {
            "dominant_share": round(self.dominant_share, 2),
            "secondary_share": round(self.secondary_share, 2),
            "max_palette_delta_e": round(self.max_palette_delta_e, 2),
            "color_family_count": self.color_family_count,
            "top_family_share": round(self.top_family_share, 2),
            "second_family_share": round(self.second_family_share, 2),
            "tone_color_count": self.tone_color_count,
            "spatial_mixing": round(self.spatial_mixing, 4),
            "repetition_score": round(self.repetition_score, 4),
            "strong_edge_ratio": round(self.strong_edge_ratio, 4),
            "pattern": self.pattern,
            "pattern_confidence": self.pattern_confidence,
        }


def _lch_from_lab(lab: Sequence[float]) -> tuple[float, float, float]:
    lightness, a_star, b_star = (float(v) for v in lab)
    chroma = float(np.hypot(a_star, b_star))
    hue = float(np.degrees(np.arctan2(b_star, a_star)) % 360.0)
    return lightness, chroma, hue


def _hue_difference(h1: float, h2: float) -> float:
    delta = abs(h1 - h2) % 360.0
    return min(delta, 360.0 - delta)


def _delta_e(lab_a: Sequence[float], lab_b: Sequence[float]) -> float:
    a = np.asarray(lab_a, dtype=np.float64).reshape(1, 1, 3)
    b = np.asarray(lab_b, dtype=np.float64).reshape(1, 1, 3)
    return float(deltaE_ciede2000(a, b)[0, 0])


def merge_palette_tones(
    palette: Sequence[DominantColor], *, threshold: float = _TONE_MERGE_DELTA_E
) -> list[dict]:
    """Merge palette colours closer than ``threshold`` ΔE00 into tone groups."""
    groups: list[dict] = []
    for color in sorted(palette, key=lambda c: -c.percentage):
        assigned = False
        for group in groups:
            if _delta_e(group["lab"], color.lab) < threshold:
                group["percentage"] += color.percentage
                assigned = True
                break
        if not assigned:
            groups.append(
                {"rgb": color.rgb, "lab": color.lab, "hex": color.hex, "percentage": color.percentage}
            )
    groups.sort(key=lambda g: -g["percentage"])
    return groups


def merge_palette_families(
    palette: Sequence[DominantColor],
) -> list[dict]:
    """Group palette clusters into human-meaningful colour families.

    Two clusters join the same family when they are perceptually very close
    (ΔE00 < 12), both are near-neutral, or both are chromatic with hues
    within 25°.  This separates lighting/shading variation of one colour from
    genuinely different colours.
    """
    families: list[dict] = []
    for color in sorted(palette, key=lambda c: -c.percentage):
        _, chroma, hue = _lch_from_lab(color.lab)
        assigned = False
        for family in families:
            if _delta_e(family["lab"], color.lab) < _FAMILY_DELTA_E:
                assigned = True
            elif family["chroma"] < _NEUTRAL_CHROMA and chroma < _NEUTRAL_CHROMA:
                assigned = True
            elif (
                family["chroma"] >= _CHROMATIC_CHROMA
                and chroma >= _CHROMATIC_CHROMA
                and _hue_difference(family["hue"], hue) < _FAMILY_HUE_DEGREES
            ):
                assigned = True
            if assigned:
                family["percentage"] += color.percentage
                break
        if not assigned:
            families.append(
                {
                    "lab": color.lab,
                    "chroma": chroma,
                    "hue": hue,
                    "percentage": color.percentage,
                }
            )
    families.sort(key=lambda f: -f["percentage"])
    return families


def _spatial_mixing(image_rgb: np.ndarray, tones: Sequence[dict]) -> float:
    """Fraction of pixels that disagree with their 5x5 local majority tone."""
    small = resize_for_analysis(image_rgb, _SPATIAL_SIDE)
    lab = rgb_to_lab(small).reshape(-1, 3)
    centroids = np.asarray([t["lab"] for t in tones], dtype=np.float64)
    labels = nearest_centroid_labels(lab, centroids)
    height, width = small.shape[:2]
    label_map = labels.reshape(height, width)

    agree = np.zeros((height, width), dtype=bool)
    for index in range(len(tones)):
        mask = (label_map == index).astype(np.float32)
        local_share = cv2.blur(mask, (5, 5))
        agree |= (label_map == index) & (local_share > 0.5)
    return float(1.0 - agree.mean())


def repetition_score(gray: np.ndarray) -> float:
    """Autocorrelation-based periodicity score in ``[0, 1]`` (0 = none).

    Steps: remove smooth shading (residual = gray - GaussianBlur), apply a
    Hann window, compute the autocorrelation via the Wiener-Khinchin theorem
    ``AC = IFFT(|FFT|^2)``, normalise by the zero-lag value, then pick the most
    prominent interior local maximum at lags between 3 px and one third of the
    image.  Sharp periodic patterns (stripes, checks) produce a clear peak;
    gradients, two-tone blocks, noise and organic fabric folds do not.
    """
    side = _REPETITION_SIDE
    small = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA).astype(np.float64)
    residual = small - cv2.GaussianBlur(
        small, (0, 0), sigmaX=_REPETITION_SIGMA, sigmaY=_REPETITION_SIGMA
    )
    if float(residual.std()) < _REPETITION_MIN_RESIDUAL_STD:
        return 0.0

    window = np.outer(np.hanning(side), np.hanning(side))
    spectrum = np.fft.fft2(residual * window)
    autocorr = np.fft.fftshift(np.real(np.fft.ifft2(spectrum * np.conj(spectrum))))
    autocorr = autocorr / autocorr[side // 2, side // 2]

    yy, xx = np.indices((side, side)) - side // 2
    radius = np.hypot(yy, xx)
    interior = (radius >= 3.0) & (radius <= side / 3.0)
    is_local_max = (autocorr == maximum_filter(autocorr, size=3)) & interior

    ring = 2
    ring_mean = 0.25 * (
        np.roll(autocorr, ring, axis=0)
        + np.roll(autocorr, -ring, axis=0)
        + np.roll(autocorr, ring, axis=1)
        + np.roll(autocorr, -ring, axis=1)
    )
    prominence = np.where(is_local_max, autocorr - ring_mean, -np.inf)
    best_flat = int(np.argmax(prominence))
    best_y, best_x = np.unravel_index(best_flat, prominence.shape)
    if not np.isfinite(prominence[best_y, best_x]) or prominence[best_y, best_x] <= 0.0:
        return 0.0
    return float(np.clip(autocorr[best_y, best_x], 0.0, 1.0))


def _strong_edge_ratio(gray: np.ndarray) -> float:
    gray_f = gray.astype(np.float64)
    grad_x = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    return float((np.hypot(grad_x, grad_y) > _STRONG_EDGE_THRESHOLD).mean())


def analyze_pattern(
    image_rgb: np.ndarray,
    palette: Sequence[DominantColor] | None = None,
    *,
    seed: int = 42,
) -> PatternFeatures:
    """Measure palette structure, spatial mixing and repetition heuristics."""
    image = ensure_single_image(image_rgb)
    if not palette:
        palette = extract_dominant_colors(image, k=5, color_space="lab", seed=seed)
    palette = list(palette)

    dominant_share = float(palette[0].percentage) if palette else 0.0
    secondary_share = float(palette[1].percentage) if len(palette) > 1 else 0.0

    meaningful = [c for c in palette if c.percentage >= 8.0]
    max_delta = 0.0
    for i in range(len(meaningful)):
        for j in range(i + 1, len(meaningful)):
            max_delta = max(max_delta, _delta_e(meaningful[i].lab, meaningful[j].lab))

    families = merge_palette_families(palette)
    family_count = len(families)
    top_family_share = float(families[0]["percentage"]) if families else 0.0
    second_family_share = float(families[1]["percentage"]) if len(families) > 1 else 0.0

    tones = merge_palette_tones(palette, threshold=_TONE_MERGE_DELTA_E)
    mixing = _spatial_mixing(image, tones)

    gray = to_grayscale(image)
    repeat = repetition_score(gray)
    strong_edges = _strong_edge_ratio(gray)

    # ---- Heuristic decision rules, ordered by specificity ----------------
    if repeat >= _PERIODIC_SCORE:
        pattern = "periodic / geometric"
        confidence = "medium" if repeat >= 0.75 else "low"
    elif family_count >= 2 and second_family_share >= _MULTI_SECOND_SHARE:
        pattern = "multi-tone"
        confidence = "medium" if second_family_share >= 20.0 else "low"
    elif family_count == 1 and (mixing >= _SUBTLE_MIXING and strong_edges >= _SUBTLE_STRONG_EDGES):
        pattern = "subtle texture"
        confidence = "low"
    else:
        pattern = "solid or tonal"
        confidence = "medium" if top_family_share >= 90.0 else "low"

    return PatternFeatures(
        dominant_share=dominant_share,
        secondary_share=secondary_share,
        max_palette_delta_e=max_delta,
        color_family_count=family_count,
        top_family_share=top_family_share,
        second_family_share=second_family_share,
        tone_color_count=len(tones),
        spatial_mixing=mixing,
        repetition_score=repeat,
        strong_edge_ratio=strong_edges,
        pattern=pattern,
        pattern_confidence=confidence,
    )
