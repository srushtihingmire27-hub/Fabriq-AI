"""Colour-space conversions and perceptual colour-difference metrics.

All public functions use **sRGB uint8** arrays as their interface (the same
format produced by :mod:`src.preprocessing.image_loader`).  Conversions are
delegated to ``scikit-image``, which implements the CIE standards exactly.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab


def validate_rgb_array(image: np.ndarray, *, name: str = "image") -> np.ndarray:
    """Ensure ``image`` is a uint8 RGB array with shape ``(..., 3)``."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8, got {arr.dtype}.")
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3) in RGB order, got {arr.shape}.")
    return arr


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB uint8 values (any leading shape, last axis 3) to CIELAB.

    sRGB is first linearised (gamma decoded), transformed to CIE XYZ using
    the D65 illuminant, then converted to CIE L*a*b*.  L* is roughly
    perceptual lightness (0 black, 100 diffuse white), a* encodes green(-) to
    red(+), b* encodes blue(-) to yellow(+).
    """
    arr = validate_rgb_array(rgb)
    return rgb2lab(arr.astype(np.float64) / 255.0)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB values (last axis 3) back to sRGB uint8."""
    arr = np.asarray(lab, dtype=np.float64)
    rgb = lab2rgb(arr)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def rgb_to_lch(rgb: Sequence[int]) -> tuple[float, float, float]:
    """Return CIELCh ``(L*, C*, h°)`` for one RGB colour.

    Chroma ``C* = sqrt(a*^2 + b*^2)`` measures colourfulness and hue
    ``h° = atan2(b*, a*)`` (wrapped to 0-360) is the colour-wheel angle used
    by the harmony rules.
    """
    single = np.asarray(rgb, dtype=np.uint8).reshape(1, 1, 3)
    lab = rgb_to_lab(single)[0, 0]
    lightness, a_star, b_star = (float(x) for x in lab)
    chroma = float(np.hypot(a_star, b_star))
    hue = float(np.degrees(np.arctan2(b_star, a_star)) % 360.0)
    return lightness, chroma, hue


def lab_to_lch(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised CIELAB -> ``(L, C, h_degrees)``."""
    arr = np.asarray(lab, dtype=np.float64)
    lightness = arr[..., 0]
    chroma = np.hypot(arr[..., 1], arr[..., 2])
    hue = np.degrees(np.arctan2(arr[..., 2], arr[..., 1])) % 360.0
    return lightness, chroma, hue


def ciede2000_distance(lab_target: np.ndarray, lab_candidates: np.ndarray) -> np.ndarray:
    """CIEDE2000 distance from one Lab colour to an ``(N, 3)`` array of colours."""
    target = np.asarray(lab_target, dtype=np.float64).reshape(1, 1, 3)
    candidates = np.asarray(lab_candidates, dtype=np.float64).reshape(1, -1, 3)
    return deltaE_ciede2000(target, candidates).reshape(-1).astype(np.float64)


def delta_e_ciede2000(rgb_a: Sequence[int], rgb_b: Sequence[int]) -> float:
    """Perceptual CIEDE2000 colour difference between two RGB colours."""
    labs = rgb_to_lab(np.asarray([rgb_a, rgb_b], dtype=np.uint8).reshape(1, 2, 3))
    return float(ciede2000_distance(labs[0, 0], labs[0, 1:2])[0])


def delta_e_lab76(rgb_a: Sequence[int], rgb_b: Sequence[int]) -> float:
    """Euclidean distance in CIELAB (the classic ΔE*ab, 1976)."""
    lab = rgb_to_lab(np.asarray([rgb_a, rgb_b], dtype=np.uint8).reshape(1, 2, 3))[0]
    return float(np.linalg.norm(lab[0] - lab[1]))


def delta_e_rgb(rgb_a: Sequence[int], rgb_b: Sequence[int]) -> float:
    """Plain Euclidean distance in RGB space (baseline, not perceptual)."""
    a = np.asarray(rgb_a, dtype=np.float64)
    b = np.asarray(rgb_b, dtype=np.float64)
    return float(np.linalg.norm(a - b))


def nearest_centroid_labels(points: np.ndarray, centroids: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
    """Assign each point to its nearest centroid (squared Euclidean distance).

    Processing in chunks keeps peak memory small for full-resolution images
    while staying fully vectorised.
    """
    pts = np.asarray(points, dtype=np.float64)
    cent = np.asarray(centroids, dtype=np.float64)
    labels = np.empty(len(pts), dtype=np.int64)
    for start in range(0, len(pts), chunk_size):
        chunk = pts[start : start + chunk_size]
        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 ; the ||x||^2 term does not
        # affect argmin, so we compute -2 x.c + ||c||^2 and take the argmin.
        distances = (cent * cent).sum(axis=1)[None, :] - 2.0 * chunk @ cent.T
        labels[start : start + chunk_size] = np.argmin(distances, axis=1)
    return labels
