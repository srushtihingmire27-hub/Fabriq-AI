"""Preprocessing operations applied after validation.

All helpers take and return **RGB uint8** arrays unless stated otherwise.
OpenCV uses BGR ordering internally, so conversions are made explicit here
rather than scattering ``[:, :, ::-1]`` tricks across the codebase.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.color_analysis.color_spaces import validate_rgb_array

DEFAULT_MAX_SIDE = 512


def resize_for_analysis(image_rgb: np.ndarray, max_side: int = DEFAULT_MAX_SIDE) -> np.ndarray:
    """Downscale so the longer side is at most ``max_side``; never upscale.

    * Why downscale?*  K-means and texture descriptors cost time proportional
      to pixel count.  512 px keeps a 940x1320 photo at ~0.18 MP instead of
      1.24 MP while preserving colour statistics.
    * Why ``INTER_AREA``?*  It averages pixels in the covered area, which is
      the correct anti-aliasing filter for shrinking (bilinear/nearest skip
      pixels and create moiré on patterns).
    """
    arr = validate_rgb_array(image_rgb)
    if arr.ndim != 3:
        raise ValueError(f"Expected a single HxWx3 image, got shape {arr.shape}.")
    if max_side <= 0:
        raise ValueError("max_side must be positive.")
    height, width = arr.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return arr.copy()
    scale = max_side / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(arr, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def rgb_to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to OpenCV's BGR channel order."""
    arr = validate_rgb_array(image_rgb)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR channel order to RGB."""
    arr = validate_rgb_array(image_bgr)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def to_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to 8-bit luminance using ITU-R BT.601 weights."""
    arr = validate_rgb_array(image_rgb)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def ensure_single_image(image_rgb: np.ndarray) -> np.ndarray:
    """Raise a clear error unless the input is a single HxWx3 RGB image."""
    arr = validate_rgb_array(image_rgb)
    if arr.ndim != 3:
        raise ValueError(f"Expected a single HxWx3 image, got shape {arr.shape}.")
    return arr
