"""Visual outputs built with OpenCV/NumPy (no plotting backend required).

Used by scripts, documentation and tests.  The Streamlit UI renders native
HTML swatches/cards instead, so these helpers stay small.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from src.preprocessing.image_processor import ensure_single_image, to_grayscale


def palette_strip(
    colors: Sequence,
    *,
    width: int = 1000,
    height: int = 110,
) -> np.ndarray:
    """Render palette colours as a horizontal strip with widths ∝ percentage.

    ``colors`` can be :class:`DominantColor` or :class:`NamedColor` objects
    (anything with ``rgb`` and ``percentage``).
    """
    if not colors:
        raise ValueError("colors must not be empty.")
    if width < 1 or height < 1:
        raise ValueError("width and height must be positive.")

    strip = np.zeros((height, width, 3), dtype=np.uint8)
    total = float(sum(c.percentage for c in colors)) or 1.0

    left = 0
    cumulative = 0.0
    for index, color in enumerate(colors):
        cumulative += float(color.percentage)
        if index == len(colors) - 1:
            right = width
        else:
            right = int(round(cumulative / total * width))
        right = max(left, min(width, right))
        if right > left:
            rgb = tuple(int(v) for v in color.rgb)
            strip[:, left:right] = rgb
            # Contrast-aware hex label for wide-enough segments.
            if right - left >= 78:
                luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                text_color = (25, 25, 25) if luma > 150 else (248, 248, 248)
                label = getattr(color, "hex", "")
                if label:
                    cv2.putText(
                        strip,
                        label.upper(),
                        (left + 10, height - 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        text_color,
                        1,
                        cv2.LINE_AA,
                    )
        left = right
    return strip


def mask_overlay(image_rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Return a copy with non-mask pixels desaturated and dimmed."""
    image = ensure_single_image(image_rgb)
    if mask is None:
        return image.copy()
    mask_array = np.asarray(mask).astype(bool)
    if mask_array.shape != image.shape[:2]:
        raise ValueError("mask shape must match the image height and width.")
    gray = to_grayscale(image)
    dimmed = np.repeat((gray[..., None] * 0.55).astype(np.uint8), 3, axis=2)
    out = image.copy()
    out[~mask_array] = dimmed[~mask_array]
    return out


def annotate_bounding_box(
    image_rgb: np.ndarray,
    bounding_box: Sequence[int] | None,
    *,
    color_rgb: tuple[int, int, int] = (122, 46, 58),
    thickness: int = 3,
) -> np.ndarray:
    """Draw ``(x, y, w, h)`` on a copy of the image (RGB in, RGB out)."""
    image = ensure_single_image(image_rgb)
    out = image.copy()
    if bounding_box is None:
        return out
    x, y, w, h = (int(v) for v in bounding_box)
    if w <= 0 or h <= 0:
        return out
    bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
    cv2.rectangle(out, (x, y), (x + w, y + h), bgr, thickness)
    return out
