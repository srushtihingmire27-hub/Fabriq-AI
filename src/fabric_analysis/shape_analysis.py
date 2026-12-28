"""Edge, contour and shape summaries built on the original Canny experiment.

The legacy script computed Canny edges -> external contours -> largest contour
-> bounding box -> aspect ratio, but crashed on empty contours, divided by a
possibly-zero height and plotted undefined HSV channels.

This module keeps the useful idea, makes it robust, and frames it honestly:
contours describe **visible edges or the shape of a foreground mask**; they
do not identify garment categories.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.preprocessing.image_processor import ensure_single_image, to_grayscale


@dataclass(frozen=True)
class ShapeFeatures:
    """Robust summary of edges / contours / bounding box."""

    edge_density: float
    contour_count: int
    largest_contour_area_fraction: float
    bounding_box: tuple[int, int, int, int] | None  # (x, y, w, h)
    aspect_ratio: float | None
    aspect_label: str | None
    source: str  # "mask" or "canny"
    notes: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "edge_density": round(self.edge_density, 4),
            "contour_count": self.contour_count,
            "largest_contour_area_fraction": round(self.largest_contour_area_fraction, 4),
            "bounding_box": list(self.bounding_box) if self.bounding_box else None,
            "aspect_ratio": round(self.aspect_ratio, 3) if self.aspect_ratio is not None else None,
            "aspect_label": self.aspect_label,
            "source": self.source,
            "notes": list(self.notes),
        }


def _describe_aspect(aspect: float) -> str:
    if aspect > 1.25:
        return "landscape / wide"
    if aspect < 0.8:
        return "portrait / tall"
    return "near-square"


def analyze_shape(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
) -> ShapeFeatures:
    """Summarise contours and the dominant region's bounding box.

    When a boolean ``mask`` is supplied, contours and geometry come from the
    mask (a real segmented region); otherwise they come from Canny edges.
    """
    image = ensure_single_image(image_rgb)
    height, width = image.shape[:2]

    gray = to_grayscale(image)
    median = float(np.median(gray))
    lower = int(max(0.0, 0.66 * median))
    upper = int(min(255.0, max(lower + 1, 1.33 * median)))
    edges = cv2.Canny(gray, lower, upper)
    edge_density = float(edges.mean() / 255.0)

    notes: list[str] = []
    if mask is not None:
        mask_array = np.asarray(mask)
        if mask_array.shape != (height, width):
            raise ValueError(f"mask must have shape {(height, width)}, got {mask_array.shape}.")
        source_mask = (mask_array > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(source_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        source = "mask"
    else:
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        source = "canny"

    contour_count = len(contours)
    largest = max(contours, key=cv2.contourArea) if contours else None

    if largest is None:
        notes.append("No contours detected; shape descriptors are unavailable.")
        return ShapeFeatures(
            edge_density=edge_density,
            contour_count=0,
            largest_contour_area_fraction=0.0,
            bounding_box=None,
            aspect_ratio=None,
            aspect_label=None,
            source=source,
            notes=tuple(notes),
        )

    area = float(cv2.contourArea(largest))
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = float(w) / float(h) if h > 0 else None
    aspect_label = _describe_aspect(aspect_ratio) if aspect_ratio is not None else None

    if source == "canny":
        notes.append(
            "Contours are derived from Canny edges and describe visible regions, not garment categories."
        )
    else:
        notes.append("Geometry is derived from the segmented foreground mask.")

    return ShapeFeatures(
        edge_density=edge_density,
        contour_count=contour_count,
        largest_contour_area_fraction=area / float(height * width),
        bounding_box=(int(x), int(y), int(w), int(h)),
        aspect_ratio=aspect_ratio,
        aspect_label=aspect_label,
        source=source,
        notes=tuple(notes),
    )
