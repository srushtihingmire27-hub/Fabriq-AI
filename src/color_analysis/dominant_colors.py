"""Dominant colour extraction with seeded K-means clustering.

Pipeline: flatten (optionally masked) pixels -> deterministic subsample ->
K-means in CIELAB (or RGB for comparison) -> assign every pixel to the
nearest centroid -> merge near-duplicate clusters -> percentages summing to
exactly 100%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from src.color_analysis.color_spaces import (
    ciede2000_distance,
    lab_to_rgb,
    nearest_centroid_labels,
    rgb_to_lab,
    validate_rgb_array,
)
from src.preprocessing.image_processor import ensure_single_image
from src.utils.helpers import rgb_to_hex, round_percentages

SUPPORTED_SPACES = ("lab", "rgb")
MIN_K = 1
MAX_K = 12
DEFAULT_SAMPLE_SIZE = 20_000
DEFAULT_MERGE_DELTA_E = 2.0


@dataclass(frozen=True)
class DominantColor:
    """One extracted palette entry."""

    rgb: tuple[int, int, int]
    hex: str
    percentage: float
    lab: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {
            "rgb": list(self.rgb),
            "hex": self.hex,
            "percentage": self.percentage,
            "lab": [round(v, 3) for v in self.lab],
        }


def _validate_mask(mask: np.ndarray | None, height: int, width: int) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.shape != (height, width):
        raise ValueError(f"mask must have shape {(height, width)}, got {arr.shape}.")
    bool_mask = arr.astype(bool)
    if not bool_mask.any():
        raise ValueError("mask contains no selected pixels.")
    return bool_mask


def _merge_close_clusters(
    candidates: list[dict], merge_delta_e: float
) -> list[dict]:
    """Greedily merge clusters whose colours are within ``merge_delta_e`` ΔE00.

    K-means often splits one visual colour into two centroids (e.g. a highlight
    and a shadow of the same rose).  Merging keeps the palette meaningful while
    preserving the pixel counts, so percentages remain exact.
    """
    if merge_delta_e <= 0 or len(candidates) <= 1:
        return candidates
    kept: list[dict] = []
    for candidate in candidates:
        cand_lab = np.asarray(candidate["lab"]).reshape(1, 3)
        merged = False
        for existing in kept:
            distance = float(
                ciede2000_distance(np.asarray(existing["lab"]), cand_lab)[0]
            )
            if distance < merge_delta_e:
                existing["count"] += candidate["count"]
                merged = True
                break
        if not merged:
            kept.append(candidate)
    return kept


def extract_dominant_colors(
    image_rgb: np.ndarray,
    *,
    k: int = 5,
    color_space: str = "lab",
    seed: int = 42,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    mask: np.ndarray | None = None,
    merge_delta_e: float = DEFAULT_MERGE_DELTA_E,
) -> list[DominantColor]:
    """Extract the ``k`` dominant colours of an RGB uint8 image.

    Parameters
    ----------
    image_rgb:
        Validated RGB uint8 image, shape ``(H, W, 3)``.
    k:
        Requested number of clusters (1-12).  If the image has fewer unique
        colours than ``k``, the effective ``k`` is reduced automatically.
    color_space:
        ``"lab"`` (default, perceptually uniform) or ``"rgb"`` (baseline).
    seed:
        Seed for both pixel subsampling and K-means++ initialisation.  The same
        image + parameters always produce identical output.
    sample_size:
        Maximum number of pixels used to *fit* K-means.  Percentages are
        always computed over **all** selected pixels.
    mask:
        Optional boolean ``(H, W)`` mask selecting the pixels to analyse
        (e.g. a foreground mask from segmentation).
    merge_delta_e:
        Clusters closer than this CIEDE2000 distance are merged.  Set to 0 to
        disable merging.

    Returns
    -------
    list[DominantColor]
        Sorted by percentage (descending).  Percentages are rounded to one
        decimal and sum to exactly 100.0.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer.")
    if not MIN_K <= int(k) <= MAX_K:
        raise ValueError(f"k must be between {MIN_K} and {MAX_K}, got {k}.")
    if color_space not in SUPPORTED_SPACES:
        raise ValueError(f"color_space must be one of {SUPPORTED_SPACES}, got {color_space!r}.")
    if sample_size < 1:
        raise ValueError("sample_size must be positive.")

    image = ensure_single_image(image_rgb)
    k = int(k)
    height, width = image.shape[:2]
    bool_mask = _validate_mask(mask, height, width)

    pixels_u8 = image[bool_mask] if bool_mask is not None else image.reshape(-1, 3)
    if len(pixels_u8) == 0:  # pragma: no cover - guarded by mask validation
        raise ValueError("No pixels available for colour extraction.")

    # ---- 1. Deterministic subsample for fitting -------------------------
    rng = np.random.default_rng(seed)
    if len(pixels_u8) > sample_size:
        indices = rng.choice(len(pixels_u8), size=sample_size, replace=False)
        sampled_u8 = pixels_u8[indices]
    else:
        sampled_u8 = pixels_u8

    unique_colors = len(np.unique(sampled_u8, axis=0))
    effective_k = min(k, unique_colors)

    # ---- 2. Feature representation --------------------------------------
    def to_features(rgb_u8: np.ndarray) -> np.ndarray:
        if color_space == "lab":
            return rgb_to_lab(rgb_u8).astype(np.float64).reshape(-1, 3)
        return rgb_u8.astype(np.float64).reshape(-1, 3)

    sampled_features = to_features(sampled_u8)

    # ---- 3. K-means (K-means++ initialisation, seeded) -------------------
    if effective_k == 1:
        centroids = np.mean(sampled_features, axis=0, keepdims=True)
    else:
        model = KMeans(
            n_clusters=effective_k,
            init="k-means++",
            n_init=5,
            max_iter=300,
            random_state=seed,
        )
        model.fit(sampled_features)
        centroids = np.asarray(model.cluster_centers_, dtype=np.float64)

    # ---- 4. Centroid colours --------------------------------------------
    if color_space == "lab":
        centroid_rgb_u8 = lab_to_rgb(centroids.reshape(1, -1, 3)).reshape(-1, 3)
    else:
        centroid_rgb_u8 = np.clip(np.rint(centroids), 0, 255).astype(np.uint8)

    # ---- 5. Assign *every* selected pixel to its nearest centroid --------
    all_features = to_features(pixels_u8)
    labels = nearest_centroid_labels(all_features, centroids)
    counts = np.bincount(labels, minlength=effective_k).astype(np.int64)

    candidates: list[dict] = []
    for index in range(effective_k):
        if counts[index] == 0:
            continue
        rgb = tuple(int(v) for v in centroid_rgb_u8[index])
        lab = rgb_to_lab(np.asarray([rgb], dtype=np.uint8).reshape(1, 1, 3))[0, 0]
        candidates.append(
            {"rgb": rgb, "count": int(counts[index]), "lab": tuple(float(x) for x in lab)}
        )

    # ---- 6. Merge near-duplicate clusters, sort by pixel share ----------
    candidates.sort(key=lambda item: (-item["count"], item["rgb"]))
    merged = _merge_close_clusters(candidates, float(merge_delta_e))
    merged.sort(key=lambda item: (-item["count"], item["rgb"]))

    percentages = round_percentages([item["count"] for item in merged], decimals=1, total=100.0)

    palette = [
        DominantColor(
            rgb=item["rgb"],
            hex=rgb_to_hex(item["rgb"]),
            percentage=percentage,
            lab=item["lab"],
        )
        for item, percentage in zip(merged, percentages)
    ]
    palette.sort(key=lambda color: (-color.percentage, color.hex))
    return palette
