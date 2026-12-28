"""Classical texture descriptors and a cautious surface-relief observation.

Descriptors
-----------
* **Laplacian variance** - variance of the second derivative of luminance.
  High for fine, high-frequency detail or sensor noise; low for smooth areas.
* **Canny edge density** - fraction of pixels flagged as edges (thresholds 50/150).
* **GLCM** (grey-level co-occurrence matrix) - histogram of grey-level pairs
  at fixed offsets.  Contrast measures local intensity jumps (coarse relief),
  homogeneity measures how quickly the matrix decays from its diagonal,
  energy is sum(P^2) and correlation measures linear dependency.
* **LBP** (local binary pattern, uniform, P=8, R=1) - threshold each pixel's
  8 neighbours against the centre, giving a rotation-invariant micro-texture
  code; its histogram entropy measures how varied the local patterns are.
* **Lightness spread** - std and 5-95 percentile range of CIELAB L*.  A large
  spread may indicate folds, sheen or lighting gradients.

``surface`` is an explicitly **heuristic visual observation**
("smooth", "fine-detailed", "coarse-textured", "moderately textured"), NOT a
material identification.  Fabriq AI never claims silk / cotton / linen from a
photo because no validated material classifier is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.color_analysis.color_spaces import rgb_to_lab
from src.preprocessing.image_processor import ensure_single_image, to_grayscale

SURFACE_LABELS = ("smooth", "fine-detailed", "coarse-textured", "moderately textured")

# Thresholds calibrated on 512 px analysis images.
_SMOOTH_EDGE_DENSITY = 0.030
_SMOOTH_GLCM_CONTRAST = 2.0
_FINE_EDGE_DENSITY = 0.080
_FINE_LBP_ENTROPY = 2.60
_COARSE_EDGE_DENSITY = 0.120
_COARSE_GLCM_CONTRAST = 12.0


@dataclass(frozen=True)
class TextureFeatures:
    """Numeric texture descriptors plus one heuristic surface label."""

    laplacian_variance: float
    edge_density: float
    gradient_mean: float
    glcm_contrast: float
    glcm_homogeneity: float
    glcm_energy: float
    glcm_correlation: float
    lbp_entropy: float
    lightness_std: float
    lightness_range: float
    surface: str
    surface_confidence: str

    def to_dict(self) -> dict:
        return {
            "laplacian_variance": round(self.laplacian_variance, 2),
            "edge_density": round(self.edge_density, 4),
            "gradient_mean": round(self.gradient_mean, 2),
            "glcm_contrast": round(self.glcm_contrast, 2),
            "glcm_homogeneity": round(self.glcm_homogeneity, 4),
            "glcm_energy": round(self.glcm_energy, 5),
            "glcm_correlation": round(self.glcm_correlation, 4),
            "lbp_entropy": round(self.lbp_entropy, 4),
            "lightness_std": round(self.lightness_std, 2),
            "lightness_range": round(self.lightness_range, 2),
            "surface": self.surface,
            "surface_confidence": self.surface_confidence,
        }


def classify_surface(
    *,
    edge_density: float,
    glcm_contrast: float,
    glcm_homogeneity: float,
    lbp_entropy: float,
) -> tuple[str, str]:
    """Map descriptors to a coarse, heuristic surface-relief label.

    Returns ``(label, confidence)`` where confidence is qualitative and
    reflects how far the measurements sit from the decision boundaries.
    """
    # 1. Smooth: little edge activity and low local grey-level contrast.
    if edge_density < _SMOOTH_EDGE_DENSITY and glcm_contrast < _SMOOTH_GLCM_CONTRAST:
        very_flat = edge_density < _SMOOTH_EDGE_DENSITY / 2 and glcm_contrast < 1.0
        return "smooth", "medium" if very_flat else "low"

    # 2. Fine-detailed: dense, irregular micro-transitions (lace, folds, noise).
    if edge_density >= _FINE_EDGE_DENSITY and lbp_entropy >= _FINE_LBP_ENTROPY:
        strong = edge_density >= _FINE_EDGE_DENSITY * 1.6 and lbp_entropy >= 2.9
        return "fine-detailed", "medium" if strong else "low"

    # 3. Coarse-textured: high-contrast, regular local jumps (loud weave / print).
    if (
        edge_density >= _COARSE_EDGE_DENSITY
        and glcm_contrast >= _COARSE_GLCM_CONTRAST
        and glcm_homogeneity < 0.80
    ):
        strong = glcm_contrast >= 16.0 and edge_density >= 0.15
        return "coarse-textured", "medium" if strong else "low"

    return "moderately textured", "low"


def analyze_texture(image_rgb: np.ndarray) -> TextureFeatures:
    """Compute texture descriptors for a single RGB uint8 image."""
    image = ensure_single_image(image_rgb)
    gray = to_grayscale(image)
    gray_f = gray.astype(np.float64)

    # 1. Laplacian variance (fine-detail / noise energy)
    laplacian_variance = float(cv2.Laplacian(gray_f, cv2.CV_64F).var())

    # 2. Canny edge density (fixed thresholds so results are comparable)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(edges.mean() / 255.0)

    # 3. Mean Sobel gradient magnitude
    grad_x = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mean = float(np.hypot(grad_x, grad_y).mean())

    # 4. GLCM on 32 quantised grey levels, two distances and two orientations
    quantised = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantised,
        distances=[1, 3],
        angles=[0.0, np.pi / 2.0],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
    glcm_homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    glcm_energy = float(np.mean(graycoprops(glcm, "energy")))
    glcm_correlation = float(np.mean(np.nan_to_num(graycoprops(glcm, "correlation"))))

    # 5. LBP histogram entropy (uniform patterns -> 10 bins for P=8)
    lbp = local_binary_pattern(gray, P=8, R=1.0, method="uniform")
    histogram, _ = np.histogram(lbp, bins=np.arange(0, 11))
    probabilities = histogram.astype(np.float64) / max(1, histogram.sum())
    nonzero = probabilities[probabilities > 0]
    lbp_entropy = float(-(nonzero * np.log2(nonzero)).sum())

    # 6. Lightness spread in CIELAB
    lightness = rgb_to_lab(image)[..., 0].astype(np.float64)
    lightness_std = float(lightness.std())
    p5, p95 = np.percentile(lightness, [5, 95])
    lightness_range = float(p95 - p5)

    surface, confidence = classify_surface(
        edge_density=edge_density,
        glcm_contrast=glcm_contrast,
        glcm_homogeneity=glcm_homogeneity,
        lbp_entropy=lbp_entropy,
    )

    return TextureFeatures(
        laplacian_variance=laplacian_variance,
        edge_density=edge_density,
        gradient_mean=gradient_mean,
        glcm_contrast=glcm_contrast,
        glcm_homogeneity=glcm_homogeneity,
        glcm_energy=glcm_energy,
        glcm_correlation=glcm_correlation,
        lbp_entropy=lbp_entropy,
        lightness_std=lightness_std,
        lightness_range=lightness_range,
        surface=surface,
        surface_confidence=confidence,
    )
