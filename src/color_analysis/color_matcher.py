"""Approximate colour naming against a versioned palette dataset.

The matcher compares a colour against every dataset row using a selectable
distance metric:

* ``ciede2000`` (default) - perceptual CIEDE2000 ΔE00, best agreement with
  human colour-difference judgments.
* ``lab76`` - Euclidean distance in CIELAB (ΔE*ab, 1976).
* ``rgb`` - plain Euclidean distance in RGB (non-perceptual baseline).

A close-call alternative name is reported when the runner-up is almost as
close as the winner, so the UI never pretends to be more certain than it is.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from src.color_analysis.color_spaces import (
    ciede2000_distance,
    rgb_to_lab,
)
from src.color_analysis.dominant_colors import DominantColor
from src.utils.helpers import rgb_to_hex

DEFAULT_DATASET_PATH = Path(__file__).with_name("color_dataset.csv")

METRICS = ("ciede2000", "lab76", "rgb")

# Runner-up is shown if it is within this distance of the winner.
_CLOSE_CALL_MARGIN = {"ciede2000": 2.0, "lab76": 2.5, "rgb": 12.0}
# (high, medium) thresholds: below high -> "high" confidence, below medium -> "medium".
_CONFIDENCE_THRESHOLDS = {
    "ciede2000": (4.0, 10.0),
    "lab76": (5.0, 12.0),
    "rgb": (25.0, 60.0),
}


@dataclass(frozen=True)
class ColorMatch:
    """Result of matching one RGB colour against the naming dataset."""

    name: str
    rgb: tuple[int, int, int]
    hex: str
    delta_e: float
    metric: str
    confidence: str
    alternative_name: str | None
    alternative_delta_e: float | None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rgb": list(self.rgb),
            "hex": self.hex,
            "delta_e": round(self.delta_e, 3),
            "metric": self.metric,
            "confidence": self.confidence,
            "alternative_name": self.alternative_name,
            "alternative_delta_e": (
                round(self.alternative_delta_e, 3) if self.alternative_delta_e is not None else None
            ),
        }


@dataclass(frozen=True)
class NamedColor:
    """A dominant palette entry enriched with a human-readable name."""

    rgb: tuple[int, int, int]
    hex: str
    percentage: float
    name: str
    delta_e: float
    confidence: str
    metric: str
    alternative_name: str | None
    alternative_delta_e: float | None

    def to_dict(self) -> dict:
        return {
            "rgb": list(self.rgb),
            "hex": self.hex,
            "percentage": self.percentage,
            "name": self.name,
            "delta_e": round(self.delta_e, 3),
            "confidence": self.confidence,
            "metric": self.metric,
            "alternative_name": self.alternative_name,
            "alternative_delta_e": (
                round(self.alternative_delta_e, 3) if self.alternative_delta_e is not None else None
            ),
        }


class ColorMatcher:
    """Nearest-neighbour colour namer backed by a CSV dataset."""

    def __init__(self, rows: Sequence[dict]) -> None:
        if not rows:
            raise ValueError("Colour dataset is empty.")
        self._names = [row["color_name"] for row in rows]
        self._sources = [row.get("source", "") for row in rows]
        rgb_array = np.asarray(
            [[int(row["r"]), int(row["g"]), int(row["b"])] for row in rows], dtype=np.uint8
        )
        self._rgb = rgb_array
        self._lab = rgb_to_lab(rgb_array.reshape(1, -1, 3)).reshape(-1, 3).astype(np.float64)
        self._lookup = {name.strip().lower(): index for index, name in enumerate(self._names)}

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_csv(cls, path: str | Path = DEFAULT_DATASET_PATH) -> "ColorMatcher":
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Colour dataset not found: {csv_path}")
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("color_name")]
        return cls(rows)

    # ------------------------------------------------------------------ metadata
    def __len__(self) -> int:
        return len(self._names)

    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    def rgb_table(self) -> np.ndarray:
        """Copy of the dataset RGB table, shape ``(N, 3)``."""
        return self._rgb.copy()

    def rgb_for_name(self, name: str) -> tuple[int, int, int]:
        """Return the RGB triplet for a dataset colour name (case-insensitive)."""
        key = name.strip().lower()
        if key not in self._lookup:
            raise KeyError(f"Unknown colour name: {name!r}")
        rgb = self._rgb[self._lookup[key]]
        return int(rgb[0]), int(rgb[1]), int(rgb[2])

    # ------------------------------------------------------------------ matching
    def _distances(self, rgb: tuple[int, int, int], metric: str) -> np.ndarray:
        if metric == "ciede2000":
            target_lab = rgb_to_lab(np.asarray([rgb], dtype=np.uint8).reshape(1, 1, 3))[0, 0]
            return ciede2000_distance(target_lab, self._lab)
        if metric == "lab76":
            target_lab = rgb_to_lab(np.asarray([rgb], dtype=np.uint8).reshape(1, 1, 3))[0, 0]
            return np.linalg.norm(self._lab - target_lab, axis=1)
        if metric == "rgb":
            target = np.asarray(rgb, dtype=np.float64)
            return np.linalg.norm(self._rgb.astype(np.float64) - target, axis=1)
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}.")

    def match(self, rgb: Iterable[int], *, metric: str = "ciede2000") -> ColorMatch:
        """Find the closest dataset colour name for ``rgb``."""
        values = tuple(int(v) for v in rgb)
        if len(values) != 3 or any(v < 0 or v > 255 for v in values):
            raise ValueError(f"rgb must be three integers in 0-255, got {rgb!r}.")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}.")

        distances = self._distances(values, metric)  # type: ignore[arg-type]
        order = np.argsort(distances, kind="stable")
        best_index = int(order[0])
        best_distance = float(distances[best_index])

        alternative_name: str | None = None
        alternative_delta: float | None = None
        if len(order) > 1:
            second_index = int(order[1])
            second_distance = float(distances[second_index])
            if second_distance - best_distance < _CLOSE_CALL_MARGIN[metric]:
                alternative_name = self._names[second_index]
                alternative_delta = second_distance

        high, medium = _CONFIDENCE_THRESHOLDS[metric]
        if best_distance < high:
            confidence = "high"
        elif best_distance < medium:
            confidence = "medium"
        else:
            confidence = "low"

        return ColorMatch(
            name=self._names[best_index],
            rgb=values,  # type: ignore[arg-type]
            hex=rgb_to_hex(values),
            delta_e=best_distance,
            metric=metric,
            confidence=confidence,
            alternative_name=alternative_name,
            alternative_delta_e=alternative_delta,
        )

    def name_palette(
        self,
        colors: Sequence[DominantColor],
        *,
        metric: str = "ciede2000",
    ) -> list[NamedColor]:
        """Attach names to extracted dominant colours, preserving order."""
        named: list[NamedColor] = []
        for color in colors:
            match = self.match(color.rgb, metric=metric)
            named.append(
                NamedColor(
                    rgb=color.rgb,
                    hex=color.hex,
                    percentage=color.percentage,
                    name=match.name,
                    delta_e=match.delta_e,
                    confidence=match.confidence,
                    metric=match.metric,
                    alternative_name=match.alternative_name,
                    alternative_delta_e=match.alternative_delta_e,
                )
            )
        return named


@lru_cache(maxsize=1)
def default_matcher() -> ColorMatcher:
    """Shared, cached matcher loaded from the bundled dataset."""
    return ColorMatcher.from_csv(DEFAULT_DATASET_PATH)
