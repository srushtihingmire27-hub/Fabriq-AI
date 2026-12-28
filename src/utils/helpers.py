"""Small, dependency-free helpers shared across Fabriq AI modules."""

from __future__ import annotations

import math
from typing import Sequence


def clamp(value: float, low: float, high: float) -> float:
    """Restrict ``value`` to the inclusive range ``[low, high]``."""
    return max(low, min(high, value))


def rgb_to_hex(rgb: Sequence[int]) -> str:
    """Convert an ``(r, g, b)`` triplet in 0-255 to ``#rrggbb``."""
    r, g, b = (int(round(clamp(float(c), 0, 255))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    """Convert ``#rgb`` or ``#rrggbb`` to an integer RGB triplet."""
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError(f"Invalid hex colour: {value!r}")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def round_percentages(values: Sequence[float], decimals: int = 1, total: float = 100.0) -> list[float]:
    """Round percentages so that they sum *exactly* to ``total``.

    Uses the largest remainder method (also known as Hamilton's method):
    floor every value at the requested precision, then hand the leftover
    units to the values with the largest discarded fractions.  This avoids
    the classic ``33.3 + 33.3 + 33.3 = 99.9`` problem.
    """
    if not values:
        return []
    if any(v < 0 for v in values):
        raise ValueError("Percentages must be non-negative.")
    raw_total = float(sum(values))
    if raw_total <= 0:
        raise ValueError("Sum of percentages must be positive.")

    scale = 10**decimals
    target_units = int(round(total * scale))
    scaled = [v / raw_total * target_units for v in values]
    floors = [math.floor(x) for x in scaled]
    leftover = target_units - sum(floors)

    order = sorted(
        range(len(values)),
        key=lambda i: (-(scaled[i] - floors[i]), -values[i], i),
    )
    for index in order[:leftover]:
        floors[index] += 1
    return [units / scale for units in floors]


def ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division returning ``default`` when the denominator is zero."""
    return numerator / denominator if denominator else default
