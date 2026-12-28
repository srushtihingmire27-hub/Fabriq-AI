"""Shared fixtures and synthetic image helpers for the Fabriq AI test-suite."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = ROOT / "data" / "sample_images" / "fabric.png"

# Palette from the original dataset, reused across synthetic tests.
ROSE = (183, 110, 121)       # Dusty Rose
BURGUNDY = (128, 0, 32)      # Burgundy
BEIGE = (210, 180, 140)      # Beige
IVORY = (255, 255, 240)      # Ivory
LAVENDER = (181, 126, 220)   # approx. CSS lavender
WHITE = (255, 255, 255)


def solid(rgb: tuple[int, int, int], height: int = 128, width: int = 160) -> np.ndarray:
    return np.full((height, width, 3), rgb, dtype=np.uint8)


def gradient(
    rgb_start: tuple[int, int, int],
    rgb_end: tuple[int, int, int],
    height: int = 160,
    width: int = 240,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, width)[None, :, None]
    row = (1.0 - t) * np.asarray(rgb_start) + t * np.asarray(rgb_end)
    return np.repeat(row, height, axis=0).round().astype(np.uint8)


def stripes(
    rgb_a: tuple[int, int, int],
    rgb_b: tuple[int, int, int],
    *,
    period: int = 20,
    height: int = 240,
    width: int = 320,
) -> np.ndarray:
    image = solid(rgb_a, height, width)
    half = max(1, period // 2)
    for x in range(0, width, period):
        image[:, x : x + half] = rgb_b
    return image


def checker(
    rgb_a: tuple[int, int, int],
    rgb_b: tuple[int, int, int],
    *,
    cell: int = 24,
    height: int = 240,
    width: int = 320,
) -> np.ndarray:
    image = solid(rgb_a, height, width)
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            if ((x // cell) + (y // cell)) % 2:
                image[y : y + cell, x : x + cell] = rgb_b
    return image


def two_tone_blocks(
    rgb_left: tuple[int, int, int],
    rgb_right: tuple[int, int, int],
    *,
    height: int = 240,
    width: int = 320,
) -> np.ndarray:
    image = solid(rgb_left, height, width)
    image[:, width // 2 :] = rgb_right
    return image


def add_noise(
    base_rgb: tuple[int, int, int],
    sigma: float,
    *,
    height: int = 240,
    width: int = 320,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = solid(base_rgb, height, width).astype(np.float64)
    noise = rng.normal(0.0, sigma, size=(height, width, 1))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def white_backdrop_subject(
    subject_rgb: tuple[int, int, int] = BURGUNDY,
    *,
    size: int = 256,
    margin: int = 64,
) -> np.ndarray:
    """A square 'garment' swatch centred on a plain white backdrop."""
    image = solid(WHITE, size, size)
    image[margin : size - margin, margin : size - margin] = subject_rgb
    return image


def encode_image(rgb: np.ndarray, fmt: str = "PNG", **save_kwargs) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def sample_path() -> Path:
    assert SAMPLE_IMAGE.exists(), f"Sample image missing: {SAMPLE_IMAGE}"
    return SAMPLE_IMAGE


@pytest.fixture(scope="session")
def sample_bytes(sample_path: Path) -> bytes:
    return sample_path.read_bytes()


@pytest.fixture(scope="session")
def rose_image() -> np.ndarray:
    return solid(ROSE, 384, 512)


@pytest.fixture(scope="session")
def sample_analysis_image(sample_path: Path) -> np.ndarray:
    from src.preprocessing.image_loader import load_image
    from src.preprocessing.image_processor import resize_for_analysis

    return resize_for_analysis(load_image(sample_path).rgb, 512)
