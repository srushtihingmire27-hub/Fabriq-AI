"""Image input validation and decoding.

Responsibility: turn untrusted user input (file path or raw bytes) into a
validated, canonical **RGB uint8** NumPy array, or raise a specific,
user-readable :class:`ImageValidationError`.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF"})
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
DEFAULT_MAX_BYTES = 15 * 1024 * 1024  # 15 MB
DEFAULT_MAX_PIXELS = 30_000_000  # ~30 megapixels


class ImageValidationError(ValueError):
    """Base class for all invalid-image errors. ``user_message`` is UI-safe."""

    code = "invalid_image"

    def __init__(self, user_message: str, *, detail: str | None = None) -> None:
        self.user_message = user_message
        self.detail = detail or user_message
        super().__init__(self.detail)


class ImageNotFoundError(ImageValidationError):
    code = "not_found"


class EmptyImageError(ImageValidationError):
    code = "empty"


class ImageTooLargeError(ImageValidationError):
    code = "too_large"


class UnsupportedFormatError(ImageValidationError):
    code = "unsupported_format"


class CorruptImageError(ImageValidationError):
    code = "corrupt"


@dataclass(frozen=True)
class ImageInfo:
    """Metadata describing the decoded source image."""

    width: int
    height: int
    format: str
    original_bytes: int
    had_alpha: bool

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "format": self.format,
            "original_bytes": self.original_bytes,
            "had_alpha": self.had_alpha,
        }


@dataclass(frozen=True)
class LoadedImage:
    """A validated RGB image plus its metadata."""

    rgb: np.ndarray  # uint8, shape (H, W, 3)
    info: ImageInfo


ImageSource = Union[str, os.PathLike, bytes, bytearray, memoryview]


def _read_source(source: ImageSource, max_bytes: int) -> tuple[bytes, str | None]:
    """Read the raw bytes from a path or byte buffer and enforce size limits."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        name = None
    elif isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.exists():
            raise ImageNotFoundError(
                "The selected image file could not be found.",
                detail=f"Path does not exist: {path}",
            )
        if path.is_dir():
            raise ImageNotFoundError(
                "The selected path is a folder, not an image file.",
                detail=f"Path is a directory: {path}",
            )
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ImageNotFoundError(
                "The image file could not be read.", detail=f"{path}: {exc}"
            ) from exc
        if size == 0:
            raise EmptyImageError("The selected file is empty (0 bytes).")
        if size > max_bytes:
            raise ImageTooLargeError(
                f"The file is too large ({size / (1024 * 1024):.1f} MB). "
                f"The limit is {max_bytes / (1024 * 1024):.0f} MB."
            )
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ImageNotFoundError(
                "The image file could not be read.", detail=f"{path}: {exc}"
            ) from exc
        name = path.name
    else:
        raise ImageValidationError(
            "Unsupported image source type.",
            detail=f"Expected a path or bytes, got {type(source).__name__}.",
        )

    if not data:
        raise EmptyImageError("The selected file is empty (0 bytes).")
    if len(data) > max_bytes:
        raise ImageTooLargeError(
            f"The file is too large ({len(data) / (1024 * 1024):.1f} MB). "
            f"The limit is {max_bytes / (1024 * 1024):.0f} MB."
        )
    return data, name


def _composite_on_white(rgba: np.ndarray) -> np.ndarray:
    """Alpha-composite an RGBA uint8 array onto a white background."""
    alpha = rgba[..., 3:4].astype(np.float64) / 255.0
    rgb = rgba[..., :3].astype(np.float64)
    out = rgb * alpha + 255.0 * (1.0 - alpha)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def load_image(
    source: ImageSource,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> LoadedImage:
    """Validate and decode an image from a file path or raw bytes.

    Steps
    -----
    1. Read bytes and enforce the byte-size limit.
    2. Let Pillow sniff the real format (never trust the file extension);
       reject formats outside :data:`ALLOWED_FORMATS`.
    3. Enforce the pixel-count limit *before* fully decoding the raster.
    4. Fully decode so truncated/corrupt files fail here.
    5. Apply the EXIF orientation tag so portrait photos stay upright.
    6. Normalise to RGB uint8: greyscale is expanded, transparency is
       composited over white (so transparent pixels don't cluster as black).
    """
    data, _ = _read_source(source, max_bytes)

    try:
        image = Image.open(io.BytesIO(data))
    except UnidentifiedImageError as exc:
        raise UnsupportedFormatError(
            "This file is not a readable image. Please upload a JPG, PNG, WEBP, BMP or TIFF image.",
            detail=f"Pillow could not identify the image format: {exc}",
        ) from exc
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            "The image dimensions are too large to process safely.", detail=str(exc)
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive for exotic Pillow errors
        raise CorruptImageError(
            "The image file appears to be damaged.", detail=f"Open failed: {exc}"
        ) from exc

    image_format = (image.format or "").upper()
    if image_format not in ALLOWED_FORMATS:
        raise UnsupportedFormatError(
            f"Unsupported image format ({image_format or 'unknown'}). "
            "Please upload JPG, PNG, WEBP, BMP or TIFF.",
            detail=f"Detected format: {image_format!r}",
        )

    width, height = image.size
    if width <= 0 or height <= 0:
        raise CorruptImageError("The image has invalid dimensions.")
    if width * height > max_pixels:
        raise ImageTooLargeError(
            f"The image is too large ({width} x {height} pixels). "
            f"The limit is {max_pixels / 1_000_000:.0f} megapixels."
        )

    try:
        image.load()
        image = ImageOps.exif_transpose(image)
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            "The image dimensions are too large to process safely.", detail=str(exc)
        ) from exc
    except Exception as exc:
        raise CorruptImageError(
            "The image file appears to be damaged or truncated.",
            detail=f"Decode failed: {exc}",
        ) from exc

    had_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    try:
        if had_alpha:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
            rgb = _composite_on_white(rgba)
        else:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise CorruptImageError(
            "The image pixels could not be decoded.", detail=f"Conversion failed: {exc}"
        ) from exc

    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    info = ImageInfo(
        width=width,
        height=height,
        format=image_format,
        original_bytes=len(data),
        had_alpha=had_alpha,
    )
    return LoadedImage(rgb=rgb, info=info)
