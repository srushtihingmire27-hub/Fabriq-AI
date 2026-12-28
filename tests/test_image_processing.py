"""Tests for image validation, decoding and preprocessing."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.preprocessing.image_loader import (
    ALLOWED_FORMATS,
    CorruptImageError,
    EmptyImageError,
    ImageNotFoundError,
    ImageTooLargeError,
    ImageValidationError,
    UnsupportedFormatError,
    load_image,
)
from src.preprocessing.image_processor import (
    bgr_to_rgb,
    ensure_single_image,
    resize_for_analysis,
    rgb_to_bgr,
    to_grayscale,
)

from conftest import ROSE, WHITE, encode_image, solid


def test_allowed_formats_are_documented():
    assert {"JPEG", "PNG", "WEBP", "BMP", "TIFF"} <= ALLOWED_FORMATS


@pytest.mark.parametrize(
    ("fmt", "ext", "tolerance"),
    [("PNG", "png", 0), ("JPEG", "jpg", 4), ("WEBP", "webp", 6), ("BMP", "bmp", 0), ("TIFF", "tiff", 0)],
)
def test_loads_supported_formats_from_path_and_bytes(tmp_path, fmt, ext, tolerance):
    image = solid(ROSE, 48, 64)
    path = tmp_path / f"fabric.{ext}"
    Image.fromarray(image).save(path, format=fmt)

    from_path = load_image(path)
    from_bytes = load_image(path.read_bytes())

    for loaded in (from_path, from_bytes):
        assert loaded.rgb.shape == (48, 64, 3)
        assert loaded.rgb.dtype == np.uint8
        assert loaded.info.width == 64
        assert loaded.info.height == 48
        assert loaded.info.format == fmt
        assert loaded.info.had_alpha is False
        assert loaded.info.original_bytes > 0
        assert np.abs(loaded.rgb.astype(int) - np.asarray(ROSE).astype(int)).max() <= tolerance


def test_exif_rotation_is_applied():
    # 6 = rotate 90° clockwise when displayed. Create a 40x20 landscape image
    # with a red left half and blue right half, then tag orientation 6.
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    image[:, :20] = (255, 0, 0)
    image[:, 20:] = (0, 0, 255)
    pil = Image.fromarray(image)
    exif = pil.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", exif=exif, quality=98)

    loaded = load_image(buffer.getvalue())
    # Transposed: 20 wide x 40 tall; the original left (red) half becomes the top.
    assert loaded.rgb.shape == (40, 20, 3)
    assert loaded.rgb[:15, :, 0].mean() > 200
    assert loaded.rgb[:15, :, 2].mean() < 60
    assert loaded.rgb[-15:, :, 2].mean() > 200


def test_transparency_is_composited_on_white():
    rgba = np.zeros((10, 10, 4), dtype=np.uint8)
    rgba[..., 0:3] = (20, 30, 40)
    rgba[..., 3] = 0  # fully transparent
    rgba[:5, :, 3] = 128  # half-transparent dark pixels
    loaded = load_image(encode_image(rgba, "PNG"))
    assert loaded.info.had_alpha is True
    assert np.all(loaded.rgb[5:] == 255)  # transparent -> pure white, not black
    expected = np.rint(0.5 * np.array([20, 30, 40]) + 0.5 * 255)
    assert np.all(np.abs(loaded.rgb[:5].astype(int) - expected.astype(int)) <= 1)


def test_greyscale_is_expanded_to_rgb():
    gray = Image.fromarray(np.full((12, 16), 128, dtype=np.uint8), mode="L")
    buffer = io.BytesIO()
    gray.save(buffer, format="PNG")
    loaded = load_image(buffer.getvalue())
    assert loaded.rgb.shape == (12, 16, 3)
    assert np.all(loaded.rgb[..., 0] == loaded.rgb[..., 1])
    assert np.all(loaded.rgb[..., 1] == loaded.rgb[..., 2])


def test_missing_file_raises_not_found(tmp_path):
    with pytest.raises(ImageNotFoundError) as info:
        load_image(tmp_path / "nope.png")
    assert info.value.code == "not_found"
    assert "could not be found" in info.value.user_message


def test_directory_source_raises_not_found(tmp_path):
    with pytest.raises(ImageNotFoundError):
        load_image(tmp_path)


def test_empty_bytes_and_empty_file_raise_empty(tmp_path):
    with pytest.raises(EmptyImageError) as info:
        load_image(b"")
    assert info.value.code == "empty"
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(EmptyImageError):
        load_image(empty)


def test_unsupported_source_type_raises():
    with pytest.raises(ImageValidationError):
        load_image(12345)  # type: ignore[arg-type]


def test_non_image_bytes_raise_unsupported_format():
    with pytest.raises(UnsupportedFormatError) as info:
        load_image(b"this is definitely not an image")
    assert info.value.code == "unsupported_format"
    assert "JPG" in info.value.user_message


def test_unsupported_real_format_gif_is_rejected():
    gif = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(gif, format="GIF")
    with pytest.raises(UnsupportedFormatError) as info:
        load_image(gif.getvalue())
    assert "GIF" in info.value.detail


def test_truncated_png_raises_corrupt_image():
    data = encode_image(solid(ROSE, 64, 64), "PNG")
    with pytest.raises(CorruptImageError) as info:
        load_image(data[: len(data) // 2])
    assert info.value.code == "corrupt"
    assert info.value.user_message


def test_byte_limit_enforced():
    data = encode_image(solid(ROSE, 64, 64), "PNG")
    with pytest.raises(ImageTooLargeError) as info:
        load_image(data, max_bytes=len(data) - 1)
    assert info.value.code == "too_large"
    assert "MB" in info.value.user_message


def test_pixel_limit_enforced():
    data = encode_image(solid(ROSE, 100, 120), "PNG")
    with pytest.raises(ImageTooLargeError):
        load_image(data, max_pixels=100 * 120 - 1)
    # At exactly the limit it is accepted.
    assert load_image(data, max_pixels=100 * 120).rgb.shape == (100, 120, 3)


def test_validation_error_is_value_error_with_user_message():
    err = ImageValidationError("friendly")
    assert isinstance(err, ValueError)
    assert err.user_message == "friendly"
    assert err.code == "invalid_image"


def test_resize_downscales_preserving_aspect_ratio():
    image = solid(ROSE, 800, 1200)
    resized = resize_for_analysis(image, max_side=512)
    assert max(resized.shape[:2]) == 512
    assert resized.shape == (341, 512, 3)  # 800 * 512 / 1200 = 341.33 -> 341
    assert resized.dtype == np.uint8


def test_resize_never_upscales_and_returns_copy():
    image = solid(ROSE, 60, 80)
    resized = resize_for_analysis(image, max_side=512)
    assert resized.shape == image.shape
    assert np.array_equal(resized, image)
    assert resized is not image
    resized[0, 0] = (0, 0, 0)
    assert tuple(image[0, 0]) == ROSE


def test_resize_validates_inputs():
    with pytest.raises(ValueError):
        resize_for_analysis(solid(ROSE, 10, 10), max_side=0)
    with pytest.raises(ValueError):
        resize_for_analysis(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        resize_for_analysis(np.zeros((2, 10, 10, 3), dtype=np.uint8))


def test_rgb_bgr_conversion_roundtrip():
    image = solid((10, 20, 30), 4, 4)
    bgr = rgb_to_bgr(image)
    assert tuple(bgr[0, 0]) == (30, 20, 10)
    assert np.array_equal(bgr_to_rgb(bgr), image)


def test_grayscale_and_single_image_validation():
    image = solid((255, 255, 255), 5, 7)
    gray = to_grayscale(image)
    assert gray.shape == (5, 7) and gray.dtype == np.uint8
    assert np.all(gray == 255)
    assert ensure_single_image(image) is image or np.array_equal(ensure_single_image(image), image)
    with pytest.raises(ValueError):
        ensure_single_image(np.zeros((5, 7), dtype=np.uint8))
    with pytest.raises(ValueError):
        ensure_single_image(np.zeros((5, 7, 3), dtype=np.float32))
