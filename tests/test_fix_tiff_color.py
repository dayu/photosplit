"""read_image turns 16-bit YCbCr and CMYK TIFFs into RGB.

tifffile can read an uncompressed YCbCr page whose every pixel has its own
Cb and Cr value. Pillow and OpenCV cannot read such a page at 16 bits, so
read_image converts the samples itself. CMYK pages are converted from ink
amounts to RGB, and any CMYK color profile is dropped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from photosplit.imagefile import read_image

# Pure colors, each in a band of columns: red, green, blue, white, black, gray.
PATCH_COLORS = [
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
    (0.0, 0.0, 0.0),
    (0.5, 0.25, 0.75),
]
PATCH_WIDTH = 4
HEIGHT = 6


def patches(top: int, dtype) -> np.ndarray:
    rgb = np.zeros((HEIGHT, PATCH_WIDTH * len(PATCH_COLORS), 3), np.float64)
    for i, color in enumerate(PATCH_COLORS):
        rgb[:, i * PATCH_WIDTH : (i + 1) * PATCH_WIDTH] = color
    return np.rint(rgb * top).astype(dtype)


def bt601_ycbcr_16bit(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 YCbCr with 16-bit samples, Cb and Cr centered on 32768."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) / 1.772 + 32768
    cr = (r - y) / 1.402 + 32768
    return np.clip(np.rint(np.stack([y, cb, cr], axis=-1)), 0, 65535).astype(np.uint16)


def test_16bit_ycbcr_tiff_is_read_as_16bit_rgb(tmp_path):
    rgb = patches(65535, np.uint16)
    path = tmp_path / "ycbcr16.tif"
    # tifffile writes the 8-bit ReferenceBlackWhite default on this file.
    tifffile.imwrite(path, bt601_ycbcr_16bit(rgb), photometric="ycbcr", subsampling=(1, 1))
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].photometric.name == "YCBCR"

    scan = read_image(path)
    assert scan.pixels.shape == rgb.shape
    assert scan.pixels.dtype == np.uint16
    diff = np.abs(scan.pixels.astype(np.int64) - rgb.astype(np.int64))
    assert diff.max() <= 4  # rounding of the stored samples only


def test_16bit_ycbcr_tiff_honors_reference_black_white(tmp_path):
    # Y runs from 4096 (black) to 61440 (white), so every value is squeezed
    # by y_range / 65535. Cb and Cr are squeezed the same way around 32768.
    # In TIFF terms the chroma "white" value lies 32767 x squeeze above its
    # "black" value, stored as a fraction over 65535.
    rgb = patches(65535, np.uint16)
    full = bt601_ycbcr_16bit(rgb).astype(np.float64)
    y_range = 61440 - 4096
    scaled = np.empty_like(full)
    scaled[..., 0] = 4096 + full[..., 0] / 65535 * y_range
    scaled[..., 1:] = 32768 + (full[..., 1:] - 32768) * y_range / 65535
    chroma_white = 32768 * 65535 + 32767 * y_range
    refs = (4096, 1, 61440, 1, 32768, 1, chroma_white, 65535, 32768, 1, chroma_white, 65535)
    path = tmp_path / "ycbcr16_refs.tif"
    tifffile.imwrite(
        path,
        np.rint(scaled).astype(np.uint16),
        photometric="ycbcr",
        subsampling=(1, 1),
        extratags=[(532, 5, 6, refs, True)],
    )

    scan = read_image(path)
    diff = np.abs(scan.pixels.astype(np.int64) - rgb.astype(np.int64))
    assert diff.max() <= 8


def cmyk_tiff_with_profile(path: Path, rgb: np.ndarray) -> None:
    # Any profile stands in for a CMYK one. It must not reach the RGB pixels.
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.fromarray(rgb).convert("CMYK").save(path, icc_profile=profile, dpi=(600, 600))


def test_cmyk_tiff_is_read_as_rgb(tmp_path):
    rgb = patches(255, np.uint8)
    path = tmp_path / "cmyk.tif"
    cmyk_tiff_with_profile(path, rgb)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].photometric.name == "SEPARATED"

    scan = read_image(path)
    assert scan.pixels.shape == rgb.shape
    assert scan.pixels.dtype == np.uint8
    assert np.abs(scan.pixels.astype(int) - rgb.astype(int)).max() <= 2
    assert scan.icc_profile is None
    assert scan.dpi == 600.0


def test_16bit_cmyk_tiff_is_read_as_16bit_rgb(tmp_path):
    rgb = patches(65535, np.uint16)
    # Ink is the opposite of light, with no black ink, as Pillow does it.
    # A last column of black ink only must come back black.
    cmyk = np.concatenate([65535 - rgb, np.zeros_like(rgb[..., :1])], axis=-1)
    cmyk[:, -1] = (0, 0, 0, 65535)
    rgb[:, -1] = 0
    path = tmp_path / "cmyk16.tif"
    tifffile.imwrite(path, cmyk, photometric="separated")

    scan = read_image(path)
    assert scan.pixels.dtype == np.uint16
    assert np.abs(scan.pixels.astype(np.int64) - rgb.astype(np.int64)).max() <= 1


@pytest.mark.parametrize("compression", ["tiff_lzw", "tiff_adobe_deflate"])
def test_compressed_cmyk_tiff_is_read_as_rgb(tmp_path, compression):
    # tifffile may lack the codec, then OpenCV reads the file instead.
    rgb = patches(255, np.uint8)
    path = tmp_path / "cmyk.tif"
    Image.fromarray(rgb).convert("CMYK").save(path, compression=compression)
    scan = read_image(path)
    assert scan.pixels.shape == rgb.shape
    assert np.abs(scan.pixels.astype(int) - rgb.astype(int)).max() <= 2
