"""read_image returns a YCbCr TIFF's pixels as stored, whatever its orientation tag.

Pillow reads YCbCr TIFFs. While loading, Pillow turns the picture by the
orientation tag (tag 274) and deletes the tag. read_image must turn it back,
the same way it undoes OpenCV's turn, so the pixels match the stored X and Y
axes that the resolution values belong to.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import tifffile
from PIL import Image, TiffImagePlugin

from photosplit.imagefile import _tiff_ycbcr_pixels, read_image

ORIENTATION = 274
HEIGHT, WIDTH = 20, 32


def smooth_pixels() -> np.ndarray:
    """A 20 x 32 RGB picture that is different in every corner and channel.

    It is smooth, so JPEG keeps it close to the original.
    """
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    r = 30 + 180 * x / (WIDTH - 1)
    g = 30 + 180 * y / (HEIGHT - 1)
    b = 30 + 90 * (x / (WIDTH - 1)) * (y / (HEIGHT - 1))
    return np.stack([r, g, b], axis=2).round().astype(np.uint8)


def ycbcr_tiff(pixels: np.ndarray, orientation: int, compression) -> bytes:
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[ORIENTATION] = orientation
    buf = io.BytesIO()
    Image.fromarray(pixels).convert("YCbCr").save(
        buf, format="TIFF", tiffinfo=ifd, compression=compression
    )
    return buf.getvalue()


def lzw_can_be_written() -> bool:
    try:
        data = ycbcr_tiff(smooth_pixels(), 1, "tiff_lzw")
    except Exception:
        return False
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        return page.photometric.name == "YCBCR" and page.compression.name == "LZW"


COMPRESSIONS = [
    pytest.param(None, 3, id="none"),
    pytest.param("jpeg", 12, id="jpeg"),
    pytest.param(
        "tiff_lzw",
        3,
        id="lzw",
        marks=pytest.mark.skipif(not lzw_can_be_written(), reason="Pillow cannot write it"),
    ),
]


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("compression, tolerance", COMPRESSIONS)
def test_ycbcr_tiff_pixels_come_back_as_stored(tmp_path, orientation, compression, tolerance):
    pixels = smooth_pixels()
    path = tmp_path / "turned.tif"
    path.write_bytes(ycbcr_tiff(pixels, orientation, compression))

    # The file really is YCbCr and keeps the tag, so read_image takes the
    # Pillow path.
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.photometric.name == "YCBCR"
        assert int(page.tags["Orientation"].value) == orientation

    got = read_image(path).pixels
    assert got.shape == (HEIGHT, WIDTH, 3)
    diff = np.abs(got.astype(np.int16) - pixels.astype(np.int16))
    assert diff.max() <= tolerance


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("compression", [None, "jpeg"])
def test_ycbcr_tiff_matches_the_same_file_without_a_turn(tmp_path, orientation, compression):
    # The same stored data with orientation 1 must give exactly the same pixels.
    pixels = smooth_pixels()
    plain = tmp_path / "plain.tif"
    turned = tmp_path / "turned.tif"
    plain.write_bytes(ycbcr_tiff(pixels, 1, compression))
    turned.write_bytes(ycbcr_tiff(pixels, orientation, compression))
    assert np.array_equal(read_image(turned).pixels, read_image(plain).pixels)


def test_pillow_reader_returns_stored_shape():
    data = ycbcr_tiff(smooth_pixels(), 6, None)
    pixels = _tiff_ycbcr_pixels(data)
    assert pixels is not None
    assert pixels.shape == (HEIGHT, WIDTH, 3)
    assert pixels.flags["C_CONTIGUOUS"]


def test_asymmetric_array_from_the_report(tmp_path):
    # The case from the bug report: an uneven random 20 x 32 picture.
    a = np.random.default_rng(1).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[ORIENTATION] = 6
    path = tmp_path / "report.tif"
    Image.fromarray(a).convert("YCbCr").save(path, tiffinfo=ifd, compression=None)
    got = read_image(path).pixels
    assert got.shape == (HEIGHT, WIDTH, 3)
    # Only YCbCr rounding separates the two.
    assert np.abs(got.astype(np.int16) - a.astype(np.int16)).max() <= 3


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("compression", [None, "tiff_lzw", "tiff_adobe_deflate"])
def test_rgb_tiff_with_the_tag_is_unchanged(tmp_path, orientation, compression):
    pixels = smooth_pixels()
    path = tmp_path / "rgb.tif"
    Image.fromarray(pixels).save(path, compression=compression, tiffinfo={ORIENTATION: orientation})
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].photometric.name == "RGB"
    assert np.array_equal(read_image(path).pixels, pixels)
