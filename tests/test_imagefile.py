"""Tests for reading and writing image files."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from photosplit.imagefile import (
    FORMAT_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    ImageReadError,
    file_format,
    read_image,
    write_image,
)
from photosplit.model import ScanImage


def srgb_profile() -> bytes:
    """Real color profile bytes, built by Pillow."""
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def make_pixels(dtype, color: bool, height: int = 40, width: int = 60) -> np.ndarray:
    """A smooth test picture that is different in every corner and channel."""
    top = np.iinfo(dtype).max
    y = np.linspace(0.0, 1.0, height)[:, None]
    x = np.linspace(0.0, 1.0, width)[None, :]
    if color:
        planes = [x * np.ones_like(y), y * np.ones_like(x), (1 - x) * (0.3 + 0.7 * y)]
        arr = np.stack(planes, axis=-1)
    else:
        arr = 0.7 * x + 0.3 * y
    return np.round(arr * top).astype(dtype)


def like(fmt: str, dpi=300.0, icc=None) -> ScanImage:
    return ScanImage(pixels=np.zeros((1, 1), np.uint8), dpi=dpi, icc_profile=icc, format=fmt)


def test_supported_extensions():
    assert SUPPORTED_EXTENSIONS == {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    # Every supported extension belongs to exactly one format.
    listed = [ext for exts in FORMAT_EXTENSIONS.values() for ext in exts]
    assert sorted(listed) == sorted(SUPPORTED_EXTENSIONS)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "TIFF"])
def test_file_format_looks_at_the_content(tmp_path, fmt):
    path = tmp_path / "scan.dat"
    write_image(path, make_pixels(np.uint8, True), like(fmt))
    assert file_format(path) == fmt


def test_file_format_of_other_files_is_none(tmp_path):
    (tmp_path / "notes.jpg").write_bytes(b"just some text")
    assert file_format(tmp_path / "notes.jpg") is None
    assert file_format(tmp_path / "missing.jpg") is None
    assert file_format(tmp_path) is None


# ------------------------------------------------------------ round trips

LOSSLESS_CASES = [
    ("PNG", "png", np.uint8, False),
    ("PNG", "png", np.uint8, True),
    ("PNG", "png", np.uint16, False),
    ("PNG", "png", np.uint16, True),
    ("TIFF", "tif", np.uint8, False),
    ("TIFF", "tif", np.uint8, True),
    ("TIFF", "tif", np.uint16, False),
    ("TIFF", "tif", np.uint16, True),
]


@pytest.mark.parametrize("fmt,ext,dtype,color", LOSSLESS_CASES)
def test_lossless_round_trip(tmp_path, fmt, ext, dtype, color):
    pixels = make_pixels(dtype, color)
    icc = srgb_profile()
    path = tmp_path / f"a.{ext}"
    write_image(path, pixels, like(fmt, dpi=300.0, icc=icc))

    scan = read_image(path)
    assert scan.format == fmt
    assert scan.path == path
    assert scan.pixels.dtype == dtype
    assert scan.pixels.shape == pixels.shape
    assert np.array_equal(scan.pixels, pixels)
    assert scan.dpi == pytest.approx(300.0, abs=0.01)
    assert scan.icc_profile == icc


@pytest.mark.parametrize("color", [False, True])
def test_jpeg_round_trip(tmp_path, color):
    pixels = make_pixels(np.uint8, color)
    icc = srgb_profile()
    path = tmp_path / "a.jpg"
    write_image(path, pixels, like("JPEG", dpi=600.0, icc=icc))

    scan = read_image(path)
    assert scan.format == "JPEG"
    assert scan.pixels.dtype == np.uint8
    assert scan.pixels.shape == pixels.shape
    diff = np.abs(scan.pixels.astype(int) - pixels.astype(int))
    assert diff.max() <= 6
    assert scan.dpi == 600.0
    assert scan.icc_profile == icc


def test_jpeg_uses_quality_95_and_full_color_detail(tmp_path):
    path = tmp_path / "a.jpg"
    write_image(path, make_pixels(np.uint8, True), like("JPEG"))
    with Image.open(path) as img:
        # Sampling (1, 1) for every channel means 4:4:4.
        assert [layer[1:3] for layer in img.layer] == [(1, 1), (1, 1), (1, 1)]
        tables = img.quantization
    reference = io.BytesIO()
    Image.new("RGB", (8, 8)).save(reference, "JPEG", quality=95)
    with Image.open(reference) as ref:
        assert {k: list(v) for k, v in tables.items()} == {
            k: list(v) for k, v in ref.quantization.items()
        }


def test_format_comes_from_like_not_from_the_file_name(tmp_path):
    path = tmp_path / "odd.dat"
    write_image(path, make_pixels(np.uint8, True), like("PNG"))
    assert path.read_bytes()[:4] == b"\x89PNG"
    assert read_image(path).format == "PNG"


def test_read_then_write_keeps_everything(tmp_path):
    """The way the program uses it: read a scan, save a crop like the scan."""
    src = tmp_path / "scan.tif"
    pixels = make_pixels(np.uint16, True)
    icc = srgb_profile()
    tifffile.imwrite(src, pixels, photometric="rgb", resolution=(400, 400),
                     resolutionunit="INCH", iccprofile=icc)
    scan = read_image(src)
    out = tmp_path / "scan_1.tif"
    write_image(out, scan.pixels[5:30, 10:50], scan)

    again = read_image(out)
    assert again.pixels.dtype == np.uint16
    assert np.array_equal(again.pixels, pixels[5:30, 10:50])
    assert again.dpi == 400.0
    assert again.icc_profile == icc
    # Other programs must see the same values.
    with Image.open(out) as img:
        assert img.info["dpi"] == (400.0, 400.0)
        assert img.info["icc_profile"] == icc


def test_16_bit_png_is_readable_by_other_programs(tmp_path):
    path = tmp_path / "a.png"
    icc = srgb_profile()
    write_image(path, make_pixels(np.uint16, True), like("PNG", dpi=300.0, icc=icc))
    with Image.open(path) as img:
        img.load()
        assert img.info["icc_profile"] == icc
        assert img.info["dpi"][0] == pytest.approx(300.0, abs=0.01)


def test_write_overwrites_existing_file(tmp_path):
    path = tmp_path / "a.png"
    write_image(path, np.zeros((5, 5), np.uint8), like("PNG"))
    write_image(path, np.full((7, 9), 200, np.uint8), like("PNG"))
    assert read_image(path).pixels.shape == (7, 9)


def test_write_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        write_image(tmp_path / "a.png", np.zeros((5, 5), np.float32), like("PNG"))
    with pytest.raises(ValueError):
        write_image(tmp_path / "a.png", np.zeros((5, 5, 4), np.uint8), like("PNG"))
    with pytest.raises(ValueError):
        write_image(tmp_path / "a.bmp", np.zeros((5, 5), np.uint8), like("BMP"))


# ------------------------------------------------------------ resolution


@pytest.mark.parametrize("fmt,ext", [("JPEG", "jpg"), ("PNG", "png"), ("TIFF", "tif")])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_missing_dpi_gives_none(tmp_path, fmt, ext, dtype):
    if fmt == "JPEG" and dtype == np.uint16:
        pytest.skip("JPEG has no 16-bit form")
    path = tmp_path / f"a.{ext}"
    write_image(path, make_pixels(dtype, True), like(fmt, dpi=None))
    scan = read_image(path)
    assert scan.dpi is None
    assert scan.icc_profile is None


def test_plain_pillow_files_without_dpi_give_none(tmp_path):
    img = Image.fromarray(make_pixels(np.uint8, True))
    for name in ("a.jpg", "a.png", "a.tif"):
        img.save(tmp_path / name)
        assert read_image(tmp_path / name).dpi is None, name


def test_jpeg_density_without_unit_is_unknown(tmp_path):
    path = tmp_path / "a.jpg"
    Image.fromarray(make_pixels(np.uint8, True)).save(path, dpi=(300, 300))
    data = bytearray(path.read_bytes())
    at = data.index(b"JFIF\x00")
    assert data[at + 7] == 1  # unit: dots per inch
    data[at + 7] = 0  # unit 0: the numbers are only a pixel shape
    path.write_bytes(bytes(data))
    assert read_image(path).dpi is None


def test_jpeg_density_per_centimeter(tmp_path):
    path = tmp_path / "a.jpg"
    Image.fromarray(make_pixels(np.uint8, True)).save(path, dpi=(100, 100))
    data = bytearray(path.read_bytes())
    at = data.index(b"JFIF\x00")
    data[at + 7] = 2  # unit: dots per centimeter
    path.write_bytes(bytes(data))
    assert read_image(path).dpi == pytest.approx(254.0)


def test_dpi_of_one_is_unknown(tmp_path):
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, make_pixels(np.uint8, True), photometric="rgb",
                     resolution=(1, 1), resolutionunit="INCH")
    assert read_image(path).dpi is None


def test_tiff_resolution_in_centimeters(tmp_path):
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, make_pixels(np.uint8, True), photometric="rgb",
                     resolution=(118.11, 118.11), resolutionunit="CENTIMETER")
    assert read_image(path).dpi == 300.0


def test_tiff_resolution_without_unit_is_unknown(tmp_path):
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, make_pixels(np.uint8, True), photometric="rgb",
                     resolution=(300, 300), resolutionunit="NONE")
    assert read_image(path).dpi is None


def test_fractional_dpi_is_kept(tmp_path):
    path = tmp_path / "a.tif"
    write_image(path, make_pixels(np.uint8, False), like("TIFF", dpi=317.5))
    assert read_image(path).dpi == pytest.approx(317.5)


# ------------------------------- different resolution across and down


def stored_dpi(path: Path) -> tuple[float, float]:
    """The two resolution values in a file, read with Pillow, not imagefile.

    PNG stores whole dots per meter, so 150 comes back as 150.01.
    """
    with Image.open(path) as img:
        across, down = img.info["dpi"]
    return float(across), float(down)


def write_with_two_resolutions(path: Path, fmt: str, dtype) -> None:
    pixels = make_pixels(dtype, True)
    if fmt == "TIFF":
        tifffile.imwrite(path, pixels, photometric="rgb", resolution=(150, 300),
                         resolutionunit="INCH")
    elif dtype == np.uint16:
        # Pillow cannot save 16-bit color PNG, so the writer under test does.
        scan = ScanImage(pixels=pixels, dpi=150.0, icc_profile=None, format=fmt, dpi_y=300.0)
        write_image(path, pixels, scan)
    else:
        Image.fromarray(pixels).save(path, format=fmt, dpi=(150, 300))


@pytest.mark.parametrize("fmt,ext,dtype", [
    ("JPEG", "jpg", np.uint8), ("PNG", "png", np.uint8), ("PNG", "png", np.uint16),
    ("TIFF", "tif", np.uint8), ("TIFF", "tif", np.uint16)])
def test_two_different_resolutions_are_both_kept(tmp_path, fmt, ext, dtype):
    source = tmp_path / f"scan.{ext}"
    write_with_two_resolutions(source, fmt, dtype)
    assert stored_dpi(source) == pytest.approx((150.0, 300.0), abs=0.05)

    scan = read_image(source)
    assert scan.dpi == 150.0       # sizes in inches use the horizontal value
    assert scan.dpi_y == 300.0

    target = tmp_path / f"photo.{ext}"
    write_image(target, scan.pixels[:20, :30], scan)
    assert stored_dpi(target) == pytest.approx((150.0, 300.0), abs=0.05)
    again = read_image(target)
    assert (again.dpi, again.dpi_y) == (150.0, 300.0)


@pytest.mark.parametrize("fmt,ext", [("JPEG", "jpg"), ("PNG", "png"), ("TIFF", "tif")])
def test_equal_resolutions_leave_dpi_y_empty(tmp_path, fmt, ext):
    path = tmp_path / f"scan.{ext}"
    write_image(path, make_pixels(np.uint8, True), like(fmt, dpi=300.0))
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (300.0, None)
    assert stored_dpi(path) == pytest.approx((300.0, 300.0), abs=0.05)


def test_only_vertical_resolution_recorded(tmp_path):
    path = tmp_path / "scan.tif"
    # A horizontal value of 1 is what writers put in when they have none.
    tifffile.imwrite(path, make_pixels(np.uint8, True), photometric="rgb",
                     resolution=(1, 200), resolutionunit="INCH")
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (200.0, None)


# ------------------------------------------------------- odd input files


def test_multi_page_tiff_reads_first_page(tmp_path):
    path = tmp_path / "pages.tif"
    first = make_pixels(np.uint16, True)
    second = np.zeros((10, 12), np.uint8)
    with tifffile.TiffWriter(path) as tif:
        tif.write(first, photometric="rgb", resolution=(300, 300), resolutionunit="INCH")
        tif.write(second, photometric="minisblack")
    scan = read_image(path)
    assert np.array_equal(scan.pixels, first)
    assert scan.page_count == 2 and "page 1 of 2" in scan.page_notice
    assert scan.dpi == 300.0


def test_lzw_tiff_is_read(tmp_path):
    """Scanner programs often pack TIFF files with LZW."""
    path = tmp_path / "lzw.tif"
    pixels = make_pixels(np.uint8, True)
    icc = srgb_profile()
    Image.fromarray(pixels).save(path, compression="tiff_lzw", dpi=(300, 300), icc_profile=icc)
    scan = read_image(path)
    assert np.array_equal(scan.pixels, pixels)
    assert scan.dpi == 300.0
    assert scan.icc_profile == icc


def test_lzw_gray_16_bit_tiff_is_read(tmp_path):
    path = tmp_path / "lzw16.tif"
    pixels = make_pixels(np.uint16, False)
    Image.fromarray(pixels).save(path, compression="tiff_lzw")
    scan = read_image(path)
    assert scan.pixels.dtype == np.uint16
    assert np.array_equal(scan.pixels, pixels)


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("compression", [None, "tiff_lzw"])
def test_tiff_orientation_tag_is_not_applied(tmp_path, orientation, compression):
    path = tmp_path / "turned.tif"
    pixels = make_pixels(np.uint8, True)
    Image.fromarray(pixels).save(path, compression=compression, tiffinfo={274: orientation})
    assert np.array_equal(read_image(path).pixels, pixels)


def test_jpeg_exif_rotation_is_not_applied(tmp_path):
    path = tmp_path / "turned.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(make_pixels(np.uint8, True, 40, 60)).save(path, exif=exif)
    assert read_image(path).pixels.shape == (40, 60, 3)


def test_alpha_is_dropped(tmp_path):
    rgb = make_pixels(np.uint8, True)
    alpha = np.full(rgb.shape[:2] + (1,), 128, np.uint8)
    rgba = np.concatenate([rgb, alpha], axis=2)

    Image.fromarray(rgba).save(tmp_path / "a.png")
    assert np.array_equal(read_image(tmp_path / "a.png").pixels, rgb)

    tifffile.imwrite(tmp_path / "a.tif", rgba, photometric="rgb", extrasamples=["unassalpha"])
    assert np.array_equal(read_image(tmp_path / "a.tif").pixels, rgb)

    rgb16 = make_pixels(np.uint16, True)
    rgba16 = np.concatenate([rgb16, np.full(rgb16.shape[:2] + (1,), 30000, np.uint16)], axis=2)
    tifffile.imwrite(tmp_path / "b.tif", rgba16, photometric="rgb", extrasamples=["unassalpha"])
    scan = read_image(tmp_path / "b.tif")
    assert scan.pixels.dtype == np.uint16
    assert np.array_equal(scan.pixels, rgb16)

    import cv2

    ok, data = cv2.imencode(".png", rgba16[:, :, [2, 1, 0, 3]])
    assert ok
    (tmp_path / "b.png").write_bytes(data.tobytes())
    scan = read_image(tmp_path / "b.png")
    assert scan.pixels.dtype == np.uint16
    assert np.array_equal(scan.pixels, rgb16)


def test_gray_with_alpha_png_stays_gray(tmp_path):
    gray = make_pixels(np.uint8, False)
    both = np.stack([gray, np.full_like(gray, 99)], axis=-1)
    Image.fromarray(both, mode="LA").save(tmp_path / "a.png")
    scan = read_image(tmp_path / "a.png")
    assert scan.pixels.ndim == 2
    assert np.array_equal(scan.pixels, gray)


def test_palette_png_becomes_rgb(tmp_path):
    rgb = np.zeros((20, 30, 3), np.uint8)
    rgb[:, :10] = (255, 0, 0)
    rgb[:, 10:20] = (0, 255, 0)
    rgb[:, 20:] = (0, 0, 255)
    Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=8).save(
        tmp_path / "p.png"
    )
    scan = read_image(tmp_path / "p.png")
    assert scan.pixels.dtype == np.uint8
    assert np.array_equal(scan.pixels, rgb)


def test_palette_tiff_becomes_rgb(tmp_path):
    index = np.zeros((20, 30), np.uint8)
    index[:, 10:20] = 1
    index[:, 20:] = 2
    colormap = np.zeros((3, 256), np.uint16)
    colormap[0, 0] = colormap[1, 1] = colormap[2, 2] = 65535
    tifffile.imwrite(tmp_path / "p.tif", index, photometric="palette", colormap=colormap)
    scan = read_image(tmp_path / "p.tif")
    assert scan.pixels.shape == (20, 30, 3)
    assert tuple(scan.pixels[0, 0]) == (255, 0, 0)
    assert tuple(scan.pixels[0, 15]) == (0, 255, 0)
    assert tuple(scan.pixels[0, 25]) == (0, 0, 255)


def test_black_and_white_files_become_gray(tmp_path):
    bits = np.zeros((16, 24), bool)
    bits[:, 12:] = True
    Image.fromarray(bits).save(tmp_path / "bw.png")
    Image.fromarray(bits).save(tmp_path / "bw.tif")
    for name in ("bw.png", "bw.tif"):
        scan = read_image(tmp_path / name)
        assert scan.pixels.dtype == np.uint8, name
        assert scan.pixels.ndim == 2, name
        assert scan.pixels[0, 0] == 0 and scan.pixels[0, 23] == 255, name


def test_format_is_taken_from_content(tmp_path):
    path = tmp_path / "really_a_png.jpg"
    Image.fromarray(make_pixels(np.uint8, True)).save(path, format="PNG")
    assert read_image(path).format == "PNG"


def test_large_image_is_not_blocked(tmp_path):
    """Pillow's default limit refuses images over about 179 million pixels."""
    path = tmp_path / "big.png"
    Image.new("L", (14000, 13000), 255).save(path, compress_level=1)
    scan = read_image(path)
    assert scan.pixels.shape == (13000, 14000)


# ------------------------------------------------------- unreadable files


def test_missing_file_raises(tmp_path):
    with pytest.raises(ImageReadError):
        read_image(tmp_path / "nothing.jpg")


def test_folder_raises(tmp_path):
    with pytest.raises(ImageReadError):
        read_image(tmp_path)


@pytest.mark.parametrize("name", ["a.jpg", "a.png", "a.tif"])
def test_garbage_file_raises(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"this is not an image at all" * 20)
    with pytest.raises(ImageReadError):
        read_image(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.tif"
    path.write_bytes(b"")
    with pytest.raises(ImageReadError):
        read_image(path)


@pytest.mark.parametrize("fmt,ext", [("JPEG", "jpg"), ("PNG", "png"), ("TIFF", "tif")])
def test_cut_off_file_raises(tmp_path, fmt, ext):
    path = tmp_path / f"a.{ext}"
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    write_image(path, noise, like(fmt))
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    with pytest.raises(ImageReadError):
        read_image(path)


TIFF_LAYOUTS = {
    "tiles": dict(tile=(64, 64)),
    "tiles, high byte first": dict(tile=(64, 64), byteorder=">"),
    "tiles, packed": dict(tile=(64, 64), compression="zlib"),
    "strips": dict(rowsperstrip=16),
    "strips, packed": dict(rowsperstrip=16, compression="zlib"),
    "one strip": dict(),
}


@pytest.mark.parametrize("layout", sorted(TIFF_LAYOUTS))
@pytest.mark.parametrize("keep", [0.5, 0.9, 0.99])
def test_cut_off_tiff_raises_in_every_layout(tmp_path, capfd, layout, keep):
    """A TIFF that lost its end must not be read as a picture with black blocks.

    tifffile fills missing tiles and strips with zeros and only logs it.
    """
    path = tmp_path / "scan.tif"
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    tifffile.imwrite(path, noise, photometric="rgb", resolution=(150, 150),
                     resolutionunit="INCH", **TIFF_LAYOUTS[layout])
    whole = read_image(path)
    assert np.array_equal(whole.pixels, noise)

    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * keep)])
    with pytest.raises(ImageReadError, match="scan.tif"):
        read_image(path)
    # Nothing else is printed about the damaged file.
    captured = capfd.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.mark.parametrize("layout, tag_name", [
    (dict(tile=(64, 64)), "TileByteCounts"),
    (dict(rowsperstrip=16), "StripByteCounts"),
])
def test_tiff_with_a_tile_or_strip_that_is_too_short_raises(tmp_path, capfd, layout, tag_name):
    """The file is whole, but one tile or strip holds half the bytes it
    needs. tifffile would fill the rest with zeros and only log it."""
    path = tmp_path / "scan.tif"
    rng = np.random.default_rng(0)
    noise = rng.integers(1, 256, (200, 300, 3), dtype=np.uint8)
    tifffile.imwrite(path, noise, photometric="rgb", **layout)
    with tifffile.TiffFile(path, mode="r+") as tif:
        tag = tif.pages[0].tags[tag_name]
        counts = list(tag.value)
        counts[3] //= 2
        tag.overwrite(counts)
    with pytest.raises(ImageReadError, match="damaged TIFF data"):
        read_image(path)
    captured = capfd.readouterr()
    assert captured.out == "" and captured.err == ""


def test_error_is_an_exception_and_names_the_file(tmp_path):
    assert issubclass(ImageReadError, Exception)
    path = tmp_path / "bad.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
    with pytest.raises(ImageReadError, match="bad.png"):
        read_image(path)


def test_quarter_turn_swaps_tiff_resolution_axes(tmp_path):
    from photosplit.model import DetectResult, PhotoBox
    from photosplit.save import write_scan_outputs

    pixels = np.arange(600 * 400, dtype=np.uint16).reshape(400, 600)
    scan = ScanImage(pixels, 100, None, "TIFF", dpi_y=200)
    result = DetectResult([PhotoBox((300, 200), 600, 400, 0)])
    saved = write_scan_outputs(scan, result, None, tmp_path, ("crop", ".tif"),
                               tmp_path / "preview.jpg", turns=[90])
    assert not saved.errors
    crop = read_image(tmp_path / "crop_1.tif")
    assert (crop.dpi, crop.dpi_y) == (200, 100)
    assert crop.pixels.dtype == np.uint16
    assert crop.pixels.shape == (600, 400)
