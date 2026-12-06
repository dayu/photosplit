"""Tests for the findings of the project review (PROJECT_REVIEW.md).

Each test fails on the code as it was before the finding was fixed.
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from photosplit import cli  # noqa: E402
from photosplit.imagefile import read_image, write_image  # noqa: E402
from photosplit.model import DetectResult, PhotoBox, ScanImage  # noqa: E402

SCAN_W, SCAN_H = 850, 1100  # 8.5 x 11 inches at 100 dpi

X_RESOLUTION, Y_RESOLUTION, RESOLUTION_UNIT, ORIENTATION = 282, 283, 296, 274


def make_pixels(gray: bool = False) -> np.ndarray:
    rng = np.random.default_rng(1)
    shape = (SCAN_H, SCAN_W) if gray else (SCAN_H, SCAN_W, 3)
    return rng.integers(0, 255, size=shape, endpoint=True).astype(np.uint8)


def write_scan(path: Path, fmt: str = "JPEG", dpi=100.0, dpi_y=None) -> Path:
    pixels = make_pixels()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_image(path, pixels, ScanImage(pixels=pixels, dpi=dpi, icc_profile=None,
                                        format=fmt, dpi_y=dpi_y))
    return path


def jpeg_with_exif(path: Path, tags: dict, jfif: tuple[int, int, int] | None = None) -> Path:
    """Write a JPEG whose EXIF block holds the given tags.

    jfif: (unit, across, down) to put into the JFIF header. Without it
        Pillow writes unit 0 with 1 x 1, which means no resolution.
    """
    exif = Image.Exif()
    for tag, value in tags.items():
        exif[tag] = value
    Image.fromarray(make_pixels()).save(path, format="JPEG", exif=exif)
    if jfif is not None:
        set_jfif_density(path, *jfif)
    return path


def set_jfif_density(path: Path, unit: int, across: int, down: int) -> None:
    data = bytearray(path.read_bytes())
    start = data.index(b"JFIF\x00")
    data[start + 7:start + 12] = struct.pack(">BHH", unit, across, down)
    path.write_bytes(bytes(data))


class Detect:
    """Stand-in for detect_photos. Records the resolution of each call."""

    def __init__(self, photos=None, ignored_small_regions: int = 0):
        self.photos = photos
        self.ignored = ignored_small_regions
        self.calls: list[float | None] = []

    def __call__(self, pixels, dpi, *, pixel_height=1.0):
        self.calls.append(dpi)
        photos = self.photos
        if photos is None:
            photos = [PhotoBox(center=(425.0, 300.0), width=600.0, height=400.0, angle=0.0)]
        return DetectResult(
            photos=[PhotoBox(p.center, p.width, p.height, p.angle) for p in photos],
            size_check_skipped=dpi is None,
            ignored_small_regions=self.ignored,
        )


@pytest.fixture
def detect(monkeypatch) -> Detect:
    stand_in = Detect()
    monkeypatch.setattr(cli, "detect_photos", stand_in)
    return stand_in


# ---- JPEG resolution (review finding 4) ----


def test_jpeg_with_orientation_only_exif_has_no_resolution(tmp_path):
    scan = read_image(jpeg_with_exif(tmp_path / "a.jpg", {ORIENTATION: 1}))
    assert (scan.dpi, scan.dpi_y) == (None, None)


def test_jpeg_exif_keeps_both_resolutions(tmp_path):
    path = jpeg_with_exif(tmp_path / "a.jpg",
                          {X_RESOLUTION: 300.0, Y_RESOLUTION: 600.0, RESOLUTION_UNIT: 2})
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (300.0, 600.0)


def test_jpeg_exif_density_without_unit_is_unknown(tmp_path):
    path = jpeg_with_exif(tmp_path / "a.jpg",
                          {X_RESOLUTION: 300.0, Y_RESOLUTION: 300.0, RESOLUTION_UNIT: 1})
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (None, None)


def test_jpeg_exif_centimeters_become_inches_in_both_directions(tmp_path):
    path = jpeg_with_exif(tmp_path / "a.jpg",
                          {X_RESOLUTION: 100.0, Y_RESOLUTION: 200.0, RESOLUTION_UNIT: 3})
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (254.0, 508.0)


def test_jpeg_exif_without_unit_field_means_inches(tmp_path):
    # EXIF says a missing ResolutionUnit is inches.
    path = jpeg_with_exif(tmp_path / "a.jpg", {X_RESOLUTION: 300.0, Y_RESOLUTION: 300.0})
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (300.0, None)


def test_jpeg_jfif_centimeters_with_two_values(tmp_path):
    path = jpeg_with_exif(tmp_path / "a.jpg", {ORIENTATION: 1}, jfif=(2, 100, 200))
    scan = read_image(path)
    assert (scan.dpi, scan.dpi_y) == (254.0, 508.0)


def test_jpeg_jfif_inches_come_before_exif(tmp_path):
    path = jpeg_with_exif(tmp_path / "a.jpg",
                          {X_RESOLUTION: 72.0, Y_RESOLUTION: 72.0, RESOLUTION_UNIT: 2},
                          jfif=(1, 300, 300))
    assert read_image(path).dpi == 300.0


def test_jpeg_jfif_pixel_shape_is_not_a_resolution(tmp_path):
    # Unit 0 with 300 x 300 says only that the pixels are square.
    path = jpeg_with_exif(tmp_path / "a.jpg", {ORIENTATION: 1}, jfif=(0, 300, 300))
    assert read_image(path).dpi is None


def test_cli_uses_dpi_option_for_orientation_only_exif(tmp_path, detect, capsys):
    path = jpeg_with_exif(tmp_path / "a.jpg", {ORIENTATION: 1})
    assert cli.main([str(path), "--dpi", "100"]) == 0
    assert detect.calls == [100.0]
    assert read_image(tmp_path / "out" / "a_1.jpg").dpi == 100.0
    assert "6.00 x 4.00 in" in capsys.readouterr().out


def test_cli_skips_size_check_for_orientation_only_exif(tmp_path, detect, capsys):
    path = jpeg_with_exif(tmp_path / "a.jpg", {ORIENTATION: 1})
    assert cli.main([str(path)]) == 0
    assert detect.calls == [None]
    assert read_image(tmp_path / "out" / "a_1.jpg").dpi is None
    assert "size check skipped (no resolution recorded, use --dpi)" in capsys.readouterr().out


def test_cli_uses_dpi_option_for_exif_density_without_unit(tmp_path, detect, capsys):
    path = jpeg_with_exif(tmp_path / "a.jpg",
                          {X_RESOLUTION: 300.0, Y_RESOLUTION: 300.0, RESOLUTION_UNIT: 1})
    assert cli.main([str(path), "--dpi", "100"]) == 0
    assert detect.calls == [100.0]
    assert read_image(tmp_path / "out" / "a_1.jpg").dpi == 100.0


def test_cli_keeps_both_exif_resolutions_in_the_photo_files(tmp_path, detect, capsys):
    path = jpeg_with_exif(tmp_path / "a.jpg",
                          {X_RESOLUTION: 100.0, Y_RESOLUTION: 200.0, RESOLUTION_UNIT: 2})
    assert cli.main([str(path), "--dpi", "300"]) == 0
    saved = read_image(tmp_path / "out" / "a_1.jpg")
    assert (saved.dpi, saved.dpi_y) == (100.0, 200.0)
    # The file records values, so --dpi does not replace them.
    assert detect.calls == [None]
    assert "the pixels are not square" in capsys.readouterr().out


# ---- pixels that are not square (review finding 5) ----


def test_non_square_pixels_skip_the_size_check_and_report_true_inches(
        tmp_path, monkeypatch, capsys):
    # 600 x 800 px at 100 dpi across and 200 dpi down is a 6 x 4 inch print.
    stand_in = Detect(photos=[PhotoBox((425.0, 500.0), 600.0, 800.0, 0.0)])
    monkeypatch.setattr(cli, "detect_photos", stand_in)
    scan = write_scan(tmp_path / "scan.tif", fmt="TIFF", dpi=100.0, dpi_y=200.0)
    assert cli.main([str(scan)]) == 0
    assert stand_in.calls == [None]
    line = capsys.readouterr().out
    assert "1: 6.00 x 4.00 in" in line
    assert ("size check skipped (the pixels are not square, 100 dpi across and "
            "200 dpi down, so sizes are shown but not checked)") in line


def test_size_of_a_tilted_box_uses_both_resolutions():
    # A box turned by 30 degrees. Its width runs partly across and partly down.
    box = PhotoBox((0.0, 0.0), 600.0, 400.0, 30.0)
    width, height = cli._size_in_inches(box, 100.0, 200.0)
    assert width == pytest.approx(600.0 * np.hypot(np.cos(np.pi / 6) / 100, 0.5 / 200))
    assert height == pytest.approx(400.0 * np.hypot(0.5 / 100, np.cos(np.pi / 6) / 200))
    assert cli._size_in_inches(box, 100.0, None) == pytest.approx((6.0, 4.0))


def test_scan_length_uses_both_resolutions(tmp_path, detect, capsys):
    # 850 x 1100 px at 100 x 50 dpi would be 22 inches long. No glass is.
    scan = write_scan(tmp_path / "scan.tif", fmt="TIFF", dpi=100.0, dpi_y=50.0)
    assert cli.main([str(scan)]) == 0
    assert detect.calls == [None]
    line = capsys.readouterr().out
    assert "the file says 100 x 50 dpi, which would make the scan 22 inches long" in line
    assert "use --dpi" in line


# ---- a --dpi value that cannot be right ----


def test_dpi_option_that_cannot_be_right_is_not_used(tmp_path, detect, capsys):
    # 1100 px at 50 dpi would be 22 inches. Detection would also keep every
    # pixel of a large scan in its working copy with such a value.
    scan = write_scan(tmp_path / "scan.png", fmt="PNG", dpi=None)
    assert cli.main([str(scan), "--dpi", "50"]) == 0
    assert detect.calls == [None]
    assert read_image(tmp_path / "out" / "scan_1.png").dpi is None
    line = capsys.readouterr().out
    assert "--dpi 50 would make the scan 22 inches long, so that value is not used" in line


# ---- names that differ only in upper and lower case ----


def test_case_only_scan_names_get_different_output_names(tmp_path, detect):
    scans = tmp_path / "scans"
    upper = write_scan(scans / "SCAN.jpg")
    lower = write_scan(scans / "scan.jpg")
    plan = cli._output_names(cli._find_scans(scans))
    firsts = [f"{start}_1{extension}".lower() for start, extension in plan.values()]
    assert len(set(firsts)) == 2
    assert plan[upper][0] == "SCAN"  # the first scan keeps the plain name
    assert plan[lower][0] != "scan"

    assert cli.main([str(scans)]) == 0
    written = [p.name.lower() for p in (scans / "out").iterdir() if p.is_file()]
    assert len(written) == len(set(written)) == 2


# ---- decoding (16-bit gray PNG with alpha, YCbCr TIFF) ----


def png_chunk(kind: bytes, body: bytes) -> bytes:
    crc = zlib.crc32(kind + body) & 0xFFFFFFFF
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def test_16_bit_gray_png_with_alpha_stays_gray(tmp_path):
    rows, cols = 40, 60
    samples = np.zeros((rows, cols, 2), np.uint16)
    samples[..., 0] = np.linspace(1000, 60000, cols).astype(np.uint16)
    samples[..., 1] = 65535  # fully opaque
    raw = b"".join(b"\x00" + samples[r].astype(">u2").tobytes() for r in range(rows))
    header = struct.pack(">IIBBBBB", cols, rows, 16, 4, 0, 0, 0)  # 4 = gray with alpha
    path = tmp_path / "ga.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
                     + png_chunk(b"IDAT", zlib.compress(raw)) + png_chunk(b"IEND", b""))

    scan = read_image(path)
    assert scan.pixels.shape == (rows, cols) and scan.pixels.dtype == np.uint16
    assert np.array_equal(scan.pixels, samples[..., 0])

    out = tmp_path / "out.png"
    write_image(out, scan.pixels, scan)
    assert out.read_bytes()[25] == 0  # color type in the header: gray
    assert np.array_equal(read_image(out).pixels, samples[..., 0])


@pytest.mark.parametrize("compression", ["raw", "jpeg"])
def test_ycbcr_tiff_is_read_as_rgb(tmp_path, compression):
    rgb = np.zeros((64, 96, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 100, 50
    rgb[:32] = (30, 160, 220)
    path = tmp_path / "y.tif"
    Image.fromarray(rgb).convert("YCbCr").save(path, compression=compression, dpi=(300, 300))
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].photometric.name == "YCBCR"

    scan = read_image(path)
    assert scan.pixels.shape == rgb.shape and scan.pixels.dtype == np.uint8
    assert scan.dpi == 300.0 and scan.format == "TIFF"
    # Away from the color step the values are RGB again, within rounding.
    for rows in (slice(4, 24), slice(40, 60)):
        diff = np.abs(scan.pixels[rows].astype(int) - rgb[rows].astype(int))
        assert diff.max() <= 3


# ---- photo files left from an earlier run ----


def test_rerun_with_fewer_photos_names_the_older_files(tmp_path, monkeypatch, capsys):
    scan = write_scan(tmp_path / "page.png", fmt="PNG")
    two = [PhotoBox((425.0, 300.0), 600.0, 400.0, 0.0),
           PhotoBox((425.0, 800.0), 400.0, 300.0, 0.0)]
    monkeypatch.setattr(cli, "detect_photos", Detect(photos=two))
    assert cli.main([str(scan)]) == 0
    assert "earlier" not in capsys.readouterr().out

    monkeypatch.setattr(cli, "detect_photos", Detect(photos=two[:1]))
    assert cli.main([str(scan)]) == 0
    line = capsys.readouterr().out
    assert "not written by this run, left from an earlier one: page_2.png" in line
    # Nothing is deleted. The file is only named.
    assert (tmp_path / "out" / "page_2.png").exists()


def test_older_outputs_only_lists_this_scans_numbered_files(tmp_path):
    for name in ["a_1.jpg", "a_2.jpg", "a_10.jpg", "a_3.png", "ab_4.jpg", "a_x.jpg",
                 "a_2_1.jpg", "a_03.jpg"]:
        (tmp_path / name).write_bytes(b"x")
    assert cli._older_outputs(tmp_path, "a", ".jpg", 1) == ["a_2.jpg", "a_10.jpg"]
    assert cli._older_outputs(tmp_path, "a", ".jpg", 10) == []


# ---- --debug ----


def faulty_detect(pixels, dpi):
    raise TypeError("'NoneType' object is not subscriptable")


def test_debug_option_prints_the_traceback(tmp_path, monkeypatch, capsys):
    scan = write_scan(tmp_path / "a.jpg")
    monkeypatch.setattr(cli, "detect_photos", faulty_detect)
    assert cli.main([str(scan), "--debug"]) == 2
    err = capsys.readouterr().err
    assert "cannot process" in err and "TypeError" in err
    assert "Traceback (most recent call last)" in err
    assert "faulty_detect" in err  # the place of the fault


def test_without_debug_a_fault_is_one_line_and_a_hint(tmp_path, monkeypatch, capsys):
    scan = write_scan(tmp_path / "a.jpg")
    monkeypatch.setattr(cli, "detect_photos", faulty_detect)
    assert cli.main([str(scan)]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "faulty_detect" not in err
    assert "--debug" in err


def test_debug_option_changes_nothing_for_a_good_scan(tmp_path, detect, capsys):
    scan = write_scan(tmp_path / "a.jpg")
    assert cli.main([str(scan), "--debug"]) == 0
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out.startswith("a.jpg: 1 photo")


# ---- regions dropped by the minimum-size rule ----


@pytest.mark.parametrize("count, text", [(1, "ignored 1 small region"),
                                         (3, "ignored 3 small regions")])
def test_report_names_ignored_small_regions(tmp_path, monkeypatch, capsys, count, text):
    scan = write_scan(tmp_path / "a.jpg")
    monkeypatch.setattr(cli, "detect_photos", Detect(ignored_small_regions=count))
    assert cli.main([str(scan)]) == 0  # a note, not a doubt
    line = capsys.readouterr().out.strip()
    assert text in line.split("; ")


def test_report_has_no_note_when_nothing_was_ignored(tmp_path, detect, capsys):
    scan = write_scan(tmp_path / "a.jpg")
    assert cli.main([str(scan)]) == 0
    assert "ignored" not in capsys.readouterr().out
    assert DetectResult(photos=[]).ignored_small_regions == 0


# ---- a 600 dpi grayscale scan in a folder run (review finding 1) ----


def test_600_dpi_grayscale_scan_does_not_stop_the_folder_run(tmp_path, capsys):
    """Uses the real detection. Both scans must give a crop and a preview."""
    from synth import PhotoSpec, make_scan, to_gray

    scans = tmp_path / "scans"
    scans.mkdir()
    spec = PhotoSpec((2.0, 2.25), (2.5, 3.5), 2.0, bw="gray")
    pixels, _ = make_scan([spec], canvas_inches=(4.0, 4.5), dpi=600, seed=3)
    gray = to_gray(pixels)
    assert gray.ndim == 2
    write_image(scans / "a_gray_600.png", gray,
                ScanImage(pixels=gray, dpi=600.0, icc_profile=None, format="PNG"))
    pixels, _ = make_scan([spec], canvas_inches=(4.0, 4.5), dpi=150, seed=4)
    write_image(scans / "b_color_150.png", pixels,
                ScanImage(pixels=pixels, dpi=150.0, icc_profile=None, format="PNG"))

    code = cli.main([str(scans)])
    captured = capsys.readouterr()
    assert "cannot process" not in captured.err
    assert code in (0, 1)
    out = scans / "out"
    for name in ("a_gray_600", "b_color_150"):
        assert (out / f"{name}_1.png").exists()
        assert (out / "preview" / f"{name}.jpg").exists()
    assert read_image(out / "a_gray_600_1.png").pixels.ndim == 2
