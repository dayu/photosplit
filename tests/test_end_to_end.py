"""End-to-end tests: fake scans on disk, the real command, the output files.

Nothing is replaced by a stand-in here. Each test builds fake scans with
synth.py, saves them with imagefile, runs photosplit.cli.main, and reads the
files it wrote.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from photosplit import cli
from photosplit.imagefile import read_image, write_image
from photosplit.model import PhotoBox, ScanImage
from synth import (DARK_LID_LEVEL, LIGHT_LID_LEVEL, PAPER_WHITE, PhotoSpec,
                   add_dust_specks, add_paper_scrap, add_side_shadow, make_picture,
                   make_scan, output_order)

DPI = 150
SIZE_TOLERANCE_PX = 3    # "within a few pixels"
ANGLE_TOLERANCE = 0.5    # degrees, from the design

# Mean absolute difference limits, in levels of 0..255.
CONTENT_LIMIT = 1.5      # whole output against the pasted picture
# The crop follows the paper edge and nothing is trimmed, so the outermost
# row or column is the soft paper edge itself: partly picture, partly
# background. Measured: up to 19 levels off the picture. A crop that is one
# pixel too wide gives 44 levels or more there.
SOFT_EDGE_LIMIT = 25.0   # the outermost row or column against the picture
EDGE_LINE_LIMIT = 3.0    # the third row or column from each side
# A wrong picture, or the right one upside down, must differ at least this
# many times more than the right picture does.
WRONG_PICTURE_FACTOR = 4.0
# An edge pixel within this many levels of the lid color counts as background.
BACKGROUND_NEAR = 6.0
BACKGROUND_SHARE_LIMIT = 0.10


# ---------------------------------------------------------------------------
# Building fake scans on disk
# ---------------------------------------------------------------------------


def srgb_profile() -> bytes:
    """A real sRGB profile. It holds the time it was made, so two calls can
    give different bytes; compare outputs with the bytes stored in the scan."""
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def picture(size_inches, seed: int, border_inches: float = 0.0) -> np.ndarray:
    """A drawn picture that exactly fills a print of the given size.

    It is blurred a little, so turning the print and turning it back changes
    few pixel values and the comparison with the output can be strict.
    """
    border = int(round(border_inches * DPI))
    w = int(round(size_inches[0] * DPI)) - 2 * border
    h = int(round(size_inches[1] * DPI)) - 2 * border
    return cv2.GaussianBlur(make_picture(w, h, "scene", seed), (0, 0), 1.2)


def spec(center, size, angle, seed, border=0.0) -> PhotoSpec:
    return PhotoSpec(center, size, angle, white_border_inches=border,
                     picture=picture(size, seed, border))


def tile_of(photo: PhotoSpec) -> np.ndarray:
    """The whole print as it was pasted, upright: picture plus white border."""
    border = int(round(photo.white_border_inches * DPI))
    if border == 0:
        return photo.picture
    h, w = photo.picture.shape[:2]
    tile = np.empty((h + 2 * border, w + 2 * border, 3), dtype=np.uint8)
    tile[:] = PAPER_WHITE
    tile[border:border + h, border:border + w] = photo.picture
    return tile


@dataclass
class FakeScan:
    """One fake scan saved on disk, with what was pasted on it."""

    path: Path
    specs: list[PhotoSpec]
    truth: list[PhotoBox]          # same order as specs
    background: str
    dpi: float | None              # what the file records
    icc: bytes | None
    dtype: type
    gray: bool

    @property
    def order(self) -> list[int]:
        """Indexes into specs and truth, in the program's numbering order."""
        return output_order(self.truth)


def save_scan(path: Path, specs, *, background="light", fmt="JPEG", dpi=DPI, icc=None,
              sixteen_bit=False, gray=False, seed=0, clutter=False,
              canvas_inches=(8.5, 11.7)) -> FakeScan:
    pixels, truth = make_scan(specs, canvas_inches=canvas_inches, dpi=DPI,
                              background=background, seed=seed)
    if clutter:
        pixels = add_paper_scrap(pixels, (7.9, 7.0), (0.6, 0.35), angle=20, dpi=DPI, seed=1)
        pixels = add_paper_scrap(pixels, (0.6, 7.0), (0.5, 0.5), angle=-10, dpi=DPI,
                                 color=(250, 235, 120), seed=2)
        pixels = add_dust_specks(pixels, count=60, dpi=DPI, seed=3)
    if gray:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    if sixteen_bit:
        pixels = pixels.astype(np.uint16) * 257
    path.parent.mkdir(parents=True, exist_ok=True)
    write_image(path, pixels, ScanImage(pixels=pixels, dpi=dpi, icc_profile=icc, format=fmt))
    return FakeScan(path, list(specs), truth, background, dpi, icc,
                    np.uint16 if sixteen_bit else np.uint8, gray)


def run(*argv) -> tuple[int, str, str]:
    """Run the command in this process. Returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def snapshot(folder: Path) -> dict[str, str]:
    """Hash of every file under the folder, by relative path."""
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*")) if p.is_file()
    }


def file_names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file())


# ---------------------------------------------------------------------------
# Comparing an output file with what was pasted
# ---------------------------------------------------------------------------


def levels(pixels: np.ndarray) -> np.ndarray:
    """Pixel values as float in 0..255, whatever the bit depth."""
    scale = 1.0 / 257.0 if pixels.dtype == np.uint16 else 1.0
    return pixels.astype(np.float32) * scale


def expected_crop(tile: np.ndarray, out_w: int, out_h: int, gray: bool) -> np.ndarray:
    """The middle out_w x out_h part of the pasted print, as float levels."""
    th, tw = tile.shape[:2]
    shift = np.array([[1.0, 0.0, (tw - out_w) / 2.0], [0.0, 1.0, (th - out_h) / 2.0]])
    part = cv2.warpAffine(tile, shift, (out_w, out_h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    if gray:
        part = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    return part.astype(np.float32)


def mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def edge_lines(image: np.ndarray, depth: int = 0) -> dict[str, np.ndarray]:
    """One row or column on each of the four sides. depth 0 is the outermost."""
    last = -1 - depth
    return {"top": image[depth], "bottom": image[last],
            "left": image[:, depth], "right": image[:, last]}


def lid_level(scan: FakeScan) -> float:
    return float(DARK_LID_LEVEL if scan.background == "dark" else LIGHT_LID_LEVEL)


def check_output(scan: FakeScan, out_dir: Path, number: int,
                 dpi_recorded: float | None = DPI) -> None:
    """Check output file `number` of a scan against the photo pasted there."""
    index = scan.order[number - 1]
    photo, box = scan.specs[index], scan.truth[index]
    path = out_dir / f"{scan.path.stem}_{number}{scan.path.suffix}"
    saved = read_image(path)
    source = read_image(scan.path)

    # Same kind of file as the scan.
    assert saved.format == source.format
    assert saved.pixels.dtype == scan.dtype
    assert saved.pixels.ndim == (2 if scan.gray else 3)
    assert saved.dpi == dpi_recorded
    assert saved.icc_profile == scan.icc

    # Size: the whole print. Nothing is trimmed.
    out_h, out_w = saved.pixels.shape[:2]
    assert abs(out_w - box.width) <= SIZE_TOLERANCE_PX, path.name
    assert abs(out_h - box.height) <= SIZE_TOLERANCE_PX, path.name

    # Content: the output is the pasted picture, the right way up.
    got = levels(saved.pixels)
    want = expected_crop(tile_of(photo), out_w, out_h, scan.gray)
    difference = mean_difference(got, want)
    assert difference <= CONTENT_LIMIT, (path.name, difference)
    upside_down = mean_difference(got, want[::-1, ::-1])
    assert upside_down >= WRONG_PICTURE_FACTOR * difference, (path.name, upside_down)
    for other_index, other in enumerate(scan.specs):
        other_tile = tile_of(other)
        if other_index == index or other_tile.shape != tile_of(photo).shape:
            continue
        wrong = mean_difference(got, expected_crop(other_tile, out_w, out_h, scan.gray))
        assert wrong >= WRONG_PICTURE_FACTOR * difference, (path.name, wrong)

    # No strip of background or shadow on any side: the outermost line is
    # the paper edge, and two pixels further in the picture is undisturbed.
    lid = lid_level(scan)
    want_lines = edge_lines(want)
    for side, line in edge_lines(got).items():
        line_difference = mean_difference(line, want_lines[side])
        assert line_difference <= SOFT_EDGE_LIMIT, (path.name, side, line_difference)
        near_lid = np.abs(line - lid).reshape(len(line), -1).max(axis=1) <= BACKGROUND_NEAR
        assert near_lid.mean() <= BACKGROUND_SHARE_LIMIT, (path.name, side, near_lid.mean())
    want_lines = edge_lines(want, depth=2)
    for side, line in edge_lines(got, depth=2).items():
        line_difference = mean_difference(line, want_lines[side])
        assert line_difference <= EDGE_LINE_LIMIT, (path.name, side, line_difference)


def expected_names(scans: list[FakeScan]) -> list[str]:
    names = []
    for scan in scans:
        for number in range(1, len(scan.specs) + 1):
            names.append(f"{scan.path.stem}_{number}{scan.path.suffix}")
    return sorted(names)


def preview_colors(path: Path) -> tuple[int, int]:
    """Count the clearly green and clearly red pixels of a preview."""
    image = read_image(path)
    assert image.format == "JPEG"
    assert image.pixels.dtype == np.uint8
    assert max(image.pixels.shape[:2]) <= 1200
    r, g, b = (image.pixels[:, :, c].astype(int) for c in range(3))
    green = int(((r < 60) & (g > 160) & (b < 60)).sum())
    red = int(((r > 225) & (g < 60) & (b < 60)).sum())
    return green, red


PHOTO_REPORT = re.compile(r"(\d+): (\d+\.\d+) x (\d+\.\d+) in, tilt ([+-]\d+\.\d+) deg")


# ---------------------------------------------------------------------------
# A clean folder: five scans of different kinds, one run
# ---------------------------------------------------------------------------


@dataclass
class Run:
    folder: Path
    out: Path
    scans: dict[str, FakeScan]
    code: int
    stdout: str
    stderr: str
    before: dict[str, str]


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory) -> Run:
    folder = tmp_path_factory.mktemp("clean") / "scans"
    out = folder.parent / "result"
    scans = [
        # Light lid, three prints given in a mixed-up order, with scraps and
        # dust lying next to them. JPEG with a color profile.
        save_scan(folder / "a_light.jpg", [
            spec((4.2, 9.0), (6, 4), -6.5, seed=1),
            spec((6.33, 3.4), (4, 6), 1.0, seed=2),
            spec((2.17, 3.3), (4, 6), 1.0, seed=3),
        ], icc=srgb_profile(), clutter=True, seed=10),
        # Dark background, PNG.
        save_scan(folder / "b_dark.png", [
            spec((4.2, 3.0), (7, 5), 3.0, seed=4),
            spec((4.3, 8.6), (6, 4), -4.0, seed=5),
        ], background="dark", fmt="PNG", seed=11),
        # 16-bit TIFF with a color profile.
        save_scan(folder / "c_deep.tif", [
            spec((4.2, 3.0), (6, 4), -2.0, seed=6),
            spec((4.3, 8.4), (7, 5), 2.5, seed=7),
        ], fmt="TIFF", icc=srgb_profile(), sixteen_bit=True, seed=12),
        # Grayscale JPEG.
        save_scan(folder / "d_gray.jpeg", [
            spec((4.2, 3.0), (6, 4), 4.0, seed=8),
            spec((4.3, 8.4), (6, 4), -3.0, seed=9),
        ], gray=True, seed=13),
        # White-bordered prints on the light lid.
        save_scan(folder / "e_border.JPG", [
            spec((4.2, 3.0), (6, 4), 3.0, seed=10, border=0.2),
            spec((4.3, 8.4), (6, 4), -4.0, seed=11, border=0.25),
        ], seed=14),
    ]
    # A file of another type must be skipped without a message.
    (folder / "notes.txt").write_text("not a scan")
    before = snapshot(folder)
    code, stdout, stderr = run(folder, "-o", out)
    return Run(folder, out, {s.path.name: s for s in scans}, code, stdout, stderr, before)


def test_clean_folder_exit_code_is_0(clean_run):
    assert clean_run.code == 0
    assert clean_run.stderr == ""


def test_clean_folder_output_names_and_count(clean_run):
    assert file_names(clean_run.out) == expected_names(list(clean_run.scans.values()))
    assert file_names(clean_run.out / "preview") == [
        "a_light.jpg", "b_dark.jpg", "c_deep.jpg", "d_gray.jpg", "e_border.jpg"]
    assert sorted(p.name for p in clean_run.out.iterdir() if p.is_dir()) == ["preview"]


@pytest.mark.parametrize("name, count", [
    ("a_light.jpg", 3), ("b_dark.png", 2), ("c_deep.tif", 2), ("d_gray.jpeg", 2),
    ("e_border.JPG", 2)])
def test_clean_folder_outputs_match_the_pasted_photos(clean_run, name, count):
    scan = clean_run.scans[name]
    assert len(scan.specs) == count
    for number in range(1, count + 1):
        check_output(scan, clean_run.out, number)


def test_numbering_is_top_to_bottom_then_left_to_right(clean_run):
    scan = clean_run.scans["a_light.jpg"]
    # The specs were given as: bottom, top right, top left.
    assert scan.order == [2, 1, 0]
    first = read_image(clean_run.out / "a_light_1.jpg").pixels
    second = read_image(clean_run.out / "a_light_2.jpg").pixels
    third = read_image(clean_run.out / "a_light_3.jpg").pixels
    # The two upright prints come first, the one lying flat comes last.
    assert first.shape[0] > first.shape[1]
    assert second.shape[0] > second.shape[1]
    assert third.shape[0] < third.shape[1]


def test_sixteen_bit_tiff_stays_sixteen_bit(clean_run):
    for number in (1, 2):
        saved = read_image(clean_run.out / f"c_deep_{number}.tif")
        assert saved.format == "TIFF"
        assert saved.pixels.dtype == np.uint16
        assert saved.pixels.max() > 255
        assert saved.dpi == DPI
        assert saved.icc_profile == clean_run.scans["c_deep.tif"].icc


def test_grayscale_stays_grayscale(clean_run):
    for number in (1, 2):
        saved = read_image(clean_run.out / f"d_gray_{number}.jpeg")
        assert saved.pixels.ndim == 2
        assert saved.pixels.dtype == np.uint8
        assert saved.dpi == DPI


def test_jpeg_keeps_dpi_and_color_profile(clean_run):
    for number in (1, 2, 3):
        saved = read_image(clean_run.out / f"a_light_{number}.jpg")
        assert saved.format == "JPEG"
        assert saved.dpi == DPI
        assert saved.icc_profile == clean_run.scans["a_light.jpg"].icc
    # A scan without a profile gives outputs without one.
    assert read_image(clean_run.out / "b_dark_1.png").icc_profile is None


def test_white_border_is_kept(clean_run):
    """The crop follows the paper edge, so the white border is in the output."""
    white = np.array(PAPER_WHITE, dtype=np.float32)
    scan = clean_run.scans["e_border.JPG"]
    for number in (1, 2):
        got = levels(read_image(clean_run.out / f"e_border_{number}.JPG").pixels)
        photo = scan.specs[scan.order[number - 1]]
        border = int(round(photo.white_border_inches * DPI))
        # The outermost line is the soft paper edge. The lid is 14 levels
        # darker than the paper, so a line of lid would not pass.
        for side, line in edge_lines(got).items():
            assert mean_difference(line, white) < 6.0, (number, side)
        # The border is there at its full width: white right up to the
        # picture, and the output is as big as the whole print.
        for depth in (2, border - 4):
            for side, line in edge_lines(got, depth=depth).items():
                assert mean_difference(line, white) < 3.0, (number, side, depth)
        assert abs(got.shape[1] - 900) <= SIZE_TOLERANCE_PX
        assert abs(got.shape[0] - 600) <= SIZE_TOLERANCE_PX


def test_report_has_one_line_per_scan(clean_run):
    lines = clean_run.stdout.splitlines()
    assert [line.split(":")[0] for line in lines] == sorted(clean_run.scans)
    for line in lines:
        scan = clean_run.scans[line.split(":")[0]]
        assert "DOUBTFUL" not in line
        assert "warning" not in line
        count = len(scan.specs)
        assert f": {count} photos;" in line
        found = PHOTO_REPORT.findall(line)
        assert [int(f[0]) for f in found] == list(range(1, count + 1))
        for (_, width, height, tilt), index in zip(found, scan.order):
            box = scan.truth[index]
            assert abs(float(width) - box.width / DPI) <= 0.03
            assert abs(float(height) - box.height / DPI) <= 0.03
            assert abs(float(tilt) - box.angle) <= ANGLE_TOLERANCE


def test_previews_show_green_rectangles(clean_run):
    for path in sorted((clean_run.out / "preview").iterdir()):
        green, red = preview_colors(path)
        assert green > 500, path.name
        assert red == 0, path.name


def test_originals_are_not_changed(clean_run):
    assert snapshot(clean_run.folder) == clean_run.before


# ---------------------------------------------------------------------------
# Doubtful scans
# ---------------------------------------------------------------------------


def one_clean_scan(path: Path, seed: int = 20) -> FakeScan:
    return save_scan(path, [
        spec((4.2, 3.0), (6, 4), 3.0, seed=seed),
        spec((4.3, 8.4), (6, 4), -4.0, seed=seed + 1),
    ], seed=seed)


def touching_scan(path: Path) -> FakeScan:
    # The second print's top-left corner rests on the first print's bottom edge.
    return save_scan(path, [
        spec((3.4, 3.0), (6, 4), 3.0, seed=30),
        spec((4.9, 7.2), (6, 4), -4.0, seed=31),
    ], seed=5)


def test_folder_with_touching_photos_exits_1(tmp_path):
    folder = tmp_path / "scans"
    clean = one_clean_scan(folder / "fine.jpg")
    touching = touching_scan(folder / "touch.jpg")
    gap = touching.truth[1].corners()[:, 1].min() - touching.truth[0].corners()[:, 1].max()
    assert gap < 0, "the fake prints must touch"

    code, stdout, stderr = run(folder)
    assert code == 1
    assert stderr == ""
    out = folder / "out"  # the default output folder
    # The best guess is still saved: one joined region for the touching scan.
    assert file_names(out) == ["fine_1.jpg", "fine_2.jpg", "touch_1.jpg"]
    assert file_names(out / "preview") == ["fine.jpg", "touch.jpg"]
    fine_line, touch_line = stdout.splitlines()
    assert fine_line.startswith("fine.jpg: 2 photos;")
    assert touch_line.startswith("touch.jpg: DOUBTFUL (")
    assert "1 photo;" in touch_line
    # The clean scan in the same folder is still cut correctly.
    check_output(clean, out, 1)
    check_output(clean, out, 2)
    assert preview_colors(out / "preview" / "fine.jpg")[1] == 0
    green, red = preview_colors(out / "preview" / "touch.jpg")
    assert red > 500 and green == 0


def test_photo_cut_off_by_the_border_exits_1(tmp_path):
    folder = tmp_path / "scans"
    scan = save_scan(folder / "cut.png", [
        spec((4.25, 1.3), (6, 4), 2.0, seed=40),   # the top 0.7 inch is off the glass
        spec((4.2, 6.5), (6, 4), -3.0, seed=41),
    ], fmt="PNG", seed=6)
    code, stdout, _ = run(folder, "-o", tmp_path / "out")
    assert code == 1
    assert file_names(tmp_path / "out") == ["cut_1.png", "cut_2.png"]
    assert stdout.startswith("cut.png: DOUBTFUL (photo 1: photo touches the border")
    # The photo that lies fully on the glass is still cut correctly.
    check_output(scan, tmp_path / "out", 2)
    # The cut photo is saved as far as it is visible: full width, less height.
    cut = read_image(tmp_path / "out" / "cut_1.png").pixels
    assert abs(cut.shape[1] - 900) <= SIZE_TOLERANCE_PX
    assert 450 < cut.shape[0] < 560
    # It is 6 x 3.4 inches now, so the report also gives the size warning.
    assert "[warning: size is not close to 4x6 or 5x7] [doubtful: photo touches" in stdout

    # The photo is tilted by 2 degrees, so a thin wedge of the straightened
    # rectangle lies above the scan. Nothing was scanned there. It must be
    # plain white, not picture content made up by smearing the top row.
    white = (cut == 255).all(axis=2)
    wedge_area = 0.5 * 900 * 900 * math.tan(math.radians(2.0))   # about 14000 pixels
    assert 0.6 * wedge_area < white.sum() < 1.4 * wedge_area
    assert not white[40:].any()            # the wedge is at most 32 rows deep
    assert white[0].mean() > 0.9           # and it is the top of the output
    # A clockwise tilt puts the photo's top-left corner highest, so the deep
    # end of the wedge is at the left.
    assert white[:20, :200].mean() > 0.9 and white[:20, -50:].mean() < 0.15
    # A whole photo holds next to no pure white, so the count above means
    # something.
    whole = read_image(tmp_path / "out" / "cut_2.png").pixels
    assert (whole == 255).all(axis=2).mean() < 0.001


def test_scan_with_no_photo_exits_1(tmp_path):
    folder = tmp_path / "scans"
    save_scan(folder / "empty.jpg", [], seed=7)
    code, stdout, _ = run(folder)
    assert code == 1
    assert stdout.startswith("empty.jpg: DOUBTFUL (no photo found): 0 photos")
    assert file_names(folder / "out") == []
    assert file_names(folder / "out" / "preview") == ["empty.jpg"]


# ---------------------------------------------------------------------------
# One side of a photo follows a false straight line
# ---------------------------------------------------------------------------


def save_pixels(path: Path, pixels: np.ndarray, specs, truth, background="light") -> FakeScan:
    """Save a scan that was changed after make_scan built it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_image(path, pixels, ScanImage(pixels=pixels, dpi=DPI, icc_profile=None, format="PNG"))
    return FakeScan(path, list(specs), truth, background, DPI, None, np.uint8, False)


def test_shadow_wedge_under_a_photo_does_not_turn_it(tmp_path):
    """A shadow under one long side that grows from nothing to 11 pixels.

    Its outer rim is a straight line, 0.7 degrees off the photo. The tilt
    must come from the other three sides, and the bottom side must be the
    paper edge.
    """
    specs = [spec((4.2, 3.0), (6, 4), 1.5, seed=50), spec((4.3, 8.4), (6, 4), -4.0, seed=51)]
    pixels, truth = make_scan(specs, dpi=DPI, seed=8)
    pixels = add_side_shadow(pixels, truth[0], "bottom", (0.0, 11.0))
    scan = save_pixels(tmp_path / "scans" / "wedge.png", pixels, specs, truth)
    code, stdout, stderr = run(scan.path, "-o", tmp_path / "out")
    assert (code, stderr) == (0, "")
    assert stdout.strip() == ("wedge.png: 2 photos; 1: 6.00 x 4.00 in, tilt +1.5 deg; "
                              "2: 6.00 x 4.00 in, tilt -4.0 deg")
    # The size is the print alone, and no strip of shadow is left on a side.
    check_output(scan, tmp_path / "out", 1)
    check_output(scan, tmp_path / "out", 2)


def test_band_tilted_against_a_photo_is_reported_by_side(tmp_path):
    """A lid-colored band along the top edge, with a boundary 1 degree off.

    That boundary is all the top side can find. The program must not turn
    the photo toward it, must keep the band, and must name the side.
    """
    specs = [spec((4.2, 3.0), (6, 4), 1.5, seed=50), spec((4.3, 8.4), (6, 4), -4.0, seed=51)]
    band = specs[0].picture
    height, width = band.shape[:2]
    depth = (np.arange(width) + 0.5) * math.tan(math.radians(1.0))
    band[(np.arange(height) + 0.5)[:, None] < depth[None, :]] = (236, 235, 233)
    pixels, truth = make_scan(specs, dpi=DPI, seed=8, shadow=False)
    scan = save_pixels(tmp_path / "scans" / "band.png", pixels, specs, truth)
    code, stdout, stderr = run(scan.path, "-o", tmp_path / "out")
    assert (code, stderr) == (1, "")
    reason = "the top edge is not parallel to the other edges and was not used"
    assert stdout.startswith(f"band.png: DOUBTFUL (photo 1: {reason}, ")
    assert re.search(r"; 1: 6\.00 x 4\.0[0-2] in, tilt \+1\.5 deg \[doubtful: ", stdout)
    assert "; 2: 6.00 x 4.00 in, tilt -4.0 deg" in stdout
    check_output(scan, tmp_path / "out", 2)

    saved = read_image(tmp_path / "out" / "band_1.png").pixels
    out_h, out_w = saved.shape[:2]
    assert abs(out_w - 900) <= SIZE_TOLERANCE_PX
    # The top side keeps its rough place: the whole print, a few pixels more.
    assert 600 <= out_h <= 600 + 2 * SIZE_TOLERANCE_PX
    # The picture below the band is straight. With the photo turned toward
    # the band (0.35 degrees) the long sides would be off by 5 pixels.
    got = levels(saved)[out_h - 560:]
    want = expected_crop(band, out_w, 600, False)[40:]
    assert mean_difference(got, want) <= CONTENT_LIMIT
    for side, line in edge_lines(got, depth=2).items():
        if side != "top":
            assert mean_difference(line, edge_lines(want, depth=2)[side]) <= EDGE_LINE_LIMIT, side


# ---------------------------------------------------------------------------
# Unreadable files
# ---------------------------------------------------------------------------


def test_unreadable_file_exits_2_and_other_scans_are_processed(tmp_path):
    folder = tmp_path / "scans"
    clean = one_clean_scan(folder / "fine.jpg")
    (folder / "broken.jpg").write_bytes(b"this is not an image" * 50)
    code, stdout, stderr = run(folder)
    assert code == 2
    assert "broken.jpg" in stderr
    assert stdout.startswith("fine.jpg: 2 photos;")
    assert file_names(folder / "out") == ["fine_1.jpg", "fine_2.jpg"]
    check_output(clean, folder / "out", 1)
    check_output(clean, folder / "out", 2)


def test_unreadable_file_beats_doubtful_scan(tmp_path):
    folder = tmp_path / "scans"
    touching_scan(folder / "touch.jpg")
    (folder / "cut_short.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)
    code, stdout, stderr = run(folder)
    assert code == 2
    assert "cut_short.png" in stderr
    assert "touch.jpg: DOUBTFUL" in stdout


def test_tiled_tiff_that_lost_its_end_exits_2(tmp_path):
    """A cut-off TIFF stored in tiles must not be split as if it were whole."""
    folder = tmp_path / "scans"
    clean = one_clean_scan(folder / "fine.jpg")
    pixels = read_image(clean.path).pixels
    whole = folder / "tiled.tif"
    tifffile.imwrite(whole, pixels, photometric="rgb", tile=(256, 256), byteorder=">",
                     resolution=(DPI, DPI), resolutionunit="INCH")
    data = whole.read_bytes()
    (folder / "tiled_cut.tif").write_bytes(data[: int(len(data) * 0.9)])

    code, stdout, stderr = run(folder)
    assert code == 2
    # One message for the damaged file, and nothing from the TIFF library.
    assert stderr.count("\n") == 1
    assert "tiled_cut.tif" in stderr and "cut off" in stderr
    lines = stdout.splitlines()
    assert [line.split(":")[0] for line in lines] == ["fine.jpg", "tiled.tif"]
    # The whole tiled file is processed like any other scan.
    assert lines[1].startswith("tiled.tif: 2 photos;")
    assert file_names(folder / "out") == [
        "fine_1.jpg", "fine_2.jpg", "tiled_1.tif", "tiled_2.tif"]
    assert file_names(folder / "out" / "preview") == ["fine.jpg", "tiled.jpg"]


# ---------------------------------------------------------------------------
# Resolution: files that record none, and --dpi
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def no_dpi_scan(tmp_path_factory) -> FakeScan:
    folder = tmp_path_factory.mktemp("nodpi")
    return save_scan(folder / "plain.png", [
        spec((4.2, 3.0), (6, 4), 3.0, seed=50),
        spec((4.3, 8.4), (7, 5), -4.0, seed=51),
    ], fmt="PNG", dpi=None, seed=8)


def test_no_resolution_skips_the_size_check(no_dpi_scan, tmp_path):
    assert read_image(no_dpi_scan.path).dpi is None
    code, stdout, _ = run(no_dpi_scan.path, "-o", tmp_path)
    assert code == 0
    assert "size check skipped" in stdout
    assert " px, tilt" in stdout and " in, tilt" not in stdout
    for number in (1, 2):
        check_output(no_dpi_scan, tmp_path, number, dpi_recorded=None)


def test_touching_photos_without_a_resolution_exit_1(tmp_path):
    """Two 4x6 prints side by side make a clean 8 x 6 inch rectangle. With no
    resolution there are no inches to measure it in, but it must not be
    saved as one photo with exit code 0."""
    scan = save_scan(tmp_path / "pair.png", [
        spec((2.25, 3.3), (4, 6), 0.0, seed=60),
        spec((6.25, 3.3), (4, 6), 0.0, seed=61),
    ], fmt="PNG", dpi=None, seed=9)
    code, stdout, _ = run(scan.path)
    assert code == 1
    assert stdout.startswith("pair.png: DOUBTFUL (photo 1: region covers a large part of the scan")
    assert "use --dpi" in stdout and "1 photo;" in stdout
    assert file_names(tmp_path / "out") == ["pair_1.png"]
    green, red = preview_colors(tmp_path / "out" / "preview" / "pair.jpg")
    assert red > 500 and green == 0
    # With the resolution given, the usual size rule reports it.
    code, stdout, _ = run(scan.path, "--dpi", DPI)
    assert code == 1
    assert "region is far bigger than 5x7" in stdout


def test_dpi_option_fills_in_the_resolution(no_dpi_scan, tmp_path):
    code, stdout, _ = run(no_dpi_scan.path, "-o", tmp_path, "--dpi", DPI)
    assert code == 0
    assert "size check skipped" not in stdout
    assert "warning" not in stdout
    assert [f[1:3] for f in PHOTO_REPORT.findall(stdout)] == [("6.00", "4.00"), ("7.00", "5.00")]
    for number in (1, 2):
        check_output(no_dpi_scan, tmp_path, number, dpi_recorded=DPI)


def test_dpi_option_does_not_replace_a_recorded_resolution(tmp_path):
    scan = one_clean_scan(tmp_path / "scan.jpg")
    code, stdout, _ = run(scan.path, "--dpi", 600)
    assert code == 0
    assert "6.00 x 4.00 in" in stdout
    check_output(scan, tmp_path / "out", 1)
    check_output(scan, tmp_path / "out", 2)


def test_two_different_resolutions_are_kept_in_the_outputs(tmp_path):
    """A scan that records 150 across and 300 down gives outputs that record
    the same two values."""
    clean = one_clean_scan(tmp_path / "work" / "fine.jpg")
    scan_path = tmp_path / "scans" / "uneven.jpg"
    scan_path.parent.mkdir()
    Image.open(clean.path).save(scan_path, quality=95, dpi=(DPI, 2 * DPI))
    code, stdout, _ = run(scan_path)
    assert code == cli.EXIT_DOUBTFUL
    assert "the long side is at least twice the short side" in stdout
    assert "6.00 x 2.00 in" in stdout or "6.00 x 2.01 in" in stdout
    assert f"the pixels are not square, {DPI} dpi across and {2 * DPI} dpi down" in stdout
    for number in (1, 2):
        with Image.open(tmp_path / "scans" / "out" / f"uneven_{number}.jpg") as saved:
            assert saved.info["dpi"] == (DPI, 2 * DPI)


# ---------------------------------------------------------------------------
# A scan whose extension does not match what the file holds
# ---------------------------------------------------------------------------


def test_jpeg_data_in_a_file_named_png(tmp_path):
    folder = tmp_path / "scans"
    clean = one_clean_scan(folder / "fine.jpg")
    shutil.copy(clean.path, folder / "really_jpeg.png")
    before = snapshot(folder)
    code, stdout, stderr = run(folder)
    assert code == 0 and stderr == ""
    out = folder / "out"
    # The photos are JPEG data, so they get the .jpg extension.
    assert file_names(out) == ["fine_1.jpg", "fine_2.jpg",
                               "really_jpeg_1.jpg", "really_jpeg_2.jpg"]
    for name in file_names(out):
        with Image.open(out / name) as saved:
            assert saved.format == "JPEG"
    # Same scan content, so the same photos as from the well-named file.
    for number in (1, 2):
        assert (out / f"really_jpeg_{number}.jpg").read_bytes() == \
            (out / f"fine_{number}.jpg").read_bytes()
    fine_line, odd_line = stdout.splitlines()
    assert "the file holds" not in fine_line
    assert odd_line.startswith("really_jpeg.png: 2 photos;")
    assert odd_line.endswith("the file holds JPEG data, so the photos are saved as .jpg")
    assert snapshot(folder) == {**before, **{f"out/{k}": v for k, v in snapshot(out).items()}}


# ---------------------------------------------------------------------------
# One file, a second run, and the installed command
# ---------------------------------------------------------------------------


def test_single_file_and_second_run_overwrites(tmp_path):
    scan = one_clean_scan(tmp_path / "scan01.jpg")
    before = snapshot(tmp_path)
    assert run(scan.path)[0] == 0
    out = tmp_path / "out"
    assert file_names(out) == ["scan01_1.jpg", "scan01_2.jpg"]
    assert file_names(out / "preview") == ["scan01.jpg"]
    first = snapshot(out)
    # A second run on the folder does not pick up the out/ folder as scans
    # and writes the same files again.
    assert run(tmp_path)[0] == 0
    assert snapshot(out) == first
    assert {k: v for k, v in snapshot(tmp_path).items() if not k.startswith("out")} == before


def test_command_runs_as_a_separate_process(tmp_path):
    scan = one_clean_scan(tmp_path / "scan01.jpg")
    done = subprocess.run([sys.executable, "-m", "photosplit.cli", str(scan.path)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("scan01.jpg: 2 photos;")
    check_output(scan, tmp_path / "out", 1)
    check_output(scan, tmp_path / "out", 2)

    usage = subprocess.run([sys.executable, "-m", "photosplit.cli", "--help"],
                           capture_output=True, text=True, timeout=120)
    assert usage.returncode == 0
    assert "INPUT" in usage.stdout and "--dpi" in usage.stdout and "-o DIR" in usage.stdout

    missing = subprocess.run([sys.executable, "-m", "photosplit.cli", str(tmp_path / "nope.jpg")],
                             capture_output=True, text=True, timeout=120)
    assert missing.returncode == 2
