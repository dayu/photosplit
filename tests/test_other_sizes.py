"""Tests for prints that are not 4x6 or 5x7, and for lid-colored picture edges.

Every scan here is built with tests/synth.py. No network and no samples
folder are needed.

What is checked for each scan: every print is found, the tilt is within 0.5
degrees, the corners are within a few pixels of the true print, the warnings
are the expected ones, and the scan is not reported as doubtful unless the
test says a doubt is allowed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from photosplit import cli, detect
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image, write_image
from photosplit.model import PhotoBox, ScanImage
from synth import (PhotoSpec, make_scan, output_order, paper_white, smallest_gap_inches,
                   to_gray, to_uint16)

DPI = 150
ANGLE_TOLERANCE = 0.5   # degrees, from the design
EDGE_TOLERANCE = 2.0    # pixels at 150 dpi, a third of a millimeter
# A side that the picture hides is placed by the print size or by a faint
# line on the lid. It may be half a millimeter off.
HIDDEN_SIDE_TOLERANCE = 3.0
GLASS = (8.5, 11.7)     # inches, a letter or A4 size flatbed
CM = 1.0 / 2.54         # inches in one centimeter
MIN_GAP_MM = 4.0        # the design asks for about 3 mm between prints

# Print sizes in inches as (width, height) on the glass, with the tilt used
# in the size tests. Some lie on their long side and some stand up.
SIZES = {
    "3.5x5": ((5.0, 3.5), 3.0),
    "3.5x3.5": ((3.5, 3.5), -7.0),
    "2.5x3.5_wallet": ((2.5, 3.5), 5.0),
    "3x4": ((4.0, 3.0), -4.0),
    "4x5": ((4.0, 5.0), 9.0),
    "5x5": ((5.0, 5.0), -10.0),
    "8x10": ((8.0, 10.0), 0.8),
    "9x13cm": ((13 * CM, 9 * CM), 6.0),
    "10x15cm": ((10 * CM, 15 * CM), -2.5),
    "13x18cm": ((18 * CM, 13 * CM), 8.0),
}

# How the scan array is handed to the program.
#   name: (black-and-white tone of the print, grayscale array, 16-bit array)
ARRAY_KINDS = {
    "gray_uint8": ("gray", True, False),
    "color_uint8": ("warm", False, False),
    "gray_uint16": ("gray", True, True),
    "color_uint16": ("warm", False, True),
}

# Shadow line strengths on a light lid. 1.0 is what synth draws by default.
SHADOWS = {"normal": 1.0, "half": 0.5, "very_faint": 0.15, "absent": 0.0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def corner_error(found: PhotoBox, truth: PhotoBox) -> float:
    """Largest distance between matching corners of two boxes."""
    return float(np.linalg.norm(found.corners() - truth.corners(), axis=1).max())


def close_to_4x6_or_5x7(size_inches) -> bool:
    """The size rule of the design: both sides within 8% of 4x6 or of 5x7."""
    short, long = sorted(size_inches)
    return any(abs(short - print_short) <= 0.08 * print_short
               and abs(long - print_long) <= 0.08 * print_long
               for print_short, print_long in ((4.0, 6.0), (5.0, 7.0)))


def expected_warnings(spec: PhotoSpec, dpi_known: bool = True) -> list[str]:
    warnings = []
    if abs(spec.angle) > 20.0:
        warnings.append(detect.WARN_TILT)
    if not dpi_known:
        warnings.append(detect.WARN_SIZE_SKIPPED)
    elif not close_to_4x6_or_5x7(spec.size_inches):
        warnings.append(detect.WARN_SIZE)
    return warnings


def canvas_for(spec_size, angle: float, margin: float = 0.8) -> tuple[float, float]:
    """A piece of glass just big enough for one tilted print plus a margin."""
    a = math.radians(abs(angle))
    w, h = spec_size
    return (w * math.cos(a) + h * math.sin(a) + 2 * margin,
            w * math.sin(a) + h * math.cos(a) + 2 * margin)


def describe(result) -> str:
    """The result as text, for the message of a failed check."""
    lines = [f"scan doubts: {result.doubts}"]
    for number, p in enumerate(result.photos, start=1):
        lines.append(f"photo {number}: center=({p.center[0]:.1f}, {p.center[1]:.1f}) "
                     f"size={p.width:.1f}x{p.height:.1f} angle={p.angle:.2f} "
                     f"warnings={p.warnings} doubts={p.doubts}")
    return "\n".join(lines)


# The warnings about tilt and size. A test names exactly which of these it
# expects.
SIZE_AND_TILT_WARNINGS = (detect.WARN_TILT, detect.WARN_SIZE, detect.WARN_RATIO,
                          detect.WARN_SIZE_SKIPPED)


def check_scan(result, specs, boxes, *, dpi_known: bool = True, doubt_allowed: bool = False,
               other_notes_allowed: bool = False,
               edge_tolerance: float = EDGE_TOLERANCE) -> None:
    """Every print is found at the right place with the right warnings.

    other_notes_allowed: the program may add a warning of another kind, for
        example a note that a side was placed by the print size. The tilt
        and size warnings must still be exactly the expected ones.
    """
    text = describe(result)
    assert len(result.photos) == len(boxes), text
    for found, index in zip(result.photos, output_order(boxes)):
        truth = boxes[index]
        angle_error = abs(found.angle - truth.angle)
        assert angle_error <= ANGLE_TOLERANCE, f"angle off by {angle_error:.2f} degrees\n{text}"
        error = corner_error(found, truth)
        assert error <= edge_tolerance, (
            f"corner off by {error:.1f} px, found {found.width:.1f}x{found.height:.1f}, "
            f"true {truth.width:.1f}x{truth.height:.1f}\n{text}")
        warnings = found.warnings
        if other_notes_allowed:
            warnings = [w for w in warnings if w in SIZE_AND_TILT_WARNINGS]
        assert warnings == expected_warnings(specs[index], dpi_known), text
    if not doubt_allowed:
        assert not result.doubtful, text


def glass_scan(specs, **options):
    """Build a scan of the whole glass, after checking that the layout is fair."""
    gap_mm = smallest_gap_inches(specs, GLASS) * 25.4
    assert gap_mm >= MIN_GAP_MM, f"test layout is wrong: smallest gap is {gap_mm:.1f} mm"
    return make_scan(specs, canvas_inches=GLASS, dpi=options.pop("dpi", DPI), **options)


def as_array(pixels: np.ndarray, kind: str) -> np.ndarray:
    _, gray, sixteen = ARRAY_KINDS[kind]
    if gray:
        pixels = to_gray(pixels)
    if sixteen:
        pixels = to_uint16(pixels)
    return pixels


def border_for(size_inches, wanted: bool) -> float:
    """Old prints have a wide white border. Small prints get a narrower one."""
    if not wanted:
        return 0.0
    return 0.25 if min(size_inches) >= 3.5 else 0.15


# ---------------------------------------------------------------------------
# The helper rule itself
# ---------------------------------------------------------------------------


def test_which_sizes_get_a_size_warning():
    expect_warning = {name: not close_to_4x6_or_5x7(size) for name, (size, _) in SIZES.items()}
    # 10x15 cm is the metric 4x6 and 13x18 cm is the metric 5x7.
    assert expect_warning == {
        "3.5x5": True, "3.5x3.5": True, "2.5x3.5_wallet": True, "3x4": True, "4x5": True,
        "5x5": True, "8x10": True, "9x13cm": True, "10x15cm": False, "13x18cm": False,
    }


# ---------------------------------------------------------------------------
# Black-and-white prints, one size at a time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(ARRAY_KINDS))
@pytest.mark.parametrize("border", [False, True], ids=["no_border", "white_border"])
@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("size_name", list(SIZES))
def test_black_and_white_print_of_one_size(size_name, background, border, kind):
    size, angle = SIZES[size_name]
    tone = ARRAY_KINDS[kind][0]
    # An 8x10 print fills the glass. The other sizes get a small piece of it.
    canvas = GLASS if size_name == "8x10" else canvas_for(size, angle)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle,
                     white_border_inches=border_for(size, border), bw=tone)
    pixels, boxes = make_scan([spec], canvas_inches=canvas, dpi=DPI, background=background,
                              seed=list(SIZES).index(size_name) + 1)
    result = detect_photos(as_array(pixels, kind), DPI)
    assert result.background_is_dark == (background == "dark")
    check_scan(result, [spec], boxes)


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("angle", [-19.0, -14.0, 12.0, 17.0, 19.5])
@pytest.mark.parametrize("size_name", ["3.5x5", "4x5", "2.5x3.5_wallet", "9x13cm"])
def test_black_and_white_print_with_a_large_tilt(size_name, angle, background):
    size, _ = SIZES[size_name]
    canvas = canvas_for(size, angle)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle,
                     white_border_inches=0.15, bw="gray")
    pixels, boxes = make_scan([spec], canvas_inches=canvas, dpi=DPI, background=background, seed=7)
    check_scan(detect_photos(to_gray(pixels), DPI), [spec], boxes)


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("size_name", ["3.5x5", "5x5", "8x10"])
def test_odd_size_without_resolution_is_not_doubtful(size_name, background):
    """With no resolution the size check is skipped. A clean print stays clean."""
    size, angle = SIZES[size_name]
    # The whole glass, because without a resolution the program measures a
    # print against the scan area.
    spec = PhotoSpec((GLASS[0] / 2, GLASS[1] / 2), size, angle, bw="warm")
    pixels, boxes = glass_scan([spec], background=background, seed=3)
    result = detect_photos(pixels, None)
    assert result.size_check_skipped
    check_scan(result, [spec], boxes, dpi_known=False)


@pytest.mark.parametrize("background", ["light", "dark"])
def test_one_8x10_print_at_300_dpi(background):
    spec = PhotoSpec((4.25, 5.6), (8.0, 10.0), -1.0, white_border_inches=0.25, bw="gray")
    pixels, boxes = glass_scan([spec], dpi=300, background=background, seed=4)
    result = detect_photos(to_gray(pixels), 300)
    check_scan(result, [spec], boxes, edge_tolerance=2 * EDGE_TOLERANCE)


@pytest.mark.parametrize("kind", list(ARRAY_KINDS))
@pytest.mark.parametrize("dpi", [300, 600])
def test_wallet_print_at_300_and_600_dpi(dpi, kind):
    """The same small print at the higher scan resolutions."""
    size, angle = SIZES["2.5x3.5_wallet"]
    canvas = canvas_for(size, angle, margin=0.6)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle,
                     white_border_inches=0.15, bw=ARRAY_KINDS[kind][0])
    pixels, boxes = make_scan([spec], canvas_inches=canvas, dpi=dpi, seed=2)
    result = detect_photos(as_array(pixels, kind), dpi)
    check_scan(result, [spec], boxes, edge_tolerance=EDGE_TOLERANCE * dpi / DPI)


# ---------------------------------------------------------------------------
# Several sizes on one scan
# ---------------------------------------------------------------------------


def mixed_sizes(tone: str, border: float) -> list[PhotoSpec]:
    """A 5x5, a wallet, a 4x5 and a 3x4 print on one glass."""
    return [
        PhotoSpec((2.85, 2.85), (5.0, 5.0), 2.0, border, bw=tone),
        PhotoSpec((7.0, 2.15), (2.5, 3.5), -3.0, border * 0.6, bw=tone),
        PhotoSpec((2.4, 8.4), (4.0, 5.0), -3.0, border, bw=tone),
        PhotoSpec((6.5, 8.1), (3.0, 4.0), 8.0, border * 0.6, bw=tone),
    ]


@pytest.mark.parametrize("kind", ["gray_uint8", "color_uint8"])
@pytest.mark.parametrize("border", [0.0, 0.25], ids=["no_border", "white_border"])
@pytest.mark.parametrize("background", ["light", "dark"])
def test_several_sizes_mixed_on_one_scan(background, border, kind):
    specs = mixed_sizes(ARRAY_KINDS[kind][0], border)
    pixels, boxes = glass_scan(specs, background=background, seed=5)
    check_scan(detect_photos(as_array(pixels, kind), DPI), specs, boxes)


METRIC_LAYOUTS = {
    # Three metric prints do not fit on one glass together.
    "13x18_and_10x15": [
        PhotoSpec((4.25, 3.0), (18 * CM, 13 * CM), 1.5, 0.2, bw="gray"),
        PhotoSpec((4.2, 8.4), (15 * CM, 10 * CM), -3.0, 0.0, bw="gray"),
    ],
    "two_9x13_and_10x15": [
        PhotoSpec((2.2, 3.0), (9 * CM, 13 * CM), 4.0, 0.0, bw="gray"),
        PhotoSpec((6.3, 3.3), (9 * CM, 13 * CM), -2.0, 0.2, bw="gray"),
        PhotoSpec((4.2, 8.8), (15 * CM, 10 * CM), 6.0, 0.2, bw="gray"),
    ],
}


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("layout", list(METRIC_LAYOUTS))
def test_metric_sizes_mixed_on_one_scan(layout, background):
    specs = METRIC_LAYOUTS[layout]
    pixels, boxes = glass_scan(specs, background=background, seed=6)
    check_scan(detect_photos(to_gray(pixels), DPI), specs, boxes)


# ---------------------------------------------------------------------------
# Many small prints
# ---------------------------------------------------------------------------


def six_wallets(tone: str | None, border: float) -> list[PhotoSpec]:
    """Six 2.5x3.5 inch wallet prints in three rows of two.

    The middle row stands up, the other rows lie on their long side.
    """
    angles = [5.0, -6.0, 8.0, -9.0, -3.0, 2.0]
    centers = [(2.3, 1.95), (6.2, 2.0), (2.35, 5.8), (6.15, 5.85), (2.3, 9.65), (6.2, 9.6)]
    sizes = [(3.5, 2.5), (3.5, 2.5), (2.5, 3.5), (2.5, 3.5), (3.5, 2.5), (3.5, 2.5)]
    return [PhotoSpec(c, s, a, border, bw=tone) for c, s, a in zip(centers, sizes, angles)]


@pytest.mark.parametrize("kind", ["gray_uint8", "color_uint8", "gray_uint16"])
@pytest.mark.parametrize("border", [0.0, 0.15], ids=["no_border", "white_border"])
@pytest.mark.parametrize("background", ["light", "dark"])
def test_six_wallet_prints(background, border, kind):
    specs = six_wallets(ARRAY_KINDS[kind][0], border)
    pixels, boxes = glass_scan(specs, background=background, seed=8)
    check_scan(detect_photos(as_array(pixels, kind), DPI), specs, boxes)


@pytest.mark.parametrize("background", ["light", "dark"])
def test_five_small_color_prints(background):
    specs = [
        PhotoSpec((2.2, 2.2), (3.5, 3.5), 4.0),
        PhotoSpec((6.4, 2.4), (3.0, 4.0), -5.0, 0.15),
        PhotoSpec((2.1, 6.5), (3.0, 4.0), 7.0),
        PhotoSpec((6.25, 6.75), (3.5, 3.5), -3.0, 0.15),
        PhotoSpec((4.3, 10.2), (3.5, 2.5), 2.0),
    ]
    pixels, boxes = glass_scan(specs, background=background, seed=9)
    check_scan(detect_photos(pixels, DPI), specs, boxes)


# ---------------------------------------------------------------------------
# One large print
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("picture", ["scene", "sky"])
@pytest.mark.parametrize("background", ["light", "dark"])
def test_one_large_color_print(background, picture):
    """A single 8x10 color print. It is clean, so no doubt is expected."""
    spec = PhotoSpec((4.25, 5.85), (8.0, 10.0), 1.0, picture=picture)
    pixels, boxes = glass_scan([spec], background=background, seed=10)
    check_scan(detect_photos(pixels, DPI), [spec], boxes)


# ---------------------------------------------------------------------------
# Color prints whose picture is the color of the background along one side
# ---------------------------------------------------------------------------

# The print sizes whose ratio the program knows.
KNOWN_SIZES = {"4x6": (6.0, 4.0), "5x7": (7.0, 5.0), "4x6_upright": (4.0, 6.0),
               "5x7_upright": (5.0, 7.0)}


def lid_edge_scan(size_name: str, side: str, background: str, shadow, seed: int):
    size = KNOWN_SIZES[size_name]
    angle = 3.0 if side in ("top", "left") else -4.0
    canvas = canvas_for(size, angle)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle, lid_edge=side,
                     lid_edge_inches=0.6)
    pixels, boxes = make_scan([spec], canvas_inches=canvas, dpi=DPI, background=background,
                              seed=seed, shadow=shadow)
    return pixels, spec, boxes


def test_lid_edge_picture_is_lid_colored_along_the_whole_side():
    """The fake print really has nothing but lid color along its top side."""
    spec = PhotoSpec((4.0, 3.0), (6.0, 4.0), 0.0, lid_edge="top", lid_edge_inches=0.6)
    pixels, boxes = make_scan([spec], canvas_inches=(8.0, 6.0), dpi=DPI, shadow=False, seed=1)
    top = int(round(boxes[0].center[1] - boxes[0].height / 2))
    left = int(round(boxes[0].center[0] - boxes[0].width / 2))
    inside = pixels[top + 2:top + 50, left + 2:left + 898].astype(np.float32)
    outside = pixels[top - 50:top - 2, left + 2:left + 898].astype(np.float32)
    # 0.6 inch is 90 px. The first 54 px from the side are pure lid color.
    assert abs(float(inside.mean()) - float(outside.mean())) < 3.0
    # Further in the real picture shows.
    middle = pixels[top + 200:top + 400, left + 2:left + 898].astype(np.float32)
    assert abs(float(middle.mean()) - float(outside.mean())) > 30.0


@pytest.mark.parametrize("shadow_name", list(SHADOWS))
@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
@pytest.mark.parametrize("size_name", list(KNOWN_SIZES))
def test_lid_colored_side_on_a_light_lid(size_name, side, shadow_name):
    """A sky, snow or white wall that is exactly the lid color along one side.

    The truth is the whole print. The other three sides are plain to see, and
    they give the print size, so the fourth side follows from the 4x6 or 5x7
    ratio even when no shadow line marks it. Only with no shadow line at all
    may the program add a doubt, because nothing in the scan shows that side.
    The program may add a note that it placed a side by the print size.
    """
    pixels, spec, boxes = lid_edge_scan(size_name, side, "light", SHADOWS[shadow_name], seed=11)
    result = detect_photos(pixels, DPI)
    check_scan(result, [spec], boxes, doubt_allowed=shadow_name == "absent",
               other_notes_allowed=True, edge_tolerance=HIDDEN_SIDE_TOLERANCE)


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
@pytest.mark.parametrize("size_name", list(KNOWN_SIZES))
def test_dark_side_on_a_dark_backing(size_name, side):
    """A night sky that is exactly the color of the dark sheet along one side.

    Nothing in the scan shows that side, so a doubt is allowed. The box must
    still be the whole print.
    """
    pixels, spec, boxes = lid_edge_scan(size_name, side, "dark", True, seed=12)
    result = detect_photos(pixels, DPI)
    assert result.background_is_dark
    check_scan(result, [spec], boxes, doubt_allowed=True, other_notes_allowed=True,
               edge_tolerance=HIDDEN_SIDE_TOLERANCE)


@pytest.mark.parametrize("shadow_name", list(SHADOWS))
def test_two_prints_with_lid_colored_sides_on_one_scan(shadow_name):
    specs = [
        PhotoSpec((4.25, 3.0), (7.0, 5.0), 2.5, lid_edge="top"),
        PhotoSpec((4.2, 8.5), (6.0, 4.0), -3.5, lid_edge="left"),
    ]
    pixels, boxes = glass_scan(specs, seed=13, shadow=SHADOWS[shadow_name])
    result = detect_photos(pixels, DPI)
    check_scan(result, specs, boxes, doubt_allowed=shadow_name == "absent",
               other_notes_allowed=True, edge_tolerance=HIDDEN_SIDE_TOLERANCE)


def test_shadow_strength_can_differ_per_print():
    """One print with a normal shadow line and one with a faint line."""
    specs = [
        PhotoSpec((4.25, 3.0), (7.0, 5.0), 2.5, lid_edge="top", shadow=1.0),
        PhotoSpec((4.2, 8.5), (6.0, 4.0), -3.5, lid_edge="top", shadow=0.15),
    ]
    pixels, boxes = glass_scan(specs, seed=14)
    check_scan(detect_photos(pixels, DPI), specs, boxes, other_notes_allowed=True,
               edge_tolerance=HIDDEN_SIDE_TOLERANCE)


# ---------------------------------------------------------------------------
# Scans that must be reported as doubtful
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("size_name", ["3.5x5", "2.5x3.5_wallet", "9x13cm"])
def test_two_small_prints_that_touch_are_doubtful(size_name, background):
    """Two prints lie against each other, one a little lower than the other."""
    w, h = SIZES[size_name][0]
    specs = [PhotoSpec((3.0, 3.0), (w, h), 0.0, bw="gray"),
             PhotoSpec((3.0 + w, 3.0 + 0.3 * h), (w, h), 0.0, bw="gray")]
    pixels, boxes = make_scan(specs, canvas_inches=(6.0 + 2 * w, 6.0 + 1.3 * h), dpi=DPI,
                              background=background, seed=21)
    result = detect_photos(to_gray(pixels), DPI)
    assert result.doubtful, describe(result)
    assert all(photo.doubts for photo in result.photos), describe(result)


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("size_name", ["3.5x5", "4x5", "5x5"])
def test_small_print_that_runs_off_the_glass_is_doubtful(size_name, background):
    size, _ = SIZES[size_name]
    spec = PhotoSpec((size[0] / 2 - 0.4, 4.0), size, 2.0, white_border_inches=0.15, bw="warm")
    pixels, boxes = make_scan([spec], canvas_inches=(7.0, 8.0), dpi=DPI, background=background,
                              seed=22)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1, describe(result)
    assert detect.DOUBT_TOUCHES_BORDER in result.photos[0].doubts


@pytest.mark.parametrize("shadow", [0.1, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("lid_level", [236, 244, 248, 250])
@pytest.mark.parametrize("size_name", ["3.5x5", "3.5x3.5", "2.5x3.5_wallet", "4x5"])
def test_white_bordered_print_on_a_bright_lid_is_whole_or_doubtful(size_name, lid_level, shadow):
    """The paper is 250. A lid of 248 or 250 looks the same as the border.

    With a shadow line of a tenth of the usual strength or more, a print
    that lost its border must carry a doubt. With no shadow line at all on
    such a lid nothing marks the paper edge, and that case is not asked
    for here.
    """
    size, angle = SIZES[size_name]
    canvas = canvas_for(size, angle)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle, white_border_inches=0.15,
                     bw="gray")
    pixels, boxes = make_scan([spec], canvas_inches=canvas, dpi=DPI, seed=23, shadow=shadow,
                              lid_level=lid_level)
    result = detect_photos(to_gray(pixels), DPI)
    for photo in result.photos:
        whole = corner_error(photo, boxes[0]) <= EDGE_TOLERANCE
        assert whole or photo.doubts, describe(result)
    assert result.photos or result.doubts


# ---------------------------------------------------------------------------
# The saved files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(ARRAY_KINDS))
@pytest.mark.parametrize("background", ["light", "dark"])
def test_saved_crops_of_black_and_white_prints(tmp_path, background, kind):
    """The whole way: a scan file in, one file per print out.

    A grayscale scan gives grayscale files and a 16-bit scan gives 16-bit
    files. Each file is as large as the whole print, white border
    included: nothing is trimmed after the crop.
    """
    tone, gray, sixteen = ARRAY_KINDS[kind]
    border = 0.25
    specs = mixed_sizes(tone, border)
    pixels, boxes = glass_scan(specs, background=background, seed=5)
    pixels = as_array(pixels, kind)
    name = "scan.tif" if sixteen else "scan.png"
    like = ScanImage(pixels=pixels, dpi=DPI, icc_profile=None,
                     format="TIFF" if sixteen else "PNG")
    write_image(tmp_path / name, pixels, like)
    out = tmp_path / "out"
    assert cli.main([str(tmp_path / name), "-o", str(out)]) == 0

    white = np.array(paper_white(tone), np.float32)
    if gray:
        white = np.array([0.299, 0.587, 0.114], np.float32) @ white
    for number, index in enumerate(output_order(boxes), start=1):
        saved = read_image(out / f"scan_{number}{Path(name).suffix}")
        assert saved.pixels.ndim == (2 if gray else 3)
        assert saved.pixels.dtype == pixels.dtype
        assert saved.dpi == DPI
        height, width = saved.pixels.shape[:2]
        assert abs(width - boxes[index].width) <= 2, (number, width, boxes[index].width)
        assert abs(height - boxes[index].height) <= 2, (number, height, boxes[index].height)
        # The white border is in the file on all four sides, from 3 pixels
        # in to 4 pixels before the picture starts.
        levels = saved.pixels.astype(np.float32) / (257.0 if sixteen else 1.0)
        depth = int(round(specs[index].white_border_inches * DPI))
        for side, strip in (("top", levels[3:depth - 4]), ("bottom", levels[-depth + 4:-3]),
                            ("left", levels[:, 3:depth - 4]), ("right", levels[:, -depth + 4:-3])):
            assert float(np.abs(strip - white).mean()) <= 4.0, (number, side)
        # Inside the border the picture starts: not white there.
        middle = levels[height // 2 - 20:height // 2 + 20, width // 2 - 20:width // 2 + 20]
        assert float(np.abs(middle - white).mean()) > 10.0, number
