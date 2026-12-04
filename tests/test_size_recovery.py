"""Tests for the print size rule in photosplit.detect.

A box that has the size of a 4x6 or 5x7 print in one direction and is short
in the other may have lost a part of the picture that looks like the lid.
These tests check three things.

- A print with a lid colored band along a side comes back as the full print
  (within 1 mm), or the photo is doubtful. It never passes as a clean result
  with a part missing.
- A clean print of another size is left alone: not extended, not doubtful.
- One large print (8x10) is not taken for two joined prints.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

import io
import warnings

from PIL import Image

from photosplit import detect
from photosplit.detect import detect_photos
from photosplit.model import PhotoBox
from synth import (PhotoSpec, add_band, add_dust_specks, lid_color, make_background,
                   make_picture, make_scan, scanner_finish)

MM = 25.4
CM = 1.0 / 2.54
LIGHT_LID = (236.0, 235.5, 233.5)   # the light lid of synth.py
DARK_LID = (12.0, 12.0, 13.0)       # the dark background of synth.py
SIDES = ("top", "bottom", "left", "right")
SHADOWS = {"normal": True, "faint": 0.2, "absent": False}
# Print size as it lies on the glass: both sizes, landscape and portrait.
PLACEMENTS = ((6, 4), (4, 6), (7, 5), (5, 7))
TILTS = (0.0, 2.0, -7.0)
FULL_MM = 1.0   # "the full print within about 1 mm"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def band_picture(size, dpi, depths: dict, seed=0, color=LIGHT_LID, noise=1.3) -> np.ndarray:
    """A picture with a flat band in the given color along some sides.

    depths: side name to depth of the band in mm.
    """
    w, h = int(round(size[0] * dpi)), int(round(size[1] * dpi))
    picture = make_picture(w, h, "scene", seed)
    rng = np.random.default_rng(seed + 1000)
    flat = np.array(color, np.float32) + rng.standard_normal((h, w, 1)).astype(np.float32) * noise
    flat = np.clip(flat + 0.5, 0, 255).astype(np.uint8)
    cover = np.zeros((h, w), bool)
    for side, depth_mm in depths.items():
        d = int(round(depth_mm / MM * dpi))
        if side == "top":
            cover[:d] = True
        elif side == "bottom":
            cover[h - d:] = True
        elif side == "left":
            cover[:, :d] = True
        else:
            cover[:, w - d:] = True
    picture[cover] = flat[cover]
    return picture


def fading_picture(size, dpi, side, flat_mm=9.0, fade_mm=6.0, seed=0, color=LIGHT_LID) -> np.ndarray:
    """A picture that turns into the given color toward one side.

    The outer flat_mm are exactly that color. Over the next fade_mm the
    real picture comes in, so there is no straight line where it starts.
    """
    w, h = int(round(size[0] * dpi)), int(round(size[1] * dpi))
    picture = make_picture(w, h, "scene", seed).astype(np.float32)
    px_per_mm = dpi / MM
    if side in ("top", "bottom"):
        depth = (np.arange(h) + 0.5) if side == "top" else (h - np.arange(h) - 0.5)
        depth = depth[:, None]
    else:
        depth = (np.arange(w) + 0.5) if side == "left" else (w - np.arange(w) - 0.5)
        depth = depth[None, :]
    share = np.clip((flat_mm + fade_mm - depth / px_per_mm) / fade_mm, 0.0, 1.0)[:, :, None]
    rng = np.random.default_rng(seed + 2000)
    flat = np.array(color, np.float32) + rng.standard_normal((h, w, 1)).astype(np.float32) * 1.3
    return np.clip(picture + (flat - picture) * share + 0.5, 0, 255).astype(np.uint8)


def gray(picture: np.ndarray) -> np.ndarray:
    """The picture as a black-and-white print would show it."""
    return np.repeat(picture.mean(axis=2, keepdims=True).astype(np.uint8), 3, axis=2)


def one_print_scan(picture, size, angle=2.0, dpi=150, background="light", shadow=True, seed=0,
                   border=0.0, margin=1.4):
    """A scan with one print in the middle. Returns (pixels, true box)."""
    canvas = (size[0] + 2 * margin, size[1] + 2 * margin)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle, border, picture)
    pixels, truth = make_scan([spec], canvas_inches=canvas, dpi=dpi, background=background,
                              shadow=shadow, seed=seed)
    return pixels, truth[0]


def bare_lid_band(pixels, truth: PhotoBox, side, depth_mm, dpi, seed) -> np.ndarray:
    """Replace a band of the print by the bare lid of the same scan.

    The result is what a print looks like whose picture has exactly the
    color and the unevenness of the lid there, with no shadow line: not one
    pixel marks the paper edge. Use it on a scan made with shadow=False.
    """
    lid = make_background(pixels.shape[1], pixels.shape[0], "light", seed)
    lid = np.clip(lid + 0.5, 0, 255).astype(np.uint8)
    a = math.radians(truth.angle)
    c, s = math.cos(a), math.sin(a)
    yy, xx = np.mgrid[0:pixels.shape[0], 0:pixels.shape[1]]
    x, y = xx + 0.5 - truth.center[0], yy + 0.5 - truth.center[1]
    u, v = x * c + y * s, -x * s + y * c
    d = depth_mm / MM * dpi
    hw, hh = truth.width / 2, truth.height / 2
    cover = {"top": v < -hh + d, "bottom": v > hh - d, "left": u < -hw + d, "right": u > hw - d}[side]
    cover &= (np.abs(u) <= hw + 2) & (np.abs(v) <= hh + 2)
    out = pixels.copy()
    out[cover] = lid[cover]
    return out


def side_loss_mm(found: PhotoBox, truth: PhotoBox, dpi) -> dict:
    """Millimeters of the true print outside the found box, per side.

    Positive: that much of the print is cut off. Negative: the box reaches
    that far past the print.
    """
    a = math.radians(found.angle)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-math.sin(a), math.cos(a)])
    rel = truth.corners() - np.array(found.center)
    along_u, along_v = rel @ u, rel @ v
    px = (-along_v.min() - found.height / 2, along_v.max() - found.height / 2,
          -along_u.min() - found.width / 2, along_u.max() - found.width / 2)
    return {side: float(p) / dpi * MM for side, p in zip(SIDES, px)}


def only_photo(pixels, dpi) -> PhotoBox:
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    return result.photos[0]


def is_full(photo: PhotoBox, truth: PhotoBox, dpi) -> bool:
    return max(abs(x) for x in side_loss_mm(photo, truth, dpi).values()) <= FULL_MM


def extended(photo: PhotoBox) -> list[str]:
    return [w for w in photo.warnings if "extended" in w]


# The cases of this file where the print came back short under a doubt on
# 2026-12-02 (41 of 246 checks; the loss is the depth of the lid colored
# band, 2 to 22 mm). Every other case came back whole. "Whole or doubtful"
# alone would also pass if all of them turned doubtful and short, so a case
# that is not listed here must be whole. When a listed case comes back
# whole, take it off the list. A case is named as pytest names it.
SHORT_UNDER_A_DOUBT = {
    "test_backing_colored_band_on_a_dark_background_is_never_lost_without_a_doubt": {
        "size10-right-slanted-3-150", "size12-left-straight-3-150", "size13-left-straight-8-150",
        "size14-left-straight-20-150", "size15-left-wavy-3-150", "size16-left-slanted-3-150",
        "size17-left-gradient-3-150", "size21-bottom-wavy-3-150", "size22-bottom-slanted-3-150",
        "size28-left-straight-8-300", "size29-left-wavy-3-300", "size3-top-wavy-3-150",
        "size4-top-slanted-3-150", "size9-right-wavy-3-150"},
    "test_band_with_patches_on_the_opposite_side_does_not_stop_the_program": {
        "size2-band2-patch2-0.02-False-150-500101081"},
    "test_bands_on_two_neighboring_sides_with_a_shadow_line": {
        "faint-depths1-sides0", "faint-depths1-sides2"},
    "test_bands_on_two_neighboring_sides_without_a_shadow_line": {
        "sides0-depths0", "sides1-depths1", "sides3-depths3", "sides4-depths4"},
    "test_bands_on_two_opposite_sides": {
        "absent-depths0-sides1", "absent-depths1-sides1", "absent-depths2-sides1",
        "faint-depths1-sides0"},
    "test_bands_on_two_opposite_sides_are_not_put_on_one_side": {
        "size0-bands0--4.38-200-85-True-200200981", "size1-bands1--11.64-150-85-False-200200269",
        "size2-bands2--3.98-200-85-False-200202084"},
    "test_even_fade_into_a_dark_background_is_not_a_paper_edge": {"size0-left"},
    "test_lid_colored_band_on_a_metric_print": {
        "10x15-bottom-5-absent-150", "13x18-bottom-5-absent-150"},
    "test_lid_colored_band_on_one_side": {
        "150-size10-left-3-absent-0.0", "150-size18-top-5-absent-0.0",
        "150-size26-left-5-absent-2.0", "150-size42-left-7-absent--7.0",
        "150-size58-left-12-absent-0.0"},
    "test_no_shadow_is_read_where_none_was_drawn": {"1-75"},
    "test_patches_on_the_opposite_side_do_not_get_the_extension": {
        "size0-band0-patch0-7.84-150-75-True-500100101",
        "size1-band1-patch1-3.76-200-75-False-500100110",
        "size2-band2-patch2-12.87-150-95-False-500100449"},
}
_running = {"test": None}


@pytest.fixture(autouse=True)
def _remember_the_running_test(request):
    _running["test"] = request.node.name
    yield
    _running["test"] = None


def assert_doubt_is_expected(photo: PhotoBox, truth: PhotoBox, dpi, limit_mm: float) -> None:
    """A print that is short under a doubt must be a listed case."""
    loss = side_loss_mm(photo, truth, dpi)
    name = _running["test"]
    if name is None or max(abs(x) for x in loss.values()) <= limit_mm:
        return
    function, _, case = name.partition("[")
    assert case.rstrip("]") in SHORT_UNDER_A_DOUBT.get(function, ()), (
        "this case came back whole before and is now short under a doubt", loss, photo.doubts)


def assert_full_or_doubtful(photo: PhotoBox, truth: PhotoBox, dpi):
    """The rule of this file: never a clean result with a part missing."""
    if photo.doubts:
        assert_doubt_is_expected(photo, truth, dpi, FULL_MM)
        return
    loss = side_loss_mm(photo, truth, dpi)
    assert max(abs(x) for x in loss.values()) <= FULL_MM, (loss, photo.warnings)


# ---------------------------------------------------------------------------
# A lid colored band on one side
# ---------------------------------------------------------------------------


def band_cases():
    """Every depth, side and shadow at 150 dpi, a smaller set at 300 and 600.

    Print size, placement and tilt change from case to case, so that each
    of them meets every depth, side and shadow.
    """
    cases = []
    names = list(SHADOWS)
    for i, depth in enumerate((3, 5, 7, 12, 21)):
        for j, side in enumerate(SIDES):
            for k, shadow in enumerate(names):
                cases.append((150, PLACEMENTS[(i + j + k) % 4], side, depth, shadow,
                              TILTS[(i + 2 * j + k) % 3]))
            cases.append((300, PLACEMENTS[(i + j + 1) % 4], side, depth, names[(i + j) % 3],
                          TILTS[(i + j) % 3]))
    for i, (side, depth) in enumerate((("top", 5), ("right", 21), ("bottom", 12), ("left", 3))):
        cases.append((600, PLACEMENTS[i], side, depth, names[i % 3], TILTS[(i + 1) % 3]))
    return cases


@pytest.mark.parametrize("dpi, size, side, depth, shadow, tilt", band_cases())
def test_lid_colored_band_on_one_side(dpi, size, side, depth, shadow, tilt):
    seed = depth + SIDES.index(side)
    picture = band_picture(size, dpi, {side: depth}, seed=seed)
    pixels, truth = one_print_scan(picture, size, tilt, dpi, shadow=SHADOWS[shadow], seed=seed)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)
    if shadow == "normal" or (shadow == "faint" and dpi >= 300):
        # The paper edge shows, so the full print must come back.
        assert photo.doubts == []
    if extended(photo):
        name = "4x6" if 4 in size else "5x7"
        assert photo.warnings == [detect.WARN_EXTENDED.format(side=side, size=name)]


@pytest.mark.parametrize("dpi, size, side, depth, tilt", [
    (150, (6, 4), "top", 5, 2.0), (150, (4, 6), "bottom", 21, 0.0),
    (150, (7, 5), "left", 12, -7.0), (150, (5, 7), "right", 3, 2.0),
    (150, (5, 7), "top", 7, 0.0), (150, (6, 4), "right", 21, -7.0),
    (300, (4, 6), "left", 5, 2.0), (300, (7, 5), "bottom", 12, 0.0),
])
def test_band_that_nothing_marks_is_doubtful(dpi, size, side, depth, tilt):
    """The band is the bare lid itself and there is no shadow line.

    Nothing in the scan says where the paper ends, or on which of the two
    sides. The program must not guess: the box stays and the photo is
    doubtful, with the two sides named.
    """
    seed = depth
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    pixels, truth = one_print_scan(picture, size, tilt, dpi, shadow=False, seed=seed)
    pixels = bare_lid_band(pixels, truth, side, depth, dpi, seed)
    photo = only_photo(pixels, dpi)
    pair = ("top", "bottom") if side in ("top", "bottom") else ("left", "right")
    name = "4x6" if 4 in size else "5x7"
    assert photo.doubts == [detect.DOUBT_CUT_SHORT.format(size=name, first=pair[0], second=pair[1])]
    assert extended(photo) == []
    loss = side_loss_mm(photo, truth, dpi)
    assert abs(loss[side] - depth) <= 0.5, "the measured box is kept"


@pytest.mark.parametrize("sigma", [0.7, 1.2])
def test_blur_does_not_pass_for_a_shadow_line(sigma):
    """A blurred paper edge darkens the lid next to it, like a shadow does.

    That must not be read as proof that the neighboring edges are real
    paper edges, or the cut print would pass as a print of another size.
    """
    dpi, size, depth, seed = 150, (6, 4), 21, 2
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    pixels, truth = one_print_scan(picture, size, 2.0, dpi, shadow=False, seed=seed)
    pixels = cv2.GaussianBlur(bare_lid_band(pixels, truth, "top", depth, dpi, seed), (0, 0), sigma)
    photo = only_photo(pixels, dpi)
    assert any("may be cut short on the top or bottom side" in d for d in photo.doubts)


@pytest.mark.parametrize("background, depth", [("dark", 5), ("dark", 12), ("dark", 21)])
def test_band_a_little_lighter_than_a_dark_background(background, depth):
    """Black in a print is not as dark as an open lid. The step is the paper edge."""
    dpi, size = 150, (6, 4)
    picture = band_picture(size, dpi, {"bottom": depth}, seed=depth, color=(19.0, 19.0, 20.0),
                           noise=2.0)
    pixels, truth = one_print_scan(picture, size, -3.0, dpi, background=background, seed=depth)
    photo = only_photo(pixels, dpi)
    assert photo.doubts == []
    assert is_full(photo, truth, dpi), side_loss_mm(photo, truth, dpi)


# ---------------------------------------------------------------------------
# Cases that two checkers found: bands of other shapes, other print sizes
# ---------------------------------------------------------------------------

METRIC = {"10x15": (15 * CM, 10 * CM), "13x18": (18 * CM, 13 * CM)}


def as_jpeg(pixels: np.ndarray, quality: int | None) -> np.ndarray:
    """Save as JPEG in memory and read back, as a scanner hands a scan over."""
    if quality is None:
        return pixels
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def shaped_band_scan(size, bands, tilt, dpi, *, shadow=True, background="light", seed=0,
                     quality=None, finish=False):
    """One print with bands of the background color. Returns (pixels, true box).

    bands: list of (side, kind, depth in mm), kind as in synth.band_depths.
    The glass is the print plus 1.2 inches on each side, with room for the
    tilt.
    """
    rng = np.random.default_rng([seed, 7])
    picture = make_picture(int(round(size[0] * dpi)), int(round(size[1] * dpi)), "scene", seed)
    color = lid_color(background)
    for side, kind, depth in bands:
        picture = add_band(picture, side, kind, depth, dpi, color, rng,
                           noise=1.3 if background == "light" else 2.0)
    a = math.radians(abs(tilt))
    canvas = (size[0] * math.cos(a) + size[1] * math.sin(a) + 2.4,
              size[0] * math.sin(a) + size[1] * math.cos(a) + 2.4)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, tilt, 0.0, picture)
    pixels, truth = make_scan([spec], canvas_inches=canvas, dpi=dpi, background=background,
                              shadow=shadow, seed=seed)
    if finish:
        pixels = scanner_finish(pixels, dpi, seed)
    return as_jpeg(pixels, quality), truth[0]


def assert_no_silent_fault(photo: PhotoBox, truth: PhotoBox, dpi, limit_mm=1.5):
    """Without a doubt, no side may lose the print or reach past the paper."""
    if photo.doubts:
        assert_doubt_is_expected(photo, truth, dpi, limit_mm)
        return
    loss = side_loss_mm(photo, truth, dpi)
    assert max(abs(x) for x in loss.values()) <= limit_mm, (loss, photo.warnings)


@pytest.mark.parametrize("size, band, patch, tilt, shadow, dpi, seed", [
    ((4, 6), ("bottom", 12.0), ("top", 6.0), -10.6, 0.2, 300, 500100721),
    ((6, 4), ("right", 5.0), ("left", 2.0), 2.59, False, 150, 500100180),
    ((4, 6), ("bottom", 3.0), ("top", 2.0), 0.02, False, 150, 500101081),
])
def test_band_with_patches_on_the_opposite_side_does_not_stop_the_program(
        size, band, patch, tilt, shadow, dpi, seed):
    """These three scans made the size rule fail with a TypeError."""
    pixels, truth = shaped_band_scan(size, [(band[0], "straight", band[1]),
                                            (patch[0], "patchy", patch[1])],
                                     tilt, dpi, shadow=shadow, seed=seed)
    photo = only_photo(pixels, dpi)
    assert_no_silent_fault(photo, truth, dpi)


def test_line_outside_one_side_and_the_other_side_not_measured(monkeypatch):
    """The state behind that TypeError, set up directly.

    A line outside the second side gives the print size, and the first
    side was not measured. The side that stays looks cut itself, so the
    answer is a doubt.
    """
    dpi, size = 150, (6, 4)
    picture = band_picture(size, dpi, {"bottom": 12}, seed=1)
    pixels, truth = one_print_scan(picture, size, 0.0, dpi, shadow=True, seed=1)
    cut = 12 / MM * dpi
    box = PhotoBox(truth.center, truth.width, truth.height, 0.0)
    detect._move_side(box, 1, -cut)
    labels = np.zeros(pixels.shape[:2], np.float32)
    monkeypatch.setattr(detect, "_lines_outside",
                        lambda pixels, frame, *rest: [cut] if frame[2][1] < 0 else [])
    moved, doubt = detect._recover_print_size(pixels, box, 1, labels, dpi, False,
                                              [False, True, True, True])
    assert moved == []
    assert doubt == detect.DOUBT_CUT_SHORT.format(size="4x6", first="top", second="bottom")


@pytest.mark.parametrize("size, band, patch, tilt, dpi, quality, finish, seed", [
    ((6, 4), ("bottom", 20.0), ("top", 4.0), 7.84, 150, 75, True, 500100101),
    ((4, 6), ("top", 8.0), ("bottom", 4.0), 3.76, 200, 75, False, 500100110),
    ((6, 4), ("left", 5.0), ("right", 2.0), 12.87, 150, 95, False, 500100449),
])
def test_patches_on_the_opposite_side_do_not_get_the_extension(
        size, band, patch, tilt, dpi, quality, finish, seed):
    """A straight band on one side, lid-colored patches on the opposite side.

    There is no shadow line. The paper edge on the patchy side is real and
    shows between the patches. The box must not be moved out there.
    """
    pixels, truth = shaped_band_scan(size, [(band[0], "straight", band[1]),
                                            (patch[0], "patchy", patch[1])],
                                     tilt, dpi, shadow=False, seed=seed, quality=quality,
                                     finish=finish)
    photo = only_photo(pixels, dpi)
    loss = side_loss_mm(photo, truth, dpi)
    assert loss[patch[0]] > -1.0, (loss, photo.warnings)
    assert_no_silent_fault(photo, truth, dpi)


@pytest.mark.parametrize("size, bands, tilt, dpi, quality, finish, seed", [
    ((7, 5), [("left", "wavy", 8.0), ("right", "wavy", 28.0)], -4.38, 200, 85, True, 200200981),
    ((5, 7), [("top", "slanted", 20.0), ("bottom", "slanted", 3.0)], -11.64, 150, 85, False,
     200200269),
    ((7, 5), [("top", "wavy", 3.0), ("bottom", "wavy", 28.0)], -3.98, 200, 85, False, 200202084),
])
def test_bands_on_two_opposite_sides_are_not_put_on_one_side(
        size, bands, tilt, dpi, quality, finish, seed):
    """Both sides are cut and no shadow line shows where the paper ends.

    The whole missing length must not go to one side with no doubt.
    """
    pixels, truth = shaped_band_scan(size, bands, tilt, dpi, shadow=False, seed=seed,
                                     quality=quality, finish=finish)
    assert_no_silent_fault(only_photo(pixels, dpi), truth, dpi)


def with_some_at_300_dpi(cases, pick):
    """Every case at 150 dpi, and the cases that `pick` accepts at 300 dpi too."""
    return [case + (150,) for case in cases] + [case + (300,) for case in cases if pick(case)]


@pytest.mark.parametrize("name, side, depth, shadow, dpi", with_some_at_300_dpi(
    [(name, side, depth, shadow) for name in METRIC
     for side, depth in (("top", 12), ("left", 5), ("right", 12), ("bottom", 5))
     for shadow in SHADOWS], lambda case: case[3] == "faint"))
def test_lid_colored_band_on_a_metric_print(name, side, depth, shadow, dpi):
    """10x15 cm and 13x18 cm prints are 1.6 to 3 mm away from 4x6 and 5x7."""
    size = METRIC[name] if side in ("top", "left") else METRIC[name][::-1]
    pixels, truth = shaped_band_scan(size, [(side, "straight", depth)], 3.0, dpi,
                                     shadow=SHADOWS[shadow], seed=660000 + depth)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)
    if shadow != "absent":
        assert photo.doubts == []
    if extended(photo):
        assert photo.warnings == [detect.WARN_EXTENDED.format(side=side, size=f"{name} cm")]


@pytest.mark.parametrize("size, side, depth, shadow, dpi", with_some_at_300_dpi(
    [(size, side, depth, shadow) for size, side, depth in (
        ((6, 4), "top", 34), ((4, 6), "left", 34), ((7, 5), "bottom", 40), ((5, 7), "right", 40),
        ((4, 6), "top", 40), ((7, 5), "top", 34))
     for shadow in SHADOWS], lambda case: case[3] == "faint"))
def test_band_deeper_than_an_inch_and_a_quarter(size, side, depth, shadow, dpi):
    """A pale sky can fill the top third of a picture."""
    pixels, truth = shaped_band_scan(size, [(side, "straight", depth)], -4.0, dpi,
                                     shadow=SHADOWS[shadow], seed=770000 + depth)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)
    if shadow != "absent":
        assert photo.doubts == []


@pytest.mark.parametrize("size, side, kind, depth, dpi", with_some_at_300_dpi(
    [(size, side, kind, depth)
     for size, side in (((6, 4), "top"), ((4, 6), "right"), ((7, 5), "left"), ((5, 7), "bottom"))
     for kind, depth in (("straight", 3), ("straight", 8), ("straight", 20), ("wavy", 3),
                         ("slanted", 3), ("gradient", 3))],
    lambda case: case[2:] in (("straight", 8), ("wavy", 3))))
def test_backing_colored_band_on_a_dark_background_is_never_lost_without_a_doubt(
        size, side, kind, depth, dpi):
    """The band has exactly the color of the dark backing.

    A dark background has no shadow lines, so nothing can show that the
    line where the band ends is not the paper edge. The photo is put back
    to its print size or is doubtful.
    """
    pixels, truth = shaped_band_scan(size, [(side, kind, depth)], -4.0, dpi, background="dark",
                                     seed=770003, finish=True)
    assert_no_silent_fault(only_photo(pixels, dpi), truth, dpi)


@pytest.mark.parametrize("seed, count", [(90013, 40), (90129, 40), (90043, 120)])
def test_dust_does_not_extend_a_clean_4x5_print_or_make_it_doubtful(seed, count):
    """Specks near the corners and on the lid looked like lines and edges."""
    k = seed - 90000
    rng = np.random.default_rng([k, 31337])
    size = (4, 5) if k % 2 else (5, 4)
    background = "light" if (k // 2) % 2 == 0 else "dark"
    spec = PhotoSpec((float(rng.uniform(3.2, 5.3)), float(rng.uniform(3.2, 8.5))), size,
                     float(rng.uniform(-8, 8)), bw="gray" if k % 3 == 0 else None)
    pixels, truth = make_scan([spec], dpi=150, background=background, seed=seed)
    pixels = add_dust_specks(pixels, count=count, dpi=150, seed=seed)
    assert_left_alone(only_photo(pixels, 150), truth[0], 150, [detect.WARN_SIZE])


def test_a_speck_in_one_stretch_does_not_show_as_a_line_on_the_lid():
    """The lid is lighter at one end of the side than at the other.

    The curve across the lid is the median over 12 stretches. A dark speck
    in one stretch must not move that median.
    """
    dpi = 150
    lid = np.empty((300, 600, 3), np.float32)
    lid[:] = np.linspace(238.0, 230.0, 600)[None, :, None]
    lid += np.random.default_rng(3).standard_normal(lid.shape).astype(np.float32) * 0.3
    lid[100:105, 200:230] -= 80.0          # the speck, 105 px above the side
    pixels = np.clip(lid, 0, 255).astype(np.uint8)
    pixels[200:] = 90                      # the print
    labels = np.zeros(pixels.shape[:2], np.float32)
    labels[200:] = 1.0
    frame = (np.array([300.0, 200.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 600.0)
    assert detect._lines_outside(pixels, frame, 150.0, 1, labels, (1.0, 1.0), dpi) == []
    # A faint line along the whole side is still found.
    pixels[100:102, :] -= 2
    found = detect._lines_outside(pixels, frame, 150.0, 1, labels, (1.0, 1.0), dpi)
    assert len(found) == 1 and abs(found[0] - 99.0) <= 2.0


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("gap_mm", [24.4, 25.4, 26.4])
def test_faint_line_one_inch_from_a_clean_4x5_print(background, gap_mm):
    """A seam of the lid, or the edge of a sheet, where a 4x6 print would end.

    On a light lid the shadow lines of the neighboring sides stop at the
    corners of the print, so the print is left alone. On a dark background
    nothing shows that, and the photo is doubtful. It is never extended.
    """
    dpi, size, tilt = 150, (5, 4), 3.0
    spec = PhotoSpec((4.2, 3.75), size, tilt)
    pixels, truth = make_scan([spec], canvas_inches=(12.0, 7.5), dpi=dpi, background=background,
                              seed=95216)
    a = math.radians(tilt)
    along, across = np.array([-math.sin(a), math.cos(a)]), np.array([math.cos(a), math.sin(a)])
    place = (np.array([4.2, 3.75]) + across * (size[0] / 2 + gap_mm / MM)) * dpi
    p0, p1 = place - along * 20 * dpi, place + along * 20 * dpi
    layer = np.zeros(pixels.shape[:2], np.float32)
    cv2.line(layer, (int(p0[0] * 16), int(p0[1] * 16)), (int(p1[0] * 16), int(p1[1] * 16)), 1.0,
             2, cv2.LINE_AA, 4)
    sign = 1.0 if background == "dark" else -1.0
    pixels = np.clip(pixels.astype(np.float32) + sign * 3.0 * layer[:, :, None], 0, 255)
    photo = only_photo(pixels.astype(np.uint8), dpi)
    assert extended(photo) == []
    assert is_full(photo, truth[0], dpi)
    if background == "light":
        assert photo.doubts == []


@pytest.mark.parametrize("seed, quality", [(26, 85), (1, 75), (2, 95), (3, 85)])
def test_no_shadow_is_read_where_none_was_drawn(seed, quality):
    """JPEG color bleed and a blurred edge must not read as a shadow line.

    A shadow reading on one neighbor, with nothing past the corner, counts
    as proof of a real paper edge. With seed 26 a false reading of 5 levels
    on the right side let the print pass with its top 8 mm missing.
    """
    dpi, size = 150, (4, 6)
    picture = band_picture(size, dpi, {"top": 8}, seed=seed)
    pixels, truth = one_print_scan(picture, size, -0.5, dpi, shadow=False, seed=seed)
    pixels = as_jpeg(scanner_finish(pixels, dpi, seed), quality)
    labels = np.zeros(pixels.shape[:2], np.float32)
    frames = detect._side_frames(truth.center, truth.width, truth.height, truth.angle)
    for frame in frames:
        assert detect._shadow_depth(pixels, frame, 1, labels, (1.0, 1.0), dpi) == 0.0
    assert_full_or_doubtful(only_photo(pixels, dpi), truth, dpi)
    # A drawn shadow line is still read on the two sides where it is wide.
    pixels, truth = one_print_scan(picture, size, -0.5, dpi, shadow=True, seed=seed)
    pixels = as_jpeg(scanner_finish(pixels, dpi, seed), quality)
    depths = [detect._shadow_depth(pixels, frame, 1, labels, (1.0, 1.0), dpi) for frame in frames]
    assert depths[1] > 3.0 and depths[3] > 3.0


def test_no_numpy_warning_from_an_empty_stretch_of_lid():
    """One scan from the checkers' run that made numpy warn about an empty slice."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pixels, truth = shaped_band_scan((7, 5), [("top", "slanted", 12.0)], 3.2, 150,
                                         shadow=0.2, seed=200100048, quality=85, finish=True)
        assert_no_silent_fault(only_photo(pixels, 150), truth, 150)


def test_line_fit_by_votes_finds_a_line_that_holds_under_half_of_the_places():
    rng = np.random.default_rng(5)
    s = np.arange(100, dtype=np.float64) * 9.0
    on_line = rng.random(100) < 0.4
    t = np.where(on_line, 3.0 + 0.004 * s + rng.standard_normal(100) * 0.2,
                 rng.uniform(8.0, 30.0, 100))
    usual = detect._fit_line(s, t, 1.5)
    assert usual is None or usual[2].sum() < 30
    offset, slope, used = detect._fit_line_by_votes(s, t, 1.5)
    assert abs(offset - 3.0) < 0.3 and abs(slope - 0.004) < 0.0005
    assert used.sum() >= on_line.sum() - 2
    # Places without any line give none that holds a third of them.
    scattered = detect._fit_line_by_votes(s, rng.uniform(0.0, 40.0, 100), 1.5)
    assert scattered is None or scattered[2].sum() < 30


# ---------------------------------------------------------------------------
# A side that fades into the lid color
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("background, shadow, size, side", [
    ("light", True, (6, 4), "top"), ("light", 0.5, (7, 5), "left"),
    ("light", False, (4, 6), "right"), ("light", False, (6, 4), "bottom"),
    ("dark", True, (5, 7), "bottom"),
])
def test_side_that_fades_into_the_background_is_put_back(background, shadow, size, side):
    """The picture has the background color for 9 mm and fades in over 6 mm.

    No straight edge can be measured on that side. The other three sides
    give the print size, and the side that is not a straight edge is the
    one that was cut.
    """
    dpi, seed = 150, 5
    color = LIGHT_LID if background == "light" else DARK_LID
    picture = fading_picture(size, dpi, side, seed=seed, color=color)
    pixels, truth = one_print_scan(picture, size, 2.5, dpi, background=background,
                                   shadow=shadow, seed=seed)
    photo = only_photo(pixels, dpi)
    assert photo.doubts == []
    assert is_full(photo, truth, dpi), side_loss_mm(photo, truth, dpi)
    if extended(photo):
        name = "4x6" if 4 in size else "5x7"
        assert photo.warnings == [detect.WARN_EXTENDED.format(side=side, size=name)]


@pytest.mark.parametrize("size, side", [((6, 4), "left"), ((5, 7), "top"), ((7, 5), "right")])
def test_even_fade_into_a_dark_background_is_not_a_paper_edge(size, side):
    """An even fade can be measured as a straight line at 150 dpi.

    It is not sharp, as a paper edge is. With nothing else to go by on a
    dark background, the photo must at least be doubtful.
    """
    dpi, seed = 150, 5
    picture = fading_picture(size, dpi, side, seed=seed, color=DARK_LID)
    pixels, truth = one_print_scan(picture, size, 2.5, dpi, background="dark", seed=seed)
    assert_full_or_doubtful(only_photo(pixels, dpi), truth, dpi)


# ---------------------------------------------------------------------------
# Bands on two sides
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sides", [("top", "bottom"), ("left", "right")])
@pytest.mark.parametrize("depths", [(5, 5), (3, 7), (12, 5)])
@pytest.mark.parametrize("shadow", list(SHADOWS))
def test_bands_on_two_opposite_sides(sides, depths, shadow):
    dpi, size = 150, (6, 4)
    picture = band_picture(size, dpi, dict(zip(sides, depths)), seed=3)
    pixels, truth = one_print_scan(picture, size, 2.0, dpi, shadow=SHADOWS[shadow], seed=3)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)
    if shadow == "normal":
        assert photo.doubts == []


@pytest.mark.parametrize("sides", [("top", "left"), ("bottom", "right"), ("top", "right")])
@pytest.mark.parametrize("depths", [(5, 5), (3, 7), (12, 5), (28, 12), (20, 20)])
@pytest.mark.parametrize("shadow", ["normal", "faint"])
def test_bands_on_two_neighboring_sides_with_a_shadow_line(sides, depths, shadow):
    """The box is short in both directions. The shadow lines outside two
    sides give the print size, and both sides are moved out to them."""
    dpi, size = 150, (6, 4)
    picture = band_picture(size, dpi, dict(zip(sides, depths)), seed=3)
    pixels, truth = one_print_scan(picture, size, 2.0, dpi, shadow=SHADOWS[shadow], seed=3)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)
    if shadow == "normal" or max(depths) > 12:
        assert photo.doubts == []
        assert is_full(photo, truth, dpi)


def frame_of_lines(pixels: np.ndarray, truth: PhotoBox, margin_px: float) -> np.ndarray:
    """Draw a faint rectangle on the lid, margin_px outside a print on all sides."""
    outer = PhotoBox(truth.center, truth.width + 2 * margin_px, truth.height + 2 * margin_px,
                     truth.angle).corners()
    layer = np.zeros(pixels.shape[:2], np.float32)
    cv2.polylines(layer, [np.round(outer * 16).astype(np.int32)], True, 1.0, 2, cv2.LINE_AA, 4)
    return np.clip(pixels.astype(np.float32) - 3.0 * layer[:, :, None], 0, 255).astype(np.uint8)


@pytest.mark.parametrize("size, warnings", [((6, 4), []), ((5, 3.5), [detect.WARN_SIZE])])
def test_whole_print_with_lines_around_it_is_not_taken_for_a_cut_larger_print(size, warnings):
    """A 4x6 print is 1 inch short of 5x7 in both directions, and a 3.5x5
    print half an inch short of 4x6. Faint lines on the lid at just those
    places, such as the edge of a sheet behind the print, move nothing."""
    dpi = 150
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", 9)
    pixels, truth = one_print_scan(picture, size, 2.0, dpi, seed=9)
    margin = 0.5 if size == (6, 4) else 0.25
    pixels = frame_of_lines(pixels, truth, margin * dpi)
    photo = only_photo(pixels, dpi)
    assert extended(photo) == []
    assert is_full(photo, truth, dpi)
    assert photo.warnings == warnings


def test_print_of_an_unlisted_size_with_no_line_around_it_is_left_alone():
    """A 4.5 x 3.2 inch print is short of 4x6 in both directions."""
    dpi, size = 150, (4.5, 3.2)
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", 9)
    for shadow in (True, False):
        pixels, truth = one_print_scan(picture, size, 2.0, dpi, shadow=shadow, seed=9)
        assert_left_alone(only_photo(pixels, dpi), truth, dpi, [detect.WARN_SIZE])


@pytest.mark.parametrize("sides, depths", [
    (("top", "left"), (5, 5)), (("bottom", "right"), (5, 5)), (("top", "right"), (5, 5)),
    (("top", "left"), (3, 7)),
    (("bottom", "right"), (3, 7)), (("top", "right"), (3, 7)),
    (("top", "left"), (12, 5)),
    (("bottom", "right"), (12, 5)),
    (("top", "right"), (12, 5)),
])
def test_bands_on_two_neighboring_sides_without_a_shadow_line(sides, depths):
    """All nine come back full or doubtful."""
    dpi, size = 150, (6, 4)
    picture = band_picture(size, dpi, dict(zip(sides, depths)), seed=3)
    pixels, truth = one_print_scan(picture, size, 2.0, dpi, shadow=False, seed=3)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)


# ---------------------------------------------------------------------------
# Clean prints of other sizes
# ---------------------------------------------------------------------------

OTHER_SIZES = {
    "3.5x5": (5, 3.5), "3.5x3.5": (3.5, 3.5), "2.5x3.5": (3.5, 2.5), "3x4": (4, 3),
    "4x5": (5, 4), "5x5": (5, 5), "9x13 cm": (13 * CM, 9 * CM), "13x18 cm": (18 * CM, 13 * CM),
    "8x10": (10, 8),
}


def assert_left_alone(photo: PhotoBox, truth: PhotoBox, dpi, warnings):
    assert photo.doubts == []
    assert extended(photo) == []
    assert is_full(photo, truth, dpi), side_loss_mm(photo, truth, dpi)
    assert photo.warnings == warnings


@pytest.mark.parametrize("name", list(OTHER_SIZES))
@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("portrait", [False, True])
def test_clean_print_of_another_size_is_left_alone(name, background, portrait):
    """Black-and-white prints of other sizes: size warning, no doubt, same box."""
    dpi = 150
    size = OTHER_SIZES[name][::-1] if portrait else OTHER_SIZES[name]
    seed = list(OTHER_SIZES).index(name) + 1
    picture = gray(make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed))
    angle = (-5.0, 0.0, 2.0)[seed % 3]
    pixels, truth = one_print_scan(picture, size, angle, dpi, background=background, seed=seed,
                                   margin=0.8)
    # 13 x 18 cm is within 8% of 5x7, so it has no size warning.
    warnings = [] if name == "13x18 cm" else [detect.WARN_SIZE]
    assert_left_alone(only_photo(pixels, dpi), truth, dpi, warnings)


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("border", [0.0, 0.2])
@pytest.mark.parametrize("size", [(5, 4), (4, 5)])
@pytest.mark.parametrize("dpi", [150, 300])
def test_4x5_print_is_not_taken_for_a_cut_4x6(background, border, size, dpi):
    """The hardest size: 4 inches like a 4x6 print, and 1 inch short of it.

    All four sides are real paper edges, so the box stays and the photo is
    not doubtful.
    """
    seed = 7
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    pixels, truth = one_print_scan(picture, size, 1.5, dpi, background=background, seed=seed,
                                   border=border, margin=1.5)
    assert_left_alone(only_photo(pixels, dpi), truth, dpi, [detect.WARN_SIZE])


@pytest.mark.parametrize("shadow", [0.5, 0.2, False])
@pytest.mark.parametrize("size", [(5, 4), (4, 5)])
def test_4x5_print_with_a_weak_shadow_line_is_never_extended(shadow, size):
    """With half the usual shadow line the print is still seen as clean.

    With a very faint line or none, a 4x5 print looks the same as a 4x6
    print with a lid colored inch, so a doubt is allowed. An extension is
    not.
    """
    dpi, seed = 150, 5
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    pixels, truth = one_print_scan(picture, size, 1.5, dpi, shadow=shadow, seed=seed, margin=1.5)
    photo = only_photo(pixels, dpi)
    assert extended(photo) == []
    assert is_full(photo, truth, dpi)
    assert detect.WARN_SIZE in photo.warnings
    if shadow == 0.5:
        assert photo.doubts == []


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("size", [(6, 4 - 4 / MM), (7 - 3 / MM, 5), (4, 6 - 2.5 / MM)])
def test_print_trimmed_by_a_few_mm_is_not_extended(background, size):
    """A 4x6 or 5x7 print that someone cut a strip off has four real paper edges."""
    dpi, seed = 150, 4
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    pixels, truth = one_print_scan(picture, size, -3.0, dpi, background=background, seed=seed)
    photo = only_photo(pixels, dpi)
    assert extended(photo) == []
    assert is_full(photo, truth, dpi)
    if background == "light":
        # The shadow lines of the neighboring sides stop at the corners.
        assert photo.doubts == []
    else:
        # A dark background has no shadow lines. A trimmed print then looks
        # the same as a print with a backing-colored band, so it is flagged.
        name = "4x6" if 4 in size or 6 in size else "5x7"
        pair = ("top", "bottom") if size[0] in (4, 6, 7) else ("left", "right")
        assert photo.doubts == [detect.DOUBT_CUT_SHORT.format(size=name, first=pair[0],
                                                              second=pair[1])]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_clean_4x6_and_5x7_prints_get_no_new_warning_or_doubt(seed):
    if seed < 2:
        specs = [
            PhotoSpec((2.17, 3.3), (4, 6), 1.0, 0.0 if seed else 0.2),
            PhotoSpec((6.33, 3.4), (4, 6), 1.0),
            PhotoSpec((4.2, 9.0), (6, 4), -6.5),
        ]
    else:
        specs = [PhotoSpec((4.2, 3.0), (7, 5), 3.0), PhotoSpec((4.3, 8.6), (6, 4), -4.0, 0.15)]
    background = "dark" if seed == 3 else "light"
    pixels, truth = make_scan(specs, dpi=150, background=background, seed=seed)
    result = detect_photos(pixels, 150)
    assert len(result.photos) == len(specs)
    assert not result.doubtful
    assert all(p.warnings == [] for p in result.photos)


# ---------------------------------------------------------------------------
# One large print against two joined prints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("border", [0.0, 0.25])
@pytest.mark.parametrize("style", ["scene", "gray"])
def test_single_8x10_print_gets_only_the_size_warning(background, border, style):
    """Four clean paper edges and a full rectangle: one print, not two.

    The drawn scene has a straight horizon from side to side. That is a
    step in brightness, not the thin line two prints leave between them.
    """
    dpi, size, seed = 150, (8, 10), 3
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    if style == "gray":
        picture = gray(picture)
    pixels, truth = one_print_scan(picture, size, 1.0, dpi, background=background, seed=seed,
                                   border=border, margin=0.6)
    assert_left_alone(only_photo(pixels, dpi), truth, dpi, [detect.WARN_SIZE])


@pytest.mark.parametrize("background", ["light", "dark"])
def test_8x10_print_with_a_bright_line_across_the_picture(background):
    """A white line from side to side in the picture is not a seam.

    The gap between two prints shows the background. This line is lighter
    than a light lid and far lighter than a dark sheet.
    """
    dpi, size, seed = 150, (8, 10), 3
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    picture[740:743] = 252
    pixels, truth = one_print_scan(picture, size, 1.0, dpi, background=background, seed=seed,
                                   margin=0.6)
    assert_left_alone(only_photo(pixels, dpi), truth, dpi, [detect.WARN_SIZE])


def test_seam_check_counts_only_lines_that_can_be_the_background():
    dpi = 150
    rng = np.random.default_rng(2)
    picture = (120 + rng.standard_normal((1500, 1200, 3)) * 4).clip(0, 255).astype(np.uint8)
    box = PhotoBox((600.0, 750.0), 1200.0, 1500.0, 0.0)
    assert not detect._seam_inside(picture, box, dpi, 236.0, False)
    dark_line = picture.copy()
    dark_line[750:753] = 60        # the shadow in a gap, or a dark sheet showing through
    assert detect._seam_inside(dark_line, box, dpi, 236.0, False)
    assert detect._seam_inside(dark_line, box, dpi, 12.0, True)
    lid_line = picture.copy()
    lid_line[750:753] = 236        # a light lid showing through
    assert detect._seam_inside(lid_line, box, dpi, 236.0, False)
    assert not detect._seam_inside(lid_line, box, dpi, 12.0, True)
    white_line = picture.copy()
    white_line[750:753] = 254      # lighter than the lid
    assert not detect._seam_inside(white_line, box, dpi, 236.0, False)
    assert not detect._seam_inside(white_line, box, dpi, 12.0, True)


def joined_scan(a, b, gap_mm, background, dpi=150, seed=1):
    """Return the pixels and true boxes for two prints side by side, gap_mm apart."""
    gap = gap_mm / MM
    canvas = (a[0] + b[0] + gap + 1.6, max(a[1], b[1]) + 1.6)
    specs = [PhotoSpec((0.8 + a[0] / 2, canvas[1] / 2), a, 0.0),
             PhotoSpec((0.8 + a[0] + gap + b[0] / 2, canvas[1] / 2), b, 0.0)]
    return make_scan(specs, canvas_inches=canvas, dpi=dpi, background=background, seed=seed)


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("pair", [((4, 6), (4, 6)), ((5, 7), (5, 7)), ((6, 4), (6, 4))])
def test_two_touching_4x6_or_5x7_prints_are_still_doubtful(background, pair):
    """6x8, 7x10 and 4x12 inches are the sizes of two known prints side by side."""
    pixels, _ = joined_scan(*pair, 0.0, background)
    result = detect_photos(pixels, 150)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOO_BIG in result.photos[0].doubts


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("pair", [((5, 5), (5, 5)), ((5, 3.5), (5, 3.5)), ((7, 5), (5, 5))])
@pytest.mark.parametrize("gap_mm", [0.3, 0.6])
def test_hairline_gap_splits_two_prints_or_flags_the_joined_region(background, pair, gap_mm):
    """The thin line between the two prints shows that this is not one print.

    Either the prints are cut apart along that line, each with its own print
    size, or the one region is doubtful.
    """
    pixels, truth = joined_scan(*pair, gap_mm, background)
    result = detect_photos(pixels, 150)
    if len(result.photos) == 2:
        for photo, expected in zip(result.photos, truth):
            # Half a millimeter. 1.5 px (0.25 mm) was measured.
            error = np.linalg.norm(photo.corners() - expected.corners(), axis=1).max()
            assert error <= 0.5 * 150 / MM
        return
    assert len(result.photos) == 1
    assert detect.DOUBT_TOO_BIG in result.photos[0].doubts


# ---------------------------------------------------------------------------
# The parts of the rule
# ---------------------------------------------------------------------------


def test_print_shortfall_limits():
    dpi = 300.0
    mm = dpi / MM

    def shortfall(w, h):
        found = detect._print_shortfalls(w * dpi, h * dpi, dpi)
        return (round(found[0][0] / mm, 1), found[0][1], found[0][2]) if found else None

    # One direction has the print size, the other is short.
    assert shortfall(6, 4 - 3 / MM) == (3.0, (0, 1), "4x6")
    assert shortfall(6 - 21 / MM, 4) == (21.0, (2, 3), "4x6")
    assert shortfall(5, 7 - 7 / MM) == (7.0, (0, 1), "5x7")
    assert shortfall(4, 5) == (25.4, (0, 1), "4x6")
    assert shortfall(5, 4) == (25.4, (2, 3), "4x6")
    # The metric sizes 10x15 and 13x18 cm are known too.
    assert shortfall(15 * CM, 10 * CM - 12 / MM) == (12.0, (0, 1), "10x15 cm")
    assert shortfall(10 * CM - 5 / MM, 15 * CM) == (5.0, (2, 3), "10x15 cm")
    assert shortfall(10 * CM, 15 * CM - 5 / MM) == (5.0, (0, 1), "10x15 cm")
    assert shortfall(18 * CM - 12 / MM, 13 * CM) == (12.0, (2, 3), "13x18 cm")
    assert shortfall(13 * CM, 18 * CM - 30 / MM) == (30.0, (0, 1), "13x18 cm")
    # More than 1.25 inches short, up to half of the print side.
    assert shortfall(7, 5 - 34 / MM) == (34.0, (0, 1), "5x7")
    assert shortfall(4, 6 - 70 / MM) == (70.0, (0, 1), "4x6")
    assert shortfall(4, 6 - 80 / MM) is None
    assert shortfall(7, 2.4) is None
    # A side between 10 cm and 4 inches: both prints are listed, the one
    # with the least missing first.
    both = detect._print_shortfalls(100.8 / MM * dpi, (150 - 10) / MM * dpi, dpi)
    assert [name for _, _, name in both] == ["10x15 cm", "4x6"]
    assert round(both[1][0] / mm - both[0][0] / mm, 1) == 2.4
    # The full sizes, and what is within the tolerances.
    for w, h in ((6, 4), (4, 6), (7, 5), (5, 7), (6, 4 - 1.4 / MM), (6 - 0.9 / MM, 4 - 1.4 / MM)):
        assert shortfall(w, h) is None, (w, h)
    assert shortfall(6, 4 - 1.6 / MM) is not None
    # Neither direction has a print size: prints of other sizes.
    for w, h in ((5, 3.5), (3.5, 3.5), (3.5, 2.5), (4, 3), (5, 5), (10, 8),
                 (13 * CM, 9 * CM), (18 * CM, 13 * CM), (15 * CM, 10 * CM),
                 (6 - 3 / MM, 4 - 3 / MM)):
        assert shortfall(w, h) is None, (w, h)
    assert detect.PRINT_MATCH_MM == 1.0
    assert detect.CUT_MIN_MM == 1.5
    assert detect.CUT_MAX_SHARE == 0.5
    # Whole prints of other sizes that are more than 1.25 inches short of
    # 4x6 or 5x7 are not looked at. 4x5 is 1 inch short and is looked at.
    assert detect.CUT_MAX_INCHES == 1.25
    for w, h in ((5, 5), (4, 4), (4, 3), (5, 3.5), (13 * CM, 9 * CM), (3.5, 2.5), (3.5, 3.5)):
        assert detect._is_other_print_size(w * dpi, h * dpi, dpi), (w, h)
        assert detect._is_other_print_size(h * dpi, w * dpi, dpi), (w, h)
    assert not detect._is_other_print_size(7 * dpi, 3.23 * dpi, dpi)


def test_joined_sizes():
    dpi = 150.0
    for w, h in ((6, 8), (8, 6), (7, 10), (4, 12), (5, 14), (15 * CM, 20 * CM), (18 * CM, 26 * CM)):
        assert detect._is_joined_size(w * dpi, h * dpi, dpi), (w, h)
        # Without a resolution the ratio of the sides is compared.
        assert detect._is_joined_size(w * dpi, h * dpi, None), (w, h)
    for w, h in ((8, 10), (8, 12), (6, 9), (5, 10), (11, 8.5)):
        assert not detect._is_joined_size(w * dpi, h * dpi, dpi), (w, h)
    for w, h in ((8, 10), (5, 10), (4, 6)):
        assert not detect._is_joined_size(w * dpi, h * dpi, None), (w, h)


@pytest.mark.parametrize("background", ["light", "dark"])
def test_single_8x10_print_without_a_resolution_is_not_doubtful(background):
    dpi, size, seed = 150, (8, 10), 3
    picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", seed)
    pixels, truth = one_print_scan(picture, size, 1.0, dpi, background=background, seed=seed,
                                   margin=0.6)
    result = detect_photos(pixels, None)
    assert len(result.photos) == 1
    assert result.photos[0].doubts == []
    assert result.photos[0].warnings == [detect.WARN_SIZE_SKIPPED]
    # Two 4x6 prints that touch still are, by the ratio of the sides.
    pixels, _ = joined_scan((4, 6), (4, 6), 0.0, background)
    result = detect_photos(pixels, None)
    assert len(result.photos) == 1
    assert result.photos[0].doubts == [detect.DOUBT_TOO_BIG_NO_DPI]


def test_side_is_not_moved_into_another_region_or_off_the_scan():
    """_room_outside looks at the strip a side would move over."""
    labels = np.zeros((100, 100), np.float32)
    labels[40:60, 40:60] = 1.0     # the photo itself
    labels[10:20, 40:60] = 2.0     # another region above it
    labels[:, :3] = -1.0           # a strip cleared along the left scan edge
    box = PhotoBox((50.0, 50.0), 20.0, 20.0, 0.0)
    frames = detect._side_frames(box.center, box.width, box.height, box.angle)
    scale = (1.0, 1.0)
    top, bottom, left, right = frames
    assert detect._room_outside(top, 18.0, 1, labels, scale)
    assert not detect._room_outside(top, 22.0, 1, labels, scale)      # the other region
    assert detect._room_outside(bottom, 39.0, 1, labels, scale)
    assert not detect._room_outside(bottom, 41.0, 1, labels, scale)   # off the scan
    assert detect._room_outside(left, 36.0, 1, labels, scale)
    assert not detect._room_outside(left, 38.0, 1, labels, scale)     # the cleared strip
    assert detect._room_outside(right, 39.0, 1, labels, scale)


def test_curve_lines_finds_a_dip_and_a_step_and_no_noise():
    rng = np.random.default_rng(1)
    rows, window = 200, 15
    flat = 236.0 + rng.standard_normal((rows, 3)) * 0.1
    assert detect._curve_lines(flat.astype(np.float32), window) == []
    dip = flat.copy()
    dip[80:82] -= 3.0
    places = [round(place) for place, _ in detect._curve_lines(dip.astype(np.float32), window)]
    assert places and all(79 <= place <= 82 for place in places)
    step = flat.copy()
    step[120:] += 2.0
    places = [round(place) for place, _ in detect._curve_lines(step.astype(np.float32), window)]
    assert places and all(118 <= place <= 122 for place in places)
    # Noise alone on a short curve, as at a corner, gives no line.
    for seed in range(40):
        short = 235.0 + np.random.default_rng(seed).standard_normal((36, 3)) * 0.5
        assert detect._curve_lines(short.astype(np.float32), 9) == [], seed
