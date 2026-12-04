"""Tests for the empty-area model in photosplit.detect.

The empty area of a scan looks the same everywhere. The model measures what
it looks like (color, slow change across the scan, color cast, texture) and
tests whole areas against it. An area of many pixels shows a difference of
1 level that no single pixel shows.

The scans here are built so that no single pixel marks the paper edge: no
shadow line, and a part of the print that is the bare lid of the same scan
with a small change. The change is one of these.

- brightness: the lid plus 0.5 to 5 levels, with the lid's own noise
- texture: the lid's brightness with more grain, or with less
- color cast: the lid's brightness, red up and green and blue down

Where the limits lie (measured, and fixed by the tests below):

- Brightness, a band 8 mm deep along a side of a 4x6 or 5x7 print: 1 level
  is found at 150, 300 and 600 dpi, in an uncompressed scan and in a JPEG
  file of quality 90. Half a level is at the limit: the print comes back
  whole in most scans at 300 and 600 dpi and in about a third at 150 dpi,
  and doubtful in the others.
- A band of 1 level must be about 3 mm deep. A band of 2 mm is doubtful.
  Closer to the measured side lie its shadow and the ripples of a JPEG
  file.
- With nothing to see at all (the bare lid itself) the print is doubtful.
- A color cast of 1.5 levels and a band with no grain are found. A band
  with more grain than the lid (1 to 2 levels) is at the limit.
- A dark print on a dark backing with no detail of its own is found from 2
  levels at 150 dpi and from 1 level at 300 dpi.
- JPEG quality 70 stores the lid in stairs of more than one level. The
  measured spread grows with them, so a band of 1 level is doubtful in
  about one scan in ten there. A band of 2 levels is found.

These limits were measured on 2026-12-02 on 1338 scans (two print sizes,
five seeds, every side). In none of them did a print come back short with
no doubt. Where every scan came back whole, the tests below ask for the
whole print and no doubt, within half a millimeter (the largest error
measured was 0.25 mm; 0.64 mm at JPEG quality 70, which keeps 1 mm). Where
the result is at the limit, they ask for "whole or doubtful".
"""

from __future__ import annotations

import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from photosplit.detect import detect_photos
from photosplit.model import PhotoBox
from synth import (PhotoSpec, make_background, make_scan)

MM = 25.4
SIDES = ("top", "bottom", "left", "right")
FULL_MM = 1.0     # "the full print within about 1 mm"
GROW_MM = 0.5     # a clean print may not grow into the empty area by more
MARGIN = 1.2      # inches of lid around the print


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def as_jpeg(pixels: np.ndarray, quality: int | None) -> np.ndarray:
    """The scan after a trip through a JPEG file. None leaves it as it is."""
    if quality is None:
        return pixels
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image).copy()


def print_frame(shape, box: PhotoBox):
    """Where each pixel lies in the frame of a print.

    Returns (u, v, share): u and v are the distances from the middle of the
    print along its width and height, share is the part of the pixel that
    lies on the paper (1 inside, 0 outside, between at the edge).
    """
    a = math.radians(box.angle)
    c, s = math.cos(a), math.sin(a)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    x, y = xx + 0.5 - box.center[0], yy + 0.5 - box.center[1]
    u, v = x * c + y * s, -x * s + y * c
    outside = np.maximum(np.abs(u) - box.width / 2, np.abs(v) - box.height / 2)
    return u, v, np.clip(0.5 - outside, 0.0, 1.0)


def depth_from(side: str, u, v, box: PhotoBox):
    """Distance of each pixel from one side of a print, counted inward."""
    return {"top": v + box.height / 2, "bottom": box.height / 2 - v,
            "left": u + box.width / 2, "right": box.width / 2 - u}[side]


def lid_like(lid: np.ndarray, share: np.ndarray, kind: str, amount: float, dpi: float,
             seed: int) -> np.ndarray:
    """What a part of a print looks like that is the lid with one small change.

    lid: the bare lid of the scan, as float. share: the part of each pixel
    that lies on the paper. kind: "brightness" adds `amount` levels.
    "cast" adds `amount` levels to red and takes half of it off green and
    blue each, so the brightness stays. "grain" adds noise of `amount`
    levels to the lid's own noise. "smooth" takes the lid's noise away
    (amount is not used). The mean stays the lid's in both.
    """
    on = share[:, :, None]
    if kind == "brightness":
        return lid + amount * on
    if kind == "cast":
        return lid + np.array([amount * 2 / 3, -amount / 3, -amount / 3], np.float32) * on
    rng = np.random.default_rng([seed, 4711])
    if kind == "grain":
        return lid + rng.standard_normal(lid.shape[:2] + (1,)).astype(np.float32) * amount * on
    if kind == "smooth":
        flat = cv2.GaussianBlur(lid, (0, 0), 1.5 * dpi / MM)
        return lid + (flat - lid) * on
    raise ValueError(kind)


def one_print(size, dpi, *, background="light", angle=2.0, seed=1, picture="scene"):
    """A scan with one print and no shadow line.

    Returns (pixels as float, true box, the bare lid of this scan as float).
    """
    canvas = (size[0] + 2 * MARGIN, size[1] + 2 * MARGIN)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle, picture=picture)
    pixels, truth = make_scan([spec], canvas_inches=canvas, dpi=dpi, background=background,
                              shadow=False, seed=seed)
    lid = make_background(pixels.shape[1], pixels.shape[0], background, seed)
    return pixels.astype(np.float32), truth[0], lid


def finish(pixels: np.ndarray, quality: int | None) -> np.ndarray:
    return as_jpeg(np.clip(pixels + 0.5, 0, 255).astype(np.uint8), quality)


def band_scan(size, dpi, bands: dict, kind="brightness", amount=1.0, *, quality=None,
              background="light", angle=2.0, seed=1):
    """A print whose picture is like the lid in a band along some sides.

    bands: side name to depth in mm. Returns (pixels, true box).
    """
    pixels, truth, lid = one_print(size, dpi, background=background, angle=angle, seed=seed)
    u, v, share = print_frame(pixels.shape, truth)
    cover = np.zeros(pixels.shape[:2], np.float32)
    for side, depth_mm in bands.items():
        depth = depth_mm / MM * dpi
        cover = np.maximum(cover, np.clip(0.5 + depth - depth_from(side, u, v, truth), 0.0, 1.0))
    band = lid_like(lid, share, kind, amount, dpi, seed)
    out = pixels * (1.0 - cover[:, :, None]) + band * cover[:, :, None]
    return finish(out, quality), truth


def border_scan(size, dpi, amount, *, border_mm=5.0, quality=None, angle=2.0, seed=1):
    """A print with a white border that is `amount` levels off the lid."""
    pixels, truth, lid = one_print(size, dpi, angle=angle, seed=seed)
    u, v, share = print_frame(pixels.shape, truth)
    inward = np.minimum(truth.width / 2 - np.abs(u), truth.height / 2 - np.abs(v))
    cover = np.clip(0.5 + border_mm / MM * dpi - inward, 0.0, 1.0)[:, :, None]
    out = pixels * (1.0 - cover) + lid_like(lid, share, "brightness", amount, dpi, seed) * cover
    return finish(out, quality), truth


def dark_print_scan(size, dpi, kind, amount, *, quality=None, angle=2.0, seed=1):
    """A print with no detail on a dark backing: the backing with one small change."""
    pixels, truth, lid = one_print(size, dpi, background="dark", angle=angle, seed=seed)
    _, _, share = print_frame(pixels.shape, truth)
    return finish(lid_like(lid, share, kind, amount, dpi, seed), quality), truth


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
    assert len(result.photos) == 1, [(p.width, p.height) for p in result.photos]
    return result.photos[0]


def assert_full_without_doubt(photo: PhotoBox, truth: PhotoBox, dpi, limit_mm: float = FULL_MM):
    loss = side_loss_mm(photo, truth, dpi)
    assert photo.doubts == [], (photo.doubts, loss)
    assert max(abs(x) for x in loss.values()) <= limit_mm, loss


def assert_full_or_doubtful(photo: PhotoBox, truth: PhotoBox, dpi):
    """Never a clean result with a part missing."""
    if photo.doubts:
        return
    loss = side_loss_mm(photo, truth, dpi)
    assert max(abs(x) for x in loss.values()) <= FULL_MM, (loss, photo.warnings)


# ---------------------------------------------------------------------------
# A wide soft shadow beside a print is not part of the print
# ---------------------------------------------------------------------------


def _with_soft_shadow(pixels, truth, dpi, offset_in=0.05, sigma_in=0.08, depth=8.0):
    """Darken the lid below and right of each print, as a curled print does."""
    import cv2
    out = pixels.astype(np.float32)
    h, w = out.shape[:2]
    for box in truth:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, (box.corners() + dpi * offset_in).astype(np.int32), 1)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), dpi * sigma_in)
        out -= (mask * depth)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("dpi", [150, 300])
@pytest.mark.parametrize("size", [(4, 6), (5, 4), (5, 3.5)])
def test_wide_soft_shadow_does_not_grow_the_box(dpi, size):
    """The shadow is blurred over about 2 mm and darker than the lid for
    several millimeters. Without the shadow test in _model_sides the box
    grew by about 6 mm into it at 150 dpi. For a print of a size the
    program does not list, the size check would not notice that."""
    from synth import PhotoSpec, make_scan
    specs = [PhotoSpec(center_inches=(3.5, 4.5), size_inches=size, angle=3.0),
             PhotoSpec(center_inches=(7.5, 11.5), size_inches=(6, 4), angle=-2.0)]
    pixels, truth = make_scan(specs, canvas_inches=(11.7, 16.5), dpi=dpi, seed=1004)
    pixels = _with_soft_shadow(pixels, truth, dpi)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 2
    for photo, box in zip(result.photos, truth):
        error = max(np.min(np.linalg.norm(box.corners() - c, axis=1)) for c in photo.corners())
        assert error <= 0.5 / 25.4 * dpi, (photo, error)
        assert photo.doubts == []


# ---------------------------------------------------------------------------
# A part of the print that differs from the lid by a level or two
# ---------------------------------------------------------------------------

SEEDS = (1, 2, 3)
PRINTS = [(6, 4), (5, 7)]
TIGHT_MM = 0.5    # see the text at the top: the measured error is 0.25 mm


def side_for(*numbers) -> str:
    """A side of the print, so that the cases of a test cover all four."""
    return SIDES[int(sum(numbers)) % 4]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("quality", [None, 90])
@pytest.mark.parametrize("dpi", [150, 300])
@pytest.mark.parametrize("size", PRINTS)
def test_band_one_level_brighter_than_the_lid_belongs_to_the_print(size, dpi, quality, seed):
    side = side_for(seed, dpi // 150, size[0], 0 if quality is None else 1)
    pixels, truth = band_scan(size, dpi, {side: 8.0}, "brightness", 1.0, quality=quality,
                              seed=seed)
    assert_full_without_doubt(only_photo(pixels, dpi), truth, dpi, TIGHT_MM)


@pytest.mark.parametrize("side, quality", [("top", None), ("left", 90)])
def test_band_one_level_brighter_than_the_lid_at_600_dpi(side, quality):
    pixels, truth = band_scan((6, 4), 600, {side: 8.0}, "brightness", 1.0, quality=quality,
                              seed=1)
    assert_full_without_doubt(only_photo(pixels, 600), truth, 600, TIGHT_MM)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("quality", [None, 90, 70])
@pytest.mark.parametrize("dpi", [150, 300])
def test_band_two_levels_brighter_is_found_in_a_jpeg_file_too(dpi, quality, seed):
    size = PRINTS[seed % 2]
    side = side_for(seed, dpi // 150, 0 if quality is None else quality)
    pixels, truth = band_scan(size, dpi, {side: 8.0}, "brightness", 2.0, quality=quality,
                              seed=seed)
    limit = FULL_MM if quality == 70 else TIGHT_MM
    assert_full_without_doubt(only_photo(pixels, dpi), truth, dpi, limit)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("depth_mm", [3.0, 4.0])
@pytest.mark.parametrize("dpi", [150, 300])
def test_band_three_millimeters_deep_is_enough(dpi, depth_mm, seed):
    size = PRINTS[seed % 2]
    side = side_for(seed, dpi // 150, depth_mm)
    pixels, truth = band_scan(size, dpi, {side: depth_mm}, "brightness", 1.0, seed=seed)
    assert_full_without_doubt(only_photo(pixels, dpi), truth, dpi, TIGHT_MM)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind, amount", [("cast", 1.5), ("smooth", 0.0)])
@pytest.mark.parametrize("dpi", [150, 300])
def test_band_with_a_color_cast_or_no_grain_belongs_to_the_print(dpi, kind, amount, seed):
    size = PRINTS[seed % 2]
    side = side_for(seed, dpi // 150, len(kind))
    pixels, truth = band_scan(size, dpi, {side: 8.0}, kind, amount, seed=seed)
    assert_full_without_doubt(only_photo(pixels, dpi), truth, dpi, TIGHT_MM)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount, quality", [(1.0, None), (2.0, None), (2.0, 90), (2.0, 70)])
@pytest.mark.parametrize("dpi", [150, 300])
def test_white_border_a_level_or_two_off_the_lid_is_kept(dpi, amount, quality, seed):
    """The border is the lid plus 1 or 2 levels, with no shadow line. The
    crop must keep it."""
    pixels, truth = border_scan(PRINTS[seed % 2], dpi, amount, quality=quality, seed=seed)
    limit = FULL_MM if quality == 70 else TIGHT_MM
    assert_full_without_doubt(only_photo(pixels, dpi), truth, dpi, limit)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("quality", [None, 90, 70])
@pytest.mark.parametrize("dpi", [150, 300])
def test_plain_print_with_no_shadow_line_stays_clean(dpi, quality, seed):
    """Nothing here is close to the lid. JPEG ripples must not raise a doubt."""
    pixels, truth, _ = one_print(PRINTS[seed % 2], dpi, seed=seed)
    photo = only_photo(finish(pixels, quality), dpi)
    assert_full_without_doubt(photo, truth, dpi, TIGHT_MM)


# At the limit: the whole print or a doubt, never a short print with no doubt.
AT_THE_LIMIT = [
    # kind, amount, depth of the band in mm, JPEG quality
    ("brightness", 0.5, 8.0, None),   # half a level
    ("brightness", 0.5, 8.0, 90),
    ("brightness", 1.0, 8.0, 70),     # one level under the stairs of quality 70
    ("brightness", 1.0, 2.0, None),   # a shallow band
    ("brightness", 0.0, 8.0, None),   # the bare lid itself: nothing to see
    ("grain", 1.0, 8.0, None),
    ("grain", 2.0, 8.0, None),
]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind, amount, depth_mm, quality", AT_THE_LIMIT)
@pytest.mark.parametrize("dpi", [150, 300])
def test_band_at_the_limit_is_whole_or_doubtful(dpi, kind, amount, depth_mm, quality, seed):
    size = PRINTS[seed % 2]
    side = side_for(seed, dpi // 150, depth_mm)
    pixels, truth = band_scan(size, dpi, {side: depth_mm}, kind, amount, quality=quality,
                              seed=seed)
    photo = only_photo(pixels, dpi)
    assert_full_or_doubtful(photo, truth, dpi)
    if photo.doubts:
        # The doubt excuses the band and nothing else: the other three
        # sides are plain to see, and the box does not reach past the paper.
        loss = side_loss_mm(photo, truth, dpi)
        assert loss[side] <= depth_mm + FULL_MM, loss
        assert all(abs(loss[other]) <= FULL_MM for other in SIDES if other != side), loss


@pytest.mark.parametrize("seed", SEEDS)
def test_print_with_nothing_to_see_along_a_side_is_never_clean_and_short(seed):
    """The band is the bare lid of the same scan. No pixel and no area
    shows where the paper ends, so the program cannot know. It must say so
    or give the whole print."""
    size = PRINTS[seed % 2]
    side = side_for(seed)
    pixels, truth = band_scan(size, 300, {side: 8.0}, "brightness", 0.0, quality=90, seed=seed)
    assert_full_or_doubtful(only_photo(pixels, 300), truth, 300)


@pytest.mark.parametrize("dpi, amount", [(150, 2.0), (300, 1.0), (300, 2.0)])
@pytest.mark.parametrize("seed", SEEDS[:2])
def test_dark_print_with_no_detail_on_a_dark_backing(dpi, amount, seed):
    pixels, truth = dark_print_scan(PRINTS[seed % 2], dpi, "brightness", amount, seed=seed)
    assert_full_without_doubt(only_photo(pixels, dpi), truth, dpi, TIGHT_MM)
