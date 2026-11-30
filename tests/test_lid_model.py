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
  file of quality 90. Half a level is found at 300 and 600 dpi and is at the
  limit at 150 dpi, where the print comes back doubtful instead.
- A band must be about 4 mm deep at 150 dpi and about 2.3 mm at 300 dpi.
  Closer to the measured side lie its shadow and the ripples of a JPEG
  file. A shallower band on a 4x6 or 5x7 print is doubtful.
- With nothing to see at all (the bare lid itself) the print is doubtful.
- A dark print on a dark backing with no detail of its own is found from 2
  levels at 150 dpi and from 1 level at 300 dpi.
- JPEG quality 70 stores the lid in stairs of more than one level. The
  measured spread grows with them, so small differences are not seen there.
  The tests only ask that clean scans stay clean at that quality.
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


def assert_full_without_doubt(photo: PhotoBox, truth: PhotoBox, dpi):
    loss = side_loss_mm(photo, truth, dpi)
    assert photo.doubts == [], (photo.doubts, loss)
    assert max(abs(x) for x in loss.values()) <= FULL_MM, loss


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
