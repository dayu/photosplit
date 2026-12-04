"""White lid: prints that meet along a seam, and what the print sizes say.

Two prints that lie edge to edge, or with a gap too thin to cut, come back
as one photo. When the resolution is known, the photo gets a doubt when a
straight line crosses it where it would part a print of a known size off
it (detect._seam_across).

The sizes also help to judge a cut through a photo that looked like one
print. Parts that are no print size, of a photo that is one, are one
print. Parts that are all print sizes, of a photo that is none, are two
prints (detect._judge_cuts and detect._join_one_sheet).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import detect_photos
from photosplit.model import PhotoBox
from synth import PhotoSpec, lid_color, make_picture, make_scan, visible_box_error

MM = 25.4


def worst_error_mm(result, truth, shape, dpi) -> float:
    if len(result.photos) != len(truth):
        return math.inf
    left = list(truth)
    worst = 0.0
    for found in result.photos:
        expected = min(left, key=lambda t: math.dist(t.center, found.center))
        left.remove(expected)
        worst = max(worst, visible_box_error(found, expected, shape))
    return worst / dpi * MM


def row_of_two(sizes, gap_mm, dpi, kinds, lid_level, seed=4):
    """Two prints in one row, tops in line, gap_mm apart."""
    (w1, h1), (w2, h2) = sizes
    margin = 15 / MM
    top = margin + max(h1, h2) / 2
    specs = [PhotoSpec((margin + w1 / 2, top), (w1, h1), 0.0, picture=kinds[0]),
             PhotoSpec((margin + w1 + gap_mm / MM + w2 / 2, top), (w2, h2), 0.0,
                       picture=kinds[1])]
    canvas = (2 * margin + w1 + w2 + gap_mm / MM, 2 * margin + max(h1, h2))
    return make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed, shadow=0.3,
                     lid_level=lid_level)


def two_halves(dpi, split_inches, size=(5.0, 3.5), levels=(90.0, 150.0), seed=0, line=True):
    """A flat print on a lid, darker left of split_inches and lighter right of it.

    line: a light paper edge 0.25 mm wide where the two halves meet.
    """
    rng = np.random.default_rng(seed)
    margin = int(0.5 * dpi)
    w, h = int(size[0] * dpi), int(size[1] * dpi)
    image = np.full((h + 2 * margin, w + 2 * margin), 236.0, np.float32)
    split = margin + int(split_inches * dpi)
    image[margin:margin + h, margin:split] = levels[0]
    image[margin:margin + h, split:margin + w] = levels[1]
    if line:
        image[margin:margin + h, split:split + max(1, round(0.25 / MM * dpi))] = 215.0
    image += rng.normal(0, 3.0, image.shape).astype(np.float32)
    pixels = np.repeat(np.clip(image, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    box = PhotoBox(center=(margin + w / 2, margin + h / 2), width=float(w), height=float(h),
                   angle=0.0)
    return pixels, box


def test_exact_print_size():
    dpi = 300.0
    assert detect._print_size_exact(3.5 * dpi, 5.0 * dpi, dpi)
    assert detect._print_size_exact(6.0 * dpi + 5, 4.0 * dpi - 5, dpi)
    # 10 x 15 cm and 9 x 13 cm are print sizes too.
    assert detect._print_size_exact(10 / 2.54 * dpi, 15 / 2.54 * dpi, dpi)
    assert detect._print_size_exact(9 / 2.54 * dpi, 13 / 2.54 * dpi, dpi)
    # 3 mm off, and two 3.5x5 prints 4 mm apart.
    assert not detect._print_size_exact(4.0 * dpi, 6.0 * dpi + 3 / MM * dpi, dpi)
    assert not detect._print_size_exact((7.0 + 4 / MM) * dpi, 5.0 * dpi, dpi)
    assert not detect._print_size_exact(3.0 * dpi, 5.0 * dpi, dpi)


@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_seam_is_looked_for_where_a_print_size_ends(dpi):
    """A thin straight line, at the same place in mm at every resolution."""
    # 2.5 inches parts a 5x3.5 photo into two 2.5x3.5 prints.
    pixels, box = two_halves(dpi, 2.5)
    assert detect._seam_across(pixels, box, float(dpi))
    # 3.5 inches parts a 3.5x3.5 print off, and leaves 1.5 inches: too narrow.
    pixels, box = two_halves(dpi, 3.5)
    assert not detect._seam_across(pixels, box, float(dpi))
    # 2 inches leaves 2x3.5 and 3x3.5: no print size.
    pixels, box = two_halves(dpi, 2.0)
    assert not detect._seam_across(pixels, box, float(dpi))
    # A step in brightness with no line, as a horizon.
    pixels, box = two_halves(dpi, 2.5, line=False)
    assert not detect._seam_across(pixels, box, float(dpi))


def test_seam_that_is_not_straight_does_not_count():
    """A thin line that moves by 3 mm every half inch, as a line in a picture can."""
    dpi = 300
    pixels, box = two_halves(dpi, 2.5, levels=(120.0, 120.0), line=False)
    margin, step, band = int(0.5 * dpi), int(3 / MM * dpi), int(0.5 * dpi)
    for index, row in enumerate(range(margin, margin + int(3.5 * dpi), band)):
        split = margin + int(2.5 * dpi) + (step if index % 2 else -step)
        pixels[row:row + band, split:split + 3] = 215
    assert not detect._seam_across(pixels, box, float(dpi))


@pytest.mark.parametrize("gap_mm", [0.0, 0.3])
@pytest.mark.parametrize(("sizes", "kinds", "lid_level", "dpi"), [
    # Joint outline 6.5x5: no print size, and 3x5 is no known print.
    (((3.5, 5), (3, 5)), ("scene", "dark"), 236, 150),
    # Joint outline 4x9: a 4x6 and a 4x3 print stacked.
    (((6, 4), (3, 4)), ("dark", "scene"), 246, 150),
    # A 5x7 print and half of one: joint outline 5x10.5.
    (((7, 5), (3.5, 5)), ("scene", "dark"), 228, 150),
    (((3.5, 5), (3.5, 5)), ("dark", "scene"), 240, 300),
    (((2.5, 3.5), (2.5, 3.5)), ("scene", "dark"), 252, 300),
])
def test_prints_that_meet_are_never_one_photo_without_a_doubt(gap_mm, sizes, kinds,
                                                              lid_level, dpi):
    pixels, truth = row_of_two(sizes, gap_mm, dpi, kinds, lid_level)
    if gap_mm == 0.0:
        # Prints that lie edge to edge show their paper edges as a thin line.
        for box in truth:
            cv2.polylines(pixels, [np.round(box.corners()).astype(np.int32)], True,
                          (208, 203, 198), 1, cv2.LINE_AA)
    result = detect_photos(pixels, dpi)
    if worst_error_mm(result, truth, pixels.shape, dpi) > 1.0:
        assert result.doubtful, [(p.width / dpi, p.height / dpi) for p in result.photos]


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("kind", ["scene", "sky", "dark"])
@pytest.mark.parametrize("size", [(5, 7), (3.5, 5), (4, 6), (6, 4)])
def test_single_print_has_no_seam_doubt(size, kind, seed):
    """The drawn scene has a straight horizon across the whole picture, near the middle."""
    margin = 15 / MM
    pixels, truth = make_scan([PhotoSpec((margin + size[0] / 2, margin + size[1] / 2), size,
                                         0.6, picture=kind)],
                              canvas_inches=(2 * margin + size[0], 2 * margin + size[1]),
                              dpi=150, seed=seed, shadow=0.3)
    result = detect_photos(pixels, 150)
    assert worst_error_mm(result, truth, pixels.shape, 150) <= 1.0
    assert all(detect.DOUBT_GAP_INSIDE not in photo.doubts for photo in result.photos)


@pytest.mark.parametrize(("size", "place", "down", "dpi", "lid_level"), [
    ((6, 4), 0.3, False, 300, 236),
    ((4, 6), 0.25, False, 150, 244),
    ((7, 5), 0.3, True, 150, 230),
    ((5, 3.5), 0.35, True, 300, 250),
])
def test_stripe_that_leaves_no_print_size_keeps_the_print_whole(size, place, down, dpi,
                                                                 lid_level):
    """A lid-colored stripe 2 mm wide, away from the middle of the print."""
    w, h = int(size[0] * dpi), int(size[1] * dpi)
    picture = make_picture(w, h, "scene", 6).astype(np.float32)
    wide = int(round(2 / MM * dpi))
    color = np.array(lid_color("light", lid_level))
    if down:
        x = int(w * place)
        picture[:, x:x + wide] = color
    else:
        y = int(h * place)
        picture[y:y + wide, :] = color
    margin = 15 / MM
    pixels, truth = make_scan([PhotoSpec((margin + size[0] / 2, margin + size[1] / 2), size,
                                         0.0, picture=np.clip(picture, 0, 255).astype(np.uint8))],
                              canvas_inches=(2 * margin + size[0], 2 * margin + size[1]),
                              dpi=dpi, seed=3, shadow=0.6, lid_level=lid_level)
    result = detect_photos(pixels, dpi)
    assert worst_error_mm(result, truth, pixels.shape, dpi) <= 1.0, [
        (p.width / dpi, p.height / dpi, p.doubts) for p in result.photos]
    assert not result.doubtful, [p.doubts for p in result.photos]
