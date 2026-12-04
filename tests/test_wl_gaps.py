"""White lid: a gap between two prints, or a stripe in one picture?

The gap search takes a straight strip of lid color for a gap. A print can
hold such a strip itself: a white divider between two pictures on one
sheet, a fence, a frame. The program tells the two apart by the paper
edges (detect._two_sheets):

- Two sheets rarely line up. The outline has a step where the gap ends,
  or the gap is wider at one end.
- A paper edge casts a thin shadow onto the lid. It runs on across the end
  of a stripe in a picture, and stops at the end of a gap.
- Lid between two sheets is not lighter than the lid around them.
- When the paper edges do not tell, one picture that runs on across the
  strip does.

The tests here use several lid levels, resolutions, sizes and tilts. None
of the limits in detect.py is fitted to one of these scans.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import detect_photos
from photosplit.model import DetectResult, PhotoBox
from synth import PhotoSpec, lid_color, make_picture, make_scan, visible_box_error

MM = 25.4


def striped_print(size, dpi, width_mm, color, down=True, place=0.5, kind="scene", seed=3,
                  cross=False) -> np.ndarray:
    """A picture with a straight stripe from one paper edge to the other."""
    w, h = int(size[0] * dpi), int(size[1] * dpi)
    picture = make_picture(w, h, kind, seed).astype(np.float32)
    rng = np.random.default_rng(seed)
    wide = max(1, int(round(width_mm / MM * dpi)))
    if down or cross:
        x = int(w * place - wide / 2)
        picture[:, x:x + wide] = np.asarray(color) + rng.normal(0, 1.2, (h, wide, 3))
    if not down or cross:
        y = int(h * place - wide / 2)
        picture[y:y + wide, :] = np.asarray(color) + rng.normal(0, 1.2, (wide, w, 3))
    return np.clip(picture, 0, 255).astype(np.uint8)


def one_print(picture, size, dpi, tilt=0.0, lid_level=None, shadow=0.6, seed=3):
    margin = 15 / MM + max(size) * math.sin(math.radians(abs(tilt)))
    return make_scan([PhotoSpec((margin + size[0] / 2, margin + size[1] / 2), size, tilt,
                                picture=picture)],
                     canvas_inches=(2 * margin + size[0], 2 * margin + size[1]), dpi=dpi,
                     seed=seed, shadow=shadow, lid_level=lid_level)


def side_by_side(sizes, gap_mm, dpi, tilts=(0.0, 0.0), shift_mm=0.0, kinds=("scene", "dark"),
                 lid_level=None, shadow=0.6, seed=2, third=None):
    """Two prints next to each other, gap_mm apart where they are closest."""
    (w1, h1), (w2, h2) = sizes
    margin = 15 / MM + 0.2
    lean = max(h1, h2) * math.sin(math.radians(abs(tilts[1] - tilts[0]))) / 2
    top = margin + max(h1, h2) / 2
    specs = [PhotoSpec((margin + w1 / 2, top), (w1, h1), tilts[0], picture=kinds[0]),
             PhotoSpec((margin + w1 + gap_mm / MM + lean + w2 / 2, top + shift_mm / MM),
                       (w2, h2), tilts[1], picture=kinds[1])]
    right = margin + w1 + gap_mm / MM + lean + w2
    if third is not None:
        # One more print to the right, third mm away.
        specs.append(PhotoSpec((right + third / MM + 2.0, top), (4, 6), 0.0, picture="scene"))
        right += third / MM + 4.0
    canvas = (right + margin, 2 * margin + max(h1, h2, 6 if third is not None else 0)
              + abs(shift_mm) / MM)
    return make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed, shadow=shadow,
                     lid_level=lid_level)


def worst_error_mm(result: DetectResult, truth: list[PhotoBox], shape, dpi) -> float:
    """Largest distance between a found photo and its print, or inf for a wrong count."""
    if len(result.photos) != len(truth):
        return math.inf
    left = list(truth)
    worst = 0.0
    for found in result.photos:
        expected = min(left, key=lambda t: math.dist(t.center, found.center))
        left.remove(expected)
        worst = max(worst, visible_box_error(found, expected, shape))
    return worst / dpi * MM


def paper_white():
    return (250.0, 250.0, 246.0)


# ---------------------------------------------------------------------------
# One print with a stripe stays whole
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width_mm", [1.0, 2.0, 4.0])
@pytest.mark.parametrize(("size", "down", "tilt", "lid_level", "dpi", "color"), [
    ((6, 4), True, 0.0, 236, 150, "lid"),
    ((6, 4), False, 1.5, 228, 150, "white"),
    ((7, 5), True, 1.5, 244, 150, "lid"),
    ((5, 3.5), False, 0.0, 236, 150, "lighter"),
    ((4, 6), False, -2.0, 250, 150, "lid"),
    ((6, 4), True, 0.8, 232, 300, "lid"),
    ((5, 3.5), True, 0.0, 240, 300, "white"),
])
def test_print_with_a_straight_stripe_stays_whole(width_mm, size, down, tilt, lid_level, dpi,
                                                  color):
    """A divider 1 to 4 mm wide, in the lid color or lighter, on any lid."""
    lid = np.array(lid_color("light", lid_level))
    stripe = {"lid": lid, "white": np.maximum(paper_white(), lid + 6.0),
              "lighter": lid + 6.0}[color]
    picture = striped_print(size, dpi, width_mm, stripe, down)
    pixels, truth = one_print(picture, size, dpi, tilt, lid_level)
    result = detect_photos(pixels, dpi)
    assert worst_error_mm(result, truth, pixels.shape, dpi) <= 1.0, [
        (p.width / dpi, p.height / dpi, p.doubts) for p in result.photos]
    assert not result.doubtful, [p.doubts for p in result.photos]


@pytest.mark.parametrize("dpi", [150, None])
@pytest.mark.parametrize("width_mm", [0.5, 1.0, 2.0])
def test_stripe_darker_than_the_lid_is_never_cut_without_a_doubt(width_mm, dpi):
    """A stripe a little darker than the lid looks like lid in a shadow.

    The picture runs on across it, so the print stays whole. Should it be
    cut after all, the parts must carry a doubt.
    """
    lid = np.array(lid_color("light", 236))
    picture = striped_print((6, 4), 150, width_mm, lid - 8.0)
    pixels, truth = one_print(picture, (6, 4), 150, 1.5, 236)
    result = detect_photos(pixels, dpi)
    if len(result.photos) != 1:
        assert all(photo.doubts for photo in result.photos)
    else:
        assert worst_error_mm(result, truth, pixels.shape, 150) <= 1.0


@pytest.mark.parametrize(("width_mm", "color"), [(3.0, "white"), (4.0, "lid"), (8.0, "lid")])
def test_collage_cross_and_broad_divider_stay_whole(width_mm, color):
    """Four pictures on one sheet, and two pictures with a broad divider.

    A lid-colored divider of 4 mm and more parts the print already in the
    first look. The parts are joined again, because the shadow of the
    paper edge runs on across both ends of the divider.
    """
    lid = np.array(lid_color("light", 236))
    stripe = lid if color == "lid" else np.array(paper_white())
    picture = striped_print((7, 5), 150, width_mm, stripe, cross=width_mm < 8.0)
    pixels, truth = one_print(picture, (7, 5), 150, 0.7, 236, shadow=1.0)
    result = detect_photos(pixels, 150)
    assert worst_error_mm(result, truth, pixels.shape, 150) <= 1.0, [
        (p.width / 150, p.height / 150, p.doubts) for p in result.photos]
    assert not result.doubtful


def test_thin_light_line_in_a_big_print_is_not_a_gap():
    """A line lighter than the lid and than the picture on both sides."""
    picture = make_picture(1200, 1500, "scene", 3)
    picture[700:703] = 252
    pixels, truth = one_print(picture, (8, 10), 150, 1.0, 236)
    result = detect_photos(pixels, 150)
    assert worst_error_mm(result, truth, pixels.shape, 150) <= 1.0
    assert not result.doubtful


# ---------------------------------------------------------------------------
# Two prints are not joined without a doubt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("sizes", "gap_mm", "tilts", "shift_mm", "lid_level", "dpi"), [
    # The outline of one 5x7 print, with a wedge-shaped gap.
    (((3.5, 5), (3.5, 5)), 0.5, (0.0, 0.5), 0.0, 236, 150),
    (((3.5, 5), (3.5, 5)), 1.0, (0.3, -0.4), 0.0, 228, 150),
    # Two wallets: the outline of one 3.5x5 print, one of them 1 mm lower.
    (((2.5, 3.5), (2.5, 3.5)), 0.7, (0.0, 0.0), 1.0, 244, 150),
    # Prints of different sizes close together.
    (((3.5, 5), (3, 5)), 0.5, (0.0, 0.3), 0.0, 236, 150),
    (((3.5, 5), (3, 5)), 1.0, (0.0, 0.0), 0.8, 250, 150),
    (((3.5, 5), (3.5, 5)), 1.0, (0.0, 0.5), 0.0, 240, 300),
])
def test_close_prints_that_do_not_line_up_are_two_photos(sizes, gap_mm, tilts, shift_mm,
                                                         lid_level, dpi):
    """A step in the outline or a wedge-shaped gap says two sheets."""
    pixels, truth = side_by_side(sizes, gap_mm, dpi, tilts, shift_mm, lid_level=lid_level)
    result = detect_photos(pixels, dpi)
    assert worst_error_mm(result, truth, pixels.shape, dpi) <= 1.0, [
        (p.width / dpi, p.height / dpi, p.doubts) for p in result.photos]


@pytest.mark.parametrize("gap_mm", [0.0, 0.3, 0.6, 1.0, 2.0])
@pytest.mark.parametrize(("sizes", "kinds", "lid_level"), [
    (((3.5, 5), (3.5, 5)), ("scene", "dark"), 236),
    (((2.5, 3.5), (2.5, 3.5)), ("dark", "scene"), 246),
    (((3.5, 5), (3.5, 5)), ("sky", "scene"), 236),
    (((3, 4), (3, 4)), ("scene", "sky"), 228),
])
def test_two_prints_that_line_up_are_never_one_photo_without_a_doubt(gap_mm, sizes, kinds,
                                                                     lid_level):
    """Two prints in one line, with the outline of one larger print.

    Nothing in the outline tells them apart. They come back as two photos,
    or the result is doubtful.

    A print with a pale sky that lies edge to edge with its neighbour, with
    no lid between them, is checked too. On the code of 2026-12-02 the seam
    next to the sky is not found there, and the two come back as one photo
    without a doubt. That is the worst kind of fault, so it fails here.
    """
    pixels, truth = side_by_side(sizes, gap_mm, 150, kinds=kinds, lid_level=lid_level)
    if gap_mm == 0.0:
        # Prints that lie edge to edge show their paper edges as a thin line.
        for box in truth:
            cv2.polylines(pixels, [np.round(box.corners()).astype(np.int32)], True,
                          (208, 203, 198), 1, cv2.LINE_AA)
    result = detect_photos(pixels, 150)
    if worst_error_mm(result, truth, pixels.shape, 150) > 1.0:
        assert result.doubtful, [(p.width / 150, p.height / 150) for p in result.photos]


@pytest.mark.parametrize("third_mm", [2.0, 4.0, 8.0])
def test_seam_is_cut_with_another_photo_close_by(third_mm):
    """Two 4x6 prints edge to edge, and a third print a few mm away.

    The third print is found without a doubt. That must not keep the seam
    between the first two from being cut.
    """
    pixels, truth = side_by_side(((4, 6), (4, 6)), 0.0, 150, third=third_mm)
    for box in truth[:2]:
        cv2.polylines(pixels, [np.round(box.corners()).astype(np.int32)], True,
                      (208, 203, 198), 1, cv2.LINE_AA)
    result = detect_photos(pixels, 150)
    assert worst_error_mm(result, truth, pixels.shape, 150) <= 1.0, [
        (p.width / 150, p.height / 150, p.doubts) for p in result.photos]


@pytest.mark.parametrize(("gap_mm", "lid_level", "shadow", "dpi"), [
    (2.0, 236, 1.0, 150), (3.0, 228, 0.6, 150), (4.0, 246, 1.0, 150), (2.0, 236, 1.0, 300)])
def test_prints_in_one_line_with_an_open_gap_are_two_photos_without_a_doubt(gap_mm, lid_level,
                                                                            shadow, dpi):
    """The shadow of the paper edge stops at the end of the gap."""
    pixels, truth = side_by_side(((3.5, 5), (3.5, 5)), gap_mm, dpi, lid_level=lid_level,
                                 shadow=shadow)
    result = detect_photos(pixels, dpi)
    assert worst_error_mm(result, truth, pixels.shape, dpi) <= 1.0
    assert not result.doubtful, [p.doubts for p in result.photos]


# ---------------------------------------------------------------------------
# The parts of the check
# ---------------------------------------------------------------------------


def lid_with_shadows(shape, dpi, boxes, sides, depth=25.0, width_mm=0.6, level=236.0, seed=0):
    """A noisy lid, with a paper-edge shadow outside the chosen sides of each box.

    boxes: (x0, y0, x1, y1) of upright prints in pixels, drawn in a flat
    color. sides: for each box the sides that cast a shadow, out of "top",
    "bottom", "left", "right". tests/synth.py draws a shadow on all four
    sides, so the scan is built here.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    image = np.full((h, w), level, np.float32)
    reach = width_mm / MM * dpi
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    for (x0, y0, x1, y1), with_shadow in zip(boxes, sides):
        inside_x = (xx >= x0) & (xx <= x1)
        inside_y = (yy >= y0) & (yy <= y1)
        for side in with_shadow:
            away, along = {"top": (y0 - yy, inside_x), "bottom": (yy - y1, inside_x),
                           "left": (x0 - xx, inside_y), "right": (xx - x1, inside_y)}[side]
            fall = np.clip(1.0 - away / reach, 0.0, 1.0)
            image -= np.where((away > 0) & along, depth * fall * fall, 0.0)
    image += rng.normal(0, 1.2, (h, w)).astype(np.float32)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        image[int(y0):int(y1), int(x0):int(x1)] = 90.0 + 60.0 * (index % 2)
    return np.repeat(np.clip(image, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


def upright(x0, y0, x1, y1) -> PhotoBox:
    return PhotoBox(center=((x0 + x1) / 2, (y0 + y1) / 2), width=x1 - x0, height=y1 - y0,
                    angle=0.0)


@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("gap_mm", [2.0, 4.0])
def test_end_of_a_gap_is_open_and_end_of_a_stripe_is_closed(dpi, gap_mm):
    """The same sizes in mm give the same answer at every resolution."""
    s = dpi / MM
    gap = round(gap_mm * s)
    x0, y0, wide, tall = round(15 * s), round(15 * s), round(40 * s), round(60 * s)
    left = (x0, y0, x0 + wide, y0 + tall)
    right = (x0 + wide + gap, y0, x0 + 2 * wide + gap, y0 + tall)
    shape = (y0 * 2 + tall, x0 * 2 + 2 * wide + gap)
    a, b = upright(*left), upright(*right)
    # Two sheets: each casts its own shadow at the bottom, none in the gap.
    two = lid_with_shadows(shape, dpi, [left, right], [("bottom",), ("bottom",)])
    assert detect._two_sheets(two, a, b, [], float(dpi)) == "two"
    # One sheet with a lid-colored stripe: the shadow runs on below the stripe.
    whole = (left[0], y0, right[2], y0 + tall)
    one = lid_with_shadows(shape, dpi, [whole], [("bottom",)])
    one[y0:y0 + tall, left[2]:right[0]] = one[:tall, :gap]
    assert detect._two_sheets(one, a, b, [], float(dpi)) == "one"
    # No shadow at either end: the paper edges tell nothing, and the two
    # pictures differ.
    bare = lid_with_shadows(shape, dpi, [left, right], [(), ()])
    assert detect._two_sheets(bare, a, b, [], float(dpi)) == "unclear"


def test_a_step_in_the_outline_or_a_wedge_says_two_sheets():
    dpi, s = 300, 300 / MM
    left = (200, 200, 200 + round(40 * s), 200 + round(60 * s))
    shape = (1200, 1500)
    for shift_mm, turn in ((0.8, 0.0), (0.0, 0.5)):
        right = (left[2] + 4, 200 + shift_mm * s, left[2] + 4 + round(40 * s),
                 200 + shift_mm * s + round(60 * s))
        a, b = upright(*left), upright(*right)
        b.angle = turn
        pixels = lid_with_shadows(shape, dpi, [left], [()])
        # Only the outline says two sheets here: no end was seen open.
        assert detect._two_sheets(pixels, a, b, [], float(dpi)) == "step"
    # In one line, edge to edge, with different pictures: nothing tells.
    right = (left[2] + 1, 200, left[2] + 1 + round(40 * s), 200 + round(60 * s))
    pixels = lid_with_shadows(shape, dpi, [left, right], [(), ()])
    assert detect._two_sheets(pixels, upright(*left), upright(*right), [], float(dpi)) in (
        "unclear", "unknown")
    # Far apart: not neighbours.
    far = upright(left[2] + 30 * s, 200, left[2] + 70 * s, 200 + 60 * s)
    assert detect._two_sheets(pixels, upright(*left), far, [], float(dpi)) is None


def test_strip_lighter_than_the_lid_is_not_a_gap():
    """Paper white between two parts, lighter than the lid at both ends."""
    dpi, s = 300, 300 / MM
    gap = round(2 * s)
    left = (200, 200, 200 + round(40 * s), 200 + round(60 * s))
    right = (left[2] + gap, 200, left[2] + gap + round(40 * s), left[3])
    pixels = lid_with_shadows((1200, 1500), dpi, [left, right], [(), ()], level=232.0)
    pixels[left[1]:left[3], left[2]:right[0]] = 250
    assert detect._two_sheets(pixels, upright(*left), upright(*right), [], float(dpi)) == "one"
    # Two prints with white borders and lid between the borders are not
    # one sheet: the light strip has a darker line in it.
    middle = (left[2] + right[0]) // 2
    pixels[left[1]:left[3], middle - 2:middle + 2] = 215
    assert detect._two_sheets(pixels, upright(*left), upright(*right), [], float(dpi)) != "one"


def test_one_picture_on_both_sides_of_a_thin_line():
    picture = make_picture(900, 600, "scene", 5)
    pixels, truth = one_print(picture, (6, 4), 150, 0.0, 236)
    box = truth[0]
    x, y0, y1 = box.center[0], box.center[1] - box.height / 2, box.center[1] + box.height / 2
    own, far, outward = np.array([x, y0]), np.array([x, y1]), np.array([1.0, 0.0])
    assert detect._same_picture(pixels, own, far, outward, [0.0, 0.0], 150.0)
    # Another picture on the right half.
    other = make_picture(900, 600, "dark", 7)
    half = pixels.copy()
    scan2, _ = one_print(other, (6, 4), 150, 0.0, 236)
    half[:, int(x):] = scan2[:, int(x):]
    assert not detect._same_picture(half, own, far, outward, [0.0, 0.0], 150.0)


def test_doubts_from_the_check_count_in_the_choice_between_the_looks():
    def result(*doubt_lists):
        return DetectResult(photos=[PhotoBox(center=(0.0, 0.0), width=10.0, height=10.0,
                                             angle=0.0, doubts=list(d)) for d in doubt_lists])
    whole = result([detect.DOUBT_GAP_INSIDE])
    parts = result([detect.DOUBT_MAY_BE_ONE], [detect.DOUBT_MAY_BE_ONE])
    assert detect.DOUBT_GAP_INSIDE in detect.JOINED_DOUBTS
    # Parts with a doubt stand better than a whole that may be two photos.
    assert detect._standing(parts) > detect._standing(whole)
    # A sound whole stands better than parts with a doubt.
    assert detect._standing(result([])) > detect._standing(parts)


def test_joined_box_covers_both_parts():
    a = PhotoBox(center=(100.0, 100.0), width=100.0, height=200.0, angle=0.0,
                 doubts=[detect.DOUBT_TOUCHES_BORDER])
    b = PhotoBox(center=(210.0, 100.0), width=100.0, height=200.0, angle=0.0)
    whole = detect._joined_box(a, b, None)
    assert whole.center == pytest.approx((155.0, 100.0))
    assert (whole.width, whole.height) == pytest.approx((210.0, 200.0))
    assert whole.doubts == [detect.DOUBT_TOUCHES_BORDER]
    assert detect.WARN_SIZE_SKIPPED in whole.warnings
