"""Prints that lie close together: gaps of about 1 mm, or none.

Two real scans from a user started this: five 3.5x5 prints filling the
glass, edge to edge, running off three edges of the scan. The program
found one region for all five. The tests here cover the general case, not
those two files: other layouts, a gray lid, a lid that shows nowhere along
the scan edges, a block of prints lying at an angle, and photos that must
not be cut although a straight line runs across them.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import detect_photos
from photosplit.model import DetectResult, PhotoBox
from synth import PhotoSpec, make_picture, make_scan, visible_box_error

DPI = 150
MM = 25.4
# Distance allowed between visible print footprints, in pixels: half a
# millimeter. Measured on 2026-12-02 over seven seeds: 1.0 px for packed
# prints, 1.5 px at a gap of half a millimeter, 1.9 px along a drawn seam.
EDGE_TOLERANCE_PX = 0.5 * DPI / MM


def packed_prints(gap: float = 0.06, left_tilt: float = -1.0, right_tilt: float = -0.6,
                  origin: float = -0.03) -> list[PhotoSpec]:
    """Three 5x3.5 prints down the left, two 3.5x5 prints down the right.

    gap: inches of lid between neighbours. The prints are tilted, so the
    gap is a little wider or narrower at their ends. origin: where the top
    left print starts; below 0 the prints run off the scan.
    """
    w, h = 5.0, 3.5
    left_x = origin + w / 2
    lefts = [PhotoSpec((left_x, origin + h / 2 + i * (h + gap)), (w, h), left_tilt,
                       picture="dark" if i else "scene")
             for i in range(3)]
    right_x = left_x + w / 2 + 0.03 + gap + h / 2
    rights = [PhotoSpec((right_x, origin - 0.02 + w / 2), (h, w), right_tilt),
              PhotoSpec((right_x, origin - 0.02 + w / 2 + w + 2 * gap), (h, w), right_tilt)]
    return lefts + rights


def assert_all_found(result: DetectResult, truth: list[PhotoBox], shape,
                     tolerance: float = EDGE_TOLERANCE_PX, angle: float = 0.5) -> None:
    """Every true print was found once, at the right place and tilt.

    A print may run off the scan. Compare the part visible on the glass.
    """
    assert len(result.photos) == len(truth), [p.doubts for p in result.photos]
    left = list(truth)
    for found in result.photos:
        expected = min(left, key=lambda t: np.hypot(t.center[0] - found.center[0],
                                                    t.center[1] - found.center[1]))
        left.remove(expected)
        assert abs(found.angle - expected.angle) <= angle, (found, expected)
        assert visible_box_error(found, expected, shape) <= tolerance, (found, expected)


def test_visible_geometry_when_all_paper_corners_are_off_the_scan():
    expected = PhotoBox((50, 50), 120, 60, 0)
    shape = (100, 100)
    assert visible_box_error(PhotoBox((50, 50), 100, 60, 0), expected, shape) == 0
    for height in (40, 80):
        wrong = PhotoBox((50, 50), 100, height, 0)
        assert visible_box_error(wrong, expected, shape) == pytest.approx(10)


# ---------------------------------------------------------------------------
# Packed prints are all found
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dpi", [DPI, None])
def test_five_packed_prints_are_all_found(dpi):
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=DPI, shadow=0.3)
    assert_all_found(detect_photos(pixels, dpi), truth, pixels.shape)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("second_opening, continuous_edge", [(True, True), (False, True),
                                                           (True, False)])
def test_continue_a_seam_between_curved_openings(vertical, second_opening, continuous_edge):
    # Two facing curved corners leave small flared openings onto the lid.
    # The fragment identifies the boundary for only the first third of the picture.
    y, x = np.indices((100, 260))
    boundary = 53 - .024 * x
    left = np.maximum(0, 23 - x)
    right = np.maximum(0, x - 236) if second_opening else 0
    half_width = np.maximum(left, right) ** 2 / 45
    exposed = (half_width > 0) & (np.abs(y - boundary) <= half_width + .35)
    pixels = np.full((100, 260, 3), 60, np.float32)
    lower = y >= boundary
    if not continuous_edge:
        lower &= x < 95
    pixels[lower] = (35, 40, 150)
    pixels[exposed] = 232
    start, end = np.array([(20, 53 - .024 * 20), (95, 53 - .024 * 95)])
    if vertical:
        pixels, exposed = pixels.transpose(1, 0, 2).copy(), exposed.T.copy()
        start, end = start[::-1], end[::-1]
    line = detect._anchored_seam(pixels, exposed.astype(np.uint8), start, end, 4)
    if second_opening and continuous_edge:
        assert line is not None
        ends = np.array(line)[:, ::-1] if vertical else np.array(line)
        assert np.all(np.abs(ends[:, 0] - [23, 236]) < 5)
        assert np.all(np.abs(ends[:, 1] - (53 - .024 * ends[:, 0])) < 2)
    else:
        assert line is None


def test_two_prints_edge_to_edge_are_cut_along_the_seam():
    """Two prints with no lid between them, only a thin light seam.

    The second real scan had this: the paper edges of two prints lie
    against each other along their whole long side. Both prints are found,
    and both are doubtful, because nothing but the seam parts them.
    """
    specs = packed_prints()
    top, middle = specs[0], specs[1]
    specs[1] = PhotoSpec((middle.center_inches[0], top.center_inches[1] + middle.size_inches[1]),
                         middle.size_inches, middle.angle, picture=middle.picture)
    pixels, truth = make_scan(specs, canvas_inches=(8.5, 10.5), dpi=DPI, shadow=0.3)
    a, b = truth[0].corners()[2], truth[0].corners()[3]
    cv2.line(pixels, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))),
             (205, 200, 195), 1, cv2.LINE_AA)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth, pixels.shape)
    # The two prints at the seam are the first and third in output order.
    for photo in (result.photos[0], result.photos[2]):
        assert detect.DOUBT_CUT_CROSSES in photo.doubts


@pytest.mark.parametrize("lid_level", [205, 222])
def test_packed_prints_on_a_gray_lid(lid_level):
    """The lid color comes from the scan, not from a fixed level for white."""
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=DPI, shadow=0.3,
                              lid_level=lid_level)
    assert_all_found(detect_photos(pixels, DPI), truth, pixels.shape)


@pytest.mark.parametrize(("lid_level", "gray", "dpi"), [(246, True, None), (229, False, DPI)])
def test_packed_light_lid_in_16_bit_scans(lid_level, gray, dpi):
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=DPI,
                              shadow=0.3, lid_level=lid_level, seed=7)
    if gray:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    pixels = pixels.astype(np.uint16) * 257
    result = detect_photos(pixels, dpi)
    assert not result.background_is_dark
    assert_all_found(result, truth, pixels.shape)


def test_lid_that_shows_nowhere_along_the_scan_edges():
    """Prints cover all four scan edges, and the lid is not white.

    The lid color then comes from the thin bright lines between the prints.
    """
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=DPI, shadow=0.3,
                              lid_level=200)
    bottom = int(min(t.corners()[:, 1].max() for t in truth[2:5:2])) - 4
    right = int(min(t.corners()[:, 0].max() for t in truth[3:])) - 4
    pixels = np.ascontiguousarray(pixels[:bottom, :right])
    assert_all_found(detect_photos(pixels, DPI), truth, pixels.shape)


@pytest.mark.parametrize("turn", [-7.0, 12.0])
def test_packed_prints_lying_at_an_angle(turn):
    """A block of packed prints, turned as a whole, with lid around it."""
    middle = np.array([5.5, 6.25])
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    specs = []
    for spec in packed_prints(origin=1.3):
        x, y = np.array(spec.center_inches) - middle
        specs.append(PhotoSpec((float(middle[0] + c * x - s * y), float(middle[1] + s * x + c * y)),
                               spec.size_inches, spec.angle + turn, picture=spec.picture))
    pixels, truth = make_scan(specs, canvas_inches=(11.0, 12.5), dpi=DPI, shadow=0.3)
    # Lid shows all around the block, so every box is exact: 0.06 px measured.
    assert_all_found(detect_photos(pixels, DPI), truth, pixels.shape, tolerance=1.0)


@pytest.mark.parametrize("specs", [
    # Side by side and stacked: 7 x 5 inches in all, the size of one 5x7 print.
    [PhotoSpec((2.5, 3.2), (3.5, 5), 0.0), PhotoSpec((2.5 + 3.5 + 1.0 / MM, 3.2), (3.5, 5), 0.0)],
    [PhotoSpec((3.2, 2.5), (5, 3.5), 0.4), PhotoSpec((3.2, 2.5 + 3.5 + 1.5 / MM), (5, 3.5), -0.3,
                                                     picture="dark")],
])
def test_two_small_prints_that_look_like_one_larger_print(specs):
    """Two 3.5x5 prints 1 mm apart are not taken for one 5x7 print."""
    pixels, truth = make_scan(specs, canvas_inches=(8.5, 8.5), dpi=DPI, shadow=0.3)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth, pixels.shape)
    assert not result.doubtful


def test_half_millimeter_gap_stays_between_both_prints():
    # The gap spans only three pixels, with a shadow along one paper edge.
    # A coarse line can wander outside the lid over the length of the print.
    x = 10 / MM + 1.75
    y = 10 / MM + 2.5
    specs = [PhotoSpec((x, y), (3.5, 5), picture="dark"),
             PhotoSpec((x + 3.5 + 0.5 / MM, y), (3.5, 5))]
    pixels, truth = make_scan(specs, canvas_inches=(7 + 20.5 / MM, 5 + 20 / MM),
                              dpi=DPI, seed=1, shadow=0.3)
    assert_all_found(detect_photos(pixels, DPI), truth, pixels.shape)


def test_layout_with_gaps_that_end_at_another_print():
    """Rows of different prints: no gap runs across the whole block."""
    g = 1.0 / MM
    specs = [PhotoSpec((0.8 + 2, 0.8 + 1.5), (4, 3), 0.0),
             PhotoSpec((0.8 + 4 + g + 2, 0.8 + 1.5), (4, 3), 0.0, picture="dark"),
             PhotoSpec((0.8 + 1.33, 0.8 + 3 + g + 2), (2.66, 4), 0.0, picture="dark"),
             PhotoSpec((0.8 + 2.66 + g + 1.33, 0.8 + 3 + g + 2), (2.66, 4), 0.0),
             PhotoSpec((0.8 + 5.32 + 2 * g + 1.34, 0.8 + 3 + g + 2), (2.68, 4), 0.0,
                       picture="dark")]
    pixels, truth = make_scan(specs, canvas_inches=(9.7, 8.7), dpi=DPI, shadow=0.3)
    assert_all_found(detect_photos(pixels, DPI), truth, pixels.shape)


# ---------------------------------------------------------------------------
# One photo is not cut
# ---------------------------------------------------------------------------


def one_print(picture: np.ndarray) -> tuple[np.ndarray, list[PhotoBox]]:
    return make_scan([PhotoSpec((4.25, 3.2), (6, 4), 1.5, picture=picture)],
                     canvas_inches=(8.5, 6.4), dpi=DPI, shadow=0.3)


def test_photo_with_a_ragged_bright_streak_is_not_cut():
    """Sunlight on water: a bright band from top to bottom with ragged sides."""
    picture = make_picture(900, 600, "scene", 4)
    rng = np.random.default_rng(1)
    middle = 430 + np.cumsum(rng.normal(0, 1.2, 600))
    half = 4 + np.abs(np.cumsum(rng.normal(0, 1.0, 600)))
    for y in range(600):
        picture[y, int(middle[y] - half[y]):int(middle[y] + half[y]) + 1] = (238, 237, 232)
    pixels, truth = one_print(picture)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth, pixels.shape)
    assert not result.doubtful


def test_photo_with_a_winding_white_stripe_keeps_both_halves():
    """The stripe is an even width, but neither edge follows a paper edge."""
    picture = make_picture(900, 600, "scene", 5)
    for y in range(600):
        x = 450 + round(3 * np.sin(2 * np.pi * y / 100))
        picture[y, x - 4:x + 5] = (236, 235, 234)
    pixels, truth = one_print(picture)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth, pixels.shape)
    assert not result.doubtful


def test_photo_with_straight_thin_lines_is_not_cut():
    """A washing line and a wall edge: thin straight lines from side to side."""
    picture = make_picture(900, 600, "scene", 5)
    cv2.line(picture, (0, 300), (899, 312), (40, 40, 45), 1, cv2.LINE_AA)
    cv2.line(picture, (440, 0), (452, 599), (225, 222, 215), 1, cv2.LINE_AA)
    pixels, truth = one_print(picture)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth, pixels.shape)
    assert not result.doubtful


# ---------------------------------------------------------------------------
# The parts of the gap search
# ---------------------------------------------------------------------------


def test_marks_count_only_on_straight_runs():
    """A line is kept, specks of fine detail are not."""
    rng = np.random.default_rng(0)
    mask = rng.random((200, 300)) < 0.15
    mask[100, 20:280] = True
    kept = detect._on_straight_runs(mask, 12.0)
    assert kept[100, 20:280].all()
    specks = kept.copy()
    specks[98:103] = False
    assert specks.mean() < 0.002


def test_only_the_unshadowed_interior_of_a_measured_gap_supplies_lid_color():
    per_mm = 4.0
    lid = np.zeros((80, 200), bool)
    lid[33:48, 10:190] = True  # 3.75 mm of exposed lid
    lid[20:29, 10:190] = True  # a separate pale stripe in a picture
    start, end = np.array([20.0, 40.0]), np.array([180.0, 40.0])
    core = detect._gap_lid_core(lid, lid, [(start, end)], per_mm)
    assert core[37:44, 20:180].all()
    assert not core[:37].any()
    assert not core[44:].any()
    # Every exposed pixel in a hairline gap lies within a paper shadow.
    lid[35:46] = False
    lid[39:42, 10:190] = True
    assert not detect._gap_lid_core(lid, lid, [(start, end)], per_mm).any()


def test_gap_between_two_paper_edges_is_even_and_a_ragged_band_is_not():
    small = np.full((300, 400, 3), 90.0, np.float32)
    lid = np.zeros((300, 400), bool)
    lid[146:152] = True                          # a strip of even width
    small[lid] = 235.0
    per_mm = DPI / MM
    assert detect._gap_is_even(lid, small, np.array([10.0, 149.0]), np.array([390.0, 149.0]),
                               per_mm)
    rng = np.random.default_rng(2)
    ragged = np.zeros((300, 400), bool)
    half = 3 + np.abs(np.cumsum(rng.normal(0, 1.5, 400))) % 14
    for x in range(400):
        ragged[int(149 - half[x]):int(149 + half[x]) + 1, x] = True
    assert not detect._gap_is_even(ragged, small, np.array([10.0, 149.0]),
                                   np.array([390.0, 149.0]), per_mm)


def test_lid_color_from_the_band_or_from_the_bright_lines():
    # Lid all around: the band is sure, and its color is the only one.
    pixels, _ = make_scan([PhotoSpec((4.25, 3.2), (6, 4), 0.0)], canvas_inches=(8.5, 6.4), dpi=DPI)
    work = detect._working_copy(pixels, DPI)
    colors, is_background = detect._band_colors(work, 100.0, detect._lid_band(work, 100.0))
    assert is_background and len(colors) == 1
    assert np.abs(colors[0] - 236).max() < 6
    # Prints over three scan edges: the lid strip along the fourth is a candidate.
    pixels, _ = make_scan(packed_prints(), canvas_inches=(8.5, 10.9), dpi=DPI, shadow=0.3,
                          lid_level=205)
    work = detect._working_copy(pixels, DPI)
    colors, is_background = detect._band_colors(work, 100.0, detect._lid_band(work, 100.0))
    assert not is_background
    assert any(np.abs(color - 204).max() < 6 for color in colors)
    # The thin bright lines between the prints have the lid color too.
    bright = detect._bright_line_color(detect._gap_copy(pixels, DPI), DPI / MM)
    assert bright is not None and np.abs(bright - 204).max() < 8


def _result(*doubt_lists) -> DetectResult:
    photos = [PhotoBox(center=(0.0, 0.0), width=10.0, height=10.0, angle=0.0, doubts=list(d))
              for d in doubt_lists]
    return DetectResult(photos=photos)


def test_the_look_with_less_doubted_photos_stands_better():
    joined = _result([detect.DOUBT_TOO_BIG])
    parted = _result([], [])
    on_seam = _result([detect.DOUBT_CUT_CROSSES], [detect.DOUBT_CUT_CROSSES])
    clean = _result([])
    assert detect._standing(parted) > detect._standing(joined)
    assert detect._standing(on_seam) > detect._standing(joined)
    # Two sound photos stand better than the one they were cut from.
    assert detect._standing(parted) > detect._standing(clean)
    # One sound photo stands better than two parts that a cut ran through.
    assert detect._standing(clean) > detect._standing(on_seam)
    # A doubt of another kind does not count.
    assert detect._standing(_result([detect.DOUBT_TOUCHES_BORDER])) == detect._standing(clean)
