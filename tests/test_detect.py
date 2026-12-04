"""Tests for photosplit.detect on fake scans and on the sample scans."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import detect_photos
from photosplit.model import PhotoBox
import roundtrip as rt
from synth import (PhotoSpec, _spec_corners, add_dust_specks, add_paper_scrap, add_side_shadow,
                   make_picture, make_scan, output_order, smallest_gap_inches,
                   visible_box_error)

DPI = 150
ANGLE_TOLERANCE = 0.5   # degrees, from the design
EDGE_TOLERANCE = 3.0    # pixels, "within a few pixels"
# See test_300_dpi_scan_is_fast.
SPEED_LIMIT_RATIO = 80.0

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
TRUTH = SAMPLES / "truth.json"


def corner_error(found: PhotoBox, truth: PhotoBox) -> float:
    """Largest distance between matching corners of two boxes."""
    return float(np.linalg.norm(found.corners() - truth.corners(), axis=1).max())


def assert_matches(found: PhotoBox, truth: PhotoBox, edge_tolerance: float = EDGE_TOLERANCE):
    assert abs(found.angle - truth.angle) <= ANGLE_TOLERANCE, (found, truth)
    assert corner_error(found, truth) <= edge_tolerance, (found, truth)
    assert -45.0 <= found.angle <= 45.0


def assert_all_found(result, truth_boxes, edge_tolerance: float = EDGE_TOLERANCE):
    """Every true photo was found, in output order, at the right place."""
    assert len(result.photos) == len(truth_boxes)
    for found, index in zip(result.photos, output_order(truth_boxes)):
        assert_matches(found, truth_boxes[index], edge_tolerance)


THREE_PHOTOS = [
    # Two 4 inch wide prints side by side leave room for only a small tilt.
    PhotoSpec((2.17, 3.3), (4, 6), 1.0),
    PhotoSpec((6.33, 3.4), (4, 6), 1.0),
    PhotoSpec((4.2, 9.0), (6, 4), -6.5),
]

TWO_PHOTOS = [
    PhotoSpec((4.2, 3.0), (7, 5), 3.0),
    PhotoSpec((4.3, 8.6), (6, 4), -4.0),
]

# Two prints that leave the right side and the bottom of the glass free.
TWO_PHOTOS_WITH_ROOM = [
    PhotoSpec((3.4, 2.6), (6, 4), 3.0),
    PhotoSpec((3.5, 7.2), (6, 4), -4.0),
]


def add_clutter(pixels: np.ndarray, sticky_note: bool = True) -> np.ndarray:
    """Add two scraps, a sticky note and dust next to TWO_PHOTOS_WITH_ROOM."""
    pixels = add_paper_scrap(pixels, (7.8, 4.9), (0.6, 0.35), angle=20, dpi=DPI, seed=1)
    pixels = add_paper_scrap(pixels, (1.0, 10.5), (0.9, 0.3), angle=-35, dpi=DPI, seed=2)
    if sticky_note:
        # A sticky note: bigger than a scrap but still under 2 inches.
        pixels = add_paper_scrap(pixels, (6.5, 10.6), (1.5, 1.5), angle=6, dpi=DPI,
                                 color=(250, 235, 120), seed=3)
    return add_dust_specks(pixels, count=60, dpi=DPI, seed=4)


# ---------------------------------------------------------------------------
# The cases named in the design
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_light_background(seed):
    pixels, truth = make_scan(THREE_PHOTOS, dpi=DPI, background="light", seed=seed)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful
    assert not result.background_is_dark
    assert not result.size_check_skipped
    for photo in result.photos:
        assert photo.warnings == []
        assert photo.doubts == []
        assert photo.fill >= detect.MIN_FILL
        assert not photo.touches_border


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dark_background(seed):
    pixels, truth = make_scan(THREE_PHOTOS, dpi=DPI, background="dark", seed=seed)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert result.background_is_dark
    assert not result.doubtful
    assert all(p.warnings == [] for p in result.photos)


@pytest.mark.parametrize("background", ["light", "dark"])
def test_white_bordered_picture(background):
    specs = [
        PhotoSpec((4.2, 3.0), (6, 4), 3.0, white_border_inches=0.2),
        PhotoSpec((4.3, 8.4), (6, 4), -4.0, white_border_inches=0.25),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background=background, seed=4)
    result = detect_photos(pixels, DPI)
    # The box is the paper edge: the outside of the white border.
    assert_all_found(result, truth)
    assert not result.doubtful
    assert all(p.warnings == [] for p in result.photos)


@pytest.mark.parametrize("dpi", [150, 300])
@pytest.mark.parametrize("lid_level", [249, 252])
def test_white_bordered_picture_on_white_lid_is_found_by_its_shadow_line(dpi, lid_level):
    """The lid is as white as the paper. Only the shadow line shows the edge.

    Paper white is 250, so marking pixels that differ from the background
    finds the picture inside the border and nothing of the border itself.
    Marking sharp edges is what finds the paper edge here.
    """
    specs = [
        PhotoSpec((4.2, 2.8), (6, 4), -2.5, white_border_inches=0.2),
        PhotoSpec((4.3, 7.6), (6, 4), 3.5, white_border_inches=0.2),
    ]
    pixels, truth = make_scan(specs, dpi=dpi, background="light", seed=20,
                              shadow=True, lid_level=lid_level)
    result = detect_photos(pixels, dpi)
    # The box is the paper edge, 0.2 inch outside the picture on every side.
    assert_all_found(result, truth)
    assert not result.doubtful
    assert all(p.warnings == [] for p in result.photos)
    for photo in result.photos:
        assert abs(photo.width - 6 * dpi) <= EDGE_TOLERANCE
        assert abs(photo.height - 4 * dpi) <= EDGE_TOLERANCE


def test_two_pictures_that_touch_are_doubtful():
    # The second print's top-left corner rests on the first print's bottom edge.
    specs = [
        PhotoSpec((3.4, 3.0), (6, 4), 3.0),
        PhotoSpec((4.9, 7.2), (6, 4), -4.0),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=5)
    gap = truth[1].corners()[:, 1].min() - truth[0].corners()[:, 1].max()
    assert gap < 0, "the fake prints must overlap or touch"
    result = detect_photos(pixels, DPI)
    assert result.doubtful
    assert len(result.photos) == 1
    photo = result.photos[0]
    assert photo.fill < detect.MIN_FILL
    assert detect.DOUBT_NOT_RECTANGLE in photo.doubts
    assert detect.DOUBT_TOO_BIG in photo.doubts
    # The size warning is given as well. A doubt does not replace it.
    assert photo.warnings == [detect.WARN_SIZE]


def test_picture_cut_off_by_the_border_is_doubtful():
    specs = [
        PhotoSpec((4.25, 1.3), (6, 4), 2.0),    # the top 0.7 inch is off the glass
        PhotoSpec((4.2, 6.5), (6, 4), -3.0),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=6)
    assert truth[0].touches_border
    result = detect_photos(pixels, DPI)
    assert result.doubtful
    assert len(result.photos) == 2
    cut, whole = result.photos
    assert cut.touches_border
    assert detect.DOUBT_TOUCHES_BORDER in cut.doubts
    # The three sides that are on the glass are still found.
    assert abs(cut.angle - truth[0].angle) <= ANGLE_TOLERANCE
    true_corners = truth[0].corners()
    assert np.linalg.norm(cut.corners()[2:] - true_corners[2:], axis=1).max() <= EDGE_TOLERANCE
    assert_matches(whole, truth[1])
    assert whole.doubts == []
    assert not whole.touches_border
    # What is left of the cut photo is 6 x 3.4 inches. That is more than 8%
    # away from 4x6, so it gets the size warning on top of its doubt.
    assert cut.warnings == [detect.WARN_SIZE]
    assert whole.warnings == []


@pytest.mark.parametrize("background", ["light", "dark"])
def test_size_warning_is_given_to_a_doubtful_photo_too(background):
    """A 3.5x5 print that hangs over the left border: a doubt and a warning."""
    specs = [PhotoSpec((2.2, 3.0), (5, 3.5), 2.0), PhotoSpec((4.2, 8.0), (6, 4), -3.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background=background, seed=6)
    assert truth[0].touches_border and not truth[1].touches_border
    cut, whole = detect_photos(pixels, DPI).photos
    assert detect.DOUBT_TOUCHES_BORDER in cut.doubts
    assert cut.warnings == [detect.WARN_SIZE]
    assert whole.doubts == [] and whole.warnings == []
    # The same print fully on the glass gets the same warning and no doubt.
    specs[0] = PhotoSpec((4.2, 3.0), (5, 3.5), 2.0)
    pixels, _ = make_scan(specs, dpi=DPI, background=background, seed=6)
    moved = detect_photos(pixels, DPI).photos[0]
    assert moved.doubts == [] and moved.warnings == [detect.WARN_SIZE]


def test_doubtful_photo_of_a_known_size_gets_no_size_warning():
    # A 4x6 print with a corner off the glass still measures 4x6.
    specs = [PhotoSpec((3.1, 3.0), (6, 4), 8.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background="dark", seed=6)
    assert truth[0].touches_border
    photo = detect_photos(pixels, DPI).photos[0]
    assert detect.DOUBT_TOUCHES_BORDER in photo.doubts
    assert photo.warnings == []


@pytest.mark.parametrize("background", ["light", "dark"])
def test_small_scrap_is_ignored(background):
    pixels, truth = make_scan(TWO_PHOTOS_WITH_ROOM, dpi=DPI, background=background, seed=7)
    pixels = add_clutter(pixels)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful
    assert all(p.warnings == [] for p in result.photos)


# ---------------------------------------------------------------------------
# Numbering, warnings, and the other inputs
# ---------------------------------------------------------------------------


def test_numbering_top_to_bottom_then_left_to_right():
    # Given out of order. The right photo of the top row sits a little higher
    # than the left one, so plain sorting by height would put it first.
    specs = [
        PhotoSpec((4.2, 9.0), (6, 4), 1.0),      # bottom row
        PhotoSpec((6.33, 3.2), (4, 6), -1.0),    # top row, right
        PhotoSpec((2.17, 3.6), (4, 6), -1.0),    # top row, left
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=8)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 3
    assert output_order(truth) == [2, 1, 0]
    for found, index in zip(result.photos, [2, 1, 0]):
        assert_matches(found, truth[index])


def test_numbering_four_photos_on_dark():
    specs = [
        PhotoSpec((6.2, 9.1), (3.5, 5), 2.0),
        PhotoSpec((2.2, 3.0), (3.5, 5), -2.0),
        PhotoSpec((2.3, 8.7), (3.5, 5), 1.0),
        PhotoSpec((6.3, 3.4), (3.5, 5), 3.0),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="dark", seed=9)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 4
    for found, index in zip(result.photos, [1, 3, 2, 0]):
        assert_matches(found, truth[index])


@pytest.mark.parametrize("angle, warned", [(25.0, True), (-32.0, True), (19.0, False), (-18.0, False)])
def test_tilt_warning(angle, warned):
    specs = [PhotoSpec((4.25, 5.0), (6, 4), angle)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=10)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert result.photos[0].warnings == ([detect.WARN_TILT] if warned else [])
    # A warning does not make the scan doubtful.
    assert not result.doubtful


def test_size_warning():
    specs = [
        PhotoSpec((4.2, 2.13), (5, 3.5), 3.0),   # a 3.5x5 print
        PhotoSpec((4.2, 7.85), (5, 7), -2.0),    # a 5x7 print standing up
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=11)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert result.photos[0].warnings == [detect.WARN_SIZE]
    assert result.photos[1].warnings == []
    assert not result.doubtful


def test_size_check_limits():
    dpi = 300.0
    for w, h in [(4, 6), (6, 4), (5, 7), (7, 5), (4.3, 6.4), (3.7, 5.6), (5.39, 7.5)]:
        assert detect._size_is_known(w * dpi, h * dpi, dpi), (w, h)
    for w, h in [(3.5, 5), (4, 4), (4.4, 6), (4, 6.6), (5.5, 7), (8, 10), (6, 3.6)]:
        assert not detect._size_is_known(w * dpi, h * dpi, dpi), (w, h)
    assert detect.SIZE_TOLERANCE == 0.08
    assert detect.MIN_FILL == 0.90
    assert detect.WORK_DPI == 100
    # Real scans held a photo booth strip 1.6 inches wide and a print of
    # 1.9 x 2.8 inches, so the rule is no longer "2 inches on the short side".
    assert detect.MIN_SHORT_SIDE_INCHES == 1.25
    assert detect.MIN_LONG_SIDE_INCHES == 2.0
    assert detect.TILT_WARNING_DEGREES == 20.0
    assert detect.MIN_AREA_FRACTION_NO_DPI == 0.02
    assert detect.TOO_BIG_AREA_FRACTION_NO_DPI == 0.42


def test_region_far_bigger_than_5x7_is_doubtful():
    """Two 5x7 prints that touch along a long side make a 7 x 10 inch region."""
    specs = [PhotoSpec((2.75, 4.5), (5, 7), 0.0), PhotoSpec((7.75, 4.5), (5, 7), 0.0)]
    pixels, _ = make_scan(specs, canvas_inches=(10.5, 9.0), dpi=DPI, background="dark", seed=12)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOO_BIG in result.photos[0].doubts
    assert result.doubtful


@pytest.mark.parametrize("background", ["light", "dark"])
def test_single_8x10_print_gets_only_the_size_warning(background):
    """One large print with four clean paper edges is not two joined photos."""
    specs = [PhotoSpec((4.25, 5.8), (8, 10), 1.5)]
    pixels, truth = make_scan(specs, dpi=DPI, background=background, seed=12)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert_matches(result.photos[0], truth[0])
    assert result.photos[0].doubts == []
    assert result.photos[0].warnings == [detect.WARN_SIZE]
    assert not result.doubtful


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("angle", [0.0, 1.5])
def test_two_4x6_prints_side_by_side_and_touching_are_doubtful(background, angle):
    """Together they make a clean 6 x 8 inch rectangle, the smallest joined pair."""
    specs = [PhotoSpec((2.25, 3.3), (4, 6), angle), PhotoSpec((6.25, 3.3), (4, 6), angle)]
    pixels, _ = make_scan(specs, dpi=DPI, background=background, seed=3)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOO_BIG in result.photos[0].doubts
    assert result.doubtful


# Without a resolution there are no inches to compare with 5x7. Joined
# photos must still not pass as one clean photo.


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("dpi", [150, 300])
@pytest.mark.parametrize("angle", [0.0, 2.0])
def test_two_4x6_prints_touching_are_doubtful_without_a_resolution(background, dpi, angle):
    specs = [PhotoSpec((2.25, 3.3), (4, 6), angle), PhotoSpec((6.25, 3.3), (4, 6), angle)]
    pixels, _ = make_scan(specs, dpi=dpi, background=background, seed=3)
    result = detect_photos(pixels, None)
    assert len(result.photos) == 1
    photo = result.photos[0]
    # The pair is a clean rectangle, so the fill rule does not catch it.
    assert photo.fill >= detect.MIN_FILL
    assert photo.doubts == [detect.DOUBT_TOO_BIG_NO_DPI]
    assert photo.warnings == [detect.WARN_SIZE_SKIPPED]
    assert result.doubtful and result.size_check_skipped
    # With the resolution the usual text is used.
    assert detect.DOUBT_TOO_BIG in detect_photos(pixels, dpi).photos[0].doubts


@pytest.mark.parametrize("background", ["light", "dark"])
def test_two_prints_touching_on_a_9x12_scan_without_a_resolution(background):
    """Two 4x6 prints side by side, on a scan a little bigger than the usual glass."""
    specs = [PhotoSpec((2.5, 3.5), (4, 6), 0.0), PhotoSpec((6.5, 3.5), (4, 6), 0.0)]
    pixels, _ = make_scan(specs, canvas_inches=(9, 12), dpi=150, background=background, seed=3)
    result = detect_photos(pixels, None)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOO_BIG_NO_DPI in result.photos[0].doubts


@pytest.mark.parametrize("background", ["light", "dark"])
def test_shifted_touching_prints_are_doubtful_without_a_resolution(background):
    """Shifted by half an inch along the seam, the pair still fills 92% of
    its rectangle, so only its size gives it away."""
    specs = [PhotoSpec((2.25, 3.3), (4, 6), 0.0), PhotoSpec((6.25, 3.8), (4, 6), 0.0)]
    pixels, _ = make_scan(specs, dpi=DPI, background=background, seed=3)
    result = detect_photos(pixels, None)
    assert len(result.photos) == 1
    assert result.photos[0].fill >= detect.MIN_FILL
    assert detect.DOUBT_TOO_BIG_NO_DPI in result.photos[0].doubts
    assert result.doubtful


@pytest.mark.parametrize("background", ["light", "dark"])
def test_two_5x7_prints_touching_are_doubtful_without_a_resolution(background):
    """7 x 10 inches has the same shape as one 5x7 print, only bigger."""
    specs = [PhotoSpec((4.25, 3.0), (7, 5), 0.0), PhotoSpec((4.25, 8.0), (7, 5), 0.0)]
    pixels, _ = make_scan(specs, dpi=DPI, background=background, seed=3)
    result = detect_photos(pixels, None)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOO_BIG_NO_DPI in result.photos[0].doubts


@pytest.mark.parametrize("background", ["light", "dark"])
def test_two_separate_5x7_prints_are_fine_without_a_resolution(background):
    """The biggest photos the design knows must not be taken for joined ones."""
    specs = [PhotoSpec((4.25, 3.0), (7, 5), 2.0), PhotoSpec((4.25, 8.6), (7, 5), -3.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background=background, seed=3)
    result = detect_photos(pixels, None)
    assert_all_found(result, truth)
    assert not result.doubtful
    # A letter size scan (8.5 x 11 inches) is the smallest usual glass.
    specs = [PhotoSpec((4.25, 2.83), (7, 5), 0.5), PhotoSpec((4.25, 8.17), (7, 5), -0.5)]
    pixels, truth = make_scan(specs, canvas_inches=(8.5, 11), dpi=DPI,
                              background=background, seed=3)
    result = detect_photos(pixels, None)
    assert_all_found(result, truth)
    assert not result.doubtful


# A photo edge that could not be measured at full resolution keeps the rough
# position from the working copy. The design does not name this case. The
# program treats it as "the result may be wrong" and reports a doubt.


def test_unmeasured_edge_makes_the_photo_doubtful(monkeypatch):
    pixels, truth = make_scan(TWO_PHOTOS, dpi=DPI, background="light", seed=2)
    assert not detect_photos(pixels, DPI).doubtful
    real_refine = detect._refine
    calls = []

    def refine_with_one_side_missing(*args, **kwargs):
        refined = real_refine(*args, **kwargs)
        calls.append(refined.found)
        assert not any(refined.dropped)
        if len(calls) == 1:
            refined.found = [True, True, False, True]
        return refined

    monkeypatch.setattr(detect, "_refine", refine_with_one_side_missing)
    result = detect_photos(pixels, DPI)
    assert len(calls) == 2 and all(all(sides) for sides in calls)
    with_doubt = [p for p in result.photos if p.doubts]
    assert len(with_doubt) == 1
    assert with_doubt[0].doubts == [detect.DOUBT_EDGE_NOT_MEASURED]
    assert result.doubtful


def test_photos_1_mm_apart_on_dark_are_right_or_doubtful():
    """Closer than the 3 mm the design asks for. The edge search keeps clear
    of a neighbor, but not on the region of the print itself, so the facing
    edges can still be measured. Where they are not, the photo is doubtful."""
    gap = 1.0 / 25.4
    specs = [PhotoSpec((2.25, 3.3), (4, 6), 0.0), PhotoSpec((2.25 + 4 + gap, 3.3), (4, 6), 0.0)]
    pixels, truth = make_scan(specs, dpi=300, background="dark", seed=3)
    result = detect_photos(pixels, 300)
    assert len(result.photos) == 2
    for found, box in zip(result.photos, truth):
        assert found.doubts or corner_error(found, box) <= EDGE_TOLERANCE


def jpeg_copy(pixels: np.ndarray, quality: int) -> np.ndarray:
    """The scan after saving it as a JPEG file and reading it back."""
    import io

    from PIL import Image

    data = io.BytesIO()
    Image.fromarray(pixels).save(data, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(data.getvalue())))


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("dpi", [150, 200])
@pytest.mark.parametrize("quality, seed", [(90, 2), (75, 1), (75, 2), (75, 4)])
def test_3_mm_gap_in_a_jpeg_scan(background, dpi, quality, seed):
    """JPEG speckle in a 3 mm gap must not join two prints or move their edges."""
    gap = 3.0 / 25.4
    specs = [
        PhotoSpec((2.25, 3.3), (4, 6), 0.4),
        PhotoSpec((2.25 + 4 + gap, 3.35), (4, 6), 0.4),
        PhotoSpec((4.25, 9.0), (6, 4), -5.0),
    ]
    pixels, truth = make_scan(specs, dpi=dpi, background=background, seed=seed)
    result = detect_photos(jpeg_copy(pixels, quality), dpi)
    assert_all_found(result, truth)
    assert not result.doubtful


def test_pale_band_across_a_photo_does_not_split_it():
    """A photo with a lid-colored band from side to side stays one photo."""
    width, height = 4 * DPI, 6 * DPI
    picture = make_picture(width, height, "scene", seed=5)
    # A band of the lid color, 0.6 inch high, a third of the way down.
    picture[int(2.4 * DPI):int(3.0 * DPI)] = (236, 235, 233)
    specs = [PhotoSpec((4.25, 4.0), (4, 6), 2.0, picture=picture)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=9)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful


@pytest.mark.parametrize("band_inches", [1.0, 1.5])
def test_photo_flush_in_a_corner_with_a_pale_band_to_the_border(band_inches):
    """A lid-colored band that runs out to the scan border stays in the photo.

    The print lies flat against the right and bottom borders of the scan, so
    those two sides have no marked edge. The band is open to the outside
    there, and must still be filled as part of the photo.
    """
    width, height = int(3.5 * DPI), int(5 * DPI)
    picture = make_picture(width, height, "scene", seed=5)
    x0 = int((1.75 - band_inches / 2) * DPI)
    picture[int(2.0 * DPI):, x0:x0 + int(band_inches * DPI)] = (236, 235, 233)
    specs = [PhotoSpec((8.5 - 1.75, 11.7 - 2.5), (3.5, 5), 0.0, picture=picture)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=9)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert result.photos[0].doubts == [detect.DOUBT_TOUCHES_BORDER]
    assert_matches(result.photos[0], truth[0])


def _hair(pixels: np.ndarray, start_inches, end_inches, level: int, width: int) -> np.ndarray:
    out = pixels.copy()
    start = tuple(int(round(v * DPI)) for v in start_inches)
    end = tuple(int(round(v * DPI)) for v in end_inches)
    cv2.line(out, start, end, (level, level, level), width)
    return out


@pytest.mark.parametrize("hair_above_border", [0.5, 2.5, 4.5])
def test_hair_across_the_gap_between_two_flush_prints_does_not_join_them(hair_above_border):
    """Two prints flush against the bottom border stay two photos.

    A hair across the 4 mm gap between them joins their marks into one
    shape that meets the border on both sides of the gap. Closing the
    border there would fill the gap and merge the prints.
    """
    gap = 4 / 25.4
    specs = [PhotoSpec((0.2 + 1.75, 11.7 - 2.5), (3.5, 5), 0.0),
             PhotoSpec((0.2 + 3.5 + gap + 1.75, 11.7 - 2.5), (3.5, 5), 0.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=5)
    middle, y = 0.2 + 3.5 + gap / 2, 11.7 - hair_above_border
    pixels = _hair(pixels, (middle - 0.2, y), (middle + 0.2, y), 60, 1)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert all(p.doubts == [detect.DOUBT_TOUCHES_BORDER] for p in result.photos)


def test_hair_from_a_flush_print_to_the_border_does_not_grow_it():
    """A hair from the side of a flush print down to the same border.

    The hair meets the border away from the print, so the print's shape
    meets the border at two places with lid between them. That lid is not
    part of the photo.
    """
    specs = [PhotoSpec((3.0, 11.7 - 3), (4, 6), 0.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=3)
    pixels = _hair(pixels, (5.0 - 0.02, 11.7 - 0.5), (5.5, 11.7 - 0.007), 40, 2)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert result.photos[0].doubts == [detect.DOUBT_TOUCHES_BORDER]
    assert_matches(result.photos[0], truth[0])


def test_hairs_to_the_border_do_not_make_a_near_print_touch_it():
    """A print 3 mm from the border, with two hairs running to the border.

    The hairs join the print to the border at two places. The strip of lid
    between the print and the border must stay out of the region, or the
    photo is wrongly said to touch the border.
    """
    gap = 3 / 25.4
    specs = [PhotoSpec((4.25, 11.7 - gap - 2.0), (6, 4), 0.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=11)
    for x in (2.0, 6.0):
        pixels = _hair(pixels, (x, 11.7 - gap - 0.05), (x + 0.02, 11.7), 110, 2)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert result.photos[0].doubts == []
    assert_matches(result.photos[0], truth[0])


@pytest.mark.parametrize("size, tilt", [((3.5, 5), 4.0), ((3.5, 5), 5.0), ((3, 4), 4.0),
                                        ((2.5, 3.5), 4.0)])
def test_flush_prints_touching_at_their_top_corners_stay_doubtful(size, tilt):
    """Two prints flush on the bottom border, tilted toward each other.

    Their top corners touch, so the lid between them is a narrow V that
    opens onto the border. Closing the border under it would fill it and
    make the pair look like one rectangle. The marked edges fill the tip
    of the V, so the notch between the two top edges lies far above the
    rest of the V.
    """
    left = PhotoSpec((0, 0), size, tilt)
    corners = _spec_corners(left)
    x0 = 0.4 - corners[:, 0].min()
    y0 = 11.7 - corners[:, 1].max()
    touch_x = x0 + corners[:, 0].max()
    specs = [PhotoSpec((x0, y0), size, tilt), PhotoSpec((2 * touch_x - x0, y0), size, -tilt)]
    assert abs(smallest_gap_inches(specs)) < 0.01
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=2)
    result = detect_photos(pixels, DPI)
    if len(result.photos) == 2:
        assert_all_found(result, truth)
    else:
        assert all(set(p.doubts) - {detect.DOUBT_TOUCHES_BORDER} for p in result.photos)


def _model_shape_with_a_spur(spur: bool):
    """Work-size masks of a print flush in the bottom right corner.

    The print has a pale part open to the bottom border. The pixel tests
    found the print without that part. The empty-area model found the same,
    and with spur=True also a spur of cells out in the lid, along the lower
    left side of the print, as it does next to a pale part of a photo.
    Returns (model shape, pixel test regions).
    """
    seen = np.zeros((400, 300), np.uint8)
    seen[150:, 100:] = 255
    seen[330:, 120:200] = 0
    shape = seen.copy()
    if spur:
        shape[300:, 70:100] = 255
    return shape, seen


def test_border_closing_of_the_model_is_dropped_when_the_model_reaches_out():
    """The spur meets the border that the closing runs along."""
    shape, seen = _model_shape_with_a_spur(spur=True)
    # Without the pixel test regions the spur is not noticed.
    assert detect._border_closings(shape, shape) is not None
    assert detect._border_closings(shape, shape, seen=seen, rim=21) is None


def test_border_closing_of_the_model_is_kept_when_the_model_stays_in():
    """The closing runs from the print's left side to the scan corner."""
    shape, seen = _model_shape_with_a_spur(spur=False)
    runs = detect._border_closings(shape, shape, seen=seen, rim=21)
    assert runs is not None
    assert np.flatnonzero(runs[-1]).tolist() == list(range(100, 300))


@pytest.mark.skipif(not (rt.PHOTOS / "bw_historic" / "lange_dust_storm.jpg").is_file(),
                    reason="samples/photos/ is not downloaded")
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_flush_print_with_a_pale_sky_takes_in_no_lid(seed):
    """A print flush in the bottom right corner, its blown-out sky to the left.

    The sky runs out to the bottom border and is the same color as the lid,
    so the left side has no edge near the bottom. Next to the sky the cells
    of the empty-area model reach out into the lid. Closing the model's
    shape along the bottom border must not make that spur part of the photo.
    """
    picture = rt.load_photo(rt.PHOTOS / "bw_historic" / "lange_dust_storm.jpg", (4, 6))
    specs = [PhotoSpec((8.5 - 2, 11.7 - 3), (4, 6), 0.0, picture=picture)]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=seed)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOUCHES_BORDER in result.photos[0].doubts
    assert_matches(result.photos[0], truth[0], edge_tolerance=0.06 * DPI)


def test_dpi_none_skips_the_size_check():
    pixels, truth = make_scan(TWO_PHOTOS_WITH_ROOM, dpi=DPI, background="light", seed=13)
    # Without a resolution the rule is "under 2% of the scan area". The
    # scraps are far under it. The 1.5 inch sticky note is left out here: it
    # covers 2.3% of this scan, so that rule keeps it.
    pixels = add_clutter(pixels, sticky_note=False)
    result = detect_photos(pixels, None)
    assert_all_found(result, truth)
    assert result.size_check_skipped
    assert not result.doubtful
    for photo in result.photos:
        assert photo.warnings == [detect.WARN_SIZE_SKIPPED]


def test_dpi_none_odd_size_gets_no_size_warning():
    specs = [PhotoSpec((4.2, 3.0), (5, 3.5), 28.0), PhotoSpec((4.2, 8.4), (6, 4), 2.0)]
    pixels, truth = make_scan(specs, dpi=200, background="dark", seed=14)
    result = detect_photos(pixels, None)
    assert_all_found(result, truth, edge_tolerance=4.0)
    assert result.photos[0].warnings == [detect.WARN_TILT, detect.WARN_SIZE_SKIPPED]
    assert result.photos[1].warnings == [detect.WARN_SIZE_SKIPPED]


@pytest.mark.parametrize("background", ["light", "dark"])
def test_16_bit_input(background):
    pixels, truth = make_scan(THREE_PHOTOS, dpi=DPI, background=background, seed=15)
    pixels16 = pixels.astype(np.uint16) * 257
    result = detect_photos(pixels16, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful
    assert result.background_is_dark == (background == "dark")
    # Same answer as the 8-bit scan.
    for a, b in zip(result.photos, detect_photos(pixels, DPI).photos):
        assert corner_error(a, b) < 0.5


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("bits", [8, 16])
def test_grayscale_input(background, bits):
    pixels, truth = make_scan(THREE_PHOTOS, dpi=DPI, background=background, seed=16)
    gray = np.round(pixels.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))
    gray = gray.astype(np.uint8)
    if bits == 16:
        gray = gray.astype(np.uint16) * 257
    assert gray.ndim == 2
    result = detect_photos(gray, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful


@pytest.mark.parametrize("background", ["light", "dark"])
def test_empty_scan_finds_no_photo(background):
    pixels, _ = make_scan([], dpi=DPI, background=background, seed=17)
    pixels = add_dust_specks(pixels, count=40, dpi=DPI, seed=1)
    result = detect_photos(pixels, DPI)
    assert result.photos == []
    assert result.doubts == [detect.DOUBT_NO_PHOTO]
    assert result.doubtful
    assert result.background_is_dark == (background == "dark")


def test_empty_scan_without_dpi():
    pixels, _ = make_scan([], dpi=DPI, background="light", seed=18)
    result = detect_photos(pixels, None)
    assert result.photos == []
    assert result.doubts == [detect.DOUBT_NO_PHOTO]
    assert result.size_check_skipped


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pale_sky_picture_on_light_lid(seed):
    specs = [
        PhotoSpec((4.2, 3.0), (7, 5), 2.5, picture="sky"),
        PhotoSpec((4.3, 8.5), (6, 4), -3.5, picture="sky"),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=seed)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful
    assert all(p.warnings == [] for p in result.photos)


def test_night_picture_on_dark_background():
    specs = [
        PhotoSpec((4.2, 3.0), (6, 4), -3.0, picture="dark"),
        PhotoSpec((4.3, 8.5), (7, 5), 2.0),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="dark", seed=19)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert not result.doubtful


@pytest.mark.parametrize("shadow", [False, 0.05, 0.12, 0.3])
def test_white_border_on_white_lid_is_doubtful(shadow):
    # The known weak case: the border and the lid look the same and the
    # shadow line is very faint. A wrong crop must not pass as a clean result.
    specs = [
        PhotoSpec((4.2, 2.8), (6, 4), -2.5, white_border_inches=0.2),
        PhotoSpec((4.3, 7.6), (6, 4), 3.5, white_border_inches=0.2),
    ]
    pixels, truth = make_scan(specs, dpi=DPI, background="light", seed=20,
                              shadow=shadow, lid_level=249)
    result = detect_photos(pixels, DPI)
    # Every photo that is not the full print must carry a doubt of its own.
    # The lid is one level darker than the paper. Where that step shows on
    # all four sides at the places the 4x6 print size gives, the missing
    # border is brought back, and the scan is then complete.
    all_full = len(result.photos) == len(truth)
    for photo in result.photos:
        full_size = any(corner_error(photo, t) <= EDGE_TOLERANCE for t in truth)
        all_full = all_full and full_size
        assert full_size or photo.doubts, photo
    assert result.doubtful or all_full
    for photo in result.photos:
        # The report names the white border and the fix the design gives,
        # not only "two photos may touch".
        for doubt in photo.doubts:
            assert "white border" in doubt, doubt
            assert detect.ADVICE_DARK_SHEET in doubt, doubt


def darkened(picture: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(picture.astype(np.float32) * factor + 6.0, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("factor", [0.5, 0.25, 0.18, 0.12])
def test_dark_print_on_dark_background_is_right_or_doubtful(seed, factor):
    """The darker the print, the less of it differs from a dark background.

    Down to about a fifth of normal brightness the prints are found exactly.
    Below that the empty-area model may still find them exactly. Otherwise
    the found region fills under 90% of its rectangle and the scan is
    reported as doubtful. A wrong box must never pass as clean.
    """
    pictures = [darkened(make_picture(1050, 750, "scene", seed), factor),
                darkened(make_picture(900, 600, "scene", seed + 1), factor)]
    specs = [PhotoSpec((4.25, 3.0), (7, 5), 2.0, picture=pictures[0]),
             PhotoSpec((4.25, 8.5), (6, 4), -3.0, picture=pictures[1])]
    pixels, truth = make_scan(specs, dpi=DPI, background="dark", seed=14)
    result = detect_photos(pixels, DPI)
    if factor >= 0.18:
        assert_all_found(result, truth)
        assert not result.doubtful
        return
    if not result.doubtful:
        assert_all_found(result, truth)
        return
    for photo in result.photos:
        right = any(corner_error(photo, t) <= EDGE_TOLERANCE for t in truth)
        assert right or photo.doubts, photo
        if photo.fill < detect.MIN_FILL:
            assert photo.doubts == [detect.DOUBT_NOT_RECTANGLE_DARK]


def add_noise(pixels: np.ndarray, sigma: float, same_in_all_channels: bool = False) -> np.ndarray:
    rng = np.random.default_rng(1)
    shape = pixels.shape[:2] + ((1,) if same_in_all_channels else (3,))
    noisy = pixels.astype(np.float32) + rng.standard_normal(shape, dtype=np.float32) * sigma
    return np.clip(noisy, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("dpi", [DPI, None])
def test_noisy_scan(background, dpi):
    """Strong sensor noise must not be marked as edges on the background."""
    pixels, truth = make_scan(THREE_PHOTOS, dpi=DPI, background=background, seed=6)
    result = detect_photos(add_noise(pixels, 4.0, same_in_all_channels=True), dpi)
    assert_all_found(result, truth)
    assert not result.doubtful


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("sigma", [6.0, 8.0, 12.0])
def test_very_noisy_scan_is_right_or_doubtful(background, sigma):
    """With extreme noise a wrong box must never come back without a doubt."""
    pixels, truth = make_scan(THREE_PHOTOS, dpi=DPI, background=background, seed=6)
    result = detect_photos(add_noise(pixels, sigma), DPI)
    if result.doubtful:
        return
    assert_all_found(result, truth)


def test_scrap_touching_a_photo_is_doubtful():
    """A scrap that touches a print is joined to it; the crop would be off."""
    pixels, truth = make_scan(TWO_PHOTOS_WITH_ROOM, dpi=DPI, background="light", seed=3)
    # A paper scrap that overlaps the right edge of the first print.
    pixels = add_paper_scrap(pixels, (6.55, 2.2), (0.5, 0.5), angle=3, dpi=DPI, seed=1)
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 2
    assert result.photos[0].doubts != []
    assert result.photos[1].doubts == []
    assert_matches(result.photos[1], truth[1])


def test_300_dpi_scan_is_exact():
    pixels, truth = make_scan(THREE_PHOTOS, dpi=300, background="light", seed=21)
    result = detect_photos(pixels, 300)
    assert_all_found(result, truth)
    assert not result.doubtful


def test_300_dpi_scan_is_fast():
    """Detection on a 300 dpi scan of the whole glass takes a few seconds.

    A fixed limit in seconds fails when the machine is busy with other
    work, and the test suite itself runs many tests at once. So this test
    counts processor time of one thread, not clock time, and compares it
    with a fixed piece of work of the same kind that is timed right next
    to it. Both slow down by about the same amount on a busy machine.
    Measured on 2026-12-02: detection takes 20 to 25 times the reference,
    alone and with every core busy. The limit is 80, a little over three
    times that.
    """
    pixels, _ = make_scan(THREE_PHOTOS, dpi=300, background="light", seed=21)

    def reference() -> float:
        rng = np.random.default_rng(0)
        noise = rng.integers(0, 255, pixels.shape, dtype=np.uint8)
        start = time.process_time()
        cv2.GaussianBlur(noise, (0, 0), 3.0)
        cv2.cvtColor(noise, cv2.COLOR_RGB2LAB)
        cv2.resize(noise, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return time.process_time() - start

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        reference()  # first call pays for caches
        scan_times, reference_times = [], []
        for _ in range(2):
            start = time.process_time()
            detect_photos(pixels, 300)
            scan_times.append(time.process_time() - start)
            reference_times.append(reference())
    finally:
        cv2.setNumThreads(threads)
    ratio = min(scan_times) / min(reference_times)
    assert ratio < SPEED_LIMIT_RATIO, (scan_times, reference_times)


def test_input_is_not_changed():
    pixels, _ = make_scan(TWO_PHOTOS, dpi=DPI, background="light", seed=22)
    before = pixels.copy()
    detect_photos(pixels, DPI)
    assert np.array_equal(pixels, before)


def test_portrait_and_landscape_keep_their_sides():
    specs = [PhotoSpec((2.4, 3.4), (4, 6), 40.0), PhotoSpec((4.4, 9.0), (6, 4), -40.0)]
    pixels, truth = make_scan(specs, dpi=DPI, background="dark", seed=23)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth)
    assert result.photos[0].width < result.photos[0].height
    assert result.photos[1].width > result.photos[1].height


# ---------------------------------------------------------------------------
# Faults that other tools show: part of a photo missing, or a wrong angle
# ---------------------------------------------------------------------------

MM = 25.4
LID_COLOR = (236, 235, 233)   # the light lid of synth.py, as whole numbers
# The lid-colored cases must stay under this tilt error (degrees).
TILT_TOLERANCE = 0.05


def side_loss(found: PhotoBox, truth: PhotoBox) -> list[float]:
    """Pixels of the true photo that lie outside the found box, per side.

    The order is top, bottom, left, right. A positive number means that much
    of the photo is cut off on that side. A negative number means the box
    reaches that far past the photo.
    """
    a = np.radians(found.angle)
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-np.sin(a), np.cos(a)])
    rel = truth.corners() - np.array(found.center)
    along_u, along_v = rel @ u, rel @ v
    return [float(-along_v.min() - found.height / 2), float(along_v.max() - found.height / 2),
            float(-along_u.min() - found.width / 2), float(along_u.max() - found.width / 2)]


def one_photo_scan(picture, size=(6, 4), angle=2.0, dpi=300, background="light",
                   shadow=True, seed=0, canvas=(8.4, 7.0)):
    """A scan with one print in the middle. Returns (pixels, true box)."""
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle, picture=picture)
    pixels, truth = make_scan([spec], canvas_inches=canvas, dpi=dpi, background=background,
                              shadow=shadow, seed=seed)
    return pixels, truth[0]


# --- Dark bars and shadow strips along the scan edges ----------------------

BAR_CANVAS = (10.0, 12.0)
# Three prints, each at least 13 mm from every scan edge.
BAR_PHOTOS = [
    PhotoSpec((2.6, 3.5), (4, 6), 2.0),
    PhotoSpec((7.4, 3.6), (4, 6), -3.0),
    PhotoSpec((3.7, 9.4), (6, 4), 1.0),
]


def with_bars(pixels: np.ndarray, bars) -> np.ndarray:
    """Paint flat strips along scan edges. bars: (edge, width in pixels, level)."""
    out = pixels.copy()
    for edge, width, level in bars:
        if edge == "top":
            out[:width] = level
        elif edge == "bottom":
            out[-width:] = level
        elif edge == "left":
            out[:, :width] = level
        else:
            out[:, -width:] = level
    return out


@pytest.fixture(scope="module")
def bar_scan():
    """The clean scan, its true boxes, and what the program finds on it."""
    pixels, truth = make_scan(BAR_PHOTOS, canvas_inches=BAR_CANVAS, dpi=300, seed=3)
    clean = detect_photos(pixels, 300)
    assert_all_found(clean, truth)
    assert not clean.doubtful
    return pixels, truth, clean


def lid_color(pixels: np.ndarray, dpi: float) -> np.ndarray:
    """The lid color that detect_photos measures on this scan."""
    work = detect._working_copy(pixels, float(dpi))
    return detect._lid_band(work, detect._work_dpi(float(dpi)))[0]


BAR_CASES = {
    # The case from the research: a thin black bar and a wider gray shadow.
    "black bar and gray shadows": [("left", 6, 0), ("top", 20, 150), ("right", 20, 150)],
    "gray shadow on two edges": [("top", 20, 150), ("right", 20, 150)],
    "1 mm black bar on two edges": [("left", 12, 0), ("top", 12, 0)],
    "1 mm black bar on four edges": [(e, 12, 0) for e in ("top", "bottom", "left", "right")],
    "2 mm gray shadow on two edges": [("left", 24, 200), ("top", 24, 200)],
    "2 mm black bar on four edges": [(e, 24, 0) for e in ("top", "bottom", "left", "right")],
    "4 mm gray shadow on two edges": [("left", 47, 180), ("top", 47, 180)],
}


@pytest.mark.parametrize("name", list(BAR_CASES))
def test_bars_along_the_scan_edges_do_not_change_the_boxes(bar_scan, name):
    """Scanners leave dark bars and shadow strips at the scan edges.

    They must not change the measured lid color, and they must not be found
    as photos or join the photos into one region.
    """
    pixels, truth, clean = bar_scan
    barred = with_bars(pixels, BAR_CASES[name])
    assert np.abs(lid_color(barred, 300) - lid_color(pixels, 300)).max() <= 3.0
    result = detect_photos(barred, 300)
    assert not result.doubtful, [p.doubts for p in result.photos]
    assert len(result.photos) == len(truth)
    for found, same in zip(result.photos, clean.photos):
        # Same boxes as on the clean scan, within 2 pixels.
        assert corner_error(found, same) <= 2.0
        assert found.warnings == []


@pytest.mark.parametrize("depth_mm", [3.0, 4.0, 5.5, 7.0])
def test_deep_dark_bars_on_all_four_edges_make_the_scan_doubtful(depth_mm):
    """Bars this deep on every edge are taken for the background.

    The whole lid, with both prints on it, is then one light region with
    four straight sides. It must not pass as one large print.

    Bars of 3 mm cover half of the band lines. The lid then covers more
    of the scan than the bar color and is the background, so both prints
    are found. That result is right and needs no doubt.
    """
    dpi = 150
    specs = [PhotoSpec((4.25, 3.2), (6.0, 4.0), 2.0), PhotoSpec((4.25, 8.4), (7.0, 5.0), -3.0)]
    pixels, truth = make_scan(specs, dpi=dpi, seed=3)
    width = int(round(depth_mm * dpi / MM))
    barred = with_bars(pixels, [(edge, width, 20) for edge in ("top", "bottom", "left", "right")])
    result = detect_photos(barred, dpi)
    if len(result.photos) == len(truth) and not result.doubtful:
        assert_all_found(result, truth)
        return
    assert result.doubtful
    if len(result.photos) == 1:
        assert detect.DOUBT_TOO_BIG in result.photos[0].doubts


def test_box_close_to_all_four_scan_borders_fills_the_scan():
    near = 9.0 / MM * 150
    assert detect._fills_the_scan(PhotoBox((600.0, 800.0), 1200 - 2 * near, 1600 - 2 * near, 0.0),
                                  1200, 1600, 150.0)
    # An 8x10 print on a glass of 8.5 x 11.7 inches has room on one side.
    assert not detect._fills_the_scan(PhotoBox((637.5, 877.5), 1200.0, 1500.0, 0.5),
                                      1275, 1755, 150.0)


def test_bars_on_a_dark_background_do_not_change_the_boxes():
    pixels, truth = make_scan(BAR_PHOTOS, canvas_inches=BAR_CANVAS, dpi=150,
                              background="dark", seed=3)
    # A pale strip, as the white rim of a lid looks next to a dark sheet.
    barred = with_bars(pixels, [("left", 9, 230), ("bottom", 9, 230)])
    result = detect_photos(barred, 150)
    assert result.background_is_dark
    assert_all_found(result, truth)
    assert not result.doubtful


def test_photo_that_reaches_an_edge_bar_touches_the_border():
    """Part of such a photo may lie under the bar, so it is doubtful."""
    gap = 3.0 / MM
    specs = [PhotoSpec((gap + 2.0, gap + 3.0), (4, 6), 0.0), BAR_PHOTOS[1], BAR_PHOTOS[2]]
    pixels, truth = make_scan(specs, canvas_inches=BAR_CANVAS, dpi=300, seed=3)
    # 4 mm deep: the first print lies 3 mm from the scan edge.
    barred = with_bars(pixels, [("left", 47, 180), ("top", 47, 180)])
    result = detect_photos(barred, 300)
    assert len(result.photos) == 3
    assert result.photos[0].doubts == [detect.DOUBT_TOUCHES_BORDER]
    assert result.photos[0].touches_border
    for found, index in zip(result.photos[1:], output_order(truth)[1:]):
        assert found.doubts == []
        assert_matches(found, truth[index])


def test_photo_along_a_scan_edge_is_not_taken_for_a_bar():
    """A print that hangs over the scan edge is marked along that edge too.

    It is deeper than a scanner bar, so it stays and gets the usual doubt.
    """
    mask = np.zeros((300, 400), np.uint8)
    mask[:120, 20:380] = 255          # covers 90% of the top edge, 30 mm deep
    before = mask.copy()
    assert detect._edge_bars(mask) == [0, 0, 0, 0]
    assert np.array_equal(mask, before)
    mask[:8] = 255                    # a 2 mm bar along the whole top edge
    mask[150:, :3] = 255              # and a short mark at the left edge
    cleared = detect._edge_bars(mask)
    assert cleared == [0, 0, 0, 0]    # the bar and the print together are too deep
    mask[:] = 0
    mask[:8] = 255
    mask[150:, :3] = 255
    assert detect._edge_bars(mask) == [8 + detect.EDGE_BAR_PAD_PX, 0, 0, 0]
    assert not mask[:9].any() and mask[150:, :3].all()


# --- A side that looks like the lid ----------------------------------------


def lid_edge_picture(size, dpi, depth_mm, sides=("top",), seed=0) -> np.ndarray:
    """A picture whose outer part has the lid color on the given sides."""
    w, h = int(size[0] * dpi), int(size[1] * dpi)
    picture = make_picture(w, h, "scene", seed)
    rng = np.random.default_rng(seed)
    lid = np.array(LID_COLOR, np.float32) + rng.standard_normal((h, w, 1)).astype(np.float32) * 1.3
    lid = np.clip(lid, 0, 255).astype(np.uint8)
    d = int(round(depth_mm / MM * dpi))
    cover = np.zeros((h, w), bool)
    if "top" in sides:
        cover[:d] = True
    if "bottom" in sides:
        cover[h - d:] = True
    if "left" in sides:
        cover[:, :d] = True
    if "right" in sides:
        cover[:, w - d:] = True
    picture[cover] = lid[cover]
    return picture


@pytest.mark.parametrize("size", [(6, 4), (7, 5)])
@pytest.mark.parametrize("depth_mm", [3.0, 5.0, 7.0])
def test_lid_colored_sky_with_a_shadow_line_is_not_cut_short(size, depth_mm):
    """The cut would be under 8%, so the size check cannot see it.

    The paper edge still casts a thin shadow line (half the usual strength
    here), and the search at full resolution has to reach it.
    """
    picture = lid_edge_picture(size, 300, depth_mm)
    pixels, truth = one_photo_scan(picture, size, shadow=0.5)
    result = detect_photos(pixels, 300)
    assert len(result.photos) == 1
    photo = result.photos[0]
    assert_matches(photo, truth)
    assert photo.doubts == [] and photo.warnings == []


@pytest.mark.parametrize("side, size", [("left", (6, 4)), ("bottom", (4, 6)), ("right", (7, 5))])
def test_lid_colored_side_is_found_on_any_side(side, size):
    picture = lid_edge_picture(size, 300, 6.0, sides=(side,), seed=2)
    pixels, truth = one_photo_scan(picture, size, angle=-3.0, shadow=0.5, seed=2)
    result = detect_photos(pixels, 300)
    assert len(result.photos) == 1
    assert_matches(result.photos[0], truth)
    assert not result.doubtful


@pytest.mark.parametrize("depth_mm", [3.0, 5.0, 7.0])
def test_lid_colored_sky_with_a_very_faint_shadow_line_is_full_or_doubtful(depth_mm):
    """One faint line outside a photo that is short on that side is a doubt."""
    picture = lid_edge_picture((6, 4), 300, depth_mm)
    pixels, truth = one_photo_scan(picture, shadow=0.2)
    photo = detect_photos(pixels, 300).photos[0]
    if corner_error(photo, truth) > EDGE_TOLERANCE:
        assert photo.doubts == [detect.DOUBT_FAINT_BORDER]


@pytest.mark.parametrize("depth_mm", [3.0, 5.0, 7.0])
def test_lid_colored_sky_without_a_shadow_line_is_full_or_doubtful(depth_mm):
    """No shadow line marks this paper edge. The print size says where it is.

    The empty-area model may find the paper edge by itself. Otherwise the
    box is 4x6 in one direction and short in the other, and either the
    missing side is put back, with a warning, or the photo is doubtful.
    """
    picture = lid_edge_picture((6, 4), 300, depth_mm)
    pixels, truth = one_photo_scan(picture, shadow=False)
    photo = detect_photos(pixels, 300).photos[0]
    if max(side_loss(photo, truth)) > 1.0 / MM * 300:
        assert photo.doubts == [detect.DOUBT_CUT_SHORT.format(
            size="4x6", first="top", second="bottom")]
    else:
        assert photo.doubts == []
        assert photo.warnings in ([], [detect.WARN_EXTENDED.format(side="top", size="4x6")])


def test_ratio_warning_limits():
    dpi = 300.0
    for w, h, off in ((6, 4, False), (4, 6, False), (7, 5, False),
                      (5.91, 3.94, False),     # 10 x 15 cm
                      (7.09, 5.12, False),     # 13 x 18 cm
                      (6, 3.9, True), (6, 4.1, True), (5.86, 4, True), (7, 4.88, True),
                      (5, 3.5, False)):        # not a known size: the size warning covers it
        assert detect._ratio_is_off(w * dpi, h * dpi, dpi) == off, (w, h)
    assert detect.RATIO_TOLERANCE == 0.02


def test_lid_colored_frame_with_shadow_on_two_sides_is_full_or_doubtful():
    """The far search finds the paper edge where it casts a shadow.

    The empty-area model may find the other two sides as well. If it does
    not, they stay cut short, and the photo must not pass as a clean result.
    """
    picture = lid_edge_picture((6, 4), 300, 5.0, sides=("top", "bottom", "left", "right"))
    pixels, truth = one_photo_scan(picture, shadow=False)
    for side in ("bottom", "right"):
        pixels = add_side_shadow(pixels, truth, side, (6, 6), strength=0.2)
    photo = detect_photos(pixels, 300).photos[0]
    loss = side_loss(photo, truth)
    assert abs(loss[1]) <= EDGE_TOLERANCE and abs(loss[3]) <= EDGE_TOLERANCE
    if all(abs(v) <= EDGE_TOLERANCE for v in loss):
        assert photo.doubts == []
        return
    # Cut by 5 mm on the two sides without a shadow.
    assert loss[0] > 50 and loss[2] > 50
    assert photo.doubts == [detect.DOUBT_EDGE_PARTLY_FOUND_LIGHT]
    assert detect.ADVICE_DARK_SHEET in photo.doubts[0]


def test_search_distances_cover_the_size_tolerance():
    # At least 5 mm each way, and outward as far as the size check is blind:
    # 8% of the 5 inch side of a 5x7 print.
    assert detect.SEARCH_IN_INCHES * MM >= 5.0
    assert detect.SEARCH_FAR_INCHES >= detect.SIZE_TOLERANCE * 5.0
    assert detect.SEARCH_OUT_INCHES < detect.SEARCH_FAR_INCHES


# --- Things that lie against a photo ---------------------------------------


@pytest.mark.parametrize("radius", [40, 60])
def test_dark_speck_touching_a_side_does_not_move_it(radius):
    """The speck pushes the rough rectangle out by up to 5 mm at 600 dpi."""
    dpi = 600
    spec = PhotoSpec((3.6, 2.6), (6, 4), 0.0)
    pixels, truth = make_scan([spec], canvas_inches=(7.6, 5.2), dpi=dpi, seed=0)
    right = int((3.6 + 3.0) * dpi)
    cv2.circle(pixels, (right + radius - 2, int(2.6 * dpi)), radius, (50, 50, 50), -1, cv2.LINE_AA)
    photo = detect_photos(pixels, dpi).photos[0]
    assert abs(photo.width - 6 * dpi) <= 3.0
    assert_matches(photo, truth[0], edge_tolerance=6.0)
    assert photo.doubts == [] and photo.warnings == []


STRIPS = {
    "white scrap along most of the side": ((0.3, 3.0), (246, 244, 236)),
    "thin dark strip": ((0.15, 3.9), (60, 60, 60)),
    "gray strip along the whole side": ((0.3, 4.0), (120, 120, 120)),
}


@pytest.mark.parametrize("name", list(STRIPS))
@pytest.mark.parametrize("gap_mm", [0.0, 0.5])
def test_strip_lying_against_a_side_is_doubtful(name, gap_mm):
    """The strip's outer edge is as straight as a paper edge.

    Nothing of the photo is lost, but the crop holds the strip. The photo is
    then larger than a print in one direction, with its real edge inside.
    """
    dpi = 300
    (strip_w, strip_h), color = STRIPS[name]
    spec = PhotoSpec((3.6, 2.6), (6, 4), 0.0)
    pixels, truth = make_scan([spec], canvas_inches=(7.6, 5.2), dpi=dpi, seed=0)
    center_x = 3.6 + 3.0 + strip_w / 2 + gap_mm / MM
    pixels = add_paper_scrap(pixels, (center_x, 2.6), (strip_w, strip_h), 0.0, dpi=dpi, color=color)
    photo = detect_photos(pixels, dpi).photos[0]
    loss = side_loss(photo, truth[0])
    assert max(loss) <= EDGE_TOLERANCE, "nothing of the photo may be lost"
    if min(loss) < -1.0 / MM * dpi:
        assert photo.doubts == [detect.DOUBT_EXTRA_STRIP.format(side="right")]


@pytest.mark.parametrize("background", ["light", "dark"])
def test_white_bordered_print_larger_than_its_print_size_is_not_doubtful(background):
    """A 13 x 18 cm print is 3 mm larger than 5x7 both ways.

    Its white border puts a straight line inside every side. That is not a
    strip lying against the photo.
    """
    size = (180 / MM, 130 / MM)
    spec = PhotoSpec((4.2, 3.5), size, 2.0, white_border_inches=3.0 / MM)
    pixels, truth = make_scan([spec], canvas_inches=(8.4, 7.0), dpi=300,
                              background=background, seed=5)
    result = detect_photos(pixels, 300)
    assert_all_found(result, truth)
    assert not result.doubtful
    assert result.photos[0].warnings == []


# --- One side that follows a false straight line ---------------------------


def band_picture(size, dpi, color, degrees=1.0, seed=3) -> np.ndarray:
    """A picture with a band along its top edge in the given color.

    The lower boundary of the band is a straight line, tilted against the
    paper edge. The band is zero deep at the left end.
    """
    w, h = int(size[0] * dpi), int(size[1] * dpi)
    picture = make_picture(w, h, "scene", seed)
    depth = (np.arange(w) + 0.5) * np.tan(np.radians(degrees))
    picture[(np.arange(h) + 0.5)[:, None] < depth[None, :]] = color
    return picture


def test_agreeing_sides_picks_the_largest_group():
    pick = detect._agreeing_sides
    # One side follows a false line: the other three agree.
    assert pick({0: 0.97, 1: -0.01, 2: -0.01, 3: 0.0}, 0.0) == [1, 2, 3]
    assert pick({0: 0.0, 1: 0.69, 2: 0.01, 3: -0.01}, 0.0) == [0, 2, 3]
    # Two against two: the pair closer to the rough rectangle wins.
    assert pick({0: 0.0, 1: 0.01, 2: 0.9, 3: 0.91}, 0.05) == [0, 1]
    assert pick({0: 0.0, 1: 0.01, 2: 0.9, 3: 0.91}, 0.8) == [2, 3]
    # Fewer than two sides agree.
    assert pick({0: 0.0, 1: 1.0}, 0.0) == []
    assert pick({2: 0.4}, 0.0) == []
    assert pick({}, 0.0) == []
    assert detect.SIDE_ANGLE_TOLERANCE == 0.3


@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("tilt", [1.5, -2.0])
def test_shadow_wedge_under_one_side_does_not_turn_the_photo(background, tilt):
    """The outer rim of the wedge is straight, but 0.7 degrees off the photo."""
    pixels, truth = one_photo_scan(make_picture(1800, 1200, "scene", 3), angle=tilt,
                                   background=background, seed=7)
    pixels = add_side_shadow(pixels, truth, "bottom", (0.0, 22.0))
    result = detect_photos(pixels, 300)
    assert len(result.photos) == 1
    photo = result.photos[0]
    assert abs(photo.angle - truth.angle) <= TILT_TOLERANCE
    # The bottom side is the paper edge, not the rim of the shadow.
    assert_matches(photo, truth)
    assert photo.doubts == [] and photo.warnings == []


@pytest.mark.parametrize("background, shadow", [("light", False), ("light", 0.2), ("dark", False)])
@pytest.mark.parametrize("tilt", [1.5, -2.0])
def test_band_tilted_against_the_photo_does_not_turn_it(background, shadow, tilt):
    """A band in the background color along the top edge, 1 degree off.

    Its lower boundary is all the top side can find. The other three sides
    set the tilt. The top side is not used and the report names it.
    """
    color = LID_COLOR if background == "light" else (12, 12, 13)
    pixels, truth = one_photo_scan(band_picture((6, 4), 300, color), angle=tilt,
                                   background=background, shadow=shadow, seed=7)
    result = detect_photos(pixels, 300)
    assert len(result.photos) == 1
    photo = result.photos[0]
    assert abs(photo.angle - truth.angle) <= TILT_TOLERANCE
    loss = side_loss(photo, truth)
    # Nothing of the photo is cut off, the band included.
    assert max(loss) <= EDGE_TOLERANCE
    assert all(abs(x) <= EDGE_TOLERANCE for x in loss[1:])
    if abs(loss[0]) > EDGE_TOLERANCE:
        assert photo.doubts == [detect.DOUBT_SIDE_DROPPED.format(side="top")]
    else:
        assert photo.doubts in ([], [detect.DOUBT_SIDE_DROPPED.format(side="top")])


@pytest.mark.parametrize("tilt", [1.5, -2.0])
def test_band_with_a_clear_shadow_line_is_measured_on_all_sides(tilt):
    pixels, truth = one_photo_scan(band_picture((6, 4), 300, LID_COLOR), angle=tilt, seed=7)
    result = detect_photos(pixels, 300)
    assert_all_found(result, [truth])
    assert abs(result.photos[0].angle - truth.angle) <= TILT_TOLERANCE
    assert not result.doubtful


def test_sides_that_all_disagree_keep_the_rough_tilt(monkeypatch):
    pixels, truth = make_scan(TWO_PHOTOS, dpi=DPI, background="light", seed=2)
    rough = []
    real_rough = detect._rough_regions

    def remember(*args, **kwargs):
        regions, labels = real_rough(*args, **kwargs)
        rough.extend(r.angle for r in regions)
        return regions, labels

    monkeypatch.setattr(detect, "_rough_regions", remember)
    monkeypatch.setattr(detect, "_agreeing_sides", lambda turns, rough_turn: [])
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 2
    for photo in result.photos:
        assert photo.doubts == [detect.DOUBT_TILT_NOT_MEASURED]
        assert any(photo.angle == angle for angle in rough)
        # The rough rectangle still holds the whole photo.
        box = min(truth, key=lambda t: abs(t.center[1] - photo.center[1]))
        assert max(side_loss(photo, box)) <= EDGE_TOLERANCE


@pytest.mark.parametrize("angle", [46.0, -46.0, 45.3, -45.2, 30.0])
def test_side_names_follow_the_frame_after_folding(angle):
    """A side named in a doubt is the side as it lies in the output."""
    center, width, height = (500.0, 400.0), 300.0, 200.0
    old_sides = [frame[0] for frame in detect._side_frames(center, width, height, angle)]
    new_angle, new_width, new_height, order = detect._fold_tilt(angle, width, height)
    assert -45.0 <= new_angle <= 45.0
    assert (new_angle == angle) == (abs(angle) <= 45.0)
    new_sides = [frame[0] for frame in detect._side_frames(center, new_width, new_height, new_angle)]
    for k, middle in enumerate(new_sides):
        assert np.allclose(middle, old_sides[order[k]]), (k, order)
    assert detect.SIDE_NAMES == ("top", "bottom", "left", "right")
    for name in detect.SIDE_NAMES:
        assert name in detect.DOUBT_SIDE_DROPPED.format(side=name)
        assert name in detect.DOUBT_EXTRA_STRIP.format(side=name)


# ---------------------------------------------------------------------------
# Sample scans made by tools/make_samples.py
# ---------------------------------------------------------------------------

WARNING_TEXT = {
    "tilt": detect.WARN_TILT,
    "size": detect.WARN_SIZE,
    "size_skipped": detect.WARN_SIZE_SKIPPED,
}
# Words of the warnings that samples/truth.json lists under allow_warnings.
ALLOWED_WARNING_WORDS = {
    "extended": "edge looks like the lid",
}
DOUBT_TEXT = {
    "not_rectangle": detect.DOUBT_NOT_RECTANGLE,
    "too_big": detect.DOUBT_TOO_BIG,
    "touches_border": detect.DOUBT_TOUCHES_BORDER,
}


def test_not_rectangle_texts_start_the_same_way():
    # tools/check_samples.py looks for these words in every variant.
    start = "region is not close to a rectangle, two photos may touch"
    assert detect.DOUBT_NOT_RECTANGLE == start
    assert detect.DOUBT_NOT_RECTANGLE_LIGHT.startswith(start)
    assert detect.DOUBT_NOT_RECTANGLE_DARK.startswith(start)
    assert detect.ADVICE_DARK_SHEET in detect.DOUBT_NOT_RECTANGLE_LIGHT
    assert detect.ADVICE_DARK_SHEET in detect.DOUBT_FAINT_BORDER


def test_extended_warning_has_the_words_the_sample_checks_look_for():
    # tools/check_samples.py and test_sample_scan find the warning by these words.
    assert ALLOWED_WARNING_WORDS["extended"] in detect.WARN_EXTENDED


def _sample_scans():
    if not TRUTH.is_file():
        return []
    return json.loads(TRUTH.read_text())["scans"]


def _truth_box(photo: dict) -> PhotoBox:
    return PhotoBox(center=tuple(photo["center"]), width=photo["width"],
                    height=photo["height"], angle=photo["angle"])


def _lost_and_extra(found: PhotoBox, truth: PhotoBox, shape) -> tuple[float, float]:
    """How far the print reaches outside the found box, and the box outside
    the print, in pixels. Only the parts on the scan count."""
    from judge import outside_distance, visible_polygon
    paper = visible_polygon(truth.corners(), shape)
    box = visible_polygon(found.corners(), shape)
    return outside_distance(paper, box), outside_distance(box, paper)


def test_lost_and_extra_of_a_short_box():
    truth = PhotoBox((500.0, 400.0), 600.0, 400.0, 0.0)
    short = PhotoBox((510.0, 400.0), 580.0, 400.0, 0.0)   # 20 px missing on the left
    lost, extra = _lost_and_extra(short, truth, (800, 1000))
    assert lost == pytest.approx(20.0, abs=0.01) and extra == pytest.approx(0.0, abs=0.01)
    lost, extra = _lost_and_extra(truth, short, (800, 1000))
    assert lost == pytest.approx(0.0, abs=0.01) and extra == pytest.approx(20.0, abs=0.01)


@pytest.mark.skipif(not TRUTH.is_file(), reason="samples/truth.json is absent")
@pytest.mark.parametrize("scan", _sample_scans(), ids=lambda s: s["file"])
def test_sample_scan(scan):
    path = SAMPLES / scan["file"]
    if not path.is_file():
        pytest.skip(f"{path.name} is absent")
    from photosplit.imagefile import read_image

    image = read_image(path)
    assert image.dpi == scan["dpi"]
    result = detect_photos(image.pixels, image.dpi)
    expect = scan["expect"]
    truth = scan["photos"]
    # Tolerance in pixels grows with the resolution: 3 pixels at 300 dpi.
    tolerance = EDGE_TOLERANCE * max(1.0, scan["true_dpi"] / 300.0)

    assert result.background_is_dark == (scan["background"] == "dark")
    assert result.size_check_skipped == expect["size_check_skipped"]
    all_doubts = [d for p in result.photos for d in p.doubts] + result.doubts

    if expect["outcome"] == "ok":
        # On some scans nothing in the pixels marks one print side. A doubt
        # is then as good as a full box, and a photo that carries a doubt
        # is not compared with the truth.
        doubt_allowed = bool(expect.get("doubt_allowed"))
        assert doubt_allowed or not result.doubtful, all_doubts
        if doubt_allowed and result.doubtful and len(result.photos) != len(truth):
            # Prints that touch may come back as one doubtful region. Every
            # photo that is not one whole print must then carry a doubt.
            for found in result.photos:
                full_size = any(corner_error(found, _truth_box(p)) <= tolerance for p in truth)
                assert full_size or found.doubts, found
            return
        assert len(result.photos) == len(truth)
        for found, photo in zip(result.photos, truth):
            if found.doubts:
                # The doubt excuses only the part of the print that looks
                # like the lid: its white border and its lid colored side.
                # The box may be short by that much and no more, and it
                # may not reach past the paper.
                hidden = (photo.get("white_border_inches", 0.0)
                          + photo.get("background_colored_depth_inches", 0.0)) * scan["true_dpi"]
                box = _truth_box(photo)
                lost, extra = _lost_and_extra(found, box, image.pixels.shape)
                assert lost <= hidden + tolerance, (found, box)
                assert extra <= tolerance, (found, box)
                continue
            # A few photos hide their own paper edge and have a wider limit.
            limit = photo.get("edge_limit_px", EDGE_TOLERANCE) * tolerance / EDGE_TOLERANCE
            assert_matches(found, _truth_box(photo), limit)
            # Warnings that may be there but need not be.
            allowed = [w for w in found.warnings
                       if any(word in w for word in (ALLOWED_WARNING_WORDS[code]
                                                     for code in photo.get("allow_warnings", [])))]
            rest = [w for w in found.warnings if w not in allowed]
            assert sorted(rest) == sorted(WARNING_TEXT[w] for w in photo["expect_warnings"])
        return

    # Doubtful scans, and the known weak case, must be reported as doubtful.
    assert result.doubtful
    for reason in expect["doubt_reasons"]:
        assert DOUBT_TEXT[reason] in all_doubts
    if expect["outcome"] == "doubtful" and len(result.photos) == len(truth):
        for found, photo in zip(result.photos, truth):
            # Expected warnings are there with or without a doubt.
            for warning in photo["expect_warnings"]:
                assert WARNING_TEXT[warning] in found.warnings
            if photo["expect_doubts"]:
                for reason in photo["expect_doubts"]:
                    assert DOUBT_TEXT[reason] in found.doubts
                assert found.touches_border == photo["touches_border"]
                if photo["expect_doubts"] == ["touches_border"]:
                    # A print that runs off the glass: the part on the glass
                    # is found.
                    error = visible_box_error(found, _truth_box(photo), image.pixels.shape)
                    assert error <= tolerance, (found, photo)
            else:
                assert_matches(found, _truth_box(photo), tolerance)
                assert found.doubts == []
    if expect["outcome"] == "doubtful_or_missed":
        # A box that is not the full print must carry its own doubt.
        for found in result.photos:
            full_size = any(corner_error(found, _truth_box(p)) <= tolerance for p in truth)
            assert full_size or found.doubts, found
