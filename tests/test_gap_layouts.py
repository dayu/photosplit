"""Packed prints that enclose an area of bare lid."""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from photosplit.detect import DOUBT_CUT_CROSSES, detect_photos
from synth import PhotoSpec, make_picture, make_scan
from test_gaps import DPI, EDGE_TOLERANCE_PX, MM, assert_all_found


@pytest.mark.parametrize(("gap_mm", "resolution", "mirror"), [
    (0.0, DPI, False),
    (0.5, None, True),
    (1.0, DPI, True),
])
def test_four_prints_around_exposed_lid(gap_mm, resolution, mirror):
    # Each outer edge is continuous. The only way to reach the central lid
    # is through one of the short gaps, which end against different prints.
    gap = gap_mm / MM
    margin = 10 / MM
    width, height, short = 5.0, 4.75, 3.5
    scan_w, scan_h = width + short + gap, height + short + gap
    slots = [(0, 0, width, short), (width + gap, 0, short, height),
             (short + gap, height + gap, width, short), (0, short + gap, short, height)]
    specs = []
    for x, y, w, h in slots:
        cx = x + w / 2
        specs.append(PhotoSpec((margin + (scan_w - cx if mirror else cx), margin + y + h / 2),
                               (w, h), 0))
    pixels, truth = make_scan(specs, canvas_inches=(scan_w + 2 * margin, scan_h + 2 * margin),
                              dpi=DPI, shadow=0.3)
    if gap_mm == 0:
        for box in truth:
            cv2.polylines(pixels, [np.round(box.corners()).astype(np.int32)], True,
                          (208, 203, 198), 1, cv2.LINE_AA)
    found = detect_photos(pixels, resolution)
    # With a gap the boxes are within half a millimeter (1.7 px measured).
    # The zero-gap fixture draws both edges on integer pixels and the cut
    # may lie on either: allow 1 mm and one source pixel (6.1 px measured),
    # and require the seam warnings.
    tolerance = EDGE_TOLERANCE_PX
    if gap_mm == 0:
        tolerance = DPI / MM + 1
        assert all(DOUBT_CUT_CROSSES in photo.doubts for photo in found.photos)
    assert_all_found(found, truth, pixels.shape, tolerance=tolerance)


def test_pale_patch_with_two_lines_in_one_photo_stays_whole():
    picture = make_picture(900, 600, "scene", seed=4)
    picture[260:440, 360:540] = (236, 234, 232)
    cv2.line(picture, (0, 260), (360, 260), (208, 203, 198), 1, cv2.LINE_AA)
    cv2.line(picture, (539, 0), (539, 260), (208, 203, 198), 1, cv2.LINE_AA)
    specs = [PhotoSpec((4, 3), (6, 4), 0, picture=picture)]
    pixels, truth = make_scan(specs, canvas_inches=(8, 6), dpi=DPI, shadow=0.3)
    found = detect_photos(pixels, DPI)
    assert_all_found(found, truth, pixels.shape)
    assert not found.doubtful


@pytest.mark.parametrize(("tilt", "offset_mm"), [(2.0, 1.4), (-1.0, 0.0), (3.0, 1.4)])
def test_visible_wedge_splits_two_prints_through_corner_contact(tilt, offset_mm):
    # The tilted print leaves a wedge of bare lid at one end, then covers
    # the corner of its neighbor by 0.8 to 1.9 mm at the other end.
    specs = [PhotoSpec((2.25, 3), (3.5, 5), picture="dark"),
             PhotoSpec((5.75 + offset_mm / MM, 3), (3.5, 5), tilt, picture="scene")]
    pixels, truth = make_scan(specs, canvas_inches=(8, 6), dpi=DPI, shadow=0.3)
    result = detect_photos(pixels, DPI)
    assert_all_found(result, truth, pixels.shape, tolerance=DPI / MM)
    assert all(DOUBT_CUT_CROSSES in photo.doubts for photo in result.photos)


def test_tapered_gap_stops_at_crosswise_print_without_dpi():
    # Two prints at different tilts sit to the left of a tall print. Extending
    # their shared gap across the scan would slice the tall print in two.
    specs = [PhotoSpec((3, 2.25), (5, 3.5), picture="dark"),
             PhotoSpec((3, 5.75 + 1.4 / MM), (5, 3.5), -2),
             PhotoSpec((7.1, 4), (3, 7))]
    pixels, truth = make_scan(specs, canvas_inches=(9, 8), dpi=DPI, shadow=0.3)
    assert_all_found(detect_photos(pixels, None), truth, pixels.shape, tolerance=DPI / MM)


def test_real_wedge_beside_a_tapered_stripe_inside_one_print():
    # Both strips show the lid color and taper to a point. Only the
    # upper one has two independently tilted paper rectangles around it.
    picture = make_picture(1050, 600, style="dark")
    cv2.fillPoly(picture, [np.array([(525, 0), (546, 0), (525, 490)], np.int32)],
                 (236, 234, 232))
    specs = [PhotoSpec((2.25, 3), (3.5, 5), picture="dark"),
             PhotoSpec((5.75 + 1.4 / MM, 3), (3.5, 5), 2),
             PhotoSpec((4, 8.5), (7, 4), picture=picture)]
    pixels, truth = make_scan(specs, canvas_inches=(8, 11), dpi=DPI, shadow=0.3)
    assert_all_found(detect_photos(pixels, DPI), truth, pixels.shape, tolerance=DPI / MM)


@pytest.mark.parametrize(("tilt", "width", "dpi", "known", "turn"),
                         [(-1.0, 4.0, 150, True, False), (-1.0, 3.5, 150, False, True),
                          (-1.0, 4.0, 300, True, True), (1.25, 4.0, 200, False, False)])
def test_short_wedge_splits_prints_that_overlap_at_a_corner(tilt, width, dpi, known, turn):
    # The tilted print covers the corner of its neighbor by 1.5 mm. The
    # wedge of lid left at the other end is under 1 mm wide and about
    # 30 mm long: too short for a gap line.
    offset = 2.5 * math.tan(math.radians(abs(tilt))) - 1.5 / MM
    specs = [PhotoSpec((0.5 + width / 2, 3), (width, 5), picture="dark"),
             PhotoSpec((0.5 + 1.5 * width + offset, 3), (width, 5), tilt, picture="scene")]
    canvas = (1.2 + 2 * width, 6)
    if turn:
        specs = [replace(p, center_inches=p.center_inches[::-1], size_inches=p.size_inches[::-1],
                         angle=-p.angle) for p in specs]
        canvas = canvas[::-1]
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, shadow=0.3)
    result = detect_photos(pixels, dpi if known else None)
    assert_all_found(result, truth, pixels.shape, tolerance=dpi / MM)
    # The prints overlap, so the cut runs over a picture.
    assert all(DOUBT_CUT_CROSSES in photo.doubts for photo in result.photos)


@pytest.mark.parametrize("seed", [3, 17])
@pytest.mark.parametrize("length", [200, 300])
@pytest.mark.parametrize("dpi", [DPI, None])
def test_short_pale_wedge_inside_one_print_stays_whole(seed, length, dpi):
    # A pale wedge in the picture, 5 pixels wide at the top edge of the
    # print and 34 or 51 mm long, has the shape of a short wedge of lid.
    # Both parts would keep the tilt of the one print, so it is not cut.
    picture = make_picture(900, 600, "scene", seed=seed)
    cv2.fillPoly(picture, [np.array([(450, 0), (455, 0), (450, length)], np.int32)],
                 (236, 234, 232))
    pixels, truth = make_scan([PhotoSpec((4, 3), (6, 4), 1.0, picture=picture)],
                              canvas_inches=(8, 6), dpi=DPI, seed=seed, shadow=0.3)
    result = detect_photos(pixels, dpi)
    assert_all_found(result, truth, pixels.shape)
    assert not result.doubtful
