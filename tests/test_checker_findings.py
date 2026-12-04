"""Faults that independent checks found in the merged white-lid code.

Each test names the fault. A wrong result is acceptable here only with a
doubt that a hand check would follow; the worst result is part of a print,
or a whole print, missing with no doubt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from photosplit.detect import (LEARNED_SIZE_MIN_PRINTS, PhotoBox, _band_keeps_hue,
                               _even_gap_across, _far_short_of_learned, _overlap_area,
                               _same_border, _side_frames, detect_photos)
from judge import judge

MM = 25.4


def _box(center, width, height, angle=0.0):
    return PhotoBox(center=center, width=width, height=height, angle=angle, fill=1.0,
                    touches_border=False, warnings=[], doubts=[])


def _case(description):
    """The check_packed case with this description (see check_packed.describe)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import check_packed
    for _, rows in check_packed.fake_sets(True).values():
        for _, case in rows:
            if check_packed.describe(case) == description:
                return check_packed, case
    raise LookupError(description)


def _bench(description):
    check_packed, case = _case(description)
    pixels, truth = check_packed.make_case_scan(case)
    full = {**check_packed.DEFAULTS, **case}
    result = detect_photos(pixels, full["dpi"] if full["known"] else None)
    return result, judge(result.photos, result.doubts, [t.corners() for t in truth],
                         pixels.shape, check_packed.TOLERANCE_MM * full["dpi"] / MM)


def test_overlap_area_counts_boxes_that_share_a_side():
    """A part of a photo shares a side with the photo. cv2's
    intersectConvexConvex gives 0 there; the part must count as inside."""
    whole = _box((434.0, 587.0), 750.0, 1056.0)
    part = _box((434.0, 852.0), 750.0, 525.0)
    assert _overlap_area(whole.corners(), part.corners()) == pytest.approx(750.0 * 525.0)
    turned = _box((434.0, 852.0), 525.0, 750.0, 90.0)
    assert _overlap_area(whole.corners(), turned.corners()) == pytest.approx(750.0 * 525.0)
    away = _box((434.0, 1200.0), 750.0, 525.0)
    assert _overlap_area(whole.corners(), away.corners()) == pytest.approx(750.0 * 177.5)


def test_band_of_pale_sky_and_lid_does_not_keep_its_hue():
    """The slow-change rule for a lid with a weaker lamp is meant for a lid
    that keeps its hue. A band of pale blue sky along three scan edges and
    gray lid along the fourth is no such lid."""
    work = np.full((200, 120, 3), (221.0, 229.0, 239.0), np.float32)
    work[190:] = (235.0, 234.0, 232.0)
    band = np.ones((200, 120), bool)
    assert not _band_keeps_hue(work, band, np.array([225.0, 232.0, 240.0]), 100.0)
    darker = np.full((200, 120, 3), 236.0, np.float32) * np.linspace(0.95, 1.0, 120)[None, :, None]
    assert _band_keeps_hue(darker, band, np.array([233.0, 233.0, 233.0]), 100.0)


def test_white_border_beside_a_pale_picture_counts_as_border():
    """No line marks where a pale sky starts inside the white border, so its
    width cannot be measured. The strip inside the side is still blank paper
    and the side has its border. A side where the picture starts at once has
    none."""
    rng = np.random.default_rng(2)
    pixels = np.full((700, 500, 3), 240, np.uint8)
    pixels[100:600, 100:400] = (253, 252, 250)
    pixels[140:560, 140:360] = rng.integers(30, 200, (420, 220, 3), dtype=np.uint8)
    pixels[140:200, 140:360] = (250, 248, 246)
    frames = _side_frames((250.0, 350.0), 300.0, 500.0, 0.0)
    assert _same_border(pixels, frames[0], frames[1], 40.0, 300.0)
    cut = _side_frames((250.0, 370.0), 220.0, 460.0, 0.0)
    assert not _same_border(pixels, cut[2], frames[1], 40.0, 300.0)


def test_box_far_short_of_the_size_the_other_prints_share():
    dpi = 150.0
    learned = [(2.5, 3.5, LEARNED_SIZE_MIN_PRINTS)]
    assert _far_short_of_learned(2.5 * dpi, 1.37 * dpi, dpi, learned) == ("2.5x3.5", (0, 1))
    assert _far_short_of_learned(2.5 * dpi, 3.0 * dpi, dpi, learned) is None
    assert _far_short_of_learned(2.5 * dpi, 1.37 * dpi, dpi,
                                 [(2.5, 3.5, LEARNED_SIZE_MIN_PRINTS - 1)]) is None


def test_even_gap_across_a_box_but_not_along_its_edge():
    """Two 2.5x3.5 prints, end to end at 150 dpi, put together into one box
    with an even gap line of lid where they meet."""
    class Gaps:
        segments = []

    box = _box((200.0, 525.0), 375.0, 1050.0)
    Gaps.segments = [(np.array([0.0, 524.0]), np.array([400.0, 526.0]), True, True)]
    assert _even_gap_across(box, Gaps, 150.0)
    # Along the outer edge of the box.
    Gaps.segments = [(np.array([0.0, 1049.0]), np.array([400.0, 1049.0]), True, True)]
    assert not _even_gap_across(box, Gaps, 150.0)
    # Not even.
    Gaps.segments = [(np.array([0.0, 524.0]), np.array([400.0, 526.0]), True, False)]
    assert not _even_gap_across(box, Gaps, 150.0)
    # Where no print of a known size would end: a stripe in one picture.
    Gaps.segments = [(np.array([0.0, 380.0]), np.array([400.0, 382.0]), True, True)]
    assert not _even_gap_across(box, Gaps, 150.0)


@pytest.mark.parametrize("gap", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("tilt", [0.0, 1.0])
def test_pale_sky_prints_that_fill_the_scan_keep_their_sky(gap, tilt):
    """Three prints in a column with a pale sky each, run off the scan: the
    band along the scan edges is mostly sky, and its slow change was taken
    for a lid with a weaker lamp. Half of each print was cut away with no
    doubt."""
    result, v = _bench(f"layout=three in a column, gap={gap}, tilt={tilt}, margin=0, seed=1, "
                       "pictures=every print has a pale sky")
    assert v.kind == "right" or v.flagged, (v.kind, [p.doubts for p in result.photos])


@pytest.mark.parametrize("radius", [1.5, 3.0])
@pytest.mark.parametrize("seed", [1, 2])
def test_seam_beside_a_dark_line_is_not_joined_silently(radius, seed):
    """2x2 prints with rounded corners edge to edge, a dark line 2.5 mm
    from the seam in each picture: two prints in one 7x5 box need the doubt
    even when the pictures look alike along the line."""
    result, v = _bench(f"radius={radius}, share=0.25, blur=0.0, half=False, tilt=0.0, "
                       f"margin=10, layout=2x2, seed={seed}, "
                       "pictures=dark line 2.5 mm from the seam")
    assert v.kind == "right" or v.flagged, (v.kind, [p.doubts for p in result.photos])
