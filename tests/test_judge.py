"""Tests of tests/judge.py and tests/real_truth.py.

These two files judge the photos found on a scan against the true prints.
tools/check_packed.py and the tests of real scans rely on them, so their
own answers are checked here on boxes made by hand.
"""

from __future__ import annotations

import math

import pytest

from judge import judge, outside_distance, visible_polygon
from photosplit.detect import DOUBT_TOO_BIG, DOUBT_TOUCHES_BORDER
from photosplit.model import PhotoBox
from real_truth import compare_with_marks, marked_corners, marks_dpi

SHAPE = (1000, 1400)
LEFT = PhotoBox((350.0, 500.0), 500.0, 700.0, 0.0)
RIGHT = PhotoBox((900.0, 500.0), 500.0, 700.0, 1.0)
TRUTH = [LEFT.corners(), RIGHT.corners()]
TOLERANCE = 6.0


def box(like: PhotoBox, doubts=(), **change) -> PhotoBox:
    values = {"center": like.center, "width": like.width, "height": like.height,
              "angle": like.angle, **change}
    return PhotoBox(doubts=list(doubts), **values)


def test_exact_boxes_are_right():
    verdict = judge([box(LEFT), box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "right" and not verdict.flagged and not verdict.doubtful
    assert verdict.lost_px < 0.01 and verdict.extra_px < 0.01
    assert not verdict.silent


def test_right_boxes_with_a_doubt_are_a_false_alarm():
    verdict = judge([box(LEFT, [DOUBT_TOO_BIG]), box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "right" and verdict.doubtful and not verdict.flagged


def test_touching_the_border_is_no_false_alarm_and_no_flag():
    verdict = judge([box(LEFT, [DOUBT_TOUCHES_BORDER]), box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "right" and not verdict.doubtful
    short = box(LEFT, [DOUBT_TOUCHES_BORDER], center=(370.0, 500.0), width=460.0)
    verdict = judge([short, box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "lost" and verdict.silent


@pytest.mark.parametrize("doubts, flagged", [((), False), ((DOUBT_TOO_BIG,), True)])
def test_short_box_loses_paper(doubts, flagged):
    short = box(LEFT, doubts, center=(370.0, 500.0), width=460.0)   # 40 px missing on the left
    verdict = judge([short, box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "lost"
    assert verdict.lost_px == pytest.approx(40.0, abs=0.01)
    assert verdict.flagged == flagged and verdict.silent == (not flagged)


def test_doubt_on_the_other_photo_does_not_flag_the_fault():
    short = box(LEFT, center=(370.0, 500.0), width=460.0)
    verdict = judge([short, box(RIGHT, [DOUBT_TOO_BIG])], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "lost" and not verdict.flagged


def test_doubt_of_the_whole_scan_flags_any_fault():
    short = box(LEFT, center=(370.0, 500.0), width=460.0)
    verdict = judge([short, box(RIGHT)], ["something about the scan"], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "lost" and verdict.flagged


def test_print_cut_in_two_is_lost_paper():
    top = box(LEFT, center=(350.0, 325.0), height=350.0)
    bottom = box(LEFT, center=(350.0, 675.0), height=350.0)
    verdict = judge([top, bottom, box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "lost"
    assert verdict.lost_px == pytest.approx(350.0, abs=0.01)
    assert sorted(verdict.faults[0].photos) == [0, 1]


def test_print_that_is_not_found_is_lost():
    verdict = judge([box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "lost" and math.isinf(verdict.lost_px) and verdict.silent


def test_one_box_around_two_prints_is_a_join():
    both = PhotoBox((625.0, 500.0), 1070.0, 720.0, 0.0)
    verdict = judge([both], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "join" and verdict.silent
    flagged = PhotoBox((625.0, 500.0), 1070.0, 720.0, 0.0, doubts=[DOUBT_TOO_BIG])
    assert judge([flagged], [], TRUTH, SHAPE, TOLERANCE).flagged


def test_box_with_lid_around_the_print_is_too_large():
    wide = box(LEFT, center=(340.0, 500.0), width=520.0)    # 20 px of lid on the left
    verdict = judge([wide, box(RIGHT)], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "large"
    assert verdict.extra_px == pytest.approx(20.0, abs=0.01)
    assert verdict.lost_px < 0.01


@pytest.mark.parametrize("x", [1300.0, 1500.0], ids=["bare-lid", "outside-scan"])
def test_output_without_a_print_is_too_large(x):
    empty = PhotoBox((x, 100.0), 100.0, 100.0, 0.0)
    verdict = judge([box(LEFT), box(RIGHT), empty], [], TRUTH, SHAPE, TOLERANCE)
    assert verdict.kind == "large" and verdict.faults[0].photos == [2]
    assert verdict.silent


def test_lost_paper_is_worse_than_a_join_and_a_join_worse_than_too_large():
    third = PhotoBox((1250.0, 300.0), 200.0, 300.0, 0.0)
    truth = TRUTH + [third.corners()]
    both = PhotoBox((625.0, 500.0), 1070.0, 720.0, 0.0)
    wide = box(third, width=260.0)
    assert judge([both, wide], [], truth, SHAPE, TOLERANCE).kind == "join"
    assert judge([both], [], truth, SHAPE, TOLERANCE).kind == "lost"


def test_only_the_part_of_a_print_on_the_scan_counts():
    off = PhotoBox((350.0, 100.0), 500.0, 700.0, 0.0)       # runs off the top
    seen = PhotoBox((350.0, 225.0), 500.0, 450.0, 0.0)
    verdict = judge([seen], [], [off.corners()], SHAPE, TOLERANCE)
    assert verdict.kind == "right"
    polygon = visible_polygon(off.corners(), SHAPE)
    assert polygon[:, 1].min() == pytest.approx(0.0)
    assert outside_distance(polygon, visible_polygon(seen.corners(), SHAPE)) < 0.01


def test_marks_are_read_from_an_entry_and_compared_in_millimeters():
    entry = {"file": "x.jpg", "corners": [c.tolist() for c in TRUTH], "corners_dpi": 254}
    assert len(marked_corners(entry)) == 2 and marks_dpi(entry) == 254

    class Result:
        doubts: list = []
        photos = [box(LEFT, center=(352.0, 500.0)), box(RIGHT)]    # 0.2 mm off at 254 dpi
    assert compare_with_marks(Result, entry, SHAPE).kind == "right"
    Result.photos = [box(LEFT, center=(370.0, 500.0), width=460.0), box(RIGHT)]   # 4 mm short
    verdict = compare_with_marks(Result, entry, SHAPE)
    assert verdict.kind == "lost" and verdict.silent
    assert compare_with_marks(Result, entry, SHAPE, limit_mm=5.0).kind == "right"


def test_marks_need_four_corners_and_a_resolution():
    assert marked_corners({"file": "x.jpg"}) is None
    with pytest.raises(ValueError):
        marked_corners({"file": "x.jpg", "corners": [[[0, 0], [1, 0], [1, 1]]]})
    with pytest.raises(ValueError):
        marks_dpi({"file": "x.jpg", "corners": []})
