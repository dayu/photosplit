"""Tests of the gap lines that are carried on where two prints touch.

See _continued_cuts in src/photosplit/detect.py and "Cuts carried on where
prints touch" in DESIGN.md. The small tests build the masks and the copy
at GAP_DPI by hand. The scan tests use the "cut" and "cutline" cases of
tools/check_packed.py.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from photosplit import detect

ROOT = Path(__file__).resolve().parent.parent
PER_MM = detect.GAP_DPI / 25.4


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed_continued", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _two_columns(touch: tuple[int, int], across_picture: bool = False,
                 row_gap: int | None = 360, right_gap: int | None = 400):
    """A copy at GAP_DPI with two columns of prints side by side, parted at x = 300.

    Lid shows between them as a strip 6 pixels wide, except from row
    touch[0] to touch[1], where the papers touch. There the left print is
    dark and the right one is mid gray, or, with across_picture, one
    picture runs on across the cut. With row_gap, the left column holds
    two prints, parted by a strip of lid at that row that ends on the cut,
    and with right_gap the right column does too, at its own row, as on
    the real scans.

    Returns (copy, narrow and open lid, open lid alone, the gap lines).
    """
    h, w = 700, 600
    small = np.full((h, w, 3), 235.0, np.float32)
    small[20:680, 40:297] = 60.0
    small[20:680, 303:560] = 140.0
    lid = np.zeros((h, w), bool)
    lid[:20], lid[680:], lid[:, :40], lid[:, 560:] = True, True, True, True
    broad = lid.copy()
    small[20:680, 297:303] = 235.0
    lid[20:680, 297:303] = True
    low, high = touch
    small[low:high, 297:300] = 60.0
    small[low:high, 300:303] = 140.0
    lid[low:high, 297:303] = False
    if across_picture:
        small[low:high, 200:400] = 100.0
    lines = []
    if low > 20:
        lines.append((np.array([300.0, 20.0]), np.array([300.0, float(low)]), True))
    if high < 680:
        lines.append((np.array([300.0, float(high)]), np.array([300.0, 680.0]), True))
    if row_gap is not None:
        small[row_gap - 3:row_gap + 3, 40:297] = 235.0
        lid[row_gap - 3:row_gap + 3, 40:297] = True
        lines.append((np.array([40.0, float(row_gap)]), np.array([297.0, float(row_gap)]), True))
    if right_gap is not None:
        small[right_gap - 3:right_gap + 3, 303:560] = 235.0
        lid[right_gap - 3:right_gap + 3, 303:560] = True
        lines.append((np.array([560.0, float(right_gap)]), np.array([303.0, float(right_gap)]),
                      True))
    return small, lid, broad, lines


def _found_spans(found):
    return [{round(start[1]), round(end[1])} for start, end in found]


def test_a_cut_is_carried_on_between_two_gap_lines_where_the_prints_touch():
    small, lid, broad, lines = _two_columns((300, 420))
    found = detect._continued_cuts(small, lid, broad, lines, PER_MM)
    assert len(found) == 1
    start, end = found[0]
    assert {round(start[1]), round(end[1])} == {300, 420}
    assert abs(start[0] - 300) <= 1 and abs(end[0] - 300) <= 1


@pytest.mark.parametrize("turns, mirror", [(1, False), (2, False), (3, False), (0, True),
                                           (1, True)])
def test_the_cut_does_not_hang_on_how_the_scan_lies(turns, mirror):
    # The same two columns turned by quarter turns and mirrored give the
    # same cut, moved the same way.
    small, lid, broad, lines = _two_columns((300, 420))
    h, w = lid.shape

    def move(point):
        x, y = float(point[0]), float(point[1])
        if mirror:
            x = w - x
        size = (w, h) if not mirror else (w, h)
        for _ in range(turns):
            # np.rot90 turns a quarter to the left: (x, y) -> (y, width - x).
            x, y = y, size[0] - x
            size = (size[1], size[0])
        return np.array([x, y])

    def image(array):
        if mirror:
            array = array[:, ::-1]
        return np.ascontiguousarray(np.rot90(array, turns))

    moved = [(move(a), move(b), is_lid) for a, b, is_lid in lines]
    found = detect._continued_cuts(image(small), image(lid), image(broad), moved, PER_MM)
    assert len(found) == 1
    expected = {tuple(np.round(move(p))) for p in (np.array([300.0, 300.0]),
                                                   np.array([300.0, 420.0]))}
    got = {tuple(np.round(p)) for p in found[0]}
    assert all(min(np.abs(np.subtract(g, e)).max() for e in expected) <= 1.5 for g in got)


def test_no_cut_along_a_divider_where_no_prints_meet():
    # The same straight line with nothing that ends on it or crosses it is
    # a divider across one print, found in pieces where it has the lid
    # color: the outline at both of its ends is straight.
    small, lid, broad, lines = _two_columns((300, 420), row_gap=None, right_gap=None)
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []


@pytest.mark.parametrize("row_gap, right_gap", [(360, None), (None, 400), (360, 360)])
def test_no_cut_where_prints_end_on_one_side_only(row_gap, right_gap):
    # Gaps that end on the stretch from one side only, or from both sides
    # at one place, are what a line across one print shows: the edges of
    # that print, or a gap that crosses there. Prints that touch along the
    # cut end on it from both sides, each column at its own places.
    small, lid, broad, lines = _two_columns((300, 420), row_gap=row_gap, right_gap=right_gap)
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []


def test_no_cut_where_a_picture_runs_on_across_the_line():
    small, lid, broad, lines = _two_columns((300, 420), across_picture=True)
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []


def test_no_cut_between_two_pieces_of_a_line_that_is_no_lid():
    # A dark line in one picture can be found as a seam in pieces. The
    # stretch between the pieces shows the same line, so it would pass as a
    # paper edge: only a line that is mostly lid is carried on, unless a
    # gap ends on the stretch.
    small, lid, broad, lines = _two_columns((300, 420), row_gap=None, right_gap=None)
    lines = [(start, end, False) for start, end, _ in lines]
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []


def test_a_cut_between_two_seams_is_carried_on_where_a_gap_ends_on_it():
    # Two columns that touch along the whole cut show a seam, found in
    # pieces. A gap between two prints of the left column ends on the
    # stretch between the pieces.
    small, lid, broad, lines = _two_columns((300, 420))
    lines = [(start, end, False) for start, end, _ in lines[:2]] + lines[2:]
    found = detect._continued_cuts(small, lid, broad, lines, PER_MM)
    assert {300, 420} in _found_spans(found)


def test_a_seam_holds_the_far_end_only_where_a_gap_ends_on_the_stretch():
    # From a line of lid to a seam: the seam may be a line in a picture,
    # so the stretch needs a gap that ends on it.
    small, lid, broad, lines = _two_columns((300, 420), row_gap=None, right_gap=None)
    lines = [lines[0], (lines[1][0], lines[1][1], False)]
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []
    small, lid, broad, lines = _two_columns((300, 420), row_gap=360)
    lines = [lines[0], (lines[1][0], lines[1][1], False)] + lines[2:]
    assert {300, 420} in _found_spans(detect._continued_cuts(small, lid, broad, lines, PER_MM))


def test_no_cut_that_ends_at_the_scan_edge():
    # The prints touch from the top of the scan down: nothing holds the end
    # of the stretch.
    small, lid, broad, lines = _two_columns((0, 420))
    small[:20, 40:560] = small[20:40, 40:560]
    lid[:20, 40:560] = broad[:20, 40:560] = False
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []


def _three_columns(overshoot: int):
    """Two pairs of prints with one print between them, lid all around.

    The gaps of both pairs lie on row 360, and so does a horizon in the
    middle print. The gap line of the left pair runs on past the gap
    between the columns (x = 200) into the middle print by overshoot
    pixels, along the horizon.
    """
    h, w = 700, 600
    small = np.full((h, w, 3), 235.0, np.float32)
    small[20:680, 40:197] = 60.0
    small[20:680, 203:397] = 100.0
    small[360:680, 203:397] = 170.0
    small[20:680, 403:560] = 60.0
    lid = np.zeros((h, w), bool)
    lid[:20], lid[680:], lid[:, :40], lid[:, 560:] = True, True, True, True
    broad = lid.copy()
    for x in (200, 400):
        small[20:680, x - 3:x + 3] = 235.0
        lid[20:680, x - 3:x + 3] = True
    for x0, x1 in ((40, 197), (403, 560)):
        small[357:363, x0:x1] = 235.0
        lid[357:363, x0:x1] = True
    lines = [(np.array([40.0, 360.0]), np.array([197.0 + overshoot, 360.0]), True),
             (np.array([560.0, 360.0]), np.array([403.0, 360.0]), True),
             (np.array([200.0, 20.0]), np.array([200.0, 680.0]), True),
             (np.array([400.0, 20.0]), np.array([400.0, 680.0]), True)]
    return small, lid, broad, lines


@pytest.mark.parametrize("overshoot", [0, 40])
def test_no_walk_from_a_line_that_runs_past_a_crossing_gap(overshoot):
    # A horizon in one print between two pairs of prints whose gaps lie on
    # it. The walk would start past the gap between the columns, inside
    # the middle print, and be held by the gap of the other pair.
    small, lid, broad, lines = _three_columns(overshoot)
    assert detect._continued_cuts(small, lid, broad, lines, PER_MM) == []


@pytest.mark.parametrize("degrees", [0.0, 8.0, 20.0])
def test_a_gap_that_crosses_at_a_slant_holds_the_cut(degrees):
    # The two columns touch from row 300 down to a strip of lid that
    # crosses both of them, as above a print below the block. The strip
    # holds the cut at whatever slant it crosses.
    small, lid, broad, lines = _two_columns((300, 680), row_gap=360)
    slope = np.tan(np.radians(degrees))
    xs = np.arange(40, 560)
    ys = np.round(560 + (xs - 300) * slope).astype(int)
    for x, y in zip(xs, ys):
        small[y - 3:y + 3, x] = 235.0
        lid[y - 3:y + 3, x] = True
    small[ys.max() + 3:680, 40:560] = 235.0
    lid[ys.max() + 3:680, 40:560] = True
    broad[ys.max() + 3:680, 40:560] = True
    lines.append((np.array([40.0, 560.0 - 260 * slope]), np.array([560.0, 560.0 + 260 * slope]),
                  True))
    found = detect._continued_cuts(small, lid, broad, lines, PER_MM)
    assert len(found) == 1
    start, end = found[0]
    assert round(start[1]) == 300 and abs(end[1] - 560) <= 4
    assert abs(start[0] - 300) <= 1 and abs(end[0] - 300) <= 4


def test_no_walk_from_a_line_inside_a_picture():
    # A pale stripe in one picture is found as a line of lid that ends in
    # the picture at both ends, beside other stripes. It is not carried on
    # to the gap past the end of the print.
    small, lid, broad, lines = _two_columns((680, 680), row_gap=None, right_gap=None)
    small[200:206, 100:260] = 235.0
    lid[200:206, 100:260] = True
    lines += [(np.array([100.0, 203.0]), np.array([260.0, 203.0]), True),
             (np.array([100.0, 230.0]), np.array([270.0, 230.0]), True)]
    small[227:233, 100:270] = 235.0
    lid[227:233, 100:270] = True
    found = detect._continued_cuts(small, lid, broad, lines, PER_MM)
    assert not any(abs(start[1] - end[1]) < 10 for start, end in found)


def test_a_stretch_beside_a_gap_found_before_is_that_gap():
    # The two edges of one widening strip of lid were found as two lines,
    # 2 mm apart. A stretch on the straight line of the one, beside the
    # other, would cut a sliver off a print.
    tip, far = np.array([300.0, 100.0]), np.array([300.0, 400.0])
    beside = (np.array([300.0 + 2.0 * PER_MM, 50.0]), np.array([300.0 + 2.0 * PER_MM, 500.0]))
    assert detect._runs_along(tip, far, [beside], (700, 600), PER_MM)


def test_a_stretch_past_a_short_line_on_its_own_straight_line_is_kept():
    # A short gap line on the way, on the same straight line, is the gap
    # the stretch carries on.
    tip, far = np.array([300.0, 100.0]), np.array([300.0, 600.0])
    on_the_way = (np.array([300.0, 100.0]), np.array([300.5, 230.0]))
    assert not detect._runs_along(tip, far, [on_the_way], (700, 600), PER_MM)


def _end_masks(left_goes_on: bool, right_goes_on: bool, strip_on_right: bool = False):
    """Lid mask around the end of a cut down the middle (x = 100) at y = 100."""
    lid = np.zeros((200, 200), bool)
    lid[100:, :] = True
    if left_goes_on:
        lid[100:, :100] = False
    if right_goes_on:
        lid[100:, 100:] = False
    if strip_on_right:
        # A print beyond a strip of lid 1 mm wide.
        lid[100:106, 100:] = True
        lid[106:, 100:] = False
    return lid


@pytest.mark.parametrize("left, right, strip, turns", [
    (True, False, False, True),     # the left print goes on: a corner
    (False, True, False, True),
    (False, False, False, False),   # a straight outline
    (False, False, True, False),    # another print past a strip of lid
])
def test_outline_turns_only_where_one_print_goes_on(left, right, strip, turns):
    lid = _end_masks(left, right, strip)
    end = np.array([100.0, 100.0])
    along, across = np.array([0.0, 1.0]), np.array([-1.0, 0.0])
    assert detect._outline_turns(lid, end, along, across, PER_MM) == turns


def _run(tool, **change):
    case = {**tool.CUT_DEFAULTS, "kind": "cut", "layout": "3 sideways | 2 upright", **change}
    return tool.run_fake(case)


@pytest.mark.parametrize("change", [
    {"contact": "last print"},                  # the cut ends at a corner of the outline
    {"contact": "middle print", "margin": 10},  # the cut joins two gap lines
])
def test_inferred_contact_without_visible_lid_keeps_the_flagged_join(tool, change, monkeypatch):
    # Isolate the continued-cut decision from the independent full-layout fit.
    monkeypatch.setattr(detect, "touching_layout", lambda *args: None)
    result = _run(tool, **change)
    assert result["kind"] == "join" and result["flagged"], result


@pytest.mark.parametrize("contact, margin, expected", [
    ("last print", 0, "right"), ("middle print", 10, "join"),
])
def test_full_detector_checks_the_packed_outline_before_recovering_contact(tool, contact, margin,
                                                                           expected):
    result = _run(tool, contact=contact, margin=margin)
    assert result["kind"] == expected, result
    assert result["doubtful" if expected == "right" else "flagged"], result


def test_line_in_a_print_that_runs_on_from_the_edge_of_another_stays_whole(tool):
    # A divider in the picture of the large print lies on the line of the
    # top edge of the print beside it, and was found as a gap line that
    # stops short of the end of the large print. Past that end the print
    # beside it starts behind a strip of lid: the outline of the large
    # print is straight there, and the line is not carried on.
    if not tool.PHOTOS:
        pytest.skip("samples/photos is absent")
    case = {**tool.CUT_DEFAULTS, "kind": "cutline", "line": "collage divider, paper white 1 mm",
            "beside": "one print, its top edge on the line", "contact": "lid between",
            "transpose": True, "tilt": 0.7, "dpi": 150,
            "pictures": "photos from samples/photos", "seed": 1}
    result = tool.run_fake(case)
    assert result["kind"] == "right", result
