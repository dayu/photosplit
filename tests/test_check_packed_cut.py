"""Tests of the cut sets of tools/check_packed.py.

The sets "cut", "cutline" and "cutother" place prints as rectangles in
a block (see cut_rects, cutline_rects and cutother_rects). These tests
check the layouts themselves on the cheap: that no two prints overlap,
that the prints touch where a case says they do and nowhere else, and that
the line in the picture of a "cutline" print lies where the cut would run.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from photosplit.model import PhotoBox
from synth import lid_color

ROOT = Path(__file__).resolve().parent.parent
MM = 25.4


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed_cut", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _polygons(rects):
    return [np.float32(PhotoBox((x, y), w, h, a).corners()) for x, y, w, h, a in rects]


def _overlap_sq_mm(rects) -> float:
    """The largest area two prints of a block share, in square mm."""
    polygons = _polygons(rects)
    worst = 0.0
    for i in range(len(polygons)):
        for j in range(i + 1, len(polygons)):
            worst = max(worst, float(cv2.intersectConvexConvex(polygons[i], polygons[j])[0]))
    return worst * MM * MM


def _closest_mm(first, second) -> float:
    """The smallest distance between two prints, in mm (0 when they touch)."""
    a, b = _polygons([first, second])
    distances = [abs(cv2.pointPolygonTest(b, (float(x), float(y)), True)) for x, y in a]
    distances += [abs(cv2.pointPolygonTest(a, (float(x), float(y)), True)) for x, y in b]
    return min(distances) * MM


def test_cut_sets_run_when_named_and_in_the_large_run(tool):
    assert "cut" not in tool.fake_sets(False)
    quick = tool.fake_sets(False, cut=True)
    for name in ("cut", "cutline", "cutother"):
        assert quick[name][1], name
        assert tool.fake_sets(True)[name][1], name
    chosen = tool.chosen_sets(quick, ["cut"])
    assert {"cut", "cut dpi", "cut pictures"} <= chosen.keys()
    assert "cutline" not in chosen
    cases = {tool.case_key(c) for _, rows in tool.chosen_sets(
        quick, ["cut", "cutline", "cutother"]).values() for _, c in rows}
    assert 300 < len(cases) < 1000


def test_no_two_prints_overlap(tool):
    sets = tool.fake_sets(True)
    builders = {"cut": tool.cut_rects, "cutline": tool.cutline_rects,
                "cutother": tool.cutother_rects}
    seen = set()
    for name in ("cut", "cutline", "cutother"):
        for _, case in sets[name][1]:
            case = {**tool.DEFAULTS, **tool.CUT_DEFAULTS, **case}
            key = tool.case_key(case)
            if key in seen:
                continue
            seen.add(key)
            assert _overlap_sq_mm(builders[case["kind"]](case)) < 0.01, case


@pytest.mark.parametrize("layout", ["3 sideways | 2 upright", "2 upright | 3 sideways",
                                    "two 4x6 | 3.5x5 and 3.5x3.5"])
@pytest.mark.parametrize("contact", ["none", "first print", "middle print", "last print",
                                     "all but the last", "whole cut", "one corner (wedge)"])
def test_prints_touch_along_the_cut_only_where_the_case_says(tool, layout, contact):
    first, second = tool.CUT_LAYOUTS[layout]
    if contact == "middle print" and max(len(first), len(second)) < 3:
        pytest.skip("needs three prints in a column")
    case = {**tool.CUT_DEFAULTS, "layout": layout, "contact": contact, "gap": 1.0}
    rects = tool.cut_rects(case)
    seams = tool.touching_sides(rects)
    # Every stretch where prints touch lies on the cut, which is straight.
    cut = max(w for w, _ in first)
    assert all(abs(start[0] - cut) < 1e-6 and abs(end[0] - cut) < 1e-6 for start, end in seams)
    length = sum(end[1] - start[1] for start, end in seams)
    left, right = rects[:len(first)], rects[len(first):]
    # The column with more prints (the first on a tie) sets where they touch.
    stepped, other = (left, right) if len(first) >= len(second) else (right, left)
    gaps = [min(_closest_mm(a, b) for b in other) for a in stepped]
    if contact in ("none", "one corner (wedge)"):
        assert length == 0
    else:
        assert length > 2.0
    if contact == "one corner (wedge)":
        # The turned print touches the other column at one corner only.
        assert stepped[-1][4] != 0
        assert gaps[-1] < 0.01
        assert gaps[:-1] == pytest.approx([1.0] * (len(gaps) - 1), abs=1e-6)
    elif contact == "whole cut":
        assert max(gaps) < 1e-6
    else:
        # Lid of the given width shows beside the other prints.
        assert max(gaps) == pytest.approx(1.0, abs=1e-6)
        assert min(gaps) == pytest.approx(1.0 if contact == "none" else 0.0, abs=1e-6)


@pytest.mark.parametrize("beside", ["two prints, their gap on the line",
                                    "one print, its top edge on the line"])
def test_the_line_in_a_large_print_runs_on_from_the_prints_beside_it(tool, beside):
    case = {**tool.DEFAULTS, **tool.CUT_DEFAULTS, "kind": "cutline", "beside": beside,
            "contact": "lid between", "line": "collage divider, lid color 1.5 mm"}
    rects = tool.cutline_rects(case)
    big = rects[0]
    line_y = big[1] - big[3] / 2 + tool.CUTLINE_AT * big[3]
    tops = sorted(y - h / 2 for _, y, _, h, _ in rects[1:])
    bottoms = sorted(y + h / 2 for _, y, _, h, _ in rects[1:])
    if beside.startswith("two"):
        # The gap between the two prints beside it is centered on the line.
        assert (tops[1] + bottoms[0]) / 2 == pytest.approx(line_y)
    else:
        assert tops[0] == pytest.approx(line_y)
    lid = lid_color("light")
    picture = tool.line_picture(case, big[2:4], 150, lid)
    pale = np.abs(picture.astype(np.float32) - np.array(lid, np.float32)).max(axis=2) < 8
    row = int(round(tool.CUTLINE_AT * picture.shape[0]))
    assert pale[row].mean() > 0.95
    assert pale[row - 30].mean() < 0.2


def test_turned_block_keeps_seams_on_the_turned_cut(tool):
    case = {**tool.DEFAULTS, **tool.CUT_DEFAULTS, "kind": "cut",
            "layout": "3 sideways | 2 upright", "contact": "first print", "tilt": 1.5,
            "transpose": True, "margin": 10}
    specs, canvas, seams = tool.block_specs(case, lid_color("light"))
    assert len(specs) == 5 and len(seams) == 1
    (x0, y0), (x1, y1) = seams[0]
    # Turned into rows, the cut runs across; the block is turned by 1.5 degrees.
    assert math.degrees(math.atan2(y1 - y0, x1 - x0)) == pytest.approx(1.5, abs=1e-6)
    corners = np.concatenate([tool._corners(spec) for spec in specs])
    assert corners.min() * MM == pytest.approx(10.0, abs=0.01)


def test_one_small_cut_case_runs_and_is_judged(tool):
    case = {**tool.CUT_DEFAULTS, "kind": "cutother", "layout": "bricks", "gap": 1.5,
            "dpi": 100}
    outcome = tool.run_fake(case)
    assert outcome["placed"] == 3
    assert outcome["kind"] in ("right", "lost", "join", "large")
