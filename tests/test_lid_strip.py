"""The lid that the second look uses when prints cover the scan edges.

Prints that lie edge to edge and run off three scan edges leave a strip of
bare lid about 2 mm wide along the fourth. The band along the scan edges
is then a picture, and the second look takes the lid from the gap lines.
With no gap between the prints, those lines are the seams, about 40
levels darker than the lid, and the lid strip counted as paper: the box
of the print next to it ran out to the scan edge with no doubt. The strip
is now the lid (_edge_lid_strips in detect.py).

A lid that gets darker toward one side is followed by a plane (the gap
lid slope). The plane is fitted on bare lid only: the lid strip along a
scan edge and the middle of even gaps. Fitted on the closing wedge between
two tilted prints, or on light stripes in a picture, it tilted the lid
and lost paper with no doubt.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from judge import judge

from photosplit.detect import detect_photos

ROOT = Path(__file__).resolve().parent.parent
MM = 25.4


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed_lid_strip", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(tool, case):
    pixels, truth = tool.make_case_scan(case)
    full = {**tool.DEFAULTS, **case}
    dpi = full["dpi"]
    result = detect_photos(pixels, dpi if full["known"] else None)
    judged = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                   tool.TOLERANCE_MM * dpi / MM)
    return judged, result, dpi


def describe(judged, result, dpi):
    return (judged.kind, round(judged.extra_px * MM / dpi, 1), round(judged.lost_px * MM / dpi, 1),
            [(round(p.width * MM / dpi), round(p.height * MM / dpi), p.doubts)
             for p in result.photos])


@pytest.mark.parametrize("layout", ["pair stacked (=5x7)", "pair side by side (=5x7)",
                                    "pair 4x6 side by side", "three in a column"])
@pytest.mark.parametrize("lid", [236, 246, 252, "clipped"])
@pytest.mark.parametrize("seed", [1, 2])
def test_prints_edge_to_edge_leave_the_lid_strip_outside_the_boxes(tool, layout, lid, seed):
    case = {"layout": layout, "gap": 0.0, "tilt": 0.0, "margin": 0, "seed": seed, "lid": lid}
    judged, result, dpi = run(tool, case)
    assert judged.kind == "right" or judged.flagged, describe(judged, result, dpi)


@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("layout", ["pair stacked (=5x7)", "three in a column"])
def test_the_lid_strip_works_at_every_resolution(tool, dpi, layout):
    case = {"layout": layout, "gap": 0.0, "tilt": 0.0, "margin": 0, "seed": 2, "dpi": dpi}
    judged, result, dpi = run(tool, case)
    assert judged.kind == "right" or judged.flagged, describe(judged, result, dpi)


@pytest.mark.parametrize("uneven", ["18 levels darker to the left",
                                    "12 levels darker to the bottom"])
@pytest.mark.parametrize("layout", ["2 upright + 3 sideways", "3 sideways + 2 upright",
                                    "5x7 + two 3.5x3.5"])
@pytest.mark.parametrize("gap", [1.0, 4.0])
def test_a_lid_darker_toward_one_side_is_followed_when_prints_cover_the_edges(
        tool, uneven, layout, gap):
    case = {"layout": layout, "gap": gap, "tilt": 0.0, "margin": 0, "seed": 1,
            "uneven": uneven}
    judged, result, dpi = run(tool, case)
    assert judged.kind == "right" or judged.flagged, describe(judged, result, dpi)


def test_the_lid_plane_is_not_fitted_on_the_wedge_between_two_tilted_prints(tool):
    # Two photos side by side, the right one turned by 2.2 degrees: a wedge
    # of lid opens between them toward the top, and the left picture holds
    # white boards that make straight light stripes.
    case = {"layout": "pair side by side (=5x7)", "gap": 0.0, "tilt": 2.5, "margin": 0,
            "seed": 1, "pictures": "photos from samples/photos"}
    if not (ROOT / "samples" / "photos").is_dir():
        pytest.skip("samples/photos is not there")
    judged, result, dpi = run(tool, case)
    assert judged.kind == "right" or judged.flagged, describe(judged, result, dpi)
