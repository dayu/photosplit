"""Tilted prints that run off the scan, on a white lid.

A side that lies mostly off the scan keeps the extent of the rough region.
A tilted print crosses the scan edge, so near one end of that side the
paper edge lies on the scan, with a thin wedge of lid beside it. Closing
the rough mask fills that wedge, and the box took in up to 1.5 mm of lid
with no doubt. The paper edge is now measured on that stretch (see
_clipped_side_edge in detect.py).

The same search must not move a side in to a line inside the picture of a
print that runs straight off the scan, or to the inner part of a deckled
edge: that would cut off paper.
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
    spec = importlib.util.spec_from_file_location("tools_check_packed_clipped", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(tool, case):
    pixels, truth = tool.make_case_scan(case)
    dpi = case.get("dpi", 150)
    result = detect_photos(pixels, dpi if case.get("known", True) else None)
    judged = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                   dpi / MM)
    return judged, result


@pytest.mark.parametrize("layout", ["pair side by side (=5x7)", "2x2 grid",
                                    "3 sideways + 2 upright"])
@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("seed", [1, 2])
def test_tilted_prints_that_run_off_the_scan_hold_no_wedge_of_lid(tool, layout, dpi, seed):
    case = {"layout": layout, "gap": 1.0, "tilt": 2.5, "margin": 0, "seed": seed, "dpi": dpi}
    judged, result = run(tool, case)
    assert judged.kind == "right", (judged.kind, judged.extra_px * MM / dpi,
                                    judged.lost_px * MM / dpi,
                                    [(p.width * MM / dpi, p.height * MM / dpi, p.doubts)
                                     for p in result.photos])


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("gap", [0.5, 4.0])
def test_without_a_known_resolution_too(tool, known, gap):
    case = {"layout": "pair side by side (=5x7)", "gap": gap, "tilt": 2.5, "margin": 0,
            "seed": 1, "known": known}
    judged, _ = run(tool, case)
    assert judged.kind == "right", (judged.kind, judged.extra_px * MM / 150)


@pytest.mark.parametrize("gap", [0.5, 4.0])
def test_a_deckled_edge_at_the_scan_edge_keeps_its_tips(tool, gap):
    case = {"layout": "3 sideways + 2 upright", "gap": gap, "tilt": 2.5, "margin": 0, "seed": 2,
            "edge": "deckled, 1 mm", "border": 3.0, "shadow": "real, strong side bottom"}
    judged, _ = run(tool, case)
    assert not (judged.silent and judged.kind == "lost"), (judged.kind,
                                                           judged.lost_px * MM / 150)


def test_a_line_in_a_photo_at_the_scan_edge_is_no_paper_edge(tool):
    if not tool.PHOTOS:
        pytest.skip("samples/photos is not there")
    case = {"layout": "3 sideways + 2 upright", "gap": 2.0, "tilt": 2.5, "margin": 0, "seed": 2,
            "pictures": "photos from samples/photos"}
    judged, _ = run(tool, case)
    assert not (judged.silent and judged.kind == "lost"), (judged.kind,
                                                           judged.lost_px * MM / 150)


@pytest.mark.parametrize("gap", [1.0, 2.0, 4.0])
def test_a_white_border_at_the_scan_edge_is_kept(tool, gap):
    # The prints run straight off the scan on two sides. The edge of the
    # picture lies 2.2 mm inside the scan edge there, with white border
    # outside it.
    case = {"layout": "3 sideways + 2 upright", "gap": gap, "tilt": 2.5, "margin": 0, "seed": 1,
            "border": 3.0}
    judged, _ = run(tool, case)
    assert not (judged.silent and judged.kind == "lost"), (judged.kind,
                                                           judged.lost_px * MM / 150)
