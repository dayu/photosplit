"""Prints with rounded corners that lie edge to edge.

Between two such prints no lid shows, only a thin seam line. At each end
of the seam the rounded corners leave a small opening onto the lid. The
program fits the seam between the two openings (_anchored_seam). These
tests use the "seam" sets of tools/check_packed.py, where the seam is
drawn as it looks on the real scan samples/real/packed_five_seam.jpg
(share 1) or fainter.

Every pair case below came back as one photo, or lost a piece, before a
fragment of the seam could be linked to openings it does not reach, and
before _judge_cuts took a fitted seam as proof of two sheets.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from judge import judge
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image

ROOT = Path(__file__).resolve().parent.parent
MM = 25.4


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    import check_packed
    return check_packed


def _verdict(tool, case):
    full = {**tool.DEFAULTS, **tool.SEAM_DEFAULTS, **case}
    pixels, truth = tool.make_case_scan(full)
    result = detect_photos(pixels, full["dpi"] if full["known"] else None)
    return judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                 tool.TOLERANCE_MM * full["dpi"] / MM)


PAIRS = [
    {"layout": "pair side by side", "radius": 1.5, "share": 0.25, "known": False, "seed": 1},
    {"layout": "pair side by side", "radius": 1.5, "share": 1.0, "seed": 2},
    {"layout": "pair side by side", "radius": 4.5, "share": 0.5, "seed": 1},
    {"layout": "pair side by side", "radius": 3.0, "share": 0.25, "tilt": 1.0, "seed": 1},
    {"layout": "pair side by side", "radius": 1.5, "share": 0.25, "dpi": 300, "seed": 2},
    {"layout": "pair side by side", "radius": 1.5, "share": 0.25, "dpi": 600, "seed": 2},
    {"layout": "pair side by side", "radius": 3.0, "share": 1.0, "half": True, "seed": 2},
    {"layout": "pair side by side", "radius": 1.5, "share": 1.0, "lid": "clipped", "seed": 2},
    {"layout": "pair stacked", "radius": 2.0, "share": 1.0, "seed": 2},
    {"layout": "pair stacked", "radius": 3.0, "share": 1.0, "tilt": 1.0, "seed": 1},
    {"layout": "pair stacked", "radius": 1.5, "share": 1.0, "seed": 1,
     "pictures": "dark line 2.5 mm from the seam"},
    {"layout": "three in a column", "radius": 3.0, "share": 1.0, "seed": 1,
     "pictures": "dark line 1 mm from the seam"},
    {"layout": "2x2", "radius": 1.5, "share": 0.5, "lid": 205, "seed": 2},
]


@pytest.mark.parametrize("case", PAIRS, ids=lambda c: ", ".join(f"{k}={v}" for k, v in c.items()))
def test_prints_edge_to_edge_with_rounded_corners_are_parted(tool, case):
    verdict = _verdict(tool, case)
    assert verdict.kind == "right", verdict


SINGLES = [{"kind": "seam one", "layout": layout, "line": line, "radius": radius, "share": 0.0,
            "seed": 1}
           for layout in ("pair stacked", "pair side by side")
           for line in ("two pictures meet, no line", "pale line 1 mm")
           for radius in (1.5, 3.0)]


@pytest.mark.parametrize("case", SINGLES, ids=lambda c: f"{c['layout']}, {c['line']}, r={c['radius']}")
def test_one_print_with_a_line_where_a_seam_would_be_stays_whole(tool, case):
    # Only its own four corners are rounded: there is no opening at the
    # ends of the line, so no seam is fitted along it.
    verdict = _verdict(tool, case)
    assert verdict.kind == "right", verdict


@pytest.mark.parametrize("dpi", [None, 300.0])
def test_seam_of_the_real_scan_as_it_is(dpi):
    """The original scan, not blurred or made smaller.

    Its seam fragment runs on about 7 mm past the right opening, toward the
    prints of the second column, so it used to be left unlinked, and the
    facing crop edges were 2.7 to 2.9 mm off the seam at one end.
    """
    path = ROOT / "samples" / "real" / "packed_five_seam.jpg"
    if not path.is_file():
        pytest.skip("local packed scan unavailable")
    pixels = read_image(path).pixels
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 5
    column = sorted((box for box in result.photos if box.center[0] < pixels.shape[1] / 2),
                    key=lambda box: box.center[1])
    assert len(column) == 3
    # The same points as in test_real_scans.py, read from the two openings.
    anchors = np.array([(34, 1063), (1430, 1034)])
    for edge in (column[0].corners()[[3, 2]], column[1].corners()[[0, 1]]):
        slope = (edge[1, 1] - edge[0, 1]) / (edge[1, 0] - edge[0, 0])
        ys = edge[0, 1] + (anchors[:, 0] - edge[0, 0]) * slope
        assert np.max(np.abs(ys - anchors[:, 1])) <= 300 / MM, (edge, ys)
