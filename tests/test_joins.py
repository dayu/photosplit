"""Prints that lie close together on a white lid and must not be joined silently.

Each case is a layout that came back as one photo with no doubt. A photo
that holds two prints is acceptable only with a doubt that says so; a
single print must stay one photo with no such doubt.
"""

from __future__ import annotations

import pytest

from photosplit.detect import DOUBT_GAP_INSIDE, DOUBT_LID_CORNER, detect_photos
from judge import judge
from synth import PhotoSpec, make_scan

MM = 25.4
KINDS = ("scene", "dark", None, "sky")


def verdict(specs, canvas, dpi, known, seed, **scan):
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed, shadow=0.3,
                              **scan)
    result = detect_photos(pixels, dpi if known else None)
    return result, judge(result.photos, result.doubts, [t.corners() for t in truth],
                         pixels.shape, dpi / MM)


def block(size, cols, rows, gap_mm=0.0, seed=1, border=0.0):
    """Equal prints in a block, cols x rows, 12 mm of lid around them."""
    w, h = size
    g = gap_mm / MM
    margin = 12 / MM
    specs = []
    for r in range(rows):
        for c in range(cols):
            specs.append(PhotoSpec((margin + w / 2 + c * (w + g), margin + h / 2 + r * (h + g)),
                                   (w, h), 0.0, white_border_inches=border,
                                   picture=KINDS[(r * cols + c + seed) % len(KINDS)]))
    canvas = (2 * margin + cols * w + (cols - 1) * g, 2 * margin + rows * h + (rows - 1) * g)
    return specs, canvas


BLOCKS = [
    ((3.5, 5.0), 2, 1),   # together 7x5
    ((5.0, 3.5), 1, 2),   # together 5x7
    ((2.5, 3.5), 2, 1),   # together 5x3.5
    ((2.5, 3.5), 2, 2),   # together 5x7
    ((4.0, 6.0), 2, 2),   # together 8x12
]


def draw_paper_lines(pixels, truth, dpi):
    """The paper edges of prints that touch: a thin line around each print."""
    import cv2
    import numpy as np
    for box in truth:
        cv2.polylines(pixels, [np.round(box.corners()).astype(np.int32)], True, (208, 203, 198),
                      max(1, round(dpi / 150)), cv2.LINE_AA)


@pytest.mark.parametrize("size, cols, rows", BLOCKS)
@pytest.mark.parametrize("dpi, known", [(150, True), (300, True), (150, False)])
@pytest.mark.parametrize("seed", [1, 2])
def test_prints_edge_to_edge_with_a_paper_line_are_not_joined_silently(
        size, cols, rows, dpi, known, seed):
    """Prints that touch, whose joint outline has the size of a print. Where
    they meet, the paper edges leave a thin line (see _pair_seam)."""
    specs, canvas = block(size, cols, rows, seed=seed)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed, shadow=0.3)
    draw_paper_lines(pixels, truth, dpi)
    result = detect_photos(pixels, dpi if known else None)
    v = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape, dpi / MM)
    assert v.kind == "right" or v.flagged, v.kind


@pytest.mark.parametrize("size, cols, rows", BLOCKS)
@pytest.mark.parametrize("dpi, known", [(150, True), (300, True), (150, False)])
@pytest.mark.parametrize("pictures", [("dark", "sky"), ("scene", "dark")])
def test_prints_edge_to_edge_with_different_pictures_are_not_joined_silently(
        size, cols, rows, dpi, known, pictures):
    """Prints that touch with no line between them. Only the change from one
    picture to the other shows where they meet, and it must be strong along
    the whole seam: here a night picture next to a day picture (see
    _pair_seam). Two pictures that come close along part of the seam, such
    as two meadows, are not told from one print."""
    specs, canvas = block(size, cols, rows)
    for i, spec in enumerate(specs):
        spec.picture = pictures[(i + i // cols) % 2]
    _, v = verdict(specs, canvas, dpi, known, 1)
    assert v.kind == "right" or v.flagged, v.kind


def _bench(case):
    """Run one scan of tools/check_packed.py; returns (result, verdict)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import check_packed
    pixels, truth = check_packed.make_case_scan(case)
    full = {**check_packed.DEFAULTS, **case}
    result = detect_photos(pixels, full["dpi"])
    return result, judge(result.photos, result.doubts, [t.corners() for t in truth],
                         pixels.shape, check_packed.TOLERANCE_MM * full["dpi"] / MM)


@pytest.mark.parametrize("gap", [0.0, 0.5])
@pytest.mark.parametrize("dpi", [150, 300])
def test_two_landscapes_edge_to_edge_are_not_joined_silently(gap, dpi):
    """The check_packed scan "pair side by side (=5x7)", seed 2: two drawn
    landscapes, a meadow under a blue sky in both, with a line of lid
    between them. Along half the seam the pictures match; they differ where
    the horizons sit at other heights and where a house stands on one side.
    That is not one picture running on across a stripe (see _same_picture,
    everywhere)."""
    result, v = _bench({"layout": "pair side by side (=5x7)", "gap": gap, "tilt": 0.0,
                        "margin": 10, "seed": 2, "dpi": dpi})
    assert v.kind == "right" or v.flagged, (v.kind, [p.doubts for p in result.photos])


@pytest.mark.parametrize("width", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("color", ["lid", "paper white"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_one_landscape_with_a_pale_stripe_where_prints_would_meet_has_no_joined_doubt(
        width, color, seed):
    """A 5x7 print with a pale stripe across the middle, where two 3.5x5
    prints would meet (the check_packed set "one"): the picture runs on
    across the stripe along all of it, so the photo gets no doubt that it
    may be two prints."""
    result, v = _bench({"kind": "one", "size": (5.0, 7.0), "tilt": 0.0, "margin": 12,
                        "seed": seed, "dpi": 150, "pictures": "drawn",
                        "what": f"stripe, {width:g} mm", "width_mm": width, "color": color,
                        "across": "short side", "at": 0.5})
    assert v.kind == "right", v.kind
    assert not any(DOUBT_GAP_INSIDE in p.doubts for p in result.photos), \
        [p.doubts for p in result.photos]


@pytest.mark.parametrize("border_mm", [3.0, 5.0])
@pytest.mark.parametrize("lid", [226, 236, 246])
@pytest.mark.parametrize("seed", [1, 2])
def test_white_bordered_prints_edge_to_edge_are_not_joined_silently(border_mm, lid, seed):
    """Two 3.5x5 prints with white borders, edge to edge: together 7x5. The
    borders meet as one plain band twice the border wide (see _bordered_pair)."""
    specs, canvas = block((3.5, 5.0), 2, 1, seed=seed, border=border_mm / MM)
    result, v = verdict(specs, canvas, 150, True, seed, lid_level=lid)
    assert v.kind == "right" or v.flagged, (v.kind, [p.doubts for p in result.photos])


@pytest.mark.parametrize("pair", [((2.5, 3.5), (3.0, 3.0)), ((3.0, 3.0), (5.0, 3.5)),
                                  ((3.5, 5.0), (4.0, 6.0))])
@pytest.mark.parametrize("gap_mm", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("dpi, known", [(150, True), (300, False)])
def test_prints_of_different_sizes_with_tops_in_line_stay_apart(pair, gap_mm, dpi, known):
    """Side by side with their tops in line: beside the shorter print the
    joint outline holds a corner of bare lid, so the two are two sheets
    (see _bare_corner)."""
    (a, b), g, x0, y0 = pair, gap_mm / MM, 0.5, 0.5
    specs = [PhotoSpec((x0 + a[0] / 2, y0 + a[1] / 2), a, 0.0, picture="scene"),
             PhotoSpec((x0 + a[0] + g + b[0] / 2, y0 + b[1] / 2), b, 0.0, picture="dark")]
    canvas = (2 * x0 + a[0] + g + b[0], 2 * y0 + max(a[1], b[1]))
    result, v = verdict(specs, canvas, dpi, known, 1)
    assert v.kind != "join" or v.flagged, [p.doubts for p in result.photos]
    if v.kind == "join":
        assert any(DOUBT_LID_CORNER in p.doubts or DOUBT_GAP_INSIDE in p.doubts
                   for p in result.photos)


@pytest.mark.parametrize("size", [(5.0, 7.0), (7.0, 5.0), (3.5, 5.0), (4.0, 6.0), (6.0, 4.0)])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dpi, known", [(150, True), (300, True), (150, False)])
def test_one_print_gets_no_joined_doubt(size, kind, dpi, known):
    """One print of a size that two smaller prints also make, with an
    ordinary picture: one photo, and no doubt that it may be two."""
    specs, canvas = block(size, 1, 1)
    specs[0].picture = kind
    result, v = verdict(specs, canvas, dpi, known, 3)
    # A pale sky can still be cut at its horizon, with a doubt (not a join).
    assert v.kind == "right" or (v.kind != "join" and v.flagged), v.kind
    if v.kind != "right":
        return
    assert not any(DOUBT_GAP_INSIDE in p.doubts or DOUBT_LID_CORNER in p.doubts
                   for p in result.photos), [p.doubts for p in result.photos]


def _union_box(truth):
    from photosplit.detect import PhotoBox
    corners = [c for t in truth for c in t.corners()]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return PhotoBox(center=((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2),
                    width=max(xs) - min(xs), height=max(ys) - min(ys), angle=0.0)


@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("lid", [226, 236, 246])
def test_a_box_around_two_prints_of_different_sizes_has_a_lid_corner(dpi, lid):
    """The box around a 2.5x3.5 and a 3x3 print with their tops in line holds
    a 0.5 x 3 inch corner of bare lid below the shorter print."""
    from photosplit.detect import _lid_notch
    g, x0, y0 = 0.3 / MM, 0.5, 0.5
    specs = [PhotoSpec((x0 + 1.25, y0 + 1.75), (2.5, 3.5), 0.0, picture="scene"),
             PhotoSpec((x0 + 2.5 + g + 1.5, y0 + 1.5), (3.0, 3.0), 0.0, picture="dark")]
    pixels, truth = make_scan(specs, canvas_inches=(1 + 5.5 + g, 4.5), dpi=dpi, seed=1,
                              shadow=0.3, lid_level=lid)
    assert _lid_notch(pixels, _union_box(truth), [], dpi)


@pytest.mark.parametrize("spec", [
    PhotoSpec((1.25, 1.75), (2.5, 3.5), 0.0, picture="scene", white_border_inches=3 / MM),
    PhotoSpec((1.25, 1.75), (2.5, 3.5), 0.0, picture="scene", white_border_inches=5 / MM),
    PhotoSpec((1.25, 1.75), (2.5, 3.5), 0.0, picture="sky", lid_edge="top"),
    PhotoSpec((1.25, 1.75), (2.5, 3.5), 0.0, picture="scene", lid_edge="left"),
], ids=["border 3 mm", "border 5 mm", "lid-colored sky at the top", "lid-colored left side"])
@pytest.mark.parametrize("lid", [236, 246])
def test_paper_that_looks_like_the_lid_is_not_a_lid_corner(spec, lid):
    """A white border or a picture with the color of the lid along a side
    fills the corners of one print with a lid color: no lid corner."""
    from photosplit.detect import _lid_notch
    pixels, truth = make_scan([spec], canvas_inches=(2.5 + 0.75, 3.5 + 0.75), dpi=150, seed=1,
                              shadow=0.3, lid_level=lid)
    assert not _lid_notch(pixels, truth[0], [], 150)
