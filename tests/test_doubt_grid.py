"""White lid: when two photos keep the "may be parts of one photo" doubt.

_join_one_sheet gives both photos of a pair the doubt DOUBT_MAY_BE_ONE when
the strip between them was measured at an end and the end did not tell.
A strip on one straight line with a gap that is open at an end is a gap
too (see _runs_on). So are two such strips on one straight line when a gap
that is open at an end parts a photo of the one from a photo of the other:
one sheet does not run on across a gap, and two stripes in two sheets that
line up across their gap would be a coincidence.

These tests set what _two_sheets says for each pair, so they check the
reasoning over the pairs alone. Without a resolution no size check runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from photosplit import detect
from photosplit.model import DetectResult, PhotoBox


def box(x0, y0, x1, y1):
    return PhotoBox(center=((x0 + x1) / 2.0, (y0 + y1) / 2.0), width=float(x1 - x0),
                    height=float(y1 - y0), angle=0.0)


def grid(columns, rows, size=(300, 400), gap=8, margin=60):
    """Boxes of a grid of prints, by (column, row)."""
    out = {}
    for c in range(columns):
        for r in range(rows):
            x0 = margin + c * (size[0] + gap)
            y0 = margin + r * (size[1] + gap)
            out[(c, r)] = box(x0, y0, x0 + size[0], y0 + size[1])
    return out


def run(monkeypatch, boxes, verdicts, default="unclear"):
    """_join_one_sheet on these boxes, with _two_sheets saying verdicts[pair]."""
    names = {id(b): name for name, b in boxes.items()}

    def two_sheets(pixels, a, b, others, dpi, widest=detect.GAP_MAX_MM):
        key = frozenset((names[id(a)], names[id(b)]))
        if key in verdicts:
            return verdicts[key]
        # Only photos that lie next to each other have a strip between them.
        (ca, ra), (cb, rb) = names[id(a)], names[id(b)]
        return default if abs(ca - cb) + abs(ra - rb) == 1 else None

    monkeypatch.setattr(detect, "_two_sheets", two_sheets)
    pixels = np.full((1400, 1400, 3), 236, np.uint8)
    result = DetectResult(photos=list(boxes.values()))
    detect._join_one_sheet(pixels, result, None, 150.0)
    return {name: detect.DOUBT_MAY_BE_ONE in b.doubts for name, b in boxes.items()}


def pair(a, b):
    return frozenset((a, b))


def test_grid_with_one_open_gap_keeps_no_doubt(monkeypatch):
    boxes = grid(2, 2)
    doubted = run(monkeypatch, boxes, {pair((1, 0), (1, 1)): "two"})
    # The gap between the right two is open. The gap between the left two
    # runs on in line with it. The upright strips lie in line with each
    # other, and that open gap parts their photos.
    assert not any(doubted.values())


def test_grid_with_no_open_gap_keeps_the_doubt(monkeypatch):
    boxes = grid(2, 2)
    doubted = run(monkeypatch, boxes, {})
    assert all(doubted.values())


@pytest.mark.parametrize("columns,rows", [(2, 3), (3, 2)])
def test_larger_grid_with_one_open_gap(monkeypatch, columns, rows):
    boxes = grid(columns, rows)
    doubted = run(monkeypatch, boxes, {pair((0, 0), (0, 1)): "two"})
    assert not any(doubted.values())


def test_strips_in_line_with_no_gap_between_their_photos_keep_the_doubt(monkeypatch):
    # Three photos in a row and a fourth below the middle one. The upright
    # strips of the row are not in line with each other, and the only open
    # gap is not between photos of two strips that lie in one line.
    boxes = grid(3, 1)
    boxes[(1, 1)] = box(60 + 308, 60 + 408, 60 + 308 + 300, 60 + 408 + 400)
    doubted = run(monkeypatch, boxes, {pair((1, 0), (1, 1)): "two"})
    assert doubted[(0, 0)] and doubted[(2, 0)]


def test_strips_that_do_not_line_up_keep_the_doubt(monkeypatch):
    # Two rows whose upright strips are offset by more than a strip is wide:
    # they are not one line, so the open gap between the rows tells nothing
    # about them.
    top = {(c, 0): box(60 + c * 308, 60, 60 + c * 308 + 300, 460) for c in range(2)}
    bottom = {(c, 1): box(200 + c * 308, 468, 200 + c * 308 + 300, 868) for c in range(2)}
    boxes = {**top, **bottom}
    verdicts = {pair((0, 0), (0, 1)): "two", pair((1, 0), (1, 1)): "two"}
    doubted = run(monkeypatch, boxes, verdicts)
    assert doubted[(0, 0)] and doubted[(1, 0)]
    assert doubted[(0, 1)] and doubted[(1, 1)]


def test_parted_needs_the_gap_between_the_two_pairs():
    boxes = grid(2, 2)
    top = (boxes[(0, 0)], boxes[(1, 0)])
    bottom = (boxes[(0, 1)], boxes[(1, 1)])
    assert detect._parted([(boxes[(1, 0)], boxes[(1, 1)])], top, bottom)
    assert detect._parted([(boxes[(0, 1)], boxes[(0, 0)])], top, bottom)
    assert not detect._parted([(boxes[(0, 0)], boxes[(1, 0)])], top, bottom)
    assert not detect._parted([], top, bottom)


@pytest.mark.parametrize("height, expected", [(303, True), (302, False), (301, False)])
@pytest.mark.parametrize("portrait", [False, True])
def test_measured_strip_and_strict_whole_print_aspect(monkeypatch, height, expected, portrait):
    # The enclosing rectangle is 604 x height, including the 4 px strip.
    boxes = grid(2, 1, size=(300, height), gap=4)
    if portrait:
        for part in boxes.values():
            part.center = part.center[::-1]
            part.width, part.height = part.height, part.width
    doubted = run(monkeypatch, boxes, {})
    assert all(doubt == expected for doubt in doubted.values())


def test_clipped_pair_cannot_exclude_one_sheet_by_aspect(monkeypatch):
    boxes = grid(2, 1, size=(300, 240), gap=4)
    boxes[(0, 0)].touches_border = True
    assert all(run(monkeypatch, boxes, {}).values())


def test_wide_uncertain_strip_can_hide_a_missed_paper_edge(monkeypatch):
    boxes = grid(2, 1, size=(300, 240), gap=16)
    assert all(run(monkeypatch, boxes, {}).values())
