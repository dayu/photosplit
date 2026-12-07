"""Visible outer edges read from 600-pixel-wide previews, in scan coordinates."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from photosplit.detect import DOUBT_CUT_CROSSES, _match_touching_layout, detect_photos
from photosplit.imagefile import read_image
from photosplit.layout import touching_layout
from photosplit.model import PhotoBox


# Each row holds TL, TR, BR, BL of the visible paper, including the scan edge
# when the scanner clipped it. Rounded corners are extended to the straight sides.
MARKS = {
    5: [
        [(0, 0), (343, 0), (343, 245), (0, 245)],
        [(0, 245), (343, 245), (344, 492), (0, 493)],
        [(0, 493), (343, 492), (344, 739), (0, 740)],
        [(343, 0), (590, 0), (591, 364), (343, 364)],
        [(343, 364), (591, 364), (591, 711), (344, 712)],
    ],
    6: [
        [(0, 0), (362, 0), (362, 245), (0, 246)],
        [(0, 246), (362, 245), (359, 493), (0, 494)],
        [(0, 494), (359, 493), (362, 740), (0, 741)],
        [(362, 0), (600, 0), (600, 346), (362, 349)],
        [(358, 349), (600, 346), (600, 713), (361, 716)],
    ],
    7: [
        [(0, 0), (342, 0), (343, 245), (0, 245)],
        [(0, 245), (343, 245), (343, 492), (0, 493)],
        [(0, 493), (343, 492), (343, 738), (0, 739)],
        [(342, 0), (589, 0), (589, 345), (343, 346)],
        [(343, 346), (589, 345), (590, 693), (343, 694)],
    ],
    8: [
        [(0, 0), (347, 0), (346, 244), (0, 246)],
        [(0, 246), (345, 244), (345, 491), (0, 494)],
        [(0, 494), (347, 491), (345, 738), (0, 739)],
        [(353, 0), (600, 0), (600, 333), (353, 335)],
        [(354, 335), (600, 333), (600, 670), (352, 671)],
    ],
    9: [
        [(0, 0), (343, 0), (343, 245), (0, 245)],
        [(0, 245), (343, 245), (344, 492), (0, 493)],
        [(0, 493), (343, 492), (343, 739), (0, 739)],
        [(344, 0), (591, 0), (592, 345), (344, 345)],
        [(344, 345), (592, 345), (590, 692), (343, 693)],
    ],
    10: [
        [(0, 0), (342, 0), (344, 245), (0, 247)],
        [(0, 247), (344, 245), (343, 493), (0, 495)],
        [(0, 495), (343, 493), (343, 740), (0, 742)],
        [(342, 0), (589, 0), (592, 344), (344, 346)],
        [(344, 346), (590, 344), (591, 692), (343, 694)],
    ],
}


@pytest.mark.parametrize('number, width, turn, dpi', [
    *((number, None, False, None) for number in MARKS),
    (5, 900, False, None), (5, 1800, True, None),
    (8, None, False, 600), (8, 1800, True, None), (10, 2540, False, None),
])
def test_touching_prints_follow_the_visible_edges(number, width, turn, dpi):
    path = Path(__file__).resolve().parents[1] / f'{number}.jpg'
    if not path.exists():
        pytest.skip('local scan unavailable')
    pixels = read_image(path).pixels
    if width:
        h, w = pixels.shape[:2]
        pixels = cv2.resize(pixels, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    w = pixels.shape[1]
    if turn:
        pixels = np.rot90(pixels).copy()
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 5
    assert result.doubtful
    outlines = []
    for box in result.photos:
        points = box.corners()
        if turn:
            points = np.column_stack((w - points[:, 1], points[:, 0]))[[3, 0, 1, 2]]
        outlines.append(points * 600 / w)
    outlines.sort(key=lambda points: (points[:, 0].mean() > 300, points[:, 1].mean()))
    for outline, corners in zip(outlines, MARKS[number], strict=True):
        np.testing.assert_allclose(outline, corners, atol=4)


def _packed_example():
    # Five prints with light variations in tone and no drawn separators.
    h, w = 750, 600
    y, x = np.indices((h, w))
    texture = (8 * np.sin(.027 * x + .035 * y) + 5 * np.cos(.057 * y)).astype(np.int16)
    rects = [(0, 0, 350, 248), (0, 248, 350, 494), (0, 494, 350, 741),
             (350, 0, 593, 339), (350, 339, 593, 696)]
    pixels = np.full((h, w, 3), 242, np.uint8)
    for (x0, y0, x1, y1), color in zip(rects, [(87, 49, 50), (40, 105, 59),
                                                (60, 55, 107), (33, 54, 69), (99, 99, 48)]):
        pixels[y0:y1, x0:x1] = color + texture[y0:y1, x0:x1, None]
    return pixels, rects


@pytest.mark.parametrize('orientation', ['normal', 'turned', 'mirrored'])
def test_recurring_layout_without_private_scan_files(orientation):
    pixels, rects = _packed_example()
    h, w = pixels.shape[:2]
    if orientation == 'turned':
        pixels = np.rot90(pixels)
        rects = [(y0, w-x1, y1, w-x0) for x0, y0, x1, y1 in rects]
    if orientation == 'mirrored':
        # Exercise the grayscale, 16-bit scan path as well.
        pixels = pixels[::-1, :, 0].astype(np.uint16) * 257
        rects = [(x0, h-y1, x1, h-y0) for x0, y0, x1, y1 in rects]
    quads = touching_layout(pixels, 1)
    assert quads is not None
    for quad, rect in zip(quads, rects, strict=True):
        np.testing.assert_allclose([*quad.min(axis=0), *quad.max(axis=0)], rect, atol=4)


@pytest.mark.parametrize('change', ['missing join', 'rectangular collage', 'extra print',
                                    'recessed print'])
def test_recurring_layout_requires_each_join_and_the_exposed_lid(change):
    pixels, _ = _packed_example()
    if change == 'missing join':
        pixels[248:494, :350] = pixels[247, :350]
    elif change == 'rectangular collage':
        pixels[696:741, 350:593] = pixels[695, 350:593]
    elif change == 'recessed print':
        # The central gutter is too wide for a shared divider here. The
        # adjoining prints enclose the glass pocket on all four sides.
        pixels[248:494, 320:350] = 242
    else:
        pixels[708:730, 435:500] = (20, 40, 60)
    assert touching_layout(pixels, 1) is None


@pytest.mark.parametrize('gap, rim_shadow', [(7, False), (0, True)])
def test_distinct_paper_edges_beside_a_gutter_or_rim(gap, rim_shadow):
    pixels, rects = _packed_example()
    if gap:
        pixels[:, 350 + gap:] = pixels[:, 350:-gap].copy()
        pixels[:, 350:350 + gap] = 242
    if rim_shadow:
        pixels[:385, -3:] = 224
        # A pale patch on the opposite edge has the same tone as the
        # shadow but sits inside the print, disconnected from exposed glass.
        pixels[:25, 35:285] = 224
    quads = touching_layout(pixels, 1)
    assert quads is not None
    for quad, (x0, y0, x1, y1) in zip(quads, rects, strict=True):
        shift = gap if x0 == 350 else 0
        np.testing.assert_allclose([*quad.min(axis=0), *quad.max(axis=0)],
                                   [x0 + shift, y0, x1 + shift, y1], atol=2)


def test_uncertain_cuts_must_cover_each_measured_print_and_preserve_reliable_crops():
    def box(x, y, w, h, cut=False):
        return PhotoBox((x, y), w, h, 0, doubts=[DOUBT_CUT_CROSSES] if cut else [])

    old = [box(30, 50, 60, 100, True), box(75, 50, 50, 100, True),
           box(125, 50, 50, 100)]
    measured = [box(50, 25, 100, 50), box(50, 75, 100, 50), box(125, 50, 50, 100)]
    result = _match_touching_layout(old, measured)
    assert result and any(p is old[-1] for p in result)
    assert all(DOUBT_CUT_CROSSES in p.doubts for p in measured[:2])
    # Duplicating one uncertain box makes the summed areas large enough
    # but leaves part of both proposed prints uncovered.
    assert _match_touching_layout([old[0], old[0], old[-1]], measured) is None
    # Replacing a reliable crop with two pieces still needs a join warning.
    split = [*measured[:2], box(125, 25, 50, 50), box(125, 75, 50, 50)]
    assert _match_touching_layout(old, split) is None


@pytest.mark.parametrize('one_sheet', [False, True])
def test_picture_line_on_one_sheet_beside_a_rounded_paper_join(one_sheet):
    pixels, _ = _packed_example()
    pixels[:, 357:] = pixels[:, 350:-7].copy()
    pixels[:, 350:357] = 242
    # Carve rounding into the paper edges facing the exposed gutter. The
    # four-sheet control has exactly the same pictures and internal line,
    # but its upper-left sheet has one continuous side through that line.
    y, x = np.indices(pixels.shape[:2]) + .5
    radius = 10
    for join in ([494] if one_sheet else [248, 494]):
        dx = x - (350 - radius)
        dy = radius - np.abs(y - join)
        outside = ((x < 350) & (dx > 0) & (dy > 0) & (dx**2 + dy**2 > radius**2))
        pixels[outside] = 242
    assert (touching_layout(pixels, 1) is None) == one_sheet


@pytest.mark.parametrize('gap, clipped_corner, orientation', [
    (0, False, 'rotated'), (12, False, 'mirrored'), (12, True, 'normal'),
])
def test_paired_endpoints_measure_unequal_rows_and_keep_a_visible_gutter(gap, clipped_corner,
                                                                          orientation):
    # Two unequal rows on the left and three on the right. There is no
    # picture contrast across any true seam. A bright printed line runs
    # across both walls of the larger left print.
    from photosplit.layout import rounded_layout

    pixels = np.full((1240, 1000), 241, np.uint8)
    rects = [(5, 4, 540, 430), (5, 430, 540, 1235),
             (540 + gap, 4, 996, 310), (540 + gap, 310, 996, 655),
             (540 + gap, 655, 996, 1135)]
    for x0, y0, x1, y1 in rects:
        y, x = np.ogrid[y0:y1, x0:x1]
        radius = 14
        dx = np.maximum(0, radius - np.minimum(x + .5 - x0, x1 - x - .5))
        dy = np.maximum(0, radius - np.minimum(y + .5 - y0, y1 - y - .5))
        pixels[y0:y1, x0:x1][dx**2 + dy**2 <= radius**2] = 97
    pixels[740:745, 5:540] = 241
    if clipped_corner:
        pixels[410:450, 5:24] = 97
        rects = [(5, 4, 540, 1235), *rects[2:]]
    if orientation == 'rotated':
        pixels = np.rot90(pixels)
        rects = [(y0, 1000-x1, y1, 1000-x0) for x0, y0, x1, y1 in rects]
    elif orientation == 'mirrored':
        pixels = pixels[:, ::-1]
        rects = [(1000-x1, y0, 1000-x0, y1) for x0, y0, x1, y1 in rects]
    result = rounded_layout(pixels, 1)
    assert result is not None
    quads, complete = result
    assert complete == (not clipped_corner)
    for quad, rect in zip(quads, rects, strict=True):
        np.testing.assert_allclose([*quad.min(axis=0), *quad.max(axis=0)], rect, atol=3)


@pytest.mark.parametrize('change, confirmed', [('intact', True), ('square top', False),
                                               ('opening', False)])
def test_overruling_a_picture_seam_requires_visible_continuous_paper(change, confirmed):
    from photosplit.layout import _continuous_sheet, _Line

    # Two pictures printed on one rounded sheet, with both paper edges
    # visibly continuous through their color transition.
    image = np.full((900, 1000, 3), 240, np.float32)
    y, x = np.ogrid[:900, :1000]
    dx = np.maximum(0, 15 - np.minimum(x + .5 - 40, 600 - x - .5))
    dy = np.maximum(0, 15 - np.minimum(y + .5 - 15, 850 - y - .5))
    sheet = dx**2 + dy**2 <= 15**2
    image[sheet & (y < 415)] = 60
    image[sheet & (y >= 415)] = 155
    if change == 'square top':
        image[15:31, 40:600] = 60
    if change == 'opening':
        image[413:418, 40:46] = 240
    result = _continuous_sheet(image, [_Line(0, y) for y in (15, 415, 850)],
                               [(40, 600)] * 2, 0, 2, np.full(3, 240), np.arange(-5, 6))
    assert result == confirmed
