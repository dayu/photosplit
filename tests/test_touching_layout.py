"""Visible outer edges read from 600-pixel-wide previews, in scan coordinates."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from photosplit.detect import detect_photos
from photosplit.imagefile import read_image
from photosplit.layout import touching_layout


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
}


@pytest.mark.parametrize('number, width, turn', [(5, None, False), (6, None, False), (7, None, False),
                                             (5, 900, False), (5, 1800, True)])
def test_touching_prints_follow_the_visible_edges(number, width, turn):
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
    result = detect_photos(pixels, None)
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


@pytest.mark.parametrize('change', ['missing join', 'rectangular collage', 'extra print'])
def test_recurring_layout_requires_each_join_and_the_exposed_lid(change):
    pixels, _ = _packed_example()
    if change == 'missing join':
        pixels[248:494, :350] = pixels[247, :350]
    elif change == 'rectangular collage':
        pixels[696:741, 350:593] = pixels[695, 350:593]
    else:
        pixels[708:730, 435:500] = (20, 40, 60)
    assert touching_layout(pixels, 1) is None
