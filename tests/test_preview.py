"""Tests for make_preview."""

import numpy as np
import pytest

from photosplit.model import DetectResult, PhotoBox
from photosplit.preview import GREEN, RED, make_preview


def count_color(image, color):
    return int(np.all(image == np.array(color, dtype=np.uint8), axis=-1).sum())


def two_boxes():
    return [
        PhotoBox(center=(600.0, 500.0), width=800.0, height=500.0, angle=5.0),
        PhotoBox(center=(600.0, 1500.0), width=800.0, height=500.0, angle=-8.0),
    ]


def test_size_and_type():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    out = make_preview(scan, DetectResult(photos=two_boxes()))
    assert out.dtype == np.uint8
    assert out.shape == (1200, 900, 3)
    out = make_preview(scan, DetectResult(photos=[]), max_side=600)
    assert out.shape == (600, 450, 3)


def test_small_scan_is_not_enlarged_and_input_is_untouched():
    scan = np.full((300, 400, 3), 240, dtype=np.uint8)
    before = scan.copy()
    box = PhotoBox(center=(200.0, 150.0), width=200.0, height=100.0, angle=0.0)
    out = make_preview(scan, DetectResult(photos=[box]))
    assert out.shape == (300, 400, 3)
    assert np.array_equal(scan, before)
    assert count_color(out, GREEN) > 0


@pytest.mark.parametrize(
    "scan",
    [
        np.full((2000, 1000), 60000, dtype=np.uint16),
        np.full((2000, 1000, 3), 60000, dtype=np.uint16),
        np.full((2000, 1000), 234, dtype=np.uint8),
    ],
)
def test_gray_and_16_bit_become_uint8_rgb(scan):
    out = make_preview(scan, DetectResult(photos=[]), max_side=500)
    assert out.dtype == np.uint8
    assert out.shape == (500, 250, 3)
    assert np.all(out == 234)  # 60000 >> 8 is 234


def test_normal_result_is_green():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    out = make_preview(scan, DetectResult(photos=two_boxes()))
    assert count_color(out, GREEN) > 500
    assert count_color(out, RED) == 0


def test_rectangle_follows_the_box_corners():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    boxes = two_boxes()
    out = make_preview(scan, DetectResult(photos=boxes))
    for box in boxes:
        corners = box.corners() * 0.5  # preview scale
        for i in range(4):
            mid = (corners[i] + corners[(i + 1) % 4]) / 2.0
            x, y = int(mid[0]), int(mid[1])
            assert tuple(out[y, x]) == GREEN
    # Away from the rectangles and numbers the scan shows through.
    assert tuple(out[5, 5]) == (240, 240, 240)


def test_doubtful_photo_is_red_and_others_stay_green():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    boxes = two_boxes()
    boxes[1].doubts.append("touches the border")
    out = make_preview(scan, DetectResult(photos=boxes))
    top, bottom = out[:500], out[500:]
    assert count_color(top, GREEN) > 200 and count_color(top, RED) == 0
    assert count_color(bottom, RED) > 200 and count_color(bottom, GREEN) == 0


def test_warning_alone_stays_green():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    boxes = two_boxes()
    boxes[0].warnings.append("size is not close to 4x6 or 5x7")
    out = make_preview(scan, DetectResult(photos=boxes))
    assert count_color(out, RED) == 0


def test_scan_level_doubt_makes_every_rectangle_red():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    result = DetectResult(photos=two_boxes(), doubts=["a region is far bigger than 5x7"])
    out = make_preview(scan, result)
    assert count_color(out, RED) > 500
    assert count_color(out, GREEN) == 0


def test_each_photo_gets_a_different_number():
    scan = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    boxes = two_boxes()
    for box in boxes:
        box.angle = 0.0
    out = make_preview(scan, DetectResult(photos=boxes))

    def label_area(box):
        # The middle of the box, well inside the rectangle line.
        cx, cy = box.center[0] * 0.5, box.center[1] * 0.5
        return out[int(cy) - 80 : int(cy) + 80, int(cx) - 80 : int(cx) + 80]

    first, second = label_area(boxes[0]), label_area(boxes[1])
    # A number is drawn in each box, large enough to read.
    for area in (first, second):
        ys, xs = np.nonzero(np.all(area == np.array(GREEN, dtype=np.uint8), axis=-1))
        assert len(ys) > 50
        assert ys.max() - ys.min() >= 15
    # "1" and "2" look different.
    assert not np.array_equal(first, second)
    # The digit "1" is narrower than the digit "2".
    w1 = np.ptp(np.nonzero(np.all(first == np.array(GREEN, dtype=np.uint8), axis=-1))[1])
    w2 = np.ptp(np.nonzero(np.all(second == np.array(GREEN, dtype=np.uint8), axis=-1))[1])
    assert w1 < w2


def test_no_photos_gives_plain_copy():
    scan = np.full((1200, 600, 3), 200, dtype=np.uint8)
    out = make_preview(scan, DetectResult(photos=[], doubts=["no photo found"]))
    assert out.shape == (1200, 600, 3)
    assert np.all(out == 200)
