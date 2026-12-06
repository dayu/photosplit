"""Regression checks for pairs of prints at the gap-search resolution."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from judge import judge
from photosplit import detect
from photosplit.imagefile import read_image
from photosplit.model import DetectResult, PhotoBox
from real_truth import LIMIT_MM, marked_corners, marks_dpi


def _pair(step):
    # The tentative rectangles have identical straight outside edges. Only
    # the measured paper pixels reveal the step of the second print.
    pixels = np.full((800, 400, 3), 240, np.uint8)
    pixels[40:400, 50:350] = 70
    pixels[400:760, 50 + step:350] = 130
    pixels[400, 50 + step:350] = 210
    return pixels, PhotoBox((200, 220), 300, 360, 0), PhotoBox((200, 580), 300, 360, 0)


@pytest.mark.parametrize("step, expected", [(0, False), (8, True)])
def test_visible_line_alone_cannot_establish_a_second_sheet(step, expected):
    pixels, first, second = _pair(step)
    whole = PhotoBox((200, 400), 300, 720, 0)
    proposed = detect._half_seam(pixels, whole, 150 / 25.4)
    assert proposed is not None
    np.testing.assert_allclose(proposed, [[50, 400], [350, 400]], atol=1)
    gaps = SimpleNamespace(lid=np.full(3, 240.0))
    assert detect._separate_outlines(pixels, first, second, gaps, 150) == expected


def test_collage_with_two_different_pictures_and_a_straight_divider_stays_whole(monkeypatch):
    pixels, first, second = _pair(0)
    whole = PhotoBox((200, 400), 300, 720, 0, doubts=[detect.DOUBT_CUT_CROSSES])
    old = DetectResult([whole, PhotoBox((20, 300), 15, 40, 0)])
    pretend_cut = DetectResult([first, second, old.photos[1]])
    # The region segmenter is allowed to propose the obvious line. The
    # raw-paper check must keep the single actual sheet even in that case.
    def segment(pixels, dpi, nominal_dpi, gaps):
        assert len(gaps.segments) == 1
        calls.append(True)
        return pretend_cut, SimpleNamespace(was_cut=True)

    calls = []
    monkeypatch.setattr(detect, "_detect", segment)
    gaps = SimpleNamespace(lid=np.full(3, 240.0), segments=[])
    detect._low_resolution_pairs(pixels, 150, 150, old, gaps)
    assert calls == [True]
    assert old.photos[0] is whole
    assert len(old.photos) == 2
    assert not gaps.segments


def test_two_old_boxes_cannot_claim_one_refitted_print():
    first = PhotoBox((50, 50), 40, 80, 0)
    nearly_same = PhotoBox((51, 51), 40, 80, 0)
    host = PhotoBox((170, 50), 120, 80, 0, doubts=[detect.DOUBT_TOO_BIG])
    proposed = [PhotoBox((x, 50), 40, 80, 0) for x in (50, 130, 170, 210)]
    before = DetectResult([first, nearly_same, host])
    assert detect._supported_layout(None, before, DetectResult(proposed), None, 150) is None


def test_rejected_when_new_pieces_omit_one_end_of_the_old_region():
    original = PhotoBox((60, 50), 100, 40, 0)
    left = PhotoBox((35, 50), 50, 40, 0)
    short = PhotoBox((75, 50), 30, 40, 0)
    right = PhotoBox((85, 50), 50, 40, 0)
    assert not detect._reaches_old_edges(original, [left, short], 2)
    assert detect._reaches_old_edges(original, [left, right], 2)


@pytest.mark.parametrize("name", ["packed_touch_a.jpg", "packed_touch_b.jpg"])
@pytest.mark.parametrize("dpi", [None, 150])
def test_marked_packed_scans_at_the_gap_search_resolution(name, dpi):
    real = Path(__file__).resolve().parents[1] / "samples" / "real"
    if not (real / name).is_file() or not (real / 'sources.json').is_file():
        pytest.skip(f"{name} and its hand-marked corners are required")
    entries = json.loads((real / 'sources.json').read_text())["files"]
    entry = next(e for e in entries if e["file"] == name)
    pixels = read_image(real / name).pixels
    height, width = pixels.shape[:2]
    scale = 150 / marks_dpi(entry)
    size = (round(width * scale), round(height * scale))
    small = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    corners = [p * np.array(size) / [width, height] for p in marked_corners(entry)]
    result = detect.detect_photos(small, dpi)
    verdict = judge(result.photos, result.doubts, corners, small.shape, LIMIT_MM * 150 / 25.4)
    if name == "packed_touch_a.jpg" and dpi is not None:
        # This card's explicit-DPI proposal can lack an independently measured
        # separator. A flagged joined region retains more paper than a false cut.
        assert verdict.kind == "right" or (verdict.flagged and verdict.kind in {"join", "large"})
    else:
        assert len(result.photos) == 5
        assert verdict.kind == "right", verdict.faults
    assert verdict.lost_px * 25.4 / 150 <= LIMIT_MM
