"""Real flatbed scans, when they are there.

samples/real/ holds scans downloaded from public repositories. They are
not in git, so every test here is skipped when the folder is absent.
samples/real/sources.json lists each file with where it came from and, under
"expect", what photosplit gives for it: the number of photos and whether the
scan is doubtful. Those entries were written after looking at the preview
and the crops of each scan.

An entry may also hold "corners": the four corners of every print, marked
by a person from the image (see tests/real_truth.py for the format). When
they are there, every found box is compared with its print, within 1.5 mm.
Without them only the number of photos is checked, which does not show a
box that holds half a print or a strip of bare lid. The corners must come
from a person. tools/real_corners_draft.py writes the boxes the program
finds today to a draft file, as a start for marking by eye. Do not copy
that draft into sources.json unchecked.

The files are untrusted data. They are opened only as images.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from photosplit import cli
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image
from real_truth import LIMIT_MM, compare_with_marks, marked_corners, marks_dpi
from synth import visible_box_error

REAL = Path(__file__).resolve().parent.parent / "samples" / "real"
SOURCES = REAL / "sources.json"


def _cases():
    if not SOURCES.is_file():
        return []
    cases = []
    for entry in json.loads(SOURCES.read_text())["files"]:
        for expect in entry.get("expect", []):
            cases.append(pytest.param(entry["file"], expect,
                                      id=f"{entry['file']}-dpi-{expect['dpi']}"))
    return cases


@pytest.mark.skipif(not SOURCES.is_file(), reason="samples/real/ is absent")
@pytest.mark.parametrize("name, expect", _cases())
def test_real_scan(name, expect):
    path = REAL / name
    if not path.is_file():
        pytest.skip(f"{name} is absent")
    scan = read_image(path)
    # The same choice of resolution as the command makes.
    dpi = scan.dpi
    if not cli.recorded_dpi_is_usable(scan.pixels, dpi):
        dpi = None
    if dpi is None:
        dpi = expect["dpi"]
    result = detect_photos(scan.pixels, dpi)
    doubts = [d for p in result.photos for d in p.doubts] + result.doubts
    assert len(result.photos) == expect["photos"], doubts
    assert result.doubtful == expect["doubtful"], doubts
    assert result.size_check_skipped == (dpi is None)


@pytest.mark.skipif(not SOURCES.is_file(), reason="samples/real/ is absent")
def test_every_real_scan_has_an_expected_result():
    listed = json.loads(SOURCES.read_text())["files"]
    assert listed, "sources.json lists no files"
    for entry in listed:
        assert entry.get("expect"), f"{entry['file']} has no expect entry"
        for expect in entry["expect"]:
            assert set(expect) >= {"dpi", "photos", "doubtful", "why"}


def _marked():
    if not SOURCES.is_file():
        return []
    return [pytest.param(entry, id=entry["file"])
            for entry in json.loads(SOURCES.read_text())["files"] if entry.get("corners")]


@pytest.mark.skipif(not SOURCES.is_file(), reason="samples/real/ is absent")
@pytest.mark.parametrize("entry", _marked())
def test_real_scan_boxes_lie_on_the_hand_marked_prints(entry):
    """Every print is whole and alone in its box, within 1.5 mm.

    A scan that is wrong but says so (a doubt on the wrong photo other than
    "touches the border") fails too: the marks are there to show it.
    """
    path = REAL / entry["file"]
    if not path.is_file():
        pytest.skip(f"{entry['file']} is absent")
    scan = read_image(path)
    dpi = scan.dpi if cli.recorded_dpi_is_usable(scan.pixels, scan.dpi) else None
    result = detect_photos(scan.pixels, dpi)
    assert len(marked_corners(entry)) == entry["prints"], "one set of corners per print"
    verdict = compare_with_marks(result, entry, scan.pixels.shape)
    per_mm = marks_dpi(entry) / 25.4
    assert verdict.kind == "right", (
        f"{verdict.kind}{' (flagged)' if verdict.flagged else ' with no doubt'}: paper lost"
        f" {verdict.lost_px / per_mm:.1f} mm, extra crop {verdict.extra_px / per_mm:.1f} mm,"
        f" limit {LIMIT_MM} mm", verdict.faults)


@pytest.mark.skipif(not SOURCES.is_file(), reason="samples/real/ is absent")
def test_marked_corners_are_well_formed():
    for entry in json.loads(SOURCES.read_text())["files"]:
        marks = marked_corners(entry)
        if marks is None:
            continue
        assert marks_dpi(entry) > 0
        assert entry.get("corners_by"), f"{entry['file']}: say who marked the corners"
        width, height = entry["pixel_size"]
        for points in marks:
            # A print may run off the scan, but not by more than its own size.
            assert points[:, 0].max() > 0 and points[:, 0].min() < width
            assert points[:, 1].max() > 0 and points[:, 1].min() < height


# ---------------------------------------------------------------------------
# A turned or mirrored copy of a scan gives the same photos
# ---------------------------------------------------------------------------

TURNS = {"turned 90": 1, "turned 180": 2, "turned 270": 3, "mirrored": 0}
# Today the largest difference is 2.0 mm, and 10 of the 16 copies are within
# 1 mm (tools/check_packed.py real prints both numbers). This limit is a
# guard against a gross shift, not a statement of accuracy: before the lid
# color in a gap was sampled away from the paper shadow, one photo of
# packed_five_seam.jpg moved by 13.6 mm when the scan was turned by 270
# degrees. Accuracy needs the hand-marked corners above.
TURN_LIMIT_MM = 3.0
PACKED_DPI = 300.0      # the real resolution of the two packed scans


def _turned(pixels: np.ndarray, boxes, name: str):
    """A turned or mirrored copy of a scan, and where its boxes must lie."""
    h, w = pixels.shape[:2]
    if name == "mirrored":
        return (np.ascontiguousarray(pixels[:, ::-1]),
                [replace(b, center=(w - b.center[0], b.center[1]), angle=-b.angle) for b in boxes])
    for _ in range(TURNS[name]):
        boxes = [replace(b, center=(b.center[1], w - b.center[0]), width=b.height,
                         height=b.width) for b in boxes]
        h, w = w, h
    return np.ascontiguousarray(np.rot90(pixels, TURNS[name])), boxes


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("name", ["packed_five_3x5.jpg", "packed_five_seam.jpg"])
def test_turned_copy_of_a_packed_scan_gives_the_same_photos(name, known):
    path = REAL / name
    if not path.is_file():
        pytest.skip(f"{name} is absent")
    pixels = read_image(path).pixels
    dpi = PACKED_DPI if known else None
    original = detect_photos(pixels, dpi).photos
    for change in TURNS:
        copy, expected = _turned(pixels, original, change)
        found = detect_photos(copy, dpi).photos
        assert len(found) == len(expected), change
        left = list(expected)
        for photo in found:
            box = min(left, key=lambda b: math.dist(b.center, photo.center))
            left.remove(box)
            error_mm = visible_box_error(photo, box, copy.shape) * 25.4 / PACKED_DPI
            assert error_mm <= TURN_LIMIT_MM, (change, photo, box)


@pytest.mark.parametrize("supply_dpi", [False, True])
@pytest.mark.parametrize("variant", ["blur", "half"])
def test_soft_seam_between_rounded_prints(variant, supply_dpi):
    path = REAL / "packed_five_seam.jpg"
    if not path.is_file():
        pytest.skip("local packed scan unavailable")
    pixels = read_image(path).pixels
    factor = 0.5 if variant == "half" else 1.0
    if variant == "half":
        pixels = cv2.resize(pixels, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    else:
        pixels = cv2.GaussianBlur(pixels, (0, 0), 1.2)
    result = detect_photos(pixels, 300 * factor if supply_dpi else None)
    assert len(result.photos) == 5
    column = sorted((box for box in result.photos if box.center[0] < pixels.shape[1] / 2),
                    key=lambda box: box.center[1])
    assert len(column) == 3
    # Points read from the two visible openings on the original, in scan pixels.
    # Both facing crop edges should reach them within 1 mm at 300 dpi.
    anchors = np.array([(34, 1063), (1430, 1034)]) * factor
    for edge in (column[0].corners()[[3, 2]], column[1].corners()[[0, 1]]):
        slope = (edge[1, 1] - edge[0, 1]) / (edge[1, 0] - edge[0, 0])
        ys = edge[0, 1] + (anchors[:, 0] - edge[0, 0]) * slope
        assert np.max(np.abs(ys - anchors[:, 1])) <= 300 / 25.4 * factor
