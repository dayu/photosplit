"""Prints at the scan border on a white lid.

- A tilted print that runs off the scan on three sides shows its tilt on
  one side only. The box must follow that side, or a corner of the print
  is cut off with no doubt.
- A box that holds the middle of another photo is a net of lid between
  the prints, read as one region. The scan is doubted.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from judge import judge

from photosplit import detect
from photosplit.detect import detect_photos
from photosplit.model import DetectResult, PhotoBox

ROOT = Path(__file__).resolve().parent.parent
MM = 25.4


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed_scan_edge", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verdict(result, truth, pixels, dpi):
    return judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                 dpi / MM)


@pytest.mark.parametrize("layout", ["pair stacked (=5x7)", "three in a column"])
@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("gap", [0.0, 2.0])
def test_tilted_prints_that_run_off_the_scan_keep_their_corners(tool, layout, dpi, seed, gap):
    case = {"layout": layout, "gap": gap, "tilt": 2.5, "margin": 0, "seed": seed, "dpi": dpi}
    pixels, truth = tool.make_case_scan(case)
    result = detect_photos(pixels, dpi)
    judged = verdict(result, truth, pixels, dpi)
    assert not judged.silent, (judged.kind, judged.lost_px * MM / dpi,
                               [p.doubts for p in result.photos])


def test_box_that_holds_another_photo_doubts_the_scan():
    inner = PhotoBox(center=(500.0, 500.0), width=300.0, height=200.0, angle=0.0)
    outer = PhotoBox(center=(520.0, 480.0), width=900.0, height=700.0, angle=20.0)
    apart = PhotoBox(center=(1500.0, 500.0), width=300.0, height=200.0, angle=0.0)
    result = DetectResult(photos=[inner, apart])
    detect._photos_inside_photos(result)
    assert result.doubts == []
    result = DetectResult(photos=[inner, outer, apart])
    detect._photos_inside_photos(result)
    assert result.doubts == [detect.DOUBT_PHOTOS_INSIDE]
