"""Real flatbed scans, when they are there.

samples/real/ holds scans downloaded from public repositories. They are
not in git, so every test here is skipped when the folder is absent.
samples/real/sources.json lists each file with where it came from and, under
"expect", what photosplit gives for it: the number of photos and whether the
scan is doubtful. Those entries were written after looking at the preview
and the crops of each scan.

The files are untrusted data. They are opened only as images.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from photosplit import cli
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image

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
