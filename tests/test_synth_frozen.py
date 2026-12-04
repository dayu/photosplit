"""The fake scans of older tests stay the same, byte for byte.

tests/synth.py gets new optional settings from time to time (a shadow per
side, a brightness slope of the lid, a shadow from a glass edge, a deckled
paper edge). Every test written before a new setting must still get the
scan it was written for. So this file builds a fixed set of scans with the
settings that existed on 2026-12-02 and compares a SHA-256 hash of the
pixels with the hash recorded that day.

The hashes hold for the library versions in uv.lock. If a new version of
numpy or OpenCV changes a hash, check that the scan of an unchanged
tests/synth.py changes in the same way before recording new hashes. To
print the current hashes run: uv run python tests/test_synth_frozen.py
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

import synth
from synth import PhotoSpec, make_scan

THREE = [PhotoSpec((2.3, 3.3), (4, 6), 1.0),
         PhotoSpec((6.4, 3.3), (4, 6), -1.0, picture="sky"),
         PhotoSpec((4.25, 9.0), (6, 4), 6.0, white_border_inches=0.2, picture="dark")]
PICTURE = synth.make_picture(300, 200, "scene", 5)


def _scan(specs=THREE, **settings) -> np.ndarray:
    return make_scan(specs, **{"dpi": 100, **settings})[0]


def _clutter() -> np.ndarray:
    pixels, boxes = make_scan(THREE, dpi=100, seed=4)
    pixels = synth.add_paper_scrap(pixels, (7.6, 7.0), dpi=100, seed=2)
    pixels = synth.add_side_shadow(pixels, boxes[0], "right", (0.0, 12.0))
    pixels = synth.add_dust_specks(pixels, 30, dpi=100, seed=3)
    return synth.scanner_finish(pixels, 100, seed=6)


CASES = {
    "default": lambda: _scan(),
    "seed 7 at 150 dpi": lambda: _scan(dpi=150, seed=7),
    "dark background": lambda: _scan(background="dark", seed=2),
    "no shadow": lambda: _scan(shadow=False),
    "faint shadow": lambda: _scan(shadow=0.3, seed=1),
    "lid level 246": lambda: _scan(lid_level=246, seed=3),
    "lid level 205 on a small glass": lambda: _scan(
        [PhotoSpec((3.0, 2.5), (5, 3.5), -2.0)], canvas_inches=(6.0, 5.0), lid_level=205),
    "print with its own shadow, tone and pale side": lambda: _scan(
        [PhotoSpec((3.0, 2.6), (5, 3.5), 3.0, shadow=0.5, bw="warm", white_border_inches=0.1),
         PhotoSpec((3.0, 7.5), (4, 6), -4.0, lid_edge="top", lid_edge_inches=0.5),
         PhotoSpec((6.6, 9.0), (3, 2), 12.0, picture=PICTURE)], seed=9),
    "print that hangs off the glass": lambda: _scan(
        [PhotoSpec((0.5, 1.0), (4, 6), 2.0), PhotoSpec((6.0, 6.0), (4, 6), -30.0, bw="gray")]),
    "clutter and scanner finish": _clutter,
    "bare light lid": lambda: np.clip(synth.make_background(300, 200, "light", 3), 0, 255)
    .astype(np.uint8),
    "bare dark lid": lambda: np.clip(synth.make_background(300, 200, "dark", 3, 20), 0, 255)
    .astype(np.uint8),
    "sky picture": lambda: synth.make_picture(240, 160, "sky", 2),
}

HASHES: dict[str, str] = {
    "default": "ff88aa590bdc05d09e52d636",
    "seed 7 at 150 dpi": "d12663f1e9e875f058bbcb06",
    "dark background": "72f68c3d2464d8db1315d5a0",
    "no shadow": "bf32c1649b9c3a3d21713adc",
    "faint shadow": "e249ab76e73a9f413beb8d79",
    "lid level 246": "35289e491fc2c24c5ffb6d75",
    "lid level 205 on a small glass": "3f580fad7c52032ec4951ef8",
    "print with its own shadow, tone and pale side": "9064db8f12698fc110693d5c",
    "print that hangs off the glass": "1e076b0f4e63314889ec6d31",
    "clutter and scanner finish": "a2bd599413d7ebe157292852",
    "bare light lid": "2ffd861f549aa0cebe814c23",
    "bare dark lid": "90048ee0487cec348cf76529",
    "sky picture": "403205d8b54960df6a7160fd",
}


def digest(pixels: np.ndarray) -> str:
    data = np.ascontiguousarray(pixels)
    return hashlib.sha256(str(data.shape).encode() + data.tobytes()).hexdigest()[:24]


@pytest.mark.parametrize("name", list(CASES))
def test_old_scan_is_unchanged(name):
    assert digest(CASES[name]()) == HASHES[name]


if __name__ == "__main__":
    for case_name, build in CASES.items():
        print(f'    "{case_name}": "{digest(build())}",')
