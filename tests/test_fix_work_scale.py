"""A scan below the working resolution keeps physical sizes right.

The working copy is made at 100 dpi, but a scan with fewer dots per inch
keeps its own resolution. Every size given in mm or inches must then be
turned into pixels at the scan's resolution. When it was turned into
pixels at 100 dpi, the gap closing at 50 dpi was twice as wide, and two
prints 3 mm apart came back as one.
"""

import numpy as np
import pytest

from photosplit.detect import detect_photos

PRINT_INCHES = (2.5, 3.5)
GAP_MM = 3.05


def _scan(dpi: int, seed: int = 0) -> np.ndarray:
    """A light lid with two textured prints side by side, GAP_MM apart."""
    rng = np.random.default_rng(seed)
    h, w = int(round(11 * dpi)), int(round(8.5 * dpi))
    pixels = np.clip(238 + rng.normal(0, 1.0, (h, w, 3)), 0, 255)
    pw, ph = int(round(PRINT_INCHES[0] * dpi)), int(round(PRINT_INCHES[1] * dpi))
    gap = int(round(GAP_MM / 25.4 * dpi))
    top = left = dpi
    for i in range(2):
        x = left + i * (pw + gap)
        tile = rng.uniform(60, 200, (ph, pw, 3))
        tile[:2], tile[-2:], tile[:, :2], tile[:, -2:] = 40, 40, 40, 40
        pixels[top:top + ph, x:x + pw] = tile
    return pixels.astype(np.uint8)


@pytest.mark.parametrize("dpi", [50, 100])
def test_two_close_prints_found_at_low_and_normal_dpi(dpi):
    result = detect_photos(_scan(dpi), float(dpi))
    assert len(result.photos) == 2
    for box in result.photos:
        short, long = sorted((box.width / dpi, box.height / dpi))
        assert short == pytest.approx(PRINT_INCHES[0], abs=0.1)
        assert long == pytest.approx(PRINT_INCHES[1], abs=0.1)
