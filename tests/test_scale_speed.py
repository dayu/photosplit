"""Resolution and speed: the same scene gives the same answer at every
resolution, and faster steps give the results of the slower ones.

detect_photos keeps the working copy, the lid band and the lid surface for
the length of one call, because several steps need them. A moving median
uses a partial sort. The mean of stretches of an 8-bit strip adds whole
numbers. Each such test compares with the plain way of computing the same
thing.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import detect_photos
from synth import PhotoSpec, make_scan


@pytest.mark.parametrize("shape, window", [((140, 96), 25), ((300, 12, 3), 47), ((50,), 7),
                                           ((40, 9), 6), ((9, 4), 9)])
def test_moving_median_is_the_median_of_each_window(shape, window):
    values = (np.random.default_rng(window).random(shape) * 50).astype(np.float32)
    plain = np.median(np.lib.stride_tricks.sliding_window_view(values, window, axis=0), axis=-1)
    assert np.array_equal(detect._moving_median(values, window, 0), plain)


def test_moving_median_with_nan_is_the_median_of_each_window():
    values = (np.random.default_rng(3).random((60, 5)) * 50).astype(np.float32)
    values[10, 2] = np.nan
    plain = np.median(np.lib.stride_tricks.sliding_window_view(values, 7, axis=0), axis=-1)
    assert np.array_equal(detect._moving_median(values, 7, 0), plain, equal_nan=True)


def _scan(dpi: float, seed: int):
    specs = [PhotoSpec((2.0, 3.2), (3.5, 5.0), 0.6, picture="scene"),
             PhotoSpec((5.6, 3.2), (3.5, 5.0), -0.4, picture="dark")]
    return make_scan(specs, canvas_inches=(7.6, 6.4), dpi=dpi, seed=seed,
                     lid_slope=(10.0, "left"))[0]


def _summary(result):
    return ([(tuple(round(v, 6) for v in (*p.center, p.width, p.height, p.angle)),
              sorted(p.doubts)) for p in result.photos], sorted(result.doubts))


@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_kept_results_change_nothing(dpi):
    """detect_photos with its kept results gives what it gives without them."""
    pixels = _scan(dpi, seed=dpi)
    kept = detect_photos(pixels, dpi)
    fresh = detect_photos.__wrapped__(pixels, dpi)  # nothing is kept in this call
    assert _summary(kept) == _summary(fresh)
    # Nothing stays behind after a call.
    assert detect._SCAN_RESULTS.get() is None


def test_kept_arrays_are_read_only_and_new_inputs_get_new_results():
    pixels = _scan(150, seed=2)
    other = pixels.copy()
    other[: other.shape[0] // 2] = (other[: other.shape[0] // 2] * 0.97).astype(np.uint8)
    token = detect._SCAN_RESULTS.set({})
    try:
        work = detect._working_copy(pixels, 150.0)
        assert detect._working_copy(pixels, 150.0) is work
        assert not work.flags.writeable
        bg, spread, band = detect._lid_band(work, 150.0)
        surface, plane = detect._lid_surface(work, bg, spread, band, 150.0)
        assert not surface.flags.writeable and not plane.flags.writeable
        assert detect._lid_surface(work, bg, spread, band, 150.0)[0] is surface
        # Another lid color, another band, another scan: computed anew.
        assert detect._lid_surface(work, bg + 1.0, spread, band, 150.0)[0] is not surface
        assert detect._lid_surface(work, bg, spread, ~band, 150.0)[0] is not surface
        other_work = detect._working_copy(other, 150.0)
        assert other_work is not work
        assert not np.array_equal(other_work, work)
    finally:
        detect._SCAN_RESULTS.reset(token)
    # Outside a call nothing is kept and the arrays can be changed.
    work = detect._working_copy(pixels, 150.0)
    assert work.flags.writeable
    assert detect._working_copy(pixels, 150.0) is not work


def test_outside_curves_with_a_stretch_covered_everywhere_does_not_warn():
    """A stretch along the side that another print covers in every row has
    no level of its own. That is no reason for a warning, and the curve is
    the median over the other stretches."""
    pixels = np.full((600, 600, 3), 236, np.uint8)
    pixels[40:50] = 200  # a line 50 to 60 pixels outside the side
    labels = np.zeros((600, 600), np.float32)
    labels[100:, 150:450] = 1
    # Another print covers the first of the twelve stretches outside the side.
    labels[:100, 120:168] = 2
    frame = (np.array([300.0, 100.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 400.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curves = detect._outside_curves(pixels, frame, 2, 80, 1, labels, (1.0, 1.0), 1, 5,
                                        level_from=0)
    assert curves is not None
    assert curves.shape == (78, 3)
    # Rows 50 to 60 pixels out show the line, the others the lid.
    assert np.allclose(curves[:45], curves[0], atol=1e-3)
    assert float(curves[50, 0]) < float(curves[0, 0]) - 20.0


def test_band_noise_of_a_gray_scan_is_that_of_the_color_scan():
    """A gray copy of a scan has about the noise of the color scan. The noise
    was once taken over every pair of places along a line of a gray scan,
    which gave the spread of the whole line and took a second per scan."""
    import cv2
    pixels = _scan(150, seed=4)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    noise = []
    for image in (pixels, gray):
        work = detect._make_working_copy(image, 150.0)
        band = detect._measure_lid_band(work, 100.0)[2]
        noise.append(detect._band_noise(work, band, 100.0))
    assert noise[1] <= noise[0] + 0.5
    assert noise[1] <= detect.GAP_BAND_SURE_SPREAD / 2


# ---------------------------------------------------------------------------
# The same scene at another resolution gives the same answer.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dpi", [100, 150, 200, 300, 400, 600, 1200])
def test_parts_of_a_cut_on_the_cut_itself_do_not_touch(dpi):
    """A cut through the working copy is two of its pixels wide. Box sides
    that stay on the cut lie two or three working-copy pixels apart. That
    is no sign of prints edge to edge at any resolution."""
    work_dpi = detect._work_dpi(dpi)
    for pixels_apart in (2, 3):
        assert pixels_apart * dpi / work_dpi >= detect._touching_px(dpi)
    # Sides that lie on one another do touch.
    assert detect._touching_px(dpi) >= 1.0


def _pair_verdict(layout: str, gap: float, seed: int, dpi: int):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import check_packed
    from judge import judge
    case = {"layout": layout, "gap": gap, "tilt": 0.0, "margin": 0, "seed": seed, "dpi": dpi}
    pixels, truth = check_packed.make_case_scan(case)
    result = detect_photos(pixels, dpi)
    return judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                 check_packed.TOLERANCE_MM * dpi / 25.4)


@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("layout", ["pair 4x6 side by side", "pair side by side (=5x7)"])
def test_prints_half_a_millimeter_apart_are_not_joined_at_any_resolution(layout, dpi):
    """Two prints 0.5 mm apart that run off the scan at top and bottom, so
    no end of the gap can be measured, with pictures that look alike
    across the gap. The cut between them is not a sign that they touch:
    they stay two photos at every resolution."""
    verdict = _pair_verdict(layout, 0.5, 2, dpi)
    assert verdict.kind == "right"
