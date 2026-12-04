"""Estimate the scanner lid from a gap joining opposite scan edges."""

import numpy as np
import pytest

from photosplit.detect import detect_photos
from synth import PhotoSpec, make_scan


@pytest.mark.parametrize(("lid_level", "turn", "dpi"), [(236, False, 150), (205, True, None)])
def test_gap_across_the_whole_scan_identifies_the_lid(lid_level, turn, dpi):
    # The two prints cover all four scan edges. The only exposed lid is
    # the 1.27 mm gap that runs from top to bottom between them.
    prints = [PhotoSpec((x, 2.5), (3.5, 5.0), picture="scene") for x in (1.7, 5.25)]
    pixels, truth = make_scan(prints, canvas_inches=(6.95, 4.9), dpi=150,
                              lid_level=lid_level, shadow=0.3)
    h, w = pixels.shape[:2]
    if turn:
        pixels = np.ascontiguousarray(np.rot90(pixels))
    result = detect_photos(pixels, dpi)
    assert not result.background_is_dark
    assert len(result.photos) == len(truth)

    # Compare the full visible portions, including the three clipped
    # sides of each print. Neither print has any corners inside the scan.
    photos = sorted(result.photos, key=lambda p: -p.center[1] if turn else p.center[0])
    for photo, expected in zip(photos, truth):
        corners = expected.corners().clip((0, 0), (w, h))
        if turn:
            corners = np.column_stack((corners[:, 1], w - corners[:, 0]))
        np.testing.assert_allclose(photo.corners().min(axis=0), corners.min(axis=0), atol=3)
        np.testing.assert_allclose(photo.corners().max(axis=0), corners.max(axis=0), atol=3)


@pytest.mark.parametrize("left, right", [(40, 60), (194, 160)])
def test_smooth_print_at_the_edge_can_differ_from_the_lid(left, right):
    # The left print fills one side and most of the top and bottom. Its
    # flat color gives the edge-band estimator a zero spread.
    pixels = np.full((900, 1200, 3), left, np.uint8)
    pixels[:, 720:726] = (236, 234, 232)
    pixels[:, 726:] = right
    result = detect_photos(pixels, 150)
    assert not result.background_is_dark
    assert len(result.photos) == 2
    for photo, (x0, x1) in zip(result.photos, [(0, 720), (726, 1200)]):
        np.testing.assert_allclose(photo.corners(), [(x0, 0), (x1, 0), (x1, 900), (x0, 900)],
                                   atol=3)
