"""Checks that the fake-scan generator draws what its ground truth says."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
import pytest

from photosplit.model import PhotoBox
from synth import (
    SIDES,
    PhotoSpec,
    add_dust_specks,
    add_paper_scrap,
    add_side_shadow,
    fit_picture,
    make_picture,
    make_scan,
    output_order,
)

WHITE = np.full((40, 60, 3), 255, dtype=np.uint8)


def box_coverage(shape, box: PhotoBox) -> np.ndarray:
    """Share of each pixel (0..1) that lies inside the true rectangle.

    Worked out from box.corners() alone: 6 x 6 sample points per pixel, each
    tested against the 4 sides.
    """
    k = 6
    corners = box.corners()
    # Only the part of the scan around the box needs the fine sampling.
    x0 = max(0, int(corners[:, 0].min()) - 2)
    x1 = min(shape[1], int(corners[:, 0].max()) + 3)
    y0 = max(0, int(corners[:, 1].min()) - 2)
    y1 = min(shape[0], int(corners[:, 1].max()) + 3)
    xs = x0 + (np.arange((x1 - x0) * k) + 0.5) / k
    ys = y0 + (np.arange((y1 - y0) * k) + 0.5) / k
    X, Y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    inside = np.ones(X.shape, dtype=bool)
    for i in range(4):
        (ax, ay), (bx, by) = corners[i], corners[(i + 1) % 4]
        # Corners run clockwise on screen, so the inside is on the right.
        inside &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0
    cover = np.zeros(shape[:2], dtype=np.float32)
    cover[y0:y1, x0:x1] = inside.reshape(y1 - y0, k, x1 - x0, k).mean(axis=(1, 3))
    return cover


def test_shape_dtype_and_backgrounds():
    light, boxes = make_scan([], dpi=100, background="light")
    dark, _ = make_scan([], dpi=100, background="dark")
    assert light.shape == (1170, 850, 3) and light.dtype == np.uint8
    assert boxes == []
    assert 215 < np.median(light) < 250
    assert np.median(dark) < 30
    # Slight noise, not a flat color.
    assert 0.5 < light.std() < 6
    assert 0.5 < dark.std() < 6


def test_same_seed_gives_same_scan():
    specs = [PhotoSpec((4, 4), (6, 4), 3.0)]
    a, _ = make_scan(specs, dpi=75, seed=4)
    b, _ = make_scan(specs, dpi=75, seed=4)
    c, _ = make_scan(specs, dpi=75, seed=5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_ground_truth_units():
    specs = [PhotoSpec((4.25, 3.0), (6, 4), -7.5)]
    _, boxes = make_scan(specs, dpi=150)
    box = boxes[0]
    assert box.center == pytest.approx((637.5, 450.0))
    assert (box.width, box.height, box.angle) == pytest.approx((900.0, 600.0, -7.5))
    assert not box.touches_border


@pytest.mark.parametrize("angle", [-30.0, -8.0, 0.0, 0.7, 12.0, 45.0])
@pytest.mark.parametrize("background", ["light", "dark"])
def test_corners_match_pasted_pixels(angle, background):
    # A black print on a light lid, a white print on a dark one.
    picture = WHITE if background == "dark" else np.zeros_like(WHITE)
    specs = [PhotoSpec((4.2, 4.0), (5.03, 3.51), angle, picture=picture)]
    scan, boxes = make_scan(specs, canvas_inches=(8.4, 8.0), dpi=100, background=background, shadow=False)
    gray = scan.mean(axis=2)
    found = gray > 128 if background == "dark" else gray < 128
    cover = box_coverage(scan.shape, boxes[0])
    # Pixels clearly inside are print, pixels clearly outside are background.
    assert np.count_nonzero((cover > 0.9) & ~found) == 0
    assert np.count_nonzero((cover < 0.1) & found) == 0
    # Along the edge the print fades in by the share of the pixel it covers,
    # so a shift of even half a pixel would show up here.
    lid = float(np.median(gray[:40, :40]))
    ink = float(np.median(gray[(cover == 1.0)]))
    predicted = lid + (ink - lid) * cover
    band = (cover > 0.0) & (cover < 1.0)
    assert band.sum() > 1000
    assert np.abs(gray - predicted)[band].mean() < 20
    # The pasted area matches the true area closely.
    share = (gray - lid) / (ink - lid)
    near = cv2.dilate((cover > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert share[near].sum() == pytest.approx(boxes[0].width * boxes[0].height, rel=0.003)


def test_positive_angle_is_clockwise_on_screen():
    specs = [PhotoSpec((4.25, 5.0), (6, 4), 10.0, picture=WHITE)]
    scan, boxes = make_scan(specs, dpi=100, background="dark")
    top_left, top_right, bottom_right, bottom_left = boxes[0].corners()
    # Clockwise on screen: the top edge drops toward the right.
    assert top_right[1] > top_left[1] + 50
    assert bottom_left[0] < top_left[0]
    # The pixels agree: a point inside the turned box is bright, and the same
    # point mirrored as if the turn were the other way is background.
    probe = top_right + (np.array([425.0, 500.0]) - top_right) * 0.03
    mirrored = np.array([probe[0], 2 * 500.0 - probe[1]])
    gray = scan.mean(axis=2)
    assert gray[int(probe[1]), int(probe[0])] > 200
    assert gray[int(mirrored[1]), int(mirrored[0])] < 60


def test_picture_keeps_its_orientation():
    # Red top-left quarter, blue elsewhere.
    picture = np.zeros((40, 60, 3), dtype=np.uint8)
    picture[:, :, 2] = 255
    picture[:20, :30] = (255, 0, 0)
    specs = [PhotoSpec((4, 4), (6, 4), 20.0, picture=picture)]
    scan, boxes = make_scan(specs, dpi=100, background="dark")
    corners = boxes[0].corners()
    center = np.array(boxes[0].center)
    for index, expect_red in ((0, True), (1, False), (2, False), (3, False)):
        x, y = corners[index] + (center - corners[index]) * 0.2
        r, g, b = scan[int(y), int(x)].astype(int)
        assert (r > 200 and b < 60) == expect_red


def test_white_border_is_inside_the_rectangle():
    border = 0.25
    specs = [PhotoSpec((4, 4), (6, 4), 0.0, white_border_inches=border, picture="dark")]
    scan, boxes = make_scan(specs, dpi=100, background="dark")
    x0, y0 = (boxes[0].corners()[0]).astype(int)
    b = int(border * 100)
    # A strip in the middle of the border is paper white.
    strip = scan[y0 + 5:y0 + b - 5, x0 + 50:x0 + 550]
    assert strip.min() > 235
    # Just inside the border the dark picture starts.
    inner = scan[y0 + b + 3:y0 + b + 30, x0 + b + 3:x0 + 600 - b - 3]
    assert np.median(inner) < 60
    # Outside the rectangle it is background.
    assert np.median(scan[y0 - 20:y0 - 3, x0:x0 + 600]) < 40


def edge_darkening(scan, plain, box, n=2):
    """How much darker each side's outside edge is than in the plain scan."""
    diff = plain.mean(axis=2) - scan.mean(axis=2)
    (x0, y0), (x1, y1) = box.corners()[0].astype(int), box.corners()[2].astype(int)
    return {
        "top": diff[y0 - n:y0, x0 + 40:x1 - 40].mean(),
        "bottom": diff[y1:y1 + n, x0 + 40:x1 - 40].mean(),
        "left": diff[y0 + 40:y1 - 40, x0 - n:x0].mean(),
        "right": diff[y0 + 40:y1 - 40, x1:x1 + n].mean(),
        "far": diff[y1 + 12:y1 + 16, x0 + 40:x1 - 40].mean(),
    }


def test_shadow_line_on_light_lid():
    # A white print on a light lid: only the shadow separates them.
    specs = [PhotoSpec((4, 4), (6, 4), 0.0, picture=WHITE)]
    with_shadow, boxes = make_scan(specs, canvas_inches=(8, 7), dpi=300, shadow=True)
    without, _ = make_scan(specs, canvas_inches=(8, 7), dpi=300, shadow=False)
    faint, _ = make_scan(specs, canvas_inches=(8, 7), dpi=300, shadow=0.2)
    drop = edge_darkening(with_shadow, without, boxes[0])
    weak = edge_darkening(faint, without, boxes[0])
    sides = ("top", "bottom", "left", "right")
    for side in sides:
        assert drop[side] > 8, side
        assert 0.5 < weak[side] < drop[side] * 0.5, side
    # Stronger on two sides.
    assert drop["bottom"] > drop["top"] * 1.5
    assert drop["right"] > drop["left"] * 1.5
    # Modest contrast and thin: gone 1 mm (12 px at 300 dpi) from the edge.
    assert max(drop[side] for side in sides) < 80
    assert abs(drop["far"]) < 1
    # The print itself is not darkened.
    inside = without.mean(axis=2)[1100:1300, 900:1500] - with_shadow.mean(axis=2)[1100:1300, 900:1500]
    assert np.abs(inside).max() == 0


def test_no_shadow_on_dark_background():
    specs = [PhotoSpec((4, 4), (6, 4), 0.0, picture=WHITE)]
    a, _ = make_scan(specs, dpi=100, background="dark", shadow=True)
    b, _ = make_scan(specs, dpi=100, background="dark", shadow=False)
    assert np.array_equal(a, b)


def test_photo_partly_off_the_canvas():
    specs = [
        PhotoSpec((4.25, 1.2), (6, 4), 2.0, picture=WHITE),  # top cut off
        PhotoSpec((4.25, 7.0), (6, 4), -2.0, picture=WHITE),
    ]
    scan, boxes = make_scan(specs, dpi=100, background="dark")
    assert scan.shape == (1170, 850, 3)
    assert boxes[0].touches_border and not boxes[1].touches_border
    assert boxes[0].corners()[:, 1].min() < 0
    # The cut photo reaches the top row of the scan.
    assert scan[0, 300:550].mean() > 200
    assert boxes[0].height == pytest.approx(400.0)


def test_two_photos_may_touch():
    specs = [
        PhotoSpec((3.0, 3.0), (4, 4), 0.0, picture=WHITE),
        PhotoSpec((6.0, 3.5), (2, 4), 0.0, picture=WHITE),
    ]
    scan, boxes = make_scan(specs, dpi=100, background="dark")
    bright = (scan.mean(axis=2) > 128).astype(np.uint8)
    count, _ = cv2.connectedComponents(bright)
    assert count == 2  # background plus one joined region
    assert len(boxes) == 2


def test_drawn_picture_styles():
    scene = make_picture(600, 400, "scene", seed=1)
    sky = make_picture(600, 400, "sky", seed=1)
    dark = make_picture(600, 400, "dark", seed=1)
    for pic in (scene, sky, dark):
        assert pic.shape == (400, 600, 3) and pic.dtype == np.uint8
    # The sky picture is pale along its top and both sides in its upper half.
    assert sky[:8].mean() > 210
    assert sky[:200, :8].mean() > 200 and sky[:200, -8:].mean() > 200
    # The dark picture is dark, edges included.
    assert dark.mean() < 45
    for strip in (dark[:6], dark[-6:], dark[:, :6], dark[:, -6:]):
        assert strip.mean() < 45
    # The scene has mid tones and real detail.
    assert 60 < scene.mean() < 190 and scene.std() > 25
    assert not np.array_equal(scene, make_picture(600, 400, "scene", seed=2))
    with pytest.raises(ValueError):
        make_picture(10, 10, "nope")


def test_fit_picture_center_crops():
    wide = np.zeros((100, 400, 3), dtype=np.uint8)
    wide[:, 150:250] = 255  # the middle that should survive
    out = fit_picture(wide, 50, 50)
    assert out.shape == (50, 50, 3)
    assert out.mean() > 250
    gray = fit_picture(np.full((30, 20), 90, dtype=np.uint8), 40, 60)
    assert gray.shape == (60, 40, 3) and int(gray[30, 20, 1]) == 90


def test_scrap_and_dust_are_small():
    specs = [PhotoSpec((4.25, 3.0), (6, 4), 3.0)]
    scan, _ = make_scan(specs, dpi=150, seed=2)
    with_scrap = add_paper_scrap(scan, (2.0, 8.0), (0.6, 0.35), angle=30.0, dpi=150, color=(200, 60, 60))
    changed = np.any(with_scrap != scan, axis=2)
    ys, xs = np.nonzero(changed)
    assert changed.sum() > 0.5 * 0.6 * 0.35 * 150 * 150
    assert xs.max() - xs.min() < 1.0 * 150 and ys.max() - ys.min() < 1.0 * 150
    assert abs(xs.mean() - 300) < 5 and abs(ys.mean() - 1200) < 5

    dusty = add_dust_specks(scan, count=40, dpi=150, seed=3)
    changed = np.any(dusty != scan, axis=2).astype(np.uint8)
    assert dusty.shape == scan.shape and dusty.dtype == np.uint8
    count, _, stats, _ = cv2.connectedComponentsWithStats(changed)
    assert count - 1 >= 25
    # Every speck is far below the program's 2 inch minimum.
    assert stats[1:, cv2.CC_STAT_WIDTH].max() < 0.2 * 150
    assert stats[1:, cv2.CC_STAT_HEIGHT].max() < 0.2 * 150
    # The inputs were not changed.
    assert not np.array_equal(dusty, scan)


@pytest.mark.parametrize("background", ["light", "dark"])
def test_side_shadow_lies_outside_the_photo(background):
    spec = PhotoSpec((3.0, 2.5), (4, 3), 3.0)
    pixels, boxes = make_scan([spec], canvas_inches=(6, 5), dpi=150, background=background,
                              seed=4, shadow=False)
    shaded = add_side_shadow(pixels, boxes[0], "bottom", (0.0, 12.0))
    changed = np.abs(shaded.astype(np.int16) - pixels).max(axis=2) > 8
    cover = box_coverage(pixels.shape, boxes[0])
    # Nothing inside the photo changes.
    assert not changed[cover > 0.5].any()
    # A wedge of about 0.5 * 600 * 12 pixels changes. Three quarters of a
    # wedge lie in its wide half, here the right one.
    assert 2500 < changed.sum() < 4500
    ys, xs = np.nonzero(changed)
    assert (xs > boxes[0].center[0]).mean() > 0.6
    assert (ys > boxes[0].center[1]).all()
    # A light lid gets darker, a dark background gets lighter.
    sign = 1 if background == "dark" else -1
    assert sign * (shaded[changed].astype(np.int16) - pixels[changed]).mean() > 8
    with pytest.raises(ValueError):
        add_side_shadow(pixels, boxes[0], "middle")


def test_output_order_rows_then_columns():
    def box(x, y):
        return PhotoBox(center=(x, y), width=600, height=400, angle=0.0)

    # Two in the top row (the right one a bit higher), one below, one more row.
    boxes = [box(900, 280), box(300, 320), box(500, 900), box(200, 1500), box(800, 1450)]
    assert output_order(boxes) == [1, 0, 2, 3, 4]
    assert output_order([]) == []


def test_fast_enough_at_150_dpi():
    specs = [
        PhotoSpec((2.3, 3.3), (4, 6), 1.0),
        PhotoSpec((6.4, 3.3), (4, 6), -1.0, picture="sky"),
        PhotoSpec((4.25, 9.0), (6, 4), 6.0, white_border_inches=0.2, picture="dark"),
    ]
    def reference() -> float:
        """Time a fixed piece of work of about the same kind."""
        rng = np.random.default_rng(0)
        start = time.perf_counter()
        noise = rng.standard_normal((1755, 1275, 3), dtype=np.float32)
        cv2.GaussianBlur(noise, (0, 0), 2.0)
        return time.perf_counter() - start

    make_scan(specs, dpi=150)  # first call pays for imports and caches
    reference()
    scan_times, reference_times = [], []
    for _ in range(3):
        start = time.perf_counter()
        scan, boxes = make_scan(specs, dpi=150)
        scan_times.append(time.perf_counter() - start)
        reference_times.append(reference())
    assert scan.shape == (1755, 1275, 3) and len(boxes) == 3
    # A fixed time limit fails when the machine is busy with other work.
    # So the scan is compared with the reference work, which slows down by
    # the same amount. On its own the scan takes about 0.3 to 0.45 s, which
    # is 3.5 to 4.5 times the reference.
    assert min(scan_times) < 12.0 * min(reference_times)


# ---------------------------------------------------------------------------
# Settings that make a fake scan more like a real white-lid scan
# ---------------------------------------------------------------------------


def _lid_profile(pixels, box, side, dpi, reach_mm=2.0):
    """Mean lid brightness at each pixel step outward from one side of an
    upright print, over the middle half of that side."""
    reach = int(reach_mm / 25.4 * dpi)
    x0, x1 = box.center[0] - box.width / 2, box.center[0] + box.width / 2
    y0, y1 = box.center[1] - box.height / 2, box.center[1] + box.height / 2
    qx, qy = int(box.width / 4), int(box.height / 4)
    gray = pixels.astype(np.float32).mean(axis=2)
    if side == "bottom":
        return gray[int(round(y1)):int(round(y1)) + reach, int(x0) + qx:int(x1) - qx].mean(axis=1)
    if side == "top":
        return gray[int(round(y0)) - reach:int(round(y0)), int(x0) + qx:int(x1) - qx].mean(axis=1)[::-1]
    if side == "right":
        return gray[int(y0) + qy:int(y1) - qy, int(round(x1)):int(round(x1)) + reach].mean(axis=0)
    return gray[int(y0) + qy:int(y1) - qy, int(round(x0)) - reach:int(round(x0))].mean(axis=0)[::-1]


def _shadow_depth(spec, side, dpi, canvas=(4.0, 4.0), **settings):
    """How many levels darker the lid is at each pixel step outward from
    one side of a print, compared with the same scan without any shadow."""
    shaded, boxes = make_scan([spec], canvas_inches=canvas, dpi=dpi, seed=3, **settings)
    plain_spec = PhotoSpec(spec.center_inches, spec.size_inches, spec.angle, picture=spec.picture)
    bare, _ = make_scan([plain_spec], canvas_inches=canvas, dpi=dpi, seed=3,
                        **{**settings, "shadow_sides": {}})
    return _lid_profile(bare, boxes[0], side, dpi) - _lid_profile(shaded, boxes[0], side, dpi)


@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("strong", ["top", "bottom", "left", "right"])
def test_real_shadow_is_strong_on_one_side_and_absent_opposite(dpi, strong):
    """The pattern measured on a real scan: about 45 levels at the paper
    edge of one side, about 0.8 mm wide at any resolution, a weak shadow
    on the two sides next to it and none on the opposite side."""
    from synth import real_shadow
    spec = PhotoSpec((2.0, 2.0), (3.0, 3.0), 0.0, picture="dark")
    opposite = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}[strong]
    px_per_mm = dpi / 25.4
    depth = {side: _shadow_depth(spec, side, dpi, shadow_sides=real_shadow(strong))
             for side in SIDES}
    # Strong side: about 45 levels at the paper edge, gone at 0.8 mm. The
    # first pixel is half a pixel away from the edge, so it is a little less.
    assert 32.0 <= depth[strong][0] <= 46.0, depth[strong][0]
    assert np.all(np.abs(depth[strong][int(math.ceil(0.85 * px_per_mm)):]) < 0.6)
    half = depth[strong][int(0.4 * px_per_mm)]
    assert 5.0 <= half <= 20.0  # still dark halfway through the width
    # Opposite side: no shadow at all.
    assert np.all(np.abs(depth[opposite]) < 0.6)
    # The two sides next to it: weak.
    for side in SIDES:
        if side not in (strong, opposite):
            assert 2.0 <= depth[side][0] <= 12.0, (side, depth[side][0])


def test_shadow_sides_of_one_spec_replace_the_scan_setting():
    plain = PhotoSpec((2.0, 2.0), (3.0, 3.0), 0.0, picture="dark")
    own = PhotoSpec((2.0, 2.0), (3.0, 3.0), 0.0, picture="dark",
                    shadow_sides={"right": (0.3, 1.0)})
    assert abs(_shadow_depth(plain, "right", 150, shadow_sides={})[0]) < 0.6
    assert _shadow_depth(own, "right", 150, shadow_sides={})[0] > 40.0
    assert abs(_shadow_depth(own, "left", 150, shadow_sides={})[0]) < 0.6
    # The thin line of the default shadow is not drawn as well.
    assert abs(_shadow_depth(own, "left", 150)[0]) < 0.6


def test_shadow_of_one_print_does_not_darken_the_print_next_to_it():
    """Shadows lie on the lid. A print closer than the shadow is wide
    covers the part that would fall on it."""
    gap = 0.3 / 25.4
    specs = [PhotoSpec((1.5, 2.0), (2.0, 3.0), 0.0, picture="dark"),
             PhotoSpec((1.5 + 2.0 + gap, 2.0), (2.0, 3.0), 0.0, picture="dark")]
    with_shadow, boxes = make_scan(specs, canvas_inches=(5.0, 4.0), dpi=300,
                                   shadow_sides={"right": (0.3, 1.0)}, seed=2)
    without, _ = make_scan(specs, canvas_inches=(5.0, 4.0), dpi=300, shadow_sides={}, seed=2)
    x0 = int(boxes[1].center[0] - boxes[1].width / 2) + 2
    assert np.array_equal(with_shadow[200:1000, x0:x0 + 200], without[200:1000, x0:x0 + 200])
    # The gap itself is darker.
    assert with_shadow[200:1000, x0 - 4].mean() < without[200:1000, x0 - 4].mean() - 20


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_lid_slope_makes_one_side_darker_by_the_given_levels(side):
    flat, _ = make_scan([], canvas_inches=(4.0, 3.0), dpi=100, seed=5)
    sloped, _ = make_scan([], canvas_inches=(4.0, 3.0), dpi=100, seed=5, lid_slope=(15.0, side))
    change = flat.astype(np.float32).mean(axis=2) - sloped.astype(np.float32).mean(axis=2)
    strips = {"left": (change[:, :8], change[:, -8:]), "right": (change[:, -8:], change[:, :8]),
              "top": (change[:8], change[-8:]), "bottom": (change[-8:], change[:8])}[side]
    assert strips[0].mean() == pytest.approx(15.0, abs=0.6)
    assert strips[1].mean() == pytest.approx(0.0, abs=0.6)
    # A straight ramp: halfway across, half the change.
    middle = change[:, 196:204] if side in ("left", "right") else change[146:154]
    assert middle.mean() == pytest.approx(7.5, abs=0.6)


@pytest.mark.parametrize("dpi", [100, 300])
def test_glass_edge_shadow_fades_over_its_width_in_millimeters(dpi):
    flat, _ = make_scan([], canvas_inches=(3.0, 2.0), dpi=dpi, seed=5)
    shaded, _ = make_scan([], canvas_inches=(3.0, 2.0), dpi=dpi, seed=5,
                          glass_edge_shadow=("top", 12.0, 10.0))
    change = (flat.astype(np.float32) - shaded.astype(np.float32)).mean(axis=(1, 2))
    px_per_mm = dpi / 25.4
    assert change[0] == pytest.approx(12.0, abs=0.7)
    assert change[int(5.0 * px_per_mm)] == pytest.approx(6.0, abs=0.8)
    assert np.all(np.abs(change[int(10.5 * px_per_mm):]) < 0.3)
    # Two edges at once.
    both, _ = make_scan([], canvas_inches=(3.0, 2.0), dpi=dpi, seed=5,
                        glass_edge_shadow=[("top", 12.0, 10.0), ("left", 6.0, 5.0)])
    assert flat[5, 2].mean() - both[5, 2].mean() == pytest.approx(18.0, abs=4.0)


def test_clipped_lid_is_pure_white_and_keeps_only_a_strong_shadow():
    from synth import CLIPPED_LID_LEVEL, real_shadow
    spec = PhotoSpec((2.0, 2.0), (3.0, 3.0), 0.0, picture="dark")
    pixels, boxes = make_scan([spec], canvas_inches=(4.0, 4.0), dpi=300,
                              lid_level=CLIPPED_LID_LEVEL,
                              shadow_sides=real_shadow("bottom", lid_level=CLIPPED_LID_LEVEL))
    corner = pixels[:150, :150]
    assert (corner == 255).mean() > 0.995
    lid_below = _lid_profile(pixels, boxes[0], "bottom", 300)
    assert 255 - lid_below[0] > 15.0      # the strong shadow still shows
    assert 255 - _lid_profile(pixels, boxes[0], "left", 300)[0] < 3.0
    # The usual thin line is mostly clipped away on such a lid.
    thin, boxes = make_scan([spec], canvas_inches=(4.0, 4.0), dpi=300, shadow=0.3,
                            lid_level=CLIPPED_LID_LEVEL)
    assert 255 - _lid_profile(thin, boxes[0], "top", 300)[0] < 2.0


@pytest.mark.parametrize("dpi", [150, 300])
def test_deckled_edge_stays_inside_the_true_box_and_reaches_it(dpi):
    """The paper edge waves inward by up to deckle_mm. Its outermost points
    lie on the true box."""
    spec = PhotoSpec((2.5, 2.0), (3.5, 2.5), 0.0, picture="dark", deckle_mm=1.0)
    pixels, boxes = make_scan([spec], canvas_inches=(5.0, 4.0), dpi=dpi, shadow=False, seed=4)
    paper = pixels.astype(np.float32).mean(axis=2) < 120
    ys, xs = np.nonzero(paper)
    box = boxes[0]
    left, right = box.center[0] - box.width / 2, box.center[0] + box.width / 2
    top, bottom = box.center[1] - box.height / 2, box.center[1] + box.height / 2
    assert xs.min() >= left - 1 and xs.max() <= right + 1
    assert ys.min() >= top - 1 and ys.max() <= bottom + 1
    assert xs.min() <= left + 2 and xs.max() >= right - 2
    assert ys.min() <= top + 2 and ys.max() >= bottom - 2
    # Along the top side the edge moves in and out by about 1 mm.
    first_row = paper[:, int(left) + 20:int(right) - 20].argmax(axis=0) - top
    assert 0.6 * dpi / 25.4 <= first_row.max() <= 1.0 * dpi / 25.4 + 1.5
    straight, _ = make_scan([PhotoSpec((2.5, 2.0), (3.5, 2.5), 0.0, picture="dark")],
                            canvas_inches=(5.0, 4.0), dpi=dpi, shadow=False, seed=4)
    assert not np.array_equal(straight, pixels)


def test_closest_distance_is_the_real_gap_between_tilted_prints():
    from synth import closest_distance_inches
    a = PhotoSpec((2.0, 3.0), (3.5, 5.0), 0.0)
    assert closest_distance_inches(a, PhotoSpec((5.6, 3.0), (3.5, 5.0), 0.0)) == pytest.approx(0.1)
    # A tilt brings one corner of the second print closer.
    tilted = PhotoSpec((5.6, 3.0), (3.5, 5.0), 2.0)
    expected = 0.1 + 1.75 - (1.75 * math.cos(math.radians(2)) + 2.5 * math.sin(math.radians(2)))
    assert closest_distance_inches(a, tilted) == pytest.approx(expected, abs=1e-6)
    assert closest_distance_inches(a, PhotoSpec((5.0, 3.0), (3.5, 5.0), 0.0)) == 0.0
