"""A white lid that is not one even color.

The lid of a real scanner is darker toward one side (weaker lamp, lid not
flat), darker in a soft strip along a scan edge, darker for some
millimeters around each print, tinted, or clipped to pure white in parts.
The program measures the lid level at every place (detect._lid_surface)
and compares each pixel with the level at its own place.

tests/synth.py draws a lid with about 4 levels of slow change. The helper
lid_scan below adds the larger changes.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import synth
from synth import PhotoSpec, make_scan, output_order

from photosplit import detect
from photosplit.detect import detect_photos

MM = 25.4
GLASS = (8.5, 11.7)


def three_prints(border: float = 0.0, pictures=("scene", "sky", "dark")) -> list[PhotoSpec]:
    return [PhotoSpec((4.25, 2.2), (5, 3.5), 2.0, border, picture=pictures[0]),
            PhotoSpec((4.25, 6.4), (6, 4), -3.0, border, picture=pictures[1]),
            PhotoSpec((4.25, 10.2), (3.5, 2.5), 1.0, border, picture=pictures[2])]


def lid_scan(specs, dpi=150, seed=0, lid_level=None, ramp=None, bands=(), halo=None,
             tint=None, vignette=None, shadow=True, canvas=GLASS):
    """A fake scan on a light lid that is not even.

    ramp: (levels, "x" or "y"). The lid gets darker by that many levels
        from one side of the scan to the other.
    bands: (edge, depth in mm, levels) each. A soft dark strip along a scan
        edge that fades out over about that depth.
    halo: (width in mm, levels). The lid is darker by that many levels at
        each print and fades back to its own level over that width.
    tint: levels added to the three channels of the lid.
    vignette: levels. The lid is darker toward the left and the right scan
        edge, over 20 mm.
    """
    make_background, draw_shadow = synth.make_background, synth._draw_shadow

    def background(width_px, height_px, background="light", seed=0, lid_level=None):
        out = make_background(width_px, height_px, background, seed, lid_level)
        h, w = out.shape[:2]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        if ramp is not None:
            out -= ramp[0] * (x if ramp[1] == "x" else y)
        if tint is not None:
            out += np.array(tint, np.float32)[None, None, :]
        if vignette is not None:
            mm = np.minimum(x, 1.0 - x) * w / dpi * MM
            out -= vignette * np.clip(1.0 - mm / 20.0, 0.0, 1.0) ** 2
        for edge, depth_mm, levels in bands:
            along = np.arange(h if edge in ("top", "bottom") else w, dtype=np.float32) + 0.5
            if edge in ("bottom", "right"):
                along = along[::-1]
            fade = levels * np.exp(-along / (depth_mm * dpi / MM / 2.0))
            out -= fade[:, None, None] if edge in ("top", "bottom") else fade[None, :, None]
        return out

    def shadow_with_halo(canvas_px, cx, cy, w, h, angle, dpi_, strength):
        width_mm, levels = halo
        wide = width_mm * dpi_ / MM
        found = synth._local_coords(canvas_px.shape, cx, cy, w, h, angle, wide + 2)
        if found is not None:
            rows, cols, u, v = found
            out_u = np.maximum(np.abs(u) - w / 2, 0)
            out_v = np.maximum(np.abs(v) - h / 2, 0)
            fall = np.clip(1.0 - np.sqrt(out_u * out_u + out_v * out_v) / wide, 0.0, 1.0)
            canvas_px[rows, cols] -= (levels * fall * fall)[:, :, None]
        draw_shadow(canvas_px, cx, cy, w, h, angle, dpi_, strength)

    synth.make_background = background
    if halo is not None:
        synth._draw_shadow = shadow_with_halo
    try:
        return make_scan(specs, canvas, dpi, "light", seed, shadow=shadow, lid_level=lid_level)
    finally:
        synth.make_background, synth._draw_shadow = make_background, draw_shadow


def worst_mm(result, truth, dpi) -> float:
    """Largest corner distance between the found and the true boxes, in mm."""
    assert len(result.photos) == len(truth), [p.doubts for p in result.photos] + result.doubts
    return max(float(np.linalg.norm(found.corners() - truth[index].corners(), axis=1).max())
               for found, index in zip(result.photos, output_order(truth))) / dpi * MM


def lid_parts(pixels, dpi):
    """(working copy, background color, spread, band) as _detect measures them."""
    work = detect._working_copy(pixels, float(dpi))
    return (work, *detect._lid_band(work, detect._work_dpi(float(dpi))))


def bare_lid(truth, shape, dpi, margin_mm=3.0) -> np.ndarray:
    """Working-copy mask of the lid further than margin_mm from every print."""
    h, w = shape[:2]
    scale = min(detect.WORK_DPI, dpi) / dpi
    photo = np.zeros((int(round(h * scale)), int(round(w * scale))), np.uint8)
    for box in truth:
        cv2.fillPoly(photo, [np.round(box.corners() * scale).astype(np.int32)], 1)
    grow = int(round(margin_mm * dpi * scale / MM))
    return cv2.dilate(photo, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) == 0


def marked_share_of_bare_lid(pixels, truth, dpi) -> float:
    work, bg, spread, band = lid_parts(pixels, dpi)
    work_dpi = detect._work_dpi(float(dpi))
    surface, _ = detect._lid_surface(work, bg, spread, band, work_dpi)
    marked, _ = detect._marks(work, surface, spread, band, work_dpi)
    lid = bare_lid(truth, pixels.shape, dpi)[:marked.shape[0], :marked.shape[1]]
    return float((marked[:lid.shape[0], :lid.shape[1]][lid] > 0).mean())


# A lid that gets darker from one side to the other.

@pytest.mark.parametrize("levels", [15, 25, 40])
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize(("dpi", "lid_level"), [(150, None), (300, None), (150, 250), (150, 225)])
def test_ramp_across_the_lid_does_not_change_the_result(levels, axis, dpi, lid_level):
    pixels, truth = lid_scan(three_prints(), dpi, seed=1, lid_level=lid_level, ramp=(levels, axis))
    result = detect_photos(pixels, dpi)
    assert worst_mm(result, truth, dpi) <= 1.0
    assert not result.doubtful


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("seed", [2, 3, 4])
def test_ramp_with_white_borders_and_no_resolution(known, seed):
    pixels, truth = lid_scan(three_prints(border=0.15), 150, seed=seed, ramp=(25, "x"))
    result = detect_photos(pixels, 150 if known else None)
    assert worst_mm(result, truth, 150) <= 1.0
    assert not result.doubtful


@pytest.mark.parametrize("levels", [0, 15, 40])
def test_ramp_leaves_no_bare_lid_marked(levels):
    pixels, truth = lid_scan(three_prints(), 150, seed=5, ramp=(levels, "x") if levels else None)
    assert marked_share_of_bare_lid(pixels, truth, 150) < 0.002


def test_spread_of_the_lid_does_not_grow_with_a_ramp():
    flat, _ = lid_scan(three_prints(), 150, seed=6)
    sloped, _ = lid_scan(three_prints(), 150, seed=6, ramp=(40, "y"))
    spread_flat = lid_parts(flat, 150)[2]
    _, _, spread_sloped, band = lid_parts(sloped, 150)
    assert spread_sloped <= spread_flat + 0.5
    # Lines of all four scan edges belong to the lid.
    h, w = band.shape
    rows, cols = band.all(axis=1), band.all(axis=0)
    assert rows[:h // 2].any() and rows[h // 2:].any()
    assert cols[:w // 2].any() and cols[w // 2:].any()


# Soft dark strips along the scan edges, and a lid darker toward two edges.

@pytest.mark.parametrize("bands", [
    (("left", 5, 20),),
    (("top", 12, 40),),
    (("top", 8, 30), ("left", 8, 30)),
    (("bottom", 15, 50), ("right", 15, 50)),
])
@pytest.mark.parametrize("dpi", [150, 300])
def test_soft_strip_along_a_scan_edge(bands, dpi):
    pixels, truth = lid_scan(three_prints(), dpi, seed=2, bands=bands)
    result = detect_photos(pixels, dpi)
    assert worst_mm(result, truth, dpi) <= 1.0
    # The lowest print lies 6 mm from the bottom scan edge. A strip of 50
    # levels is steep enough there to count as a scanner bar, and the
    # print next to a bar gets the doubt that it touches the border.
    deep = max(levels for _, _, levels in bands) >= 50
    for photo in result.photos:
        assert set(photo.doubts) <= ({detect.DOUBT_TOUCHES_BORDER} if deep else set())


@pytest.mark.parametrize("levels", [12, 20, 30])
def test_lid_darker_toward_the_left_and_right_edge(levels):
    pixels, truth = lid_scan(three_prints(), 150, seed=3, vignette=levels)
    result = detect_photos(pixels, 150)
    assert worst_mm(result, truth, 150) <= 1.0
    assert not result.doubtful


# A lid that is darker around each print.

@pytest.mark.parametrize(("width_mm", "levels"), [(8, 16), (12, 16), (12, 23)])
@pytest.mark.parametrize("dpi", [150, 300])
def test_prints_7_mm_apart_with_a_dark_halo_are_not_joined(width_mm, levels, dpi):
    gap = 7.0 / MM
    specs = [PhotoSpec((2.4, 3.2), (3.5, 5), 0.0, picture="scene"),
             PhotoSpec((2.4 + 3.5 + gap, 3.2), (3.5, 5), 0.0, picture="dark"),
             PhotoSpec((3.65, 5.7 + gap + 2.0), (6, 4), 0.0, picture="scene")]
    pixels, truth = lid_scan(specs, dpi, seed=4, halo=(width_mm, levels))
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 3
    # The halo itself can move a side a little. It must not attach lid.
    assert worst_mm(result, truth, dpi) <= 2.5
    assert marked_share_of_bare_lid(pixels, truth, dpi) < 0.01


# A tinted lid and a lid clipped to pure white in parts.

@pytest.mark.parametrize("tint", [(0, -6, -25), (-12, -6, 0), (-8, 0, -8)])
@pytest.mark.parametrize("ramp", [None, (25, "x")])
def test_tinted_lid(tint, ramp):
    pixels, truth = lid_scan(three_prints(), 150, seed=1, tint=tint, ramp=ramp)
    result = detect_photos(pixels, 150)
    assert worst_mm(result, truth, 150) <= 1.0
    assert not result.doubtful


def partly_clipped(seed: int, dpi: int = 300):
    """A lid whose brighter parts are pure white and whose rest is a few levels lower."""
    specs = [PhotoSpec((2.3, 3.2), (3.5, 5), 1.5, picture="scene"),
             PhotoSpec((6.3, 3.4), (3.5, 5), -2.0, picture="dark"),
             PhotoSpec((4.2, 8.8), (6, 4), 2.5, picture="scene")]
    pixels, truth = lid_scan(specs, dpi, seed=seed, lid_level=236)
    # The scanner software puts the white point 3 levels under the lid.
    clipped = np.clip(pixels.astype(np.float32) * (255.0 / 233.0) + 0.5, 0, 255).astype(np.uint8)
    return clipped, truth


@pytest.mark.parametrize("seed", [6, 7, 8, 9])
def test_partly_clipped_lid(seed):
    pixels, truth = partly_clipped(seed)
    lid = bare_lid(truth, pixels.shape, 300)
    small = cv2.resize(pixels, (lid.shape[1], lid.shape[0]), interpolation=cv2.INTER_NEAREST)
    share = float((small[:, :, 0] == 255)[lid].mean())
    assert 0.2 < share < 0.95, share
    assert marked_share_of_bare_lid(pixels, truth, 300) < 0.002
    result = detect_photos(pixels, 300)
    assert worst_mm(result, truth, 300) <= 1.0
    assert not result.doubtful


# Dark prints along two scan edges.

@pytest.mark.parametrize("dpi", [150, 300])
def test_dark_prints_over_the_top_and_left_edges_do_not_make_the_lid_dark(dpi):
    # Two prints with the same dark tone cover more than half of the top
    # and of the left scan edge. The band then holds as many dark lines
    # as white ones.
    dark = np.full((40, 60, 3), (38, 36, 40), np.uint8)
    canvas = (8.5, 11.0)
    specs = [PhotoSpec((2.9, 1.9), (6, 4), 0.0, picture=dark),
             PhotoSpec((1.9, 7.1), (4, 6), 0.0, picture=dark)]
    pixels, truth = make_scan(specs, canvas, dpi, "light", seed=2)
    work, bg, _, _ = lid_parts(pixels, dpi)
    assert float(bg.mean()) > 200
    result = detect_photos(pixels, dpi)
    assert not result.background_is_dark
    assert len(result.photos) == 2


# The lid level is not followed into a picture.

@pytest.mark.parametrize("side", ["top", "left", "right", "bottom"])
@pytest.mark.parametrize("shadow", [0.0, 0.5])
def test_lid_level_is_not_followed_into_a_picture_with_a_lid_colored_side(side, shadow):
    # The picture fades to the lid color on one side, and the print has
    # little or no shadow line. The way from the lid into the pale sky is
    # smooth. The sky must stay marked.
    specs = [PhotoSpec((4.25, 3.5), (6, 4), 2.0, picture="sky", lid_edge=side)]
    pixels, truth = make_scan(specs, GLASS, 150, "light", seed=3, shadow=shadow)
    work, bg, spread, band = lid_parts(pixels, 150)
    surface, plane = detect._lid_surface(work, bg, spread, band, 100.0)
    inside = ~bare_lid(truth, pixels.shape, 150, margin_mm=0.0)[:work.shape[0], :work.shape[1]]
    inner = cv2.erode(inside.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # Under the print the level is the one of the lid around it.
    assert float(np.abs(surface - plane).max(axis=2)[inner].max()) <= 6.0
    flat, _ = detect._marks(work, plane, spread, band, 100.0)
    followed, _ = detect._marks(work, surface, spread, band, 100.0)
    assert (followed[inner] > 0).sum() >= 0.97 * (flat[inner] > 0).sum()


@pytest.mark.parametrize("ramp", [None, (25, "x"), (25, "y")])
def test_pale_sky_print_keeps_its_edges(ramp):
    specs = [PhotoSpec((4.25, 3.0), (6, 4), 1.5, picture="sky"),
             PhotoSpec((4.25, 8.0), (6, 4), -2.0, picture="sky")]
    pixels, truth = lid_scan(specs, 300, seed=7, ramp=ramp)
    result = detect_photos(pixels, 300)
    assert worst_mm(result, truth, 300) <= 1.0
    assert not result.doubtful


# The gap search compares with the lid level at each place too.

@pytest.mark.parametrize("levels", [12, 20])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_lid_darker_toward_two_edges_is_still_the_lid_for_the_gap_search(levels, seed):
    # The band along the scan edges is not one even color. It is still
    # the lid: the gap search must not take another color for the lid.
    pixels, truth = lid_scan(three_prints(), 150, seed=seed, vignette=levels)
    gaps = detect._find_gaps(pixels, 150.0)
    assert gaps is None or not gaps.other_lid
    result = detect_photos(pixels, 150)
    assert worst_mm(result, truth, 150) <= 1.0
    assert not result.doubtful


def test_band_noise_ignores_a_slow_change_of_the_lid():
    flat, _ = lid_scan(three_prints(), 150, seed=2)
    uneven, _ = lid_scan(three_prints(), 150, seed=2, vignette=20, ramp=(25, "y"))
    noise = []
    for pixels in (flat, uneven):
        work, _, _, band = lid_parts(pixels, 150)
        noise.append(detect._band_noise(work, band, 100.0))
    assert noise[1] <= noise[0] + 0.5
    assert noise[1] <= detect.GAP_BAND_SURE_SPREAD / 2


@pytest.mark.parametrize("gap_mm", [1.0, 2.0])
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_pair_with_the_lid_darker_along_the_gap(gap_mm, seed, axis):
    # Two 3.5x5 prints next to each other have the outline of a 5x7. The
    # lid gets 25 levels darker along the gap between them, so the gap is
    # not one lid color from end to end.
    gap = gap_mm / MM
    if axis == "x":
        specs = [PhotoSpec((4.25, 3.0), (5, 3.5), 0.0, picture="scene"),
                 PhotoSpec((4.25, 6.5 + gap), (5, 3.5), 0.0, picture="dark")]
    else:
        specs = [PhotoSpec((2.5, 4.0), (3.5, 5), 0.0, picture="scene"),
                 PhotoSpec((6.0 + gap, 4.0), (3.5, 5), 0.0, picture="dark")]
    pixels, truth = lid_scan(specs, 150, seed=seed, ramp=(25, axis))
    result = detect_photos(pixels, 150)
    assert worst_mm(result, truth, 150) <= 1.0
