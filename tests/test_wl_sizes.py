"""White lid: a side of a print that has the lid color, for every print size.

The scans here differ from the usual fake scans in two ways. The shadow
line is drawn on chosen sides only, as on real scans, where the side
toward the lamp has none. And the prints have sizes other than 4x6 and
5x7, or a size that is in no list.
"""

import math

import numpy as np
import pytest

import synth
from photosplit import detect
from photosplit.detect import detect_photos
from judge import judge
from synth import PhotoSpec, add_band, lid_color, make_picture, make_scan

MM = 25.4
LID = 240


def shade(pixels: np.ndarray, box, dpi: float, sides: dict) -> np.ndarray:
    """Darken the lid outside chosen sides of a print, in place.

    sides: {side name: (width in mm, depth as a share of the brightness)}.
    The shadow is darkest at the paper edge and fades out over the width.
    """
    if not sides:
        return pixels
    pad = max(width for width, _ in sides.values()) * dpi / MM + 2
    rows, cols, u, v = synth._local_coords(pixels.shape, box.center[0], box.center[1],
                                           box.width, box.height, box.angle, pad)
    out_u = np.maximum(np.abs(u) - box.width / 2, 0.0)
    out_v = np.maximum(np.abs(v) - box.height / 2, 0.0)
    factor = np.ones(np.broadcast(u, v).shape, np.float32)
    for name, (width_mm, depth) in sides.items():
        width = max(width_mm * dpi / MM, 0.5)
        if name in ("top", "bottom"):
            d = np.where(((v < 0) == (name == "top")) & (out_v > 0), out_v, 1e9) + 0 * u
            d = np.sqrt(d * d + out_u * out_u)
        else:
            d = np.where(((u < 0) == (name == "left")) & (out_u > 0), out_u, 1e9) + 0 * v
            d = np.sqrt(d * d + out_v * out_v)
        fall = np.clip(1.0 - d / width, 0.0, 1.0)
        factor = np.minimum(factor, 1.0 - depth * fall * fall)
    region = pixels[rows, cols].astype(np.float32) * factor[:, :, None]
    pixels[rows, cols] = np.clip(region + 0.5, 0, 255).astype(np.uint8)
    return pixels


# Shadow as on the real scans: strong on one side, weak on the two sides
# next to it, none on the opposite side.
def real_shadow(none_on: str) -> dict:
    opposite = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}[none_on]
    beside = [s for s in synth.SIDES if s not in (none_on, opposite)]
    return {opposite: (0.8, 0.30), beside[0]: (0.4, 0.08), beside[1]: (0.4, 0.08)}


def tile(size, dpi, seed, band=None, border_mm=0.0, paper_delta=0):
    """Face of a print: a drawn picture, with a band or a white border.

    band: None or (side, depth in mm, levels the band differs from the lid).
    The border paper differs from the lid by paper_delta levels.
    """
    rng = np.random.default_rng([seed, 9])
    lid = np.array(lid_color("light", LID))
    tw, th = int(round(size[0] * dpi)), int(round(size[1] * dpi))
    border = int(round(border_mm / MM * dpi))
    inner = make_picture(tw - 2 * border, th - 2 * border, "scene", seed)
    if band is not None:
        side, depth, delta = band
        inner = add_band(inner, side, "straight", depth, dpi, np.clip(lid + delta, 0, 255), rng)
    if border == 0:
        return inner
    out = np.empty((th, tw, 3), np.float32)
    out[:] = np.clip(lid + paper_delta, 0, 255)
    out += rng.standard_normal((th, tw, 1)).astype(np.float32)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    out[border:border + inner.shape[0], border:border + inner.shape[1]] = inner
    return out


def one_print(size, dpi, seed=0, angle=1.0, shadow=0.0, sides=None, **face):
    """Scan with one print. shadow: strength of the usual shadow on all sides.

    sides: shadow on chosen sides, see shade(). Returns (pixels, true box).
    """
    canvas = (size[0] + 2.2, size[1] + 2.2)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle,
                     picture=tile(size, dpi, seed, **face))
    pixels, truth = make_scan([spec], canvas, dpi, "light", seed, shadow=shadow, lid_level=LID)
    if sides:
        pixels = shade(pixels, truth[0], dpi, sides)
    return pixels, truth[0]


def side_errors_mm(found, true, dpi) -> list[float]:
    """Error of each side in mm: top, bottom, left, right. Minus cuts into the print."""
    a = math.radians(true.angle)
    c, s = math.cos(a), math.sin(a)
    pts = found.corners() - np.array(true.center)
    u = pts[:, 0] * c + pts[:, 1] * s
    v = -pts[:, 0] * s + pts[:, 1] * c
    hw, hh = true.width / 2, true.height / 2

    def worst(values):
        return float(values[np.argmax(np.abs(values))]) / dpi * MM

    return [worst(-v[[0, 1]] - hh), worst(v[[2, 3]] - hh), worst(-u[[3, 0]] - hw),
            worst(u[[1, 2]] - hw)]


def assert_whole(result, true, dpi, limit_mm=1.0):
    assert len(result.photos) == 1, [p.doubts for p in result.photos]
    errors = side_errors_mm(result.photos[0], true, dpi)
    assert max(abs(e) for e in errors) <= limit_mm, (errors, result.photos[0].doubts)


OTHER_SIZES = [(2.5, 3.5), (3, 4), (3.5, 3.5), (3.5, 5), (3, 5), (4, 5)]


# ---------------------------------------------------------------------------
# One list of print sizes
# ---------------------------------------------------------------------------


def test_light_lid_knows_every_listed_size_and_dark_keeps_the_four():
    light = {name for name, _, _ in detect._recovery_sizes(dark=False)}
    assert {"4x6", "5x7", "10x15 cm", "13x18 cm", "3.5x5", "2.5x3.5", "3.5x3.5", "3x4", "3x5",
            "4x4", "4x5", "5x5", "9x13 cm", "8x10"} <= light
    assert detect._recovery_sizes(dark=True) == list(detect.CUT_PRINT_SIZES)


@pytest.mark.parametrize("size", OTHER_SIZES + [(8, 10)])
@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_box_short_of_another_listed_size_is_a_candidate(size, dpi):
    short, long = size
    for cut_mm in (6.0, 15.0):
        kept = long - cut_mm / MM
        for w, h, pair in ((short, kept, (0, 1)), (kept, short, (2, 3))):
            found = detect._print_shortfalls(w * dpi, h * dpi, dpi, dark=False)
            assert found and found[0][1] == pair, (size, cut_mm, found)
            names = [name for _, _, name in found]
            assert detect._size_name(short, long) in names, (size, cut_mm, found)
            # On a dark background the rule knows 4x6 and 5x7 alone, as before.
            assert detect._print_shortfalls(w * dpi, h * dpi, dpi) == \
                detect._print_shortfalls(w * dpi, h * dpi, dpi, dark=True)


def test_whole_listed_print_is_not_short_by_more_than_the_limit():
    dpi = 300.0
    for _, short, long in detect._recovery_sizes(dark=False):
        assert detect._is_whole_print(short * dpi, long * dpi, dpi)
        for _, _, name in detect._print_shortfalls(short * dpi, long * dpi, dpi, dark=False):
            other = {n: (s, l) for n, s, l in detect._recovery_sizes(dark=False)}[name]
            missing = max(other[0] - short, other[1] - long)
            assert missing <= detect.CUT_MAX_INCHES, (short, long, name)


def test_size_is_learned_from_the_other_prints():
    dpi = 300.0
    odd = (3.25 * dpi, 4.25 * dpi)
    sizes = [odd, (odd[1] + 3, odd[0]), (odd[0], odd[1] - 200), None]
    learned = detect._learned_sizes(sizes, 2, dpi)
    assert len(learned) == 1 and learned[0][2] == 2
    assert learned[0][0] == pytest.approx(3.25, abs=0.02)
    assert learned[0][1] == pytest.approx(4.25, abs=0.02)
    found = detect._print_shortfalls(odd[0], odd[1] - 200, dpi, dark=False, learned=learned)
    assert found[0][1] == (0, 1) and found[0][0] == pytest.approx(200.0, abs=4.0)
    assert found[0][2] == "3.25x4.25"
    # One other print of that size is not enough to move a side.
    alone = detect._learned_sizes(sizes[:1] + sizes[2:], 1, dpi)
    assert alone[0][2] == 1
    assert detect._print_shortfalls(odd[0], odd[1] - 200, dpi, dark=False, learned=alone) == []
    # It is enough to take a box of that size for a whole print.
    assert detect._is_whole_print(odd[0], odd[1], dpi, False, alone)
    assert not detect._is_whole_print(odd[0], odd[1], dpi, False, ())
    # A size that the other prints agree on counts for more than a listed one.
    stack = [(5 * dpi, 3.5 * dpi), (5 * dpi, 3.5 * dpi)]
    learned = detect._learned_sizes(stack + [(5 * dpi, 2.7 * dpi)], 2, dpi)
    found = detect._print_shortfalls(5 * dpi, 2.7 * dpi, dpi, dark=False, learned=learned)
    assert [name for _, _, name in found] == ["3.5x5"]


# ---------------------------------------------------------------------------
# A lid-colored band on prints of other sizes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", OTHER_SIZES)
@pytest.mark.parametrize("dpi, shadow", [(150, 0.5), (300, 0.2), (300, 0.5)])
def test_band_on_other_listed_sizes_with_a_faint_shadow(size, dpi, shadow):
    """A 3.5x5 print with a pale band is found whole, like a 4x6 print."""
    seed = int(size[0] * 10 + size[1] + dpi)
    side = synth.SIDES[seed % 4]
    upright = size if side in ("top", "bottom") else (size[1], size[0])
    pixels, true = one_print(upright, dpi, seed, shadow=shadow, band=(side, 15.0, -4))
    result = detect_photos(pixels, dpi)
    assert_whole(result, true, dpi)
    assert not result.doubtful, result.photos[0].doubts


@pytest.mark.parametrize("size", OTHER_SIZES)
@pytest.mark.parametrize("side", synth.SIDES)
def test_band_on_the_side_without_a_shadow(size, side):
    """Shadow on three sides only. The band side shows its paper as a faint step."""
    dpi = 300
    upright = size if side in ("top", "bottom") else (size[1], size[0])
    pixels, true = one_print(upright, dpi, seed=7, sides=real_shadow(side),
                             band=(side, 12.0, -4))
    result = detect_photos(pixels, dpi)
    assert_whole(result, true, dpi)
    assert not result.doubtful, result.photos[0].doubts


@pytest.mark.parametrize("size", [(3.25, 4.25), (2.8, 4.4), (4.4, 6.4)])
@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_band_on_a_print_of_no_listed_size(size, dpi):
    """No print size helps here. The paper edge further out is found as a line."""
    side = synth.SIDES[dpi // 150 % 4]
    upright = size if side in ("top", "bottom") else (size[1], size[0])
    pixels, true = one_print(upright, dpi, seed=3, sides=real_shadow(side),
                             band=(side, 15.0, -4))
    result = detect_photos(pixels, dpi)
    assert_whole(result, true, dpi)
    assert not result.doubtful, result.photos[0].doubts
    if dpi == 300:
        # At 600 dpi the search close to the box finds the edge by itself.
        assert any("paper edge found further out" in w for w in result.photos[0].warnings)


def test_band_without_resolution_is_found_as_a_line():
    size, dpi = (4.25, 3.25), 300
    pixels, true = one_print(size, dpi, seed=5, sides=real_shadow("left"), band=("left", 15.0, -4))
    result = detect_photos(pixels, None)
    assert_whole(result, true, dpi)


def test_stack_of_one_odd_size_gives_the_size_of_the_cut_print():
    """Three prints of 3.7x5.6 inches. One has a band that shows no line."""
    dpi = 150
    size = (5.6, 3.7)
    canvas = (8.0, 13.5)
    lid = np.array(lid_color("light", LID))
    specs = []
    for i in range(3):
        picture = make_picture(int(size[0] * dpi), int(size[1] * dpi), "scene", 20 + i)
        if i == 1:
            picture = add_band(picture, "top", "straight", 18.0, dpi, lid,
                               np.random.default_rng(1))
        specs.append(PhotoSpec((4.0, 2.4 + i * 4.3), size, 0.5 * (i - 1), picture=picture))
    pixels, truth = make_scan(specs, canvas, dpi, "light", 4, shadow=0.0, lid_level=LID)
    for box in truth:
        # Shadow on the left and right only: nothing marks the top paper edge.
        pixels = shade(pixels, box, dpi, {"left": (0.8, 0.25), "right": (0.5, 0.12)})
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 3
    middle = min(result.photos, key=lambda p: abs(p.center[1] - truth[1].center[1]))
    errors = side_errors_mm(middle, truth[1], dpi)
    assert max(abs(e) for e in errors) <= 1.0, (errors, middle.doubts, middle.warnings)
    # The two other prints agree on the size, so the middle one is no
    # longer doubtful once it has that size.
    assert middle.doubts == [], middle.doubts
    # Alone, a print of this size is doubtful: it is a little smaller than
    # 4x6 in both directions. Each of the outer prints has only one other
    # print of its size (the middle one was short when the sizes were
    # compared), and two 4x6 prints that were both cut short agree in the
    # same way. So they may keep that doubt.
    for photo in result.photos:
        if photo is not middle:
            assert all("smaller than a 4x6" in d for d in photo.doubts), photo.doubts


# ---------------------------------------------------------------------------
# Nothing changes for prints that are whole
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", OTHER_SIZES + [(3.25, 4.25), (4.4, 6.4), (4, 6)])
@pytest.mark.parametrize("none_on", ["top", "right"])
def test_whole_print_with_a_shadowless_side_stays_as_it_is(size, none_on):
    dpi = 300
    pixels, true = one_print(size, dpi, seed=11, sides=real_shadow(none_on))
    result = detect_photos(pixels, dpi)
    assert_whole(result, true, dpi, limit_mm=0.5)
    assert not result.doubtful, result.photos[0].doubts
    assert not any("extended" in w for w in result.photos[0].warnings)


def test_line_on_the_lid_that_runs_past_the_print_is_not_its_paper_edge():
    """A faint line across the whole scan, parallel to a side without shadow."""
    dpi = 300
    pixels, true = one_print((4.25, 3.25), dpi, seed=2, angle=0.0, sides=real_shadow("top"))
    y = int(true.center[1] - true.height / 2 - 8.0 / MM * dpi)
    pixels[y:y + 3] = np.clip(pixels[y:y + 3].astype(np.int16) - 5, 0, 255).astype(np.uint8)
    result = detect_photos(pixels, dpi)
    assert_whole(result, true, dpi, limit_mm=0.5)
    assert not any("extended" in w for w in result.photos[0].warnings)


# ---------------------------------------------------------------------------
# White border: the same width on every side
# ---------------------------------------------------------------------------


def test_border_width_is_measured_on_each_side():
    dpi = 300
    pixels, true = one_print((3.5, 5), dpi, seed=1, angle=0.0, shadow=1.0, border_mm=4.0,
                             paper_delta=-6)
    frames = detect._side_frames(true.center, true.width, true.height, true.angle)
    widths = [detect._border_width(pixels, frame, dpi) / dpi * MM for frame in frames]
    assert widths == pytest.approx([4.0] * 4, abs=0.3)
    # A print without a border shows none.
    pixels, true = one_print((3.5, 5), dpi, seed=1, angle=0.0, shadow=1.0)
    frames = detect._side_frames(true.center, true.width, true.height, true.angle)
    assert [detect._border_width(pixels, frame, dpi) for frame in frames] == [0.0] * 4


@pytest.mark.parametrize("size", [(3.5, 5), (2.5, 3.5), (3.25, 4.25), (4, 6)])
@pytest.mark.parametrize("border_mm", [3.0, 6.0])
@pytest.mark.parametrize("none_on", ["bottom", "left"])
def test_border_on_the_side_without_a_shadow_is_kept(size, border_mm, none_on):
    """Paper as light as the lid: the border on the shadowless side shows no line."""
    dpi = 300
    pixels, true = one_print(size, dpi, seed=6, sides=real_shadow(none_on), border_mm=border_mm,
                             paper_delta=0)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    errors = side_errors_mm(result.photos[0], true, dpi)
    # Never cut with no doubt.
    assert max(abs(e) for e in errors) <= 1.0 or result.doubtful, errors
    assert max(abs(e) for e in errors) <= 1.0, (errors, result.photos[0].doubts)
    assert not result.doubtful, result.photos[0].doubts


@pytest.mark.parametrize("size", [(5, 7), (4, 6), (3.5, 5)])
def test_missing_length_is_not_given_to_one_side_of_a_bordered_print(size):
    """No shadow at all. Left and right borders are found, top and bottom are not.

    The box must not come back shifted, with the top border cut and bare
    lid added below, and no doubt.
    """
    dpi = 300
    pixels, true = one_print(size, dpi, seed=8, angle=0.5, border_mm=6.0, paper_delta=-3)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    errors = side_errors_mm(result.photos[0], true, dpi)
    assert max(abs(e) for e in errors) <= 1.0 or result.doubtful, errors
    assert max(errors) <= 1.0, errors


# ---------------------------------------------------------------------------
# A shadow wider than a millimeter
# ---------------------------------------------------------------------------


def rim_print(size, dpi, seed, rim_mm, sides, shadow_mm, depth, angle=1.0):
    """A print whose picture has a pale rim of the lid color on chosen sides.

    The print casts a soft shadow shadow_mm wide on every side.
    """
    lid = np.array(lid_color("light", LID))
    rng = np.random.default_rng([seed, 5])
    picture = make_picture(int(round(size[0] * dpi)), int(round(size[1] * dpi)), "scene", seed)
    for side in sides:
        picture = add_band(picture, side, "straight", rim_mm, dpi, lid + 2, rng)
    canvas = (size[0] + 2.2, size[1] + 2.2)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, angle, picture=picture)
    pixels, truth = make_scan([spec], canvas, dpi, "light", seed, shadow=0.0, lid_level=LID)
    pixels = shade(pixels, truth[0], dpi, {s: (shadow_mm, depth) for s in synth.SIDES})
    return pixels, truth[0]


@pytest.mark.parametrize("dpi", [300, 600])
@pytest.mark.parametrize("shadow_mm, depth", [(2.0, 0.12), (3.0, 0.3)])
@pytest.mark.parametrize("rim_mm", [0.8, 1.2])
def test_pale_rim_inside_a_wide_shadow_is_kept(dpi, shadow_mm, depth, rim_mm):
    """The outer end of a wide shadow is no paper edge, and the rim is part of the print."""
    pixels, true = rim_print((5.0, 3.5), dpi, 4, rim_mm, ("left", "right"), shadow_mm, depth)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    errors = side_errors_mm(result.photos[0], true, dpi)
    # Neither lid added nor rim lost. A wide shadow alone can give a doubt
    # from the edge search, which is not judged here.
    assert max(abs(e) for e in errors) <= 0.5, (errors, result.photos[0].warnings)


@pytest.mark.parametrize("dpi", [300, 600])
def test_wide_shadow_alone_moves_no_side(dpi):
    """A print with no pale rim and a wide shadow: the box stays on the paper edge."""
    pixels, true = rim_print((5.0, 3.5), dpi, 4, 0.0, (), 2.5, 0.25)
    result = detect_photos(pixels, dpi)
    assert_whole(result, true, dpi, limit_mm=0.5)
    assert not any("extended" in w for w in result.photos[0].warnings)


# ---------------------------------------------------------------------------
# A white border lost on all four sides
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(3.5, 5), (3, 5), (4, 4), (9 / 2.54, 13 / 2.54)])
@pytest.mark.parametrize("dpi", [150, 300])
@pytest.mark.parametrize("paper_delta", [-5, 0])
def test_border_lost_on_every_side_is_found_or_doubtful(size, dpi, paper_delta):
    """No shadow at all, and paper about as light as the lid.

    The box ends at the picture on all four sides. It is short of the
    print size by twice the border in both directions. A faint paper edge
    outside one side gives the border width. Without one, a doubt.
    """
    pixels, true = one_print(size, dpi, seed=12, angle=1.0, border_mm=2.5,
                             paper_delta=paper_delta)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    errors = side_errors_mm(result.photos[0], true, dpi)
    assert max(abs(e) for e in errors) <= 1.0 or result.doubtful, errors


def lid_profile_scan(dpi, outside, rim_mm=0.0):
    """A scan of one dark box on a lid of 240, with a chosen profile left of it.

    outside(d) gives how much darker than the lid the lid is at d mm left
    of the paper edge. A rim of lid color rim_mm wide lies inside the paper
    edge, so the box side lies rim_mm to the right of it.
    Returns (pixels, label image, frame of the left side of the box).
    """
    px_mm = dpi / MM
    h, w = int(60 * px_mm), int(60 * px_mm)
    pixels = np.full((h, w, 3), 240.0, np.float32)
    edge = int(20 * px_mm)
    side = edge + int(round(rim_mm * px_mm))
    pixels[:, side:] = 90.0
    cols = np.arange(edge)
    pixels[:, :edge] -= np.array([outside((edge - c - 0.5) / px_mm) for c in cols])[None, :, None]
    rng = np.random.default_rng(1)
    pixels += rng.standard_normal(pixels.shape[:2] + (1,)).astype(np.float32) * 1.0
    pixels = np.clip(pixels + 0.5, 0, 255).astype(np.uint8)
    labels = np.zeros((h, w), np.int32)
    labels[int(10 * px_mm):int(50 * px_mm), side:int(55 * px_mm)] = 1
    box_h = 40 * px_mm
    frame = (np.array([side, 30 * px_mm]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), box_h)
    return pixels, labels, frame


@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_shadow_end_is_told_from_a_paper_edge(dpi):
    """A slope that fades out is the end of a shadow, a step is a paper edge."""
    px_mm = dpi / MM

    def shadow(d, width=2.5, depth=30.0):
        return depth * max(0.0, 1.0 - d / width) ** 2

    def strip(d, width=2.0):
        return 6.0 if d < width else 0.0

    # The line search finds the outer end of the shadow a little inside it.
    for rim in (0.0, 1.0):
        pixels, labels, frame = lid_profile_scan(dpi, shadow, rim)
        found = detect._shadow_start(pixels, frame, (rim + 2.2) * px_mm, 1, labels, (1.0, 1.0),
                                     dpi)
        assert found is not None
        assert found / px_mm == pytest.approx(rim, abs=0.25)
    # A strip of paper a little darker than the lid, then the lid.
    pixels, labels, frame = lid_profile_scan(dpi, strip)
    assert detect._shadow_start(pixels, frame, 2.0 * px_mm, 1, labels, (1.0, 1.0), dpi) is None


# ---------------------------------------------------------------------------
# A print cut at a stripe to the size of another listed print
# ---------------------------------------------------------------------------


def stripe_cut_print(size, dpi, side, piece_mm, tilt, seed):
    """One print with a 3 mm lid-colored stripe, piece_mm from one side.

    The part between the stripe and the far side is the box the program
    may stop at. A thin shadow line runs around the paper edge.
    """
    lid = np.array(lid_color("light", LID))
    width, height = int(round(size[0] * dpi)), int(round(size[1] * dpi))
    picture = make_picture(width, height, "scene", seed).astype(np.float32)
    near = int(round(piece_mm * dpi / MM))
    far = near + int(round(3.0 * dpi / MM))
    noise = np.random.default_rng(seed).standard_normal
    if side == "right":
        picture[:, width - far:width - near] = lid + noise((height, far - near, 1))
    else:
        picture[near:far, :] = lid + noise((far - near, width, 1))
    canvas = (size[0] + 1.0, size[1] + 1.0)
    spec = PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, tilt,
                     picture=np.clip(picture, 0, 255).astype(np.uint8))
    return make_scan([spec], canvas_inches=canvas, dpi=dpi, seed=seed, lid_level=float(LID),
                     shadow=0.5)


@pytest.mark.parametrize("size", [(4.0, 4.0), (5.0, 5.0)])
@pytest.mark.parametrize("side", ["right", "top"])
@pytest.mark.parametrize("dpi", [150, 300])
def test_print_cut_to_another_listed_size_is_found_whole(size, side, dpi):
    """A 4x4 print cut 1 inch short is a 3x4 box, and a 5x5 print cut so is
    a 4x5 box. Both are listed sizes, and so is the print the box is short
    of in the other direction (3x5, 4x6), by as much. The sizes do not
    tell the direction then, and the scan is asked about both. Before
    2026-12-03 the direction was the one whose side number came first, and
    such prints came back cut with no doubt."""
    pixels, truth = stripe_cut_print(size, dpi, side, 25.4 - 3.0, 3.0, seed=7)
    result = detect_photos(pixels, dpi)
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                    dpi / MM)
    assert verdict.kind == "right", (verdict.kind, verdict.flagged,
                                     [(p.width / dpi, p.height / dpi, p.doubts)
                                      for p in result.photos])
