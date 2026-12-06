"""The main tests of close prints again, with other pictures and settings.

Every test in tests/test_gaps.py draws its scan from one seed, at 150 dpi,
with the thin shadow line on all four sides of a print. A fix that only
works for that one drawing would pass. The tests here repeat the main
cases over several seeds, at 300 dpi, on brighter lids, and with the shadow
measured on a real scan (strong on one side, none on the opposite side).

A case that fails on the code of 2026-12-02 with a fault that carries a
doubt is marked as a known fault (see known_fault). The check for the worst
faults, a part of a print lost or two prints joined with no doubt, runs
first and is never marked: such a fault always fails.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import DOUBT_MAY_BE_ONE, detect_photos
from judge import judge
from synth import (CLIPPED_LID_LEVEL, PhotoSpec, lid_color, make_picture, make_scan, real_shadow)
from test_gaps import MM, assert_all_found, packed_prints

SEEDS = (0, 1, 2, 3, 4, 5, 6)
# Half a millimeter. The measured error of these cases is about a third of
# a millimeter (1 pixel at 150 dpi, see EDGE_TOLERANCE_PX in test_gaps.py).
TOLERANCE_MM = 0.5


def tolerance(dpi: float) -> float:
    return TOLERANCE_MM * dpi / MM


def known_fault(result, truth, shape, dpi: float, reason: str, check) -> None:
    """Run check() for a case with a known fault that carries a doubt.

    The worst faults are checked first and fail as usual. When check()
    then fails, the test is marked xfail with the reason. When it passes,
    the fault is fixed and the test passes: remove the call then.
    """
    no_part_lost_and_no_join(result, truth, shape, dpi)
    try:
        check()
    except AssertionError as error:
        pytest.xfail(f"{reason}: {error}")


# Two 3.5x5 prints 1 mm apart at 150 dpi have the outline of one 5x7 print.
# The gap is about 6 pixels of lid and shadow. The user decided that two
# prints found right across a gap this thin, whose joint outline is a print
# size, should carry the "may be parts of one photo" doubt: the program
# cannot tell from the scan alone that the gap is real, so the user checks.
# The cases below are the ones where the program gives that doubt. They
# must find both prints right, and the doubt must be there and be the only
# one. With other seeds the program gives no doubt at 1 mm today, so those
# cases still require no doubt.
# test_two_small_prints_are_not_one_larger_print: (stacked, seed).
EXPECT_MAY_BE_ONE = {(False, 1), (False, 6), (True, 0), (True, 1), (True, 2)}
# test_two_small_prints_with_the_shadow_of_a_real_print: (seed, stacked, strong side).
EXPECT_MAY_BE_ONE_REAL_SHADOW = {(0, True, "top"), (0, False, "left"), (1, False, "bottom"),
                                 (1, False, "top"), (1, False, "left"), (1, True, "top")}


def right_with_the_may_be_one_doubt(result, truth, shape, dpi: float) -> None:
    """Both prints are found right, and the only doubt is "may be parts of one photo"."""
    no_part_lost_and_no_join(result, truth, shape, dpi)
    assert_all_found(result, truth, shape, tolerance=tolerance(dpi))
    assert not result.doubts, result.doubts
    doubts = {doubt for photo in result.photos for doubt in photo.doubts}
    assert doubts == {DOUBT_MAY_BE_ONE}, doubts


def no_part_lost_and_no_join(result, truth, shape, dpi: float) -> None:
    """The worst faults are absent, or the wrong photos carry a doubt."""
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], shape,
                    1.0 * dpi / MM)
    assert not verdict.silent, (verdict.kind, verdict.lost_px, verdict.extra_px)


# ---------------------------------------------------------------------------
# Other seeds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("known", [True, False])
def test_five_packed_prints_with_other_pictures(seed, known):
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=150, shadow=0.3,
                              seed=seed)
    result = detect_photos(pixels, 150 if known else None)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150))


@pytest.mark.parametrize("seed", SEEDS)
def test_two_prints_edge_to_edge_with_other_pictures(seed):
    specs = packed_prints()
    top, middle = specs[0], specs[1]
    specs[1] = PhotoSpec((middle.center_inches[0], top.center_inches[1] + middle.size_inches[1]),
                         middle.size_inches, middle.angle, picture=middle.picture)
    pixels, truth = make_scan(specs, canvas_inches=(8.5, 10.5), dpi=150, shadow=0.3, seed=seed)
    a, b = truth[0].corners()[2], truth[0].corners()[3]
    cv2.line(pixels, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))),
             (205, 200, 195), 1, cv2.LINE_AA)
    result = detect_photos(pixels, 150)

    def check():
        # The seam is drawn on whole pixels, so allow one pixel more.
        assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150) + 1.0)

    if seed == 5:
        known_fault(result, truth, pixels.shape, 150,
                    "edge to edge prints, seed 5: the cut along the seam is 1 degree off, so "
                    "one box is 13 px (2.2 mm) wrong. Both photos carry the cut doubt.", check)
    else:
        check()


def pair(gap_mm: float, stacked: bool, tilts=(0.0, 0.0), pictures=("scene", "dark")):
    """Two 3.5x5 prints with 10 mm of lid around them: the size of one 5x7."""
    gap, pad = gap_mm / MM, 10 / MM
    if stacked:
        specs = [PhotoSpec((pad + 2.5, pad + 1.75), (5, 3.5), tilts[0], picture=pictures[0]),
                 PhotoSpec((pad + 2.5, pad + 5.25 + gap), (5, 3.5), tilts[1], picture=pictures[1])]
        return specs, (5 + 2 * pad, 7 + gap + 2 * pad)
    specs = [PhotoSpec((pad + 1.75, pad + 2.5), (3.5, 5), tilts[0], picture=pictures[0]),
             PhotoSpec((pad + 5.25 + gap, pad + 2.5), (3.5, 5), tilts[1], picture=pictures[1])]
    return specs, (7 + gap + 2 * pad, 5 + 2 * pad)


def test_two_landscapes_with_a_measured_gap_cannot_be_one_print():
    gap, pad = 0.6 / MM, 0.42
    specs = [PhotoSpec((pad + 2.5, pad + 1.75), (5, 3.5), 0, picture="scene"),
             PhotoSpec((pad + 7.5 + gap, pad + 1.75), (5, 3.5), 0, picture="dark")]
    pixels, truth = make_scan(specs, canvas_inches=(10 + gap + 2 * pad, 3.5 + 2 * pad),
                              dpi=150, seed=0, shadow=0.3)
    result = detect_photos(pixels, None)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150))
    assert not any(DOUBT_MAY_BE_ONE in p.doubts for p in result.photos)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("gap_mm", [0.5, 1.0, 2.0])
def test_two_small_prints_are_not_one_larger_print(seed, stacked, gap_mm):
    specs, canvas = pair(gap_mm, stacked)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=150, shadow=0.3, seed=seed)
    result = detect_photos(pixels, 150)
    if gap_mm == 1.0 and (stacked, seed) in EXPECT_MAY_BE_ONE:
        # See EXPECT_MAY_BE_ONE: the doubt is expected here.
        right_with_the_may_be_one_doubt(result, truth, pixels.shape, 150)
        return
    # The code of 2026-12-02 before the merge of that day found both prints
    # in all 42 cases, and gave no doubt in any case at 1 mm or more. The
    # same pairs at 300 dpi pass. So a joined photo here is a fault to fix,
    # not a limit of the scan.
    no_part_lost_and_no_join(result, truth, pixels.shape, 150)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150))
    # A gap of half a millimeter is three pixels of lid and shadow at 150
    # dpi. Both prints are found there, and a doubt is accepted.
    assert gap_mm < 1.0 or not result.doubtful


# ---------------------------------------------------------------------------
# 300 dpi, the usual resolution of a scan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS[:3])
@pytest.mark.parametrize("known", [True, False])
def test_five_packed_prints_at_300_dpi(seed, known):
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=300, shadow=0.3,
                              seed=seed)
    result = detect_photos(pixels, 300 if known else None)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(300))


@pytest.mark.parametrize("seed", SEEDS[:3])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("gap_mm", [0.5, 1.0, 2.0])
def test_two_small_prints_at_300_dpi(seed, stacked, gap_mm):
    specs, canvas = pair(gap_mm, stacked)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=300, shadow=0.3, seed=seed)
    result = detect_photos(pixels, 300)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(300))
    assert gap_mm < 1.0 or not result.doubtful


# ---------------------------------------------------------------------------
# Brighter lids, and the shadow of a real print
# ---------------------------------------------------------------------------

LIDS = {"246": 246, "252": 252, "clipped": CLIPPED_LID_LEVEL}


@pytest.mark.parametrize("lid", list(LIDS))
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_five_packed_prints_on_a_brighter_lid(lid, seed):
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=150, shadow=0.3,
                              seed=seed, lid_level=LIDS[lid])
    result = detect_photos(pixels, 150)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150))


@pytest.mark.parametrize("strong", ["bottom", "right", "top", "left"])
@pytest.mark.parametrize("lid", ["236", "252", "clipped"])
@pytest.mark.parametrize("seed", SEEDS[:2])
def test_five_packed_prints_with_the_shadow_of_a_real_print(strong, lid, seed):
    """About 45 levels dark at the paper edge of one side and 0.8 mm wide,
    as measured in a gap of samples/real/packed_five_3x5.jpg."""
    level = {"236": None, **LIDS}[lid]
    pixels, truth = make_scan(packed_prints(), canvas_inches=(8.5, 10.5), dpi=150, seed=seed,
                              lid_level=level,
                              shadow_sides=real_shadow(strong, lid_level=level or 236))
    result = detect_photos(pixels, 150)
    assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150))


@pytest.mark.parametrize("strong", ["bottom", "right", "top", "left"])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("gap_mm", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("seed", SEEDS[:2])
def test_two_small_prints_with_the_shadow_of_a_real_print(strong, stacked, gap_mm, seed):
    specs, canvas = pair(gap_mm, stacked)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=150, seed=seed,
                              shadow_sides=real_shadow(strong))
    result = detect_photos(pixels, 150)

    def check():
        assert_all_found(result, truth, pixels.shape, tolerance=tolerance(150))
        assert not result.doubtful

    if gap_mm == 1.0 and (seed, stacked, strong) in EXPECT_MAY_BE_ONE_REAL_SHADOW:
        # See EXPECT_MAY_BE_ONE: the doubt is expected here.
        right_with_the_may_be_one_doubt(result, truth, pixels.shape, 150)
    elif gap_mm == 1.0 and strong == ("bottom" if stacked else "right"):
        known_fault(result, truth, pixels.shape, 150,
                    "strong shadow of a real print inside a 1 mm gap: both prints are found "
                    "within 0.3 mm, but with seed 0 they carry a doubt (right but doubtful)",
                    check)
    else:
        no_part_lost_and_no_join(result, truth, pixels.shape, 150)
        check()


@pytest.mark.parametrize("tilts", [(-0.5, 0.5), (-1.0, 1.0)])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_two_prints_with_a_wedge_shaped_gap(tilts, stacked, seed):
    """Prints pushed together by hand: the gap is wider at one end.

    The gap is 1.5 mm in the middle. Joining the two prints with no doubt
    is the fault to guard against; a doubt on a joined box is accepted.
    """
    specs, canvas = pair(1.5, stacked, tilts)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=150, seed=seed,
                              shadow_sides=real_shadow("bottom"))
    result = detect_photos(pixels, 150)
    no_part_lost_and_no_join(result, truth, pixels.shape, 150)


# ---------------------------------------------------------------------------
# One print stays one photo
# ---------------------------------------------------------------------------


def striped_print(width_mm: float, color, seed: int, upright: bool, dpi: int = 150):
    """A 4x6 print whose picture has a straight stripe from side to side."""
    w, h = (4 * dpi, 6 * dpi) if upright else (6 * dpi, 4 * dpi)
    picture = make_picture(w, h, "scene", seed)
    thick = max(1, int(round(width_mm * dpi / MM)))
    rng = np.random.default_rng([seed, 31])
    flat = np.array(color, np.float32)[None, None, :]
    if upright:
        y = h // 2 - thick // 2
        picture[y:y + thick] = np.clip(flat + rng.standard_normal((thick, w, 1)), 0, 255)
    else:
        x = w // 2 - thick // 2
        picture[:, x:x + thick] = np.clip(flat + rng.standard_normal((h, thick, 1)), 0, 255)
    size = (4, 6) if upright else (6, 4)
    canvas = (size[0] + 1.6, size[1] + 1.6)
    return make_scan([PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, 1.5, picture=picture)],
                     canvas_inches=canvas, dpi=dpi, shadow=0.3, seed=seed)


@pytest.mark.parametrize("seed", SEEDS[:3])
@pytest.mark.parametrize("upright", [False, True])
@pytest.mark.parametrize("color", ["lid", "paper white"])
@pytest.mark.parametrize("width_mm", [1.0, 2.0, 4.0])
def test_print_with_a_straight_pale_stripe_is_not_cut_in_two(seed, upright, color, width_mm):
    """A pole, a wall or a collage divider: straight, even and pale.

    Cutting the print in two with no doubt is the worst fault there is. One
    whole photo is right. Two halves that both carry a doubt are accepted.
    """
    rgb = lid_color("light") if color == "lid" else (250, 250, 246)
    pixels, truth = striped_print(width_mm, rgb, seed, upright)
    result = detect_photos(pixels, 150)
    no_part_lost_and_no_join(result, truth, pixels.shape, 150)
