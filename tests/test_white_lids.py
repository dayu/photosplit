"""Plain scans on white lids of every kind.

Most tests draw the lid at level 236, which is 14 levels darker than paper
white. The lids of the real scans in samples/real/ are brighter: 240 to
255, and two of them are clipped to pure white. A real print also throws a
shadow on one side and none on the opposite side, and a real lid is not
equally bright everywhere. The tests here run the everyday cases (a few
prints with room between them, a print that runs off the glass, an empty
glass, a JPEG file) on such lids.

A fake scan is "right" when tests/judge.py says so: every print is whole
and alone in its photo, within 1 mm. A case that fails on the code of
2026-12-02 is marked xfail with the fault it shows. The mark is not
strict. Remove it when the fault is fixed.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from photosplit.detect import detect_photos
from judge import MM, judge, real_doubts
from synth import CLIPPED_LID_LEVEL, PhotoSpec, make_scan, real_shadow

LIDS = {"236": 236.0, "246": 246.0, "252": 252.0, "clipped": CLIPPED_LID_LEVEL}
SHADOWS = ("thin", "real-bottom", "real-right")
SEEDS = (0, 1, 2)
LIMIT_MM = 1.0


def known_fault(reason: str):
    return pytest.mark.xfail(strict=False, reason=reason)


def scan(specs, lid: str, shadow: str, seed: int, dpi: int = 150, canvas=(8.5, 11.7), **more):
    level = LIDS[lid]
    settings = dict(more)
    if shadow == "thin":
        settings["shadow"] = 0.3
    elif shadow == "none":
        settings["shadow"] = False
    else:
        settings["shadow_sides"] = real_shadow(shadow.split("-")[1], lid_level=min(level, 255.0))
    return make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed, lid_level=level,
                     **settings)


def verdict_of(pixels, truth, dpi, known: bool = True):
    result = detect_photos(pixels, dpi if known else None)
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                    LIMIT_MM * dpi / MM)
    return result, verdict


def as_jpeg(pixels: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image).copy()


def three_prints(pictures=("scene", "dark", "scene"), border: float = 0.0) -> list[PhotoSpec]:
    return [PhotoSpec((2.25, 3.3), (4, 6), 1.0, border, pictures[0]),
            PhotoSpec((6.4, 3.2), (3.5, 5), -1.5, border, pictures[1]),
            PhotoSpec((4.2, 9.0), (6, 4), -6.5, border, pictures[2])]


def assert_right_and_sure(result, verdict):
    doubts = [d for p in result.photos for d in p.doubts] + result.doubts
    assert verdict.kind == "right", (verdict.kind, verdict.lost_px, verdict.extra_px, doubts)
    assert not verdict.doubtful, doubts


# ---------------------------------------------------------------------------
# Prints with room between them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shadow", SHADOWS)
@pytest.mark.parametrize("lid", list(LIDS))
def test_three_prints_on_a_white_lid(lid, shadow, seed):
    pixels, truth = scan(three_prints(), lid, shadow, seed)
    assert_right_and_sure(*verdict_of(pixels, truth, 150))


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("shadow", SHADOWS[:2])
@pytest.mark.parametrize("lid", list(LIDS))
def test_three_prints_on_a_white_lid_at_300_dpi(lid, shadow, known):
    pixels, truth = scan(three_prints(), lid, shadow, 1, dpi=300)
    assert_right_and_sure(*verdict_of(pixels, truth, 300, known))


@pytest.mark.parametrize("quality", [90, 70])
@pytest.mark.parametrize("shadow", SHADOWS[:2])
@pytest.mark.parametrize("lid", list(LIDS))
def test_three_prints_on_a_white_lid_in_a_jpeg_file(lid, shadow, quality):
    pixels, truth = scan(three_prints(), lid, shadow, 2)
    assert_right_and_sure(*verdict_of(as_jpeg(pixels, quality), truth, 150))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shadow", SHADOWS)
@pytest.mark.parametrize("lid", list(LIDS))
def test_pale_sky_prints_on_a_white_lid_are_never_short_with_no_doubt(lid, shadow, seed):
    """The sky is within a few levels of the lid. Only the shadow marks
    the paper edge there, and a real print has none on one side."""
    pixels, truth = scan(three_prints(("sky", "sky", "sky")), lid, shadow, seed)
    result, verdict = verdict_of(pixels, truth, 150)
    assert not verdict.silent, (verdict.kind, verdict.lost_px, verdict.extra_px)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shadow", SHADOWS)
@pytest.mark.parametrize("lid", list(LIDS))
def test_white_bordered_prints_on_a_white_lid_keep_the_border_or_a_doubt(lid, shadow, seed):
    """A white border of 3 mm. Paper white is level 250, so on the brighter
    lids nothing but the shadow tells the border from the lid."""
    pixels, truth = scan(three_prints(border=3.0 / MM), lid, shadow, seed)
    result, verdict = verdict_of(pixels, truth, 150)
    assert not verdict.silent, (verdict.kind, verdict.lost_px, verdict.extra_px)


@pytest.mark.parametrize("seed", SEEDS[:2])
@pytest.mark.parametrize("shadow", SHADOWS[1:])
@pytest.mark.parametrize("lid", list(LIDS))
def test_deckled_print_on_a_white_lid(lid, shadow, seed):
    """Wavy paper edges that move in and out by 1 mm. The photo holds the
    whole paper, and no more than the waves leave free. The shadow follows
    the wavy edge, so only the shadow of a real print is used here."""
    specs = three_prints()
    for spec in specs:
        spec.deckle_mm = 1.0
    pixels, truth = scan(specs, lid, shadow, seed)
    result, verdict = verdict_of(pixels, truth, 150)
    assert verdict.kind == "right", (verdict.kind, verdict.lost_px, verdict.extra_px)


@pytest.mark.parametrize("angle", [32.0, 40.0, 45.0, -45.0])
@pytest.mark.parametrize("lid", ["236", "clipped"])
def test_print_at_a_large_tilt_on_a_white_lid(lid, angle):
    specs = [PhotoSpec((4.25, 4.5), (6, 4), angle)]
    pixels, truth = scan(specs, lid, "real-bottom", 3, canvas=(8.5, 9.0))
    result, verdict = verdict_of(pixels, truth, 150)
    assert verdict.kind == "right", (verdict.kind, verdict.lost_px, verdict.extra_px)
    assert [real_doubts(p) for p in result.photos] == [[]]


# ---------------------------------------------------------------------------
# The glass edge, and an empty glass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS[:2])
@pytest.mark.parametrize("shadow", SHADOWS)
@pytest.mark.parametrize("lid", list(LIDS))
def test_print_that_runs_off_the_glass_on_a_white_lid(lid, shadow, seed):
    """The part on the glass is found. The other print stays sure."""
    specs = [PhotoSpec((4.25, 1.3), (6, 4), 2.0), PhotoSpec((4.2, 6.5), (6, 4), -3.0)]
    pixels, truth = scan(specs, lid, shadow, seed)
    result, verdict = verdict_of(pixels, truth, 150)
    assert verdict.kind == "right", (verdict.kind, verdict.lost_px, verdict.extra_px)
    assert not verdict.doubtful
    assert result.photos[0].touches_border and not result.photos[1].touches_border


UNEVEN = {
    "even": {},
    "slope-6-left": {"lid_slope": (6.0, "left")},
    "slope-6-bottom": {"lid_slope": (6.0, "bottom")},
    "glass-edge-8-over-10mm": {"glass_edge_shadow": ("top", 8.0, 10.0)},
    "two-glass-edges": {"glass_edge_shadow": [("top", 8.0, 10.0), ("left", 6.0, 8.0)]},
}


@pytest.mark.parametrize("uneven", list(UNEVEN))
@pytest.mark.parametrize("lid", list(LIDS))
def test_empty_glass_gives_no_photo(lid, uneven):
    pixels, _ = scan([], lid, "thin", 4, **UNEVEN[uneven])
    result = detect_photos(pixels, 150)
    assert result.photos == []


@pytest.mark.parametrize("seed", SEEDS[:2])
@pytest.mark.parametrize("uneven", list(UNEVEN)[1:])
@pytest.mark.parametrize("lid", ["236", "246", "252"])
def test_three_prints_on_an_uneven_white_lid(lid, uneven, seed):
    """Real lids vary by 6 to 9 levels over the glass (measured on three
    scans in samples/real/), and the glass edges throw a soft shadow."""
    pixels, truth = scan(three_prints(), lid, "real-bottom", seed, **UNEVEN[uneven])
    assert_right_and_sure(*verdict_of(pixels, truth, 150))


@pytest.mark.parametrize("seed", SEEDS[:2])
@pytest.mark.parametrize("side", ["left", "bottom"])
@pytest.mark.parametrize("levels", [12.0, 18.0])
def test_strongly_uneven_lid_is_never_wrong_with_no_doubt(levels, side, seed):
    """A lid that is 12 to 18 levels darker on one side is more than the
    real scans show. The photos may be doubtful, not wrong and sure."""
    pixels, truth = scan(three_prints(), "236", "real-bottom", seed, lid_slope=(levels, side))
    result, verdict = verdict_of(pixels, truth, 150)
    assert not verdict.silent, (verdict.kind, verdict.lost_px, verdict.extra_px)
