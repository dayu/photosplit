"""Cases where two separate fixes of 2026-12-02 met in one scan.

Each fix was made and measured on its own copy of the program. These cases
went wrong only when the fixes ran together, or were found while bringing
them together. The scans come from tools/check_packed.py, so a case can be
looked at again with its description from that tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from photosplit import detect
from photosplit.detect import detect_photos
from judge import judge
from test_wl_sizes import one_print, side_errors_mm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check_packed  # noqa: E402

MM = 25.4


def verdict_of(case: dict):
    pixels, truth = check_packed.make_case_scan(case)
    full = {**check_packed.DEFAULTS, **case}
    dpi = full["dpi"]
    result = detect_photos(pixels, dpi if full["known"] else None)
    return judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                 check_packed.TOLERANCE_MM * dpi / MM)


GLASS_EDGE = "glass edge shadow, 20 levels over 15 mm"


@pytest.mark.parametrize("layout, gap", [
    ("2x2 grid", 0.5), ("2x2 grid", 1.0), ("2x2 grid", 2.0),
    ("3 sideways + 2 upright", 1.0), ("3 sideways + 2 upright", 2.0),
])
@pytest.mark.parametrize("tilt", [0.0, 1.0])
def test_glass_edge_shadow_does_not_join_prints(layout, gap, tilt):
    """The lid gets darker toward the glass edge, over 15 mm.

    The lid between two prints is then lighter than the lid outside their
    outline. The check of the gap ends took that for a light line in one
    picture and joined two prints (see _lid_inward).
    """
    verdict = verdict_of({"layout": layout, "gap": gap, "tilt": tilt, "margin": 10,
                          "uneven": GLASS_EDGE})
    assert verdict.kind == "right", verdict.kind


@pytest.mark.parametrize("case", [
    {"layout": "2x2 grid", "gap": 0.5, "tilt": 1.0, "pictures": "every print has a pale sky"},
    {"layout": "2x2 grid", "gap": 1.0, "tilt": 1.0, "pictures": "every print has a pale sky"},
    {"layout": "2x2 grid", "gap": 1.0, "tilt": 1.0,
     "pictures": "one print in three has a pale sky"},
    {"layout": "3 sideways + 2 upright", "gap": 0.5, "tilt": 1.0,
     "pictures": "one print in three has a pale sky"},
    {"layout": "3 sideways + 2 upright", "gap": 2.0, "tilt": 1.0,
     "pictures": "every print has a pale sky"},
    {"layout": "three in a column", "gap": 1.0, "tilt": 2.5},
], ids=lambda case: f"{case['layout']}-{case['gap']}-{case['tilt']}-{case.get('pictures', '')}")
def test_print_running_off_the_scan_does_not_lose_paper_silently(case):
    """Prints that fill the scan to its edges, with a pale sky in the picture.

    The sky looks like the lid and the box ends where it starts. The box
    touches the scan border, and that doubt alone used to stop every other
    check. A side inside the scan that was not measured now gives its own
    doubt (see _sides_inside_scan).
    """
    verdict = verdict_of({**case, "margin": 0})
    assert not verdict.silent, (verdict.kind, verdict.lost_px)


@pytest.mark.parametrize("size", [(3.5, 3.5), (4, 4), (5, 5)])
@pytest.mark.parametrize("dpi", [150, 300, 600])
@pytest.mark.parametrize("paper_delta", [-5, 0])
def test_square_print_is_not_extended_in_a_guessed_direction(size, dpi, paper_delta):
    """A square box is as short of 4x5 in one direction as in the other.

    With no line outside a side, nothing says which side to move. Before,
    the box was moved 25 mm out to 4x5 on the side that the order of two
    nearly equal lengths picked (see _recover_print_size).
    """
    pixels, true = one_print(size, dpi, seed=12, angle=1.0, border_mm=2.5,
                             paper_delta=paper_delta)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    errors = side_errors_mm(result.photos[0], true, dpi)
    assert max(abs(e) for e in errors) <= 1.0 or result.doubtful, errors


def test_lid_inward_carries_a_darkening_lid_on():
    rows = 230.0 - 0.4 * np.arange(12) + np.tile([0.2, -0.2], 6)
    # Rows 20 to 31; row 4 lies 16 rows further in.
    level = detect._lid_inward(rows, 20, 4.0)
    assert level == pytest.approx(230.0 + 0.4 * 16, abs=0.5)


def test_lid_inward_keeps_the_median_of_a_flat_or_lighter_lid():
    rng = np.random.default_rng(1)
    flat = 230.0 + rng.normal(0.0, 1.0, 12)
    assert detect._lid_inward(flat, 20, 4.0) == pytest.approx(float(np.median(flat)))
    lighter = 230.0 + 0.4 * np.arange(12)
    assert detect._lid_inward(lighter, 20, 4.0) == pytest.approx(float(np.median(lighter)))


def test_sides_inside_scan():
    box = detect.PhotoBox(center=(50.0, 200.0), width=100.0, height=150.0, angle=0.0)
    # The left side lies on the scan edge; the others lie inside.
    inside = detect._sides_inside_scan(box, (400, 300), 300)
    assert inside == [True, True, False, True]


def _print_with_a_stripe_near_its_end():
    """A 6x4 print whose picture has a 2 mm stripe 4 levels darker than
    the lid, 6.5 mm from its right side, at 150 dpi.

    The 6.5 mm piece beyond the stripe comes out as a region of its own.
    Its short side is too short for _border_strip to read.
    """
    from synth import PhotoSpec, lid_color, make_picture, make_scan
    dpi = 150
    width, height = 6 * dpi, 4 * dpi
    picture = make_picture(width, height, "sky", 4933).astype(np.float32)
    lid = np.array(lid_color("light", 237.0))
    near = int(round(6.47 * dpi / MM))
    far = near + int(round(2.0 * dpi / MM))
    noise = np.random.default_rng(4933).standard_normal((height, far - near, 1))
    picture[:, width - far:width - near] = (lid - 4.0)[None, None, :] + noise
    spec = PhotoSpec((3.5, 2.5), (6, 4), 0.0, picture=np.clip(picture, 0, 255).astype(np.uint8))
    return make_scan([spec], canvas_inches=(7.0, 5.0), dpi=dpi, seed=4933, lid_level=237.0,
                     shadow=False)


def test_a_side_too_short_for_a_border_strip_does_not_stop_the_program():
    """_recover_border_sides read the strip of every side that showed no
    border, and raised a TypeError when a side was too short to read one."""
    pixels, _ = _print_with_a_stripe_near_its_end()
    assert detect_photos(pixels, None).photos


def test_a_print_with_a_stripe_near_its_end_is_not_cut_without_a_doubt():
    """Without the resolution the 6.5 mm piece comes back as a photo of its
    own with no doubt (the larger part carries one). Known fault of
    2026-12-03."""
    pixels, truth = _print_with_a_stripe_near_its_end()
    result = detect_photos(pixels, None)
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                    150 / MM)
    assert not verdict.silent, (verdict.kind, [(p.width, p.height, p.doubts)
                                               for p in result.photos])
