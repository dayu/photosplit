"""Round-trip tests: original photos, a fake scan, the real command, photos out.

Each case pastes known pictures on a fake scan, adds the blur and noise of a
scanner, saves the scan to a file, runs the photosplit command on it, and
compares each output file with the print it came from. The expected print is
made from the original photo file, not from the scan. See tests/roundtrip.py
for how the comparison works and where its limits come from.

Every case runs twice: with real photos from samples/photos/ (skipped when
they are not downloaded) and with drawn pictures (always runs).

Each output file must also keep the scan's format, bit depth, color or
gray, and resolution.

Negative controls at the end prove that the comparison catches real
mistakes: a turned or mirrored photo, the wrong photo, a box that cuts off
part of the photo or takes in some lid, a tilt 0.3 to 1 degree off, a box
0.5 mm wrong on a side where the picture is paper white, and an output file
saved the wrong way.
"""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest

import roundtrip as rt
from photosplit.detect import DOUBT_PRINT_ASPECT
from photosplit.model import PhotoBox
from roundtrip import Case, Print
from synth import MM_PER_INCH

GLASS = (8.5, 11.7)
TOUCHES_BORDER = "photo touches the border of the scan"


def case_list() -> list[Case]:
    """Every round-trip case. Positions are in inches on the glass."""
    c = []
    # Light lid, the main case. One 4x6 print, flat and then small tilts.
    c.append(Case("light_4x6_flat", [Print((4.25, 3.5), (6, 4), 0.0)], canvas=(8.5, 7)))
    c.append(Case("light_small_tilts", [
        Print((4.25, 2.6), (6, 4), 0.4, picture=("color", 1)),
        Print((4.25, 7.6), (6, 4), -2.5, picture=("color", 2)),
    ], canvas=(8.5, 10.2)))
    c.append(Case("light_medium_tilts", [
        Print((4.25, 3.25), (7, 5), 8.0, picture=("color", 3)),
        Print((4.25, 8.95), (6, 4), -11.0, picture=("color", 4)),
    ]))
    c.append(Case("light_large_tilts", [
        Print((4.25, 3.0), (6, 4), 18.0, picture=("color", 5)),
        Print((4.25, 8.7), (5, 3.5), -24.0, picture=("color", 6)),
    ]))
    c.append(Case("light_portrait_tilts", [
        Print((2.35, 3.4), (4, 6), 3.0, picture=("color", 7)),
        Print((6.6, 3.4), (2.5, 3.5), -15.0, picture=("color", 8)),
    ], canvas=(8.5, 7)))
    # Sizes: wallets, squares, panorama shapes, one 8x10.
    c.append(Case("wallets_four", [
        Print((2.2, 1.6), (3.5, 2.5), 1.0, picture=("color", 9)),
        Print((6.3, 1.6), (3.5, 2.5), -0.6, picture=("color", 10)),
        Print((2.2, 4.9), (2.5, 3.5), 2.0, picture=("color", 11)),
        Print((6.3, 4.9), (2.5, 3.5), -1.7, picture=("color", 12)),
    ], canvas=(8.5, 7)))
    c.append(Case("squares", [
        Print((2.9, 2.9), (5, 5), 1.2, picture=("color", 13)),
        Print((6.4, 7.5), (3.5, 3.5), -6.0, picture=("color", 14)),
    ]))
    c.append(Case("panoramas", [
        Print((4.25, 1.8), (7.6, 2.6), 0.8, picture=("color", 15)),
        Print((2.2, 7.5), (2.5, 7.0), -1.2, picture=("color", 16)),
        Print((6.2, 7.5), (3.0, 7.5), 2.2, picture=("color", 17)),
    ], expect_doubt=DOUBT_PRINT_ASPECT))
    c.append(Case("large_8x10", [Print((4.25, 5.85), (8, 10), 0.7, picture=("color", 18))]))
    c.append(Case("six_wallets", [
        Print((2.2, 1.9), (3.5, 2.5), 2.0, picture=("color", 19)),
        Print((6.3, 1.9), (3.5, 2.5), -3.0, picture=("color", 20)),
        Print((2.2, 5.4), (3.5, 2.5), -1.0, picture=("color", 21)),
        Print((6.3, 5.4), (3.5, 2.5), 6.0, picture=("color", 22)),
        Print((2.2, 8.9), (3.5, 2.5), 0.0, picture=("color", 23)),
        Print((6.3, 8.9), (3.5, 2.5), -9.0, picture=("color", 24)),
    ]))
    # White-bordered prints.
    c.append(Case("white_borders", [
        Print((4.25, 2.7), (6, 4), 1.5, border=0.15, picture=("color", 25)),
        Print((4.25, 8.2), (7, 5), -7.0, border=0.25, picture=("color", 26)),
    ]))
    # Black-and-white prints, neutral and warm.
    c.append(Case("black_and_white", [
        Print((4.25, 2.7), (6, 4), -1.0, bw="gray", picture=("bw", 0)),
        Print((4.25, 8.2), (5, 7)[::-1], 4.0, bw="warm", picture=("bw", 1)),
    ]))
    c.append(Case("bw_with_borders", [
        Print((2.3, 3.3), (3.5, 5), 2.0, border=0.2, bw="warm", picture=("bw", 2)),
        Print((6.3, 3.3), (3.5, 5), -0.5, border=0.12, bw="gray", picture=("bw", 3)),
    ], canvas=(8.5, 7)))
    # Pictures that are near white along an edge, on a white lid.
    c.append(Case("bright_photos", [
        Print((4.25, 2.7), (6, 4), 1.0, picture=("bright", 0), drawn="sky"),
        Print((4.25, 8.2), (6, 4), -2.0, picture=("bright", 1), drawn="sky"),
    ]))
    c.append(Case("bright_photos_more", [
        Print((4.25, 2.7), (6, 4), 0.0, picture=("bright", 2), drawn="sky"),
        Print((4.25, 8.2), (6, 4), 3.5, picture=("bright", 3), drawn="sky"),
    ]))
    c.append(Case("lid_colored_edges", [
        Print((4.25, 2.7), (6, 4), 1.5, picture=("color", 27), lid_edge="top"),
        Print((4.25, 8.2), (6, 4), -3.0, picture=("color", 28), lid_edge="right"),
    ]))
    c.append(Case("lid_colored_edges_tilted", [
        Print((4.25, 2.9), (6, 4), 6.0, picture=("file", "varied/faded_store_owner.jpg"),
              lid_edge="left"),
        Print((4.25, 8.5), (6, 4), -12.0, picture=("file", "varied/fog_altaussee.jpg"),
              lid_edge="bottom"),
    ]))
    c.append(Case("bright_gray_scan", [
        Print((4.25, 2.7), (6, 4), 0.5, picture=("bright", 4), drawn="sky"),
        Print((4.25, 8.2), (6, 4), -5.0, picture=("bright", 5), drawn="sky"),
    ], gray=True))
    # Dark background.
    c.append(Case("dark_lid", [
        Print((4.25, 2.7), (6, 4), 2.0, picture=("color", 29)),
        Print((4.25, 8.2), (7, 5), -9.0, picture=("color", 30)),
    ], background="dark"))
    c.append(Case("dark_pictures_dark_lid", [
        Print((4.25, 2.7), (6, 4), 1.0, picture=("night", 0), drawn="dark"),
        Print((4.25, 8.2), (6, 4), -4.0, picture=("color", 31), darken=True, drawn="dark"),
    ], background="dark"))
    c.append(Case("dark_lid_colored_edges", [
        Print((4.25, 2.7), (6, 4), 1.5, picture=("file", "varied/fog_huon_sailboat.jpg"), darken=True, drawn="dark",
              lid_edge="top"),
        Print((4.25, 8.2), (6, 4), -7.0, picture=("night", 1), drawn="dark", lid_edge="left"),
    ], background="dark"))
    # File kinds.
    c.append(Case("gray_scan", [
        Print((4.25, 2.7), (6, 4), 1.0, picture=("color", 32)),
        Print((4.25, 8.2), (6, 4), -6.0, picture=("color", 33)),
    ], gray=True))
    c.append(Case("tiff_16bit", [
        Print((4.25, 2.7), (6, 4), -1.5, picture=("color", 34)),
        Print((4.25, 8.2), (6, 4), 7.0, border=0.15, picture=("color", 35)),
    ], fmt="tiff16"))
    c.append(Case("tiff_16bit_gray", [
        Print((4.25, 2.7), (6, 4), 3.0, picture=("bw", 4), bw="gray"),
        Print((4.25, 8.2), (6, 4), -10.0, picture=("file", "varied/fog_landscape.jpg")),
    ], fmt="tiff16", gray=True))
    c.append(Case("png_without_dpi", [
        Print((4.25, 2.7), (6, 4), 2.5, picture=("color", 36)),
        Print((4.25, 8.2), (7, 5), -0.8, picture=("color", 37)),
    ], fmt="png", record_dpi=False))
    # Close together (4 mm apart) and near the glass edge (3.5 mm).
    gap = 4.0 / MM_PER_INCH
    edge = 3.5 / MM_PER_INCH
    c.append(Case("close_together", [
        Print((edge + 2.0, edge + 3.0), (4, 6), 0.0, picture=("color", 38)),
        Print((edge + 4.0 + gap + 2.0, edge + 3.0), (4, 6), 0.0, picture=("color", 39)),
        Print((4.25, edge + 6.0 + gap + 2.0), (6, 4), 0.0, picture=("color", 40)),
    ], canvas=(edge * 2 + 8.0 + gap, 11.7)))
    c.append(Case("near_glass_edge", [
        Print((edge + 3.0, edge + 2.0), (6, 4), 0.0, picture=("color", 41)),
        Print((8.5 - edge - 2.5, 11.7 - edge - 3.5), (5, 7), 0.0, picture=("color", 42)),
    ]))
    # 600 dpi, on a smaller piece of glass to keep the test fast.
    c.append(Case("dpi600_flat", [Print((3.3, 2.3), (6, 4), 0.0, picture=("color", 43))],
                  dpi=600, canvas=(6.6, 4.6)))
    c.append(Case("dpi600_tilted", [
        Print((3.4, 2.6), (6, 4), -2.2, border=0.12,
              picture=("file", "varied/darkborder_powell_boat.jpg")),
    ], dpi=600, canvas=(6.8, 5.2)))
    c.append(Case("dpi600_large_tilt", [
        Print((3.6, 3.6), (5, 3.5), 21.0, picture=("file", "varied/faded_chemical_plants.jpg")),
    ], dpi=600, canvas=(7.2, 7.2)))
    c.extend(family_cases())
    return c


def varied(name: str) -> tuple[str, str]:
    """A photo of samples/photos/varied/, picked by its file name."""
    return ("file", f"varied/{name}.jpg")


def family_cases() -> list[Case]:
    """Scans like a family's own: old snapshots, portraits, faded and odd prints.

    Every photo of samples/photos/varied/ is used at least once. Many prints
    lie with a small tilt of 0.1 to 0.5 degree, as prints laid by hand do.
    """
    c = []
    # Square snapshots from the 1950s with their own white border. The
    # photos also have a thin black line inside the picture.
    c.append(Case("old_square_snapshots", [
        Print((2.2, 2.2), (3.5, 3.5), 0.1, border=0.15, bw="gray",
              picture=varied("oldprint_bilsemester_06")),
        Print((6.3, 2.2), (3.5, 3.5), -0.3, border=0.15, bw="warm",
              picture=varied("oldprint_bilsemester_07")),
        Print((2.2, 6.4), (3.5, 3.5), 0.5, border=0.15, bw="gray",
              picture=varied("oldprint_bilsemester_09")),
        Print((6.3, 6.4), (3.5, 3.5), -2.0, border=0.15, bw="warm",
              picture=varied("oldprint_valdemarsvik")),
    ], canvas=(8.5, 8.6), seed=11))
    c.append(Case("old_square_snapshots_small", [
        Print((1.9, 1.9), (3, 3), -0.2, border=0.2, bw="warm",
              picture=varied("oldprint_malmo")),
        Print((5.6, 2.2), (3, 3), 1.0, border=0.2, bw="gray",
              picture=varied("oldprint_lilla_vasterbron")),
        Print((4.25, 5.65), (3, 3), -4.0, border=0.2, bw="warm",
              picture=varied("oldprint_saffle")),
    ], canvas=(8.5, 7.8), seed=12))
    # Portraits on a light or pure white backdrop, on a white lid.
    c.append(Case("high_key_portraits", [
        Print((2.2, 2.9), (3.5, 5), 0.0, picture=varied("highkey_aminah"), drawn="sky"),
        Print((6.3, 2.9), (3.5, 5), 0.3, picture=varied("highkey_indriati"), drawn="sky"),
        Print((2.2, 8.6), (3.5, 5), -0.5, picture=varied("highkey_hepburn"), drawn="sky"),
        Print((6.3, 8.6), (3.5, 5), 1.5, picture=varied("highkey_white_portrait"),
              drawn="sky"),
    ], seed=13))
    # Fog and haze: low contrast, pale gray up to the edges. The prints lie
    # with their long side down the glass.
    c.append(Case("fog_low_contrast", [
        Print((2.2, 2.9), (3.5, 5), 0.2, picture=varied("fog_landscape"), drawn="sky"),
        Print((6.3, 2.9), (3.5, 5), -0.4, picture=varied("fog_altaussee"), drawn="sky"),
        Print((2.2, 8.6), (3.5, 5), 1.2, picture=varied("fog_huon_sailboat"), drawn="sky"),
        Print((6.3, 8.6), (3.5, 5), -3.0, bw="gray", picture=varied("fog_lysekil_bw"),
              drawn="sky"),
    ], seed=14))
    # Long panoramas, up to 4 to 1, almost as wide as the glass.
    c.append(Case("panorama_prints", [
        Print((4.25, 1.4), (8, 2), 0.3, picture=varied("pano_wilder_kaiser")),
        Print((4.25, 4.3), (7.5, 2.6), -0.8, picture=varied("pano_bjornlunda")),
        Print((4.25, 7.2), (7, 2.3), 1.6, picture=varied("pano_tasman_lake")),
    ], canvas=(8.5, 9.0), seed=15, expect_doubt=DOUBT_PRINT_ASPECT))
    # Fine texture that fills the frame. A soft or shifted resampling of
    # the tilted print shows up all over the picture.
    c.append(Case("fine_texture", [
        Print((4.25, 2.5), (6, 4), 0.3, picture=varied("texture_gray_gravel")),
        Print((4.25, 8.4), (6, 4), -9.0, picture=varied("texture_bluemetal")),
    ], seed=16))
    c.append(Case("fine_texture_600dpi", [
        Print((3.0, 2.3), (5, 3.5), 3.0, picture=varied("texture_gravel")),
    ], dpi=600, canvas=(6.0, 4.6), seed=17))
    # Straight lines parallel to the print's sides: brick rows, a white
    # church wall, window frames and shelves.
    c.append(Case("straight_lines", [
        Print((4.25, 2.4), (6, 4), 0.0, picture=varied("lines_brick_facade")),
        Print((2.2, 7.5), (3.5, 5), 0.2, picture=varied("lines_white_church"), drawn="sky"),
        Print((6.3, 7.5), (3.5, 5), -0.4, picture=varied("lines_window_books")),
    ], canvas=(8.5, 10.3), seed=18))
    # Five sizes on one scan: 5x7, wallets, a small square and a 3.5x5.
    c.append(Case("mixed_sizes", [
        Print((2.75, 3.85), (5, 7), 0.3, picture=varied("highkey_pratt"), drawn="sky"),
        Print((6.95, 1.95), (2.5, 3.5), -1.2, picture=varied("sepia_hook_family")),
        Print((6.95, 5.85), (2.5, 2.5), 4.0, picture=varied("highkey_cat_studio"),
              drawn="sky"),
        Print((2.85, 9.55), (5, 3.5), -0.2, picture=varied("sepia_avery_family")),
        Print((6.95, 9.55), (2.5, 3.5), 2.5, picture=varied("sepia_eisenhower_farm")),
    ], seed=19))
    # Old and faded prints: a white margin with a handwritten caption, a
    # hand-colored print, a faded 1970s print with a dark edge line.
    c.append(Case("old_and_faded", [
        Print((4.25, 2.4), (6, 4), 0.4, picture=varied("whiteborder_willowvale_picnic")),
        Print((4.25, 6.4), (5, 3.5), -2.0, picture=varied("handcolor_smiling_woman")),
        Print((4.25, 9.9), (3.5, 2.5), 1.0, picture=varied("faded_store_owner")),
    ], seed=20))
    # The picture is paper white along one whole side (a blown-out sky, a
    # white wall) and the print has no border, on a white lid. The edge of
    # the print there shows only as paper a little lighter than the lid.
    c.append(Case("white_side_light_lid", [
        Print((4.25, 2.7), (6, 4), 0.3, picture=("color", 2), white_edge="top"),
        Print((4.25, 8.2), (6, 4), -6.0, picture=("color", 7), white_edge="left",
              white_edge_inches=0.8),
    ], seed=21))
    c.append(Case("white_side_portraits", [
        Print((2.2, 3.4), (3.5, 5), -0.15, picture=varied("highkey_white_portrait"),
              drawn="sky", white_edge="right", white_edge_inches=0.4),
        Print((6.3, 3.4), (3.5, 5), 2.0, picture=("bw", 5), bw="gray",
              white_edge="bottom"),
    ], canvas=(8.5, 6.8), seed=22))
    # A lid that scans nearly as white as the paper (246 against 250), with
    # a white-sided print that casts only a faint shadow (a thin print
    # pressed flat by the lid), a portrait on a white backdrop and a print
    # with a white border.
    c.append(Case("bright_lid", [
        Print((4.25, 2.7), (6, 4), 0.2, picture=("color", 12), white_edge="top",
              shadow=0.2),
        Print((2.2, 8.4), (3.5, 5), -0.4, picture=varied("highkey_white_portrait"),
              drawn="sky"),
        Print((6.3, 8.4), (3.5, 5), 1.0, border=0.15, picture=("color", 14)),
    ], lid_level=246, seed=23))
    # Prints pushed into opposite corners of the glass, as people line them
    # up with the corner mark. README.md asks for a 3 mm gap to the glass
    # edge; closer than about 1 mm the program reports the photo as touching
    # the border of the scan, which is meant (the exit code is then 1).
    for gap_mm in (1.0, 0.0):
        g = gap_mm / MM_PER_INCH
        c.append(Case(f"pushed_into_corner_{gap_mm:.0f}mm", [
            Print((g + 3.0, g + 2.0), (6, 4), 0.0, picture=("color", 3)),
            Print((8.5 - g - 1.75, 11.7 - g - 2.5), (3.5, 5), 0.0, picture=("color", 9)),
        ], seed=5, glass_gap_mm=gap_mm, expect_doubt=TOUCHES_BORDER))
    return c


CASES = case_list()
RANDOM_SEEDS = [1, 2, 3, 4, 5, 6]
ALL_CASES = CASES + [rt.random_case(seed) for seed in RANDOM_SEEDS]

# Cases where the program is known to get the photo wrong, with what goes
# wrong. Keys are (case name, "photo" or "drawn").
KNOWN_FAILURES: dict[tuple[str, str], str] = {
    ("dark_lid_colored_edges", "photo"): (
        "Photo 2 is a night photo (hard/night_lights_java.jpg) on a dark background, "
        "and its left 0.36 inch is exactly the background color. The program cuts the "
        "photo about 0.5 inch (155 px at 300 dpi) short on its left side and saves "
        "5.48 x 4.00 inches instead of 6 x 4. It marks the photo doubtful, but it does "
        "not extend the box to the 4x6 size as it does for photo 1, whose lid-colored "
        "side is at the top."),
}


def params():
    out = []
    for case in ALL_CASES:
        for kind in ("photo", "drawn"):
            marks = []
            reason = KNOWN_FAILURES.get((case.name, kind))
            if reason:
                marks.append(pytest.mark.xfail(strict=True, reason=reason))
            out.append(pytest.param(case, kind, id=f"{case.name}-{kind}", marks=marks))
    return out


def need_photos(kind: str, case: Case | None = None) -> bool:
    use = kind == "photo"
    if use and not rt.photos_available():
        pytest.skip("photos are not downloaded (run tools/make_samples.py)")
    if use and case is not None and rt.missing_photos(case):
        pytest.skip(f"photos not downloaded: {', '.join(rt.missing_photos(case))} "
                    "(run tools/make_samples.py)")
    return use


# How far a print's center must stay from the line where the numbering
# rule puts it into the row above or into a new row (inches). Closer than
# this, a measured center a few pixels off can change the numbering, and
# the round trip would compare an output with the wrong print.
ROW_RULE_CLEARANCE = 0.1


def _row_rule_distance(case: Case) -> float:
    """Smallest distance between a print center and the row-joining line.

    It follows synth.output_order: a print joins the row when its center is
    at most half the height of the row's first print below that print's
    center. The height is that of the box, which make_scan sets to the
    print size as it lies, before the tilt.
    """
    prints = sorted(case.prints, key=lambda p: p.center[1])
    best = float("inf")
    first = None
    for p in prints:
        if first is not None:
            limit = 0.5 * first.size[1]
            below = p.center[1] - first.center[1]
            best = min(best, abs(below - limit))
            if below <= limit:
                continue
        first = p
    return best


def test_cases_are_valid():
    """Every layout keeps the gaps the program needs and numbers clearly."""
    from synth import PhotoSpec, smallest_gap_inches
    for case in ALL_CASES:
        specs = [PhotoSpec(p.center, p.size, p.angle) for p in case.prints]
        gap_mm = smallest_gap_inches(specs, case.canvas) * MM_PER_INCH
        assert gap_mm >= case.glass_gap_mm - 0.01, f"{case.name}: smallest gap {gap_mm:.1f} mm"
        # The gap between prints alone: the same layout far from any glass edge.
        far = [PhotoSpec((p.center[0] + 1e3, p.center[1] + 1e3), p.size, p.angle)
               for p in case.prints]
        between = smallest_gap_inches(far, (2e3, 2e3)) * MM_PER_INCH
        assert between >= 3.0, f"{case.name}: prints {between:.1f} mm apart"
        if case.name.startswith("random_"):
            continue  # random layouts are not placed by hand
        assert _row_rule_distance(case) >= ROW_RULE_CLEARANCE, (
            f"{case.name}: a print center is {_row_rule_distance(case):.2f} inch from the "
            "line where its number would change")
    for seed in RANDOM_SEEDS:
        case = rt.random_case(seed)
        specs = [PhotoSpec(p.center, p.size, p.angle) for p in case.prints]
        assert smallest_gap_inches(specs, case.canvas) * MM_PER_INCH >= 5.0
        assert len(case.prints) >= 2


@pytest.mark.parametrize(("case", "kind"), params())
def test_round_trip(case: Case, kind: str, tmp_path):
    """Every output file is the print it came from, saved like the scan."""
    use_photos = need_photos(kind, case)
    with rt.one_opencv_thread():
        made = rt.build(case, tmp_path / "scan", use_photos)
        code, report, outputs = rt.run_photosplit(made, tmp_path / "out")
        assert len(outputs) == len(case.prints), f"{len(outputs)} photos found:\n{report}"
        problems = []
        for number, output in enumerate(outputs):
            result = rt.compare_output(made, number, output.pixels)
            found = rt.file_problems(made, output) + result.problems
            if found:
                problems.append(f"photo {number + 1}: {'; '.join(found)} "
                                f"[{result.summary()}]")
    assert not problems, "\n".join(problems) + "\n" + report
    if case.expect_doubt is None:
        assert code == 0, f"exit code {code}:\n{report}"
    else:
        assert code == 1, f"exit code {code}, expected doubt {case.expect_doubt!r}:\n{report}"
        assert unexpected_doubts(report, case.expect_doubt) == [], report


def unexpected_doubts(report: str, expected: str) -> list[str]:
    """The doubts in a report other than the expected one."""
    found = []
    for group in re.findall(r"\[doubtful: ([^\]]*)\]", report):
        rest = group.replace(expected, "").replace(",", "").strip()
        if rest:
            found.append(group)
    return found


# ---------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------

CONTROL_CASE = Case("control", [
    Print((4.25, 2.7), (6, 4), 3.0, picture=("color", 0)),
    Print((4.25, 8.2), (6, 4), -1.0, picture=("color", 1)),
], seed=7)


def moved_box(box: PhotoBox, dpi: float, *, grow_mm=0.0, cut_top_mm=0.0,
              shift_mm=0.0, turn_deg=0.0) -> PhotoBox:
    """A copy of box made wrong on purpose.

    grow_mm: every side moved out by this much (takes in some lid).
    cut_top_mm: the top side moved in by this much (cuts off part of the
        photo).
    shift_mm: the whole box moved this far toward the photo's right side,
        same size (cuts off the left part and takes in lid on the right).
    turn_deg: the tilt made wrong by this many degrees (cuts off two
        corners and takes in lid at the other two).
    """
    px = dpi / MM_PER_INCH
    a = np.radians(box.angle)
    right = np.array([np.cos(a), np.sin(a)])   # the photo's own right
    down = np.array([-np.sin(a), np.cos(a)])   # the photo's own down
    center = np.array(box.center, dtype=float)
    center += right * shift_mm * px + down * (cut_top_mm * px / 2.0)
    return PhotoBox(tuple(center), box.width + 2 * grow_mm * px,
                    box.height + 2 * grow_mm * px - cut_top_mm * px, box.angle + turn_deg)


@pytest.fixture(scope="module", params=["photo", "drawn"])
def control(request, tmp_path_factory):
    use = request.param == "photo"
    if use and not rt.photos_available():
        pytest.skip("photos are not downloaded (run tools/make_samples.py)")
    with rt.one_opencv_thread():
        return rt.build(CONTROL_CASE, tmp_path_factory.mktemp("control"), use)


def check(made, index: int, output: np.ndarray, expected_index: int | None = None):
    expected = rt.expected_print(made, index if expected_index is None else expected_index)
    return rt.compare(output, expected, made.case.dpi, rt.lid_levels(made.case))


def test_control_true_crop_passes(control):
    """A crop at the true box passes. Without this the controls prove nothing."""
    for index in range(len(control.truth)):
        result = check(control, index, rt.true_crop(control, index))
        assert result.ok, result.problems


@pytest.mark.parametrize("change", ["turned_180", "mirrored", "wrong_photo"])
def test_control_wrong_picture_fails(control, change):
    """A turned, mirrored or wrong photo fails on content, not only size."""
    crop = rt.true_crop(control, 0)
    expected_index = 0
    if change == "turned_180":
        crop = crop[::-1, ::-1]
    elif change == "mirrored":
        crop = crop[:, ::-1]
    else:
        expected_index = 1
    result = check(control, 0, np.ascontiguousarray(crop), expected_index)
    assert not result.ok
    assert result.mean > rt.MEAN_LIMIT, result.summary()


@pytest.mark.parametrize(("change", "words"), [
    ({"cut_top_mm": 2.0}, ("cut off on the top",)),
    ({"shift_mm": 2.0}, ("cut off on the left", "lid on the right")),
    ({"grow_mm": 2.0}, ("lid on the",)),
    ({"turn_deg": 1.0}, ("worst block",)),
    ({"turn_deg": 0.5}, ()),
    ({"turn_deg": -0.3}, ()),
], ids=["cut_2mm", "shifted_2mm", "grown_2mm", "turned_1_degree", "turned_half_degree",
        "turned_0.3_degree"])
def test_control_wrong_box_fails(control, change, words):
    """A box that cuts off 2 mm of the photo, takes in 2 mm of lid, or has
    a tilt 1, 0.5 or 0.3 degree off, fails.

    The small tilts matter because many cases lay prints with a tilt of
    0.1 to 0.5 degree. A tilt error of 0.3 degree shows mostly in the strips
    along the long sides.

    The shifted and turned boxes have the right size, so only the content
    checks can catch them. The others must fail on content too, not on size
    alone.
    """
    for index in range(len(control.truth)):
        box = moved_box(control.truth[index], control.case.dpi, **change)
        result = check(control, index, rt.true_crop(control, index, box))
        content = [p for p in result.problems if not p.startswith("size")]
        assert content, f"only {result.problems} [{result.summary()}]"
        for word in words:
            assert any(word in p for p in result.problems), (word, result.problems)


WHITE_SIDE_CASE = next(c for c in CASES if c.name == "white_side_light_lid")


@pytest.fixture(scope="module", params=["photo", "drawn"])
def white_side(request, tmp_path_factory):
    use = need_photos(request.param, WHITE_SIDE_CASE)
    with rt.one_opencv_thread():
        return rt.build(WHITE_SIDE_CASE, tmp_path_factory.mktemp("white_side"), use)


@pytest.mark.parametrize(("change", "words"), [
    ({"cut_top_mm": 0.5}, ("cut off on the top",)),
    ({"grow_mm": 0.5}, ("lid on the",)),
], ids=["cut_half_mm", "grown_half_mm"])
def test_control_white_side(white_side, change, words):
    """On a print that is paper white along its top, a box 0.5 mm wrong on
    that side fails, although paper and lid differ by only a few levels.

    Print 1 of white_side_light_lid is white along its top side.
    """
    assert white_side.case.prints[0].white_edge == "top"
    assert check(white_side, 0, rt.true_crop(white_side, 0)).ok
    box = moved_box(white_side.truth[0], white_side.case.dpi, **change)
    result = check(white_side, 0, rt.true_crop(white_side, 0, box))
    for word in words:
        assert any(word in p for p in result.problems), (word, result.problems)


def test_control_file_checks(tmp_path):
    """The file checks catch an output saved in another format, bit depth,
    color, or resolution than the scan."""
    from photosplit.model import ScanImage
    case = Case("files", [Print((2, 2), (3, 2))], fmt="tiff16", gray=True)
    made = rt.Made(case, tmp_path / "files.tif", None, [], [], [], False)
    good = ScanImage(pixels=np.zeros((4, 4), np.uint16), dpi=300.0, icc_profile=None,
                     format="TIFF", path=None)
    assert rt.file_problems(made, good) == []
    for wrong in (replace(good, format="JPEG"), replace(good, pixels=np.zeros((4, 4), np.uint8)),
                  replace(good, pixels=np.zeros((4, 4, 3), np.uint16)),
                  replace(good, dpi=None), replace(good, dpi=72.0)):
        assert len(rt.file_problems(made, wrong)) == 1, wrong
