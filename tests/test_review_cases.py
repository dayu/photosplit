"""Cases from the reviews of the cuts carried on where prints touch.

Each case in data/review_cases.json is a check_packed case on which an
earlier version of _continued_cuts cut one print in two, along a line in
its picture that lies on the straight line of the gaps beside it. The
ordinary gap search keeps these prints whole.

See "Cuts carried on where prints touch" in DESIGN.md.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from photosplit import detect
from photosplit.model import PhotoBox

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((Path(__file__).parent / "data" / "review_cases.json").read_text())


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed_review", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _needs_photos(tool, case):
    if case.get("pictures", "").startswith("photos") and not tool.PHOTOS:
        pytest.skip("samples/photos is absent")


def _case_name(case):
    return f"{case['kind']}-{case.get('layout') or case.get('line') or case.get('what')}-{case['seed']}"


def test_packed_page_with_scattered_lid_samples_returns_a_result(tool):
    case = dict(kind="lined", layout="tall print between two columns of three",
                pattern="both sides touch, rows gap", line="white divider 1 mm",
                gap=0.6, seam=1.0, radius=0.0, tilt=0.0, margin=0, transpose=False,
                pictures="drawn", dpi=150, known=False, seed=1)
    result = tool.run_fake(case)
    assert "error" not in result, result
    assert result["found"] > 0
    assert result["kind"] == "right" or result["flagged"], result


@pytest.mark.parametrize("case", CASES["parted_not"], ids=_case_name)
def test_a_line_in_a_picture_in_line_with_gaps_does_not_cut_the_print(tool, case):
    _needs_photos(tool, case)
    result = tool.run_fake(case)
    assert result["kind"] != "lost", result


@pytest.mark.parametrize("case", CASES["flagged"])
def test_two_touching_prints_beside_an_unsure_cut_are_doubted(tool, case):
    # Two touching prints over one wide print with a divider of lid color
    # in line with the line where they touch. The wide print is cut along
    # the divider, unsure, and the pair stays one photo: the line of that
    # cut runs on across it, so it gets a doubt.
    _needs_photos(tool, case)
    result = tool.run_fake(case)
    assert result["kind"] == "right" or result["flagged"], result


def _box(x0, y0, x1, y1, *doubts):
    return PhotoBox(center=((x0 + x1) / 2.0, (y0 + y1) / 2.0), width=float(x1 - x0),
                    height=float(y1 - y0), angle=0.0, doubts=list(doubts))


def test_a_photo_that_an_unsure_cut_runs_across_gets_a_doubt():
    dpi = 300.0
    # Two halves of a wide print, cut at x = 900, unsure; one photo above
    # them, crossed by the line x = 900; one photo far to the right.
    left = _box(0, 1300, 897, 2500, detect.DOUBT_MAY_BE_ONE)
    right = _box(903, 1300, 1800, 2500, detect.DOUBT_MAY_BE_ONE)
    above = _box(0, 0, 1800, 1290)
    beside = _box(2000, 1300, 3000, 2500)
    detect._cut_runs_on([left, right, above, beside], dpi)
    assert detect.DOUBT_CUT_RUNS_ON in above.doubts
    assert detect.DOUBT_CUT_RUNS_ON not in beside.doubts


def test_no_doubt_where_the_line_parts_off_only_a_sliver():
    dpi = 300.0
    left = _box(0, 1300, 897, 2500, detect.DOUBT_MAY_BE_ONE)
    right = _box(903, 1300, 1800, 2500, detect.DOUBT_MAY_BE_ONE)
    # The line x = 900 runs 1 inch inside the edge of this photo.
    above = _box(600, 0, 1800, 1290)
    detect._cut_runs_on([left, right, above], dpi)
    assert detect.DOUBT_CUT_RUNS_ON not in above.doubts


def test_recovering_a_join_preserves_independently_measured_boxes():
    refs = [_box(0, 0, 100, 100), _box(100, 0, 200, 100)]
    joined = _box(0, 100, 300, 200, detect.DOUBT_NOT_RECTANGLE)
    parts = [_box(i, 100, i + 100, 200) for i in (0, 100, 200)]
    # The repeat search finds the same two upper prints. Its estimate
    # would take 4 px off the first print and change its angle.
    refit = _box(4, 0, 100, 100)
    refit.angle = 0.4
    found = detect._recovered_prints([*refs, joined], [refit, refs[1], *parts], 150)
    assert found is not None and found[0] is refs[0] and found[1] is refs[1]


def test_recovering_one_join_cannot_drop_a_separate_doubtful_box():
    refs = [_box(0, 0, 100, 100), _box(100, 0, 200, 100)]
    joined = _box(0, 100, 300, 200, detect.DOUBT_NOT_RECTANGLE)
    extra = _box(325, 125, 375, 175, detect.DOUBT_NOT_RECTANGLE)
    parts = [_box(i, 100, i + 100, 200) for i in (0, 100, 200)]
    assert detect._recovered_prints([*refs, joined, extra], [*refs, *parts], 150) is None


def test_two_overlapping_references_cannot_count_as_independent_prints():
    refs = [_box(0, 0, 100, 100), _box(10, 0, 110, 100)]
    joined = _box(0, 100, 300, 200, detect.DOUBT_NOT_RECTANGLE)
    parts = [_box(i, 100, i + 100, 200) for i in (0, 100, 200)]
    assert detect._recovered_prints([*refs, joined], [refs[0], *parts], 150) is None


def test_reference_prints_cannot_themselves_be_doubtful_joins():
    refs = [_box(0, 0, 100, 100, detect.DOUBT_NOT_RECTANGLE),
            _box(100, 0, 200, 100, detect.DOUBT_TOO_BIG)]
    joined = _box(0, 100, 300, 200, detect.DOUBT_NOT_RECTANGLE)
    parts = [_box(i, 100, i + 100, 200) for i in (0, 100, 200)]
    assert detect._recovered_prints([*refs, joined], [*refs, *parts], 150) is None


def test_recovered_parts_must_reach_the_existing_four_sides():
    refs = [_box(0, 0, 100, 100), _box(100, 0, 200, 100)]
    joined = _box(0, 100, 300, 200, detect.DOUBT_NOT_RECTANGLE)
    parts = [_box(i, 100, i + 100, 200) for i in (0, 100)]
    assert detect._recovered_prints([*refs, joined], [*refs, *parts], 150) is None


def test_paper_missing_from_the_interior_of_a_join_vetoes_its_replacement():
    whole = [_box(0, 0, 300, 100)]
    ends = [_box(0, 0, 100, 100), _box(200, 0, 300, 100)]
    lid = np.zeros((100, 300), bool)
    gaps = detect._Gaps([], None, 0.0, lid, 4.0, False, lid.copy())
    assert not detect._keeps_visible_paper(whole, ends, gaps, gaps, lid.shape)


def test_empty_lid_in_a_joined_box_can_be_left_uncovered():
    whole = [_box(0, 0, 200, 200)]
    parts = [_box(0, 0, 100, 100), _box(0, 100, 100, 200), _box(100, 100, 200, 200)]
    lid = np.zeros((200, 200), bool)
    lid[:100, 100:] = True
    gaps = detect._Gaps([], None, 0.0, np.zeros_like(lid), 4.0, False, lid)
    assert detect._keeps_visible_paper(whole, parts, gaps, gaps, lid.shape)


def test_substantially_overlapping_recovered_crops_are_rejected():
    whole = [_box(0, 0, 180, 100)]
    parts = [_box(0, 0, 100, 100), _box(80, 0, 180, 100)]
    lid = np.zeros((100, 180), bool)
    gaps = detect._Gaps([], None, 0.0, lid, 4.0, False, lid.copy())
    assert not detect._keeps_visible_paper(whole, parts, gaps, gaps, lid.shape)


@pytest.mark.parametrize("level, channels, supported", [
    (210, 3, True), (210, 1, True), (236, 3, False), (255, 3, False),
    (90, 3, False), ((212, 201, 213), 3, False),
])
def test_shaded_lid_has_a_narrow_neutral_brightness_ridge(level, channels, supported):
    first, second = _box(0, 0, 118, 100), _box(122, 0, 240, 100)
    pixels = np.full((100, 240, channels), 70, np.float32)
    pixels[:, 118:122, :] = level
    lid_color = np.full(channels, 236, np.float32)
    assert detect._shaded_gap_between(first, second, pixels, lid_color,
                                      np.ones(2), 4.0) == supported


@pytest.mark.parametrize("evidence, accepted", [
    ("shade across the missing run", True),
    ("ordinary lid spans the run", False),
    ("shade elsewhere on the same edge", False),
])
def test_shade_must_explain_the_break_in_the_actual_gap(evidence, accepted):
    # Two papers face one another across a 1 mm lid strip. Along most of
    # the common side their edges shade it from 236 to 210. A dark line
    # elsewhere on that side must not borrow this evidence.
    dpi = detect.GAP_DPI
    pixels = np.full((300, 400, 3), 80, np.uint8)
    pixels[:, :197] = 50
    pixels[:, 197:203] = 236
    pixels[15:235, 197:203] = 210
    thin = np.zeros(pixels.shape[:2], bool)
    thin[:, 197:203] = True
    thin[15:235, 197:203] = False
    low, high = 25, 225
    if evidence == "ordinary lid spans the run":
        # A narrow bright stripe beside ordinary lid gives the same ridge
        # evidence but the gap search could already bridge this 2 mm break.
        thin[15:235, 196] = True
        thin[130:142, 196] = False
        pixels[15:235, 196] = 236
        pixels[130:142, 196] = 50
    elif evidence == "shade elsewhere on the same edge":
        low, high = 245, 297
        thin[low:high, 197:203] = False
        pixels[low:high, 197:203] = 90
    line = (np.array([200., low]), np.array([200., high]), False, False)
    gaps = detect._Gaps([line], np.full(3, 236), 0., thin, dpi / 25.4, False, np.zeros_like(thin))
    gaps.continued.add(0)
    pieces = [_box(0, 0, 197, 300), _box(203, 0, 400, 300)]
    assert detect._separated_by_shade([_box(0, 0, 400, 300)], pieces, pixels, dpi, gaps) == accepted


def test_rectangle_encloses_the_intersections_of_two_skewed_pairs_of_paper_edges():
    # A small shear changes the apparent angle of the long sides. Either
    # pair alone leaves the location of two paper corners unmeasured.
    edges = detect._side_frames((100, 150), 100, 200, 0)
    corners = np.array([[49, 50], [149, 50], [151, 250], [51, 250]], dtype=float)
    points = [corners[[0, 1]], corners[[3, 2]], corners[[0, 3]], corners[[1, 2]]]
    signs = (1, -1, -1, 1)
    turns = {}
    for i, (_, along, inward, _) in enumerate(edges):
        side = points[i][1] - points[i][0]
        turns[i] = signs[i] * np.degrees(np.arctan((side @ inward) / (side @ along)))
    center, (angle, width, height, _) = detect._enclose_paper_edges(
        list(enumerate(edges)), points, turns, signs, [None] * 4, 300)
    # The enclosing rectangle follows the long sloping edges, retaining
    # the paper at both ends while leaving less lid than an upright crop.
    assert width * height < 102 * 200 - 100
    for middle, _, inward, _ in detect._side_frames(center, width, height, angle):
        assert min((corners - middle) @ inward) >= -0.001

    farther = [points[0] - np.array([0, 15]), None, None, None]
    assert detect._enclose_paper_edges(
        list(enumerate(edges)), points, turns, signs, farther, 300) is None


def test_paper_shadows_between_staggered_prints_preserve_five_whole_crops():
    from judge import judge
    from synth import PhotoSpec, make_scan

    # Each paper casts a 2 mm shadow toward the opposite column. Only the
    # bottom-left paper lies 1.1 mm from the other column; farther up the
    # strip of lid is 3 mm wide. All pictures are generated by make_scan.
    dpi = 240
    specs = []
    for x, y, w, h, angle, side in [
        (58.6, 42.5, 127, 89, -0.35, "right"),
        (58.6, 132.5, 127, 89, 0.0, "right"),
        (60.5, 222.5, 127, 89, 0.35, "right"),
        (169.6, 61.5, 89, 127, 0.35, "left"),
        (169.6, 189.5, 89, 127, 0.0, "left"),
    ]:
        specs.append(PhotoSpec(center_inches=(x / 25.4, y / 25.4),
                               size_inches=(w / 25.4, h / 25.4), angle=angle,
                               shadow_sides={side: (0.11, 2.0)}, corner_radius_mm=0.5))
    pixels, truth = make_scan(specs, canvas_inches=(214 / 25.4, 269 / 25.4),
                              dpi=dpi, seed=37, lid_level=235)
    result = detect.detect_photos(pixels, dpi)
    verdict = judge(result.photos, result.doubts, [print_.corners() for print_ in truth],
                    pixels.shape, dpi / 25.4)
    assert verdict.kind == "right", verdict


@pytest.mark.parametrize("partner, accepted", [
    ("preserved print", True), ("another new piece", False), ("undocumented doubt", False),
    ("both old and new", False),
])
def test_separate_neighbour_is_the_only_partner_to_a_doubt(partner, accepted):
    refs = [_box(0, 0, 100, 100), _box(100, 0, 200, 100)]
    joined = _box(0, 100, 200, 200, detect.DOUBT_NOT_RECTANGLE)
    pieces = [_box(0, 100, 100, 200, detect.DOUBT_MAY_BE_ONE), _box(100, 100, 200, 200)]
    # The first piece can be the old reference's uncertain neighbour across
    # its top. A doubt along the cut between the new pieces vetoes the retry.
    partners = {
        "preserved print": {id(refs[0])},
        "another new piece": {id(pieces[1])},
        "both old and new": {id(refs[0]), id(pieces[1])},
        "undocumented doubt": set(),
    }
    recovered = detect._recovered_prints(
        [*refs, joined], [*refs, *pieces], 150, {id(pieces[0]): partners[partner]})
    assert (recovered is not None) == accepted


@pytest.mark.parametrize("x, start, end, accepted", [
    (120, 0, 100, True), (127, 0, 100, False),
    (120, 0, 40, False), (120, -50, 150, False),
])
def test_verified_extension_must_coincide_with_both_facing_edges(x, start, end, accepted):
    first, second = _box(0, 0, 118, 100), _box(122, 0, 240, 100)
    pixels = np.full((100, 240, 3), 70, np.float32)
    extension = np.array([[x, start], [x, end]], dtype=float)
    assert detect._shaded_gap_between(
        first, second, pixels, np.full(3, 236.), np.ones(2), 4.0, [extension]) == accepted


@pytest.mark.parametrize("known", [False, True])
def test_recovered_scan_keeps_the_cut_doubt_on_a_clipped_print(tool, known):
    from judge import judge
    from real_truth import marked_corners

    name = "packed_touch_a.jpg"
    if not (ROOT / "samples" / "real" / name).is_file():
        pytest.skip(f"{name} is absent")
    entry = next(row for row in tool.real_entries() if row["file"] == name)
    pixels, corners, dpi = tool.marked_copy(
        name, "turned -1 degree", tool._scan(name), marked_corners(entry), tool.real_dpi(entry))
    result = detect.detect_photos(pixels, dpi if known else None)
    assert len(result.photos) == len(corners)
    verdict = judge(result.photos, result.doubts, corners, pixels.shape,
                    tool.MARKED_TOLERANCE_MM * dpi / tool.MM)
    assert verdict.kind == "right"
    # The second look found an uncertain cut across the lower-left print
    # (third mark). Keeping its first-pass box must retain that warning,
    # including when the box does cover all the paper visible on the glass.
    center = corners[2].mean(axis=0)
    lower_left = min(result.photos, key=lambda p: np.linalg.norm(p.center - center))
    assert detect.DOUBT_CUT_CROSSES in lower_left.doubts
