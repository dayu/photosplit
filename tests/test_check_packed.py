"""Tests of tools/check_packed.py, the wide check that is run by hand.

The tool runs thousands of scans, so its own parts are checked here on a
few small ones: how it places two prints by their real distance, what it
draws on a print that must stay one photo, how it counts, and its exit
code.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from judge import outside_distance
from photosplit.detect import DOUBT_TOUCHES_BORDER
from photosplit.model import DetectResult, PhotoBox
from synth import closest_distance_inches, lid_color

ROOT = Path(__file__).resolve().parent.parent
MM = 25.4


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("change,padding,degrees", [
    ("8 mm of lid around", 80, 0), ("turned -1 degree", 0, -1),
    ("8 mm of lid, turned 2 degrees", 80, 2),
])
def test_marked_copy_transforms_only_the_paper_visible_in_the_source(tool, change, padding, degrees):
    # The estimated left corner is beyond the glass. The five vertices
    # below trace the paper that could actually have been recorded.
    pixels = np.broadcast_to(np.arange(160, dtype=np.uint8)[None, :, None], (100, 160, 3)).copy()
    paper = np.array([[-20, 50], [50, 15], [100, 65], [25, 90]], float)
    visible = np.array([[0, 40], [50, 15], [100, 65], [25, 90], [0, 50 + 20 * 40 / 45]])
    page, marks, dpi = tool.marked_copy("sample.jpg", change, pixels, [paper], 254)
    expected = visible + padding
    if degrees:
        angle = np.radians(degrees)
        center = np.array(page.shape[1::-1]) / 2 + 0.5  # warpAffine uses pixel centers
        rotate = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        expected = (expected - center) @ rotate + center
    got, expected = marks[0].astype(np.float32), expected.astype(np.float32)
    assert dpi == 254
    assert max(outside_distance(got, expected), outside_distance(expected, got)) < 0.001


@pytest.mark.parametrize("arrange", ["side", "stack"])
@pytest.mark.parametrize("tilts", [(0.0, 0.0), (2.0, 2.0), (-1.0, 1.0), (0.0, 0.5)])
@pytest.mark.parametrize("gap_mm", [0.3, 1.0, 3.0])
def test_pair_is_placed_by_its_real_closest_distance(tool, arrange, tilts, gap_mm):
    specs, canvas = tool.build_pair((3.5, 5.0), (4.0, 6.0), arrange, tilts, gap_mm, 10)
    assert closest_distance_inches(*specs) * MM == pytest.approx(gap_mm, abs=0.001)
    # Both prints lie on the canvas with 10 mm around them.
    corners = np.concatenate([tool._corners(spec) for spec in specs])
    assert corners.min() * MM == pytest.approx(10.0, abs=0.01)
    assert (np.array(canvas) - corners.max(axis=0)) * MM == pytest.approx([10.0, 10.0], abs=0.01)


def test_synthetic_benchmark_case_selection(tool):
    sets = tool.fake_sets(True)
    quick = {tool.case_key(case) for _, rows in tool.fake_sets(False).values() for _, case in rows}
    large = {tool.case_key(case) for _, rows in sets.values() for _, case in rows}
    assert len(quick) == 168 and quick < large
    assert all(case.get("dpi", tool.DEFAULTS["dpi"]) > 200
               for _, rows in sets.values() for _, case in rows)
    assert tool.chosen_sets(sets, ["classic"]).keys() >= {"classic", "classic layout"}
    with pytest.raises(SystemExit):
        tool.chosen_sets(sets, ["no such set"])


def test_dpi_cutoff_uses_rendered_resolution_even_when_metadata_is_unknown(tool, monkeypatch):
    cases = [{"known": False}, *[{"dpi": dpi, "known": False} for dpi in (199, 200, 201)]]
    monkeypatch.setattr(tool, "more_sets", lambda: {"boundary": ("dpi", [("", c) for c in cases])})
    assert tool.fake_sets(False, cut=True)["boundary"][1] == [("", cases[-1])]


@pytest.mark.parametrize("what, share", [
    ("stripe, 2 mm", 2.0 / (6 * MM)), ("collage divider", None), ("frame", None),
    ("pale patch in the middle", 0.4 * 0.3), ("plain picture", 0.0)])
def test_pale_shape_on_a_single_print(tool, what, share):
    case = {**tool.DEFAULTS, "kind": "one", "what": what, "color": "lid", "width_mm": 2.0,
            "across": "long side", "at": 0.5, "size": (6.0, 4.0), "tilt": 0.0, "margin": 12}
    lid = lid_color("light")
    picture = tool.decorated_picture(case, (6.0, 4.0), lid)
    assert picture.shape == (600, 900, 3)
    pale = (np.abs(picture.astype(np.float32) - np.array(lid, np.float32)).max(axis=2) < 6)
    if share is None:
        assert 0.01 < pale.mean() < 0.2
    else:
        assert pale.mean() == pytest.approx(share, abs=0.01)
    if what.startswith("stripe"):
        # Straight, from side to side, in the middle of the long side.
        assert pale[:, 444:456].all(axis=0).sum() == 12


def test_one_small_case_runs_and_is_judged(tool):
    case = {"kind": "pair", "first": (2.5, 3.5), "second": (2.5, 3.5), "arrange": "side",
            "tilts": (0.0, 0.0), "gap": 3.0, "margin": 10, "seed": 1, "dpi": 150}
    outcome = tool.run_fake(case)
    assert outcome["kind"] == "right" and not outcome["flagged"]
    assert outcome["found"] == outcome["placed"] == 2
    assert outcome["lost_mm"] < 0.5 and outcome["extra_mm"] < 0.5


@pytest.mark.parametrize("case", ["no doubt", "border doubt", "crash"])
def test_auto_accepted_records_detection_status_on_a_wrong_scan(tool, monkeypatch, case):
    pixels = np.zeros((100, 150, 3), np.uint8)
    left = PhotoBox((25, 50), 50, 50, 0)
    truth = [left, PhotoBox((100, 50), 50, 50, 0)]
    if case == "border doubt":
        left.doubts.append(DOUBT_TOUCHES_BORDER)

    def detect(pixels, dpi):
        if case == "crash":
            raise RuntimeError("detector failed")
        return DetectResult([left])

    monkeypatch.setattr(tool, "detect_photos", detect)
    monkeypatch.setattr(tool, "make_case_scan", lambda case: (pixels, truth))
    monkeypatch.setattr(tool, "_scan", lambda name: pixels)
    entry = {"file": "x.jpg", "prints": 2, "corners_dpi": 300,
             "corners": [p.corners().tolist() for p in truth]}
    results = [tool.run_fake({}), tool.run_real(("marks", entry, "as it is", True)),
               tool.run_real(("count", entry, "as it is", True))]
    for result in results:
        assert result["kind"] != "right" and not result["flagged"]
        assert result["auto_accepted"] == (case == "no doubt")
        assert ("error" in result) == (case == "crash")


def test_crashed_real_original_is_counted_and_written_to_json(tool, monkeypatch, tmp_path):
    entry = {"file": "missing.jpg", "prints": 2}
    monkeypatch.setattr(tool, "real_jobs", lambda: [("marks", entry, "the file as it is", None)])
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    path = tmp_path / "results.jsonl"
    assert tool.main(["real", "--workers", "1", "--max-silent", "0", "--json", str(path)]) == 1
    record = json.loads(path.read_text())
    assert record["kind"] == "lost" and record["error"] and not record["auto_accepted"]


def test_table_counts_silent_and_flagged_results_apart(tool, capsys):
    cases = [{"layout": "x", "seed": i} for i in range(5)]
    results = [{"kind": "right", "flagged": False, "doubtful": False},
               {"kind": "right", "flagged": False, "doubtful": True},
               {"kind": "lost", "flagged": False, "doubtful": False},
               {"kind": "join", "flagged": True, "doubtful": False},
               {"kind": "large", "flagged": False, "doubtful": False}]
    outcome = {tool.case_key(case): result for case, result in zip(cases, results)}
    tool.print_table("title", [("row", case) for case in cases], outcome)
    row = capsys.readouterr().out.splitlines()[-1].split()
    #       name  scans right (doubt) lost: silent / flagged   joined       too large
    assert row == ["row", "5", "2", "(1)", "1", "/", "0", "0", "/", "1", "1", "/", "0"]


@pytest.mark.parametrize("silent, limit, code", [(3, None, 0), (3, 3, 0), (3, 2, 1), (0, 0, 0)])
def test_exit_code_tells_when_silent_failures_exceed_the_limit(tool, monkeypatch, silent, limit,
                                                               code):
    seen = {}

    def fake(full, wanted, workers, list_silent):
        seen.update(full=full, wanted=wanted, workers=workers)
        return silent
    monkeypatch.setattr(tool, "fake", fake)
    args = ["fake", "--workers", "3", "--set", "one"]
    if limit is not None:
        args += ["--max-silent", str(limit)]
    assert tool.main(args) == code
    assert seen == {"full": False, "wanted": ["one"], "workers": 3}
