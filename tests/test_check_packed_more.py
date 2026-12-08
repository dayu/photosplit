"""Tests of the sets of tools/check_packed.py built during the reviews of the
cut fixes (more_sets), and of its --shard and --json options.

The sets run thousands of scans, so these tests check the cheap parts: that
each set is there when named and absent from the quick run, that the new
layouts place no print over another, that one case of every new kind of
scan builds, and that shards split the cases without loss or overlap.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from photosplit.model import PhotoBox

ROOT = Path(__file__).resolve().parent.parent
MM = 25.4


@pytest.fixture(scope="module")
def tool():
    path = ROOT / "tools" / "check_packed.py"
    spec = importlib.util.spec_from_file_location("tools_check_packed_more", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _overlap_sq_mm(rects) -> float:
    polygons = [np.float32(PhotoBox((x, y), w, h, a).corners()) for x, y, w, h, a in rects]
    worst = 0.0
    for i in range(len(polygons)):
        for j in range(i + 1, len(polygons)):
            worst = max(worst, float(cv2.intersectConvexConvex(polygons[i], polygons[j])[0]))
    return worst * MM * MM


def test_more_sets_run_when_named_and_in_the_large_run(tool):
    quick = tool.fake_sets(False)
    named = tool.fake_sets(False, cut=True)
    large = tool.fake_sets(True)
    for name in tool.MORE_SETS:
        assert name not in quick
        assert name in named and name in large
    assert named["sandwich"][1] and large["sandwich"][1]
    keys = {tool.case_key(c) for _, rows in quick.values() for _, c in rows}
    assert len(keys) < 4000
    chosen = tool.chosen_sets(named, ["quick"])
    assert chosen.keys() == quick.keys()
    chosen = tool.chosen_sets(named, ["more"])
    assert {name.split()[0] for name in chosen} == set(tool.MORE_SETS)


def test_no_two_prints_overlap_in_the_new_layouts(tool):
    sets = tool.more_sets()
    seen = set()
    for name in ("blocks", "under", "sandwich", "cutline10", "graycut"):
        for _, case in sets[name][1]:
            case = {**tool.DEFAULTS, **tool.CUT_DEFAULTS, **case}
            key = tool.case_key(case)
            if key in seen:
                continue
            seen.add(key)
            rects = {"cut": tool.cut_rects, "cutline": tool.cutline_rects,
                     "cutother": tool.cutother_rects}[case["kind"]](case)
            assert _overlap_sq_mm(rects) < 0.01, case
    for name in ("layouts",):
        for _, case in sets[name][1]:
            if case["kind"] == "lined":
                rects = [tool._rect(*r) for r in tool.lined_rects(case)[0]]
                assert _overlap_sq_mm(rects) < 0.01, case


def test_sandwich_gaps_lie_on_the_line_on_both_sides(tool):
    case = {**tool.DEFAULTS, **tool.CUT_DEFAULTS, "kind": "cutline", "contact": "lid between",
            "beside": "two prints on both sides, their gaps on the line",
            "line": "collage divider, lid color 1.5 mm"}
    rects = tool.cutline_rects(case)
    big = rects[0]
    line_y = big[1] - big[3] / 2 + tool.CUTLINE_AT * big[3]
    left = [r for r in rects[1:] if r[0] < big[0]]
    right = [r for r in rects[1:] if r[0] > big[0]]
    assert len(left) == len(right) == 2
    for pair in (left, right):
        upper, lower = sorted(pair, key=lambda r: r[1])
        assert (upper[1] + upper[3] / 2 + lower[1] - lower[3] / 2) / 2 == pytest.approx(line_y)


@pytest.mark.parametrize("name", ["nocontact", "layouts", "blocks", "under", "cutline10",
                                  "graycut", "sandwich", "shaded", "collage", "lineprint",
                                  "patches", "horizon", "warm"])
def test_one_case_of_every_new_set_builds(tool, name):
    sets = tool.more_sets()
    if name not in sets:
        pytest.skip("needs samples/photos")
    rows = sets[name][1]
    # The cheapest case: 150 dpi, and the smallest number of prints.
    case = next(c for _, c in rows if c.get("dpi", 150) == 150)
    pixels, truth = tool.make_case_scan(case)
    assert pixels.dtype == np.uint8 and pixels.ndim == 3
    assert len(truth) >= 1
    h, w = pixels.shape[:2]
    for box in truth:
        # Every print lies at least partly on the scan.
        x, y = box.center
        assert -box.width < x < w + box.width and -box.height < y < h + box.height


def test_random_columns_never_overlap(tool):
    for columns in (2, 3):
        for seed in range(200):
            assert _overlap_sq_mm(tool.random_columns(seed, columns)) < 0.01


@pytest.mark.parametrize("text, chosen, total", [("0/3", {0}, 3), ("0-2,5/9", {0, 1, 2, 5}, 9),
                                                 ("98/99", {98}, 99)])
def test_shard_text_is_read(tool, text, chosen, total):
    assert tool.parse_shard(text) == (chosen, total)


@pytest.mark.parametrize("text", ["3/3", "a/3", "1", "-1/3", "0/0"])
def test_bad_shard_text_stops_the_run(tool, text):
    with pytest.raises(SystemExit):
        tool.parse_shard(text)


def _cheap(case):
    return {"kind": "right", "flagged": False, "doubtful": False, "lost_mm": 0.0,
            "extra_mm": float("inf"), "found": 1, "placed": 1, "seconds": 0.0}


def test_capture_dpi_filter_includes_cases_with_unknown_dpi(tool, monkeypatch, tmp_path):
    cases = [{"dpi": dpi, "known": known} for dpi in (300, 600) for known in (False, True)]
    sets = {"trial": ("test cases", [("row", case) for case in cases])}
    monkeypatch.setattr(tool, "fake_sets", lambda full, cut: sets)
    monkeypatch.setattr(tool, "run_fake", _cheap)
    path = tmp_path / "results.jsonl"
    assert tool.main(["fake", "--fake-dpi", "600", "--workers", "1", "--json", str(path)]) == 0
    keys = [json.loads(row)["key"] for row in path.read_text().splitlines()]
    assert sorted(keys) == sorted(tool.case_key(case) for case in cases if case["dpi"] == 600)


def test_shards_split_the_cases_without_loss_or_overlap(tool, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tool, "run_fake", _cheap)
    seen = []
    for i in range(3):
        path = tmp_path / f"{i}.json"
        assert tool.main(["fake", "--set", "sandwich", "--workers", "2", "--shard", f"{i}/3",
                          "--json", str(path)]) == 0
        seen.append([json.loads(line) for line in path.read_text().splitlines()])
    whole = tmp_path / "all.json"
    tool.main(["fake", "--set", "sandwich", "--workers", "2", "--json", str(whole)])
    everything = {json.loads(line)["key"] for line in whole.read_text().splitlines()}
    keys = [{r["key"] for r in records} for records in seen]
    assert set().union(*keys) == everything and sum(map(len, keys)) == len(everything)
    expected = {tool.case_key(c) for _, c in tool.more_sets()["sandwich"][1] if c["dpi"] > 200}
    assert everything == expected
    record = seen[0][0]
    assert record["part"] == "fake" and record["sets"] == ["sandwich"]
    assert record["kind"] == "right" and record["extra_mm"] is None   # inf is written as null
    capsys.readouterr()


def test_every_real_job_has_its_own_key(tool):
    jobs = tool.real_jobs()
    if not jobs:
        pytest.skip("samples/real is not there")
    keys = [tool.real_key(job) for job in jobs]
    assert len(set(keys)) == len(keys)
