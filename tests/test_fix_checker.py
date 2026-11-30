"""tools/check_samples.py must report missing crops and previews for every scan."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_samples", ROOT / "tools" / "check_samples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_scan(name: str) -> dict:
    truth_file = SAMPLES / "truth.json"
    if not truth_file.exists():
        pytest.skip("samples/ is not present")
    scans = {s["file"]: s for s in json.loads(truth_file.read_text())["scans"]}
    if name not in scans or not (SAMPLES / name).exists():
        pytest.skip(f"{name} is not in samples/")
    return scans[name]


def test_touching_scan_fails_on_empty_output(tmp_path):
    # Here fewer photos are found than the truth has, so the boxes are not
    # compared. The crop files and the preview must still be checked.
    checker = load_checker()
    scan = sample_scan("09_touching.jpg")
    cells, problems = checker.check_scan(scan, SAMPLES, tmp_path)
    assert cells[-1] == "FAIL"
    assert any(p.startswith("09_touching_1.jpg is missing") for p in problems)
    assert "preview/09_touching.jpg is missing" in problems


def test_missing_crop_is_reported_once(tmp_path):
    checker = load_checker()
    scan = sample_scan("01_three_4x6_light.jpg")
    _, problems = checker.check_scan(scan, SAMPLES, tmp_path)
    missing = [p for p in problems if p == "01_three_4x6_light_1.jpg is missing"]
    assert len(missing) == 1
    assert "preview/01_three_4x6_light.jpg is missing" in problems


def test_unreadable_preview_is_reported(tmp_path):
    checker = load_checker()
    (tmp_path / "preview").mkdir()
    (tmp_path / "preview" / "a.jpg").write_bytes(b"not an image")
    problems = checker.check_preview(tmp_path, Path("a.jpg"))
    assert len(problems) == 1 and "cannot be read" in problems[0]
    assert checker.check_preview(tmp_path, Path("b.png")) == ["preview/b.jpg is missing"]


def test_crop_with_other_channel_count_is_reported_without_crash(tmp_path):
    # A gray crop of a color scan must be a problem, and the content check
    # must not crash on it.
    import cv2

    checker = load_checker()
    scan = sample_scan("02_two_5x7_light.jpg")
    out = tmp_path / "out"
    from photosplit.cli import main

    main([str(SAMPLES / scan["file"]), "-o", str(out)])
    crop = out / "02_two_5x7_light_1.jpg"
    cv2.imwrite(str(crop), cv2.cvtColor(cv2.imread(str(crop)), cv2.COLOR_BGR2GRAY))
    cells, problems = checker.check_scan(scan, SAMPLES, out)
    # cv2 also drops the dpi, so that problem may show up too.
    assert "02_two_5x7_light_1.jpg: dtype or channel count changed" in problems
    assert all(p.startswith("02_two_5x7_light_1.jpg: d") for p in problems)
    assert cells[-1] == "FAIL"
