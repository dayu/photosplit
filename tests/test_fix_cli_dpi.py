"""Two resolution values that are almost equal, and the leftover-file listing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from photosplit import cli
from photosplit.imagefile import read_image
from photosplit.model import DetectResult, PhotoBox

LID = 238
EDGE = 150


def _put_print(canvas: np.ndarray, top: int, left: int, h: int, w: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Textured content, darker than the lid.
    content = rng.integers(40, 200, size=(h, w, 3)).astype(np.uint8)
    content[:2, :] = EDGE
    content[-2:, :] = EDGE
    content[:, :2] = EDGE
    content[:, -2:] = EDGE
    canvas[top : top + h, left : left + w] = content


def _write_two_print_scan(path: Path, dpi: tuple[float, float]) -> Path:
    canvas = np.full((1650, 1170, 3), LID, dtype=np.uint8)
    _put_print(canvas, 150, 200, 205, 135, seed=1)  # 1.35 x 2.05 inches
    _put_print(canvas, 800, 300, 400, 600, seed=2)  # 6 x 4 inches
    Image.fromarray(canvas).save(path, dpi=dpi)
    return path


def test_near_equal_resolutions_are_one_value(tmp_path, capsys):
    scan = _write_two_print_scan(tmp_path / "page.png", (100, 100.1))
    code = cli.main([str(scan)])
    line = capsys.readouterr().out
    out = tmp_path / "out"
    assert (out / "page_1.png").exists(), line
    assert (out / "page_2.png").exists(), line
    assert not (out / "page_3.png").exists(), line
    assert "small region" not in line
    assert "not square" not in line
    assert "size check skipped" not in line
    assert code == 0, line
    # The photo files keep the scan's own values.
    saved = read_image(out / "page_1.png")
    assert saved.dpi == read_image(scan).dpi
    assert saved.dpi_y == read_image(scan).dpi_y


def test_near_equal_resolutions_reach_detection_as_the_value_across(
        tmp_path, monkeypatch, capsys):
    calls = []

    def stand_in(pixels, dpi):
        calls.append(dpi)
        return DetectResult(photos=[PhotoBox((300.0, 300.0), 200.0, 100.0, 0.0)],
                            size_check_skipped=dpi is None)

    monkeypatch.setattr(cli, "detect_photos", stand_in)
    scan = _write_two_print_scan(tmp_path / "page.png", (100, 100.1))
    recorded = read_image(scan).dpi
    # --dpi does not replace a usable value from the file.
    assert cli.main([str(scan), "--dpi", "300"]) == 0
    assert calls == [recorded]
    assert "not square" not in capsys.readouterr().out


def test_clearly_different_resolutions_keep_the_non_square_handling(
        tmp_path, monkeypatch, capsys):
    calls = []

    def stand_in(pixels, dpi, *, pixel_height):
        calls.append((dpi, pixel_height))
        return DetectResult(photos=[PhotoBox((300.0, 300.0), 200.0, 100.0, 0.0)],
                            size_check_skipped=dpi is None)

    monkeypatch.setattr(cli, "detect_photos", stand_in)
    scan = _write_two_print_scan(tmp_path / "page.png", (100, 102))
    assert cli.main([str(scan)]) == 0
    recorded = read_image(scan)
    assert calls == [(None, recorded.dpi / recorded.dpi_y)]
    line = capsys.readouterr().out
    assert "the pixels are not square, 100 dpi across and 102 dpi down" in line


def _plain_scan(path: Path) -> Path:
    Image.fromarray(np.full((400, 300, 3), LID, dtype=np.uint8)).save(path, dpi=(100, 100))
    return path


def test_output_folder_is_listed_once_per_run(tmp_path, monkeypatch, capsys):
    scans = tmp_path / "scans"
    scans.mkdir()
    for name in ["a.png", "b.png", "c.png"]:
        _plain_scan(scans / name)
    one = [PhotoBox((150.0, 200.0), 100.0, 80.0, 0.0)]
    two = one + [PhotoBox((150.0, 320.0), 100.0, 60.0, 0.0)]

    # First run: two photos for each scan.
    monkeypatch.setattr(cli, "detect_photos", lambda pixels, dpi: DetectResult(photos=two))
    assert cli.main([str(scans)]) == 0
    assert "earlier" not in capsys.readouterr().out

    # Second run: one photo each. Count how often the folder is listed.
    listed = []
    real = cli._file_names

    def counting(folder):
        listed.append(folder)
        return real(folder)

    monkeypatch.setattr(cli, "_file_names", counting)
    monkeypatch.setattr(cli, "detect_photos", lambda pixels, dpi: DetectResult(photos=one))
    assert cli.main([str(scans)]) == 0
    assert listed == [scans / "out"]
    lines = capsys.readouterr().out.splitlines()
    for name in ["a", "b", "c"]:
        line = next(text for text in lines if text.startswith(f"{name}.png"))
        assert f"left from an earlier one: {name}_2.png" in line
        # Files this run wrote are never named.
        assert f"{name}_1.png" not in line.split("left from")[1]


def test_new_output_folder_reports_no_leftovers(tmp_path, monkeypatch, capsys):
    scans = tmp_path / "scans"
    scans.mkdir()
    for name in ["a.png", "b.png"]:
        _plain_scan(scans / name)
    two = [PhotoBox((150.0, 200.0), 100.0, 80.0, 0.0),
           PhotoBox((150.0, 320.0), 100.0, 60.0, 0.0)]
    monkeypatch.setattr(cli, "detect_photos", lambda pixels, dpi: DetectResult(photos=two))
    out = tmp_path / "new" / "folder"
    assert cli.main([str(scans), "-o", str(out)]) == 0
    assert "earlier" not in capsys.readouterr().out
    assert (out / "a_2.png").exists() and (out / "b_2.png").exists()
