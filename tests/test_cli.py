"""Tests for the command line. detect_photos is replaced by a stand-in."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from photosplit import cli
from photosplit.imagefile import read_image, write_image
from photosplit.model import DetectResult, PhotoBox, ScanImage

DPI = 100
SCAN_W, SCAN_H = 850, 1100  # 8.5 x 11 inches at 100 dpi


def two_boxes() -> list[PhotoBox]:
    return [
        PhotoBox(center=(425.0, 300.0), width=600.0, height=400.0, angle=0.0),
        PhotoBox(center=(425.0, 800.0), width=400.0, height=300.0, angle=5.0),
    ]


def make_pixels(dtype=np.uint8, gray=False) -> np.ndarray:
    rng = np.random.default_rng(1)
    top = 255 if dtype == np.uint8 else 65535
    shape = (SCAN_H, SCAN_W) if gray else (SCAN_H, SCAN_W, 3)
    return rng.integers(0, top, size=shape, endpoint=True).astype(dtype)


def write_scan(path: Path, fmt="JPEG", dpi=DPI, dtype=np.uint8, icc=None) -> Path:
    pixels = make_pixels(dtype)
    like = ScanImage(pixels=pixels, dpi=dpi, icc_profile=icc, format=fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_image(path, pixels, like)
    return path


def snapshot(folder: Path) -> dict[str, str]:
    """Hash of every file under the folder, by relative path."""
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


class FakeDetect:
    """Stand-in for detect_photos. Records each call."""

    def __init__(self, photos=None, doubts=None):
        self.photos = two_boxes() if photos is None else photos
        self.doubts = doubts or []
        self.calls: list[tuple[tuple[int, ...], float | None]] = []

    def __call__(self, pixels, dpi, *, pixel_height=1.0):
        self.calls.append((pixels.shape, dpi))
        return DetectResult(
            photos=[
                PhotoBox(
                    center=p.center,
                    width=p.width,
                    height=p.height,
                    angle=p.angle,
                    warnings=list(p.warnings),
                    doubts=list(p.doubts),
                )
                for p in self.photos
            ],
            doubts=list(self.doubts),
            size_check_skipped=dpi is None,
        )


@pytest.fixture
def fake(monkeypatch) -> FakeDetect:
    stand_in = FakeDetect()
    monkeypatch.setattr(cli, "detect_photos", stand_in)
    return stand_in


# ---- file and folder input, output folder, names ----


def test_file_input_default_output(tmp_path, fake, capsys):
    scan = write_scan(tmp_path / "scans" / "scan01.jpg")
    assert cli.main([str(scan)]) == 0
    out = tmp_path / "scans" / "out"
    assert sorted(p.name for p in out.iterdir()) == [
        "preview",
        "scan01_1.jpg",
        "scan01_2.jpg",
    ]
    assert (out / "preview" / "scan01.jpg").is_file()
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("scan01.jpg: 2 photos")


def test_folder_input_default_output(tmp_path, fake, capsys):
    scans = tmp_path / "scans"
    write_scan(scans / "b.jpg")
    write_scan(scans / "a.png", fmt="PNG")
    write_scan(scans / "c.tif", fmt="TIFF")
    assert cli.main([str(scans)]) == 0
    out = scans / "out"
    names = sorted(p.name for p in out.iterdir() if p.is_file())
    assert names == ["a_1.png", "a_2.png", "b_1.jpg", "b_2.jpg", "c_1.tif", "c_2.tif"]
    assert sorted(p.name for p in (out / "preview").iterdir()) == [
        "a.jpg",
        "b.jpg",
        "c.jpg",
    ]
    lines = capsys.readouterr().out.strip().splitlines()
    # One line per scan, in sorted name order.
    assert [line.split(":")[0] for line in lines] == ["a.png", "b.jpg", "c.tif"]


def test_explicit_output_folder(tmp_path, fake):
    scans = tmp_path / "scans"
    write_scan(scans / "s.jpg")
    out = tmp_path / "elsewhere" / "deep"
    assert cli.main([str(scans), "-o", str(out)]) == 0
    assert (out / "s_1.jpg").is_file()
    assert (out / "s_2.jpg").is_file()
    assert (out / "preview" / "s.jpg").is_file()
    assert not (scans / "out").exists()


def test_outputs_keep_format_and_extension_spelling(tmp_path, fake):
    scans = tmp_path / "scans"
    write_scan(scans / "Upper.JPG")
    write_scan(scans / "long.jpeg")
    write_scan(scans / "t.TIFF", fmt="TIFF")
    assert cli.main([str(scans)]) == 0
    out = scans / "out"
    assert read_image(out / "Upper_1.JPG").format == "JPEG"
    assert read_image(out / "long_2.jpeg").format == "JPEG"
    assert read_image(out / "t_1.TIFF").format == "TIFF"


def test_numbering_follows_detect_order_and_crop_sizes(tmp_path, fake):
    scan = write_scan(tmp_path / "scan.png", fmt="PNG")
    assert cli.main([str(scan)]) == 0
    out = tmp_path / "out"
    first = read_image(out / "scan_1.png")
    second = read_image(out / "scan_2.png")
    # Each output is as big as its box. Nothing is trimmed.
    assert first.pixels.shape == (400, 600, 3)
    assert second.pixels.shape == (300, 400, 3)
    # A straight photo is a plain copy of the scan pixels inside the box.
    source = read_image(scan).pixels
    assert np.array_equal(first.pixels, source[100:500, 125:725])


def test_outputs_keep_dpi_profile_and_bit_depth(tmp_path, fake):
    icc = b"fake profile bytes" * 10
    scan = write_scan(tmp_path / "deep.tif", fmt="TIFF", dpi=300, dtype=np.uint16, icc=icc)
    assert cli.main([str(scan)]) == 0
    result = read_image(tmp_path / "out" / "deep_1.tif")
    assert result.pixels.dtype == np.uint16
    assert result.dpi == 300
    assert result.icc_profile == icc
    assert fake.calls == [((SCAN_H, SCAN_W, 3), 300)]


def test_preview_is_a_small_jpeg(tmp_path, fake):
    scan = write_scan(tmp_path / "deep.tif", fmt="TIFF", dtype=np.uint16)
    assert cli.main([str(scan)]) == 0
    preview = read_image(tmp_path / "out" / "preview" / "deep.jpg")
    assert preview.format == "JPEG"
    assert preview.pixels.dtype == np.uint8
    assert max(preview.pixels.shape[:2]) <= 1200


def test_previews_do_not_collide_for_same_name(tmp_path, fake):
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg")
    write_scan(scans / "a.png", fmt="PNG")
    assert cli.main([str(scans)]) == 0
    names = sorted(p.name for p in (scans / "out" / "preview").iterdir())
    assert names == ["a.jpg.jpg", "a.png.jpg"]


def test_previews_do_not_collide_for_three_similar_names(tmp_path, fake):
    """a.jpg and a.png share a name, and a.jpg.png looks like the way out."""
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg")
    write_scan(scans / "a.png", fmt="PNG")
    write_scan(scans / "a.jpg.png", fmt="PNG")
    assert cli.main([str(scans)]) == 0
    names = sorted(p.name for p in (scans / "out" / "preview").iterdir())
    assert len(names) == 3
    assert names == ["a.jpg.jpg", "a.jpg.png.jpg", "a.png.jpg"]


@pytest.mark.parametrize("names", [
    ["a.jpg", "a.png", "a.jpg.png"],
    ["a.jpg", "a.png", "a.jpg.png", "a.png.tif", "a.jpg.jpg", "a.tif"],
    ["A.jpg", "a.png", "a.JPG.png", "A.jpg.PNG.tif"],
    ["s.jpg", "s.jpeg", "s.jpg.jpeg", "s.jpeg.jpg", "s.jpeg.jpg.png"],
])
def test_preview_names_are_never_shared(names):
    scans = [Path("scans") / name for name in sorted(names)]
    previews = cli._preview_names(scans)
    assert sorted(previews) == scans
    lowered = [name.lower() for name in previews.values()]
    assert len(set(lowered)) == len(scans)
    assert all(name.endswith(".jpg") for name in previews.values())


def test_unique_scan_names_keep_the_short_preview_name():
    scans = [Path("scans") / name for name in ("a.jpg", "b.png", "c.tif")]
    assert list(cli._preview_names(scans).values()) == ["a.jpg", "b.jpg", "c.jpg"]


# ---- a scan whose extension does not match its content ----


def test_wrong_extension_is_corrected_in_the_output_names(tmp_path, fake, capsys):
    scans = tmp_path / "scans"
    write_scan(scans / "really_jpeg.png", fmt="JPEG")
    write_scan(scans / "really_tiff.jpg", fmt="TIFF")
    write_scan(scans / "really_png.TIF", fmt="PNG")
    write_scan(scans / "fine.jpeg", fmt="JPEG")
    assert cli.main([str(scans)]) == 0
    out = scans / "out"
    names = sorted(p.name for p in out.iterdir() if p.is_file())
    assert names == [
        "fine_1.jpeg", "fine_2.jpeg",
        "really_jpeg_1.jpg", "really_jpeg_2.jpg",
        "really_png_1.png", "really_png_2.png",
        "really_tiff_1.tif", "really_tiff_2.tif",
    ]
    # Every output holds the format its extension says.
    assert read_image(out / "really_jpeg_1.jpg").format == "JPEG"
    assert read_image(out / "really_png_2.png").format == "PNG"
    assert read_image(out / "really_tiff_1.tif").format == "TIFF"
    lines = {line.split(":")[0]: line for line in capsys.readouterr().out.splitlines()}
    assert "the file holds JPEG data, so the photos are saved as .jpg" in lines["really_jpeg.png"]
    assert "the file holds TIFF data, so the photos are saved as .tif" in lines["really_tiff.jpg"]
    assert "the file holds PNG data, so the photos are saved as .png" in lines["really_png.TIF"]
    assert "the file holds" not in lines["fine.jpeg"]


def test_corrected_extension_does_not_take_another_scans_names(tmp_path, monkeypatch):
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg", fmt="JPEG")
    write_scan(scans / "a.png", fmt="JPEG")   # JPEG data, would also give a_1.jpg
    write_scan(scans / "a.tif", fmt="JPEG")   # and so would this one
    sizes = iter([(600.0, 400.0), (500.0, 300.0), (400.0, 200.0)])

    def detect(pixels, dpi):
        width, height = next(sizes)
        return DetectResult(photos=[PhotoBox((425.0, 300.0), width, height, 0.0)])

    monkeypatch.setattr(cli, "detect_photos", detect)
    assert cli.main([str(scans)]) == 0
    out = scans / "out"
    names = sorted(p.name for p in out.iterdir() if p.is_file())
    assert names == ["a.png_1.jpg", "a.tif_1.jpg", "a_1.jpg"]
    # Each scan's photo is its own: the well-named scan keeps the design's name.
    assert read_image(out / "a_1.jpg").pixels.shape[:2] == (400, 600)
    assert read_image(out / "a.png_1.jpg").pixels.shape[:2] == (300, 500)
    assert read_image(out / "a.tif_1.jpg").pixels.shape[:2] == (200, 400)


def test_output_names_plan_has_no_shared_names(tmp_path):
    scans = tmp_path / "scans"
    for name, fmt in [("a.jpg", "JPEG"), ("a.png", "JPEG"), ("a.png.jpg", "JPEG"),
                      ("a.tiff", "JPEG"), ("b.png", "PNG"), ("B.PNG.tif", "PNG")]:
        write_scan(scans / name, fmt=fmt)
    paths = cli._find_scans(scans)
    plan = cli._output_names(paths)
    assert plan[scans / "a.jpg"] == ("a", ".jpg")
    assert plan[scans / "a.png.jpg"] == ("a.png", ".jpg")
    assert plan[scans / "b.png"] == ("b", ".png")
    firsts = [f"{start}_1{extension}".lower() for start, extension in plan.values()]
    assert len(set(firsts)) == len(paths)
    assert all(extension == ".jpg" for path, (_, extension) in plan.items()
               if path.name.startswith("a"))


def test_unreadable_scan_keeps_its_extension_in_the_plan(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    assert cli._output_names([path]) == {path: ("broken", ".png")}


def test_two_resolutions_reach_the_outputs_and_the_report(tmp_path, fake, capsys):
    scan = tmp_path / "scan.tif"
    pixels = make_pixels()
    write_image(scan, pixels, ScanImage(pixels=pixels, dpi=100.0, icc_profile=None,
                                        format="TIFF", dpi_y=200.0))
    assert cli.main([str(scan)]) == 0
    for number in (1, 2):
        saved = read_image(tmp_path / "out" / f"scan_{number}.tif")
        assert (saved.dpi, saved.dpi_y) == (100.0, 200.0)
    line = capsys.readouterr().out
    # The pixels are not square, so the size checks are skipped and the
    # sizes in the report come from both values: 600 x 400 px is 6 x 2 in.
    assert fake.calls[0][1] is None
    assert "the pixels are not square, 100 dpi across and 200 dpi down" in line
    assert "use --dpi" not in line
    assert "1: 6.00 x 2.00 in" in line


# ---- which files are picked up ----


def test_other_extensions_skipped_without_message(tmp_path, fake, capsys):
    scans = tmp_path / "scans"
    write_scan(scans / "s.jpg")
    (scans / "notes.txt").write_text("hello")
    (scans / "doc.pdf").write_bytes(b"%PDF-1.4")
    (scans / "noext").write_bytes(b"x")
    (scans / "._s.jpg").write_bytes(b"not an image")
    assert cli.main([str(scans)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert len(captured.out.strip().splitlines()) == 1
    assert len(fake.calls) == 1


def test_subfolders_not_searched(tmp_path, fake, capsys):
    scans = tmp_path / "scans"
    write_scan(scans / "top.jpg")
    write_scan(scans / "sub" / "inner.jpg")
    # A folder whose name looks like a scan is not a scan.
    (scans / "folder.jpg").mkdir()
    assert cli.main([str(scans)]) == 0
    assert len(fake.calls) == 1
    assert not (scans / "out" / "inner_1.jpg").exists()
    assert "inner" not in capsys.readouterr().out


def test_earlier_out_folder_inside_input_is_not_reprocessed(tmp_path, fake):
    scans = tmp_path / "scans"
    write_scan(scans / "s.jpg")
    assert cli.main([str(scans)]) == 0
    assert cli.main([str(scans)]) == 0
    out = scans / "out"
    assert sorted(p.name for p in out.iterdir()) == ["preview", "s_1.jpg", "s_2.jpg"]
    assert len(fake.calls) == 2


# ---- originals are never changed ----


def test_originals_unchanged(tmp_path, fake):
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg")
    write_scan(scans / "b.png", fmt="PNG")
    write_scan(scans / "c.tif", fmt="TIFF", dtype=np.uint16)
    (scans / "notes.txt").write_text("keep me")
    before = snapshot(scans)
    assert cli.main([str(scans), "--dpi", "300"]) == 0
    after = snapshot(scans)
    assert {k: v for k, v in after.items() if not k.startswith("out")} == before


def test_refuses_output_folder_that_holds_the_scans(tmp_path, fake, capsys):
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg")
    # a_1.jpg is itself a scan; writing outputs here would replace it.
    write_scan(scans / "a_1.jpg")
    before = snapshot(scans)
    assert cli.main([str(scans), "-o", str(scans)]) == 2
    assert cli.main([str(scans / "a.jpg"), "-o", str(scans)]) == 2
    assert cli.main([str(scans), "-o", str(scans / "sub" / "..")]) == 2
    assert snapshot(scans) == before
    assert fake.calls == []
    assert "output folder" in capsys.readouterr().err


def test_refuses_preview_folder_that_holds_the_scans(tmp_path, fake):
    scans = tmp_path / "work" / "preview"
    write_scan(scans / "a.jpg")
    before = snapshot(scans)
    assert cli.main([str(scans), "-o", str(tmp_path / "work")]) == 2
    assert snapshot(scans) == before
    assert fake.calls == []


def test_rerun_overwrites_earlier_outputs(tmp_path, fake):
    scan = write_scan(tmp_path / "s.png", fmt="PNG")
    out = tmp_path / "out"
    out.mkdir()
    (out / "preview").mkdir()
    for stale in (out / "s_1.png", out / "s_2.png", out / "preview" / "s.jpg"):
        stale.write_bytes(b"old junk")
    assert cli.main([str(scan)]) == 0
    first = snapshot(out)
    assert read_image(out / "s_1.png").pixels.ndim == 3
    assert read_image(out / "preview" / "s.jpg").format == "JPEG"
    assert cli.main([str(scan)]) == 0
    assert snapshot(out) == first


# ---- --dpi ----


def test_dpi_option_used_for_file_without_resolution(tmp_path, fake, capsys):
    scan = write_scan(tmp_path / "nodpi.png", fmt="PNG", dpi=None)
    assert read_image(scan).dpi is None
    assert cli.main([str(scan), "--dpi", "200"]) == 0
    assert fake.calls == [((SCAN_H, SCAN_W, 3), 200.0)]
    result = read_image(tmp_path / "out" / "nodpi_1.png")
    assert result.dpi == 200
    assert result.pixels.shape[:2] == (400, 600)
    line = capsys.readouterr().out
    assert "3.00 x 2.00 in" in line
    assert "skipped" not in line


def test_dpi_option_ignored_when_file_records_resolution(tmp_path, fake, capsys):
    scan = write_scan(tmp_path / "has.jpg", dpi=100)
    assert cli.main([str(scan), "--dpi", "600"]) == 0
    assert fake.calls == [((SCAN_H, SCAN_W, 3), 100)]
    assert read_image(tmp_path / "out" / "has_1.jpg").dpi == 100
    assert "6.00 x 4.00 in" in capsys.readouterr().out


def test_no_resolution_and_no_dpi_option(tmp_path, fake, capsys):
    scan = write_scan(tmp_path / "nodpi.png", fmt="PNG", dpi=None)
    assert cli.main([str(scan)]) == 0
    assert fake.calls == [((SCAN_H, SCAN_W, 3), None)]
    result = read_image(tmp_path / "out" / "nodpi_1.png")
    assert result.dpi is None
    assert result.pixels.shape[:2] == (400, 600)
    line = capsys.readouterr().out
    assert "600 x 400 px" in line
    assert "size check skipped" in line


@pytest.mark.parametrize("value", ["0", "-300", "abc", "nan", "inf"])
def test_bad_dpi_is_an_argument_error(tmp_path, fake, value, capsys):
    scan = write_scan(tmp_path / "s.jpg")
    assert cli.main([str(scan), f"--dpi={value}"]) == 2
    assert fake.calls == []
    assert not (tmp_path / "out").exists()
    assert "--dpi" in capsys.readouterr().err


# ---- report ----


def test_report_shows_size_tilt_and_warnings(tmp_path, monkeypatch, capsys):
    boxes = two_boxes()
    boxes[1].angle = -25.0
    boxes[1].warnings.append("tilt over 20 degrees")
    monkeypatch.setattr(cli, "detect_photos", FakeDetect(photos=boxes))
    scan = write_scan(tmp_path / "s.jpg")
    assert cli.main([str(scan)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    line = lines[0]
    assert "1: 6.00 x 4.00 in, tilt +0.0 deg" in line
    assert "2: 4.00 x 3.00 in, tilt -25.0 deg [warning: tilt over 20 degrees]" in line
    assert "DOUBTFUL" not in line


def test_report_single_photo_wording(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "detect_photos", FakeDetect(photos=two_boxes()[:1]))
    scan = write_scan(tmp_path / "s.jpg")
    assert cli.main([str(scan)]) == 0
    assert capsys.readouterr().out.startswith("s.jpg: 1 photo;")


# ---- exit codes ----


def test_exit_1_for_doubtful_photo_still_saves(tmp_path, monkeypatch, capsys):
    boxes = two_boxes()
    boxes[1].doubts.append("touches the border of the scan")
    monkeypatch.setattr(cli, "detect_photos", FakeDetect(photos=boxes))
    scan = write_scan(tmp_path / "s.jpg")
    assert cli.main([str(scan)]) == 1
    out = tmp_path / "out"
    assert (out / "s_1.jpg").is_file()
    assert (out / "s_2.jpg").is_file()
    preview = read_image(out / "preview" / "s.jpg").pixels.astype(int)
    # The doubtful photo's rectangle is drawn in red.
    red = (preview[..., 0] > 200) & (preview[..., 1] < 90) & (preview[..., 2] < 90)
    assert red.sum() > 100
    line = capsys.readouterr().out
    assert "s.jpg: DOUBTFUL (photo 2: touches the border of the scan)" in line


def test_exit_1_when_no_photo_found(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "detect_photos", FakeDetect(photos=[], doubts=["no photo found"])
    )
    scan = write_scan(tmp_path / "s.jpg")
    assert cli.main([str(scan)]) == 1
    out = tmp_path / "out"
    assert (out / "preview" / "s.jpg").is_file()
    assert [p.name for p in out.iterdir()] == ["preview"]
    assert "s.jpg: DOUBTFUL (no photo found): 0 photos" in capsys.readouterr().out


def test_exit_1_when_one_of_several_scans_is_doubtful(tmp_path, monkeypatch):
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg")
    write_scan(scans / "b.jpg")
    calls = []

    def detect(pixels, dpi):
        calls.append(1)
        doubts = ["region far bigger than 5x7"] if len(calls) == 1 else []
        return DetectResult(photos=two_boxes(), doubts=doubts)

    monkeypatch.setattr(cli, "detect_photos", detect)
    assert cli.main([str(scans)]) == 1
    assert (scans / "out" / "b_2.jpg").is_file()


def test_exit_2_unreadable_file_but_others_processed(tmp_path, monkeypatch, capsys):
    scans = tmp_path / "scans"
    write_scan(scans / "a.jpg")
    (scans / "broken.jpg").write_bytes(b"this is not a jpeg")
    write_scan(scans / "c.jpg")
    # Even with a doubtful scan in the run, an unreadable file gives 2.
    monkeypatch.setattr(cli, "detect_photos", FakeDetect(doubts=["something"]))
    assert cli.main([str(scans)]) == 2
    out = scans / "out"
    assert (out / "a_1.jpg").is_file()
    assert (out / "c_2.jpg").is_file()
    assert not (out / "broken_1.jpg").exists()
    captured = capsys.readouterr()
    assert "broken.jpg" in captured.err
    assert len(captured.out.strip().splitlines()) == 2


def test_exit_2_program_fault_in_one_scan_but_others_processed(tmp_path, monkeypatch, capsys):
    """A fault inside the program must not stop the scans that come after."""
    write_scan(tmp_path / "a.jpg")
    write_scan(tmp_path / "b.jpg")
    calls = []

    def detect(pixels, dpi):
        calls.append(dpi)
        if len(calls) == 1:
            raise TypeError("'NoneType' object is not subscriptable")
        return DetectResult(photos=two_boxes())

    monkeypatch.setattr(cli, "detect_photos", detect)
    out = tmp_path / "out"
    assert cli.main([str(tmp_path), "-o", str(out)]) == 2
    captured = capsys.readouterr()
    assert "a.jpg" in captured.err and "TypeError" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out.startswith("b.jpg: 2 photos")
    assert sorted(p.name for p in out.glob("*.jpg")) == ["b_1.jpg", "b_2.jpg"]


def test_exit_2_single_unreadable_file(tmp_path, fake, capsys):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"")
    assert cli.main([str(bad)]) == 2
    assert "bad.png" in capsys.readouterr().err


def test_exit_2_input_does_not_exist(tmp_path, fake, capsys):
    assert cli.main([str(tmp_path / "missing")]) == 2
    assert "not found" in capsys.readouterr().err


def test_exit_2_folder_with_no_scans(tmp_path, fake, capsys):
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "notes.txt").write_text("x")
    assert cli.main([str(folder)]) == 2
    assert "no scans" in capsys.readouterr().err
    assert not (folder / "out").exists()


def test_exit_2_single_file_of_other_type(tmp_path, fake, capsys):
    other = tmp_path / "notes.txt"
    other.write_text("x")
    assert cli.main([str(other)]) == 2
    assert "not a supported file type" in capsys.readouterr().err


def test_exit_2_output_folder_is_a_file(tmp_path, fake, capsys):
    scan = write_scan(tmp_path / "s.jpg")
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    assert cli.main([str(scan), "-o", str(blocker)]) == 2
    assert "cannot create" in capsys.readouterr().err
    assert blocker.read_text() == "x"


@pytest.mark.parametrize("argv", [[], ["a", "b"], ["a", "--nope"], ["a", "-o"]])
def test_exit_2_wrong_arguments(argv, fake, capsys):
    assert cli.main(argv) == 2
    assert "usage" in capsys.readouterr().err


def test_help_returns_0(capsys):
    assert cli.main(["--help"]) == 0
    text = capsys.readouterr().out
    assert "INPUT" in text and "--dpi" in text and "-o DIR" in text


def test_version_prints_the_installed_version(capsys):
    from importlib.metadata import version

    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"photosplit {version('photosplit')}"
