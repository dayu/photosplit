"""The report counts regions that the minimum-size rule dropped."""

from photosplit import cli
from photosplit.detect import detect_photos
from photosplit.imagefile import ScanImage, write_image

from synth import PhotoSpec, make_scan

DPI = 150


def scan_with_note():
    pixels, _ = make_scan([PhotoSpec(center_inches=(3, 4.5), size_inches=(4, 6), angle=2)],
                          dpi=DPI, seed=1)
    clean = pixels.copy()
    # A yellow sticky note of 1.5 x 1.5 inches and one dust speck.
    pixels[1350:1575, 900:1125] = (240, 220, 90)
    pixels[1650:1654, 1000:1004] = 40
    return clean, pixels


def test_clean_scan_ignores_nothing():
    clean, _ = scan_with_note()
    result = detect_photos(clean, DPI)
    assert len(result.photos) == 1
    assert result.ignored_small_regions == 0


def test_a_note_is_counted_and_dust_is_not():
    _, pixels = scan_with_note()
    result = detect_photos(pixels, DPI)
    assert len(result.photos) == 1
    assert result.ignored_small_regions == 1
    assert not result.doubtful


def test_the_report_names_the_ignored_region(tmp_path, capsys):
    _, pixels = scan_with_note()
    like = ScanImage(pixels=pixels, dpi=DPI, icc_profile=None, format="PNG")
    write_image(tmp_path / "scan.png", pixels, like)
    assert cli.main([str(tmp_path / "scan.png")]) == 0
    assert "ignored 1 small region" in capsys.readouterr().out
