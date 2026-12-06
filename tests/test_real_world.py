"""What real scans showed, rebuilt as fake scans.

The downloaded real scans in samples/real/ are not in git, so each fault
they showed has a fake scan here that shows the same thing: small old
prints, a black band across the scan, a print with a narrow pale rim, a lid
that gets darker toward the print, wavy edges, and a file with a resolution
value that cannot be right. tests/test_real_scans.py runs the real files
when they are there.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from photosplit import cli, detect
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image, write_image
from photosplit.model import PhotoBox, ScanImage
from synth import LIGHT_LID_LEVEL, PhotoSpec, add_paper_scrap, make_picture, make_scan

MM = 25.4
EDGE_TOLERANCE = 3.0   # pixels at 300 dpi, as in test_detect.py


def side_loss(found: PhotoBox, truth: PhotoBox) -> list[float]:
    """How far each true side lies outside the found box, in pixels.

    Order: top, bottom, left, right of the true box. A positive number means
    that much of the print is cut off on that side.
    """
    a = math.radians(truth.angle)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-math.sin(a), math.cos(a)])
    fc, tc = found.corners(), truth.corners()
    return [
        float(min(fc[0] @ v, fc[1] @ v) - tc[0] @ v),
        float(tc[2] @ v - max(fc[2] @ v, fc[3] @ v)),
        float(min(fc[0] @ u, fc[3] @ u) - tc[0] @ u),
        float(tc[1] @ u - max(fc[1] @ u, fc[2] @ u)),
    ]


# ---------------------------------------------------------------------------
# Small old prints
# ---------------------------------------------------------------------------

SMALL_PRINTS = {
    "photo booth strip": (1.6, 4.2),
    "small old print": (1.9, 2.8),
    "square 6 x 6 cm": (2.4, 2.4),
    "strip lying flat": (4.2, 1.6),
}


@pytest.mark.parametrize("name", list(SMALL_PRINTS))
@pytest.mark.parametrize("background", ["light", "dark"])
@pytest.mark.parametrize("border", [0.0, 0.1])
def test_small_old_print_is_found(name, background, border):
    """Real scans held a strip 1.6 inches wide and a print of 1.9 x 2.8 inches."""
    dpi = 300
    size = SMALL_PRINTS[name]
    specs = [PhotoSpec((2.6, 3.1), size, 3.0, white_border_inches=border, bw="gray"),
             PhotoSpec((7.3, 3.1), (4, 5), -2.0, white_border_inches=border, bw="gray")]
    pixels, truth = make_scan(specs, canvas_inches=(9.7, 6.2), dpi=dpi, background=background,
                              seed=3)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 2
    small = result.photos[0]
    expected = [detect.DOUBT_PRINT_ASPECT] if name in ("photo booth strip", "strip lying flat") else []
    assert small.doubts == expected
    assert not result.photos[1].doubts and not result.doubts
    assert max(side_loss(small, truth[0])) <= EDGE_TOLERANCE
    assert min(side_loss(small, truth[0])) >= -EDGE_TOLERANCE
    assert small.warnings == [detect.WARN_SIZE]


@pytest.mark.parametrize("size", [(1.5, 1.5), (1.1, 3.0), (0.9, 1.9)])
def test_note_and_narrow_strip_are_still_ignored(size):
    """Under 1.25 inches on the short side, or under 2 inches on the long side."""
    dpi = 300
    specs = [PhotoSpec((3.3, 2.4), (6, 4), 2.0)]
    pixels, truth = make_scan(specs, canvas_inches=(8.5, 8.0), dpi=dpi, seed=4)
    pixels = add_paper_scrap(pixels, (3.0, 6.3), size, angle=5, dpi=dpi, color=(250, 230, 120))
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    assert not result.doubtful


def test_size_limits():
    assert detect.MIN_SHORT_SIDE_INCHES == 1.25
    assert detect.MIN_LONG_SIDE_INCHES == 2.0
    assert detect.BAND_MAX_RATIO == 0.2


# ---------------------------------------------------------------------------
# A black band across the scan
# ---------------------------------------------------------------------------


def add_band(pixels: np.ndarray, dpi: float, across: str, center_inches: float,
             depth_inches: float = 0.8) -> np.ndarray:
    """Draw a dark band with soft rims from one scan border to the opposite one."""
    out = pixels.astype(np.float32)
    length = out.shape[0] if across == "width" else out.shape[1]
    place = (np.arange(length) + 0.5) / dpi - center_inches
    # 1 inside the band, falling to 0 over 2 mm at both rims.
    weight = np.clip((depth_inches / 2.0 - np.abs(place)) / (2.0 / MM) + 0.5, 0.0, 1.0)
    weight = weight[:, None, None] if across == "width" else weight[None, :, None]
    out = out * (1.0 - weight) + 15.0 * weight
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("known_dpi", [True, False])
@pytest.mark.parametrize("across, center", [("width", 9.6), ("height", 7.6)])
def test_band_across_the_scan_is_not_a_photo(known_dpi, across, center):
    """A real scan had a black band over its whole width, a mark of the scanner."""
    dpi = 150
    specs = [PhotoSpec((2.2, 2.6), (3.5, 3.5), 1.0, white_border_inches=0.15, bw="gray"),
             PhotoSpec((3.2, 6.4), (5, 3.5), -2.0, bw="gray")]
    pixels, truth = make_scan(specs, dpi=dpi, seed=5)
    pixels = add_band(pixels, dpi, across, center)
    result = detect_photos(pixels, dpi if known_dpi else None)
    assert len(result.photos) == 2, [(p.width, p.height) for p in result.photos]
    assert not result.doubtful, [d for p in result.photos for d in p.doubts]
    for found, true in zip(result.photos, truth):
        assert max(np.abs(side_loss(found, true))) <= EDGE_TOLERANCE


def test_wide_region_across_the_scan_is_kept_and_doubtful():
    """Only a narrow band is dropped. A print wider than the glass is not."""
    dpi = 150
    # 9 x 4 inches on a glass 8.5 inches wide: it runs off both sides.
    specs = [PhotoSpec((4.25, 4.0), (9, 4), 0.0)]
    pixels, _ = make_scan(specs, dpi=dpi, seed=6)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    assert detect.DOUBT_TOUCHES_BORDER in result.photos[0].doubts


# ---------------------------------------------------------------------------
# A narrow pale rim
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rim_mm", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("rim_level", [232, 248])
@pytest.mark.parametrize("dpi", [300, 600])
def test_narrow_pale_rim_is_part_of_the_photo(rim_mm, rim_level, dpi):
    """The box ends where the shadow ends, not where the dark picture starts.

    Scans of old prints often have a rim of bare paper a few tenths of a
    millimeter wide. The strongest change at such a side is the inner end
    of the rim. The rim here is as light as the lid or lighter. A rim that
    is as dark as the shadow next to it cannot be told from the shadow.
    """
    width, height = int(3.5 * dpi), int(5 * dpi)
    picture = (make_picture(width, height, "scene", seed=7).astype(np.float32) * 0.55).astype(np.uint8)
    rim = int(round(rim_mm / MM * dpi))
    for edge in (picture[:rim], picture[-rim:], picture[:, :rim], picture[:, -rim:]):
        edge[:] = rim_level
    specs = [PhotoSpec((2.6, 3.2), (3.5, 5), 2.0, picture=picture, bw="gray")]
    pixels, truth = make_scan(specs, canvas_inches=(5.2, 6.4), dpi=dpi, seed=7)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1 and not result.doubtful
    loss = side_loss(result.photos[0], truth[0])
    limit = EDGE_TOLERANCE * dpi / 300.0
    assert max(loss) <= limit, "the rim may not be cut off"
    assert min(loss) >= -limit


def test_dark_line_inside_the_picture_edge_does_not_move_the_box_in():
    """A dark line 0.3 mm inside the edge, with lighter picture behind it."""
    dpi = 300
    width, height = 6 * dpi, 4 * dpi
    picture = make_picture(width, height, "scene", seed=8)
    line = int(round(0.3 / MM * dpi))
    for edge in (picture[:line], picture[-line:], picture[:, :line], picture[:, -line:]):
        edge[:] = 40
    specs = [PhotoSpec((3.6, 2.6), (6, 4), -1.5, picture=picture)]
    pixels, truth = make_scan(specs, canvas_inches=(7.2, 5.2), dpi=dpi, seed=8)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1 and not result.doubtful
    assert max(np.abs(side_loss(result.photos[0], truth[0]))) <= EDGE_TOLERANCE


# ---------------------------------------------------------------------------
# A lid that gets darker toward the print
# ---------------------------------------------------------------------------


def shade_around(pixels: np.ndarray, box: PhotoBox, dpi: float, depth_levels: float,
                 reach_mm: float) -> np.ndarray:
    """Darken the lid smoothly toward a print, as real scanners do.

    The lid loses depth_levels right at the print and nothing at reach_mm
    from it, with no line anywhere in between.
    """
    h, w = pixels.shape[:2]
    inside = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(box.corners()).astype(np.int32)], 1)
    distance = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
    fall = np.clip(1.0 - distance / (reach_mm / MM * dpi), 0.0, 1.0)
    out = pixels.astype(np.float32) - (depth_levels * fall * fall * (1 - inside))[:, :, None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("dpi", [300, 400])
@pytest.mark.parametrize("depth, reach", [(6.0, 4.0), (10.0, 8.0), (4.0, 12.0)])
def test_lid_that_gets_darker_toward_the_print_is_not_a_faint_line(dpi, depth, reach):
    """A real borderless 4x6 print was reported for a white border it does not have."""
    specs = [PhotoSpec((3.7, 2.7), (6, 4), -1.9, picture="dark")]
    pixels, truth = make_scan(specs, canvas_inches=(7.4, 5.4), dpi=dpi, seed=9)
    pixels = shade_around(pixels, truth[0], dpi, depth, reach)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    assert result.photos[0].doubts == []
    assert max(np.abs(side_loss(result.photos[0], truth[0]))) <= EDGE_TOLERANCE * dpi / 300.0


def test_white_border_on_a_shaded_lid_is_still_doubtful_or_whole():
    """The shading must not hide the faint line of a real border."""
    dpi = 300
    specs = [PhotoSpec((3.7, 2.7), (6, 4), 1.0, white_border_inches=0.2)]
    pixels, truth = make_scan(specs, canvas_inches=(7.4, 5.4), dpi=dpi, seed=10, shadow=0.15,
                              lid_level=LIGHT_LID_LEVEL)
    pixels = shade_around(pixels, truth[0], dpi, 6.0, 6.0)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    photo = result.photos[0]
    whole = max(side_loss(photo, truth[0])) <= EDGE_TOLERANCE
    assert whole or photo.doubts


# ---------------------------------------------------------------------------
# Wavy edges
# ---------------------------------------------------------------------------


def wavy_print_scan(dpi: int, size_inches=(3.5, 2.5), angle=2.0, wave_mm=0.9,
                    period_mm=3.5, seed=0):
    """A print with a wavy cut on a light lid.

    wave_mm is the distance between the lowest and the highest point of the
    wave. Real prints had 0.8 to 1.5 mm.

    Returns (pixels, outline points in scan pixels, the smallest tilted
    rectangle around the outline as a PhotoBox).
    """
    canvas_w, canvas_h = int(5.0 * dpi), int(4.0 * dpi)
    rng = np.random.default_rng(seed)
    w, h = size_inches[0] * dpi, size_inches[1] * dpi
    amp, period = wave_mm / MM * dpi, period_mm / MM * dpi
    step = max(2.0, dpi / 150.0)
    # Walk around the print, in its own frame, with the wave pushed outward.
    outline = []
    for start, along, outward, length in (
            ((-w / 2, -h / 2), (1, 0), (0, -1), w), ((w / 2, -h / 2), (0, 1), (1, 0), h),
            ((w / 2, h / 2), (-1, 0), (0, 1), w), ((-w / 2, h / 2), (0, -1), (-1, 0), h)):
        phase = rng.uniform(0, 2 * math.pi)
        for d in np.arange(0.0, length, step):
            wave = amp * (0.5 + 0.5 * math.sin(2 * math.pi * d / period + phase))
            # No wave right at the corners, so the outline stays closed.
            wave *= min(1.0, d / period, (length - d) / period)
            outline.append((start[0] + along[0] * d + outward[0] * wave,
                            start[1] + along[1] * d + outward[1] * wave))
    outline = np.array(outline)
    a = math.radians(angle)
    turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    center = np.array([canvas_w / 2.0, canvas_h / 2.0])
    points = outline @ turn.T + center

    lid = np.full((canvas_h, canvas_w, 3), 250.0, dtype=np.float32)
    lid += rng.standard_normal((canvas_h, canvas_w, 1)).astype(np.float32) * 0.8
    paper = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillPoly(paper, [np.round(points * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    # A soft shadow on the lid, shifted down and to the right.
    shadow = cv2.GaussianBlur(paper, (0, 0), 0.25 / MM * dpi).astype(np.float32) / 255.0
    shift = int(round(0.25 / MM * dpi))
    shadow = np.roll(shadow, (shift, shift), axis=(0, 1))
    lid *= (1.0 - 0.35 * shadow)[:, :, None]
    # Cream paper with a white border and a dark picture inside.
    sheet = np.empty((canvas_h, canvas_w, 3), dtype=np.float32)
    sheet[:] = (228, 222, 205)
    border = 0.2 * dpi
    inner = np.array([[-w / 2 + border, -h / 2 + border], [w / 2 - border, -h / 2 + border],
                      [w / 2 - border, h / 2 - border], [-w / 2 + border, h / 2 - border]])
    picture = make_picture(canvas_w, canvas_h, "scene", seed=seed).astype(np.float32).mean(axis=2)
    inside = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(inner @ turn.T + center).astype(np.int32)], 1)
    sheet[inside > 0] = (picture[inside > 0] * 0.7)[:, None]
    alpha = (paper.astype(np.float32) / 255.0)[:, :, None]
    scan = lid * (1.0 - alpha) + sheet * alpha
    scan = cv2.GaussianBlur(scan, (0, 0), max(0.6, dpi / 500.0))
    pixels = np.clip(scan + 0.5, 0, 255).astype(np.uint8)

    local = (points - center) @ turn
    low, high = local.min(axis=0), local.max(axis=0)
    middle = center + turn @ ((low + high) / 2.0)
    box = PhotoBox(center=(float(middle[0]), float(middle[1])), width=float(high[0] - low[0]),
                   height=float(high[1] - low[1]), angle=float(angle))
    return pixels, points, box


@pytest.mark.parametrize("dpi", [600, 1200])
@pytest.mark.parametrize("wave_mm, period_mm", [(0.9, 3.5), (1.2, 5.0)])
def test_wavy_edges_are_kept_whole(dpi, wave_mm, period_mm):
    """Old prints with a deckle cut: no tip of the edge may be cut off.

    Real scans at 1200 dpi showed such prints. Their sides were fitted with
    a straight line through a part of the wave, which cut the tips off, or
    were reported as not measured.
    """
    pixels, outline, outer = wavy_print_scan(dpi, wave_mm=wave_mm, period_mm=period_mm, seed=11)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    photo = result.photos[0]
    assert photo.doubts == [], photo.doubts
    assert any(w.startswith("wavy edge (") for w in photo.warnings), photo.warnings
    loss = side_loss(photo, outer)
    px_per_mm = dpi / MM
    assert max(loss) <= 0.05 * px_per_mm, "a tip of the wavy edge is cut off"
    # The box is not far larger than the print either.
    assert min(loss) >= -0.6 * px_per_mm
    assert abs(photo.angle - outer.angle) <= 0.5


def test_straight_edges_get_no_wavy_warning():
    dpi = 600
    specs = [PhotoSpec((2.5, 2.0), (3.5, 2.5), 2.0, white_border_inches=0.2, bw="warm")]
    pixels, truth = make_scan(specs, canvas_inches=(5.0, 4.0), dpi=dpi, seed=12)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1 and not result.doubtful
    assert not any("wavy" in w for w in result.photos[0].warnings)
    assert max(np.abs(side_loss(result.photos[0], truth[0]))) <= EDGE_TOLERANCE * 2


def test_wavy_edges_at_300_dpi_are_whole_or_doubtful():
    """Under about 600 dpi a wavy edge cannot be told from a noisy straight one.

    The print must then still be whole within half a millimeter, or the
    scan must be doubtful.
    """
    dpi = 300
    pixels, outline, outer = wavy_print_scan(dpi, seed=13)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    photo = result.photos[0]
    assert max(side_loss(photo, outer)) <= 0.5 / MM * dpi or photo.doubts


# ---------------------------------------------------------------------------
# A resolution value that cannot be right
# ---------------------------------------------------------------------------


def save_scan_with_dpi(path, recorded_dpi):
    true_dpi = 150
    specs = [PhotoSpec((3.3, 2.4), (6, 4), 2.0), PhotoSpec((3.0, 7.4), (5, 3.5), -3.0)]
    pixels, truth = make_scan(specs, dpi=true_dpi, seed=14)
    write_image(path, pixels, ScanImage(pixels=pixels, dpi=recorded_dpi, icc_profile=None,
                                        format="JPEG"))
    return truth


def test_recorded_resolution_limit():
    pixels = np.zeros((1755, 1275), dtype=np.uint8)
    assert cli.MAX_SCAN_INCHES == 18.0
    assert cli.recorded_dpi_is_usable(pixels, None)
    assert cli.recorded_dpi_is_usable(pixels, 150)
    assert cli.recorded_dpi_is_usable(pixels, 100)      # 17.6 inches, an A3 glass
    assert not cli.recorded_dpi_is_usable(pixels, 96)   # 18.3 inches
    assert not cli.recorded_dpi_is_usable(pixels, 72)


def test_resolution_that_cannot_be_right_is_not_used(tmp_path, capsys):
    """A real scan of 8537 x 10337 pixels said 72 dpi, which is 144 inches."""
    scan = tmp_path / "scan.jpg"
    save_scan_with_dpi(scan, 72)
    assert cli.main([str(scan)]) == 0
    line = capsys.readouterr().out.strip()
    assert "2 photos" in line
    assert "the file says 72 dpi, which would make the scan 24 inches long" in line
    assert "size check skipped" in line and "use --dpi" in line
    assert "far bigger than 5x7" not in line
    assert " px, tilt" in line and " in, tilt" not in line
    # The photo files keep what the scan records.
    assert read_image(tmp_path / "out" / "scan_1.jpg").dpi == 72


def test_dpi_option_replaces_a_resolution_that_cannot_be_right(tmp_path, capsys):
    scan = tmp_path / "scan.jpg"
    save_scan_with_dpi(scan, 72)
    assert cli.main([str(scan), "--dpi", "150"]) == 0
    line = capsys.readouterr().out.strip()
    assert "--dpi 150 is used instead" in line
    assert "size check skipped" not in line
    assert "6.00 x 4.00 in" in line and "5.00 x 3.50 in" in line
    assert read_image(tmp_path / "out" / "scan_1.jpg").dpi == 150
