"""Tests for crop_photo."""

import math

import cv2
import numpy as np
import pytest

from photosplit import crop
from photosplit.crop import corner_shift, crop_photo
from photosplit.model import PhotoBox


def smooth_pattern(width, height, channels=3):
    """A smooth float pattern in 0..1 with no symmetry, shape (h, w, channels)."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    x = (x + 0.5) / width
    y = (y + 0.5) / height
    blob = np.exp(-(((x - 0.2) / 0.1) ** 2 + ((y - 0.25) / 0.15) ** 2))
    layers = [
        0.15 + 0.5 * x + 0.3 * blob,
        0.15 + 0.5 * y + 0.2 * np.sin(6.0 * x),
        0.5 + 0.3 * np.cos(5.0 * x + 3.0 * y),
    ]
    return np.clip(np.stack(layers[:channels], axis=-1), 0.0, 1.0)


def paste_tilted(pattern, canvas_wh, center, angle, background=0.9):
    """Put pattern on a canvas, turned clockwise on screen by angle degrees.

    Written from model.py's conventions, separately from crop.py: for every
    canvas pixel center, find the matching point in the pattern.
    """
    ph, pw = pattern.shape[:2]
    cw, ch = canvas_wh
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    ys, xs = np.mgrid[0:ch, 0:cw].astype(np.float64)
    dx = xs + 0.5 - center[0]
    dy = ys + 0.5 - center[1]
    # Undo the clockwise turn to get coordinates inside the pattern.
    u = dx * c + dy * s + pw / 2.0
    v = -dx * s + dy * c + ph / 2.0
    sampled = cv2.remap(
        pattern.astype(np.float32),
        (u - 0.5).astype(np.float32),
        (v - 0.5).astype(np.float32),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if sampled.ndim == 2:
        sampled = sampled[:, :, np.newaxis]
    inside = (u >= 0) & (u <= pw) & (v >= 0) & (v <= ph)
    canvas = np.full((ch, cw, pattern.shape[2]), background, dtype=np.float64)
    canvas[inside] = sampled[inside]
    return canvas


def to_dtype(image, dtype, gray=False):
    top = np.iinfo(dtype).max
    out = np.rint(np.clip(image, 0.0, 1.0) * top).astype(dtype)
    return out[:, :, 0] if gray else out


def expected_inner(pattern, out_w, out_h):
    """The middle out_w x out_h part of the pattern (needs even differences)."""
    ph, pw = pattern.shape[:2]
    assert (pw - out_w) % 2 == 0 and (ph - out_h) % 2 == 0
    x0, y0 = (pw - out_w) // 2, (ph - out_h) // 2
    return pattern[y0 : y0 + out_h, x0 : x0 + out_w]


@pytest.mark.parametrize("angle", [12.0, -12.0, 3.3, -30.0, 44.0])
def test_tilted_crop_matches_pattern(angle):
    pattern = smooth_pattern(300, 200)
    center = (350.3, 330.7)
    scan = to_dtype(paste_tilted(pattern, (700, 660), center, angle), np.uint8)
    # The box lies 5 pixels inside the pasted pattern on every side, so the
    # hard paste edge does not disturb the comparison.
    box = PhotoBox(center=center, width=290.0, height=190.0, angle=angle)
    out = crop_photo(scan, box, 254.0)
    assert out.dtype == np.uint8
    assert out.shape == (190, 290, 3)
    want = expected_inner(pattern, 290, 190) * 255.0
    diff = np.abs(out.astype(np.float64) - want)
    # Measured: mean 0.3, max 1.2. A half-pixel offset gives mean 0.5, max 2.6.
    assert diff.mean() < 0.4
    assert diff.max() < 2.0


def test_wrong_angle_sign_does_not_match():
    """Guards the test above: the pattern test must notice a flipped sign."""
    pattern = smooth_pattern(300, 200)
    center = (350.0, 330.0)
    scan = to_dtype(paste_tilted(pattern, (700, 660), center, 12.0), np.uint8)
    box = PhotoBox(center=center, width=290.0, height=190.0, angle=-12.0)
    out = crop_photo(scan, box, 254.0)
    want = expected_inner(pattern, 290, 190) * 255.0
    assert np.abs(out.astype(np.float64) - want).mean() > 5.0


def test_positive_angle_means_clockwise_on_screen():
    # Numbers worked out by hand. A photo turned 30 degrees clockwise on
    # screen (y grows downward) has the middle of its right side moved down:
    # 100 pixels right of the center becomes (+86.6, +50).
    scan = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(scan, (286, 250), 4, 255, -1)  # pixel index, center (286.5, 250.5)
    box = PhotoBox(center=(200.0, 200.0), width=240.0, height=160.0, angle=30.0)
    out = crop_photo(scan, box, None)
    assert out.shape == (160, 240)  # the size of the box, nothing trimmed
    ys, xs = np.nonzero(out > 128)
    assert len(xs) > 20
    # Expected spot: 100 right of the middle, at middle height.
    assert abs(xs.mean() + 0.5 - (120.0 + 100.0)) < 1.0
    assert abs(ys.mean() + 0.5 - 80.0) < 1.0

    # With the opposite sign the dot would land far from that spot.
    wrong = crop_photo(scan, PhotoBox((200.0, 200.0), 240.0, 160.0, -30.0), None)
    wy, wx = np.nonzero(wrong > 128)
    assert len(wx) == 0 or abs(wy.mean() + 0.5 - 80.0) > 20.0


def test_top_left_corner_of_box_lands_top_left():
    # A marker at the box corner named "top-left" must end up top-left.
    scan = np.zeros((500, 500, 3), dtype=np.uint8)
    box = PhotoBox(center=(250.0, 250.0), width=300.0, height=200.0, angle=20.0)
    # Move 20 pixels inward from the corner along the diagonal.
    tl = box.corners()[0]
    toward = np.array(box.center) - tl
    spot = tl + toward / np.linalg.norm(toward) * 30.0
    cv2.circle(scan, (int(spot[0]), int(spot[1])), 5, (255, 0, 0), -1)
    out = crop_photo(scan, box, None)
    ys, xs = np.nonzero(out[:, :, 0] > 128)
    assert len(xs) > 0
    assert xs.mean() < out.shape[1] / 4 and ys.mean() < out.shape[0] / 4
    assert out[:, :, 1].max() < 30  # channels are not mixed up


def test_straight_crop_returns_exact_pixels():
    rng = np.random.default_rng(1)
    scan = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    box = PhotoBox(center=(200.0, 150.0), width=200.0, height=100.0, angle=0.0)
    out = crop_photo(scan, box, 254.0)
    # Exactly the box: columns 100..299 and rows 100..199, nothing trimmed.
    assert out.shape == (100, 200, 3)
    assert np.array_equal(out, scan[100:200, 100:300])
    # The result is a copy, so changing it leaves the scan alone.
    before = scan.copy()
    out[:] = 0
    assert np.array_equal(scan, before)


def test_tiny_tilt_counts_as_straight():
    rng = np.random.default_rng(2)
    scan = rng.integers(0, 256, size=(300, 400), dtype=np.uint8)
    # A 200 x 100 box turned 0.25 degrees moves its corners 0.49 pixels.
    box = PhotoBox(center=(200.0, 150.0), width=200.0, height=100.0, angle=0.25)
    out = crop_photo(scan, box, None)
    assert np.array_equal(out, scan[100:200, 100:300])
    # At 0.27 degrees the corners move 0.53 pixels, so the pixels are
    # resampled and the noise no longer matches.
    box.angle = 0.27
    assert not np.array_equal(crop_photo(scan, box, None), out)


def test_corner_shift():
    assert corner_shift(0.0, 12000, 9600) == 0.0
    # 2 * sin(0.0245 degrees) * 7684 = 6.6 pixels.
    assert corner_shift(0.049, 12000, 9600) == pytest.approx(6.57, abs=0.01)
    assert corner_shift(-0.049, 12000, 9600) == corner_shift(0.049, 12000, 9600)
    # Turning by 90 degrees moves a corner by sqrt(2) times half the diagonal.
    assert corner_shift(90.0, 6, 8) == pytest.approx(5.0 * math.sqrt(2.0))


@pytest.mark.parametrize(
    "width, height, want",
    [(12000.0, 9600.0, "tilted"), (200.0, 100.0, "straight"), (12000.0, 9600.0, None)],
)
def test_choice_of_cut_depends_on_box_size(monkeypatch, width, height, want):
    """A tilt too small to matter on a small print still matters on a big one.

    An 8 x 10 inch print at 1200 dpi is 12000 x 9600 pixels. At 0.049
    degrees its corners move 6.6 pixels, so cutting it as an upright
    rectangle would lose photo at the corners.
    """
    used = []
    monkeypatch.setattr(crop, "_crop_straight", lambda *a: used.append("straight"))
    monkeypatch.setattr(crop, "_crop_tilted", lambda *a: used.append("tilted"))
    angle = 0.049 if want else 0.0
    box = PhotoBox(center=(0.0, 0.0), width=width, height=height, angle=angle)
    crop_photo(np.zeros((4, 4), dtype=np.uint8), box, 1200.0)
    # An exact 0 degree box is always sliced, so the result stays bit-exact.
    assert used == [want or "straight"]


def test_large_print_with_small_tilt_keeps_its_corners():
    """A 6000 x 4800 photo turned 0.049 degrees comes out with photo in every corner.

    The corners of this box move 3.3 pixels. Slicing it as an upright
    rectangle shows white background in all four corners and cuts off photo
    next to them.
    """
    box = PhotoBox(center=(3100.0, 2500.0), width=6000.0, height=4800.0, angle=0.049)
    scan = np.full((5000, 6200), 255, dtype=np.uint8)  # white lid
    # Paint the photo dark, exactly filling the box. fillPoly takes pixel
    # indexes, so subtract the half pixel; shift=8 keeps 1/256 pixel detail.
    corners = np.rint((box.corners() - 0.5) * 256).astype(np.int32)
    cv2.fillPoly(scan, [corners], 40, shift=8)
    out = crop_photo(scan, box, 1200.0)
    assert out.shape == (4800, 6000)
    # Only the outermost ring of pixels mixes photo and lid.
    assert out[1:-1, 1:-1].max() < 128
    for corner in (out[:6, :6], out[:6, -6:], out[-6:, :6], out[-6:, -6:]):
        assert np.count_nonzero(corner > 128) == 0


@pytest.mark.parametrize("angle", [0.0, 5.0])
@pytest.mark.parametrize("dpi", [None, 150.0, 300.0, 1200.0])
def test_nothing_is_trimmed(angle, dpi):
    """The output is as big as the box, whatever the resolution."""
    scan = np.zeros((900, 1300), dtype=np.uint8)
    box = PhotoBox(center=(650.0, 450.0), width=1200.0, height=800.0, angle=angle)
    assert crop_photo(scan, box, dpi).shape == (800, 1200)
    # A box size with a fraction is rounded to the nearest whole pixel.
    box = PhotoBox(center=(650.0, 450.0), width=1200.4, height=799.6, angle=angle)
    assert crop_photo(scan, box, dpi).shape == (800, 1200)
    small = PhotoBox(center=(650.0, 450.0), width=300.0, height=200.0, angle=angle)
    assert crop_photo(scan, small, dpi).shape == (200, 300)


def test_white_print_border_is_kept_whole():
    """A 30 pixel white border around the picture comes out 30 pixels wide."""
    scan = np.full((700, 900, 3), 20, dtype=np.uint8)       # dark background
    scan[100:600, 100:800] = 250                            # the paper
    scan[130:570, 130:770] = (90, 120, 60)                  # the picture
    box = PhotoBox(center=(450.0, 350.0), width=700.0, height=500.0, angle=0.0)
    out = crop_photo(scan, box, 300.0)
    assert out.shape == (500, 700, 3)
    assert np.all(out[:30] == 250) and np.all(out[-30:] == 250)
    assert np.all(out[:, :30] == 250) and np.all(out[:, -30:] == 250)
    assert np.all(out[30:-30, 30:-30] == (90, 120, 60))


def fine_waves(size: int = 400) -> np.ndarray:
    """Waves 3 pixels long: detail close to the finest a scan can hold."""
    x = np.arange(size, dtype=np.float64)
    row = 127.5 + 100.0 * np.sin(2.0 * np.pi * x / 3.0)
    return np.tile(np.rint(row).astype(np.uint8), (size, 1))


def reference_warp(scan: np.ndarray, box: PhotoBox, method: int) -> np.ndarray:
    """Turn and crop with OpenCV's remap, written separately from crop.py."""
    out_w, out_h = int(round(box.width)), int(round(box.height))
    a = math.radians(box.angle)
    c, s = math.cos(a), math.sin(a)
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    u = xs + 0.5 - out_w / 2.0
    v = ys + 0.5 - out_h / 2.0
    map_x = (box.center[0] + u * c - v * s - 0.5).astype(np.float32)
    map_y = (box.center[1] + u * s + v * c - 0.5).astype(np.float32)
    return cv2.remap(scan, map_x, map_y, method, borderMode=cv2.BORDER_REPLICATE)


def test_turning_uses_lanczos():
    """Fine detail must stay as sharp as Lanczos keeps it.

    Waves 3 pixels long lose contrast when they are turned with linear or
    cubic resampling. The result has to match a Lanczos reference, keep the
    contrast of the scan, and keep clearly more than the cheaper methods.
    """
    scan = fine_waves()
    box = PhotoBox(center=(200.3, 199.6), width=300.0, height=260.0, angle=2.0)
    out = crop_photo(scan, box, 300.0).astype(np.float64)

    lanczos = reference_warp(scan, box, cv2.INTER_LANCZOS4).astype(np.float64)
    linear = reference_warp(scan, box, cv2.INTER_LINEAR).astype(np.float64)
    cubic = reference_warp(scan, box, cv2.INTER_CUBIC).astype(np.float64)

    # Measured: 0.07 levels from the Lanczos reference, 9 from cubic, 20
    # from linear.
    assert np.abs(out - lanczos).mean() < 1.0
    assert np.abs(out - cubic).mean() > 5.0
    assert np.abs(out - linear).mean() > 15.0
    # Measured contrast (standard deviation): scan 71, Lanczos 71, cubic 63,
    # linear 50.
    assert out.std() > 0.97 * scan.std()
    assert out.std() > 1.08 * cubic.std()
    assert out.std() > 1.30 * linear.std()


@pytest.mark.parametrize("gray", [False, True])
def test_16_bit_stays_16_bit(gray):
    pattern = smooth_pattern(300, 200, channels=1 if gray else 3)
    center = (350.0, 330.0)
    scan = to_dtype(paste_tilted(pattern, (700, 660), center, 7.0), np.uint16, gray=gray)
    box = PhotoBox(center=center, width=290.0, height=190.0, angle=7.0)
    out = crop_photo(scan, box, 254.0)
    assert out.dtype == np.uint16
    assert out.shape == ((190, 290) if gray else (190, 290, 3))
    assert out.max() > 255  # really uses the 16-bit range
    want = expected_inner(pattern, 290, 190) * 65535.0
    if gray:
        want = want[:, :, 0]
    diff = np.abs(out.astype(np.float64) - want) / 257.0
    assert diff.mean() < 1.0
    assert diff.max() < 6.0

    straight = PhotoBox(center=center, width=300.0, height=200.0, angle=0.0)
    out2 = crop_photo(scan, straight, 254.0)
    assert out2.dtype == np.uint16
    assert np.array_equal(out2, scan[230:430, 200:500])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_sharp_edge_does_not_wrap_around(dtype):
    # Lanczos overshoots next to a hard black/white edge. The result must be
    # clipped, not wrapped (white turning black or black turning white).
    top = np.iinfo(dtype).max
    scan = np.zeros((300, 300), dtype=dtype)
    scan[:, 150:] = top
    box = PhotoBox(center=(150.0, 150.0), width=200.0, height=200.0, angle=10.0)
    out = crop_photo(scan, box, None)
    oh, ow = out.shape
    a = math.radians(10.0)
    ys, xs = np.mgrid[0:oh, 0:ow].astype(np.float64)
    # x position in the scan of each output pixel center, relative to the edge.
    dist = (xs + 0.5 - ow / 2.0) * math.cos(a) - (ys + 0.5 - oh / 2.0) * math.sin(a)
    assert out[dist > 1.5].min() > 0.8 * top
    assert out[dist < -1.5].max() < 0.2 * top
    assert out.max() == top and out.min() == 0


def scan_position(box: PhotoBox, out_w: int, out_h: int):
    """Where each output pixel center lies in the scan, as (x, y) arrays."""
    a = math.radians(box.angle)
    c, s = math.cos(a), math.sin(a)
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    u = xs + 0.5 - out_w / 2.0
    v = ys + 0.5 - out_h / 2.0
    return box.center[0] + u * c - v * s, box.center[1] + u * s + v * c


@pytest.mark.parametrize("angle", [0.0, 15.0, -8.0])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("gray", [False, True])
def test_part_outside_the_scan_is_white(angle, dtype, gray):
    """No picture content is made up for the part that was off the glass."""
    top = int(np.iinfo(dtype).max)
    rng = np.random.default_rng(5)
    shape = (100, 120) if gray else (100, 120, 3)
    # Random pixels well below white, so made-up content would be noticed.
    scan = rng.integers(0, top // 2, size=shape, dtype=dtype)
    box = PhotoBox(center=(10.0, 20.0), width=200.0, height=150.0, angle=angle)
    out = crop_photo(scan, box, None)
    assert out.shape[:2] == (150, 200)
    assert out.ndim == scan.ndim
    assert out.dtype == dtype

    x, y = scan_position(box, 200, 150)
    # One pixel of slack on both sides of the scan border.
    outside = (x < -1.0) | (y < -1.0) | (x > 121.0) | (y > 101.0)
    inside = (x > 1.0) & (y > 1.0) & (x < 119.0) & (y < 99.0)
    assert outside.any() and inside.any()
    assert np.all(out[outside] == top)
    # Inside the scan the pixels are the scan's own, not white.
    assert out[inside].max() < 0.9 * top
    assert out[inside].std() > 0.1 * top


def test_white_fill_does_not_disturb_pixels_next_to_the_scan_border():
    rng = np.random.default_rng(6)
    scan = cv2.GaussianBlur(rng.integers(0, 200, size=(120, 160), dtype=np.uint8), (0, 0), 2.0)
    box = PhotoBox(center=(30.0, 40.0), width=140.0, height=120.0, angle=10.0)
    out = crop_photo(scan, box, None)
    want = reference_warp(scan, box, cv2.INTER_LANCZOS4)
    x, y = scan_position(box, 140, 120)
    inside = (x > 0.5) & (y > 0.5) & (x < 159.5) & (y < 119.5)
    assert np.abs(out[inside].astype(int) - want[inside].astype(int)).max() <= 1
    assert np.all(out[(x < -1.0) | (y < -1.0)] == 255)


def test_straight_box_outside_scan_keeps_inside_pixels():
    rng = np.random.default_rng(3)
    scan = rng.integers(0, 200, size=(50, 60), dtype=np.uint8)
    box = PhotoBox(center=(0.0, 0.0), width=40.0, height=20.0, angle=0.0)
    out = crop_photo(scan, box, None)  # columns -20..19, rows -10..9
    assert out.shape == (20, 40)
    assert np.array_equal(out[10:, 20:], scan[0:10, 0:20])
    # The rest was off the scan and is white.
    assert np.all(out[:10] == 255) and np.all(out[:, :20] == 255)


def test_straight_box_fully_outside_scan_is_white():
    scan = np.zeros((50, 60, 3), dtype=np.uint16)
    box = PhotoBox(center=(-100.0, -100.0), width=40.0, height=20.0, angle=0.0)
    out = crop_photo(scan, box, None)
    assert out.shape == (20, 40, 3)
    assert np.all(out == 65535)
