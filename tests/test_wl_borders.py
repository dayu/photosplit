"""White-bordered prints on a white scanner lid.

The paper of a white border looks the same as the lid. The edge search then
stops at the edge of the picture, and a second search further out looks for
the paper edge (see _refine). The tests here cover what can go wrong there:

- Two bordered prints a few millimeters apart. The rough region of a print
  covers its picture only, so the border of one print looks like free lid
  to the other. A side of one print must not move out to the paper edge of
  the other, and the side that faces the other print must keep its border.
- A narrow border at a low resolution that the box cut off. The check for
  a faint line outside the box must still see the paper edge and give a
  doubt.
- A lid that the scanner clipped to 255 in most places, with patches a
  little darker. The patches must not move a side out into bare lid.

The scans are built here from tests/synth.py. A print with a border is a
picture set into a tile of paper color, with the grain of real paper.
"""

from __future__ import annotations

import io
import math

import cv2
import numpy as np
import pytest

import synth
from photosplit.detect import detect_photos
from photosplit.model import PhotoBox
from synth import (PhotoSpec, lid_color, make_picture, make_scan, scanner_finish,
                   visible_box_error)

MM = 25.4


def bordered_tile(size_inches, dpi, border_mm, paper, style, seed):
    """A print face: a drawn picture inside a border of paper color.

    The paper has a grain of one level, as real paper has. Returns an RGB
    uint8 array to pass as PhotoSpec.picture.
    """
    width, height = int(round(size_inches[0] * dpi)), int(round(size_inches[1] * dpi))
    border = int(round(border_mm / MM * dpi))
    rng = np.random.default_rng([seed, 31])
    tile = np.empty((height, width, 3), np.float32)
    tile[:] = paper
    tile += rng.standard_normal((height, width, 1)).astype(np.float32)
    tile = np.clip(tile + 0.5, 0, 255).astype(np.uint8)
    tile[border:height - border, border:width - border] = make_picture(
        width - 2 * border, height - 2 * border, style, seed)
    return tile


def two_bordered_prints(arrange, gap_mm, border_mm, shadow, lid_level, seed, dpi=300):
    """Two bordered prints, one beside or above the other, on a white lid.

    The paper has the color of the lid. Returns (pixels, true boxes).
    """
    paper = np.array(lid_color("light", lid_level))
    if arrange == "stack":
        size = (6.0, 4.0)
        first = (1.0 + size[0] / 2, 1.0 + size[1] / 2)
        second = (first[0] + 0.1, first[1] + size[1] + gap_mm / MM)
    else:
        size = (3.5, 5.0)
        first = (0.6 + size[0] / 2, 1.5 + size[1] / 2)
        second = (first[0] + size[0] + gap_mm / MM, first[1] + 0.1)
    specs = [PhotoSpec(first, size, 0.0,
                       picture=bordered_tile(size, dpi, border_mm, paper, "scene", seed)),
             PhotoSpec(second, size, 0.5,
                       picture=bordered_tile(size, dpi, border_mm, paper, "dark", seed + 1))]
    return make_scan(specs, (8.5, 11.7), dpi, "light", seed, shadow=shadow,
                     lid_level=lid_level)


def error_mm(found: PhotoBox, truth: PhotoBox, shape, dpi) -> float:
    return visible_box_error(found, truth, shape) / dpi * MM


def match(result, truth):
    """Pair each true box with the found box whose center is nearest."""
    return [(min(result.photos, key=lambda box: math.dist(box.center, true.center)), true)
            for true in truth]


# Each of these lost the border on the side that faces the other print, or
# on a side where the second round of the edge search went back to the edge
# of the picture. All were found with a doubt at most.
@pytest.mark.parametrize("arrange, gap_mm, border_mm, shadow, lid_level, seed", [
    ("beside", 3, 3, 0.2, 232, 1),
    ("beside", 3, 3, 0.2, 245, 2),
    ("beside", 4, 3, 0.4, 232, 1),
    ("beside", 5, 5, 0.2, 232, 2),
    ("stack", 3, 3, 0.4, 245, 2),
    ("stack", 5, 3, 0.2, 232, 2),
])
def test_bordered_prints_a_few_mm_apart_keep_their_borders(arrange, gap_mm, border_mm, shadow,
                                                           lid_level, seed):
    pixels, truth = two_bordered_prints(arrange, gap_mm, border_mm, shadow, lid_level, seed)
    result = detect_photos(pixels, 300)
    assert len(result.photos) == 2
    for found, true in match(result, truth):
        assert error_mm(found, true, pixels.shape, 300) <= 1.0, found.doubts


def narrow_border_scan(style, paper_minus_lid, dpi, fmt, seed):
    """One 4x6 print with a 2 mm border on a lid of level 240, faint shadow."""
    paper = np.clip(np.array(lid_color("light", 240)) + paper_minus_lid, 0, 255)
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(-3, 3))
    spec = PhotoSpec((4.2, 5.8), (4.0, 6.0), angle,
                     picture=bordered_tile((4.0, 6.0), dpi, 2.0, paper, style, seed))
    pixels, truth = make_scan([spec], (8.5, 11.7), dpi, "light", seed, shadow=0.5,
                              lid_level=240)
    pixels = scanner_finish(pixels, dpi, seed)
    if fmt == "jpeg":
        data = io.BytesIO()
        from PIL import Image
        Image.fromarray(pixels).save(data, "JPEG", quality=85)
        pixels = np.asarray(Image.open(io.BytesIO(data.getvalue())).convert("RGB")).copy()
    return pixels, truth[0]


# The box stops at the edge of the picture and the 2 mm border is cut off.
# Below about 350 dpi the faint line check used to start its search past the
# paper edge, so nothing told the user.
@pytest.mark.parametrize("style, paper_minus_lid, dpi, fmt, seed", [
    ("scene", -3, 150, "png", 0),
    ("dark", -3, 150, "jpeg", 0),
    ("sky", 0, 150, "png", 1),
    ("scene", 0, 200, "jpeg", 1),
    ("sky", -3, 200, "png", 1),
])
def test_narrow_border_cut_off_at_low_dpi_is_doubtful(style, paper_minus_lid, dpi, fmt, seed):
    pixels, truth = narrow_border_scan(style, paper_minus_lid, dpi, fmt, seed)
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    found = result.photos[0]
    assert found.doubts or error_mm(found, truth, pixels.shape, dpi) <= 1.0


@pytest.mark.parametrize("style, seed", [("scene", 0), ("dark", 1), ("sky", 2)])
@pytest.mark.parametrize("dpi", [150, 200])
def test_jpeg_ripples_of_a_borderless_print_give_no_doubt(style, seed, dpi):
    """A JPEG file leaves ripples beside a strong edge. They are not a border."""
    rng = np.random.default_rng(seed)
    spec = PhotoSpec((4.2, 5.8), (4.0, 6.0), float(rng.uniform(-3, 3)), picture=style)
    pixels, truth = make_scan([spec], (8.5, 11.7), dpi, "light", seed, shadow=0.5,
                              lid_level=240)
    pixels = scanner_finish(pixels, dpi, seed)
    data = io.BytesIO()
    from PIL import Image
    Image.fromarray(pixels).save(data, "JPEG", quality=75)
    pixels = np.asarray(Image.open(io.BytesIO(data.getvalue())).convert("RGB")).copy()
    result = detect_photos(pixels, dpi)
    assert len(result.photos) == 1
    assert not result.doubtful, result.photos[0].doubts
    assert error_mm(result.photos[0], truth[0], pixels.shape, dpi) <= 1.0


# ---------------------------------------------------------------------------
# A lid clipped to 255 with patches a little darker
# ---------------------------------------------------------------------------

LAYOUT_SIZES = [(6, 4), (4, 6), (7, 5), (5, 7), (5, 3.5), (3.5, 5)]
CANVAS = (8.5, 11.7)


def patchy_layout(index):
    """2 to 4 prints at 300 dpi with at least 6 mm of lid around each.

    Some prints have a white border of 0.1 to 0.25 inch. Returns specs.
    """
    rng = np.random.default_rng([index, 17])
    count = 2 + index % 3
    gap = 6 / MM
    pool = LAYOUT_SIZES if count < 4 else [(5, 3.5), (3.5, 5), (3.5, 5), (3.5, 3.5), (6, 4),
                                           (4, 6), (3.5, 5)]
    for _ in range(3000):
        prints = []
        for _i in range(count):
            w, h = pool[int(rng.integers(len(pool)))]
            style = str(rng.choice(["scene", "scene", "scene", "dark", "sky"]))
            border = float(rng.uniform(0.1, 0.25)) if rng.random() < 0.4 else 0.0
            bw = str(rng.choice(["gray", "warm"])) if rng.random() < 0.15 else None
            angle = float(rng.uniform(-4, 4))
            prints.append((w, h, angle, border, style, bw))
        prints.sort(key=lambda p: -p[0] * p[1])
        boxes = []
        for w, h, angle, border, style, bw in prints:
            c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
            hx, hy = (w * c + h * s) / 2, (w * s + h * c) / 2
            if 2 * hx + 2 * gap > CANVAS[0] or 2 * hy + 2 * gap > CANVAS[1]:
                break
            for _try in range(300):
                cx = float(rng.uniform(hx + gap, CANVAS[0] - hx - gap))
                cy = float(rng.uniform(hy + gap, CANVAS[1] - hy - gap))
                if all(abs(cx - b[0]) >= hx + b[2] + gap or abs(cy - b[1]) >= hy + b[3] + gap
                       for b in boxes):
                    boxes.append((cx, cy, hx, hy,
                                  PhotoSpec((cx, cy), (w, h), angle, border, style, bw)))
                    break
            else:
                break
        if len(boxes) == count:
            specs = [b[4] for b in boxes]
            return [specs[i] for i in rng.permutation(count)]
    raise RuntimeError("no layout")


def patchy_clipped_scan(index, lid_level, texture, dpi=300):
    """A lid with patches about 3 mm across, which the scanner clipped to 255.

    The lid gets a mottling of `texture` levels and a fine grain of half
    that. Every print has the usual shadow line. The scan is then scaled so
    that 3 levels below the lid level reach 255, as a scanner does that
    sets its white point on the lid. Most of the lid is 255 then, with
    patches a few levels below. Returns (pixels, true boxes).
    """
    specs = patchy_layout(index)
    rng = np.random.default_rng([index, 91])
    width, height = int(round(CANVAS[0] * dpi)), int(round(CANVAS[1] * dpi))
    canvas = synth.make_background(width, height, "light", index, lid_level)
    cells = max(4, int(CANVAS[0] * MM / 3))
    canvas += synth._smooth_noise(rng, width, height, cells)[:, :, None] * texture
    canvas += rng.standard_normal((height, width, 1), dtype=np.float32) * (texture * 0.5)
    lid_rgb = tuple(np.array(lid_color("light", lid_level), np.float32))
    truth, placed = [], []
    for spec in specs:
        cx, cy = spec.center_inches[0] * dpi, spec.center_inches[1] * dpi
        w, h = spec.size_inches[0] * dpi, spec.size_inches[1] * dpi
        truth.append(PhotoBox((cx, cy), w, h, float(spec.angle)))
        placed.append((spec, cx, cy, w, h))
        synth._draw_shadow(canvas, cx, cy, w, h, spec.angle, dpi, 1.0)
    for i, (spec, cx, cy, w, h) in enumerate(placed):
        tile = synth._build_tile(spec, w, h, dpi, synth.tile_seed(index, i), lid_rgb)
        synth._paste_tile(canvas, tile, cx, cy, w, h, spec.angle)
    work = np.clip(canvas + 0.5, 0, 255).astype(np.uint8).astype(np.float32)
    work = cv2.GaussianBlur(work, (0, 0), max(0.45, 0.6 * dpi / 300))
    work += rng.standard_normal(work.shape[:2] + (1,), dtype=np.float32) * 0.85
    work += rng.standard_normal(work.shape, dtype=np.float32) * 0.5
    work = work * (255.0 / (lid_level - 3.0))
    return np.clip(work + 0.5, 0, 255).astype(np.uint8), truth


# In each scan the empty-area model moved one side of a print 11 to 14 mm out
# into bare lid, with no doubt: the patches of the lid between two prints
# looked like a pale band of the print.
@pytest.mark.parametrize("index", [28, 40])
def test_patchy_clipped_lid_does_not_move_a_side_into_bare_lid(index):
    pixels, truth = patchy_clipped_scan(index, 250.0, 2.0)
    result = detect_photos(pixels, 300)
    assert len(result.photos) == len(truth)
    for found, true in match(result, truth):
        error = error_mm(found, true, pixels.shape, 300)
        # A side far out in bare lid is never right. A smaller error, such
        # as a border cut off, must at least come with a doubt.
        assert error <= 2.0
        assert error <= 1.0 or found.doubts
