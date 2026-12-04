"""Check how well photosplit parts prints that lie close together.

Run it as:  uv run python tools/check_packed.py [fake] [real] [options]

This is a check of the gap search in src/photosplit/detect.py (see "Gaps
between prints that lie close together" in DESIGN.md) on many scans that
no test covers one by one. It prints tables and changes no file.

fake: fake scans of prints on a white lid, in sets. Each set changes one
    thing and has its own table. Without --full a quick run of about 3100
    scans is made (about 6 minutes with 16 worker processes). --full uses
    more layouts, gaps, tilts and seeds and adds a gray lid and a dark
    background: about 25600 scans, roughly an hour.

    classic     eleven layouts, nominal gaps of 0 to 4 mm, tilts up to 2.5
                degrees, prints with lid around them or running off the
                scan, resolution known and unknown, at 150 dpi. Tilted
                layouts add room for the rotation, so a nominal zero gap
                means contact only in untilted layouts.
    dpi         150, 300 and 600 dots per inch
    seeds       other pictures and other tilts
    pictures    drawn pictures, pale-sky pictures, and real photos from
                samples/photos when that folder is there
    border      prints with a white border of 3 mm
    lid         lid levels 236 (off-white), 246, 252 and a clipped 255
    shadow      the thin line on all four sides, and the shadow measured on
                a real scan: strong on one side, weak on the two next to
                it, none on the opposite side
    edge        straight paper edges and wavy (deckled) ones
    uneven      a lid that gets darker toward one side, and a soft shadow
                that fades in from an edge of the glass
    resolution  known and unknown
    realgap     two tilted prints placed by their real closest distance
                (0.3, 1, 2, 3 mm), parallel or with a wedge-shaped gap
    sizes       two prints of different sizes, 0.5 to 2 mm apart
    one         one print that must stay one photo although its picture
                holds a straight pale stripe, a collage divider, a frame
                or a pale patch
    contact     two prints side by side (or one above the other), one of
                them tilted, so that the lid between them is a wedge that
                ends where the corners overlap by 0.25 to 1.5 mm (the
                corner-contact set of tools/check_gap_grid.py). --full
                adds 300 dpi and lid 246.
    seam        prints with rounded corners that lie edge to edge (two,
                three in a column, or four in a square), with no lid
                between them, only a thin seam line. At each end of the
                seam the rounded corners leave a small opening onto the
                lid. Each table changes one thing: corner radius, how
                strongly the seam shows (1 = as on the real scan
                samples/real/packed_five_seam.jpg), blur, a scan made at
                twice the resolution and halved, tilt, dpi, resolution
                known or not, lid level, picture (also pictures with a
                straight line 1 to 2.5 mm from the seam), margin.
                "seam one" is one print with rounded corners and a line
                in its picture where the seam of two prints would be; it
                must stay one photo.

    How a scan is judged (tests/judge.py), worst first: "lost or cut"
    means part of a print is in no photo, or a print was cut into several
    photos. "joined" means one photo holds two prints. "too large" means
    every print is whole and alone, but a photo holds more than 1 mm of
    lid around it, or there is a photo with no print in it. A wrong scan
    counts as flagged only when the wrong photos carry a doubt other than
    "photo touches the border of the scan" (or the scan as a whole has a
    doubt). A wrong scan that is not flagged is a silent failure. Right
    scans that carry such a doubt are counted too (false alarms).

real: the real scans in samples/real/. Scans with hand-marked corners in
    sources.json ("corners", see tests/test_real_scans.py) are compared
    with them. Then changed copies of the real packed scans (the files
    whose name starts with "packed_"): turned by 90 degrees, mirrored,
    smaller and larger, darker, with a tinted lid, in gray, with a margin
    of lid, turned by a few degrees, compressed, with noise, blurred. Each
    copy must give as many photos as the scan itself. For quarter turns and
    mirrors, also compare the visible boxes with the transformed boxes from
    the original scan at the same DPI setting. samples/real/ is not
    in git, so this part is skipped when no such file is there.

Options:
    --full           the large run of the fake part
    --set NAME       run only this set (may be given several times)
    --workers N      number of worker processes (default: one per CPU
                     core)
    --max-silent N   exit with code 1 when more than N white-lid or
                     gray-lid scans are wrong and not flagged
    --list-silent    print every silent failure

With no part named both parts run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from dataclasses import replace
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from judge import judge  # noqa: E402
from synth import (CLIPPED_LID_LEVEL, LIGHT_LID_LEVEL, PAPER_WHITE, SEAM_TINT,  # noqa: E402
                   SEAM_WIDTH_MM, PhotoSpec, add_seam_line, closest_distance_inches, fit_picture,
                   lid_color, make_picture, make_scan, real_shadow, visible_box_error)

from photosplit import cli  # noqa: E402
from photosplit.detect import detect_photos  # noqa: E402
from photosplit.imagefile import read_image  # noqa: E402

MM = 25.4
TOLERANCE_MM = 1.0
UPRIGHT, SIDEWAYS = (3.5, 5.0), (5.0, 3.5)
PHOTOS = sorted((ROOT / "samples" / "photos").rglob("*.jpg"))


def layouts() -> dict[str, list[tuple]]:
    """Each layout is a list of slots: x and y in inches, each with a count
    of gaps to add, then the width and height of the print."""
    return {
        "pair side by side (=5x7)": [(0, 0, 0, 0, *UPRIGHT), (3.5, 1, 0, 0, *UPRIGHT)],
        "pair stacked (=5x7)": [(0, 0, 0, 0, *SIDEWAYS), (0, 0, 3.5, 1, *SIDEWAYS)],
        "pair 4x6 side by side": [(0, 0, 0, 0, 4, 6), (4, 1, 0, 0, 4, 6)],
        "three in a column": [(0, 0, i * 3.5, i, *SIDEWAYS) for i in range(3)],
        "2x2 grid": [(c * 3.5, c, r * 5, r, *UPRIGHT) for r in range(2) for c in range(2)],
        "3 sideways + 2 upright": ([(0, 0, i * 3.5, i, *SIDEWAYS) for i in range(3)]
                                   + [(5, 1, i * 5, i, *UPRIGHT) for i in range(2)]),
        "2 upright + 3 sideways": ([(0, 0, i * 5, i, *UPRIGHT) for i in range(2)]
                                   + [(3.5, 1, i * 3.5, i, *SIDEWAYS) for i in range(3)]),
        "2x3 wallets": [(c * 2.5, c, r * 3.5, r, 2.5, 3.5) for r in range(2) for c in range(3)],
        "5x7 + two 3.5x3.5": [(0, 0, 0, 0, 5, 7), (5, 1, 0, 0, 3.5, 3.5),
                              (5, 1, 3.5, 1, 3.5, 3.5)],
        "pinwheel": [(0, 0, 0, 0, *SIDEWAYS), (5, 1, 0, 0, *UPRIGHT), (3.5, 1, 5, 1, *SIDEWAYS),
                     (0, 0, 3.5, 1, *UPRIGHT)],
        "rows of different prints": [(0, 0, 0, 0, 4, 3), (4, 1, 0, 0, 4, 3),
                                     (0, 0, 3, 1, 2.67, 4), (2.67, 1, 3, 1, 2.67, 4),
                                     (5.34, 2, 3, 1, 2.66, 4)],
    }


CORE_LAYOUTS = ["pair side by side (=5x7)", "pair 4x6 side by side", "three in a column",
                "2x2 grid", "3 sideways + 2 upright"]

# What every case has unless its set changes it. "kind" picks the builder.
DEFAULTS = {"kind": "grid", "dpi": 150, "seed": 1, "lid": 236, "known": True,
            "pictures": "drawn", "border": 0.0, "shadow": "thin line, strength 0.3",
            "edge": "straight", "uneven": "even"}

LID_NAMES = {236: "236 (off-white)", 246: "246", 252: "252", "clipped": "255, clipped",
             205: "205 (gray)", "dark": "dark background"}
SHADOWS = ["thin line, strength 0.3", "thin line, strength 1.0", "none",
           "real, strong side bottom", "real, strong side right", "real, strong side top",
           "real, strong side left"]
UNEVEN = {"even": {}, "6 levels darker to the left": {"lid_slope": (6.0, "left")},
          "12 levels darker to the left": {"lid_slope": (12.0, "left")},
          "18 levels darker to the left": {"lid_slope": (18.0, "left")},
          "12 levels darker to the bottom": {"lid_slope": (12.0, "bottom")},
          "glass edge shadow, 8 levels over 10 mm": {"glass_edge_shadow": ("top", 8.0, 10.0)},
          "glass edge shadow, 20 levels over 15 mm": {"glass_edge_shadow": ("left", 20.0, 15.0)}}


# ---------------------------------------------------------------------------
# Building one fake scan
# ---------------------------------------------------------------------------


def build(layout, gap_mm: float, tilt: float, margin_mm: float, seed: int):
    """Return (specs, canvas in inches) of one fake scan of a layout."""
    rng = np.random.default_rng(seed)
    # Room for the tilt: a slot is wider than its print, so tilted prints
    # do not overlap.
    step = gap_mm / MM + (5.0 * math.tan(math.radians(tilt)) if tilt else 0.0)
    kinds = ["scene", "dark", None]
    start = margin_mm / MM if margin_mm > 0 else -0.03
    specs = []
    for i, (x, x_gaps, y, y_gaps, w, h) in enumerate(layout):
        angle = float(rng.uniform(-tilt, tilt)) if tilt else 0.0
        specs.append(PhotoSpec((start + x + x_gaps * step + w / 2, start + y + y_gaps * step + h / 2),
                               (w, h), angle, picture=kinds[(i + seed) % len(kinds)]))
    right = max(s.center_inches[0] + s.size_inches[0] / 2 for s in specs)
    bottom = max(s.center_inches[1] + s.size_inches[1] / 2 for s in specs)
    canvas = (right + (margin_mm / MM if margin_mm > 0 else -0.03),
              bottom + (margin_mm / MM if margin_mm > 0 else 0.08))
    return specs, canvas


def build_pair(first, second, arrange: str, tilts, gap_mm: float, margin_mm: float,
               align: str = "start"):
    """Two prints whose real closest distance is gap_mm.

    arrange: "side" puts the second print to the right of the first,
    "stack" puts it below. tilts: the tilt of each print in degrees. The
    second print is moved toward the first until the smallest distance
    between the two papers is gap_mm, wherever along the gap that is.
    align: "start" lines up the top (or left) sides, "middle" the middles.
    """
    (w1, h1), (w2, h2) = first, second
    a = PhotoSpec((0.0, 0.0), first, tilts[0])

    def second_at(distance: float) -> PhotoSpec:
        if arrange == "side":
            across = (h2 - h1) / 2 if align == "start" else 0.0
            return PhotoSpec((distance, across), second, tilts[1])
        across = (w2 - w1) / 2 if align == "start" else 0.0
        return PhotoSpec((across, distance), second, tilts[1])

    low, high = 0.0, 30.0  # the prints overlap at 0 and are far apart at 30 inches
    for _ in range(60):
        middle = (low + high) / 2
        if closest_distance_inches(a, second_at(middle)) > gap_mm / MM:
            high = middle
        else:
            low = middle
    b = second_at(high)
    corners = np.concatenate([_corners(a), _corners(b)])
    pad = margin_mm / MM if margin_mm > 0 else -0.03
    shift = pad - corners.min(axis=0)
    specs = [PhotoSpec((float(s.center_inches[0] + shift[0]), float(s.center_inches[1] + shift[1])),
                       s.size_inches, s.angle) for s in (a, b)]
    size = corners.max(axis=0) - corners.min(axis=0) + 2 * pad
    return specs, (float(size[0]), float(size[1]))


def contact_specs(tilt: float, overlap_mm: float, transpose: bool, width: float):
    """Two prints whose facing sides meet at a wedge of lid.

    The first print stands straight; the second is turned by tilt degrees
    and moved so that at the narrow end of the wedge the corners overlap by
    overlap_mm. The paper edges converge by tan(tilt) along the long side.
    transpose puts the second print below the first. Returns (specs, canvas).
    """
    height = 5.0
    offset = height / 2 * math.tan(math.radians(abs(tilt))) - overlap_mm / MM
    specs = [PhotoSpec((0.5 + width / 2, 3), (width, height), picture="dark"),
             PhotoSpec((0.5 + 1.5 * width + offset, 3), (width, height), tilt, picture="scene")]
    canvas = (1.2 + 2 * width, 6)
    if transpose:
        specs = [replace(p, center_inches=p.center_inches[::-1], size_inches=p.size_inches[::-1],
                         angle=-p.angle) for p in specs]
        canvas = canvas[::-1]
    return specs, canvas


def contact_scan(case):
    """The corner-contact scan of tools/check_gap_grid.py: case is (tilt,
    overlap in mm, transpose, resolution known, width in inches), at 150 dpi.
    Returns (pixels, true boxes, the dpi to give the program)."""
    tilt, overlap_mm, transpose, known_dpi, width = case
    dpi = 150
    specs, canvas = contact_specs(tilt, overlap_mm, transpose, width)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, shadow=0.3)
    return pixels, truth, dpi if known_dpi else None


# Prints that lie edge to edge with rounded corners: name -> (size of one
# print in inches as it lies, columns, rows). The real scan
# samples/real/packed_five_seam.jpg has a column of three such prints.
SEAM_LAYOUTS = {"pair stacked": ((5.0, 3.5), 1, 2), "pair side by side": ((3.5, 5.0), 2, 1),
                "three in a column": ((5.0, 3.5), 1, 3), "2x2": ((3.5, 5.0), 2, 2)}
# Lines in the picture of a single print, where the seam of two prints
# would be. Each must stay inside one photo.
SEAM_LINES = ("seam-like line", "faint seam-like line", "dark line 0.5 mm", "pale line 1 mm",
              "two pictures meet, no line")
# Pictures with a straight line close to the seam: (color, distance from
# the seam in mm, width in mm).
NEAR_LINES = {"dark line 1 mm from the seam": ((30, 30, 34), 1.0, 0.4),
              "dark line 2.5 mm from the seam": ((30, 30, 34), 2.5, 0.4),
              "pale line 1.5 mm from the seam": (PAPER_WHITE, 1.5, 0.6)}


def _turned_block(size, columns: int, rows: int, tilt: float, margin_mm: float):
    """Where the middle of a block of prints lies, and the canvas around it.

    The block is turned by tilt degrees about its middle. With a margin the
    lid shows on all four sides; without one the block runs off the scan on
    the left, top and right sides, as in build(). Returns (middle, canvas,
    a function from block inches to scan inches).
    """
    width, height = size[0] * columns, size[1] * rows
    a = math.radians(tilt)
    c, s = math.cos(a), math.sin(a)
    ex = abs(width / 2 * c) + abs(height / 2 * s)
    ey = abs(width / 2 * s) + abs(height / 2 * c)
    if margin_mm > 0:
        pad = margin_mm / MM
        middle = (ex + pad, ey + pad)
        canvas = (2 * ex + 2 * pad, 2 * ey + 2 * pad)
    else:
        middle = (ex - 0.03, ey - 0.03)
        canvas = (2 * ex - 0.06, 2 * ey + 0.05)

    def place(x: float, y: float):
        # The same turn as a PhotoSpec angle: clockwise on screen.
        return (middle[0] + x * c - y * s, middle[1] + x * s + y * c)
    return middle, canvas, place


def seam_specs(layout: str, tilt: float, radius_mm: float, margin_mm: float):
    """Prints in a grid, edge to edge, all turned together by tilt degrees.

    Returns (specs, canvas in inches, seams, near): seams is a list of
    (start, end) in inches, the straight part of each line where two prints
    meet (between the rounded corners). near is the side of the first print
    that touches another print ("right" or "bottom").
    """
    size, columns, rows = SEAM_LAYOUTS[layout]
    width, height = size[0] * columns, size[1] * rows
    _, canvas, place = _turned_block(size, columns, rows, tilt, margin_mm)
    specs = [PhotoSpec(place((col + 0.5) * size[0] - width / 2, (row + 0.5) * size[1] - height / 2),
                       size, tilt, corner_radius_mm=radius_mm)
             for row in range(rows) for col in range(columns)]
    trim = radius_mm / MM
    seams = []
    for row in range(rows):
        for col in range(columns):
            x0, y0 = col * size[0] - width / 2, row * size[1] - height / 2
            if col + 1 < columns:
                x = x0 + size[0]
                seams.append((place(x, y0 + trim), place(x, y0 + size[1] - trim)))
            if row + 1 < rows:
                y = y0 + size[1]
                seams.append((place(x0 + trim, y), place(x0 + size[0] - trim, y)))
    return specs, canvas, seams, "right" if columns > 1 else "bottom"


def _line_in_picture(picture: np.ndarray, side: str, depth_px: float, width_px: float,
                     color) -> np.ndarray:
    """A straight line along one side of a picture, depth_px in from it."""
    h, w = picture.shape[:2]
    out = picture.astype(np.float32)
    if side in ("bottom", "top"):
        pos = np.arange(h) + 0.5
        middle = h - depth_px if side == "bottom" else depth_px
        cover = np.clip(width_px / 2 + 0.5 - np.abs(pos - middle), 0, 1)[:, None, None]
    else:
        pos = np.arange(w) + 0.5
        middle = w - depth_px if side == "right" else depth_px
        cover = np.clip(width_px / 2 + 0.5 - np.abs(pos - middle), 0, 1)[None, :, None]
    out = out + (np.array(color, np.float32) - out) * cover
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def seam_pictures(case: dict, specs, near: str, dpi: float, lid) -> None:
    """Set the picture of every print of a seam case, in place."""
    pictures, seed = case["pictures"], case["seed"]
    for i, spec in enumerate(specs):
        w, h = int(round(spec.size_inches[0] * dpi)), int(round(spec.size_inches[1] * dpi))
        if pictures == "every print has a pale sky":
            spec.picture = "sky"
        elif pictures == "photos from samples/photos":
            spec.picture = photo_file(case_salt(case), i)
        else:
            spec.picture = ["scene", "dark", None][(i + seed) % 3]
        if pictures in NEAR_LINES and i == 0:
            color, depth_mm, width_mm = NEAR_LINES[pictures]
            picture = make_picture(w, h, "scene", seed * 1000 + i)
            spec.picture = _line_in_picture(picture, near, depth_mm * dpi / MM,
                                            max(1.0, width_mm * dpi / MM), color)


def single_seam_spec(case: dict, dpi: float, lid):
    """One print with the outline of a seam layout and a line where the seam
    would be. Returns (specs, canvas, no seams, side)."""
    size, columns, rows = SEAM_LAYOUTS[case["layout"]]
    whole = (size[0] * columns, size[1] * rows)
    _, canvas, place = _turned_block(whole, 1, 1, case["tilt"], case["margin"])
    w, h = int(round(whole[0] * dpi)), int(round(whole[1] * dpi))
    seed, line = case["seed"], case["line"]
    if case["pictures"] == "photos from samples/photos":
        picture = fit_picture(photo_file(case_salt(case), 0), w, h).copy()
    else:
        picture = make_picture(w, h, "scene", seed * 1000)
    # The line lies where the first two prints of the layout would meet.
    side = "right" if columns > 1 else "bottom"
    depth = (w - size[0] * dpi) if side == "right" else (h - size[1] * dpi)
    if line == "two pictures meet, no line":
        other = make_picture(w, h, "dark", seed * 1000 + 1)
        cut = int(round(size[0] * dpi)) if side == "right" else int(round(size[1] * dpi))
        if side == "right":
            picture[:, cut:] = other[:, cut:]
        else:
            picture[cut:] = other[cut:]
    elif line in ("seam-like line", "faint seam-like line"):
        share = 1.0 if line == "seam-like line" else 0.5
        color = np.minimum(np.array(lid, np.float32), 255) * np.array(SEAM_TINT, np.float32)
        lined = _line_in_picture(picture, side, depth, max(1.0, SEAM_WIDTH_MM * dpi / MM), color)
        picture = np.clip(picture + share * (lined.astype(np.float32) - picture) + 0.5,
                          0, 255).astype(np.uint8)
    elif line == "dark line 0.5 mm":
        picture = _line_in_picture(picture, side, depth, max(1.0, 0.5 * dpi / MM), (30, 30, 34))
    elif line == "pale line 1 mm":
        picture = _line_in_picture(picture, side, depth, max(1.0, 1.0 * dpi / MM), PAPER_WHITE)
    else:
        raise ValueError(line)
    spec = PhotoSpec(place(0.0, 0.0), whole, case["tilt"], picture=picture,
                     corner_radius_mm=case["radius"])
    return [spec], canvas, [], side


def seam_scan(case: dict, background: str, lid_level, settings: dict):
    """Render a seam case: (pixels, true boxes).

    "half" renders at twice the resolution and halves the scan, as a scan
    made at a higher setting and made smaller. "blur" (mm) softens the
    scan with a Gaussian of that width.
    """
    scale = 2 if case["half"] else 1
    dpi = case["dpi"] * scale
    lid = lid_color(background, lid_level)
    if case["kind"] == "seam":
        specs, canvas, seams, near = seam_specs(case["layout"], case["tilt"], case["radius"],
                                                case["margin"])
        seam_pictures(case, specs, near, dpi, lid)
    else:
        specs, canvas, seams, near = single_seam_spec(case, dpi, lid)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, background=background,
                              seed=case["seed"], lid_level=lid_level, **settings)
    seam_lid = tuple(min(255.0, c) for c in lid)
    for start, end in seams:
        pixels = add_seam_line(pixels, np.array(start) * dpi, np.array(end) * dpi, dpi, seam_lid,
                               case["share"])
    if case["blur"] > 0:
        pixels = cv2.GaussianBlur(pixels, (0, 0), case["blur"] * dpi / MM)
    if scale != 1:
        pixels = cv2.resize(pixels, None, fx=1 / scale, fy=1 / scale,
                            interpolation=cv2.INTER_AREA)
        truth = [replace(t, center=(t.center[0] / scale, t.center[1] / scale),
                         width=t.width / scale, height=t.height / scale) for t in truth]
    return pixels, truth


def _corners(spec: PhotoSpec) -> np.ndarray:
    from photosplit.model import PhotoBox
    return PhotoBox(spec.center_inches, spec.size_inches[0], spec.size_inches[1],
                    spec.angle).corners()


_pictures: dict[Path, np.ndarray] = {}


def photo_file(salt: int, index: int) -> np.ndarray:
    """A downloaded photo as an image, at most 2200 pixels long.

    salt: a number that differs from case to case, so that the cases of a
    run use many different photos. The same case always gets the same.
    """
    from PIL import Image
    rng = np.random.default_rng([salt, index, 17])
    path = PHOTOS[int(rng.integers(len(PHOTOS)))]
    if path not in _pictures:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((2200, 2200))
            _pictures[path] = np.asarray(image).copy()
    return _pictures[path]


def case_salt(case: dict) -> int:
    return zlib.crc32(case_key(case).encode())


def choose_pictures(specs, pictures: str, seed: int, salt: int) -> None:
    """Set the picture of every spec, in place."""
    for i, spec in enumerate(specs):
        if pictures == "drawn":
            continue  # build() has chosen "scene", "dark" or the default
        if pictures == "one print in three has a pale sky":
            spec.picture = ["sky", "scene", "dark"][(i + seed) % 3]
        elif pictures == "every print has a pale sky":
            spec.picture = "sky"
        elif pictures == "photos from samples/photos":
            spec.picture = photo_file(salt, i)
        else:
            raise ValueError(pictures)


def decorated_picture(case: dict, size, lid) -> np.ndarray:
    """The picture of a single print with a pale shape drawn on it.

    The shapes are things real pictures hold: a stripe from side to side
    (a pole, a wall, a road), the white dividers of a collage, a white
    frame, a pale patch (a sign, a window, snow).
    """
    dpi, seed, what = case["dpi"], case["seed"], case["what"]
    w, h = int(round(size[0] * dpi)), int(round(size[1] * dpi))
    if case["pictures"] == "photos from samples/photos":
        from synth import fit_picture
        picture = fit_picture(photo_file(case_salt(case), 0), w, h).copy()
    else:
        picture = make_picture(w, h, "scene", seed * 1000)
    color = np.array(lid if case["color"] == "lid" else PAPER_WHITE, np.float32)
    rng = np.random.default_rng([seed, 23])
    mask = np.zeros((h, w), np.uint8)
    px = dpi / MM
    if what.startswith("stripe"):
        width = max(1, int(round(case["width_mm"] * px)))
        if case["across"] == "long side":   # the stripe runs along the short side
            x = int(w * case["at"]) - width // 2
            mask[:, x:x + width] = 1
        else:
            y = int(h * case["at"]) - width // 2
            mask[y:y + width, :] = 1
    elif what == "collage divider":
        width = max(1, int(round(2.0 * px)))
        mask[h // 2 - width // 2:h // 2 - width // 2 + width, :] = 1
        mask[:, w // 2 - width // 2:w // 2 - width // 2 + width] = 1
    elif what == "frame":
        width, inset = max(1, int(round(2.0 * px))), int(round(8.0 * px))
        mask[inset:h - inset, inset:w - inset] = 1
        mask[inset + width:h - inset - width, inset + width:w - inset - width] = 0
    elif what == "pale patch in the middle":
        mask[int(h * 0.3):int(h * 0.7), int(w * 0.35):int(w * 0.65)] = 1
    elif what == "pale patch at one side":
        mask[:int(h * 0.45), int(w * 0.3):int(w * 0.7)] = 1
    elif what != "plain picture":
        raise ValueError(what)
    flat = color[None, None, :] + rng.standard_normal((h, w, 1)).astype(np.float32) * 1.0
    on = mask[:, :, None].astype(np.float32)
    return np.clip(picture * (1 - on) + flat * on + 0.5, 0, 255).astype(np.uint8)


def make_case_scan(case: dict):
    """Return (pixels, true boxes) of the fake scan a case describes."""
    case = {**DEFAULTS, **case}
    dpi, seed, lid = case["dpi"], case["seed"], case["lid"]
    background = "dark" if lid == "dark" else "light"
    lid_level = {"dark": None, 236: None, "clipped": CLIPPED_LID_LEVEL}.get(lid, lid)
    level = LIGHT_LID_LEVEL if lid_level is None else lid_level
    if case["kind"] == "grid":
        specs, canvas = build(layouts()[case["layout"]], case["gap"], case["tilt"],
                              case["margin"], seed)
        choose_pictures(specs, case["pictures"], seed, case_salt(case))
    elif case["kind"] == "pair":
        specs, canvas = build_pair(case["first"], case["second"], case["arrange"], case["tilts"],
                                   case["gap"], case["margin"], case.get("align", "start"))
        for i, spec in enumerate(specs):
            spec.picture = ["scene", "dark", None][(i + seed) % 3]
        choose_pictures(specs, case["pictures"], seed, case_salt(case))
    elif case["kind"] == "one":
        size, pad = case["size"], case["margin"] / MM
        canvas = (size[0] + 2 * pad + 0.4, size[1] + 2 * pad + 0.4)
        picture = decorated_picture(case, size, lid_color(background, lid_level))
        specs = [PhotoSpec((canvas[0] / 2, canvas[1] / 2), size, case["tilt"], picture=picture)]
    elif case["kind"] == "contact":
        specs, canvas = contact_specs(case["tilt"], case["overlap"], case["transpose"],
                                      case["width"])
    elif case["kind"] in ("seam", "seam one"):
        specs = canvas = None
    else:
        raise ValueError(case["kind"])
    for spec in specs or ():
        spec.white_border_inches = case["border"] / MM
        if case["edge"] != "straight":
            spec.deckle_mm = 1.0
    settings = dict(UNEVEN[case["uneven"]])
    shadow = case["shadow"]
    if shadow.startswith("real"):
        settings["shadow_sides"] = real_shadow(shadow.split()[-1], lid_level=level)
    elif shadow == "none":
        settings["shadow"] = False
    else:
        settings["shadow"] = float(shadow.split()[-1])
    if case["edge"] != "straight" and "shadow_sides" not in settings:
        # The thin line is drawn around the rectangle. A wavy edge needs
        # a shadow that follows the paper, so it gets the real pattern.
        settings["shadow_sides"] = real_shadow("bottom", lid_level=level)
        settings.pop("shadow", None)
    if specs is None:
        return seam_scan(case, background, lid_level, settings)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, background=background,
                              seed=seed, lid_level=lid_level, **settings)
    if case["kind"] == "grid" and case["gap"] == 0:
        # Prints that lie edge to edge show their paper edges as a thin light line.
        for box in truth:
            cv2.polylines(pixels, [np.round(box.corners()).astype(np.int32)], True,
                          (208, 203, 198), max(1, round(dpi / 150)), cv2.LINE_AA)
    return pixels, truth


def run_fake(case: dict):
    """Build one scan, run the program on it and judge the result."""
    full = {**DEFAULTS, **case}
    dpi = full["dpi"]
    pixels, truth = make_case_scan(case)
    started = time.time()
    result = detect_photos(pixels, dpi if full["known"] else None)
    seconds = time.time() - started
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                    TOLERANCE_MM * dpi / MM)
    return {"kind": verdict.kind, "flagged": verdict.flagged, "doubtful": verdict.doubtful,
            "lost_mm": verdict.lost_px * MM / dpi, "extra_mm": verdict.extra_px * MM / dpi,
            "found": len(result.photos), "placed": len(truth), "seconds": seconds}


# ---------------------------------------------------------------------------
# The sets of cases
# ---------------------------------------------------------------------------


def core(full: bool, **change) -> list[dict]:
    """The same small block of packed layouts for every set that changes one thing."""
    names = list(layouts()) if full else CORE_LAYOUTS
    gaps = (0.0, 0.5, 1.0, 2.0, 4.0) if full else (0.5, 1.0, 2.0)
    tilts = (0.0, 1.0, 2.5) if full else (0.0, 1.0)
    seeds = change.pop("seeds", (1, 2) if full else (1,))
    return [{"layout": name, "gap": gap, "tilt": tilt, "margin": margin, "seed": seed, **change}
            for name in names for gap in gaps for tilt in tilts for margin in (0, 10)
            for seed in seeds]


def one_axis(full: bool, key: str, values, names=None) -> list[tuple]:
    """Tables for a set that changes one setting of the core block."""
    rows = []
    for value in values:
        label = (names or {}).get(value, value)
        rows += [(str(label), case) for case in core(full, **{key: value})]
    return rows


SEAM_DEFAULTS = {"kind": "seam", "radius": 3.0, "share": 1.0, "blur": 0.0, "half": False,
                 "tilt": 0.0, "margin": 10}


def seam_core(full: bool, **change) -> list[dict]:
    """The block of edge-to-edge prints that each seam set changes one
    setting of: every layout, corner radii of 1.5 and 3 mm, seams that show
    fully, half and a quarter as strongly as on the real scan."""
    loops = {"layout": list(SEAM_LAYOUTS), "radius": (1.5, 3.0), "share": (1.0, 0.5, 0.25),
             "seed": (1, 2) if full else (1,)}
    for key in change:
        loops.pop(key, None)
    cases = [{}]
    for key, values in loops.items():
        cases = [{**case, key: value} for case in cases for value in values]
    return [{**SEAM_DEFAULTS, **case, **change} for case in cases]


def seam_sets(full: bool) -> dict[str, tuple[str, list[tuple[str, dict]]]]:
    """Prints edge to edge with rounded corners, and single prints with a
    line where such a seam would be."""
    sets: dict[str, tuple[str, list]] = {}

    def axis(key, values, label):
        return [(label(value), case) for value in values for case in seam_core(full, **{key: value})]
    sets["seam"] = ("prints edge to edge with rounded corners, by layout",
                    [(c["layout"], c) for c in seam_core(full)])
    sets["seam radius"] = ("prints edge to edge, by corner radius",
                           axis("radius", (0.0, 1.0, 1.5, 2.0, 3.0, 4.5), lambda v: f"{v:g} mm"))
    sets["seam contrast"] = ("prints edge to edge, by how strongly the seam shows (1 = real scan)",
                             axis("share", (1.0, 0.5, 0.25, 0.12), lambda v: f"{v:g}"))
    sets["seam blur"] = ("prints edge to edge, by blur of the scan",
                         axis("blur", (0.0, 0.1, 0.2), lambda v: f"{v:g} mm"))
    sets["seam half"] = ("prints edge to edge, made at twice the resolution and halved",
                         axis("half", (False, True), lambda v: "halved" if v else "as made"))
    sets["seam tilt"] = ("prints edge to edge, by tilt of the block",
                         axis("tilt", (0.0, 1.0, -1.5, 2.5), lambda v: f"{v:g} degrees"))
    sets["seam dpi"] = ("prints edge to edge, by resolution of the scan",
                        axis("dpi", (150, 300, 600), lambda v: f"{v} dpi"))
    sets["seam resolution"] = ("prints edge to edge, resolution known or not",
                               axis("known", (True, False),
                                    lambda v: "known" if v else "unknown"))
    sets["seam lid"] = ("prints edge to edge, by lid level",
                        axis("lid", (236, 246, "clipped", 205), lambda v: LID_NAMES[v]))
    kinds = ["drawn", "every print has a pale sky", *NEAR_LINES]
    if PHOTOS:
        kinds.append("photos from samples/photos")
    sets["seam pictures"] = ("prints edge to edge, by picture", axis("pictures", kinds, str))
    sets["seam margin"] = ("prints edge to edge, by margin",
                           axis("margin", (10, 0), lambda v: "lid around the prints" if v
                                else "prints run off the scan"))

    one = [{**SEAM_DEFAULTS, "kind": "seam one", "layout": layout, "line": line,
            "radius": radius, "tilt": tilt, "known": known, "dpi": dpi, "blur": blur,
            "seed": seed, "pictures": picture, "share": 0.0}
           for layout in ("pair stacked", "pair side by side")
           for line in SEAM_LINES
           for radius in (1.5, 3.0)
           for tilt in (0.0, 1.5)
           for known in (True, False)
           for dpi in ((150, 300) if full else (150,))
           for blur in ((0.0, 0.1) if full else (0.0,))
           for seed in ((1, 2) if full else (1,))
           for picture in (["drawn"] + (["photos from samples/photos"] if PHOTOS and full
                                        else []))]
    sets["seam one"] = ("one print with rounded corners and a line where a seam would be",
                        [(c["line"], c) for c in one])
    return sets


def fake_sets(full: bool) -> dict[str, tuple[str, list[tuple[str, dict]]]]:
    """name -> (title of the table, list of (row label, case))."""
    sets: dict[str, tuple[str, list]] = {}

    classic = [{"layout": name, "gap": gap, "tilt": tilt, "margin": margin, "lid": lid,
                "known": known}
               for name in layouts()
               for gap in (0.0, 0.5, 1.0, 2.0, 4.0)
               for tilt in (0.0, 1.0, 2.5)
               for margin in (0, 10)
               for lid in ((236, 205, "dark") if full else (236,))
               for known in (True, False)]
    light = [c for c in classic if c["lid"] != "dark"]
    sets["classic"] = ("classic sweep, by lid", [(LID_NAMES[c["lid"]], c) for c in classic])
    sets["classic layout"] = ("classic sweep, light lid, by layout",
                              [(c["layout"], c) for c in light])
    sets["classic gap"] = ("classic sweep, light lid, by nominal gap in mm",
                           [(f"{c['gap']:g} mm", c) for c in light])
    sets["classic tilt"] = ("classic sweep, light lid, by tilt in degrees",
                            [(f"up to {c['tilt']:g}", c) for c in light])
    sets["classic margin"] = ("classic sweep, light lid, by margin",
                              [("lid around the prints" if c["margin"] else
                                "prints run off the scan", c) for c in light])
    sets["classic resolution"] = ("classic sweep, light lid, by resolution",
                                  [("known" if c["known"] else "unknown", c) for c in light])

    sets["dpi"] = ("by resolution of the scan (core block)",
                   one_axis(full, "dpi", (150, 300, 600), {150: "150 dpi", 300: "300 dpi",
                                                           600: "600 dpi"}))
    seeds = (1, 2, 3, 4, 5) if full else (1, 2, 3)
    sets["seeds"] = ("by seed: other pictures and tilts (core block)",
                     [(f"seed {seed}", case) for seed in seeds
                      for case in core(full, seeds=(seed,))])
    kinds = ["drawn", "one print in three has a pale sky", "every print has a pale sky"]
    if PHOTOS:
        kinds.append("photos from samples/photos")
    sets["pictures"] = ("by kind of picture (core block)", one_axis(full, "pictures", kinds))
    sets["border"] = ("by white border of the prints (core block)",
                      one_axis(full, "border", (0.0, 3.0), {0.0: "no border", 3.0: "3 mm border"}))
    lids = (236, 246, 252, "clipped") + ((205, "dark") if full else ())
    sets["lid"] = ("by lid level (core block)", one_axis(full, "lid", lids, LID_NAMES))
    sets["shadow"] = ("by paper-edge shadow (core block)", one_axis(full, "shadow", SHADOWS))
    sets["shadow clipped"] = (
        "by paper-edge shadow on a clipped lid (core block)",
        [(shadow, {**case, "lid": "clipped"}) for shadow in SHADOWS[:5]
         for case in core(full, shadow=shadow)])
    sets["edge"] = ("by paper edge, with a 3 mm white border and the real shadow (core block)",
                    [(edge, {**case, "border": 3.0, "shadow": "real, strong side bottom"})
                     for edge in ("straight", "deckled, 1 mm")
                     for case in core(full, edge=edge)])
    sets["uneven"] = ("by uneven lid (core block)", one_axis(full, "uneven", list(UNEVEN)))
    sets["resolution"] = ("by resolution known or not (core block)",
                          one_axis(full, "known", (True, False), {True: "known", False: "unknown"}))

    # Two tilted prints placed by their real closest distance.
    wedges = {"parallel, no tilt": (0.0, 0.0), "parallel, both 2 degrees": (2.0, 2.0),
              "wedge of 0.5 degrees": (0.0, 0.5), "wedge of 1 degree": (-0.5, 0.5),
              "wedge of 2 degrees": (-1.0, 1.0), "wedge of 4 degrees": (-2.0, 2.0)}
    real_gap = [{"kind": "pair", "first": size, "second": size, "arrange": arrange,
                 "tilts": tilts, "wedge": name, "gap": gap, "margin": margin, "seed": seed,
                 "dpi": dpi}
                for size in ((3.5, 5.0), (4.0, 6.0), (2.5, 3.5))
                for arrange in ("side", "stack")
                for name, tilts in wedges.items()
                for gap in (0.3, 1.0, 2.0, 3.0)
                for margin in ((10, 0) if full else (10,))
                for seed in ((1, 2, 3) if full else (1, 2))
                for dpi in ((150, 300) if full else (150,))]
    sets["realgap"] = ("two prints by real closest distance",
                       [(f"{c['gap']:g} mm", c) for c in real_gap])
    sets["realgap wedge"] = ("two prints by shape of the gap",
                             [(c["wedge"], c) for c in real_gap])
    sets["realgap size"] = ("two prints by print size",
                            [(f"two {c['first'][0]:g} x {c['first'][1]:g}", c) for c in real_gap])

    pairs = [((3.5, 5.0), (3.0, 4.0)), ((2.5, 3.5), (3.0, 4.0)), ((3.5, 5.0), (3.5, 3.5)),
             ((4.0, 6.0), (3.5, 5.0)), ((5.0, 7.0), (2.5, 3.5))]
    sizes = [{"kind": "pair", "first": first, "second": second, "arrange": arrange,
              "tilts": tilts, "gap": gap, "margin": 10, "seed": seed, "align": align, "dpi": dpi}
             for first, second in pairs
             for arrange in ("side", "stack")
             for tilts in ((0.0, 0.0), (-0.5, 0.5))
             for gap in (0.5, 1.0, 2.0)
             for align in ("start", "middle")
             for seed in ((1, 2, 3) if full else (1, 2))
             for dpi in ((150, 300) if full else (150,))]

    def pair_name(c):
        return (f"{c['first'][0]:g} x {c['first'][1]:g} and "
                f"{c['second'][0]:g} x {c['second'][1]:g}")
    sets["sizes"] = ("two prints of different sizes, by pair", [(pair_name(c), c) for c in sizes])
    sets["sizes gap"] = ("two prints of different sizes, by real closest distance",
                         [(f"{c['gap']:g} mm", c) for c in sizes])

    # One print that must stay one photo.
    shapes = [{"what": "plain picture", "color": "lid"}]
    for width in (1.0, 2.0, 4.0):
        for color in ("lid", "paper white"):
            for across in ("long side", "short side"):
                shapes.append({"what": f"stripe, {width:g} mm", "width_mm": width, "color": color,
                               "across": across, "at": 0.5})
    shapes.append({"what": "stripe, 2 mm", "width_mm": 2.0, "color": "lid", "across": "long side",
                   "at": 0.33})
    for what in ("collage divider", "frame", "pale patch in the middle", "pale patch at one side"):
        for color in ("lid", "paper white"):
            shapes.append({"what": what, "color": color})
    pictures = ["drawn"] + (["photos from samples/photos"] if PHOTOS else [])
    one = [{"kind": "one", "size": size, "tilt": tilt, "margin": 12, "seed": seed, "dpi": dpi,
            "pictures": picture, **shape}
           for shape in shapes
           for size in ((6.0, 4.0), (5.0, 7.0))
           for tilt in (0.0, 1.5)
           for picture in pictures
           for seed in ((1, 2, 3) if full else (1,))
           for dpi in ((150, 300) if full else (150,))]
    sets["one"] = ("one print that must stay one photo, by what its picture holds",
                   [(c["what"], c) for c in one])
    sets["one color"] = ("one print that must stay one photo, by color of the pale shape",
                         [(c["color"], c) for c in one if c["what"] != "plain picture"])

    # Two prints whose gap is a wedge of lid that ends where the corners
    # overlap. Seed 0 at lid 236 is the scan of tools/check_gap_grid.py.
    contact = [{"kind": "contact", "tilt": tilt, "overlap": overlap, "transpose": transpose,
                "known": known, "width": width, "dpi": dpi, "lid": lid, "seed": 0}
               for tilt, overlap, transpose, known, width in product(
                   (-3, -1, 2), (0.25, 0.75, 1.5), (False, True), (True, False), (3.5, 4))
               for dpi in ((150, 300) if full else (150,))
               for lid in ((236, 246) if full else (236,))]
    sets["contact"] = ("two prints meeting at a corner past a wedge of lid, by overlap",
                       [(f"{c['overlap']:g} mm overlap", c) for c in contact])
    sets["contact tilt"] = ("two prints meeting at a corner, by tilt of the second print",
                            [(f"{c['tilt']:+g} degrees", c) for c in contact])
    sets["contact setting"] = ("two prints meeting at a corner, by dpi, lid and resolution",
                               [(f"{c['dpi']} dpi, lid {c['lid']}, "
                                 + ("known" if c["known"] else "unknown"), c) for c in contact])
    sets.update(seam_sets(full))
    return sets


def chosen_sets(sets: dict, wanted: list[str] | None) -> dict:
    """A set name picks its own table and the tables that share its cases
    ("classic" also picks "classic layout")."""
    if not wanted:
        return sets
    unknown = [name for name in wanted if name not in sets]
    if unknown:
        raise SystemExit(f"unknown set: {', '.join(unknown)}. Sets: "
                         + ", ".join(name for name in sets if " " not in name))
    return {name: value for name, value in sets.items()
            if name in wanted or name.split()[0] in wanted}


def case_key(case: dict) -> str:
    return json.dumps({**DEFAULTS, **case}, sort_keys=True, default=str)


COLUMNS = ("  {name:42s} {total:>5s}  {right:>5s} {doubt:>6s}   {lost:>11s}  {join:>11s}"
           "  {large:>11s}")


def print_table(title: str, rows: list[tuple[str, dict]], outcome: dict) -> None:
    print(f"\n{title}")
    print(COLUMNS.format(name="", total="scans", right="right", doubt="(with", lost="lost or cut",
                         join="joined", large="too large"))
    print(COLUMNS.format(name="", total="", right="", doubt="doubt)", lost="silent/flag",
                         join="silent/flag", large="silent/flag"))
    groups: dict[str, list[dict]] = {}
    for label, case in rows:
        groups.setdefault(label, []).append(outcome[case_key(case)])
    for label, results in groups.items():
        def count(kind: str) -> str:
            some = [r for r in results if r["kind"] == kind]
            silent = sum(not r["flagged"] for r in some)
            return f"{silent:4d} /{len(some) - silent:4d}"
        right = [r for r in results if r["kind"] == "right"]
        print(COLUMNS.format(name=label[:42], total=str(len(results)), right=str(len(right)),
                             doubt=f"({sum(r['doubtful'] for r in right)})",
                             lost=count("lost"), join=count("join"), large=count("large")))


def describe(case: dict) -> str:
    skip = {"kind", "wedge"}
    return ", ".join(f"{k}={v}" for k, v in case.items() if k not in skip)


def fake(full: bool, wanted: list[str] | None, workers: int, list_silent: bool) -> int:
    """Run the fake sets and print their tables. Returns the number of
    silent failures on a light lid."""
    sets = chosen_sets(fake_sets(full), wanted)
    cases: dict[str, dict] = {}
    for _, rows in sets.values():
        for _, case in rows:
            cases.setdefault(case_key(case), case)
    # Large scans first, so the last workers do not wait for one of them.
    order = sorted(cases, key=lambda k: -{**DEFAULTS, **cases[k]}["dpi"])
    print(f"fake: {len(order)} scans, {workers} worker processes"
          + ("" if PHOTOS else ", samples/photos is absent so no real photos are used"))
    started = time.time()
    with Pool(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        results = pool.map(run_fake, [cases[k] for k in order], chunksize=1)
    outcome = dict(zip(order, results))
    for title, rows in sets.values():
        print_table(title, rows, outcome)

    light = [k for k in order if {**DEFAULTS, **cases[k]}["lid"] != "dark"]
    silent = [k for k in light if outcome[k]["kind"] != "right" and not outcome[k]["flagged"]]
    by_kind = {kind: sum(outcome[k]["kind"] == kind for k in silent)
               for kind in ("lost", "join", "large")}
    right = sum(outcome[k]["kind"] == "right" for k in light)
    alarms = sum(outcome[k]["doubtful"] for k in light)
    print(f"\nlight lid, every scan counted once: {right} of {len(light)} right"
          f" ({alarms} of the right ones carry a doubt)")
    print(f"silent failures on a light lid: {len(silent)}"
          f" (lost or cut {by_kind['lost']}, joined {by_kind['join']},"
          f" too large {by_kind['large']})")
    losses = [outcome[k]["lost_mm"] for k in silent if outcome[k]["kind"] == "lost"
              and math.isfinite(outcome[k]["lost_mm"])]
    if losses:
        print(f"paper lost in silent failures: median {np.median(losses):.1f} mm,"
              f" largest {max(losses):.1f} mm")
    larges = [outcome[k]["extra_mm"] for k in silent if outcome[k]["kind"] == "large"
              and math.isfinite(outcome[k]["extra_mm"])]
    if larges:
        print(f"extra crop in silent 'too large' results: median {np.median(larges):.1f} mm,"
              f" largest {max(larges):.1f} mm")
    if list_silent:
        for k in silent:
            r = outcome[k]
            print(f"  silent {r['kind']}: found {r['found']} of {r['placed']},"
                  f" lost {r['lost_mm']:.1f} mm, extra {r['extra_mm']:.1f} mm: "
                  f"{describe(cases[k])}")
    seconds = [r["seconds"] for r in results]
    print(f"time for one scan: mean {np.mean(seconds):.1f} s, longest {max(seconds):.1f} s;"
          f" whole run {time.time() - started:.0f} s")
    return len(silent)


# ---------------------------------------------------------------------------
# Real scans
# ---------------------------------------------------------------------------


def layout_error(found, expected, shape) -> float:
    """Largest visible footprint error across one-to-one matches, in pixels."""
    if len(found) != len(expected):
        return math.inf
    remaining = list(expected)
    worst = 0.0
    for photo in found:
        box = min(remaining, key=lambda t: math.dist(t.center, photo.center))
        remaining.remove(box)
        worst = max(worst, visible_box_error(photo, box, shape))
    return worst


def turn(pixels: np.ndarray, degrees: float) -> np.ndarray:
    h, w = pixels.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    c, s = abs(matrix[0, 0]), abs(matrix[0, 1])
    size = (int(h * s + w * c), int(h * c + w * s))
    matrix[:, 2] += (size[0] / 2 - w / 2, size[1] / 2 - h / 2)
    return cv2.warpAffine(pixels, matrix, size, flags=cv2.INTER_CUBIC,
                          borderValue=(236, 234, 232))


def with_margin(pixels: np.ndarray, mm: float, dpi: float = 300) -> np.ndarray:
    p = int(mm * dpi / MM)
    return cv2.copyMakeBorder(pixels, p, p, p, p, cv2.BORDER_CONSTANT, value=(236, 234, 232))


QUARTER_TURNS = {"turned 90": 1, "turned 180": 2, "turned 270": 3}


def oriented_boxes(boxes, shape, name):
    """Apply the same pixel-coordinate transform to the original detected boxes."""
    h, w = shape[:2]
    if name == "mirrored":
        return [replace(b, center=(w - b.center[0], b.center[1]), angle=-b.angle) for b in boxes]
    for _ in range(QUARTER_TURNS[name]):
        boxes = [replace(b, center=(b.center[1], w - b.center[0]), width=b.height, height=b.width)
                 for b in boxes]
        h, w = w, h
    return boxes


# name -> (change, factor on the resolution)
CHANGES = {
    "as it is": (lambda p: p, 1),
    **{name: (lambda p, k=k: np.ascontiguousarray(np.rot90(p, k)), 1)
       for name, k in QUARTER_TURNS.items()},
    "mirrored": (lambda p: np.ascontiguousarray(p[:, ::-1]), 1),
    "half size": (lambda p: cv2.resize(p, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), .5),
    "two thirds size": (lambda p: cv2.resize(p, None, fx=2 / 3, fy=2 / 3,
                                             interpolation=cv2.INTER_AREA), 2 / 3),
    "double size": (lambda p: cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 2),
    "10% darker": (lambda p: (p * 0.90).astype(np.uint8), 1),
    "20% darker": (lambda p: (p * 0.80).astype(np.uint8), 1),
    "warm lid": (lambda p: np.clip(p * np.array([1.0, 0.95, 0.86]), 0, 255).astype(np.uint8), 1),
    "gray": (lambda p: cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), 1),
    "8 mm of lid around": (lambda p: with_margin(p, 8), 1),
    "lid around, turned 3 degrees": (lambda p: turn(with_margin(p, 8), 3), 1),
    "lid around, turned 7 degrees": (lambda p: turn(with_margin(p, 8), 7), 1),
    "lid around, turned 15 degrees": (lambda p: turn(with_margin(p, 8), 15), 1),
    "turned 2 degrees": (lambda p: turn(p, 2), 1),
    "5 mm cut off all sides": (lambda p: p[60:-60, 60:-60], 1),
    "JPEG quality 40": (lambda p: cv2.imdecode(
        cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR), 1),
    "noise": (lambda p: np.clip(p + np.random.default_rng(0).normal(0, 4, p.shape),
                                0, 255).astype(np.uint8), 1),
    "blurred": (lambda p: cv2.GaussianBlur(p, (0, 0), 1.2), 1),
}



_scans: dict[str, np.ndarray] = {}


def run_real(job):
    """One changed copy of a real scan: (file, change, dpi) -> photos and shape."""
    name, change_name, dpi = job
    if name not in _scans:
        _scans[name] = read_image(ROOT / "samples" / "real" / name).pixels
    changed = CHANGES[change_name][0](_scans[name])
    return detect_photos(changed, dpi).photos, changed.shape


def run_marked(entry):
    """A real scan with hand-marked corners: judge the photos against them."""
    from real_truth import compare_with_marks
    scan = read_image(ROOT / "samples" / "real" / entry["file"])
    dpi = scan.dpi if cli.recorded_dpi_is_usable(scan.pixels, scan.dpi) else None
    result = detect_photos(scan.pixels, dpi)
    return compare_with_marks(result, entry, scan.pixels.shape)


def real(workers: int) -> int:
    """Check the real scans. Returns the number of silent failures against
    hand-marked corners."""
    from real_truth import marked_corners
    folder = ROOT / "samples" / "real"
    listed = json.loads((folder / "sources.json").read_text())["files"] if (
        folder / "sources.json").is_file() else []
    listed = [entry for entry in listed if (folder / entry["file"]).is_file()]
    silent = 0
    marked = [entry for entry in listed if marked_corners(entry) is not None]
    scans = [entry for entry in listed if entry["file"].startswith("packed_")]
    with Pool(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        print()
        if not marked:
            print("real: no scan in samples/real/sources.json has hand-marked corners yet,"
                  " so no box is compared with a print")
        for entry, verdict in zip(marked, pool.map(run_marked, marked, chunksize=1)):
            dpi = entry.get("corners_dpi") or entry.get("recorded_dpi")
            state = "right" if verdict.kind == "right" else (
                f"{verdict.kind}, {'flagged' if verdict.flagged else 'SILENT'}")
            silent += verdict.silent
            print(f"  {entry['file']}: {state}; paper lost {verdict.lost_px * MM / dpi:.1f} mm,"
                  f" extra crop {verdict.extra_px * MM / dpi:.1f} mm (hand-marked corners)")
        if not scans:
            print("real: no packed_* scan in samples/real/, skipped")
            return silent
        jobs = [(entry["file"], name, None if dpi is None else dpi * factor)
                for entry in scans for name, (_, factor) in CHANGES.items()
                for dpi in (None, 300.0)]
        found = dict(zip([(file, name, dpi is None) for file, name, dpi in jobs],
                         pool.map(run_real, jobs, chunksize=1)))
    wrong = total = 0
    orientation_errors = []
    for entry in scans:
        for name in CHANGES:
            for unknown in (True, False):
                photos, shape = found[(entry["file"], name, unknown)]
                if name in QUARTER_TURNS or name == "mirrored":
                    original, original_shape = found[(entry["file"], "as it is", unknown)]
                    expected = oriented_boxes(original, original_shape, name)
                    orientation_errors.append(layout_error(photos, expected, shape) * MM / 300)
                total += 1
                if len(photos) != entry["prints"]:
                    wrong += 1
                    print(f"  {entry['file']}, {name}, resolution"
                          f" {'unknown' if unknown else 'known'}: {len(photos)} photos,"
                          f" not {entry['prints']}")
    print(f"real: {total - wrong} of {total} changed copies give the right number of photos")
    within = sum(error <= 1.0 for error in orientation_errors)
    print(f"{within} of {len(orientation_errors)} rotated or mirrored copies repeat all"
          f" original boxes within 1 mm (largest difference {max(orientation_errors):.1f} mm)")
    return silent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check prints that lie close together.",
                                     epilog="See the text at the top of this file.")
    parser.add_argument("parts", nargs="*", choices=["fake", "real", []],
                        help="fake, real or both (default both)")
    parser.add_argument("--full", action="store_true", help="the large run of the fake part")
    parser.add_argument("--set", action="append", dest="sets", metavar="NAME",
                        help="run only this set of the fake part; may be repeated")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="number of worker processes (default %(default)s)")
    parser.add_argument("--max-silent", type=int, default=None, metavar="N",
                        help="exit with code 1 when more than N light-lid scans are wrong"
                             " and not flagged")
    parser.add_argument("--list-silent", action="store_true", help="print every silent failure")
    args = parser.parse_args(argv)
    parts = args.parts or ["fake", "real"]
    workers = max(1, args.workers)
    silent = 0
    if "fake" in parts:
        silent += fake(args.full, args.sets, workers, args.list_silent)
    if "real" in parts:
        silent += real(workers)
    if args.max_silent is not None and silent > args.max_silent:
        print(f"\nFAILED: {silent} silent failures, more than the {args.max_silent} allowed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
