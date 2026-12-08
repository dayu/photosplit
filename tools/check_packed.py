"""Check how well photosplit parts prints that lie close together.

Run it as:  uv run python tools/check_packed.py [fake] [real] [options]

This is a check of the gap search in src/photosplit/detect.py (see "Gaps
between prints that lie close together" in DESIGN.md) on many scans that
no test covers one by one. It prints tables and changes no file.

fake: the synthetic benchmark excludes scans rendered at 200 dpi or below,
    including when the resolution is hidden from the detector. The quick
    run has 168 scans. With the sample photos installed, --full has 10,524.
    The layout families below describe the generators. Only rows above the
    cutoff contribute to a benchmark run.

    classic     eleven layouts, nominal gaps of 0 to 4 mm, tilts up to 2.5
                degrees, prints with lid around them or running off the
                scan, resolution known and unknown, at 150 dpi. Tilted
                layouts add room for the rotation, so a nominal zero gap
                means contact only in untilted layouts.
    dpi         300 and 600 dots per inch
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
    cut         prints in two columns (or, turned, two rows) parted by one
                straight cut, as on samples/real/packed_touch_a.jpg and
                packed_touch_b.jpg. The prints of the two columns have
                different sizes, so the rows do not line up. Along part of
                the cut the prints touch with no lid between (one print at
                either end or in the middle, all but one print, the whole
                cut, or only one corner of a print turned by 0.6 degrees);
                elsewhere the lid shows. Each table changes one thing: the
                lid where they do not touch, a seam line where they touch,
                tilt, dpi, white border, picture (also pale pictures),
                margin, rounded corners, resolution known or not. Every
                print must be one photo.
    cutline     one 5x7 print whose picture holds a straight line (collage
                divider, frame side, dark line, seam-like line, or two
                pictures that meet) that runs on from the gap between two
                prints beside it, or from the edge of one print beside it.
                The prints beside it touch it, or not, or only above the
                line. The large print must stay one photo, and the others
                must be one photo each.
    cutother    touching prints with no straight cut through the whole
                block: bricks (one print below two, touching both), a small
                print touching the side of a 5x7, and a pinwheel with all
                four or two sides touching. Every print must be one photo.

                The cut sets are not in the quick run of all sets. Name
                them with --set (cut, cutline, cutother); --full runs them
                too, with turned layouts, 300 dpi for cutline and a second
                seed.

    The sets below were built while the first fixes for prints that touch
    along part of a cut were reviewed. Each found a fault in one of those
    fixes or guards against one. They are not in the quick run either:
    name them with --set ("more" names all of them), or use --full.

    nocontact   one print with a strong straight line in its picture (a
                photo of samples/photos such as window.jpg, or a drawn
                line) between two pairs of prints whose gap lies on that
                line. Nothing touches. The print must stay one photo.
    layouts     blocks of prints that touch along part of their sides (a T,
                bricks, a bridge, a tall print between columns, three
                columns of eight), with a line in a picture where the gap
                of other prints runs on into it; also the "nocontact"
                print with the prints beside it touching.
    blocks      blocks of 3 to 8 prints with partial contact: T layouts,
                bricks, bridges, staggered columns, an L around a 5x7, two
                offset rows of wallets, and random columns.
    under       the "cut" layouts with a fifth print below the whole block,
                touching it or not, straight or turned.
    cutline10   the cutline cases with 10 mm of lid around the prints.
    graycut     cutline cases whose line is a light gray divider or frame,
                22 or 30 levels darker than the lid.
    sandwich    a 5x7 print between two pairs of prints whose gaps lie on
                a line in its picture, also faint lines only 15 to 60
                levels lighter than the picture.
    shaded      one large print with a divider, collage or frame line that
                has the lid color along part of its length and is 24 or 32
                levels darker than the lid on the rest.
    collage     one 5x7 real photo, plain, a collage of 2 or 4 photos, a
                mat, or a broken pale stripe, alone or beside other prints.
    lineprint   one real photo with straight lines, collage dividers, pale
                blocks in steps or an L, or a frame; alone, with prints
                touching it, or running off the scan.
    patches     one print with blocks of lid color or paper white that
                touch its sides (Z, T, H shapes, one corner).
    horizon     one print with an overcast sky close to the lid color above
                a straight horizon, and a tower up to its top side.
    warm        the classic layouts with black-and-white prints on a warm
                or cream lid.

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
    copy must give as many photos as the scan itself, with the resolution
    unknown and known (corners_dpi of the entry, else 300). For quarter
    turns and mirrors, also compare the visible boxes with the transformed
    boxes from the original scan at the same DPI setting. A copy with too
    few photos counts as joined, one with too many as lost or cut.
    Last, packed_touch_a.jpg and packed_touch_b.jpg are changed 28 ways
    each (turned by quarter turns, flipped, turned 90 and mirrored, turned
    by a few degrees with and without a margin of lid, rescaled to 150 and
    200 dpi, compressed, each print painted out in turn, cropped to
    remove rows or columns of prints), with the resolution known and
    unknown, and judged against their hand-marked corners moved the same
    way, to 1.5 mm. For rotated and padded copies, only paper visible
    on the original glass moves with the image. samples/real/ is not in git,
    so this part is skipped when no such file is there.

Options:
    --full           the large run of the fake part
    --fake-dpi N     only synthetic cases captured at this resolution
    --set NAME       run only this set (may be given several times)
    --workers N      number of worker processes (default: one per CPU
                     core)
    --max-silent N   exit with code 1 when more than N white-lid or
                     gray-lid scans are wrong and not flagged
    --list-silent    print every silent failure
    --shard I/N      run only the cases whose place in a fixed order (the
                     order of their keys), modulo N, is I. I may be a list
                     of numbers and ranges, such as 0-49 or 3,7. Each part
                     counts its own cases. The tables then count only those
                     cases. Used to spread one run over several machines.
    --json PATH      write one record per case to PATH, one JSON object per
                     line: part, sets, key, kind (right, lost, join or
                     large), flagged, doubtful, auto_accepted, found, placed,
                     lost_mm, extra_mm, seconds, and error when the program crashed.
                     auto_accepted follows the default CLI detection status:
                     true if detection completed with no scan or photo doubt,
                     including border doubts in that check. File export is not tested.
                     Records of the real part also hold file, change and
                     known, and the boxes found on the quarter-turned and
                     mirrored copies.

    --set quick names every set of the quick run, --set more every set
    above that was built during the reviews.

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

from judge import judge, visible_polygon  # noqa: E402
from synth import (CLIPPED_LID_LEVEL, LIGHT_LID_LEVEL, PAPER_WHITE, SEAM_TINT,  # noqa: E402
                   SEAM_WIDTH_MM, PhotoSpec, add_seam_line, closest_distance_inches, fit_picture,
                   lid_color, make_picture, make_scan, real_shadow, visible_box_error)

from photosplit import cli  # noqa: E402
from photosplit.detect import detect_photos  # noqa: E402
from photosplit.imagefile import read_image  # noqa: E402
from photosplit.model import PhotoBox  # noqa: E402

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


# Blocks of prints given as rectangles: two columns parted by one straight
# cut ("cut"), one large print with a line in its picture beside other
# prints ("cutline"), and touching prints with no straight cut through the
# whole block ("cutother"). Each rectangle is (x, y, width, height, angle)
# in inches, x and y of its middle, before the block is turned.

# name -> (prints of the first column, prints of the second column), each
# as (width, height) in inches as it lies. The rows of the two columns do
# not line up, as on samples/real/packed_touch_a.jpg and packed_touch_b.jpg.
CUT_LAYOUTS = {"3 sideways | 2 upright": ([(5.0, 3.5)] * 3, [(3.5, 5.0)] * 2),
               "2 upright | 3 sideways": ([(3.5, 5.0)] * 2, [(5.0, 3.5)] * 3),
               "two 4x6 | 3.5x5 and 3.5x3.5": ([(6.0, 4.0)] * 2, [(3.5, 5.0), (3.5, 3.5)])}
# Which prints of the column with more prints (the first on a tie) touch
# the cut; the other column lies flat against it. Elsewhere the lid shows
# along the cut. "one corner (wedge)": the last print of that column is
# turned by WEDGE_DEGREES about its corner on the cut, so the prints touch
# only there and the lid opens to a wedge.
CUT_CONTACTS = ("none", "first print", "middle print", "last print", "all but the last",
                "whole cut", "one corner (wedge)")
WEDGE_DEGREES = 0.6
# What a large print holds in its picture where the cut would run, for
# "cutline": the line is as long as the print is wide unless named.
CUT_LINES = ("collage divider, lid color 1.5 mm", "collage divider, paper white 1 mm",
             "frame, pale 1.5 mm, 8 mm in from the sides", "dark line 0.5 mm",
             "seam-like line", "two pictures meet, no line")
CUTLINE_AT = 0.5    # where the line lies, as a share of the large print's height
# More lines for "sandwich": name -> (levels lighter than the mean of the
# picture, or a fixed color; width in mm).
PALE_LINES = {"pale line +60 levels, 1 mm": (60.0, 1.0),
              "gray 205 line, 1 mm": ((205, 205, 205), 1.0),
              "paper white line 0.5 mm": (PAPER_WHITE, 0.5),
              "pale line +15 levels, 1 mm": (15.0, 1.0),
              "pale line +30 levels, 1 mm": (30.0, 1.0),
              "pale line +30 levels, 0.5 mm": (30.0, 0.5),
              "pale line +30 levels, 2 mm": (30.0, 2.0)}
CUT_DEFAULTS = {"gap": 1.0, "rowgap": 0.5, "seam": 0.0, "tilt": 0.0, "margin": 0,
                "transpose": False, "radius": 0.0}


def cut_rects(case: dict) -> list[tuple]:
    """The prints of a "cut" case, see CUT_LAYOUTS and CUT_CONTACTS."""
    first, second = CUT_LAYOUTS[case["layout"]]
    columns = (first, second)
    gap, row = case["gap"] / MM, case["rowgap"] / MM
    stepped = 0 if len(first) >= len(second) else 1
    n = len(columns[stepped])
    touching = {"none": [], "first print": [0], "middle print": [n // 2],
                "last print": [n - 1], "all but the last": list(range(n - 1)),
                "whole cut": list(range(n)), "one corner (wedge)": [n - 1]}[case["contact"]]
    cut = max(w for w, _ in first)
    rects = []
    for side, prints in enumerate(columns):
        y = 0.0
        for i, (w, h) in enumerate(prints):
            g = 0.0 if side != stepped or i in touching else gap
            x = cut - g - w if side == 0 else cut + g
            if side == stepped and case["contact"] == "one corner (wedge)" and i == n - 1:
                # Turned about its top corner on the cut; its other top
                # corner rises by w * sin(turn), so the row gap above grows.
                a = math.radians(WEDGE_DEGREES if side == 0 else -WEDGE_DEGREES)
                y += w * abs(math.sin(a))
                pivot = (cut, y)
                dx, dy = x + w / 2 - pivot[0], h / 2
                rects.append((pivot[0] + dx * math.cos(a) - dy * math.sin(a),
                              pivot[1] + dx * math.sin(a) + dy * math.cos(a), w, h,
                              math.degrees(a)))
            else:
                rects.append((x + w / 2, y + h / 2, w, h, 0.0))
            y += h + row
    if case.get("under", "none") != "none":
        # One more print below the whole block, at most 7 inches wide, so
        # the cut ends on its top side: touching it, or with lid between
        # ("undergap" mm). "underangle" turns it about its middle (its
        # nearest corner stays at that distance), "undershift" moves it
        # to the right, in inches.
        bottom = max(y + h / 2 for x, y, w, h, a in rects)
        left = min(x - w / 2 for x, y, w, h, a in rects)
        right = max(x + w / 2 for x, y, w, h, a in rects)
        g = 0.0 if case["under"] == "touch" else case["undergap"] / MM
        w, h = min(7.0, right - left), 5.0
        angle = case.get("underangle", 0.0)
        rects.append((left + w / 2 + case.get("undershift", 0.0),
                      bottom + g + h / 2 + w / 2 * abs(math.sin(math.radians(angle))), w, h,
                      angle))
    return rects


def cutline_rects(case: dict) -> list[tuple]:
    """A 5 x 7 print and, beside it, prints whose gap or edge lies on the
    line in its picture (CUT_LINES), at CUTLINE_AT of its height."""
    big_w, big_h = 5.0, 7.0
    line = CUTLINE_AT * big_h
    rects = [(big_w / 2, big_h / 2, big_w, big_h, 0.0)]
    gaps = {"lid between": (case["gap"], case["gap"]), "touching": (0.0, 0.0),
            "touching above the line only": (0.0, case["gap"])}[case["contact"]]
    side = 3.5
    row = case["rowgap"] / MM
    if case["beside"] == "two prints on both sides, their gaps on the line":
        # The 5 x 7 lies between two pairs of prints; on each side the
        # upper print lies gaps[0] from it and the lower one gaps[1].
        left = side + gaps[0] / MM
        rects = [(left + big_w / 2, big_h / 2, big_w, big_h, 0.0)]
        for x in (left - side / 2, left + big_w + side / 2):
            outward = 1 if x > left else -1
            for g, dy in ((gaps[0], -1), (gaps[1], 1)):
                rects.append((x + outward * g / MM, line + dy * (row / 2 + side / 2), side, side,
                              0.0))
        return rects
    if case["beside"] == "two prints, their gap on the line":
        x = big_w + gaps[0] / MM
        rects.append((x + side / 2, line - row / 2 - side / 2, side, side, 0.0))
        x = big_w + gaps[1] / MM
        rects.append((x + side / 2, line + row / 2 + side / 2, side, side, 0.0))
    else:   # "one print, its top edge on the line"
        x = big_w + gaps[1] / MM
        rects.append((x + side / 2, line + side / 2, side, side, 0.0))
    return rects


def cutother_rects(case: dict) -> list[tuple]:
    """Touching prints with no straight cut through the whole block."""
    g = case["gap"] / MM
    layout = case["layout"]
    if layout == "bricks":
        # Two prints in a row, one below touching both, shifted by half.
        return [(2.5, 1.75, 5.0, 3.5, 0.0), (7.5 + g, 1.75, 5.0, 3.5, 0.0),
                (5.0 + g / 2, 5.25, 5.0, 3.5, 0.0)]
    if layout == "small print touching the side of a 5x7":
        return [(2.5, 3.5, 5.0, 7.0, 0.0), (6.75, 2.25, 3.5, 3.5, 0.0),
                (6.75 + g, 5.75 + g, 3.5, 3.5, 0.0)]
    if layout == "pinwheel, all four touch":
        return [(2.5, 1.75, 5.0, 3.5, 0.0), (6.75, 2.5, 3.5, 5.0, 0.0),
                (6.0, 6.75, 5.0, 3.5, 0.0), (1.75, 6.0, 3.5, 5.0, 0.0)]
    if layout == "pinwheel, two sides touch":
        # The lower two move down by the gap: they still touch each other.
        return [(2.5, 1.75, 5.0, 3.5, 0.0), (6.75, 2.5, 3.5, 5.0, 0.0),
                (6.0, 6.75 + g, 5.0, 3.5, 0.0), (1.75, 6.0 + g, 3.5, 5.0, 0.0)]
    return block_rects(case)


def _rect(x: float, y: float, w: float, h: float) -> tuple:
    """A print given by its top-left corner, as a rectangle of a block."""
    return (x + w / 2, y + h / 2, w, h, 0.0)


# Blocks of 3 to 8 prints that touch along part of their sides, for the set
# "blocks". Where they do not touch, case["gap"] mm of lid shows.
BLOCK_LAYOUTS = ("T three meet", "T three, lid under B", "four, two seams meet at T",
                 "bricks 3+2+3", "bridge under two with lid", "bridge under two touching",
                 "staggered columns 6", "L around 5x7", "8 wallets two rows offset",
                 "T3: wide top, two touching below", "bridge: top across two with lid between",
                 "T4: staggered seams", "bricks 3 rows (5 prints)", "bricks 3 rows (6 prints)",
                 "5x7 hugged by three 3.5x3.5")


def block_rects(case: dict) -> list[tuple]:
    """The prints of a "blocks" layout, see BLOCK_LAYOUTS, or of a block of
    random columns ("random columns 2" or 3, case["rseed"]). Where a row
    has a gap, the prints after it move along with it, so that no two
    prints overlap."""
    g = case["gap"] / MM
    layout = case["layout"]
    if layout == "T three meet":
        # Two prints in a column, touching; a third beside both, touching.
        return [_rect(0, 0, 5, 3.5), _rect(0, 3.5, 5, 3.5), _rect(5, 0, 3.5, 5)]
    if layout == "T three, lid under B":
        return [_rect(0, 0, 5, 3.5), _rect(0, 3.5, 5, 3.5), _rect(5 + g, 0, 3.5, 5)]
    if layout == "four, two seams meet at T":
        return [_rect(0, 0, 5, 3.5), _rect(0, 3.5, 5, 3.5), _rect(5, 0, 3.5, 5),
                _rect(5 + g, 5, 3.5, 3.5)]
    if layout == "bricks 3+2+3":
        return ([_rect(i * 4, 0, 4, 3) for i in range(3)]
                + [_rect(2 + i * 4 + (g if i else 0), 3, 4, 3) for i in range(2)]
                + [_rect(i * 4 + (g if i else 0), 6 + g, 4, 3) for i in range(3)])
    if layout == "bridge under two with lid":
        return [_rect(0, 0, 3.5, 5), _rect(3.5 + 3 / MM, 0, 3.5, 5), _rect(0.5, 5, 6, 4)]
    if layout == "bridge under two touching":
        return [_rect(0, 0, 3.5, 5), _rect(3.5, 0, 3.5, 5), _rect(0.5, 5, 6, 4)]
    if layout == "staggered columns 6":
        out = []
        for c, (w, h, dy) in enumerate([(3.5, 3.5, 0), (2.5, 3.5, 1.0), (3.5, 3.5, 2.0)]):
            x = [0, 3.5, 6.0][c] + (g if c == 2 else 0)
            out += [_rect(x, dy, w, h), _rect(x, dy + h + (g if c == 1 else 0), w, h)]
        return out
    if layout == "L around 5x7":
        return [_rect(0, 0, 5, 7), _rect(5, 0, 3.5, 3.5), _rect(5 + g, 3.5, 3.5, 3.5),
                _rect(0, 7, 3.5, 3.5), _rect(3.5 + g, 7, 3.5, 3.5)]
    if layout == "8 wallets two rows offset":
        return ([_rect(i * 2.5, 0, 2.5, 3.5) for i in range(4)]
                + [_rect(1.25 + i * 2.5 + (g if i else 0), 3.5, 2.5, 3.5) for i in range(4)])
    if layout == "T3: wide top, two touching below":
        return [(3.0, 2.0, 6.0, 4.0, 0.0), (1.75, 6.5, 3.5, 5.0, 0.0), (5.25, 5.75, 3.5, 3.5, 0.0)]
    if layout == "bridge: top across two with lid between":
        return [(3.0, 2.0, 6.0, 4.0, 0.0), (1.75, 6.5, 3.5, 5.0, 0.0),
                (5.25 + g + 0.12, 5.75, 3.5, 3.5, 0.0)]
    if layout == "T4: staggered seams":
        return [(2.5, 1.75, 5.0, 3.5, 0.0), (5.0 + g + 1.75, 1.75, 3.5, 3.5, 0.0),
                (1.75, 6.0, 3.5, 5.0, 0.0), (3.5 + g + 2.5, 5.25, 5.0, 3.5, 0.0)]
    if layout == "bricks 3 rows (5 prints)":
        return [(2.5, 1.75, 5.0, 3.5, 0.0), (7.5 + g, 1.75, 5.0, 3.5, 0.0),
                (5.0 + g / 2, 5.25, 5.0, 3.5, 0.0),
                (2.5, 8.75, 5.0, 3.5, 0.0), (7.5 + g, 8.75, 5.0, 3.5, 0.0)]
    if layout == "bricks 3 rows (6 prints)":
        return [(2.0, 1.25, 4.0, 2.5, 0.0), (6.0 + g, 1.25, 4.0, 2.5, 0.0),
                (4.0 + g / 2, 3.75, 4.0, 2.5, 0.0), (8.0 + 1.5 * g, 3.75, 4.0, 2.5, 0.0),
                (2.0, 6.25, 4.0, 2.5, 0.0), (6.0 + g, 6.25, 4.0, 2.5, 0.0)]
    if layout == "5x7 hugged by three 3.5x3.5":
        return [(2.5, 3.5, 5.0, 7.0, 0.0), (6.75, 1.75, 3.5, 3.5, 0.0),
                (6.75, 5.25 + g, 3.5, 3.5, 0.0), (1.75 + 0.6, 8.75 + g, 3.5, 3.5, 0.0)]
    if layout.startswith("random columns"):
        return random_columns(case["seed"] * 31 + case["rseed"], int(layout.split()[-1]))
    raise ValueError(layout)


def random_columns(seed: int, columns: int) -> list[tuple]:
    """Columns of 1 to 3 prints of random sizes; within a column and between
    the columns the prints touch or lie 0.5 to 1.5 mm apart. The first
    column lines up on its right side, the others on their left side (each
    print then moves right by its own gap)."""
    rng = np.random.default_rng([seed, 99])
    sizes = [(3.5, 5.0), (5.0, 3.5), (4.0, 6.0), (6.0, 4.0), (3.5, 3.5), (3.0, 4.0), (4.0, 3.0)]
    gaps = [0.0, 0.0, 0.5 / MM, 1.0 / MM, 1.5 / MM]
    rects = []
    x0 = 0.0
    for c in range(columns):
        y = 0.0
        column = []
        while True:
            w, h = sizes[int(rng.integers(len(sizes)))]
            if y + h > 10.5 and column:
                break
            column.append((w, h, y))
            y += h + gaps[int(rng.integers(len(gaps)))]
            if len(column) >= 3:
                break
        widest = max(w for w, _, _ in column)
        cut = x0 + (widest if c == 0 else 0.0)
        for w, h, top in column:
            if c == 0:
                rects.append((cut - w / 2, top + h / 2, w, h, 0.0))
            else:
                g = gaps[int(rng.integers(len(gaps)))]
                rects.append((x0 + g + w / 2, top + h / 2, w, h, 0.0))
        # The next column starts at the right side of this one, including
        # the gaps its prints were moved by, so no two prints overlap.
        x0 = max(x + w / 2 for x, _, w, _, _ in rects)
    return rects


def touching_sides(rects: list[tuple]) -> list[tuple]:
    """The stretches where two untilted prints lie edge to edge: a list of
    (start, end) in block inches."""
    seams = []
    boxes = [(x - w / 2, y - h / 2, x + w / 2, y + h / 2) for x, y, w, h, a in rects if a == 0]
    for a, b in product(boxes, boxes):
        if abs(a[2] - b[0]) < 1e-6:
            low, high = max(a[1], b[1]), min(a[3], b[3])
            if high > low:
                seams.append(((a[2], low), (a[2], high)))
        if abs(a[3] - b[1]) < 1e-6:
            low, high = max(a[0], b[0]), min(a[2], b[2])
            if high > low:
                seams.append(((low, a[3]), (high, a[3])))
    return seams


def line_picture(case: dict, size, dpi: float, lid) -> np.ndarray:
    """The picture of the large print of a "cutline" case, with its line.
    size is (width, height) in inches before the layout is transposed."""
    w, h = int(round(size[0] * dpi)), int(round(size[1] * dpi))
    seed, what = case["seed"], case["line"]
    if case["pictures"] == "photos from samples/photos":
        picture = fit_picture(photo_file(case_salt(case), 0), w, h).copy()
    else:
        picture = make_picture(w, h, "scene", seed * 1000)
    at, px = CUTLINE_AT * h, dpi / MM
    if what == "two pictures meet, no line":
        other = make_picture(w, h, "dark", seed * 1000 + 1)
        picture[int(round(at)):] = other[int(round(at)):]
        return picture
    if what == "seam-like line":
        color = np.minimum(np.array(lid, np.float32), 255) * np.array(SEAM_TINT, np.float32)
        return _line_in_picture(picture, "top", at, max(1.0, SEAM_WIDTH_MM * px), color)
    if what == "dark line 0.5 mm":
        return _line_in_picture(picture, "top", at, max(1.0, 0.5 * px), (30, 30, 34))
    if what.startswith("collage divider"):
        color = np.array(lid if "lid color" in what else PAPER_WHITE, np.float32)
        width = 1.5 if "1.5 mm" in what else 1.0
        return _line_in_picture(picture, "top", at, max(1.0, width * px), color)
    if what in PALE_LINES:
        # A line only a little lighter than the picture, or a fixed gray.
        lighter, width = PALE_LINES[what]
        color = (np.array(lighter, np.float32) if isinstance(lighter, tuple)
                 else np.clip(picture.reshape(-1, 3).mean(axis=0) + lighter, 0, 255))
        return _line_in_picture(picture, "top", at, max(1.0, width * px), color)
    if what.startswith("gray"):
        # A light gray line or frame, case["delta"] levels darker than the
        # lid, case["lw"] mm wide: lid in shade, as far as the color goes.
        color = np.array(lid, np.float32) - case["delta"]
        width = case["lw"]
        if what == "gray divider":
            return _line_in_picture(picture, "top", at, max(1.0, width * px), color)
        if what == "gray divider, half width":
            # From the side next to the other prints to the middle.
            out = _line_in_picture(picture, "top", at, max(1.0, width * px), color)
            out[:, :w // 2] = picture[:, :w // 2]
            return out
        if what == "gray frame":
            wd, inset = max(1, int(round(width * px))), int(round(8.0 * px))
            top = int(round(at - wd / 2))
            mask = np.zeros((h, w), np.uint8)
            mask[top:h - inset, inset:w - inset] = 1
            mask[top + wd:h - inset - wd, inset + wd:w - inset - wd] = 0
            on = mask[:, :, None].astype(np.float32)
            return np.clip(picture * (1 - on) + color * on + 0.5, 0, 255).astype(np.uint8)
    if what.startswith("frame"):
        # A pale frame whose top side lies on the line and whose other
        # sides are 8 mm in from the sides of the print.
        width, inset = max(1, int(round(1.5 * px))), int(round(8.0 * px))
        top = int(round(at - width / 2))
        mask = np.zeros((h, w), np.uint8)
        mask[top:h - inset, inset:w - inset] = 1
        mask[top + width:h - inset - width, inset + width:w - inset - width] = 0
        on = mask[:, :, None].astype(np.float32)
        return np.clip(picture * (1 - on) + np.array(PAPER_WHITE, np.float32) * on + 0.5,
                       0, 255).astype(np.uint8)
    raise ValueError(what)


def block_specs(case: dict, lid):
    """Place the prints of a block case. Returns (specs, canvas in inches,
    seams as (start, end) in scan inches)."""
    case = {**CUT_DEFAULTS, **case}
    dpi, seed, kind = case["dpi"], case["seed"], case["kind"]
    rects = {"cut": cut_rects, "cutline": cutline_rects, "cutother": cutother_rects}[kind](case)
    seams = touching_sides(rects)
    if case["transpose"]:
        rects = [(y, x, h, w, -a) for x, y, w, h, a in rects]
        seams = [(start[::-1], end[::-1]) for start, end in seams]
    pictures = []
    for i, (_, _, w, h, _) in enumerate(rects):
        if kind == "cutline" and i == 0:
            if case["transpose"]:
                pictures.append(np.ascontiguousarray(
                    line_picture(case, (h, w), dpi, lid).transpose(1, 0, 2)))
            else:
                pictures.append(line_picture(case, (w, h), dpi, lid))
        elif case["pictures"] == "pale pictures":
            # Low contrast and close to the paper, as the two pale prints
            # beside the cut on samples/real/packed_touch_b.jpg.
            base = make_picture(int(round(w * dpi)), int(round(h * dpi)), "scene",
                                seed * 1000 + i).astype(np.float32)
            pale = np.array((228, 220, 210), np.float32)
            pictures.append(np.clip(pale + (base - pale) * 0.3 + 0.5, 0, 255).astype(np.uint8))
        elif case["pictures"] == "every print has a pale sky":
            pictures.append("sky")
        elif case["pictures"] == "photos from samples/photos":
            pictures.append(photo_file(case_salt(case), i))
        elif case["pictures"] == "drawn":
            pictures.append(["scene", "dark", None][(i + seed) % 3])
        else:
            raise ValueError(case["pictures"])
    # Turn the whole block about its middle, then move it onto the canvas.
    corners = np.concatenate([PhotoBox((x, y), w, h, a).corners() for x, y, w, h, a in rects])
    middle = (corners.min(axis=0) + corners.max(axis=0)) / 2
    t = math.radians(case["tilt"])
    c, s = math.cos(t), math.sin(t)

    def turn_point(p):
        dx, dy = p[0] - middle[0], p[1] - middle[1]
        return np.array([middle[0] + dx * c - dy * s, middle[1] + dx * s + dy * c])
    rects = [(*turn_point((x, y)), w, h, a + case["tilt"]) for x, y, w, h, a in rects]
    corners = np.concatenate([PhotoBox((x, y), w, h, a).corners() for x, y, w, h, a in rects])
    low, high = corners.min(axis=0), corners.max(axis=0)
    if case["margin"] > 0:
        pad = case["margin"] / MM
        shift, canvas = pad - low, tuple(high - low + 2 * pad)
    else:
        # As build(): the prints run off the left, top and right sides,
        # and a strip of lid shows below them.
        shift = -0.03 - low
        canvas = (high[0] - low[0] - 0.06, high[1] - low[1] + 0.05)
    specs = []
    for (x, y, w, h, a), picture in zip(rects, pictures):
        spec = PhotoSpec((float(x + shift[0]), float(y + shift[1])), (w, h), float(a),
                         picture=picture, corner_radius_mm=case["radius"])
        specs.append(spec)
    seams = [(turn_point(start) + shift, turn_point(end) + shift) for start, end in seams]
    return specs, (float(canvas[0]), float(canvas[1])), seams


def _corners(spec: PhotoSpec) -> np.ndarray:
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
    if what.startswith("shaded"):
        return shaded_line_picture(case, picture, lid)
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


SHADED_LINES = ("shaded divider along", "shaded divider across", "shaded collage 2x2",
                "shaded frame")


def shaded_line_picture(case: dict, picture: np.ndarray, lid) -> np.ndarray:
    """A straight line in a single print's picture (SHADED_LINES) that has
    the lid color along case["share"] of its length and is case["delta"]
    levels darker than the lid on the rest, case["lw"] mm wide. The lid
    part lets the gap search start a gap line that stops inside the print;
    the darker part looks like lid in shade."""
    what, dpi, share = case["what"], case["dpi"], case["share"]
    h, w = picture.shape[:2]
    px = dpi / MM
    lid_part = np.array(lid, np.float32)
    gray = lid_part - case["delta"]
    wd = max(1, int(round(case["lw"] * px)))
    paint = np.zeros((h, w), np.uint8)   # 1 = lid color, 2 = gray
    if what == "shaded divider along":    # along the long middle, the lid part first
        if w >= h:
            y, cut = h // 2 - wd // 2, int(w * share)
            paint[y:y + wd, :cut], paint[y:y + wd, cut:] = 1, 2
        else:
            x, cut = w // 2 - wd // 2, int(h * share)
            paint[:cut, x:x + wd], paint[cut:, x:x + wd] = 1, 2
    elif what == "shaded divider across":  # across the middle, the short way
        if w >= h:
            x, cut = w // 2 - wd // 2, int(h * share)
            paint[:cut, x:x + wd], paint[cut:, x:x + wd] = 1, 2
        else:
            y, cut = h // 2 - wd // 2, int(w * share)
            paint[y:y + wd, :cut], paint[y:y + wd, cut:] = 1, 2
    elif what == "shaded collage 2x2":
        y, x = h // 2 - wd // 2, w // 2 - wd // 2
        paint[y:y + wd, :], paint[:, x:x + wd] = 2, 2
        paint[y:y + wd, :int(w * share)] = 1
    elif what == "shaded frame":
        inset = int(round(8 * px))
        paint[inset:h - inset, inset:w - inset] = 2
        paint[inset + wd:h - inset - wd, inset + wd:w - inset - wd] = 0
        paint[inset:inset + wd, inset:int(w * share)] = 1
    else:
        raise ValueError(what)
    noise = np.random.default_rng([case["seed"], 23]).standard_normal((h, w, 1)).astype(np.float32)
    out = picture.astype(np.float32)
    for k, color in ((1, lid_part), (2, gray)):
        out = np.where((paint == k)[:, :, None], color[None, None, :] + noise, out)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Scans of the sets added after the first cut fixes were reviewed (see
# more_sets): each builder returns (pixels, true boxes) for a case.
# ---------------------------------------------------------------------------

# Photos from samples/photos with a strong straight line (a horizon, a roof
# line, a shelf, a wall): the kind of line a cut could follow.
LINE_PHOTOS = ["varied/lines_white_church.jpg", "varied/lines_window_books.jpg", "bridge.jpg",
               "station.jpg", "street.jpg", "harbor.jpg", "rooftop.jpg", "kitchen.jpg",
               "window.jpg", "bw_picsum/staircase.jpg", "bw_picsum/chapel.jpg",
               "bw_picsum/courtyard.jpg", "bw_historic/evans_general_store.jpg",
               "bw_historic/lange_country_store.jpg", "bw_historic/evans_johnstown_housing.jpg",
               "varied/pano_tasman_lake.jpg", "coast.jpg", "village.jpg", "market.jpg",
               "bw_picsum/boatyard.jpg"]
# Photos with straight lines, white walls, a bright sky or a white border,
# for the single prints of "lineprint".
SINGLE_PHOTOS = ["varied/lines_brick_facade.jpg", "varied/lines_white_church.jpg",
                 "varied/lines_window_books.jpg", "hard/modern_facade.jpg",
                 "hard/greek_white_house.jpg", "varied/whiteborder_willowvale_picnic.jpg",
                 "varied/highkey_white_portrait.jpg", "varied/highkey_cat_studio.jpg",
                 "varied/highkey_hepburn.jpg", "varied/darkborder_powell_boat.jpg",
                 "hard/overexposed_sky_train.jpg", "hard/hedge_white_sky.jpg",
                 "hard/snow_summit.jpg", "hard/skier_slope.jpg", "station.jpg", "window.jpg",
                 "bridge.jpg", "rooftop.jpg", "color2/library.jpg", "color2/railway.jpg",
                 "bw_picsum/staircase.jpg", "bw_picsum/fencepost.jpg", "bw_picsum/chapel.jpg",
                 "bw_historic/evans_general_store.jpg"]


def named_photo(name: str) -> np.ndarray:
    """A photo of samples/photos by its name there, at most 2200 pixels long."""
    return _load_photo(ROOT / "samples" / "photos" / name)


def _load_photo(path: Path) -> np.ndarray:
    from PIL import Image
    if path not in _pictures:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((2200, 2200))
            _pictures[path] = np.asarray(image).copy()
    return _pictures[path]


def strongest_line(picture: np.ndarray, low: int, high: int) -> int:
    """The row between low and high (pixels) with the strongest straight
    edge across the whole picture."""
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    strength = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    return low + int(np.argmax(strength[low:high]))


# Lines drawn into a picture where the gap of the prints beside it runs on.
LINED = ("none", "white divider 1 mm", "dark line 0.5 mm", "two pictures meet",
         "lid-color divider 1 mm")


def draw_line(picture: np.ndarray, orient: str, at_px: float, kind: str, dpi: float, lid,
              seed: int) -> np.ndarray:
    """Draw a line of a kind of LINED across a picture: a row ("h") or a
    column ("v") at at_px pixels from its top or left side."""
    h, w = picture.shape[:2]
    out = picture.astype(np.float32)
    if kind == "two pictures meet":
        other = make_picture(w, h, "dark", seed + 7).astype(np.float32)
        p = int(round(at_px))
        if orient == "h":
            out[p:] = other[p:]
        else:
            out[:, p:] = other[:, p:]
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    width, color = {"white divider 1 mm": (1.0, PAPER_WHITE),
                    "dark line 0.5 mm": (0.5, (30, 30, 34)),
                    "lid-color divider 1 mm": (1.0, lid)}[kind]
    width_px = max(1.0, width * dpi / MM)
    pos = np.arange(h if orient == "h" else w) + 0.5
    cover = np.clip(width_px / 2 + 0.5 - np.abs(pos - at_px), 0, 1)
    cover = cover[:, None, None] if orient == "h" else cover[None, :, None]
    out = out + (np.array(color, np.float32) - out) * cover
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# Layouts of "layouts": name -> the four ways their prints touch.
LINED_PATTERNS = ("row touches, pair gap", "row gap, pair touches", "all touch")
LINED_LAYOUTS = {
    "T3 (one print over a touching pair)": LINED_PATTERNS,
    "T3 inverted (pair over one print)": LINED_PATTERNS,
    "bricks, three rows": LINED_PATTERNS,
    "bridge between two gapped pairs": LINED_PATTERNS,
    "tall print between two columns of three": ("both sides touch, rows gap",
                                                "left touches, right gap, rows gap",
                                                "both sides touch, rows touch"),
    "three columns, eight prints": ("middle top touches, right bottom touches",
                                    "middle bottom touches, right middle touches",
                                    "all touch but one"),
    "four meet at two Ts": LINED_PATTERNS,
}


def lined_rects(case: dict):
    """The prints of a "layouts" case as (left, top, width, height) in
    inches, and the lines to draw: {print index: [(orient, position in
    inches on the block)]}, where a gap of other prints runs on into it."""
    g = case["gap"] / MM
    pattern, layout = case["pattern"], case["layout"]
    if pattern in LINED_PATTERNS:
        r, c = {"row touches, pair gap": (0, g), "row gap, pair touches": (g, 0),
                "all touch": (0, 0)}[pattern]
    lines: dict[int, list] = {}
    if layout == "T3 (one print over a touching pair)":
        rects = [(0, 0, 6, 4), (0, 4 + r, 3, 4.5), (3 + c, 4 + r, 3, 4.5)]
        lines[0] = [("v", 3 + c / 2)]
    elif layout == "T3 inverted (pair over one print)":
        rects = [(0, 0, 3, 4.5), (3 + c, 0, 3, 4.5), (0, 4.5 + r, 6, 4)]
        lines[2] = [("v", 3 + c / 2)]
    elif layout == "bricks, three rows":
        w, h = 3.5, 3.0
        rects = [(0, 0, w, h), (w + c, 0, w, h),
                 (w / 2 + c / 2, h + r, w, h), (1.5 * w + 1.5 * c, h + r, w, h),
                 (0, 2 * h + 2 * r, w, h), (w + c, 2 * h + 2 * r, w, h)]
        lines[2] = [("v", w + c / 2)]
    elif layout == "bridge between two gapped pairs":
        rects = [(0, 0, 3, 4), (3 + c, 0, 3, 4), (0.75 + c / 2, 4 + r, 4.5, 3.5),
                 (0, 7.5 + 2 * r, 3, 4), (3 + c, 7.5 + 2 * r, 3, 4)]
        lines[2] = [("v", 3 + c / 2)]
    elif layout == "tall print between two columns of three":
        c1, c2, r = {"both sides touch, rows gap": (0, 0, g),
                     "left touches, right gap, rows gap": (0, g, g),
                     "both sides touch, rows touch": (0, 0, 0)}[pattern]
        rects = [(0, i * (3 + r), 4, 3) for i in range(3)]
        rects.append((4 + c1, 0, 3, 9 + 2 * r))
        rects += [(7 + c1 + c2, i * (3 + r), 4, 3) for i in range(3)]
        lines[3] = [("h", 3 + r / 2), ("h", 6 + 1.5 * r)]
    elif layout == "three columns, eight prints":
        left1, left3 = {"middle top touches, right bottom touches": ([0, g, g], [g, g, 0]),
                        "middle bottom touches, right middle touches": ([g, g, 0], [g, 0, g]),
                        "all touch but one": ([0, 0, 0], [0, 0, g])}[pattern]
        rects = [(-left1[i], i * (3 + g), 4, 3) for i in range(3)]
        rects += [(4, i * (4.5 + g), 3, 4.5) for i in range(2)]
        rects += [(7 + left3[i], i * (3 + g), 3, 3) for i in range(3)]
        lines[3] = [("h", 3 + g / 2)]
    elif layout == "four meet at two Ts":
        rects = [(0, 0, 3.5, 5), (3.5 + c, 0, 3.5, 2.5 - r / 2),
                 (3.5 + c, 2.5 + r / 2, 3.5, 2.5 - r / 2), (0, 5 + r, 7 + c, 3.5)]
        lines[3] = [("v", 3.5 + c / 2)]
        lines[0] = [("h", 2.5)]
    else:
        raise ValueError(layout)
    return rects, lines


def lined_scan(case: dict):
    """A "layouts" case: a block of prints (lined_rects) whose pictures
    hold a line (LINED) where the gap of other prints runs on into them."""
    dpi, seed = case["dpi"], case["seed"]
    lid = lid_color("light", None)
    rects, lines = lined_rects(case)
    rng = np.random.default_rng([case_salt(case), 3])
    choices = LINE_PHOTOS + ["meadow.jpg", "forest.jpg", "garden.jpg"]
    pictures = []
    for i, (x, y, w, h) in enumerate(rects):
        wp, hp = int(round(w * dpi)), int(round(h * dpi))
        if case["pictures"] == "photos from samples/photos":
            picture = fit_picture(named_photo(choices[int(rng.integers(len(choices)))]), wp,
                                  hp).copy()
        else:
            picture = make_picture(wp, hp, ["scene", "dark", "sky"][(i + seed) % 3],
                                   seed * 1000 + i)
        if case["line"] != "none":
            for orient, at in lines.get(i, []):
                start = x if orient == "v" else y
                picture = draw_line(picture, orient, (at - start) * dpi, case["line"], dpi, lid,
                                    seed * 1000 + i)
        pictures.append(picture)
    return placed_scan(case, rects, pictures, lid)


def photoline_scan(case: dict):
    """A "nocontact" or "layouts" case: one print with a strong straight
    line across its picture (case["photo"]: a file of LINE_PHOTOS, or a
    drawn picture where two pictures meet or with a white divider), and on
    both sides two prints whose gap lies on that line. The prints beside it
    touch it ("sides touch") or lie case["gap"] mm from it."""
    dpi, seed = case["dpi"], case["seed"]
    lid = lid_color("light", None)
    width, height = (3.5, 5.0) if case["pattern"].startswith("upright") else (5.0, 3.5)
    wp, hp = int(round(width * dpi)), int(round(height * dpi))
    if case["photo"] == "drawn, two pictures meet":
        picture = draw_line(make_picture(wp, hp, "sky", seed * 7), "h", 0.4 * hp,
                            "two pictures meet", dpi, lid, seed)
    elif case["photo"] == "drawn, white divider":
        picture = draw_line(make_picture(wp, hp, "scene", seed * 7), "h", 0.4 * hp,
                            "white divider 1 mm", dpi, lid, seed)
    else:
        picture = fit_picture(named_photo(case["photo"]), wp, hp).copy()
    g = case["gap"] / MM
    # The line is the strongest one that leaves each print beside it at
    # least 0.6 inches tall.
    low = max(int(hp * 0.15), int(math.ceil((0.6 + g / 2) * dpi)))
    high = min(int(hp * 0.85), int((height - 0.6 - g / 2) * dpi))
    row = strongest_line(picture, low, high) / dpi
    c = 0.0 if "touch" in case["pattern"] else g
    side = 3.0
    top, bottom = row - g / 2, height - row - g / 2
    rects = [(0, 0, side, top), (0, row + g / 2, side, bottom), (side + c, 0, width, height),
             (side + 2 * c + width, 0, side, top), (side + 2 * c + width, row + g / 2, side, bottom)]
    pictures = [picture if i == 2 else
                make_picture(int(round(w * dpi)), int(round(h * dpi)), ["scene", "dark"][i % 2],
                             seed * 100 + i)
                for i, (_, _, w, h) in enumerate(rects)]
    return placed_scan(case, rects, pictures, lid)


def placed_scan(case: dict, rects, pictures, lid):
    """Render prints given as (left, top, width, height) in inches with
    their pictures: turned into rows when case["transpose"], the whole
    block turned by case["tilt"] degrees, with case["margin"] mm of lid
    around or running off the scan as in build(), and a seam line of
    strength case["seam"] where two prints lie edge to edge."""
    dpi = case["dpi"]
    seams = touching_sides([_rect(*r) for r in rects])
    if case["transpose"]:
        rects = [(y, x, h, w) for x, y, w, h in rects]
        seams = [(s[::-1], e[::-1]) for s, e in seams]
        pictures = [np.ascontiguousarray(p.transpose(1, 0, 2)) for p in pictures]
    middles = [(x + w / 2, y + h / 2, w, h) for x, y, w, h in rects]
    xs = [x for x, _, w, _ in rects] + [x + w for x, _, w, _ in rects]
    ys = [y for _, y, _, h in rects] + [y + h for _, y, _, h in rects]
    middle = np.array([(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2])
    t = math.radians(case["tilt"])
    co, si = math.cos(t), math.sin(t)

    def turn_point(p):
        d = np.asarray(p, float) - middle
        return middle + np.array([d[0] * co - d[1] * si, d[0] * si + d[1] * co])
    middles = [(*turn_point((cx, cy)), w, h) for cx, cy, w, h in middles]
    corners = np.concatenate([PhotoBox((cx, cy), w, h, case["tilt"]).corners()
                              for cx, cy, w, h in middles])
    low, high = corners.min(axis=0), corners.max(axis=0)
    if case["margin"] > 0:
        pad = case["margin"] / MM
        shift, canvas = pad - low, tuple(high - low + 2 * pad)
    else:
        shift = -0.03 - low
        canvas = (high[0] - low[0] - 0.06, high[1] - low[1] + 0.05)
    specs = [PhotoSpec((float(cx + shift[0]), float(cy + shift[1])), (w, h), case["tilt"],
                       picture=p, corner_radius_mm=case["radius"])
             for (cx, cy, w, h), p in zip(middles, pictures)]
    pixels, truth = make_scan(specs, canvas_inches=(float(canvas[0]), float(canvas[1])), dpi=dpi,
                              background="light", seed=case["seed"], shadow=0.3)
    for s, e in seams:
        pixels = add_seam_line(pixels, (turn_point(s) + shift) * dpi,
                               (turn_point(e) + shift) * dpi, dpi, lid, case["seam"])
    return pixels, truth


def _photo_at(index: int) -> np.ndarray:
    return _load_photo(PHOTOS[index % len(PHOTOS)])


# Single prints of "collage": a real photo, plain or made into a collage,
# a mat or a picture with a broken pale stripe.
COLLAGE_KINDS = ("plain", "collage 2 across", "collage 2 along", "collage 4",
                 "framed (mat 6 mm + dark line)", "pale stripe broken (pole behind tree)")


def collage_picture(kind: str, w: int, h: int, seed: int, divider) -> np.ndarray:
    """The picture of a "collage" print, w x h pixels (a 5 x 7 print)."""
    order = np.random.default_rng(seed).permutation(len(PHOTOS))
    px = w / (5.0 * MM) if w <= h else w / (7.0 * MM)
    color = np.array(divider, np.float32).astype(np.uint8)
    if kind == "plain":
        return fit_picture(_photo_at(order[0]), w, h).copy()
    if kind.startswith("collage"):
        picture = np.zeros((h, w, 3), np.uint8)
        d = max(1, int(round(1.2 * px)))
        if kind == "collage 2 across":
            cells = [(0, 0, w, h // 2 - d // 2), (0, h // 2 + (d - d // 2), w, h)]
        elif kind == "collage 2 along":
            cells = [(0, 0, w // 2 - d // 2, h), (w // 2 + (d - d // 2), 0, w, h)]
        else:
            ys = [(0, h // 2 - d // 2), (h // 2 + (d - d // 2), h)]
            xs = [(0, w // 2 - d // 2), (w // 2 + (d - d // 2), w)]
            cells = [(x0, y0, x1, y1) for y0, y1 in ys for x0, x1 in xs]
        picture[:] = color
        for k, (x0, y0, x1, y1) in enumerate(cells):
            picture[y0:y1, x0:x1] = fit_picture(_photo_at(order[k]), x1 - x0, y1 - y0)
        return picture
    if kind == "framed (mat 6 mm + dark line)":
        picture = np.zeros((h, w, 3), np.uint8)
        picture[:] = color
        m = int(round(6 * px))
        picture[m:h - m, m:w - m] = fit_picture(_photo_at(order[0]), w - 2 * m, h - 2 * m)
        t = max(1, int(round(0.4 * px)))
        cv2.rectangle(picture, (m - 2 * t, m - 2 * t), (w - m + 2 * t, h - m + 2 * t),
                      (40, 40, 40), t)
        return picture
    if kind == "pale stripe broken (pole behind tree)":
        picture = fit_picture(_photo_at(order[0]), w, h).copy()
        d = max(1, int(round(1.5 * px)))
        y = h // 2
        for x0, x1 in ((0, int(w * 0.35)), (int(w * 0.55), w)):
            picture[y - d // 2:y - d // 2 + d, x0:x1] = color
        return picture
    raise ValueError(kind)


def collage_scan(case: dict):
    """A "collage" case: one 5 x 7 print (COLLAGE_KINDS) alone, with two
    prints on its right (touching it or 1 mm away), or between two pairs of
    prints 1 mm away whose gaps lie on its middle. 8 mm of lid around."""
    dpi, seed = case["dpi"], case["seed"]
    lid = lid_color("light", None)
    divider = PAPER_WHITE if case["divider"] == "paper white" else lid
    big_w, big_h, side, g = 5.0, 7.0, 3.5, 1.0 / MM
    rects = []
    big_x = 0.0
    beside = case["neighbors"]
    if beside == "rows on both sides, lid":
        big_x = side + g
        rects += [(side / 2, 3.5 - g / 2 - side / 2, side, side),
                  (side / 2, 3.5 + g / 2 + side / 2, side, side)]
        x = big_x + big_w + g
        rects += [(x + side / 2, 3.5 - g / 2 - side / 2, side, side),
                  (x + side / 2, 3.5 + g / 2 + side / 2, side, side)]
    elif beside.startswith("two"):
        x = big_w + (0.0 if "touching" in beside else g)
        rects += [(x + side / 2, 3.5 - g / 2 - side / 2, side, side),
                  (x + side / 2, 3.5 + g / 2 + side / 2, side, side)]
    rects = [(big_x + big_w / 2, big_h / 2, big_w, big_h)] + rects
    pad, extra = 8 / MM, 0.5
    lowx = min(x - w / 2 for x, _, w, _ in rects)
    highx = max(x + w / 2 for x, _, w, _ in rects)
    lowy = min(y - h / 2 for _, y, _, h in rects)
    highy = max(y + h / 2 for _, y, _, h in rects)
    middle = ((lowx + highx) / 2, (lowy + highy) / 2)
    t = math.radians(case["tilt"])
    co, si = math.cos(t), math.sin(t)
    canvas = (highx - lowx + 2 * pad + extra, highy - lowy + 2 * pad + extra)
    specs = []
    for i, (x, y, w, h) in enumerate(rects):
        dx, dy = x - middle[0], y - middle[1]
        nx = middle[0] + dx * co - dy * si - lowx + pad + extra / 2
        ny = middle[1] + dx * si + dy * co - lowy + pad + extra / 2
        if i == 0:
            picture = collage_picture(case["what"], int(round(w * dpi)), int(round(h * dpi)),
                                      seed * 7, divider)
        else:
            picture = _photo_at(seed * 11 + i)
        specs.append(PhotoSpec((nx, ny), (w, h), case["tilt"], picture=picture))
    return make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed)


LINEPRINT_KINDS = ("photo as is", "collage 2x2 paper", "collage 2x2 lid",
                   "collage 2x2 frame lid", "collage offset paper", "collage offset lid",
                   "step patches lid", "step patches paper", "white corner block lid",
                   "white L band lid", "frame lid", "frame paper")


def lineprint_picture(kind: str, w: int, h: int, seed: int, lid, dpi: float,
                      photo: str | None = None) -> np.ndarray:
    """The picture of a "lineprint" print: a photo of SINGLE_PHOTOS with
    straight pale lines or blocks of lid color or paper white drawn in."""
    px = dpi / MM
    rng = np.random.default_rng(seed)
    names = SINGLE_PHOTOS
    base = fit_picture(named_photo(photo or names[seed % len(names)]), w, h).copy()
    white = np.array(lid if "lid" in kind else PAPER_WHITE, np.float32)
    if kind == "photo as is":
        return base
    out = base.astype(np.float32)
    if kind.startswith("collage 2x2"):
        hw, hh = w // 2, h // 2
        for i, (x0, y0) in enumerate([(0, 0), (hw, 0), (0, hh), (hw, hh)]):
            p = fit_picture(named_photo(names[(seed + i + 1) % len(names)]),
                            w - hw if x0 else hw, h - hh if y0 else hh)
            out[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p
        d = max(1, int(round(1.5 * px)))
        out[hh - d // 2:hh - d // 2 + d, :] = white
        out[:, hw - d // 2:hw - d // 2 + d] = white
        if "frame" in kind:
            b = max(1, int(round(4 * px)))
            out[:b], out[-b:], out[:, :b], out[:, -b:] = white, white, white, white
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if kind.startswith("collage offset"):
        # Two pictures side by side in the top 60%, one below: the
        # dividers form a T, as the seams of prints would.
        top, x = int(h * 0.6), int(w * 0.45)
        out[:top, :x] = fit_picture(named_photo(names[(seed + 1) % len(names)]), x, top)
        out[:top, x:] = fit_picture(named_photo(names[(seed + 2) % len(names)]), w - x, top)
        out[top:, :] = fit_picture(named_photo(names[(seed + 3) % len(names)]), w, h - top)
        d = max(1, int(round(1.5 * px)))
        out[top - d // 2:top - d // 2 + d, :] = white
        out[:top, x - d // 2:x - d // 2 + d] = white
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if kind.startswith("frame"):
        d, inset = max(1, int(round(2 * px))), int(round(8 * px))
        m = np.zeros((h, w), bool)
        m[inset:h - inset, inset:w - inset] = True
        m[inset + d:h - inset - d, inset + d:w - inset - d] = False
        out[m] = white
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if kind.startswith("step patches"):
        # Blocks top right and bottom left whose inner sides line up: the
        # outline of the print region looks like a step of two prints.
        x = int(w * 0.5)
        out[:int(h * 0.4), x:] = white
        out[int(h * 0.6):, :x] = white
    elif kind.startswith("white corner block"):
        out[:int(h * 0.45), int(w * 0.55):] = white
    elif kind.startswith("white L band"):
        out[:int(h * 0.25), :] = white
        out[:, int(w * 0.7):] = white
    else:
        raise ValueError(kind)
    out += rng.standard_normal((h, w, 1)).astype(np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def lineprint_scan(case: dict):
    """A "lineprint" case: one print (LINEPRINT_KINDS) alone, with two
    3 x 3 prints touching its right side, or running off the scan with
    those two prints beside it."""
    dpi, seed, setting = case["dpi"], case["seed"], case["setting"]
    w, h = case["size"]
    picture = lineprint_picture(case["what"], int(round(w * dpi)), int(round(h * dpi)), seed,
                                lid_color("light", None), dpi, case.get("photo"))
    if setting == "alone":
        canvas = (w + 1.2, h + 1.2)
        specs = [PhotoSpec((canvas[0] / 2, canvas[1] / 2), (w, h), case["tilt"],
                           picture=picture)]
    else:
        x0 = y0 = 0.5 if setting == "neighbours touching" else -0.03
        side = 3.0
        specs = [PhotoSpec((x0 + w / 2, y0 + h / 2), (w, h), case["tilt"], picture=picture),
                 PhotoSpec((x0 + w + side / 2, y0 + side / 2 + 0.3), (side, side), 0.0,
                           picture="scene"),
                 PhotoSpec((x0 + w + side / 2, y0 + side * 1.5 + 0.3), (side, side), 0.0,
                           picture="dark")]
        canvas = (x0 + w + side + 0.5, max(y0 + h, y0 + 2 * side + 0.3) + 0.5)
    return make_scan(specs, canvas_inches=canvas, dpi=dpi, background="light", seed=seed)


# Shadows of the single prints of "patches" and "horizon": name -> settings
# of make_scan.
SINGLE_SHADOWS = {"none": {"shadow": False}, "faint": {"shadow": 0.2},
                  "real": {"shadow_sides": "bottom"}, "line": {}}
# Blocks of lid color or paper white that touch the side of a print, for
# "patches": (left, right, top, bottom) as shares of the picture.
PATCH_SHAPES = {"Z vertical": [(0, .45, 0, .4), (.45, 1, .6, 1)],
                "Z horizontal": [(.6, 1, 0, .5), (0, .3, .5, 1)],
                "T top corners": [(0, .3, 0, .25), (.7, 1, 0, .25)],
                "T side corners": [(0, .3, 0, .3), (0, .3, .7, 1)],
                "H side notches": [(0, .2, .35, .65), (.8, 1, .35, .65)],
                "one corner": [(.65, 1, .75, 1)],
                "Z vertical narrow": [(0, .5, 0, .3), (.5, 1, .7, 1)]}


def single_print_scan(case: dict, picture: np.ndarray, top_off: bool):
    """One print with its picture, case["size"], case["tilt"] and
    case["shadow"] (SINGLE_SHADOWS), with lid around, or running off the
    top of the scan when case["offscan"] (top_off) or the bottom."""
    dpi = case["dpi"]
    w, h = case["size"]
    if not case["offscan"]:
        canvas = (w + 0.8, h + 0.8)
        center = (canvas[0] / 2, canvas[1] / 2)
    elif top_off:
        canvas = (w + 0.6, h + 0.2)
        center = (canvas[0] / 2, h / 2 - 0.1)
    else:
        canvas = (w + 0.6, h + 0.1)
        center = (canvas[0] / 2, h / 2 + 0.15)
    settings = dict(SINGLE_SHADOWS[case["shadow"]])
    if "shadow_sides" in settings:
        settings["shadow_sides"] = real_shadow(settings["shadow_sides"])
    return make_scan([PhotoSpec(center, (w, h), case["tilt"], picture=picture)],
                     canvas_inches=canvas, dpi=dpi, seed=case["seed"], **settings)


def patches_scan(case: dict):
    """A "patches" case: one print whose picture holds blocks of lid color
    or paper white that touch its sides (PATCH_SHAPES)."""
    dpi, seed, shape = case["dpi"], case["seed"], case["shape"]
    w, h = (int(round(v * dpi)) for v in case["size"])
    if case["pictures"] == "photos from samples/photos":
        picture = fit_picture(photo_file(seed * 31 + len(PATCH_SHAPES[shape]), 0), w,
                              h).astype(np.float32)
    else:
        picture = make_picture(w, h, "scene", seed * 1000).astype(np.float32)
    color = lid_color("light", None) if case["color"] == "lid" else PAPER_WHITE
    rng = np.random.default_rng([seed, 5])
    mask = np.zeros((h, w), np.float32)
    for x0, x1, y0, y1 in PATCH_SHAPES[shape]:
        mask[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 1
    flat = (np.array(color, np.float32)[None, None, :]
            + rng.standard_normal((h, w, 1)).astype(np.float32))
    on = mask[:, :, None]
    picture = np.clip(picture * (1 - on) + flat * on + 0.5, 0, 255).astype(np.uint8)
    return single_print_scan(case, picture, top_off=True)


def horizon_scan(case: dict):
    """A "horizon" case: one print with an overcast sky close to the lid
    color (case["delta"] levels lighter) above a straight horizon at
    case["horizon"] of its height, turned by case["tilt_h"] degrees, and a
    dark tower (case["tower"], left and right as shares) up to its top."""
    dpi = case["dpi"]
    w, h = (int(round(v * dpi)) for v in case["size"])
    picture = make_picture(w, h, "scene", 1000).astype(np.float32)
    lid = np.array(lid_color("light", None), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    line = case["horizon"] * h + (xx - w / 2) * np.tan(np.radians(case["tilt_h"]))
    x0, x1 = case["tower"]
    tower = (xx >= x0 * w) & (xx < x1 * w)
    sky = (yy < line) & ~tower
    rng = np.random.default_rng([1, 9])
    color = (lid + case["delta"] + (yy / h)[..., None] * 4.0
             + rng.standard_normal((h, w, 1)).astype(np.float32))
    picture[tower & (yy < line + 0.05 * h)] = (70, 60, 55)
    picture = np.clip(np.where(sky[..., None], color, picture) + 0.5, 0, 255).astype(np.uint8)
    return single_print_scan(case, picture, top_off=False)


# Lid tints of "warm": the lid is multiplied by these, the prints are not.
WARM_TINTS = {"warm": (1.0, 0.95, 0.86), "cream": (1.0, 0.97, 0.90)}


def warm_scan(case: dict):
    """A "warm" case: a layout of build() with black-and-white prints on a
    warm or cream lid (only the lid is tinted)."""
    dpi, seed = case["dpi"], case["seed"]
    specs, canvas = build(layouts()[case["layout"]], case["gap"], case["tilt"], case["margin"],
                          seed)
    for i, spec in enumerate(specs):
        spec.bw = "gray"
        if case["pictures"] == "black and white, pale sky":
            spec.picture = "sky"
        elif case["pictures"] == "black and white, mixed":
            spec.picture = ["sky", "scene", "dark"][(i + seed) % 3]
        else:
            spec.picture = photo_file(seed * 7 + i, i)
    pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=dpi, seed=seed)
    inside = np.zeros(pixels.shape[:2], np.uint8)
    for box in truth:
        cv2.fillPoly(inside, [np.round(box.corners() - 0.5).astype(np.int32)], 1)
    out = pixels.astype(np.float32)
    out[inside == 0] *= np.array(WARM_TINTS[case["tint"]], np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), truth


SCAN_BUILDERS = {"lined": lined_scan, "photoline": photoline_scan, "collage": collage_scan,
                 "lineprint": lineprint_scan, "patches": patches_scan, "horizon": horizon_scan,
                 "warm": warm_scan}


def make_case_scan(case: dict):
    """Return (pixels, true boxes) of the fake scan a case describes."""
    case = {**DEFAULTS, **case}
    if case["kind"] in SCAN_BUILDERS:
        return SCAN_BUILDERS[case["kind"]](case)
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
    elif case["kind"] in ("cut", "cutline", "cutother"):
        specs, canvas, seams = block_specs(case, lid_color(background, lid_level))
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
    if case["kind"] in ("cut", "cutline", "cutother"):
        # Where two prints lie edge to edge, a seam line as strong as
        # case["seam"] (1 = as on samples/real/packed_five_seam.jpg).
        seam_lid = tuple(min(255.0, c) for c in lid_color(background, lid_level))
        for start, end in seams:
            pixels = add_seam_line(pixels, np.array(start) * dpi, np.array(end) * dpi, dpi,
                                   seam_lid, {**CUT_DEFAULTS, **case}["seam"])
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
    try:
        result = detect_photos(pixels, dpi if full["known"] else None)
    except Exception as error:  # noqa: BLE001 - a crash is a result to count
        # A crash saves no photo: every print is lost, and nothing says so.
        return {"kind": "lost", "flagged": False, "doubtful": False, "auto_accepted": False,
                "lost_mm": math.inf, "extra_mm": 0.0, "found": 0, "placed": len(truth),
                "seconds": time.time() - started, "error": f"{type(error).__name__}: {error}"}
    seconds = time.time() - started
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                    TOLERANCE_MM * dpi / MM)
    return {"kind": verdict.kind, "flagged": verdict.flagged, "doubtful": verdict.doubtful,
            "auto_accepted": not result.doubtful,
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


def cut_core(full: bool, **change) -> list[dict]:
    """The block of "cut" cases that each cut set changes one setting of:
    every layout, every contact, 1 mm of lid where the prints do not touch,
    no seam line, no tilt, 150 dpi, prints running off the scan."""
    loops = {"layout": list(CUT_LAYOUTS), "contact": list(CUT_CONTACTS),
             "transpose": (False, True) if full else (False,), "seed": (1, 2) if full else (1,)}
    for key in change:
        loops.pop(key, None)
    cases = [{}]
    for key, values in loops.items():
        cases = [{**case, key: value} for case in cases for value in values]
    cases = [{**CUT_DEFAULTS, "kind": "cut", **case, **change} for case in cases]
    # "middle print" needs three prints in the column that touches.
    return [c for c in cases if c["contact"] != "middle print"
            or max(map(len, CUT_LAYOUTS[c["layout"]])) >= 3]


def cut_sets(full: bool) -> dict[str, tuple[str, list[tuple[str, dict]]]]:
    """Prints in two columns parted by one straight cut, touching along part
    of it (samples/real/packed_touch_a.jpg and packed_touch_b.jpg); one
    large print with a line in its picture where such a cut would run; and
    touching prints with no straight cut through the whole block."""
    sets: dict[str, tuple[str, list]] = {}

    def axis(key, values, label):
        return [(label(value), case) for value in values for case in cut_core(full, **{key: value})]
    sets["cut"] = ("columns parted by one straight cut, by where the prints touch along it",
                   [(c["contact"], c) for c in cut_core(full)])
    sets["cut layout"] = ("columns parted by one straight cut, by layout",
                          [(c["layout"], c) for c in cut_core(full)])
    sets["cut gap"] = ("columns parted by one cut, by the lid where the prints do not touch",
                       axis("gap", (0.5, 1.0, 2.0), lambda v: f"{v:g} mm"))
    sets["cut seam"] = ("columns parted by one cut, by the seam line where they touch"
                        " (1 = real scan)", axis("seam", (0.0, 0.25, 1.0), lambda v: f"{v:g}"))
    sets["cut tilt"] = ("columns parted by one cut, by tilt of the block",
                        axis("tilt", (0.0, 0.7, -1.5), lambda v: f"{v:g} degrees"))
    sets["cut dpi"] = ("columns parted by one cut, by resolution of the scan",
                       axis("dpi", (150, 300, 600), lambda v: f"{v} dpi"))
    sets["cut border"] = ("columns parted by one cut, by white border of the prints",
                          axis("border", (0.0, 3.0), lambda v: "no border" if v == 0
                               else f"{v:g} mm border"))
    kinds = ["drawn", "pale pictures", "every print has a pale sky"]
    if PHOTOS:
        kinds.append("photos from samples/photos")
    sets["cut pictures"] = ("columns parted by one cut, by picture", axis("pictures", kinds, str))
    sets["cut margin"] = ("columns parted by one cut, by margin",
                          axis("margin", (0, 10), lambda v: "lid around the prints" if v
                               else "prints run off the scan"))
    sets["cut corners"] = ("columns parted by one cut, by corner radius",
                           axis("radius", (0.0, 2.5), lambda v: f"{v:g} mm"))
    sets["cut resolution"] = ("columns parted by one cut, resolution known or not",
                              axis("known", (True, False), lambda v: "known" if v else "unknown"))
    if not full:
        sets["cut rows"] = ("columns parted by one cut, turned into rows",
                            axis("transpose", (False, True),
                                 lambda v: "rows" if v else "columns"))

    pictures = ["drawn"] + (["photos from samples/photos"] if PHOTOS else [])
    line = [{**CUT_DEFAULTS, "kind": "cutline", "line": what, "beside": beside,
             "contact": contact, "transpose": transpose, "tilt": tilt, "dpi": dpi,
             "pictures": picture, "seed": seed}
            for what in CUT_LINES
            for beside in ("two prints, their gap on the line",
                           "one print, its top edge on the line")
            for contact in ("lid between", "touching", "touching above the line only")
            if not (beside.startswith("one") and contact == "touching above the line only")
            for transpose in (False, True)
            for tilt in (0.0, 0.7)
            for dpi in ((150, 300) if full else (150,))
            for picture in pictures
            for seed in ((1, 2) if full else (1,))]
    sets["cutline"] = ("one 5x7 print that must stay one photo, by the line in its picture"
                       " where a cut would run", [(c["line"], c) for c in line])
    sets["cutline beside"] = ("one 5x7 print with a line, by the prints beside it",
                              [(f"{c['beside']}, {c['contact']}", c) for c in line])

    other = [{**CUT_DEFAULTS, "kind": "cutother", "layout": layout, "gap": gap, "seam": seam,
              "tilt": tilt, "dpi": dpi, "transpose": transpose, "seed": seed}
             for layout in ("bricks", "small print touching the side of a 5x7",
                            "pinwheel, all four touch", "pinwheel, two sides touch")
             for gap in ((1.0,) if layout == "pinwheel, all four touch" else (0.5, 1.5))
             for seam in (0.0, 0.5)
             for tilt in (0.0, 0.7)
             for dpi in (150, 300)
             for transpose in ((False,) if layout.startswith("pinwheel") else (False, True))
             for seed in ((1, 2) if full else (1,))]
    sets["cutother"] = ("touching prints with no straight cut through the block, by layout",
                        [(c["layout"], c) for c in other])
    sets["cutother seam"] = ("touching prints with no straight cut, by seam line",
                             [(f"seam {c['seam']:g}", c) for c in other])
    return sets


MORE_SETS = ("nocontact", "layouts", "blocks", "under", "cutline10", "graycut", "sandwich",
             "shaded", "collage", "lineprint", "patches", "horizon", "warm")


def more_sets() -> dict[str, tuple[str, list[tuple[str, dict]]]]:
    """Sets built while the first fixes for prints that touch along part of
    a cut were reviewed. Each found a fault in one of those fixes, or guards
    against one. They are the same in the quick and the large run."""
    sets: dict[str, tuple[str, list]] = {}
    photos = ["drawn"] + (["photos from samples/photos"] if PHOTOS else [])
    block = {"seed": 1, "margin": 0, "transpose": False, "radius": 0.0, "tilt": 0.0,
             "dpi": 150, "known": True, "pictures": "drawn", "seam": 0.0, "gap": 1.0}

    # One print with a strong straight line between pairs of prints whose
    # gap lies on the line; nothing touches.
    names = (LINE_PHOTOS if PHOTOS else []) + ["drawn, two pictures meet", "drawn, white divider"]
    nocontact = [{**block, "kind": "photoline", "pattern": pattern, "photo": name, "gap": gap,
                  "tilt": tilt, "known": known, "transpose": transpose, "dpi": dpi,
                  "margin": margin}
                 for name, pattern, gap, tilt, known, transpose, dpi, margin in product(
                     names, ("upright, sides gap", "sideways, sides gap"), (1.0, 2.5, 5.0),
                     (0.0, 0.7), (True, False), (False, True), (150, 300), (0, 6))
                 if not (dpi == 300 and (transpose or tilt))]
    sets["nocontact"] = ("a print with a straight line between prints whose gap lies on it,"
                         " nothing touches, by picture", [(c["photo"], c) for c in nocontact])
    sets["nocontact setting"] = (
        "a print with a straight line between prints, nothing touches, by setting",
        [(f"{c['dpi']} dpi, gap {c['gap']:g} mm, margin {c['margin']} mm", c)
         for c in nocontact])

    # Blocks that touch along part of their sides, with a line in a picture
    # where the gap of other prints runs on into it.
    lined = [{**block, "kind": "lined", "layout": layout, "pattern": pattern, "line": line,
              "pictures": pictures, "seam": seam, "tilt": tilt, "gap": gap, "known": known,
              "transpose": transpose, "radius": radius}
             for layout, patterns in LINED_LAYOUTS.items()
             for pattern, line, pictures, seam, tilt, gap, known, transpose, radius in product(
                 patterns, LINED, photos, (0.0, 1.0), (0.0, 0.7), (0.6, 1.5), (True, False),
                 (False, True), (0.0, 2.5))]
    # A fixed share of them, with 300 dpi copies of the first 300.
    lined = [lined[i] for i in np.random.default_rng(5).permutation(len(lined))[:2400]]
    lined += [{**c, "dpi": 300, "margin": 6, "seed": 2} for c in lined[:300]]
    if PHOTOS:
        lined += [{**block, "kind": "photoline", "pattern": pattern, "photo": name, "gap": gap,
                   "tilt": tilt, "known": known, "transpose": transpose}
                  for name, pattern, gap, tilt, known, transpose in product(
                      LINE_PHOTOS, ("upright, sides touch", "upright, sides gap",
                                    "sideways, sides touch", "sideways, sides gap"),
                      (0.6, 1.5), (0.0, 0.7), (True, False), (False, True))]
    sets["layouts"] = ("blocks that touch along part of their sides, by layout",
                       [(c.get("layout", "a photo between two pairs"), c) for c in lined])
    sets["layouts line"] = ("blocks that touch along part of their sides, by line in a picture",
                            [(c.get("line", "a photo's own line"), c) for c in lined])

    blocks = [{**CUT_DEFAULTS, "kind": "cutother", "layout": layout, "gap": gap, "seam": seam,
               "tilt": tilt, "pictures": pictures, "dpi": dpi, "transpose": transpose,
               "margin": margin, "seed": 1, "known": True}
              for layout in BLOCK_LAYOUTS[:9]
              for gap, seam, tilt, pictures, dpi, transpose, margin in product(
                  (0.5, 1.5), (0.0, 0.25), (0.0, 0.7), photos, (150, 300), (False, True), (0, 8))
              if not (margin and (tilt or dpi == 300))]
    blocks += [{**CUT_DEFAULTS, "kind": "cutother", "layout": layout, "gap": gap, "seam": seam,
                "tilt": tilt, "dpi": dpi, "transpose": transpose, "pictures": pictures,
                "margin": margin, "seed": 1, "known": dpi == 300}
               for layout in BLOCK_LAYOUTS[9:]
               for gap, seam, tilt, dpi, transpose, pictures, margin in product(
                   (0.5, 1.5), (0.0, 0.5), (0.0, 0.7), (150, 300), (False, True), photos, (0, 10))]
    blocks += [{**CUT_DEFAULTS, "kind": "cutother", "layout": f"random columns {columns}",
                "rseed": rseed, "gap": 1.0, "seam": 0.0 if rseed % 2 else 0.5, "tilt": tilt,
                "dpi": 150, "transpose": rseed % 3 == 0, "pictures": pictures,
                "margin": 10 if rseed % 4 == 0 else 0, "seed": 1, "known": bool(rseed % 2)}
               for columns in (2, 3) for rseed in range(40) for pictures in photos
               for tilt in (0.0, 0.7)]
    sets["blocks"] = ("blocks of 3 to 8 prints that touch along part of their sides, by layout",
                      [(c["layout"], c) for c in blocks])

    # The cut layouts with one more print below the whole block.
    under = [{**CUT_DEFAULTS, "kind": "cut", "layout": layout, "contact": contact,
              "under": below, "undergap": 1.0, "underangle": angle, "undershift": shift,
              "margin": 10, "pictures": pictures, "tilt": 0.0, "dpi": 150, "seed": 1}
             for layout, contact, below, angle, shift, pictures in product(
                 CUT_LAYOUTS, ("last print", "middle print", "whole cut", "none"),
                 ("lid", "touch", "none"), (0.0, 6.0), (0.0, 1.5), photos)
             if not (contact == "middle print" and max(map(len, CUT_LAYOUTS[layout])) < 3)
             and not (below == "none" and (angle or shift))]
    sets["under"] = ("columns parted by one cut with a print below the block, by that print",
                     [(f"below: {c['under']}, turned {c['underangle']:g}", c) for c in under])
    sets["under contact"] = ("columns parted by one cut with a print below, by contact",
                             [(c["contact"], c) for c in under])

    # The cutline cases with lid around the prints.
    pictures_cut = ["drawn"] + (["photos from samples/photos"] if PHOTOS else [])
    cutline10 = [{**CUT_DEFAULTS, "kind": "cutline", "line": what, "beside": beside,
                  "contact": contact, "transpose": transpose, "tilt": tilt, "dpi": 150,
                  "pictures": picture, "seed": seed, "margin": 10}
                 for what in CUT_LINES
                 for beside in ("two prints, their gap on the line",
                                "one print, its top edge on the line")
                 for contact in ("lid between", "touching", "touching above the line only")
                 if not (beside.startswith("one") and contact == "touching above the line only")
                 for tilt in (0.0, 0.7) for picture in pictures_cut
                 for transpose in (False, True) for seed in (1, 2)]
    sets["cutline10"] = ("one 5x7 print with a line, 10 mm of lid around, by the line",
                         [(c["line"], c) for c in cutline10])
    sets["cutline10 beside"] = ("one 5x7 print with a line, 10 mm of lid around, by the prints"
                                " beside it", [(f"{c['beside']}, {c['contact']}", c)
                                               for c in cutline10])

    graycut = [{**CUT_DEFAULTS, "kind": "cutline", "line": what, "delta": delta, "lw": 1.5,
                "beside": beside, "contact": contact, "transpose": transpose, "tilt": tilt,
                "dpi": 150, "known": known, "pictures": picture, "seed": 1}
               for what in ("gray divider", "gray frame", "gray divider, half width")
               for delta in (22, 30)
               for beside in ("two prints, their gap on the line",
                              "one print, its top edge on the line")
               for contact in ("lid between", "touching", "touching above the line only")
               if not (beside.startswith("one") and contact == "touching above the line only")
               for transpose in (False, True) for tilt in (0.0, 0.7) for known in (True, False)
               for picture in pictures_cut]
    sets["graycut"] = ("one 5x7 print with a light gray line where a cut would run, by line",
                       [(f"{c['line']}, {c['delta']} levels darker", c) for c in graycut])

    # A 5x7 print between two pairs of prints whose gaps lie on a line in
    # its picture.
    sandwich = [{**CUT_DEFAULTS, "kind": "cutline", "line": what,
                 "beside": "two prints on both sides, their gaps on the line",
                 "contact": contact, "transpose": transpose, "tilt": tilt, "dpi": 150,
                 "pictures": picture, "seed": 1, "margin": margin}
                for what, contact, transpose, tilt, picture, margin in product(
                    CUT_LINES + tuple(PALE_LINES), ("lid between", "touching above the line only"),
                    (False, True), (0.0, 0.7), pictures_cut, (0, 10))
                if what not in ("dark line 0.5 mm", "seam-like line")]
    sandwich += [{**CUT_DEFAULTS, "kind": "cutline", "line": what,
                  "beside": "two prints on both sides, their gaps on the line",
                  "contact": contact, "transpose": transpose, "tilt": tilt, "dpi": dpi,
                  "pictures": picture, "seed": 2}
                 for what, contact, transpose, tilt, picture, dpi in product(
                     CUT_LINES, ("touching", "lid between"), (False, True), (0.0, 0.7),
                     pictures_cut, (150, 300))]
    sets["sandwich"] = ("a 5x7 print between two pairs of prints whose gaps lie on a line in its"
                        " picture, by line", [(c["line"], c) for c in sandwich])
    sets["sandwich contact"] = ("a 5x7 print between two pairs of prints, by contact",
                                [(c["contact"], c) for c in sandwich])

    # Single prints that must stay one photo.
    shaded = [{"kind": "one", "what": what, "delta": delta, "lw": lw, "share": 0.3,
               "size": size, "margin": margin, "known": known, "tilt": tilt, "dpi": 150,
               "pictures": picture, "seed": 1, "color": "lid"}
              for what, delta, lw, size, margin, known, tilt, picture in product(
                  SHADED_LINES, (24, 32), (1.0, 2.0), ((8.0, 10.0), (10.0, 8.0), (5.0, 7.0)),
                  (12, 0), (True, False), (0.0, 1.0), pictures_cut)]
    sets["shaded"] = ("one print with a line of lid color that goes on as lid in shade, by line",
                      [(c["what"], c) for c in shaded])
    if PHOTOS:
        collage = [{"kind": "collage", "what": what, "divider": divider, "neighbors": beside,
                    "dpi": dpi, "seed": seed, "tilt": tilt}
                   for what in COLLAGE_KINDS
                   for divider in ("paper white", "lid color")
                   if not (what == "plain" and divider == "lid color")
                   for beside in ("alone", "two touching on the right",
                                  "two with lid on the right", "rows on both sides, lid")
                   for dpi in (150, 300) for seed in (1, 2, 3) for tilt in (0.0, 0.8)]
        sets["collage"] = ("a 5x7 real photo, collage or mat, by kind",
                           [(f"{c['what']}, {c['divider']}", c) for c in collage])
        sets["collage beside"] = ("a 5x7 real photo, collage or mat, by the prints beside it",
                                  [(c["neighbors"], c) for c in collage])
        lineprint = [{"kind": "lineprint", "what": what, "seed": seed, "size": size,
                      "setting": setting, "dpi": dpi, "tilt": 0.0 if seed % 2 else 0.6,
                      "known": seed % 3 != 0}
                     for what in LINEPRINT_KINDS for seed in range(6)
                     for size in ((5.0, 7.0), (6.0, 4.0))
                     for setting in ("alone", "neighbours touching", "runs off scan")
                     for dpi in (150, 300)]
        lineprint += [{"kind": "lineprint", "what": "photo as is", "photo": name,
                       "seed": SINGLE_PHOTOS.index(name), "size": (5.0, 7.0),
                       "setting": setting, "dpi": 150, "tilt": 0.0, "known": False}
                      for name in SINGLE_PHOTOS
                      for setting in ("alone", "neighbours touching", "runs off scan")]
        sets["lineprint"] = ("one real photo with lines, collages or pale blocks, by kind",
                             [(c["what"], c) for c in lineprint])
        sets["lineprint setting"] = ("one real photo with lines, by what lies beside it",
                                     [(c["setting"], c) for c in lineprint])
    patches = [{"kind": "patches", "shape": shape, "size": size, "shadow": shadow, "tilt": tilt,
                "dpi": dpi, "known": known, "seed": 1, "color": color, "offscan": offscan,
                "pictures": picture}
               for shape, size, shadow, tilt, dpi, known, color, offscan, picture in product(
                   PATCH_SHAPES, ((7.0, 5.0), (5.0, 7.0), (6.0, 4.0)), ("none", "faint", "real"),
                   (0.0, 1.5), (150, 300), (True, False), ("lid", "paper white"),
                   (False, True), pictures_cut)]
    sets["patches"] = ("one print with blocks of lid color or white at its sides, by shape",
                       [(c["shape"], c) for c in patches])
    sets["patches color"] = ("one print with blocks at its sides, by color",
                             [(c["color"], c) for c in patches])
    horizon = [{"kind": "horizon", "size": size, "tilt": tilt, "dpi": dpi, "known": known,
                "horizon": level, "tower": tower, "delta": delta, "tilt_h": tilt_h,
                "offscan": offscan, "shadow": shadow, "seed": 1}
               for size, tilt, dpi, known, level, tower, delta, tilt_h, offscan, shadow in product(
                   ((6.0, 4.0), (4.0, 6.0), (7.0, 5.0)), (0.0, 1.5), (150, 300), (True, False),
                   (0.3, 0.45), ((0.4, 0.6), (0.2, 0.35)), (0.0, 8.0), (0.0, 0.8),
                   (False, True), tuple(SINGLE_SHADOWS))]
    sets["horizon"] = ("one print with a sky of lid color over a straight horizon and a tower,"
                       " by shadow", [(c["shadow"], c) for c in horizon])
    sets["horizon sky"] = ("one print with a sky of lid color, by sky",
                           [(f"{c['delta']:g} levels lighter than the lid", c) for c in horizon])

    warm = [{"kind": "warm", "layout": name, "gap": gap, "tilt": tilt, "margin": margin,
             "seed": 1, "tint": tint, "pictures": pictures, "known": known, "dpi": 150}
            for name, gap, tilt, margin, tint, pictures, known in product(
                layouts(), (0.5, 1.0, 2.0), (0.0, 1.0), (0.0, 5.0), tuple(WARM_TINTS),
                ("black and white, pale sky", "black and white, mixed")
                + (("black and white photos",) if PHOTOS else ()), (True, False))]
    sets["warm"] = ("black-and-white prints on a warm lid, by tint and picture",
                    [(f"{c['tint']}, {c['pictures']}", c) for c in warm])
    sets["warm layout"] = ("black-and-white prints on a warm lid, by layout",
                           [(c["layout"], c) for c in warm])
    return sets


def fake_sets(full: bool, cut: bool = False) -> dict[str, tuple[str, list[tuple[str, dict]]]]:
    """name -> (title of the table, list of (row label, case)).

    The cut sets (cut_sets) and the sets of more_sets are in the large run,
    and in the quick run only when cut is true: fake() asks for them when a
    set is named."""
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
    if full or cut:
        sets.update(cut_sets(full))
        sets.update(more_sets())
    # Keep the family names selectable, including families whose only
    # eligible rows are in a subtable such as "seam dpi".
    return {name: (title, [(label, case) for label, case in rows
                           if case.get("dpi", DEFAULTS["dpi"]) > 200])
            for name, (title, rows) in sets.items()}


def chosen_sets(sets: dict, wanted: list[str] | None) -> dict:
    """A set name picks its own table and the tables that share its cases
    ("classic" also picks "classic layout"). "quick" picks every set of the
    quick run, "more" every set of more_sets()."""
    if not wanted:
        return sets
    groups = {"quick": [name for name in fake_sets(False) if " " not in name],
              "more": list(MORE_SETS)}
    wanted = [one for name in wanted for one in groups.get(name, [name])]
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
        if case_key(case) in outcome:   # a shard runs only some cases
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


def fake(full: bool, wanted: list[str] | None, workers: int, list_silent: bool,
         shard=None, records: list | None = None, fake_dpi: int | None = None) -> int:
    """Run the fake sets and print their tables. Returns the number of
    silent failures on a light lid.

    shard: None, or (numbers, N): run only the cases whose place in the
    order of their keys, modulo N, is one of the numbers. records: a list
    to add one record per case to (see write_records)."""
    sets = chosen_sets(fake_sets(full, cut=bool(wanted)), wanted)
    if fake_dpi is not None:
        sets = {name: (title, [(label, case) for label, case in rows
                               if case.get("dpi", DEFAULTS["dpi"]) == fake_dpi])
                for name, (title, rows) in sets.items()}
    cases: dict[str, dict] = {}
    names: dict[str, set] = {}
    for name, (_, rows) in sets.items():
        for _, case in rows:
            key = case_key(case)
            cases.setdefault(key, case)
            names.setdefault(key, set()).add(name.split()[0])
    keys = sorted(cases)
    if shard is not None:
        keys = [k for i, k in enumerate(keys) if i % shard[1] in shard[0]]
    # Large scans first, so the last workers do not wait for one of them.
    order = sorted(keys, key=lambda k: -{**DEFAULTS, **cases[k]}["dpi"])
    print(f"fake: {len(order)} scans, {workers} worker processes"
          + (f", shard {sorted(shard[0])} of {shard[1]}" if shard else "")
          + ("" if PHOTOS else ", samples/photos is absent so no real photos are used"))
    if not cases:
        print("No synthetic scans match the selected sets and resolution.")
    if not order:
        return 0
    started = time.time()
    with Pool(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        results = pool.map(run_fake, [cases[k] for k in order], chunksize=1)
    outcome = dict(zip(order, results))
    if records is not None:
        records += [{"part": "fake", "sets": sorted(names[k]), "key": k,
                     "case": describe(cases[k]), **outcome[k]} for k in keys]
    for title, rows in sets.values():
        if rows:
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
    crashed = [k for k in order if "error" in outcome[k]]
    if crashed:
        print(f"the program crashed on {len(crashed)} scans (counted as lost, silent):")
        for k in crashed:
            print(f"  {outcome[k]['error']}: {describe(cases[k])}")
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



# Changed copies of packed_touch_a.jpg and packed_touch_b.jpg that are judged
# against their hand-marked corners, moved the same way as the scan. Name ->
# (what to do, its number or numbers). Crops are (top, bottom, left, right)
# as shares of the scan; they differ per file so that each removes whole
# rows or columns of prints.
MARKED_CHANGES = {
    "as it is": ("same", ()), "turned 90": ("quarter", 1), "turned 180": ("quarter", 2),
    "turned 270": ("quarter", 3), "flipped upside down": ("flip", ()),
    "turned 90 and mirrored": ("quarter mirror", 1),
    "turned 0.5 degrees": ("turn", (0, 0.5)), "turned -1 degree": ("turn", (0, -1.0)),
    "turned 1.5 degrees": ("turn", (0, 1.5)), "8 mm of lid around": ("turn", (8, 0.0)),
    "8 mm of lid, turned 0.5 degrees": ("turn", (8, 0.5)),
    "8 mm of lid, turned -1 degree": ("turn", (8, -1.0)),
    "8 mm of lid, turned 2 degrees": ("turn", (8, 2.0)),
    "at 150 dpi": ("scale", 150), "at 200 dpi": ("scale", 200),
    "JPEG quality 15": ("jpeg", 15), "JPEG quality 25": ("jpeg", 25),
    "150 dpi, 8 mm of lid, turned 1 degree, JPEG 30": ("worn", ()),
    **{f"print {i + 1} painted out": ("paint", i) for i in range(5)},
}
MARKED_CROPS = {"packed_touch_a.jpg": [(0.34, 1, 0, 1), (0, 1, 0.3, 1), (0.48, 1, 0, 1),
                                       (0, 0.665, 0, 1), (0.34, 0.665, 0.2, 1)],
                "packed_touch_b.jpg": [(0.335, 1, 0, 1), (0, 1, 0.3, 1), (0.665, 1, 0, 1),
                                       (0, 0.66, 0, 1), (0.335, 0.9, 0.2, 1)]}
MARKED_TOLERANCE_MM = 1.5


def marked_changes(name: str) -> list[str]:
    return list(MARKED_CHANGES) + [f"cropped to {t:g}-{b:g} of the height, {lft:g}-{r:g} of the"
                                   " width" for t, b, lft, r in MARKED_CROPS.get(name, [])]


def _lid_fill(pixels: np.ndarray, mask: np.ndarray, rng) -> np.ndarray:
    """Paint the mask with lid: the color and grain of the brightest pixels."""
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    sample = pixels[gray > np.percentile(gray, 97)]
    out = pixels.copy()
    noise = rng.standard_normal((int(mask.sum()), 3)) * sample.std(axis=0).clip(0.5, 3)
    out[mask] = np.clip(sample.mean(axis=0) + noise, 0, 255).astype(np.uint8)
    return out


def marked_copy(name: str, change: str, pixels: np.ndarray, corners: list, dpi: float):
    """Change a scan and move its hand-marked corners with it. Returns
    (pixels, corners of the prints that are still on it, dpi)."""
    h, w = pixels.shape[:2]
    per_mm = dpi / MM
    rng = np.random.default_rng(5)
    if change.startswith("cropped"):
        top, bottom, left, right = MARKED_CROPS[name][marked_changes(name).index(change)
                                                      - len(MARKED_CHANGES)]
        y0, y1, x0, x1 = int(top * h), int(bottom * h), int(left * w), int(right * w)
        out = np.ascontiguousarray(pixels[y0:y1, x0:x1])
        kept = []
        for c in corners:
            moved = c - [x0, y0]
            mask = np.zeros(out.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.round(moved).astype(np.int32)], 1)
            if mask.sum() / (per_mm * per_mm) > 16:   # more than 4 x 4 mm on the copy
                kept.append(moved)
        return out, kept, dpi
    what, value = MARKED_CHANGES[change]
    if what == "same":
        return pixels, corners, dpi
    if what in ("quarter", "quarter mirror"):
        moved = []
        for c in corners:
            x, y = c[:, 0], c[:, 1]
            moved.append({1: np.stack([y, w - x], 1), 2: np.stack([w - x, h - y], 1),
                          3: np.stack([h - y, x], 1)}[value])
        out = np.ascontiguousarray(np.rot90(pixels, value))
        if what == "quarter mirror":
            width = out.shape[1]
            out = np.ascontiguousarray(out[:, ::-1])
            moved = [np.stack([width - c[:, 0], c[:, 1]], 1) for c in moved]
        return out, moved, dpi
    if what == "flip":
        return (np.ascontiguousarray(pixels[::-1]),
                [np.stack([c[:, 0], h - c[:, 1]], 1) for c in corners], dpi)
    if what == "turn":
        return _turned(pixels, corners, dpi, *value) + (dpi,)
    if what == "scale":
        f = value / dpi
        return (cv2.resize(pixels, None, fx=f, fy=f, interpolation=cv2.INTER_AREA),
                [c * f for c in corners], float(value))
    if what == "jpeg":
        return (cv2.imdecode(cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, value])[1],
                             cv2.IMREAD_COLOR), corners, dpi)
    if what == "worn":
        out, moved, _ = marked_copy(name, "at 150 dpi", pixels, corners, dpi)
        out, moved = _turned(out, moved, 150.0, 8, 1.0)
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 30])[1],
                           cv2.IMREAD_COLOR)
        return out, moved, 150.0
    if what == "paint":
        # Paint one print out with lid, 1.5 mm beyond its sides so its edge
        # and shadow go too, but not over the other prints.
        c = corners[value]
        middle = c.mean(axis=0)
        grown = c + np.sign(c - middle) * 1.5 * per_mm
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(grown).astype(np.int32)], 1)
        others = np.zeros((h, w), np.uint8)
        for j, o in enumerate(corners):
            if j != value:
                cv2.fillPoly(others, [np.round(o).astype(np.int32)], 1)
        out = _lid_fill(pixels, (mask > 0) & (others == 0), rng)
        return out, [o for j, o in enumerate(corners) if j != value], dpi
    raise ValueError(change)


def _turned(pixels: np.ndarray, corners: list, dpi: float, margin_mm: float, degrees: float):
    """Add margin_mm of lid around a scan, then turn it by degrees
    (clockwise) about its middle, keeping its size. Returns (pixels,
    corners)."""
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    lid = tuple(int(v) for v in pixels[gray > np.percentile(gray, 97)].mean(axis=0))
    m = int(round(margin_mm * dpi / MM))
    out = pixels
    # Off-glass marks estimate the physical print's size. Padding or
    # rotating the scan can only move paper captured in the source.
    moved = [p for c in corners if (p := visible_polygon(c, pixels.shape)) is not None]
    if m:
        out = cv2.copyMakeBorder(pixels, m, m, m, m, cv2.BORDER_CONSTANT, value=lid)
        edge = np.ones(out.shape[:2], bool)
        edge[m:-m, m:-m] = False
        out = _lid_fill(out, edge, np.random.default_rng(5))
        moved = [c + m for c in moved]
    if degrees:
        height, width = out.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -degrees, 1.0)
        out = cv2.warpAffine(out, matrix, (width, height), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=lid)
        # Mark coordinates measure from the pixel edge; OpenCV's transform
        # measures from the center of the first pixel.
        moved = [(c - 0.5) @ matrix[:, :2].T + matrix[:, 2] + 0.5 for c in moved]
    return out, moved


_scans: dict[str, np.ndarray] = {}


def _scan(name: str) -> np.ndarray:
    if name not in _scans:
        _scans[name] = read_image(ROOT / "samples" / "real" / name).pixels
    return _scans[name]


def _boxes(photos) -> list[list[float]]:
    return [[*map(float, p.center), float(p.width), float(p.height), float(p.angle)]
            for p in photos]


def _flagged(result) -> bool:
    """The program warns the user: a doubt on the scan or on a photo, other
    than "photo touches the border of the scan"."""
    from judge import real_doubts
    return bool(result.doubts) or any(real_doubts(p) for p in result.photos)


def real_key(job) -> str:
    """The key of a real-scan job in the records. The two kinds of job share
    some names of changes, so the key says which kind it is."""
    part, entry, change, known = job
    setting = ("resolution from the file" if known is None else
               f"resolution {'known' if known else 'unknown'}")
    judged = "photo count" if part == "count" else "hand marks"
    return f"{entry['file']} | {change} | {setting} | {judged}"


def run_real(job):
    """One real-scan job of real_jobs(): returns its record."""
    part, entry, change, known = job
    name = entry["file"]
    record = {"part": "real", "key": real_key(job), "file": name,
              "change": change,
              "known": known, "placed": entry["prints"]}
    started = time.time()
    try:
        if part == "marks":
            from real_truth import compare_with_marks, marked_corners
            record["sets"] = ["real marks"]
            if change == "the file as it is":
                # As the command line reads it: the resolution in the file,
                # when it is usable.
                scan = read_image(ROOT / "samples" / "real" / name)
                dpi = scan.dpi if cli.recorded_dpi_is_usable(scan.pixels, scan.dpi) else None
                result = detect_photos(scan.pixels, dpi)
                verdict = compare_with_marks(result, entry, scan.pixels.shape)
                per_mm = (entry.get("corners_dpi") or entry.get("recorded_dpi")) / MM
            else:
                corners = marked_corners(entry)
                pixels, corners, dpi = marked_copy(name, change, _scan(name), corners,
                                                   real_dpi(entry))
                result = detect_photos(pixels, dpi if known else None)
                per_mm = dpi / MM
                verdict = judge(result.photos, result.doubts, corners, pixels.shape,
                                MARKED_TOLERANCE_MM * per_mm)
                record["placed"] = len(corners)
            record.update(kind=verdict.kind, flagged=verdict.flagged, doubtful=verdict.doubtful,
                          lost_mm=verdict.lost_px / per_mm, extra_mm=verdict.extra_px / per_mm,
                          found=len(result.photos))
        else:
            # A changed copy that must give as many photos as the scan has
            # prints: fewer counts as joined, more as lost or cut.
            record["sets"] = ["real"]
            function, factor = CHANGES[change]
            changed = function(_scan(name))
            dpi = real_dpi(entry) * factor if known else None
            result = detect_photos(changed, dpi)
            found = len(result.photos)
            record.update(kind="right" if found == entry["prints"] else
                          "join" if found < entry["prints"] else "lost",
                          flagged=_flagged(result), found=found, lost_mm=None, extra_mm=None,
                          boxes=_boxes(result.photos), shape=list(changed.shape[:2]),
                          mm_per_px=MM / real_dpi(entry))
            record["doubtful"] = record["kind"] == "right" and record["flagged"]
            if record["kind"] == "right":
                record["flagged"] = False
        record["auto_accepted"] = not result.doubtful
    except Exception as error:  # noqa: BLE001 - a crash is a result to count
        record.update(kind="lost", flagged=False, doubtful=False, auto_accepted=False, found=0,
                      lost_mm=None, extra_mm=None, error=f"{type(error).__name__}: {error}")
    record["seconds"] = time.time() - started
    return record


def real_entries() -> list[dict]:
    folder = ROOT / "samples" / "real"
    listed = json.loads((folder / "sources.json").read_text())["files"] if (
        folder / "sources.json").is_file() else []
    return [entry for entry in listed if (folder / entry["file"]).is_file()]


def real_jobs() -> list[tuple]:
    """Every job of the real part, in a fixed order: (part, entry, change,
    resolution known)."""
    from real_truth import marked_corners
    listed = real_entries()
    jobs = [("marks", entry, "the file as it is", None) for entry in listed
            if marked_corners(entry) is not None]
    jobs += [("count", entry, name, known) for entry in listed
             if entry["file"].startswith("packed_") for name in CHANGES
             for known in (False, True)]
    jobs += [("marks", entry, change, known) for entry in listed
             if entry["file"] in MARKED_CROPS and marked_corners(entry) is not None
             for change in marked_changes(entry["file"]) for known in (False, True)]
    return jobs


def real_dpi(entry: dict) -> float:
    """The real resolution of a packed scan: its corners_dpi, else 300 (the
    first packed scans have no marks and are about 300 dpi)."""
    return float(entry.get("corners_dpi") or 300.0)


def orientation_errors(records: list[dict]) -> dict[str, float]:
    """For every quarter-turned or mirrored copy whose copy "as it is" (same
    file, same resolution setting) is among the records: how far its boxes
    lie from the original boxes moved the same way, in mm."""
    originals = {(r["file"], r["known"]): r for r in records
                 if r.get("change") == "as it is" and "boxes" in r}
    errors = {}
    for r in records:
        if (r.get("change") in QUARTER_TURNS or r.get("change") == "mirrored") and "boxes" in r:
            original = originals.get((r["file"], r["known"]))
            if original is None:
                continue
            found = [PhotoBox(tuple(b[:2]), *b[2:]) for b in r["boxes"]]
            before = [PhotoBox(tuple(b[:2]), *b[2:]) for b in original["boxes"]]
            expected = oriented_boxes(before, tuple(original["shape"]), r["change"])
            errors[r["key"]] = layout_error(found, expected, tuple(r["shape"])) * r["mm_per_px"]
    return errors


def real(workers: int, shard=None, records: list | None = None) -> int:
    """Check the real scans. Returns the number of silent failures against
    hand-marked corners (the scans themselves and their changed copies)."""
    jobs = real_jobs()
    if not jobs:
        print("\nreal: no scan of samples/real/sources.json is there, skipped")
        return 0
    jobs = [job for i, job in enumerate(jobs) if shard is None or i % shard[1] in shard[0]]
    # The large scans first, so the last workers do not wait for one of them.
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][0] != "count")
    with Pool(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        done = pool.map(run_real, [jobs[i] for i in order], chunksize=1)
    results = [None] * len(jobs)
    for i, record in zip(order, done):
        results[i] = record
    if records is not None:
        records += results
    print()
    silent = 0
    for record in results:
        if record["sets"] == ["real marks"] and record["change"] == "the file as it is":
            state = "right" if record["kind"] == "right" else (
                f"{record['kind']}, {'flagged' if record['flagged'] else 'SILENT'}")
            silent += record["kind"] != "right" and not record["flagged"]
            geometry = ("geometry unavailable" if "error" in record else
                        f"paper lost {record['lost_mm']:.1f} mm, extra crop {record['extra_mm']:.1f} mm")
            print(f"  {record['file']}: {state}; {geometry} (hand-marked corners)")
    counted = [r for r in results if r["sets"] == ["real"]]
    for r in counted:
        if r["kind"] != "right":
            print(f"  {r['file']}, {r['change']}, resolution"
                  f" {'known' if r['known'] else 'unknown'}: {r['found']} photos,"
                  f" not {r['placed']}")
    if counted:
        right = sum(r["kind"] == "right" for r in counted)
        print(f"real: {right} of {len(counted)} changed copies give the right number of photos")
    errors = orientation_errors(results)
    if errors:
        within = sum(error <= 1.0 for error in errors.values())
        print(f"{within} of {len(errors)} rotated or mirrored copies repeat all"
              f" original boxes within 1 mm (largest difference {max(errors.values()):.1f} mm)")
    copies = [r for r in results if r["sets"] == ["real marks"]
              and r["change"] != "the file as it is"]
    if copies:
        print(f"\nchanged copies of {', '.join(sorted({r['file'] for r in copies}))}, judged"
              f" against the moved hand marks ({MARKED_TOLERANCE_MM:g} mm):")
        for r in copies:
            if r["kind"] != "right":
                print(f"  {r['key']}: {r['kind']}, {'flagged' if r['flagged'] else 'SILENT'},"
                      f" {r['found']} photos for {r['placed']} prints"
                      + (f" ({r['error']})" if "error" in r else ""))
        right = sum(r["kind"] == "right" for r in copies)
        quiet = sum(r["kind"] != "right" and not r["flagged"] for r in copies)
        print(f"real marks: {right} of {len(copies)} changed copies right, {quiet} wrong and"
              " not flagged")
        silent += quiet
    crashed = [r for r in results if "error" in r]
    if crashed:
        print(f"the program crashed on {len(crashed)} real jobs (counted as lost, silent):")
        for r in crashed:
            print(f"  {r['error']}: {r['key']}")
    return silent


def parse_shard(text: str | None):
    """"I/N" -> ({I}, N). I may be a list of numbers and ranges: "0-49,60/99"."""
    if text is None:
        return None
    try:
        chosen, total = text.split("/")
        n = int(total)
        picked = set()
        for part in chosen.split(","):
            low, _, high = part.partition("-")
            picked.update(range(int(low), int(high or low) + 1))
    except ValueError:
        raise SystemExit(f"--shard {text}: give it as I/N, for example 0/3 or 0-49/99") from None
    if n < 1 or not picked or min(picked) < 0 or max(picked) >= n:
        raise SystemExit(f"--shard {text}: every I must be between 0 and N-1")
    return picked, n


def write_records(path: str, records: list[dict]) -> None:
    """One JSON object per line, one line per case."""
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    with open(path, "w") as out:
        for record in records:
            out.write(json.dumps({k: clean(v) for k, v in record.items()}, sort_keys=True)
                      + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check prints that lie close together.",
                                     epilog="See the text at the top of this file.")
    parser.add_argument("parts", nargs="*", choices=["fake", "real", []],
                        help="fake, real or both (default both)")
    parser.add_argument("--full", action="store_true", help="the large run of the fake part")
    parser.add_argument("--fake-dpi", type=int, choices=(300, 600),
                        help="select synthetic scans by capture DPI, including cases with DPI withheld")
    parser.add_argument("--set", action="append", dest="sets", metavar="NAME",
                        help="run only this set of the fake part; may be repeated")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="number of worker processes (default %(default)s)")
    parser.add_argument("--max-silent", type=int, default=None, metavar="N",
                        help="exit with code 1 when more than N light-lid scans are wrong"
                             " and not flagged")
    parser.add_argument("--list-silent", action="store_true", help="print every silent failure")
    parser.add_argument("--shard", metavar="I/N",
                        help="run only the cases whose number in a fixed order, modulo N, is I"
                             " (I may be a list such as 0-49,60)")
    parser.add_argument("--json", metavar="PATH", help="write one record per case to PATH")
    args = parser.parse_args(argv)
    parts = args.parts or ["fake", "real"]
    workers = max(1, args.workers)
    shard = parse_shard(args.shard)
    records: list[dict] | None = [] if args.json else None
    silent = 0
    extra = {"shard": shard} if shard else {}
    if records is not None:
        extra["records"] = records
    if args.fake_dpi is not None:
        if "fake" not in parts:
            parser.error("--fake-dpi requires the fake benchmark")
        extra["fake_dpi"] = args.fake_dpi
    if "fake" in parts:
        silent += fake(args.full, args.sets, workers, args.list_silent, **extra)
    if "real" in parts:
        silent += real(workers, shard, records)
    if args.json:
        write_records(args.json, records)
    if args.max_silent is not None and silent > args.max_silent:
        print(f"\nFAILED: {silent} silent failures, more than the {args.max_silent} allowed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
