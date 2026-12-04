"""Run the three detectors against identical fixtures, using the same pass criteria.

uv run python tools/check_gap_grid.py [--jobs 4] [--out out/grid]
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import check_packed as bench
from gap_grid_prototype import combine, grid
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image
from synth import PhotoSpec, make_picture, make_scan

DPI = 150
MM = 25.4
METHODS = ("current", "grid", "combined")


def cases():
    for c in product((-3, -1, 2), (.25, .75, 1.5), (False, True), (True, False), (3.5, 4)):
        yield "contact", c
    for layout in bench.layouts():
        for seed, gap, angle in [(7, .5, 0), (13, 1., 2.5)]:
            yield "layout", (layout, seed, gap, angle)
    for seed in (3, 17):
        for stripe in ("straight", "wedge", "winding", "cross", "plain"):
            yield "single", (stripe, seed)
    # Additional placements with different content, tilt signs, grayscale,
    # scanner resolution and gray lids. Include shallow and steeper contact.
    for c in product((1.25, -2.5, 4), (.5, 1.5), (False, True), (100, 200)):
        yield "new contact", c
    for background, border in product(("light", "dark"), (1.5, 3.)):
        yield "bordered", (background, border)
    for seed, backing in product((9, 21), (210, 236)):
        yield "collage", (seed, backing)
    for tilt, margin, rim in product((-2.25, 3.25), (.06, .18), ("ink", "pale")):
        yield "fresh collage", (tilt, margin, rim)
    for turn in (False, True):
        yield "junction", (turn,)
    real = bench.ROOT / "samples/real"
    sources = real / "sources.json"
    if sources.is_file():
        for entry in json.loads(sources.read_text())["files"]:
            name = entry["file"]
            if not (real / name).is_file():
                continue
            if name.startswith("packed_"):
                for change, dpi in product(bench.CHANGES, (None, 300)):
                    yield "real packed", (name, change, dpi)
            else:
                yield "real other", (name, entry["prints"], entry["expect"][0]["dpi"])


def fixture(group, c):
    physical_dpi = DPI
    if group == "contact":
        pixels, truth, dpi = bench.contact_scan(c)
    elif group == "new contact":
        angle, overlap, gray, physical_dpi = c
        gap = 2 * math.tan(math.radians(abs(angle))) - overlap / MM
        specs = [PhotoSpec((3.25, 2.75), (5, 4), picture="scene"),
                 PhotoSpec((8.25 + gap, 2.75), (5, 4), angle, picture="dark")]
        pixels, truth = make_scan(specs, canvas_inches=(11.7, 5.6), dpi=physical_dpi,
                                  shadow=.5, seed=23, lid_level=211)
        if gray:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        dpi = physical_dpi if gray else None
    elif group == "layout":
        layout, seed, gap, angle = c
        specs, canvas = bench.build(bench.layouts()[layout], gap, angle, 10, seed)
        pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=DPI, seed=seed, shadow=.3)
        dpi = DPI if seed == 7 else None
    elif group == "single":
        kind, seed = c
        image = make_picture(900, 600, "scene", seed=seed)
        color = (236, 234, 232)
        if kind == "wedge":
            cv2.fillPoly(image, [np.array([(420, 0), (442, 0), (420, 490)], np.int32)], color)
        elif kind in ("straight", "cross"):
            image[:, 448:454] = color
            if kind == "cross":
                image[300:304, :] = color
        elif kind == "winding":
            for y in range(600):
                x = 450 + round(4 * math.sin(y / 20))
                image[y, x:x + 5] = color
        pixels, truth = make_scan([PhotoSpec((4, 3), (6, 4), 1.5, picture=image)],
                                  canvas_inches=(8, 6), dpi=DPI, seed=seed, shadow=.3)
        dpi = DPI
    elif group == "bordered":
        background, border = c
        specs = [PhotoSpec((2.25, 3), (3.5, 5), white_border_inches=border/MM),
                 PhotoSpec((5.79, 3), (3.5, 5), 2, white_border_inches=border/MM)]
        pixels, truth = make_scan(specs, canvas_inches=(8, 6), dpi=DPI,
                                  background=background, shadow=.3)
        dpi = DPI
    elif group == "collage":
        seed, backing = c
        # A single physical print of two photographs. Keep a visible colored
        # frame on the paper so the outer boundary has independent support.
        artwork, _ = make_scan([PhotoSpec((1.9, 2.6), (3.5, 5), picture="dark"),
                                PhotoSpec((5.44, 2.6), (3.5, 5), 2)],
                               canvas_inches=(7.4, 5.2), dpi=DPI, seed=seed,
                               lid_level=backing, shadow=.3)
        cv2.rectangle(artwork, (0, 0), (artwork.shape[1] - 1, artwork.shape[0] - 1), (90,63,70), 10)
        pixels, truth = make_scan([PhotoSpec((4.3, 3.4), (7.4, 5.2), picture=artwork)],
                                  canvas_inches=(8.6, 6.8), dpi=DPI, seed=seed, shadow=.3)
        dpi = DPI
    elif group == "fresh collage":
        tilt, margin, rim = c
        size = (7.18 + 2 * margin, 5.25 + 2 * margin)
        artwork, _ = make_scan([PhotoSpec((margin + 1.8, margin + 2.6), (3.5, 5)),
                                PhotoSpec((margin + 5.34, margin + 2.6), (3.5, 5), tilt,
                                          picture="dark")],
                               canvas_inches=size, dpi=DPI, lid_level=233, shadow=.45, seed=31)
        ink = (54, 106, 90) if rim == "ink" else (232, 229, 228)
        cv2.rectangle(artwork, (0, 0), (artwork.shape[1] - 1, artwork.shape[0] - 1), ink, 14)
        pixels, truth = make_scan([PhotoSpec((4.4, 3.4), size, -1., picture=artwork)],
                                  canvas_inches=(8.8, 6.8), dpi=DPI, seed=19, shadow=.4)
        dpi = DPI
    elif group == "junction":
        specs = [PhotoSpec((3, 2.25), (5, 3.5), picture="dark"),
                 PhotoSpec((3, 5.75 + 1.4 / MM), (5, 3.5), -2), PhotoSpec((7.1, 4), (3, 7))]
        canvas = (9, 8)
        if c[0]:
            specs = [PhotoSpec(p.center_inches[::-1], p.size_inches[::-1], -p.angle,
                               picture=p.picture) for p in specs]
            canvas = canvas[::-1]
        pixels, truth = make_scan(specs, canvas_inches=canvas, dpi=DPI, shadow=.3)
        dpi = None
    else:
        name, variant, dpi = c
        pixels = read_image(bench.ROOT / "samples/real" / name).pixels
        if group == "real packed":
            transform, factor = bench.CHANGES[variant]
            pixels = transform(pixels)
            dpi = None if dpi is None else dpi * factor
        return pixels, None, dpi, None, 5 if group == "real packed" else variant
    return pixels, truth, dpi, physical_dpi, len(truth)


def evaluate(case):
    cv2.setNumThreads(1)
    group, c = case
    pixels, truth, dpi, physical, expected = fixture(group, c)
    start = perf_counter()
    boxes, wedges, lines = grid(pixels, dpi)
    grid_seconds = perf_counter() - start
    start = perf_counter()
    current = detect_photos(pixels, dpi).photos
    current_seconds = perf_counter() - start
    both = combine(current, boxes, wedges)
    guarded = combine(current, boxes, wedges, pixels, dpi)
    row = dict(group=group, case=c, expected=expected, lines=len(lines),
               grid_seconds=grid_seconds, current_seconds=current_seconds)
    for name, found in zip(("current", "grid", "first_hybrid", "combined"),
                           (current, boxes, both, guarded)):
        err = bench.layout_error(found, truth, pixels.shape) * MM / physical if truth else math.inf
        row[name] = dict(count=len(found), error_mm=err if math.isfinite(err) else None,
                         passed=bool(err <= 1) if truth else len(found) == expected)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("out/grid"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs) as pool:
        rows = list(pool.imap_unordered(evaluate, cases()))
    rows.sort(key=lambda r: (r["group"], str(r["case"])))
    (args.out / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for group in sorted({r["group"] for r in rows}):
        sample = [r for r in rows if r["group"] == group]
        print(group, len(sample), {m:sum(r[m]["passed"] for r in sample) for m in METHODS})


if __name__ == "__main__":
    main()
