"""Run the program on random clean scans and count false alarms.

    uv run python tools/random_clean.py            200 scans, first seed 0
    uv run python tools/random_clean.py 1000 500   1000 scans, first seed 500

Every scan is a glass of 8.5 x 11.7 inches with one to four clean prints on
it: 4x6, 5x7 and nine other sizes, lying or standing, tilted by up to 12
degrees, at least 5 mm apart. About a third of the prints are black and
white. Half of the scans have a light lid and half a dark background, half
are 150 and half 300 dots per inch, and half went through a JPEG file. The
pictures come from samples/photos when that folder is there. Otherwise
they are drawn.

A clean print should come back whole and without a doubt. The script
counts the prints that got a doubt (false alarms) and the prints without a
doubt whose corners are off. The same seeds always give the same scans.
"""

from __future__ import annotations

import collections
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from photosplit.detect import WARN_SIZE, detect_photos  # noqa: E402
from synth import PhotoSpec, make_scan, output_order, smallest_gap_inches, to_gray  # noqa: E402

CM = 1 / 2.54
MM = 25.4
GLASS = (8.5, 11.7)
SIZES = [(4, 6), (5, 7), (3.5, 5), (3.5, 3.5), (2.5, 3.5), (3, 4), (4, 5), (5, 5),
         (9 * CM, 13 * CM), (10 * CM, 15 * CM), (13 * CM, 18 * CM)]
PHOTOS = sorted((ROOT / "samples" / "photos").rglob("*.jpg"))
MIN_GAP_MM = 5.0

_pictures: dict[Path, np.ndarray] = {}


def picture(path: Path) -> np.ndarray:
    """Open a downloaded photo as an image, at most 2200 pixels long."""
    if path not in _pictures:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((2200, 2200))
            _pictures[path] = np.asarray(image).copy()
    return _pictures[path]


def close_to_4x6_or_5x7(size) -> bool:
    short, long = sorted(size)
    return any(abs(short - s) <= 0.08 * s and abs(long - l) <= 0.08 * l
               for s, l in ((4, 6), (5, 7)))


def run_scan(seed: int) -> dict | None:
    """Build one scan, run the program, and compare with the true prints."""
    rng = np.random.default_rng([seed, 991])
    dpi = int(rng.choice([150, 300]))
    background = str(rng.choice(["light", "dark"]))
    wanted = int(rng.integers(1, 5))
    specs, names = [], []
    for _ in range(200):
        if len(specs) >= wanted:
            break
        base = SIZES[int(rng.integers(len(SIZES)))]
        size = (base[1], base[0]) if rng.random() < 0.5 else (base[0], base[1])
        angle = float(rng.uniform(-12, 12))
        center = (float(rng.uniform(0.3, GLASS[0] - 0.3)), float(rng.uniform(0.3, GLASS[1] - 0.3)))
        path = PHOTOS[int(rng.integers(len(PHOTOS)))] if PHOTOS else None
        black_and_white = path is not None and "bw_" in path.parent.name
        tone = None
        if black_and_white or rng.random() < 0.35:
            tone = str(rng.choice(["gray", "warm"]))
        border = float(rng.choice([0.0, 0.0, 0.15, 0.25]))
        if min(size) < 3.5:
            border = min(border, 0.15)
        spec = PhotoSpec(center, size, angle, border, bw=tone)
        if smallest_gap_inches(specs + [spec], GLASS) * MM >= MIN_GAP_MM:
            spec.picture = None if path is None else picture(path)
            specs.append(spec)
            names.append("drawn" if path is None else f"{path.parent.name}/{path.name}")
    if not specs:
        return None
    pixels, boxes = make_scan(specs, canvas_inches=GLASS, dpi=dpi, background=background, seed=seed)
    gray = bool(rng.random() < 0.3 and all(spec.bw == "gray" for spec in specs))
    if gray:
        pixels = to_gray(pixels)
    jpeg = bool(rng.random() < 0.5)
    if jpeg:
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, "JPEG", quality=90)
        buffer.seek(0)
        with Image.open(buffer) as image:
            pixels = np.asarray(image).copy()

    result = detect_photos(pixels, dpi)
    record = {"seed": seed, "dpi": dpi, "background": background, "placed": len(specs),
              "found": len(result.photos), "scan_doubts": result.doubts, "prints": []}
    if len(result.photos) != len(boxes):
        return record
    for found, index in zip(result.photos, output_order(boxes)):
        truth, spec = boxes[index], specs[index]
        off = float(np.linalg.norm(found.corners() - truth.corners(), axis=1).max())
        expected = [] if close_to_4x6_or_5x7(spec.size_inches) else [WARN_SIZE]
        record["prints"].append({
            "seed": seed, "dpi": dpi, "background": background, "picture": names[index],
            "size": [round(x, 2) for x in spec.size_inches], "off_mm": off / dpi * MM,
            "doubts": found.doubts, "warnings": found.warnings,
            "warnings_right": found.warnings == expected,
        })
    return record


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    cv2.setNumThreads(1)
    with Pool() as pool:
        records = [r for r in pool.imap(run_scan, range(first, first + count), chunksize=2) if r]
    prints = [p for r in records for p in r["prints"]]
    placed = sum(r["placed"] for r in records)
    wrong_count = [r for r in records if r["found"] != r["placed"]]
    doubtful_scans = [r for r in records
                      if r["scan_doubts"] or any(p["doubts"] for p in r["prints"])]
    with_doubt = [p for p in prints if p["doubts"]]
    without = [p for p in prints if not p["doubts"]]

    print(f"scans: {len(records)}, prints placed: {placed}, "
          f"pictures: {'downloaded photos' if PHOTOS else 'drawn'}")
    print(f"scans with a wrong number of photos: {len(wrong_count)}")
    for r in wrong_count:
        print(f"  seed {r['seed']}, {r['dpi']} dpi, {r['background']}: "
              f"placed {r['placed']}, found {r['found']}, scan doubts {r['scan_doubts']}")
    print(f"scans reported as doubtful: {len(doubtful_scans)} of {len(records)}")
    share = 100.0 * len(with_doubt) / max(len(prints), 1)
    print(f"prints with a doubt (false alarms): {len(with_doubt)} of {len(prints)} ({share:.1f}%)")
    for background in ("light", "dark"):
        some = [p for p in prints if p["background"] == background]
        print(f"  {background} background: "
              f"{sum(bool(p['doubts']) for p in some)} of {len(some)}")
    kinds = collections.Counter(d for p in with_doubt for d in p["doubts"])
    for text, n in kinds.most_common():
        print(f"  {n:3d}  {text}")
    for p in with_doubt:
        print(f"  seed {p['seed']}, {p['dpi']} dpi, {p['background']}, "
              f"{p['size'][0]:g} x {p['size'][1]:g} in, {p['picture']}: "
              f"corner {p['off_mm']:.2f} mm off")
    moved = [p for p in prints if any("extended" in w for w in p["warnings"])]
    print(f"prints with a side moved out to a print size: {len(moved)}")
    for p in moved:
        print(f"  seed {p['seed']}, {p['size'][0]:g} x {p['size'][1]:g} in, {p['picture']}: "
              f"corner {p['off_mm']:.2f} mm off, doubts {len(p['doubts'])}")
    for limit in (0.25, 0.5, 1.0):
        print(f"prints without a doubt and a corner more than {limit} mm off: "
              f"{sum(p['off_mm'] > limit for p in without)}")
    print(f"prints without a doubt and with wrong warnings: "
          f"{sum(not p['warnings_right'] for p in without)}")
    worst = max(without, key=lambda p: p["off_mm"], default=None)
    if worst is not None:
        print(f"largest corner error without a doubt: {worst['off_mm']:.2f} mm "
              f"(seed {worst['seed']}, {worst['picture']})")


if __name__ == "__main__":
    main()
