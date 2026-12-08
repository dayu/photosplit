"""Replay the paired 600 DPI checks from the repo root.

.venv/bin/python tools/compare_capture.py
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from judge import judge
from photosplit.batch_layout import BatchLayout
from photosplit.detect import detect_photos
from synth import PhotoSpec, make_scan

DPI = 600
SEEDS = (1801, 1802, 1803)
PAIR_SIZES = ((3.5, 5), (2.5, 4))
HEADER = ("family", "pair_index", "seed", "gap_mm_or_lid_level", "mode", "found",
          "verdict", "silent_error", "any_doubt", "lost_mm", "extra_mm")


def reference_layout(width, height):
    # A different scan with different print interiors and a visible 3 mm gap.
    specs = [
        PhotoSpec((.5 + width / 2, .5 + height / 2), (width, height), picture="sky"),
        PhotoSpec((.5 + width + 3 / 25.4 + 1.75, .5 + height / 2), (3.5, height), picture="scene"),
    ]
    image, truth = make_scan(specs, (1.2 + width + 3.5, 1 + height), dpi=DPI,
                             seed=19333, shadow=False)
    found = detect_photos(image, DPI)
    verdict = judge(found.photos, found.doubts, [p.corners() for p in truth], image.shape, DPI / 25.4)
    assert len(found.photos) == 2 and verdict.kind == "right"
    return BatchLayout.from_photos(found.photos, dpi=DPI)


def run(case):
    family, pair_index, seed, setting = case
    layouts = {"auto": None}
    if family == "gap":
        width, height = PAIR_SIZES[pair_index]
        specs = [
            PhotoSpec((.4 + width / 2, .4 + height / 2), (width, height), picture="scene"),
            PhotoSpec((.4 + width + setting / 25.4 + 1.75, .4 + height / 2),
                      (3.5, height), picture="dark"),
        ]
        image, truth = make_scan(specs, (1 + width + 3.5, .8 + height),
                                 dpi=DPI, seed=seed, shadow=False)
        if setting == 0:
            layouts["reviewed"] = reference_layout(width, height)
    else:
        width, height = 4 + 4 / 25.4, 6 + 4 / 25.4
        spec = PhotoSpec((.4 + width / 2, .4 + height / 2), (width, height),
                         picture="scene", white_border_inches=2 / 25.4)
        image, truth = make_scan([spec], (.8 + width, .8 + height),
                                 dpi=DPI, seed=seed, shadow=False, lid_level=setting)
    rows = []
    for mode, layout in layouts.items():
        result = detect_photos(image, DPI, layout=layout)
        verdict = judge(result.photos, result.doubts, [b.corners() for b in truth],
                        image.shape, DPI / 25.4)
        rows.append((*case, mode, len(result.photos), verdict.kind, verdict.silent, result.doubtful,
                     round(verdict.lost_px * 25.4 / DPI, 3), round(verdict.extra_px * 25.4 / DPI, 3)))
    return rows


if __name__ == "__main__":
    pairs = product(["gap"], range(2), SEEDS, (0, .13, 1, 3))
    borders = product(["border"], [0], SEEDS, (250, 236, 208))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for rows in pool.map(run, [*pairs, *borders]):
            writer.writerows(rows)
