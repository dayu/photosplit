"""Compare endpoint rules and a small CPU classifier on the paired pilot scans.

Run from the repository root with .venv/bin/python tools/compare_pilot.py METHOD.
The model is an experiment. Each run temporarily substitutes one seam decision in
the full detector, keeping the same crop reconciliation and independent judge.
"""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from photosplit import detect, layout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from judge import judge  # noqa: E402
from test_packed_pilot import (  # noqa: E402
    DPI, SOURCES, crop_comparison, packed_stress_scan, picture_interiors, pilot_scan, stress_pictures,
)


def train_filter():
    """Fit a ridge classifier to simulated paper endpoints with separate picture donors."""
    rng = np.random.default_rng(7103)
    files = sorted((ROOT / "samples" / "photos").glob("*.jpg"))
    textures = []
    for path in files:
        with Image.open(path) as picture:
            textures.append(np.asarray(picture.convert("RGB").resize((96, 96))).astype(float))
    # Coordinates run along (y) and into (x) the sheet at a reference width of 850.
    y, x = np.mgrid[-8:9, 0:12]
    examples = []
    labels = []
    for i in range(3200):
        texture = textures[i % len(textures)]
        row, column = rng.integers(0, 76, size=2)
        face = texture[row:row + 17, column:column + 12]
        glass = np.abs(face - rng.uniform(229, 246)).max(axis=2) <= 20
        radius = rng.uniform(7, 18)
        dx = x + rng.uniform(-.8, 1.6)
        dy = y + rng.uniform(-1, 1)
        kind = i % 8
        if kind == 3:  # Nearby offset, outside the central opening.
            dy = dy + rng.choice((-1, 1)) * rng.uniform(5, 11)
        if kind <= 4:
            distance = np.abs(dy)
            opening = ((dx < radius) & (distance < radius)
                       & ((radius - dx)**2 + (radius - distance)**2 > radius**2))
            if kind == 4:  # A single curved corner.
                opening &= dy > 0
            glass |= opening
        elif kind == 5:  # A light straight line on a photograph.
            glass |= np.abs(dy) < rng.uniform(1, 4)
        elif kind == 6:  # Bright band along the paper edge.
            glass |= dx < rng.uniform(2, 7)
        examples.append(np.r_[glass.ravel(), 1.])
        labels.append(1 if kind <= 2 else -1)
    features = np.asarray(examples)
    weights = np.linalg.solve(features.T @ features + 10 * np.eye(features.shape[1]),
                              features.T @ labels).astype(np.float32)
    return weights[:-1].reshape(y.shape), weights[-1]


def learned_openings(lid, wall, inward, top, bottom, kernel, bias):
    """Scan each candidate wall for a learned two-corner pattern at any row."""
    h, w = lid.shape
    scale = w / 850
    rows = np.arange(max(0, int(top)), min(h, int(bottom)))
    offsets = np.arange(max(1, round(kernel.shape[1] * scale))) + .5
    xs = np.floor(wall.at(rows + .5)[:, None] + inward * offsets).astype(int)
    strip = lid[rows[:, None], np.clip(xs, 0, w - 1)].astype(np.float32)
    normalized = cv2.resize(strip, (kernel.shape[1], max(1, round(len(rows) / scale))),
                            interpolation=cv2.INTER_AREA)
    if len(normalized) < len(kernel):
        return []
    scores = cv2.matchTemplate(normalized, kernel, cv2.TM_CCORR).ravel() + bias
    runs = np.flatnonzero(np.diff(np.r_[False, scores > 0, False])).reshape(-1, 2)
    return [rows[0] + (a + scores[a:b].argmax() + len(kernel) / 2) * len(rows) / len(normalized)
            for a, b in runs if a > 12 and b < len(scores) - 12]


def stress_scans():
    """A second layout with unseen interiors, altered row lengths and an optional paper offset."""
    dpi = 320
    pictures = stress_pictures(dpi)
    for radius in (0, 1.25, 3.25):
        for gap in (0, 1.4):
            for stagger in (0, .6):
                for count in (4, 5):
                    key = (radius, gap, stagger, count)
                    yield key, dpi, packed_stress_scan(pictures, dpi, *key)


def layout_variants():
    """Matched four/five-sheet layouts with new donors, sizes, offsets and orientation."""
    from synth import PhotoSpec, fit_picture, make_scan

    groups = [
        (("highkey_hepburn", "lines_brick_facade", "fog_huon_sailboat", "oldprint_valdemarsvik",
          "pano_wilder_kaiser"), (131, 132, 251, 252), 4.83, 3.64),
        (("fog_landscape", "lines_white_church", "handcolor_smiling_woman", "highkey_indriati",
          "sepia_eisenhower_farm"), (483, 484), 4.90, 3.58),
    ]
    dpi = 285
    for names, seeds, landscape, portrait in groups:
        faces = []
        for name in names:
            with Image.open(ROOT / "samples" / "photos" / "varied" / f"{name}.jpg") as source:
                faces.append(np.asarray(source.convert("RGB")))
        for seed in seeds:
            rng = np.random.default_rng(seed)
            gap = rng.uniform(.3, 1.7) / 25.4
            offset = rng.uniform(-.5, .5) / 25.4
            heights = np.array([3.48, 3.32, 3.67]) + rng.uniform(-.06, .06, 3)
            tops = np.r_[.045, .045 + np.cumsum(heights)]
            right = landscape + .045 + gap
            first = rng.uniform(4.75, 5.05)
            radius = rng.uniform(1.6, 3.1)
            pair = np.concatenate([fit_picture(f, round(landscape * dpi), round(h * dpi))
                                   for f, h in zip(faces[:2], heights[:2])])
            for sheets in (4, 5):
                shapes = [(.045, tops[i], landscape, heights[i], faces[i]) for i in (0, 1)]
                if sheets == 4:
                    shapes = [(.045, tops[0], landscape, sum(heights[:2]), pair)]
                shapes += [(.045 + offset, tops[2], landscape, heights[2], faces[2]),
                           (right, .045, portrait, first, faces[3]),
                           (right - offset, .045 + first, portrait, 9.87 - first, faces[4])]
                specs = [PhotoSpec((x + w / 2, y + h / 2), (w, h), picture=face,
                                   corner_radius_mm=radius) for x, y, w, h, face in shapes]
                pixels, truth = make_scan(specs, canvas_inches=(8.7, 10.63), dpi=dpi,
                                          seed=seed, shadow=False)
                width = pixels.shape[1]
                if seed % 2:
                    pixels = np.rot90(pixels).copy()
                    truth = [replace(b, center=(b.center[1], width - b.center[0]),
                                     width=b.height, height=b.width) for b in truth]
                else:
                    pixels = pixels[:, ::-1].copy()
                    truth = [replace(b, center=(width - b.center[0], b.center[1])) for b in truth]
                yield (seed, sheets), dpi, (pixels, truth)


def pilot_scans(donors):
    for donor in donors:
        faces = picture_interiors(donor)
        for gap in (0, 2):
            for count in (4, 5):
                yield (donor, gap, count), DPI, pilot_scan(faces, gap, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("legacy", "gutter", "corners", "classifier", "combined",
                                           "guided", "common"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--donor", type=int, choices=SOURCES)
    group.add_argument("--stress", action="store_true", help="use the 24 independent public-texture cases")
    group.add_argument("--layout-variants", action="store_true", help="rotate or mirror 12 new layouts")
    parser.add_argument("--errors", type=Path, help="save failed crops in red beside expected sheets")
    args = parser.parse_args()
    if args.errors:
        args.errors.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    rules = layout._wall_openings
    with ExitStack() as overrides:
        if args.method == "guided":
            def physical_seams(pixels, pixel_height, *, infer_seams=False):
                if infer_seams:
                    return None
                return layout.size_guided_layout(pixels, pixel_height)

            overrides.enter_context(patch.object(detect, "size_guided_layout", physical_seams))
        elif args.method != "common":
            overrides.enter_context(patch.object(detect, "size_guided_layout", return_value=None))
        if args.method == "legacy":
            overrides.enter_context(patch.object(detect, "rounded_layout", return_value=None))
        elif args.method == "gutter":
            overrides.enter_context(patch.object(layout, "_wall_openings", return_value=[]))
        elif args.method in ("classifier", "combined"):
            kernel, bias = train_filter()

            def openings(lid, wall, inward, top, bottom):
                inputs = lid, wall, inward, top, bottom
                found = learned_openings(*inputs, kernel, bias)
                if args.method == "classifier":
                    return found
                return [y for y in rules(*inputs)
                        if any(abs(y - other) < .004 * lid.shape[1] for other in found)]

            overrides.enter_context(patch.object(layout, "_wall_openings", openings))
        if args.layout_variants:
            cases = layout_variants()
        elif args.stress:
            cases = stress_scans()
        else:
            cases = pilot_scans([args.donor] if args.donor else SOURCES)
        for key, dpi, (pixels, truth) in cases:
            result = detect.detect_photos(pixels, None)
            verdict = judge(result.photos, result.doubts, [p.corners() for p in truth],
                            pixels.shape, 1.5 * dpi / 25.4)
            if args.errors and (verdict.kind != "right" or len(result.photos) != len(truth)):
                case = "-".join(map(str, key))
                preview = args.errors / f"{args.method}-{case}-{verdict.kind}.jpg"
                crop_comparison(pixels, result, truth, verdict).save(preview, quality=90)
            print(args.method, *key, len(result.photos), verdict.kind,
                  f"{verdict.lost_px * 25.4 / dpi:.3f}",
                  f"{verdict.extra_px * 25.4 / dpi:.3f}", flush=True)



if __name__ == "__main__":
    main()
