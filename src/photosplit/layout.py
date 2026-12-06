"""Recover edge-to-edge prints using the recurring three-landscape/two-portrait layout.

The layout describes topology and approximate proportions. Every interior side
has to be measured in the current scan. The step in the exposed scanner lid
below the shorter stack anchors the layout and distinguishes its orientation.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class _Line:
    # Transverse position = slope * longitudinal position + intercept.
    slope: float
    intercept: float

    def at(self, position):
        return self.slope * position + self.intercept


def _sample_positions(start, end):
    # Ignore intersections and rounded corners at both ends.
    return np.unique(np.linspace(start + .08 * (end - start),
                                 end - .08 * (end - start), 96).astype(int))


def _exterior(paper, start, end, far):
    """Fit the first transition from the exposed lid, or the scan boundary."""
    height = paper.shape[0]
    xs = _sample_positions(start, end)
    samples = paper[::-1] if far else paper
    strips = samples[:max(2, round(.20 * height)), xs]
    consecutive = strips[1:] & strips[:-1]
    depth = consecutive.argmax(axis=0)
    valid = consecutive.any(axis=0)
    if valid.mean() < .8:
        return None
    x = xs[valid] + .5
    y = height - depth[valid] if far else depth[valid]
    # Median slopes tolerate picture highlights that match the lid locally.
    i, j = np.triu_indices(len(x), 1)
    long = x[j] - x[i] > .25 * (end - start)
    slope = np.median((y[j[long]] - y[i[long]]) / (x[j[long]] - x[i[long]]))
    line = _Line(slope, np.median(y - slope * x))
    if abs(slope) > .045 or (np.abs(y - line.at(x)) <= 1.5).mean() < .75:
        return None
    return line


def _edge_votes(image):
    """Strength of a transverse RGB step relative to nearby picture texture."""
    # Row y votes for a boundary at coordinate y, between rows y-1 and y.
    delta = np.abs(np.diff(image, axis=0, prepend=image[:1])).max(axis=2)
    texture = cv2.blur(delta, (3, 13))
    return delta / (delta + 5 + texture)


def _separator(votes, start, end, expected, radius):
    """Bounded Hough search. Each sampled column gets at most one vote per line."""
    xs = _sample_positions(start, end)
    mid = (start + end) / 2
    positions = np.arange(round(expected - radius), round(expected + radius) + .5, .5)
    slopes = np.linspace(-.035, .035, max(9, round(.07 * (end - start)) | 1))
    # Vote along the full segment so a picture corner cannot drive the fit.
    best_score = 0
    best = None
    for slope in slopes:
        rows = np.rint(positions[:, None] + slope * (xs + .5 - mid)).astype(int)
        evidence = votes[rows, xs]
        # Prefer the near-axis orientation of this layout when an oblique
        # line inside a photograph gets a similar vote.
        scores = evidence.mean(axis=1) - .6 * abs(slope)
        index = scores.argmax()
        if scores[index] > best_score:
            best_score = scores[index]
            best = _Line(slope, positions[index] - slope * mid)
    if best is None:
        return None
    rows = np.rint(best.at(xs + .5)).astype(int)
    evidence = votes[rows, xs]
    nearby = np.median([votes[rows + shift, xs] for shift in (-6, -3, 3, 6)], axis=0)
    # A textured image can vote everywhere. The proposed line must stand
    # above parallel controls in at least three quarters of its length.
    sections = np.array_split(evidence - nearby, 4)
    if best_score < .49 or sum(part.mean() > .075 for part in sections) < 3:
        return None
    return best


def _intersection(vertical, horizontal):
    x = (vertical.intercept + vertical.slope * horizontal.intercept) / (
        1 - vertical.slope * horizontal.slope)
    return x, horizontal.at(x)


def _measure(image):
    h, w = image.shape[:2]
    # A broad, flat sample at the foot of the portrait stack supplies the lid
    # color. A skyline or a frame inside an ordinary print cannot anchor it alone.
    patch = image[-max(2, round(h * .012)):, round(w * .67):round(w * .91)]
    lid = np.median(patch, axis=(0, 1))
    if lid.min() < 130 or (np.abs(patch - lid).max(axis=2) < 8).mean() < .95:
        return None
    paper = np.abs(image - lid).max(axis=2) > 13
    stacks = [(.02 * w, .54 * w, 3), (.66 * w, .96 * w, 2)]
    bounds = []
    for start, end, _ in stacks:
        top = _exterior(paper, start, end, False)
        bottom = _exterior(paper, start, end, True)
        if top is None or bottom is None:
            return None
        bounds.append((top, bottom))
    left_end = bounds[0][1].at(.3 * w)
    right_end = bounds[1][1].at(.8 * w)
    if not (.95 * h < left_end and .81 * h < right_end < left_end - .02 * h):
        return None
    horizontal = _edge_votes(image)
    vertical = _edge_votes(image.swapaxes(0, 1))
    rows = []
    for (start, end, count), (top, bottom) in zip(stacks, bounds):
        middle = (start + end) / 2
        limits = np.linspace(top.at(middle), bottom.at(middle), count + 1)
        sides = [top]
        for predicted in limits[1:-1]:
            cut = _separator(horizontal, start, end, predicted, .06 * h)
            if cut is None:
                return None
            sides.append(cut)
        rows.append([*sides, bottom])

    # At each T junction a different pair of prints meets. Fitting across
    # the junction can shave off the protruding part of the wider print.
    # Learn the two column widths from this scan. A quarter-turned print
    # exchanges its long and short sides, so the measured row heights also
    # predict the proportion occupied by each column.
    row_heights = [np.median(np.diff([side.at((start + end) / 2) for side in sides]))
                   for (start, end, _), sides in zip(stacks, rows)]
    divider_x = w * row_heights[1] / sum(row_heights)
    breaks = sorted({side.at(divider_x) for sides in rows for side in sides})
    segments = []
    for y0, y1 in zip(breaks, breaks[1:]):
        if y1 - y0 < .015 * h:
            continue
        if y0 >= rows[1][-1].at(divider_x):
            # A rounded outer corner can occupy much of this short span.
            # Measure the middle of the exposed edge against the preceding
            # divider, whose tilt was measured over the taller print.
            ys = _sample_positions(y0, y1)
            strip = paper[ys, round(.50 * w):round(.69 * w)]
            if not segments or not strip.any(axis=1).all() or strip[:, -1].any():
                return None
            xs = round(.69 * w) - strip[:, ::-1].argmax(axis=1)
            previous = segments[-1][2]
            shift = np.median(xs - previous.at(ys + .5))
            if abs(shift) > .012 * w:
                return None
            line = _Line(previous.slope, previous.intercept + shift)
        else:
            # Once a long segment locates the stack boundary, subsequent
            # segments can shift by the small stagger between print edges.
            expected = segments[-1][2].at(y0) if segments else divider_x
            radius = (.017 if segments else .055) * w
            line = _separator(vertical, y0, y1, expected, radius)
        if line is None:
            return None
        segments.append((y0, y1, line))

    quads = []
    for stack, sides in enumerate(rows):
        for upper, lower in zip(sides, sides[1:]):
            top, bottom = upper.at(divider_x), lower.at(divider_x)
            outside = _exterior(paper.T, top, bottom, bool(stack))
            inner = [(y0, y1, line) for y0, y1, line in segments if y0 >= top and y1 <= bottom]
            if outside is None or not inner:
                return None
            points = [_intersection(outside, upper), _intersection(outside, lower),
                      _intersection(inner[0][2], upper), _intersection(inner[-1][2], lower)]
            for first, second in zip(inner, inner[1:]):
                for y, line in ((first[1], first[2]), (second[0], second[2])):
                    points.append((line.at(y), y))
            # Enclose the visible paper once, including both sides of a step.
            corners = cv2.boxPoints(cv2.minAreaRect(np.float32(points)))
            top_pair, bottom_pair = np.split(corners[np.argsort(corners[:, 1])], 2)
            quads.append([*top_pair[np.argsort(top_pair[:, 0])],
                          *bottom_pair[np.argsort(-bottom_pair[:, 0])]])

    # The short stack must leave real exposed lid. An extra object in the
    # proposed margin would be lost if the original crop were replaced.
    covered = np.zeros((h, w), np.uint8)
    for quad in quads:
        cv2.fillConvexPoly(covered, np.rint(quad).astype(np.int32), 1)
    margin = max(3, round(.012 * w) | 1)
    extra = paper & (cv2.dilate(covered, np.ones((margin, margin), np.uint8)) == 0)
    if extra.sum() > .001 * h * w:
        return None
    return np.array(quads)


def _small_image(pixels, width):
    h, w = pixels.shape[:2]
    image = cv2.resize(pixels, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = image[:, :, None]
    return image.astype(np.float32) / (257 if pixels.dtype == np.uint16 else 1)


def touching_layout(pixels: np.ndarray, pixel_height: float) -> np.ndarray | None:
    """Return five measured quads in scan coordinates or None on insufficient evidence."""
    h, w = pixels.shape[:2]
    if pixel_height <= 0:
        return None
    transpose = h * pixel_height < w
    upright = pixels.swapaxes(0, 1) if transpose else pixels
    height, width = upright.shape[:2]
    physical_ratio = (w / (h * pixel_height)) if transpose else (h * pixel_height / w)
    if not (1.08 < physical_ratio < 1.5 and .75 < height / width < 2 and min(height, width) >= 320):
        return None
    coarse = _small_image(upright, min(440, width // 2))
    for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        rough = _measure(coarse[::dy, ::dx])
        if rough is None:
            continue
        fine = _small_image(upright, min(1280, width))
        quads = _measure(fine[::dy, ::dx])
        if quads is None:
            continue
        quads /= (fine.shape[1], fine.shape[0])
        rough /= (coarse.shape[1], coarse.shape[0])
        if np.abs(rough - quads).max() > .009:
            continue
        # Independently measured facing edges must describe a single narrow
        # divider even where the two stacks meet at different heights.
        divider = np.concatenate((quads[:3, [1, 2], 0], quads[3:, [0, 3], 0]))
        if np.ptp(divider) > .026:
            continue
        if dx < 0:
            quads[:, :, 0] = 1 - quads[:, :, 0]
        if dy < 0:
            quads[:, :, 1] = 1 - quads[:, :, 1]
        if transpose:
            quads = quads[:, :, ::-1]
        quads *= (w, h)
        physical = quads * (1, pixel_height)
        sides = np.linalg.norm(np.roll(physical, -1, axis=1) - physical, axis=2)
        sizes = np.sort((sides[:, :2] + sides[:, 2:]) / 2, axis=1)
        ratios = sizes[:, 1] / sizes[:, 0]
        if (np.all((1.23 < ratios) & (ratios < 1.73))
                and np.all(sizes.max(axis=0) < 1.18 * sizes.min(axis=0))):
            return quads
    return None
