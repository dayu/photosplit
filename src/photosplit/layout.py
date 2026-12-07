"""Recover edge-to-edge prints in two stepped stacks.

Paired rounded corners locate physical joins independently of the picture content.
Photographic seam measurements also support square or clipped corners in the
recurring three-landscape/two-portrait arrangement. The step in the exposed scanner lid
below the shorter stack anchors the layout and distinguishes its orientation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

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
    return _straight_edge(x, y, end - start, height)


def _straight_edge(x, y, length, transverse_size):
    # Median slopes tolerate picture highlights that match the lid locally.
    i, j = np.triu_indices(len(x), 1)
    long = x[j] - x[i] > .25 * length
    slope = np.median((y[j[long]] - y[i[long]]) / (x[j[long]] - x[i[long]]))
    line = _Line(slope, np.median(y - slope * x))
    tolerance = max(1.5, .002 * transverse_size)
    if abs(slope) > .045 or (np.abs(y - line.at(x)) <= tolerance).mean() < .75:
        return None
    return line


def _wide_lid_band(samples, max_width):
    glass = samples.mean(axis=0) >= .75
    radius = len(glass) // 2
    runs = np.flatnonzero(np.diff(np.r_[False, glass, False])).reshape(-1, 2)
    return any(end - start >= max_width and start <= radius + max_width // 2
               and end >= radius - max_width // 2 for start, end in runs)


def _gutter_edges(exposed, lid_color, start, end, divider):
    """Return the two paper edges, a shared seam, or None for a wider gutter."""
    w = exposed.shape[1]
    ys = _sample_positions(start, end)
    max_width = max(3, round(.025 * w))
    radius = 2 * max_width
    xs = np.rint(divider.at(ys + .5)).astype(int)[:, None] + np.arange(-radius, radius + 1)
    # A recessed print can leave a wide pocket of glass enclosed by its
    # neighbors. Fitting a shared seam on either wall would include the
    # pocket in a crop. Check for this even if it cannot be traced to the shelf.
    if _wide_lid_band(lid_color[ys[:, None], xs], max_width):
        return None
    xs = xs[:, max_width:-max_width]
    strip = exposed[ys[:, None], xs]
    # Require a single, bounded run. Disconnected flecks of similar color
    # on opposite sides cannot establish two facing paper edges.
    left = strip.argmax(axis=1)
    right = strip.shape[1] - strip[:, ::-1].argmax(axis=1)
    span = right - left
    valid = ((strip.sum(axis=1) == span) & (left > 0) & (right < strip.shape[1])
             & (span >= max(2, .003 * w)) & (span < .025 * w))
    if valid.mean() >= .8:
        edges = [_straight_edge(ys[valid] + .5, xs[valid, 0] + side[valid], end - start, w)
                 for side in (left, right)]
        if all(edges):
            return edges
    return divider, divider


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


def _gutter_junction(exposed, before, after, side, join):
    """Does the gutter wall step or open into the proposed horizontal join?"""
    if before[0] is before[1] or after[0] is after[1]:
        return None
    walls = [_intersection(edges[side], join)[0] for edges in (before, after)]
    reach = max(2, round(.003 * exposed.shape[1]))
    if abs(walls[1] - walls[0]) > reach:
        return True
    middle = round(np.mean([_intersection(edge, join)[0] for edges in (before, after)
                            for edge in edges]))
    inside = round(max(walls) + reach if side else min(walls) - reach)
    low, high = sorted((middle, inside))
    y = round(join.at(inside))
    strip = exposed[y - reach:y + reach + 1, low:high + 1]
    if not exposed[y - reach:y + reach + 1, middle].any():
        return None
    return bool(strip.all(axis=1).any())


def _sheet_mask(image):
    h, w = image.shape[:2]
    # A broad, flat sample at the foot of the portrait stack supplies the lid
    # color. A skyline or a frame inside an ordinary print cannot anchor it alone.
    foot = np.s_[-max(2, round(h * .012)):, round(w * .67):round(w * .91)]
    patch = image[foot]
    lid = np.median(patch, axis=(0, 1))
    if lid.min() < 130 or (np.abs(patch - lid).max(axis=2) < 8).mean() < .95:
        return None
    drop = lid - image
    distance = np.abs(drop).max(axis=2)
    paper = distance > 13
    # A narrow channel between prints and glass shading at the rim must
    # connect to the exposed lid below the shorter stack.
    lid_color = distance <= 20
    _, labels = cv2.connectedComponents(lid_color.astype(np.uint8))
    shelf = np.bincount(labels[foot].ravel()).argmax()
    exposed = (labels == shelf) & (shelf != 0)

    # Allow modest, neutral darkening only along the glass rim. A pale
    # picture with the same color elsewhere must keep its outer edge.
    rim = max(2, round(.012 * min(h, w)))
    for band in (np.s_[:rim, :], np.s_[-rim:, :], np.s_[:, :rim], np.s_[:, -rim:]):
        delta = drop[band]
        shade = (delta.min(axis=2) >= 0) & (np.ptp(delta, axis=2) <= 6)
        paper[band] &= ~(shade & exposed[band])

    return paper, lid_color, exposed


def _stack_bounds(paper, image=None):
    h, w = paper.shape
    stacks = [(.02 * w, .54 * w, 3), (.66 * w, .96 * w, 2)]
    bounds = []
    for start, end, _ in stacks:
        top = _exterior(paper, start, end, False)
        bottom = _exterior(paper, start, end, True)
        if image is not None and (top is None or bottom is None):
            # A pale sheet can match the shelf in absolute color while its
            # edge still produces a continuous brightness step across the row.
            votes = _edge_votes(image).T
            limits = [(1, round(.04 * h)), (round((.95 if not bounds else .81) * h), h)]
            sides = [top, bottom]
            for k, (low, high) in enumerate(limits):
                if sides[k] is None:
                    y, profile = _projected_edge(votes, start, end, low, high)
                    if profile.max() > .16 and profile.max() > 2 * np.median(profile):
                        sides[k] = _Line(0, y)
            top, bottom = sides
        if top is None or bottom is None:
            return None
        bounds.append((top, bottom))
    left_end = bounds[0][1].at(.3 * w)
    right_end = bounds[1][1].at(.8 * w)
    if not (.95 * h < left_end and .81 * h < right_end < left_end - .02 * h):
        return None
    return stacks, bounds


def _row_candidates(image, stacks, bounds):
    h = image.shape[0]
    horizontal = _edge_votes(image)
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
    return rows


def _measure(image):
    h, w = image.shape[:2]
    mask = _sheet_mask(image)
    if mask is None:
        return None
    paper, lid_color, exposed = mask
    geometry = _stack_bounds(paper)
    if geometry is None:
        return None
    stacks, bounds = geometry
    rows = _row_candidates(image, stacks, bounds)
    if rows is None:
        return None
    vertical = _edge_votes(image.swapaxes(0, 1))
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
    previous = None
    for y0, y1 in zip(breaks, breaks[1:]):
        if y1 - y0 < .015 * h:
            continue
        if y0 >= rows[1][-1].at(divider_x):
            # A rounded outer corner can occupy much of this short span.
            # Measure the middle of the exposed edge against the preceding
            # divider, whose tilt was measured over the taller print.
            ys = _sample_positions(y0, y1)
            strip = paper[ys, round(.50 * w):round(.69 * w)]
            if previous is None or not strip.any(axis=1).all() or strip[:, -1].any():
                return None
            xs = round(.69 * w) - strip[:, ::-1].argmax(axis=1)
            shift = np.median(xs - previous.at(ys + .5))
            if abs(shift) > .012 * w:
                return None
            line = _Line(previous.slope, previous.intercept + shift)
            edges = (line, line)
        else:
            # Once a long segment locates the stack boundary, subsequent
            # segments can shift by the small stagger between print edges.
            expected = previous.at(y0) if previous else divider_x
            radius = (.017 if previous else .055) * w
            line = _separator(vertical, y0, y1, expected, radius)
            if line is None:
                return None
            edges = _gutter_edges(exposed, lid_color, y0, y1, line)
            if edges is None:
                return None
        previous = line
        segments.append((y0, y1, edges))

    quads = []
    for stack, sides in enumerate(rows):
        openings = set()
        for join in sides[1:-1]:
            y = join.at(divider_x)
            adjacent = [edges for y0, y1, edges in segments if y0 == y or y1 == y]
            if len(adjacent) == 2:
                openings.add(_gutter_junction(exposed, *adjacent, stack, join))
        # Along the same stack, a wall that continues straight through a
        # picture line contradicts using the rounded or staggered junction
        # elsewhere as evidence for a matching split here.
        if True in openings and False in openings:
            return None
        for upper, lower in zip(sides, sides[1:]):
            top, bottom = upper.at(divider_x), lower.at(divider_x)
            outside = _exterior(paper.T, top, bottom, bool(stack))
            inner = [(y0, y1, edges[stack]) for y0, y1, edges in segments
                     if y0 >= top and y1 <= bottom]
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
    return np.array(quads) if _covers_material(quads, paper) else None


def _covers_material(quads, paper):
    h, w = paper.shape
    covered = np.zeros((h, w), np.uint8)
    for quad in quads:
        cv2.fillConvexPoly(covered, np.rint(quad).astype(np.int32), 1)
    margin = max(3, round(.012 * w) | 1)
    extra = paper & (cv2.dilate(covered, np.ones((margin, margin), np.uint8)) == 0)
    return extra.sum() <= .001 * h * w


def _wall_openings(lid, wall, inward, top, bottom):
    """Find short lid wedges that taper into paper at a stack wall."""
    h, w = lid.shape
    ys = np.arange(max(0, int(top)), min(h, int(bottom)))
    offsets = np.arange(2, max(5, round(.025 * w)))
    xs = np.floor(wall.at(ys + .5)[:, None] + inward * offsets).astype(int)
    strip = lid[ys[:, None], np.clip(xs, 0, w - 1)]
    depth = np.logical_and.accumulate(strip, axis=1).sum(axis=1)
    runs = np.flatnonzero(np.diff(np.r_[False, depth > 0, False])).reshape(-1, 2)
    peaks = []
    for a, b in runs:
        if a < len(offsets) or len(ys) - b < len(offsets) or not 2 <= b - a <= 2 * len(offsets):
            continue
        peak = depth[a:b].max()
        if peak < max(3, .003 * w) or peak == len(offsets):
            continue
        # A flat white stripe has parallel sides. Rounded corners enclose
        # a taper whose deepest point is near the middle of the opening.
        at_peak = np.flatnonzero(depth[a:b] == peak)
        center = (at_peak[0] + at_peak[-1] + 1) / 2
        if (.2 * (b - a) <= center <= .8 * (b - a)
                and min(depth[a], depth[b - 1]) < peak):
            peaks.append(ys[a] + center)
    return peaks


def _rounded_stacks(image):
    """Measure rows independently in two columns with a visible step at the foot."""
    h, w = image.shape[:2]
    mask = _sheet_mask(image)
    if mask is None:
        return None
    paper, lid_color, exposed = mask
    geometry = _stack_bounds(paper)
    if geometry is None:
        return None
    _, bounds = geometry
    short = bounds[1][1].at(.8 * w)
    tall = bounds[0][1].at(.3 * w)
    # Below the shorter column, the facing side of the taller one is exposed.
    ys = _sample_positions(short + .15 * (tall - short), tall - .15 * (tall - short))
    strip = paper[ys, :]
    if not strip.any(axis=1).all():
        return None
    xs = w - strip[:, ::-1].argmax(axis=1)
    divider = _straight_edge(ys + .5, xs, ys[-1] - ys[0], w)
    if divider is None or not all(.28 * w < divider.at(y) < .72 * w for y in (0, h)):
        return None
    start = max(top.at(divider.at(0)) for top, _ in bounds)
    inside = _gutter_edges(exposed, lid_color, start, short, divider)
    if inside is None:
        return None
    gutter = inside[0] is not inside[1]
    quads = []
    complete = True
    for i, (top, bottom) in enumerate(bounds):
        outside = _exterior(paper.T, top.at(divider.at(0)), bottom.at(divider.at(h)), bool(i))
        if outside is None:
            return None
        walls = (inside[i], outside) if i else (outside, inside[i])
        ends = [_wall_openings(lid_color, wall, inward, _intersection(wall, top)[1],
                               _intersection(wall, bottom)[1])
                for wall, inward in zip(walls, (1, -1))]
        joins = [top]
        for a, b in zip(*ends):
            left, right = walls[0].at(a), walls[1].at(b)
            slope = (b - a) / (right - left)
            if abs(slope) <= .045:
                joins.append(_Line(slope, a - left * slope))
        if not (len(joins) - 1 == len(ends[0]) == len(ends[1]) and len(joins) > 1):
            # A measured gutter still separates the two columns when this
            # column has ambiguous endpoints. Keep it whole and doubtful.
            if not gutter:
                return None
            complete = False
            joins = [top]
        joins.append(bottom)
        for upper, lower in zip(joins, joins[1:]):
            quad = np.array([_intersection(walls[0], upper), _intersection(walls[1], upper),
                             _intersection(walls[1], lower), _intersection(walls[0], lower)])
            if (quad[2:, 1].min() - quad[:2, 1].max()) < .12 * h:
                return None
            quads.append(quad)
    if _covers_material(quads, paper):
        return np.array(quads), complete
    return None


def _small_image(pixels, width):
    h, w = pixels.shape[:2]
    image = cv2.resize(pixels, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = image[:, :, None]
    return image.astype(np.float32) / (257 if pixels.dtype == np.uint16 else 1)


def _layout_views(pixels, pixel_height):
    h, w = pixels.shape[:2]
    if pixel_height <= 0:
        return
    transpose = h * pixel_height < w
    upright = pixels.swapaxes(0, 1) if transpose else pixels
    height, width = upright.shape[:2]
    physical_ratio = (w / (h * pixel_height)) if transpose else (h * pixel_height / w)
    if not (1.08 < physical_ratio < 1.5 and .75 < height / width < 2 and min(height, width) >= 320):
        return
    coarse = _small_image(upright, min(440, width // 2))
    for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        yield upright, coarse[::dy, ::dx], (dx, dy, transpose, w, h)


def rounded_layout(pixels, pixel_height):
    """Return measured quads and whether every stack had paired row openings."""
    for upright, oriented, transform in _layout_views(pixels, pixel_height):
        mask = _sheet_mask(oriented)
        if mask is None or _stack_bounds(mask[0]) is None:
            continue
        dx, dy = transform[:2]
        width = upright.shape[1]
        # Require the same physical openings at two distinct resolutions.
        medium = _small_image(upright, min(850, round(.75 * min(1280, width))))[::dy, ::dx]
        rough = _rounded_stacks(medium)
        if rough is None:
            continue
        fine = _small_image(upright, min(1280, width))[::dy, ::dx]
        precise = _rounded_stacks(fine)
        if precise is None:
            continue
        quads, complete = precise
        approx, rough_complete = rough
        if quads.shape != approx.shape or complete != rough_complete:
            continue
        quads /= (fine.shape[1], fine.shape[0])
        approx /= (medium.shape[1], medium.shape[0])
        if np.abs(quads - approx).max() < .004:
            return _scan_coordinates(quads, *transform), complete
    return None


def touching_layout(pixels: np.ndarray, pixel_height: float) -> np.ndarray | None:
    """Locate the recurring five-print pattern using photographic seam evidence."""
    for upright, oriented, transform in _layout_views(pixels, pixel_height):
        dx, dy = transform[:2]
        width = upright.shape[1]
        rough = _measure(oriented)
        if rough is None:
            continue
        fine = _small_image(upright, min(1280, width))
        quads = _measure(fine[::dy, ::dx])
        if quads is None:
            continue
        quads /= (fine.shape[1], fine.shape[0])
        rough /= (oriented.shape[1], oriented.shape[0])
        if np.abs(rough - quads).max() > .009:
            continue
        # Independently measured facing edges must describe a single narrow
        # divider even where the two stacks meet at different heights.
        divider = np.concatenate((quads[:3, [1, 2], 0], quads[3:, [0, 3], 0]))
        if np.ptp(divider) > .026:
            continue
        quads = _scan_coordinates(quads, *transform)
        physical = quads * (1, pixel_height)
        sides = np.linalg.norm(np.roll(physical, -1, axis=1) - physical, axis=2)
        sizes = np.sort((sides[:, :2] + sides[:, 2:]) / 2, axis=1)
        ratios = sizes[:, 1] / sizes[:, 0]
        if (np.all((1.23 < ratios) & (ratios < 1.73))
                and np.all(sizes.max(axis=0) < 1.18 * sizes.min(axis=0))):
            return quads
    return None


def _projected_edge(votes, start, end, low, high):
    positions = _sample_positions(start, end)
    profile = votes[positions, low:high].mean(axis=0)
    return low + int(profile.argmax()), profile


def _facing_edges(image, votes, start, end, divider, lid):
    """Find one common edge or the two walls of a narrow glass strip."""
    width = image.shape[1]
    low, high = (round(divider + offset * width) for offset in (-.026, .026))
    peak, profile = _projected_edge(votes, start, end, low, high)
    if profile.max() < .10:
        return None
    ys = _sample_positions(start, end)
    peaks = np.flatnonzero((profile[1:-1] >= profile[:-2]) & (profile[1:-1] >= profile[2:])
                           & (profile[1:-1] > .12)) + 1
    best = 0
    edges = (peak, peak)
    for i, j in combinations(peaks, 2):
        if j - i < 3:
            continue
        strip = image[ys, low + i + 1:low + j - 1]
        if ((np.abs(strip - lid).max(axis=2) <= 10).mean() < .96
                or np.median(np.ptp(strip, axis=1).max(axis=1)) > 3):
            continue
        if j - i > .02 * width:
            return None
        score = min(profile[i], profile[j])
        if score > best:
            best, edges = score, (low + i, low + j)
    return edges


def _corner_contrast(image, x, y, inward, vertical, lid, shifts):
    """Compare glass at a rounded tip with paper farther in along both axes."""
    width = image.shape[1]
    radii = np.geomspace(max(5, .003 * width), .023 * width, 10)[None, :, None]
    u, v = np.meshgrid(np.linspace(.10, .23, 3), np.linspace(.10, .23, 3))
    u, v = radii * u.ravel(), radii * v.ravel()

    def sample(across, along):
        xs = np.clip(np.floor(x + inward * across).astype(int), 0, width - 1)
        ys = np.clip(np.floor(y + shifts[:, None, None] + vertical * along).astype(int),
                     0, len(image) - 1)
        return image[ys, xs]

    tip = sample(u, v)
    color = np.median(tip, axis=2, keepdims=True)
    variation = np.quantile(np.abs(tip - color).max(axis=3), .85, axis=2)
    contrasts = [np.quantile(np.abs(samples - color).max(axis=3), .25, axis=2)
                 for samples in (sample(u + .68 * radii, v), sample(u, v + .68 * radii))]
    score = np.minimum(*contrasts) / (1.5 + variation)
    score[(variation > 4) | (np.abs(color - lid).max(axis=(2, 3)) > 12)] = 0
    return score.max(axis=1)


def _continuous_sheet(image, sides, walls, start, stop, lid, shifts):
    """Look for four rounded outer corners and solid paper through each disputed seam."""
    width = image.shape[1]
    insets = np.linspace(.001, .0025, 3) * width
    for side, inward in enumerate((1, -1)):
        for index, edge, vertical in ((start, start, 1), (stop - 1, stop, -1)):
            x = walls[index][side]
            scores = _corner_contrast(image, x, sides[edge].at(x), inward, vertical, lid, shifts)
            if scores.max() < 3:
                return False
        for j in range(start + 1, stop):
            x = walls[j][side]
            if abs(x - walls[j - 1][side]) > .0015 * width:
                return False
            xs = np.clip(np.floor(x + inward * insets).astype(int), 0, width - 1)
            ys = np.clip(np.floor(sides[j].at(x) + shifts).astype(int), 0, len(image) - 1)
            strip = image[ys[:, None], xs]
            # At every row through the proposed opening the side still shows
            # paper, including the area a matching rounded corner would expose.
            if np.median(np.abs(strip - lid).max(axis=2), axis=1).min() <= 14:
                return False
    return True


def _guided_rows(image, sides, walls, lid):
    """Check proposed cuts at opposing walls. Join adjacent panels when the cut lacks support."""
    width = image.shape[1]
    shifts = np.arange(-round(.005 * width), round(.005 * width) + 1)
    kept = [0]
    for j, line in enumerate(sides[1:-1]):
        steps = np.subtract(walls[j + 1], walls[j])
        # A shift of both walls in the same direction exposes two physical corners.
        stagger = ((steps[0] * steps[1] > 0) and np.min(np.abs(steps)) >= max(2, .0015 * width)
                   and abs(steps[0] - steps[1]) < .002 * width)
        if not stagger:
            evidence = []
            for side, inward in enumerate((1, -1)):
                corners = []
                for k, vertical in enumerate((-1, 1)):
                    x = walls[j + k][side]
                    corners.append(_corner_contrast(image, x, line.at(x), inward, vertical,
                                                    lid, shifts))
                evidence.append(np.maximum(*corners))
            if np.minimum(*evidence).max() < 3:
                continue
        kept.append(j + 1)
    if len(kept) == 1:
        return None
    kept.append(len(walls))
    merged = [(a, b) for a, b in zip(kept, kept[1:]) if b > a + 1]
    continuous = [_continuous_sheet(image, sides, walls, a, b, lid, shifts) for a, b in merged]
    return _stack_quads(sides, walls, kept), np.diff(kept) > 1, continuous


def _stack_quads(sides, walls, kept):
    quads = []
    for a, b in zip(kept, kept[1:]):
        left = min(w[0] for w in walls[a:b])
        right = max(w[1] for w in walls[a:b])
        quads.append([(left, sides[a].at(left)), (right, sides[a].at(right)),
                      (right, sides[b].at(right)), (left, sides[b].at(left))])
    return quads


def _row_positions(stacks, rows, height):
    return np.array([line.at((left + right) / 2) / height
                     for (left, right, _), sides in zip(stacks, rows) for line in sides])


def _size_guided_fit(image, pixel_height, coarse_rows=None):
    h, w = image.shape[:2]
    mask = _sheet_mask(image)
    if mask is None:
        return None
    paper = mask[0]
    geometry = _stack_bounds(paper, image)
    if geometry is None:
        return None
    stacks, bounds = geometry
    votes = _edge_votes(image.swapaxes(0, 1)).T
    short, tall = (bounds[i][1].at(w * x) for i, x in ((1, .8), (0, .3)))
    # The column widths should resemble the opposite stack's row heights
    # after a quarter turn. Anchor the resulting divider estimate on the shelf.
    heights = [(bottom.at(w * x) - top.at(w * x)) / n
               for (top, bottom), x, (_, _, n) in zip(bounds, (.3, .8), stacks)]
    expected = w * heights[1] / sum(heights)
    divider, shelf = _projected_edge(votes, short, tall, round(expected - .075 * w),
                                     round(expected + .075 * w))
    if shelf.max() < .15:
        return None
    rows = _row_candidates(image, stacks, bounds)
    if rows is None or any(abs(line.slope) > .006 for row in rows for line in row):
        return None
    if coarse_rows is not None and np.max(abs(_row_positions(stacks, rows, h) - coarse_rows)) > .009:
        return None
    lid = np.median(image[-max(2, round(.012 * h)):, round(.67 * w):round(.91 * w)], axis=(0, 1))
    breaks = sorted({line.at(divider) for row in rows for line in row})
    segments = []
    for a, b in zip(breaks, breaks[1:]):
        if b - a < .015 * h:
            continue
        edges = (divider, divider)
        if a < rows[1][-1].at(divider):
            edges = _facing_edges(image, votes, a, b, divider, lid)
        if edges is None:
            return None
        if coarse_rows is not None and a < rows[1][-1].at(divider):
            # A recessed print can expose glass wider than a plausible seam.
            ys = _sample_positions(a, b)
            limit = max(3, round(.025 * w))
            for wall in set(edges):
                xs = wall + np.arange(-2 * limit, 2 * limit + 1)
                samples = image[ys[:, None], xs]
                if _wide_lid_band(np.abs(samples - lid).max(axis=2) <= 5, limit):
                    return None
        segments.append((a, b, edges))
    dimensions, all_walls = [], []
    for i, sides in enumerate(rows):
        walls = []
        low, high = (round(.95 * w), w) if i else (1, round(.05 * w))
        for top, bottom in zip(sides, sides[1:]):
            a, b = top.at(divider), bottom.at(divider)
            outer, profile = _projected_edge(votes, a, b, low, high)
            rim = _exterior(paper.T, a, b, bool(i))
            if rim is not None and abs(rim.at((a + b) / 2) - (w if i else 0)) < 1.5:
                outer = w if i else 0
            elif profile.max() < .10:
                return None
            inner = [edges[i] for start, end, edges in segments if a <= start and end <= b]
            if not inner or np.ptp(inner) > .008 * w:
                return None
            inside = np.median(inner)
            left, right = (inside, outer) if i else (outer, inside)
            width, height = right - left, (b - a) * pixel_height
            short_side, long_side = (width, height) if i else (height, width)
            if not 1.15 * short_side < long_side < 1.8 * short_side:
                return None
            dimensions.append((short_side, long_side))
            walls.append((left, right))
        all_walls.append(walls)
    sizes = np.asarray(dimensions)
    if np.any(sizes.max(axis=0) > 1.25 * sizes.min(axis=0)):
        return None
    quads, possible_joins, continuous = [], [], []
    for sides, walls in zip(rows, all_walls):
        if coarse_rows is not None:
            quads.extend(_stack_quads(sides, walls, range(len(sides))))
            possible_joins.extend([False] * len(walls))
            continue
        stack = _guided_rows(image, sides, walls, lid)
        if stack is None:
            return None
        parts, joined, through = stack
        continuous.extend(through)
        quads.extend(parts)
        possible_joins.extend(joined)
    if _covers_material(quads, paper):
        return np.asarray(quads), possible_joins, bool(continuous) and all(continuous)
    return None


def size_guided_layout(pixels, pixel_height, *, infer_seams=False):
    """Fit similarly sized landscape and portrait panels, then check the proposed seams."""
    for upright, oriented, transform in _layout_views(pixels, pixel_height):
        mask = _sheet_mask(oriented)
        geometry = _stack_bounds(mask[0], oriented) if mask is not None else None
        if geometry is None:
            continue
        coarse_rows = None
        if infer_seams:
            rows = _row_candidates(oriented, *geometry)
            if rows is None:
                continue
            coarse_rows = _row_positions(geometry[0], rows, len(oriented))
        dx, dy, transpose = transform[:3]
        image = _small_image(upright, min(1600, upright.shape[1]))[::dy, ::dx]
        measured = _size_guided_fit(image, 1 / pixel_height if transpose else pixel_height,
                                    coarse_rows)
        if measured is not None:
            quads, possible_joins, continuous = measured
            quads /= (image.shape[1], image.shape[0])
            return _scan_coordinates(quads, *transform), possible_joins, continuous
    return None


def _scan_coordinates(quads, dx, dy, transpose, w, h):
    if dx < 0:
        quads[:, :, 0] = 1 - quads[:, :, 0]
    if dy < 0:
        quads[:, :, 1] = 1 - quads[:, :, 1]
    if transpose:
        quads = quads[:, :, ::-1]
    return quads * (w, h)
