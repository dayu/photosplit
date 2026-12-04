"""Experimental gap-first detector. Independently draw the barriers before labeling any prints."""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from photosplit import detect as d
from photosplit.model import PhotoBox


@dataclass
class _LocalGapWedge:
    """A copy of detect._GapWedge for detectors that do not have it, so the
    prototype also runs against the baseline and merged detectors."""
    mouth: np.ndarray
    tip: np.ndarray
    reach: float
    tolerance: float

    def matching_pair(self, photos):
        edges = self.tip - self.mouth
        directions = edges / np.linalg.norm(edges, axis=1)[:, None]
        turn = np.linalg.norm(directions[0] - directions[1])
        matched = []
        for i in (0, 1):
            mid = (self.mouth[i] + self.tip[i]) / 2
            owners = []
            for index, box in enumerate(photos):
                for center, along, inward, length in d._side_frames(
                        box.center, box.width, box.height, box.angle):
                    if inward @ (self.mouth[i] - self.mouth[1 - i]) <= 0:
                        continue
                    if (abs(inward @ directions[i]) < turn / 3
                            and abs(inward @ (mid - center)) <= self.tolerance
                            and abs(along @ (mid - center)) <= length / 2):
                        owners.append(index)
                        break
            if len(owners) != 1:
                return []
            matched.extend(owners)
        return matched if matched[0] != matched[1] else []


GapWedge = getattr(d, "_GapWedge", _LocalGapWedge)


@dataclass
class Divider:
    start: np.ndarray
    end: np.ndarray
    # Maximum extrapolation at each end, in working pixels.
    reach: tuple[float, float]
    wedge: object = None


def measured_strips(lid, per_mm, transpose):
    """Fit paper edges to bounded runs of lid on adjacent scan lines."""
    mask = lid.T if transpose else lid
    transitions = np.diff(np.pad(mask.view(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, left = np.nonzero(transitions == 1)
    right = np.nonzero(transitions == -1)[1]
    good = (left > 0) & (right < mask.shape[1]) & (right - left <= 10 * per_mm)
    rows, left, right = rows[good], left[good], right[good]
    sparse = np.zeros((mask.shape[0], mask.shape[1] + 1), np.int8)
    sparse[rows, left], sparse[rows, right] = 1, -1
    strips = np.cumsum(sparse[:, :-1], dtype=np.int8, axis=1).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strips, connectivity=8)
    groups = labels[rows, left]
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_HEIGHT] < max(12, 18 * per_mm):
            continue
        use = groups == k
        y = rows[use] + 0.5
        span = np.array([y.min(), y.max()])
        edges = []
        for x in (left[use], right[use]):
            fit = d._fit_line(y, x, max(1, 0.22 * per_mm))
            if fit is None:
                break
            offset, slope, inliers = fit
            if abs(slope) > 0.45 or inliers.sum() < 0.82 * (span[1] - span[0]):
                break
            edges.append(np.column_stack((offset + slope * span, span)))
        if len(edges) != 2:
            continue
        edges = np.array(edges)
        widths = edges[1, :, 0] - edges[0, :, 0]
        if transpose:
            edges = edges[:, :, ::-1]
        narrow, wide = np.argsort(widths)
        taper = widths[wide] - widths[narrow]
        center = edges.mean(axis=0)
        length = np.linalg.norm(center[1] - center[0])
        reach = [10 * per_mm, 10 * per_mm]
        wedge = None
        if taper >= max(2, 0.45 * per_mm) and widths[narrow] < 2 * per_mm:
            # Predict a limited lateral overlap using the two slopes. A
            # shallow wedge can stay in contact for much of the print side.
            reach[narrow] = min(np.hypot(*mask.shape), length * (max(0, widths[narrow]) + 2.5 * per_mm) / taper)
            wedge = GapWedge(edges[:, wide], edges[:, narrow], reach[narrow], per_mm)
        elif length < 35 * per_mm:
            continue
        yield Divider(center[0], center[1], tuple(reach), wedge)


def grid(pixels, dpi):
    nominal = d._nominal_dpi(pixels.shape, dpi)
    small = d._gap_copy(pixels, nominal)
    h, w = small.shape[:2]
    scale = np.array([pixels.shape[1] / w, pixels.shape[0] / h])
    per_mm = nominal / scale[0] / 25.4
    small_dpi = per_mm * 25.4
    color, spread, band = d._lid_band(small, small_dpi)
    # Only the gap measurements are shared with the baseline. No preliminary
    # photo boxes, orientations, expected count, or fixture truth are supplied.
    gaps = d._find_gaps(pixels, nominal)
    if gaps is not None and gaps.other_lid:
        color, spread = gaps.lid, gaps.spread
        band = gaps.thin
    lid = np.abs(small - color).max(axis=2) <= d.GAP_LID_TOLERANCE
    dividers = [s for transpose in (False, True) for s in measured_strips(lid, per_mm, transpose)]
    if gaps is not None:
        for a, b, mostly_lid, even in gaps.segments:
            if even or not mostly_lid:
                dividers.append(Divider(a / scale, b / scale, (10 * per_mm, 10 * per_mm)))

    # The outside silhouette and transverse dividers delimit each ray. No
    # component is classified as a photo until the cell walls are complete.
    marked, cleared = d._marks(small, color, spread, band, small_dpi)
    k = max(3, round(4 * per_mm) | 1)
    envelope = d._fill_outlines(cv2.morphologyEx(marked, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    walls = [np.zeros((h, w), np.uint8) for _ in range(2)]
    drawn = []
    for line in dividers:
        dx, dy = line.end - line.start
        axis = int(abs(dx) < abs(dy))
        cv2.line(walls[axis], tuple(line.start.round().astype(int)),
                 tuple(line.end.round().astype(int)), 1, 3)
    sealed = np.maximum(*walls)
    for line in dividers:
        direction = line.end - line.start
        direction /= np.linalg.norm(direction)
        transverse = walls[int(abs(direction[0]) >= abs(direction[1]))]
        extended = []
        for tip, step, limit in zip((line.start, line.end), (-direction, direction), line.reach):
            steps = np.arange(0, int(limit) + 1)
            ray = np.rint(tip + steps[:, None] * step).astype(int)
            x, y = ray.T
            valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
            x, y = x.clip(0, w - 1), y.clip(0, h - 1)
            stop = ~valid | (envelope[y, x] == 0) | (transverse[y, x] != 0)
            hits = np.flatnonzero(stop)
            extended.append(ray[hits[0]] if len(hits) else ray[0])
        cv2.line(sealed, tuple(extended[0]), tuple(extended[1]), 1, 3)
        drawn.append((np.array(extended) * scale).tolist())
    # Remove measured lid around each barrier before fitting the cell. A wide
    # area of background can itself be a face of the grid (e.g. the pinwheel).
    near = cv2.dilate(sealed, np.ones((k, k), np.uint8))
    faces = envelope.copy()
    faces[(sealed != 0) | ((near != 0) & lid)] = 0
    regions, labels = d._rough_regions(faces, pixels.shape, dpi, cleared, work_dpi=small_dpi)
    labels = labels.astype(np.float32)
    photos = []
    for region in regions:
        if region.fill < 0.75 or np.mean(marked[labels == region.label] != 0) < 0.4:
            continue
        refined = d._refine(pixels, region, nominal, labels, marked)
        photos.append(PhotoBox(refined.center, refined.width, refined.height, refined.angle))
    wedges = [replace(s.wedge, mouth=s.wedge.mouth * scale, tip=s.wedge.tip * scale,
                      tolerance=s.wedge.tolerance * scale[0]) for s in dividers if s.wedge is not None]
    return d._output_order(photos), wedges, drawn


def combine(existing, candidates, wedges, pixels=None, dpi=None):
    """Replace a single merged box only when two grid cells corroborate a wedge."""
    result = []
    for original in existing:
        outline = original.corners().astype(np.float32)
        parts = [p for p in candidates if cv2.pointPolygonTest(outline, p.center, False) > 0]
        if (len(parts) == 2 and any(w.matching_pair(parts) for w in wedges)
                and (pixels is None or not leaves_paper_edge(pixels, original, parts, dpi))):
            result.extend(parts)
        else:
            result.append(original)
    return d._output_order(result)


def leaves_paper_edge(pixels, original, parts, dpi):
    """Veto a split that discards a continuous, visible edge of the parent sheet."""
    per_mm = d._nominal_dpi(pixels.shape, dpi) / 25.4
    h, w = pixels.shape[:2]
    corners = [p.corners().astype(np.float32) for p in parts]
    for middle, along, inward, length in d._side_frames(
            original.center, original.width, original.height, original.angle):
        edge = middle + np.linspace(-.47, .47, 80)[:, None] * length * along
        inside = np.floor(edge + per_mm * inward).astype(int)
        outside = np.floor(edge - per_mm * inward).astype(int)
        valid = np.ones(len(edge), bool)
        for xy in (inside, outside):
            valid &= (xy[:,0] >= 0) & (xy[:,0] < w) & (xy[:,1] >= 0) & (xy[:,1] < h)
            xy[:,0] = xy[:,0].clip(0, w-1)
            xy[:,1] = xy[:,1].clip(0, h-1)
        diff = np.abs(pixels[inside[:,1],inside[:,0]].astype(float)
                      - pixels[outside[:,1],outside[:,0]].astype(float)) * d._level_scale(pixels)
        if diff.ndim == 2:
            diff = diff.max(axis=1)
        unsupported = np.array([all(cv2.pointPolygonTest(c, tuple(xy), True) < -per_mm
                                     for c in corners) for xy in edge])
        exposed = valid & (diff >= 15) & unsupported
        # A majority of a half-side is supported by an independent exterior edge.
        if np.convolve(exposed.astype(int), np.ones(40, int), mode="valid").max() >= 30:
            return True
    return False
