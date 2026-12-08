"""Judge the photos found on a scan against the true prints.

tools/check_packed.py and several tests use this. It answers the questions
that matter to a person who splits a scan, worst first:

1. "lost": part of a print is in no output file, or one print was cut into
   several files. This is the worst fault.
2. "join": one output file holds two or more prints.
3. "large": every print is whole and alone in its file, but a file holds
   more than the print (bare lid), or there is a file with no print in it.
4. "right": none of the above.

A wrong scan is "flagged" when the program itself raised a doubt on the
wrong photos. The doubt "photo touches the border of the scan" does not
count: a print that fills the glass always gets it, right or wrong, so it
says nothing about the fault.

Everything is measured on the part of a print that is visible on the scan,
so a print may run off the glass. Distances are in pixels of the scan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from photosplit.detect import DOUBT_TOUCHES_BORDER

MM = 25.4
# A box that holds this share of a print "holds" the print. Two prints held
# by one box are joined.
HOLD_SHARE = 0.5
# A box that holds less than this share of a print has nothing to do with it.
PIECE_SHARE = 0.05


def visible_polygon(corners, shape) -> np.ndarray | None:
    """The part of a convex outline that lies on the scan.

    corners: (x, y) points in any order around the shape. Returns the
    clipped polygon as float32 (N, 2), or None when nothing is on the scan.
    """
    h, w = shape[:2]
    scan = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    hull = cv2.convexHull(np.asarray(corners, np.float32).reshape(-1, 1, 2)).reshape(-1, 2)
    area, polygon = cv2.intersectConvexConvex(scan, hull)
    if area <= 0:
        return None
    return polygon.reshape(-1, 2)


def outside_distance(first: np.ndarray, second: np.ndarray) -> float:
    """How far the first polygon reaches outside the second, in pixels.

    Both are convex, so the farthest point is a corner of the first.
    """
    worst = 0.0
    for x, y in first:
        worst = max(worst, -cv2.pointPolygonTest(second, (float(x), float(y)), True))
    return worst


def _overlap(first: np.ndarray, second: np.ndarray) -> float:
    return float(cv2.intersectConvexConvex(first, second)[0])


@dataclass
class Fault:
    """One thing that is wrong on a scan.

    kind: "lost", "join" or "large". prints: indexes of the true prints it
    concerns. photos: indexes of the found photos that are wrong because of
    it (none when a print was not found at all). mm: size of the fault, the
    missing or the extra distance. flagged: one of those photos carries a
    doubt other than "touches the border".
    """

    kind: str
    prints: list[int]
    photos: list[int]
    px: float
    flagged: bool = False


@dataclass
class Verdict:
    """The judgment of one scan, see the module text.

    kind: "right", "lost", "join" or "large", the worst fault found.
    flagged: every fault is flagged, or the scan as a whole carries a doubt.
        Always False for a right scan.
    doubtful: a right scan that still carries a doubt other than "touches
        the border" (a false alarm).
    lost_px: the largest distance by which a print reaches outside the box
        that holds it best. math.inf when a print was not found at all.
    extra_px: the largest distance by which a box reaches outside its print.
        Joined boxes are not counted here.
    """

    kind: str
    flagged: bool
    doubtful: bool
    lost_px: float
    extra_px: float
    faults: list[Fault] = field(default_factory=list)

    @property
    def silent(self) -> bool:
        """Wrong, and nothing tells the user."""
        return self.kind != "right" and not self.flagged


def real_doubts(photo) -> list[str]:
    """The doubts of a photo, without "touches the border of the scan"."""
    return [d for d in photo.doubts if d != DOUBT_TOUCHES_BORDER]


def judge(photos, scan_doubts, truth_corners, shape, tolerance_px: float) -> Verdict:
    """Compare found photos with the true prints.

    photos: the PhotoBox list of a DetectResult. scan_doubts: its doubts.
    truth_corners: for every true print its four corners (PhotoBox.corners()
    or hand-marked points). tolerance_px: how far a box may differ from its
    print, in pixels (1 mm in most checks).
    """
    prints = [visible_polygon(c, shape) for c in truth_corners]
    prints = [p for p in prints if p is not None]
    boxes = [visible_polygon(p.corners(), shape) for p in photos]
    doubted = [bool(real_doubts(p)) for p in photos]

    share = np.zeros((len(prints), len(boxes)))
    for t, paper in enumerate(prints):
        area = max(float(cv2.contourArea(paper)), 1e-6)
        for f, box in enumerate(boxes):
            if box is not None:
                share[t, f] = _overlap(paper, box) / area

    joins = [f for f in range(len(boxes)) if int((share[:, f] >= HOLD_SHARE).sum()) >= 2]
    faults: list[Fault] = []
    used: set[int] = set(joins)
    lost_px = extra_px = 0.0
    for t, paper in enumerate(prints):
        pieces = [f for f in range(len(boxes)) if share[t, f] >= PIECE_SHARE]
        if not pieces:
            lost_px = math.inf
            faults.append(Fault("lost", [t], [], math.inf))
            continue
        best = min(pieces, key=lambda f: outside_distance(paper, boxes[f]))
        lost = outside_distance(paper, boxes[best])
        lost_px = max(lost_px, lost)
        if lost > tolerance_px:
            # Every box that holds a piece of the print is a wrong photo.
            faults.append(Fault("lost", [t], pieces, lost))
            used.update(pieces)
            continue
        used.add(best)
        if best in joins:
            continue
        extra = outside_distance(boxes[best], paper)
        extra_px = max(extra_px, extra)
        if extra > tolerance_px:
            faults.append(Fault("large", [t], [best], extra))
    for f in joins:
        held = [t for t in range(len(prints)) if share[t, f] >= HOLD_SHARE]
        faults.append(Fault("join", held, [f], math.inf))
    for f in range(len(boxes)):
        if f not in used:
            # Every detected box produces a file, including an entirely
            # off-glass box that yields only white padding.
            faults.append(Fault("large", [], [f], math.inf))

    for fault in faults:
        fault.flagged = any(doubted[f] for f in fault.photos)
    any_doubt = bool(scan_doubts) or any(doubted)
    if not faults:
        return Verdict("right", False, any_doubt, lost_px, extra_px)
    kind = next(k for k in ("lost", "join", "large") if any(f.kind == k for f in faults))
    flagged = bool(scan_doubts) or all(f.flagged for f in faults)
    return Verdict(kind, flagged, False, lost_px, extra_px, faults)
