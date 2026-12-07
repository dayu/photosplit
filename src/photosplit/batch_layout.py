"""A reviewed batch layout supplies search windows in the next scan."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photosplit.model import PhotoBox


LAYOUT_FILE = "batch-layout.json"
MAX_SLOTS = 32


@dataclass(frozen=True)
class BatchLayout:
    # (x, y, width, height, angle), in units of the occupied group's longest side.
    slots: tuple[tuple[float, ...], ...]
    pixel_height: float
    dpi: float | None = None
    span_pixels: float | None = None

    @classmethod
    def from_photos(cls, photos: list[PhotoBox], pixel_height: float = 1.0,
                    dpi: float | None = None) -> BatchLayout:
        if not 2 <= len(photos) <= MAX_SLOTS:
            raise ValueError(f"a batch layout needs between 2 and {MAX_SLOTS} prints")
        if any(min(box.width, box.height) < 1 for box in photos):
            raise ValueError("each layout position must span at least one pixel on each side")
        corners = np.concatenate([box.corners() for box in photos])
        origin = corners.min(axis=0)
        scale = np.ptp(corners, axis=0).max()
        return cls(tuple((*((box.center - origin) / scale), box.width / scale,
                          box.height / scale, box.angle) for box in photos), pixel_height, dpi, float(scale))

    def to_json(self) -> str:
        return json.dumps({"version": 1, "slots": self.slots, "pixel_height": self.pixel_height,
                           "dpi": self.dpi, "span_pixels": self.span_pixels},
                          indent=2, allow_nan=False) + "\n"

    @classmethod
    def read(cls, path: Path) -> BatchLayout:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["version"] != 1 or not 2 <= len(data["slots"]) <= MAX_SLOTS:
                raise ValueError
            slots = []
            for row in data["slots"]:
                if not isinstance(row, list) or len(row) != 5:
                    raise ValueError
                x, y, w, h, angle = row
                if not (all(type(v) in (int, float) and math.isfinite(v) for v in row)
                        and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 2
                        and 0 < h <= 2 and -45 <= angle <= 45):
                    raise ValueError
                slots.append(tuple(row))
            aspect = data["pixel_height"]
            if type(aspect) not in (int, float) or not math.isfinite(aspect) or aspect <= 0:
                raise ValueError
            dpi, span = data.get("dpi"), data.get("span_pixels")
            for value in (dpi, span):
                if value is not None and (type(value) not in (int, float)
                                          or not math.isfinite(value) or value <= 0):
                    raise ValueError
            return cls(tuple(slots), aspect, dpi, span)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"invalid batch layout in {path}") from exc

    def align(self, photos: list[PhotoBox], pixel_height: float,
              dpi: float | None = None) -> list[PhotoBox]:
        """Register the layout to this page, allowing unmatched sheets and slots."""
        if not photos or len(photos) > MAX_SLOTS or not math.isclose(
                pixel_height, self.pixel_height, rel_tol=.01):
            return []
        slots = np.array(self.slots)
        actual = np.array([(*p.center, p.width, p.height, p.angle) for p in photos])
        corners = np.concatenate([p.corners() for p in photos])
        lower = corners.min(axis=0)
        span = np.ptp(corners, axis=0)
        reference = [PhotoBox((x, y), w, h, a) for x, y, w, h, a in self.slots]
        outline = np.concatenate([box.corners() for box in reference])
        scales = span / np.ptp(outline, axis=0)
        # The envelope also supplies a hypothesis when all slots are joined.
        candidates = []
        if scales.max() <= 1.06 * scales.min():
            candidates.append((scales.mean(), 0., lower, outline.min(axis=0)))
        for slot in slots:
            for sheet in actual:
                ratios = sheet[2:4] / slot[2:4]
                angle = sheet[4] - slot[4]
                if abs(angle) <= 15 and ratios.max() <= 1.10 * ratios.min():
                    candidates.append((ratios.mean(), angle, sheet[:2], slot[:2]))

        expected_scale = self.span_pixels * dpi / self.dpi if self.span_pixels and dpi and self.dpi else None
        best_score = (0, -math.inf)
        best = None
        for scale, angle, target, anchor in candidates:
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            if expected_scale and not .80 * expected_scale <= scale <= 1.25 * expected_scale:
                continue
            if np.any(abs(slots[:, 4] + angle) > 45):
                continue
            positions = (slots[:, :2] - anchor) @ np.array([[c, s], [-s, c]]) * scale + target
            sizes = slots[:, 2:4] * scale
            # Count distinct, close matches. A merged sheet may establish the
            # envelope, but an extra sheet cannot vote for two slots.
            distances = np.linalg.norm(positions[:, None] - actual[:, :2], axis=2)
            distances /= sizes.min(axis=1)[:, None]
            errors = np.max(abs(actual[:, 2:4] / sizes[:, None] - 1), axis=2)
            errors = np.maximum(errors, distances)
            errors[abs(slots[:, 4, None] + angle - actual[:, 4]) > 6] = np.inf
            pairs = np.argwhere(errors < .12)
            used_slots, used_sheets = set(), set()
            error = 0.
            for i, j in sorted(pairs, key=lambda pair: errors[tuple(pair)]):
                if i not in used_slots and j not in used_sheets:
                    used_slots.add(i)
                    used_sheets.add(j)
                    error += errors[i, j]
            # A single anchor alone is ambiguous in layouts of repeated prints.
            # Accept it only when the other slots explain observed paper too.
            if len(used_slots) < 2:
                quads = np.concatenate([PhotoBox(tuple(pos), *size, a + angle).corners()
                                        for pos, size, a in zip(positions, sizes, slots[:, 4])])
                if np.max(np.abs(np.r_[quads.min(0) - lower, quads.max(0) - lower - span])
                          / np.tile(span, 2)) > .06:
                    continue
            score = (len(used_slots), -error)
            if score > best_score:
                best_score = score
                best = [PhotoBox(tuple(pos), *size, a + angle)
                        for pos, size, a in zip(positions, sizes, slots[:, 4])]
        return best or []
