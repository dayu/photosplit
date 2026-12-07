"""Data types shared by every module of photosplit.

Coordinates are image coordinates: x grows to the right, y grows downward,
measured in pixels of the full-resolution scan. The center of the top-left
pixel is (0.5, 0.5), so a region covering columns 10..19 spans x from 10.0 to
20.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# No scan is longer than this many inches. The glass of an A3 scanner is
# 16.5 inches long. Programs that do not know the resolution often write 72
# or 96, which makes a scan of 3510 pixels 49 or 37 inches long, so a
# resolution value that makes the scan longer is not used. A scan with no
# resolution has at least its long side in pixels divided by this many
# dots per inch.
MAX_SCAN_INCHES = 18.0


@dataclass
class ScanImage:
    """One image file held in memory.

    pixels: shape (H, W) for grayscale or (H, W, 3) for color, in RGB order
        (not OpenCV's BGR). dtype is uint8 or uint16.
    dpi: resolution in dots per inch, or None when the file does not record it.
        When the file records two different values, this is the horizontal
        one.
    icc_profile: the raw color profile bytes from the file, or None.
    format: "JPEG", "PNG", or "TIFF".
    dpi_y: the vertical resolution, only when the file records one that
        differs from dpi. None means the same as dpi. The pixels are then
        not square. Output files record the same two values as the scan,
        and sizes in inches need both.
    """

    pixels: np.ndarray
    dpi: float | None
    icc_profile: bytes | None
    format: str
    path: Path | None = None
    dpi_y: float | None = None
    page_count: int = 1

    @property
    def page_notice(self) -> str | None:
        if self.page_count > 1:
            return f"only page 1 of {self.page_count} TIFF pages was processed"
        return None


@dataclass
class PhotoBox:
    """A tilted rectangle around one photo in the scan.

    center: (x, y) of the rectangle's middle.
    width, height: side lengths in pixels after straightening. width is the
        side that ends up horizontal, height the side that ends up vertical.
    angle: tilt in degrees, always in [-45, 45]. Positive means the photo
        appears turned clockwise on screen. Straightening turns it back
        counter-clockwise by this angle.
    fill: fraction of the fitted rectangle that the found region covers (0..1).
    touches_border: the region reaches the border of the scan.
    warnings: notes on this photo; the result is probably fine.
    doubts: reasons this photo's result may be wrong.
    """

    center: tuple[float, float]
    width: float
    height: float
    angle: float
    fill: float = 1.0
    touches_border: bool = False
    warnings: list[str] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)

    # Set only on candidates made by the default layout across unproven seams.
    inferred_layout: bool = False

    def side_lengths(self, pixel_width: float, pixel_height: float) -> tuple[float, float]:
        """Physical side lengths, including the tilt on a scan with unequal pixel sizes."""
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        return (self.width * math.hypot(c * pixel_width, s * pixel_height),
                self.height * math.hypot(s * pixel_width, c * pixel_height))

    def corners(self) -> np.ndarray:
        """Return the 4 corners as a (4, 2) float array of (x, y).

        Order: top-left, top-right, bottom-right, bottom-left, named by where
        each corner lands after straightening.
        """
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        hw, hh = self.width / 2.0, self.height / 2.0
        cx, cy = self.center
        out = []
        for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
            out.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
        return np.array(out, dtype=np.float64)


@dataclass
class DetectResult:
    """Everything detect.py found in one scan.

    photos: already in output order (top to bottom, then left to right).
    doubts: scan-level reasons the result may be wrong, such as
        "no photo found". Doubts about one photo live on that PhotoBox.
    background_is_dark: True when the scan background is dark.
    size_check_skipped: True when the resolution is unknown, so sizes were not
        compared with 4x6 and 5x7.
    ignored_small_regions: how many regions the minimum-size rule dropped
        although they cover more than 1 square inch. Smaller ones (dust,
        scraps) are not counted. The report names this number.
    """

    photos: list[PhotoBox]
    doubts: list[str] = field(default_factory=list)
    background_is_dark: bool = False
    size_check_skipped: bool = False
    ignored_small_regions: int = 0

    @property
    def doubtful(self) -> bool:
        return bool(self.doubts) or any(p.doubts for p in self.photos)
