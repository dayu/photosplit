"""Straighten and crop one photo out of a scan."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .model import PhotoBox

# The photo is cut out without resampling when turning the box by its tilt
# moves no corner by this many pixels or more. The cut already rounds the box
# center to whole pixels, which can move it by up to half a pixel, so a tilt
# below this limit shifts the edge no more than that rounding does. A larger
# tilt would cut off part of the photo at two corners.
STRAIGHT_CORNER_SHIFT_PX = 0.5


def output_size(box: PhotoBox) -> tuple[int, int]:
    """Return (width, height) of the cropped photo in whole pixels.

    This is the size of the box, rounded to whole pixels. Nothing is trimmed.
    """
    return max(1, int(round(box.width))), max(1, int(round(box.height)))


def crop_photo(pixels: np.ndarray, box: PhotoBox, dpi: float | None) -> np.ndarray:
    """Return the photo inside box, straightened.

    The crop follows the box edge and nothing is trimmed, so the whole photo
    is kept. dpi is not used; it is part of the agreed interface.

    The result has the same dtype and channel count as pixels. Parts of the
    box that lie outside the scan hold no picture and are left white.
    """
    if pixels.ndim not in (2, 3):
        raise ValueError("pixels must be a 2-D or 3-D array")
    out_w, out_h = output_size(box)
    if corner_shift(box.angle, out_w, out_h) < STRAIGHT_CORNER_SHIFT_PX:
        return _crop_straight(pixels, box, out_w, out_h)
    return _crop_tilted(pixels, box, out_w, out_h)


def corner_shift(angle: float, width: float, height: float) -> float:
    """How far, in pixels, turning a width x height box by angle moves a corner.

    Every corner lies half the diagonal away from the center, and a turn by
    angle moves such a point by 2 * sin(angle / 2) times that distance. At
    0 degrees the result is exactly 0.
    """
    half_diagonal = math.hypot(width, height) / 2.0
    return 2.0 * abs(math.sin(math.radians(angle) / 2.0)) * half_diagonal


def _white(pixels: np.ndarray):
    """The white value for this pixel type."""
    return np.iinfo(pixels.dtype).max


def _crop_straight(pixels: np.ndarray, box: PhotoBox, out_w: int, out_h: int) -> np.ndarray:
    """Cut the photo out by slicing. No pixel value is recomputed."""
    scan_h, scan_w = pixels.shape[:2]
    x0 = int(round(box.center[0] - out_w / 2.0))
    y0 = int(round(box.center[1] - out_h / 2.0))
    # The part of the crop that lies inside the scan.
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + out_w, scan_w), min(y0 + out_h, scan_h)
    if (sx0, sy0, sx1, sy1) == (x0, y0, x0 + out_w, y0 + out_h):
        return pixels[y0 : y0 + out_h, x0 : x0 + out_w].copy()
    out = np.full((out_h, out_w) + pixels.shape[2:], _white(pixels), dtype=pixels.dtype)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = pixels[sy0:sy1, sx0:sx1]
    return out


def _crop_tilted(pixels: np.ndarray, box: PhotoBox, out_w: int, out_h: int) -> np.ndarray:
    """Turn and crop in one resampling step with Lanczos interpolation."""
    a = math.radians(box.angle)
    c, s = math.cos(a), math.sin(a)
    cx, cy = box.center
    # The matrix maps an output pixel index (col, row) to a scan pixel index.
    # Pixel index i has its center at coordinate i + 0.5, hence the 0.5 terms.
    u0 = 0.5 - out_w / 2.0
    v0 = 0.5 - out_h / 2.0
    matrix = np.array(
        [
            [c, -s, cx - 0.5 + u0 * c - v0 * s],
            [s, c, cy - 0.5 + u0 * s + v0 * c],
        ],
        dtype=np.float64,
    )
    src, matrix, cut_by_scan = _source_window(pixels, matrix, out_w, out_h)
    # Repeating the border pixels keeps the scan's outermost pixels free of
    # ringing. Output pixels that lie outside the scan are made white below.
    # The result has the dtype of src: OpenCV clips Lanczos overshoot to the
    # range of uint8 and uint16 itself.
    out = cv2.warpAffine(
        src,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if cut_by_scan:
        inside = cv2.warpAffine(
            np.ones(src.shape[:2], dtype=np.uint8),
            matrix,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        out[inside == 0] = _white(pixels)
    if out.ndim == 2 and pixels.ndim == 3:
        out = out[:, :, np.newaxis]
    return out


def _source_window(
    pixels: np.ndarray, matrix: np.ndarray, out_w: int, out_h: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Cut the scan down to the part the photo needs.

    OpenCV's warp is limited to images under 32768 pixels per side, and a
    smaller source is faster. Returns the cut-out, the matrix shifted to it,
    and whether part of the photo lies outside the scan.
    """
    scan_h, scan_w = pixels.shape[:2]
    ends = np.array(
        [[0, 0, 1], [out_w - 1, 0, 1], [out_w - 1, out_h - 1, 1], [0, out_h - 1, 1]],
        dtype=np.float64,
    )
    pts = ends @ matrix.T
    # Pixel centers of the output corners, as scan pixel indexes.
    cut_by_scan = bool(
        pts[:, 0].min() < -0.5
        or pts[:, 1].min() < -0.5
        or pts[:, 0].max() > scan_w - 0.5
        or pts[:, 1].max() > scan_h - 0.5
    )
    margin = 8  # Lanczos reads 4 pixels to each side; keep some spare.
    x0 = int(np.clip(math.floor(pts[:, 0].min()) - margin, 0, scan_w - 1))
    y0 = int(np.clip(math.floor(pts[:, 1].min()) - margin, 0, scan_h - 1))
    x1 = int(np.clip(math.ceil(pts[:, 0].max()) + margin + 1, x0 + 1, scan_w))
    y1 = int(np.clip(math.ceil(pts[:, 1].max()) + margin + 1, y0 + 1, scan_h))
    shifted = matrix.copy()
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    return np.ascontiguousarray(pixels[y0:y1, x0:x1]), shifted, cut_by_scan
