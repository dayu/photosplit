"""Draw the preview image: a small copy of the scan with numbered rectangles."""

from __future__ import annotations

import cv2
import numpy as np

from .model import DetectResult

# RGB colors.
GREEN = (0, 200, 0)
RED = (255, 0, 0)
_BLACK = (0, 0, 0)


def _to_uint8_rgb(pixels: np.ndarray) -> np.ndarray:
    """Return a uint8 RGB copy of a gray or RGB, 8-bit or 16-bit image."""
    if pixels.dtype == np.uint16:
        pixels = (pixels >> 8).astype(np.uint8)
    elif pixels.dtype != np.uint8:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if pixels.ndim == 2:
        return np.stack([pixels, pixels, pixels], axis=-1)
    return np.ascontiguousarray(pixels[:, :, :3])


def make_preview(pixels: np.ndarray, result: DetectResult, max_side: int = 1200) -> np.ndarray:
    """Return a small uint8 RGB copy of the scan with each photo outlined.

    Photos are numbered from 1 in the order of result.photos. A rectangle is
    green for a normal photo, and red when that photo has doubts or the scan
    has scan-level doubts. A scan smaller than max_side is not enlarged.
    """
    rgb = _to_uint8_rgb(pixels)
    scan_h, scan_w = rgb.shape[:2]
    scale = min(1.0, max_side / float(max(scan_h, scan_w)))
    if scale < 1.0:
        new_w = max(1, int(round(scan_w * scale)))
        new_h = max(1, int(round(scan_h * scale)))
        out = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        out = rgb.copy()
    out = np.ascontiguousarray(out)
    out_h, out_w = out.shape[:2]

    longest = max(out_h, out_w)
    line = max(2, int(round(longest / 400.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for number, box in enumerate(result.photos, start=1):
        color = RED if (box.doubts or result.doubts) else GREEN
        # Pixel index i has its center at coordinate i + 0.5.
        pts = np.rint(box.corners() * scale - 0.5).astype(np.int32)
        cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, color, line, cv2.LINE_8)

        label = str(number)
        # Text height follows the photo size, but stays readable.
        short_side = min(box.width, box.height) * scale
        text_px = float(np.clip(short_side * 0.25, 16.0, max(16.0, longest / 8.0)))
        font_scale = text_px / 22.0  # this font is about 22 pixels tall at scale 1
        text_line = max(2, int(round(text_px / 10.0)))
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, text_line)
        cx, cy = box.center[0] * scale, box.center[1] * scale
        org = (int(round(cx - tw / 2.0)), int(round(cy + th / 2.0)))
        cv2.putText(out, label, org, font, font_scale, _BLACK, text_line + 2 * max(1, text_line // 2), cv2.LINE_AA)
        cv2.putText(out, label, org, font, font_scale, color, text_line, cv2.LINE_AA)
    return out
