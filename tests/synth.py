"""Fake flatbed scans for the tests.

make_scan() pastes pictures on a scanner background at known places and
angles and returns the scan together with the true PhotoBox of every picture.
Nothing here needs the network: when a spec has no picture, one is drawn.

Coordinates and angles follow photosplit.model: x to the right, y downward,
the center of the top-left pixel is (0.5, 0.5), and a positive angle means the
photo looks turned clockwise on screen.

Import it from a test as "from synth import make_scan, PhotoSpec" (pytest puts
the tests folder on the import path).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from photosplit.model import PhotoBox

MM_PER_INCH = 25.4

# Colors of the things a scanner sees, as RGB.
LIGHT_LID_LEVEL = 236
DARK_LID_LEVEL = 12
PAPER_WHITE = (250, 250, 246)

PICTURE_STYLES = ("scene", "sky", "dark")

# How a black-and-white print looks in a color scan: each RGB channel of the
# gray picture and of the paper is multiplied by these numbers. "gray" is a
# neutral print, "warm" is the slight cream tone of old photo paper.
BW_TONES = {"gray": (1.0, 1.0, 1.0), "warm": (1.0, 0.975, 0.925)}
SIDES = ("top", "bottom", "left", "right")


@dataclass
class PhotoSpec:
    """One photo to paste on the fake scan.

    center_inches: (x, y) of the photo's middle on the glass.
    size_inches: (width, height) of the print as it lies on the glass, before
        the tilt. A 4x6 print lying on its long side is (6, 4).
    angle: tilt in degrees, -45 to 45, positive = clockwise on screen.
    white_border_inches: width of a white print border inside the rectangle.
    picture: None for a drawn picture, one of "scene", "sky" or "dark" to pick
        the kind of drawn picture, or an RGB or grayscale uint8 array, which
        is center cropped to the right shape.
    bw: None for a color print. "gray" makes the print black and white.
        "warm" makes it black and white on slightly cream paper, as an old
        print looks in a color scan.
    lid_edge: None, or "top", "bottom", "left" or "right". The picture is
        then exactly the color of the scan background along that whole side
        and fades into the real picture further in, like a blown-out sky on
        a light lid or a black night sky on a dark sheet. The side is named
        as the print lies before the tilt.
    lid_edge_inches: how far in from that side the fade ends. The first 60%
        of it is pure background color.
    shadow: None to use the shadow setting of make_scan, or the setting for
        this photo alone: True, False, or a strength such as 0.5.
    """

    center_inches: tuple[float, float]
    size_inches: tuple[float, float]
    angle: float = 0.0
    white_border_inches: float = 0.0
    picture: np.ndarray | str | None = None
    bw: str | None = None
    lid_edge: str | None = None
    lid_edge_inches: float = 0.6
    shadow: bool | float | None = None


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------


def _smooth_noise(rng: np.random.Generator, w: int, h: int, cells: int) -> np.ndarray:
    """Return soft random blobs in the range -1..1, shape (h, w)."""
    gw = max(2, cells)
    gh = max(2, int(round(cells * h / max(w, 1))) or 2)
    small = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _vertical_gradient(w: int, h: int, top, bottom) -> np.ndarray:
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)[None, None, :]
    bottom = np.array(bottom, dtype=np.float32)[None, None, :]
    return np.broadcast_to(top + (bottom - top) * t, (h, w, 3)).copy()


def make_picture(width_px: int, height_px: int, style: str = "scene", seed: int = 0) -> np.ndarray:
    """Draw a picture without any outside file. Returns uint8 RGB.

    style "scene": a mid-tone landscape with shapes and texture.
    style "sky": a large pale sky that reaches the top and side edges.
    style "dark": a night picture, dark right up to its edges.
    """
    if style not in PICTURE_STYLES:
        raise ValueError(f"unknown picture style: {style!r}")
    w, h = max(2, int(width_px)), max(2, int(height_px))
    rng = np.random.default_rng([seed, PICTURE_STYLES.index(style), 77])
    unit = min(w, h)

    if style == "scene":
        horizon = int(h * rng.uniform(0.38, 0.55))
        img = _vertical_gradient(w, h, (70, 120, 190), (150, 185, 215))
        ground = _vertical_gradient(w, h - horizon, (95, 135, 70), (60, 85, 45))
        img[horizon:] = ground
        # Sun.
        cv2.circle(img, (int(w * rng.uniform(0.15, 0.85)), int(horizon * 0.4)),
                   int(unit * 0.07), (250, 225, 140), -1, cv2.LINE_AA)
        # Hills.
        for _ in range(3):
            cx = int(w * rng.uniform(0.0, 1.0))
            axes = (int(w * rng.uniform(0.25, 0.5)), int(h * rng.uniform(0.08, 0.16)))
            color = tuple(float(c) for c in rng.uniform((55, 95, 60), (95, 130, 95)))
            cv2.ellipse(img, (cx, horizon), axes, 0, 180, 360, color, -1, cv2.LINE_AA)
        # Houses and trees.
        for _ in range(6):
            bw = int(unit * rng.uniform(0.08, 0.18))
            bh = int(unit * rng.uniform(0.08, 0.2))
            x = int(rng.uniform(0, w - bw))
            y = int(rng.uniform(horizon - bh * 0.3, h - bh))
            color = tuple(float(c) for c in rng.uniform((90, 40, 30), (220, 170, 120)))
            cv2.rectangle(img, (x, y), (x + bw, y + bh), color, -1, cv2.LINE_AA)
            roof = np.array([[x - bw // 8, y], [x + bw // 2, y - bh // 2], [x + bw + bw // 8, y]])
            cv2.fillPoly(img, [roof], (110, 45, 40), cv2.LINE_AA)
        for _ in range(5):
            x, y = int(rng.uniform(0, w)), int(rng.uniform(horizon, h))
            cv2.circle(img, (x, y), int(unit * rng.uniform(0.03, 0.07)), (35, 80, 40), -1, cv2.LINE_AA)
        img += _smooth_noise(rng, w, h, 14)[:, :, None] * 14.0
        grain = 5.0
    elif style == "sky":
        horizon = int(h * rng.uniform(0.6, 0.7))
        img = _vertical_gradient(w, h, (228, 234, 242), (206, 220, 236))
        clouds = np.clip(_smooth_noise(rng, w, h, 7), 0.0, 1.0)[:, :, None]
        img += clouds * (np.array([244, 245, 246], dtype=np.float32) - img) * 0.8
        ground = _vertical_gradient(w, h - horizon, (120, 135, 110), (70, 85, 60))
        ground += _smooth_noise(rng, w, h - horizon, 12)[:, :, None] * 14.0
        img[horizon:] = ground
        for _ in range(4):
            cx = int(w * rng.uniform(0.1, 0.9))
            axes = (int(w * rng.uniform(0.12, 0.3)), int(h * rng.uniform(0.04, 0.09)))
            cv2.ellipse(img, (cx, horizon), axes, 0, 180, 360, (95, 110, 100), -1, cv2.LINE_AA)
        grain = 2.0
    else:  # dark
        img = _vertical_gradient(w, h, (16, 18, 30), (24, 22, 24))
        img += _smooth_noise(rng, w, h, 9)[:, :, None] * 5.0
        horizon = int(h * rng.uniform(0.55, 0.7))
        # Black buildings with a few lit windows, kept away from the edges.
        for _ in range(7):
            bw = int(w * rng.uniform(0.06, 0.14))
            x = int(rng.uniform(w * 0.08, w * 0.92 - bw))
            top = int(horizon - h * rng.uniform(0.05, 0.3))
            cv2.rectangle(img, (x, top), (x + bw, int(h * 0.92)), (12, 12, 15), -1)
            for _ in range(int(rng.integers(2, 7))):
                wx = int(rng.uniform(x + 2, x + bw - 2))
                wy = int(rng.uniform(top + 2, h * 0.88))
                r = max(1, int(unit * 0.006))
                cv2.rectangle(img, (wx - r, wy - r), (wx + r, wy + r), (230, 200, 120), -1)
        cv2.circle(img, (int(w * rng.uniform(0.2, 0.8)), int(h * 0.2)),
                   int(unit * 0.04), (150, 150, 140), -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(img, (0, 0), max(1.0, unit * 0.01))
        img = np.maximum(img, glow * 0.9)
        grain = 2.0

    img += rng.standard_normal((h, w, 1), dtype=np.float32) * grain
    return np.clip(img, 0, 255).astype(np.uint8)


def fit_picture(picture: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """Center crop a picture to the wanted shape and resize it. Returns uint8 RGB."""
    w, h = max(1, int(width_px)), max(1, int(height_px))
    pic = np.asarray(picture)
    if pic.dtype != np.uint8:
        raise ValueError("picture must be a uint8 array")
    if pic.ndim == 2:
        pic = np.repeat(pic[:, :, None], 3, axis=2)
    pic = pic[:, :, :3]
    ph, pw = pic.shape[:2]
    if pw * h > ph * w:  # too wide, cut the sides
        new_w = max(1, int(round(ph * w / h)))
        x0 = (pw - new_w) // 2
        pic = pic[:, x0:x0 + new_w]
    else:  # too tall, cut top and bottom
        new_h = max(1, int(round(pw * h / w)))
        y0 = (ph - new_h) // 2
        pic = pic[y0:y0 + new_h]
    shrinking = pic.shape[1] >= w
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(np.ascontiguousarray(pic), (w, h), interpolation=interp)


def black_and_white(picture: np.ndarray, tone: str = "gray") -> np.ndarray:
    """Return a picture as a black-and-white print. Returns uint8 RGB.

    tone "gray" gives equal R, G and B. tone "warm" gives the slight cream
    tone of old photo paper, see BW_TONES.
    """
    if tone not in BW_TONES:
        raise ValueError(f"unknown black-and-white tone: {tone!r}")
    pic = np.asarray(picture)
    if pic.dtype != np.uint8:
        raise ValueError("picture must be a uint8 array")
    gray = pic if pic.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(pic[:, :, :3]),
                                                  cv2.COLOR_RGB2GRAY)
    tint = np.array(BW_TONES[tone], dtype=np.float32)
    out = gray.astype(np.float32)[:, :, None] * tint[None, None, :]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def paper_white(bw: str | None = None) -> tuple[int, int, int]:
    """Color of the white border of a print, as RGB."""
    if bw is None:
        return PAPER_WHITE
    if bw not in BW_TONES:
        raise ValueError(f"unknown black-and-white tone: {bw!r}")
    return tuple(int(round(c * t)) for c, t in zip(PAPER_WHITE, BW_TONES[bw]))


def lid_color(background: str = "light", lid_level: float | None = None) -> tuple[float, float, float]:
    """Average color of the scan background that make_background draws, as RGB."""
    if background not in ("light", "dark"):
        raise ValueError('background must be "light" or "dark"')
    if background == "light":
        level = LIGHT_LID_LEVEL if lid_level is None else lid_level
        return (float(level), level - 0.5, level - 2.5)
    level = DARK_LID_LEVEL if lid_level is None else lid_level
    return (float(level), float(level), level + 1.0)


def fade_edge_to_color(picture: np.ndarray, side: str, depth_px: float, color,
                       seed: int = 0) -> np.ndarray:
    """Return a copy of a uint8 RGB picture whose one side is a flat color.

    From the side inward, the first 60% of depth_px is the given color with
    a little grain. The rest of depth_px fades smoothly into the picture.
    """
    if side not in SIDES:
        raise ValueError(f"unknown side: {side!r}")
    pic = np.asarray(picture)
    if pic.ndim == 2:
        pic = np.repeat(pic[:, :, None], 3, axis=2)
    h, w = pic.shape[:2]
    length = h if side in ("top", "bottom") else w
    dist = np.arange(length, dtype=np.float32) + 0.5
    if side in ("bottom", "right"):
        dist = dist[::-1]
    flat = 0.6 * depth_px
    t = np.clip((dist - flat) / max(depth_px - flat, 1e-3), 0.0, 1.0)
    weight = 0.5 + 0.5 * np.cos(np.pi * t)  # 1 at the side, 0 at depth_px
    weight = weight[:, None, None] if side in ("top", "bottom") else weight[None, :, None]
    rng = np.random.default_rng([seed, 83])
    target = np.array(color, dtype=np.float32)[None, None, :] \
        + rng.standard_normal((h, w, 1), dtype=np.float32) * 1.0
    out = pic.astype(np.float32) * (1.0 - weight) + target * weight
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


BAND_KINDS = ("straight", "slanted", "wavy", "gradient", "patchy")


def band_depths(kind: str, count: int, px_per_mm: float, depth_mm: float,
                rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Depth of a band at each place along a side.

    Returns (depth in pixels for each of `count` places, length of the fade
    in pixels). The kinds:
    "straight": the same depth everywhere.
    "slanted": from a part of the depth at one end to the full depth.
    "wavy": slow hills with small jagged tips, like a treeline.
    "gradient": 60% of the depth, then a smooth fade into the picture.
    "patchy": two to four patches that reach the side, like snow or foam.
        Between the patches the picture runs to the side.
    """
    d = depth_mm * px_per_mm
    s = np.linspace(0.0, 1.0, count)
    if kind == "straight":
        return np.full(count, d), 0.0
    if kind == "slanted":
        low = d * rng.uniform(0.25, 0.6)
        depths = low + (d - low) * s
        if rng.random() < 0.5:
            depths = depths[::-1]
        return depths, 0.0
    if kind == "wavy":
        amp = d * rng.uniform(0.15, 0.4)
        depths = np.full(count, d - amp)
        for k in (1, 2, 3, 5):
            turns = k * s * rng.uniform(0.7, 1.6) + rng.random()
            depths += amp / k * 0.5 * np.sin(2 * np.pi * turns)
        jag = rng.standard_normal(max(4, count // max(2, int(px_per_mm)))) * amp * 0.12
        depths += np.interp(s, np.linspace(0, 1, len(jag)), jag)
        return np.clip(depths, 0.6 * px_per_mm, None), 0.0
    if kind == "gradient":
        return np.full(count, d * 0.6), d * 0.4 + 2.0 * px_per_mm
    if kind == "patchy":
        depths = np.zeros(count)
        for _ in range(int(rng.integers(2, 5))):
            c, half = rng.uniform(0.1, 0.9), rng.uniform(0.05, 0.14)
            bump = np.clip(1.0 - ((s - c) / half) ** 2, 0.0, 1.0) ** 0.5
            depths = np.maximum(depths, d * rng.uniform(0.6, 1.0) * bump)
        return depths, 0.0
    raise ValueError(f"unknown band kind: {kind!r}")


def add_band(picture: np.ndarray, side: str, kind: str, depth_mm: float, dpi: float,
             color, rng: np.random.Generator, noise: float = 1.3) -> np.ndarray:
    """Return a copy of a uint8 RGB picture with a band of one color on a side.

    The band has the given color with a little grain, as a pale sky has
    the color of a light lid. kind is one of BAND_KINDS, see band_depths.
    """
    if side not in SIDES:
        raise ValueError(f"unknown side: {side!r}")
    h, w = picture.shape[:2]
    count = w if side in ("top", "bottom") else h
    depths, fade = band_depths(kind, count, dpi / MM_PER_INCH, depth_mm, rng)
    if side in ("top", "bottom"):
        dist = (np.arange(h) + 0.5) if side == "top" else (h - np.arange(h) - 0.5)
        dist, depths = dist[:, None], depths[None, :]
    else:
        dist = (np.arange(w) + 0.5) if side == "left" else (w - np.arange(w) - 0.5)
        dist, depths = dist[None, :], depths[:, None]
    if fade > 0:
        share = 0.5 + 0.5 * np.cos(np.pi * np.clip((dist - depths) / fade, 0.0, 1.0))
    else:
        share = np.clip(depths - dist + 0.5, 0.0, 1.0)
    share = np.broadcast_to(share, (h, w))[:, :, None]
    flat = np.array(color, np.float32)[None, None, :] \
        + rng.standard_normal((h, w, 1)).astype(np.float32) * noise
    out = picture.astype(np.float32) * (1.0 - share) + flat * share
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def scanner_blur_sigma(dpi: float) -> float:
    """Width, in pixels, of the Gaussian blur that scanner_finish adds."""
    return max(0.45, 0.6 * dpi / 300)


def scanner_finish(pixels: np.ndarray, dpi: float, seed: int = 0) -> np.ndarray:
    """Return a copy of a uint8 scan with the slight blur and noise of a scanner."""
    rng = np.random.default_rng([seed, 99])
    work = cv2.GaussianBlur(pixels.astype(np.float32), (0, 0), scanner_blur_sigma(dpi))
    work += rng.standard_normal(work.shape[:2] + (1,), dtype=np.float32) * 0.9
    work += rng.standard_normal(work.shape, dtype=np.float32) * 0.5
    return np.clip(work + 0.5, 0, 255).astype(np.uint8)


def to_gray(pixels: np.ndarray) -> np.ndarray:
    """Turn an RGB scan into a grayscale scan, shape (H, W), same dtype."""
    if pixels.ndim == 2:
        return pixels.copy()
    return cv2.cvtColor(np.ascontiguousarray(pixels[:, :, :3]), cv2.COLOR_RGB2GRAY)


def to_uint16(pixels: np.ndarray) -> np.ndarray:
    """Turn a uint8 scan into a 16-bit scan with the same picture."""
    if pixels.dtype == np.uint16:
        return pixels.copy()
    return pixels.astype(np.uint16) * 257


# ---------------------------------------------------------------------------
# Background and pasting
# ---------------------------------------------------------------------------


def make_background(width_px: int, height_px: int, background: str = "light",
                    seed: int = 0, lid_level: float | None = None) -> np.ndarray:
    """Return an empty scanner background as float32 RGB, shape (H, W, 3).

    "light" is a light gray lid with slight noise and slightly uneven
    brightness. "dark" is a near-black background with noise.
    """
    if background not in ("light", "dark"):
        raise ValueError('background must be "light" or "dark"')
    w, h = int(width_px), int(height_px)
    rng = np.random.default_rng([seed, 1 if background == "dark" else 0, 5])
    if background == "light":
        level = LIGHT_LID_LEVEL if lid_level is None else lid_level
        tint = np.array([level, level - 0.5, level - 2.5], dtype=np.float32)
        uneven, noise = 3.0, 1.3
    else:
        level = DARK_LID_LEVEL if lid_level is None else lid_level
        tint = np.array([level, level, level + 1.0], dtype=np.float32)
        uneven, noise = 1.5, 2.0
    field = _smooth_noise(rng, w, h, 4) * uneven
    # A scanner lamp is a little weaker toward one side.
    field += np.linspace(0.0, -uneven, w, dtype=np.float32)[None, :]
    out = field[:, :, None] + tint[None, None, :]
    out += rng.standard_normal((h, w, 1), dtype=np.float32) * noise
    out += rng.standard_normal((h, w, 3), dtype=np.float32) * (noise * 0.4)
    return out


def _local_coords(shape, cx: float, cy: float, w: float, h: float, angle: float, pad: float):
    """Return (rows, cols, u, v) for the part of the canvas near a rectangle.

    u and v are each pixel center's position in the rectangle's own frame,
    measured from its middle. Returns None when nothing is on the canvas.
    """
    H, W = shape[:2]
    corners = PhotoBox((cx, cy), w, h, angle).corners()
    x0 = max(0, int(math.floor(corners[:, 0].min() - pad)))
    x1 = min(W, int(math.ceil(corners[:, 0].max() + pad)))
    y0 = max(0, int(math.floor(corners[:, 1].min() - pad)))
    y1 = min(H, int(math.ceil(corners[:, 1].max() + pad)))
    if x0 >= x1 or y0 >= y1:
        return None
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    X = (np.arange(x0, x1, dtype=np.float64) + 0.5 - cx).astype(np.float32)[None, :]
    Y = (np.arange(y0, y1, dtype=np.float64) + 0.5 - cy).astype(np.float32)[:, None]
    u = X * c + Y * s
    v = -X * s + Y * c
    return slice(y0, y1), slice(x0, x1), u, v


def _draw_shadow(canvas: np.ndarray, cx, cy, w, h, angle, dpi: float, strength: float) -> None:
    """Darken a thin soft line just outside a rectangle, in place.

    The line is about 0.3 mm wide on the top and left and about 0.6 mm wide
    and stronger on the bottom and right, like the shadow of a print's edge.
    """
    px_per_mm = dpi / MM_PER_INCH
    wide = 0.6 * px_per_mm
    found = _local_coords(canvas.shape, cx, cy, w, h, angle, wide + 2)
    if found is None:
        return
    rows, cols, u, v = found
    hw, hh = w / 2.0, h / 2.0
    out_u = np.maximum(np.abs(u) - hw, 0.0)
    out_v = np.maximum(np.abs(v) - hh, 0.0)
    dist = np.sqrt(out_u * out_u + out_v * out_v)
    strong_side = np.maximum(np.clip(u - hw + 0.5, 0.0, 1.0), np.clip(v - hh + 0.5, 0.0, 1.0))
    width = (0.3 + 0.3 * strong_side) * px_per_mm
    depth = (0.10 + 0.18 * strong_side) * strength
    fall = np.clip(1.0 - dist / np.maximum(width, 0.5), 0.0, 1.0)
    canvas[rows, cols] *= (1.0 - depth * fall * fall)[:, :, None]


def _paste_tile(canvas: np.ndarray, tile: np.ndarray, cx, cy, w, h, angle) -> None:
    """Paste a tile as a tilted w x h rectangle with soft edges, in place."""
    found = _local_coords(canvas.shape, cx, cy, w, h, angle, 2)
    if found is None:
        return
    rows, cols, u, v = found
    hw, hh = w / 2.0, h / 2.0
    th, tw = tile.shape[:2]
    # Position in the tile, in OpenCV index units (pixel centers at integers).
    map_x = (u + hw) * (tw / w) - 0.5
    map_y = (v + hh) * (th / h) - 0.5
    warped = cv2.remap(tile, map_x.astype(np.float32), map_y.astype(np.float32),
                       cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # Share of each pixel that lies inside the rectangle.
    outside = np.maximum(np.abs(u) - hw, np.abs(v) - hh)
    alpha = np.clip(0.5 - outside, 0.0, 1.0)[:, :, None]
    region = canvas[rows, cols]
    canvas[rows, cols] = region + (warped.astype(np.float32) - region) * alpha


def _build_tile(spec: PhotoSpec, w: float, h: float, dpi: float, seed: int,
                lid=None) -> np.ndarray:
    """Return the print as an upright uint8 RGB tile, white border included.

    lid: the background color, needed only for a spec with lid_edge.
    """
    tw, th = max(2, int(round(w))), max(2, int(round(h)))
    border = int(round(spec.white_border_inches * dpi))
    border = max(0, min(border, (min(tw, th) - 2) // 2))
    iw, ih = tw - 2 * border, th - 2 * border
    pic = spec.picture
    if pic is None:
        inner = make_picture(iw, ih, "scene", seed)
    elif isinstance(pic, str):
        inner = make_picture(iw, ih, pic, seed)
    else:
        inner = fit_picture(pic, iw, ih)
    if spec.bw is not None:
        inner = black_and_white(inner, spec.bw)
    if spec.lid_edge is not None:
        if lid is None:
            raise ValueError("lid_edge needs the background color")
        inner = fade_edge_to_color(inner, spec.lid_edge, spec.lid_edge_inches * dpi, lid, seed)
    if border == 0:
        return inner
    tile = np.empty((th, tw, 3), dtype=np.uint8)
    tile[:] = paper_white(spec.bw)
    tile[border:border + ih, border:border + iw] = inner
    return tile


def tile_seed(seed: int, index: int) -> int:
    """The seed make_scan uses to draw the print of specs[index].

    seed is the seed given to make_scan. A drawn picture and the grain of a
    lid_edge band depend on it.
    """
    return seed * 1000 + index


def print_face(spec: PhotoSpec, dpi: float, seed: int = 0, background: str = "light",
               lid_level: float | None = None) -> np.ndarray:
    """Return the print of one spec exactly as make_scan pastes it, upright.

    The result is uint8 RGB: the picture fitted to the print size in pixels,
    with its white border, black-and-white tone and lid_edge band. seed is
    tile_seed(scan seed, index of the spec); background and lid_level are the
    ones given to make_scan.
    """
    w, h = spec.size_inches[0] * dpi, spec.size_inches[1] * dpi
    return _build_tile(spec, w, h, dpi, seed, lid_color(background, lid_level))


def make_scan(specs, canvas_inches=(8.5, 11.7), dpi=150, background="light", seed=0,
              shadow=True, lid_level=None) -> tuple[np.ndarray, list[PhotoBox]]:
    """Build a fake scan. Returns (uint8 RGB pixels, true PhotoBox per spec).

    The boxes are in the same order as the specs; use output_order() for the
    program's numbering. A photo may hang off the canvas (its box then has
    touches_border set and still describes the whole print) and two photos
    may touch.

    shadow: True draws the thin shadow line around each print on a light
        background, False draws none, and a number scales its strength
        (0.2 gives a very faint line). A dark background never gets one.
    lid_level: brightness of the background, to override the default.

    A spec may set its own shadow strength (PhotoSpec.shadow), make the print
    black and white (PhotoSpec.bw), or make one side of the picture the
    color of the background (PhotoSpec.lid_edge).
    """
    width_px = int(round(canvas_inches[0] * dpi))
    height_px = int(round(canvas_inches[1] * dpi))
    canvas = make_background(width_px, height_px, background, seed, lid_level)

    placed = []
    boxes: list[PhotoBox] = []
    for index, spec in enumerate(specs):
        if not -45.0 <= spec.angle <= 45.0:
            raise ValueError("angle must be between -45 and 45 degrees")
        cx, cy = spec.center_inches[0] * dpi, spec.center_inches[1] * dpi
        w, h = spec.size_inches[0] * dpi, spec.size_inches[1] * dpi
        box = PhotoBox(center=(cx, cy), width=w, height=h, angle=float(spec.angle))
        corners = box.corners()
        box.touches_border = bool(
            corners[:, 0].min() < 1.0 or corners[:, 1].min() < 1.0
            or corners[:, 0].max() > width_px - 1.0 or corners[:, 1].max() > height_px - 1.0
        )
        boxes.append(box)
        placed.append((spec, cx, cy, w, h, tile_seed(seed, index)))

    def strength_of(setting) -> float:
        return float(setting) if not isinstance(setting, bool) else (1.0 if setting else 0.0)

    if background == "light":
        for spec, cx, cy, w, h, _ in placed:
            strength = strength_of(shadow if spec.shadow is None else spec.shadow)
            if strength > 0:
                _draw_shadow(canvas, cx, cy, w, h, spec.angle, dpi, strength)
    lid = lid_color(background, lid_level)
    for spec, cx, cy, w, h, face_seed in placed:
        tile = _build_tile(spec, w, h, dpi, face_seed, lid)
        _paste_tile(canvas, tile, cx, cy, w, h, spec.angle)

    return np.clip(canvas + 0.5, 0, 255).astype(np.uint8), boxes


# ---------------------------------------------------------------------------
# Clutter that the program must ignore
# ---------------------------------------------------------------------------


def _background_is_dark(pixels: np.ndarray) -> bool:
    edge = np.concatenate([pixels[0].ravel(), pixels[-1].ravel(),
                           pixels[:, 0].ravel(), pixels[:, -1].ravel()])
    return float(np.median(edge)) < 100


def add_paper_scrap(pixels: np.ndarray, center_inches, size_inches=(0.6, 0.35), angle=0.0,
                    dpi=150, color=(246, 244, 236), seed=0, shadow=True) -> np.ndarray:
    """Return a copy of an RGB scan with a small piece of paper added.

    The scrap may have any angle. Use a yellow color and a size of about
    1.5 inches for a sticky note.
    """
    rng = np.random.default_rng([seed, 31])
    canvas = pixels.astype(np.float32)
    cx, cy = center_inches[0] * dpi, center_inches[1] * dpi
    w, h = size_inches[0] * dpi, size_inches[1] * dpi
    if shadow and not _background_is_dark(pixels):
        _draw_shadow(canvas, cx, cy, w, h, angle, dpi, 1.0)
    tw, th = max(2, int(round(w))), max(2, int(round(h)))
    tile = np.empty((th, tw, 3), dtype=np.float32)
    tile[:] = np.array(color, dtype=np.float32)
    tile += rng.standard_normal((th, tw, 1), dtype=np.float32) * 1.5
    tile = np.clip(tile, 0, 255).astype(np.uint8)
    _paste_tile(canvas, tile, cx, cy, w, h, angle)
    return np.clip(canvas + 0.5, 0, 255).astype(np.uint8)


def add_side_shadow(pixels: np.ndarray, box: PhotoBox, side: str = "bottom",
                    width_px=(0.0, 20.0), strength: float = 0.45) -> np.ndarray:
    """Return a copy of an RGB scan with a shadow next to one side of a photo.

    The shadow lies on the background, just outside the given side of box
    ("top", "bottom", "left" or "right"). Its width grows evenly along the
    side from width_px[0] to width_px[1]: (0, 20) is a wedge, (6, 6) is a
    band of even width. A light background is darkened by `strength`. A dark
    one is made lighter instead, as a pale strip looks on a dark sheet.
    """
    if side not in ("top", "bottom", "left", "right"):
        raise ValueError(f"unknown side: {side!r}")
    canvas = pixels.astype(np.float32)
    cx, cy = box.center
    found = _local_coords(canvas.shape, cx, cy, box.width, box.height, box.angle,
                          max(width_px) + 4)
    if found is None:
        return pixels.copy()
    rows, cols, u, v = found
    if side in ("top", "bottom"):
        along, length = u, box.width
        out = (v if side == "bottom" else -v) - box.height / 2.0
    else:
        along, length = v, box.height
        out = (u if side == "right" else -u) - box.width / 2.0
    share = (along + length / 2.0) / length
    width = width_px[0] + (width_px[1] - width_px[0]) * share
    inside = (np.abs(along) <= length / 2.0) & (out >= 0.0) & (out < width)
    alpha = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 0.8)
    # The blur must not reach into the photo.
    alpha = np.where(out >= 0.0, alpha, 0.0)[:, :, None]
    if _background_is_dark(pixels):
        canvas[rows, cols] += 90.0 * strength * alpha
    else:
        canvas[rows, cols] *= 1.0 - strength * alpha
    return np.clip(canvas + 0.5, 0, 255).astype(np.uint8)


def add_dust_specks(pixels: np.ndarray, count=40, dpi=150, seed=0, max_size_mm=0.7) -> np.ndarray:
    """Return a copy of an RGB scan with dust specks and a few short hairs.

    Specks are dark on a light background and light on a dark one.
    """
    rng = np.random.default_rng([seed, 47])
    out = pixels.copy()
    H, W = out.shape[:2]
    dark = _background_is_dark(pixels)
    px_per_mm = dpi / MM_PER_INCH
    shift = 4  # sub-pixel drawing
    scale = 1 << shift
    for i in range(count):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        tone = float(rng.uniform(150, 215) if dark else rng.uniform(60, 150))
        color = (tone, tone, tone)
        if i % 8 == 7:  # a short hair
            length = rng.uniform(1.0, 3.0) * px_per_mm
            direction = rng.uniform(0, math.pi)
            x2, y2 = x + length * math.cos(direction), y + length * math.sin(direction)
            cv2.line(out, (int(x * scale), int(y * scale)), (int(x2 * scale), int(y2 * scale)),
                     color, 1, cv2.LINE_AA, shift)
        else:
            radius = rng.uniform(0.15, max_size_mm) * px_per_mm / 2.0
            cv2.circle(out, (int(x * scale), int(y * scale)), max(1, int(radius * scale)),
                       color, -1, cv2.LINE_AA, shift)
    return out


# ---------------------------------------------------------------------------
# Layout check
# ---------------------------------------------------------------------------


def _spec_corners(spec: PhotoSpec) -> np.ndarray:
    box = PhotoBox(spec.center_inches, spec.size_inches[0], spec.size_inches[1], spec.angle)
    return box.corners().astype(np.float32)


def _point_to_segment(p, a, b) -> float:
    ab, ap = b - a, p - a
    t = float(np.clip(np.dot(ap, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(ap - t * ab))


def smallest_gap_inches(specs, canvas_inches=(8.5, 11.7)) -> float:
    """Smallest free distance in a layout, in inches.

    It is the smallest distance between two prints or between a print and
    the edge of the glass. Prints that overlap give 0, and a print that
    hangs off the glass gives a negative number. The program needs about
    3 mm (0.12 inch).
    """
    corners = [_spec_corners(spec) for spec in specs]
    best = math.inf
    for pts in corners:
        best = min(best, float(pts[:, 0].min()), float(pts[:, 1].min()),
                   float(canvas_inches[0] - pts[:, 0].max()),
                   float(canvas_inches[1] - pts[:, 1].max()))
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            area, _ = cv2.intersectConvexConvex(a, b)
            if area > 0:
                return min(best, 0.0)
            for p, q in ((a, b), (b, a)):
                for point in p:
                    for k in range(4):
                        best = min(best, _point_to_segment(point, q[k], q[(k + 1) % 4]))
    return best


# ---------------------------------------------------------------------------
# Numbering
# ---------------------------------------------------------------------------


def output_order(boxes: list[PhotoBox]) -> list[int]:
    """Return the indexes of the boxes in the program's numbering order.

    Top to bottom, then left to right. A photo joins a row when its center is
    within half a photo height of the center of the row's first photo.
    """
    by_height = sorted(range(len(boxes)), key=lambda i: boxes[i].center[1])
    rows: list[list[int]] = []
    for i in by_height:
        if rows:
            first = boxes[rows[-1][0]]
            if boxes[i].center[1] - first.center[1] <= 0.5 * first.height:
                rows[-1].append(i)
                continue
        rows.append([i])
    order: list[int] = []
    for row in rows:
        order.extend(sorted(row, key=lambda i: boxes[i].center[0]))
    return order
