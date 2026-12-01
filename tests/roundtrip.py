"""Round trips: original photos in, a fake scan, the real command, photos out.

A round trip builds a fake scan from known pictures, saves it to a file,
runs the photosplit command on it, and compares every output file with the
print it came from. The expected print is made again from the original photo
file (or the drawn picture), never from the scan pixels, so a mistake in the
scan or in the crop shows up as a difference.

The pictures are real photos from samples/photos/ when that folder exists
(tools/make_samples.py downloads them). Every case can also run with drawn
pictures from synth.py, which needs no download.

Downloaded photos are untrusted files. They are only ever opened as images
with Pillow.

Import it from a test as "import roundtrip" (pytest puts the tests folder on
the import path).
"""

from __future__ import annotations

import contextlib
import io
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from photosplit import cli
from photosplit.crop import crop_photo
from photosplit.imagefile import read_image
from photosplit.model import PhotoBox, ScanImage
from synth import (MM_PER_INCH, PAPER_WHITE, PhotoSpec, fade_edge_to_color, fit_picture,
                   lid_color, make_picture, make_scan, output_order, print_face,
                   scanner_blur_sigma, scanner_finish, smallest_gap_inches, tile_seed)

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "samples" / "photos"

# Set this to a folder to save a picture of every comparison there: the
# output, the expected print and their difference, side by side.
DEBUG_DIR_VARIABLE = "ROUNDTRIP_DEBUG_DIR"

# ---------------------------------------------------------------------------
# Limits of the comparison
# ---------------------------------------------------------------------------
#
# All differences are in levels of 0..255, averaged over the color channels,
# after both images are blurred by COMPARE_BLUR_MM. Sizes in pixels are given
# at 300 dpi and scaled with the resolution.
#
# The numbers were measured over the cases of tests/test_roundtrip.py and 60
# more random layouts (random_case seeds 100 to 159), 498 photos in all,
# with real photos and with drawn pictures, in three ways: a crop at the
# true box (photosplit.crop.crop_photo with the box synth.make_scan
# returns), the outputs of the real command, and crops at boxes that are
# wrong on purpose (see the negative controls in the test file). The limits
# sit well above the first two and below the third.
#
# The family cases (family_cases() in the test file: old snapshots, high-key
# portraits, fog, panoramas, texture, a near-white lid, prints in the glass
# corner) were measured after the limits were set, 84 outputs with real
# photos and drawn pictures. Their worst values: size error 3 px, extra
# 2.25 px, missing 2.25 px (a portrait on a white backdrop on a 246 lid),
# mean 1.46, block 11.5 and strip 8.5 (the 8x2 inch panorama of a detailed
# mountain face), lid share 0.

# Output width and height may differ from the print by this many pixels.
# Measured on the outputs of the program: 0 px for 425 of 498 photos, 1 px
# for 40, 2 px for 26, 3 px for 7. A box 0.5 mm too small or too large is
# 6 px off or more.
SIZE_TOLERANCE_PX = 4
# How far the output may reach past the print on one side, so that this
# strip of the output shows lid. Measured: at most 2.75 px (3 photos of
# 498); a crop at the true box gives at most 0.5 px (the program cuts an
# untilted photo at whole pixels).
EXTRA_LIMIT_PX = 4
# How much of the print the output may leave out on one side. This limit is
# lower than the one for lid: the program must never cut into the photo.
# Measured: at most 2 px (2 photos of 498, 0.17 mm at 300 dpi), otherwise
# 1 px or less. A box that cuts 0.5 mm leaves out 6 px.
MISSING_LIMIT_PX = 3
# Whole-pixel shifts tried to line the output up with the print, in each
# direction, around no shift and around a rough shift found on small copies.
# A part of a pixel is added on top, see _best_shift().
SHIFT_WINDOW_PX = 3
# Pixels left out on each side of the part where output and print overlap,
# before the mean, block and strip measures. The outermost pixels mix paper
# and lid, and the blur of the scanner and of the comparison spreads that
# into the next ones.
MARGIN_PX = 3
# Both images are blurred this much before they are compared, to absorb the
# two resamplings (pasting the print, turning it back) and the JPEG noise.
COMPARE_BLUR_MM = 25.4 / 300  # 1 pixel at 300 dpi
# Side of the square blocks for the worst-block measure.
BLOCK_PX = 32
# The strips along each side: depth into the photo and length of one piece
# along the side.
STRIP_DEPTH_PX = 8
STRIP_PIECE_PX = 64

# Mean difference over the whole output. Measured: at most 1.45 on the
# program's outputs (real photos; 0.66 with drawn pictures) and 0.71 on a
# crop at the true box. The right photo turned 180 degrees or mirrored, or
# another photo, gives 5.2 or more.
MEAN_LIMIT = 3.0
# Mean difference of the worst block. Measured: at most 10.3 on the
# program's outputs (a detailed photo whose 0.1 degree tilt was not turned
# back; 8.0 for the next one) and 5.8 on a crop at the true box. A box with
# a tilt 1 degree off gives 38 or more at a corner, and 8 only where the
# picture is as dark as the dark lid (the strip measure catches that one).
# A turned, mirrored or wrong photo gives 25 or more. A box that is moved,
# cut or grown shows up in the extra and missing measures instead, because
# the shift search lines the rest of the picture up exactly.
BLOCK_LIMIT = 15.0
# Mean difference of the worst piece of the strips along the sides.
# Measured: at most 7.9 on the program's outputs, 4.9 on a crop at the true
# box. A tilt 1 degree off gives 13 or more, and more than 25 in all cases
# but one. It is there for a thin wedge of lid along one side, which a block
# averages away.
STRIP_LIMIT = 14.0
# A strip pixel "looks like lid" when it is within LID_NEAR levels of the
# lid color while the print at that place is LID_FAR levels or more away
# from it. Measured share in the worst strip piece: at most 0.02 on the
# program's outputs, 0.8 or more for a tilt 1 degree off on most cases.
LID_NEAR = 8.0
LID_FAR = 16.0
LID_SHARE_LIMIT = 0.25


def scaled(px_at_300: float, dpi: float) -> int:
    """A length given in pixels at 300 dpi, at another resolution."""
    return max(1, int(round(px_at_300 * dpi / 300.0)))


# ---------------------------------------------------------------------------
# Photos
# ---------------------------------------------------------------------------

# Which set folders each kind of picture comes from, in this order. Files
# are taken by their sorted position, so a pick such as ("color", 30) only
# stays the same photo while these folders do not change. "" is
# samples/photos/ itself. The photos of samples/photos/varied/ are picked by
# their file name instead, ("file", "varied/fog_altaussee.jpg"), so that
# adding photos to that folder never changes another pick. An index past
# the end of a list starts again from the first photo.
PHOTO_FOLDERS = {
    "color": ("", "color2"),
    "bw": ("bw_picsum", "bw_historic"),
    # Snow, white walls, pale or blown-out skies: pictures that are near
    # white along an edge.
    "bright": ("hard",),
    "night": ("hard",),
}
BRIGHT_WORDS = ("snow", "sky", "white", "skier", "beach", "overexposed", "summit")
NIGHT_WORDS = ("night",)


def photos_available() -> bool:
    """True when downloaded photos exist under samples/photos/."""
    return any(photo_files("color"))


def photo_files(kind: str) -> list[Path]:
    """The photo files of one kind, in the fixed order picks use."""
    files: list[Path] = []
    for folder in PHOTO_FOLDERS[kind]:
        where = PHOTOS / folder if folder else PHOTOS
        if not where.is_dir():
            continue
        names = sorted(p for p in where.glob("*.jpg") if p.is_file())
        if kind == "bright":
            names = [p for p in names if any(w in p.stem for w in BRIGHT_WORDS)]
        elif kind == "night":
            names = [p for p in names if any(w in p.stem for w in NIGHT_WORDS)]
        files.extend(names)
    return files


def pick_photo(kind: str, index: int | str) -> Path | None:
    """The photo at a fixed place in the list of one kind, or None.

    kind "file" names one file under samples/photos/ by its path there.
    """
    if kind == "file":
        path = PHOTOS / str(index)
        return path if path.is_file() else None
    files = photo_files(kind)
    if not files:
        return None
    return files[index % len(files)]


def load_photo(path: Path, size_inches, gray: bool = False, darken: bool = False) -> np.ndarray:
    """Read a photo file as uint8 RGB (or gray), turned to suit the print.

    A print whose long side lies the other way from the photo's long side
    gets the photo turned a quarter turn, as tools/make_samples.py does.
    darken makes a daylight photo look like a night photo.
    """
    with Image.open(path) as img:
        img.load()
        pic = np.asarray(img.convert("L" if gray else "RGB"))
    if (pic.shape[1] >= pic.shape[0]) != (size_inches[0] >= size_inches[1]):
        pic = np.ascontiguousarray(np.rot90(pic))
    if darken:
        pic = (pic.astype(np.float32) * 0.16 + 9).astype(np.uint8)
    return pic


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass
class Print:
    """One print on the glass.

    picture: the kind of photo ("color", "bw", "bright", "night") and its
        place in that list, or ("file", path under samples/photos/), used
        when photos are downloaded.
    drawn: the synth.make_picture style used without downloads.
    darken: make the photo look like a night photo.
    white_edge: None, or the side ("top", "bottom", "left", "right") along
        which the picture is paper white for its whole length, like a
        blown-out sky or a white wall. The white is flat for the first 60%
        of white_edge_inches and fades into the picture further in. Unlike
        lid_edge it is the white of the paper (synth.PAPER_WHITE), which is
        lighter than a light lid, as on a real print.
    The other fields are those of synth.PhotoSpec.
    """

    center: tuple[float, float]
    size: tuple[float, float]
    angle: float = 0.0
    border: float = 0.0
    picture: tuple[str, int | str] = ("color", 0)
    drawn: str = "scene"
    darken: bool = False
    white_edge: str | None = None
    white_edge_inches: float = 0.5
    shadow: float | None = None
    bw: str | None = None
    lid_edge: str | None = None
    lid_edge_inches: float = 0.6


@dataclass
class Case:
    """One fake scan and how it is saved.

    fmt: "jpeg" (quality 92), "png", or "tiff16" (16-bit TIFF).
    record_dpi: False saves the file without a resolution value.
    lid_level: brightness of the lid, None for the synth default (236 for a
        light lid). Some lids scan almost as white as photo paper (250).
    glass_gap_mm: the smallest gap the layout keeps to the edge of the glass.
        README.md asks for about 3 mm; a print pushed into a corner of the
        glass has less.
    expect_doubt: a doubt the program is meant to report for this scan (the
        exit code is then 1), or None when the scan must come out fine.
    """

    name: str
    prints: list[Print]
    dpi: int = 300
    background: str = "light"
    fmt: str = "jpeg"
    gray: bool = False
    record_dpi: bool = True
    canvas: tuple[float, float] = (8.5, 11.7)
    seed: int = 0
    lid_level: float | None = None
    glass_gap_mm: float = 3.0
    expect_doubt: str | None = None


@dataclass
class Made:
    """A fake scan on disk, with what was pasted on it."""

    case: Case
    path: Path
    pixels: np.ndarray            # the scan as saved, uint8 or uint16
    specs: list[PhotoSpec]
    truth: list[PhotoBox]         # same order as specs
    sources: list[Path | None]    # the photo file of each print, or None
    use_photos: bool


def missing_photos(case: Case) -> list[str]:
    """The photo picks of a case that have no file under samples/photos/."""
    return [f"{p.picture[0]} {p.picture[1]}" for p in case.prints
            if pick_photo(*p.picture) is None]


def picture_of(p: Print, source: Path | None, dpi: float, face_seed: int) -> np.ndarray | str:
    """The picture of one print: read again from its photo file, or drawn.

    The scan and the expected print both call this, so both get the same
    picture. A drawn picture without white_edge stays a synth style name.
    """
    if source is None and p.white_edge is None:
        return p.drawn
    border = int(round(p.border * dpi))
    inner_w = int(round(p.size[0] * dpi)) - 2 * border
    inner_h = int(round(p.size[1] * dpi)) - 2 * border
    if source is not None:
        pic = load_photo(source, p.size, darken=p.darken)
    else:
        pic = make_picture(inner_w, inner_h, p.drawn, face_seed)
    if p.white_edge is None:
        return pic
    # Fit first, so that the center crop of synth.fit_picture cannot cut the
    # white side away. Fitting a picture of the right size changes nothing.
    pic = fit_picture(pic, inner_w, inner_h)
    return fade_edge_to_color(pic, p.white_edge, p.white_edge_inches * dpi, PAPER_WHITE,
                              face_seed)


def _spec(p: Print, use_photos: bool, dpi: float,
          face_seed: int) -> tuple[PhotoSpec, Path | None]:
    source = None
    if use_photos:
        source = pick_photo(*p.picture)
        if source is None:
            raise FileNotFoundError(f"no photo for {p.picture} under {PHOTOS}")
    spec = PhotoSpec(p.center, p.size, p.angle, white_border_inches=p.border,
                     picture=picture_of(p, source, dpi, face_seed), bw=p.bw,
                     lid_edge=p.lid_edge, lid_edge_inches=p.lid_edge_inches,
                     shadow=p.shadow)
    return spec, source


def save_scan_file(path: Path, pixels: np.ndarray, case: Case) -> None:
    """Save scan pixels in the case's file format."""
    dpi = (case.dpi, case.dpi) if case.record_dpi else None
    if case.fmt == "tiff16":
        options = {"photometric": "rgb" if pixels.ndim == 3 else "minisblack"}
        if dpi:
            options.update(resolution=dpi, resolutionunit="INCH")
        tifffile.imwrite(path, pixels, **options)
        return
    options = {} if dpi is None else {"dpi": dpi}
    if case.fmt == "jpeg":
        options["quality"] = 92
        Image.fromarray(pixels).save(path, format="JPEG", **options)
    elif case.fmt == "png":
        # Light compression: the file is read once, and saving is faster.
        Image.fromarray(pixels).save(path, format="PNG", compress_level=1, **options)
    else:
        raise ValueError(f"unknown format {case.fmt!r}")


EXTENSIONS = {"jpeg": ".jpg", "png": ".png", "tiff16": ".tif"}


def finish(pixels: np.ndarray, case: Case) -> np.ndarray:
    """Add the scanner blur and noise, then turn to gray or 16 bits."""
    out = scanner_finish(pixels, case.dpi, case.seed)
    if case.gray:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    if case.fmt == "tiff16":
        out = out.astype(np.uint16) * 257
    return out


def build(case: Case, folder: Path, use_photos: bool) -> Made:
    """Build the fake scan of a case and save it in folder."""
    specs, sources = zip(*(_spec(p, use_photos, case.dpi, tile_seed(case.seed, i))
                           for i, p in enumerate(case.prints)))
    pixels, truth = make_scan(list(specs), canvas_inches=case.canvas, dpi=case.dpi,
                              background=case.background, seed=case.seed,
                              lid_level=case.lid_level)
    pixels = finish(pixels, case)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case.name}{EXTENSIONS[case.fmt]}"
    save_scan_file(path, pixels, case)
    return Made(case, path, pixels, list(specs), truth, list(sources), use_photos)


def run_photosplit(made: Made, out_dir: Path) -> tuple[int, str, list[ScanImage]]:
    """Run the real command on the scan file.

    Returns (exit code, printed report, output images in the program's
    numbering order). An output image holds its pixels and what its file
    records: format and resolution.
    """
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli.main([str(made.path), "-o", str(out_dir)])
    stem, ext = made.path.stem, made.path.suffix
    outputs = []
    number = 1
    while (out_dir / f"{stem}_{number}{ext}").exists():
        outputs.append(read_image(out_dir / f"{stem}_{number}{ext}"))
        number += 1
    return code, stdout.getvalue() + stderr.getvalue(), outputs


# ---------------------------------------------------------------------------
# The expected print
# ---------------------------------------------------------------------------


def expected_print(made: Made, index: int) -> np.ndarray:
    """The print of specs[index] as it should come out, as float32.

    It is made again from the original photo file (or the drawn picture
    style), not from the scan: the picture fitted to the print size, with
    its border and tone, then blurred like the scanner blurs. A gray scan
    gives a gray print.
    """
    case, p = made.case, made.case.prints[index]
    fresh = picture_of(p, made.sources[index], case.dpi, tile_seed(case.seed, index))
    spec = replace(made.specs[index], picture=fresh)
    face = print_face(spec, case.dpi, tile_seed(case.seed, index), case.background,
                      case.lid_level)
    if case.gray:
        face = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    face = face.astype(np.float32)
    return cv2.GaussianBlur(face, (0, 0), scanner_blur_sigma(case.dpi))


def as_levels(pixels: np.ndarray) -> np.ndarray:
    """Output pixels as float32 levels 0..255, with no channel axis for gray."""
    out = pixels.astype(np.float32)
    if pixels.dtype == np.uint16:
        out /= 257.0
    if out.ndim == 3 and out.shape[2] == 1:
        out = out[:, :, 0]
    return out


def lid_levels(case: Case) -> np.ndarray:
    """The lid color in the same channels as the outputs."""
    rgb = np.array(lid_color(case.background, case.lid_level), dtype=np.float32)
    if case.gray:
        return np.array([rgb @ np.array([0.299, 0.587, 0.114], np.float32)])
    return rgb


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


@dataclass
class Comparison:
    """How one output differs from the print it should be.

    size_error: (output width - print width, output height - print height).
    shift: (dx, dy), the output pixel (x + dx, y + dy) shows print pixel
        (x, y) best. It can hold parts of a pixel.
    offset: the whole pixels of shift.
    extra: how many pixels the output reaches past the print on its worst
        side (that strip shows lid), and which side.
    missing: how many pixels of the print the output leaves out on its
        worst side, and which side.
    mean: mean difference over the output, MARGIN_PX in from each side.
    block: mean difference of the worst BLOCK_PX square, and where it is in
        the output (x, y of its top-left corner).
    strip: mean difference of the worst piece of the strips along the sides,
        and which side.
    lid_share: the largest share of pixels in one strip piece that look like
        the lid while the print there does not, and which side.
    """

    size_error: tuple[int, int]
    shift: tuple[float, float]
    offset: tuple[int, int]
    extra: float
    extra_side: str
    missing: float
    missing_side: str
    mean: float
    block: float
    block_at: tuple[int, int]
    strip: float
    strip_side: str
    lid_share: float
    lid_side: str
    dpi: float
    problems: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"size error {self.size_error}, shift {self.shift}, extra {self.extra:.2f} "
                f"({self.extra_side}), missing {self.missing:.2f} ({self.missing_side}), "
                f"mean {self.mean:.2f}, "
                f"worst block {self.block:.1f} at {self.block_at}, worst strip "
                f"{self.strip:.1f} ({self.strip_side}), lid share {self.lid_share:.2f} "
                f"({self.lid_side})")

    @property
    def ok(self) -> bool:
        return not self.problems


def _blur(image: np.ndarray, dpi: float) -> np.ndarray:
    sigma = COMPARE_BLUR_MM * dpi / MM_PER_INCH
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _channel_mean(diff: np.ndarray) -> np.ndarray:
    return diff.mean(axis=2) if diff.ndim == 3 else diff


def _gray(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=2) if img.ndim == 3 else img


def _move(image: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """Move a picture right by fx and down by fy pixels (parts of a pixel)."""
    if fx == 0 and fy == 0:
        return image
    matrix = np.array([[1.0, 0.0, fx], [0.0, 1.0, fy]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


FRACTIONS = (-0.5, -0.25, 0.0, 0.25, 0.5)


def _coarse_shift(o: np.ndarray, e: np.ndarray) -> tuple[int, int]:
    """A rough shift found on small copies, for outputs that are far off.

    The middle half of the output is looked for anywhere in the print, up to
    a third of the print's size outside it. This finds a box that cut off or
    took in a wide strip, so that the measures below name the right side.
    """
    factor = max(1, int(round(max(o.shape) / 400)))
    o_s = cv2.resize(o, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    e_s = cv2.resize(e, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    h, w = o_s.shape
    template = o_s[h // 4:h // 4 + h // 2, w // 4:w // 4 + w // 2]
    pad = max(e_s.shape) // 3
    padded = cv2.copyMakeBorder(e_s, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    if template.shape[0] > padded.shape[0] or template.shape[1] > padded.shape[1]:
        return 0, 0
    scores = cv2.matchTemplate(padded, template, cv2.TM_SQDIFF)
    _, _, (mx, my), _ = cv2.minMaxLoc(scores)
    return (w // 4 - (mx - pad)) * factor, (h // 4 - (my - pad)) * factor


def _search(o: np.ndarray, e: np.ndarray, around: tuple[int, int],
            window: int) -> tuple[float, tuple[int, int], tuple[slice, slice, slice, slice]]:
    """The best whole-pixel shift within window of `around`.

    Compares the middle half of the part where output and print overlap.
    Returns (score, shift, where in o and in e that middle part is).
    """
    ax, ay = around
    oh, ow = o.shape
    eh, ew = e.shape
    x0, x1 = max(0, ax) + window, min(ow, ew + ax) - window
    y0, y1 = max(0, ay) + window, min(oh, eh + ay) - window
    if x1 - x0 < 8 or y1 - y0 < 8:
        return math.inf, around, None
    # The middle half of that overlap, in output coordinates.
    mx0, mx1 = x0 + (x1 - x0) // 4, x0 + 3 * (x1 - x0) // 4
    my0, my1 = y0 + (y1 - y0) // 4, y0 + 3 * (y1 - y0) // 4
    best, best_shift = math.inf, around
    for dy in range(ay - window, ay + window + 1):
        for dx in range(ax - window, ax + window + 1):
            part = o[my0:my1, mx0:mx1]
            ref = e[my0 - dy:my1 - dy, mx0 - dx:mx1 - dx]
            score = float(np.abs(part - ref).mean())
            if score < best:
                best, best_shift = score, (dx, dy)
    dx, dy = best_shift
    where = (slice(my0, my1), slice(mx0, mx1), slice(my0 - dy, my1 - dy),
             slice(mx0 - dx, mx1 - dx))
    return best, best_shift, where


def _best_shift(out: np.ndarray, exp: np.ndarray,
                window: int) -> tuple[tuple[int, int], tuple[float, float]]:
    """The shift that lines the output up with the print.

    Returns the whole pixels (dx, dy) and the part of a pixel (fx, fy): the
    print moved by (fx, fy) and then by (dx, dy) matches the output best.
    Whole pixels are tried within the window around no shift and around the
    rough shift of _coarse_shift(); the better one wins. The part of a pixel
    matters because the program cuts an untilted photo at whole pixels,
    which can move it by up to half a pixel. Everything is tried on a gray
    copy of the middle of the images, which is enough to find the shift and
    much faster than the whole picture.
    """
    o, e = _gray(out), _gray(exp)
    tries = [_search(o, e, (0, 0), window)]
    rough = _coarse_shift(o, e)
    if max(abs(rough[0]), abs(rough[1])) > window:
        tries.append(_search(o, e, rough, window))
    score, whole, where = min(tries, key=lambda t: t[0])
    if where is None:
        return (0, 0), (0.0, 0.0)
    orows, ocols, erows, ecols = where
    part = o[orows, ocols]
    best, fraction = math.inf, (0.0, 0.0)
    for fy in FRACTIONS:
        for fx in FRACTIONS:
            moved = _move(e, fx, fy)[erows, ecols]
            value = float(np.abs(part - moved).mean())
            if value < best - 1e-6:
                best, fraction = value, (fx, fy)
    return whole, fraction


def compare(output: np.ndarray, expected: np.ndarray, dpi: float,
            lid: np.ndarray) -> Comparison:
    """Compare one output (levels 0..255) with the print it should be.

    expected is the float32 print from expected_print(). lid is the lid color
    in the same channels. The returned Comparison lists the problems found;
    an empty list means the output is the print.
    """
    out = output.astype(np.float32)
    exp = expected.astype(np.float32)
    if (out.ndim == 3) != (exp.ndim == 3):
        raise ValueError("output and print must both be color or both be gray")
    oh, ow = out.shape[:2]
    eh, ew = exp.shape[:2]
    size_error = (ow - ew, oh - eh)
    tol = scaled(SIZE_TOLERANCE_PX, dpi)
    window = scaled(SHIFT_WINDOW_PX, dpi)
    margin = scaled(MARGIN_PX, dpi)
    block_px = scaled(BLOCK_PX, dpi)
    depth = scaled(STRIP_DEPTH_PX, dpi)
    piece = scaled(STRIP_PIECE_PX, dpi)

    ob, eb = _blur(out, dpi), _blur(exp, dpi)
    (dx, dy), (fx, fy) = _best_shift(ob, eb, window)
    eb = _move(eb, fx, fy)
    # How far the output reaches past the print on each side (extra, lid
    # taken in) and how much of the print it leaves out (missing).
    reach = {"left": dx + fx, "top": dy + fy,
             "right": ow - (ew + dx + fx), "bottom": oh - (eh + dy + fy)}
    extra_side = max(reach, key=lambda k: reach[k])
    missing_side = min(reach, key=lambda k: reach[k])
    extra = max(0.0, reach[extra_side])
    missing = max(0.0, -reach[missing_side])

    # Difference at each output pixel. Output pixels with no print pixel
    # behind them (when the output is larger, or shifted) are NaN.
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(ow, ew + dx), min(oh, eh + dy)
    o_part = ob[y0:y1, x0:x1]
    e_part = eb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    diff = np.full((oh, ow), np.nan, np.float32)
    diff[y0:y1, x0:x1] = _channel_mean(np.abs(o_part - e_part))
    # Pixels that look like lid in the output but not in the print.
    lid_like = np.zeros((oh, ow), np.float32)
    lid_like[y0:y1, x0:x1] = ((_channel_mean(np.abs(o_part - lid)) <= LID_NEAR)
                              & (_channel_mean(np.abs(e_part - lid)) >= LID_FAR))

    # The part where output and print overlap, MARGIN_PX in from its sides.
    inner = diff[y0 + margin:y1 - margin, x0 + margin:x1 - margin]
    if inner.size == 0:
        inner = diff[y0:y1, x0:x1]
    mean = float(np.nanmean(inner)) if not np.isnan(inner).all() else math.inf

    # Worst block, half a block apart.
    block, block_at = 0.0, (0, 0)
    ih, iw = inner.shape
    step = max(1, block_px // 2)
    for by in range(0, max(1, ih - block_px + 1), step):
        for bx in range(0, max(1, iw - block_px + 1), step):
            part = inner[by:by + block_px, bx:bx + block_px]
            if np.isnan(part).all():
                continue
            value = float(np.nanmean(part))
            if value > block:
                block, block_at = value, (bx + x0 + margin, by + y0 + margin)

    # Strips along each side of the overlap, from MARGIN_PX in. The pixels
    # outside them are the soft paper edge and the few pixels of lid that
    # the extra limit allows.
    a, b = margin, margin + depth
    rows, cols = slice(y0, y1), slice(x0, x1)
    strips = {
        "top": (diff[y0 + a:y0 + b, cols], lid_like[y0 + a:y0 + b, cols]),
        "bottom": (diff[y1 - b:y1 - a, cols], lid_like[y1 - b:y1 - a, cols]),
        "left": (diff[rows, x0 + a:x0 + b].T, lid_like[rows, x0 + a:x0 + b].T),
        "right": (diff[rows, x1 - b:x1 - a].T, lid_like[rows, x1 - b:x1 - a].T),
    }
    strip, strip_side, lid_share, lid_side = 0.0, "", 0.0, ""
    for side, (d, s) in strips.items():
        length = d.shape[1]
        for start in range(0, max(1, length - piece + 1), max(1, piece // 2)):
            part = d[:, start:start + piece]
            if part.size == 0 or np.isnan(part).all():
                continue
            value = float(np.nanmean(part))
            share = float(s[:, start:start + piece].mean())
            if value > strip:
                strip, strip_side = value, side
            if share > lid_share:
                lid_share, lid_side = share, side

    result = Comparison(size_error, (dx + fx, dy + fy), (dx, dy), extra, extra_side,
                        missing, missing_side, mean, block, block_at, strip, strip_side,
                        lid_share, lid_side, dpi)
    if abs(size_error[0]) > tol or abs(size_error[1]) > tol:
        result.problems.append(f"size is off by {size_error} px (limit {tol})")
    if extra > scaled(EXTRA_LIMIT_PX, dpi):
        result.problems.append(f"{extra:.2f} px of lid on the {extra_side} side "
                               f"(limit {scaled(EXTRA_LIMIT_PX, dpi)})")
    if missing > scaled(MISSING_LIMIT_PX, dpi):
        result.problems.append(f"{missing:.2f} px of the print cut off on the {missing_side} "
                               f"side (limit {scaled(MISSING_LIMIT_PX, dpi)})")
    if mean > MEAN_LIMIT:
        result.problems.append(f"mean difference {mean:.2f} (limit {MEAN_LIMIT})")
    if block > BLOCK_LIMIT:
        result.problems.append(f"worst block {block:.1f} at {block_at} (limit {BLOCK_LIMIT})")
    if strip > STRIP_LIMIT:
        result.problems.append(f"worst strip {strip:.1f} on the {strip_side} side "
                               f"(limit {STRIP_LIMIT})")
    if lid_share > LID_SHARE_LIMIT:
        result.problems.append(f"{lid_share:.0%} of a strip on the {lid_side} side looks "
                               f"like lid (limit {LID_SHARE_LIMIT:.0%})")
    return result


def compare_output(made: Made, number: int, output: np.ndarray) -> Comparison:
    """Compare output number `number` (0-based, program order) with its print."""
    index = output_order(made.truth)[number]
    expected = expected_print(made, index)
    result = compare(as_levels(output), expected, made.case.dpi, lid_levels(made.case))
    save_debug(made, number, output, expected, result)
    return result


FILE_FORMATS = {"jpeg": "JPEG", "png": "PNG", "tiff16": "TIFF"}


def file_problems(made: Made, image: ScanImage) -> list[str]:
    """What is wrong with an output file apart from its picture.

    An output keeps the format of the scan (a JPEG is saved again as JPEG),
    its bit depth, color or gray, and the resolution the scan records.
    """
    case = made.case
    problems = []
    if image.format != FILE_FORMATS[case.fmt]:
        problems.append(f"saved as {image.format}, the scan is {FILE_FORMATS[case.fmt]}")
    want_dtype = np.uint16 if case.fmt == "tiff16" else np.uint8
    if image.pixels.dtype != want_dtype:
        problems.append(f"pixels are {image.pixels.dtype}, the scan has {np.dtype(want_dtype)}")
    is_gray = image.pixels.ndim == 2 or image.pixels.shape[2] == 1
    if is_gray != case.gray:
        problems.append("gray output from a color scan" if is_gray
                        else "color output from a gray scan")
    if case.record_dpi and (image.dpi is None or abs(image.dpi - case.dpi) > 0.5):
        problems.append(f"records {image.dpi} dpi, the scan records {case.dpi}")
    return problems


def true_crop(made: Made, index: int, box: PhotoBox | None = None) -> np.ndarray:
    """Crop the scan at the true box of specs[index], or at another box.

    This is what a perfect program would write, and with a wrong box on
    purpose, what a program with that mistake would write.
    """
    box = made.truth[index] if box is None else box
    return as_levels(crop_photo(made.pixels, box, made.case.dpi))


def save_debug(made: Made, number: int, output: np.ndarray, expected: np.ndarray,
               result: Comparison, label: str = "") -> None:
    """Save output, print and difference side by side when DEBUG_DIR_VARIABLE is set."""
    folder = os.environ.get(DEBUG_DIR_VARIABLE)
    if not folder:
        return
    out = as_levels(output)
    exp = expected
    h = max(out.shape[0], exp.shape[0])
    w = max(out.shape[1], exp.shape[1])

    def pad(img):
        canvas = np.full((h, w) + img.shape[2:], 128, np.float32)
        canvas[:img.shape[0], :img.shape[1]] = img
        return canvas

    dx, dy = result.offset
    diff = np.zeros_like(pad(out))
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(out.shape[1], exp.shape[1] + dx), min(out.shape[0], exp.shape[0] + dy)
    diff[y0:y1, x0:x1] = np.abs(out[y0:y1, x0:x1] - exp[y0 - dy:y1 - dy, x0 - dx:x1 - dx]) * 4
    row = np.concatenate([pad(out), pad(exp), diff], axis=1)
    row = np.clip(row, 0, 255).astype(np.uint8)
    scale = min(1.0, 2400 / row.shape[1])
    row = cv2.resize(row, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kind = "photo" if made.use_photos else "drawn"
    name = f"{made.case.name}_{kind}_{number + 1}{label}.png"
    Path(folder).mkdir(parents=True, exist_ok=True)
    Image.fromarray(row).save(Path(folder) / name)


# ---------------------------------------------------------------------------
# Random layouts
# ---------------------------------------------------------------------------

PRINT_SIZES = [(6, 4), (4, 6), (7, 5), (5, 7), (3.5, 2.5), (2.5, 3.5), (4, 4), (5, 5)]


def _gap_ok(prints: list[Print], candidate: Print, canvas, min_gap: float) -> bool:
    """True when candidate keeps min_gap inches to the glass edge and to every print."""
    spec = PhotoSpec(candidate.center, candidate.size, candidate.angle)
    if smallest_gap_inches([spec], canvas) < min_gap:
        return False
    reach = math.hypot(*candidate.size) / 2
    for p in prints:
        far = math.dist(p.center, candidate.center) - reach - math.hypot(*p.size) / 2
        if far >= min_gap:
            continue  # too far apart to come closer than min_gap
        pair = [PhotoSpec(p.center, p.size, p.angle), spec]
        if smallest_gap_inches(pair, (1e6, 1e6)) < min_gap:
            return False
    return True


def random_case(seed: int, min_gap_mm: float = 5.0, canvas=(8.5, 11.7)) -> Case:
    """A layout of 2 to 5 prints at random places, sizes and tilts.

    Prints are added one at a time at random places; a place is kept only
    when every gap (between prints, and to the glass edge) is at least
    min_gap_mm. The same seed always gives the same case.
    """
    rng = np.random.default_rng([seed, 4242])
    wanted = int(rng.integers(2, 6))
    prints: list[Print] = []
    min_gap = min_gap_mm / MM_PER_INCH
    tries = 0
    while len(prints) < wanted and tries < 4000:
        tries += 1
        size = PRINT_SIZES[int(rng.integers(len(PRINT_SIZES)))]
        angle = float(rng.choice([-1, 1]) * rng.choice(
            [rng.uniform(0.0, 0.3), rng.uniform(0.3, 3.0), rng.uniform(5.0, 12.0),
             rng.uniform(15.0, 20.0)], p=[0.15, 0.45, 0.3, 0.1]))
        center = (float(rng.uniform(0, canvas[0])), float(rng.uniform(0, canvas[1])))
        candidate = Print(center, size, round(angle, 2),
                          picture=("color", int(rng.integers(0, 46))))
        if _gap_ok(prints, candidate, canvas, min_gap):
            prints.append(candidate)
    return Case(f"random_{seed}", prints, canvas=canvas, seed=seed)


@contextlib.contextmanager
def one_opencv_thread():
    """Let OpenCV use one thread inside the block.

    The tests run on one worker per CPU core. OpenCV would start a thread
    per core in every worker, and the workers then mostly wait for each
    other. The results are the same with one thread.
    """
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(before)
