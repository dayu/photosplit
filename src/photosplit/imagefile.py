"""Read and write scan images, keeping resolution and color profile.

Pixels are returned in RGB order (or 2-D grayscale), uint8 or uint16.
Nothing else in the file is honored: no EXIF rotation, no alpha channel.
"""

from __future__ import annotations

import io
import logging
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from photosplit.model import ScanImage

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# Extensions that fit each format. The first one is the usual spelling.
FORMAT_EXTENSIONS = {
    "JPEG": (".jpg", ".jpeg"),
    "PNG": (".png",),
    "TIFF": (".tif", ".tiff"),
}

JPEG_QUALITY = 95
ICC_TAG = 34675  # TIFF tag number that holds the color profile
_ORIENTATION_TAG = 274  # TIFF tag number for how the picture is turned
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Keep bit depth and channels as stored.
_OPENCV_FLAGS = cv2.IMREAD_UNCHANGED

# OpenCV turns a TIFF by its orientation tag even when asked not to. These
# undo that turn, by tag value, so the pixels come back as stored.
_UNDO_ORIENTATION = {
    2: lambda a: a[:, ::-1],
    3: lambda a: a[::-1, ::-1],
    4: lambda a: a[::-1],
    5: lambda a: a.swapaxes(0, 1),
    6: lambda a: np.rot90(a, 1),
    7: lambda a: a.swapaxes(0, 1)[::-1, ::-1],
    8: lambda a: np.rot90(a, -1),
}

# A 1200 dpi A4 scan has about 140 million pixels. Pillow's default limit
# would reject it, so the limit is switched off.
Image.MAX_IMAGE_PIXELS = None


class ImageReadError(Exception):
    """The file is missing, damaged, or not a supported image."""


def _format_of(data: bytes) -> str | None:
    """Tell the format from the first bytes of a file, or None."""
    if data[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "TIFF"
    if data[:8] == _PNG_SIGNATURE:
        return "PNG"
    if data[:2] == b"\xff\xd8":
        return "JPEG"
    return None


def file_format(path: Path) -> str | None:
    """Return "JPEG", "PNG", or "TIFF" by looking at the start of the file.

    Returns None when the file cannot be opened or is none of the three.
    Only the first bytes are read.
    """
    try:
        with open(path, "rb") as handle:
            return _format_of(handle.read(8))
    except OSError:
        return None


def read_image(path: Path) -> ScanImage:
    """Read a JPEG, PNG, or TIFF file.

    The format is taken from the file's content, not from its name.
    Raises ImageReadError when the file cannot be read.
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ImageReadError(f"cannot read {path}: {exc}") from exc

    try:
        kind = _format_of(data)
        page_count = 1
        if kind == "TIFF":
            pixels, dpi, icc, fmt, page_count = _read_tiff(data)
        elif kind == "PNG":
            pixels, dpi, icc, fmt = _read_png(data)
        elif kind == "JPEG":
            pixels, dpi, icc, fmt = _read_jpeg(data)
        else:
            raise ImageReadError("not a JPEG, PNG, or TIFF file")
        pixels = _check_pixels(pixels)
    except ImageReadError as exc:
        raise ImageReadError(f"cannot read {path}: {exc}") from exc
    except Exception as exc:  # any decoder failure means an unreadable file
        raise ImageReadError(f"cannot read {path}: {exc}") from exc

    dpi_x, dpi_y = _clean_dpi(dpi[0]), _clean_dpi(dpi[1])
    if dpi_x is None:
        dpi_x, dpi_y = dpi_y, None
    elif dpi_y == dpi_x:
        dpi_y = None
    return ScanImage(
        pixels=pixels, dpi=dpi_x, icc_profile=icc or None, format=fmt, path=path, dpi_y=dpi_y,
        page_count=page_count
    )


def write_image(path: Path, pixels: np.ndarray, like: ScanImage) -> None:
    """Save pixels in the same format as "like", with its dpi and profile.

    JPEG uses quality 95 without chroma subsampling. 16-bit pixels stay
    16-bit in TIFF and PNG. An existing file is overwritten. When "like"
    has a separate vertical resolution (dpi_y), both values are written.
    """
    path = Path(path)
    pixels = np.asarray(pixels)
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if pixels.ndim not in (2, 3) or (pixels.ndim == 3 and pixels.shape[2] != 3):
        raise ValueError(f"pixels must be (H, W) or (H, W, 3), got {pixels.shape}")
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"pixels must be uint8 or uint16, got {pixels.dtype}")
    pixels = np.ascontiguousarray(pixels)

    dpi_x = _clean_dpi(like.dpi)
    dpi_y = _clean_dpi(like.dpi_y)
    # (horizontal, vertical), or None when no resolution is recorded.
    dpi = None if dpi_x is None else (dpi_x, dpi_x if dpi_y is None else dpi_y)
    icc = like.icc_profile or None
    fmt = like.format.upper()
    if fmt == "JPEG":
        _write_jpeg(path, pixels, dpi, icc)
    elif fmt == "PNG":
        _write_png(path, pixels, dpi, icc)
    elif fmt == "TIFF":
        _write_tiff(path, pixels, dpi, icc)
    else:
        raise ValueError(f"unsupported format: {like.format}")


# ---------------------------------------------------------------- helpers


def _clean_dpi(dpi) -> float | None:
    """Return a usable dpi value, or None when the value is not a real one."""
    try:
        value = float(dpi)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not np.isfinite(value) or value <= 1.0:
        return None
    # PNG and metric TIFF store whole dots per meter or centimeter, so 300 dpi
    # comes back as 299.9994. Snap such values to the whole number.
    if abs(value - round(value)) < 0.05:
        value = float(round(value))
    return value


_NO_DPI = (None, None)


def _dpi_pair(pair) -> tuple[float | None, float | None]:
    """Turn what Pillow gives as "dpi" into (horizontal, vertical) numbers."""
    try:
        return float(pair[0]), float(pair[1])
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return _NO_DPI


def _check_pixels(pixels: np.ndarray) -> np.ndarray:
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if pixels.ndim not in (2, 3) or (pixels.ndim == 3 and pixels.shape[2] != 3):
        raise ImageReadError(f"unsupported pixel layout {pixels.shape}")
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ImageReadError(f"unsupported sample type {pixels.dtype}")
    if pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ImageReadError("image has no pixels")
    return np.ascontiguousarray(pixels)


def _pillow_to_array(img: Image.Image) -> tuple[np.ndarray, bool]:
    """Turn a Pillow image into gray or RGB pixels.

    Also returns whether the color values still match the file's profile.
    """
    profile_ok = True
    mode = img.mode
    if mode in ("L", "RGB"):
        pass
    elif mode in ("1", "LA", "La"):
        img = img.convert("L")
    elif mode in ("I;16", "I;16L", "I;16B", "I;16N", "I"):
        return np.asarray(img).astype(np.uint16), True
    else:
        # Palette, RGBA, CMYK and the rest become plain RGB. Alpha is dropped.
        profile_ok = mode in ("P", "PA", "RGBA", "RGBa", "RGBX")
        img = img.convert("RGB")
    return _strips_to_array(img), profile_ok


# Rows converted at a time in _strips_to_array.
_STRIP_ROWS = 256


def _strips_to_array(img: Image.Image) -> np.ndarray:
    """Copy an "L" or "RGB" Pillow image into a numpy array, a strip at a time.

    np.asarray on the whole image first makes a full-size block of bytes, so
    three full copies of the picture are in memory at once. Copying strips
    keeps it to Pillow's copy, the array, and one strip.
    """
    width, height = img.size
    shape = (height, width) if img.mode == "L" else (height, width, 3)
    out = np.empty(shape, np.uint8)
    for top in range(0, height, _STRIP_ROWS):
        bottom = min(height, top + _STRIP_ROWS)
        out[top:bottom] = np.asarray(img.crop((0, top, width, bottom)))
    return out


def _from_opencv(arr: np.ndarray) -> np.ndarray:
    """Turn an OpenCV result (BGR order, maybe with alpha) into gray or RGB."""
    if arr.ndim == 2:
        return arr
    channels = arr.shape[2]
    if channels == 1:
        return arr[:, :, 0]
    if channels == 2:  # gray plus alpha
        return arr[:, :, 0]
    return arr[:, :, 2::-1]  # BGR or BGRA to RGB


# EXIF tag numbers for the resolution.
_EXIF_X_RESOLUTION = 282
_EXIF_Y_RESOLUTION = 283
_EXIF_RESOLUTION_UNIT = 296
CM_PER_INCH = 2.54


def _density_to_dpi(across, down, unit) -> tuple[float | None, float | None]:
    """Turn two density numbers and their unit into dots per inch.

    unit follows EXIF and TIFF: 2 is inches, 3 is centimeters. Any other
    unit means the numbers are only a pixel shape, so nothing is known.
    Each direction is judged alone. A number that is missing, zero or not
    a real number gives None for that direction.
    """
    if unit not in (2, 3):
        return _NO_DPI
    factor = CM_PER_INCH if unit == 3 else 1.0
    both = []
    for value in (across, down):
        try:
            number = float(value) * factor
        except (TypeError, ValueError, ZeroDivisionError):
            number = None
        both.append(_clean_dpi(number))
    return both[0], both[1]


def _jpeg_dpi(img: Image.Image) -> tuple[float | None, float | None]:
    """Resolution of a JPEG file as (across, down) in dots per inch.

    Pillow's own "dpi" value is not used. It copies the horizontal EXIF
    value to both directions, takes an EXIF density without a unit as dots
    per inch, and makes up 72 when the EXIF block holds no resolution.

    The JFIF header is read first: unit 1 is dots per inch, unit 2 is dots
    per centimeter, unit 0 means the two numbers are only a pixel shape.
    When it gives nothing, the EXIF fields XResolution, YResolution and
    ResolutionUnit are read. EXIF says a missing unit means inches.
    """
    info = img.info
    density = info.get("jfif_density")
    if isinstance(density, (tuple, list)) and len(density) == 2:
        # JFIF counts its units one lower than EXIF does.
        unit = {1: 2, 2: 3}.get(info.get("jfif_unit"))
        dpi = _density_to_dpi(density[0], density[1], unit)
        if dpi != _NO_DPI:
            return dpi
    try:
        exif = img.getexif()
        unit = exif.get(_EXIF_RESOLUTION_UNIT, 2)
        return _density_to_dpi(
            exif.get(_EXIF_X_RESOLUTION), exif.get(_EXIF_Y_RESOLUTION), int(unit)
        )
    except Exception:  # a damaged EXIF block holds no usable resolution
        return _NO_DPI


def _read_jpeg(data: bytes):
    with Image.open(io.BytesIO(data)) as img:
        if img.format != "JPEG":
            raise ImageReadError("not a JPEG file")
        info = dict(img.info)
        dpi = _jpeg_dpi(img)
        pixels, profile_ok = _pillow_to_array(img)
    icc = info.get("icc_profile") if profile_ok else None
    return pixels, dpi, icc, "JPEG"


def _read_png(data: bytes):
    with Image.open(io.BytesIO(data)) as img:
        if img.format != "PNG":
            raise ImageReadError("not a PNG file")
        info = dict(img.info)
        bit_depth = data[24]
        if bit_depth == 16:
            pixels = None  # Pillow would cut 16-bit color down to 8 bits
        else:
            pixels, _ = _pillow_to_array(img)
    if pixels is None:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), _OPENCV_FLAGS)
        if arr is None:
            raise ImageReadError("damaged PNG data")
        pixels = _from_opencv(arr)
        if data[25] in (0, 4) and pixels.ndim == 3:
            # The header says gray, or gray with alpha. OpenCV can hand
            # such a file back as color, with the same value three times.
            pixels = pixels[:, :, 0]
    # Pillow sets "dpi" only when the PNG gives its resolution per meter.
    dpi = _dpi_pair(info["dpi"]) if "dpi" in info else _NO_DPI
    return pixels, dpi, info.get("icc_profile"), "PNG"


def _rational(value) -> float | None:
    try:
        if isinstance(value, (tuple, list)):
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        return None


def _read_tiff(data: bytes):
    # tifffile reports problems through logging. They are collected here, so
    # nothing is printed besides the program's own error message.
    with _TifffileErrors() as errors:
        return _read_tiff_page(data, errors)


def _read_tiff_page(data: bytes, errors: "_TifffileErrors"):
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page_count = len(tif.pages)
        page = tif.pages[0]
        tags = page.tags

        unit_tag = tags.get("ResolutionUnit")
        unit = int(unit_tag.value) if unit_tag is not None else 2
        both = []
        for name in ("XResolution", "YResolution"):
            res_tag = tags.get(name)
            value = None
            if res_tag is not None and unit in (2, 3):
                value = _rational(res_tag.value)
                if value is not None and unit == 3:  # dots per centimeter
                    value *= 2.54
            both.append(value)
        dpi = (both[0], both[1])

        photometric = page.photometric.name
        ycbcr = photometric == "YCBCR"
        orientation_tag = tags.get("Orientation")
        orientation = int(orientation_tag.value) if orientation_tag is not None else 1

        icc_tag = tags.get(ICC_TAG)
        icc = bytes(icc_tag.value) if icc_tag is not None else None
        if photometric not in _RGB_LIKE_PHOTOMETRICS:
            # A CMYK or Lab profile describes the stored colors, not the RGB
            # pixels this reader returns, so it is dropped. JPEG does the same.
            icc = None

        # A file that was cut short must not be read as a picture with
        # black blocks in it. Every strip or tile has to lie inside the file.
        for offset, count in zip(page.dataoffsets, page.databytecounts):
            if offset + count > len(data):
                raise ImageReadError("the TIFF data is cut off")

        pixels = None
        logged = len(errors.messages)
        try:
            if ycbcr and not _tifffile_reads_ycbcr(page):
                # tifffile cannot undo chroma subsampling, and it may return
                # JPEG data in a different color space. Pillow and OpenCV
                # turn these pages into RGB.
                raise _UseOtherDecoder
            pixels = _tiff_page_pixels(page)
            if len(errors.messages) > logged:
                # tifffile fills missing data with zeros and only logs it.
                raise ImageReadError(f"damaged TIFF data: {errors.messages[logged]}")
        except ImageReadError:
            raise
        except Exception:
            # tifffile cannot unpack some compressions (LZW, JPEG) without
            # extra packages. OpenCV can, so try it below.
            pixels = None

    if pixels is None and ycbcr:
        pixels = _tiff_ycbcr_pixels(data)
    if pixels is None:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), _OPENCV_FLAGS)
        if arr is None:
            raise ImageReadError("cannot decode TIFF data")
        pixels = _from_opencv(arr)
        if orientation in _UNDO_ORIENTATION:
            pixels = _UNDO_ORIENTATION[orientation](pixels)
    return pixels, dpi, icc, "TIFF", page_count


class _UseOtherDecoder(Exception):
    """tifffile is not the right reader for this page."""


# Color types whose ICC profile still fits the gray or RGB pixels returned.
_RGB_LIKE_PHOTOMETRICS = ("MINISWHITE", "MINISBLACK", "RGB", "PALETTE", "YCBCR")
_TIFF_OLD_JPEG = 6  # TIFF compression numbers
_TIFF_JPEG = 7


def _tifffile_reads_ycbcr(page) -> bool:
    """Whether tifffile gives the YCbCr samples of this page at full size.

    That holds when every pixel has its own Cb and Cr value (1 x 1
    subsampling) and the data is not JPEG.
    """
    if int(page.compression) in (_TIFF_OLD_JPEG, _TIFF_JPEG):
        return False
    subsampling = page.subsampling
    return subsampling is not None and tuple(subsampling) == (1, 1)


def _rationals(value, count: int) -> list[float] | None:
    """Read a TIFF tag of `count` fractions, stored as numerator, denominator pairs."""
    try:
        numbers = [float(v) for v in value]
        if len(numbers) != 2 * count:
            return None
        return [numbers[i] / numbers[i + 1] for i in range(0, 2 * count, 2)]
    except (TypeError, ValueError, ZeroDivisionError):
        return None


# Rows converted at a time, so a large scan does not need a float copy of
# the whole picture.
_ROWS_PER_BLOCK = 512


def _ycbcr_to_rgb(arr: np.ndarray, page) -> np.ndarray:
    """Turn full-size YCbCr samples (rows, columns, 3) into RGB of the same type.

    Follows the TIFF 6.0 formulas. The YCbCrCoefficients tag gives the
    weights of red, green and blue (ITU-R BT.601 when the tag is missing).
    The ReferenceBlackWhite tag gives the sample values for black and white.
    """
    top = float(np.iinfo(arr.dtype).max)
    half = float(top // 2 + 1)  # 128 for 8-bit samples, 32768 for 16-bit
    default_refs = [0.0, top, half, top, half, top]

    weights = _rationals(_tag_value(page, "YCbCrCoefficients"), 3)
    if weights is None or weights[1] <= 0:
        weights = [0.299, 0.587, 0.114]
    luma_red, luma_green, luma_blue = weights

    refs = _rationals(_tag_value(page, "ReferenceBlackWhite"), 6)
    if refs is not None and top > 255 and max(refs) <= 255:
        # tifffile and some other writers store the 8-bit default on
        # 16-bit files. Use the default for the real depth instead.
        refs = None
    if refs is None or refs[1] == refs[0] or refs[3] == refs[2] or refs[5] == refs[4]:
        refs = default_refs
    black_y, white_y, black_cb, white_cb, black_cr, white_cr = refs
    # The TIFF formulas scale Cb and Cr to a range of half - 1 either side
    # of zero. Divided by top here, so the results run from 0 to 1.
    chroma_scale = (half - 1) / top

    out = np.empty(arr.shape[:2] + (3,), arr.dtype)
    for start in range(0, arr.shape[0], _ROWS_PER_BLOCK):
        block = arr[start : start + _ROWS_PER_BLOCK].astype(np.float32)
        y = (block[..., 0] - black_y) / (white_y - black_y)
        cb = (block[..., 1] - black_cb) / (white_cb - black_cb) * chroma_scale
        cr = (block[..., 2] - black_cr) / (white_cr - black_cr) * chroma_scale
        red = y + cr * (2 - 2 * luma_red)
        blue = y + cb * (2 - 2 * luma_blue)
        green = (y - luma_blue * blue - luma_red * red) / luma_green
        rgb = np.stack([red, green, blue], axis=-1) * top
        out[start : start + _ROWS_PER_BLOCK] = np.clip(np.rint(rgb), 0, top)
    return out


def _cmyk_to_rgb(arr: np.ndarray) -> np.ndarray:
    """Turn CMYK ink amounts (rows, columns, 4) into RGB of the same type.

    Uses the plain formula red = (1 - cyan) x (1 - black), and the same for
    green and blue. This matches what Pillow does for a CMYK JPEG.
    """
    top = int(np.iinfo(arr.dtype).max)
    # uint32 holds 65535 x 65535 plus rounding, so no value overflows.
    white = top - arr[..., 3].astype(np.uint32)
    out = np.empty(arr.shape[:2] + (3,), arr.dtype)
    for channel in range(3):
        ink_free = top - arr[..., channel].astype(np.uint32)
        out[..., channel] = (ink_free * white + top // 2) // top
    return out


def _tag_value(page, name: str):
    tag = page.tags.get(name)
    return tag.value if tag is not None else None


def _tiff_ycbcr_pixels(data: bytes) -> np.ndarray | None:
    """Read the first page of a YCbCr TIFF as RGB with Pillow.

    Returns None when Pillow cannot read the file. The pixels come back as
    stored, not turned by the orientation tag.
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.mode not in ("YCbCr", "RGB"):
                return None
            orientation = img.tag_v2.get(_ORIENTATION_TAG)
            img.load()
            pixels = np.asarray(img.convert("RGB"))
            # Pillow turns a TIFF by its orientation tag while loading it and
            # then deletes the tag. If it did, turn the pixels back.
            if orientation in _UNDO_ORIENTATION and _ORIENTATION_TAG not in img.tag_v2:
                pixels = np.ascontiguousarray(_UNDO_ORIENTATION[orientation](pixels))
            return pixels
    except Exception:  # OpenCV is tried next
        return None


class _TifffileErrors(logging.Handler):
    """Collect the errors tifffile logs while it reads a file.

    Used as "with _TifffileErrors() as errors". The messages are kept in
    errors.messages and are not passed on, so they are not printed.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []
        self._logger = logging.getLogger("tifffile")
        self._propagate = True

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())

    def __enter__(self) -> "_TifffileErrors":
        self._propagate = self._logger.propagate
        self._logger.addHandler(self)
        self._logger.propagate = False
        return self

    def __exit__(self, *exc_info) -> None:
        self._logger.removeHandler(self)
        self._logger.propagate = self._propagate


def _tiff_page_pixels(page) -> np.ndarray:
    photometric = page.photometric.name  # MINISWHITE, MINISBLACK, RGB, PALETTE, ...
    if photometric not in _RGB_LIKE_PHOTOMETRICS + ("SEPARATED",):
        # Lab and other rare color types. OpenCV may still read them.
        raise _UseOtherDecoder
    if photometric == "SEPARATED":
        inks = _tag_value(page, "InkSet")
        extra = _tag_value(page, "ExtraSamples")
        extra_count = len(extra) if isinstance(extra, (tuple, list)) else int(extra is not None)
        if (inks is not None and int(inks) != 1) or page.samplesperpixel - extra_count != 4:
            # Not plain CMYK. OpenCV may still read it.
            raise _UseOtherDecoder
    arr = page.asarray()
    axes = page.axes
    if arr.ndim == 3 and axes == "SYX":  # samples stored as separate planes
        arr = np.moveaxis(arr, 0, -1)
    elif arr.ndim == 3 and axes != "YXS":
        raise ImageReadError(f"unsupported TIFF layout {axes}")
    elif arr.ndim not in (2, 3):
        raise ImageReadError(f"unsupported TIFF layout {axes}")

    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    if arr.dtype not in (np.uint8, np.uint16):
        raise ImageReadError(f"unsupported TIFF sample type {arr.dtype}")

    if photometric == "PALETTE":
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        colormap = np.asarray(page.colormap)  # shape (3, N), 16-bit values
        arr = (colormap[:, arr] >> 8).astype(np.uint8)
        return np.moveaxis(arr, 0, -1)

    if photometric in ("SEPARATED", "YCBCR"):
        needed = 4 if photometric == "SEPARATED" else 3
        if arr.ndim != 3 or arr.shape[2] < needed:
            raise _UseOtherDecoder
        if photometric == "SEPARATED":
            # Extra samples such as alpha are dropped.
            return _cmyk_to_rgb(arr[:, :, :4])
        return _ycbcr_to_rgb(arr[:, :, :3], page)

    if arr.ndim == 3:
        if photometric == "RGB":
            if arr.shape[2] < 3:
                raise ImageReadError("TIFF color image with fewer than 3 samples")
            arr = arr[:, :, :3]  # drop alpha and other extra samples
        else:
            arr = arr[:, :, 0]
    if photometric == "MINISWHITE":
        arr = np.iinfo(arr.dtype).max - arr
    return arr


def _to_8bit(pixels: np.ndarray) -> np.ndarray:
    if pixels.dtype == np.uint16:
        return (pixels >> 8).astype(np.uint8)
    return pixels


def _write_jpeg(path: Path, pixels: np.ndarray, dpi, icc: bytes | None) -> None:
    img = Image.fromarray(_to_8bit(pixels))  # JPEG holds 8 bits per sample
    options: dict = {"quality": JPEG_QUALITY}
    if img.mode == "RGB":
        options["subsampling"] = 0  # 4:4:4, full color detail
    if dpi is not None:
        options["dpi"] = dpi
    if icc:
        options["icc_profile"] = icc
    img.save(path, format="JPEG", **options)


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    crc = zlib.crc32(kind + body) & 0xFFFFFFFF
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def _write_png(path: Path, pixels: np.ndarray, dpi, icc: bytes | None) -> None:
    if pixels.dtype == np.uint8:
        options: dict = {}
        if dpi is not None:
            options["dpi"] = dpi
        if icc:
            options["icc_profile"] = icc
        Image.fromarray(pixels).save(path, format="PNG", **options)
        return

    # 16-bit: Pillow cannot save 16-bit color, so OpenCV packs the pixels and
    # the resolution and profile records are added by hand after the header.
    bgr = pixels if pixels.ndim == 2 else pixels[:, :, ::-1]
    ok, encoded = cv2.imencode(".png", np.ascontiguousarray(bgr))
    if not ok:
        raise OSError(f"cannot encode PNG for {path}")
    data = encoded.tobytes()
    extra = b""
    if icc:
        extra += _png_chunk(b"iCCP", b"ICC Profile\x00\x00" + zlib.compress(icc))
    if dpi is not None:
        across = int(round(dpi[0] / 0.0254))
        down = int(round(dpi[1] / 0.0254))
        extra += _png_chunk(b"pHYs", struct.pack(">IIB", across, down, 1))
    header_end = 8 + 12 + 13  # signature, then the IHDR record
    path.write_bytes(data[:header_end] + extra + data[header_end:])


def _write_tiff(path: Path, pixels: np.ndarray, dpi, icc: bytes | None) -> None:
    options: dict = {
        "photometric": "rgb" if pixels.ndim == 3 else "minisblack",
        "metadata": None,
    }
    if dpi is not None:
        options["resolution"] = dpi
        options["resolutionunit"] = "INCH"
    if icc:
        options["iccprofile"] = icc
    tifffile.imwrite(path, pixels, **options)
