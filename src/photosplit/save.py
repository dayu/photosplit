"""Write the photo files and the preview of one scan.

Both the photosplit command and the photosplit-web page save through
write_scan_outputs, so the files come out the same way from either.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from photosplit.crop import crop_photo
from photosplit.imagefile import write_image
from photosplit.model import DetectResult, ScanImage
from photosplit.preview import make_preview

# The turns a photo can get after straightening, in degrees clockwise.
TURNS = (0, 90, 180, 270)


@dataclass
class SaveResult:
    """What write_scan_outputs did.

    written: the files it wrote, photos first and the preview last.
    errors: one plain message per file it could not write.
    """

    written: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def turn_photo(pixels: np.ndarray, turn: int) -> np.ndarray:
    """Turn a straightened photo clockwise by 0, 90, 180 or 270 degrees."""
    if turn not in TURNS:
        raise ValueError(f"turn must be one of {TURNS}, got {turn}")
    if turn == 0:
        return pixels
    # np.rot90 turns counter-clockwise for a positive count.
    return np.ascontiguousarray(np.rot90(pixels, k=-(turn // 90)))


def photo_pixels(pixels: np.ndarray, box, dpi: float | None, turn: int = 0) -> np.ndarray:
    """The straightened photo inside box, turned clockwise by turn degrees."""
    return turn_photo(crop_photo(pixels, box, dpi), turn)


def write_scan_outputs(
    scan: ScanImage,
    result: DetectResult,
    dpi: float | None,
    out_dir: Path,
    output_name: tuple[str, str],
    preview_path: Path,
    turns: Sequence[int] | None = None,
    refuse: Callable[[Path], str | None] | None = None,
) -> SaveResult:
    """Write one file per photo in result, then the preview.

    scan: the scan. Its format, resolution and color profile are copied to
        the photo files.
    dpi: the resolution handed to the crop.
    output_name: start of the name and extension. Photo number N is saved
        as "<start>_N<extension>" in out_dir.
    turns: the clockwise turn of each photo after straightening, or None
        for no turn.
    refuse: called with each target path before writing it. It returns
        the reason not to write that file, or None to write it.

    A file that cannot be written does not stop the others.
    """
    saved = SaveResult()
    start, extension = output_name
    for number, box in enumerate(result.photos, start=1):
        target = out_dir / f"{start}_{number}{extension}"
        reason = refuse(target) if refuse else None
        if reason:
            saved.errors.append(f"not writing {target}: {reason}")
            continue
        turn = turns[number - 1] if turns else 0
        try:
            metadata = scan
            if turn in (90, 270) and scan.dpi_y is not None:
                metadata = replace(scan, dpi=scan.dpi_y, dpi_y=scan.dpi)
            write_image(target, photo_pixels(scan.pixels, box, dpi, turn), metadata)
        except (OSError, ValueError) as exc:
            saved.errors.append(f"cannot write {target}: {exc}")
        else:
            saved.written.append(target)

    reason = refuse(preview_path) if refuse else None
    if reason:
        saved.errors.append(f"not writing {preview_path}: {reason}")
        return saved
    preview = make_preview(scan.pixels, result)
    # The scan's color profile fits the preview only for a color scan.
    profile = scan.icc_profile if scan.pixels.ndim == 3 else None
    like = ScanImage(pixels=preview, dpi=None, icc_profile=profile, format="JPEG")
    try:
        write_image(preview_path, preview, like)
    except (OSError, ValueError) as exc:
        saved.errors.append(f"cannot write {preview_path}: {exc}")
    else:
        saved.written.append(preview_path)
    return saved
