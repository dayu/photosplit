"""Compare photosplit's results on the sample scans with samples/truth.json.

Run from the project folder, after "uv run photosplit samples/ -o out/":

    uv run python tools/check_samples.py [--samples samples] [--out out]

For every scan it runs detection again, prints one table row, and checks the
saved crops and the preview in the output folder. The exit code is 0 when every scan passes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from photosplit.crop import crop_photo, output_size
from photosplit.detect import detect_photos
from photosplit.imagefile import read_image
from photosplit.model import PhotoBox, ScanImage

ANGLE_LIMIT = 0.5   # degrees, from the design
EDGE_LIMIT = 3.0    # pixels at 300 dpi, "within a few pixels"
CONTENT_LIMIT = 4.0  # mean absolute difference, 0..255 levels
# How the saved crop is compared with a crop at the true box. A box may be
# off by a few pixels, and on a grainy picture a shift of half a pixel alone
# changes every pixel by more than CONTENT_LIMIT. So the two crops are first
# lined up by the whole pixels between the found box and the true box, and
# then blurred by this many pixels (at 300 dpi) for what is left: a part of
# a pixel, and a small difference in tilt. A crop that is turned, mirrored
# or taken from another place still differs by far more than the limit.
CONTENT_BLUR = 2.0

DOUBT_WORDS = {
    "not_rectangle": "not close to a rectangle",
    "too_big": "far bigger than 5x7",
    "touches_border": "touches the border",
}
WARNING_WORDS = {
    "tilt": "tilt over 20 degrees",
    "size": "size is not close",
    "size_skipped": "size check skipped",
    "extended": "edge looks like the lid",
}


def truth_box(photo: dict) -> PhotoBox:
    return PhotoBox(center=tuple(photo["center"]), width=photo["width"],
                    height=photo["height"], angle=photo["angle"])


def corner_error(found: PhotoBox, truth: PhotoBox) -> float:
    return float(np.linalg.norm(found.corners() - truth.corners(), axis=1).max())


def lined_up(ideal: np.ndarray, got: np.ndarray, found: PhotoBox, truth: PhotoBox):
    """Cut two crops down to the part they share.

    ideal is the crop at the true box, got the crop at the found box. Both
    start at the top-left corner of their box. The found corner lies some
    pixels to the right of and below the true one (or left and above), and
    the same picture point is that many pixels apart in the two crops.
    """
    a = np.radians(truth.angle)
    shift = found.corners()[0] - truth.corners()[0]
    dx = int(round(float(shift[0] * np.cos(a) + shift[1] * np.sin(a))))
    dy = int(round(float(-shift[0] * np.sin(a) + shift[1] * np.cos(a))))
    ideal = ideal[max(dy, 0):, max(dx, 0):]
    got = got[max(-dy, 0):, max(-dx, 0):]
    h, w = min(ideal.shape[0], got.shape[0]), min(ideal.shape[1], got.shape[1])
    return ideal[:h, :w], got[:h, :w]


def to_levels(pixels: np.ndarray) -> np.ndarray:
    scale = 1.0 / 257.0 if pixels.dtype == np.uint16 else 1.0
    return pixels.astype(np.float32) * scale


def check_crop_file(crop_path: Path, image: ScanImage, problems: list[str]):
    """Check that a saved crop exists and keeps the scan's pixel format.

    Adds any problem to problems. Returns the crop, or None when it is
    missing, cannot be read, or has another dtype or channel count. Such a
    crop cannot be compared with the scan's pixels.
    """
    if not crop_path.exists():
        problems.append(f"{crop_path.name} is missing")
        return None
    try:
        saved = read_image(crop_path)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"{crop_path.name} cannot be read: {exc}")
        return None
    if saved.dpi != image.dpi or saved.icc_profile != image.icc_profile:
        problems.append(f"{crop_path.name}: dpi or color profile changed")
    if (saved.pixels.dtype != image.pixels.dtype
            or saved.pixels.shape[2:] != image.pixels.shape[2:]):
        problems.append(f"{crop_path.name}: dtype or channel count changed")
        return None
    return saved


def check_preview(out: Path, scan_path: Path) -> list[str]:
    """Check that the scan's preview exists and can be read.

    photosplit names it "<scan name>.jpg" in the preview folder, or uses the
    full file name ("a.png.jpg") when two scans share a name.
    """
    folder = out / "preview"
    names = [scan_path.stem + ".jpg", scan_path.name + ".jpg"]
    found = [folder / name for name in names if (folder / name).exists()]
    if not found:
        return [f"preview/{names[0]} is missing"]
    try:
        read_image(found[0])
    except Exception as exc:  # noqa: BLE001
        return [f"preview/{found[0].name} cannot be read: {exc}"]
    return []


def check_scan(scan: dict, samples: Path, out: Path) -> tuple[list[str], list[str]]:
    """Return (table cells, list of problems) for one scan."""
    path = samples / scan["file"]
    image = read_image(path)
    start = time.perf_counter()
    result = detect_photos(image.pixels, image.dpi)
    seconds = time.perf_counter() - start

    expect = scan["expect"]
    outcome = expect["outcome"]
    truth = scan["photos"]
    problems: list[str] = []

    expect_doubtful = outcome != "ok"
    # On some scans nothing in the pixels marks one print side. A doubt is
    # then as good as a full box.
    doubt_allowed = bool(expect.get("doubt_allowed"))
    if result.doubtful != expect_doubtful and not (doubt_allowed and result.doubtful):
        problems.append(f"doubtful is {result.doubtful}, expected {expect_doubtful}")
    if result.size_check_skipped != expect["size_check_skipped"]:
        problems.append("size_check_skipped is wrong")
    if result.background_is_dark != (scan["background"] == "dark"):
        problems.append("background light/dark is wrong")

    # Every detected photo must be saved, whether or not its box is
    # compared with the truth below. Problems with a file are reported here
    # once; the comparison skips a photo whose file could not be read.
    saved_crops = {}
    for number in range(1, len(result.photos) + 1):
        crop_path = out / f"{path.stem}_{number}{path.suffix}"
        saved_crops[number] = check_crop_file(crop_path, image, problems)
    problems.extend(check_preview(out, path))

    worst_angle = worst_edge = None
    worst_content = None
    compare = outcome == "ok" or (outcome == "doubtful" and len(result.photos) == len(truth))
    if outcome == "ok" and doubt_allowed and result.doubtful and len(result.photos) != len(truth):
        # Prints that touch came back as one doubtful region.
        compare = False
    elif outcome == "ok" and len(result.photos) != len(truth):
        problems.append(f"found {len(result.photos)} photos, expected {len(truth)}")
        compare = False
    if compare:
        worst_angle = worst_edge = 0.0
        scale = max(1.0, scan["true_dpi"] / 300.0)
        for number, (found, photo) in enumerate(zip(result.photos, truth), start=1):
            box = truth_box(photo)
            # A photo that carries a doubt is not compared with the truth:
            # one that is expected to be cut, or any on a scan where a
            # doubt is allowed.
            cut = bool(photo["expect_doubts"]) or (doubt_allowed and bool(found.doubts))
            if not cut:
                angle_err = abs(found.angle - box.angle)
                edge_err = corner_error(found, box)
                worst_angle = max(worst_angle, angle_err)
                worst_edge = max(worst_edge, edge_err)
                if angle_err > ANGLE_LIMIT:
                    problems.append(f"photo {number}: angle off by {angle_err:.2f} degrees")
                if edge_err > photo.get("edge_limit_px", EDGE_LIMIT) * scale:
                    problems.append(f"photo {number}: corner off by {edge_err:.1f} px")
            text = " | ".join(found.doubts)
            for code in photo["expect_doubts"]:
                if DOUBT_WORDS[code] not in text:
                    problems.append(f"photo {number}: doubt '{code}' is missing")
            if not photo["expect_doubts"] and found.doubts and not doubt_allowed:
                problems.append(f"photo {number}: unexpected doubt {found.doubts}")
            text = " | ".join(found.warnings)
            for code in photo["expect_warnings"]:
                if WARNING_WORDS[code] not in text:
                    problems.append(f"photo {number}: warning '{code}' is missing")
            known = photo["expect_warnings"] + photo.get("allow_warnings", [])
            extra = [w for w in found.warnings if not any(WARNING_WORDS[c] in w for c in known)]
            if extra and not cut:
                problems.append(f"photo {number}: unexpected warning {extra}")

            # The saved crop: size, and content against a crop at the true box.
            # The file itself was checked above.
            crop_path = out / f"{path.stem}_{number}{path.suffix}"
            saved = saved_crops[number]
            if saved is None or cut:
                continue
            want_w, want_h = output_size(box)
            got_h, got_w = saved.pixels.shape[:2]
            size_limit = 2 * photo.get("edge_limit_px", EDGE_LIMIT) * scale
            if abs(got_w - want_w) > size_limit or abs(got_h - want_h) > size_limit:
                problems.append(f"{crop_path.name}: size {got_w}x{got_h}, expected {want_w}x{want_h}")
                continue
            ideal, got = lined_up(to_levels(crop_photo(image.pixels, box, image.dpi)),
                                  to_levels(saved.pixels), found, box)
            sigma = CONTENT_BLUR * scale
            diff = float(np.abs(cv2.GaussianBlur(ideal, (0, 0), sigma)
                                - cv2.GaussianBlur(got, (0, 0), sigma)).mean())
            worst_content = max(worst_content or 0.0, diff)
            if diff > CONTENT_LIMIT:
                problems.append(f"{crop_path.name}: content differs by {diff:.1f} levels")
    elif outcome == "doubtful":
        # Touching photos: one joined region with the expected doubts.
        text = " | ".join(d for p in result.photos for d in p.doubts)
        for code in expect["doubt_reasons"]:
            if DOUBT_WORDS[code] not in text:
                problems.append(f"doubt '{code}' is missing")

    def fmt(value, digits):
        return "-" if value is None else f"{value:.{digits}f}"

    cells = [
        scan["file"],
        f"{len(result.photos)}/{len(truth)}",
        fmt(worst_angle, 3),
        fmt(worst_edge, 2),
        fmt(worst_content, 2),
        f"{'either' if doubt_allowed else 'yes' if expect_doubtful else 'no'}"
        f"/{'yes' if result.doubtful else 'no'}",
        f"{seconds:.2f}",
        "ok" if not problems else "FAIL",
    ]
    return cells, problems


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=root / "samples")
    parser.add_argument("--out", type=Path, default=root / "out")
    args = parser.parse_args()

    truth = json.loads((args.samples / "truth.json").read_text())
    header = ["scan", "found/expected", "angle err (deg)", "corner err (px)",
              "crop diff (levels)", "doubtful exp/got", "detect (s)", "result"]
    rows, failures = [header], []
    for scan in truth["scans"]:
        cells, problems = check_scan(scan, args.samples, args.out)
        rows.append(cells)
        failures.extend(f"{scan['file']}: {p}" for p in problems)
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    for line in failures:
        print("PROBLEM", line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
