"""photosplit-web: a small web server on this computer for the photosplit page.

The page sends scans here, shows the boxes that detection found, lets the
user fix them, and asks this server to save the photos. The server listens
on 127.0.0.1 only. It keeps a copy of each scan in a temporary folder that
is deleted when the server stops. Nothing is written to the output folder
until the user saves.

Box coordinates in the API are always pixels of the full-resolution scan,
with the same meaning as model.PhotoBox. Each box also has a "turn": 0, 90,
180 or 270 degrees, an extra clockwise turn of the straightened photo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sys
import tempfile
import threading
import traceback
import webbrowser
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from photosplit import cli
from photosplit.batch_layout import BatchLayout, LAYOUT_FILE
from photosplit.imagefile import SUPPORTED_EXTENSIONS, ImageReadError, file_format, read_image
from photosplit.model import DetectResult, PhotoBox, ScanImage
from photosplit.preview import _to_uint8_rgb
from photosplit.save import TURNS, photo_pixels, write_scan_outputs

DEFAULT_OUTPUT = "photosplit-out"
# The page shows a copy of the scan this many pixels on its long side.
VIEW_LONG_SIDE = 2400
# The small picture of one straightened photo.
CROP_PREVIEW_LONG_SIDE = 400
VIEW_JPEG_QUALITY = 88
# Decoded scans kept in memory. A 1200 dpi A4 scan takes about 400 MB.
DECODED_SCANS_KEPT = 2
MAX_UPLOAD_BYTES = 4 * 1024**3
MAX_JSON_BYTES = 10 * 1024**2
FIXES_VERSION = 1
FIXES_SUFFIX = ".boxes.json"
# Two box values closer than this are the same.
SAME_BOX_TOLERANCE = 1e-6
DOUBT_PAST_EDGE = "the box reaches past the edge of the scan, that part comes out white"
DPI_HINT = "type the resolution in the dpi box"

STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}
_STATIC_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_SCAN_PATH = re.compile(
    r"/api/scans/(s[0-9]+)(?:/(open|view\.jpg|dpi|check|crop-preview|layout|save))?")


class ApiError(Exception):
    """A request that cannot be done. The message is shown on the page."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _detect(pixels: np.ndarray, dpi: float | None, *, pixel_height: float = 1.0,
            layout: BatchLayout | None = None) -> DetectResult:
    from photosplit.detect import detect_photos

    return detect_photos(pixels, dpi, pixel_height=pixel_height, layout=layout)


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------


@dataclass
class Box:
    """One box as the page sends it: a PhotoBox without notes, plus a turn."""

    center: tuple[float, float]
    width: float
    height: float
    angle: float
    turn: int = 0

    def photo_box(self) -> PhotoBox:
        return PhotoBox(center=self.center, width=self.width, height=self.height,
                        angle=self.angle)

    def same_place(self, box: PhotoBox | Box) -> bool:
        """True when box has the same center, size and tilt."""
        ours = (*self.center, self.width, self.height, self.angle)
        theirs = (*box.center, box.width, box.height, box.angle)
        return all(abs(a - b) <= SAME_BOX_TOLERANCE for a, b in zip(ours, theirs))

    def to_json(self) -> dict:
        return {"center": [self.center[0], self.center[1]], "width": self.width,
                "height": self.height, "angle": self.angle, "turn": self.turn}


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(400, f"{what} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ApiError(400, f"{what} must be a finite number")
    return value


def parse_box(data, scan_width: int, scan_height: int) -> Box:
    """Read one box from JSON. Raises ApiError(400) when it is not valid."""
    if not isinstance(data, dict):
        raise ApiError(400, "a box must be a JSON object")
    center = data.get("center")
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        raise ApiError(400, "a box center must be a list of two numbers [x, y]")
    x, y = _number(center[0], "center x"), _number(center[1], "center y")
    width, height = _number(data.get("width"), "width"), _number(data.get("height"), "height")
    angle = _number(data.get("angle", 0.0), "angle")
    turn = data.get("turn", 0)
    if width <= 0 or height <= 0:
        raise ApiError(400, "box width and height must be above 0")
    # Limits that keep a crop from asking for a huge amount of memory.
    diagonal = math.hypot(scan_width, scan_height)
    if width > diagonal or height > diagonal or width * height > 2.0 * scan_width * scan_height:
        raise ApiError(400, "the box is far bigger than the scan")
    if not (-scan_width <= x <= 2 * scan_width and -scan_height <= y <= 2 * scan_height):
        raise ApiError(400, "the box center is far outside the scan")
    if not -45.0 <= angle <= 45.0:
        raise ApiError(400, "box angle must be between -45 and 45 degrees")
    if isinstance(turn, bool) or turn not in TURNS:
        raise ApiError(400, "box turn must be 0, 90, 180 or 270")
    return Box(center=(x, y), width=width, height=height, angle=angle, turn=int(turn))


def parse_boxes(data, scan_width: int, scan_height: int) -> list[Box]:
    if not isinstance(data, list):
        raise ApiError(400, "boxes must be a list")
    return [parse_box(item, scan_width, scan_height) for item in data]


# ---------------------------------------------------------------------------
# One scan
# ---------------------------------------------------------------------------


@dataclass
class Scan:
    """One scan sent by the page, and what the server knows about it."""

    id: str
    name: str
    path: Path
    folder: Path
    fingerprint: str
    # The number of bytes in the file.
    size: int
    format: str
    start: str
    extension: str
    preview_name: str
    width: int
    height: int
    view_width: int
    view_height: int
    # Resolution. recorded and recorded_y come from the file; recorded_y is
    # None when the pixels are square.
    recorded: float | None
    recorded_y: float | None
    recorded_usable: bool
    # True when the file gives no usable resolution, so the page asks.
    needs_dpi: bool
    # Why the file's resolution is not used, or None.
    dpi_note: str | None
    # The resolution detection and the size checks use, or None.
    dpi: float | None
    override_dpi: float | None = None
    page_notice: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    opened: bool = False
    saved: bool = False
    # The boxes after the last detection, restore or save.
    base: list[Box] | None = None
    # The dpi at the last detection, restore or save. A scan whose dpi
    # differs from it has unsaved changes.
    base_dpi: float | None = None
    # The boxes as the page last sent them.
    current: list[Box] | None = None
    # Detection results, kept for their notes.
    detected: list[PhotoBox] | None = None
    detected_dpi: float | None = None
    detected_doubts: list[str] = field(default_factory=list)
    ignored_small_regions: int = 0
    restored: bool = False
    notice: str | None = None
    # True once the boxes hold the user's choices (restored from a fixes
    # file or changed by hand). A new dpi then keeps the boxes.
    user_boxes: bool = False
    # The fixes file saved earlier for this same file (same name and
    # fingerprint), read when the scan was sent, or None.
    own_fixes: dict | None = None
    own_fixes_name: str | None = None
    # Photo files this scan wrote in this session: name to {"sha256", "size"}.
    # Like the photos in its fixes file, a later save may write over them or
    # delete them, but only while their bytes still match.
    written_photos: dict[str, dict] = field(default_factory=dict)

    @property
    def view_path(self) -> Path:
        return self.folder / "view.jpg"

    @property
    def boxes_edited(self) -> bool:
        """True when the boxes differ from those of the last detection, restore or save."""
        if self.current is None or self.base is None:
            return False
        if len(self.current) != len(self.base):
            return True
        return not all(a.same_place(b) and a.turn == b.turn
                       for a, b in zip(self.current, self.base))

    @property
    def edited(self) -> bool:
        """True when the boxes or the typed dpi have changes that are not saved."""
        if self.boxes_edited:
            return True
        return self.current is not None and self.needs_dpi and self.dpi != self.base_dpi

    @property
    def status(self) -> str:
        if self.edited:
            return "edited"
        if self.saved:
            return "saved"
        if self.opened:
            return "opened"
        return "new"

    @property
    def size_dpi(self) -> tuple[float | None, float | None]:
        """The resolution sizes in inches are worked out with, across and down."""
        if self.override_dpi is not None:
            return self.override_dpi, None
        if self.recorded_y is not None and self.recorded_usable:
            return self.recorded, self.recorded_y
        return self.dpi, None


def _check_box(scan: Scan, box: Box) -> tuple[list[str], list[str]]:
    """Warnings and doubts for a box, with detect.py's size rules."""
    from photosplit import detect

    warnings: list[str] = []
    doubts: list[str] = []
    photo = box.photo_box()
    dpi_x, dpi_y = scan.size_dpi
    if detect._exceeds_print_aspect(photo, dpi_x / dpi_y if dpi_y else 1.0):
        doubts.append(detect.DOUBT_PRINT_ASPECT)
    if scan.detected is not None and scan.detected_dpi == scan.dpi:
        for found in scan.detected:
            if box.same_place(found):
                # Saved boxes can predate the aspect check. Keep their other notes.
                previous = [note for note in found.doubts if note != detect.DOUBT_PRINT_ASPECT]
                return list(found.warnings), previous + doubts
    if abs(box.angle) > detect.TILT_WARNING_DEGREES:
        warnings.append(detect.WARN_TILT)
    if scan.dpi is None:
        warnings.append(detect.WARN_SIZE_SKIPPED)
    elif not detect._size_is_known(box.width, box.height, scan.dpi):
        warnings.append(detect.WARN_SIZE)
    elif detect._ratio_is_off(box.width, box.height, scan.dpi):
        warnings.append(detect.WARN_RATIO)
    corners = photo.corners()
    # Associate a clipped source edge with its sheet even when the user
    # moves or resizes the other three sides.
    reach = max(2., (dpi_x or 0) / 25.4 * .5)
    extent = np.array([scan.width, scan.height])
    near = np.r_[corners.min(0), extent - corners.max(0)] <= reach
    for found in scan.detected or []:
        if detect.DOUBT_TOUCHES_BORDER in found.doubts:
            original = found.corners()
            clipped = np.r_[original.min(0), extent - original.max(0)] <= reach
            if (np.any(near & clipped) and detect._overlap_area(original, corners)
                    > .7 * max(found.width * found.height, box.width * box.height)):
                doubts.append(detect.DOUBT_TOUCHES_BORDER)
                break
    if (corners[:, 0].min() < -1.0 or corners[:, 1].min() < -1.0
            or corners[:, 0].max() > scan.width + 1.0 or corners[:, 1].max() > scan.height + 1.0):
        doubts.append(DOUBT_PAST_EDGE)
    return warnings, doubts


def _size_in(scan: Scan, box: Box) -> list[float] | None:
    dpi, dpi_y = scan.size_dpi
    if not dpi:
        return None
    width, height = cli._size_in_inches(box.photo_box(), dpi, dpi_y)
    return [round(width, 3), round(height, 3)]


def _result(scan: Scan, boxes: list[Box]) -> DetectResult:
    """The boxes with their notes, as detection would give them."""
    from photosplit.detect import DOUBT_NO_PHOTO

    photos = []
    for box in boxes:
        photo = box.photo_box()
        photo.warnings, photo.doubts = _check_box(scan, box)
        photos.append(photo)
    doubts = [d for d in scan.detected_doubts if d != DOUBT_NO_PHOTO]
    if scan.page_notice and scan.page_notice not in doubts:
        doubts.append(scan.page_notice)
    if not boxes:
        doubts.append(DOUBT_NO_PHOTO)
    return DetectResult(photos=photos, doubts=doubts, size_check_skipped=scan.dpi is None,
                        ignored_small_regions=scan.ignored_small_regions if not scan.boxes_edited else 0)


def _report_line(scan: Scan, result: DetectResult) -> str:
    """The report line of the photosplit command, for this scan."""
    notes = []
    skip_reason = None
    skip_hint: str | None = DPI_HINT
    report_dpi, report_dpi_y = scan.dpi, None
    if scan.override_dpi is not None:
        notes.append(cli.override_note(scan.recorded, scan.recorded_y, scan.override_dpi))
    elif scan.recorded_y is not None and scan.recorded_usable:
        skip_reason, skip_hint = scan.dpi_note, None
        report_dpi, report_dpi_y = scan.recorded, scan.recorded_y
    elif scan.needs_dpi and scan.recorded is not None:
        if scan.dpi is not None:
            notes.append(f"{scan.dpi_note}, {scan.dpi:g} dpi is used instead")
        else:
            skip_reason = scan.dpi_note
    if scan.extension != Path(scan.name).suffix:
        notes.append(f"the file holds {scan.format} data, so the photos are saved as "
                     f"{scan.extension}")
    return cli.format_report_line(scan.name, result, report_dpi, notes, skip_reason,
                                  report_dpi_y, skip_hint)


@dataclass
class FixesFile:
    """A fixes file found in the preview folder.

    data is the parsed JSON object, or None when the file cannot be read.
    """

    path: Path
    data: dict | None

    @property
    def preview_name(self) -> str:
        """The preview file name that goes with this fixes file."""
        return self.path.name[: -len(FIXES_SUFFIX)] + ".jpg"

    @property
    def scan(self):
        return self.data.get("scan") if self.data is not None else None

    @property
    def fingerprint(self):
        return self.data.get("fingerprint") if self.data is not None else None

    @property
    def output_name(self) -> tuple[str, str] | None:
        """The start and extension of the saved photo names, if recorded and valid."""
        return _recorded_output_name(self.data)

    @property
    def names_ok(self) -> bool:
        """False when the file records output names that this program never writes."""
        return _fixes_names_ok(self.data)


def _plain_name(name) -> bool:
    """True when name is a plain file name: no folder, not "." or "..", no control characters."""
    return (isinstance(name, str) and name not in ("", ".", "..") and "/" not in name
            and "\\" not in name and not Path(name).is_absolute()
            and not any(ord(ch) < 32 or ord(ch) == 127 for ch in name))


def _recorded_output_name(data) -> tuple[str, str] | None:
    """The start and extension recorded in fixes data, or None if missing or not valid.

    The fixes file can be changed by anyone, so the names in it are only used
    when they are plain file names with an extension this program writes.
    """
    if not isinstance(data, dict):
        return None
    start, extension = data.get("start"), data.get("extension")
    if not (_plain_name(start) and isinstance(extension, str)
            and extension.lower() in SUPPORTED_EXTENSIONS and _plain_name(start + extension)):
        return None
    return start, extension


def _recorded_photos(data) -> list[tuple[str, dict | None]] | None:
    """The photo names in fixes data, each with its {"sha256", "size"} or None.

    A name without a hash (the list of plain names that older versions
    wrote) gets None, so it does not count as this scan's photo. Returns
    None when a name is not "<start>_<N><extension>" for the start and
    extension recorded in the same data.
    """
    photos = data.get("photos", []) if isinstance(data, dict) else []
    if not isinstance(photos, list):
        return None
    if not photos:
        return []
    output = _recorded_output_name(data)
    if output is None:
        return None
    pattern = re.compile(re.escape(output[0]) + r"_[1-9][0-9]*" + re.escape(output[1]))
    found = []
    for item in photos:
        stamp = None
        if isinstance(item, dict):
            name, sha, size = item.get("name"), item.get("sha256"), item.get("size")
            if (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)
                    and isinstance(size, int) and not isinstance(size, bool) and size >= 0):
                stamp = {"sha256": sha, "size": size}
        else:
            name = item
        if not (_plain_name(name) and pattern.fullmatch(name)):
            return None
        found.append((name, stamp))
    return found


def _fixes_names_ok(data) -> bool:
    """True unless fixes data records a start, extension or photo name that is not valid."""
    if not isinstance(data, dict):
        return True
    if ("start" in data or "extension" in data) and _recorded_output_name(data) is None:
        return False
    return _recorded_photos(data) is not None


def _file_stamp(path: Path) -> dict | None:
    """The size and sha256 of the file at path, or None if it cannot be read."""
    digest = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
    except OSError:
        return None
    return {"sha256": digest.hexdigest(), "size": size}


def _note_list(value) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    return None


# ---------------------------------------------------------------------------
# The application: state and the work behind each request
# ---------------------------------------------------------------------------


def fixes_in(preview_dir: Path) -> list[FixesFile]:
    """The fixes files in the preview folder, from earlier saves."""
    try:
        paths = sorted(p for p in preview_dir.iterdir()
                       if p.name.endswith(FIXES_SUFFIX) and p.is_file())
    except OSError:
        return []
    found = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        found.append(FixesFile(path, data if isinstance(data, dict) else None))
    return found

class App:
    """Everything the server knows, and the work behind each request.

    out_dir: where saved photos go.
    default_dpi: the resolution for scans whose file gives no usable one.
    detect: the function that finds the photos (replaceable in tests).
    """

    def __init__(self, out_dir: Path, default_dpi: float | None = None,
                 detect: Callable[[np.ndarray, float | None], DetectResult] | None = None,
                 *, override_dpi: float | None = None):
        self.out_dir = Path(out_dir)
        self.override_dpi = override_dpi
        self.default_dpi = default_dpi
        self.layout_path = self.preview_dir / LAYOUT_FILE
        self.input_paths: list[Path] = []
        self.detect = detect
        self._temp = tempfile.TemporaryDirectory(prefix="photosplit-web-",
                                                 ignore_cleanup_errors=True)
        self.temp_dir = Path(self._temp.name)
        self._lock = threading.Lock()
        self._scans: OrderedDict[str, Scan] = OrderedDict()
        self._next_id = 1
        self._taken_outputs: set[str] = set()
        self._taken_previews: set[str] = set()
        self._images: OrderedDict[str, ScanImage] = OrderedDict()
        self._images_lock = threading.Lock()
        # Running saves. Stopping waits until there are none.
        self._saves_done = threading.Condition()
        self._saves_running = 0
        self.closing = False

    def close(self) -> None:
        """Delete the temporary copies of the scans."""
        with self._images_lock:
            self._images.clear()
        self._temp.cleanup()

    @property
    def preview_dir(self) -> Path:
        return self.out_dir / cli.PREVIEW_FOLDER_NAME

    # ---- looking things up ----

    def scan(self, scan_id: str) -> Scan:
        with self._lock:
            scan = self._scans.get(scan_id)
        if scan is None:
            raise ApiError(404, f"no scan with id {scan_id}")
        return scan

    def _image(self, scan: Scan) -> ScanImage:
        with self._images_lock:
            image = self._images.get(scan.id)
            if image is not None:
                self._images.move_to_end(scan.id)
                return image
        try:
            image = read_image(scan.path)
        except ImageReadError as exc:
            raise ApiError(500, f"cannot read the copy of {scan.name}: {exc}") from exc
        self._remember(scan.id, image)
        return image

    def _remember(self, scan_id: str, image: ScanImage) -> None:
        with self._images_lock:
            self._images[scan_id] = image
            self._images.move_to_end(scan_id)
            while len(self._images) > DECODED_SCANS_KEPT:
                self._images.popitem(last=False)

    # ---- JSON ----

    def state(self) -> dict:
        with self._lock:
            scans = list(self._scans.values())
        return {"out_dir": str(self.out_dir), "default_dpi": self.default_dpi,
                "scans": [self.entry(scan) for scan in scans]}

    def entry(self, scan: Scan) -> dict:
        """The short description of a scan used in the list.

        It does not wait for the scan's lock, so the list answers at once
        while detection runs on a scan.
        """
        doubtful = None
        count = None
        current = scan.current
        if current is not None:
            doubtful = _result(scan, current).doubtful
            count = len(current)
        return {"id": scan.id, "name": scan.name, "status": scan.status,
                "doubtful": doubtful, "photo_count": count,
                "photo_names": f"{scan.start}_N{scan.extension}"}

    def details(self, scan: Scan) -> dict:
        """Everything the page needs to show one scan."""
        with scan.lock:
            boxes = scan.current or []
            result = _result(scan, boxes)
            out_boxes = []
            for box, photo in zip(boxes, result.photos):
                item = box.to_json()
                item.update(warnings=photo.warnings, doubts=photo.doubts,
                            size_in=_size_in(scan, box))
                out_boxes.append(item)
            data = self.entry(scan)
            data.update(
                width=scan.width, height=scan.height,
                view_width=scan.view_width, view_height=scan.view_height,
                dpi=scan.dpi, dpi_note=scan.dpi_note, needs_dpi=scan.needs_dpi,
                boxes=out_boxes, scan_doubts=result.doubts, restored=scan.restored,
                notice=scan.notice, edited=scan.edited,
                report_line=_report_line(scan, result),
            )
            return data

    # ---- adding a scan ----

    def add_scan(self, name: str, body, length: int) -> dict:
        """Store an uploaded scan. body is a file object with length bytes."""
        check_scan_name(name)
        with self._lock:
            scan_id = f"s{self._next_id}"
            self._next_id += 1
        folder = self.temp_dir / scan_id
        folder.mkdir()
        # A fixed name, so no upload name can clash with view.jpg.
        path = folder / ("scan" + Path(name).suffix.lower())
        digest = hashlib.sha256()
        left = length
        try:
            try:
                with open(path, "wb") as handle:
                    while left > 0:
                        chunk = body.read(min(left, 1024 * 1024))
                        if not chunk:
                            raise ApiError(400, "the upload ended early")
                        digest.update(chunk)
                        handle.write(chunk)
                        left -= len(chunk)
            except OSError as exc:
                raise ApiError(500, f"cannot store the copy of {name} in {self.temp_dir}: "
                                    f"{exc}") from exc
            image = read_image(path)
            fmt = file_format(path)
        except ImageReadError:
            _remove_tree(folder)
            raise ApiError(400, f"cannot read {name}: it is not a JPEG, PNG or TIFF "
                                "image, or the file is damaged") from None
        except BaseException:
            _remove_tree(folder)
            raise
        if length == 0 or fmt is None:
            _remove_tree(folder)
            raise ApiError(400, f"cannot read {name}: it is not a JPEG, PNG or TIFF image")

        height, width = image.pixels.shape[:2]
        # Until the scan is in the list, a failure leaves nothing behind.
        try:
            scale = min(1.0, VIEW_LONG_SIDE / float(max(width, height)))
            view_w, view_h = max(1, round(width * scale)), max(1, round(height * scale))
            try:
                _write_jpeg(folder / "view.jpg", _scaled(image.pixels, view_w, view_h))
            except OSError as exc:
                raise ApiError(500, f"cannot store the copy of {name} in {self.temp_dir}: "
                                    f"{exc}") from exc
            settings = self._dpi_settings(image)
            fingerprint = digest.hexdigest()
            on_disk = fixes_in(self.preview_dir)

            with self._lock:
                start, extension, preview_name, own = self._names(name, fmt, fingerprint,
                                                                  on_disk)
                scan = Scan(id=scan_id, name=name, path=path, folder=folder,
                            fingerprint=fingerprint, size=length, format=fmt, start=start,
                            extension=extension, preview_name=preview_name, width=width,
                            height=height, view_width=view_w, view_height=view_h, page_notice=image.page_notice, **settings)
                if own is not None:
                    scan.own_fixes, scan.own_fixes_name = own.data, own.path.name
                self._scans[scan_id] = scan
        except BaseException:
            _remove_tree(folder)
            raise
        self._remember(scan_id, image)
        return self.entry(scan)

    def _names(self, name: str, fmt: str, fingerprint: str, on_disk: list[FixesFile]
               ) -> tuple[str, str, str, FixesFile | None]:
        """Photo name start, extension and preview name for a new scan.

        The same rules as the photosplit command, applied one scan at a
        time so the scans sent earlier keep their names. Two more rules
        come from the fixes files of earlier saves:

        - A scan saved earlier (same name, same fingerprint) gets back the
          names it was saved with, when no scan on the page holds them.
        - Names held by the fixes file of a scan with another name are
          skipped, so this scan does not write over that scan's photos,
          preview and fixes.

        Returns the start, the extension, the preview name and the scan's
        own fixes file (or None).
        """
        path = Path(name)
        extension = cli._output_extension(path, fmt)
        own = None
        for item in on_disk:
            # A fixes file with names this program never writes is not used.
            if item.scan == name and item.fingerprint == fingerprint and item.names_ok:
                if own is None or (own.preview_name.lower() in self._taken_previews
                                   and item.preview_name.lower() not in self._taken_previews):
                    own = item
        others = [item for item in on_disk if item.data is not None and item.scan != name]

        start = None
        if own is not None and own.output_name is not None:
            recorded_start, recorded_extension = own.output_name
            if (recorded_extension == extension
                    and (recorded_start + extension).lower() not in self._taken_outputs):
                start = recorded_start
                self._taken_outputs.add((start + extension).lower())
        if start is None:
            held = {(item.output_name[0] + item.output_name[1]).lower()
                    for item in others if item.output_name is not None}
            taken = self._taken_outputs | held
            chosen = cli._first_free([path.stem + extension, path.name + extension], taken)
            self._taken_outputs.add(chosen.lower())
            start = chosen[: len(chosen) - len(extension)]

        if own is not None and own.preview_name.lower() not in self._taken_previews:
            preview = own.preview_name
            self._taken_previews.add(preview.lower())
        else:
            same_stem = any(Path(s.name).stem.lower() == path.stem.lower()
                            for s in self._scans.values())
            full, short = path.name + ".jpg", path.stem + ".jpg"
            taken = self._taken_previews | {item.preview_name.lower() for item in others}
            preview = cli._first_free([full] if same_stem else [short, full], taken)
            self._taken_previews.add(preview.lower())
        return start, extension, preview, own

    def _dpi_settings(self, image: ScanImage) -> dict:
        """The resolution fields of a Scan, by the rules of the command."""
        pixels = image.pixels
        recorded, recorded_y = image.dpi, image.dpi_y
        if (recorded is not None and recorded_y is not None
                and abs(recorded - recorded_y) <= cli.NEAR_EQUAL_DPI * max(recorded, recorded_y)):
            recorded_y = None
        usable = cli.recorded_dpi_is_usable(pixels, recorded, recorded_y)
        note = None
        needs = False
        dpi = None
        if not usable:
            length = cli.scan_length_inches(pixels, recorded, recorded_y)
            value = f"{recorded:g}"
            if image.dpi_y is not None:
                value += f" x {image.dpi_y:g}"
            note = (f"the file says {value} dpi, which would make the scan "
                    f"{length:.0f} inches long, so that value is not used")
            needs = True
        elif recorded_y is not None:
            note = (f"the pixels are not square, {recorded:g} dpi across and "
                    f"{recorded_y:g} dpi down, so sizes are shown but not checked")
        elif recorded is None:
            note = "the file records no resolution"
            needs = True
        else:
            dpi = recorded
        if needs and self.default_dpi is not None:
            if cli.recorded_dpi_is_usable(pixels, self.default_dpi):
                dpi = self.default_dpi
            else:
                length = cli.scan_length_inches(pixels, self.default_dpi)
                note += (f"; --dpi {self.default_dpi:g} would make the scan {length:.0f} "
                         "inches long, so it is not used either")
        if self.override_dpi is not None:
            if not cli.recorded_dpi_is_usable(pixels, self.override_dpi):
                raise ApiError(400, f"--override-dpi would make the scan longer than {cli.MAX_SCAN_INCHES:g} inches")
            dpi, needs = self.override_dpi, False
            note = cli.override_note(recorded, recorded_y, dpi)
        return dict(recorded=recorded, recorded_y=recorded_y, recorded_usable=usable,
                    override_dpi=self.override_dpi,
                    needs_dpi=needs, dpi_note=note, dpi=dpi)

    # ---- opening and fixing ----

    def open_scan(self, scan_id: str) -> dict:
        scan = self.scan(scan_id)
        with scan.lock:
            self._ensure_boxes(scan)
            scan.opened = True
            return self.details(scan)

    def _ensure_boxes(self, scan: Scan, body: dict | None = None) -> None:
        """Find the boxes the first time: from a fixes file or by detection.

        body is the request, or None. A dpi in it is used for a scan whose
        file gives none. It wins over the dpi in a fixes file, and detection
        runs with it.
        """
        take, dpi = self._request_dpi(scan, body or {})
        if scan.current is None:
            self._restore(scan)
        if take:
            scan.dpi = dpi
        if scan.current is None:
            self._run_detection(scan)

    def _run_detection(self, scan: Scan) -> None:
        image = self._image(scan)
        dpi_x, dpi_y = scan.size_dpi
        if self.detect is None:
            path = self.layout_path
            try:
                layout = BatchLayout.read(path)
            except FileNotFoundError:
                layout = None
            except (ValueError, OSError) as exc:
                layout = None
                scan.notice = f"The saved batch layout could not be read ({exc}). Using the built-in layout."
            result = _detect(image.pixels, scan.dpi, pixel_height=dpi_x / dpi_y if dpi_y else 1.0,
                             layout=layout)
        else:
            result = self.detect(image.pixels, scan.dpi)
        scan.detected = [replace(p, warnings=list(p.warnings), doubts=list(p.doubts))
                         for p in result.photos]
        scan.detected_dpi = scan.dpi
        scan.detected_doubts = list(result.doubts)
        scan.ignored_small_regions = result.ignored_small_regions
        scan.base_dpi = scan.dpi
        scan.base = [Box(center=(float(p.center[0]), float(p.center[1])),
                         width=float(p.width), height=float(p.height),
                         angle=float(p.angle)) for p in result.photos]
        scan.current = list(scan.base)

    def fixes_path(self, scan: Scan) -> Path:
        stem = scan.preview_name[: -len(".jpg")]
        return self.preview_dir / (stem + FIXES_SUFFIX)

    def _restore(self, scan: Scan) -> bool:
        """Use the boxes from an earlier save of this same file, if there are any.

        The scan's own fixes file was found when the scan was sent. If there
        is none, the fixes file under this scan's preview name is read only
        to tell the user why it was not used.
        """
        if scan.own_fixes is not None:
            data = scan.own_fixes
            shown = f"{cli.PREVIEW_FOLDER_NAME}/{scan.own_fixes_name}"
        else:
            path = self.fixes_path(scan)
            shown = f"{cli.PREVIEW_FOLDER_NAME}/{path.name}"
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return False
            except (OSError, ValueError):
                scan.notice = (f"The fixes file {shown} could not be read, so the photos "
                               "were found again.")
                return False
        if not isinstance(data, dict) or data.get("scan") != scan.name:
            return False
        if data.get("fingerprint") != scan.fingerprint:
            scan.notice = (f"The fixes saved earlier in {shown} are for a different file "
                           f"named {scan.name}, so they were ignored and the photos were "
                           "found again. Saving this scan replaces those fixes and the "
                           f"photos {scan.start}_N{scan.extension}.")
            return False
        try:
            if not _fixes_names_ok(data):
                raise ApiError(400, "it names photo files that this program does not write")
            boxes = parse_boxes(data.get("boxes"), scan.width, scan.height)
            dpi = data.get("dpi")
            if self.override_dpi is None and data.get("override_dpi") is not None:
                scan.override_dpi = scan.dpi = self._valid_dpi(scan, data["override_dpi"])
                scan.needs_dpi = False
                scan.dpi_note = cli.override_note(scan.recorded, scan.recorded_y, scan.dpi)
            elif scan.needs_dpi and dpi is not None:
                scan.dpi = self._valid_dpi(scan, dpi)
        except ApiError as exc:
            scan.notice = (f"The fixes file {shown} could not be used ({exc.message}), "
                           "so the photos were found again.")
            return False
        # The notes saved with the boxes stay with each box while it is not
        # changed, as the notes from detection do. So a scan that was
        # doubtful when it was saved is still doubtful.
        noted = []
        for box, item in zip(boxes, data["boxes"]):
            warnings, doubts = _note_list(item.get("warnings")), _note_list(item.get("doubts"))
            if warnings is not None and doubts is not None:
                photo = box.photo_box()
                photo.warnings, photo.doubts = warnings, doubts
                noted.append(photo)
        scan.detected = noted
        scan.detected_dpi = scan.dpi
        scan.detected_doubts = _note_list(data.get("doubts")) or []
        scan.ignored_small_regions = 0
        scan.base = boxes
        scan.base_dpi = scan.dpi
        scan.current = list(boxes)
        scan.restored = True
        scan.user_boxes = True
        scan.notice = f"The fixes saved earlier in {shown} were restored."
        return True

    def _valid_dpi(self, scan: Scan, value) -> float:
        dpi = _number(value, "dpi")
        if dpi <= 0:
            raise ApiError(400, "dpi must be above 0")
        length = max(scan.width, scan.height) / dpi
        if length > cli.MAX_SCAN_INCHES:
            raise ApiError(400, f"{dpi:g} dpi would make the scan {length:.0f} inches long, "
                                "which cannot be right")
        return dpi

    def _request_dpi(self, scan: Scan, body: dict) -> tuple[bool, float | None]:
        """Whether to use the dpi in a request, and its value.

        Only a scan whose file gives no usable dpi takes one from a request.
        Raises ApiError(400) when the value cannot be right.
        """
        if not (scan.needs_dpi and "dpi" in body):
            return False, None
        return True, None if body["dpi"] is None else self._valid_dpi(scan, body["dpi"])

    def set_dpi(self, scan_id: str, body: dict) -> dict:
        scan = self.scan(scan_id)
        if "dpi" not in body:
            raise ApiError(400, "send the resolution as {\"dpi\": number}")
        with scan.lock:
            if not scan.needs_dpi:
                raise ApiError(400, f"{scan.name} records its own resolution")
            if scan.current is None:
                self._ensure_boxes(scan, body)
            else:
                old = scan.dpi
                _, scan.dpi = self._request_dpi(scan, body)
                if scan.dpi != old and not scan.user_boxes and not scan.boxes_edited:
                    # Nothing was changed by hand, so detection runs again with
                    # the new resolution. Files saved before no longer match.
                    self._run_detection(scan)
                    scan.saved = False
            # Otherwise the boxes stay. If the dpi now differs from the one
            # last saved or restored, the scan shows as edited.
            scan.opened = True
            return self.details(scan)

    def _take_boxes(self, scan: Scan, body: dict) -> list[Box]:
        boxes = parse_boxes(body.get("boxes"), scan.width, scan.height)
        self._ensure_boxes(scan, body)
        scan.current = boxes
        if scan.boxes_edited:
            scan.user_boxes = True
        return boxes

    def check(self, scan_id: str, body: dict) -> dict:
        scan = self.scan(scan_id)
        with scan.lock:
            self._take_boxes(scan, body)
            scan.opened = True
            return self.details(scan)

    def confirm_layout(self, scan_id: str, body: dict) -> dict:
        scan = self.scan(scan_id)
        with self._saving_guard(), scan.lock:
            boxes = parse_boxes(body.get("boxes"), scan.width, scan.height)
            dpi_x, dpi_y = scan.size_dpi
            try:
                layout = BatchLayout.from_photos([box.photo_box() for box in boxes],
                                                 dpi_x / dpi_y if dpi_y else 1., scan.dpi)
                self.preview_dir.mkdir(parents=True, exist_ok=True)
                _write_text_atomic(self.preview_dir / LAYOUT_FILE, layout.to_json())
            except ValueError as exc:
                raise ApiError(400, str(exc)) from exc
            except OSError as exc:
                raise ApiError(500, f"cannot save the layout: {exc}") from exc
            return {"slots": len(boxes)}

    def crop_preview(self, scan_id: str, body: dict) -> bytes:
        scan = self.scan(scan_id)
        box = parse_box(body.get("box"), scan.width, scan.height)
        with scan.lock:
            image = self._image(scan)
        photo = photo_pixels(image.pixels, box.photo_box(), scan.dpi, box.turn)
        height, width = photo.shape[:2]
        scale = min(1.0, CROP_PREVIEW_LONG_SIDE / float(max(width, height)))
        small = _scaled(photo, max(1, round(width * scale)), max(1, round(height * scale)))
        return _jpeg_bytes(small)

    # ---- saving ----

    @contextmanager
    def _saving_guard(self) -> Iterator[None]:
        """Count a running save, so stopping waits for it to finish."""
        with self._saves_done:
            if self.closing:
                raise ApiError(503, "photosplit is stopping, so nothing more is saved")
            self._saves_running += 1
        try:
            yield
        finally:
            with self._saves_done:
                self._saves_running -= 1
                self._saves_done.notify_all()

    def stop_saving(self, on_wait: Callable[[], None] | None = None) -> None:
        """Refuse new saves and wait until the running ones are finished.

        on_wait is called once if there is a save to wait for.
        """
        with self._saves_done:
            self.closing = True
            if self._saves_running and on_wait is not None:
                on_wait()
            while self._saves_running:
                self._saves_done.wait()

    def save(self, scan_id: str, body: dict) -> dict:
        scan = self.scan(scan_id)
        with self._saving_guard(), scan.lock:
            self._take_boxes(scan, body)
            scan.opened = True
            return self._write(scan)

    def export_reviewed(self, source: Path, redetect: bool) -> int:
        """Restore a local scan and export with the same ownership checks as Save."""
        with source.open("rb") as stream:
            entry = self.add_scan(source.name, stream, source.stat().st_size)
        scan = self.scan(entry["id"])
        if not self._restore(scan) and not redetect:
            raise ApiError(409, f"{source.name} differs from its saved review or the boxes "
                                "cannot be restored; use --redetect or another output folder")
        if redetect:
            self._run_detection(scan)
        done = self._write(scan)
        print(done["report_line"], flush=True)
        return cli.EXIT_DOUBTFUL if _result(scan, scan.current).doubtful else cli.EXIT_OK

    def _uploaded_copy(self, path: Path) -> Scan | None:
        """The scan on the page whose file has the same bytes as path, or None.

        The output folder can hold the original scans. Their files must not
        be written over or deleted.
        """
        try:
            size = path.stat().st_size
        except OSError:
            return None
        with self._lock:
            same_size = [s for s in self._scans.values() if s.size == size]
        if not same_size:
            return None
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        except OSError:
            return None
        fingerprint = digest.hexdigest()
        return next((s for s in same_size if s.fingerprint == fingerprint), None)

    def _refuse(self, path: Path, folder: Path | None = None) -> str | None:
        """Why path must not be written over, or None.

        folder is where path must be, directly: the output folder unless
        another one is given.
        """
        folder = self.out_dir if folder is None else folder
        if not _directly_in(path, folder):
            return f"it is not a file directly in {folder}"
        if cli._is_input_file(path, self.input_paths):
            return "it is one of the input scans"
        other = self._uploaded_copy(path)
        if other is None:
            return None
        return f"it is the same file as the scan {other.name} on the page"

    def _owned_photos(self, scan: Scan, fixes_data) -> dict[str, dict]:
        """The photo files this scan saved before and that still hold those bytes.

        The candidates are the photos listed in the scan's fixes file (when
        that file is for a scan of the same name) and the photos it wrote in
        this session. A file counts only while its size and sha256 match the
        ones recorded when it was written, so a photo that was replaced by
        hand is not this scan's any more. Returns name to {"sha256", "size"}.
        A save may write over or delete these files, and no other file.
        """
        stamps: dict[str, dict] = {}
        if isinstance(fixes_data, dict) and fixes_data.get("scan") == scan.name:
            for name, stamp in _recorded_photos(fixes_data) or []:
                if stamp is not None:
                    stamps[name] = stamp
        stamps.update(scan.written_photos)
        owned = {}
        for name, stamp in stamps.items():
            path = self.out_dir / name
            try:
                if path.is_symlink() or path.stat().st_size != stamp["size"]:
                    continue
            except OSError:
                continue
            if _file_stamp(path) == stamp:
                owned[name] = stamp
        return owned

    def _read_fixes(self, path: Path):
        """The JSON in a fixes file, or None when it is missing or cannot be read."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write(self, scan: Scan) -> dict:
        """Write the photos, the preview and the fixes file of one scan."""
        boxes = scan.current or []
        result = _result(scan, boxes)
        fixes = self.fixes_path(scan)
        preview_path = self.preview_dir / scan.preview_name
        fixes_data = self._read_fixes(fixes)
        if isinstance(fixes_data, dict) and fixes_data.get("scan") != scan.name:
            # Another photosplit-web on this output folder saved a scan with
            # another name under these names after this scan was sent.
            held = [self._shown(fixes)]
            if preview_path.exists():
                held.append(self._shown(preview_path))
            raise ApiError(409, f"nothing was saved, because {' and '.join(held)} belong to "
                                f"the scan {fixes_data.get('scan')!r}, which was saved by "
                                "another photosplit-web using this output folder; send this "
                                "scan again or choose another output folder")
        owned = self._owned_photos(scan, fixes_data)
        photos = [self.out_dir / f"{scan.start}_{n}{scan.extension}"
                  for n in range(1, len(boxes) + 1)]
        refused = []
        for target, folder in [*((p, self.out_dir) for p in photos),
                               (preview_path, self.preview_dir), (fixes, self.preview_dir)]:
            reason = self._refuse(target, folder)
            if (reason is None and target in photos and target.name not in owned
                    and (target.exists() or target.is_symlink())):
                reason = ("it was not saved from this scan, or it was changed after "
                          "the save; move it away or choose another output folder")
            if reason is not None:
                refused.append(f"{self._shown(target)} ({reason})")
        if refused:
            raise ApiError(409, "nothing was saved, because these files would be written "
                                "over: " + "; ".join(refused))
        image = self._image(scan)
        if scan.dpi is not None and (scan.needs_dpi or scan.override_dpi is not None):
            # The photo files record the resolution given on the page.
            image = replace(image, dpi=scan.dpi, dpi_y=None)
        try:
            self.preview_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ApiError(500, f"cannot create the output folder {self.out_dir}: {exc}") from exc
        saved = write_scan_outputs(
            image, result, scan.dpi, self.out_dir, (scan.start, scan.extension), preview_path,
            turns=[box.turn for box in boxes],
            refuse=lambda path: self._refuse(
                path, self.preview_dir if path == preview_path else self.out_dir))
        written = [self._shown(path) for path in saved.written]
        # Every photo name this save tried is this scan's file now, even when
        # its write failed part way: the check above made sure each one was
        # missing or already this scan's, so whatever is there came from
        # this scan.
        for path in photos:
            stamp = _file_stamp(path)
            if stamp is not None:
                scan.written_photos[path.name] = stamp
        if saved.errors:
            # The fixes file still records every photo this scan owns now, so
            # a later save, in this session or the next, may replace them.
            # Older photos are not deleted, since the new set is incomplete.
            kept = dict(owned)
            kept.update({p.name: scan.written_photos[p.name] for p in photos
                         if p.name in scan.written_photos})
            scan.written_photos = dict(kept)
            errors = list(saved.errors)
            try:
                _write_text_atomic(fixes, self._fixes_text(scan, boxes, result, kept))
            except OSError as exc:
                errors.append(f"cannot write {fixes}: {exc}")
            raise ApiError(500, "; ".join(errors))
        deleted = []
        errors = []
        # The photos this scan saved before and did not write again now are
        # deleted, whatever their extension: a rescan of another image type
        # writes other names.
        kept = {p.name: scan.written_photos[p.name] for p in photos
                if p.name in scan.written_photos}
        for name in sorted(set(owned) - {p.name for p in photos}, key=_photo_order):
            path = self.out_dir / name
            if cli._is_input_file(path, self.input_paths) or self._uploaded_copy(path) is not None:
                # One of the scans on the page; it is not an older photo.
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                errors.append(f"cannot delete {path}: {exc}")
                # Still this scan's photo, so a later save tries again.
                kept[name] = owned[name]
            else:
                deleted.append(name)
        scan.written_photos = dict(kept)
        try:
            _write_text_atomic(fixes, self._fixes_text(scan, boxes, result, kept))
        except OSError as exc:
            errors.append(f"cannot write {fixes}: {exc}")
        else:
            written.append(self._shown(fixes))
        if errors:
            raise ApiError(500, "; ".join(errors))
        scan.base = list(boxes)
        scan.base_dpi = scan.dpi
        scan.saved = True
        return {"written": written, "deleted": deleted,
                "report_line": _report_line(scan, result)}

    def _fixes_text(self, scan: Scan, boxes: list, result: DetectResult, kept: dict) -> str:
        """The content of the fixes file for this scan."""
        data = {"version": FIXES_VERSION, "scan": scan.name, "fingerprint": scan.fingerprint,
                "start": scan.start, "extension": scan.extension,
                "dpi": scan.dpi if scan.needs_dpi else None,
                "override_dpi": scan.override_dpi,
                # Each box keeps its notes, so the scan is as doubtful when
                # restored as it is now.
                "boxes": [{**box.to_json(), "warnings": photo.warnings, "doubts": photo.doubts}
                          for box, photo in zip(boxes, result.photos)],
                "doubts": result.doubts,
                # The photo files this scan owns, with the size and sha256 of
                # each. A later save may write over or delete these while
                # their bytes still match, and no other file.
                "photos": [{"name": name, **stamp} for name, stamp in kept.items()]}
        return json.dumps(data, indent=2) + "\n"

    def _shown(self, path: Path) -> str:
        """A written file's name relative to the output folder."""
        try:
            return path.relative_to(self.out_dir).as_posix()
        except ValueError:
            return str(path)

    def save_all(self, body: dict) -> dict:
        """Save clean scans, including ones that have already been viewed."""
        force = body.get("force", False)
        if not isinstance(force, bool):
            raise ApiError(400, "force must be true or false")
        with self._lock:
            scans = list(self._scans.values())
        dirty = body.get("edited", [])
        if not isinstance(dirty, list) or not all(isinstance(i, str) for i in dirty):
            raise ApiError(400, "edited must be a list of scan IDs")
        dirty = set(dirty)
        saved, skipped, edited, errors = [], [], [], []
        with self._saving_guard():
            for scan in scans:
                self._save_one(scan, force, scan.id in dirty, saved, skipped, edited, errors)
        return {"saved": saved, "skipped_doubtful": skipped, "skipped_edited": edited, "errors": errors}

    def _save_one(self, scan: Scan, force: bool, dirty: bool, saved: list, skipped: list,
                  edited: list, errors: list) -> None:
        """Save one scan for save_all, and record what happened."""
        if self.closing:
            if scan.edited or dirty or not scan.saved:
                errors.append(f"{scan.name}: not saved, because photosplit is stopping")
            return
        with scan.lock:
            if scan.edited or dirty:
                edited.append(scan.name)
                return
            if scan.saved:
                return
            try:
                self._ensure_boxes(scan)
                if _result(scan, scan.current or []).doubtful and not force:
                    skipped.append(scan.name)
                    return
                done = self._write(scan)
            except ApiError as exc:
                errors.append(f"{scan.name}: {exc.message}")
                return
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                errors.append(f"{scan.name}: the program failed: "
                              f"{type(exc).__name__}: {exc}")
                return
            saved.append({"name": scan.name, "written": done["written"],
                          "deleted": done["deleted"]})


def check_scan_name(name: str | None) -> None:
    """Raise ApiError(400) unless name is a plain file name of a supported type."""
    if not name:
        raise ApiError(400, "the scan has no file name")
    if ("/" in name or "\\" in name or name in (".", "..")
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in name)):
        raise ApiError(400, f"{name!r} is not a plain file name")
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ApiError(400, f"{name} is not a supported file type "
                            "(.jpg, .jpeg, .png, .tif, .tiff)")


def _remove_tree(folder: Path) -> None:
    import shutil

    shutil.rmtree(folder, ignore_errors=True)


def _scaled(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """A uint8 RGB copy of pixels at width x height."""
    rgb = _to_uint8_rgb(pixels)
    if (rgb.shape[1], rgb.shape[0]) == (width, height):
        return rgb
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def _jpeg_bytes(rgb: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, VIEW_JPEG_QUALITY])
    if not ok:
        raise ApiError(500, "cannot make the JPEG picture")
    return data.tobytes()


def _write_jpeg(path: Path, rgb: np.ndarray) -> None:
    path.write_bytes(_jpeg_bytes(rgb))


def _write_text_atomic(path: Path, text: str) -> None:
    """Write a text file so a reader never sees half of it.

    The text goes to a new file with a unique name in the same folder first,
    so two saves at once do not write the same file. That file is removed
    if anything fails.
    """
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def _directly_in(path: Path, folder: Path) -> bool:
    """True when path, with any links followed, is a file directly in folder."""
    try:
        return path.resolve().parent == folder.resolve()
    except (OSError, RuntimeError):
        return False


def _photo_order(name: str) -> tuple[int, str]:
    """Sort key for photo names "<start>_<N><extension>": by N, then by name."""
    match = re.search(r"_([0-9]+)\.[^.]*$", name)
    return (int(match.group(1)) if match else 0, name)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class WebServer(ThreadingHTTPServer):
    """The HTTP server. app holds the state."""

    daemon_threads = True

    def __init__(self, port: int, app: App):
        self.app = app
        super().__init__(("127.0.0.1", port), Handler)

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def allowed_hosts(self) -> set[str]:
        """The Host values this server answers. Origin must be one of them after "http://"."""
        hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        if self.port == 80:
            # Browsers leave out the port when it is 80, the usual one for http.
            hosts |= {"127.0.0.1", "localhost"}
        return hosts

    def stop_soon(self) -> None:
        """Stop serving. Safe to call from a request thread."""
        threading.Thread(target=self.shutdown, daemon=True).start()


class _Body:
    """The body of a request, counting the bytes not read yet."""

    def __init__(self, rfile, length: int):
        self.rfile = rfile
        self.left = length

    def read(self, size: int) -> bytes:
        data = self.rfile.read(min(size, self.left))
        self.left -= len(data)
        return data


class Handler(BaseHTTPRequestHandler):
    server: WebServer
    server_version = "photosplit-web"

    def log_message(self, format, *args):  # noqa: A002
        # Requests are not logged; errors are printed where they happen.
        pass

    def do_GET(self):
        self._handle("GET")

    def do_PUT(self):
        self._handle("PUT")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")

    # ---- plumbing ----

    def _handle(self, method: str) -> None:
        self._body_read = False
        # The body of an upload, while it is being read, or None.
        self._upload: _Body | None = None
        try:
            self._check_origin()
            self._route(method)
        except ApiError as exc:
            self._drain()
            self._send_json(exc.status, {"error": exc.message})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            self._drain()
            self._send_json(500, {"error": f"the program failed: {type(exc).__name__}: {exc}"})

    def _check_origin(self) -> None:
        """Refuse requests that come from other web sites.

        A site could reach this server through a DNS name that points to
        127.0.0.1. The browser then sends that name in the Host header, so
        only our own address is accepted.
        """
        allowed = self.server.allowed_hosts()
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in allowed:
            raise ApiError(403, "this server only answers requests for "
                                f"127.0.0.1:{self.server.port}")
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip().lower() not in {f"http://{h}" for h in allowed}:
            raise ApiError(403, "requests from other web pages are refused")

    def _length(self, limit: int) -> int:
        text = self.headers.get("Content-Length")
        if text is None:
            raise ApiError(411, "the request has no Content-Length")
        try:
            length = int(text)
        except ValueError:
            raise ApiError(400, "Content-Length is not a number") from None
        if length < 0:
            raise ApiError(400, "Content-Length is below 0")
        if length > limit:
            raise ApiError(413, f"the request is too large (over {limit} bytes)")
        return length

    def _drain(self) -> None:
        """Read and drop an unread body, so the browser gets the answer."""
        if self._body_read:
            return
        self._body_read = True
        if self._upload is not None:
            # An upload that stopped part way: drop the bytes not read yet.
            length = self._upload.left
        else:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            return
        try:
            while length > 0:
                chunk = self.rfile.read(min(length, 1024 * 1024))
                if not chunk:
                    break
                length -= len(chunk)
        except OSError:
            pass

    def _json_body(self) -> dict:
        length = self._length(MAX_JSON_BYTES)
        raw = self.rfile.read(length) if length else b""
        self._body_read = True
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            raise ApiError(400, "the request body is not valid JSON") from None
        if not isinstance(data, dict):
            raise ApiError(400, "the request body must be a JSON object")
        return data

    def _send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload) -> None:
        data = json.dumps(payload).encode("utf-8")
        try:
            self._send(status, data, "application/json; charset=utf-8")
        except OSError:
            pass

    # ---- routes ----

    def _route(self, method: str) -> None:
        app = self.server.app
        parts = urlsplit(self.path)
        path = parts.path
        if method == "GET" and path in ("/", "/index.html"):
            return self._static("index.html")
        if method == "GET" and path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/state":
            self._only(method, "GET")
            return self._send_json(200, app.state())
        if path == "/api/scans":
            self._only(method, "PUT")
            names = parse_qs(parts.query).get("name")
            name = names[0] if names else None
            check_scan_name(name)
            length = self._length(MAX_UPLOAD_BYTES)
            self._upload = _Body(self.rfile, length)
            entry = app.add_scan(name, self._upload, length)
            # add_scan reads the whole body or raises, so it is all read here.
            self._body_read = True
            return self._send_json(200, entry)
        if path == "/api/save-all":
            self._only(method, "POST")
            return self._send_json(200, app.save_all(self._json_body()))
        if path == "/api/quit":
            self._only(method, "POST")
            self._json_body()
            # A save that is running finishes first, so no photo file is
            # left half written.
            app.stop_saving()
            self._send_json(200, {"ok": True})
            self.server.stop_soon()
            return None
        match = _SCAN_PATH.fullmatch(path)
        if match is None:
            raise ApiError(404, f"nothing at {path}")
        scan_id, action = match.groups()
        if action is None:
            # Opening a scan runs detection, so it is a POST: a GET can come
            # from an <img> tag on another site, without an Origin header.
            raise ApiError(405, f"use POST /api/scans/{scan_id}/open to open a scan")
        if action == "view.jpg":
            # A GET only reads. It must not run detection or change a scan.
            self._only(method, "GET")
            scan = app.scan(scan_id)
            return self._send(200, scan.view_path.read_bytes(), "image/jpeg")
        self._only(method, "POST")
        body = self._json_body()
        if action == "open":
            return self._send_json(200, app.open_scan(scan_id))
        if action == "dpi":
            return self._send_json(200, app.set_dpi(scan_id, body))
        if action == "layout":
            return self._send_json(200, app.confirm_layout(scan_id, body))
        if action == "check":
            return self._send_json(200, app.check(scan_id, body))
        if action == "crop-preview":
            return self._send(200, app.crop_preview(scan_id, body), "image/jpeg")
        return self._send_json(200, app.save(scan_id, body))

    def _only(self, method: str, allowed: str) -> None:
        if method != allowed:
            raise ApiError(405, f"use {allowed} here")

    def _static(self, name: str) -> None:
        if not _STATIC_NAME.fullmatch(name) or ".." in name:
            raise ApiError(404, f"no page file named {name}")
        content_type = STATIC_TYPES.get(Path(name).suffix.lower())
        resource = files("photosplit.web").joinpath("static", name)
        if content_type is None or not resource.is_file():
            raise ApiError(404, f"no page file named {name}")
        self._send(200, resource.read_bytes(), content_type)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def make_server(out_dir: Path, default_dpi: float | None = None, port: int = 0,
                detect: Callable[[np.ndarray, float | None], DetectResult] | None = None,
                *, override_dpi: float | None = None) -> WebServer:
    """Make the server, bound to 127.0.0.1. Call serve_forever() to run it.

    When done, call server_close() and then app.close() to delete the
    temporary copies.
    """
    app = App(out_dir, default_dpi, detect, override_dpi=override_dpi)
    try:
        return WebServer(port, app)
    except BaseException:
        app.close()
        raise


def _port(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be between 0 and 65535")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photosplit-web",
        description=(
            "Open a page in the browser to split scans into photos, check the "
            "boxes, fix them, and save."
        ),
    )
    parser.add_argument("-o", dest="output", metavar="DIR", type=Path,
                        default=Path(DEFAULT_OUTPUT),
                        help=f"output folder (default: {DEFAULT_OUTPUT}/ in the current folder)")
    parser.add_argument("--dpi", metavar="N", type=cli._positive_number, default=None,
                        help="resolution for scans whose file records none, or a value "
                             "that cannot be right")
    parser.add_argument("--override-dpi", metavar="N", type=cli._positive_number,
                        help="use this scanner resolution for detection and export even if recorded")
    parser.add_argument("--port", metavar="N", type=_port, default=0,
                        help="port to listen on (default: any free port)")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the page in a browser")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {cli._package_version()}")
    return parser


def _error(message: str) -> None:
    print(f"photosplit-web: error: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Run the server until Ctrl+C or the page's Quit button. Returns the exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else cli.EXIT_ERROR

    out_dir: Path = args.output.absolute()
    if out_dir.exists() and not out_dir.is_dir():
        _error(f"the output folder {out_dir} is a file")
        return cli.EXIT_ERROR
    try:
        server = make_server(out_dir, args.dpi, args.port, override_dpi=args.override_dpi)
    except OSError as exc:
        _error(f"cannot listen on 127.0.0.1 port {args.port}: {exc}")
        return cli.EXIT_ERROR

    print(f"photosplit-web: the page is at {server.url}", flush=True)
    print(f"photosplit-web: photos are saved in {out_dir}", flush=True)
    print("photosplit-web: press Ctrl+C or the Quit button on the page to stop", flush=True)
    if not args.no_browser:
        threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
    previous = _stop_on_signals()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.app.stop_saving(lambda: print(
            "photosplit-web: waiting for a save to finish", flush=True))
        server.app.close()
        _restore_signals(previous)
    print("photosplit-web: stopped", flush=True)
    return 0


def _stop_on_signals() -> dict:
    """Stop like Ctrl+C on SIGTERM and SIGHUP (closing the terminal).

    Without this the process ends at once and the temporary copies of the
    scans stay on disk. Returns the handlers that were set before.
    """
    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = {}
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            previous[number] = signal.signal(number, stop)
        except ValueError:
            # Not the main thread, for example in tests.
            pass
    return previous


def _restore_signals(previous: dict) -> None:
    for number, handler in previous.items():
        signal.signal(number, handler)


if __name__ == "__main__":
    sys.exit(main())
