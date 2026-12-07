"""Command line: read the arguments, run each scan, print the report."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from photosplit.batch_layout import BatchLayout, LAYOUT_FILE
from photosplit.imagefile import (
    FORMAT_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    ImageReadError,
    file_format,
    read_image,
)
from photosplit.model import MAX_SCAN_INCHES, DetectResult, PhotoBox
from photosplit.save import write_scan_outputs

EXIT_OK = 0
EXIT_DOUBTFUL = 1
EXIT_ERROR = 2

DEFAULT_OUTPUT_NAME = "out"
PREVIEW_FOLDER_NAME = "preview"

# A resolution value in a file is not used when it would make the scan
# longer than MAX_SCAN_INCHES (see model.py).

# Two resolution values in a file that differ by at most this share of the
# larger one are taken as one value, the one across. A file can record
# 100 dpi as 100 x 100.1 after rounding.
NEAR_EQUAL_DPI = 0.01


def detect_photos(pixels: np.ndarray, dpi: float | None, *, pixel_height: float = 1.0,
                  layout: BatchLayout | None = None) -> DetectResult:
    """Find the photos in a scan.

    The detect module is loaded on first use, so the other commands (such as
    --help) and the tests do not need it.
    """
    from photosplit.detect import detect_photos as real_detect

    return real_detect(pixels, dpi, pixel_height=pixel_height, layout=layout)


def scan_length_inches(
    pixels: np.ndarray, dpi: float, dpi_y: float | None = None
) -> float:
    """Length of the longer scan side in inches.

    dpi_y: the vertical resolution when it differs from dpi.
    """
    height, width = pixels.shape[:2]
    return max(width / dpi, height / (dpi_y or dpi))


def recorded_dpi_is_usable(
    pixels: np.ndarray, dpi: float | None, dpi_y: float | None = None
) -> bool:
    """False when a resolution value cannot be right.

    The value is not usable when it would make the scan longer than
    MAX_SCAN_INCHES. A file that records no value has nothing to judge, so
    the answer is True.
    """
    return dpi is None or scan_length_inches(pixels, dpi, dpi_y) <= MAX_SCAN_INCHES


def override_note(recorded, recorded_y, effective):
    tag = f"{recorded:g}" if recorded else "no"
    if recorded_y:
        tag += f" x {recorded_y:g}"
    return f"file records {tag} dpi, using {effective:g} dpi for detection and export"


def _positive_number(text: str) -> float:
    """argparse type for --dpi."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def _package_version() -> str:
    """The installed version of photosplit, or "unknown" when it is not installed."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("photosplit")
    except PackageNotFoundError:
        return "unknown"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photosplit",
        description=(
            "Split a flatbed scan of several photos into one straightened "
            "file per photo."
        ),
        epilog=(
            "Exit code: 0 all scans fine, 1 at least one scan is doubtful, "
            "2 wrong arguments or a file could not be read."
        ),
    )
    parser.add_argument(
        "input",
        metavar="INPUT",
        type=Path,
        help="one scan file, or a folder of scans (subfolders are not searched)",
    )
    parser.add_argument(
        "-o",
        dest="output",
        metavar="DIR",
        type=Path,
        default=None,
        help="output folder (default: a folder named out/ next to the scans)",
    )
    parser.add_argument(
        "--dpi",
        metavar="N",
        type=_positive_number,
        default=None,
        help=(
            "scan resolution in dots per inch, for files that don't record it "
            "or record a value that cannot be right"
        ),
    )
    parser.add_argument("--override-dpi", type=_positive_number, metavar="N",
                        help="use this scanner resolution for detection and export even if the file records one")
    parser.add_argument("--layout", type=Path, metavar="FILE",
                        help="reviewed batch-layout.json to examine alongside the built-in layout")
    parser.add_argument("--redetect", action="store_true",
                        help="find crops again for an already reviewed scan and replace its saved boxes")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_package_version()}",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "when a scan fails with a fault in the program, print the full "
            "Python traceback"
        ),
    )
    return parser


def _is_scan_name(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def _find_scans(folder: Path) -> list[Path]:
    """Scan files directly inside the folder, in sorted name order.

    Hidden files (names starting with a dot) are skipped. macOS leaves files
    such as "._scan.jpg" that are not images.
    """
    scans = [
        p
        for p in folder.iterdir()
        if p.is_file() and _is_scan_name(p) and not p.name.startswith(".")
    ]
    return sorted(scans, key=lambda p: p.name)


def _same_place(a: Path, b: Path) -> bool:
    """True when both paths name the same folder or file."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return a.resolve() == b.resolve()


def _is_input_file(target: Path, scans: list[Path]) -> bool:
    """True when writing to target would write over one of the scans."""
    if not target.exists():
        return False
    return any(_same_place(target, scan) for scan in scans)


def _first_free(candidates: list[str], taken: set[str]) -> str:
    """Return the first candidate that is not taken, and mark it as taken.

    When every candidate is taken, a counter is added to the last one. Names
    are compared without regard to upper and lower case, because some file
    systems treat "A.jpg" and "a.jpg" as one file.
    """
    for name in candidates:
        if name.lower() not in taken:
            taken.add(name.lower())
            return name
    last = Path(candidates[-1])
    counter = 2
    while f"{last.stem}-{counter}{last.suffix}".lower() in taken:
        counter += 1
    name = f"{last.stem}-{counter}{last.suffix}"
    taken.add(name.lower())
    return name


def _preview_names(scans: list[Path]) -> dict[Path, str]:
    """Preview file name for each scan. No two scans get the same name.

    Normally "<scan name>.jpg". When two scans share a name and differ only
    in extension (a.jpg and a.png), the full file name is used instead, so
    one preview does not replace the other. A name that is still taken by
    another scan (a.jpg.png next to a.jpg and a.png) is made longer.
    """
    counts: dict[str, int] = {}
    for scan in scans:
        key = scan.stem.lower()
        counts[key] = counts.get(key, 0) + 1
    names = {}
    taken: set[str] = set()
    for scan in scans:
        full = scan.name + ".jpg"
        short = scan.stem + ".jpg"
        candidates = [short, full] if counts[scan.stem.lower()] == 1 else [full]
        names[scan] = _first_free(candidates, taken)
    return names


def _output_extension(scan: Path, fmt: str | None) -> str:
    """Extension for the photo files of a scan.

    This is the scan's own extension, spelled the same way. A scan whose
    extension does not match what the file holds (JPEG data in a file named
    .png) gets the usual extension of its real format instead, so the photo
    files open in programs that go by the extension.
    """
    if fmt is None or scan.suffix.lower() in FORMAT_EXTENSIONS[fmt]:
        return scan.suffix
    return FORMAT_EXTENSIONS[fmt][0]


def _output_names(scans: list[Path]) -> dict[Path, tuple[str, str]]:
    """Start of the name and the extension of the photo files, for each scan.

    Photo number N of a scan is saved as "<start>_N<extension>". The start
    is the scan's name without its extension. No two scans get the same
    start and extension, and upper and lower case do not count as a
    difference, because some file systems treat "A_1.jpg" and "a_1.jpg" as
    one file. A scan whose plain name is taken uses its full file name as
    the start: JPEG data in a.png next to a real a.jpg gives "a.png_1.jpg".
    If that is taken too, a counter is added: SCAN.jpg next to scan.jpg
    gives "SCAN.jpg-2_1.jpg".

    Scans that keep their own extension choose first, so a scan whose
    extension was corrected does not take the plain name of another scan.
    """
    plan: dict[Path, tuple[str, str]] = {}
    extensions = {scan: _output_extension(scan, file_format(scan)) for scan in scans}
    taken: set[str] = set()
    kept = [scan for scan in scans if extensions[scan] == scan.suffix]
    corrected = [scan for scan in scans if extensions[scan] != scan.suffix]
    for scan in kept + corrected:
        extension = extensions[scan]
        name = _first_free([scan.stem + extension, scan.name + extension], taken)
        plan[scan] = (name[: len(name) - len(extension)], extension)
    return plan


def _file_names(out_dir: Path) -> list[str]:
    """Names of the files in out_dir, or an empty list if it cannot be listed."""
    try:
        return [entry.name for entry in out_dir.iterdir() if entry.is_file()]
    except OSError:
        return []


def _older_outputs(
    out_dir: Path,
    start: str,
    extension: str,
    count: int,
    names: list[str] | None = None,
) -> list[str]:
    """Photo files of an earlier run that this run did not write again.

    These are files named "<start>_N<extension>" with N above the number of
    photos found now. They are only listed. The program does not delete
    files it did not write in this run.

    names: the files in out_dir, listed once before the run wrote anything.
    If None, out_dir is listed now.
    """
    pattern = re.compile(re.escape(start) + r"_([1-9][0-9]*)" + re.escape(extension))
    if names is None:
        names = _file_names(out_dir)
    found = []
    for name in names:
        match = pattern.fullmatch(name)
        if match and int(match.group(1)) > count:
            found.append((int(match.group(1)), name))
    return [name for _, name in sorted(found)]


def _size_in_inches(box: PhotoBox, dpi: float, dpi_y: float | None) -> tuple[float, float]:
    """Width and height of a box in inches.

    With two resolutions a pixel is not square. A side that is tilted then
    runs partly across and partly down, and each part is converted with its
    own resolution.
    """
    return box.side_lengths(1.0 / dpi, 1.0 / (dpi_y or dpi))


def _format_photo(
    number: int, box: PhotoBox, dpi: float | None, dpi_y: float | None = None
) -> str:
    if dpi:
        width, height = _size_in_inches(box, dpi, dpi_y)
        size = f"{width:.2f} x {height:.2f} in"
    else:
        size = f"{round(box.width)} x {round(box.height)} px"
    text = f"{number}: {size}, tilt {box.angle:+.1f} deg"
    if box.warnings:
        text += f" [warning: {', '.join(box.warnings)}]"
    if box.doubts:
        text += f" [doubtful: {', '.join(box.doubts)}]"
    return text


def format_report_line(
    name: str,
    result: DetectResult,
    dpi: float | None,
    notes: list[str] | None = None,
    skip_reason: str | None = None,
    dpi_y: float | None = None,
    skip_hint: str | None = "use --dpi",
) -> str:
    """The one report line for a scan. notes are added at the end.

    dpi: the resolution the sizes are printed with, or None to print pixels.
    skip_reason: why the size check was skipped, when the reason is not
        that the file records no resolution.
    dpi_y: the vertical resolution when it differs from dpi.
    skip_hint: what the user can do about a skipped size check, or None.
    """
    count = len(result.photos)
    parts = [f"{count} photo" if count == 1 else f"{count} photos"]
    for number, box in enumerate(result.photos, start=1):
        parts.append(_format_photo(number, box, dpi, dpi_y))
    if result.size_check_skipped:
        reason = skip_reason or "no resolution recorded"
        if skip_hint:
            reason += f", {skip_hint}"
        parts.append(f"size check skipped ({reason})")
    ignored = result.ignored_small_regions
    if ignored:
        parts.append(f"ignored {ignored} small region{'' if ignored == 1 else 's'}")
    parts.extend(notes or [])
    line = f"{name}: "
    if result.doubtful:
        reasons = list(result.doubts)
        for number, box in enumerate(result.photos, start=1):
            reasons.extend(f"photo {number}: {doubt}" for doubt in box.doubts)
        line += f"DOUBTFUL ({'; '.join(reasons)}): "
    return line + "; ".join(parts)


def _error(message: str) -> None:
    print(f"photosplit: error: {message}", file=sys.stderr)


def _process_scan(
    scan_path: Path,
    out_dir: Path,
    output_name: tuple[str, str],
    preview_path: Path,
    cli_dpi: float | None,
    all_scans: list[Path],
    older_names: list[str] | None = None,
    layout: BatchLayout | None = None,
    override_dpi: float | None = None,
) -> int:
    """Split one scan. Returns the exit code for this scan.

    output_name: start of the name and extension of the photo files.
    older_names: the files in out_dir before this run wrote anything. If
    None, out_dir is listed after this scan is written.
    """
    try:
        scan = read_image(scan_path)
    except ImageReadError as exc:
        _error(str(exc))
        return EXIT_ERROR

    notes = []
    if override_dpi is not None:
        if not recorded_dpi_is_usable(scan.pixels, override_dpi):
            _error(f"--override-dpi {override_dpi:g} would make {scan_path.name} longer than {MAX_SCAN_INCHES:g} inches")
            return EXIT_ERROR
        notes.append(override_note(scan.dpi, scan.dpi_y, override_dpi))
        scan = replace(scan, dpi=override_dpi, dpi_y=None)
    recorded = scan.dpi
    skip_reason = None
    skip_hint: str | None = "use --dpi"
    # report_dpi and report_dpi_y give the sizes in the report. dpi is what
    # detection gets, and None there skips the size checks.
    report_dpi_y = None
    recorded_y = scan.dpi_y
    if (
        recorded is not None
        and recorded_y is not None
        and abs(recorded - recorded_y) <= NEAR_EQUAL_DPI * max(recorded, recorded_y)
    ):
        # The two values are so close that the pixels are taken as square,
        # with the value across. The photo files still keep both values.
        recorded_y = None
    if not recorded_dpi_is_usable(scan.pixels, recorded, recorded_y):
        # The value cannot be right, so sizes are not worked out with it.
        length = scan_length_inches(scan.pixels, recorded, recorded_y)
        value = f"{recorded:g}"
        if scan.dpi_y is not None:
            value += f" x {scan.dpi_y:g}"
        skip_reason = (
            f"the file says {value} dpi, which would make the scan "
            f"{length:.0f} inches long, so that value is not used"
        )
        # The photo files keep the value of the scan, right or wrong,
        # unless --dpi replaces it.
        dpi = None
    elif recorded_y is not None:
        # Two different resolutions: the pixels are not square. A tilted
        # print is then not a rectangle in the scan, and the size checks in
        # detection know one resolution only. So the checks are skipped.
        # The report still gives each size in inches, worked out with both
        # values. --dpi does not apply, because the file records values.
        skip_reason = (
            f"the pixels are not square, {recorded:g} dpi across and "
            f"{recorded_y:g} dpi down, so sizes are shown but not checked"
        )
        skip_hint = None
        report_dpi_y = recorded_y
        dpi = None
    else:
        dpi = recorded

    if dpi is None and skip_hint and cli_dpi is not None:
        # No usable value in the file, so --dpi applies.
        if recorded_dpi_is_usable(scan.pixels, cli_dpi):
            if skip_reason:
                notes.append(f"{skip_reason}, --dpi {cli_dpi:g} is used instead")
            # Outputs record the resolution given on the command line.
            scan = replace(scan, dpi=cli_dpi, dpi_y=None)
            dpi = cli_dpi
        else:
            length = scan_length_inches(scan.pixels, cli_dpi)
            skip_reason = (
                f"--dpi {cli_dpi:g} would make the scan {length:.0f} inches "
                "long, so that value is not used"
            )
            skip_hint = "give the real resolution with --dpi"
    report_dpi = recorded if report_dpi_y is not None else dpi

    options = {}
    if layout is not None:
        options["layout"] = layout
    if report_dpi_y is not None:
        options["pixel_height"] = recorded / report_dpi_y
    result = detect_photos(scan.pixels, dpi, **options)
    if scan.page_notice:
        result.doubts.append(scan.page_notice)
    code = EXIT_DOUBTFUL if result.doubtful else EXIT_OK

    start, extension = output_name
    if extension != scan_path.suffix:
        notes.append(
            f"the file holds {scan.format} data, so the photos are saved as {extension}"
        )

    def refuse(target: Path) -> str | None:
        if _is_input_file(target, all_scans):
            return "it is one of the input scans"
        return None

    saved = write_scan_outputs(
        scan, result, dpi, out_dir, output_name, preview_path, refuse=refuse
    )
    for message in saved.errors:
        _error(message)
    if saved.errors:
        code = EXIT_ERROR

    # A file this run wrote is "<start>_N" with N up to the count, so it
    # never matches, even if it was in the folder before the run.
    older = _older_outputs(out_dir, start, extension, len(result.photos), older_names)
    if older:
        notes.append(
            "not written by this run, left from an earlier one: " + ", ".join(older)
        )

    print(
        format_report_line(
            scan_path.name, result, report_dpi, notes, skip_reason, report_dpi_y, skip_hint
        ),
        flush=True,
    )
    return code


def main(argv: list[str] | None = None) -> int:
    """Run the program and return its exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse has already printed its message.
        return exc.code if isinstance(exc.code, int) else EXIT_ERROR

    source: Path = args.input
    if source.is_dir():
        scan_dir = source
        try:
            scans = _find_scans(source)
        except OSError as exc:
            _error(f"cannot list {source}: {exc}")
            return EXIT_ERROR
        if not scans:
            _error(f"no scans (.jpg, .jpeg, .png, .tif, .tiff) found in {source}")
            return EXIT_ERROR
    elif source.is_file():
        if not _is_scan_name(source):
            _error(
                f"{source} is not a supported file type "
                "(.jpg, .jpeg, .png, .tif, .tiff)"
            )
            return EXIT_ERROR
        scan_dir = source.parent
        scans = [source]
    else:
        _error(f"input not found: {source}")
        return EXIT_ERROR

    out_dir: Path = args.output if args.output is not None else scan_dir / DEFAULT_OUTPUT_NAME
    preview_dir = out_dir / PREVIEW_FOLDER_NAME

    # Never write into the folder that holds the scans. An output there
    # could replace an original.
    if _same_place(out_dir, scan_dir):
        _error(
            f"the output folder {out_dir} is the folder that holds the scans; "
            "choose another folder with -o"
        )
        return EXIT_ERROR
    if _same_place(preview_dir, scan_dir):
        _error(
            f"the preview folder {preview_dir} is the folder that holds the "
            "scans; choose another folder with -o"
        )
        return EXIT_ERROR

    try:
        preview_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _error(f"cannot create the output folder {out_dir}: {exc}")
        return EXIT_ERROR

    layout_path = args.layout or preview_dir / LAYOUT_FILE
    try:
        layout = BatchLayout.read(layout_path) if args.layout or layout_path.exists() else None
    except (ValueError, OSError) as exc:
        if args.layout:
            _error(str(exc))
            return EXIT_ERROR
        print(f"photosplit: cannot read the saved batch layout ({exc}), using the built-in layout",
              file=sys.stderr)
        layout = None

    preview_names = _preview_names(scans)
    output_names = _output_names(scans)
    # The output folder is listed once, before any scan writes to it. Each
    # scan looks up its leftovers from an earlier run in this list. Scans
    # never share a name start and extension, so one scan's new files are
    # never another scan's leftovers.
    older_names = _file_names(out_dir)
    from photosplit.web import server as review
    fixes = review.fixes_in(preview_dir)
    exit_code = EXIT_OK
    for scan_path in scans:
        try:
            relevant = [item for item in fixes if item.scan == scan_path.name
                        or item.preview_name.casefold() == preview_names[scan_path].casefold()
                        or item.output_name == output_names[scan_path]]
            if relevant:
                if not any(item.scan == scan_path.name and item.names_ok for item in relevant):
                    raise review.ApiError(409, f"the output names for {scan_path.name} are "
                                                "reserved by another review; choose another output folder")
                app = review.App(out_dir, args.dpi, override_dpi=args.override_dpi)
                try:
                    app.input_paths = scans
                    app.layout_path = layout_path
                    code = app.export_reviewed(scan_path, args.redetect)
                finally:
                    app.close()
            else:
                code = _process_scan(
                    scan_path,
                    out_dir,
                    output_names[scan_path],
                    preview_dir / preview_names[scan_path],
                    args.dpi,
                    scans,
                    older_names,
                    layout,
                    args.override_dpi,
                )
        except review.ApiError as exc:
            _error(exc.message)
            code = EXIT_ERROR
        except Exception as exc:  # noqa: BLE001
            # A fault in the program itself. It is reported for this scan
            # and the scans that follow are still processed.
            _error(f"cannot process {scan_path}: {type(exc).__name__}: {exc}")
            if args.debug:
                traceback.print_exc(file=sys.stderr)
            else:
                print(
                    "photosplit: run again with --debug to see where it failed",
                    file=sys.stderr,
                )
            code = EXIT_ERROR
        exit_code = max(exit_code, code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
