"""Hand-marked corners of the prints on the real scans in samples/real/.

An entry of samples/real/sources.json may hold:

    "corners": [
        [[x, y], [x, y], [x, y], [x, y]],     one list per print
        ...
    ],
    "corners_dpi": 300,
    "corners_by": "who marked them and when"

"corners" are the four corners of each print, marked by a person from the
image. x and y are in pixels of the file: x to the right, y downward, and
the top-left pixel covers 0 to 1. The order of the corners does not matter.
A corner of a print that runs off the scan may lie outside the image; only
the visible part is compared.

"corners_dpi" is the real number of pixels per inch of the scan. It turns
the limit in millimeters into pixels. Without it "recorded_dpi" is used,
which is wrong for some files (see their "dpi_note").

The corners must not be copied from what photosplit finds. A test against
the program's own output only shows that the output did not change.
"""

from __future__ import annotations

import numpy as np

from judge import MM, Verdict, judge

# How far a found box may differ from the marked print. A hand mark is
# good to about half a millimeter, and the program to about one.
LIMIT_MM = 1.5


def marked_corners(entry: dict) -> list[np.ndarray] | None:
    """The marked corners of an entry as a list of (4, 2) arrays, or None."""
    marks = entry.get("corners")
    if not marks:
        return None
    out = []
    for mark in marks:
        points = np.asarray(mark, np.float64)
        if points.shape != (4, 2):
            raise ValueError(f"{entry.get('file')}: a print needs four [x, y] corners")
        out.append(points)
    return out


def marks_dpi(entry: dict) -> float:
    dpi = entry.get("corners_dpi") or entry.get("recorded_dpi")
    if not dpi:
        raise ValueError(f"{entry.get('file')}: corners need corners_dpi")
    return float(dpi)


def compare_with_marks(result, entry: dict, shape, limit_mm: float = LIMIT_MM) -> Verdict:
    """Judge a DetectResult against the marked corners of its scan."""
    return judge(result.photos, result.doubts, marked_corners(entry), shape,
                 limit_mm * marks_dpi(entry) / MM)
